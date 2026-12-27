"""Step 08 (follow-up, design fixed 18 Dec 2026 before any result): MEASURED, voxel-wise physics from the
CMRxRecon mapping data, used to create new contrasts for segmentation training.

Question: when a segmenter is trained on one sequence (MOLLI T1-mapping images), does adding images
synthesised from each voxel's own fitted signal model help it segment a sequence it never saw
(T2-prepared images), compared with (a) the real images only and (b) a data-only control that mixes the
real images without a physical model?

Data (CMRxRecon single-coil fully sampled mapping k-space, SegmentROI masks; same patients and split as
steps 01-07: train 74 / dev 20 / test 20):
- Each labelled mapping slice is reconstructed, aligned to its mask as in step 01, cropped around the
  heart (step-01 geometry, 128 px). Each weighted image is normalised on its own (1-99 percentile -> [-1, 1]).
- One in-plane orientation per sequence (of 8) is chosen to match the mean LV->RV direction of the cine
  training masks, before any segmenter is trained.
- MOLLI voxel fit: |A - B exp(-TI/T1*)| with polarity restoration (grid over T1* 30-5000 ms, least squares
  for A, B, best polarity split). Fit on the training patients' MOLLI images only for augmentation.

Segmenter, optimiser, updates, batch and flips exactly as steps 04/06/07. Checkpoint by MOLLI dev Dice.
Training images: every TI image of every labelled MOLLI slice of the 74 training patients.
Arms (each sampled image is altered with probability 0.5 by its arm's own random stream; batches, flips and
initial weights identical across arms within a seed):
  real            no change
  global          as step 07: gamma logU(0.5, 2), then a*u + b, a ~ U(0.8, 1.2), b ~ U(-0.1, 0.1)
  mix             data-only control: Dirichlet(1)-weighted sum of the slice's real TI images (raw), normalised
  physics         image of the same slice synthesised from its voxel fit at TI ~ logU(30, 5000) ms, normalised
  physics_global  physics (p 0.5) then global (p 0.5)
Seeds 42-46.
Test sets (20 test patients; scored once per segmenter; never used for selection):
  t2prep  T2-mapping images (all preparation times) - unseen sequence - PRIMARY
  cine    cine bSSFP test slices from step 01 - unseen sequence - secondary
  molli   MOLLI images (all TIs) - training sequence - secondary
Primary (t2prep, macro Dice): physics - mix, and physics - real. Met if Holm-adjusted (over these two)
sign-flip p < 0.05 AND two-level 95% CI lower bound > 0. Everything else secondary; all reported.
If neither primary is met, the next step (user's instruction) is idea 1 (cine global + physics vs global)
on a fresh external test set.
Resumable: finished (arm, seed) runs are skipped.
"""
import copy, csv, datetime, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmrx_config as C
import cmrx_lib as L
import cmrx_torch as T
from cmrx_03_generate import load_data

ARMS = ["real", "global", "mix", "physics", "physics_global"]
SEEDS = [42, 43, 44, 45, 46]
P_AUG = 0.5
DATA_ROOT = os.environ.get("CMRX_DATA", "/content/cmrx_local/data")
OUT = os.path.join(C.WORK, "mapping_physics")
ROWS = os.path.join(OUT, "seg_results.csv")
HEADER = ["dataset", "arm", "seed", "pid", "key", "RV", "MYO", "LV", "macro"]
T1S_GRID = np.exp(np.linspace(np.log(30.0), np.log(5000.0), 160))


def norm_img(a):
    lo, hi = np.percentile(a, C.NORM_PERCENTILES)
    return (np.clip((a - lo) / max(hi - lo, 1e-8), 0, 1) * 2 - 1).astype(np.float32)


# ------------------------------------------------------------------ preparation
def prep_sequence(pid, f, seq):
    """Labelled slices of one mapping sequence: list of dicts with raw (w, 128, 128), lab, times (w)."""
    k, _ = L.load_kspace(f[f"{seq}_k"])
    imgs = L.recon(k)
    lab, _ = L.load_nifti(f[f"{seq}_lab"])
    ref = L.load_nifti(f[f"{seq}_ref"])[0] if f.get(f"{seq}_ref") else None
    n_w, n_z = imgs.shape[0], imgs.shape[1]
    if lab.ndim == 4:
        lab = lab[..., 0]
    if lab.ndim == 2:
        lab = lab[..., None]
    if f.get(f"{seq}_csv"):
        times = L.read_times(f[f"{seq}_csv"], n_w, n_z)
    else:
        times = np.tile(np.array(C.T2PREP_MS_DEFAULT[-n_w:]), (n_z, 1))
    out = []
    for z in range(min(n_z, lab.shape[2])):
        labz = L.remap_labels(lab[:, :, z])
        if not ((labz == C.INTERNAL["MYO"]).any() and (labz == C.INTERNAL["LV"]).any()):
            continue
        stack = imgs[:, z]
        if ref is not None:
            r = ref[:, :, z] if ref.ndim >= 3 else ref
            if r.ndim == 3:
                r = r[..., 0]
            kk, fl, _, _ = L.align_to_reference(stack, r)
        else:
            kk, fl, _, _ = L.align_by_labels(stack, labz)
        aligned = np.stack([L.fit_to_shape(L.dihedral(s, kk, fl), labz.shape) for s in stack])  # (w, Y, X)
        _, raw, labr = L.thesis_volume(aligned.transpose(1, 2, 0), np.repeat(labz[:, :, None], n_w, axis=2))
        out.append({"pid": pid, "z": z, "raw": raw.astype(np.float32), "lab": labr[0].astype(np.uint8),
                    "times": np.asarray(times[z], np.float32)})
    return out


def lv_rv_direction(labs):
    vs = []
    for l in labs:
        a, b = np.argwhere(l == C.INTERNAL["LV"]), np.argwhere(l == C.INTERNAL["RV"])
        if len(a) and len(b):
            d = b.mean(0) - a.mean(0)
            if np.linalg.norm(d) > 0:
                vs.append(d / np.linalg.norm(d))
    v = np.mean(vs, axis=0)
    return v / np.linalg.norm(v)


def prepare(split, ref_dir):
    path = os.path.join(OUT, "mapping_slices.npz")
    if os.path.exists(path):
        d = np.load(path, allow_pickle=True)
        return list(d["T1map"]), list(d["T2map"])
    inv = {pid: L.subject_files(p) for pid, p in L.index_files(DATA_ROOT).items()}
    pids = sorted(p for s in ("train", "dev", "test") for p in split[s])
    res = {"T1map": [], "T2map": []}
    fails = {}
    for i, pid in enumerate(pids):
        for seq in res:
            try:
                res[seq] += prep_sequence(pid, inv[pid], seq)
            except Exception as e:  # noqa: BLE001 - logged and counted
                fails[f"{pid}_{seq}"] = str(e)[:200]
        if i % 20 == 0:
            print(f"  prepared {i + 1}/{len(pids)}", flush=True)
    info = {"fails": fails}
    for seq, sl in res.items():
        labs = np.stack([s["lab"] for s in sl])
        sub = labs[::max(1, len(labs) // 300)]
        best = max(L.DIHEDRAL, key=lambda kf: float(lv_rv_direction(np.stack([L.dihedral(l, *kf) for l in sub])) @ ref_dir))
        for s in sl:
            s["lab"] = np.ascontiguousarray(L.dihedral(s["lab"], *best))
            s["raw"] = np.ascontiguousarray(np.stack([L.dihedral(r, *best) for r in s["raw"]]))
        cos = float(lv_rv_direction(np.stack([s["lab"] for s in sl])) @ ref_dir)
        info[seq] = {"n_slices": len(sl), "n_patients": len({s["pid"] for s in sl}), "dihedral": list(best),
                     "cos_after": cos, "n_weighted": int(np.median([len(s["times"]) for s in sl]))}
        print(f"{seq}: {info[seq]}", flush=True)
    L.save_json(info, os.path.join(OUT, "prep_info.json"))
    np.savez(path, T1map=np.array(res["T1map"], dtype=object), T2map=np.array(res["T2map"], dtype=object))
    return res["T1map"], res["T2map"]


# ------------------------------------------------------------------ MOLLI voxel fit
def fit_molli_voxels(raw, ti):
    """raw (w, H, W) magnitude, ti (w,) ms -> A, B, T1s maps (H, W) and r2 map, in units of raw.max()."""
    dev = T.DEV
    order = np.argsort(ti)
    t = torch.as_tensor(ti[order], dtype=torch.float32, device=dev)
    scale = float(raw.max()) or 1.0
    Y = torch.as_tensor(raw[order].reshape(len(ti), -1) / scale, dtype=torch.float32, device=dev)  # (w, V)
    g = torch.as_tensor(T1S_GRID, dtype=torch.float32, device=dev)
    E = torch.exp(-t[None, :] / g[:, None])                                   # (G, w)
    X = torch.stack([torch.ones_like(E), -E], -1)                             # (G, w, 2)
    P = torch.linalg.pinv(X)                                                  # (G, 2, w)
    V = Y.shape[1]
    best_r = torch.full((V,), float("inf"), device=dev)
    best = torch.zeros((3, V), device=dev)
    for k in range(len(ti) + 1):
        s = torch.ones(len(ti), device=dev); s[:k] = -1
        Yk = s[:, None] * Y
        beta = P @ Yk                                                         # (G, 2, V)
        res = ((X @ beta - Yk[None]) ** 2).sum(1)                             # (G, V)
        r, gi = res.min(0)
        upd = r < best_r
        best_r = torch.where(upd, r, best_r)
        idx = torch.arange(V, device=dev)
        best[0] = torch.where(upd, beta[gi, 0, idx], best[0])
        best[1] = torch.where(upd, beta[gi, 1, idx], best[1])
        best[2] = torch.where(upd, g[gi], best[2])
    tot = ((Y - Y.mean(0, keepdim=True)) ** 2).sum(0).clamp_min(1e-12)
    r2 = (1 - best_r / tot).cpu().numpy()
    A, B, T1s = [b.cpu().numpy().reshape(raw.shape[1:]) for b in best]
    return A * scale, B * scale, T1s, r2.reshape(raw.shape[1:])


def synth_molli(A, B, T1s, ti):
    return np.abs(A - B * np.exp(-ti / np.maximum(T1s, 1e-3))).astype(np.float32)


# ------------------------------------------------------------------ augmentation and training
def global_aug(x, rng):
    u = np.clip((x + 1) / 2, 0, 1) ** np.exp(rng.uniform(np.log(0.5), np.log(2.0)))
    u = rng.uniform(0.8, 1.2) * u + rng.uniform(-0.1, 0.1)
    return (np.clip(u, 0, 1) * 2 - 1).astype(np.float32)


def make_image(arm, si, w, slices, fits, rng):
    s = slices[si]
    x = norm_img(s["raw"][w])
    if arm == "real":
        return x
    if arm == "global":
        return global_aug(x, rng) if rng.random() < P_AUG else x
    if arm == "mix":
        return norm_img(np.tensordot(rng.dirichlet(np.ones(len(s["raw"]))), s["raw"], 1)) if rng.random() < P_AUG else x
    if arm in ("physics", "physics_global"):
        if rng.random() < P_AUG:
            A, B, T1s = fits[si]
            x = norm_img(synth_molli(A, B, T1s, np.exp(rng.uniform(np.log(30.0), np.log(5000.0)))))
        if arm == "physics_global" and rng.random() < P_AUG:
            x = global_aug(x, rng)
        return x
    raise ValueError(arm)


def train_seg(slices, fits, items, dev_img, dev_lab, seed, arm):
    T.deterministic(seed)
    model = T.UNet(1, 4, C.SEG_BASE, time=False).to(T.DEV)
    opt = torch.optim.Adam(model.parameters(), lr=C.SEG_LR)
    rng = np.random.default_rng(seed)
    arng = np.random.default_rng(seed + 100000)

    def dev_dice():
        pred = T.predict(model, dev_img)
        return float(np.nanmean([L.dice_per_class(p, r)["macro"] for p, r in zip(pred, dev_lab)]))

    best = (-1.0, 0, None)
    for step in range(1, C.SEG_UPDATES + 1):
        ir = rng.integers(0, len(items), C.SEG_BATCH)
        x = np.stack([make_image(arm, items[i][0], items[i][1], slices, fits, arng) for i in ir])
        y = np.stack([slices[items[i][0]]["lab"] for i in ir])
        fh, fv = rng.random(len(x)) < 0.5, rng.random(len(x)) < 0.5
        x[fh], y[fh] = x[fh][:, :, ::-1], y[fh][:, :, ::-1]
        x[fv], y[fv] = x[fv][:, ::-1, :], y[fv][:, ::-1, :]
        xt = torch.as_tensor(np.ascontiguousarray(x)[:, None]).float().to(T.DEV)
        yt = torch.as_tensor(np.ascontiguousarray(y)).long().to(T.DEV)
        loss = T.seg_loss(model(xt), yt)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % C.SEG_EVAL_EVERY == 0 or step == C.SEG_UPDATES:
            dd = dev_dice()
            if dd > best[0]:
                best = (dd, step, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    return model, {"best_step": best[1], "best_dev_macro": best[0]}


def flat_set(slices, pids):
    img, lab, pid, key = [], [], [], []
    for s in slices:
        if s["pid"] in pids:
            for w in range(len(s["raw"])):
                img.append(norm_img(s["raw"][w])); lab.append(s["lab"]); pid.append(s["pid"]); key.append(f"z{s['z']}_w{w}")
    return {"img": np.stack(img), "lab": np.stack(lab), "pid": np.array(pid), "key": np.array(key)}


def done_keys():
    if not os.path.exists(ROWS):
        return set()
    with open(ROWS) as fh:
        return {(r["arm"], r["seed"]) for r in csv.DictReader(fh)}


def append_rows(rows):
    new = not os.path.exists(ROWS)
    with open(ROWS, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=HEADER)
        if new:
            w.writeheader()
        w.writerows(rows)


def qa(train_sl, fits, params):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tis = [60, 300, 700, 1200, 2500]
    fig, ax = plt.subplots(3, 2 + len(tis), figsize=(2.2 * (2 + len(tis)), 7))
    for r, si in enumerate(np.linspace(0, len(train_sl) - 1, 3).astype(int)):
        s = train_sl[si]; A, B, T1s = fits[si]
        ax[r, 0].imshow(norm_img(s["raw"][-1]), cmap="gray"); ax[r, 0].set_title(f"real TI {s['times'][-1]:.0f}", fontsize=8)
        t1 = np.clip(T1s * (np.divide(B, A, out=np.zeros_like(B), where=A > 0) - 1), 0, 3000)
        ax[r, 1].imshow(t1, cmap="magma", vmin=0, vmax=2500); ax[r, 1].set_title("T1 map", fontsize=8)
        for j, ti in enumerate(tis):
            ax[r, 2 + j].imshow(norm_img(synth_molli(A, B, T1s, ti)), cmap="gray"); ax[r, 2 + j].set_title(f"synth TI {ti}", fontsize=8)
        for a in ax[r]:
            a.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "synthesis_examples.png"), dpi=90)
    # sanity: voxel-fit T1 in eroded MYO / LV vs step-01 region fits (median over training slices)
    vals = {"MYO": [], "LV": []}
    for si, s in enumerate(train_sl):
        A, B, T1s = fits[si]
        t1 = T1s * (np.divide(B, A, out=np.zeros_like(B), where=A > 0) - 1)
        for t in vals:
            m = L.eroded(s["lab"] == C.INTERNAL[t])
            if m.sum() >= C.MIN_REGION_PIXELS:
                vals[t].append(float(np.median(t1[m])))
    rep = {t: {"voxel_fit_median_T1": float(np.median(v)) if v else None,
               "step01_median_T1": float(np.median([p[t][0] for p in params.values()]))} for t, v in vals.items()}
    L.save_json(rep, os.path.join(OUT, "fit_sanity.json"))
    print("fit sanity:", rep, flush=True)


def run():
    L.ensure(OUT)
    split = L.load_json(os.path.join(C.WORK, "split.json"))
    plan = os.path.join(OUT, "plan.json")
    if not os.path.exists(plan):
        L.save_json({"written_utc": datetime.datetime.utcnow().isoformat(timespec="seconds"),
                     "script_sha256": L.sha256(os.path.abspath(__file__)), "doc": __doc__}, plan)
    parts = load_data()
    ref = lv_rv_direction(parts["train"]["lab"])
    t1sl, t2sl = prepare(split, ref)
    train_pids, dev_pids, test_pids = set(split["train"]), set(split["dev"]), set(split["test"])
    train_sl = [s for s in t1sl if s["pid"] in train_pids]
    fpath = os.path.join(OUT, "molli_fits.npz")
    if os.path.exists(fpath):
        fz = np.load(fpath)
        fits = [tuple(a) for a in fz["fits"]]
    else:
        t0 = time.time(); fits, r2s = [], []
        for s in train_sl:
            A, B, T1s, r2 = fit_molli_voxels(s["raw"], s["times"])
            fits.append((A, B, T1s)); r2s.append(np.median(r2[s["lab"] > 0]) if (s["lab"] > 0).any() else np.nan)
        np.savez_compressed(fpath, fits=np.array([np.stack(f) for f in fits], np.float32))
        print(f"MOLLI voxel fits: {len(fits)} slices, median heart r2 {np.nanmedian(r2s):.3f}, {time.time() - t0:.0f} s", flush=True)
        with open(os.path.join(C.WORK, "tissue_params.csv")) as fh:
            params = {r["pid"]: L.subject_params(r) for r in csv.DictReader(fh)}
        qa(train_sl, fits, params)
    items = [(si, w) for si, s in enumerate(train_sl) for w in range(len(s["raw"]))]
    dev = flat_set(t1sl, dev_pids)
    tests = {"t2prep": flat_set(t2sl, test_pids), "cine": parts["test"], "molli": flat_set(t1sl, test_pids)}
    print(f"train {len(items)} images from {len(train_sl)} slices; dev {len(dev['img'])}; " +
          ", ".join(f"{k} {len(v['img'])}" for k, v in tests.items()), flush=True)
    done = done_keys()
    for seed in SEEDS:
        for arm in ARMS:
            if (arm, str(seed)) in done:
                continue
            t0 = time.time()
            model, info = train_seg(train_sl, fits, items, dev["img"], dev["lab"], seed, arm)
            rows = []
            for ds, te in tests.items():
                pred = T.predict(model, te["img"])
                rows += [{"dataset": ds, "arm": arm, "seed": seed, "pid": pid, "key": key, **L.dice_per_class(p, l)}
                         for p, l, pid, key in zip(pred, te["lab"], te["pid"], te["key"])]
            append_rows(rows)
            summ = {ds: np.nanmean([r["macro"] for r in rows if r["dataset"] == ds]) for ds in tests}
            print(f"{arm} seed {seed}: dev {info['best_dev_macro']:.3f} | " +
                  " ".join(f"{k} {v:.3f}" for k, v in summ.items()) + f" | {(time.time() - t0) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------ analysis
def matrix(rows, ds, arm):
    acc = {}
    for r in rows:
        if r["dataset"] == ds and r["arm"] == arm:
            v = float(r["macro"]) if r["macro"] not in ("", "nan") else np.nan
            acc.setdefault(r["pid"], {}).setdefault(int(r["seed"]), []).append(v)
    pids = sorted(acc)
    return pids, np.array([[np.nanmean(acc[p].get(s, [np.nan])) for s in SEEDS] for p in pids])


def analyse():
    with open(ROWS) as fh:
        rows = list(csv.DictReader(fh))
    pairs = [("physics", "mix"), ("physics", "real"), ("physics_global", "global"), ("physics", "global"),
             ("mix", "real"), ("global", "real")]
    R, prim = {}, {}
    for ds in ("t2prep", "cine", "molli"):
        R[f"{ds} means"] = {a: float(np.nanmean(matrix(rows, ds, a)[1])) for a in ARMS}
        for a, b in pairs:
            pa, ma = matrix(rows, ds, a)
            pb, mb = matrix(rows, ds, b)
            if not pa or pa != pb:
                continue
            diff = ma - mb
            mean, ci2, cip = L.two_level_bootstrap(diff)
            k = f"{ds}: {a} - {b}"
            R[k] = {"dataset": ds, "a": a, "b": b, "mean_diff": mean, "ci95_two_level": ci2, "ci95_patient": cip,
                    "p_signflip": L.sign_flip_p(np.nanmean(diff, axis=1)),
                    "per_seed_mean_diff": np.nanmean(diff, axis=0).tolist(), "n_patients": len(pa)}
            if ds == "t2prep" and (a, b) in pairs[:2]:
                prim[k] = R[k]["p_signflip"]
    for k, p in L.holm(prim).items():
        R[k]["p_holm"] = p
        R[k]["primary_met"] = bool(p < 0.05 and R[k]["ci95_two_level"][0] > 0)
    R["any_primary_met"] = any(R[k]["primary_met"] for k in prim)
    L.save_json(R, os.path.join(OUT, "results.json"))
    lines = ["| Comparison | Difference | 95% two-level CI | p | Primary met |", "|---|---|---|---|---|"]
    for k, r in R.items():
        if not isinstance(r, dict):
            continue
        if k.endswith("means"):
            lines.append(f"| {k} | " + ", ".join(f"{a} {v:.4f}" for a, v in r.items()) + " | | | |")
            continue
        p = r.get("p_holm", r["p_signflip"])
        lines.append(f"| {k} | {r['mean_diff']:+.4f} | {r['ci95_two_level'][0]:+.4f} to "
                     f"{r['ci95_two_level'][1]:+.4f} | {p:.4f} | {r.get('primary_met', '')} |")
    lines.append(f"\nAny primary met: {R['any_primary_met']}")
    with open(os.path.join(OUT, "results.md"), "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    if "--analyse-only" not in sys.argv:
        run()
    analyse()
