"""Step 07 (follow-up, design fixed 18 Dec 2026 before any result): physics for VARIED contrast.

Question: does physics-constrained contrast variation of real training images make a segmenter more robust
to new scanners than (a) no intensity augmentation and (b) unconstrained per-tissue intensity variation?

Design (also written to work/contrast_aug/plan.json on first run, before any training):
- Training data: CMRxRecon cine training patients, N = all 74 (primary) and N = 10 (secondary; the same
  10 patients as step 06). Dev set (20 patients) for checkpoint selection only. No generator.
- Segmenter, optimiser, updates, batch and flips exactly as steps 04/06. Each augmentation arm alters a
  training image with probability 0.5, using its own random stream, so batch composition and initial
  weights are identical across arms within a seed (paired design).
- Arms:
  none            flips only (as before)
  global          gamma u^g, g ~ logU(0.5, 2); then a*u + b, a ~ U(0.8, 1.2), b ~ U(-0.1, 0.1)
  tissue_random   independent gains for RV, MYO, LV ~ logU(0.5, 2); background unchanged
  physics         a random scan is drawn: field 1.5 T or 3 T; tissue T1/T2/PD from field-specific ranges;
                  TR ~ U(2.6, 4.2) ms, TE = TR/2, flip ~ U(30, 80) deg. Ideal bSSFP gives myocardium/blood
                  signal ratio r. Gains: blood pools (RV, LV) k, myocardium k * r * mean(LV)/mean(MYO),
                  k ~ logU(0.8, 1.25); background unchanged.
  Gains are applied multiplicatively (texture kept) to u = (x+1)/2 through a gain map smoothed with a
  Gaussian (sigma 1 px), then clipped to [0, 1].
- Seeds 42-46 (5 per arm and N).
- Test sets, each scored once per segmenter, never used for selection:
  ACDC (external; 100 patients, ED and ES, Siemens 1.5 T and 3 T, with pathology) - PRIMARY;
  CMRxMotion (external; 20 volunteers, Siemens 3 T, labelled volumes only) - secondary;
  CMRxRecon test (in-domain; 20 patients) - secondary.
  External volumes use the same geometry as CMRxRecon (canonical orientation, 1-99 percentile
  normalisation, label-based crop around the heart, 128 px). Label values are assigned to LV/MYO/RV by
  anatomy (detect_label_roles). One in-plane orientation (of 8) per external dataset is chosen to match
  the mean LV->RV direction of the CMRxRecon training masks, before any segmenter is trained.
- Primary (ACDC, N = 74, macro Dice): physics - tissue_random, and physics - none. Met if Holm-adjusted
  (over these two) sign-flip p < 0.05 AND two-level 95% CI lower bound > 0.
- Secondary: all other arm pairs, the other two test sets, N = 10, per-class Dice. All reported.
Resumable: finished (N, arm, seed) runs are skipped.
"""
import copy, csv, datetime, glob, json, os, sys, time, zipfile
import numpy as np
import torch
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmrx_config as C
import cmrx_lib as L
import cmrx_torch as T
from cmrx_03_generate import load_data

ARMS = ["none", "global", "tissue_random", "physics"]
SEEDS = [42, 43, 44, 45, 46]
NS = ["all", 10]
P_AUG = 0.5
OUT = os.path.join(C.WORK, "contrast_aug")
ROWS = os.path.join(OUT, "seg_results.csv")
HEADER = ["dataset", "n", "arm", "seed", "pid", "key", "RV", "MYO", "LV", "macro"]
ACDC_ZIP = "/content/drive/MyDrive/cardiac-generation/gpu_bundle/development_data.zip"
MOTION_DIR = "/content/drive/MyDrive/cmrx_physics_study/cmrxmotion/extracted/data"
EXT_DIR = "/content/ext_data"
# field-specific tissue ranges (T1 ms, T2 ms, PD); approximate literature ranges for blood and myocardium
FIELD = {1.5: {"blood": ((1400, 1700), (220, 280), (0.95, 1.0)), "myo": ((900, 1100), (45, 55), (0.75, 0.85))},
         3.0: {"blood": ((1700, 2000), (180, 260), (0.95, 1.0)), "myo": ((1100, 1350), (38, 48), (0.75, 0.85))}}


# ------------------------------------------------------------------ augmentation
def tissue_means(img, lab):
    u = (img + 1) / 2
    out = np.full((len(img), 4), np.nan, np.float32)
    for i in range(len(img)):
        for v in (1, 2, 3):
            m = L.eroded(lab[i] == v)
            if m.sum() >= C.MIN_REGION_PIXELS:
                out[i, v] = u[i][m].mean()
    return out


def draw_gains(arm, means, rng):
    """Gains for labels 0 (background), 1 RV, 2 MYO, 3 LV, or None when the image is left unchanged."""
    if arm == "tissue_random":
        return np.r_[1.0, np.exp(rng.uniform(np.log(0.5), np.log(2.0), 3))]
    if arm == "physics":
        if not (np.isfinite(means[2]) and np.isfinite(means[3]) and means[2] > 1e-3):
            return None
        f = FIELD[1.5 if rng.random() < 0.5 else 3.0]
        b = [rng.uniform(*r) for r in f["blood"]]
        m = [rng.uniform(*r) for r in f["myo"]]
        tr = rng.uniform(2.6, 4.2); fa = rng.uniform(30, 80)
        r = L.bssfp(m[0], m[1], m[2], tr, tr / 2, fa) / L.bssfp(b[0], b[1], b[2], tr, tr / 2, fa)
        k = np.exp(rng.uniform(np.log(0.8), np.log(1.25)))
        return np.array([1.0, k, k * r * means[3] / means[2], k])
    raise ValueError(arm)


def augment(arm, x, y, means, rng):
    """x (B,H,W) in [-1,1], y (B,H,W) labels, means (B,4). Returns a new array."""
    if arm == "none":
        return x
    x = x.copy()
    for i in range(len(x)):
        if rng.random() >= P_AUG:
            continue
        u = (x[i] + 1) / 2
        if arm == "global":
            u = np.clip(u, 0, 1) ** np.exp(rng.uniform(np.log(0.5), np.log(2.0)))
            u = rng.uniform(0.8, 1.2) * u + rng.uniform(-0.1, 0.1)
        else:
            g = draw_gains(arm, means[i], rng)
            if g is None:
                continue
            u = u * ndimage.gaussian_filter(g[y[i]].astype(np.float32), 1.0)
        x[i] = np.clip(u, 0, 1) * 2 - 1
    return x


# ------------------------------------------------------------------ segmenter (as cmrx_torch.train_segmenter, plus aug)
def train_seg(img, lab, dev_img, dev_lab, seed, arm):
    T.deterministic(seed)
    model = T.UNet(1, 4, C.SEG_BASE, time=False).to(T.DEV)
    opt = torch.optim.Adam(model.parameters(), lr=C.SEG_LR)
    rng = np.random.default_rng(seed)            # batch sampling and flips: identical across arms
    arng = np.random.default_rng(seed + 100000)  # augmentation stream
    means = tissue_means(img, lab)

    def dev_dice():
        pred = T.predict(model, dev_img)
        return float(np.nanmean([L.dice_per_class(p, r)["macro"] for p, r in zip(pred, dev_lab)]))

    best = (-1.0, 0, None)
    for step in range(1, C.SEG_UPDATES + 1):
        ir = rng.integers(0, len(img), C.SEG_BATCH)
        x, y = img[ir], lab[ir]
        fh, fv = rng.random(len(x)) < 0.5, rng.random(len(x)) < 0.5
        x = augment(arm, x, y, means[ir], arng)
        x, y = x.copy(), y.copy()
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


# ------------------------------------------------------------------ external test sets
def lv_rv_direction(labs):
    vs = []
    for l in labs:
        a, b = np.argwhere(l == 3), np.argwhere(l == 1)
        if len(a) and len(b):
            d = b.mean(0) - a.mean(0)
            n = np.linalg.norm(d)
            if n > 0:
                vs.append(d / n)
    v = np.mean(vs, axis=0)
    return v / np.linalg.norm(v)


def pairs_acdc():
    if not os.path.exists(os.path.join(EXT_DIR, "acdc")):
        with zipfile.ZipFile(ACDC_ZIP) as z:
            z.extractall(os.path.join(EXT_DIR, "acdc"))
    out = []
    for lp in sorted(glob.glob(os.path.join(EXT_DIR, "acdc", "**", "*_gt.nii.gz"), recursive=True)):
        ip = lp.replace("_gt.nii.gz", ".nii.gz")
        if os.path.exists(ip):
            b = os.path.basename(ip)
            out.append((b.split("_")[0], b.split("_")[1].split(".")[0], ip, lp))
    return out


def pairs_motion():
    out = []
    for lp in sorted(glob.glob(os.path.join(MOTION_DIR, "**", "*-label.nii.gz"), recursive=True)):
        ip = lp.replace("-label.nii.gz", ".nii.gz")
        if os.path.exists(ip):
            b = os.path.basename(ip).replace(".nii.gz", "")
            out.append((b.split("-")[0], b, ip, lp))
    return out


def build_external(name, pairs, ref_dir):
    path = os.path.join(OUT, f"ext_{name}.npz")
    if os.path.exists(path):
        return dict(np.load(path))
    print(f"{name}: {len(pairs)} image/label pairs found; first: {pairs[:2]}", flush=True)
    if not pairs:
        return None
    imgs, labs, pids, keys, roles_log = [], [], [], [], []
    for pid, key, ip, lp in pairs:
        x, _ = L.load_nifti(ip, canonical=True)
        y, _ = L.load_nifti(lp, canonical=True)
        while x.ndim > 3 and x.shape[-1] == 1:   # deviation fix 18 Dec 14:10: CMRxMotion images are (x, y, z, 1)
            x = x[..., 0]
        while y.ndim > 3 and y.shape[-1] == 1:
            y = y[..., 0]
        y = np.round(y).astype(int)
        if x.ndim != 3 or y.shape != x.shape:
            continue
        det = L.detect_label_roles(y)
        if det is None:
            continue
        roles, score = det
        yi = np.zeros(y.shape, np.uint8)
        for t, v in roles.items():
            yi[y == v] = C.INTERNAL[t]
        roles_log.append({"key": key, "roles": roles, "ring_score": score})
        norm, _, labr = L.thesis_volume(x, yi)
        for z in range(norm.shape[0]):
            if (labr[z] == C.INTERNAL["MYO"]).any() and (labr[z] == C.INTERNAL["LV"]).any():
                imgs.append(norm[z]); labs.append(labr[z].astype(np.uint8)); pids.append(pid); keys.append(f"{key}_z{z}")
    if not imgs:
        print(f"{name}: no usable slices", flush=True)
        return None
    imgs, labs = np.stack(imgs), np.stack(labs)
    best = max(L.DIHEDRAL, key=lambda kf: float(
        lv_rv_direction(np.stack([L.dihedral(l, *kf) for l in labs[::max(1, len(labs) // 300)]])) @ ref_dir))
    imgs = np.stack([np.ascontiguousarray(L.dihedral(a, *best)) for a in imgs]).astype(np.float32)
    labs = np.stack([np.ascontiguousarray(L.dihedral(a, *best)) for a in labs])
    cos = float(lv_rv_direction(labs) @ ref_dir)
    L.save_json({"n_volumes": len(roles_log), "n_slices": len(imgs), "n_patients": len(set(pids)),
                 "dihedral": list(best), "cos_after": cos, "roles": roles_log}, os.path.join(OUT, f"ext_{name}.json"))
    np.savez_compressed(path, img=imgs, lab=labs, pid=np.array(pids), key=np.array(keys))
    print(f"{name}: {len(roles_log)} volumes, {len(imgs)} slices, {len(set(pids))} patients, "
          f"orientation {best}, cos {cos:.2f}", flush=True)
    return {"img": imgs, "lab": labs, "pid": np.array(pids), "key": np.array(keys)}


# ------------------------------------------------------------------ run
def done_keys():
    if not os.path.exists(ROWS):
        return set()
    with open(ROWS) as fh:
        return {(r["n"], r["arm"], r["seed"]) for r in csv.DictReader(fh)}


def append_rows(rows):
    new = not os.path.exists(ROWS)
    with open(ROWS, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=HEADER)
        if new:
            w.writeheader()
        w.writerows(rows)


def qa_figure(tr):
    global P_AUG
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(7)
    idx = rng.choice(len(tr["img"]), 4, replace=False)
    x, y = tr["img"][idx], tr["lab"][idx]
    means = tissue_means(x, y)
    fig, ax = plt.subplots(4, 4, figsize=(9, 9))
    for j, arm in enumerate(ARMS):
        p0, P_AUG = P_AUG, 1.0
        xa = augment(arm, x, y, means, np.random.default_rng(j))
        P_AUG = p0
        for i in range(4):
            ax[i, j].imshow(xa[i], cmap="gray", vmin=-1, vmax=1); ax[i, j].axis("off")
        ax[0, j].set_title(arm)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "augmentation_examples.png"), dpi=100)


def run():
    L.ensure(OUT)
    parts = load_data()
    train_ids = sorted(set(parts["train"]["pid"]))
    perm = np.random.default_rng(C.SPLIT_SEED + 6).permutation(train_ids)
    subsets = {"all": train_ids, 10: sorted(perm[:10].tolist())}
    plan = os.path.join(OUT, "plan.json")
    if not os.path.exists(plan):
        L.save_json({"written_utc": datetime.datetime.utcnow().isoformat(timespec="seconds"),
                     "script_sha256": L.sha256(os.path.abspath(__file__)), "doc": __doc__,
                     "subsets": {str(k): v for k, v in subsets.items()}}, plan)
    ref = lv_rv_direction(parts["train"]["lab"])
    tests = {"cmrx": parts["test"],
             "acdc": build_external("acdc", pairs_acdc(), ref),
             "motion": build_external("motion", pairs_motion(), ref)}
    tests = {k: v for k, v in tests.items() if v is not None}
    if "acdc" not in tests:
        raise SystemExit("ACDC (primary test set) could not be loaded; nothing trained.")
    qa_figure(parts["train"])
    dv = parts["dev"]
    for n in NS:
        m = np.isin(parts["train"]["pid"], subsets[n])
        img, lab = parts["train"]["img"][m], parts["train"]["lab"][m]
        done = done_keys()
        for seed in SEEDS:
            for arm in ARMS:
                if (str(n), arm, str(seed)) in done:
                    continue
                t0 = time.time()
                model, info = train_seg(img, lab, dv["img"], dv["lab"], seed, arm)
                rows = []
                for ds, te in tests.items():
                    pred = T.predict(model, te["img"])
                    rows += [{"dataset": ds, "n": n, "arm": arm, "seed": seed, "pid": pid, "key": key,
                              **L.dice_per_class(p, l)} for p, l, pid, key in zip(pred, te["lab"], te["pid"], te["key"])]
                append_rows(rows)
                summ = {ds: np.nanmean([r["macro"] for r in rows if r["dataset"] == ds]) for ds in tests}
                print(f"N={n} {arm} seed {seed}: dev {info['best_dev_macro']:.3f} | " +
                      " ".join(f"{k} {v:.3f}" for k, v in summ.items()) + f" | {(time.time() - t0) / 60:.1f} min",
                      flush=True)


# ------------------------------------------------------------------ analysis
def matrix(rows, ds, n, arm, metric="macro"):
    acc = {}
    for r in rows:
        if r["dataset"] == ds and r["n"] == str(n) and r["arm"] == arm:
            v = float(r[metric]) if r[metric] not in ("", "nan") else np.nan
            acc.setdefault(r["pid"], {}).setdefault(int(r["seed"]), []).append(v)
    pids = sorted(acc)
    return pids, np.array([[np.nanmean(acc[p].get(s, [np.nan])) for s in SEEDS] for p in pids])


def analyse():
    with open(ROWS) as fh:
        rows = list(csv.DictReader(fh))
    pairs = [("physics", "tissue_random"), ("physics", "none"), ("physics", "global"),
             ("tissue_random", "none"), ("global", "none")]
    R, prim = {}, {}
    for ds in ("acdc", "motion", "cmrx"):
        for n in NS:
            means = {}
            for arm in ARMS:
                _, m = matrix(rows, ds, n, arm)
                means[arm] = float(np.nanmean(m)) if m.size else np.nan
            R[f"{ds} N{n} means"] = means
            for a, b in pairs:
                pa, ma = matrix(rows, ds, n, a)
                pb, mb = matrix(rows, ds, n, b)
                if not pa or pa != pb:
                    continue
                diff = ma - mb
                mean, ci2, cip = L.two_level_bootstrap(diff)
                k = f"{ds} N{n}: {a} - {b}"
                R[k] = {"dataset": ds, "n": str(n), "a": a, "b": b, "mean_diff": mean, "ci95_two_level": ci2,
                        "ci95_patient": cip, "p_signflip": L.sign_flip_p(np.nanmean(diff, axis=1)),
                        "per_seed_mean_diff": np.nanmean(diff, axis=0).tolist(), "n_patients": len(pa)}
                if ds == "acdc" and n == "all" and (a, b) in pairs[:2]:
                    prim[k] = R[k]["p_signflip"]
    for k, p in L.holm(prim).items():
        R[k]["p_holm"] = p
        R[k]["primary_met"] = bool(p < 0.05 and R[k]["ci95_two_level"][0] > 0)
    L.save_json(R, os.path.join(OUT, "results.json"))
    lines = ["| Comparison | Difference | 95% two-level CI | p | Primary met |", "|---|---|---|---|---|"]
    for k, r in R.items():
        if k.endswith("means"):
            lines.append(f"| {k} | " + ", ".join(f"{a} {v:.4f}" for a, v in r.items()) + " | | | |")
            continue
        p = r.get("p_holm", r["p_signflip"])
        lines.append(f"| {k} | {r['mean_diff']:+.4f} | {r['ci95_two_level'][0]:+.4f} to "
                     f"{r['ci95_two_level'][1]:+.4f} | {p:.4f} | {r.get('primary_met', '')} |")
    with open(os.path.join(OUT, "results.md"), "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    if "--analyse-only" not in sys.argv:
        run()
    analyse()
