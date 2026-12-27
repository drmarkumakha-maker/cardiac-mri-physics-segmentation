"""Step 10 (follow-up, design fixed 18 Dec 2026 ~22:30 UTC before any result was seen):
20% of the real MOLLI training patients plus 80% synthetic MOLLI images from a mask-conditioned diffusion
generator, with and without an inversion-recovery Bloch physics term.

Question (user, 22:12): with few real patients, does training a segmenter on 20% real + 80% synthetic MOLLI
images from a physics-informed generator beat training on the real images alone?

Data: CMRxRecon MOLLI (T1-mapping) slices prepared in step 08 (work/mapping_physics/mapping_slices.npz;
same patients and split as steps 01-09: train 74 / dev 20 / test 20). Each TI image normalised on its own
(1-99 percentile -> [-1, 1]).
- Real training patients: 20% of the 74 training patients = 15, drawn with a fixed permutation
  (seed SPLIT_SEED + 10) of the training patients that have labelled MOLLI slices. Generators AND
  segmenters see only these 15 patients' MOLLI images (every TI of every labelled slice).
- Physics: the MOLLI inversion-recovery solution of the Bloch equation (Look-Locker, 3 parameters),
  S(TI) = |A - B exp(-TI / T1*)|, fitted voxel by voxel in step 08 (molli_fits.npz; fits of training
  patients only). This is the Bloch-Torrey equation without its diffusion term, which is negligible for MOLLI.

Generators (mask- and TI-conditioned DDPM, the step 03 U-Net with one extra input channel holding the
normalised log TI; GEN settings unchanged: 3000 updates, batch 16, lr 1e-3, checkpoint by fixed-noise
dev loss on MOLLI dev images without physics):
  A_none    denoising loss only
  C_bloch   denoising loss + the step 03 physics term (PHYS_COEF, PHYS_SCALE, ALPHA_BAR_MIN, TAU unchanged),
            with one target per training image: eroded RV/MYO/LV means of the image synthesised from that
            slice's voxel fit at that image's TI, normalised like a real image.
  Within a seed both generators share batches, timesteps and noise.
Synthetic bank per generator: for every training mask, 9 DDIM draws (50 steps, eta 0), each at a TI drawn
log-uniformly between the smallest and largest real TI of the 15 patients; TIs and noise identical
between A_none and C_bloch within a seed.

Segmenters (step 04/06 settings: U-Net base 32, 3000 updates, batch 16, lr 3e-4, flips; checkpoint by MOLLI
dev macro Dice on real dev images):
  real_only        16 real images per batch
  real+A_none      3 real + 13 synthetic per batch (80% synthetic) from A_none's bank
  real+C_bloch     3 real + 13 synthetic per batch from C_bloch's bank
Seeds 42-46, run in that order; each seed trains A_none, C_bloch, both banks, then the three segmenters.

Test: MOLLI images (all TIs) of the 20 test patients, scored once per segmenter, never used for selection.
PRIMARY: real+C_bloch - real_only, patient-level macro Dice (mean over a patient's images, then seeds).
  Met if sign-flip p < 0.05 AND two-level (patients x seeds) 95% CI lower bound > 0.
Secondary (all reported): real+C_bloch - real+A_none; real+A_none - real_only; per-class Dice;
  generation checks on the banks: (i) frozen-scorer Dice (a segmenter trained once on all 74 training
  patients' real MOLLI images, seed SCORER_SEED) of each generated image against its conditioning mask,
  C - A; (ii) contrast error, mean |generated region mean - Bloch target| at the drawn TI, C - A
  (manipulation check: the physics term should lower it).
Budget rule (user: up to 1.5 h A100): if the time is used up, the run stops after the seed in progress;
only complete seeds are analysed and the number analysed is reported.
Resumable: finished generators, banks and segmenters are skipped.
"""
import copy, csv, datetime, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmrx_config as C
import cmrx_lib as L
import cmrx_torch as T

FRACTION = 0.20
SEEDS = [42, 43, 44, 45, 46]
GEN_ARMS = ["A_none", "C_bloch"]
SEG_ARMS = ["real_only", "real+A_none", "real+C_bloch"]
SYN_FRAC = 0.8
DRAWS_PER_MASK = 9
BUDGET_MIN = float(os.environ.get("CMRX10_BUDGET_MIN", "90"))
SRC = os.path.join(C.WORK, "mapping_physics")
OUT = os.path.join(C.WORK, "molli_lowreal_synth")
ROWS = os.path.join(OUT, "seg_results.csv")
GROWS = os.path.join(OUT, "gen_checks.csv")
HEADER = ["arm", "seed", "pid", "key", "RV", "MYO", "LV", "macro"]
LOG_TI_LO, LOG_TI_HI = np.log(30.0), np.log(5000.0)


def norm_img(a):
    lo, hi = np.percentile(a, C.NORM_PERCENTILES)
    return (np.clip((a - lo) / max(hi - lo, 1e-8), 0, 1) * 2 - 1).astype(np.float32)


def ti_code(ti):
    return ((np.log(np.asarray(ti, np.float64)) - LOG_TI_LO) / (LOG_TI_HI - LOG_TI_LO) * 2 - 1).astype(np.float32)


def synth(A, B, T1s, ti):
    return np.abs(A - B * np.exp(-ti / np.maximum(T1s, 1e-3))).astype(np.float32)


def region_means01(img, emask):
    """img (H,W) in [-1,1]; emask (3,H,W) -> (3,) means in [0,1], NaN if < MIN_REGION_PIXELS."""
    u = (img + 1) / 2
    out = np.full(3, np.nan, np.float32)
    for j in range(3):
        m = emask[j] > 0
        if m.sum() >= C.MIN_REGION_PIXELS:
            out[j] = u[m].mean()
    return out


def flat(slices, idxs):
    img, lab, pid, key, ti, src = [], [], [], [], [], []
    for si in idxs:
        s = slices[si]
        for w in range(len(s["raw"])):
            img.append(norm_img(s["raw"][w])); lab.append(s["lab"]); pid.append(s["pid"])
            key.append(f"z{s['z']}_w{w}"); ti.append(float(s["times"][w])); src.append((si, w))
    return {"img": np.stack(img), "lab": np.stack(lab), "pid": np.array(pid), "key": np.array(key),
            "ti": np.array(ti, np.float32), "src": src}


# ------------------------------------------------------------------ TI-conditioned generator
def train_generator(img, lab, ti, emask, targets, dev, seed, use_phys):
    T.deterministic(seed)
    model = T.UNet(1 + 4 + 1, 1, C.GEN_BASE, time=True).to(T.DEV)
    opt = torch.optim.Adam(model.parameters(), lr=C.GEN_LR)
    sch = T.Schedule()
    X, M = torch.as_tensor(img[:, None]).float(), T.onehot(lab)
    TI = torch.as_tensor(ti_code(ti))
    E = torch.as_tensor(emask)
    TG = torch.as_tensor(np.nan_to_num(targets, nan=0.0)[:, None, :]).float()   # (N,1,3)
    TM = torch.ones((len(X), 1))
    idx, ts, nseed = T.make_batch_stream(len(X), C.GEN_UPDATES, C.GEN_BATCH, seed)
    g = torch.Generator().manual_seed(C.FIXED_NOISE_SEED)
    dX, dM, dTI = torch.as_tensor(dev["img"][:, None]).float(), T.onehot(dev["lab"]), torch.as_tensor(ti_code(dev["ti"]))
    d_t = torch.randint(0, C.T_STEPS, (len(dX),), generator=g)
    d_n = torch.randn(dX.shape, generator=g)

    def cond(x, m, tc):
        return torch.cat([x, m, tc[:, None, None, None].expand(-1, 1, *x.shape[-2:])], 1)

    @torch.no_grad()
    def dev_loss():
        model.eval(); tot = 0.0
        for s in range(0, len(dX), 64):
            x, m, tc = dX[s:s + 64].to(T.DEV), dM[s:s + 64].to(T.DEV), dTI[s:s + 64].to(T.DEV)
            t, n = d_t[s:s + 64].to(T.DEV), d_n[s:s + 64].to(T.DEV)
            ab = sch.abar[t][:, None, None, None]
            tot += F.mse_loss(model(cond(ab.sqrt() * x + (1 - ab).sqrt() * n, m, tc), t), n, reduction="sum").item()
        model.train()
        return tot / dX.numel()

    best = (dev_loss(), 0, copy.deepcopy(model.state_dict()))
    hist = []
    for step in range(1, C.GEN_UPDATES + 1):
        b = torch.as_tensor(idx[step - 1])
        x, m, tc = X[b].to(T.DEV), M[b].to(T.DEV), TI[b].to(T.DEV)
        t = torch.as_tensor(ts[step - 1]).to(T.DEV)
        n = torch.randn(x.shape, generator=torch.Generator().manual_seed(int(nseed[step - 1]))).to(T.DEV)
        ab = sch.abar[t]
        xt = ab.sqrt()[:, None, None, None] * x + (1 - ab).sqrt()[:, None, None, None] * n
        eps = model(cond(xt, m, tc), t)
        l_den = F.mse_loss(eps, n)
        loss, n_el = l_den, 0
        if use_phys:
            x0 = (xt - (1 - ab).sqrt()[:, None, None, None] * eps) / ab.sqrt()[:, None, None, None]
            l_phys, n_el = T.physics_loss(x0, E[b].to(T.DEV), ab, TG[b].to(T.DEV), TM[b].to(T.DEV))
            loss = l_den + C.PHYS_COEF * l_phys / C.PHYS_SCALE ** 2
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % C.GEN_EVAL_EVERY == 0 or step == C.GEN_UPDATES:
            dl = dev_loss()
            hist.append({"step": step, "dev_loss": dl, "train_den": l_den.item(), "eligible_frac": n_el / C.GEN_BATCH})
            if dl < best[0]:
                best = (dl, step, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    return model, {"best_step": best[1], "best_dev_loss": best[0], "history": hist}


@torch.no_grad()
def ddim_sample(model, lab, ti, draw_seed, batch=64):
    model.eval()
    sch = T.Schedule()
    steps = torch.linspace(C.T_STEPS - 1, 0, C.DDIM_STEPS).long().tolist()
    g = torch.Generator().manual_seed(draw_seed)
    M, TC = T.onehot(lab), torch.as_tensor(ti_code(ti))
    noise = torch.randn((len(M), 1) + tuple(lab.shape[1:]), generator=g)
    out = []
    for s in range(0, len(M), batch):
        m, tc, x = M[s:s + batch].to(T.DEV), TC[s:s + batch].to(T.DEV), noise[s:s + batch].to(T.DEV)
        tmap = tc[:, None, None, None].expand(-1, 1, *x.shape[-2:])
        for i, t in enumerate(steps):
            tt = torch.full((len(x),), t, device=T.DEV, dtype=torch.long)
            ab = sch.abar[t]
            eps = model(torch.cat([x, m, tmap], 1), tt)
            x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
            ab_prev = sch.abar[steps[i + 1]] if i + 1 < len(steps) else torch.tensor(1.0, device=T.DEV)
            eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
            x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
        out.append(x[:, 0].clamp(-1, 1).cpu().numpy())
    model.train()
    return np.concatenate(out).astype(np.float32)


# ------------------------------------------------------------------ bookkeeping
def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return list(csv.DictReader(fh))


def append(path, rows, header):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        if new:
            w.writeheader()
        w.writerows(rows)


def subset_patients(train_sl):
    pids = sorted({s["pid"] for s in train_sl})
    n = int(round(FRACTION * 74))
    return sorted(np.random.default_rng(C.SPLIT_SEED + 10).permutation(pids)[:n].tolist()), len(pids)


def qa_figure(sub_lab, banks, tis, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pick = np.linspace(0, len(sub_lab) - 1, 3).astype(int)
    fig, ax = plt.subplots(3, 1 + 2 * 3, figsize=(15, 6.5))
    for r, i in enumerate(pick):
        ax[r, 0].imshow(sub_lab[i], cmap="viridis", vmin=0, vmax=3); ax[r, 0].set_title("mask", fontsize=8)
        for j in range(3):
            for k, arm in enumerate(GEN_ARMS):
                a = ax[r, 1 + 2 * j + k]
                a.imshow(banks[arm][j][i], cmap="gray", vmin=-1, vmax=1)
                a.set_title(f"{arm} TI {tis[j][i]:.0f}", fontsize=8)
        for a in ax[r]:
            a.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


# ------------------------------------------------------------------ run
def run():
    t_start = time.time()
    L.ensure(OUT)
    split = L.load_json(os.path.join(C.WORK, "split.json"))
    d = np.load(os.path.join(SRC, "mapping_slices.npz"), allow_pickle=True)
    t1sl = list(d["T1map"])
    train_p, dev_p, test_p = set(split["train"]), set(split["dev"]), set(split["test"])
    train_sl = [s for s in t1sl if s["pid"] in train_p]          # same order as molli_fits.npz
    fits = np.load(os.path.join(SRC, "molli_fits.npz"))["fits"]
    assert len(fits) == len(train_sl), (len(fits), len(train_sl))
    sub_p, n_avail = subset_patients(train_sl)
    sub_idx = [i for i, s in enumerate(train_sl) if s["pid"] in sub_p]
    tr = flat(train_sl, sub_idx)
    dev = flat(t1sl, [i for i, s in enumerate(t1sl) if s["pid"] in dev_p])
    test = flat(t1sl, [i for i, s in enumerate(t1sl) if s["pid"] in test_p])
    allreal = flat(train_sl, range(len(train_sl)))
    emask = T.eroded_masks(tr["lab"])
    targets = np.stack([region_means01(norm_img(synth(*fits[si], tr["ti"][k])), emask[k])
                        for k, (si, w) in enumerate(tr["src"])])
    ti_lo, ti_hi = float(tr["ti"].min()), float(tr["ti"].max())
    plan = os.path.join(OUT, "plan.json")
    if not os.path.exists(plan):
        L.save_json({"written_utc": datetime.datetime.utcnow().isoformat(timespec="seconds"),
                     "script_sha256": L.sha256(os.path.abspath(__file__)), "doc": __doc__,
                     "subset_patients": sub_p, "n_training_patients_with_molli": n_avail,
                     "n_subset_slices": len(sub_idx), "n_subset_images": len(tr["img"]),
                     "ti_range_ms": [ti_lo, ti_hi], "n_dev_images": len(dev["img"]),
                     "n_test_images": len(test["img"]), "n_test_patients": len(set(test["pid"]))}, plan)
    print(f"subset {len(sub_p)} of {n_avail} patients: {len(sub_idx)} slices, {len(tr['img'])} images; "
          f"TI {ti_lo:.0f}-{ti_hi:.0f} ms; dev {len(dev['img'])}; test {len(test['img'])} images "
          f"({len(set(test['pid']))} patients)", flush=True)

    # frozen scorer for generation checks: all 74 training patients' real MOLLI, trained before any generator
    sp = os.path.join(OUT, "scorer.pt")
    scorer = T.UNet(1, 4, C.SEG_BASE, time=False).to(T.DEV)
    if os.path.exists(sp):
        scorer.load_state_dict(torch.load(sp, map_location=T.DEV))
    else:
        C.SYNTH_FRACTION = 0.5
        scorer, info = T.train_segmenter(allreal["img"], allreal["lab"], None, None, dev["img"], dev["lab"],
                                         C.SCORER_SEED, L.dice_per_class, lambda h: None)
        torch.save(scorer.state_dict(), sp)
        L.save_json(info, os.path.join(OUT, "scorer_log.json"))
        print(f"scorer: dev {info['best_dev_macro']:.3f}", flush=True)

    sub_lab = np.stack([train_sl[si]["lab"] for si in sub_idx])
    sub_em = T.eroded_masks(sub_lab)
    seg_done = {(r["arm"], r["seed"]) for r in read_rows(ROWS)}
    for seed in SEEDS:
        if (time.time() - t_start) / 60 > BUDGET_MIN:
            print(f"budget of {BUDGET_MIN:.0f} min used: stopping before seed {seed}", flush=True)
            break
        rng = np.random.default_rng(seed + 5000)
        bank_ti = [np.exp(rng.uniform(np.log(ti_lo), np.log(ti_hi), len(sub_idx))).astype(np.float32)
                   for _ in range(DRAWS_PER_MASK)]
        banks = {}
        for arm in GEN_ARMS:
            bd = os.path.join(OUT, f"{arm}_s{seed}")
            bp = os.path.join(bd, "bank.npz")
            if os.path.exists(bp):
                banks[arm] = np.load(bp)["img"].astype(np.float32)
                continue
            L.ensure(bd)
            t0 = time.time()
            model, info = train_generator(tr["img"], tr["lab"], tr["ti"], emask, targets, dev, seed, arm == "C_bloch")
            imgs = np.stack([ddim_sample(model, sub_lab, bank_ti[j], seed * 100 + j) for j in range(DRAWS_PER_MASK)])
            np.savez_compressed(bp, img=imgs.astype(np.float16), ti=np.stack(bank_ti), lab=sub_lab)
            banks[arm] = imgs
            info.update({"arm": arm, "seed": seed, "minutes": (time.time() - t0) / 60})
            L.save_json(info, os.path.join(bd, "log.json"))
            # generation checks
            pred = T.predict(scorer, imgs.reshape(-1, *imgs.shape[2:]))
            rows = []
            for j in range(DRAWS_PER_MASK):
                for k, si in enumerate(sub_idx):
                    q = j * len(sub_idx) + k
                    dc = L.dice_per_class(pred[q], sub_lab[k])
                    tgt = region_means01(norm_img(synth(*fits[si], bank_ti[j][k])), sub_em[k])
                    got = region_means01(imgs[j, k], sub_em[k])
                    rows.append({"arm": arm, "seed": seed, "pid": train_sl[si]["pid"], "key": f"z{train_sl[si]['z']}_d{j}",
                                 "ti": float(bank_ti[j][k]), "scorer_macro": dc["macro"],
                                 "scorer_RV": dc["RV"], "scorer_MYO": dc["MYO"], "scorer_LV": dc["LV"],
                                 "contrast_err": float(np.nanmean(np.abs(got - tgt)))})
            append(GROWS, rows, list(rows[0].keys()))
            print(f"gen {arm} seed {seed}: best step {info['best_step']}, scorer Dice "
                  f"{np.nanmean([r['scorer_macro'] for r in rows]):.3f}, contrast err "
                  f"{np.nanmean([r['contrast_err'] for r in rows]):.3f}, {info['minutes']:.1f} min", flush=True)
        if seed == SEEDS[0] and not os.path.exists(os.path.join(OUT, "bank_examples.png")):
            qa_figure(sub_lab, banks, bank_ti, os.path.join(OUT, "bank_examples.png"))
        for arm in SEG_ARMS:
            if (arm, str(seed)) in seg_done:
                continue
            t0 = time.time()
            si = sl = None
            C.SYNTH_FRACTION = 0.5
            if arm != "real_only":
                b = banks[arm.split("+", 1)[1]]
                si = b.reshape(-1, *b.shape[2:]).astype(np.float32)
                sl = np.concatenate([sub_lab] * b.shape[0])
                C.SYNTH_FRACTION = SYN_FRAC
            model, info = T.train_segmenter(tr["img"], tr["lab"], si, sl, dev["img"], dev["lab"],
                                            seed, L.dice_per_class, lambda h: None)
            pred = T.predict(model, test["img"])
            rows = [{"arm": arm, "seed": seed, "pid": p, "key": k, **L.dice_per_class(q, l)}
                    for q, l, p, k in zip(pred, test["lab"], test["pid"], test["key"])]
            append(ROWS, rows, HEADER)
            print(f"seg {arm} seed {seed}: dev {info['best_dev_macro']:.3f}, test "
                  f"{np.nanmean([r['macro'] for r in rows]):.3f}, {(time.time() - t0) / 60:.1f} min", flush=True)
        print(f"seed {seed} done at {(time.time() - t_start) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------ analysis
def matrix(rows, arm, seeds, col="macro"):
    acc = {}
    for r in rows:
        if r["arm"] == arm and int(r["seed"]) in seeds:
            v = float(r[col]) if r[col] not in ("", "nan") else np.nan
            acc.setdefault(r["pid"], {}).setdefault(int(r["seed"]), []).append(v)
    pids = sorted(acc)
    return pids, np.array([[np.nanmean(acc[p].get(s, [np.nan])) for s in seeds] for p in pids])


def compare(rows, a, b, seeds, col="macro"):
    pa, ma = matrix(rows, a, seeds, col)
    pb, mb = matrix(rows, b, seeds, col)
    assert pa == pb
    diff = ma - mb
    mean, ci2, cip = L.two_level_bootstrap(diff)
    return {"a": a, "b": b, "measure": col, "mean_a": float(np.nanmean(ma)), "mean_b": float(np.nanmean(mb)),
            "mean_diff": mean, "ci95_two_level": ci2, "ci95_patient": cip,
            "p_signflip": L.sign_flip_p(np.nanmean(diff, axis=1)),
            "per_seed_mean_diff": np.nanmean(diff, axis=0).tolist(), "n_patients": len(pa)}


def analyse():
    rows, grows = read_rows(ROWS), read_rows(GROWS)
    seeds = [s for s in SEEDS if all(any(r["arm"] == a and int(r["seed"]) == s for r in rows) for a in SEG_ARMS)]
    R = {"seeds_analysed": seeds}
    R["primary"] = compare(rows, "real+C_bloch", "real_only", seeds)
    R["primary"]["primary_met"] = bool(R["primary"]["p_signflip"] < 0.05 and R["primary"]["ci95_two_level"][0] > 0)
    R["physics_vs_plain_synthetic"] = compare(rows, "real+C_bloch", "real+A_none", seeds)
    R["plain_synthetic_vs_real"] = compare(rows, "real+A_none", "real_only", seeds)
    for c in ("RV", "MYO", "LV"):
        R[f"class_{c}: real+C_bloch - real_only"] = compare(rows, "real+C_bloch", "real_only", seeds, c)
    R["generation: scorer Dice C - A"] = compare(grows, "C_bloch", "A_none", seeds, "scorer_macro")
    R["generation: contrast error C - A"] = compare(grows, "C_bloch", "A_none", seeds, "contrast_err")
    L.save_json(R, os.path.join(OUT, "results.json"))
    lines = [f"Seeds analysed: {seeds}", "",
             "| Comparison | Mean a | Mean b | Difference | 95% two-level CI | p |", "|---|---|---|---|---|---|"]
    for k, r in R.items():
        if isinstance(r, dict):
            lines.append(f"| {k} ({r['a']} - {r['b']}, {r['measure']}) | {r['mean_a']:.4f} | {r['mean_b']:.4f} | "
                         f"{r['mean_diff']:+.4f} | {r['ci95_two_level'][0]:+.4f} to {r['ci95_two_level'][1]:+.4f} | "
                         f"{r['p_signflip']:.4f} |")
    lines.append(f"\nPrimary met: {R['primary']['primary_met']}")
    with open(os.path.join(OUT, "results.md"), "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    if "--analyse-only" not in sys.argv:
        run()
    analyse()
