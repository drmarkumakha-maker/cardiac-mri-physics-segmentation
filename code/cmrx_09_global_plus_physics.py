"""Step 09 (follow-up, design fixed 18 Dec 2026 ~16:50 UTC before any result): idea 1.
Does physics-constrained contrast variation add anything ON TOP OF standard global intensity augmentation,
judged on a test set not used before?

- Training: CMRxRecon cine, all 74 training patients; dev 20 patients for checkpointing only. Segmenter,
  optimiser, updates, batch and flips exactly as steps 04/06/07.
- Arms (paired: same batches, flips and initial weights within a seed):
  global          step 07 'global' augmentation (p 0.5)
  global_physics  step 07 'physics' augmentation (p 0.5), then step 07 'global' augmentation (p 0.5)
  Augmentation code is imported unchanged from cmrx_07_contrast_aug.py.
- Seeds 42-46.
- Test (scored once, never used for selection or earlier today): the M&Ms held-out test set already in the
  user's Drive (MMS-heldout-test.zip; vendors A Siemens, B Philips, C GE, D Canon; ED and ES with masks).
  (Changed at 17:05 UTC BEFORE any training or result: the planned ACDC patients 101-150 could not be
  downloaded - the official server timed out - and the user chose M&Ms.) Same geometry, label-role
  detection and orientation matching as step 07, fixed before training.
  Secondary: CMRxRecon in-domain test (already used earlier; reported for completeness).
- PRIMARY (single test): M&Ms-test macro Dice (all vendors pooled, patient level), global_physics - global. Met if sign-flip p < 0.05 AND
  two-level 95% CI lower bound > 0. Secondary: per-class Dice, per-vendor Dice, in-domain test. All reported.
Resumable: finished (arm, seed) runs are skipped.
"""
import copy, csv, datetime, glob, io, json, os, sys, time, zipfile
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmrx_config as C
import cmrx_lib as L
import cmrx_torch as T
import cmrx_07_contrast_aug as M7
from cmrx_03_generate import load_data

ARMS = ["global", "global_physics"]
SEEDS = [42, 43, 44, 45, 46]
OUT = os.path.join(C.WORK, "global_plus_physics")
ROWS = os.path.join(OUT, "seg_results.csv")
HEADER = ["dataset", "arm", "seed", "pid", "key", "RV", "MYO", "LV", "macro"]
MMS_ZIP = "/content/drive/MyDrive/My Drive/CardiacVAE/MMS-heldout-test.zip"   # Drive file id 1Py9_E-zgMzTC2ELGlfASpFhupdV8FIkb
TEST_DIR = "/content/mms_test"


def get_mms():
    if glob.glob(os.path.join(TEST_DIR, "**", "*_gt.nii.gz"), recursive=True):
        return
    z = MMS_ZIP
    if not os.path.exists(z):
        raise SystemExit("MMS-heldout-test.zip not found in Drive; nothing trained.")
    print("using", z, L.sha256(z), flush=True)
    with zipfile.ZipFile(z) as zz:
        zz.extractall(TEST_DIR)


def pairs_mms():
    out = []
    for lp in sorted(glob.glob(os.path.join(TEST_DIR, "**", "Mask", "*_gt.nii.gz"), recursive=True)):
        ip = lp.replace(os.sep + "Mask" + os.sep, os.sep + "Image" + os.sep).replace("_gt.nii.gz", ".nii.gz")
        if os.path.exists(ip):
            b = os.path.basename(ip).replace(".nii.gz", "")
            vendor = [p for p in lp.split(os.sep) if p.startswith("Vendor_")]
            pid = f"{vendor[0] if vendor else 'V'}:{b.split('_')[0]}"
            out.append((pid, b, ip, lp))
    return out


def train_seg(img, lab, dev_img, dev_lab, seed, arm):
    T.deterministic(seed)
    model = T.UNet(1, 4, C.SEG_BASE, time=False).to(T.DEV)
    opt = torch.optim.Adam(model.parameters(), lr=C.SEG_LR)
    rng = np.random.default_rng(seed)
    arng = np.random.default_rng(seed + 100000)
    means = M7.tissue_means(img, lab)

    def dev_dice():
        pred = T.predict(model, dev_img)
        return float(np.nanmean([L.dice_per_class(p, r)["macro"] for p, r in zip(pred, dev_lab)]))

    best = (-1.0, 0, None)
    for step in range(1, C.SEG_UPDATES + 1):
        ir = rng.integers(0, len(img), C.SEG_BATCH)
        x, y = img[ir], lab[ir]
        fh, fv = rng.random(len(x)) < 0.5, rng.random(len(x)) < 0.5
        if arm == "global_physics":
            x = M7.augment("physics", x, y, means[ir], arng)
        x = M7.augment("global", x, y, means[ir], arng)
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


def run():
    L.ensure(OUT)
    plan = os.path.join(OUT, "plan.json")
    if not os.path.exists(plan):
        L.save_json({"written_utc": datetime.datetime.utcnow().isoformat(timespec="seconds"),
                     "script_sha256": L.sha256(os.path.abspath(__file__)),
                     "step07_sha256": L.sha256(M7.__file__), "doc": __doc__}, plan)
    get_mms()
    parts = load_data()
    M7.OUT = OUT                       # external arrays and their log are written here
    ref = M7.lv_rv_direction(parts["train"]["lab"])
    pairs = pairs_mms()
    # Deviation 2 (17:35 UTC): these preprocessed M&Ms files carry an affine whose canonical reorientation
    # moves the short-axis stack off axis 2 (axcodes L,I,P), which produced long-axis strips. Read them
    # along their stored axes instead (no canonical reorientation); everything else unchanged.
    orig = L.load_nifti
    L.load_nifti = lambda path, canonical=False: orig(path, canonical=False)
    try:
        ext = M7.build_external("mms_test", pairs, ref)
    finally:
        L.load_nifti = orig
    if ext is None or len(set(ext["pid"])) < 40:
        raise SystemExit("M&Ms test set did not load fully; nothing trained.")
    cover = float(np.mean([(l > 0).mean() for l in ext["lab"]]))
    per_vol = len(ext["img"]) / max(1, len(pairs))
    print(f"M&Ms check: {len(ext['img'])} slices, {per_vol:.1f} per volume, mean label coverage {cover:.3f}", flush=True)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 6, figsize=(15, 5))
    for a, i in zip(ax.ravel(), np.linspace(0, len(ext["img"]) - 1, 12).astype(int)):
        a.imshow(ext["img"][i], cmap="gray"); a.contour(ext["lab"][i], levels=[0.5, 1.5, 2.5], colors=["y", "r", "c"], linewidths=0.6)
        a.set_title(str(ext["key"][i]), fontsize=7); a.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "mms_loaded_slices.png"), dpi=80)
    if per_vol > 25 or cover < 0.03:
        raise SystemExit("M&Ms slices still look wrong (too many per volume or tiny masks); nothing trained.")
    tests = {"mms_test": ext, "cmrx": parts["test"]}
    tr, dv = parts["train"], parts["dev"]
    done = done_keys()
    for seed in SEEDS:
        for arm in ARMS:
            if (arm, str(seed)) in done:
                continue
            t0 = time.time()
            model, info = train_seg(tr["img"], tr["lab"], dv["img"], dv["lab"], seed, arm)
            rows = []
            for ds, te in tests.items():
                pred = T.predict(model, te["img"])
                rows += [{"dataset": ds, "arm": arm, "seed": seed, "pid": pid, "key": key, **L.dice_per_class(p, l)}
                         for p, l, pid, key in zip(pred, te["lab"], te["pid"], te["key"])]
            append_rows(rows)
            summ = {ds: np.nanmean([r["macro"] for r in rows if r["dataset"] == ds]) for ds in tests}
            print(f"{arm} seed {seed}: dev {info['best_dev_macro']:.3f} | " +
                  " ".join(f"{k} {v:.3f}" for k, v in summ.items()) + f" | {(time.time() - t0) / 60:.1f} min", flush=True)


def matrix(rows, ds, arm, metric):
    acc = {}
    for r in rows:
        if r["dataset"] == ds and r["arm"] == arm:
            v = float(r[metric]) if r[metric] not in ("", "nan") else np.nan
            acc.setdefault(r["pid"], {}).setdefault(int(r["seed"]), []).append(v)
    pids = sorted(acc)
    return pids, np.array([[np.nanmean(acc[p].get(s, [np.nan])) for s in SEEDS] for p in pids])


def analyse():
    with open(ROWS) as fh:
        rows = list(csv.DictReader(fh))
    R = {}
    vendors = sorted({r["pid"].split(":")[0] for r in rows if r["dataset"] == "mms_test"})
    rows = rows + [dict(r, dataset="mms_" + r["pid"].split(":")[0]) for r in rows if r["dataset"] == "mms_test"]
    for ds in ["mms_test", "cmrx"] + ["mms_" + v for v in vendors]:
        for metric in ("macro", "RV", "MYO", "LV"):
            pa, ma = matrix(rows, ds, "global_physics", metric)
            pb, mb = matrix(rows, ds, "global", metric)
            if not pa or pa != pb:
                continue
            diff = ma - mb
            mean, ci2, cip = L.two_level_bootstrap(diff)
            k = f"{ds} {metric}: global_physics - global"
            R[k] = {"mean_a": float(np.nanmean(ma)), "mean_b": float(np.nanmean(mb)), "mean_diff": mean,
                    "ci95_two_level": ci2, "ci95_patient": cip, "p_signflip": L.sign_flip_p(np.nanmean(diff, axis=1)),
                    "per_seed_mean_diff": np.nanmean(diff, axis=0).tolist(), "n_patients": len(pa)}
    k = "mms_test macro: global_physics - global"
    R[k]["primary_met"] = bool(R[k]["p_signflip"] < 0.05 and R[k]["ci95_two_level"][0] > 0)
    L.save_json(R, os.path.join(OUT, "results.json"))
    lines = ["| Comparison | global_physics | global | Difference | 95% two-level CI | p | Primary met |",
             "|---|---|---|---|---|---|---|"]
    for k, r in R.items():
        lines.append(f"| {k} | {r['mean_a']:.4f} | {r['mean_b']:.4f} | {r['mean_diff']:+.4f} | "
                     f"{r['ci95_two_level'][0]:+.4f} to {r['ci95_two_level'][1]:+.4f} | {r['p_signflip']:.4f} | "
                     f"{r.get('primary_met', '')} |")
    with open(os.path.join(OUT, "results.md"), "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    if "--analyse-only" not in sys.argv:
        run()
    analyse()
