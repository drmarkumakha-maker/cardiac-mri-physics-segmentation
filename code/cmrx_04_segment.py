"""Step 04: (a) score generated test images with the frozen scorer and measure contrast fidelity;
(b) train utility segmenters (real only, real + bank A-D) and evaluate them on real test images.
Resumable. Outputs: gen_results.csv, seg_results.csv, seg/<arm>_s<seed>.json
"""
import csv, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmrx_config as C
import cmrx_lib as L
import cmrx_torch as T
from cmrx_03_generate import load_data


def append_rows(path, rows, header):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        if new:
            w.writeheader()
        w.writerows(rows)


def done_keys(path, cols):
    if not os.path.exists(path):
        return set()
    with open(path) as fh:
        return {tuple(r[c] for c in cols) for r in csv.DictReader(fh)}


def myo_lv_ratio(img, lab):
    m = L.region_means((img + 1) / 2, lab)
    return m["MYO"] / m["LV"] if np.isfinite(m["MYO"]) and np.isfinite(m["LV"]) and m["LV"] > 0 else np.nan


def score_generators(parts):
    te = parts["test"]
    scorer = T.UNet(1, 4, C.SEG_BASE, time=False).to(T.DEV)
    scorer.load_state_dict(torch.load(os.path.join(C.WORK, "models", "scorer.pt"), map_location=T.DEV))
    real_ratio = np.array([myo_lv_ratio(i, l) for i, l in zip(te["img"], te["lab"])])
    path = os.path.join(C.WORK, "gen_results.csv")
    header = ["arm", "seed", "draw", "pid", "key", "RV", "MYO", "LV", "macro", "contrast_err"]
    done = done_keys(path, ["arm", "seed"])
    for seed in C.GEN_SEEDS:
        for arm in C.GEN_ARMS:
            if (arm, str(seed)) in done:
                continue
            b = np.load(os.path.join(C.WORK, "gen", f"{arm}_s{seed}", "bank_test.npz"))
            rows = []
            for d, ds in enumerate(b["draw_seeds"]):
                imgs = b["img"][d].astype(np.float32)
                pred = T.predict(scorer, imgs)
                for i, (p, l) in enumerate(zip(pred, b["lab"])):
                    dc = L.dice_per_class(p, l)
                    r = myo_lv_ratio(imgs[i], l)
                    err = abs(np.log(r / real_ratio[i])) if np.isfinite(r) and np.isfinite(real_ratio[i]) and r > 0 else np.nan
                    rows.append({"arm": arm, "seed": seed, "draw": int(ds), "pid": b["pid"][i], "key": b["key"][i],
                                 **{k: dc[k] for k in ("RV", "MYO", "LV", "macro")}, "contrast_err": err})
            append_rows(path, rows, header)
            print("scored", arm, seed)


def train_utility(parts):
    tr, dv, te = parts["train"], parts["dev"], parts["test"]
    path = os.path.join(C.WORK, "seg_results.csv")
    header = ["arm", "seed", "pid", "key", "RV", "MYO", "LV", "macro"]
    done = done_keys(path, ["arm", "seed"])
    L.ensure(os.path.join(C.WORK, "seg"))
    for seed in C.SEG_SEEDS:
        for arm in C.SEG_ARMS:
            if (arm, str(seed)) in done:
                continue
            syn_img = syn_lab = None
            if arm != "real_only":
                b = np.load(os.path.join(C.WORK, "gen", f"{arm.split('+', 1)[1]}_s{seed}", "bank_train.npz"))
                syn_img = b["img"].astype(np.float32).reshape(-1, *b["img"].shape[2:])
                syn_lab = np.concatenate([b["lab"]] * b["img"].shape[0])
            hist = []
            model, info = T.train_segmenter(tr["img"], tr["lab"], syn_img, syn_lab, dv["img"], dv["lab"],
                                            seed, L.dice_per_class, hist.append)
            pred = T.predict(model, te["img"])
            rows = [{"arm": arm, "seed": seed, "pid": pid, "key": key,
                     **{k: v for k, v in L.dice_per_class(p, l).items()}}
                    for p, l, pid, key in zip(pred, te["lab"], te["pid"], te["key"])]
            append_rows(path, rows, header)
            L.save_json({**info, "history": hist}, os.path.join(C.WORK, "seg", f"{arm}_s{seed}.json"))
            print(f"{arm} seed {seed}: dev {info['best_dev_macro']:.3f} at step {info['best_step']}")


def main():
    L.check_frozen()
    parts = load_data()
    score_generators(parts)
    train_utility(parts)


if __name__ == "__main__":
    main()
