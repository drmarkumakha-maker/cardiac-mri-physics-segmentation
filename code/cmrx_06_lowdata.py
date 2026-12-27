"""Step 06 (follow-up, fixed 18 Dec 2026 before any result was seen): does physics help when real data are scarce?

Design (also written to work/lowdata/plan.json on first run, before any training):
- Real training patients: N = 10 and N = 20, nested, drawn from the 74 training patients with
  a fixed permutation (seed SPLIT_SEED + 6). Generators AND segmenters see only those N patients.
- Generators: A_none and C_measured, seeds 42/43/44, unchanged settings (3000 updates, dev-loss checkpoint).
  Synthetic bank: 2 DDIM draws (1701, 1702) per subset training mask.
- Segmenters: real_only, real+A_none, real+C_measured, seeds 42/43/44, unchanged settings (50% synthetic per batch).
- Test: the same 20 test patients, scored once per segmenter.
- Primary, per N: real+C_measured - real_only, test macro Dice. Met if Holm-adjusted (over the two N)
  sign-flip p < 0.05 AND two-level 95% CI lower bound > 0.
- Secondary: real+C_measured - real+A_none (is it the physics, or any synthetic data?);
  real+A_none - real_only.
- Every N and every comparison is reported, whatever the result.
Resumable: finished generators and segmenters are skipped.
"""
import csv, datetime, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmrx_config as C
import cmrx_lib as L
import cmrx_torch as T
from cmrx_03_generate import load_data, build_targets

NS = [10, 20]
SEEDS = [42, 43, 44]
GEN_ARMS = ["A_none", "C_measured"]
SEG_ARMS = ["real_only", "real+A_none", "real+C_measured"]
OUT = os.path.join(C.WORK, "lowdata")
ROWS = os.path.join(OUT, "seg_results.csv")
HEADER = ["n", "arm", "seed", "pid", "key", "RV", "MYO", "LV", "macro"]


def subset_ids(train_ids):
    perm = np.random.default_rng(C.SPLIT_SEED + 6).permutation(sorted(train_ids))
    return {n: sorted(perm[:n].tolist()) for n in NS}


def take(part, ids):
    m = np.isin(part["pid"], ids)
    return {k: v[m] for k, v in part.items()}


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


def write_plan(subsets):
    p = os.path.join(OUT, "plan.json")
    if os.path.exists(p):
        return
    L.save_json({"written_utc": datetime.datetime.utcnow().isoformat(timespec="seconds"),
                 "script_sha256": L.sha256(os.path.abspath(__file__)),
                 "doc": __doc__, "subsets": subsets}, p)


def run():
    parts = load_data()
    with open(os.path.join(C.WORK, "tissue_params.csv")) as fh:
        params = {r["pid"]: L.subject_params(r) for r in csv.DictReader(fh)}
    train_ids = sorted(set(parts["train"]["pid"]))
    subsets = subset_ids(train_ids)
    L.ensure(OUT)
    write_plan(subsets)
    dv, te = parts["dev"], parts["test"]
    for n in NS:
        tr = take(parts["train"], subsets[n])
        print(f"N={n}: {len(tr['img'])} training slices", flush=True)
        emask = T.eroded_masks(tr["lab"])
        for seed in SEEDS:
            for arm in GEN_ARMS:
                d = os.path.join(OUT, f"n{n}", f"{arm}_s{seed}")
                if os.path.exists(os.path.join(d, "bank_train.npz")):
                    print("skip gen", n, arm, seed); continue
                L.ensure(d)
                t0 = time.time()
                tg, tm = build_targets(arm, list(tr["pid"]), params, train_ids)
                model, info = T.train_generator(tr["img"], tr["lab"], emask, tg, tm, dv["img"], dv["lab"],
                                                seed, arm != "A_none", lambda h: None)
                draws = [T.ddim_sample(model, tr["lab"], ds) for ds in C.DRAW_SEEDS]
                np.savez_compressed(os.path.join(d, "bank_train.npz"), img=np.stack(draws).astype(np.float16),
                                    lab=tr["lab"], pid=tr["pid"])
                info.update({"n": n, "arm": arm, "seed": seed, "minutes": (time.time() - t0) / 60})
                L.save_json(info, os.path.join(d, "log.json"))
                print(f"N={n} gen {arm} seed {seed}: best step {info['best_step']}, {info['minutes']:.1f} min", flush=True)
        done = done_keys()
        for seed in SEEDS:
            for arm in SEG_ARMS:
                if (str(n), arm, str(seed)) in done:
                    continue
                t0 = time.time()
                si = sl = None
                if arm != "real_only":
                    b = np.load(os.path.join(OUT, f"n{n}", f"{arm.split('+', 1)[1]}_s{seed}", "bank_train.npz"))
                    si = b["img"].astype(np.float32).reshape(-1, *b["img"].shape[2:])
                    sl = np.concatenate([b["lab"]] * b["img"].shape[0])
                model, info = T.train_segmenter(tr["img"], tr["lab"], si, sl, dv["img"], dv["lab"],
                                                seed, L.dice_per_class, lambda h: None)
                pred = T.predict(model, te["img"])
                append_rows([{"n": n, "arm": arm, "seed": seed, "pid": pid, "key": key, **L.dice_per_class(p, l)}
                             for p, l, pid, key in zip(pred, te["lab"], te["pid"], te["key"])])
                print(f"N={n} seg {arm} seed {seed}: dev {info['best_dev_macro']:.3f}, {(time.time() - t0) / 60:.1f} min",
                      flush=True)


def matrix(rows, n, arm):
    acc = {}
    for r in rows:
        if r["n"] == str(n) and r["arm"] == arm:
            v = float(r["macro"]) if r["macro"] not in ("", "nan") else np.nan
            acc.setdefault(r["pid"], {}).setdefault(int(r["seed"]), []).append(v)
    pids = sorted(acc)
    return pids, np.array([[np.nanmean(acc[p].get(s, [np.nan])) for s in SEEDS] for p in pids])


def analyse():
    with open(ROWS) as fh:
        rows = list(csv.DictReader(fh))
    R, prim = {}, {}
    for n in NS:
        for a, b in (("real+C_measured", "real_only"), ("real+C_measured", "real+A_none"), ("real+A_none", "real_only")):
            pa, ma = matrix(rows, n, a)
            pb, mb = matrix(rows, n, b)
            if not pa or pa != pb:
                continue
            diff = ma - mb
            mean, ci2, cip = L.two_level_bootstrap(diff)
            k = f"N{n}: {a} - {b}"
            R[k] = {"n": n, "a": a, "b": b, "mean_a": float(np.nanmean(ma)), "mean_b": float(np.nanmean(mb)),
                    "mean_diff": mean, "ci95_two_level": ci2, "ci95_patient": cip,
                    "p_signflip": L.sign_flip_p(np.nanmean(diff, axis=1)),
                    "per_seed_mean_diff": np.nanmean(diff, axis=0).tolist()}
            if b == "real_only" and a == "real+C_measured":
                prim[k] = R[k]["p_signflip"]
    adj = L.holm(prim)
    for k, p in adj.items():
        R[k]["p_holm"] = p
        R[k]["primary_met"] = bool(p < 0.05 and R[k]["ci95_two_level"][0] > 0)
    L.save_json(R, os.path.join(OUT, "results.json"))
    lines = ["| Comparison | Mean a | Mean b | Difference | 95% two-level CI | p | Primary met |",
             "|---|---|---|---|---|---|---|"]
    for k, r in R.items():
        p = r.get("p_holm", r["p_signflip"])
        lines.append(f"| {k} | {r['mean_a']:.4f} | {r['mean_b']:.4f} | {r['mean_diff']:+.4f} | "
                     f"{r['ci95_two_level'][0]:+.4f} to {r['ci95_two_level'][1]:+.4f} | {p:.4f} | {r.get('primary_met', '')} |")
    with open(os.path.join(OUT, "results.md"), "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    run()
    analyse()
