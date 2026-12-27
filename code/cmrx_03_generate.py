"""Step 03: frozen scorer, then generator arms A-E x seeds, then synthetic banks.
Resumable: finished runs are skipped.

Outputs: models/scorer.pt, gen/<arm>_s<seed>/{model.pt,log.json,bank_train.npz,bank_test.npz}
"""
import csv, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmrx_config as C
import cmrx_lib as L
import cmrx_torch as T


def load_data():
    d = np.load(os.path.join(C.WORK, "cine_slices.npz"))
    parts = {}
    for s in ("train", "dev", "test"):
        m = d["split"] == s
        parts[s] = {k: d[k][m] for k in ("img", "lab", "pid", "key")}
    return parts


def build_targets(arm, pids, params, train_ids):
    if arm == "A_none":
        return None, None
    if arm == "B_assumed":
        tb = L.expand_targets(L.assumed_vectors())
        t = np.broadcast_to(tb, (len(pids),) + tb.shape).copy()
        return t, np.ones(t.shape[:2], np.float32)
    der = L.derangement(train_ids, C.SHUFFLE_SEED)
    cache = {}
    for p in set(pids):
        src = params[der[p]] if arm == "D_shuffled" else params[p]
        if arm == "E_wrong_tissue":
            src = L.wrong_tissue(src)
        cache[p] = L.expand_targets(L.tissue_vector(src, C.CINE_TR_MS, C.CINE_TE_MS, C.CINE_FLIP_DEG)[None])
    t = np.stack([cache[p] for p in pids])
    return t, np.ones(t.shape[:2], np.float32)


def main():
    L.check_frozen()
    if C.TAU is None:
        raise SystemExit("TAU is not set.")
    parts = load_data()
    with open(os.path.join(C.WORK, "tissue_params.csv")) as fh:
        params = {r["pid"]: L.subject_params(r) for r in csv.DictReader(fh)}
    train_ids = sorted(set(parts["train"]["pid"]))
    mdir, gdir = os.path.join(C.WORK, "models"), os.path.join(C.WORK, "gen")
    L.ensure(mdir, gdir)
    tr, dv, te = parts["train"], parts["dev"], parts["test"]
    print(f"device {T.DEV}; train {len(tr['img'])} slices, dev {len(dv['img'])}, test {len(te['img'])}")

    # ---- frozen scorer, trained before any generator
    sp = os.path.join(mdir, "scorer.pt")
    if not os.path.exists(sp):
        logs = []
        model, info = T.train_segmenter(tr["img"], tr["lab"], None, None, dv["img"], dv["lab"],
                                        C.SCORER_SEED, L.dice_per_class, logs.append)
        torch.save(model.state_dict(), sp)
        L.save_json({**info, "history": logs, "sha256": L.sha256(sp)}, os.path.join(mdir, "scorer_log.json"))
        print("scorer trained:", info)

    emask = T.eroded_masks(tr["lab"])
    for seed in C.GEN_SEEDS:
        for arm in C.GEN_ARMS:
            out = os.path.join(gdir, f"{arm}_s{seed}")
            if os.path.exists(os.path.join(out, "bank_test.npz")):
                print("skip", arm, seed); continue
            L.ensure(out)
            t0 = time.time()
            tg, tm = build_targets(arm, list(tr["pid"]), params, train_ids)
            hist = []
            model, info = T.train_generator(tr["img"], tr["lab"], emask, tg, tm, dv["img"], dv["lab"],
                                            seed, arm != "A_none", hist.append)
            torch.save(model.state_dict(), os.path.join(out, "model.pt"))
            banks = {}
            for name, part in (("train", tr), ("test", te)):
                draws = [T.ddim_sample(model, part["lab"], ds) for ds in C.DRAW_SEEDS]
                np.savez_compressed(os.path.join(out, f"bank_{name}.npz"),
                                    img=np.stack(draws).astype(np.float16), lab=part["lab"],
                                    pid=part["pid"], key=part["key"], draw_seeds=np.array(C.DRAW_SEEDS))
                banks[name] = len(part["lab"])
            info.update({"arm": arm, "seed": seed, "minutes": (time.time() - t0) / 60,
                         "n_targets_per_image": None if tg is None else int(tg.shape[1]), "banks": banks})
            L.save_json(info, os.path.join(out, "log.json"))
            print(f"{arm} seed {seed}: best step {info['best_step']}, {info['minutes']:.1f} min")


if __name__ == "__main__":
    main()
