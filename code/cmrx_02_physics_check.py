"""Step 02 (H0): does the bSSFP equation with measured parameters predict real cine contrast
better than the thesis's assumed table? Trains nothing; uses all included subjects.

Outputs: h0_slices.csv, h0_results.json, qa/h0_scatter.png
"""
import csv, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmrx_config as C
import cmrx_lib as L


def main():
    L.check_frozen()
    d = np.load(os.path.join(C.WORK, "cine_slices.npz"))
    with open(os.path.join(C.WORK, "tissue_params.csv")) as fh:
        params = {r["pid"]: L.subject_params(r) for r in csv.DictReader(fh)}

    # assumed prediction: geometric mean over the 27 assumed vectors
    av = L.assumed_vectors()                       # (27, 3) ordered RV, MYO, LV
    assumed_myo = float(np.exp(np.mean(np.log(av[:, 1] / av[:, 2]))))
    assumed_rv = float(np.exp(np.mean(np.log(av[:, 0] / av[:, 2]))))

    per = {}
    rows = []
    for raw, lab, pid, key in zip(d["raw"], d["lab"], d["pid"], d["key"]):
        m = L.region_means(raw, lab)
        if np.isnan(m["MYO"]) or np.isnan(m["LV"]) or m["LV"] <= 0:
            continue
        v = L.tissue_vector(params[pid], C.CINE_TR_MS, C.CINE_TE_MS, C.CINE_FLIP_DEG)
        obs_myo = m["MYO"] / m["LV"]
        pred_myo = v[1] / v[2]
        rec = {"pid": pid, "key": key, "obs_myo": obs_myo, "pred_meas_myo": pred_myo,
               "err_meas_myo": abs(np.log(obs_myo / pred_myo)), "err_assumed_myo": abs(np.log(obs_myo / assumed_myo)),
               "bias_meas_myo": np.log(obs_myo / pred_myo)}
        if not np.isnan(m["RV"]) and m["RV"] > 0:
            obs_rv = m["RV"] / m["LV"]
            rec.update({"obs_rv": obs_rv, "err_meas_rv": abs(np.log(obs_rv / (v[0] / v[2]))),
                        "err_assumed_rv": abs(np.log(obs_rv / assumed_rv))})
        rows.append(rec)
        per.setdefault(pid, []).append(rec)

    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(C.WORK, "h0_slices.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)

    def subj(field):
        return np.array([np.nanmean([r.get(field, np.nan) for r in per[p]]) for p in sorted(per)])

    res = {"n_subjects": len(per), "n_slices": len(rows), "assumed_ratio_myo": assumed_myo}
    for ratio in ("myo", "rv"):
        diff = subj(f"err_meas_{ratio}") - subj(f"err_assumed_{ratio}")
        diff = diff[np.isfinite(diff)]
        mean, ci2, cip = L.two_level_bootstrap(diff)
        res[ratio] = {"mean_err_measured": float(np.nanmean(subj(f"err_meas_{ratio}"))),
                      "mean_err_assumed": float(np.nanmean(subj(f"err_assumed_{ratio}"))),
                      "diff_measured_minus_assumed": mean, "ci95": cip,
                      "p_signflip": L.sign_flip_p(diff), "n": int(len(diff))}
    obs, pred = subj("obs_myo"), subj("pred_meas_myo")
    from scipy.stats import spearmanr
    rho, p = spearmanr(obs, pred)
    res["spearman_obs_vs_pred_myo"] = {"rho": float(rho), "p": float(p)}
    res["bias_meas_myo_mean_log"] = float(np.nanmean(subj("bias_meas_myo")))
    res["H0_met"] = bool(res["myo"]["ci95"][1] < 0)
    L.save_json(res, os.path.join(C.WORK, "h0_results.json"))
    print(res)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.scatter(pred, obs, s=14, label="measured parameters")
    ax.axvline(assumed_myo, color="0.5", ls="--", label="assumed table (geometric mean)")
    lo, hi = np.nanmin([obs, pred]), np.nanmax([obs, pred])
    ax.plot([lo, hi], [lo, hi], "k:", lw=1, label="identity")
    ax.set_xlabel("predicted myocardium / LV blood"); ax.set_ylabel("observed myocardium / LV blood")
    ax.legend(fontsize=7); fig.tight_layout()
    fig.savefig(os.path.join(C.WORK, "qa", "h0_scatter.png"), dpi=130)


if __name__ == "__main__":
    main()
