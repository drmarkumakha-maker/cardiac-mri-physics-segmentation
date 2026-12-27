"""Step 05: pre-registered analysis. Outputs results.json, results.md, qa/forest.png"""
import csv, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmrx_config as C
import cmrx_lib as L


def patient_matrix(path, arm, metric, seeds):
    """(patients, seeds) matrix: mean over slices (and draws) per patient and seed."""
    acc = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r["arm"] != arm:
                continue
            v = float(r[metric]) if r[metric] not in ("", "nan") else np.nan
            acc.setdefault(r["pid"], {}).setdefault(int(r["seed"]), []).append(v)
    pids = sorted(acc)
    m = np.array([[np.nanmean(acc[p].get(s, [np.nan])) for s in seeds] for p in pids])
    return pids, m


def contrast(path, a, b, metric, seeds):
    pa, ma = patient_matrix(path, a, metric, seeds)
    pb, mb = patient_matrix(path, b, metric, seeds)
    assert pa == pb, "patients differ between arms"
    diff = ma - mb
    mean, ci2, cip = L.two_level_bootstrap(diff)
    pm = np.nanmean(diff, axis=1)
    return {"a": a, "b": b, "metric": metric, "n_patients": len(pa), "mean_diff": mean,
            "ci95_two_level": ci2, "ci95_patient": cip, "p_signflip": L.sign_flip_p(pm),
            "per_seed_mean_diff": [float(x) for x in np.nanmean(diff, axis=0)],
            "mean_a": float(np.nanmean(ma)), "mean_b": float(np.nanmean(mb))}


def main():
    L.check_frozen()
    g = os.path.join(C.WORK, "gen_results.csv")
    s = os.path.join(C.WORK, "seg_results.csv")
    gs, ss = C.GEN_SEEDS, C.SEG_SEEDS
    R = {
        "P1": contrast(g, "C_measured", "A_none", "macro", gs),
        "P2": contrast(s, "real+C_measured", "real+A_none", "macro", ss),
        "S1_gen": contrast(g, "C_measured", "D_shuffled", "macro", gs),
        "S1_seg": contrast(s, "real+C_measured", "real+D_shuffled", "macro", ss),
        "S2_gen": contrast(g, "C_measured", "B_assumed", "macro", gs),
        "S2_seg": contrast(s, "real+C_measured", "real+B_assumed", "macro", ss),
        "S3_gen": contrast(g, "B_assumed", "A_none", "macro", gs),
        "S3_seg": contrast(s, "real+B_assumed", "real+A_none", "macro", ss),
        "S4_contrast_C_vs_A": contrast(g, "C_measured", "A_none", "contrast_err", gs),
        "S4_contrast_C_vs_B": contrast(g, "C_measured", "B_assumed", "contrast_err", gs),
        "S5_gen_RV": contrast(g, "C_measured", "A_none", "RV", gs),
        "S5_seg_RV": contrast(s, "real+C_measured", "real+A_none", "RV", ss),
        "S6_manipulation": contrast(g, "E_wrong_tissue", "C_measured", "contrast_err", gs),
        "S7_vs_real_only": contrast(s, "real+C_measured", "real_only", "macro", ss),
    }
    adj = L.holm({"P1": R["P1"]["p_signflip"], "P2": R["P2"]["p_signflip"]})
    for k in ("P1", "P2"):
        R[k]["p_holm"] = adj[k]
        R[k]["met"] = bool(adj[k] < 0.05 and R[k]["ci95_two_level"][0] > 0)
    for k in ("S1_gen", "S1_seg", "S2_gen", "S2_seg", "S6_manipulation"):
        R[k]["met"] = bool(R[k]["ci95_two_level"][0] > 0)
    R["S4_contrast_C_vs_A"]["met"] = bool(R["S4_contrast_C_vs_A"]["ci95_two_level"][1] < 0)

    h0p = os.path.join(C.WORK, "h0_results.json")
    h0 = L.load_json(h0p)["H0_met"] if os.path.exists(h0p) else None
    p1, p2 = R["P1"]["met"], R["P2"]["met"]
    if not R["S6_manipulation"]["met"]:
        verdict = "S6 not met: the physics loss did not measurably change contrast, so the comparison is uninformative."
    elif p1 and p2:
        verdict = "P1 and P2 met: measured physics improved generation and segmentation in this cohort."
    elif p1:
        verdict = "Only P1 met: physics improved generated images but not their usefulness for segmentation."
    elif p2:
        verdict = "Only P2 met: segmentation improved without a detectable change in generated-image fidelity (not a pre-specified pattern; report as found)."
    elif h0:
        verdict = "Neither met, H0 met: the physics was specified correctly but did not help this generator at this data size."
    else:
        verdict = "Neither met, H0 not met: the forward model does not describe cine contrast well enough to test the idea."
    R["H0_met"] = h0
    R["verdict"] = verdict
    L.save_json(R, os.path.join(C.WORK, "results.json"))

    lines = ["| ID | Contrast | Metric | Mean difference | 95% two-level CI | p | Met |", "|---|---|---|---|---|---|---|"]
    for k, r in R.items():
        if not isinstance(r, dict):
            continue
        p = r.get("p_holm", r["p_signflip"])
        lines.append(f"| {k} | {r['a']} \u2212 {r['b']} | {r['metric']} | {r['mean_diff']:+.4f} | "
                     f"{r['ci95_two_level'][0]:+.4f} to {r['ci95_two_level'][1]:+.4f} | {p:.4f} | {r.get('met', '')} |")
    lines += ["", f"H0 met: {h0}", "", f"**Verdict:** {verdict}"]
    with open(os.path.join(C.WORK, "results.md"), "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [k for k in R if isinstance(R[k], dict) and R[k]["metric"] in ("macro", "RV")]
    fig, ax = plt.subplots(figsize=(6.5, 0.38 * len(keys) + 1))
    for i, k in enumerate(keys):
        r = R[k]
        ax.errorbar(r["mean_diff"], i, xerr=[[r["mean_diff"] - r["ci95_two_level"][0]],
                                             [r["ci95_two_level"][1] - r["mean_diff"]]], fmt="o", color="k", capsize=3)
    ax.axvline(0, color="0.6", lw=1)
    ax.set_yticks(range(len(keys))); ax.set_yticklabels(keys, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("Difference in Dice (95% two-level CI)")
    fig.tight_layout(); fig.savefig(os.path.join(C.WORK, "qa", "forest.png"), dpi=140)


if __name__ == "__main__":
    main()
