"""Step 01: inventory, label check, T1/T2/PD fitting, split, cine slice arrays.
Looks at no outcome. Run before freezing.

Outputs (in WORK): inventory.json, label_roles.json, fit_slices.csv, tissue_params.csv,
split.json, flow.json, cine_slices.npz, qa/*.png
"""
import csv, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmrx_config as C
import cmrx_lib as L

QA = os.path.join(C.WORK, "qa")
L.ensure(C.WORK, QA)


def slices_2d(vol):
    """Yield (key, 2D array) for 3D (x, y, z) or 4D (x, y, z, t) volumes."""
    if vol.ndim == 2:
        yield (0, 0), vol
    elif vol.ndim == 3:
        for z in range(vol.shape[2]):
            yield (z, 0), vol[:, :, z]
    else:
        for z in range(vol.shape[2]):
            for t in range(vol.shape[3]):
                yield (z, t), vol[:, :, z, t]


def fit_sequence(pid, f, seq, writer):
    """Fit one mapping sequence for one subject. Returns {tissue: list of per-slice results}."""
    k, key = L.load_kspace(f[f"{seq}_k"])
    imgs = L.recon(k)                                   # (w, z, y, x)
    lab, _ = L.load_nifti(f[f"{seq}_lab"])
    ref = L.load_nifti(f[f"{seq}_ref"])[0] if f.get(f"{seq}_ref") else None
    n_w, n_z = imgs.shape[0], imgs.shape[1]
    if lab.ndim == 4:
        lab = lab[..., 0]
    if lab.ndim == 2:
        lab = lab[..., None]
    if lab.shape[2] != n_z:
        raise ValueError(f"{seq}: label has {lab.shape[2]} slices, k-space {n_z}")
    if f.get(f"{seq}_csv"):
        times = L.read_times(f[f"{seq}_csv"], n_w, n_z)
    elif seq == "T2map":
        times = np.tile(np.array(C.T2PREP_MS_DEFAULT[-n_w:]), (n_z, 1))
    else:
        raise ValueError("T1map.csv missing")
    out = {t: [] for t in ("RV", "MYO", "LV")}
    for z in range(n_z):
        labz = L.remap_labels(lab[:, :, z])
        if not (labz > 0).any():
            continue
        stack = imgs[:, z]
        if ref is not None:
            r = ref[:, :, z] if ref.ndim >= 3 else ref
            if r.ndim == 3:
                r = r[..., 0]
            kk, fl, _, score = L.align_to_reference(stack, r)
            how = "reference"
        else:
            kk, fl, _, score = L.align_by_labels(stack, labz)
            how = "labels"
        aligned = np.stack([L.fit_to_shape(L.dihedral(s, kk, fl), labz.shape) for s in stack])
        means = L.region_means(aligned, labz)
        for t in ("RV", "MYO", "LV"):
            m = means[t]
            if np.isnan(m).any():
                continue
            if seq == "T1map":
                r = L.fit_molli(times[z], m)
                ok = L.valid_t1(r)
                val, aux, r2 = (r[0], r[1], r[4]) if r else (np.nan, np.nan, np.nan)
            else:
                r = L.fit_t2(times[z], m)
                ok = L.valid_t2(r)
                val, aux, r2 = (r[0], r[1], r[2]) if r else (np.nan, np.nan, np.nan)
            writer.writerow([pid, seq, z, t, how, f"{score:.3f}", val, aux, r2, int(ok)])
            if ok:
                out[t].append((z, val, aux))
    return out


def main():
    idx = L.index_files(C.DATA_ROOT)
    inv = {pid: L.subject_files(paths) for pid, paths in sorted(idx.items())}
    need = ["cine_ref", "cine_lab", "T1map_k", "T1map_lab", "T1map_csv", "T2map_k", "T2map_lab"]
    complete = [p for p, f in inv.items() if all(f.get(n) for n in need)]
    L.save_json({"n_subject_ids": len(inv), "n_complete": len(complete), "files": inv},
                os.path.join(C.WORK, "inventory.json"))
    print(f"subjects found: {len(inv)}; with all required files: {len(complete)}")
    for n in need + ["T1map_ref", "T2map_ref", "T2map_csv"]:
        print(f"  {n:10s} present for {sum(bool(f.get(n)) for f in inv.values())}")
    if not complete:
        raise SystemExit("No complete subjects. Check DATA_ROOT and inventory.json.")

    # ---- label roles must match LABEL_MAP
    votes = {}
    for pid in complete[:15]:
        lab, _ = L.load_nifti(inv[pid]["cine_lab"])
        for _, s in slices_2d(lab):
            if len(np.unique(s)) == 4:
                roles, score = L.detect_label_roles(np.round(s).astype(int))
                key = tuple(sorted(roles.items()))
                votes[key] = votes.get(key, 0) + 1
    detected = dict(max(votes, key=votes.get)) if votes else None
    expected = {name: v for v, name in C.LABEL_MAP.items()}
    L.save_json({"votes": {str(k): v for k, v in votes.items()}, "detected": detected,
                 "config": expected}, os.path.join(C.WORK, "label_roles.json"))
    print("label roles detected:", detected, " config:", expected)
    if detected and detected != expected:
        raise SystemExit("LABEL_MAP in cmrx_config.py disagrees with the anatomy. Edit it and rerun.")

    # ---- parameter fitting
    rows, flow = [], {"complete_files": len(complete), "excluded": {}}
    with open(os.path.join(C.WORK, "fit_slices.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pid", "seq", "slice", "tissue", "align", "align_score", "value_ms", "M0_or_A", "r2", "valid"])
        for i, pid in enumerate(complete):
            f = inv[pid]
            try:
                t1 = fit_sequence(pid, f, "T1map", w)
                t2 = fit_sequence(pid, f, "T2map", w)
            except Exception as e:  # noqa: BLE001 - every failure is logged and counted
                flow["excluded"][pid] = f"read/fit error: {e}"
                continue
            row = {"pid": pid}
            # relative PD per slice: T2-prep M0 of tissue / M0 of LV blood in the same slice
            lv_m0 = {z: m0 for z, _, m0 in t2["LV"]}
            for t in ("RV", "MYO", "LV"):
                row[f"{t}_T1"] = np.median([v for _, v, _ in t1[t]]) if t1[t] else np.nan
                row[f"{t}_T2"] = np.median([v for _, v, _ in t2[t]]) if t2[t] else np.nan
                pds = [m0 / lv_m0[z] for z, _, m0 in t2[t] if z in lv_m0]
                row[f"{t}_PD"] = np.median(pds) if pds else np.nan
                row[f"{t}_n_slices_T1"], row[f"{t}_n_slices_T2"] = len(t1[t]), len(t2[t])
            row["RV_fallback"] = 0
            if any(np.isnan(row[f"RV_{q}"]) for q in ("T1", "T2", "PD")):
                for q in ("T1", "T2", "PD"):   # pre-specified: RV blood takes LV blood values
                    row[f"RV_{q}"] = row[f"LV_{q}"]
                row["RV_fallback"] = 1
            if any(np.isnan(row[f"{t}_{q}"]) for t in ("MYO", "LV") for q in ("T1", "T2", "PD")):
                flow["excluded"][pid] = "no valid LV-blood or myocardium fit"
                continue
            rows.append(row)
            if i % 10 == 0:
                print(f"  fitted {i + 1}/{len(complete)}")
    if len(rows) < C.MIN_SUBJECTS:
        L.save_json(flow, os.path.join(C.WORK, "flow.json"))
        raise SystemExit(f"Only {len(rows)} subjects qualify (< {C.MIN_SUBJECTS}); study stops per protocol.")

    keys = list(rows[0].keys())
    with open(os.path.join(C.WORK, "tissue_params.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader(); w.writerows(rows)

    # ---- split (patient level, fixed seed)
    pids = sorted(r["pid"] for r in rows)
    rng = np.random.default_rng(C.SPLIT_SEED)
    perm = list(rng.permutation(pids))
    split = {"test": sorted(perm[:C.N_TEST]), "dev": sorted(perm[C.N_TEST:C.N_TEST + C.N_DEV]),
             "train": sorted(perm[C.N_TEST + C.N_DEV:])}
    L.save_json(split, os.path.join(C.WORK, "split.json"))

    # ---- cine slices
    imgs, raws, labs, pid_l, key_l = [], [], [], [], []
    for pid in pids:
        ref, _ = L.load_nifti(inv[pid]["cine_ref"], canonical=True)
        lab, _ = L.load_nifti(inv[pid]["cine_lab"], canonical=True)
        if ref.ndim == 4 and lab.ndim == 3:
            ref = ref[..., 0]
        frames = [(0, ref, lab)] if lab.ndim == 3 else [(t, ref[..., t], lab[..., t]) for t in range(lab.shape[3])]
        n_before = len(imgs)
        for t, x, y in frames:
            if not (y > 0).any():
                continue
            norm, raw, labr = L.thesis_volume(x, np.round(y))   # thesis data.py geometry and normalisation
            for z in range(norm.shape[0]):
                li = L.remap_labels(labr[z])
                if (li == C.INTERNAL["MYO"]).any() and (li == C.INTERNAL["LV"]).any():
                    imgs.append(norm[z]); raws.append(raw[z]); labs.append(li)
                    pid_l.append(pid); key_l.append(f"z{z}_t{t}")
        if len(imgs) == n_before:
            flow["excluded"][pid] = "no cine slice with LV and myocardium"
    split_of = {p: s for s, ps in split.items() for p in ps}
    np.savez_compressed(os.path.join(C.WORK, "cine_slices.npz"), img=np.stack(imgs), raw=np.stack(raws),
                        lab=np.stack(labs), pid=np.array(pid_l), key=np.array(key_l),
                        split=np.array([split_of[p] for p in pid_l]))
    flow.update({"included": len(pids), "split": {k: len(v) for k, v in split.items()},
                 "cine_slices": {s: int(sum(split_of[p] == s for p in pid_l)) for s in split},
                 "rv_fallback": int(sum(r["RV_fallback"] for r in rows))})
    L.save_json(flow, os.path.join(C.WORK, "flow.json"))
    print("flow:", flow)

    # ---- QA figures
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
    for a, q, unit in zip(ax, ("T1", "T2", "PD"), ("ms", "ms", "relative to LV blood")):
        for t in ("RV", "MYO", "LV"):
            a.hist([r[f"{t}_{q}"] for r in rows], bins=20, alpha=0.6, label=t)
        a.set_title(f"{q} ({unit})"); a.legend()
    fig.tight_layout(); fig.savefig(os.path.join(QA, "tissue_param_hist.png"), dpi=120)
    arr = np.load(os.path.join(C.WORK, "cine_slices.npz"))
    fig, ax = plt.subplots(3, 8, figsize=(16, 6.2))
    for a, i in zip(ax.ravel(), np.linspace(0, len(arr["img"]) - 1, 24).astype(int)):
        a.imshow(arr["img"][i], cmap="gray", vmin=-1, vmax=1)
        a.contour(arr["lab"][i], levels=[0.5, 1.5, 2.5], colors=["y", "r", "c"], linewidths=0.6)
        a.set_title(f"{arr['pid'][i]} {arr['key'][i]}", fontsize=7); a.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(QA, "cine_crops.png"), dpi=110)
    print("Done. Check qa/*.png, flow.json and tissue_params.csv, then run cmrx_freeze.py.")


if __name__ == "__main__":
    main()
