"""Smoke test: builds a small fake CMRxRecon-like dataset with KNOWN T1/T2/PD, then runs
steps 01-05 at tiny scale. Run this in Colab before touching the real data:

    !CMRX_SMOKE=1 python cmrx_smoke.py

It checks that files are found, labels and orientations are handled, T1/T2 are recovered,
and every later step runs end to end. Its Dice values mean nothing.
"""
import json, os, subprocess, sys
import numpy as np

os.environ["CMRX_SMOKE"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cmrx_config as C
import cmrx_lib as L

N_SUBJ, NX, NZ = 32, 160, 4
TI_BASE = np.array([100, 1100, 2100, 3100, 180, 1180, 2180, 260, 1260], float)


def phantom(nx, r_lv, thick, cx, cy):
    yy, xx = np.mgrid[:nx, :nx]
    d = np.hypot(yy - cy, xx - cx)
    lab = np.zeros((nx, nx), np.uint8)
    lab[d < r_lv] = 1                                      # LV (raw value 1)
    lab[(d >= r_lv) & (d < r_lv + thick)] = 2               # MYO (raw 2)
    rv = (np.hypot(yy - cy, xx - (cx - r_lv - thick - 9)) < r_lv + 4) & (d >= r_lv + thick + 1)
    lab[rv & (lab == 0)] = 3                                # RV (raw 3)
    return lab


def fft2c(img):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(img), norm="ortho"))


def write_mat(path, k_wzyx):
    import h5py
    dt = np.dtype([("real", "<f4"), ("imag", "<f4")])
    arr = np.empty(k_wzyx.shape, dt)
    arr["real"], arr["imag"] = k_wzyx.real, k_wzyx.imag
    with h5py.File(path, "w") as h:
        h.create_dataset("kspace_single_full", data=arr)


def write_nii(path, vol):
    import nibabel as nib
    im = nib.Nifti1Image(vol.astype(np.float32), np.diag([1.5, 1.5, 8.0, 1.0]))
    im.header.set_zooms((1.5, 1.5, 8.0))
    nib.save(im, path)


def make_data(rng):
    truth = {}
    for i in range(1, N_SUBJ + 1):
        pid = f"P{i:03d}"
        p = {"LV": (1900 * rng.uniform(.9, 1.1), 250 * rng.uniform(.85, 1.15), 1.0),
             "RV": (1900 * rng.uniform(.9, 1.1), 240 * rng.uniform(.85, 1.15), 1.0),
             "MYO": (1250 * rng.uniform(.9, 1.1), 45 * rng.uniform(.85, 1.15), 0.8 * rng.uniform(.9, 1.1))}
        truth[pid] = p
        cine_dir = os.path.join(C.DATA_ROOT, "SingleCoil", "Cine", "TrainingSet", "FullSample", pid)
        map_dir = os.path.join(C.DATA_ROOT, "SingleCoil", "Mapping", "TrainingSet", "FullSample", pid)
        L.ensure(cine_dir, map_dir)
        cx, cy = NX / 2 + rng.integers(-8, 8), NX / 2 + rng.integers(-8, 8)
        labs = np.stack([phantom(NX, 14 - 2 * z, 6, cx, cy) for z in range(NZ)], -1)
        # cine (label space = nifti (x, y, z))
        sig = L.tissue_vector(p, C.CINE_TR_MS, C.CINE_TE_MS, C.CINE_FLIP_DEG)
        val = {1: sig[2], 2: sig[1], 3: sig[0]}
        cine = np.full(labs.shape, 0.05 * sig.max())
        for v, s in val.items():
            cine[labs == v] = s * 1.3 if v in (1, 3) else s     # inflow-like brightening of blood
        cine += rng.normal(0, 0.01 * sig.max(), cine.shape)
        write_nii(os.path.join(cine_dir, "cine_sax_forlabel.nii.gz"), cine)
        write_nii(os.path.join(cine_dir, "cine_sax_label.nii.gz"), labs)
        # mapping: images stored in k-space in (ky, kx) = transposed label space
        for seq in ("T1map", "T2map"):
            times = (TI_BASE + rng.uniform(-20, 20)) if seq == "T1map" else np.array([0.0, 35.0, 55.0])
            imgs = np.zeros((len(times), NZ, NX, NX))
            for w, t in enumerate(times):
                for z in range(NZ):
                    im = np.full((NX, NX), 0.02)
                    for v, tis in ((1, "LV"), (2, "MYO"), (3, "RV")):
                        T1, T2, PD = p[tis]
                        if seq == "T1map":
                            A = PD; B = 1.9 * A; t1s = T1 / (B / A - 1)
                            s = abs(A - B * np.exp(-t / t1s))
                        else:
                            s = PD * np.exp(-t / T2)
                        im[labs[:, :, z] == v] = s
                    im += rng.normal(0, 0.004, im.shape)
                    imgs[w, z] = im.T                          # transposed on purpose
            k = np.stack([[fft2c(imgs[w, z]) for z in range(NZ)] for w in range(len(times))])
            write_mat(os.path.join(map_dir, f"{seq}.mat"), k)
            write_nii(os.path.join(map_dir, f"{seq}_label.nii.gz"), labs)
            if seq == "T1map":                                 # T2 has no reference: tests the fallback
                write_nii(os.path.join(map_dir, f"{seq}_forlabel.nii.gz"),
                          np.stack([imgs[-1, z].T for z in range(NZ)], -1))
            with open(os.path.join(map_dir, f"{seq}.csv"), "w") as fh:
                for z in range(NZ):
                    fh.write(",".join(f"{x:.1f}" for x in times) + "\n")
    L.save_json(truth, os.path.join(C.DRIVE_ROOT, "truth.json"))
    return truth


def main():
    rng = np.random.default_rng(0)
    L.ensure(C.DATA_ROOT, C.WORK)
    truth = make_data(rng)
    env = dict(os.environ, CMRX_SMOKE="1", CMRX_ROOT=C.DRIVE_ROOT)
    for step in ("cmrx_01_prepare.py", "cmrx_02_physics_check.py", "cmrx_03_generate.py",
                 "cmrx_04_segment.py", "cmrx_05_analyse.py"):
        print(f"\n===== {step}")
        r = subprocess.run([sys.executable, os.path.join(HERE, step)], env=env)
        if r.returncode != 0:
            raise SystemExit(f"{step} failed")
        if step == "cmrx_01_prepare.py":
            import csv
            with open(os.path.join(C.WORK, "tissue_params.csv")) as fh:
                rows = list(csv.DictReader(fh))
            errs = {f"{t}_{q}": [] for t in ("LV", "MYO", "RV") for q in ("T1", "T2", "PD")}
            for r_ in rows:
                for t in ("LV", "MYO", "RV"):
                    for qi, q in enumerate(("T1", "T2", "PD")):
                        true = truth[r_["pid"]][t][qi] / (truth[r_["pid"]]["LV"][2] if q == "PD" else 1)
                        errs[f"{t}_{q}"].append(abs(float(r_[f"{t}_{q}"]) / true - 1))
            summary = {k: float(np.median(v)) for k, v in errs.items()}
            print("median relative recovery error:", json.dumps(summary, indent=1))
            if max(summary.values()) > 0.05:
                raise SystemExit("Parameter recovery error above 5% on noise-light phantoms: investigate.")
    print("\nSMOKE TEST PASSED (pipeline runs end to end; numbers are meaningless).")


if __name__ == "__main__":
    main()
