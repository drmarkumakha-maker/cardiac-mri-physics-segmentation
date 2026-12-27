"""Step 11a (design fixed 18 Dec 2026 ~23:30 UTC, before any step 11 result): multi-coil cine acquisition facts.

Streams the CMRxRecon 2023 challenge archive again (61 parts x 8.6 GB, ~4 h; a CPU runtime is enough) and,
for each training subject's fully sampled MULTI-COIL short-axis cine k-space (cine_sax.mat), keeps only what
the step 11 acquisition model needs. No k-space is written to disk.

Per subject (all derived from that subject's own k-space, nothing from any outcome):
  - coil sensitivity maps per labelled slice: low-resolution calibration (central 24 ky x 48 kx, Hann taper,
    k-space averaged over frames), normalised by their root-sum-of-squares, aligned to the expert-label
    reference image (same dihedral search as step 01) and put through the step 01 geometry (crop 2.5 x heart
    box, pad, resize) at 64 x 64
  - per-coil noise standard deviation from the outer k-space corners (|ky|, |kx| > 0.45 of the half-width)
  - blood signal: root-sum-of-squares image mean in the eroded LV-blood label of the labelled slices
  - native crop side in pixels (the step 01 crop before resizing to 128), number of coils, frames, matrix

Outputs (Drive, work/multicoil/): coil_info.npz (pickled list of dicts), coil_info.csv, qa_coils.png.

Run in Colab:  %run /content/drive/MyDrive/cmrx_physics_study/cmrx_11a_multicoil.py
You type your Synapse token when asked; it is not stored. If the session dies, rerun: subjects already in
work/multicoil/partial/ are skipped when the stream reaches them (the stream itself restarts from part 00).
"""
import csv, getpass, io, os, shutil, subprocess, sys, tarfile, threading, time
import numpy as np

DRIVE = "/content/drive/MyDrive/cmrx_physics_study"
LOCAL = "/content/cmrx_local"
CODE = "/content/cmrx_code"
OUT = os.path.join(DRIVE, "work", "multicoil")
PART = os.path.join(OUT, "partial")
TMP = os.path.join(LOCAL, "parts")
PARTS_PARENT = "syn53192104"
MEMBER_KEY = "MultiCoil/Cine/TrainingSet/FullSample/"
CAL_KY, CAL_KX, MAP_SIZE = 24, 48, 64
CORNER = 0.45

C = L = None
INV, WANT = {}, set()


def setup():
    """Frozen study code (geometry, alignment, labels) and the expert labels from the saved subset."""
    global C, L, INV, WANT
    for d in (OUT, PART, TMP, LOCAL):
        os.makedirs(d, exist_ok=True)
    if not os.path.isdir(CODE):
        subprocess.run(["unzip", "-o", "-q", DRIVE + "/cmrx_code.zip", "-d", CODE], check=True)
    sys.path.insert(0, CODE)
    os.environ.setdefault("CMRX_ROOT", LOCAL)
    import cmrx_config as C_, cmrx_lib as L_
    C, L = C_, L_
    if not os.path.isdir(os.path.join(LOCAL, "data")):
        os.makedirs(os.path.join(LOCAL, "data"))
        print("extracting the saved subset (labels and reference images) ...", flush=True)
        subprocess.run(["tar", "-xf", DRIVE + "/cmrx_challenge_subset.tar", "-C", os.path.join(LOCAL, "data")], check=True)
    INV = {pid: L.subject_files(p) for pid, p in L.index_files(os.path.join(LOCAL, "data")).items()}
    split = L.load_json(os.path.join(DRIVE, "work", "split.json"))
    WANT = set(split["train"]) | set(split["dev"]) | set(split["test"])
    print(len(WANT), "subjects in the step 01 split", flush=True)


# ============================================================== geometry (step 01 thesis_volume, any 2D array)
def crop_params(lab_vol):
    rows, cols = np.where((lab_vol > 0).any(axis=2))
    cy, cx = (rows.min() + rows.max()) / 2.0, (cols.min() + cols.max()) / 2.0
    ext = max(rows.max() - rows.min() + 1, cols.max() - cols.min() + 1)
    side = int(max(C.CROP_MIN_PX, round(C.CROP_FACTOR * ext)))
    return cy, cx, side


def crop_resize(a2d, cy, cx, side, fill, size):
    x = L.crop_square(a2d[:, :, None], cy, cx, side, fill)[:, :, 0]
    return L._resize_bilinear(x, size)


def crop_resize_complex(a2d, cy, cx, side, size):
    return (crop_resize(a2d.real.astype(np.float32), cy, cx, side, 0.0, size)
            + 1j * crop_resize(a2d.imag.astype(np.float32), cy, cx, side, 0.0, size)).astype(np.complex64)


def ifft2c(k):
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k, axes=(-2, -1)), axes=(-2, -1), norm="ortho"), axes=(-2, -1))


# ============================================================== one subject
def read_kspace(blob):
    import h5py
    h = h5py.File(io.BytesIO(blob), "r")
    key = [k for k in h.keys() if "kspace" in k.lower() and "mask" not in k.lower()][0]
    return h, h[key]          # h5py order (t, z, c, ky, kx)


def to_complex(raw):
    if raw.dtype.names and "real" in raw.dtype.names:
        return raw["real"].astype(np.float32) + 1j * raw["imag"].astype(np.float32)
    return raw.astype(np.complex64)


def process(pid, blob):
    f = INV.get(pid, {})
    if not (f.get("cine_ref") and f.get("cine_lab")):
        return None, "no cine reference/label in subset"
    ref, _ = L.load_nifti(f["cine_ref"], canonical=True)
    lab, _ = L.load_nifti(f["cine_lab"], canonical=True)
    if ref.ndim == 4 and lab.ndim == 3:
        ref = ref[..., 0]
    if lab.ndim == 4:                         # first labelled frame, as the step 01 loop order
        t_l = [t for t in range(lab.shape[3]) if (lab[..., t] > 0).any()][0]
        lab, ref = lab[..., t_l], ref[..., t_l] if ref.ndim == 4 else ref
    lab = np.round(lab)
    cy, cx, side = crop_params(lab)
    h, ds = read_kspace(blob)
    n_t, n_z, n_c, n_ky, n_kx = ds.shape
    if n_z != lab.shape[2]:
        h.close()
        return None, f"k-space {n_z} slices, label {lab.shape[2]}"
    sens_l, z_l, sig_l, blood_l, score_l = [], [], [], [], []
    yy, xx = np.meshgrid(np.linspace(-1, 1, n_ky), np.linspace(-1, 1, n_kx), indexing="ij")
    corner = (np.abs(yy) > 2 * CORNER) & (np.abs(xx) > 2 * CORNER)
    wy = np.zeros(n_ky); wx = np.zeros(n_kx)
    cy0, cx0 = n_ky // 2, n_kx // 2
    wy[cy0 - CAL_KY // 2:cy0 + CAL_KY // 2] = np.hanning(CAL_KY)
    wx[cx0 - CAL_KX // 2:cx0 + CAL_KX // 2] = np.hanning(CAL_KX)
    for z in range(n_z):
        labz = L.remap_labels(lab[:, :, z])
        if not ((labz == C.INTERNAL["LV"]).any() and (labz == C.INTERNAL["MYO"]).any()):
            continue
        k = to_complex(ds[:, z])                                   # (t, c, ky, kx)
        sig_l.append(np.median([np.concatenate([k[:, c][:, corner].real.ravel(), k[:, c][:, corner].imag.ravel()]).std()
                                for c in range(n_c)]))
        coil_img = ifft2c(k)                                       # (t, c, y, x)
        rss = np.sqrt((np.abs(coil_img) ** 2).sum(1))              # (t, y, x)
        kk, fl, w_best, score = L.align_to_reference(rss, ref[:, :, z] if ref.ndim >= 3 else ref)
        cal = ifft2c(k.mean(0) * (wy[:, None] * wx[None, :]))      # (c, y, x) low resolution
        cal = cal / np.sqrt((np.abs(cal) ** 2).sum(0, keepdims=True) + 1e-12)
        maps = []
        for c in range(n_c):
            a = L.fit_to_shape(L.dihedral(cal[c], kk, fl), labz.shape)
            maps.append(crop_resize_complex(a, cy, cx, side, MAP_SIZE))
        rss_al = L.fit_to_shape(L.dihedral(rss[w_best], kk, fl), labz.shape)
        m = L.eroded(labz == C.INTERNAL["LV"])
        if m.sum() >= C.MIN_REGION_PIXELS:
            blood_l.append(float(rss_al[m].mean()))
        sens_l.append(np.stack(maps)); z_l.append(z); score_l.append(score)
    h.close()
    if not sens_l:
        return None, "no slice with LV and myocardium"
    sigma = float(np.median(sig_l))
    blood = float(np.median(blood_l)) if blood_l else float("nan")
    return {"pid": pid, "n_coils": int(n_c), "n_frames": int(n_t), "matrix": [int(n_ky), int(n_kx)],
            "native_side": int(side), "sigma_coil": sigma, "blood_rss": blood, "snr_blood": blood / sigma,
            "align_score_median": float(np.median(score_l)), "slices": z_l,
            "sens": np.stack(sens_l).astype(np.complex64)}, "ok"


# ============================================================== stream
def main():
    import synapseclient
    syn = synapseclient.Synapse()
    syn.login(authToken=getpass.getpass("Synapse personal access token: "), silent=True)
    parts = sorted((c for c in syn.getChildren(PARTS_PARENT, includeTypes=["file"]) if ".tar.gz-part-" in c["name"]),
                   key=lambda c: c["name"])
    print(len(parts), "parts", flush=True)
    rfd, wfd = os.pipe()

    def feed():
        with os.fdopen(wfd, "wb") as out:
            for c in parts:
                for attempt in range(3):
                    try:
                        e = syn.get(c["id"], downloadLocation=TMP, ifcollision="overwrite.local")
                        break
                    except Exception as ex:  # noqa: BLE001 - retried, then reported
                        print("retry", c["name"], ex, flush=True); time.sleep(30)
                else:
                    print("download failed after 3 tries:", c["name"], flush=True)
                    return
                with open(e.path, "rb") as fh:
                    shutil.copyfileobj(fh, out, 1 << 24)
                os.remove(e.path)
                print(f"  part {c['name']} streamed; disk free {shutil.disk_usage('/content').free / 1e9:.0f} GB", flush=True)

    threading.Thread(target=feed, daemon=True).start()
    t0, log = time.time(), {}
    with tarfile.open(fileobj=os.fdopen(rfd, "rb"), mode="r|gz") as tf:
        for mem in tf:
            name = mem.name.replace("\\", "/")
            if MEMBER_KEY not in name or os.path.basename(name) != "cine_sax.mat" or not mem.isfile():
                continue
            m = L.PID_RE.search(name)
            if not m or m.group(1) not in WANT:
                continue
            pid = m.group(1)
            dst = os.path.join(PART, pid + ".npz")
            if os.path.exists(dst):
                log[pid] = "done earlier"; continue
            blob = tf.extractfile(mem).read()
            try:
                rec, why = process(pid, blob)
            except Exception as ex:  # noqa: BLE001 - logged and counted
                rec, why = None, f"error: {ex}"
            del blob
            log[pid] = why
            if rec is not None:
                np.savez_compressed(dst, rec=np.array([rec], dtype=object))
            print(f"{pid}: {why}; {len(log)} seen; {(time.time() - t0) / 60:.0f} min", flush=True)
    collect(log)


def collect(log=None):
    recs = []
    for fn in sorted(os.listdir(PART)):
        recs.append(np.load(os.path.join(PART, fn), allow_pickle=True)["rec"][0])
    np.savez_compressed(os.path.join(OUT, "coil_info.npz"), recs=np.array(recs, dtype=object))
    keys = ["pid", "n_coils", "n_frames", "native_side", "sigma_coil", "blood_rss", "snr_blood", "align_score_median"]
    with open(os.path.join(OUT, "coil_info.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(keys + ["n_slices"])
        for r in recs:
            w.writerow([r[k] for k in keys] + [len(r["slices"])])
    L.save_json({"log": log or {}, "n_subjects": len(recs), "missing_from_split": sorted(WANT - {r["pid"] for r in recs})},
                os.path.join(OUT, "flow.json"))
    print(f"{len(recs)} subjects saved; missing: {len(WANT) - len(recs)}", flush=True)
    if recs:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        r = recs[0]
        nc = min(r["n_coils"], 8)
        fig, ax = plt.subplots(1, nc + 1, figsize=(2 * (nc + 1), 2.2))
        for c in range(nc):
            ax[c].imshow(np.abs(r["sens"][0, c]), vmin=0, vmax=1); ax[c].set_title(f"coil {c}", fontsize=8)
        ax[-1].hist([q["snr_blood"] for q in recs], bins=20); ax[-1].set_title("blood SNR", fontsize=8)
        for a in ax[:-1]:
            a.axis("off")
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "qa_coils.png"), dpi=100)
        print("median blood SNR", np.median([q["snr_blood"] for q in recs]),
              "median native side", np.median([q["native_side"] for q in recs]),
              "median align score", np.median([q["align_score_median"] for q in recs]), flush=True)


if __name__ == "__main__":
    setup()
    if "--collect-only" in sys.argv:
        collect()
    else:
        main()
