"""NumPy/SciPy helpers for the CMRxRecon physics study (no torch here)."""
import csv, glob, hashlib, io, itertools, json, os, re
import numpy as np
from scipy import ndimage, optimize

import cmrx_config as C

PID_RE = re.compile(r"(P\d{3,4})")


# ============================================================== small utilities
def ensure(*paths):
    for p in paths:
        os.makedirs(p, exist_ok=True)


def save_json(obj, path):
    ensure(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def load_json(path):
    with open(path) as f:
        return json.load(f)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ============================================================== freeze guard
FROZEN_FILES = ["cmrx_config.py", "cmrx_lib.py", "cmrx_torch.py", "cmrx_01_prepare.py",
                "cmrx_02_physics_check.py", "cmrx_03_generate.py", "cmrx_04_segment.py",
                "cmrx_05_analyse.py"]


def code_dir():
    return os.path.dirname(os.path.abspath(__file__))


def check_frozen():
    """Scripts 02-05 call this. Stops if the freeze record is missing or any frozen file changed."""
    if C.SMOKE:
        return
    rec_path = os.path.join(C.WORK, "freeze_record.json")
    if not os.path.exists(rec_path):
        raise SystemExit("Not frozen: run cmrx_freeze.py after script 01 and before script 02.")
    rec = load_json(rec_path)
    for name, h in rec["hashes"].items():
        p = os.path.join(code_dir(), name) if name in FROZEN_FILES else os.path.join(C.WORK, name)
        if name == "protocol.pdf":
            p = C.PROTOCOL_PDF
        if not os.path.exists(p) or sha256(p) != h:
            raise SystemExit(f"Frozen file changed or missing: {name}. Log a deviation and re-freeze "
                             "only if the change is allowed by the protocol.")


# ============================================================== file discovery
def index_files(root):
    """Map subject id -> list of file paths under root."""
    idx = {}
    for p in glob.glob(os.path.join(root, "**", "*"), recursive=True):
        if os.path.isdir(p):
            continue
        m = PID_RE.search(p.replace("\\", "/"))
        if m:
            idx.setdefault(m.group(1), []).append(p)
    return idx


def _pick(paths, must, prefer=("SingleCoil", "FullSample"), avoid=("mask", "UnderSample", "AccFactor")):
    cands = []
    for p in paths:
        name = os.path.basename(p)
        if not all(re.search(r, name, re.I) for r in must):
            continue
        if any(a.lower() in p.lower() for a in avoid):
            continue
        score = sum(pr.lower() in p.lower() for pr in prefer)
        cands.append((-score, len(p), p))
    return sorted(cands)[0][2] if cands else None


def subject_files(paths):
    """Locate one subject's files by name pattern. Values are None when missing."""
    f = {}
    f["cine_ref"] = _pick(paths, [r"^cine_sax", r"forlabel", r"\.nii"])
    f["cine_lab"] = _pick(paths, [r"^cine_sax", r"label", r"\.nii"], avoid=("forlabel",))
    for seq in ("T1map", "T2map"):
        f[f"{seq}_k"] = _pick(paths, [rf"^{seq}\.mat$"])
        f[f"{seq}_csv"] = _pick(paths, [rf"^{seq}.*\.csv$"])
        f[f"{seq}_lab"] = _pick(paths, [rf"^{seq}", r"label", r"\.nii"], avoid=("forlabel", "mask"))
        f[f"{seq}_ref"] = _pick(paths, [rf"^{seq}", r"forlabel", r"\.nii"])
    return f


# ============================================================== reading data
def load_kspace(path):
    """Return complex k-space in reversed-MATLAB order: single coil (w|t, z, ky, kx),
    multi-coil (w|t, z, c, ky, kx)."""
    try:
        from scipy.io import loadmat
        d = loadmat(path)
        key = [k for k in d if "kspace" in k.lower() and "mask" not in k.lower()][0]
        arr = np.asarray(d[key])
        arr = arr.transpose(tuple(range(arr.ndim))[::-1])
    except (NotImplementedError, ValueError, IndexError, OSError):
        import h5py
        with h5py.File(path, "r") as h:
            key = [k for k in h.keys() if "kspace" in k.lower() and "mask" not in k.lower()][0]
            raw = h[key][()]
        if raw.dtype.names and "real" in raw.dtype.names:
            arr = raw["real"].astype(np.float32) + 1j * raw["imag"].astype(np.float32)
        else:
            arr = raw
    return arr.astype(np.complex64), key


def recon(kspace):
    """Centred orthonormal 2D inverse FFT over the last two axes; magnitude; RSS over coils."""
    k = np.fft.ifftshift(kspace, axes=(-2, -1))
    img = np.fft.fftshift(np.fft.ifft2(k, axes=(-2, -1), norm="ortho"), axes=(-2, -1))
    img = np.abs(img)
    if img.ndim == 5:  # (w, z, c, y, x)
        img = np.sqrt((img ** 2).sum(axis=2))
    return img.astype(np.float32)  # (w, z, y, x)


def load_nifti(path, canonical=False):
    import nibabel as nib
    im = nib.load(path)
    if canonical:
        im = nib.as_closest_canonical(im)
    data = np.asarray(im.dataobj).astype(np.float32)
    zooms = tuple(float(z) for z in im.header.get_zooms()[:2])
    return data, zooms


def _num(cell):
    try:
        return float(cell)
    except (TypeError, ValueError):
        return None


def read_times(path, n_w, n_z):
    """Parse an inversion-time / preparation-time CSV into an (n_z, n_w) array (ms).

    CMRxRecon layout (checked on the released data): a header row ("Row,slice01,slice02,..." or
    "Row/Col,All_slices,"), then one row per weighted image labelled TI1..TI9 / TE1..TE3, one column per
    slice (unused columns empty). A single column applies to all slices. Falls back to one row per
    slice of plain numbers (the smoke-test layout)."""
    with open(path, newline="") as fh:
        table = [r for r in csv.reader(fh) if any(c.strip() for c in r)]
    labelled = [r for r in table if r and _num(r[0]) is None and re.match(r"^\s*(TI|TE|T2|Tp)\s*\d+", r[0], re.I)]
    if labelled:
        cols = [[_num(c) for c in r[1:]] for r in labelled]
        width = max(len(c) for c in cols)
        cols = [c + [None] * (width - len(c)) for c in cols]
        used = [j for j in range(width) if all(c[j] is not None for c in cols)]
        if len(labelled) != n_w or not used:
            raise ValueError(f"{path}: {len(labelled)} timing rows for {n_w} images")
        mat = np.array([[c[j] for j in used] for c in cols])          # (n_w, n_used)
        if mat.shape[1] == 1:
            return np.tile(mat[:, 0], (n_z, 1))
        if mat.shape[1] < n_z:
            raise ValueError(f"{path}: timing for {mat.shape[1]} slices, k-space has {n_z}")
        return mat[:, :n_z].T
    rows = []
    with open(path, newline="") as f:
        for line in f:
            nums = [float(x) for x in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", line)]
            if nums:
                rows.append(nums)
    flat = [r for r in rows if len(r) >= n_w]
    if not flat:
        allv = np.array([v for r in rows for v in r])
        if allv.size >= n_w:
            return np.tile(allv[-n_w:], (n_z, 1))
        raise ValueError(f"cannot parse times in {path}")
    arr = np.array([r[-n_w:] for r in flat])
    if arr.shape[0] >= n_z:
        return arr[-n_z:]
    if arr.shape[0] == 1:
        return np.tile(arr, (n_z, 1))
    raise ValueError(f"{path}: {arr.shape[0]} rows for {n_z} slices")


# ============================================================== geometry
DIHEDRAL = [(k, flip) for k in range(4) for flip in (False, True)]


def dihedral(a, k, flip):
    out = np.rot90(a, k, axes=(0, 1))
    return out[:, ::-1] if flip else out


def fit_to_shape(a, shape):
    """Centre-crop or zero-pad a 2D array to shape."""
    out = np.zeros(shape, a.dtype)
    sy, sx = a.shape
    ty, tx = shape
    cy, cx = min(sy, ty), min(sx, tx)
    ay, ax = (sy - cy) // 2, (sx - cx) // 2
    by, bx = (ty - cy) // 2, (tx - cx) // 2
    out[by:by + cy, bx:bx + cx] = a[ay:ay + cy, ax:ax + cx]
    return out


def ncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else -1.0


def align_to_reference(images, ref):
    """images: (w, y, x) reconstructions of one slice; ref: 2D reference image in label space.
    Returns (k, flip, best_w, score) so that fit_to_shape(dihedral(images[w]), ref.shape) ~ ref."""
    best = (0, False, 0, -2.0)
    for k, flip in DIHEDRAL:
        for w in range(images.shape[0]):
            cand = fit_to_shape(dihedral(images[w], k, flip), ref.shape)
            s = ncc(cand, ref)
            if s > best[3]:
                best = (k, flip, w, s)
    return best


def align_by_labels(images, lab):
    """Fallback without a reference image: pick the transform whose label regions best
    separate intensities (between-class variance fraction) on the last weighted image."""
    best = (0, False, -1, -1.0)
    for k, flip in DIHEDRAL:
        img = fit_to_shape(dihedral(images[-1], k, flip), lab.shape)
        roi = lab > 0
        if roi.sum() < 20:
            continue
        region = ndimage.binary_dilation(roi, iterations=3)
        v = img[region]
        tot = v.var()
        if tot <= 0:
            continue
        labs = np.where(roi, lab, 0)[region]
        between = sum((labs == c).mean() * (v[labs == c].mean() - v.mean()) ** 2
                      for c in np.unique(labs))
        s = between / tot
        if s > best[3]:
            best = (k, flip, -1, s)
    return best


# ============================================================== labels
def detect_label_roles(lab):
    """Return {'LV': value, 'MYO': value, 'RV': value} inferred from anatomy:
    the LV pool's 1-pixel outer ring lies almost entirely in the myocardium."""
    vals = [v for v in np.unique(lab) if v > 0]
    if len(vals) != 3:
        return None
    best, best_s = None, -1
    for a, b in itertools.permutations(vals, 2):
        m = lab == a
        ring = ndimage.binary_dilation(m) & ~m
        if ring.sum() == 0:
            continue
        s = (lab[ring] == b).mean()
        if s > best_s:
            best_s, best = s, (a, b)
    lv, myo = best
    rv = [v for v in vals if v not in best][0]
    return {"LV": int(lv), "MYO": int(myo), "RV": int(rv)}, float(best_s)


def remap_labels(lab):
    out = np.zeros(lab.shape, np.uint8)
    for v, name in C.LABEL_MAP.items():
        out[np.round(lab) == v] = C.INTERNAL[name]
    return out


ERODE_STRUCT = np.ones((3, 3), bool)   # thesis: 3x3 square structuring element


def eroded(mask, it=None):
    it = C.ERODE_PIXELS if it is None else it
    return ndimage.binary_erosion(mask, ERODE_STRUCT, iterations=it) if it > 0 else mask


def region_means(img, lab_internal, min_px=None):
    """Mean intensity of eroded RV, MYO, LV regions of a 2D image, or of every image in a
    (w, y, x) stack (then each value is a length-w array). NaN when < min_px pixels."""
    min_px = C.MIN_REGION_PIXELS if min_px is None else min_px
    out = {}
    for name, v in C.INTERNAL.items():
        m = eroded(lab_internal == v)
        if m.sum() < min_px:
            out[name] = np.nan if img.ndim == 2 else np.full(img.shape[0], np.nan)
        elif img.ndim == 2:
            out[name] = float(img[m].mean())
        else:
            out[name] = img[:, m].mean(axis=1)
    return out


# ============================================================== thesis geometry (data.py load_volume)
def _resize_bilinear(a, size):
    """Matches torch F.interpolate(mode='bilinear', align_corners=False) without antialiasing."""
    def axis(n_in):
        src = (np.arange(size) + 0.5) * (n_in / size) - 0.5
        src = np.clip(src, 0, None)
        i0 = np.minimum(np.floor(src).astype(int), n_in - 1)
        i1 = np.minimum(i0 + 1, n_in - 1)
        return i0, i1, (src - i0).astype(np.float32)
    y0, y1, wy = axis(a.shape[0]); x0, x1, wx = axis(a.shape[1])
    top = a[y0][:, x0] * (1 - wx) + a[y0][:, x1] * wx
    bot = a[y1][:, x0] * (1 - wx) + a[y1][:, x1] * wx
    return (top * (1 - wy[:, None]) + bot * wy[:, None]).astype(np.float32)


def _resize_nearest_exact(a, size):
    """Matches torch F.interpolate(mode='nearest-exact')."""
    iy = np.minimum(np.floor((np.arange(size) + 0.5) * a.shape[0] / size).astype(int), a.shape[0] - 1)
    ix = np.minimum(np.floor((np.arange(size) + 0.5) * a.shape[1] / size).astype(int), a.shape[1] - 1)
    return a[iy][:, ix]


def crop_square(a, cy, cx, side, fill):
    """Square side x side crop of a (rows, cols, z) array centred at (cy, cx); fill where it runs off."""
    r0, c0 = int(round(cy - side / 2.0)), int(round(cx - side / 2.0))
    out = np.full((side, side) + a.shape[2:], fill, dtype=a.dtype)
    rs, re_ = max(r0, 0), min(r0 + side, a.shape[0])
    cs, ce = max(c0, 0), min(c0 + side, a.shape[1])
    if rs < re_ and cs < ce:
        out[rs - r0:re_ - r0, cs - c0:ce - c0] = a[rs:re_, cs:ce]
    return out


def thesis_volume(x, y, size=None):
    """x, y: (a, b, z) image and mask of one volume (canonical orientation).
    Returns normalised images (z, size, size) in [-1, 1], raw images (z, size, size) and masks (z, size, size)."""
    size = C.SIZE if size is None else size
    lo, hi = np.percentile(x, C.NORM_PERCENTILES)
    xn = (np.clip((x - lo) / max(hi - lo, 1e-8), 0, 1) * 2 - 1).astype(np.float32)
    xr, yp = x.astype(np.float32), y
    if getattr(C, "CROP_AROUND_HEART", False) and (y > 0).any():
        rows, cols = np.where((y > 0).any(axis=2))
        cy, cx = (rows.min() + rows.max()) / 2.0, (cols.min() + cols.max()) / 2.0
        ext = max(rows.max() - rows.min() + 1, cols.max() - cols.min() + 1)
        side = int(max(C.CROP_MIN_PX, round(C.CROP_FACTOR * ext)))
        xn = crop_square(xn, cy, cx, side, -1.0)
        xr = crop_square(xr, cy, cx, side, 0.0)
        yp = crop_square(yp, cy, cx, side, 0)
    a, b, _ = xn.shape; side = max(a, b)
    pads = (((side - a) // 2, (side - a + 1) // 2), ((side - b) // 2, (side - b + 1) // 2), (0, 0))
    xn = np.pad(xn, pads, constant_values=-1)
    xr = np.pad(xr, pads, constant_values=0)
    yp = np.pad(yp, pads, constant_values=0)
    norm = np.stack([_resize_bilinear(xn[:, :, k], size) for k in range(x.shape[2])])
    raw = np.stack([_resize_bilinear(xr[:, :, k], size) for k in range(x.shape[2])])
    lab = np.stack([_resize_nearest_exact(yp[:, :, k], size) for k in range(x.shape[2])])
    return norm, raw, lab


# ============================================================== relaxometry
def fit_molli(ti_ms, s):
    """3-parameter Look-Locker fit with polarity restoration. Returns (T1_ms, A, B, T1star, r2) or None."""
    order = np.argsort(ti_ms)
    ti, y = np.asarray(ti_ms, float)[order], np.abs(np.asarray(s, float))[order]
    if not np.all(np.isfinite(y)) or y.max() <= 0:
        return None
    scale = y.max()
    y = y / scale
    model = lambda t, A, B, T: A - B * np.exp(-t / T)
    best = None
    for k in range(0, len(y)):
        yy = y.copy(); yy[:k] *= -1
        try:
            p, _ = optimize.curve_fit(model, ti, yy, p0=(1.0, 2.0, 1000.0),
                                      bounds=([0, 0, 10], [10, 20, 10000]), maxfev=5000)
        except (RuntimeError, ValueError):
            continue
        res = ((model(ti, *p) - yy) ** 2).sum()
        if best is None or res < best[0]:
            best = (res, p, yy)
    if best is None:
        return None
    res, (A, B, Ts), yy = best
    r2 = 1 - res / max(((yy - yy.mean()) ** 2).sum(), 1e-12)
    if A <= 0 or B / A <= 1:
        return None
    return Ts * (B / A - 1), A * scale, B * scale, Ts, r2


def fit_t2(tp_ms, s):
    """Mono-exponential T2-prep fit. Returns (T2_ms, M0, r2) or None."""
    tp, y = np.asarray(tp_ms, float), np.asarray(s, float)
    if not np.all(np.isfinite(y)) or y.max() <= 0:
        return None
    scale = y.max(); y = y / scale
    try:
        p, _ = optimize.curve_fit(lambda t, M, T: M * np.exp(-t / T), tp, y, p0=(1.0, 50.0),
                                  bounds=([0, 1], [10, 5000]), maxfev=5000)
    except (RuntimeError, ValueError):
        return None
    pred = p[0] * np.exp(-tp / p[1])
    r2 = 1 - ((pred - y) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
    return p[1], p[0] * scale, r2


def valid_t1(r):
    return r is not None and r[4] >= C.T1_R2_MIN and C.T1_RANGE_MS[0] <= r[0] <= C.T1_RANGE_MS[1]


def valid_t2(r):
    return r is not None and r[2] >= C.T2_R2_MIN and C.T2_RANGE_MS[0] <= r[0] <= C.T2_RANGE_MS[1]


# ============================================================== bSSFP forward model and targets
def bssfp(t1_ms, t2_ms, pd, tr_ms, te_ms, flip_deg):
    """Ideal on-resonance alternating-phase bSSFP steady-state signal (arbitrary units)."""
    a = np.deg2rad(flip_deg)
    e1, e2 = np.exp(-tr_ms / t1_ms), np.exp(-tr_ms / t2_ms)
    return pd * np.sin(a) * (1 - e1) / (1 - (e1 - e2) * np.cos(a) - e1 * e2) * np.exp(-te_ms / t2_ms)


def tissue_vector(params, tr, te, fa):
    """params: dict tissue -> (T1 ms, T2 ms, PD). Returns signals ordered (RV, MYO, LV)."""
    return np.array([bssfp(*params[t], tr, te, fa) for t in ("RV", "MYO", "LV")])


def expand_targets(vectors):
    """vectors: (V, 3) physical signals -> (V*3*33, 3) nuisance-expanded targets in [0,1] space (u = (x+1)/2)."""
    amps = np.linspace(*C.AMP_RANGE, C.N_AMPLITUDES)
    out = []
    for v in vectors:
        vn = v / v.max()
        for off in C.OFFSETS:
            for a in amps:
                out.append(off + (1 - off) * a * vn)   # thesis: b + (1 - b) * a * v
    return np.asarray(out, np.float32)


def assumed_vectors():
    vecs = []
    for (bt1, bt2, bpd), (mt1, mt2, mpd) in zip(C.ASSUMED_BLOOD, C.ASSUMED_MYO):
        for tr in C.ASSUMED_TR_MS:
            for fa in C.ASSUMED_FLIP_DEG:
                p = {"RV": (bt1 * 1e3, bt2 * 1e3, bpd), "LV": (bt1 * 1e3, bt2 * 1e3, bpd),
                     "MYO": (mt1 * 1e3, mt2 * 1e3, mpd)}
                vecs.append(tissue_vector(p, tr, tr / 2, fa))
    return np.asarray(vecs)  # (27, 3)


def subject_params(row):
    """row: dict from tissue_params.csv -> dict tissue -> (T1 ms, T2 ms, PD)."""
    p = {t: (float(row[f"{t}_T1"]), float(row[f"{t}_T2"]), float(row[f"{t}_PD"]))
         for t in ("RV", "MYO", "LV")}
    if getattr(C, "RV_USES_LV_BLOOD", False):
        p["RV"] = p["LV"]
    return p


def wrong_tissue(p):
    """Thesis wrong-tissue control: blood and myocardium parameters swapped."""
    return {"RV": p["MYO"], "LV": p["MYO"], "MYO": p["LV"]}


def derangement(ids, seed):
    rng = np.random.default_rng(seed)
    ids = list(ids)
    while True:
        perm = list(rng.permutation(ids))
        if all(a != b for a, b in zip(ids, perm)):
            return dict(zip(ids, perm))


# ============================================================== metrics
def dice_per_class(pred, ref):
    """Dice for RV, MYO, LV; NaN when the class is absent from both."""
    out = {}
    for name, v in C.INTERNAL.items():
        p, r = pred == v, ref == v
        s = p.sum() + r.sum()
        out[name] = np.nan if s == 0 else 2.0 * (p & r).sum() / s
    vals = [out[k] for k in ("RV", "MYO", "LV") if not np.isnan(out[k])]
    out["macro"] = float(np.mean(vals)) if vals else np.nan
    return out


# ============================================================== statistics
def two_level_bootstrap(diff, n_boot=None, seed=None):
    """diff: (patients, seeds) paired differences. Returns mean, (lo, hi) two-level, (lo, hi) patient-only."""
    n_boot = C.N_BOOT if n_boot is None else n_boot
    rng = np.random.default_rng(C.BOOT_SEED if seed is None else seed)
    diff = np.asarray(diff, float)
    if diff.ndim == 1:
        diff = diff[:, None]
    P, S = diff.shape
    two, pat = np.empty(n_boot), np.empty(n_boot)
    pm = np.nanmean(diff, axis=1)
    for b in range(n_boot):
        ip = rng.integers(0, P, P)
        is_ = rng.integers(0, S, S)
        two[b] = np.nanmean(np.nanmean(diff[ip][:, is_], axis=1))
        pat[b] = np.nanmean(pm[ip])
    return (float(np.nanmean(pm)), tuple(np.percentile(two, [2.5, 97.5])),
            tuple(np.percentile(pat, [2.5, 97.5])))


def sign_flip_p(x, n_mc=None, seed=0):
    """Two-sided sign-flip test of mean(x) = 0. Exact for n <= 20, Monte Carlo otherwise."""
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    n = len(x)
    obs = abs(x.mean())
    if n <= 20:
        count, total = 0, 0
        signs_all = np.array(list(itertools.product((1, -1), repeat=min(n, 10))), float)
        rest = n - signs_all.shape[1]
        rest_signs = np.array(list(itertools.product((1, -1), repeat=rest)), float) if rest else np.ones((1, 0))
        head = signs_all @ x[:signs_all.shape[1]]
        tail = rest_signs @ x[signs_all.shape[1]:] if rest else np.zeros(1)
        for t in tail:
            m = np.abs((head + t) / n)
            count += int((m >= obs - 1e-12).sum()); total += m.size
        return count / total
    rng = np.random.default_rng(seed)
    n_mc = C.N_SIGNFLIP_MC if n_mc is None else n_mc
    hits = 0
    for start in range(0, n_mc, 20000):
        m = min(20000, n_mc - start)
        s = rng.choice((-1.0, 1.0), size=(m, n))
        hits += int((np.abs(s @ x / n) >= obs - 1e-12).sum())
    return (hits + 1) / (n_mc + 1)


def holm(pvals):
    """Holm-adjusted p-values (dict name -> p)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out
