"""Step 11 (new pre-registered study; design fixed 18 Dec 2026 ~23:45 UTC, before any result):
physics as the image-formation step, with the problems found in steps 02-10 fixed.

Question: once the physics is accurate enough to describe cine contrast and is part of how the image is made
(not a soft loss), do physics-rendered synthetic images improve cine segmentation over plain synthetic images?

What is fixed, and how (numbers refer to the gaps listed on 18 Dec):
 1. Blood signal. Blood T1/T2 are no longer the MOLLI/T2-prep fits (T2-prep max 55 ms cannot measure ~250 ms).
    Two calibrations, run as separate arms (user choice, 22:40):
      prior: blood T1 1900 ms, T2 250 ms (3 T literature), inflow fraction phi = 0.20 fixed a priori
      fit:   blood T1 1900 ms, T2 250 ms, phi fitted on the TRAINING patients' cine only (grid 0-0.99, minimum
             mean |log(observed / predicted)| myocardium/LV-blood ratio), then frozen
    Inflow model: blood signal = (1 - phi) * S_steady_state + phi * PD * sin(alpha / 2) (fresh, unsaturated spins
    in the catalysed transient). This is an effective model; it is stated as such.
 2. B0 and B1. Every rendered image gets a smooth off-resonance map (bSSFP steady state is solved exactly per
    voxel, so banding appears where the precession per TR nears the stop-band) and a smooth flip-angle map.
    No field maps exist in CMRxRecon, so ranges are fixed a priori (below) and stated as assumptions.
 3. Physics renders the image. Mask-conditioned diffusion models generate voxel-wise PARAMETER maps, trained on
    the real voxel-wise maps of the training patients' mapping slices (T1 from MOLLI, T2 and M0 from T2-prep);
    the image is then computed from the maps by the forward model. The physics cannot be ignored by the network.
 4. Acquisition. Per image: real coil sensitivity maps, per-coil noise level and blood SNR, and the native
    resolution (k-space truncation -> Gibbs ringing, band-limited noise) of a randomly drawn training subject,
    all from step 11a (fully sampled multi-coil cine k-space); RSS coil combination (non-central chi noise).
 5. Motion. Segmented cine acquisition: k-space split into 8-16 contiguous ky blocks, each acquired with the object
    translated (exact Fourier shift; breath-hold drift, SD 0-1 native pixel), coils fixed.
 6. Calibration before use. The gate below is computed on DEV patients before any generator is trained.

Data (unchanged from steps 01-10; split train 74 / dev 20 / test 20):
  cine_slices.npz (step 01), tissue_params.csv (step 01), mapping_slices.npz (step 08),
  multicoil/coil_info.npz (step 11a). Voxel maps for all mapping slices are fitted here (GPU grid fits;
  agreement with the step 08 MOLLI fits is reported as QA).

Gate G (calibration, dev patients, trains nothing; reported whatever happens, does not stop the study):
  per-slice error |log(observed / predicted)| of the myocardium / LV-blood ratio, patient means.
  For each calibrated model (prior, fit): difference from the assumed table (step 02 definition) and from the
  measured-parameter model (step 02). G met for a model if the two-level CI of (model - assumed) is below 0.

Generators (seeds 42-46; step 03 settings: U-Net base 64, 3000 updates, batch 16, lr 1e-3, checkpoint by
fixed-noise dev denoising loss):
  A_none   image-space mask-conditioned DDPM on real cine (as step 03 A_none)
  MAP_T1   mask-conditioned DDPM of log T1 maps (MOLLI slices)
  MAP_T2PD mask-conditioned DDPM of log T2 and relative M0 maps (T2-prep slices)
Banks: every training cine mask x 2 draws (DDIM 50 steps, draw seeds 1701/1702 as step 03). The T1 and T2/PD
maps for a mask are drawn independently (both conditioned on the same mask).
Rendered arms (same maps and same acquisition draws within a seed):
  P_fit        fitted blood calibration + full acquisition model (B0, B1, coils, noise, resolution, motion)
  P_prior      a-priori blood calibration + full acquisition model
  P_fit_ideal  fitted blood calibration, on-resonance, nominal flip, no acquisition model (ablation)
Acquisition (CMRx cine): TR 3.6 ms, TE 1.6 ms, flip 44 deg, alternating RF phase.
A-priori field ranges (crop ~2.5 heart widths, coordinates x, y in [-1, 1]):
  B0 (Hz) = c0 + c1 x + c2 y + c3 (x^2 + y^2 - 2/3); c0 ~ U(-40, 40), c1, c2 ~ U(-50, 50), c3 ~ U(-30, 30)
  B1 = g (1 + a1 x + a2 y + a3 (x^2 + y^2 - 2/3)), clipped 0.6-1.3; g ~ U(0.85, 1.05), a ~ U(-0.10, 0.10)
Segmenters (step 04 settings, 50% synthetic per batch, checkpoint by cine dev macro Dice):
  real_only, real+A_none, real+P_fit, real+P_prior, real+P_fit_ideal; seeds 42-46.

Test (user choice): CMRx in-domain cine test set (20 patients, scored once).
PRIMARY (Holm over the two): real+P_fit - real+A_none and real+P_prior - real+A_none, patient-level macro Dice;
  each met if Holm sign-flip p < 0.05 AND two-level (patients x seeds) 95% CI lower bound > 0.
Secondary (all reported): each real+P - real_only; real+A_none - real_only; P_fit - P_fit_ideal (acquisition
  physics); P_fit - P_prior (calibration); per class; generation checks per bank vs A_none: frozen step-03
  scorer Dice against the conditioning mask, and contrast error |log(myo/LV ratio) - log(median real train ratio)|.
Budget (user: about 3 h A100): the run stops after the seed in progress once 180 min are used; complete seeds
only are analysed and their number reported. Resumable.

Run (Colab, A100):  !cd /content/cmrx_code && python cmrx_11_physics_fixed.py
"""
import copy, csv, datetime, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmrx_config as C
import cmrx_lib as L
import cmrx_torch as T

SMOKE = C.SMOKE
SEEDS = [42, 43] if SMOKE else [42, 43, 44, 45, 46]
DRAW_SEEDS = (1701, 1702)
BUDGET_MIN = float(os.environ.get("CMRX11_BUDGET_MIN", "180"))
OUT = os.path.join(C.WORK, "physics_fixed")
ROWS, GROWS = os.path.join(OUT, "seg_results.csv"), os.path.join(OUT, "gen_checks.csv")
HEADER = ["arm", "seed", "pid", "key", "RV", "MYO", "LV", "macro"]
REND_ARMS = ["P_fit", "P_prior", "P_fit_ideal"]
BANK_ARMS = ["A_none"] + REND_ARMS
SEG_ARMS = ["real_only"] + [f"real+{a}" for a in BANK_ARMS]

TR, TE, FLIP = C.CINE_TR_MS, C.CINE_TE_MS, C.CINE_FLIP_DEG
T1_BLOOD, T2_BLOOD, PHI_PRIOR = 1900.0, 250.0, 0.20
PHI_GRID = np.round(np.arange(0.0, 1.0, 0.01), 2)
T1_CODE, T2_CODE, M0_MAX = (np.log(200.0), np.log(3000.0)), (np.log(15.0), np.log(400.0)), 2.0
T1_GRID = np.exp(np.linspace(np.log(30.0), np.log(4000.0), 120))


# ================================================================== bSSFP steady state (exact, per voxel)
def bssfp_complex(t1, t2, pd, flip_deg, df_hz):
    """Alternating-phase bSSFP steady state at TE, solved from the Bloch matrices (no closed form).
    All inputs broadcast to one shape; returns complex transverse magnetisation of that shape."""
    t1, t2, pd, fa, df = np.broadcast_arrays(*[np.asarray(v, np.float64) for v in (t1, t2, pd, flip_deg, df_hz)])
    shp = t1.shape
    t1, t2, pd, fa, df = [v.ravel() for v in (t1, t2, pd, fa, df)]
    n = t1.size
    a = np.deg2rad(fa)
    th = 2 * np.pi * df * TR / 1000.0 + np.pi
    E1, E2 = np.exp(-TR / np.maximum(t1, 1.0)), np.exp(-TR / np.maximum(t2, 1.0))
    R = np.zeros((n, 3, 3)); c, s = np.cos(a), np.sin(a)
    R[:, 0, 0] = 1; R[:, 1, 1] = c; R[:, 1, 2] = s; R[:, 2, 1] = -s; R[:, 2, 2] = c
    EP = np.zeros((n, 3, 3)); ct, st = np.cos(th), np.sin(th)
    EP[:, 0, 0] = E2 * ct; EP[:, 0, 1] = -E2 * st; EP[:, 1, 0] = E2 * st; EP[:, 1, 1] = E2 * ct; EP[:, 2, 2] = E1
    b = np.zeros((n, 3, 1)); b[:, 2, 0] = (1 - E1) * pd
    M = np.linalg.solve(np.eye(3)[None] - R @ EP, R @ b)[:, :, 0]
    mxy = (M[:, 0] + 1j * M[:, 1]) * np.exp(-TE / np.maximum(t2, 1.0)) * np.exp(1j * th * TE / TR)
    return mxy.reshape(shp)


def blood_signal(t1, t2, pd, flip_deg, df_hz, phi):
    ss = bssfp_complex(t1, t2, pd, flip_deg, df_hz)
    fresh = np.asarray(pd) * np.sin(np.deg2rad(np.asarray(flip_deg)) / 2)
    ph = np.exp(1j * np.angle(ss))
    return (1 - phi) * ss + phi * fresh * ph


# ================================================================== calibration gate
def ratio_rows(cine, params):
    """Observed myocardium / LV-blood ratios per cine slice (raw images, eroded regions; as step 02)."""
    out = []
    for raw, lab, pid, key, sp in zip(cine["raw"], cine["lab"], cine["pid"], cine["key"], cine["split"]):
        m = L.region_means(raw, lab)
        if np.isnan(m["MYO"]) or np.isnan(m["LV"]) or m["LV"] <= 0 or pid not in params:
            continue
        out.append({"pid": pid, "key": key, "split": sp, "obs": m["MYO"] / m["LV"]})
    return out


def predicted_ratio(p, model, phi=None):
    myo = abs(bssfp_complex(*p["MYO"], FLIP, 0.0))
    if model == "measured":
        blood = abs(bssfp_complex(*p["LV"], FLIP, 0.0))
    else:
        blood = abs(blood_signal(T1_BLOOD, T2_BLOOD, 1.0, FLIP, 0.0, phi))
    return float(myo / blood)


def calibrate(rows, params):
    av = L.assumed_vectors()
    assumed = float(np.exp(np.mean(np.log(av[:, 1] / av[:, 2]))))
    train = [r for r in rows if r["split"] == "train"]
    loss = [np.mean([abs(np.log(r["obs"] / predicted_ratio(params[r["pid"]], "cal", phi))) for r in train])
            for phi in PHI_GRID]
    phi_fit = float(PHI_GRID[int(np.argmin(loss))])
    models = {"assumed": lambda p: assumed, "measured": lambda p: predicted_ratio(p, "measured"),
              "prior": lambda p: predicted_ratio(p, "cal", PHI_PRIOR), "fit": lambda p: predicted_ratio(p, "cal", phi_fit)}
    res = {"phi_fit": phi_fit, "phi_prior": PHI_PRIOR, "fit_loss_curve": dict(zip(PHI_GRID.tolist(), loss)),
           "assumed_ratio": assumed}
    for split in ("train", "dev"):
        per = {}
        for r in rows:
            if r["split"] != split:
                continue
            for name, f in models.items():
                per.setdefault(name, {}).setdefault(r["pid"], []).append(abs(np.log(r["obs"] / f(params[r["pid"]]))))
        pids = sorted(per["assumed"])
        err = {k: np.array([np.mean(per[k][p]) for p in pids]) for k in per}
        res[split] = {"n_patients": len(pids), "mean_err": {k: float(v.mean()) for k, v in err.items()}}
        for name in ("prior", "fit"):
            for base in ("assumed", "measured"):
                d = err[name] - err[base]
                mean, ci2, cip = L.two_level_bootstrap(d)
                res[split][f"{name}-{base}"] = {"diff": mean, "ci95": cip, "p_signflip": L.sign_flip_p(d)}
        if split == "dev":
            res["G_met"] = {n: bool(res["dev"][f"{n}-assumed"]["ci95"][1] < 0) for n in ("prior", "fit")}
    return res


# ================================================================== voxel-wise parameter maps
def fit_t1_map(raw, ti, dev=T.DEV):
    """Grid-search Look-Locker fit with polarity restoration at the signal minimum (two candidates).
    raw (w,H,W), ti (w,) ms -> T1 (H,W) ms (NaN where invalid), A (H,W)."""
    o = np.argsort(ti)
    y = torch.as_tensor(np.abs(raw[o]).reshape(len(o), -1).T, dtype=torch.float32, device=dev)   # (V,w)
    t = torch.as_tensor(np.asarray(ti, np.float32)[o], device=dev)
    sc = y.amax(1, keepdim=True).clamp(min=1e-8); y = y / sc
    w = y.shape[1]
    e = torch.exp(-t[None] / torch.as_tensor(T1_GRID, dtype=torch.float32, device=dev)[:, None])   # (G,w)
    Se, See = e.sum(1), (e * e).sum(1)
    det = w * See - Se ** 2
    imin = y.argmin(1)
    best = (torch.full((len(y),), float("inf"), device=dev), None, None, None)
    for shift in (0, 1):
        sign = torch.where(torch.arange(w, device=dev)[None] < (imin + shift)[:, None], -1.0, 1.0)
        ys = y * sign
        Sy, Sey = ys.sum(1), ys @ e.T                                            # (V,), (V,G)
        A = (See[None] * Sy[:, None] - Se[None] * Sey) / det[None]
        B = (Se[None] * Sy[:, None] - w * Sey) / det[None]
        res = ((ys[:, None, :] - A[..., None] + B[..., None] * e[None]) ** 2).sum(-1)   # (V,G)
        r, g = res.min(1)
        take = r < best[0]
        bA = A.gather(1, g[:, None])[:, 0]; bB = B.gather(1, g[:, None])[:, 0]
        best = (torch.where(take, r, best[0]),
                torch.where(take, bA, best[1]) if best[1] is not None else bA,
                torch.where(take, bB, best[2]) if best[2] is not None else bB,
                torch.where(take, g, best[3]) if best[3] is not None else g)
    _, A, B, g = best
    t1s = torch.as_tensor(T1_GRID, dtype=torch.float32, device=dev)[g]
    t1 = t1s * (B / A.clamp(min=1e-8) - 1)
    ok = (A > 0) & (B / A.clamp(min=1e-8) > 1) & (t1 > 100) & (t1 < 4000)
    t1 = torch.where(ok, t1, torch.full_like(t1, float("nan")))
    return t1.reshape(raw.shape[1:]).cpu().numpy(), (A * sc[:, 0]).reshape(raw.shape[1:]).cpu().numpy()


def fit_t2_map(raw, tp):
    """Log-linear mono-exponential T2-prep fit -> T2 (H,W) ms, M0 (H,W)."""
    y = np.log(np.maximum(np.abs(raw).astype(np.float64), 1e-6 * np.abs(raw).max() + 1e-12)).reshape(len(tp), -1)
    x = np.asarray(tp, np.float64)
    xm = x.mean(); ym = y.mean(0)
    slope = ((x - xm)[:, None] * (y - ym)).sum(0) / max(((x - xm) ** 2).sum(), 1e-12)
    m0 = np.exp(ym - slope * xm)
    t2 = np.where(slope < 0, -1.0 / np.minimum(slope, -1e-9), np.nan)
    t2 = np.where((t2 > 5) & (t2 < 3000), t2, np.nan)
    return t2.reshape(raw.shape[1:]), m0.reshape(raw.shape[1:])


def code(v, lo, hi):
    return np.clip((np.log(np.clip(v, np.exp(lo), np.exp(hi))) - lo) / (hi - lo) * 2 - 1, -1, 1).astype(np.float32)


def decode(c, lo, hi):
    return np.exp((np.clip(c, -1, 1) + 1) / 2 * (hi - lo) + lo)


def build_maps(mslices, kind):
    """Returns dict with maps (N,ch,H,W) codes, lab, pid, plus QA numbers."""
    maps, labs, pids, kept, qa = [], [], [], [], []
    for i, s in enumerate(mslices):
        raw, times, lab = np.asarray(s["raw"], np.float32), np.asarray(s["times"], np.float32), s["lab"]
        if kind == "T1":
            t1, A = fit_t1_map(raw, times)
            sig = A > 0.05 * np.nanpercentile(A, 99)
            fill = np.nanmedian(t1[sig]) if np.isfinite(t1[sig]).any() else 1000.0
            t1 = np.where(np.isfinite(t1) & sig, t1, fill)
            m = L.eroded(lab == C.INTERNAL["MYO"])
            qa.append(float(np.median(t1[m])) if m.sum() >= C.MIN_REGION_PIXELS else np.nan)
            maps.append(code(t1, *T1_CODE)[None])
        else:
            t2, m0 = fit_t2_map(raw, times)
            lv = L.eroded(lab == C.INTERNAL["LV"])
            if lv.sum() < C.MIN_REGION_PIXELS:
                continue
            m0r = m0 / max(np.median(m0[lv]), 1e-8)
            t2 = np.where(np.isfinite(t2), t2, 50.0)
            myo = L.eroded(lab == C.INTERNAL["MYO"])
            qa.append(float(np.median(t2[myo])) if myo.sum() >= C.MIN_REGION_PIXELS else np.nan)
            maps.append(np.stack([code(t2, *T2_CODE), (np.clip(m0r, 0, M0_MAX) / M0_MAX * 2 - 1).astype(np.float32)]))
        labs.append(lab); pids.append(s["pid"]); kept.append(i)
    return {"maps": np.stack(maps), "lab": np.stack(labs).astype(np.uint8), "pid": np.array(pids),
            "src": np.array(kept), "qa_myo_median": qa}


# ================================================================== multi-channel diffusion (step 03 settings)
def train_map_generator(X, lab, dX, dlab, seed):
    T.deterministic(seed)
    ch = X.shape[1]
    model = T.UNet(ch + 4, ch, C.GEN_BASE, time=True).to(T.DEV)
    opt = torch.optim.Adam(model.parameters(), lr=C.GEN_LR)
    sch = T.Schedule()
    X, M = torch.as_tensor(X).float(), T.onehot(lab)
    dX, dM = torch.as_tensor(dX).float(), T.onehot(dlab)
    idx, ts, nseed = T.make_batch_stream(len(X), C.GEN_UPDATES, C.GEN_BATCH, seed)
    g = torch.Generator().manual_seed(C.FIXED_NOISE_SEED)
    d_t = torch.randint(0, C.T_STEPS, (len(dX),), generator=g)
    d_n = torch.randn(dX.shape, generator=g)

    @torch.no_grad()
    def dev_loss():
        model.eval(); tot = 0.0
        for s in range(0, len(dX), 64):
            x, m, t, n = dX[s:s + 64].to(T.DEV), dM[s:s + 64].to(T.DEV), d_t[s:s + 64].to(T.DEV), d_n[s:s + 64].to(T.DEV)
            ab = sch.abar[t][:, None, None, None]
            tot += F.mse_loss(model(torch.cat([ab.sqrt() * x + (1 - ab).sqrt() * n, m], 1), t), n, reduction="sum").item()
        model.train()
        return tot / dX.numel()

    best = (dev_loss(), 0, copy.deepcopy(model.state_dict()))
    for step in range(1, C.GEN_UPDATES + 1):
        b = torch.as_tensor(idx[step - 1])
        x, m = X[b].to(T.DEV), M[b].to(T.DEV)
        t = torch.as_tensor(ts[step - 1]).to(T.DEV)
        n = torch.randn(x.shape, generator=torch.Generator().manual_seed(int(nseed[step - 1]))).to(T.DEV)
        ab = sch.abar[t][:, None, None, None]
        loss = F.mse_loss(model(torch.cat([ab.sqrt() * x + (1 - ab).sqrt() * n, m], 1), t), n)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % C.GEN_EVAL_EVERY == 0 or step == C.GEN_UPDATES:
            dl = dev_loss()
            if dl < best[0]:
                best = (dl, step, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    return model, {"best_step": best[1], "best_dev_loss": best[0]}


@torch.no_grad()
def ddim_multi(model, lab, ch, draw_seed, batch=64):
    model.eval()
    sch = T.Schedule()
    steps = torch.linspace(C.T_STEPS - 1, 0, C.DDIM_STEPS).long().tolist()
    g = torch.Generator().manual_seed(draw_seed)
    M = T.onehot(lab)
    noise = torch.randn((len(M), ch) + tuple(lab.shape[1:]), generator=g)
    out = []
    for s in range(0, len(M), batch):
        m, x = M[s:s + batch].to(T.DEV), noise[s:s + batch].to(T.DEV)
        for i, t in enumerate(steps):
            tt = torch.full((len(x),), t, device=T.DEV, dtype=torch.long)
            ab = sch.abar[t]
            eps = model(torch.cat([x, m], 1), tt)
            x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
            ab_prev = sch.abar[steps[i + 1]] if i + 1 < len(steps) else torch.tensor(1.0, device=T.DEV)
            eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
            x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
        out.append(x.clamp(-1, 1).cpu().numpy())
    model.train()
    return np.concatenate(out).astype(np.float32)


# ================================================================== renderer
def fft2c(a):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(a, axes=(-2, -1)), axes=(-2, -1), norm="ortho"), axes=(-2, -1))


def ifft2c(k):
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k, axes=(-2, -1)), axes=(-2, -1), norm="ortho"), axes=(-2, -1))


def norm_img(a):
    lo, hi = np.percentile(a, C.NORM_PERCENTILES)
    return (np.clip((a - lo) / max(hi - lo, 1e-8), 0, 1) * 2 - 1).astype(np.float32)


def upsample_complex(m, size):
    return L._resize_bilinear(m.real.astype(np.float32), size) + 1j * L._resize_bilinear(m.imag.astype(np.float32), size)


def draw_acquisition(rng, coil_recs, size):
    rec = coil_recs[rng.integers(len(coil_recs))]
    zi = rng.integers(rec["sens"].shape[0])
    y, x = np.meshgrid(np.linspace(-1, 1, size), np.linspace(-1, 1, size), indexing="ij")
    q = x ** 2 + y ** 2 - 2.0 / 3.0
    c = [rng.uniform(-40, 40), rng.uniform(-50, 50), rng.uniform(-50, 50), rng.uniform(-30, 30)]
    a = [rng.uniform(-0.1, 0.1) for _ in range(3)]
    gain = rng.uniform(0.85, 1.05)
    n_seg = int(rng.integers(8, 17))
    sd = rng.uniform(0.0, 1.0) * size / rec["native_side"]
    return {"pid": rec["pid"], "sens": rec["sens"][zi], "snr": rec["snr_blood"], "side": rec["native_side"],
            "b0": c[0] + c[1] * x + c[2] * y + c[3] * q,
            "b1": np.clip(gain * (1 + a[0] * x + a[1] * y + a[2] * q), 0.6, 1.3),
            "n_seg": n_seg, "shifts": rng.normal(0, sd, (n_seg, 2)), "noise_seed": int(rng.integers(2 ** 31 - 1))}


def render(t1, t2, m0, lab, phi, acq, full):
    """Maps (H,W) in ms / relative M0; lab internal labels. full=False: on-resonance, nominal flip, magnitude only."""
    blood = (lab == C.INTERNAL["LV"]) | (lab == C.INTERNAL["RV"])
    t1, t2 = np.where(blood, T1_BLOOD, t1), np.where(blood, T2_BLOOD, t2)
    fa = FLIP * (acq["b1"] if full else 1.0)
    df = acq["b0"] if full else 0.0
    img = np.where(blood, blood_signal(t1, t2, m0, fa, df, phi), bssfp_complex(t1, t2, m0, fa, df))
    if not full:
        return norm_img(np.abs(img))
    H = img.shape[0]
    lv = L.eroded(lab == C.INTERNAL["LV"])
    level = float(np.abs(img[lv]).mean()) if lv.sum() >= C.MIN_REGION_PIXELS else float(np.percentile(np.abs(img), 95))
    sigma = level / max(acq["snr"], 1e-3)
    keep = np.zeros((H, H), bool)
    s = int(min(acq["side"], H)); o = (H - s) // 2
    keep[o:o + s, o:o + s] = True
    sens = np.stack([upsample_complex(c, H) for c in acq["sens"]])
    rss = np.sqrt((np.abs(sens) ** 2).sum(0, keepdims=True))
    sens = np.where(rss > 1e-3, sens / np.maximum(rss, 1e-3), 1.0 / np.sqrt(len(sens)))   # padded border: uniform
    ky = np.fft.fftshift(np.fft.fftfreq(H))[:, None] * np.ones((1, H))
    kx = np.ones((H, 1)) * np.fft.fftshift(np.fft.fftfreq(H))[None, :]
    K0 = fft2c(img)
    seg_of_line = np.minimum((np.arange(H) * acq["n_seg"]) // H, acq["n_seg"] - 1)
    Kc = np.zeros((len(sens), H, H), np.complex128)
    for sgi in range(acq["n_seg"]):
        dy, dx = acq["shifts"][sgi]
        obj = ifft2c(K0 * np.exp(-2j * np.pi * (ky * dy + kx * dx)))
        lines = seg_of_line == sgi
        Kc[:, lines, :] = fft2c(sens * obj[None])[:, lines, :]
    rng = np.random.default_rng(acq["noise_seed"])
    sk = sigma * H / np.sqrt(keep.sum())
    Kc = (Kc + sk / np.sqrt(2) * (rng.standard_normal(Kc.shape) + 1j * rng.standard_normal(Kc.shape))) * keep[None]
    return norm_img(np.sqrt((np.abs(ifft2c(Kc)) ** 2).sum(0)))


def render_bank(t1c, t2pdc, labs, phi, acqs, full):
    out = np.empty(labs.shape, np.float32)
    for i in range(len(labs)):
        t1 = decode(t1c[i, 0], *T1_CODE)
        t2 = decode(t2pdc[i, 0], *T2_CODE)
        m0 = (np.clip(t2pdc[i, 1], -1, 1) + 1) / 2 * M0_MAX
        out[i] = render(t1, t2, m0, labs[i], phi, acqs[i], full)
    return out


# ================================================================== bookkeeping
def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return list(csv.DictReader(fh))


def append(path, rows, header):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        if new:
            w.writeheader()
        w.writerows(rows)


def ratio01(img, lab):
    u = (img + 1) / 2
    my, lv = L.eroded(lab == C.INTERNAL["MYO"]), L.eroded(lab == C.INTERNAL["LV"])
    if my.sum() < C.MIN_REGION_PIXELS or lv.sum() < C.MIN_REGION_PIXELS or u[lv].mean() <= 0:
        return np.nan
    return float(u[my].mean() / u[lv].mean())


def qa_figure(labs, real_like, banks, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pick = np.linspace(0, len(labs) - 1, 4).astype(int)
    cols = ["mask"] + BANK_ARMS
    fig, ax = plt.subplots(len(pick), len(cols), figsize=(2.3 * len(cols), 2.3 * len(pick)))
    for r, i in enumerate(pick):
        ax[r, 0].imshow(labs[i], vmin=0, vmax=3)
        for k, arm in enumerate(BANK_ARMS):
            ax[r, k + 1].imshow(banks[arm][0][i], cmap="gray", vmin=-1, vmax=1)
            ax[r, k + 1].set_title(arm, fontsize=8)
        for a in ax[r]:
            a.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


# ================================================================== run
def load_parts():
    d = np.load(os.path.join(C.WORK, "cine_slices.npz"))
    cine = {k: d[k] for k in ("img", "raw", "lab", "pid", "key", "split")}
    parts = {s: {k: v[cine["split"] == s] for k, v in cine.items()} for s in ("train", "dev", "test")}
    return cine, parts


def prepare(split):
    mp = os.path.join(OUT, "maps.npz")
    if os.path.exists(mp):
        z = np.load(mp, allow_pickle=True)
        return z["T1"].item(), z["T2PD"].item()
    md = np.load(os.path.join(C.WORK, "mapping_physics", "mapping_slices.npz"), allow_pickle=True)
    t0 = time.time()
    t1 = build_maps(list(md["T1map"]), "T1")
    t2 = build_maps(list(md["T2map"]), "T2PD")
    qa = {"T1_slices": len(t1["maps"]), "T2PD_slices": len(t2["maps"]),
          "myo_T1_median_ms": float(np.nanmedian(t1["qa_myo_median"])),
          "myo_T2_median_ms": float(np.nanmedian(t2["qa_myo_median"])), "minutes": (time.time() - t0) / 60}
    fp = os.path.join(C.WORK, "mapping_physics", "molli_fits.npz")
    if os.path.exists(fp):   # agreement with step 08 voxel fits on training slices (QA only)
        fits = np.load(fp)["fits"]
        tr_sl = [s for s in md["T1map"] if s["pid"] in set(split["train"])]
        diffs = []
        for s, f in zip(tr_sl, fits):
            m = L.eroded(s["lab"] == C.INTERNAL["MYO"])
            if m.sum() < C.MIN_REGION_PIXELS:
                continue
            A, B, Ts = f
            t1ref = Ts * (B / np.maximum(A, 1e-8) - 1)
            t1new, _ = fit_t1_map(np.asarray(s["raw"], np.float32), np.asarray(s["times"], np.float32))
            diffs.append(float(np.nanmedian(t1new[m]) / np.nanmedian(t1ref[m]) - 1))
        qa["T1_vs_step08_median_rel_diff"] = float(np.nanmedian(diffs)) if diffs else None
    np.savez_compressed(mp, T1=np.array(t1, dtype=object), T2PD=np.array(t2, dtype=object))
    L.save_json(qa, os.path.join(OUT, "maps_qa.json"))
    print("maps:", qa, flush=True)
    return t1, t2


def run():
    t_start = time.time()
    L.ensure(OUT)
    split = L.load_json(os.path.join(C.WORK, "split.json"))
    cine, parts = load_parts()
    tr, dv, te = parts["train"], parts["dev"], parts["test"]
    with open(os.path.join(C.WORK, "tissue_params.csv")) as fh:
        params = {r["pid"]: L.subject_params(r) for r in csv.DictReader(fh)}
    coil = list(np.load(os.path.join(C.WORK, "multicoil", "coil_info.npz"), allow_pickle=True)["recs"])
    coil_tr = [r for r in coil if r["pid"] in set(split["train"]) and np.isfinite(r["snr_blood"])]
    if not coil_tr:
        raise SystemExit("No training subjects in multicoil/coil_info.npz: run step 11a first.")
    plan = os.path.join(OUT, "plan.json")
    if not os.path.exists(plan):
        L.save_json({"written_utc": datetime.datetime.utcnow().isoformat(timespec="seconds"),
                     "script_sha256": L.sha256(os.path.abspath(__file__)), "doc": __doc__,
                     "n_coil_subjects_train": len(coil_tr), "n_train": len(tr["img"]), "n_dev": len(dv["img"]),
                     "n_test": len(te["img"])}, plan)

    # ---- gate G (calibration) before any generator
    gp = os.path.join(OUT, "gate.json")
    if os.path.exists(gp):
        gate = L.load_json(gp)
    else:
        gate = calibrate(ratio_rows(cine, params), params)
        L.save_json(gate, gp)
    phi_fit = gate["phi_fit"]
    print(f"gate: phi_fit {phi_fit:.2f}; dev mean errors {gate['dev']['mean_err']}; G met {gate['G_met']}", flush=True)

    mt1, mt2 = prepare(split)
    sel = lambda d, s: np.isin(d["pid"], split[s])
    X1, L1 = mt1["maps"][sel(mt1, "train")], mt1["lab"][sel(mt1, "train")]
    X2, L2 = mt2["maps"][sel(mt2, "train")], mt2["lab"][sel(mt2, "train")]
    dX1, dL1 = mt1["maps"][sel(mt1, "dev")], mt1["lab"][sel(mt1, "dev")]
    dX2, dL2 = mt2["maps"][sel(mt2, "dev")], mt2["lab"][sel(mt2, "dev")]

    scorer = T.UNet(1, 4, C.SEG_BASE, time=False).to(T.DEV)
    sp = os.path.join(C.WORK, "models", "scorer.pt")
    if os.path.exists(sp):
        scorer.load_state_dict(torch.load(sp, map_location=T.DEV))
    else:
        sp = os.path.join(OUT, "scorer.pt")
        if os.path.exists(sp):
            scorer.load_state_dict(torch.load(sp, map_location=T.DEV))
        else:
            scorer, _ = T.train_segmenter(tr["img"], tr["lab"], None, None, dv["img"], dv["lab"],
                                          C.SCORER_SEED, L.dice_per_class, lambda h: None)
            torch.save(scorer.state_dict(), sp)
    ref_ratio = float(np.nanmedian([ratio01(i, l) for i, l in zip(tr["img"], tr["lab"])]))

    seg_done = {(r["arm"], r["seed"]) for r in read_rows(ROWS)}
    for seed in SEEDS:
        if (time.time() - t_start) / 60 > BUDGET_MIN:
            print(f"budget of {BUDGET_MIN:.0f} min used: stopping before seed {seed}", flush=True)
            break
        banks = {}
        sd = os.path.join(OUT, f"s{seed}")
        L.ensure(sd)
        bp = os.path.join(sd, "banks.npz")
        if os.path.exists(bp):
            z = np.load(bp)
            banks = {a: z[a].astype(np.float32) for a in BANK_ARMS}
        else:
            t0 = time.time()
            gA, infoA = T.train_generator(tr["img"], tr["lab"], T.eroded_masks(tr["lab"]), None, None,
                                          dv["img"], dv["lab"], seed, False, lambda h: None)
            banks["A_none"] = np.stack([T.ddim_sample(gA, tr["lab"], ds) for ds in DRAW_SEEDS])
            del gA
            g1, info1 = train_map_generator(X1, L1, dX1, dL1, seed)
            m1 = np.stack([ddim_multi(g1, tr["lab"], 1, ds) for ds in DRAW_SEEDS]); del g1
            g2, info2 = train_map_generator(X2, L2, dX2, dL2, seed)
            m2 = np.stack([ddim_multi(g2, tr["lab"], 2, ds + 50) for ds in DRAW_SEEDS]); del g2
            t_gen = (time.time() - t0) / 60
            for arm in REND_ARMS:
                banks[arm] = np.empty((len(DRAW_SEEDS),) + tr["lab"].shape, np.float32)
            for j in range(len(DRAW_SEEDS)):
                rng = np.random.default_rng([seed, j, 11])
                acqs = [draw_acquisition(rng, coil_tr, tr["lab"].shape[1]) for _ in range(len(tr["lab"]))]
                banks["P_fit"][j] = render_bank(m1[j], m2[j], tr["lab"], phi_fit, acqs, True)
                banks["P_prior"][j] = render_bank(m1[j], m2[j], tr["lab"], PHI_PRIOR, acqs, True)
                banks["P_fit_ideal"][j] = render_bank(m1[j], m2[j], tr["lab"], phi_fit, acqs, False)
            np.savez_compressed(bp, **{a: banks[a].astype(np.float16) for a in BANK_ARMS})
            np.savez_compressed(os.path.join(sd, "maps_bank.npz"), T1=m1.astype(np.float16), T2PD=m2.astype(np.float16))
            L.save_json({"A_none": infoA["best_step"], "MAP_T1": info1, "MAP_T2PD": info2,
                         "gen_minutes": t_gen, "total_minutes": (time.time() - t0) / 60}, os.path.join(sd, "gen_log.json"))
            rows = []
            for arm in BANK_ARMS:
                imgs = banks[arm].reshape(-1, *tr["lab"].shape[1:])
                labs = np.concatenate([tr["lab"]] * len(DRAW_SEEDS))
                keys = [f"{k}_d{j}" for j in range(len(DRAW_SEEDS)) for k in tr["key"]]
                pids = np.concatenate([tr["pid"]] * len(DRAW_SEEDS))
                pred = T.predict(scorer, imgs)
                for q, (p, l, k, im) in enumerate(zip(pred, labs, keys, imgs)):
                    dc = L.dice_per_class(p, l)
                    r = ratio01(im, l)
                    rows.append({"arm": arm, "seed": seed, "pid": pids[q], "key": k, "scorer_macro": dc["macro"],
                                 "contrast_err": abs(np.log(r / ref_ratio)) if np.isfinite(r) and r > 0 else np.nan})
            append(GROWS, rows, list(rows[0].keys()))
            for arm in BANK_ARMS:
                v = [r for r in rows if r["arm"] == arm]
                print(f"bank {arm} seed {seed}: scorer Dice {np.nanmean([r['scorer_macro'] for r in v]):.3f}, "
                      f"contrast err {np.nanmean([r['contrast_err'] for r in v]):.3f}", flush=True)
            if seed == SEEDS[0]:
                qa_figure(tr["lab"], tr["img"], banks, os.path.join(OUT, "bank_examples.png"))
        for arm in SEG_ARMS:
            if (arm, str(seed)) in seg_done:
                continue
            t0 = time.time()
            si = sl = None
            if arm != "real_only":
                b = banks[arm.split("+", 1)[1]]
                si = b.reshape(-1, *b.shape[2:]).astype(np.float32)
                sl = np.concatenate([tr["lab"]] * b.shape[0])
            model, info = T.train_segmenter(tr["img"], tr["lab"], si, sl, dv["img"], dv["lab"],
                                            seed, L.dice_per_class, lambda h: None)
            pred = T.predict(model, te["img"])
            rows = [{"arm": arm, "seed": seed, "pid": p, "key": k, **L.dice_per_class(q, l)}
                    for q, l, p, k in zip(pred, te["lab"], te["pid"], te["key"])]
            append(ROWS, rows, HEADER)
            print(f"seg {arm} seed {seed}: dev {info['best_dev_macro']:.3f}, test "
                  f"{np.nanmean([r['macro'] for r in rows]):.3f}, {(time.time() - t0) / 60:.1f} min", flush=True)
        print(f"seed {seed} done at {(time.time() - t_start) / 60:.1f} min", flush=True)


# ================================================================== analysis
def matrix(rows, arm, seeds, col="macro"):
    acc = {}
    for r in rows:
        if r["arm"] == arm and int(r["seed"]) in seeds:
            v = float(r[col]) if r[col] not in ("", "nan") else np.nan
            acc.setdefault(r["pid"], {}).setdefault(int(r["seed"]), []).append(v)
    pids = sorted(acc)
    return pids, np.array([[np.nanmean(acc[p].get(s, [np.nan])) for s in seeds] for p in pids])


def compare(rows, a, b, seeds, col="macro"):
    pa, ma = matrix(rows, a, seeds, col)
    pb, mb = matrix(rows, b, seeds, col)
    assert pa == pb
    diff = ma - mb
    mean, ci2, cip = L.two_level_bootstrap(diff)
    return {"a": a, "b": b, "measure": col, "mean_a": float(np.nanmean(ma)), "mean_b": float(np.nanmean(mb)),
            "mean_diff": mean, "ci95_two_level": ci2, "ci95_patient": cip,
            "p_signflip": L.sign_flip_p(np.nanmean(diff, axis=1)),
            "per_seed_mean_diff": np.nanmean(diff, axis=0).tolist(), "n_patients": len(pa)}


def analyse():
    rows, grows = read_rows(ROWS), read_rows(GROWS)
    seeds = [s for s in SEEDS if all(any(r["arm"] == a and int(r["seed"]) == s for r in rows) for a in SEG_ARMS)]
    R = {"seeds_analysed": seeds}
    prim = {"P_fit": compare(rows, "real+P_fit", "real+A_none", seeds),
            "P_prior": compare(rows, "real+P_prior", "real+A_none", seeds)}
    adj = L.holm({k: v["p_signflip"] for k, v in prim.items()})
    for k, v in prim.items():
        v["p_holm"] = adj[k]
        v["primary_met"] = bool(adj[k] < 0.05 and v["ci95_two_level"][0] > 0)
        R[f"PRIMARY {k}"] = v
    for a in BANK_ARMS:
        R[f"real+{a} - real_only"] = compare(rows, f"real+{a}", "real_only", seeds)
    R["acquisition physics: P_fit - P_fit_ideal"] = compare(rows, "real+P_fit", "real+P_fit_ideal", seeds)
    R["calibration: P_fit - P_prior"] = compare(rows, "real+P_fit", "real+P_prior", seeds)
    for c in ("RV", "MYO", "LV"):
        R[f"class {c}: P_fit - A_none"] = compare(rows, "real+P_fit", "real+A_none", seeds, c)
    for a in REND_ARMS:
        R[f"generation scorer Dice: {a} - A_none"] = compare(grows, a, "A_none", seeds, "scorer_macro")
        R[f"generation contrast error: {a} - A_none"] = compare(grows, a, "A_none", seeds, "contrast_err")
    L.save_json(R, os.path.join(OUT, "results.json"))
    lines = [f"Seeds analysed: {seeds}", "",
             "| Comparison | Mean a | Mean b | Difference | 95% two-level CI | p |", "|---|---|---|---|---|---|"]
    for k, r in R.items():
        if isinstance(r, dict):
            p = r.get("p_holm", r["p_signflip"])
            lines.append(f"| {k} ({r['a']} - {r['b']}, {r['measure']}) | {r['mean_a']:.4f} | {r['mean_b']:.4f} | "
                         f"{r['mean_diff']:+.4f} | {r['ci95_two_level'][0]:+.4f} to {r['ci95_two_level'][1]:+.4f} | {p:.4f} |")
    lines.append("\nPrimary met: " + ", ".join(f"{k}: {R[f'PRIMARY {k}']['primary_met']}" for k in prim))
    with open(os.path.join(OUT, "results.md"), "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    if "--analyse-only" not in sys.argv:
        run()
    analyse()
