"""PyTorch parts: generator, physics loss, DDIM sampling, segmenters."""
import copy, math, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

import cmrx_config as C

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def deterministic(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed); np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def onehot(lab):
    """uint8 (N, H, W) labels -> float (N, 4, H, W)."""
    t = torch.as_tensor(lab, dtype=torch.long)
    return F.one_hot(t, 4).permute(0, 3, 1, 2).float()


def eroded_masks(lab):
    """(N, H, W) internal labels -> (N, 3, H, W) eroded masks ordered RV, MYO, LV."""
    out = np.zeros((lab.shape[0], 3) + lab.shape[1:], np.float32)
    for i, l in enumerate(lab):
        for j, v in enumerate((C.INTERNAL["RV"], C.INTERNAL["MYO"], C.INTERNAL["LV"])):
            m = l == v
            out[i, j] = ndimage.binary_erosion(m, np.ones((3, 3), bool), iterations=C.ERODE_PIXELS) if C.ERODE_PIXELS else m
    return out


# ============================================================== U-Nets
class TimeEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim * 4))

    def forward(self, t):
        half = self.dim // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        a = t.float()[:, None] * f[None]
        return self.mlp(torch.cat([a.sin(), a.cos()], 1))


class ResBlock(nn.Module):
    def __init__(self, cin, cout, tdim=None):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(min(8, cin), cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(min(8, cout), cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout) if tdim else None
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, te=None):
        h = self.c1(F.silu(self.n1(x)))
        if self.t is not None:
            h = h + self.t(te)[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    """Small U-Net. time=True for the diffusion generator, False for segmenters."""
    def __init__(self, cin, cout, base, time=True, mults=(1, 2, 4, 4)):
        super().__init__()
        self.time = TimeEmb(base) if time else None
        tdim = base * 4 if time else None
        chs = [base * m for m in mults]
        self.inp = nn.Conv2d(cin, chs[0], 3, padding=1)
        self.down, self.pool = nn.ModuleList(), nn.ModuleList()
        c = chs[0]
        for i, ch in enumerate(chs):
            self.down.append(nn.ModuleList([ResBlock(c, ch, tdim), ResBlock(ch, ch, tdim)]))
            c = ch
            self.pool.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1) if i < len(chs) - 1 else nn.Identity())
        self.mid = nn.ModuleList([ResBlock(c, c, tdim), ResBlock(c, c, tdim)])
        self.up = nn.ModuleList()
        for i, ch in reversed(list(enumerate(chs))):
            self.up.append(nn.ModuleList([ResBlock(c + ch, ch, tdim), ResBlock(ch, ch, tdim)]))
            c = ch
        self.out = nn.Sequential(nn.GroupNorm(min(8, c), c), nn.SiLU(), nn.Conv2d(c, cout, 3, padding=1))

    def forward(self, x, t=None):
        te = self.time(t) if self.time is not None else None
        h = self.inp(x)
        skips = []
        for (b1, b2), pool in zip(self.down, self.pool):
            h = b2(b1(h, te), te)
            skips.append(h)
            h = pool(h)
        for b in self.mid:
            h = b(h, te)
        for (b1, b2), s in zip(self.up, reversed(skips)):
            if h.shape[-1] != s.shape[-1]:
                h = F.interpolate(h, size=s.shape[-2:], mode="nearest")
            h = b2(b1(torch.cat([h, s], 1), te), te)
        return self.out(h)


# ============================================================== diffusion
class Schedule:
    def __init__(self):
        b = torch.linspace(*C.BETA_RANGE, C.T_STEPS, dtype=torch.float64)
        self.abar = torch.cumprod(1 - b, 0).float().to(DEV)


def physics_loss(x0, emask, abar_t, targets, tmask):
    """Thesis soft-minimum term.
    x0: (B,1,H,W) predicted clean image in [-1,1]; emask: (B,3,H,W) eroded RV/MYO/LV masks;
    abar_t: (B,); targets: (B,J,3) in [0,1] space; tmask: (B,J) valid targets.
    Returns (loss, n_eligible)."""
    u = (x0.clamp(-1, 1) + 1) / 2
    cnt = emask.sum((2, 3))                                           # (B,3)
    means = (u * emask).sum((2, 3)) / cnt.clamp(min=1)                # (B,3)
    elig_c = (cnt >= C.MIN_REGION_PIXELS).float()
    img_ok = (elig_c[:, 1] > 0) & ((elig_c[:, 0] + elig_c[:, 2]) > 0) & (abar_t >= C.ALPHA_BAR_MIN)
    if img_ok.sum() == 0:
        return x0.sum() * 0.0, 0
    err = ((means[:, None, :] - targets) ** 2 * elig_c[:, None, :]).sum(-1) / elig_c.sum(-1, keepdim=True).clamp(min=1)
    tau = C.TAU
    big = torch.finfo(err.dtype).max / 4
    z = torch.where(tmask > 0, -err / tau, torch.full_like(err, -big))
    J = tmask.sum(1).clamp(min=1)
    Fv = -tau * (torch.logsumexp(z, 1) - torch.log(J))                # (B,)
    w = abar_t * img_ok.float()
    return (w * Fv).sum() / img_ok.float().sum(), int(img_ok.sum())


def make_batch_stream(n_items, n_updates, batch, seed):
    """Shared within a seed across arms: indices, timesteps and noise seeds."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_items, (n_updates, batch))
    ts = rng.integers(0, C.T_STEPS, (n_updates, batch))
    nseed = rng.integers(0, 2 ** 31 - 1, n_updates)
    return idx, ts, nseed


def train_generator(img, lab, emask, targets, tmask, dev_img, dev_lab, seed, use_phys, log):
    """img (N,H,W) [-1,1]; lab (N,H,W); emask (N,3,H,W); targets (N,J,3) or None; tmask (N,J)."""
    deterministic(seed)
    model = UNet(1 + 4, 1, C.GEN_BASE, time=True).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=C.GEN_LR)
    sch = Schedule()
    X = torch.as_tensor(img[:, None]).float()
    M = onehot(lab)
    E = torch.as_tensor(emask)
    T = torch.as_tensor(targets) if targets is not None else None
    TM = torch.as_tensor(tmask) if tmask is not None else None
    idx, ts, nseed = make_batch_stream(len(X), C.GEN_UPDATES, C.GEN_BATCH, seed)

    # fixed-noise development loss for checkpoint selection (no physics)
    g = torch.Generator().manual_seed(C.FIXED_NOISE_SEED)
    dX, dM = torch.as_tensor(dev_img[:, None]).float(), onehot(dev_lab)
    d_t = torch.randint(0, C.T_STEPS, (len(dX),), generator=g)
    d_n = torch.randn(dX.shape, generator=g)

    @torch.no_grad()
    def dev_loss():
        model.eval(); tot = 0.0
        for s in range(0, len(dX), 64):
            x, m, t, n = dX[s:s + 64].to(DEV), dM[s:s + 64].to(DEV), d_t[s:s + 64].to(DEV), d_n[s:s + 64].to(DEV)
            ab = sch.abar[t][:, None, None, None]
            xt = ab.sqrt() * x + (1 - ab).sqrt() * n
            tot += F.mse_loss(model(torch.cat([xt, m], 1), t), n, reduction="sum").item()
        model.train()
        return tot / dX.numel()

    best = (dev_loss(), 0, copy.deepcopy(model.state_dict()))
    hist = []
    for step in range(1, C.GEN_UPDATES + 1):
        b = torch.as_tensor(idx[step - 1])
        x, m = X[b].to(DEV), M[b].to(DEV)
        t = torch.as_tensor(ts[step - 1]).to(DEV)
        n = torch.randn(x.shape, generator=torch.Generator().manual_seed(int(nseed[step - 1]))).to(DEV)
        ab = sch.abar[t]
        xt = ab.sqrt()[:, None, None, None] * x + (1 - ab).sqrt()[:, None, None, None] * n
        eps = model(torch.cat([xt, m], 1), t)
        l_den = F.mse_loss(eps, n)
        loss, n_el, gr = l_den, 0, np.nan
        if use_phys:
            x0 = (xt - (1 - ab).sqrt()[:, None, None, None] * eps) / ab.sqrt()[:, None, None, None]
            l_phys, n_el = physics_loss(x0, E[b].to(DEV), ab, T[b].to(DEV), TM[b].to(DEV))
            loss = l_den + C.PHYS_COEF * l_phys / C.PHYS_SCALE ** 2
            if step % C.GEN_EVAL_EVERY == 0 and n_el > 0:   # gradient-activity diagnostic
                p0 = next(model.parameters())
                g1 = torch.autograd.grad(l_den, p0, retain_graph=True)[0].norm().item()
                g2 = torch.autograd.grad(C.PHYS_COEF * l_phys / C.PHYS_SCALE ** 2, p0, retain_graph=True)[0].norm().item()
                gr = g2 / max(g1, 1e-12)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % C.GEN_EVAL_EVERY == 0 or step == C.GEN_UPDATES:
            dl = dev_loss()
            hist.append({"step": step, "dev_loss": dl, "train_den": l_den.item(),
                         "eligible_frac": n_el / C.GEN_BATCH, "phys_to_den_grad_ratio": gr})
            log(hist[-1])
            if dl < best[0]:
                best = (dl, step, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    return model, {"best_step": best[1], "best_dev_loss": best[0], "history": hist}


@torch.no_grad()
def ddim_sample(model, lab, draw_seed, batch=64):
    """Deterministic 50-step DDIM (eta 0) conditioned on masks. Returns (N,H,W) in [-1,1]."""
    model.eval()
    sch = Schedule()
    steps = torch.linspace(C.T_STEPS - 1, 0, C.DDIM_STEPS).long().tolist()
    g = torch.Generator().manual_seed(draw_seed)
    M = onehot(lab)
    noise = torch.randn((len(M), 1) + tuple(lab.shape[1:]), generator=g)
    out = []
    for s in range(0, len(M), batch):
        m = M[s:s + batch].to(DEV)
        x = noise[s:s + batch].to(DEV)
        for i, t in enumerate(steps):
            tt = torch.full((len(x),), t, device=DEV, dtype=torch.long)
            ab = sch.abar[t]
            eps = model(torch.cat([x, m], 1), tt)
            x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
            ab_prev = sch.abar[steps[i + 1]] if i + 1 < len(steps) else torch.tensor(1.0, device=DEV)
            eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
            x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
        out.append(x[:, 0].clamp(-1, 1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


# ============================================================== segmenters
def seg_loss(logits, y):
    ce = F.cross_entropy(logits, y)
    p = logits.softmax(1)
    oh = F.one_hot(y, 4).permute(0, 3, 1, 2).float()
    inter = (p * oh).sum((0, 2, 3))[1:]
    den = (p + oh).sum((0, 2, 3))[1:]
    return ce + (1 - (2 * inter + 1) / (den + 1)).mean()


@torch.no_grad()
def predict(model, img, batch=64):
    model.eval()
    out = []
    for s in range(0, len(img), batch):
        x = torch.as_tensor(img[s:s + batch, None]).float().to(DEV)
        out.append(model(x).argmax(1).cpu().numpy().astype(np.uint8))
    model.train()
    return np.concatenate(out)


def train_segmenter(real_img, real_lab, syn_img, syn_lab, dev_img, dev_lab, seed, dice_fn, log):
    """Half of each batch synthetic when syn_img is given; checkpoint by real dev macro Dice."""
    deterministic(seed)
    model = UNet(1, 4, C.SEG_BASE, time=False).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=C.SEG_LR)
    rng = np.random.default_rng(seed)
    n_syn = int(round(C.SEG_BATCH * C.SYNTH_FRACTION)) if syn_img is not None else 0
    n_real = C.SEG_BATCH - n_syn

    def dev_dice():
        pred = predict(model, dev_img)
        return float(np.nanmean([dice_fn(p, r)["macro"] for p, r in zip(pred, dev_lab)]))

    best = (-1.0, 0, None)
    for step in range(1, C.SEG_UPDATES + 1):
        ir = rng.integers(0, len(real_img), n_real)
        xs, ys = [real_img[ir]], [real_lab[ir]]
        if n_syn:
            isn = rng.integers(0, len(syn_img), n_syn)
            xs.append(syn_img[isn]); ys.append(syn_lab[isn])
        x, y = np.concatenate(xs), np.concatenate(ys)
        fh, fv = rng.random(len(x)) < 0.5, rng.random(len(x)) < 0.5
        x, y = x.copy(), y.copy()
        x[fh], y[fh] = x[fh][:, :, ::-1], y[fh][:, :, ::-1]
        x[fv], y[fv] = x[fv][:, ::-1, :], y[fv][:, ::-1, :]
        xt = torch.as_tensor(np.ascontiguousarray(x)[:, None]).float().to(DEV)
        yt = torch.as_tensor(np.ascontiguousarray(y)).long().to(DEV)
        loss = seg_loss(model(xt), yt)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % C.SEG_EVAL_EVERY == 0 or step == C.SEG_UPDATES:
            dd = dev_dice()
            log({"step": step, "loss": loss.item(), "dev_macro": dd})
            if dd > best[0]:
                best = (dd, step, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    return model, {"best_step": best[1], "best_dev_macro": best[0]}
