"""GPU (torch/CUDA) matched-filter ring-centre detector — same algorithm as
spammm.charge_rings.detect but all convolutions and rim-evidence sampling
are batched on CUDA.

One batched FFT convolves the whole (width x radius) kernel bank per frame;
rim evidence is evaluated for ALL candidate peaks in ONE grid_sample call;
circle refinement is a closed-form Kasa fit (no least_squares loops).
~1-2 s per dataset after torch startup, vs ~30-90 s on CPU.

    python3 -m spammm.charge_rings.detect_torch STACK --out foo.png

Import stays cheap without torch: the dependency is resolved lazily inside
each function, so the module imports fine on machines without CUDA. Calling
into it then raises a clear error.

Numerical deviations vs the CPU twin (same algorithm, different ops):
quantile-based scale pooled over candidates, Kasa least-squares refinement
instead of bounded soft_l1, max_pool2d NMS, and a fixed 0.5 px growth grid.
Expected-count and centre results agree on all verified stacks; sub-pixel
fitted radii may differ slightly from the CPU path.
"""
import numpy as np

from . import detect as _rd
from .detect import RIM, check_scan_args, image_support, ring_kernel  # noqa: F401 (re-exported for parity)


def _t():
    """Lazy torch + CUDA gate — fails loudly only when the GPU path is used."""
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as e:
        raise ImportError('ring_detect_torch requires PyTorch with CUDA') from e
    if not torch.cuda.is_available():
        raise RuntimeError('ring_detect_torch requires a CUDA GPU')
    return torch, F


def gauss_kernel1d(sigma=1.0, dev='cuda'):
    torch, _ = _t()
    r = int(4 * sigma)
    x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    return g / g.sum()


def t_gauss(img, sigma=1.0):
    """Separable gaussian blur, [1,1,H,W] reflect-padded."""
    torch, F = _t()
    g = gauss_kernel1d(sigma, img.device)
    r = g.numel() // 2
    img = F.pad(img, (r, r, 0, 0), mode='reflect')
    img = F.conv2d(img, g.view(1, 1, 1, -1))
    img = F.pad(img, (0, 0, r, r), mode='reflect')
    return F.conv2d(img, g.view(1, 1, -1, 1))


def t_conv_same(img, K):
    """img [H,W] x kernels K [Nk,S,S] -> [Nk,H,W] via one batched FFT
    ('same'-centered; ring kernels are symmetric so conv==corr)."""
    torch, _ = _t()
    S = K.shape[-1]
    H, W = img.shape
    FI = torch.fft.rfft2(img, s=(H + S, W + S))
    FK = torch.fft.rfft2(K, s=(H + S, W + S))
    out = torch.fft.irfft2(FI.unsqueeze(0) * FK, s=(H + S, W + S))
    return out[:, S // 2:S // 2 + H, S // 2:S // 2 + W]


def build_bank(radii, widths, dev='cuda'):
    """-> kernels [K,S,S], support boxes [K,S,S], meta list (r,w); r>=3w."""
    torch, _ = _t()
    ks, meta = [], []
    for w in widths:
        for r in radii:
            if r < 3 * w:
                continue
            ks.append(torch.tensor(ring_kernel(float(r), float(w)), dtype=torch.float32))
            meta.append((float(r), float(w)))
    S = max(k.shape[0] for k in ks)
    K = torch.zeros(len(ks), S, S, device=dev)
    B = torch.zeros(len(ks), S, S, device=dev)
    for j, k in enumerate(ks):
        s = k.shape[0]
        m = (S - s) // 2
        K[j, m:m + s, m:m + s] = k.to(dev)
        B[j, m:m + s, m:m + s] = 1.
    return K, B, meta


def response_bank(img, K, B):
    """Zero-DC observed-normalized response for ALL kernels at once.
    Port of conv_observed(): re-centres truncated kernels on observed px.
    img [H,W] -> Z [K,H,W]."""
    torch, _ = _t()
    mask = torch.ones_like(img)
    n = t_conv_same(mask, B).clamp(min=1.)            # observed px per kernel box
    sum_i = t_conv_same(img, B)
    sum_k = t_conv_same(mask, K)
    energy = t_conv_same(mask, K * K) - sum_k ** 2 / n
    num = t_conv_same(img, K) - sum_i * sum_k / n
    resp = num / energy.clamp(min=1e-15).sqrt()
    med = resp.median(dim=2, keepdim=True).values.median(dim=1, keepdim=True).values
    return (resp - med) / resp.std(dim=(1, 2), keepdim=True).clamp(min=1e-12)


def frame_candidates(sm, bounds, K, B, meta, frac=.7, nms=15, top=36, rim=RIM):
    """Response bank -> per-kernel leveled peaks -> batched rim evidence.
    -> best (score, r, w, pts[N,7], Z, sm, bounds) or None."""
    torch, F = _t()
    y0, y1, x0, x1 = bounds
    observed = sm[0, 0, y0:y1, x0:x1]
    Z = response_bank(observed, K, B)                  # [K,h,w]
    K_, H, W = Z.shape
    win = max(9, nms)
    ismax = (Z.unsqueeze(0) == F.max_pool2d(Z.unsqueeze(0), win, stride=1,
                                           padding=win // 2)).squeeze(0)
    thr = torch.maximum(Z.amax(dim=(1, 2)) * (0.25 * frac), torch.tensor(1., device=Z.device))
    pk = ismax & (Z > thr.view(K_, 1, 1))
    cand = []                                          # per kernel: (xs,ys) top peaks
    for k in range(K_):
        ys, xs = torch.nonzero(pk[k], as_tuple=True)
        if not len(ys):
            continue
        order = torch.argsort(Z[k][ys, xs], descending=True)[:top]
        cand.append((k, xs[order] + x0, ys[order] + y0))
    if not cand:
        return None
    # batched evidence for every candidate of every kernel in one call
    rows = [(k, x, y) for k, xs, ys in cand for x, y in zip(xs.tolist(), ys.tolist())]
    if not rows:
        return None
    kidx = torch.tensor([r[0] for r in rows], device=sm.device, dtype=torch.long)
    cx = torch.tensor([r[1] for r in rows], device=sm.device, dtype=torch.float32)
    cy = torch.tensor([r[2] for r in rows], device=sm.device, dtype=torch.float32)
    rr_k = torch.tensor([meta[k][0] for k in kidx.tolist()], device=sm.device)
    ww_k = torch.tensor([meta[k][1] for k in kidx.tolist()], device=sm.device)
    ev = evidence_batch(sm, cx, cy, rr_k, ww_k, bounds, rim)
    if ev is None:
        return None
    ok = ev[:, 7] > 0                                  # slot 7 = accept flag
    if ok.sum() < 4:
        return None
    kidx, cx, cy, rr_k, ww_k, ev = kidx[ok], cx[ok], cy[ok], rr_k[ok], ww_k[ok], ev[ok]
    best = None
    for k in torch.unique(kidx):
        m = kidx == k
        if m.sum() < 4:
            continue
        pts = torch.stack([cx[m], cy[m], rr_k[m], ev[m, 0], ev[m, 1], ev[m, 2], ev[m, 3]], 1)
        cols = coordinate_groups(pts[:, 0], rim['group_gap_px'])
        rows_ = coordinate_groups(pts[:, 1], rim['group_gap_px'])
        if len(cols) < 2 or len(rows_) < 2:
            continue
        score = m.sum().item() * float(pts[:, 3].median())
        if best is None or score > best[0]:
            fullz = torch.full_like(sm[0, 0], float('nan'))
            fullz[y0:y1, x0:x1] = Z[k]
            best = score, meta[k.item()][0], meta[k.item()][1], pts, fullz, sm, bounds
    return best


def coordinate_groups(v, gap=RIM['group_gap_px']):
    """Cluster 1-D coordinates into groups separated by >gap; return group means."""
    torch, _ = _t()
    v, _ = torch.sort(v)
    if not len(v):
        return v
    cuts = torch.nonzero(v.diff() > gap).flatten() + 1
    return torch.stack([g.mean() for g in torch.tensor_split(v, cuts.cpu())])


def sample(sm, xs, ys):
    """sm [1,1,H,W]; xs,ys [N,A,R] pixel coords -> [N,A,R] values.
    grid_sample in [-1,1] coords, image expanded along batch N."""
    torch, F = _t()
    H, W = sm.shape[-2:]
    gx = 2 * xs / (W - 1) - 1
    gy = 2 * ys / (H - 1) - 1
    grid = torch.stack([gx, gy], -1)                              # [N,A,R,2]
    return F.grid_sample(sm.expand(grid.shape[0], -1, -1, -1), grid,
                         mode='bilinear', padding_mode='border',
                         align_corners=True)[:, 0]


def evidence_batch(sm, cx, cy, radius, width, bounds, rim=RIM):
    """Vectorized port of ring_evidence for N candidates at once.
    -> [N,8]: quality, coverage, observed_frac, rms, hollow, med_rim,
              radius_fit, accept_flag."""
    torch, _ = _t()
    P, nang = rim, rim['n_sectors']
    dev = sm.device
    y0, y1, x0, x1 = bounds
    th = torch.linspace(0, 2 * np.pi, nang + 1, device=dev)[:-1]
    nx, ny = th.cos(), th.sin()                                   # [A]
    d = torch.minimum(P['band_w'] * width, P['band_r'] * radius)  # [N]
    rr = radius[:, None] + torch.linspace(-1, 1, P['n_radial'], device=dev) * d[:, None]  # [N,R]
    xx = cx[:, None, None] + nx[None, :, None] * rr[:, None, :]   # [N,A,9]
    yy = cy[:, None, None] + ny[None, :, None] * rr[:, None, :]
    obs = (xx >= x0) & (xx <= x1 - 1) & (yy >= y0) & (yy <= y1 - 1)
    obs = obs.all(-1)                                             # [N,A]
    rim_s = sample(sm, xx, yy)                                    # [N,A,9]
    rim_s = rim_s.masked_fill(~obs[:, :, None], -1e9)
    rim, ix = rim_s.max(-1)                                       # [N,A]
    ts = torch.tensor(P['inner_t'], device=dev)
    xi = cx[:, None, None] + nx[None, :, None] * (ts[None, None, :] * radius[:, None, None])
    yi = cy[:, None, None] + ny[None, :, None] * (ts[None, None, :] * radius[:, None, None])
    inner = sample(sm, xi, yi).mean(-1)                           # [N,A]
    val = torch.cat([rim[obs], inner[obs]])
    if val.numel() == 0:
        return None
    scale = torch.quantile(val.float(), .9) - torch.quantile(val.float(), .1)
    if scale < P['min_scale']:
        return None
    contrast = (rim - inner) / scale.clamp(min=1e-12)
    ends = .5 * (rim_s[:, :, 0] + rim_s[:, :, -1]).masked_fill(~obs, -1e9)
    prominence = rim - ends
    good = obs & (contrast > P['sector_contrast']) & (ix > 0) & (ix < rr.shape[1] - 1) & (prominence > P['prominence'])
    n_obs = obs.sum(1).float()
    coverage = good.sum(1).float() / n_obs.clamp(min=1)
    hollow = (contrast.masked_fill(~obs, float('nan'))).nanmedian(1).values
    rim_sel = torch.gather(rr[:, None, :].expand(-1, nang, -1), 2, ix[:, :, None]).squeeze(-1)
    rimmed = (rim - inner).masked_fill(~obs, float('nan')).nanmedian(1).values
    radii_g = torch.where(good, rim_sel, torch.tensor(float('nan'), device=dev))
    n_radii = good.sum(1).float()
    med_r = radii_g.nanmedian(1).values
    spread = (radii_g - med_r[:, None]).abs().nanmedian(1).values
    accept = ((n_obs >= P['min_sectors']) & (coverage >= P['min_coverage']) & (hollow >= P['min_hollow']) &
              (rimmed >= P['min_rim_drop']) & (n_radii >= P['min_sectors']) &
              (spread <= torch.maximum(torch.tensor(P['spread_px'], device=dev), P['spread_frac'] * radius)))
    quality = coverage * hollow * n_obs.div(nang).sqrt()
    out = torch.stack([quality, coverage, n_obs / nang,
                       torch.zeros_like(quality), hollow, rimmed,
                       med_r.nan_to_num(0.), accept.float()], 1)
    return out


def kasa_refine(sm, pts, bounds, rim=RIM):
    """Closed-form circle fit on measured rim points (Kasa), batched.
    pts [N,7] -> (fx, fy, fr, rms, ok) tensors; ok applied by caller."""
    torch, _ = _t()
    nang = rim['n_sectors']
    dev = sm.device
    cx, cy, radius = pts[:, 0], pts[:, 1], pts[:, 2]
    th = torch.linspace(0, 2 * np.pi, nang + 1, device=dev)[:-1]
    nx, ny = th.cos(), th.sin()
    rr = radius[:, None] + torch.arange(-8, 12.5, .5, device=dev)[None, :]
    xx = cx[:, None, None] + nx[None, :, None] * rr[:, None, :]
    yy = cy[:, None, None] + ny[None, :, None] * rr[:, None, :]
    vals = sample(sm, xx, yy)
    ix = vals.argmax(-1)                                          # [N,A]
    px = torch.gather(xx, 2, ix[:, :, None]).squeeze(-1)
    py = torch.gather(yy, 2, ix[:, :, None]).squeeze(-1)
    A = torch.stack([2 * px, 2 * py, torch.ones_like(px)], -1)    # [N,A,3]
    b = (px ** 2 + py ** 2).unsqueeze(-1)
    sol = torch.linalg.lstsq(A, b).solution.squeeze(-1)           # [N,3]
    fx, fy = sol[:, 0], sol[:, 1]
    fr = torch.sqrt((sol[:, 2] + fx ** 2 + fy ** 2).clamp(min=1.))
    rms = ((px - fx[:, None]) ** 2 + (py - fy[:, None]) ** 2).sqrt().sub(fr[:, None]).pow(2).mean(1).sqrt()
    delta = torch.minimum(torch.tensor(rim['shift_px'], device=dev), rim['shift_frac'] * radius)
    y0, y1, x0, x1 = bounds
    ok = ((fx - cx).abs() <= delta) & ((fy - cy).abs() <= delta) & \
         (x0 <= fx) & (fx < x1) & (y0 <= fy) & (fy < y1) & \
         (rms <= torch.maximum(torch.tensor(rim['rms_px'], device=dev), rim['rms_frac'] * radius))
    return fx, fy, fr, rms, ok


def rim_radius_later(sm2, x, y, r, bounds, rim=RIM):
    """Batched port of rim_radius: median radial profile argmax. -> [N] or nan."""
    torch, _ = _t()
    nang, (g0, g1) = rim['n_sectors'], rim['grow_window']
    dev = sm2.device
    y0, y1, x0, x1 = bounds
    th = torch.linspace(0, 2 * np.pi, nang + 1, device=dev)[:-1]
    rr = torch.arange(0, g1 - g0 + .5, .5, device=dev)
    rr0 = r.clamp(min=3. - g0)[:, None] + g0 + rr[None, :]         # [N,R] = r+g0..r+g1
    xx = x[:, None, None] + th.cos()[None, :, None] * rr0[:, None, :]
    yy = y[:, None, None] + th.sin()[None, :, None] * rr0[:, None, :]
    obs = ((xx >= x0) & (xx <= x1 - 1) & (yy >= y0) & (yy <= y1 - 1)).all(-1)
    vals = sample(sm2, xx, yy).masked_fill(~obs[:, :, None], float('nan'))
    prof = vals.nanmedian(1).values                               # [N,R]
    j = prof.argmax(1)
    good = obs.sum(1) >= rim['min_sectors']
    edge = (j == 0) | (j == rr.shape[0] - 1)
    return torch.where(good & ~edge, rr0.gather(1, j[:, None]).squeeze(1),
                       torch.tensor(float('nan'), device=dev))


def norm_frame(img_t, bounds):
    """img_t [1,H,W] on GPU; bounds from image_support (CPU). -> sm [1,1,H,W]."""
    torch, _ = _t()
    y0, y1, x0, x1 = bounds
    crop = img_t[0, y0:y1, x0:x1]
    lo = torch.quantile(crop.flatten().float(), .01)
    hi = torch.quantile(crop.flatten().float(), .998)
    if hi <= lo:
        return None
    return t_gauss((img_t - lo) / (hi - lo).clamp(min=1e-12)).unsqueeze(0)


def scan(img_stack, volts, radii=np.arange(8, 152, 4), ns=48, frac=.7,
         i0=None, nmin=4, nms=15, widths=(3., 6., 10., 14.), lookahead=4, rim=RIM):
    """GPU twin of ring_detect.scan — same contract -> (i, r, Z, pts, meta).

    pts columns: (x, y, quality) as in the CPU version; meta additionally
    carries coverage, observed_arc_fraction and the Kasa circle_rms_px.
    """
    img_stack, volts, radii, widths, start = check_scan_args(img_stack, volts, radii, widths, i0, ns, lookahead, nmin, nms, frac)
    torch, _ = _t()
    K, B, meta_k = build_bank(radii, widths)
    stack = torch.tensor(np.asarray(img_stack, dtype=np.float32), device='cuda')
    stack = stack.unsqueeze(1)                                    # [F,1,H,W]
    best = None
    first_valid = None
    for i in range(start, min(ns, len(stack))):
        if first_valid is not None and i > first_valid + lookahead:
            break
        bnd = image_support(img_stack[i])
        if bnd is None:
            continue
        sm = norm_frame(stack[i], bnd)
        if sm is None:
            continue
        res = frame_candidates(sm, bnd, K, B, meta_k, frac, nms, rim=rim)
        if res is None:
            continue
        score, r, w, pts, Z, sm, bnd = res
        if len(pts) < nmin:
            continue
        # growth: same centres' measured rims must expand ~4 slices later
        later = min(i + rim['grow_frames'], len(stack) - 1)
        if len(img_stack) > 1 and later == i:
            continue
        if later > i:
            b2 = image_support(img_stack[later])
            if b2 is None:
                continue
            sm2 = norm_frame(stack[later], b2)
            r2 = rim_radius_later(sm2, pts[:, 0], pts[:, 1], pts[:, 2], b2, rim)
            grow = torch.isfinite(r2) & (r2 > pts[:, 2] + rim['grow_px'])
            pts = pts[grow]
            if len(pts) < nmin:
                continue
        # final closed-form circle refinement on GPU
        fx, fy, fr, rms, ok = kasa_refine(sm, pts, bnd, rim)
        pts = torch.stack([torch.where(ok, fx, pts[:, 0]),
                           torch.where(ok, fy, pts[:, 1]),
                           torch.where(ok, fr, pts[:, 2]),
                           pts[:, 3], pts[:, 4], pts[:, 5],
                           torch.where(ok, rms, torch.full_like(rms, float('nan')))], 1)
        if first_valid is None:
            first_valid = i
        rank = (len(pts), float(pts[:, 3].median()))
        if best is None or rank > best[0]:
            best = rank, (i, float(r), Z.cpu().numpy(),
                          torch.stack([pts[:, 0], pts[:, 1], pts[:, 3]], 1).cpu().numpy(),
                          dict(width=float(w), fitted_radii=pts[:, 2].tolist(),
                               coverage=pts[:, 4].tolist(),
                               observed_arc_fraction=pts[:, 5].tolist(),
                               circle_rms_px=pts[:, 6].tolist(),
                               support_bounds=list(bnd), score=score,
                               growth_checked=later > i))
    return best[1] if best else (None, None, None, None, {})


def detect_ring_sites(img_stack, volts, i0=None, **scan_kwargs):
    """GPU alias of ring_detect.detect_ring_sites(backend='gpu')."""
    return _rd.detect_ring_sites(img_stack, volts, i0=i0, backend='gpu', **scan_kwargs)


def main(argv=None):
    """CLI: python3 -m spammm.charge_rings.detect_torch STACK ... == ring_detect CLI with --backend gpu."""
    _rd.main(argv, backend='gpu')


if __name__ == '__main__':
    main()
