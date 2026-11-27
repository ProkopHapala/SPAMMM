"""Steerable ridge filter kernels (FITTING_PROTOCOL §6-7 helper).

kernel() builds an oriented ridge detector: 2nd-derivative-of-Gaussian
ACROSS the ridge times a Gaussian ALONG it, rotated by theta in the
(x_px, V_slice) array plane.  Convolving a high-passed cut band with a
fan of angles and taking the argmax gives position AND orientation of
each bright ridge — the two-arm decomposition needs families at
|theta| >= 45 deg with the (-45,+45) gap so forward/backward arms do
not mix near-horizontal structures.

Two detection styles share the kernels:
- fan_response():  model-free, max over a fan of angles per arm family
  (the extract_arms() detector) — finds whatever ridge is present.
- arm_response():  matched, kernel angle follows the predicted arm
  tangent per V row — sharper where the model is right.
assign_arms() then detects local-maxima peaks in the two
direction-matched maps and assigns them ONE-TO-ONE to the nearest
predicted arm: forward/backward features never mix, two arms never
share a peak, and at crossings an arm cannot grab the other family's
ridge (the old corridor-argmax did all three).
"""
import numpy as np


def kernel(theta_deg, s_w=1.8, s_u=4.0, hw=None):
    """Oriented ridge kernel: -d2G(w) * G(u), w=across, u=along ridge.
    Grid axes: x = image x [px] (axis 1), v = V index [slice] (axis 0).
    theta = ridge direction angle from +x in (x,v) plane."""
    hw = hw or int(np.ceil(3 * max(s_w, s_u)))
    g = np.arange(-hw, hw + 1)
    X, V = np.meshgrid(g, g)                     # X [px], V [slices]
    th = np.deg2rad(theta_deg)
    u = X * np.cos(th) + V * np.sin(th)          # along-ridge
    w = -X * np.sin(th) + V * np.cos(th)         # across-ridge
    Gw = np.exp(-w ** 2 / (2 * s_w ** 2))
    k = -(w ** 2 / s_w ** 4 - 1 / s_w ** 2) * Gw * np.exp(-u ** 2 / (2 * s_u ** 2))
    k -= k.mean()                                 # zero-mean: flat bg -> 0
    return k


def responses(hp, thetas, s_w=1.8, s_u=4.0):
    """Per-angle clipped ridge response of a (nv,nx) band -> (nt,nv,nx).
    Convenience wrapper for callers that need the full stack (e.g. the
    ridge-filter overview plot); extract_arms() does its own fan."""
    from scipy.ndimage import convolve
    resp = np.stack([np.clip(convolve(hp, kernel(t, s_w, s_u), mode='constant'), 0, None)
                     for t in thetas])
    return resp


def row_norm(band, cap=10.0):
    """Per-V-row median/MAD normalization with zero spatial filtering.
    Removes slice-to-slice DC offset jumps and equalizes the ~50x contrast
    drop between nascent low-V rims and faint high-V arms without touching
    spatial widths; soft-caps extreme glitch spikes at +-cap MAD."""
    z = band - np.median(band, axis=1, keepdims=True)
    mad = np.median(np.abs(z), axis=1, keepdims=True) * 1.4826
    scale = np.maximum(mad, 0.1 * np.median(mad) + 1e-30)
    z = z / scale
    return cap * np.tanh(z / cap) if cap else z


def arm_response(hp, thetas_at_v, s_w=1.8, s_u=4.0, qstep=5, clip=True,
                 ret_angle=False, th_lim=(20, 160)):
    """Matched steered-ridge response of a (nv,nx) band: the kernel angle
    FOLLOWS a predicted arm tangent per V row (thetas_at_v, degrees).
    Rows sharing a quantized angle are convolved together — the result is
    a single (nv,nx) map where every row is filtered with the right steer.
    Angles clamp to th_lim (default [20°,160°]). clip=False keeps the
    signed response: negative = dark edge against bright flanks.
    The kernel is zero-mean, so `hp` may be the RAW (or row_norm) band — a
    prior spatial high-pass only distorts narrow ridges. Narrow/long kernels
    (s_w~1, s_u~8) suit the known-angle matched steer.
    ret_angle -> (out, (nv,nx) kernel angle actually applied per pixel)."""
    from scipy.signal import fftconvolve
    qs = np.clip(np.round(np.asarray(thetas_at_v) / qstep) * qstep, th_lim[0], th_lim[1]).astype(int)
    out = np.zeros(hp.shape)
    for t in np.unique(qs):
        r = fftconvolve(hp, kernel(t, s_w, s_u), mode='same')
        if clip:
            r = np.clip(r, 0, None)
        m = qs == t
        out[m] = r[m]
    if ret_angle:
        return out, np.broadcast_to(qs.astype(float)[:, None], hp.shape).copy()
    return out


def response_bank(band, angles, s_w=1.0, s_u=6.0):
    """Ridge response of a (nv,nx) band for every kernel angle -> (na,nv,nx)
    signed, plus robust noise per angle (1.4826*MAD over the map, (na,)).
    Memory na*nv*nx*8 B (71 angles x 91 x 256 -> 13 MB)."""
    from scipy.signal import fftconvolve
    bank = np.stack([fftconvolve(band, kernel(t, s_w, s_u), mode='same') for t in angles])
    noise = 1.4826 * np.median(np.abs(bank - np.median(bank, axis=(1, 2), keepdims=True)), axis=(1, 2))
    return bank, noise + 1e-30


def matched_map(band, preds, thetas, s_w=1.0, s_u=6.0, win=10., qstep=1.):
    """Physics-steered ridge response for ONE arm family (forward OR
    backward): pixel (row i, x) is filtered ONLY with the kernel at the
    analytic tangent angle of the nearest predicted arm of that family at
    that voltage — no angular search. preds/thetas: (na,nv) predicted arm
    positions [px] and tangent angles [deg] (arm_theta_deg). Pixels farther
    than win px from every predicted arm are not evaluated (NaN): stripes
    and other families outside the corridors cannot respond.
    One angle only per row: the analytic tangent of the current fit.
    -> (resp (nv,nx) signed, ang (nv,nx) kernel angle used [deg],
        noise = robust (MAD) noise of resp inside the corridors)."""
    from scipy.signal import fftconvolve
    nv, nx = band.shape
    X = np.arange(nx)
    ang = np.full((nv, nx), np.nan)
    dist = np.full((nv, nx), np.inf)
    for p, th in zip(preds, thetas):
        for i in np.flatnonzero(np.isfinite(p) & np.isfinite(th)):
            dd = np.abs(X - p[i])
            m = (dd < dist[i]) & (dd <= win)
            dist[i, m] = dd[m]
            ang[i, m] = th[i]
    q = np.round(ang / qstep) * qstep
    resp = np.full((nv, nx), np.nan)
    for t in np.unique(q[np.isfinite(q)]):
        m = q == t
        resp[m] = fftconvolve(band, kernel(t, s_w, s_u), mode='same')[m]
    fin = resp[np.isfinite(resp)]
    noise = 1.4826 * np.median(np.abs(fin - np.median(fin))) if fin.size else np.inf
    return resp, q, noise + 1e-30


def curve_shift(resp, pred, search=16, tilt=True):
    """Best offset of a predicted curve on a response map, LINEAR in the row:
    o(i) = o0 + oe*(i - i_mid)/(i_max - i_min)  (oe = end-to-end change),
    maximizing the mean resp sampled along pred + o over the valid rows
    (NaN -> 0). The whole branch votes, so a local stripe/noise peak cannot
    win; the model angle is trusted, its absolute position (and a slowly
    growing error, e.g. the high-V opening) is not.
    Returns (o (nv,) offset per row, ok): ok=False when the optimum lies on
    the search boundary (no interior optimum -> do not trust the branch)."""
    nv, nx = resp.shape
    rows = np.flatnonzero(np.isfinite(pred))
    if len(rows) < 3:
        return np.zeros(nv), False
    R = np.nan_to_num(resp, nan=0.)
    t = (rows - 0.5 * (rows[0] + rows[-1])) / max(rows[-1] - rows[0], 1)
    o0s = np.arange(-search, search + 1)
    oes = np.arange(-search, search + 1) if tilt else np.array([0])
    best = (-np.inf, 0, 0)
    for o0 in o0s:
        for oe in oes:
            o = o0 + oe * t
            if np.abs(o).max() > search:
                continue
            x = np.round(pred[rows] + o).astype(int)
            m = (x >= 0) & (x < nx)
            sc = R[rows[m], x[m]].sum() / max(m.sum(), 1)
            if sc > best[0]:
                best = (sc, o0, oe)
    _, o0, oe = best
    o = np.full(nv, np.nan)
    o[rows] = o0 + oe * t
    edge = np.abs(o[rows]).max() >= search - 0.5
    return np.interp(np.arange(nv), rows, o[rows]), not edge


def track_map(resp, noise, pred, ang=None, corr=6., snr=3., med_win=6,
              max_dev=2.5, min_run=3, search=0):
    """Model-guided arm extraction on a response map — robust by construction.
    Per V row i with finite pred[i]: search only pred[i] +- corr px, accept
    the argmax iff it is a true interior local maximum (NaN = not evaluated)
    and resp >= snr*noise (noise scalar or (nv,)); sub-pixel parabolic
    refinement. Then continuity: offsets o = x - pred must stay within
    max_dev of their running median (+-med_win rows); runs shorter than
    min_run rows drop. ang: optional (nv,nx) kernel-angle map recorded per
    point. search > 0: first move pred by curve_shift (whole-branch vote).
    -> dict(xs (float px), rows, ang, snr, off (vs SHIFTED pred), shift)."""
    nv, nx = resp.shape
    noise = np.broadcast_to(np.asarray(noise, float), (nv,))
    o, ok = curve_shift(resp, pred, search) if search > 0 else (np.zeros(nv), True)
    pred = np.where(ok, pred + o, np.nan)                # boundary optimum -> branch rejected
    o = float(np.nanmedian(o[np.isfinite(pred)])) if np.isfinite(pred).any() else np.nan
    xs, rows, an, sn = [], [], [], []
    for i in range(nv):
        p = pred[i]
        if not np.isfinite(p):
            continue
        lo, hi = int(np.floor(p - corr)), int(np.ceil(p + corr))
        if lo < 1 or hi > nx - 2:
            continue
        w = np.where(np.isfinite(resp[i, lo:hi + 1]), resp[i, lo:hi + 1], -np.inf)
        j = int(np.argmax(w))
        if j == 0 or j == len(w) - 1 or not np.isfinite(w[j]):
            continue                                     # edge max: no ridge inside corridor
        s = w[j] / noise[i]
        if s < snr:
            continue
        y0, y1, y2 = w[j - 1], w[j], w[j + 1]
        den = y0 - 2 * y1 + y2
        dx = 0.5 * (y0 - y2) / den if np.isfinite(den) and den < 0 else 0.
        xs.append(lo + j + dx); rows.append(i); sn.append(s)
        an.append(ang[i, lo + j] if ang is not None else np.nan)
    xs, rows, an, sn = map(np.array, (xs, rows, an, sn))
    if not len(xs):
        return dict(xs=xs, rows=rows.astype(int), ang=an, snr=sn, off=xs, shift=o)
    off = xs - pred[rows]
    keep = np.array([abs(off[k] - np.median(off[np.abs(rows - rows[k]) <= med_win])) <= max_dev
                     for k in range(len(xs))])
    xs, rows, an, sn, off = xs[keep], rows[keep], an[keep], sn[keep], off[keep]
    if len(rows):
        runs = np.split(np.arange(len(rows)), np.flatnonzero(np.diff(rows) > 2) + 1)
        keep = np.concatenate([r for r in runs if len(r) >= min_run] or [np.array([], int)])
        xs, rows, an, sn, off = xs[keep], rows[keep], an[keep], sn[keep], off[keep]
    return dict(xs=xs, rows=rows.astype(int), ang=an, snr=sn, off=off, shift=o)


def branch_response(band, theta, s_w=1.0, s_u=6.0, qstep=1., cache=None):
    """Response of ONE predicted branch: row i filtered ONLY with the kernel
    at that branch's analytic tangent angle theta[i] [deg] (one angle per
    voltage row, rounded to qstep only so equal angles share one FFT).
    Rows with theta NaN -> NaN. cache: optional dict angle -> full
    convolution, shared between branches of the same band.
    -> (resp (nv,nx), noise = robust MAD of the evaluated rows)."""
    from scipy.signal import fftconvolve
    nv, nx = band.shape
    cache = {} if cache is None else cache
    q = np.round(np.asarray(theta, float) / qstep) * qstep
    resp = np.full((nv, nx), np.nan)
    for t in np.unique(q[np.isfinite(q)]):
        if t not in cache:
            cache[t] = fftconvolve(band, kernel(t, s_w, s_u), mode='same')
        m = q == t
        resp[m] = cache[t][m]
    fin = resp[np.isfinite(resp)]
    noise = 1.4826 * np.median(np.abs(fin - np.median(fin))) if fin.size else np.inf
    return resp, noise + 1e-30


def _emit(resp, noise, cx, rows, ang, snr, loc, min_run):
    """Per row k: interior local max of resp[rows[k]] within cx[k]+-loc px,
    z >= snr, quadratic subpixel; runs shorter than min_run rows drop.
    -> arrays (xs, rows, ang, snr)."""
    nx = resp.shape[1]
    xs, rr, an, sn = [], [], [], []
    for c, i in zip(cx, rows):
        if not np.isfinite(c):
            continue
        c = int(round(c)); lo, hi = c - loc, c + loc
        if lo < 1 or hi > nx - 2:
            continue
        w = resp[i, lo - 1:hi + 2]
        if not np.isfinite(w).all():
            continue
        j = int(np.argmax(w[1:-1])) + 1
        if not (w[j] >= w[j - 1] and w[j] >= w[j + 1]) or w[j] / noise < snr:
            continue
        y0, y1, y2 = w[j - 1], w[j], w[j + 1]
        den = y0 - 2 * y1 + y2
        xs.append(lo - 1 + j + (0.5 * (y0 - y2) / den if den < 0 else 0.)); rr.append(i)
        sn.append(w[j] / noise)
        an.append((ang[i] if np.ndim(ang) == 1 else ang[i, lo - 1 + j]) if ang is not None else np.nan)
    xs, rr, an, sn = map(np.array, (xs, rr, an, sn))
    if len(rr):
        runs = np.split(np.arange(len(rr)), np.flatnonzero(np.diff(rr) > 2) + 1)
        keep = np.concatenate([r for r in runs if len(r) >= min_run] or [np.array([], int)])
        xs, rr, an, sn = xs[keep], rr[keep], an[keep], sn[keep]
    return xs, rr.astype(int), an, sn


def track_comb(resps, noises, preds, thetas, search=30, jump=2, lam=0.3,
               snr=3., zcap=10., min_run=3, loc=2, sep=2.):
    """Joint tracking of the env copies of ONE branch (same site, same
    direction) as a rigid COMB. The copies' relative positions come from
    the model (their analytic shifts), only one common offset o(row) is
    tracked by DP (|do| <= jump px/row, cost lam*do^2, |o| <= search).
    Row gain = sum over copies of clip(resp_e/noise_e, -3, zcap) at
    pred_e + o — a lone stripe cannot mimic the comb, and copies cannot
    swap or merge since their spacing is fixed. Each copy then emits its
    own interior local maxima (z >= snr) at pred_e + o (+-loc px); where
    two copies emit within sep px on one row only the copy whose
    pred_e + o is closer keeps the point.
    resps/preds/thetas: per copy (nv,nx)/(nv,)/(nv,); noises per copy.
    -> list of track dicts (xs, rows, ang, snr, off vs pred_e, shift)."""
    nv, nx = resps[0].shape
    P = np.array(preds, float)
    rows = np.flatnonzero(np.isfinite(P).any(0))
    os_ = np.arange(-search, search + 1)
    empty = lambda: dict(xs=np.array([]), rows=np.array([], int), ang=np.array([]),
                         snr=np.array([]), off=np.array([]), shift=np.nan)
    if len(rows) < min_run:
        return [empty() for _ in preds]
    Z = np.zeros((len(rows), len(os_)))
    for R, n, p in zip(resps, noises, P):
        for k, i in enumerate(rows):
            if not np.isfinite(p[i]):
                continue
            x = np.round(p[i] + os_).astype(int)
            m = (x >= 0) & (x < nx)
            z = np.full(len(os_), np.nan)
            z[m] = R[i, x[m]] / n
            Z[k] += np.clip(np.nan_to_num(z, nan=-3.), -3., zcap)
    D = np.arange(-jump, jump + 1)
    acc, back = Z[0].copy(), np.zeros((len(rows), len(os_)), int)
    S = np.arange(len(os_))
    for k in range(1, len(rows)):
        cand = np.full((len(D), len(os_)), -np.inf)
        for di, dd in enumerate(D):
            src = S - dd
            ok = (src >= 0) & (src < len(os_))
            cand[di, ok] = acc[src[ok]] - lam * dd ** 2
        best = np.argmax(cand, 0)
        back[k] = S - D[best]
        acc = cand[best, S] + Z[k]
    path = np.empty(len(rows), int)
    path[-1] = int(np.argmax(acc))
    for k in range(len(rows) - 1, 0, -1):
        path[k - 1] = back[k, path[k]]
    o = np.full(nv, np.nan); o[rows] = os_[path]
    em = [_emit(R, n, p[rows] + o[rows], rows, th, snr, loc, min_run)
          for R, n, p, th in zip(resps, noises, P, thetas)]
    claims = {}                                          # exclusivity between copies
    for e, (xs, rr, _, _) in enumerate(em):
        for m, (x, r) in enumerate(zip(xs, rr)):
            claims.setdefault(int(r), []).append((abs(x - (P[e, r] + o[r])), x, e, m))
    drop = [set() for _ in em]
    for lst in claims.values():
        lst.sort()
        for q, (_, x, e, m) in enumerate(lst):
            if any(abs(x - x2) <= sep and e2 != e and m2 not in drop[e2] for _, x2, e2, m2 in lst[:q]):
                drop[e].add(m)
    out = []
    for e, (xs, rr, an, sn) in enumerate(em):
        k = np.array([m not in drop[e] for m in range(len(xs))], bool)
        if not k.any():
            out.append(empty()); continue
        xs, rr, an, sn = xs[k], rr[k], an[k], sn[k]
        out.append(dict(xs=xs, rows=rr, ang=an, snr=sn, off=xs - P[e, rr], shift=float(np.nanmedian(o[rows]))))
    return out


def row_peaks(z, zmin=2.):
    """All interior local maxima of each row of z (nv,nx) with z >= zmin,
    quadratic subpixel. -> (rows int, xs float, zs)."""
    nv, nx = z.shape
    Z = np.nan_to_num(z, nan=-np.inf)
    c = Z[:, 1:-1]
    m = (c >= Z[:, :-2]) & (c > Z[:, 2:]) & (c >= zmin)
    r, k = np.nonzero(m)
    k = k + 1
    y0, y1, y2 = Z[r, k - 1], Z[r, k], Z[r, k + 1]
    den = y0 - 2 * y1 + y2
    ok = np.isfinite(den) & (den < 0)
    dx = np.where(ok, 0.5 * (y0 - y2) / np.where(ok, den, -1.), 0.)
    return r, k + np.clip(dx, -0.5, 0.5), y1


def adaptive_thr(rows, zs, nv, k=3, frac=0.3, lo=2.5, hi=4., smooth=9):
    """Voltage-dependent threshold: ridge strength decays with V (steeper,
    farther arms). level(row) = mean of the k strongest peaks of the row,
    box-smoothed over rows; thr = clip(frac*level, lo, hi). -> (nv,)."""
    lev = np.zeros(nv)
    for i in range(nv):
        zz = np.sort(zs[rows == i])[::-1][:k]
        lev[i] = zz.mean() if len(zz) else 0.
    if smooth > 1:
        lev = np.convolve(np.pad(lev, smooth // 2, mode='edge'), np.ones(smooth) / smooth, 'valid')
    return np.clip(frac * lev, lo, hi)


def periodic_keep(rows, xs, period, nx, tol=2., drow=1, min_frac=0.5, margin=3.):
    """Lattice-periodicity test of ridge peaks on a cut whose pattern repeats
    every period px: peak (i,x) is kept when the replicas x + k*period
    (k != 0, inside [margin, nx-margin)) carry a peak within tol px on rows
    i+-drow for at least ceil(min_frac * n_visible) of them (>= 1). A
    feature present in only one replica (stripe, defect) is rejected.
    period: scalar or (nv,). -> bool keep mask."""
    per = np.broadcast_to(np.asarray(period, float), (int(rows.max()) + 1 if len(rows) else 1,))
    by_row = {}
    for r, x in zip(rows, xs):
        by_row.setdefault(int(r), []).append(x)
    by_row = {r: np.array(v) for r, v in by_row.items()}
    keep = np.zeros(len(rows), bool)
    for n, (r, x) in enumerate(zip(rows, xs)):
        P = per[r]
        kmax = int(nx // P) + 1
        vis = sup = 0
        for k in range(-kmax, kmax + 1):
            xk = x + k * P
            if k == 0 or not (margin <= xk < nx - margin):
                continue
            vis += 1
            if any(len(by_row.get(r + dr, ())) and np.min(np.abs(by_row[r + dr] - xk)) <= tol
                   for dr in range(-drow, drow + 1)):
                sup += 1
        keep[n] = vis > 0 and sup >= max(1, int(np.ceil(min_frac * vis)))
    return keep


def continuity_keep(rows, xs, tol=2.5, drow=2):
    """Keep peaks with a neighbour peak on rows i+-1..drow within tol px
    (isolated speckles drop). -> bool mask."""
    keep = np.zeros(len(rows), bool)
    for n, (r, x) in enumerate(zip(rows, xs)):
        m = (np.abs(rows - r) >= 1) & (np.abs(rows - r) <= drow) & (np.abs(xs - x) <= tol)
        keep[n] = m.any()
    return keep


def dp_path(G, jump=1, lam=0.3):
    """Best path through a gain matrix G (nrow, nstate): state change
    |ds| <= jump per row, cost lam*ds^2. -> (nrow,) state indices."""
    nr, ns = G.shape
    S = np.arange(ns)
    D = np.arange(-jump, jump + 1)
    acc, back = G[0].copy(), np.zeros((nr, ns), int)
    for k in range(1, nr):
        cand = np.full((len(D), ns), -np.inf)
        for di, dd in enumerate(D):
            src = S - dd
            ok = (src >= 0) & (src < ns)
            cand[di, ok] = acc[src[ok]] - lam * dd ** 2
        best = np.argmax(cand, 0)
        back[k] = S - D[best]
        acc = cand[best, S] + G[k]
    path = np.empty(nr, int)
    path[-1] = int(np.argmax(acc))
    for k in range(nr - 1, 0, -1):
        path[k - 1] = back[k, path[k]]
    return path


def common_offset(rows, xs, preds, nv, search=16, sig=1.5, jump=1, lam=0.3):
    """One common x-offset o(row) of a set of predicted curves preds
    (n, nv) (all copies, all sites of one direction) onto detected peaks:
    gain(row, o) = sum_peaks sum_curves exp(-(x - pred - o)^2 / 2 sig^2),
    best continuous path by dp_path. The comb of copies moves rigidly, so
    shifting by one copy spacing matches fewer teeth and loses.
    -> (nv,) offset [px] (rows without peaks follow the DP smoothly)."""
    os_ = np.arange(-search, search + 1)
    P = np.asarray(preds, float)
    G = np.zeros((nv, len(os_)))
    for r, x in zip(rows, xs):
        p = P[:, r]
        p = p[np.isfinite(p)]
        if len(p):
            d = x - p[:, None] - os_[None, :]
            G[r] += np.exp(-0.5 * (d / sig) ** 2).sum(0)
    return os_[dp_path(G, jump, lam)].astype(float)


def assign_copies(rows, xs, preds, labels, offset, tol=3.):
    """One-to-one nearest assignment of peaks to predicted curves shifted
    by the common offset: per row, greedy by distance, |x - pred - o| <=
    tol. preds (n, nv), labels (n,) -> (lab per peak, -1 = unassigned;
    idx of the curve per peak, -1)."""
    lab = np.full(len(rows), -1)
    cur = np.full(len(rows), -1)
    P = np.asarray(preds, float)
    for r in np.unique(rows):
        pk = np.flatnonzero(rows == r)
        q = P[:, r] + offset[r]
        cand = [(abs(xs[n] - q[c]), n, c) for n in pk for c in np.flatnonzero(np.isfinite(q))
                if abs(xs[n] - q[c]) <= tol]
        used_p, used_c = set(), set()
        for _, n, c in sorted(cand):
            if n in used_p or c in used_c:
                continue
            used_p.add(n); used_c.add(c)
            lab[n], cur[n] = labels[c], c
    return lab, cur



def assign_nearest_curves(rows, xs, preds, labels, tol=10.):
    """Label every detection near a drawn curve, including continuations.

    Unlike exclusive peak extraction, geometric labelling permits multiple
    detections on the same curve in one row. Each point gets exactly one
    nearest curve (input order breaks exact ties); nonfinite curves and
    points farther than tol stay unassigned. No hidden register shift is
    applied: distances are to the curves actually drawn.
    """
    rows, xs = np.asarray(rows, int), np.asarray(xs, float)
    lab = np.full(len(rows), -1, int)
    cur = np.full(len(rows), -1, int)
    P = np.asarray(preds, float)
    if not len(rows) or not len(P):
        return lab, cur
    distances = np.abs(P[:, rows] - xs[None, :])
    distances[~np.isfinite(distances)] = np.inf
    nearest = np.argmin(distances, axis=0)
    ok = np.isfinite(xs) & (distances[nearest, np.arange(len(rows))] <= tol)
    cur[ok] = nearest[ok]
    lab[ok] = np.asarray(labels, int)[nearest[ok]]
    return lab, cur


def site_classes(rel, tol=1.0):
    """Group sites whose curves are rigid translates of each other (lattice
    replicas along a cut). rel: (ns, nv) curve minus the site position
    (e.g. chord mid - site_x). -> list of index arrays (one per class)."""
    ns = len(rel)
    cls, done = [], np.zeros(ns, bool)
    for j in range(ns):
        if done[j]:
            continue
        m = []
        for k in range(ns):
            if done[k]:
                continue
            ok = np.isfinite(rel[j]) & np.isfinite(rel[k])
            if ok.sum() >= 2 and np.max(np.abs(rel[j][ok] - rel[k][ok])) <= tol:
                m.append(k)
        m = m or [j]
        done[m] = True
        cls.append(np.array(m))
    return cls


def _wrap(v, P):
    return (v + 0.5 * P) % P - 0.5 * P


def shell_assign(rows, xs, sg, x0, P, preds, labels, nv, search=16, sig=1.0, cap=4.,
                 ctol=1.5, lam=2., jump=1, tol=2.5):
    """Nested-shell (matryoshka) assignment of detected ridge peaks of ONE
    direction to the env copies of ONE site class.
    Physics: a copy with a larger vertex shift has a smaller ring, so on a
    cut the copies of one branch are nested shells; outermost = smallest
    shift. Peaks are folded with the lattice period P relative to the class
    site x0 and measured outward: d = wrap(sg*(x - x0)). Per V row the
    pooled replicas are clustered (gap <= ctol px; weight = members); the
    clusters are matched ORDER-PRESERVING (outer->inner) to the copies'
    predicted d (preds (nc, nv), folded, nan = copy absent at that V),
    clusters may stay unmatched (cost cap each). One common offset o(V) per
    class+direction (|o| <= search) is tracked by dp_path, so a single line
    switching copy shows as an inward jump at continuous o (the kink).
    -> (lab per peak: labels[c] or -1, o (nv,))."""
    from itertools import combinations
    rows = np.asarray(rows); xs = np.asarray(xs, float)
    d = _wrap(sg * (xs - x0), P)
    preds = np.asarray(preds, float)
    os_ = np.arange(-search, search + 1, 0.5)
    cl = {}
    for i in np.unique(rows):
        idx = np.flatnonzero(rows == i)
        a = np.nanmean(preds[:, i]) if np.isfinite(preds[:, i]).any() else 0.
        q = _wrap(d[idx] - a, P)
        o_ = np.argsort(-q)
        groups, cur = [], [o_[0]]
        for u, v in zip(o_[:-1], o_[1:]):
            if q[u] - q[v] <= ctol:
                cur.append(v)
            else:
                groups.append(cur); cur = [v]
        groups.append(cur)
        cen = np.array([q[g].mean() for g in groups])
        w = np.array([len(g) for g in groups], float)
        cl[i] = (a, cen, w, [idx[g] for g in groups])
    G = np.zeros((nv, len(os_)))
    best = {}
    for i, (a, cen, w, mem) in cl.items():
        cp = np.flatnonzero(np.isfinite(preds[:, i]))
        cp = cp[np.argsort(-(preds[cp, i]))]                # copies outer -> inner
        pr = preds[cp, i] - a
        tot0 = (w * cap).sum()
        cost = np.full(len(os_), tot0); arg = [None] * len(os_)
        for m in range(1, min(len(cen), len(cp)) + 1):
            for ck in combinations(range(len(cen)), m):
                for cc in combinations(range(len(cp)), m):
                    r = (cen[list(ck)][:, None] - pr[list(cc)][:, None] - os_[None, :]) / sig
                    c = tot0 - (w[list(ck)][:, None] * (cap - np.minimum(r ** 2, cap))).sum(0)
                    better = c < cost
                    cost = np.where(better, c, cost)
                    for t in np.flatnonzero(better):
                        arg[t] = (ck, tuple(cp[list(cc)]))
        G[i] = -cost
        best[i] = arg
    o = os_[dp_path(G, jump, lam)]
    lab = np.full(len(rows), -1)
    for i, (a, cen, w, mem) in cl.items():
        t = int(np.argmin(np.abs(os_ - o[i])))
        mt = best[i][t]
        if mt is None:
            continue
        for k, c in zip(*mt):
            if abs(cen[k] - (preds[c, i] - a) - o[i]) <= tol:
                lab[mem[k]] = labels[c]
    return lab, o


def jump_line(z, volts, vlo, vhi, sx=15, deg=1, nit=5, clip=2.5):
    """Locate a charging 'jump' line (a sharp, nearly horizontal intensity
    step crossing the whole band, possibly dashed) in a (nv,nx) band:
    |dz/dV| box-smoothed along x over sx px (merges the dashes), argmax
    per column inside [vlo, vhi], robust polynomial fit (iterative
    clipping at clip*MAD). -> (Vj (nx,) jump voltage per column, ok mask)."""
    nv, nx = z.shape
    g = np.abs(np.diff(np.nan_to_num(z), axis=0))
    g = np.apply_along_axis(lambda r: np.convolve(r, np.ones(sx) / sx, 'same'), 1, g)
    vm = 0.5 * (volts[1:] + volts[:-1])
    w = (vm >= vlo) & (vm <= vhi)
    vi = vm[w][np.argmax(g[w], 0)]
    X = np.arange(nx)
    ok = np.ones(nx, bool)
    for _ in range(nit):
        c = np.polyfit(X[ok], vi[ok], deg)
        r = vi - np.polyval(c, X)
        mad = 1.4826 * np.median(np.abs(r[ok])) + 1e-9
        ok = np.abs(r) <= clip * mad
    return np.polyval(c, X), ok


def shell_rank_assign(rows, xs, sg, x0, P, allowed, gabs, shifts, ctol=1.5,
                      span=14., tol=3.):
    """Nested-shell (matryoshka) labelling of ridge peaks of ONE direction,
    driven by the fitted copy vertices (allowed[i] = copies whose vertex
    lies below row i, ordered inner -> outer = shift descending; base
    last) and the fitted shell SPACINGS (the x-distance of copy e from the
    innermost copy = |dseg/dV| * |shift_e - shift_innermost|, no free
    offset). Peaks folded by the lattice period P about site x0, pooled
    over replicas, clustered per row (gap <= ctol; shell group = clusters
    within span px of the strongest). The innermost cluster takes
    allowed[0]; each further cluster takes, in order, the allowed copy
    whose expected spacing best matches its distance from the innermost
    cluster (|err| <= tol px, else -1). Order cannot be violated.
    -> lab per peak (-1 = no shell claim)."""
    rows = np.asarray(rows); xs = np.asarray(xs, float)
    lab = np.full(len(rows), -1)
    d = sg * (xs - x0)
    for i in np.unique(rows):
        al = allowed[i] if i < len(allowed) else []
        if not al:
            continue
        idx = np.flatnonzero(rows == i)
        dd = _wrap(d[idx], P)
        a = np.angle(np.mean(np.exp(2j * np.pi * dd / P))) * P / (2 * np.pi)
        q = _wrap(dd - a, P)
        o_ = np.argsort(q)                                   # inner -> outer
        groups, cur = [], [o_[0]]
        for u, v in zip(o_[:-1], o_[1:]):
            if q[v] - q[u] <= ctol:
                cur.append(v)
            else:
                groups.append(cur); cur = [v]
        groups.append(cur)
        cen = np.array([q[g].mean() for g in groups])
        big = max(range(len(groups)), key=lambda k: len(groups[k]))
        shell = [k for k in range(len(groups)) if abs(cen[k] - cen[big]) <= span]
        inn = shell[0]
        lab[idx[groups[inn]]] = al[0]
        nxt = 1
        for k in shell[1:]:
            gap = cen[k] - cen[inn]
            best, be = -1, np.inf
            for c in range(nxt, len(al)):
                e = abs(gap - gabs[i] * abs(shifts[al[c]] - shifts[al[0]]))
                if e < be:
                    best, be = c, e
            if best < 0 or be > tol:
                break                                        # order-preserving: stop at first unmatchable shell
            lab[idx[groups[k]]] = al[best]
            nxt = best + 1
    return lab


def symmetric_refine(mid, half, xf, xb):
    """Per-row corrections of the parabola mid/half curves from measured
    arm pairs (physics: the two branches of one ring are +-symmetric
    around the same mid). mid,half: (nv,) model curves; xf,xb: (nv,)
    measured positions (nan where missing). Returns (dm, dh) (nv,) —
    median over sites is the caller's job; here one site pair only."""
    ok = np.isfinite(xf) & np.isfinite(xb)
    dm = np.where(ok, 0.5 * (xf + xb) - mid, np.nan)
    dh = np.where(ok, 0.5 * (xf - xb) - half, np.nan)
    return dm, dh


def median_curves(cands, nv, smooth=11):
    """Row-wise median over a list of (nv,) candidate curves (nan ok),
    nan-filled by interpolation then box-smoothed. -> (nv,) array."""
    A = np.array(cands)
    with np.errstate(all='ignore'):
        c = np.nanmedian(A, 0) if len(A) else np.full(nv, np.nan)
    i = np.arange(nv)
    ok = np.isfinite(c)
    if ok.sum() == 0:
        return np.zeros(nv)
    c = np.interp(i, i[ok], c[ok])
    if smooth > 1:
        k = np.ones(smooth) / smooth
        c = np.convolve(np.pad(c, smooth // 2, mode='edge'), k, mode='same')[smooth // 2:smooth // 2 + nv]
    return c


def track_dp(resp, noise, pred, ang=None, search=16, jump=2, lam=0.3,
             snr=3., zcap=10., min_run=3, loc=2):
    """Continuous-path arm tracking by dynamic programming (Viterbi).
    State = integer offset o in [-search, search] px from pred; per row the
    gain is the capped z = clip(resp/noise, -3, zcap) at pred+o; moving
    between rows costs lam*(do)^2 and |do| <= jump px/row. The globally
    best path follows a bending branch but cannot hop onto a stripe or a
    neighbour (that would need a jump). Points are emitted only where the
    path sits on an interior local max (within +-loc px) with z >= snr;
    runs shorter than min_run rows drop.
    -> dict(xs, rows, ang, snr, off (vs pred), shift (median offset))."""
    nv, nx = resp.shape
    noise = np.broadcast_to(np.asarray(noise, float), (nv,))
    rows = np.flatnonzero(np.isfinite(pred))
    os_ = np.arange(-search, search + 1)
    empty = dict(xs=np.array([]), rows=np.array([], int), ang=np.array([]),
                 snr=np.array([]), off=np.array([]), shift=np.nan)
    if len(rows) < min_run:
        return empty
    Z = np.full((len(rows), len(os_)), -3.)
    for k, i in enumerate(rows):
        x = np.round(pred[i] + os_).astype(int)
        m = (x >= 0) & (x < nx)
        z = np.full(len(os_), np.nan)
        z[m] = resp[i, x[m]] / noise[i]
        Z[k] = np.clip(np.nan_to_num(z, nan=-3.), -3., zcap)
    D = np.arange(-jump, jump + 1)
    acc, back = Z[0].copy(), np.zeros((len(rows), len(os_)), int)
    for k in range(1, len(rows)):
        gap = rows[k] - rows[k - 1]
        cand = np.full((len(D), len(os_)), -np.inf)
        for di, dd in enumerate(D * max(gap, 1)):
            src = np.arange(len(os_)) - dd
            ok = (src >= 0) & (src < len(os_))
            cand[di, ok] = acc[src[ok]] - lam * (dd / max(gap, 1)) ** 2
        best = np.argmax(cand, 0)
        back[k] = np.arange(len(os_)) - D[best] * max(gap, 1)
        acc = cand[best, np.arange(len(os_))] + Z[k]
    path = np.empty(len(rows), int)
    path[-1] = int(np.argmax(acc))
    for k in range(len(rows) - 1, 0, -1):
        path[k - 1] = back[k, path[k]]
    xs, rr, an, sn, of = [], [], [], [], []
    for k, i in enumerate(rows):
        c = int(round(pred[i] + os_[path[k]]))
        lo, hi = c - loc, c + loc
        if lo < 1 or hi > nx - 2:
            continue
        w = resp[i, lo - 1:hi + 2]
        if not np.isfinite(w).all():
            continue
        j = int(np.argmax(w[1:-1])) + 1
        if not (w[j] >= w[j - 1] and w[j] >= w[j + 1]) or w[j] / noise[i] < snr:
            continue
        y0, y1, y2 = w[j - 1], w[j], w[j + 1]
        den = y0 - 2 * y1 + y2
        dx = 0.5 * (y0 - y2) / den if den < 0 else 0.
        x = lo - 1 + j + dx
        xs.append(x); rr.append(i); sn.append(w[j] / noise[i]); of.append(x - pred[i])
        an.append((ang[i] if np.ndim(ang) == 1 else ang[i, lo - 1 + j]) if ang is not None else np.nan)
    xs, rr, an, sn, of = map(np.array, (xs, rr, an, sn, of))
    if len(rr):
        runs = np.split(np.arange(len(rr)), np.flatnonzero(np.diff(rr) > 2) + 1)
        keep = np.concatenate([r for r in runs if len(r) >= min_run] or [np.array([], int)])
        xs, rr, an, sn, of = xs[keep], rr[keep], an[keep], sn[keep], of[keep]
    if not len(rr):
        return empty
    return dict(xs=xs, rows=rr.astype(int), ang=an, snr=sn, off=of, shift=float(np.median(of)))


def track_arm(bank, angles, noise, pred, theta, corr=6., snr=3., med_win=6,
              max_dev=2.5, min_run=3):
    """track_map on an angle bank: row i read at the angle nearest the
    arm's OWN tangent theta[i] (bank/noise from response_bank)."""
    angles = np.asarray(angles, float)
    nv = bank.shape[1]
    th = np.where(np.isfinite(theta), theta, angles[0])
    a = np.argmin(np.abs(angles[None, :] - th[:, None]), 1)
    resp = bank[a, np.arange(nv)]
    resp[~np.isfinite(theta)] = np.nan
    angm = np.broadcast_to(angles[a][:, None], resp.shape)
    return track_map(resp, noise[a], pred, angm, corr, snr, med_win, max_dev, min_run)


def resolve_conflicts(tracks, tol=2.):
    """Two arms claiming the same ridge point (same row, |dx| <= tol px):
    keep only the one whose model prediction is closer (smaller |off|)."""
    claims = {}
    for k, t in enumerate(tracks):
        for m, (r, x, o) in enumerate(zip(t['rows'], t['xs'], t['off'])):
            claims.setdefault(int(r), []).append((abs(o), x, k, m))
    drop = [set() for _ in tracks]
    for lst in claims.values():
        lst.sort()
        for q, (ao, x, k, m) in enumerate(lst):
            if any(abs(x - x2) <= tol and k2 != k and m2 not in drop[k2]
                   for _, x2, k2, m2 in lst[:q]):
                drop[k].add(m)
    out = []
    for t, dr in zip(tracks, drop):
        m = np.array([i not in dr for i in range(len(t['xs']))], bool)
        out.append({key: (v[m] if len(v) else v) if np.ndim(v) else v for key, v in t.items()})
    return out


def fan_response(hp, sg=+1, th_lo=45, th_hi=85, th_step=5, s_w=1.8,
                 s_u=4.0, ret_angle=False):
    """Model-free arm-family response of a (nv,nx) band: max over the fan
    of ridge-kernel angles for one arm side (sg=+1 -> theta in
    [th_lo,th_hi], the arm moving +x with rising V; sg=-1 -> the mirrored
    family), clipped >= 0. This is the detector extract_arms() uses.
    ret_angle -> (resp, (nv,nx) winning fan angle [deg, mod 180])."""
    from scipy.signal import fftconvolve
    ths = np.arange(th_lo, th_hi + 1e-9, th_step) * sg
    st = np.stack([fftconvolve(hp, kernel(t, s_w, s_u), mode='same')
                   for t in ths])
    resp = np.clip(st.max(0), 0, None)
    if ret_angle:
        return resp, np.mod(ths[np.argmax(st, 0)].astype(float), 180.)
    return resp


def _row_peaks(resp, thr, nms):
    """Local maxima >= thr per row of resp (nv,nx), plateaus merged to the
    strongest pixel -> list of x-index arrays."""
    from scipy.ndimage import maximum_filter1d
    pk = (resp >= maximum_filter1d(resp, 2 * nms + 1, axis=1,
                                   mode='constant')) & (resp >= thr)
    out = []
    for i, r in enumerate(pk):
        xs = np.flatnonzero(r)
        if len(xs) > 1:
            gs = np.split(xs, np.flatnonzero(np.diff(xs) > nms + 1) + 1)
            xs = np.array([g[np.argmax(resp[i, g])] for g in gs])
        out.append(xs)
    return out


def assign_arms(resp_f, resp_b, arms, corr=8., rel=.25, nms=2,
                ang_f=None, ang_b=None, max_drift=18.):
    """Assign steered-ridge peaks to predicted arms, one-to-one per V row,
    with predictor-corrector continuation along V.

    arms: list of dicts with 'sg' (+1/-1), 'pred' ((nv,) [px], NaN where
    absent), and optional 'bounds' ((lo, hi) arrays of allowed peak x [px],
    e.g. lattice-bisector bounds so validity is tested at the actual peak
    position `c` rather than a potentially biased `pred`). Once an arm locks
    onto a ridge, its expected position tracks `x_prev + (pred[i]-pred[i_prev])`
    within `corr` px (capped at `max_drift` from `pred[i]`) so moderate
    high-V/ellipticity mismatch does not drop a continuous branch."""
    pks, thr = {}, {}
    for sg, resp in ((+1, resp_f), (-1, resp_b)):
        fin = resp[np.isfinite(resp)]
        thr[sg] = rel * np.percentile(fin, 98) if fin.size else np.inf
        pks[sg] = _row_peaks(resp, thr[sg], nms)
    ang_maps = {+1: ang_f, -1: ang_b}
    tracks = [dict(xs=[], rows=[], ang=[]) for _ in arms]
    last = [None] * len(arms)                                 # (row_idx, x_px)
    fx, fr, fs = [], [], []
    for i in range(resp_f.shape[0]):
        for sg in (+1, -1):
            cand, used_c, used_k = pks[sg][i], set(), set()
            pairs = []
            for k, a in enumerate(arms):
                if a['sg'] != sg or not np.isfinite(a['pred'][i]):
                    continue
                p = a['pred'][i]
                exp = p
                if last[k] is not None and i - last[k][0] <= 4 and np.isfinite(a['pred'][last[k][0]]):
                    exp = last[k][1] + (p - a['pred'][last[k][0]])
                lo_b, hi_b = a.get('bounds', (-np.inf, np.inf))
                lo_i = lo_b[i] if np.ndim(lo_b) else lo_b
                hi_i = hi_b[i] if np.ndim(hi_b) else hi_b
                for ci, c in enumerate(cand):
                    if c < lo_i or c > hi_i:
                        continue
                    if abs(c - exp) <= corr and abs(c - p) <= max(corr, max_drift):
                        pairs.append((abs(c - exp), ci, k))
            for dist, ci, k in sorted(pairs):
                if ci in used_c or k in used_k:
                    continue
                used_c.add(ci); used_k.add(k)
                am = ang_maps[sg]
                tracks[k]['xs'].append(cand[ci])
                tracks[k]['rows'].append(i)
                tracks[k]['ang'].append(am[i, cand[ci]] if am is not None else np.nan)
                last[k] = (i, float(cand[ci]))
            for ci, c in enumerate(cand):
                if ci not in used_c:
                    fx.append(c); fr.append(i); fs.append(sg)
    return ([{k: np.array(v) for k, v in t.items()} for t in tracks],
            (np.array(fx), np.array(fr), np.array(fs)))


def arm_theta_deg(dpos_dV, dVds):
    """Ridge direction (deg, (x,v) plane, from +x) of an arm whose position
    slope is dpos_dV [px/V] on a band with slice step dVds [V].
    Per slice the arm moves dx = dpos_dV*dVds px, dv = 1 row:
    theta = atan2(dv, dx) -> forward arm (dx>0) < 90°, backward > 90°."""
    return np.degrees(np.arctan2(1.0, np.asarray(dpos_dV) * dVds))


def arm_peaks(resp, pred, corr=8, rel=0.25):
    """Extract arm polyline from a steered-response map: per V row, the
    peak of resp within pred ± corr px (pred may be NaN -> row skipped).
    Rows whose peak is below rel * 98th-percentile response are dropped.
    Returns (xs, rows): image positions + row indices."""
    finite = resp[np.isfinite(resp)]
    thr = np.percentile(finite, 98) * rel if finite.size else np.inf
    xs, rows = [], []
    for i, p in enumerate(pred):
        if not np.isfinite(p):
            continue
        lo, hi = max(0, int(p - corr)), min(resp.shape[1], int(p + corr) + 1)
        w = resp[i, lo:hi]
        j = int(np.argmax(w)) if w.size else -1
        if j >= 0 and w[j] >= thr:
            xs.append(lo + j); rows.append(i)
    return np.array(xs), np.array(rows)
