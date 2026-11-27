"""Staged batch guide-curve fitting pipeline (FITTING_PROTOCOL.md).

Per dataset: detected ring-site lattice -> pitch-scaled seed -> two-arm
joint fit on xV and yV (base arms; the y pass seeds from the x result)
-> staged overlap body fit (L1 global V0 x A lock -> L2 y low-V ->
L3 high-V opening -> L4 joint cuts + 4 xy maps) -> env vertex-shift
measurements on xV/yV/diag cuts -> fit + env-measurement + provisional
geometry JSONs.

All functions are dataset-agnostic: stacks, seeds, lattice geometry and
output paths are explicit arguments. Experiment drivers supply the
dataset table, seed file and plot styling.

Ring centres come from the matched-filter detector (GPU-batched scan when
torch+CUDA are importable, CPU scan otherwise). Detected centres are
image features — NOT automatically molecular basis sites.
"""
import json
import hashlib
from pathlib import Path

import numpy as np

from .detect import coordinate_groups as cluster_vals
from .surface import (ENV_IDX, PARAM_KEYS,
                                          band_cut, band_diag, band_z,
                                          contact_voltage, cut_centers,
                                          cut_overlap, cut_spec, env_shifts_V,
                                          hipass, nbr_groups,
                                          xy_overlap, xy_zimg)
from .twoarms import chord_obs, extract_arms, fit_all, site2d


def detect_sites(imgs, volts, i0=None, prefer_gpu=True):
    """Matched-filter detection with measured hollow rims and outward
    motion. prefer_gpu=True uses backend 'auto' (GPU when torch+CUDA are
    available, CPU otherwise; the chosen backend is printed once per call).
    -> (slice_idx, pts (n,2))."""
    from .detect import detect_ring_sites
    return detect_ring_sites(imgs, volts, i0=i0, backend='auto' if prefer_gpu else 'cpu')


def sites_on(pts, shape, axis, edge=20):
    """(cut position, site coords along cut). xV: row with the most detected
    sites, sites = their x. yV: col with most sites, sites = their y.
    Ties are broken toward the image centre along the grouping axis —
    edge cuts sample clipped rings and give a poorer view. Sites closer
    than `edge` px to the image border along the cut are dropped —
    half-visible rings produce garbage arm pairs."""
    H, W = shape
    lim = W if axis == 'x' else H
    key = 1 if axis == 'x' else 0                                  # group coord: y for xV, x for yV
    mid = (H if axis == 'x' else W) / 2.
    groups = {}
    for p in pts:
        groups.setdefault(round(p[key] / 15) * 15, []).append(p)
    nmax = max(len(g) for g in groups.values())
    g = min((g for g in groups.values() if len(g) == nmax),
            key=lambda g: abs(np.mean([p[key] for p in g]) - mid))
    pos = float(np.mean([p[key] for p in g]))
    sites = np.sort([p[1 - key] for p in g if edge < p[1 - key] < lim - edge])
    return pos, sites


def lattice_pitch(pts):
    """(px, py): median spacings WITHIN the dominant row and column groups.
    cluster_vals over all coords halves the true pitch on staggered
    (centered-rectangular) lattices — alternate rows sit half a cell over."""
    def pitch_along(key):
        groups = {}
        for p in pts:
            groups.setdefault(round(p[key] / 15) * 15, []).append(p[1 - key])
        g = np.sort(max(groups.values(), key=len))
        d = np.diff(g); d = d[d > 15]
        return float(np.median(d)) if len(d) else np.nan
    return pitch_along(1), pitch_along(0)


def measure_shift(z, volts, spec, centers, d, iso, ppa, family, nbrs, ie,
                  wlo=-100., whi=400., n_v=251):
    """Measure one env vertex shift w [mV] on a cut band: score the single-bit
    copy `ie` (1=wx,2=wy,4=wd) alone against the z-scored band (the retarded
    lens arcs live above the touch voltage). Coarse grid -> bounded polish;
    a peak must clearly rise above the scan background to count as measured.
    -> (w_mV|None, best_score, sig_mV|None, (wg, sg))."""
    def score(w):
        sh = [0.] * 9; sh[ie] = w / 1000.; sh[8] = d['dV']
        return cut_overlap(z, volts, spec, centers, d, iso, ppa, family, sh,
                           nbrs, ies=[ie], n_v=n_v, w_cont=0.)
    wg = np.arange(wlo, whi + 1., 10.)
    sg = np.array([score(w) for w in wg])
    i = int(np.argmax(sg))
    from scipy.optimize import minimize_scalar
    lo, hi = max(wlo, wg[i] - 15.), min(whi, wg[i] + 15.)
    sol = minimize_scalar(lambda w: -score(w), bounds=(lo, hi),
                          method='bounded', options={'xatol': 1.})
    w_best, s_best = float(sol.x), -sol.fun
    med = float(np.median(np.delete(sg, i)))
    if s_best < 0.10 or s_best < 1.3 * med:                   # no clear lens ridge
        return None, s_best, None, (wg, sg)
    pk = wg[sg > 0.85 * s_best]
    sig = max((pk.max() - pk.min()) / 2., 10.) if len(pk) else 20.
    return w_best, s_best, sig, (wg, sg)


def cut_ctx(volts, imgs, d, kind, pos, grid, px, py, origin):
    """(spec, z, centers, nbrs) for a fixed xV/yV measurement line.

    The line is the quantized physical anchor returned by cut_spec. Model
    drift moves the predicted chord on this fixed measurement; it never
    moves the data band while parameters are being scored.
    """
    dxy = np.array([d['dx'], d['dy']])
    spec = cut_spec(kind, pos, 0, dxy, px, py, origin)
    line_pos = int(spec['anchor'][1] if kind == 'xV' else spec['anchor'][0])
    z = band_z(hipass(band_cut(imgs, line_pos, 2, kind)))
    cen = cut_centers(spec['anchor'], spec['nv'], grid, dxy, 50)
    return spec, z, cen, nbr_groups(cen, px, py)


def xy_volts(d, iso, family, ppa, px, py, vb, volts):
    """4 xy biases spanning the low-energy story: pre-touch, x-touch,
    y-touch, post-merge (snapped to stack slices)."""
    vtx = contact_voltage(family, d, iso, ppa, px, 0.)
    vty = contact_voltage(family, d, iso, ppa, py, 90.)
    vt = np.nanmin([vtx, vty]); vT = np.nanmax([vtx, vty])
    Vs = [vb + 0.4 * (vt - vb), vt, vT, vT + 0.5 * (vT - vb)]
    return [float(volts[int(np.argmin(abs(volts - v)))]) for v in np.clip(np.nan_to_num(Vs, nan=volts[-1]), volts[0], volts[-1])]


def fit_body(volts, imgs, d, iso, family, ppa, grid, px, py, origin, xpos, ypos, vb,
             vlow=0.30, seeds=(), lock=None):
    """Staged overlap fit of the ring body (FITTING_PROTOCOL §3 order, §6 metric):
      L1  xV low-V lock: GLOBAL grid V0 x A (kc=0, s=0) + given seeds -> NM V0,A,s,dx
      L2  yV low-V: sy,dy,ell
      L3  xV full range: A,kc,s (high-V opening = kc, protocol §6 lesson)
      L4  joint xV+yV+4 xy maps: A,kc,s,sy,ell,dx,dy (xy constrains ell)
    V0 stays locked after L1. lock = trusted two-arm x result (protocol §7:
    arm MIDPOINTS fix s,dx — the overlap score cannot when one arm family is
    faint): then L1 starts from it and s,dx stay fixed throughout.
    Returns (d, log dict, Vxy list)."""
    from scipy.optimize import minimize
    sh0 = env_shifts_V(0., 0., 0., d['dV'])
    vw = (volts[0], volts[0] + vlow)
    log = {}
    # Freeze each observed band and its quantized physical line once, from
    # the starting model. Trial register changes affect only the predicted
    # chords; they must not move the pixels being scored.
    ctx_x = cut_ctx(volts, imgs, d, 'xV', xpos, grid, px, py, origin)
    ctx_y = cut_ctx(volts, imgs, d, 'yV', ypos, grid, px, py, origin)

    def cs(dd, kind, pos, vwin, ctx=None, w_cont=1.):
        if ctx is None:
            ctx = ctx_x if kind == 'xV' else ctx_y
        spec, z, cen, nb = ctx
        return cut_overlap(z, volts, spec, cen, dd, iso, ppa, family, sh0, nb, ies=[0], n_v=151, vwin=vwin, w_cont=w_cont)

    def nm(fun, dd, keys, maxfev=300):
        x0 = np.array([dd[k] for k in keys], float)
        step = np.array([{'V0': .02, 'A': .15 * max(dd['A'], 5), 'kc': .3 * max(dd['A'], 5), 's': 10., 'sy': 10.,
                          'dx': 3., 'dy': 3., 'ell': .1, 'phi': 10.}[k] for k in keys])
        sim = np.vstack([x0] + [x0 + np.eye(len(keys))[i] * step[i] for i in range(len(keys))])
        sol = minimize(lambda x: -fun(dict(dd, **dict(zip(keys, x)))), x0, method='Nelder-Mead',
                       options=dict(maxfev=maxfev, initial_simplex=sim, xatol=1e-3, fatol=1e-4))
        out = dict(dd, **dict(zip(keys, sol.x)))
        out['ell'] = float(np.clip(out['ell'], .4, 2.5))
        return out, -sol.fun

    # L1: global grid on the pronounced low-V bottom parabola
    d1 = dict(d, kc=0., s=0., sy=0., dx=0., dy=0., ell=1.)
    best = (-np.inf, None)
    for V0 in np.arange(volts[0] - 0.20, vb + 0.006, 0.01):
        for A in np.geomspace(10., 300., 24):
            sc = cs(dict(d1, V0=V0, A=A), 'xV', xpos, vw, ctx_x)
            if sc > best[0]: best = (sc, dict(d1, V0=V0, A=A))
    # pre-touch window only (protocol §6): after the touch the same ridge is the lens edge
    vt = contact_voltage(family, best[1], iso, ppa, px, 0.)
    vw = (volts[0], float(np.clip(vt + 0.02, volts[0] + 0.08, volts[0] + vlow)))
    cands = [dict(best[1], kc=k * best[1]['A']) for k in (0., .5)] + \
            [dict(d1, **{k: s[k] for k in ('V0', 'A', 'kc', 's', 'dx')}) for s in seeds]
    k1 = ['V0', 'A', 'kc', 's', 'dx']
    if lock:
        cands = [dict(d1, **{k: lock[k] for k in k1})]
        k1 = ['V0', 'A', 'kc']
        vw = (volts[0], float(np.clip(contact_voltage(family, cands[0], iso, ppa, px, 0.) + 0.02, volts[0] + 0.08, volts[0] + vlow)))
    if lock:   # trusted two-arm x body is kept as-is (accepted fit); score only
        dd, log['L1'] = cands[0], cs(cands[0], 'xV', xpos, vw, ctx_x)
    else:
        r1 = [nm(lambda q: cs(q, 'xV', xpos, vw, ctx_x), c, k1) for c in cands]
        dd, log['L1'] = max(r1, key=lambda t: t[1])
    log['L1_vwin'] = list(vw)
    print(f"   L1 xV low-V lock score={log['L1']:.3f} (grid {best[0]:.3f}, vwin {vw[0]:.2f}-{vw[1]:.2f}): V0={dd['V0']:.3f} A={dd['A']:.1f} kc={dd['kc']:.1f} s={dd['s']:.1f} dx={dd['dx']:.1f}")
    # L2: y body at low V
    dd, log['L2'] = nm(lambda q: cs(q, 'yV', ypos, vw), dd, ['sy', 'dy', 'ell'])
    print(f"   L2 yV low-V score={log['L2']:.3f}: sy={dd['sy']:.1f} dy={dd['dy']:.1f} ell={dd['ell']:.3f}")
    # L3: high-V opening along x. Full range -> score VALID outer-boundary
    # segments only (post-touch base continuations sit on lens ridges and
    # bias s). (s,kc) has a bad large-|s| basin (protocol §6): multi-start.
    def f3(q):
        return cs(q, 'xV', xpos, None, w_cont=0.)
    s_starts = {round(dd['s'], 1), 0.} | {round(s['s'], 1) for s in seeds}
    kc_starts = {round(dd['kc'], 1), round(.3 * dd['A'], 1), round(.8 * dd['A'], 1)}
    if lock:
        log['L3'] = f3(dd); r3 = []
    else:
        r3 = [nm(f3, dict(dd, s=s0, kc=k0), ['A', 'kc', 's']) for s0 in s_starts for k0 in kc_starts]
        dd, log['L3'] = max(r3, key=lambda t: t[1])
    print(f"   L3 xV full score={log['L3']:.3f} ({len(r3)} starts): A={dd['A']:.1f} kc={dd['kc']:.1f} s={dd['s']:.1f}")
    # L4: joint cuts + 4 xy maps
    Vxy = xy_volts(dd, iso, family, ppa, px, py, vb, volts)
    zx = [xy_zimg(imgs[int(np.argmin(abs(volts - v)))]) for v in Vxy]
    nb_xy = nbr_groups(grid, px, py)

    def joint(q):
        return (cs(q, 'xV', xpos, None, w_cont=0.) + cs(q, 'yV', ypos, None, w_cont=0.)
                + xy_overlap(zx, Vxy, grid, q, iso, ppa, family, nb_xy)) / 3.
    keys = ['kc', 'sy', 'ell', 'dy'] if lock else ['A', 'kc', 's', 'sy', 'ell', 'dx', 'dy']
    log['x_body_source'] = 'two-arm decomposition (locked V0,A,s,dx; kc fitted L4)' if lock else 'overlap'
    dd, log['L4'] = nm(joint, dd, keys, maxfev=500)
    log['L4_xy'] = xy_overlap(zx, Vxy, grid, dd, iso, ppa, family, nb_xy)
    print(f"   L4 joint score={log['L4']:.3f} (xy {log['L4_xy']:.3f}): " + ' '.join(f'{k}={dd[k]:.3g}' for k in keys))
    Vxy = xy_volts(dd, iso, family, ppa, px, py, vb, volts)
    return dd, log, Vxy


def fit_axis(volts, imgs, d0, iso, family, axis, pos, sites, shift, ppa,
             vmax=9., vmin=0.):
    """Iterated two-arm fit on the SHARED surface: re-extract skeletons
    from the refined model each round (bootstrap). d0 = full model dict.
    x pass frees V0,A,kc,s,dx — NOT ell (the xV arm pairs alone cannot
    identify it; only perpendicular-diameter observations can, and they
    are absent in batch). y pass frees sy,dy,ell on the x-fitted body.
    Returns (d_fitted|None, T, info|None)."""
    dd = dict(d0); best = (None, np.inf, None, None)
    line_pos = int(round(pos))
    anchor = np.array([0., float(line_pos)]) if axis == 'x' else np.array([float(line_pos), 0.])
    dvc = np.array([1., 0.]) if axis == 'x' else np.array([0., 1.])
    # Keep extraction on the same fixed line as the chord anchor throughout
    # all bootstrap rounds; changing d must only move the prediction.
    hp = hipass(band_cut(imgs, line_pos, 2, 'yV' if axis == 'y' else 'xV'))
    for it in range(3):

        def arm_fn(V, xi, sg):
            if V - dd['V0'] - shift <= 0.08:
                return np.nan
            m, h = chord_obs(dd, iso, family, ppa, [V], [site2d(xi, axis, anchor)],
                             dvc, anchor, [shift])
            return m[0] + sg * h[0]

        T, _ = extract_arms(hp, volts, arm_fn, sites, vmin=vmin, vmax=vmax)
        if len(T) < 8:
            break
        free = ['V0', 'A', 'kc', 's', 'dx'] if axis == 'x' else ['s', 'dx', 'ell']
        try:
            dd2, res, info = fit_all(T, {}, shift, dd, iso, family, axis=axis,
                                     free=free, ppa=ppa, anchor=anchor)
        except ValueError:
            break
        if info['rms'] < best[1]:
            best = (dd2, info['rms'], T, info)
        dd = dd2
    return best[0], best[2], best[3]


# --------------------------------------------------------- orchestration ---
def fit_dataset(label, volts, imgs, seed_ui, iso, model_defaults, outd,
                i0=None, bias_note=None, stack_path=None, ppa_ref=1.0,
                cell_b_A=11.57, geo_schema=None, family='parabola',
                detect_fn=None, lock_x=None, verbose=True):
    """One dataset through the staged pipeline (seed -> two-arm -> overlap
    body -> env shifts -> JSONs + sites PNG). Writes batch_fit.json,
    env_measurements.json, batch_geometry.json, batch_sites.png into
    `outd`; returns the fit dict (or None when detection fails).

    seed_ui: 8-param seed dict (V0,A,kc,s,sy,dx,dy,ell) — px params are
    scaled by measured ppa/ppa_ref. model_defaults fills the remaining
    PARAM_KEYS (dV, phi). geo_schema = geometry JSON template dict;
    cell_b_A = lattice cell b length [A] used to set ppa from pitch_x.
    lock_x: 'seed' locks the x body (V0,A,s,dx) to the scaled seed —
    for datasets whose seed IS the accepted fit — or a model dict with
    those keys (kc stays free: the high-V opening is measured by L4 on
    the xy maps); None -> lock to the two-arm x result when trusted.
    `fit_body` is the expensive stage — caller warns about runtime."""
    outd = Path(outd); outd.mkdir(parents=True, exist_ok=True)
    say = print if verbose else lambda *a, **k: None

    ib, pts = (detect_fn or detect_sites)(imgs, volts, i0=i0)
    if pts is None or len(pts) < 4:
        say(f'== {label}: NO RING SITES DETECTED (V {volts[0]:.2f}-{volts[-1]:.2f}); skipped')
        return None
    cols, rows = cluster_vals(pts[:, 0]), cluster_vals(pts[:, 1])
    px, py = lattice_pitch(pts)
    px = px if np.isfinite(px) else 60.
    py = py if np.isfinite(py) else 78.
    ppa = px / cell_b_A
    say(f'== {label}: {imgs.shape} V {volts[0]:.2f}-{volts[-1]:.2f} | {len(pts)} sites (first blobs @{volts[ib]:.3f}V)'
        f' cols={np.round(cols).astype(int)} rows={np.round(rows).astype(int)} pitch={px:.0f}x{py:.0f}px'
        + (f'  ASSUMED BIAS: {bias_note}' if bias_note else ''))

    sc = ppa / ppa_ref
    seed = {k: (v * sc if k in ('A', 'kc', 's', 'sy', 'dx', 'dy') else v) for k, v in seed_ui.items()}
    seed['V0'] = volts[ib] - 0.03                        # rings already open at birth slice
    d0 = dict(model_defaults); d0.update(seed)

    # One coherent surface per dataset: the y pass FITS ON the x-fitted
    # body (V0/A/kc/s/dx shared, sy/dy/ell free). ell is only ever
    # measured by the y pass — never averaged with an unconstrained x
    # component (the xV arm pairs do not see ell at all).
    res, status = {}, 'fitted'
    dx_ = d0
    for axis in ('x', 'y'):
        pos, slist = sites_on(pts, imgs.shape[1:], axis)
        dp, T, info = fit_axis(volts, imgs, dx_, iso, family, axis, pos,
                               slist, 0., ppa)
        if dp is None:
            res[axis] = dict(pos=pos, sites=[float(q) for q in slist],
                             d=None, info=None, n_pairs=0)
            status = 'seed_transfer'
            continue
        sk, dk = ('s', 'dx') if axis == 'x' else ('sy', 'dy')
        res[axis] = dict(pos=pos, sites=[float(q) for q in slist], d=dp,
                         info=info, n_pairs=len(T))
        say(f"   {axis}V@{pos:.0f} sites={len(slist)} pairs={len(T)}: V0={dp['V0']:.3f} A={dp['A']:.0f} kc={dp['kc']:.0f} "
            f"s{axis}={dp[sk]:.1f} d{axis}={dp[dk]:.1f} ell={dp['ell']:.3f} "
            f"rms={info['rms']:.2f}px bounds={info['active_bounds']}")
        if len(T) < 15 or info['rms'] > 8.:
            res[axis]['d'] = None
            res[axis]['reason'] = 'too few pairs or rms>8px'
            status = 'seed_transfer'
            continue
        dx_ = dp                                     # y seeds from x result
        if info['active_bounds']:
            status = 'fitted_bound_pinned'
    if res['x']['d'] is None and res['y']['d'] is None:
        status = 'failed'
    elif bias_note:
        status = 'provisional_bias_assumed' if status == 'fitted' else status

    dm = dict(d0)
    # merge: x contributes V0/A/kc/s/dx, y contributes sy/dy/ell (the y
    # fit already ran on the x-fitted body via dx_ seeding above)
    if res['x']['d']: dm.update({k: res['x']['d'][k] for k in ('V0', 'A', 'kc', 's', 'dx')})
    if res['y']['d']: dm.update({k: res['y']['d'][k] for k in ('sy', 'dy', 'ell')})
    ell_status = 'fitted' if res['y']['d'] else 'seed'

    # ----- overlap polish + env-shift measurement (FITTING_PROTOCOL §5-6)
    # Objective = band-z glyph overlap (the validated protocol metric),
    # NOT the arm-pair LSQ used above only to initialize. lattice grid is
    # the DETECTED ring lattice extended past the image borders.
    grid = np.array([[cols[0] + j * px, rows[0] + k * py]
                     for j in range(-2, len(cols) + 2) for k in range(-2, len(rows) + 2)])
    # staged overlap body fit — two-arm results enter only as extra L1 seeds
    seeds = [res['x']['d']] if res['x']['d'] else []
    ix = res['x'].get('info')
    trusted = bool(res['x']['d'] and ix and ix['rms'] < 4. and res['x']['n_pairs'] >= 30 and not ix['active_bounds'])
    if lock_x == 'seed':                     # the seed IS the accepted x body —
        # keep its REAL V0 (seed['V0'] was overwritten by the birth-slice guess)
        lock = dict({k: seed[k] for k in ('A', 'kc', 's', 'dx')}, V0=seed_ui['V0'])
    elif isinstance(lock_x, dict):
        lock = {k: lock_x[k] for k in ('V0', 'A', 'kc', 's', 'dx')}
    else:
        lock = res['x']['d'] if trusted else None
    dm, body_log, Vxy = fit_body(volts, imgs, dm, iso, family, ppa, grid, px, py, float(cols[0]),
                                 res['x']['pos'], res['y']['pos'], float(volts[ib]), seeds=seeds,
                                 lock=lock)
    status = 'fitted_overlap' + ('_bias_assumed' if bias_note else '')
    ell_status = 'fitted (yV + 4 xy maps)'
    dxy = np.array([dm['dx'], dm['dy']])

    def ctx_for(ax, pos):
        return cut_ctx(volts, imgs, dm, 'xV' if ax == 'x' else 'yV', pos, grid, px, py, float(cols[0]))

    # measure on EVERY lattice line (one cut can latch onto a mirror-image
    # ridge — the wy bimodality seen on Oct2023); headline = best score,
    # all positions recorded for review
    env, env_sig, env_sc, env_scan, env_pos = {}, {}, {}, {}, {}
    for key, ax, positions in (('wx', 'x', rows), ('wy', 'y', cols)):
        best = (None, -np.inf, None, None)
        scans = []
        for pos in positions:
            spec, z, cen, nbrs = ctx_for(ax, float(pos))
            w, sco, sig, scurve = measure_shift(z, volts, spec, cen, dm, iso, ppa,
                                                family, nbrs, ENV_IDX[key])
            scans.append(dict(pos=float(pos), w_mV=(None if w is None else float(w)),
                              score=float(sco), sig_mV=(None if sig is None else float(sig))))
            if w is not None and sco > best[1]:
                best = (w, sco, sig, scurve)
        env_pos[key] = scans
        w, sco, sig, scurve = best
        env_sc[key], env_scan[key] = sco, scurve
        if w is not None: env[key], env_sig[key] = w, sig
        say(f"   {key}: {f'{w:+.0f} mV (sig~{sig:.0f})' if w is not None else 'unmeasured'} best of {len(scans)} cuts, "
            f"spread {[s['w_mV'] for s in scans if s['w_mV'] is not None]}")
    spec_d = cut_spec('d1', float(rows[0]), 0, dxy, px, py, float(cols[0]))
    ks_d, raw_d = band_diag(imgs, spec_d['anchor'], spec_d['dv'], spec_d['nv'], 2)
    if len(ks_d) > 20:
        spec_d = dict(spec_d, anchor=spec_d['anchor'] + ks_d[0] * spec_d['dv'])
        cen_d = cut_centers(spec_d['anchor'], spec_d['nv'], grid, dxy, 50)
        w, sco, sig, scurve = measure_shift(band_z(hipass(raw_d)), volts, spec_d, cen_d,
                                            dm, iso, ppa, family, nbr_groups(cen_d, px, py), ENV_IDX['wd'])
        env_sc['wd'], env_scan['wd'] = sco, scurve
        if w is not None: env['wd'], env_sig['wd'] = w, sig
        say(f"   wd: {f'{w:+.0f} mV (sig~{sig:.0f})' if w is not None else 'unmeasured'} score={sco:.3f}")

    ui = {k: float(dm[k]) for k in PARAM_KEYS}
    ui.update(model='parabola+cone' if family == 'parabola' else family,
              wx=env.get('wx', float('nan')),
              wy=env.get('wy', float('nan')),
              wd=env.get('wd', float('nan')))
    fit = {'ui': ui,
           'env_status': {k: ('measured' if k in env else 'unmeasured') for k in ('wx', 'wy', 'wd')},
           'ell_status': ell_status,
           'status': status,
           'source': f'spammm.charge_rings.fit_seed sites=ring-matched-filter@{volts[ib]:.3f}V'
                     + (f' BIAS_ASSUMED({bias_note})' if bias_note else ''),
           'axes': {ax: (None if res[ax]['d'] is None else
                         dict(n_pairs=res[ax]['n_pairs'], rms=res[ax]['info']['rms'],
                              active_bounds=res[ax]['info']['active_bounds'],
                              jac_svd=res[ax]['info']['jac_svd'],
                              reason=res[ax].get('reason'))) for ax in ('x', 'y')},
           'body_fit_scores': body_log,
           'derived': {'xcuts': res['x']['pos'], 'ycut': res['y']['pos'], 'xy_V': Vxy,
                       'Vtouch_x': contact_voltage(family, dm, iso, ppa, px, 0.),
                       'Vtouch_y': contact_voltage(family, dm, iso, ppa, py, 90.),
                       'detected_sites_px': pts.tolist(), 'pitch_px': [px, py]}}
    (outd / 'batch_fit.json').write_text(json.dumps(fit, indent=1))
    # real per-dataset env measurements -> joint shared-ratio env fit
    (outd / 'env_measurements.json').write_text(json.dumps(
        {'dataset': label, 'lever_arm_eV_per_V': None,
         'shifts': {k: {'v_mV': float(env[k]) if k in env else None,
                        'sig_mV': float(env_sig[k]) if k in env_sig else None,
                        'measured': k in env,
                        'overlap_score': float(env_sc.get(k, 0.)),
                        'positions': env_pos.get(k),
                        'scan_mV': env_scan[k][0].tolist() if k in env_scan else None,
                        'scan_score': env_scan[k][1].tolist() if k in env_scan else None}
                    for k in ('wx', 'wy', 'wd')}}, indent=1))
    geo = dict(geo_schema or {},
               cell_A=[[py / ppa, 0.], [0., cell_b_A]],          # cell must reproduce DETECTED pitches
               origin_pixel=[float(cols[0]), float(rows[0])], pixels_per_A=float(ppa),
               system='auto-registered RING lattice from nascent blobs (provisional)',
               note='ring-site lattice — detected centers; may not equal the molecular basis')
    (outd / 'batch_geometry.json').write_text(json.dumps(geo, indent=1))
    geo_path = outd / 'batch_geometry.json'
    fit['geometry_sha256'] = hashlib.sha256(geo_path.read_bytes()).hexdigest()
    fit['measurement_geometry'] = 'fixed quantized xV/yV cut_spec anchors'
    (outd / 'batch_fit.json').write_text(json.dumps(fit, indent=1))
    say(f'   -> {outd}/batch_fit.json + batch_geometry.json [{status}]')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.5))
    for ax, ii in zip(axs, [ib, min(ib + 8, len(imgs) - 1)]):
        ax.imshow(imgs[ii], cmap='gray'); ax.set_title(f'{volts[ii]:.3f} V')
        ax.plot(pts[:, 0], pts[:, 1], 'y+', ms=12, mew=1.5)
        for cc in cols: ax.axvline(cc, color='c', lw=.4, alpha=.6)
        for rr in rows: ax.axhline(rr, color='m', lw=.4, alpha=.6)
    fig.suptitle(f'{label}: {len(pts)} detected ring sites, pitch {px:.0f}x{py:.0f} px')
    fig.tight_layout(); fig.savefig(outd / 'batch_sites.png', dpi=130); plt.close(fig)
    say('   -> batch_sites.png')
    return fit
