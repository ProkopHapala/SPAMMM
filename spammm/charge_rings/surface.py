"""Headless ring-surface model + stack/cut helpers shared by GUI, plotting
and batch fitting scripts.

ONE parametrized 3D surface, drawn consistently on xV/yV/diag cuts and xy
maps of an experimental (x,y,V) stack. Two radial families, same envelope:

    ring at voltage V, env shift env [V]:
        centre(V)  = site + (s,sy)*(V - V0) + (dx,dy)             [px]
            — env-FREE: conditioning shifts the threshold (radius), never
              the tip field position at a given lab bias (cond_rings
              convention; see REVIEW_joint_energetic_fitting.md §1.8)
        semi-axes  = (r(V), r(V)*ell), major axis rotated phi      [px]
        r(V) uses u = V - V0 - env                                  [V]

    family 'parabola' (Stage A, GUIDELINE_FIT_DESIGN.md):
        r^2 = A^2*u + (kc*u)^2 ,   u = V - V0 - env
        -> kc is the cone/opening term; q>=0 by construction, cannot
           represent mirror-like closing (DESIGN_tip_isosurface.md §7)

    family 'iso' (analytic kernel isosurface, DESIGN_tip_isosurface.md §2):
        rho(V) of f(s) = R*g(s) + P   [s = rho^2 in A^2]
        g(s) = (s+h^2)^-1/2 + Q*h^2*(s+h^2)^-5/2
               - (s+H^2)^-1/2 - Q*H^2*(s+H^2)^-5/2
        h = tip charge-centre height, H = h-2*zV0 image distance,
        P = -zV0/(h+zVd-zV0) capacitor-plate constant.
        Vertex-anchored form:  V(u) = (V0+env) * f(0)/f(u^2-h^2)
        => the 'wx/wy/wd' vertex shifts rescale the whole V-graph by
        (V0+env)/V0 — the exact env-conditioning V_h(u) =
        (Lam_h/Lam_0)*V_0(u) of the design doc §6.

Model dict `d`: A,V0,s,sy,dV,kc,dx,dy,ell,phi (PARAM_KEYS order).
Iso dict `iso`: h,qzz,R,zV0,zVd + bool mirror,plate — the caller supplies
sensible defaults (fit_from_json(model_d=..., iso=..., env=...)).
"""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.optimize import brentq

from .io import load_txt_stack  # noqa: F401  (re-export)
from .fields import (f_field, g_derivs0, plate_const,
                                       bottom_metric, quadrupole_for_metric)

# model dict keys in p-array order + the row8_fit offset_parabola seed
PARAM_KEYS = ['A', 'V0', 's', 'dV', 'kc', 'dx', 'dy', 'ell', 'phi', 'sy']
# name -> env_shifts_V subset index (i&1->wx, i&2->wy, i&4->wd, 8->dV).
# THE single authority: drivers must index env shifts through this map,
# never through ad-hoc dicts (the historical 'wd':3 bug selected wx+wy).
ENV_IDX = {'base': 0, 'wx': 1, 'wy': 2, 'wx+wy': 3, 'wd': 4,
           'wx+wd': 5, 'wy+wd': 6, 'wx+wy+wd': 7, 'dV': 8}
# label/color index i must match env_shifts_V subset-sum order: i&1->wx, i&2->wy, i&4->wd;
# none are black/white/gray so they stay readable on the grayscale experiment
ENV_LABELS = ['base', '+wx', '+wy', '+wx+wy', '+wd', '+wx+wd', '+wy+wd', '+wx+wy+wd', '+dV']
ENV_COLS = ['red', 'cyan', 'orange', 'olive', 'darkgreen', 'deepskyblue', 'magenta', 'violet', 'hotpink']
# copies drawn by default: base + the three primary retarded copies; the
# multi-subset copies and +dV stay available but hidden unless asked for
ENV_ON_IDX = {0, 1, 2}                    # wd copy exists in fits but has no measured reference -> not drawn
# neutral model fallback for fit_from_json when the caller gives no seed
_NEUTRAL_MODEL = dict(zip(PARAM_KEYS, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]))


def q_to_kc(p, iA=0, iq=4):
    """Legacy param[4] was q in 1/V: r^2=A^2*u*(1+q*u) = A^2*u + (A*sqrt(q)*u)^2.
    New param[4] is kc = cone slope in px/V: r^2 = A^2*u + (kc*u)^2."""
    p = np.array(p, dtype=float)
    p[iq] = p[iA] * np.sqrt(max(p[iq], 0.))
    return p


def ui_q_to_kc(ui):
    """Legacy saved states stored 'q' (1/V); the widget is now 'kc' = A*sqrt(q) px/V."""
    ui = dict(ui)
    if 'kc' not in ui and 'q' in ui:
        ui['kc'] = ui.get('A', 1.) * np.sqrt(max(ui['q'], 0.))
    return ui


def fit_from_json(path, model_d=None, iso=None, env=None):
    """(d, iso, family, env_mV) from a guide-fit JSON — 'ui' widget-state
    files, saved fits (parameters + iso_parameters + model), and legacy
    row*_fit.json 'models' files all parse here. Missing entries fall back
    to the caller-supplied `model_d`/`iso`/`env` dicts (neutral defaults
    when omitted — experiment-specific seeds belong to the driver)."""
    j = json.loads(Path(path).read_text())
    d = dict(_NEUTRAL_MODEL)
    if model_d:
        d.update(model_d)
    iso = dict(iso or {})
    env = dict(env or dict(wx=0., wy=0., wd=0.))
    family = 'parabola'
    if 'ui' in j:
        ui = ui_q_to_kc(j['ui'])
        for k in PARAM_KEYS:
            if k in ui:
                d[k] = float(ui[k])
        for k in env:
            if k in ui:
                env[k] = float(ui[k])
        for k in iso:
            if f'iso_{k}' in ui:
                iso[k] = bool(ui[f'iso_{k}']) if isinstance(iso[k], bool) else float(ui[f'iso_{k}'])
        if 'model' in j:
            family = j['model']
        elif 'model' in ui:
            family = ('multipole' if 'multipole' in str(ui['model']) else
                      'iso' if 'iso' in str(ui['model']) else 'parabola')
        if 'iso_parameters' in j:
            iso.update(j['iso_parameters'])
        if 'env_mV' in j:
            env.update(zip(('wx', 'wy', 'wd'), j['env_mV']))
        if 'model_state' in j:
            d.update({k: float(j['model_state'][k]) for k in PARAM_KEYS})
        return d, iso, family, env
    if 'models' in j:
        p = np.array(j['models'][j['selected_model']]['parameters'], float)
    elif 'parameters' in j:
        p = np.array(j['parameters'], float)
    else:
        raise ValueError(f'{path} is not a guide-fit JSON (need "models", "parameters" or "ui")')
    if 'kc_px_per_V' not in j.get('param_names', []):
        p = q_to_kc(p)
    for i, k in enumerate(PARAM_KEYS[:len(p)]):
        d[k] = p[i]
    if 'env_mV' in j:
        env.update(zip(('wx', 'wy', 'wd'), j['env_mV']))
    return d, iso, family, env


# ---------------------------------------------------------------- stacks ---
def hipass(raw, sigma=6.):
    """sigma-6 high-pass along the spatial axis + per-V median removal."""
    hp = raw - gaussian_filter1d(raw, sigma, axis=1)
    return hp - np.median(hp, axis=1, keepdims=True)


def artifact_peaks(imgs, prom_min=5., rmin=4., rmax=None, axw=15., nmax=40,
                   stride=1):
    """Prominent periodic-artifact peaks of an image stack -> (m,2) (fy,fx)
    in FFT bins (cycles/image). A stable periodic texture (checkerboard,
    moire, scan interlace) piles its power into a few narrow off-axis bins
    of the stack-mean |FFT2|; localised structure is broadband. A peak is
    a local maximum of |FFT| standing >= prom_min above a 9-bin median
    background, inside the annulus rmin..rmax bins and at least axw deg
    off the axes (lattice reciprocal spots near the axes and the slow
    background are thus protected). Sorted by prominence.
    NOTE: a genuine lattice-scale periodic modulation (e.g. a centered
    lattice's lowest off-axis spots) is indistinguishable from an artifact
    here — inspect the returned list before notching."""
    F = None
    for im in imgs[::stride]:
        f = np.abs(np.fft.fftshift(np.fft.fft2(im - im.mean())))
        F = f if F is None else F + f
    from scipy.ndimage import maximum_filter, median_filter
    H, W = F.shape
    Y, X = np.mgrid[-H // 2:H // 2, -W // 2:W // 2]
    R = np.hypot(X, Y)
    ang = np.abs(np.degrees(np.arctan2(Y, X)))
    ax = np.minimum.reduce([ang, np.abs(ang - 90), np.abs(ang - 180)])
    rmax = R.max() if rmax is None else rmax
    sel = (R >= rmin) & (R <= rmax) & (ax > axw)
    S = F / (median_filter(F, 9) + 1e-30)
    pk = sel & (S >= prom_min) & (F >= maximum_filter(F, 3, mode='constant'))
    ys, xs = np.nonzero(pk)
    order = np.argsort(S[ys, xs])[::-1]
    keep, out = [], []
    for i in order:
        y, x = ys[i], xs[i]
        if any((y - y0) ** 2 + (x - x0) ** 2 <= 16 for y0, x0 in keep):
            continue
        keep.append((y, x))
        out.append((y - H // 2, x - W // 2))
        if len(out) >= nmax:
            break
    return np.array(out, float) if out else np.zeros((0, 2))


def fourier_notch(img, peaks, sig=1.5):
    """Remove +-pairs of narrow frequency peaks from one frame — the
    periodic checkerboard/moire/stripe component at each peak bin,
    phase-agnostic (a drifting texture is removed at any phase). peaks =
    (m,2) (fy,fx) bins as returned by artifact_peaks; sig = Gaussian notch
    radius in bins."""
    if not len(peaks):
        return img
    H, W = img.shape
    Y, X = np.mgrid[-H // 2:H // 2, -W // 2:W // 2]
    m = np.ones((H, W))
    for fy, fx in peaks:
        m *= (1. - np.exp(-((Y - fy) ** 2 + (X - fx) ** 2) / (2 * sig * sig))) \
           * (1. - np.exp(-((Y + fy) ** 2 + (X + fx) ** 2) / (2 * sig * sig)))
    F = np.fft.fftshift(np.fft.fft2(img))
    return np.real(np.fft.ifft2(np.fft.ifftshift(F * m)))


def notch_stack(imgs, peaks=None, sig=1.5, stride=4, **kw):
    """(imgs_clean, peaks): fourier_notch applied to every frame; peaks
    auto-detected by artifact_peaks(stride=stride, **kw) when not given."""
    if peaks is None:
        peaks = artifact_peaks(imgs, stride=stride, **kw)
    return np.stack([fourier_notch(im, peaks, sig) for im in imgs]), peaks


def band_cut(imgs, pos, hw, kind):
    """Band-averaged cut: xV averages rows pos+-hw, yV columns."""
    lo, hi = max(0, pos - hw), pos + hw + 1
    return imgs[:, lo:hi, :].mean(axis=1) if kind == 'xV' else imgs[:, :, lo:hi].mean(axis=2)


def band_cut_tilted(imgs, P, hw, kind):
    """Tilt-following band: P[i] = center position along the cut normal at
    slice i (x for yV, y for xV), so the cut tracks the drifting ring axis
    (c(V) = site + d + s*u) instead of a fixed chord. Linear interp, +-hw avg."""
    nV, H, W = imgs.shape
    N = H if kind == 'yV' else W
    out = np.zeros((nV, N))
    for i in range(nV):
        for o in range(-hw, hw + 1):
            p = np.clip(P[i] + o, 0, (W if kind == 'yV' else H) - 1.001)
            c0, fr = int(p), p - int(p)
            if kind == 'yV': out[i] += imgs[i][:, c0] * (1 - fr) + imgs[i][:, c0 + 1] * fr
            else:            out[i] += imgs[i][c0, :] * (1 - fr) + imgs[i][c0 + 1, :] * fr
    return out / (2 * hw + 1)


def tilt_axis_P(kind, base, off, d, volts):
    """Cut-normal centre position per slice for a tilt-following xV/yV cut:
    P[i] = base + off + d_orth + s_orth*(V_i - V0)  — for yV the normal is x
    (s, dx), for xV it is y (sy, dy). The cut then passes through the ring
    centres at every voltage instead of slicing an off-centre chord."""
    os_, od_ = ('sy', 'dy') if kind == 'xV' else ('s', 'dx')
    return base + off + d[od_] + d[os_] * (np.asarray(volts) - d['V0'])


def band_diag(imgs, anchor, dv, nv, hw):
    """Band along line anchor + k*dv averaged +-hw px along normal nv ->
    (ks, band (nV,nk)). anchor quantized to int px (band covers subpixel)."""
    H, W = imgs.shape[1:]
    a = np.round(anchor).astype(float)
    lim = []
    for c, dc, lo, hi in ((a[0], dv[0], hw, W - 1 - hw), (a[1], dv[1], hw, H - 1 - hw)):
        t1, t2 = (lo - c) / dc, (hi - c) / dc
        lim.append((min(t1, t2), max(t1, t2)))
    k0, k1 = int(np.ceil(max(l[0] for l in lim))), int(np.floor(min(l[1] for l in lim)))
    if k1 <= k0:
        return np.array([0.]), np.zeros((len(imgs), 1))
    ks = np.arange(k0, k1 + 1)
    pts = a[:, None] + ks[None, :] * dv[:, None]                    # (2, nk)
    band = np.zeros((len(imgs), len(ks)))
    for o in range(-hw, hw + 1):
        crd = pts + o * nv[:, None]
        for i, im in enumerate(imgs):
            band[i] += map_coordinates(im, [crd[1], crd[0]], order=1, mode='constant', cval=0.)
    return ks, band / (2 * hw + 1)


def band_diag_tilted(imgs, P, dv, nv, hw):
    """Tilt-following diagonal band: at slice i the cut is the line
    {q : nv·q = P[i]} — the band tracks the drifting ring axis along its
    normal like band_cut_tilted does for xV/yV. +-hw px avg, linear interp."""
    H, W = imgs.shape[1:]
    lim = []
    for a_n in (float(np.min(P)), float(np.max(P))):        # k-window union over the P range
        an = nv * a_n
        for c, dc, lo, hi in ((an[0], dv[0], hw, W - 1 - hw), (an[1], dv[1], hw, H - 1 - hw)):
            t1, t2 = (lo - c) / dc, (hi - c) / dc
            lim.append((min(t1, t2), max(t1, t2)))
    k0, k1 = int(np.ceil(min(l[0] for l in lim))), int(np.floor(max(l[1] for l in lim)))
    if k1 <= k0:
        return np.array([0.]), np.zeros((len(imgs), 1))
    ks = np.arange(k0, k1 + 1)
    band = np.zeros((len(imgs), len(ks)))
    for i, im in enumerate(imgs):
        pts = nv[:, None] * P[i] + ks[None, :] * dv[:, None]   # (2, nk) on line nv·q = P[i]
        for o in range(-hw, hw + 1):
            crd = pts + o * nv[:, None]
            band[i] += map_coordinates(im, [crd[1], crd[0]], order=1, mode='constant', cval=0.)
    return ks, band / (2 * hw + 1)


def tilt_axis_normal(spec, off, d, volts):
    """Normal position P(V) of a tilt-following band for ANY cut kind:
    P = n_base + off + (register·nv) + (drift·nv)·(V−V0), with n_base the
    normal coordinate of the raw lattice line (cut_spec). For xV/yV this
    equals tilt_axis_P; diagonals follow their own band normal."""
    n0 = spec.get('n_base', spec['base']) + off + float(np.dot([d['dx'], d['dy']], spec['nv']))
    return n0 + float(np.dot([d['s'], d['sy']], spec['nv'])) * (np.asarray(volts, float) - d['V0'])


# --------------------------------------------------------------- lattice ---
def lattice_grid(cen, shape, cell, ppa):
    """(rows, cols, pitch_x, pitch_y, origin, grid_sites) from registered
    basis-0 site pixels `cen` (sites_px(..., basis_sel=[0]))."""
    inside = cen[(cen[:, 1] > 3) & (cen[:, 1] < shape[0] - 3)]
    ys = np.sort(inside[:, 1])
    rows = [round(float(ys[g].mean()), 1) for g in np.split(np.arange(len(ys)), np.flatnonzero(np.diff(ys) > 5) + 1)]
    xs = np.sort(inside[:, 0])
    cols = [float(xs[g].mean()) for g in np.split(np.arange(len(xs)), np.flatnonzero(np.diff(xs) > 5) + 1)]
    pitch_x = float(np.median(np.diff(cols))) if len(cols) > 1 else float(np.linalg.norm(cell[1]) * ppa)
    pitch_y = float(np.median(np.diff(rows))) if len(rows) > 1 else float(np.linalg.norm(cell[0]) * ppa)
    pos = [c for c in cols if c > 0]
    origin = float(min(pos)) if pos else float(cols[0])
    grid_sites = np.array([[origin + j * pitch_x, rows[0] + k * pitch_y]
                           for j in range(-4, 9) for k in range(-2, 6)])
    return rows, cols, pitch_x, pitch_y, origin, grid_sites


def cut_spec(kind, base, off, dxy, pitch_x, pitch_y, origin):
    """anchor/dv/nv/ckey of a named cut ('xV','yV','d1','d2') through lattice
    line `base` + `off` px along the normal; dxy = fitted (dx,dy) site shift."""
    if kind == 'xV':
        dv, nv = np.array([1., 0.]), np.array([0., 1.])
        anchor = np.array([0., base + dxy[1] + off])
    elif kind == 'yV':
        dv, nv = np.array([0., 1.]), np.array([1., 0.])
        anchor = np.array([base + dxy[0] + off, 0.])
    else:                                                            # lattice diagonal
        dv = np.array([pitch_x, (1. if kind == 'd1' else -1.) * pitch_y])
        dv = dv / np.linalg.norm(dv)
        nv = np.array([-dv[1], dv[0]])
        anchor = np.array([origin + dxy[0], base + dxy[1]]) + nv * off
    anchor = np.round(anchor).astype(float)                          # 1px quantize -> stable keys
    # normal coordinate of the RAW lattice line (before dxy/off) — needed to
    # rebuild a frozen band position; for xV/yV it is simply `base`.
    n_base = float(base) if kind in ('xV', 'yV') else float(nv @ np.array([origin, base]))
    return dict(kind=kind, base=base, off=off, anchor=anchor, dv=dv, nv=nv,
                n_base=n_base, ckey=(kind, int(round(float(nv @ anchor)))))


def snap_diag_base(kind, base, pitch_x, pitch_y, origin, row0, cx=None):
    """Snap a d1/d2 cut's anchor-y to the nearest SITE-THREADING diagonal.
    A diagonal with dv=(px,+-py) only passes lattice sites when its anchor-y
    equals a site row (row0 + m*py); off-row bases miss every site by up to
    half the diagonal pitch (~px*py/2h ~ 24 px) so the drawn cut never
    crosses ring centres. `base` is the y the diagonal should cross at
    x=cx (default x=origin, i.e. nearest in normal distance); with cx=frame
    centre a mid-frame base picks the long diagonal through the image
    centre rather than a short edge diagonal. Returns (snapped_base, m)."""
    h = np.hypot(pitch_x, pitch_y)
    nv = np.array([-pitch_y, pitch_x]) / h if kind == 'd1' \
        else np.array([pitch_y, pitch_x]) / h
    pt = np.array([origin if cx is None else cx, base])
    m = int(round((nv @ pt - nv @ np.array([origin, row0]))
                  / (pitch_x * pitch_y / h)))
    return row0 + m * pitch_y, m


def cut_centers(anchor, nv, grid_sites, dxy, reach_px):
    """Lattice sites within reach_px of the cut line — off-line sites still
    intersect when rings are large (shorter chords, later vertices)."""
    perp = np.abs((grid_sites + np.asarray(dxy)[None, :] - anchor) @ nv)
    return grid_sites[perp <= reach_px]


def env_shifts_V(wx_mV, wy_mV, wd_mV, dV):
    """9 copy shifts [V]: 2^3 subset sums (i&1->wx, i&2->wy, i&4->wd) + the
    dV contact copy. wx,wy,wd are VERTEX shifts (mV), same semantics for
    both families — the iso copy rescales its whole V-graph accordingly."""
    w = np.array([wx_mV, wy_mV, wd_mV]) / 1000.
    # sum ONLY the selected bits — NaN*False is NaN, so an unmeasured (NaN)
    # shift must not poison the base copy or copies that don't include it
    return [float(sum(w[b] for b in range(3) if i >> b & 1)) for i in range(8)] + [dV]


# ------------------------------------------------------- radial profiles ---
def iso_geom(iso):
    """(h, H, Q, R, P) from the iso dict; mirror/plate toggles -> H=inf, P=0."""
    h, Q, R = iso['h'], iso['qzz'], iso['R']
    H = h - 2. * iso['zV0'] if iso.get('mirror', True) else np.inf
    P = plate_const(h, iso['zV0'], iso['zVd']) if iso.get('plate', True) else 0.
    return h, H, Q, R, P


def multipole_coefficients(iso):
    """Even multipoles in image-aligned tip-plane axes (x right, y down)."""
    cs = np.zeros(10)
    cs[0], cs[6] = 1., iso['qzz']
    cs[4], cs[5], cs[9] = (iso.get(k, 0.) for k in ('qxx', 'qyy', 'qxy'))
    return cs


def multipole_value_gradient(q, iso):
    """Exact even field and its spatial gradient; q in image-aligned Å."""
    q = np.asarray(q, float)
    h, H, Q, R, P = iso_geom(iso)
    s = np.sum(q*q, axis=-1)
    a = s+h*h
    C, Cp = a**-2.5, -2.5*a**-3.5
    gp = -.5*a**-1.5 - 2.5*Q*h*h*a**-3.5
    if np.isfinite(H):
        b = s+H*H
        C -= b**-2.5
        Cp += 2.5*b**-3.5
        gp += .5*b**-1.5 + 2.5*Q*H*H*b**-3.5
    T = np.array([[iso.get('qxx', 0.), iso.get('qxy', 0.)/2],
                  [iso.get('qxy', 0.)/2, iso.get('qyy', 0.)]])
    qt = q @ T
    quad = np.sum(q*qt, axis=-1)
    val = f_field(s, h, H, Q, R, P) + R*C*quad
    grad = 2*R*((gp+Cp*quad)[..., None]*q + C[..., None]*qt)
    return val, grad


def iso_bottom_metric(iso):
    h, H, _, R, P = iso_geom(iso)
    return bottom_metric(multipole_coefficients(iso), h, H, R, P)


def iso_for_bottom_metric(iso, metric):
    """Compensate physical quadrupoles to realize a protected bottom metric."""
    h, H, _, R, P = iso_geom(iso)
    cs = quadrupole_for_metric(metric, multipole_coefficients(iso), h, H, R, P)
    return dict(iso, qxx=float(cs[4]), qyy=float(cs[5]), qxy=float(cs[9]))


def multipole_chord(dv, anchor, vv, env, centers, d, iso, ppa, drift=None):
    """Exact two-crossing central-ring cuts, returned as mid/half in pixels.

    A logarithmic bracket grid includes the conic maximum, followed by batched
    bisection. More than two detected roots is unsupported and raises explicitly.
    Absent contours/cuts are NaN. No ellipse surrogate is used for the roots.
    env may be an array of shifts -> batched (ne,nc,nv) result (GPU path).
    """
    from . import multipole_cl
    if multipole_cl._cl() is not None:
        mid, half, nroots = multipole_cl.chords_cl(
            dv, anchor, vv, env, centers, d, iso, ppa, drift)
        if np.any(nroots > 2):
            raise ValueError('multipole cut has multiple components; central-ring GUI requires two crossings')
        return (mid[0], half[0]) if np.ndim(env) == 0 else (mid, half)
    vv = np.atleast_1d(vv).astype(float)
    assert np.ndim(env) == 0, 'batched env chords require the OpenCL path'
    dv = np.asarray(dv, float)
    B = iso_bottom_metric(iso)
    drift = np.array([d['s'], d['sy']]) if drift is None else np.asarray(drift)
    q0 = (np.asarray(anchor)-np.asarray(centers)[:, None, :]
          - np.array([d['dx'], d['dy']]) - (vv-d['V0'])[None, :, None]*drift)/ppa
    t0 = -np.einsum('...i,i->...', q0@B, dv)/(dv@B@dv)
    # Include very small radii at onset as well as distant high-bias roots.
    rmax = float(iso.get('rmax_A', 600.))
    offsets = np.r_[-np.geomspace(rmax, iso['h']*1e-7, 64), 0., np.geomspace(iso['h']*1e-7, rmax, 64)]
    t = t0[..., None] + offsets
    f0 = multipole_value_gradient(np.zeros(2), iso)[0]
    level = (d['V0']+env)/vv*f0
    val = multipole_value_gradient(q0[..., None, :]+t[..., None]*dv, iso)[0]-level[None, :, None]
    cross = (val[..., :-1] >= 0) != (val[..., 1:] >= 0)
    count = cross.sum(-1)
    if np.any(count > 2):
        raise ValueError('multipole cut has multiple components; central-ring GUI requires two crossings')
    valid = (count == 2) & (vv[None, :] > d['V0']+env)
    edges = []
    for mask in (cross, cross[..., ::-1]):
        idx = np.argmax(mask, axis=-1)
        if mask is not cross:
            idx = cross.shape[-1]-1-idx
        lo = np.take_along_axis(t, idx[..., None], -1)[..., 0]
        hi = np.take_along_axis(t, (idx+1)[..., None], -1)[..., 0]
        flo = multipole_value_gradient(q0+lo[..., None]*dv, iso)[0]-level
        for _ in range(32):
            mid = (lo+hi)/2
            fm = multipole_value_gradient(q0+mid[..., None]*dv, iso)[0]-level
            same = (fm >= 0) == (flo >= 0)
            lo, hi = np.where(same, mid, lo), np.where(same, hi, mid)
            flo = np.where(same, fm, flo)
        edges.append(np.where(valid, (lo+hi)*.5*ppa, np.nan))
    return (edges[0]+edges[1])/2, (edges[1]-edges[0])/2


def multipole_outline(V, env, d, iso, ppa, nth=97):
    """Exact central-ring outline about the field origin, in relative pixels."""
    from . import multipole_cl
    if multipole_cl._cl() is not None:
        pts, nroots = multipole_cl.outlines_cl(V, env, d, iso, ppa, nth)
        if np.ndim(env) == 0:
            pts, nroots = pts[0], nroots[0]
        if np.any(nroots > 1):
            raise ValueError('multipole outline has multiple radial components')
        ok = nroots == 1
        if np.any(ok.any(axis=-1) & ~ok.all(axis=-1)):   # per env copy
            raise ValueError('multipole contour is not closed within the configured radial domain')
        return pts
    B = iso_bottom_metric(iso)
    assert np.ndim(env) == 0, 'batched env outlines require the OpenCL path'
    if V <= d['V0']+env:
        return np.full((nth, 2), np.nan)
    th = np.linspace(0, 2*np.pi, nth)
    rays = np.column_stack((np.cos(th), np.sin(th)))
    f0 = multipole_value_gradient(np.zeros(2), iso)[0]
    level = (d['V0']+env)/V*f0
    radii = np.r_[0., np.geomspace(iso['h']*1e-7, iso.get('rmax_A', 600.), 128)]
    field = multipole_value_gradient(rays[:, None, :]*radii[None, :, None], iso)[0]-level
    cross = (field[:, :-1] >= 0) != (field[:, 1:] >= 0)
    if np.any(cross.sum(-1) > 1):
        raise ValueError('multipole outline has multiple radial components')
    valid = cross.sum(-1) == 1
    idx = np.argmax(cross, axis=-1)
    lo, hi = radii[idx], radii[idx+1]
    for _ in range(36):
        mid = (lo+hi)/2
        value = multipole_value_gradient(rays*mid[:, None], iso)[0]
        lo, hi = np.where(value > level, mid, lo), np.where(value > level, hi, mid)
    if np.any(valid) and not np.all(valid):
        raise ValueError('multipole contour is not closed within the configured radial domain')
    return np.where(valid[:, None], rays*((lo+hi)*.5*ppa)[:, None], np.nan)


def iso_plate_fraction(iso):
    """Return the on-axis plate fraction ``P / (R*g(0) + P)``.

    This is a dimensionless gauge for the capacitor contribution. The
    caller's iso dictionary is never modified.
    """
    h, H, Q, R, P = iso_geom(iso)
    if not np.all(np.isfinite([h, Q, R, P])) or h <= 0 or R <= 0:
        raise ValueError('iso_plate_fraction requires finite h, Qzz, R and P with h,R > 0')
    g0, g1, _ = g_derivs0(h, H, Q)
    f0 = R * g0 + P
    if not np.isfinite(f0) or g0 <= 0 or g1 >= 0 or f0 <= 0:
        raise ValueError('iso parameters do not define a physical on-axis vertex')
    beta = P / f0
    if not np.isfinite(beta) or beta < 0 or beta >= 1:
        raise ValueError(f'iso plate fraction must lie in [0, 1); got {beta!r}')
    return float(beta)


def anchored_iso_plate(iso, fraction, *, curvature_scale=None):
    """Return a plate-adjusted iso dict preserving its vertex and curvature.

    The requested fraction is ``beta = P/(R*g(0)+P)``. The monopole ``R``,
    quadrupole ``Qzz``, mirror coordinate ``zV0``, and mirror toggle remain
    fixed. Height and capacitor distance are solved from the existing field
    so that ``-f(0)/(V0*f'(0))`` is invariant. An optional positive
    ``curvature_scale`` overrides the reference ``-f(0)/f'(0)`` [A^2]; this
    can anchor an iso control to an independently measured low-bias guide.
    No input object is mutated.
    """
    beta = float(fraction)
    if not np.isfinite(beta) or beta < 0 or beta >= 1:
        raise ValueError(f'plate fraction must be finite and in [0, 1); got {fraction!r}')
    ref_beta = iso_plate_fraction(iso)
    h_ref, H_ref, Q, R, P_ref = iso_geom(iso)
    g0_ref, g1_ref, _ = g_derivs0(h_ref, H_ref, Q)
    reference_scale = -(R * g0_ref + P_ref) / (R * g1_ref)
    if curvature_scale is None:
        curvature_scale = reference_scale
    curvature_scale = float(curvature_scale)
    if not np.isfinite(curvature_scale) or curvature_scale <= 0:
        raise ValueError('reference iso field has no positive vertex-curvature scale')
    if (curvature_scale == reference_scale and
            np.isclose(beta, ref_beta, rtol=1e-12, atol=1e-12)):
        return dict(iso)

    def height_residual(h):
        H = h - 2. * float(iso['zV0']) if iso.get('mirror', True) else np.inf
        g0, g1, _ = g_derivs0(h, H, Q)
        return g0 + curvature_scale * (1. - beta) * g1

    lo, hi = h_ref / 64., h_ref * 64.
    scan = np.unique(np.r_[np.geomspace(lo, hi, 513), h_ref])
    vals = np.array([height_residual(h) for h in scan])
    roots = []
    for i in range(len(scan) - 1):
        if vals[i] == 0:
            roots.append(float(scan[i]))
        elif vals[i] * vals[i + 1] < 0:
            roots.append(float(brentq(height_residual, scan[i], scan[i + 1], xtol=1e-12)))
    if vals[-1] == 0:
        roots.append(float(scan[-1]))
    physical = []
    for h in roots:
        H = h - 2. * float(iso['zV0']) if iso.get('mirror', True) else np.inf
        g0, g1, _ = g_derivs0(h, H, Q)
        if np.isfinite(g0) and np.isfinite(g1) and g0 > 0 and g1 < 0:
            physical.append(h)
    if not physical:
        raise ValueError(f'no positive physical height root for plate fraction {beta:g}')
    h = min(physical, key=lambda x: abs(np.log(x / h_ref)))

    out = dict(iso)
    out['h'] = float(h)
    if beta == 0.:
        zVd = float(iso['zVd'])
        if not np.isfinite(zVd):
            raise ValueError('zero plate fraction requires a finite reference zVd to retain')
        out['plate'] = False
        out['zVd'] = zVd
        return out

    H = h - 2. * float(iso['zV0']) if iso.get('mirror', True) else np.inf
    g0, g1, _ = g_derivs0(h, H, Q)
    if g0 <= 0 or g1 >= 0:
        raise ValueError('height root does not define a physical radial field')
    P = beta / (1. - beta) * R * g0
    zV0 = float(iso['zV0'])
    zVd = -zV0 / P - h + zV0
    if not np.isfinite(P) or P <= 0 or not np.isfinite(zVd) or zVd <= 0:
        raise ValueError(f'plate fraction {beta:g} requires a nonpositive or invalid zVd')
    out.update(h=float(h), zVd=float(zVd), plate=True)
    return out


def anchored_multipole_plate(iso, fraction):
    """Change plate opening while retaining the full normalized bottom tensor.

    Uses the vertex-normalized convention (V0 fixed by the caller), fixed R,
    Qzz and mirror plane. It does not assert fixed absolute charging energy.
    """
    B = iso_bottom_metric(iso)
    # The axial profile supplies a compensating h; lateral coefficients then
    # restore BOTH curvatures and orientation, rather than just a radial one.
    opened = anchored_iso_plate(iso, fraction)
    return iso_for_bottom_metric(opened, B)


def compensated_iso_geometry(iso, *, h=None, zV0=None, qzz=None, preserve_metric=False):
    """Edit axial geometry at FIXED on-axis field and radial derivative.

    R and plate distance compensate the requested edit, preserving absolute
    vertex energy calibration. Optionally restore the full even-field bottom
    metric using lateral quadrupoles. Infeasible plate geometries raise.
    """
    href, Href, Qref, Rref, Pref = iso_geom(iso)
    g0, g1, _ = g_derivs0(href, Href, Qref)
    f0, f1 = Rref*g0+Pref, Rref*g1
    B = iso_bottom_metric(iso) if preserve_metric else None
    out = dict(iso)
    for key, value in (('h', h), ('zV0', zV0), ('qzz', qzz)):
        if value is not None:
            out[key] = float(value)
    hn, Hn, Qn, _, _ = iso_geom(out)
    gn0, gn1, _ = g_derivs0(hn, Hn, Qn)
    if hn <= 0 or Hn <= 0 or gn1 >= 0:
        raise ValueError('requested geometry has no physical axial maximum')
    Rn = f1/gn1
    Pn = f0-Rn*gn0
    if Rn <= 0 or Pn < -1e-14 or not np.isfinite([Rn,Pn]).all():
        raise ValueError('fixed-vertex compensation requires a negative plate or invalid amplitude')
    out['R'] = float(Rn)
    if Pn <= 1e-14:
        out['plate'] = False
    else:
        zn = -out['zV0']/Pn-hn+out['zV0']
        if out['zV0'] >= 0 or zn <= 0 or not np.isfinite(zn):
            raise ValueError('compensation requires an unavailable positive capacitor distance')
        out.update(zVd=float(zn),plate=True)
    if preserve_metric:
        out = iso_for_bottom_metric(out, B)
    return out


_ISO_TAB = {}


def iso_table(h, H, Q, R, P, rmax_A=600., n=8192):
    """Physical branch of the parametric isosurface (cached per param set):
    t(u) = f(0)/f(u^2-h^2) tabulated on u in [h, sqrt(h^2+rmax^2)], so that
    V(u) = Vvertex * t(u). Returns (t, s) with s = u^2-h^2 = rho^2 [A^2].
    Interpolate S (not rho) against t: s ~ linear in t at onset, so linear
    interpolation captures the sqrt-onset radius to sub-0.1-px accuracy
    (direct rho interpolation was off by up to ~2.4 px near the vertex).
    Truncated at the first non-finite or non-increasing point (f<=0 or
    back-bending is off the physical branch — e.g. negative Qzz)."""
    key = (h, H, Q, R, P, rmax_A, n)
    if _ISO_TAB.get('key') != key:
        u = np.linspace(h, np.sqrt(h * h + rmax_A * rmax_A), n)
        f = f_field(u * u - h * h, h, H, Q, R, P)
        with np.errstate(divide='ignore', invalid='ignore'):
            t = f[0] / f
        good = np.isfinite(t)
        good[1:] &= np.diff(t) > 0.
        k = n if good.all() else max(int(np.argmax(~good)), 1)
        _ISO_TAB.clear()
        _ISO_TAB.update(key=key, t=t[:k], s=u[:k] ** 2 - h * h)
    return _ISO_TAB['t'], _ISO_TAB['s']


def radius_px(V, env, d, iso, ppa, family='parabola'):
    """Semi-major axis r(V) in px; NaN where no ring exists.
    `env` = vertex shift [V] of this env copy (subset sum of wx,wy,wd, or dV)."""
    if family == 'multipole':
        raise ValueError('a multipole contour has no single radius; use ring_xy or chord')
    Vv = d['V0'] + env
    if family == 'iso':
        t, s = iso_table(*iso_geom(iso))
        sV = np.interp(np.asarray(V, float) / Vv, t, s,
                       left=np.nan, right=np.nan)
        return np.sqrt(np.maximum(sV, 0.)) * ppa
    u = np.asarray(V, float) - Vv
    r2 = d['A'] ** 2 * u + (d['kc'] * u) ** 2
    return np.where((u > 0) & (r2 > 0), np.sqrt(np.maximum(r2, 0.)), np.nan)


# --------------------------------------------------------- surface curves --
def chord_ellipse(dv, anchor, u, r, centers, drift, dxy, ell, phi):
    """EXACT chord of line anchor + s*dv through the moving rotated ellipse:
    centre(u) = centers + dxy + u*drift, semi-axes (r, r*ell), rot phi.
    u (nv,) = V-V0-env, r (nv,) px, centers (nc,2). Solves
    (q+s*dv)^T M (q+s*dv) = 1 -> (mid,half) (nc,nv), NaN where no hit."""
    phi = np.deg2rad(phi)
    c, s = np.cos(phi), np.sin(phi)
    q0 = anchor[None, :] - (centers + np.asarray(dxy)[None, :])      # (nc,2) at u=0
    qx = q0[:, 0][None, :] - u[:, None] * drift[0]                   # (nv,nc)
    qy = q0[:, 1][None, :] - u[:, None] * drift[1]
    with np.errstate(divide='ignore', invalid='ignore'):
        ok_r = np.isfinite(r) & (r > 0)
        imaj = np.where(ok_r, 1. / r ** 2, np.nan)                   # major = r (local x)
        imin = np.where(ok_r, 1. / (r * ell) ** 2, np.nan)           # minor = r*ell
        Mxx = c * c * imaj + s * s * imin
        Myy = s * s * imaj + c * c * imin
        Mxy = s * c * (imaj - imin)
        Aq = (dv[0] ** 2 * Mxx + dv[1] ** 2 * Myy + 2 * dv[0] * dv[1] * Mxy)[:, None]
        Mqx = Mxx[:, None] * qx + Mxy[:, None] * qy
        Mqy = Mxy[:, None] * qx + Myy[:, None] * qy
        Bq = 2 * (dv[0] * Mqx + dv[1] * Mqy)
        Cq = qx * Mqx + qy * Mqy - 1.
        D = Bq * Bq - 4 * Aq * Cq
        ok = (D > 0) & np.isfinite(D) & (Aq > 1e-20)
        mid = np.where(ok, -Bq / (2 * Aq), np.nan)
        half = np.where(ok, np.sqrt(np.maximum(D, 0.)) / (2 * Aq), np.nan)
    return mid.T, half.T                                             # (nc,nv)


def chord(dv, anchor, vv, env, centers, d, iso, ppa, family='parabola'):
    """Convenience wrapper: radius + drift from the model dicts.
    env shifts ONLY the threshold (radius): the tip-centre drift is a
    lab-bias motion shared by every env copy, so the centre uses
    u_c = V - V0 — NOT V - V0 - env (an earlier version translated the
    whole tip field with the copy, which is wrong physics; the copy is a
    different charging threshold of the same field)."""
    if family == 'multipole':
        return multipole_chord(dv, anchor, vv, env, centers, d, iso, ppa)
    uc = vv - d['V0']
    r = radius_px(vv, env, d, iso, ppa, family)
    return chord_ellipse(dv, anchor, uc, r, centers,
                         np.array([d['s'], d['sy']]), np.array([d['dx'], d['dy']]),
                         d['ell'], d['phi'])


def ring_xy(V, env, centers, d, iso, ppa, family='parabola', nth=97):
    """Per-site ring outlines in xy at voltage V: (nc,nth,2) px; sites with
    no ring get all-NaN outlines (safe to concatenate)."""
    uc = V - d['V0']                                           # env-free drift centre (see chord)
    if family == 'multipole':
        pts = multipole_outline(V, env, d, iso, ppa, nth)
        moving = np.asarray(centers) + [d['dx'], d['dy']] + uc*np.array([d['s'], d['sy']])
        if np.ndim(env) == 0:
            return moving[:, None, :] + pts[None, :, :]
        return moving[None, :, None, :] + pts[:, None, :, :]   # (ne,nc,nth,2) batched envs
    re = radius_px(np.array([V]), env, d, iso, ppa, family)[0]
    cx = centers[:, 0] + d['s'] * uc + d['dx']
    cy = centers[:, 1] + d['sy'] * uc + d['dy']
    th = np.linspace(0, 2 * np.pi, nth)
    phi = np.deg2rad(d['phi'])
    ex = re * np.cos(th)
    ey = re * d['ell'] * np.sin(th)
    rx = ex * np.cos(phi) - ey * np.sin(phi)
    ry = ex * np.sin(phi) + ey * np.cos(phi)
    return np.stack([cx[:, None] + rx[None, :], cy[:, None] + ry[None, :]], -1)


def contact_voltage(family, d, iso, ppa, pitch_px, dir_deg=0.):
    """V where the directional semi-axis reaches half pitch (rings touch
    along direction dir_deg; the xy-map first-contact bias)."""
    if family == 'multipole':
        theta = np.deg2rad(dir_deg)
        q = pitch_px/(2*ppa)*np.array([np.cos(theta), np.sin(theta)])
        f = multipole_value_gradient(q, iso)[0]
        f0 = multipole_value_gradient(np.zeros(2), iso)[0]
        return float(d['V0']*f0/f) if f > 0 else np.nan
    a = np.deg2rad(d['phi'] - dir_deg)
    kd = d['ell'] / np.sqrt((d['ell'] * np.cos(a)) ** 2 + np.sin(a) ** 2)
    rt = pitch_px / (2 * kd)
    if family == 'iso':
        t, s = iso_table(*iso_geom(iso))
        return float(d['V0'] * np.interp(rt / ppa, np.sqrt(s), t, left=np.nan, right=np.nan))
    y2 = rt * rt
    A, kc = d['A'], d['kc']
    if A > 0 or kc > 0:   # stable root of kc^2 u^2 + A^2 u - y2 = 0 (no cancellation as kc->0)
        return float(d['V0'] + 2 * y2 / (A * A + np.sqrt(A ** 4 + 4 * kc * kc * y2)))
    return np.nan


# -------------------- low-energy segment machinery --------------------
# Which parts of each env-copy curve are physically valid in the merged
# (low-energy) regime — see FITTING_PROTOCOL.md §4. The retarded lens is
# the symmetric vesica of the TWO same-env rings (e.g. +wx of site i
# inside +wx of its x-neighbour), so it first exists at V_touch + W.

def nbr_groups(centers, pitch_x, pitch_y):
    """Lattice-neighbour masks (nc,nc) bool: 'x' same row at ±pitch_x,
    'y' same column at ±pitch_y, 'd' diagonal at (±pitch_x,±pitch_y)."""
    d = centers[None, :, :] - centers[:, None, :]
    dx, dy = np.abs(d[..., 0]), np.abs(d[..., 1])
    tx, ty = pitch_x * .3, pitch_y * .3
    return {'x': (dy < 1.) & (np.abs(dx - pitch_x) < tx),
            'y': (dx < 1.) & (np.abs(dy - pitch_y) < ty),
            'd': (np.abs(dx - pitch_x) < tx) & (np.abs(dy - pitch_y) < ty)}


def inside_cut(s, mid0, half0):
    """Branch points s (nc_i,nv) inside each site's chord interval
    (mid0,half0) (nc_j,nv) -> (nc_i,nv,nc_j) bool. Pass the chords of the
    copy whose regions are tested (same env as the drawn curve)."""
    lo, hi = mid0 - half0, mid0 + half0
    # pair prefilter: a point of site i can sit inside site j's interval only
    # when their overall V-ranges overlap — most (i,j) pairs never interact,
    # so evaluate the (nc_i,nv,nc_j) product only for candidate pairs.
    s_lo = np.min(np.where(np.isnan(s), np.inf, s), axis=1)
    s_hi = np.max(np.where(np.isnan(s), -np.inf, s), axis=1)
    j_lo = np.min(np.where(np.isnan(lo), np.inf, lo), axis=1)
    j_hi = np.max(np.where(np.isnan(hi), -np.inf, hi), axis=1)
    ii, jj = np.nonzero((j_lo[None, :] < s_hi[:, None]) & (j_hi[None, :] > s_lo[:, None]))
    inb = np.zeros(s.shape[:2] + (mid0.shape[0],), dtype=bool)
    if len(ii):
        inb[ii, :, jj] = (s[ii] > lo[jj]) & (s[ii] < hi[jj])
    return inb


def inside_xy(pts, uc, r0, centers, d):
    """Ring points pts (nc_i,nth,2) inside each site's ellipse at
    (uc = V-V0 — the env-FREE drift u, same convention as chord(), r0) ->
    (nc_i,nth,nc_j) bool. Pass the same env's r0 as the drawn copy so the
    lens is the vesica of the two same-env rings."""
    c = centers + uc * np.array([d['s'], d['sy']])[None, :] + np.array([d['dx'], d['dy']])[None, :]
    Rj = r0 * max(1., d['ell'])                    # test-ellipse semi-major [px]
    # pair prefilter: a point of set i inside site j's ellipse needs
    # |c_i-c_j| < (max |pts_i-c_i|) + Rj — skip provably-far pairs so the
    # (nc_i,nth,nc_j,2) broadcast only runs for candidates.
    ri = np.max(np.nan_to_num(np.linalg.norm(pts - c[:, None, :], axis=-1), nan=-1.), axis=1)
    dc = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=-1)
    ii, jj = np.nonzero(dc <= ri[:, None] + Rj + 1e-9)
    inb = np.zeros(pts.shape[:2] + (len(c),), dtype=bool)
    if len(ii):
        q = pts[ii] - c[jj][:, None, :]            # (P,nth,2)
        phi = np.deg2rad(d['phi'])
        cp, sp = np.cos(phi), np.sin(phi)
        qx = q[..., 0] * cp + q[..., 1] * sp
        qy = -q[..., 0] * sp + q[..., 1] * cp
        inb[ii, :, jj] = (qx / r0) ** 2 + (qy / (r0 * d['ell'])) ** 2 < 1.
    return np.where(bool(uc > 0) and bool(r0 > 0), inb, False)


def surface_inside(pts, V, env, centers, d, iso, ppa, family):
    """Same-env region membership for the SAME surface used by ring_xy."""
    if family != 'multipole':
        r = radius_px(np.array([V]), env, d, iso, ppa, family)[0]
        return inside_xy(pts, V-d['V0'], r, centers, d)
    moving = np.asarray(centers) + [d['dx'], d['dy']] + (V-d['V0'])*np.array([d['s'], d['sy']])
    q = (np.asarray(pts)[:, :, None, :]-moving[None, None, :, :])/ppa
    from . import multipole_cl
    field = (multipole_cl.field_cl(q, iso) if multipole_cl._cl() is not None
             else multipole_value_gradient(q, iso)[0])
    f0 = multipole_value_gradient(np.zeros(2), iso)[0]
    return (field*V > (d['V0']+env)*f0) & (V > d['V0']+env)


def env_valid(inb, ie, nbrs):
    """Valid-segment mask (solid arcs) from inside-region hits.
    inb (…, nc_i, nc_j): point of site i inside site j's SAME-env ring;
    self-hits on the i/j diagonal are dropped.
    ie = env_shifts_V index: 0/8 (base,+dV) -> outside every other ring
    (outer boundary of the merged region); subset copies -> inside the
    same-env ring of the conditioned neighbours (vesica).

    RULE: the geometric same-env vesica — correct for the merged-region
    lens of an isolated repulsive pair. It is NOT a many-body ground-state
    check: it does not verify that the conditioned neighbours are actually
    charged at that point while the OTHER neighbours are not. Use
    ground_state_env() to test energetic consistency; treat solid-arc
    masks as geometric guides, not proven physical states."""
    inb = inb.copy()
    for m in range(min(inb.shape[0], inb.shape[-1])):     # drop i==j hits
        inb[m, ..., m] = False
    if ie in (0, 8):
        return ~inb.any(-1)
    valid = np.ones(inb.shape[:-1], dtype=bool)
    if ie & 1:
        valid &= (inb & nbrs['x'][:, None, :]).any(-1)
    if ie & 2:
        valid &= (inb & nbrs['y'][:, None, :]).any(-1)
    if ie & 4:
        valid &= (inb & nbrs['d'][:, None, :]).any(-1)
    return valid


def ground_state_env(W, eps, field):
    """Ground-state hole configuration of a small cluster — the energetic
    check that env_valid's geometric rule cannot provide.
    eps (n,) = site charging energies eps_i, field (n,) = alpha*psi_i tip
    coupling at the queried point, W (n,n) pair interactions [same units].
        H(h) = sum_i (eps_i - field_i) h_i + sum_{i<j} W_ij h_i h_j
    enumerated over h in {0,1}^n (16 states for 4 sites, 256 for 8).
    Returns (h_min (n,) float 0/1, E_min). The environment shift a drawn
    copy claims, w = sum_j W_ij h_j with h = h_min, can then be compared
    to the copy's stated shift — mismatch means the glyph segment is not
    part of the equilibrium lower envelope."""
    eps, field, W = np.asarray(eps, float), np.asarray(field, float), np.asarray(W, float)
    n = len(eps)
    assert W.shape == (n, n) and field.shape == (n,), 'W/eps/field shape mismatch'
    assert n <= 12, 'enumeration is exponential — keep the active cluster small'
    states = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(float)
    E = states @ (eps - field) + .5 * np.einsum('ni,ij,nj->n', states, W, states)
    k = int(np.argmin(E))
    return states[k], float(E[k])


def ellipse_M(r, ell, phi):
    """Quadratic form M (2,2) of the model ellipse (x-c)'M(x-c)=1 with
    semi-axes (r, r*ell), major axis rotated phi deg. Shared by chord and
    residual evaluation so the optimizer sees the SAME surface as plots."""
    c, s = np.cos(np.deg2rad(phi)), np.sin(np.deg2rad(phi))
    imaj, imin = 1. / r ** 2, 1. / (r * ell) ** 2
    return np.array([[c * c * imaj + s * s * imin, s * c * (imaj - imin)],
                     [s * c * (imaj - imin), s * s * imaj + c * c * imin]])


def apply_lateral_qxy(ell, phi_deg, qxy):
    """Apply an off-axis lateral-quadrupole increment to the imposed ellipse
    anisotropy. The ellipse metric's traceless part is a 2x2 tensor
    T = [[t1,t2],[t2,-t1]]; a real Qxy adds to a FIXED (Qxx-Qyy) component:
    (t1,t2) -> (t1, t2+qxy). Unlike a pure phi rotation this couples axis
    rotation to anisotropy STRENGTHENING (|T| grows) — exactly what a
    physical Qxy does in the exact field (K* = -C.qhat, qhat12 = Qxy/2;
    DESIGN_tip_isosurface.md §3.2). qxy is in traceless-metric units of T;
    convert to an effective A^2 via Qxy_A2 = -2*t2*Abar'(s)/C(s) at a
    reference ring radius. Returns (ell', phi_deg')."""
    t = 0.5 * (1. - 1. / ell ** 2)
    t1 = t * np.cos(2. * np.deg2rad(phi_deg))
    t2 = t * np.sin(2. * np.deg2rad(phi_deg)) + qxy
    m = 0.5 * (1. + 1. / ell ** 2)                       # metric mean (r=1)
    amp = np.hypot(t1, t2)
    ev, U = np.linalg.eigh(np.array([[t1, t2], [t2, -t1]]))
    phi2 = np.degrees(np.arctan2(U[1, 0], U[0, 0]))      # smaller eigenvalue = major axis
    phi2 = (phi2 + 90.) % 180. - 90.
    return float(np.sqrt((m - amp) / (m + amp))), float(phi2)


def edge_resid(x_e, centre, M, dv):
    """Signed first-order residual (model_edge - measured) in px along the
    cut direction dv at measured point x_e [px]:
        -G/(grad G . dv),  G = (x-c)'M(x-c) - 1
    First-order exact at the ellipse boundary; finite also when the true
    chord does not intersect (a penalty pulling the surface open, NOT an
    edge position). Falls back to the normal distance -G/|grad G| when the
    line is near-tangent to the contour."""
    q = np.asarray(x_e, float) - np.asarray(centre, float)
    G = float(q @ M @ q - 1.)
    dG = 2. * (M @ q)
    ddv = float(dG @ dv)
    nrm = float(np.linalg.norm(dG))
    if abs(ddv) > 1e-9 * max(nrm, 1e-30):
        return -G / ddv
    return -G / nrm if nrm > 1e-12 else 0.


# -------------------- glyph <-> image overlap score --------------------
# Objective for automated fitting (FITTING_PROTOCOL.md §6): sample the
# cut band at the glyph branch points; a correct model sits on bright
# ridges. Band is z-scored per voltage row so normalisation differences
# between slices do not dominate.

def band_z(prof):
    """z-score each voltage row of a cut band (nv,ns) -> ridges ~ +2..4."""
    z = prof - prof.mean(1, keepdims=True)
    return z / (prof.std(1, keepdims=True) + 1e-12)


def cut_overlap(z, volts, spec, centers, d, iso, ppa, family, shifts, nbrs,
                ies=None, n_v=401, vwin=None, w_valid=2.0, branches=(-1, 1),
                w_cont=1.0):
    """Mean z of band intensity at glyph points (valid=w_valid, continuation=w_cont).
    z: z-scored cut band (nv,ns) from band_z(); vwin=(Vlo,Vhi) restricts the
    scored voltage window (e.g. only the low-energy region).
    branches: which chord arms to score — -1 = backward (-dir), +1 = forward.
    w_cont=0 scores ONLY the geometrically-valid segments — required when
    measuring env shifts, else a w≈0 copy degenerately re-scores base arcs."""
    v0, v1 = (volts[0], volts[-1]) if vwin is None else vwin
    vv = np.linspace(v0, v1, n_v)
    nx = z.shape[1]
    iV = np.clip(np.searchsorted(volts, vv) - 1, 0, len(volts) - 1)
    num = den = 0.
    for ie in (range(len(shifts)) if ies is None else ies):
        mid, half = chord(spec['dv'], spec['anchor'], vv, shifts[ie], centers,
                          d, iso, ppa, family)
        for sg in branches:
            s = mid + sg * half
            ok = np.isfinite(s) & (s >= 0) & (s <= nx - 1)
            if not ok.any():
                continue
            valid = env_valid(inside_cut(np.where(ok, s, np.nan), mid, half),
                              ie, nbrs) & ok
            for w, m in ((w_valid, valid), (w_cont, ~valid & ok)):
                if not m.any():
                    continue
                ii, jj = np.nonzero(m)
                ix = np.clip(np.round(s[m]).astype(int), 0, nx - 1)
                num += w * z[iV[jj], ix].sum()
                den += w * m.sum()
    return num / den if den else 0.


def xy_zimg(img, sig=6.):
    """2D hipass + global z-score of one xy map -> ridges ~ +2..4 (xy twin of band_z)."""
    from scipy.ndimage import gaussian_filter
    hp = img - gaussian_filter(img, sig)
    return (hp - hp.mean()) / (hp.std() + 1e-12)


def xy_overlap(zimgs, Vs, centers, d, iso, ppa, family, nbrs, env=0.,
               w_valid=2.0, w_cont=1.0, nth=97):
    """Mean z of xy maps sampled on the model ring outlines (base copy by
    default): valid outer-boundary arcs weight w_valid, continuations w_cont.
    zimgs: list of xy_zimg() maps, Vs: their biases [V]. Same surface as
    chord()/ring_xy() — constrains ell/phi that a single cut cannot see."""
    num = den = 0.
    for z, V in zip(zimgs, Vs):
        r = radius_px(np.array([V]), env, d, iso, ppa, family)[0]
        if not (np.isfinite(r) and r > 0):
            continue
        pts = ring_xy(V, env, centers, d, iso, ppa, family, nth)
        valid = env_valid(inside_xy(pts, V - d['V0'], r, centers, d), 0, nbrs)
        H, W = z.shape
        ok = (pts[..., 0] >= 0) & (pts[..., 0] <= W - 1) & (pts[..., 1] >= 0) & (pts[..., 1] <= H - 1)
        val = map_coordinates(z, [pts[..., 1][ok], pts[..., 0][ok]], order=1)
        wt = np.where(valid[ok], w_valid, w_cont)
        num += float((wt * val).sum()); den += float(wt.sum())
    return num / den if den else 0.


def fit_overlap(z, volts, spec, centers, d, iso, ppa, family, shifts, nbrs,
                keys, ies=None, vwin=None, n_v=401, branches=(-1, 1)):
    """Nelder-Mead maximize cut_overlap over the named entries of d.
    Returns (d_refined, score)."""
    from scipy.optimize import minimize
    x0 = np.array([d[k] for k in keys], float)

    def neg(x):
        dd = dict(d)
        dd.update(zip(keys, x))
        return -cut_overlap(z, volts, spec, centers, dd, iso, ppa, family,
                            shifts, nbrs, ies, n_v, vwin, branches=branches)

    sol = minimize(neg, x0, method='Nelder-Mead',
                   options=dict(maxfev=400, xatol=1e-3, fatol=1e-4))
    dd = dict(d)
    dd.update(zip(keys, sol.x))
    return dd, -sol.fun
