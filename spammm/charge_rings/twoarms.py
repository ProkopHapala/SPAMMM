"""Stage-2 two-arm joint fit (FITTING_PROTOCOL.md §7) — shared machinery.

The arm PAIRS are the whole point: the midpoint (e+ + e-)/2 = c+dx+s*u
pins tilt s and register dx; the halfwidth (e+ - e-)/2 = r(u) pins the
opening A, kc.  Fitting a single arm is structurally degenerate — s and
r(u) compensate along one edge (wrong-sign/runaway tilt).

Pipeline: cut band -> hipass -> oriented ridge filter per arm family
(|theta|>=45 deg, gap between families) -> skeleton arm tracks -> typed
observations -> robust joint least-squares over
[V0, A, kc, s, dx, ell] (x) / [V0, A, kc, sy, dy, ell] (y) -> fit JSON.

v2 (DESIGN_guide_fit_v2.md): the objective evaluates the SAME shared
surface the GUI/plotter draws — chord_ellipse() with real cut geometry,
ell, phi, both drift components and the seed's family ('parabola' or
'iso').  The previous specialized arm() model ignored phi, perpendicular
offset/drift, ell (in x) and the iso family.

Residual vector has FIXED size: every observation is pre-selected on data
criteria before optimization; an edge point the trial surface misses
contributes a finite first-order penalty (edge_resid), a missed diameter
contributes -measured_length (surface must reopen).

Observation types (see DESIGN §2):
  'edge'   - single branch position on the fit cut (arm pairs -> 2 obs)
  'diam_c' - diameter through the model centre along the PERPENDICULAR
             direction of the cut (drift-free observable; e.g. the y
             diameter in an xV fit -> 2*r*ell, this is what identifies ell)
  'diam_f' - chord length on a FIXED parallel line (e.g. col 52)

Edge file format (legacy loader, converted to obs):
  {"base_edges":    {"72": [[V, x_px], ...], ...},   # -axis edges vs V
   "diam_axis":     [[V, d_px], ...],                # perp diameter on-site
   "diam_offaxis":  [[V, d_px], ...],                # chord at chord_axis
   "chord_axis":    52, "site": 72}
"""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve
from scipy.optimize import least_squares

from .ridges import kernel
from .surface import (chord_ellipse, edge_resid,
                                          ellipse_M, radius_px)

PAR_NAMES = ['V0', 'A', 'kc', 's', 'dx', 'ell']


def extract_arms(hp, volts, arm_fn, sites, win=15, umin=.08, vmax=9., vmin=0.,
                 th_lo=45, th_hi=85, th_step=5, rel_thresh=.35):
    """Per site/V: argmax of each family's response within +-win of the
    seed-model arm position -> track rows (site, V, e_minus, e_plus).
    arm_fn(V, xi, sg) must return the seeded arm position [px] or NaN
    for u <= umin (no ring yet).  |theta| in [th_lo, th_hi] only —
    keep the ~90 deg gap between arm families.  vmin/vmax restrict the
    voltage window where this copy's boundary is visible."""
    fams = {sg: np.stack([np.clip(convolve(hp, kernel(t), mode='constant'), 0, None)
                          for t in np.arange(th_lo, th_hi + 1, th_step) * sg]).max(0)
            for sg in (-1, +1)}
    T = []
    for xi in sites:
        for i, V in enumerate(volts):
            if not np.isfinite(arm_fn(V, xi, 0)):   # u <= umin -> no ring yet
                continue
            if V > vmax or V < vmin:
                continue
            e = {}
            for sg in (-1, +1):
                m = arm_fn(V, xi, sg)
                if not np.isfinite(m) or m < 0 or m >= hp.shape[1]:   # arm off-band:
                    e[sg] = np.nan                                   # no wrap-around window
                    continue
                sl = slice(max(0, int(m) - win), min(hp.shape[1], int(m) + win + 1))
                w = fams[sg][i, sl]
                e[sg] = (sl.start + np.argmax(w)) if len(w) and w.max() > fams[sg][i].max() * rel_thresh else np.nan
            if np.isfinite(e[-1]) and np.isfinite(e[+1]) and 3 < e[+1] - e[-1] < 200:
                T.append((xi, V, e[-1], e[+1]))
    return np.array(T), fams


# ------------------------------------------------------- observations ---
def site2d(xi, axis, anchor):
    """2D nominal site position on the cut: xV -> (x, row); yV -> (col, y)."""
    return np.array([xi, anchor[1]]) if axis == 'x' else np.array([anchor[0], xi])


def build_obs(T, lo, axis, anchor, env):
    """Fixed observation list from arm-pair tracks + legacy edges dict +
    labelled-detector tracks (lo['tracks']). Selection is done HERE (data
    criteria only), never inside the residual.
    env = vertex shift [V] of the copy the arm tracks belong to.

    lo['tracks'] format (one cut's detections, e.g. from plot_arm_edges):
      {dv, anchor, nv, tilted, points:[{V,x,dir,env,site,w,z}, ...]}
    tilted=True -> the points were measured on a tilt-following band: the
    obs line carries nv so the residual projects out the normal drift and
    w = s_n*u is the band's normal offset at extraction (needed to place
    the measured point for the no-chord fallback)."""
    dv = np.array([1., 0.]) if axis == 'x' else np.array([0., 1.])
    n = dv[::-1]                                          # perpendicular dir
    obs = []
    tr = lo.get('tracks')
    if tr:
        tdv = np.asarray(tr.get('dv', dv), float)
        tan = np.asarray(tr.get('anchor', anchor), float)
        tnv = np.asarray(tr['nv'], float) if tr.get('tilted') else None
        tline = (tdv, tan, tnv) if tnv is not None else (tdv, tan)
        for t in tr['points']:
            if t.get('env', -1) < 0:
                continue                                 # unassigned peaks have no copy
            site = (np.asarray(t['site'], float) if np.ndim(t.get('site'))
                    else site2d(float(t['site']), axis, tan))
            obs.append(dict(kind='edge', site=site, V=float(t['V']),
                            dir=int(t['dir']), meas=float(t['x']),
                            env=float(t['env']), line=tline,
                            w=float(t.get('w', 0.))))
    for xi, V, em, ep in T:
        pos = site2d(xi, axis, anchor)
        obs += [dict(kind='edge', site=pos, V=V, dir=sg, meas=m, env=env,
                     line=(dv, anchor)) for sg, m in ((-1, em), (+1, ep))]
    for xi, tr in (lo.get('base_edges') or {}).items():
        for V, e in tr:
            obs.append(dict(kind='edge', site=site2d(float(xi), axis, anchor), V=V,
                            dir=-1, meas=e, env=0., line=(dv, anchor)))
    site_x = lo.get('site')
    if site_x is not None:
        pos = site2d(float(site_x), axis, anchor)
        for V, dd in lo.get('diam_axis', []):             # perp diameter through centre
            obs.append(dict(kind='diam_c', site=pos, V=V, meas=dd, env=0., line=(n, None)))
        xa = lo.get('chord_axis')
        if xa is not None:
            a2 = np.array([xa, 0.]) if axis == 'x' else np.array([0., xa])
            for V, dd in lo.get('diam_offaxis', []):      # FIXED parallel line chord
                obs.append(dict(kind='diam_f', site=pos, V=V, meas=dd, env=0., line=(n, a2)))
    return obs


# -------------------------------------------------- shared-surface fit ---
def chord_obs(d, iso, family, ppa, V, sites, dv, anchor, envs, nvec=None):
    """(mid, half) [px] for one observation per row on line anchor+t*dv —
    each site i's ellipse at its own V_i/env_i. Uses chord_ellipse with a
    per-row site list and takes the diagonal (site i at V_i).
    nvec: normal of a TILT-FOLLOWING band (points measured on the oblique
    line that tracks the centre drift): the equivalent fixed-line problem
    keeps only the along-cut drift component (see model_chord)."""
    V, envs = np.asarray(V, float), np.asarray(envs, float)
    uc = V - d['V0']                                      # env-free drift u
    r = np.empty(len(V))
    for e in np.unique(envs):
        m = envs == e
        r[m] = radius_px(V[m], e, d, iso, ppa, family)
    drift = np.array([d['s'], d['sy']])
    if nvec is not None:
        nvec = np.asarray(nvec, float)
        drift = drift - (drift @ nvec) * nvec
    mid, half = chord_ellipse(dv, anchor, uc, r, np.asarray(sites, float),
                              drift,
                              np.array([d['dx'], d['dy']]), d['ell'], d['phi'])
    i = np.arange(len(V))
    return mid[i, i], half[i, i]


def obs_resid(obs, d, iso, family, ppa):
    """(n,) residual vector = model - measured, ALWAYS finite/fixed size."""
    V = np.array([o['V'] for o in obs])
    out = np.empty(len(obs))
    by_line = {}                                         # obs of one kind may sit
    for i, o in enumerate(obs):                          # on different cut lines
        if o['kind'] in ('edge', 'diam_f'):
            key = (o['kind'],) + tuple(np.round(np.r_[tuple(map(np.asarray, o['line']))].ravel(), 6))
            by_line.setdefault(key, []).append(i)
    for (kind, *_), idx in by_line.items():
        ln = obs[idx[0]]['line']
        dv, anchor = ln[0], ln[1]
        nvec = ln[2] if len(ln) > 2 else None              # tilted-band obs
        mid, half = chord_obs(d, iso, family, ppa, V[idx],
                              [obs[i]['site'] for i in idx], dv, anchor,
                              [obs[i]['env'] for i in idx], nvec=nvec)
        meas = np.array([obs[i]['meas'] for i in idx])
        if kind == 'diam_f':
            pred = np.where(np.isfinite(half), 2. * half, 0.)   # no hit -> len 0
            out[idx] = pred - meas
            continue
        pred = mid + np.array([obs[i]['dir'] for i in idx]) * half
        for j, i in enumerate(idx):
            if np.isfinite(pred[j]):
                out[i] = pred[j] - meas[j]
                continue
            o = obs[i]                                           # G-based penalty
            uc = o['V'] - d['V0']
            re = radius_px(np.array([o['V']]), o['env'], d, iso, ppa, family)[0]
            M = ellipse_M(re if np.isfinite(re) and re > 1e-3 else 1e-3, d['ell'], d['phi'])
            c = o['site'] + np.array([d['dx'], d['dy']]) + uc * np.array([d['s'], d['sy']])
            p = anchor + o['meas'] * dv
            if nvec is not None:                               # point sits on the
                p = p + o.get('w', 0.) * nvec                  # oblique (tilted) band
            out[i] = edge_resid(p, c, M, dv)
    idx = [i for i, o in enumerate(obs) if o['kind'] == 'diam_c']
    if idx:
        n = obs[idx[0]]['line'][0]
        r = np.array([radius_px(np.array([o['V']]), o['env'], d, iso, ppa, family)[0]
                      for o in (obs[i] for i in idx)])
        ok = np.isfinite(r) & (r > 0)
        rdir = np.zeros(len(idx))
        for j in np.nonzero(ok)[0]:
            M = ellipse_M(r[j], d['ell'], d['phi'])
            rdir[j] = 1. / np.sqrt(n @ M @ n)
        out[idx] = 2. * rdir - np.array([obs[i]['meas'] for i in idx])
    idx = [i for i, o in enumerate(obs) if o['kind'] == 'xy']
    if idx:
        # Signed first-order spatial distance to the same ellipse as ring_xy.
        vv = V[idx]
        sites = np.asarray([obs[i]['site'] for i in idx])
        points = np.asarray([obs[i]['point'] for i in idx])
        centers = sites + [d['dx'], d['dy']] + (vv - d['V0'])[:, None] * [d['s'], d['sy']]
        phi = np.deg2rad(d['phi']); c, s = np.cos(phi), np.sin(phi)
        local = (points - centers) @ np.array([[c, -s], [s, c]])
        rho = np.sqrt(local[:, 0] ** 2 + (local[:, 1] / d['ell']) ** 2)
        grad = np.sqrt(local[:, 0] ** 2 + local[:, 1] ** 2 / d['ell'] ** 4) / np.maximum(rho, 1e-6)
        radii = np.array([radius_px(np.array([obs[i]['V']]), obs[i]['env'], d, iso, ppa, family)[0] for i in idx])
        radii = np.where(np.isfinite(radii), radii, 0.)
        out[idx] = (rho - radii) / np.maximum(grad, 1e-6)
    return out


def fit_all(T, lo, shift, d, iso, family, axis='x', free=None, ppa=None,
            anchor=None, bounds=None):
    """Robust joint LSQ over [V0,A,kc,s,dx,ell] (x) / [V0,A,kc,sy,dy,ell]
    (y) on the SHARED surface. d = full model dict (seed); free = names to
    vary, others pinned. bounds = (lo,hi) over the full 6-vector or None ->
    the default physical window. Returns (d_fitted, residuals, info) with
    diagnostics: status, cost, active bounds, Jacobian singular values,
    per-type RMS and observation counts."""
    skey, dkey = ('s', 'dx') if axis == 'x' else ('sy', 'dy')
    names = PAR_NAMES
    keys = ['V0', 'A', 'kc', skey, dkey, 'ell']
    free = names if free is None else free
    idx = [names.index(n) for n in free]
    x0 = np.array([d['V0'], d['A'], d['kc'], d[skey], d[dkey], d['ell']], float)
    obs = build_obs(T, lo or {}, axis, anchor, shift)

    def resid(q):
        dd = dict(d)
        for k, v in zip(np.array(keys)[idx], q):
            dd[k] = v
        return obs_resid(obs, dd, iso, family, ppa)

    lo_b, hi_b = (np.array([1.20, 20, 0, -80, -20, 0.6]),
                  np.array([1.80, 220, 160, 80, 20, 1.4]))
    if bounds is not None:
        lo_b, hi_b = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    sol = least_squares(resid, x0[idx], loss='soft_l1', f_scale=3,
                        bounds=(lo_b[idx], hi_b[idx]))
    dd = dict(d)
    for k, v in zip(np.array(keys)[idx], sol.x):
        dd[k] = v
    res = resid(sol.x)
    svd = np.linalg.svd(sol.jac, compute_uv=False) if sol.jac.size else np.array([])
    kinds = np.array([o['kind'] for o in obs])
    info = dict(status=int(sol.status), message=sol.message, cost=float(sol.cost),
                n_obs=len(obs), n_edge=int((kinds == 'edge').sum()),
                n_diam_c=int((kinds == 'diam_c').sum()), n_diam_f=int((kinds == 'diam_f').sum()),
                active_bounds=[free[i] for i in range(len(free))
                               if sol.x[i] <= lo_b[idx][i] * (1 + 1e-6) or sol.x[i] >= hi_b[idx][i] * (1 - 1e-6)],
                jac_svd=svd.tolist(), rms=float(np.sqrt(np.mean(res ** 2))),
                rms_edge=float(np.sqrt(np.mean(res[kinds == 'edge'] ** 2))) if (kinds == 'edge').any() else None,
                rms_diam=float(np.sqrt(np.mean(res[kinds != 'edge'] ** 2))) if (kinds != 'edge').any() else None)
    return dd, res, info


def save_fit(path, d, iso, family, env, source, derived, info):
    """Named-field save — the ONLY supported serialization (positional ui
    lists caused the sy/dV swap bug; PARAM_KEYS positional 'parameters' is
    kept for back-compat readers only)."""
    from .surface import PARAM_KEYS
    ui = {k: float(d[k]) for k in PARAM_KEYS}
    ui.update(model='parabola+cone' if family == 'parabola' else 'iso',
              wx=float(env['wx']), wy=float(env['wy']), wd=float(env['wd']))
    out = {'ui': ui,
           'parameters': [ui[k] for k in PARAM_KEYS],
           'param_names': PARAM_KEYS,
           'source': source,
           'iso_parameters': iso,
           'derived': derived,
           'fit': info}
    Path(path).write_text(json.dumps(out, indent=1))
    print('saved', path)


def touch_u(A, kc, r_touch):
    """u = V - V0 at which the base radius reaches r_touch (px) —
    e.g. half the lattice pitch along the cut direction."""
    return (-A * A + np.sqrt(A ** 4 + 4 * kc * kc * r_touch ** 2)) / (2 * kc * kc) \
        if kc > 1e-6 else r_touch ** 2 / A ** 2
