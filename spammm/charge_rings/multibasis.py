"""Multi-basis charge-ring fitting on the exact isosurface family — pure API.

Generalizes the single-family ridge-lock model to a lattice with several
basis sites per cell: one ring FAMILY per basis site (own vertex Vv_i),
each family split into environment copies conditioned on which
neighbouring basis types are discharged at the probed tip position.

Model semantics (units: caller's bias coordinate, e.g. tip-gate Vg):

    f(q)/f0 = Vv_i(e)/V,   Vv_i(e) = Vv_i + sum_{j in e} w_ij

with Vv_i the per-basis vertex (reference env = all neighbours CHARGED)
and w_ij = W_ij/f0 the conditional vertex shift (W>0 repulsive -> copy
RETARDED). Validity rule (tied-occupation PME semantics):
    copy (i,e) realised where  inside union of basis-j rings for j in e
                          AND  outside union of basis-k rings for k not in e
                          AND  outside all OTHER basis-i replicas' rings.
Region proxy = each basis's own e=empty reference contour.

FRAME CONVENTION: everything in image pixels, y-down, angles in the
IMAGE frame — consistent with surface.py/ell_pts. No physical-unit
conversions inside the fitting math; the only unit input is ppa
(pixels per angstrom) for converting the iso radius table. Geometry
helpers (nn_bonds, vector_contacts, bond_instance) work in physical
angstrom on the caller's registered geometry dict and convert to px
through phys_to_px (the screen transform).

NO SEEDS HERE: the caller must supply the initial model (vertices,
couplings, iso kernel) — e.g. from a cluster/PME fit of their own
system. Model dict layout:

    model = dict(Vv=[v0,v1,...],           # per-basis vertex [V]
                 w={'w01':..,'w02':..,..}, # pair coupling shifts [V]
                 iso=dict(h,qzz,R,zV0,zVd,mirror,plate),
                 s=.., sy=..,              # drift rate [px/V] image frame
                 dx=.., dy=..,             # static centre offset [px]
                 ell=.., phi=..,           # ellipse aspect/angle (image frame)
                 V0=..,                    # drift anchor voltage [V]
                 w_ties={explicit optional: 'w23':'w01', ...}; omitted means NO ties)

Canonical workflow:

    xv_cut_specs -> prepare_gauss(vsplit=<explicit bias>) -> fit_multibasis_through
    vector_contacts/contact_cut_data -> contact_ridge_targets
    -> fit_contact_couplings          (or fit_vector_contacts)

The first chain fits the shared tip field, per-basis vertices and pair-level
couplings. The second chain keeps that scalar model fixed and splits pair
couplings by lattice contact vector, with explicit inversion ties. See
TUTORIAL_VECTOR_FIT.md for input schemas and validation figures.

Pure API: no files, no experiment names, no fitted defaults.
"""
import numpy as np
from itertools import combinations
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from .surface import iso_geom, iso_table, xy_zimg, multipole_value_gradient
from .arcs import arc_ids, ellipse_normals, lock_ridge_targets_arc
from .ridges import (row_norm, matched_map, track_map, resolve_conflicts,
                     arm_theta_deg, fan_response)

# Convenience inversion-symmetry ties for a centrosymmetric 4-basis lattice.
# They are NEVER applied implicitly: pass w_ties=WSYM explicitly when the
# registered geometry really has that symmetry. Absent w_ties means independent.
WSYM = {'w23': 'w01', 'w13': 'w02', 'w12': 'w03'}

# Algorithmic box half-widths around the seed (not experiment values).
BND = dict(Vv=.10, w=.15, h=4., qzz=20., zVd=60., s=30., sy=30.,
           dx=4., dy=4., ell=.35, phi=45., V0=.10)


# ------------------------------------------------------------------ frame --
def phys_to_px(geo, xy):
    """Physical row-vector coords [A] -> image px via the registered
    geometry's screen transform (y-down handled by the transform)."""
    T = np.array(geo['screen_transform_xy_to_image'])
    return np.asarray(xy, float) @ T * geo['pixels_per_A'] + np.array(geo['origin_pixel'])


def f0_of(iso):
    return float(multipole_value_gradient(np.zeros(2), iso)[0])


# ------------------------------------------------------------------ model --
def pair_names(nb):
    return [f'w{i}{j}' for i, j in combinations(range(nb), 2)]


def all_params(nb):
    return ([f'Vv{i}' for i in range(nb)] + pair_names(nb) +
            ['h', 'qzz', 'zVd', 's', 'sy', 'dx', 'dy', 'ell', 'phi', 'V0'])


def param_vec(model, keys):
    out = []
    for k in keys:
        if k.startswith('Vv') and len(k) == 3:
            out.append(model['Vv'][int(k[2])])
        elif k in model['w']:
            out.append(model['w'][model.get('w_ties', {}).get(k, k)])
        elif k in ('h', 'qzz', 'zVd'):
            out.append(model['iso'][k])
        else:
            out.append(model[k])
    return np.array(out, float)


def vec_model(model, keys, x):
    m = dict(Vv=list(model['Vv']), w=dict(model['w']), iso=dict(model['iso']),
             **{k: model[k] for k in ('s', 'sy', 'dx', 'dy', 'ell', 'phi', 'V0')})
    if 'w_ties' in model:
        m['w_ties'] = dict(model['w_ties'])
    for k, v in zip(keys, x):
        if k.startswith('Vv') and len(k) == 3:
            m['Vv'][int(k[2])] = float(v)
        elif k in m['w']:
            m['w'][m.get('w_ties', WSYM).get(k, k)] = float(v)
            for tied, master in m.get('w_ties', WSYM).items():
                m['w'][tied] = m['w'][master]
        elif k in ('h', 'qzz', 'zVd'):
            m['iso'][k] = float(v)
        else:
            m[k] = float(v)
    return m


def iso_tab(iso):
    return iso_table(*iso_geom(iso))


def radius_A(V, Vv, tab):
    """Iso-family radius [A] of one copy at bias V, vertex Vv."""
    t, s = tab
    sV = np.interp(V / Vv, t, s, left=np.nan, right=np.nan)
    return np.sqrt(max(sV, 0.))


def w_eff(model, i, j):
    """Effective NN coupling with the model's symmetry ties applied."""
    k = f'w{min(i, j)}{max(i, j)}'
    return model['w'][model.get('w_ties', {}).get(k, k)]


def symmetrize_w(model):
    """Force tied couplings equal to their masters."""
    for tied, master in model.get('w_ties', {}).items():
        model['w'][tied] = model['w'][master]
    return model


def copy_shifts(model):
    """{(i,e): vertex [V]} for nb bases x 2^nb env subsets. e bit j ->
    basis j discharged. Copies conditioning on self are skipped."""
    nb = len(model['Vv'])
    out = {}
    for i in range(nb):
        for e in range(1 << nb):
            if e >> i & 1:
                continue
            out[(i, e)] = model['Vv'][i] + sum(
                w_eff(model, i, j) for j in range(nb) if e >> j & 1)
    return out


def default_copies(nb):
    """Base copy + single-neighbour copies per basis — the usual fit set."""
    copies = [(i, 0) for i in range(nb)]
    copies += [(i, 1 << j) for i in range(nb) for j in range(nb) if i != j]
    return copies


# ----------------------------------------------------------- ring geometry --
def ell_pts(cx, cy, r, ell, phi, nth):
    th = np.linspace(0, 2 * np.pi, nth)
    ex, ey = r * np.cos(th), r * ell * np.sin(th)
    c, s = np.cos(np.deg2rad(phi)), np.sin(np.deg2rad(phi))
    return np.stack([cx + ex * c - ey * s, cy + ex * s + ey * c], -1)


def drift_of(model, V):
    return np.array([model['s'], model['sy']]) * (V - model['V0']) \
        + np.array([model['dx'], model['dy']])


def rings_at(V, model, cen, tab, ppa, nth=97):
    """{(i,e): (nc_i,nth,2) px} — all copies' contours at bias V (NaN if unborn).
    cen: {basis: (nc,2) px} site centres."""
    out = {}
    drift = drift_of(model, V)
    for (i, e), vv in copy_shifts(model).items():
        r = radius_A(V, vv, tab) * ppa
        pts = np.full((len(cen[i]), nth, 2), np.nan)
        if np.isfinite(r) and r > 0:
            for si, c in enumerate(cen[i] + drift):
                pts[si] = ell_pts(c[0], c[1], r, model['ell'], model['phi'], nth)
        out[(i, e)] = pts
    return out


def inside_ellipses(pts, sites_c, r, model, drift):
    """(nc,nth) inside ANY listed site's ellipse (radius r px) -> region mask."""
    if not (np.isfinite(r) and r > 0) or not len(sites_c):
        return np.zeros(pts.shape[:2], bool)
    c, s = np.cos(np.deg2rad(model['phi'])), np.sin(np.deg2rad(model['phi']))
    out = np.zeros(pts.shape[:2], bool)
    for sc in np.asarray(sites_c).reshape(-1, 2) + drift:
        q = pts - sc
        qx, qy = q[..., 0] * c + q[..., 1] * s, -q[..., 0] * s + q[..., 1] * c
        out |= (qx / r) ** 2 + (qy / (r * model['ell'])) ** 2 < 1.
    return out


def copy_validity(V, model, cen, tab, ppa, rings):
    """{(i,e): (nc_i,nth) bool} — the discharge-region rule (module docstring)."""
    nb = len(model['Vv'])
    base_r = {i: radius_A(V, model['Vv'][i], tab) * ppa for i in range(nb)}
    drift = drift_of(model, V)

    def region_of(k, pts, skip_site=None):
        sites = [c for si, c in enumerate(cen[k]) if si != skip_site]
        return inside_ellipses(pts, np.asarray(sites).reshape(-1, 2), base_r[k],
                               model, drift)

    out = {}
    for (i, e), pts in rings.items():
        v = np.ones(pts.shape[:2], bool)
        for j in range(nb):
            if j == i:
                continue
            reg = region_of(j, pts)
            v &= reg if (e >> j & 1) else ~reg
        for si in range(len(cen[i])):
            v[si] &= ~region_of(i, pts[si:si + 1], skip_site=si)[0]
        out[(i, e)] = v
    return out


# -------------------------------------------------------------- ridge-lock --
COPY_COLS = {e: c for e, c in enumerate(
    ['red', 'cyan', 'orange', 'darkgreen', 'deepskyblue', 'magenta', 'olive',
     'violet', 'pink', 'teal', 'salmon', 'slateblue', 'lime', 'brown',
     'navy', 'gray'])}


def support(V, model, cen, tab, ppa, nth, frame_wh, xgap, copies, margin=5.):
    """Per-(i,e) exclusive-arc support: sample points, normals, arc ids."""
    rings = rings_at(V, model, cen, tab, ppa, nth)
    valid = copy_validity(V, model, cen, tab, ppa, rings)
    W, H = frame_wh
    valids = {}
    for k, pts in rings.items():
        v = valid[k]
        v &= (pts[..., 0] >= margin) & (pts[..., 0] <= W - margin - 1) \
            & (pts[..., 1] >= margin) & (pts[..., 1] <= H - margin - 1)
        v[:, -1] = False
        valids[k] = v
    trees = {k: cKDTree(np.nan_to_num(r[valids[k]], nan=1e9))
             for k, r in rings.items() if valids[k].any() and k in copies}
    out = {}
    for k in copies:
        if k not in rings:
            continue
        pts, v = rings[k], valids[k]
        excl = np.zeros_like(v)
        if xgap > 0:
            for k2, tr in trees.items():
                if k2 == k:
                    continue
                excl |= tr.query(np.nan_to_num(pts, nan=1e9)
                                 .reshape(-1, 2))[0].reshape(pts.shape[:2]) < xgap
        out[k] = (v, excl & v)
    drift = drift_of(model, V)
    P, N, E, S, K, A = [], [], [], [], [], []
    for k in copies:
        if k not in out:
            continue
        v, excl = out[k]
        ii, kk, aid = arc_ids(v & ~excl)
        if not len(ii):
            continue
        p = rings[k][ii, kk]
        cc = cen[k[0]][ii] + drift
        n = ellipse_normals(p, cc, model['ell'], model['phi'])
        P.append(p); N.append(n)
        E.append(np.full(len(p), k[0] * 100 + k[1], int))
        S.append(ii); K.append(kk)
        A.append(aid + (k[0] * 100 + k[1]) * 10000)
    if not P:
        return None
    return (np.concatenate(P), np.concatenate(N), np.concatenate(E),
            np.concatenate(S), np.concatenate(K), np.concatenate(A))


def residuals_factory(biases, zimg, cen, keys, copies, ppa, nth, frame_wh,
                      xgap, lock_half, model0, xv_specs=None, cut_weight=1.):
    """Returns (build(x), residuals(x, data)) for the ICP loop.
    zimg: {V: hipassed xy image}. xv_specs optional output of xv_lock-ready
    cut specs (re-locked per round inside build)."""
    W_ANG = 10
    dk = np.arange(-W_ANG, W_ANG + 1)
    nb = len(model0['Vv'])

    def build(x):
        m = vec_model(model0, keys, x)
        tab = iso_tab(m['iso'])
        out = {}
        for V in biases:
            sup = support(V, m, cen, tab, ppa, nth, frame_wh, xgap, copies)
            if sup is None:
                continue
            P, N, E, S, K, A = sup
            T, G, _ = lock_ridge_targets_arc(P, N, zimg[V], A, half=lock_half)
            out[V] = dict(P=P, N=N, E=E, S=S, K=K, T=T, G=G)
        if xv_specs:
            out['_xv'] = xv_lock(m, xv_specs, ppa)     # re-locks arms/round
        return out

    def residuals(x, data):
        m = vec_model(model0, keys, x)
        tab = iso_tab(m['iso'])
        r = []
        for V, D in data.items():
            if not isinstance(D, dict):
                continue
            P, N, E, S, K, T, G = D['P'], D['N'], D['E'], D['S'], D['K'], D['T'], D['G']
            rings = rings_at(V, m, cen, tab, ppa, nth)
            for k in copies:
                sel = np.nonzero((E == k[0] * 100 + k[1]) & G)[0]
                if not len(sel):
                    continue
                seg = rings[k][S[sel]]                          # (n,nth,2)
                idx = (K[sel][:, None] + dk) % seg.shape[1]
                seg = np.take_along_axis(np.nan_to_num(seg, nan=1e9),
                                         idx[:, :, None], axis=1)
                j = np.argmin(((seg - T[sel][:, None, :]) ** 2).sum(-1), 1)
                mp = seg[np.arange(len(sel)), j]
                r.append(((mp - T[sel]) * N[sel]).sum(1))
        for c in data.get('_xv') or []:
            rr = xv_resid(m, c, ppa, cut_weight)
            if len(rr):
                r.append(rr)
        return np.concatenate(r) if r else np.zeros(1)
    return build, residuals


def make_zimg(imgs, volts, biases, sign=+1.):
    """High-passed lock images per bias. sign=-1 for dark rings (z-score
    of -img); NaNs are mean-filled then floored at -5 after clipping."""
    zimg = {}
    for V in biases:
        im0 = imgs[int(np.argmin(abs(np.asarray(volts) - V)))]
        im0 = np.where(np.isfinite(im0), im0, np.nanmean(im0))
        z = gaussian_filter(np.clip(xy_zimg(sign * im0), -5., 5.), .8)
        zimg[float(V)] = np.where(np.isfinite(z), z, -5.)
    return zimg


def param_bounds(model, free, bounds=None, floors=None):
    """Seed vector and box bounds for the named multi-basis parameters."""
    bnd = dict(BND); bnd.update(bounds or {})
    seed_vec = param_vec(model, free)
    key_of = lambda k: 'Vv' if k.startswith('Vv') else 'w' if k.startswith('w') else k
    LO = seed_vec - np.array([bnd[key_of(k)] for k in free])
    HI = seed_vec + np.array([bnd[key_of(k)] for k in free])
    for i, k in enumerate(free):
        fl = (floors or {}).get(key_of(k))
        if fl is not None:
            LO[i] = max(LO[i], fl)
    return seed_vec, LO, HI


def fit_multibasis(model0, imgs, volts, cen, ppa, biases, free=None,
                   copies=None, zsign=+1., xv_specs=None, cut_weight=1.,
                   nth=64, xgap=2.5, lock_half=7., rounds=2, max_nfev=40,
                   priors=None, bounds=None, floors=None, verbose=True):
    """ICP ridge-lock fit of a multi-basis iso model. Pure API.

    model0   seed model dict (module docstring) — NO defaults exist, the
             caller must seed from their own physics
    imgs     (nV,H,W) xy bias stack; volts (nV,) ascending
    cen      {basis: (nc,2) px} site centres (e.g. sites_px per basis)
    ppa      pixels per angstrom
    biases   xy biases to fit (explicit)
    free     parameter keys (default: vertices + couplings + kernel +
             drift/ellipse)
    copies   (i,e) copies in the xy support (default: base + 1-neighbour)
    xv_specs optional xv_cut_specs output -> xV arm springs join the fit
    zsign    +1 bright rings / -1 dark rings

    Returns dict(model=<fitted>, free=free, history=..., report=...).
    """
    nb = len(model0['Vv'])
    free = list(free) if free else ([f'Vv{i}' for i in range(nb)] +
                                    [p for p in pair_names(nb) if p in model0['w']] +
                                    ['h', 'qzz', 'zVd', 's', 'sy', 'dx', 'dy', 'ell'])
    copies = copies or default_copies(nb)
    biases = sorted(float(v) for v in biases)
    seed_vec, LO, HI = param_bounds(model0, free, bounds, floors)
    if verbose:
        print('xy biases', np.round(biases, 3), flush=True)
    zimg = make_zimg(imgs, volts, biases, sign=zsign)
    frame_wh = (imgs.shape[2], imgs.shape[1])
    build, resid = residuals_factory(biases, zimg, cen, free, copies, ppa,
                                     nth, frame_wh, xgap, lock_half, model0,
                                     xv_specs=xv_specs, cut_weight=cut_weight)
    x = seed_vec.copy()
    history = []
    for rnd in range(rounds):
        data = build(x)
        nxy = sum(int(D['G'].sum()) for V, D in data.items() if isinstance(D, dict))
        if verbose:
            print(f'round {rnd}  xy locked {nxy}', flush=True)
        res = least_squares(lambda q: resid(q, data), x, bounds=(LO, HI),
                            method='trf', x_scale='jac', max_nfev=max_nfev,
                            loss='soft_l1', f_scale=2.0)
        x = res.x
        history.append({k: float(v) for k, v in zip(free, x)})
        if verbose:
            print(' ', {k: round(float(v), 4) for k, v in zip(free, x)},
                  ' cost', round(float(res.cost), 1), flush=True)
    model = vec_model(model0, free, x)
    f0 = f0_of(model['iso'])
    report = dict(family='iso', free=free, biases=biases, history=history,
                  nth=nth, xgap=xgap, lock_half=lock_half, f0=f0,
                  E_ref_eV=[-v * f0 for v in model['Vv']],
                  W_meV={p: model['w'][p] * f0 * 1000. for p in model['w']},
                  convention='copy (i,e) retarded by discharged-neighbour set e; '
                             'inside ring = discharged site; positions in image px')
    return dict(model=model, free=free, history=history, report=report)


def fit_multibasis_through(model0, specs, imgs, volts, cen, ppa, biases,
                           free=None, copies=None, zsign=-1., xv_weight=4.,
                           bounds=None, floors=None, nth=64, xgap=2.5,
                           lock_half=7., rounds=2, max_nfev_xv=60,
                           max_nfev_xy=40, verbose=True):
    """Gaussian-xV-prefit followed by joint xy+xV ridge locking. Pure API.

    specs must already be prepared by prepare_gauss(); the first solve passes
    iso curves through those model-free Gaussian centres, then the normal xy
    exclusive-arc locks are optimized jointly with the same xV residuals.
    This is the generalized form of the validated multi-basis workflow, with
    all data, seeds, biases and bounds supplied explicitly by the caller."""
    nb = len(model0['Vv'])
    free = list(free) if free else ([f'Vv{i}' for i in range(nb)] +
                                    [p for p in pair_names(nb) if p in model0['w']] +
                                    ['h', 'qzz', 'zVd', 's', 'sy', 'dx', 'dy', 'ell'])
    copies = copies or default_copies(nb)
    biases = sorted(float(v) for v in biases)
    ngauss = sum(len(L['rows']) for c in specs for L in c.get('gauss', ()))
    if not ngauss:
        raise ValueError('fit_multibasis_through requires specs prepared by prepare_gauss()')
    seed_vec, LO, HI = param_bounds(model0, free, bounds, floors)
    zimg = make_zimg(imgs, volts, biases, sign=zsign)
    frame_wh = (imgs.shape[2], imgs.shape[1])
    build, xy_resid = residuals_factory(biases, zimg, cen, free, copies, ppa,
                                        nth, frame_wh, xgap, lock_half, model0)

    def xv_resid1(m, weight=1.):
        return xv_point_resid(m, specs, ppa, weight)

    def xv_only(q):
        return xv_resid1(vec_model(model0, free, q))

    def xv_rms(m):
        r = xv_resid1(m)
        return float(np.sqrt(np.mean(r * r))) if len(r) else np.nan

    x = seed_vec.copy(); history = []
    if verbose:
        r0 = xv_resid1(model0)
        print(f'xV before: {len(r0)} pts, rms {np.sqrt(np.mean(r0 * r0)):.2f} px', flush=True)
        print('xV-only solve (curves through the Gaussian dots)', flush=True)
    res = least_squares(xv_only, x, bounds=(LO, HI), method='trf',
                        x_scale='jac', max_nfev=max_nfev_xv,
                        loss='soft_l1', f_scale=1.5)
    x = res.x
    history.append(dict(stage='xV_only', **{k: float(v) for k, v in zip(free, x)}))
    if verbose:
        print(' ', {k: round(float(v), 4) for k, v in zip(free, x)}, flush=True)
        print(f'xV-only rms {xv_rms(vec_model(model0, free, x)):.2f} px', flush=True)

    def full(q, data):
        m = vec_model(model0, free, q)
        return np.concatenate([xy_resid(q, data), xv_resid1(m, xv_weight)])

    for rnd in range(rounds):
        data = build(x)
        nxy = sum(int(D['G'].sum()) for V, D in data.items() if isinstance(D, dict))
        if verbose:
            print(f'round {rnd}  xy locked {nxy}', flush=True)
        res = least_squares(lambda q: full(q, data), x, bounds=(LO, HI),
                            method='trf', x_scale='jac', max_nfev=max_nfev_xy,
                            loss='soft_l1', f_scale=2.0)
        x = res.x
        history.append(dict(stage=f'joint_{rnd}', **{k: float(v) for k, v in zip(free, x)}))
        if verbose:
            print(' ', {k: round(float(v), 4) for k, v in zip(free, x)},
                  ' cost', round(float(res.cost), 1), flush=True)
    model = vec_model(model0, free, x)
    f0 = f0_of(model['iso'])
    report = dict(family='iso', free=free, biases=biases, history=history,
                  xV_rms_px=xv_rms(model), xv_weight=xv_weight,
                  nth=nth, xgap=xgap, lock_half=lock_half, f0=f0,
                  E_ref_eV=[-v * f0 for v in model['Vv']],
                  W_meV={p: model['w'][p] * f0 * 1000. for p in model['w']},
                  convention='Gaussian xV prefit + joint xy/xV lock; positions in image px')
    return dict(model=model, free=free, history=history, report=report)


# ---------------------------------------------------------------- xV geometry --
def nn_bonds(geo):
    """Nearest cross-basis bonds: [(i,j,(k1,k2),d_A,|d|)] with replica shift,
    in physical angstrom on the registered geometry."""
    basis = np.array(geo['basis_A']); cell = np.array(geo['cell_A'])
    nb = len(basis)
    out = []
    for i in range(nb):
        for j in range(i + 1, nb):
            best = None
            for k1 in range(-1, 2):
                for k2 in range(-1, 2):
                    d = basis[j] + k1 * cell[0] + k2 * cell[1] - basis[i]
                    L = np.linalg.norm(d)
                    if best is None or L < best[0]:
                        best = (L, (k1, k2), d)
            out.append((i, j, best[1], best[2], best[0]))
    return out


def vector_contacts(geo, inversion_ties=None, dmax=14.8):
    """Spatial contacts per basis pair with explicit cell shifts, physical units.

    inversion_ties: optional {(i,j): 'masterpair'} mapping, e.g. {(2,3):'01',
    (1,3):'02'} for a centrosymmetric 4-basis lattice. Default None = every
    pair independent. Each pair yields two contacts ('s' short, 'l' long);
    raises if a pair does not have exactly two within dmax [A]."""
    basis = np.asarray(geo['basis_A']); cell = np.asarray(geo['cell_A'])
    nb = len(basis); out = []
    for i in range(nb):
        for j in range(i + 1, nb):
            candidates = []
            for a in range(-2, 3):
                for b in range(-2, 3):
                    d = basis[j] + np.array([a, b]) @ cell - basis[i]
                    if np.linalg.norm(d) < dmax:
                        candidates.append((np.linalg.norm(d), a, b, d))
            candidates.sort(key=lambda x: x[0])
            if len(candidates) != 2:
                raise ValueError(f'Expected two contacts for {i}{j}, got {len(candidates)}')
            pair = f'{i}{j}'
            if inversion_ties:
                pair = inversion_ties.get((i, j), inversion_ties.get((j, i), pair))
            for rank, (length, a, b, d) in enumerate(candidates):
                suffix = 's' if rank == 0 else 'l'
                out.append(dict(id=f'{i}{j}{suffix}', i=i, j=j, shift=[a, b],
                                vector_A=d.tolist(), length_A=float(length),
                                coupling=f'w{pair}{suffix}'))
    return out


def seed_contact_couplings(contacts, pair_w):
    """Distance-scaled short/long contact seeds from pair couplings.

    pair_w maps the pair key without the s/l suffix (w01, w02, ...) to a
    vertex shift in the caller's bias units. The short contact starts at that
    value; the long contact is scaled by (L_short/L_long)^3, the usual local
    contact-potential seed. Final fitting must use measured ridge targets —
    these are initial values only, not constraints."""
    out = {}
    by_pair = {}
    for c in contacts:
        by_pair.setdefault(c['coupling'][:-1], []).append(c)
    for pair, cs in by_pair.items():
        if pair not in pair_w:
            raise KeyError(f'missing pair coupling seed {pair} for contacts in class {pair}')
        for suffix in ('s', 'l'):
            key = pair + suffix
            group = [c for c in cs if c['coupling'] == key]
            if not group:
                continue
            w = float(pair_w[pair])
            if suffix == 'l':
                ratios = []
                for ij in sorted({(c['i'], c['j']) for c in group}):
                    same = [c for c in cs if (c['i'], c['j']) == ij]
                    short = [c for c in same if c['coupling'] == pair + 's']
                    long = [c for c in same if c['coupling'] == key]
                    if len(short) == 1 and len(long) == 1:
                        ratios.append((short[0]['length_A'] / long[0]['length_A']) ** 3)
                if not ratios:
                    raise ValueError(f'no short/long contact pair found for {key}')
                w *= float(np.median(ratios))     # inversion-tied replicas may differ by registration roundoff
            out[key] = w
    return out


def bond_instance(geo, i, j, shift, shape, margin=20):
    """Bond instance whose midpoint is nearest the map centre.
    Returns (pi, pj) in PHYSICAL angstrom; convert with phys_to_px."""
    basis = np.array(geo['basis_A']); cell = np.array(geo['cell_A'])
    best = None
    for n1 in range(-3, 4):
        for n2 in range(-3, 4):
            pi = basis[i] + n1 * cell[0] + n2 * cell[1]
            pj = pi + basis[j] + shift[0] * cell[0] + shift[1] * cell[1] - basis[i]
            mid = phys_to_px(geo, (pi + pj) / 2)
            if not (margin < mid[0] < shape[1] - margin
                    and margin < mid[1] < shape[0] - margin):
                continue
            dd = np.linalg.norm(mid - np.array(shape[::-1]) / 2)
            if best is None or dd < best[0]:
                best = (dd, pi, pj)
    if best is None:
        raise ValueError(f'no in-frame instance of bond {i}-{j} shift {shift}')
    return best[1], best[2]


def cut_stack(imgs, pi_px, pj_px, pad=6., nS=None):
    """(nV,nS) bilinear samples along bond pi->pj in PX, padded by `pad` px.
    Returns (band, t_px, D_px) with t the along-line coordinate in px."""
    d = pj_px - pi_px; D = float(np.linalg.norm(d)); dirv = d / D
    nS = nS or int((D + 2 * pad) * 1.5)
    t = np.linspace(-pad, D + pad, nS)
    u = pi_px[None] + t[:, None] * dirv[None]
    out = np.stack([map_coordinates(np.where(np.isfinite(im), im, np.nanmean(im)),
                                    [u[:, 1], u[:, 0]], order=1, mode='nearest')
                    for im in imgs])
    return out, t, D


def line_roots(model, tab, u0_px, c0_px, dirv_px, Vg, vv, ppa):
    """Exact drifted-ellipse/line intersections in PX (the physical radius
    table is in angstrom). This is the standard entry point."""
    ell = model['ell']
    ph = np.deg2rad(model['phi'])
    c, s = np.cos(ph), np.sin(ph)
    Vg = np.atleast_1d(np.asarray(Vg, float))

    def rot(v):
        return np.array([v[0] * c + v[1] * s, -v[0] * s + v[1] * c])

    d1, d2 = rot(np.asarray(dirv_px, float))
    r1, r2 = rot(np.asarray(u0_px, float))
    lo_t = np.full(len(Vg), np.nan); hi_t = np.full(len(Vg), np.nan)
    for k, V in enumerate(Vg):
        r = radius_A(V, vv, tab) * ppa
        if not (np.isfinite(r) and r > 0):
            continue
        q0 = np.asarray(c0_px, float) + drift_of(model, V)
        q1, q2 = rot(q0)
        rel1, rel2 = r1 - q1, r2 - q2
        a = d1 ** 2 / r ** 2 + d2 ** 2 / (r * ell) ** 2
        b = 2 * (rel1 * d1 / r ** 2 + rel2 * d2 / (r * ell) ** 2)
        cc = rel1 ** 2 / r ** 2 + rel2 ** 2 / (r * ell) ** 2 - 1.
        disc = b * b - 4 * a * cc
        if disc <= 0 or a <= 0:
            continue
        sq = np.sqrt(disc)
        lo_t[k], hi_t[k] = (-b - sq) / (2 * a), (-b + sq) / (2 * a)
    return lo_t, hi_t


# ---------------------------------------------------------------- xV lock --
def xv_cut_specs(imgs, volts, geo, shape, cen, ppa, vup=3, pad_A=3., reach_A=0.,
                 zsign=-1.):
    """Per NN bond (direct i->j): dense-bias band + ridge-lock descriptor.

    Dark rings -> zsign=-1 (zband = row_norm(-band) positive ridges);
    bright rings -> zsign=+1. 'sites': the two end sites in PX (envs
    {0, partner}). pad_A/reach_A are physical lengths converted to px here;
    internally curve positions, dirv and t remain in image-pixel coordinates."""
    Vd = np.linspace(volts[0], volts[-1], len(volts) * vup)
    pad = pad_A * ppa; reach = reach_A * ppa
    out = []
    for i, j, shift, d, D in nn_bonds(geo):
        pi_A, pj_A = bond_instance(geo, i, j, shift, shape)
        pi, pj = phys_to_px(geo, pi_A), phys_to_px(geo, pj_A)
        dirv = (pj - pi) / np.linalg.norm(pj - pi)
        cut, t, Dpx = cut_stack(imgs, pi, pj, pad=pad)
        band = np.stack([np.interp(Vd, volts, cut[:, k])
                         for k in range(len(t))], 1)          # (nVd, nS)
        zband = row_norm(zsign * band)
        nv = np.array([-dirv[1], dirv[0]])
        sites = [(i, (0, 1 << j), pi),                     # left end
                 (j, (0, 1 << i), pj)]                     # right end
        if reach > 0.:
            for bi, ss in cen.items():
                if bi in (i, j):
                    continue
                for sp in ss:
                    rel = sp - pi
                    tproj, dperp = rel @ dirv, rel @ nv
                    if 1. * ppa < abs(dperp) < reach and \
                            t[0] - 2 * ppa < tproj < t[-1] + 2 * ppa:
                        envs = (0, 1 << i, 1 << j, (1 << i) | (1 << j))
                        sites.append((bi, envs, sp))
        out.append(dict(i=i, j=j, pi=pi, pj=pj, dirv=dirv, D=Dpx, t=t, Vd=Vd,
                        band=band, zband=zband, u0=pi, sites=sites))
    return out


def xv_arms(model, tab, sites, u0_px, dirv, Vd, dt_col, t0, ppa):
    """Predicted arm curves per copy of every site reaching the cut line ->
    [dict(bi,e,sg,c0_px,x,th)] with x in band column index."""
    arms = []
    dVds = Vd[1] - Vd[0]
    nb = len(model['Vv'])
    for bi, envs, c0_px in sites:
        for e in envs:
            vv = model['Vv'][bi] + sum(
                w_eff(model, bi, j) for j in range(nb) if e >> j & 1)
            lo, hi = line_roots(model, tab, u0_px, c0_px, dirv, Vd, vv, ppa)
            for sg, tt in ((0, lo), (1, hi)):
                x = (tt - t0) / dt_col
                arms.append(dict(bi=bi, e=e, sg=sg, c0_px=c0_px, x=x,
                                 th=arm_theta_deg(np.gradient(x, dVds), dVds)))
    return arms


def xv_lock(model, specs, ppa):
    """Per cut: steer ridge response by predicted arm tangents (matched_map),
    lock every arm to its ridge (track_map), resolve conflicts. Filtered
    band = DoG(s1-s3 along x) + row_norm: needed for thick ridges and
    low-contrast ones; raw zband kept for display."""
    tab = iso_tab(model['iso'])
    for c in specs:
        arms = xv_arms(model, tab, c['sites'], c['u0'], c['dirv'], c['Vd'],
                       c['t'][1] - c['t'][0], c['t'][0], ppa)
        zf = row_norm(gaussian_filter1d(c['zband'], 1., axis=1)
                      - gaussian_filter1d(c['zband'], 3., axis=1))
        for sg in (0, 1):
            fam = [a for a in arms if a['sg'] == sg]
            resp, ang, noise = matched_map(
                zf, np.array([a['x'] for a in fam]),
                np.array([a['th'] for a in fam]), s_w=2., win=22.)
            tr = [track_map(resp, noise, a['x'], corr=9., snr=2.2, search=30,
                            min_run=3) for a in fam]
            for a, o in zip(fam, resolve_conflicts(tr, tol=2.)):
                a['obs'] = o
        c['arms'] = arms
    return specs


def xv_resid(model, spec, ppa, weight):
    """Residual vector for ONE cut under candidate model: pred-obs per
    locked row (x in column index ~ px)."""
    tab = iso_tab(model['iso'])
    nb = len(model['Vv'])
    r = []
    for a in spec.get('arms', ()):
        o = a.get('obs')
        if o is None or not len(o['rows']):
            continue
        vv = model['Vv'][a['bi']] + sum(
            w_eff(model, a['bi'], j) for j in range(nb) if a['e'] >> j & 1)
        lo, hi = line_roots(model, tab, spec['u0'], a['c0_px'], spec['dirv'],
                               spec['Vd'], vv, ppa)
        tt = lo if a['sg'] == 0 else hi
        xp = (tt[o['rows']] - spec['t'][0]) / (spec['t'][1] - spec['t'][0])
        ok = np.isfinite(xp)
        r.append((xp[ok] - o['xs'][ok]) * weight)
    return np.concatenate(r) if r else np.zeros(0)


# ------------------------------------------- model-free gaussian ridge pts --
def xv_fan_ridges(z, s_w=4.5, s_u=6.0, th_lo=15., th_hi=75., th_step=5.,
                  nms=4, frac=0.25, floor=2.0, zmin=0.35, jump=4.0,
                  margin=8, min_len=5, min_span=3.0):
    """Bright-ridge polylines on one xV band, model-free.

    One oriented fan per leg direction. A peak is kept only where the
    row-normalized band itself is bright (zmin), which cuts the dark gap
    between the lower inverted-V and the upper V. Peaks are linked by row
    continuity; the resulting leg slope must agree with the fan sign.
    xs are column indices."""
    nv, nx = z.shape
    out = []
    for sg in (+1, -1):
        resp = fan_response(z, sg=sg, th_lo=th_lo, th_hi=th_hi, th_step=th_step,
                            s_w=s_w, s_u=s_u)
        med = np.median(resp)
        noise = 1.4826 * np.median(np.abs(resp - med)) + 1e-9
        xs, rows = [], []
        for i in range(nv):
            w = resp[i]
            thr = max(floor * noise, frac * np.percentile(w, 98))
            for j in range(max(nms, margin), nx - max(nms, margin)):
                if w[j] < thr or z[i, j] < zmin:
                    continue
                if w[j] >= w[j - nms:j].max() and w[j] >= w[j + 1:j + nms + 1].max():
                    y0, y1, y2 = w[j - 1], w[j], w[j + 1]
                    den = y0 - 2 * y1 + y2
                    dx = 0.5 * (y0 - y2) / den if den < 0 else 0.
                    xs.append(j + dx); rows.append(i)
        if not xs:
            continue
        order = np.argsort(rows, kind='mergesort')
        xs = np.asarray(xs, float)[order]
        rows = np.asarray(rows, int)[order]
        tracks = []
        for x, r in zip(xs, rows):
            best, bd = None, jump
            for t in tracks:
                if 0 < r - t['lr'] <= 1 and abs(x - t['lx']) < bd:
                    best, bd = t, abs(x - t['lx'])
            if best is None:
                tracks.append(dict(lx=float(x), lr=int(r), xs=[float(x)], rows=[int(r)]))
            else:
                best['lx'], best['lr'] = float(x), int(r)
                best['xs'].append(float(x)); best['rows'].append(int(r))
        for t in tracks:
            tx = np.asarray(t['xs']); tr = np.asarray(t['rows'], int)
            if len(tx) < min_len or tx.max() - tx.min() < min_span:
                continue
            step = np.diff(tx)
            big = np.abs(step) > 0.4
            if not big.any() or np.median(np.sign(step[big])) * sg <= 0:
                continue
            out.append(dict(sg=sg, xs=tx, rows=tr))
    return out


def _one_gauss(y, mu, sigs, reach):
    """Center of one Gaussian + flat background, searched within `reach`
    columns of the seed. The other leg is outside this window."""
    lo = int(np.clip(np.floor(mu - reach - 6), 0, len(y) - 6))
    hi = int(np.clip(np.ceil(mu + reach + 6), lo + 6, len(y)))
    x = np.arange(lo, hi, dtype=float)
    yy = y[lo:hi]
    best = None
    for sg in sigs:
        for d in np.linspace(-reach, reach, 7):
            c = mu + d
            if not (lo + 1 < c < hi - 1):
                continue
            G = np.exp(-0.5 * ((x - c) / sg) ** 2)
            A = np.column_stack([np.ones_like(x), G])
            coef, _, _, _ = np.linalg.lstsq(A, yy, rcond=None)
            if coef[1] < 0.4:
                continue
            w = G > 0.3
            sc = np.mean((yy - A @ coef)[w] ** 2)
            if best is None or sc < best[0]:
                best = (sc, float(c))
    return None if best is None else best[1]


def _wedge_of(tracks, Vd, vsplit):
    """Split fan tracks into the lower wedge (base) and the upper wedge (+W)
    by the maximum voltage each track reaches. vsplit is an explicit voltage
    in the caller's bias coordinate, not an experiment-specific default."""
    groups = {'base': {+1: [], -1: []}, 'plus': {+1: [], -1: []}}
    for t in tracks:
        kind = 'base' if Vd[t['rows']].max() < float(vsplit) else 'plus'
        groups[kind][t['sg']].append(t)
    legs = []
    for kind, by in groups.items():
        for sg, ts in by.items():
            if not ts:
                continue
            rows = np.concatenate([t['rows'] for t in ts])
            xs = np.concatenate([t['xs'] for t in ts])
            order = np.argsort(rows, kind='mergesort')
            rows, xs = rows[order], xs[order]
            _, uniq = np.unique(rows, return_index=True)
            rows, xs = rows[uniq], xs[uniq]
            legs.append(dict(kind=kind, sg=sg, rows=rows, xs=xs))
    return legs


def gauss_ridge_points(z, tracks, Vd, vsplit):
    """Recenter each fan leg on a Gaussian along x. Two peaks per voltage,
    fit separately in a window around each fan seed; slope sign of the
    seed is kept so the two legs cannot swap. Returns
    [dict(kind, sg, rows, xs)]; kind 'base' = lower wedge, 'plus' = upper V."""
    out = []
    nx = z.shape[1]
    for L in _wedge_of(tracks, Vd, vsplit=vsplit):
        wide = L['kind'] == 'base'
        sigs = (6., 11., 16.) if wide else (2.5, 4.5, 7.)
        reach = 8. if wide else 3.
        rows_s, xs_s = L['rows'], L['xs']
        if len(rows_s) < 2:
            continue
        slope = float(np.polyfit(rows_s.astype(float), xs_s, 1)[0])
        if slope * L['sg'] <= 0:
            slope = L['sg'] * max(abs(slope), 0.8)
        got_r, got_x, prev, miss = [], [], None, 0
        for r in range(int(rows_s[0]), int(rows_s[-1]) + 1):
            mu = float(np.interp(r, rows_s, xs_s))
            c = _one_gauss(z[r], mu, sigs, reach)
            bright = (c is not None
                      and z[r, int(np.clip(round(c), 0, nx - 1))] >= 0.25
                      and (prev is None or (c - prev) * L['sg'] >= -2.0))
            if bright:
                got_r.append(r); got_x.append(c); prev = c
            else:
                # gaussian missed: keep the fan point, do not drop the leg
                got_r.append(r); got_x.append(mu); prev = mu
        if len(got_r) >= 4:
            out.append(dict(kind=L['kind'], sg=L['sg'],
                            rows=np.asarray(got_r, int), xs=np.asarray(got_x)))
    return out


def prepare_gauss(specs, vsplit):
    """Model-free gaussian ridge points on every spec's zband.

    vsplit is the explicit bias separating lower/base-wedge tracks from
    upper/+W tracks. Choose it from the measured xV range and the seed
    physics; no hidden experiment-specific default exists."""
    for c in specs:
        tracks = xv_fan_ridges(c['zband'])
        c['gauss'] = gauss_ridge_points(c['zband'], tracks, c['Vd'], vsplit=vsplit)
    return specs


def _branch_t(model, tab, spec, kind, sg, Vg, ppa):
    """Iso-curve position [px along line] of one inner leg. sg=+1 is the
    left site's right-going leg, sg=-1 the right site's left-going leg.
    kind 'base' / 'plus' (plus = partner charged, +W)."""
    i, j = spec['i'], spec['j']
    if sg > 0:
        bi, partner, which = i, j, 1
        c0 = spec['sites'][0][2]
    else:
        bi, partner, which = j, i, 0
        c0 = spec['sites'][1][2]
    vv = model['Vv'][bi] + (w_eff(model, bi, partner) if kind == 'plus' else 0.)
    lo, hi = line_roots(model, tab, spec['u0'], c0, spec['dirv'],
                           np.atleast_1d(Vg), vv, ppa)
    tt = hi if which else lo
    return tt, vv


def xv_point_resid(model, specs, ppa, weight_px):
    """x of the iso leg minus the Gaussian ridge center, in px."""
    tab = iso_tab(model['iso'])
    r = []
    for c in specs:
        dt = c['t'][1] - c['t'][0]
        for leg in c.get('gauss', ()):
            obs = c['t'][0] + leg['xs'] * dt
            pred, vv = _branch_t(model, tab, c, leg['kind'], leg['sg'],
                                 c['Vd'][leg['rows']], ppa)
            for p, o, V in zip(pred, obs, c['Vd'][leg['rows']]):
                if np.isfinite(p):
                    r.append((p - o) * weight_px)
                else:
                    # curve not open yet: pull the vertex down to this voltage
                    r.append((vv - V) * 40. * weight_px)
    return np.asarray(r, float) if r else np.zeros(0)


# ------------------------------------------------------- contact couplings --
def fit_vector_contacts(imgs, volts, geo, model, ppa, pair_w=None, seed=None,
                        inversion_ties=None, pad_A=3., nS=192, zsign=-1.):
    """Extract measured contact rows and fit one scalar coupling per contact class.

    This is the complete pure-API vector-contact stage. The shared field,
    base vertices, geometry, drift and ellipse stay frozen; only the explicit
    spatial-contact couplings are optimized. seed may be supplied directly as
    {contact_class: shift in bias units}; otherwise it is derived from pair_w
    (default model['w']) by the short/long distance scaling."""
    contacts = vector_contacts(geo, inversion_ties=inversion_ties)
    specs = contact_cut_data(imgs, volts, geo, zsign=zsign, pad=pad_A * ppa,
                             nS=nS, inversion_ties=inversion_ties)
    if seed is None:
        seed = seed_contact_couplings(contacts, model['w'] if pair_w is None else pair_w)
    couplings, reports = fit_contact_couplings(specs, model, seed, ppa)
    return dict(contacts=contacts, specs=specs, seed=dict(seed),
                couplings=couplings, reports=reports, model=model,
                inversion_ties=inversion_ties, pad_A=pad_A, nS=nS)


def contact_cut_data(imgs, volts, geo, zsign=-1., pad=6., nS=192,
                     inversion_ties=None):
    """Measured rows on all contact vectors; no synthetic ridge points.
    Positions converted to px internally. pad is in px. inversion_ties has
    the same meaning as in vector_contacts()."""
    out = []
    for contact in vector_contacts(geo, inversion_ties=inversion_ties):
        c = dict(contact)
        pi_A, pj_A = bond_instance(geo, c['i'], c['j'], c['shift'], imgs.shape[1:])
        pi, pj = phys_to_px(geo, pi_A), phys_to_px(geo, pj_A)
        raw, t, D = cut_stack(imgs, pi, pj, pad=pad, nS=nS)
        c.update(pi=pi, pj=pj, dirv=(pj - pi) / D, t=t, D=D, raw=raw,
                 zband=row_norm(zsign * raw), Vd=np.array(volts))
        c['u0'] = pi
        c['sites'] = [(c['i'], None, pi), (c['j'], None, pj)]
        out.append(c)
    return out


def contact_ridge_targets(spec, model, w, ppa):
    """Lock the two outgoing upper-wedge arms on measured rows, with no
    absolute voltage split and no prediction inserted when a ridge is
    absent. The partner-conditioned copy must be past its crossing.
    Returns fixed experimental targets for the subsequent scalar fit."""
    tab = iso_tab(model['iso']); dt = spec['t'][1] - spec['t'][0]; points = []
    # Historical locking tolerances are physical lengths along the cut.
    # This module stores positions in px, so convert them once here.
    pad_lock, mid_margin = 2.7 * ppa, .3 * ppa
    lock_tol, cross_margin, accept_tol = 1.8 * ppa, .45 * ppa, 1.9 * ppa
    peak_distance = max(2, int(.3 * ppa / max(dt, 1e-9)))
    for bi, _, c0 in spec['sites']:
        left = bi == spec['i']
        lo, hi = line_roots(model, tab, spec['u0'], c0, spec['dirv'],
                               spec['Vd'], model['Vv'][bi] + w, ppa)
        pred = hi if left else lo
        for row, (v, p) in enumerate(zip(spec['Vd'], pred)):
            if not np.isfinite(p) or not (-pad_lock < p < spec['D'] + pad_lock):
                continue
            if (left and p < spec['D'] / 2 - mid_margin) or (not left and p > spec['D'] / 2 + mid_margin):
                continue
            y = gaussian_filter1d(spec['zband'][row], 1.)
            peaks, prop = find_peaks(y, prominence=.25, distance=peak_distance)
            candidates = [k for k, x in enumerate(peaks)
                          if abs(spec['t'][x] - p) < lock_tol
                          and y[x] > .35
                          and ((spec['t'][x] > spec['D'] / 2 - cross_margin) if left
                               else (spec['t'][x] < spec['D'] / 2 + cross_margin))]
            if not candidates:
                continue
            k = min(candidates, key=lambda k: abs(spec['t'][peaks[k]] - p)
                    / max(float(prop['prominences'][k]), .4) ** .35)
            ix = int(peaks[k])
            mu = _one_gauss(spec['zband'][row], ix, (2., 3.5, 5.), 2.)
            if mu is None:
                continue
            t = float(spec['t'][0] + mu * dt)
            if abs(t - p) > accept_tol:
                continue
            points.append(dict(Vg=float(v), t=t, site=int(bi), left=left,
                               prominence=float(prop['prominences'][k]), row=row))
    return points


def fit_contact_couplings(specs, model, seed, ppa):
    """One exact-field coupling per inversion class, balanced between its
    spatial contacts. Shared field/base levels/geometry stay fixed.
    seed: {coupling_key: initial shift [V]}. Returns (fitted, reports)."""
    tab = iso_tab(model['iso']); fitted = {}; reports = {}
    for c in specs:
        c['targets'] = contact_ridge_targets(c, model, seed[c['coupling']], ppa)
    for key, w0 in seed.items():
        group = [c for c in specs if c['coupling'] == key]
        count = sum(len(c['targets']) for c in group)

        def residual(x):
            out = []
            for c in group:
                pts = c['targets']; balance = np.sqrt(1. / max(1, len(pts)))
                for bi, _, c0 in c['sites']:
                    pp = [p for p in pts if p['site'] == bi]
                    if not pp:
                        continue
                    vv = np.array([p['Vg'] for p in pp]); obs = np.array([p['t'] for p in pp])
                    lo, hi = line_roots(model, tab, c['u0'], c0, c['dirv'], vv,
                                           model['Vv'][bi] + x[0], ppa)
                    pred = hi if bi == c['i'] else lo
                    r = np.where(np.isfinite(pred), (pred - obs), 40 * (model['Vv'][bi] + x[0] - vv))
                    out.extend((r * balance).tolist())
            return np.asarray(out)
        if count >= 4:
            sol = least_squares(residual, [w0], bounds=([.001], [.45]),
                                loss='soft_l1', f_scale=.6, max_nfev=60)
            w = float(sol.x[0]); status = 'fitted to measured upper-wedge ridge points'
        else:
            w = float(w0); status = 'UNCONSTRAINED: seed retained; insufficient measured ridge points'
        fitted[key] = w
        reports[key] = dict(seed_V=float(w0), fitted_V=w, n=count, status=status)
    for c in specs:
        c['w'] = fitted[c['coupling']]
        residuals = []
        for p in c['targets']:
            c0 = next(x[2] for x in c['sites'] if x[0] == p['site'])
            lo, hi = line_roots(model, tab, c['u0'], c0, c['dirv'],
                                   np.array([p['Vg']]), model['Vv'][p['site']] + c['w'], ppa)
            pred = hi[0] if p['left'] else lo[0]
            if np.isfinite(pred):
                residuals.append(pred - p['t'])
        c['rms_px'] = float(np.sqrt(np.mean(np.square(residuals)))) if residuals else None
    return fitted, reports
