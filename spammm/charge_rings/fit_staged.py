"""Canonical staged ridge-lock protocol for charge-ring fits.

Pure-API orchestration of the validated experimental workflow
(ChargeRings docs/topical_audit/ridge_lock_fitting.md):

  stage 0  seed: parabola-family overlap fit (fit_seed.fit_dataset) —
           user-reviewed in the experimental pipeline
  stage 1  BASE: ies=[0], shape+drift+V0 free, xy low-V biases + cut
           springs base-only below the touching/jump voltage
  stage 2  first copy in isolation: ies=[0,ie], ONLY its strength free,
           narrow window where the single-shift model is valid (the
           junction outgrows it higher up — must stay excluded)
  stage 3  second copy likewise, seeded from stage 2

Design rules inherited from the experimental validation:
- env copies are NEVER free together — near-degenerate copies hug the
  base within the exclusive gap and lose all support; one copy's
  collapse masquerades as success on another's ridge
- a bound hit is a warning, not a result — widen and re-run
- the honest uncertainty is a scan-basin width, not the optimizer step
"""
import numpy as np
from .fit_ridgelock import fit_ridgelock

SHAPE_KEYS = ['A', 'kc', 'ell', 'phi', 'dx', 'dy', 's', 'sy', 'V0']


def derive_A_contact(d, kc, pitch, contact_v):
    """A so the shared parabola+cone passes the base first-contact EXACTLY
    while kc reshapes the upper branches (FIT_REVIEW_2026-11-15 root cause 4:
    changing kc alone moves the first contact; the anchor decouples them)."""
    u = contact_v - d['V0']
    r = pitch / 2.
    A2 = (r * r - kc * kc * u * u) / u
    if not np.isfinite(A2) or A2 <= 0:
        raise ValueError('kc gives nonpositive A^2 at the fixed contact voltage')
    return float(np.sqrt(A2))


def extract_copy_points(band_hp, volts, spec, centers, d, ppa, ie, shift_V,
                        vwin, family='parabola+cone', iso=None):
    """Directional edge points of copy `ie` arms, extracted ONCE and frozen:
    per site/voltage the argmax of the direction-matched ridge response near
    the seeded arm position (extract_arms machinery). Both branches kept —
    the backward lens branch is half the constraint."""
    from .twoarms import extract_arms
    from .guide_curves import model_chord
    fam_fam = 'parabola' if family.startswith('parabola') else family
    dxy = np.array([d['dx'], d['dy']])
    xis = list(np.asarray(centers) @ np.asarray(spec['dv']))   # scalar positions along the cut
    def arm_fn_cut(V, xi, sg):
        i = int(np.argmin(abs(np.asarray(xis) - xi)))
        mid, half = model_chord(spec, np.array([V]), shift_V, np.asarray(centers)[i][None],
                                d, iso, ppa, fam_fam, dxy, tilted=True)
        v = mid[0, 0] + sg * half[0, 0]
        return v if np.isfinite(v) else np.nan

    T, fams = extract_arms(band_hp, volts, arm_fn_cut, xis, vmax=vwin[1], vmin=vwin[0])
    return T          # rows (site_xi, V, e_minus, e_plus)


def fit_copy_contact(band_hp, volts, spec, centers, d, ppa, pitch, ie,
                     w_seed_mV, contact_v, vwin, family='parabola+cone', iso=None,
                     verbose=True):
    """Contact-anchored copy-strength fit on frozen detector points.

    The proven experimental protocol (fit_contact_anchored_env): wx/kc free,
    A derived from kc to keep the base first contact EXACT, robust soft_l1
    on both arm directions separately. Copy points are extracted once with
    the seed-shifted model — never re-extracted during the fit, so a wrong
    trial shift cannot annihilate its own constraint.
    Returns dict(w_mV, kc, A, rms_fwd, rms_bwd, npts, scan=(wg, cost))."""
    from scipy.optimize import least_squares
    from .guide_curves import model_chord
    fam = 'parabola' if family.startswith('parabola') else family
    dxy = np.array([d['dx'], d['dy']])
    T = extract_copy_points(band_hp, volts, spec, centers, d, ppa, ie,
                            w_seed_mV / 1000., vwin, family, iso)
    if not len(T):
        return dict(w_mV=None, error='no copy arm points extracted')
    xi, vV, em, ep = T[:, 0], T[:, 1], T[:, 2], T[:, 3]
    xis = np.asarray(centers) @ np.asarray(spec['dv'])    # scalar xi -> 2D center lookup
    cen_of = {float(x): np.asarray(centers)[i] for i, x in enumerate(xis)}

    def predict(w, kc):
        A = derive_A_contact(d, kc, pitch, contact_v)
        dd = dict(d, A=A, kc=kc)
        out = {}
        for x in np.unique(xi):
            c2 = cen_of.get(float(x))
            if c2 is None:                                # extraction sites quantize identically; nearest fallback
                c2 = np.asarray(centers)[int(np.argmin(abs(xis - x)))]
            mid, half = model_chord(spec, vV[xi == x], w / 1000., c2[None],
                                    dd, iso, ppa, fam, dxy, tilted=True)
            out[x] = (mid[0], half[0])
        return out

    def per_dir(q):
        """residuals split by direction: {sg: (pred - meas) concatenated}."""
        w, kc = q
        try:
            pr = predict(w, kc)
        except ValueError:
            return {-1: np.full(len(T), 50.), +1: np.full(len(T), 50.)}
        out = {-1: [], +1: []}
        for x in np.unique(xi):
            ids = np.nonzero(xi == x)[0]           # aligned with pr[x] arrays
            mid, half = pr[x]
            for sg, ekey in ((-1, em), (+1, ep)):
                ok = np.isfinite(ekey[ids])
                if ok.any():
                    out[sg].append((mid[ok] + sg * half[ok]) - ekey[ids][ok])
        return {sg: np.concatenate(v) if v else np.zeros(0) for sg, v in out.items()}

    def resid(q):
        rr = per_dir(q)
        return np.concatenate([rr[-1], rr[+1]]) if len(rr[-1]) + len(rr[+1]) else np.zeros(1)

    q0 = np.array([w_seed_mV, d['kc']])
    sol = least_squares(resid, q0, bounds=([5., 0.], [400., 3. * max(d['kc'], 20.)]),
                        loss='soft_l1', f_scale=1.5, method='trf', x_scale='jac')
    w_fit, kc_fit = float(sol.x[0]), float(sol.x[1])
    rr = per_dir(sol.x)
    rms = {'bwd': float(np.sqrt(np.mean(rr[-1] ** 2))) if len(rr[-1]) else np.nan,
           'fwd': float(np.sqrt(np.mean(rr[+1] ** 2))) if len(rr[+1]) else np.nan}
    if verbose:
        print(f'[copy-contact] ie{ie}: w={w_fit:+.1f} mV kc={kc_fit:.1f} '
              f'rms bwd={rms["bwd"]:.2f} fwd={rms["fwd"]:.2f} px npts={len(T)}', flush=True)
    return dict(w_mV=w_fit, kc=kc_fit, A=derive_A_contact(d, kc_fit, pitch, contact_v),
                rms_bwd=rms['bwd'], rms_fwd=rms['fwd'], npts=len(T))


def touch_voltages(d, ppa, px, py):
    """Approximate x/y touching voltages from the parabola radius model:
    r(Vt) = pitch/2 with r = A·sqrt(V−V0) + kc·(V−V0)."""
    out = {}
    for ax, pitch in (('x', px), ('y', py)):
        vv = np.linspace(d['V0'], d['V0'] + 2., 4000)
        r = d['A'] * np.sqrt(np.maximum(vv - d['V0'], 0.)) + d['kc'] * (vv - d['V0'])
        r = r * (1. if ax == 'x' else d['ell'])
        i = np.argmax(r >= pitch / 2.)
        out[ax] = float(vv[i]) if r[i] >= pitch / 2. else float(vv[-1])
    return out


def fit_staged(imgs, volts, cen, cell, seed, env0, ppa,
               family='parabola+cone', iso=None,
               xy_lo=None, xy_hi=None, cut_x=None, cut_y=None,
               copy_margin=0.25, bounds=None, verbose=True):
    """Canonical 3-stage ridge-lock fit.

    imgs, volts  bias stack; cen (n,2) detected ring-centre pixels;
    cell (2,2) lattice cell [A]; seed model dict from the overlap seed
    fit; env0 dict(wx=,wy=) seed shifts [mV]; ppa pixels/angstrom.
    xy_lo/xy_hi  xy-bias fit window [V] (default: vertex .. first touching)
    cut_x/cut_y  dict(base=<px line>, off=0) — cut placement; springs are
                 branch-partitioned at the touching voltage automatically
    copy_margin  copy stages fit cut arms only in [vtouch, vtouch+margin]
                 implicitly via vjump + xy window cap (single-shift validity)
    Returns dict(stages={...}, model=<final model>, env=<final env>).
    """
    from .surface import lattice_grid
    lrows, _, px, py, origin, grid = lattice_grid(cen, imgs.shape[1:], np.array(cell), ppa)
    vt = touch_voltages(seed, ppa, px, py)
    v_first = min(vt['x'], vt['y'])
    if xy_lo is None:
        xy_lo = float(seed['V0'] + 0.1)
    if xy_hi is None:
        xy_hi = float(v_first + 0.15)          # xy window ends just past first touching
    biases = [v for v in sorted(set(float(x) for x in volts)) if xy_lo <= v <= xy_hi]
    if verbose:
        print(f'[staged] touch voltages x={vt["x"]:.3f} y={vt["y"]:.3f} | xy window {xy_lo:.2f}..{xy_hi:.2f} ({len(biases)} biases)', flush=True)

    def cutdefs(env_x, env_y):
        out = {}
        if cut_x is not None:
            out['xV'] = dict(kind='xV', base=cut_x.get('base', 0.), off=cut_x.get('off', 0.),
                             env_on=env_x, vjump=vt['x'])
        if cut_y is not None:
            out['yV'] = dict(kind='yV', base=cut_y.get('base', 0.), off=cut_y.get('off', 0.),
                             env_on=env_y, vjump=vt['y'])
        return out

    stages = {}
    d = dict(seed)
    env = dict(env0)

    # ---- stage 1: base shape only, below-jump springs
    r1 = fit_ridgelock(imgs, volts, cen, cell, d, iso, family, env, ppa,
                       biases=biases, cut_defs=cutdefs([0], [0]),
                       free=SHAPE_KEYS, ies=[0], bounds=bounds, verbose=verbose)
    d.update(r1['fit']); d.update({k: r1['model'][k] for k in ('dV',)})
    stages['base'] = r1
    if verbose:
        print('[staged] base:', {k: round(float(r1['model'][k]), 4) for k in SHAPE_KEYS}, flush=True)

    # ---- stages 2/3: each copy in isolation, strength only, narrow window.
    # The direction that touches FIRST is measured first — its lens is the
    # only clean two-ring vesica; past the second touching the rows are
    # already merged and the single-shift model is least valid.
    order = ['x', 'y'] if vt['x'] <= vt['y'] else ['y', 'x']
    key_of = dict(x='wx', y='wy')
    ie_of = dict(x=1, y=2)
    for ax in order:
        ie = ie_of[ax]
        vk = vt[ax]
        b2 = [v for v in sorted(set(float(x) for x in volts))
              if xy_lo <= v <= vk + copy_margin]
        cut_env = ([0, 1], [0]) if ax == 'x' else ([0], [0, 2])
        cd = cutdefs(*cut_env)
        for nm in cd:
            cd[nm]['vspan'] = copy_margin
        r = fit_ridgelock(imgs, volts, cen, cell, d, iso, family, env, ppa,
                          biases=b2, cut_defs=cd,
                          free=[key_of[ax]], ies=[0, ie], bounds=bounds, verbose=verbose)
        env[key_of[ax]] = float(r['env'][key_of[ax]])
        stages[key_of[ax]] = r
        if verbose:
            print(f'[staged] {key_of[ax]}: {env[key_of[ax]]:+.1f} mV (xy ..{vk + copy_margin:.2f} V, vspan {copy_margin:.2f})', flush=True)

    return dict(stages=stages, model=d, env=env, touch=vt)
