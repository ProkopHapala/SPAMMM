"""Exact-isosurface promotion — pure API.

Distills an accepted empirical-parabola fit (the ridge-lock result)
into the exact axial mirror/plate + effective-ellipse electrostatic
field. Fits CONTOURS, not currents: the accepted branch radius curves
r(V) of the four environment copies (base, +wx, +wy, +wd) are
reproduced by radial inversion of the exact kernel field, refining the
conditional charging thresholds. Writes/replaces nothing — returns
dicts; the caller serializes.

Physics conventions:

- the exact field is f(rho²) with mirror image plane at zV0 and far
  capacitor plate at zVd (fields.py / surface.iso_geom);
- spatial geometry (mirror plane zV0, amplitude gauge R) is FIXED by
  the caller, not fitted — only h, qzz/h², zVd and the three
  conditional threshold corrections move;
- guide and simulator electrostatic lengths differ by the documented
  exact ellipse-metric gauge: solver lengths = guide lengths x sqrt(ell)
  (qzz x ell), because the solver metric already carries the ellipse;
- lever arm: es_scale = lever/tip_f0(p) with lever [eV/V]; the vertex
  V0 maps to E_ref = -V0*lever and env vertex shifts to site-coupling
  shell energies W_*_meV = shift_mV*lever.

No experiment names, paths, or fitted defaults anywhere.
"""
import numpy as np
from scipy.optimize import brentq, least_squares

from .fields import f_field
from .surface import iso_geom, radius_px

BRANCHES = ['base', 'wx', 'wy', 'wd']


def tip_f0(p):
    """On-axis mirror/plate kernel f(0) — identical formula to the GPU
    field kernel at zero displacement. Units eV/V/scale."""
    h, q, hm = p['es_height_A'], p['es_Qzz_A2'], p['es_height_A'] - 2 * p['zV0']
    a, b = h * h, hm * hm
    return p['Rtip'] * (a ** -.5 + q * h * h * a ** -2.5 - b ** -.5 - q * hm * hm * b ** -2.5) \
        - p['zV0'] / (h + p['es_plate_A'] - p['zV0'])


def surrogate_tip(ui):
    """Kernel tip params reproducing the guide fit's tip geometry
    (same px frame — the PME geometry IS the fit geometry).
    Returns cx/cy polynomial centre-drift coefficients and the
    det-M=1 ellipse-metric parameters (ellipse_e, ellipse_b)."""
    V0, dx, dy, s, sy, ell, phi = (float(ui[k]) for k in
                                   ('V0', 'dx', 'dy', 's', 'sy', 'ell', 'phi'))
    ph = np.deg2rad(phi)
    e1, e2 = np.array([np.cos(ph), np.sin(ph)]), np.array([-np.sin(ph), np.cos(ph)])
    M = ell * (np.outer(e1, e1) + np.outer(e2, e2) / ell ** 2)   # det M = 1
    ee = -.5 * np.log(M[1, 1])
    return dict(cx0=dx + s * (1.7 - V0), cx1=s, cx2=0.,
                cy0=dy + sy * (1.7 - V0), cy1=sy, cy2=0.,
                ellipse_e=float(ee), ellipse_b=float(M[0, 1] * np.exp(ee)))


def exact_radius(v, shift, iso, V0, ppa, rmax=600.):
    """Exact radial root [px] of the iso contour at bias v with env
    vertex shift [V] — the verification inversion, not the linearized
    fit objective."""
    h, H, Q, R, P = iso_geom(iso)
    level = (V0 + shift) / v * f_field(0., h, H, Q, R, P)
    return brentq(lambda r: f_field(r * r, h, H, Q, R, P) - level, 0., rmax) * ppa


def promote_exact_isosurface(d, env, ppa, zV0, vmax, nv=100, margin=0.015,
                             R=3., starts=((17., 0.), (25., .5)),
                             bounds=((5., -.15, 1., -.06, -.06, -.06),
                                     (60., 5., 1000., .06, .06, .06))):
    """Fit the exact axial mirror/plate field to accepted parabola branches.

    d      empirical-parabola model dict (needs V0, A, kc, ell)
    env    dict with wx, wy, wd vertex shifts [mV]
    zV0    mirror-image plane depth [A] — FIXED physical input, not fitted
    vmax   upper voltage of the contour match [V]; lower end per branch is
           V0+shift+margin (just above the vertex)
    R      amplitude gauge [A] — fixed, not fitted
    starts multi-start seeds (h [A], qrel=qzz/h²)
    bounds optimizer box for (h, qrel, zVd_plate, dwx, dwy, dwd [V])

    Returns (ui, iso, report):
      ui     model dict updated to family 'iso' with refined wx/wy/wd [mV]
      iso    iso_parameters dict (h, qzz, R, zV0, zVd, mirror, plate)
      report per-branch RMS/max errors of exact brentq roots vs the
             accepted curves [px], optimizer status, limitations text
    """
    shifts = np.array([0., env['wx'], env['wy'], env['wd']]) / 1000.   # [V]
    vv = np.array([np.linspace(d['V0'] + s + margin, vmax, nv) for s in shifts])
    target = np.array([radius_px(v, s, d, {}, ppa) for v, s in zip(vv, shifts)])

    def unpack(x):
        h, qrel, plate = x[:3]
        return dict(h=h, qzz=qrel * h * h, R=R, zV0=zV0, zVd=plate,
                    mirror=True, plate=True)

    def residual(x):
        ii = unpack(x)
        h, H, Q, R_, P = iso_geom(ii)
        s = (target / ppa) ** 2
        f0 = f_field(0., h, H, Q, R_, P)
        f = f_field(s, h, H, Q, R_, P)
        df = R_ * (-.5 * (s + h * h) ** -1.5 - 2.5 * Q * h * h * (s + h * h) ** -3.5
                   + .5 * (s + H * H) ** -1.5 + 2.5 * Q * H * H * (s + H * H) ** -3.5)
        levels = (d['V0'] + shifts + np.r_[0., x[3:]])[:, None] / vv
        return ((f - levels * f0) / np.maximum(abs(2 * target / ppa * df), 1e-9) * ppa).ravel()

    lo, hi = bounds
    sols = [least_squares(residual, [h, q, 98., 0., 0., 0.], bounds=(lo, hi),
                          x_scale='jac', max_nfev=200,
                          ftol=1e-9, xtol=1e-9, gtol=1e-9)
            for h, q in starts]
    sol = min(sols, key=lambda s: np.linalg.norm(s.fun))
    ii = unpack(sol.x)
    ns = shifts + np.r_[0., sol.x[3:]]                     # refined branch shifts [V]
    ui = dict(d, **{k: float(v * 1000)
                    for k, v in zip(BRANCHES[1:], ns[1:])})  # back to mV

    # Verify actual radial roots, not just the distance-linearized objective.
    rr = np.array([[exact_radius(v, s, ii, d['V0'], ppa) for v in vs]
                   for vs, s in zip(vv, ns)])
    err = rr - target
    stats = {k: dict(rms_px=float(np.sqrt(np.mean(e * e))),
                     max_abs_px=float(abs(e).max()),
                     old_shift_mV=float(s * 1000), new_shift_mV=float(t * 1000))
             for k, e, s, t in zip(BRANCHES, err, shifts, ns)}
    report = dict(voltage_range=[float(vv[:, 0].min()), float(vmax)],
                  branches=stats,
                  overall_rms_px=float(np.sqrt(np.mean(err * err))),
                  optimizer_success=bool(sol.success),
                  optimizer_message=str(sol.message),
                  fitted_iso={k: float(v) if np.ndim(v) == 0 else v
                              for k, v in ii.items()},
                  voltages=vv.tolist(), target_radii_px=target.tolist(),
                  exact_radii_px=rr.tolist(),
                  limitations='Fits accepted curves, not experimental pixels or currents; '
                              'all four candidate branches weighted equally. Environment '
                              'occupations and dI/dV amplitudes need simulation validation; '
                              'no guarantee of full-image agreement.')
    return ui, ii, report


def simulator_params(ui, iso, base_params, lever=0.1):
    """Merge the exact field + fitted tip geometry into caller-supplied
    base simulator params (lattice, sites, tunnelling, shell policy…).

    base_params must provide the molecular/lattice simulation inputs;
    the electrostatic lengths are overwritten by the exact-field values
    in the solver metric gauge. lever [eV/V] sets es_scale by gauge.
    Returns the complete parameter dict (pure — no files)."""
    p = dict(base_params)
    scale = np.sqrt(ui['ell'])          # exact metric-gauge conversion
    p.update(surrogate_tip(ui),
             es_height_A=iso['h'] * scale,
             es_Qzz_A2=iso['qzz'] * ui['ell'],
             es_plate_A=iso['zVd'] * scale,
             zV0=iso['zV0'] * scale,
             Rtip=iso['R'] * scale)
    p.update(es_scale=lever / tip_f0(p),
             E_ref=-ui['V0'] * lever,
             W_b_meV=ui['wx'] * lever,      # wx -> |b| shell (image-x)
             W_a_meV=ui['wy'] * lever,      # wy -> |a| shell (image-y)
             W_ab_meV=ui['wd'] * lever)     # wd -> diagonal shell
    return p


def check_iso_consistency(base_params, fit, rtol=1e-3):
    """Fail loudly if a guide fit's iso_parameters disagree with the
    electrostatics the simulator params were built under."""
    iso = fit.get('iso_parameters') or {}
    pairs = [('h', 'es_height_A'), ('qzz', 'es_Qzz_A2'), ('zVd', 'es_plate_A'),
             ('zV0', 'zV0'), ('R', 'Rtip')]
    mism = [(a, b, iso.get(a), base_params.get(b)) for a, b in pairs
            if a in iso and not np.isclose(iso[a], base_params[b], rtol=rtol)]
    if mism:
        raise ValueError(f'iso_parameters vs simulator es_* mismatch: {mism}')


def guide_json(ui, iso, provenance=None, status=None):
    """Canonical guide-fit JSON dict (family 'iso'). Pure — caller writes."""
    return dict(model='iso', ui={k: float(v) if np.ndim(v) == 0 else v
                                 for k, v in ui.items()},
                iso_parameters=iso,
                status=status or 'unreviewed exact-field candidate; source parabola unchanged',
                **(provenance or {}))


def simulator_json(params, provenance=None):
    """Canonical simulator-params JSON dict with the policy disclaimer.
    Pure — caller writes."""
    return dict(parameters={k: (float(v) if np.ndim(v) == 0 and isinstance(v, (int, float, np.floating)) else v)
                            for k, v in params.items()},
                policy='Axial mirror/plate field with effective elliptic metric; not a full '
                       'lateral-multipole reconstruction. Shared field; W_a/W_b/W_ab are the '
                       'nearest-replica shell policy. Guide and simulator electrostatic lengths '
                       'differ by the documented exact ellipse metric gauge.',
                **(provenance or {}))
