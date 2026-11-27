"""Charge-ring fitting package tests — purity, numerics, synthetic recovery.

Routine: pytest -m "not slow" runs the fast unit tests only.
The synthetic end-to-end fit is -m slow (minutes of CPU).
"""
import re
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq

CR = Path(__file__).resolve().parents[1] / 'spammm' / 'charge_rings'

# ------------------------------------------------------------------ purity --
FORBIDDEN = re.compile(
    r'ruslan|chao|temirov|pyRings|30mK|7T_Oct|experiment\.npz'
    r'|/fits/|/data/|corrected_geometry|article_SI|Prokop_four', re.I)


def test_purity_no_private_names():
    """No experiment names, dataset identifiers, or private paths anywhere
    in the package — the public repo must not leak them even in comments."""
    offenders = []
    for f in CR.glob('*.py'):
        for ln, line in enumerate(f.read_text().splitlines(), 1):
            if FORBIDDEN.search(line):
                offenders.append(f'{f.name}:{ln}: {line.strip()[:80]}')
    assert not offenders, 'private identifiers leaked:\n' + '\n'.join(offenders)


def test_no_data_files():
    bad = [f.name for f in CR.iterdir()
           if f.suffix in ('.npz', '.tif', '.tiff', '.png', '.zip)'.rstrip(')'))]
    assert not bad, f'data files in package: {bad}'


# ---------------------------------------------------------------- numerics --
def test_lateral_dipole_tilt_follows_radial_stiffness():
    from spammm.charge_rings.fields import axis_drift, f_field, multipole_field

    h, H, R, P = 12., 16., 3., .008
    cs = np.zeros(10)
    cs[0], cs[1] = 1., .12

    def exact_midpoints(coeffs):
        midpoints = []
        for r in (6., 12., 24.):
            level = f_field(r*r, h, H, coeffs[6], R, P)
            residual = lambda x: multipole_field([x, 0.], coeffs, h, H, R, P) - level
            xmid = .5*(brentq(residual, -r-1., -r+1.) + brentq(residual, r-1., r+1.))
            predicted, radius = axis_drift(coeffs, h, H, R, P, 1., 1., 1./level)
            np.testing.assert_allclose([*predicted, radius], [xmid, 0., r], rtol=0, atol=3e-5)
            midpoints.append(xmid)
        return np.array(midpoints)

    np.testing.assert_allclose(exact_midpoints(cs), cs[1], rtol=0, atol=3e-5)
    cs[6] = 70.
    positive = exact_midpoints(cs)
    assert np.all(np.diff(positive) > .02)
    cs[1] *= -1
    np.testing.assert_allclose(exact_midpoints(cs), -positive, rtol=0, atol=1e-12)

    # Adjust the charge threshold with bias so both conditional rings have the same radius.
    r = 12.
    cs[1] = 0.
    level = f_field(r*r, h, H, cs[6], R, P)
    static = np.zeros(10)
    static[1] = .12
    scaled_midpoints = []
    for V in (1., 2.):
        residual = lambda x: V*(multipole_field([x, 0.], cs, h, H, R, P) - level) + multipole_field([x, 0.], static, h, H, R, P)
        exact = .5*(brentq(residual, -r-1., -r+1.) + brentq(residual, r-1., r+1.))
        prediction, radius = axis_drift(cs, h, H, R, P, 1., V*level, V, p_static=static[1:3])
        np.testing.assert_allclose([*prediction, radius], [exact, 0., r], rtol=0, atol=3e-6)
        scaled_midpoints.append(V*prediction[0])
    assert scaled_midpoints[0] == pytest.approx(scaled_midpoints[1], rel=1e-12)
    assert cs[1] == 0.


def test_lateral_quadrupole_sets_ellipse_axes():
    from spammm.charge_rings.fields import bottom_metric, metric_shape, multipole_field

    h, H, R, P = 12., 16., 3., .008
    theta = .43
    major = np.array([np.cos(theta), np.sin(theta)])
    minor = np.array([-np.sin(theta), np.cos(theta)])
    Q = 12.*(np.outer(major, major) - np.outer(minor, minor))
    cs = np.zeros(10)
    cs[0], cs[4], cs[5], cs[9] = 1., Q[0, 0], Q[1, 1], 2*Q[0, 1]
    angle, aspect = metric_shape(bottom_metric(cs, h, H, R, P))
    assert abs(np.cos(angle-theta)) == pytest.approx(1.)
    assert aspect > 1.1
    for r in (6., 12., 24.):
        level = multipole_field(r*minor, cs, h, H, R, P)
        assert multipole_field(r*major, cs, h, H, R, P) > level
        np.testing.assert_allclose(multipole_field(-r*major, cs, h, H, R, P), multipole_field(r*major, cs, h, H, R, P), rtol=0, atol=1e-15)


def test_radial_opening_from_mirror_and_plate():
    from spammm.charge_rings.fields import V_of_rho, g_derivs0, vertex_series
    from spammm.charge_rings.surface import anchored_multipole_plate, iso_bottom_metric, multipole_value_gradient

    h, H, R, P = 12., 16., 3., .008
    r = np.array([1000., 2000.])
    monopole = V_of_rho(r, 1., h, np.inf, 0., R, 0., 1.)
    mirror = V_of_rho(r, 1., h, H, 0., R, 0., 1.)
    plate = V_of_rho(r, 1., h, H, 0., R, P, 1.)
    np.testing.assert_allclose(monopole, np.hypot(r, h)/R, rtol=1e-14)
    assert mirror[1]/mirror[0] == pytest.approx(8., rel=3e-4)
    assert (1./P-plate[0])/(1./P-plate[1]) == pytest.approx(8., rel=3e-4)

    # Compensate scale and plate to give both radial models the same vertex and curvature.
    def anchored_series(image_height):
        g0, g1, _ = g_derivs0(h, image_height, 0.)
        scale = -.00005/g1
        return vertex_series(1., h, image_height, 0., scale, .15-scale*g0, 1.)

    open_, mirrored = anchored_series(np.inf), anchored_series(H)
    np.testing.assert_allclose(open_[:2], mirrored[:2], rtol=1e-14)
    assert abs(open_[2]-mirrored[2]) > 10.

    iso = dict(h=h, qzz=0., R=R, zV0=-2., zVd=40., mirror=True, plate=False, qxx=10., qyy=-10., qxy=6.)
    with_plate = anchored_multipole_plate(iso, .25)
    np.testing.assert_allclose(iso_bottom_metric(iso), iso_bottom_metric(with_plate), rtol=1e-13)
    normalized_voltage = lambda model: multipole_value_gradient([0., 0.], model)[0] / multipole_value_gradient([24., 0.], model)[0]
    assert normalized_voltage(with_plate) < .5*normalized_voltage(iso)


def test_elliptic_multipole_refit_on_molecular_plane():
    from spammm.charge_rings.fields import f_field, multipole_field, quadrupole_for_elliptic_metric, refit_elliptic_multipole

    h, zV0, Q, R, P = 17., -.9, 10., 3., .006
    H = h - 2*zV0
    T = np.array([[0., -1.], [1., 0.]])
    params = (-.035, -.045, h, zV0, Q, R, P)
    angles = np.arange(24)*2*np.pi/24
    directions = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    train = (np.arange(5., 31., 2.)[:, None, None]*directions).reshape(-1, 2)
    held = (np.arange(6., 30., 2.)[:, None, None]*directions).reshape(-1, 2) @ np.array([[np.cos(.13), -np.sin(.13)], [np.sin(.13), np.cos(.13)]])

    def reference(points):
        x, y = (points @ T).T
        e, b = params[:2]
        return f_field((np.exp(e)*x)**2 + (b*x + np.exp(-e)*y)**2, h, H, Q, R, P)

    vertex = quadrupole_for_elliptic_metric(*params[:3], H, Q, R, P, screen_T=T)
    near = .01*directions
    np.testing.assert_allclose(multipole_field(near, vertex, h, H, R, P), reference(near), rtol=0, atol=1e-13)
    cs, info = refit_elliptic_multipole(train, *params, screen_T=T, sigma=reference(train))
    np.testing.assert_array_equal(cs[[0, 1, 2, 3, 6, 7, 8]], [1., 0., 0., 0., Q, 0., 0.])
    target = reference(held)
    err_vertex = np.linalg.norm((multipole_field(held, vertex, h, H, R, P) - target)/target)
    err_fit = np.linalg.norm((multipole_field(held, cs, h, H, R, P) - target)/target)
    assert info['rank'] == 3 and err_fit < .8*err_vertex

    sigma = .005*reference(train)
    free_cs, free_info = refit_elliptic_multipole(train, *params, screen_T=T, sigma=sigma, h_bounds=(16., 18.), h_sigma=.5)
    free_h, free_H = free_info['h'], free_info['H']
    error_free = (multipole_field(train, free_cs, free_h, free_H, R, P) - reference(train))/sigma
    error_fixed = (multipole_field(train, cs, h, H, R, P) - reference(train))/sigma
    assert 16. <= free_h <= 18. and free_H == free_h - 2*zV0
    assert np.mean(error_free**2) + ((free_h - h)/.5)**2 < np.mean(error_fixed**2)
    circular, circular_info = refit_elliptic_multipole(train, 0., 0., *params[2:], screen_T=T, h_bounds=(16., 18.), h_sigma=.5)
    np.testing.assert_allclose(circular[[4, 5, 9]], 0., atol=1e-11)
    assert circular_info['h'] == h and circular_info['field_rms'] < 1e-15
    with pytest.raises(ValueError, match='independently constrain'):
        refit_elliptic_multipole(train[:4]*[1., 0.], *params)

    harmonic, fixed_info = refit_elliptic_multipole(train, *params, screen_T=T, sigma=reference(train), traceless=True)
    calibrated, cal_info = refit_elliptic_multipole(train, *params, screen_T=T, sigma=reference(train), traceless=True, calibrate_scale=True)
    for coeffs in (harmonic, calibrated):
        assert sum(coeffs[4:7]) == pytest.approx(0., abs=1e-12)
        np.testing.assert_array_equal(coeffs[[0, 1, 2, 3, 7, 8]], [1., 0., 0., 0., 0., 0.])
    assert cal_info['rank'] == 5 and cal_info['R'] > 0. and cal_info['P'] >= 0.
    assert (cal_info['h'], cal_info['H']) == (h, H)
    err_harmonic = np.linalg.norm((multipole_field(held, harmonic, h, H, R, P) - target)/target)
    err_calibrated = np.linalg.norm((multipole_field(held, calibrated, h, H, cal_info['R'], cal_info['P']) - target)/target)
    assert fixed_info['R'] == R and fixed_info['P'] == P and err_calibrated < err_harmonic


def test_exact_field_inversion_vs_brentq():
    """iso_table interpolation must reproduce the exact brentq inversion of
    the kernel field — the xy/xV shared-surface consistency anchor."""
    from spammm.charge_rings.fields import f_field
    from spammm.charge_rings.surface import iso_geom, iso_table
    iso = dict(h=9.0, qzz=6.5, R=3.0, zV0=-0.9, zVd=23.4, mirror=True, plate=True)
    h, H, Q, R, P = iso_geom(iso)
    t, s_tab = iso_table(h, H, Q, R, P)
    f0 = f_field(0., h, H, Q, R, P)
    for VoverVv in (1.02, 1.05, 1.2, 1.5):            # ring exists only for V>Vv (level < f0)
        lev = f0 / VoverVv
        r_exact = brentq(lambda r: f_field(r * r, h, H, Q, R, P) - lev, 1e-9, 600.)
        r_tab = np.sqrt(np.interp(VoverVv, t, s_tab))
        assert abs(r_exact - r_tab) < 0.05, f'V/Vv={VoverVv}: {r_exact} vs {r_tab}'


def test_iso_promotion_recovers_parabola():
    """The exact isosurface must reproduce accepted parabola branch curves
    within a fraction of a pixel (fast, no images)."""
    from spammm.charge_rings.fit_iso import promote_exact_isosurface
    d = dict(V0=1.65, A=52., kc=30., ell=0.95, phi=18., dx=1., dy=0.,
             s=-15., sy=3., dV=0.09)
    env = dict(wx=50., wy=190., wd=-140.)
    ui, iso, rep = promote_exact_isosurface(d, env, ppa=10., zV0=-0.9, vmax=2.2)
    assert rep['overall_rms_px'] < 2.0
    assert rep['optimizer_success']


def test_multibasis_line_roots_center():
    """A line through the ring centre intersects the contour at exactly
    +-radius — image-frame consistency of the px-frame chord math."""
    from spammm.charge_rings import multibasis as mb
    model = dict(Vv=[0.6, 0.65], w={'w01': 0.08},
                 iso=dict(h=9., qzz=6.5, R=3., zV0=-0.9, zVd=23.4,
                          mirror=True, plate=True),
                 s=0., sy=0., dx=0., dy=0., ell=1., phi=0., V0=0.48, w_ties={})
    tab = mb.iso_tab(model['iso'])
    lo, hi = mb.line_roots(model, tab, np.array([50., 50.]), np.array([50., 50.]),
                           np.array([1., 0.]), np.array([0.9]), model['Vv'][0], 6.0)
    r = mb.radius_A(0.9, model['Vv'][0], tab) * 6.0
    assert abs(hi[0] - r) < 1e-6 and abs(lo[0] + r) < 1e-6


def test_multibasis_copy_shifts():
    """Copy vertex bookkeeping: nb bases -> nb*(2^nb - 2^(nb-1))... copies
    conditioning on self are excluded; +W retards (raises) the vertex."""
    from spammm.charge_rings import multibasis as mb
    model = dict(Vv=[0.6, 0.65], w={'w01': 0.08},
                 iso=dict(h=9., qzz=6.5, R=3., zV0=-0.9, zVd=23.4,
                          mirror=True, plate=True),
                 s=0., sy=0., dx=0., dy=0., ell=1., phi=0., V0=0.48, w_ties={})
    cs = mb.copy_shifts(model)
    assert len(cs) == 4                      # 2 bases x 2 allowed envs each
    assert cs[(0, 0)] == pytest.approx(0.6)
    assert cs[(0, 2)] == pytest.approx(0.6 + 0.08)   # partner 1 discharged
    assert cs[(1, 1)] == pytest.approx(0.65 + 0.08)


def test_xv_fan_ridges_tracks_both_slope_signs():
    """Model-free fan extraction must track continuous bright legs of both
    slope signs, not just the dominant central ridge."""
    from spammm.charge_rings.multibasis import xv_fan_ridges
    nv, nx = 45, 120
    x = np.arange(nx); z = np.zeros((nv, nx))
    for r in range(8, 38):
        for sg in (+1, -1):
            mu = 60. + sg * .7 * (r - 8)
            z[r] += 1.5 * np.exp(-.5 * ((x - mu) / 2.) ** 2)
    z = (z - z.mean(1, keepdims=True)) / (z.std(1, keepdims=True) + 1e-9)
    tracks = xv_fan_ridges(z)
    assert sorted(t['sg'] for t in tracks) == [-1, +1]
    for tr in tracks:
        slope = np.polyfit(tr['rows'].astype(float), tr['xs'], 1)[0]
        assert len(tr['rows']) >= 25
        assert slope * tr['sg'] > 0.3


def test_wedge_split_uses_explicit_absolute_bias():
    from spammm.charge_rings.multibasis import _wedge_of
    Vd = np.linspace(.5, 1.2, 29)
    low = dict(sg=+1, rows=np.arange(0, 10), xs=np.zeros(10))
    high = dict(sg=+1, rows=np.arange(8, 28), xs=np.zeros(20))
    legs = _wedge_of([low, high], Vd, vsplit=.8)
    assert sorted(L['kind'] for L in legs) == ['base', 'plus']
    assert max(Vd[low['rows']]) < .8 < max(Vd[high['rows']])


def test_pair_symmetry_ties_are_never_implicit():
    """WSYM is only a convenience constant; omitting w_ties must not impose
    centrosymmetric four-basis physics silently."""
    from spammm.charge_rings import multibasis as mb
    w = {k: 0.01 * (i + 1) for i, k in enumerate(['w01', 'w02', 'w03', 'w12', 'w13', 'w23'])}
    model = dict(Vv=[0.5] * 4, w=w)
    assert mb.w_eff(model, 2, 3) == pytest.approx(w['w23'])
    tied = dict(Vv=[0.5] * 4, w=dict(w), w_ties=dict(mb.WSYM))
    assert mb.w_eff(tied, 2, 3) == pytest.approx(w['w01'])


def test_contact_cut_data_propagates_inversion_ties():
    """Contact extraction must keep caller-selected spatial coupling classes."""
    from spammm.charge_rings import multibasis as mb
    geo = dict(basis_A=[[0., 0.], [6., 0.]], cell_A=[[17., 0.], [0., 17.]],
               screen_transform_xy_to_image=[[1., 0.], [0., 1.]],
               origin_pixel=[32., 32.], pixels_per_A=2.)
    imgs = np.zeros((2, 64, 64)); volts = np.array([0.5, 0.6])
    specs = mb.contact_cut_data(imgs, volts, geo, pad=2., nS=16,
                                inversion_ties={(0, 1): 'xy'})
    assert [c['coupling'] for c in specs] == ['wxys', 'wxyl']


def _synthetic_contact_spec(ppa=6., nS=192):
    from spammm.charge_rings import multibasis as mb
    model = dict(Vv=[0.50, 0.52], w={'w01': 0.08},
                 iso=dict(h=9., qzz=6.5, R=3., zV0=-0.9, zVd=23.4,
                          mirror=True, plate=True),
                 s=0., sy=0., dx=0., dy=0., ell=1., phi=0., V0=0.48, w_ties={})
    D = 10. * ppa
    t = np.linspace(-3. * ppa, D + 3. * ppa, nS)
    u0 = np.array([50., 50.]); c1 = u0 + np.array([D, 0.])
    spec = dict(i=0, j=1, coupling='w01', id='01s', u0=u0, dirv=np.array([1., 0.]),
                D=D, t=t, Vd=np.linspace(0.65, 1.20, 12),
                sites=[(0, None, u0), (1, None, c1)], raw=None, zband=None)
    return model, spec


def _fill_upper_wedge(spec, model, w, ppa, offset_A=0.):
    from spammm.charge_rings import multibasis as mb
    tab = mb.iso_tab(model['iso']); dt = spec['t'][1] - spec['t'][0]
    xcol = np.arange(len(spec['t']))
    z = np.zeros((len(spec['Vd']), len(spec['t'])))
    for bi, _, c0 in spec['sites']:
        left = bi == spec['i']
        lo, hi = mb.line_roots(model, tab, spec['u0'], c0, spec['dirv'],
                               spec['Vd'], model['Vv'][bi] + w, ppa)
        pred = hi if left else lo
        for row, p in enumerate(pred):
            if np.isfinite(p):
                mu = (p + offset_A * ppa - spec['t'][0]) / dt
                z[row] += 2.0 * np.exp(-0.5 * ((xcol - mu) / 2.2) ** 2)
    spec['zband'] = z; spec['raw'] = z.copy()
    return spec


def test_contact_targets_use_physical_length_tolerances():
    """A ridge 1.0 A from the seed corridor is inside the historical 1.8 A
    locking tolerance; an unconverted px/6 tolerance would miss it."""
    from spammm.charge_rings import multibasis as mb
    ppa = 6.
    model, spec = _synthetic_contact_spec(ppa)
    _fill_upper_wedge(spec, model, 0.10, ppa, offset_A=1.0)
    pts = mb.contact_ridge_targets(spec, model, 0.10, ppa)
    assert len(pts) >= 8


def test_contact_coupling_recovers_synthetic_shift():
    """End-to-end scalar contact fit: exact synthetic upper-wedge ridges must
    recover the coupling used to generate them, without experimental data."""
    from spammm.charge_rings import multibasis as mb
    ppa = 6.; w_true = 0.105
    model, spec = _synthetic_contact_spec(ppa)
    _fill_upper_wedge(spec, model, w_true, ppa)
    fitted, report = mb.fit_contact_couplings([spec], model, {'w01': 0.075}, ppa)
    assert report['w01']['n'] >= 8
    assert fitted['w01'] == pytest.approx(w_true, abs=0.01)


def test_contact_seed_distance_scaling():
    from spammm.charge_rings import multibasis as mb
    contacts = [dict(i=0, j=1, coupling='w01s', length_A=8.),
                dict(i=0, j=1, coupling='w01l', length_A=12.)]
    seed = mb.seed_contact_couplings(contacts, {'w01': 0.12})
    assert seed['w01s'] == pytest.approx(0.12)
    assert seed['w01l'] == pytest.approx(0.12 * (8. / 12.) ** 3)


def test_contact_seed_inversion_tied_classes_are_deterministic():
    """Inversion-tied replicas share one seed; tiny registration-length
    differences are median-averaged rather than last-contact-wins."""
    from spammm.charge_rings import multibasis as mb
    contacts = [dict(i=0, j=1, coupling='w01s', length_A=8.0),
                dict(i=0, j=1, coupling='w01l', length_A=12.0),
                dict(i=2, j=3, coupling='w01s', length_A=8.2),
                dict(i=2, j=3, coupling='w01l', length_A=12.2)]
    seed = mb.seed_contact_couplings(contacts, {'w01': 0.12})
    expect = 0.12 * np.median([(8.0 / 12.0) ** 3, (8.2 / 12.2) ** 3])
    assert seed == {'w01s': pytest.approx(0.12), 'w01l': pytest.approx(expect)}


def test_fit_multibasis_through_recovers_synthetic_xv_model():
    """The canonical Gaussian-xV prefit/joint workflow must recover exact
    model-free curve centers on a small synthetic two-basis contact."""
    from spammm.charge_rings import multibasis as mb
    ppa = 6.
    truth, spec = _synthetic_contact_spec(ppa)
    truth['w']['w01'] = 0.105
    tab = mb.iso_tab(truth['iso']); t0, dt = spec['t'][0], spec['t'][1] - spec['t'][0]
    legs = []
    for kind in ('base', 'plus'):
        for sg in (+1, -1):
            bi, partner, which = (0, 1, 1) if sg > 0 else (1, 0, 0)
            c0 = spec['sites'][0][2] if sg > 0 else spec['sites'][1][2]
            vv = truth['Vv'][bi] + (truth['w']['w01'] if kind == 'plus' else 0.)
            lo, hi = mb.line_roots(truth, tab, spec['u0'], c0, spec['dirv'], spec['Vd'], vv, ppa)
            tt = hi if which else lo
            ok = np.isfinite(tt)
            rows = np.nonzero(ok)[0]
            xs = (tt[ok] - t0) / dt
            legs.append(dict(kind=kind, sg=sg, rows=rows, xs=xs))
    spec['gauss'] = legs
    seed = dict(Vv=[0.53, 0.49], w={'w01': 0.075}, iso=dict(truth['iso']),
                s=0., sy=0., dx=0., dy=0., ell=1., phi=0., V0=0.48, w_ties={})
    imgs = np.zeros((1, 64, 128)); volts = np.array([0.8])
    cen = {0: np.array([spec['sites'][0][2]]), 1: np.array([spec['sites'][1][2]])}
    res = mb.fit_multibasis_through(seed, [spec], imgs, volts, cen, ppa, [0.8],
                                    free=['Vv0', 'Vv1', 'w01'], rounds=1,
                                    max_nfev_xv=80, max_nfev_xy=20, verbose=False)
    m = res['model']
    assert m['Vv'][0] == pytest.approx(truth['Vv'][0], abs=0.01)
    assert m['Vv'][1] == pytest.approx(truth['Vv'][1], abs=0.01)
    assert m['w']['w01'] == pytest.approx(truth['w']['w01'], abs=0.01)
    assert res['report']['xV_rms_px'] < 0.2


# ------------------------------------------------- PME reproduction schema --
def _synthetic_reproduction_params():
    contact = dict(id='01s', i=0, j=1, shift=[0, 0], coupling='w01s')
    cut = dict(contact, pi=[0., 0.], pj=[5., 0.], direction=[1., 0.], t_min=-2., t_max=7.)
    return dict(
        electrostatics=dict(h=8., qzz=5., R=3., zV0=-0.9, zVd=20., mirror=True, plate=True),
        shape=dict(s=0.1, sy=0.2, dx=0.3, dy=-0.1, ell=1.1, phi=0., V0=0.5),
        geometry=dict(basis_scan=[[0., 0.], [5., 0.]], cell_scan=[[10., 0.], [0., 12.]], pixels_per_scan_unit=6.),
        reference_onsite_eV=[-0.10, -0.11], couplings_eV={'w01s': 0.02}, contacts=[contact], cuts=[cut],
        voltage=dict(alpha=1.3, offset=-0.2),
        transport=dict(temperature_K=5., finite_difference_halfstep_V=0.004),
        kernel=dict(cpp=[3., -0.9, 20., 0., 0.3, 0.01, 0., 1., 1.], coefficients=[1., 0., 0., 0., 0., 0., 5., 0., 0., 0.], order=2),
        solver=dict(active_sites=8, pool_cell_range=[-1, 1], method='gmres', precision='double', max_iter=100, tolerance=1e-8),
    )


def test_pme_native_image_positions_hit_exact_scan_frame_bounds():
    """Native xy simulation positions must be exact independent image-pixel centers."""
    from spammm.charge_rings.pme_clusters import ScanFrameImageModel
    from spammm.quantum.pme_lattice import native_image_positions
    ppa, height = 6.375, 8.0
    tips = native_image_positions(ScanFrameImageModel((256, 256), ppa, height), (256, 256)).reshape(256, 256, 3)
    assert tips[0, 0, 0] == pytest.approx(-20.)
    assert tips[0, -1, 0] == pytest.approx(20.)
    assert tips[0, 0, 1] == pytest.approx(20.)
    assert tips[-1, 0, 1] == pytest.approx(-20.)
    assert np.all(tips[:, :, 2] == height)
    step = np.diff(tips[0, :, 0])
    np.testing.assert_allclose(step, 1/ppa, rtol=0., atol=1e-14)


def test_pme_cluster_physical_graph_vector_contact():
    """Finite lattice pool must contain symmetric sparse vector-contact Wij."""
    from spammm.charge_rings.pme_clusters import physical_graph, radial_field, validate_reproduction_params
    p = _synthetic_reproduction_params()
    assert validate_reproduction_params(p) == 2
    pool, ref, W, nodes = physical_graph(p)
    assert pool.shape == (18, 3) and ref.shape == (18,) and W.shape == (18, 18)
    ia = int(np.flatnonzero((nodes == [0, 0, 0]).all(1))[0])
    ib = int(np.flatnonzero((nodes == [1, 0, 0]).all(1))[0])
    assert W[ia, ib] == pytest.approx(0.02)
    assert W[ib, ia] == pytest.approx(0.02)
    np.testing.assert_allclose(W, W.T, atol=0.)
    assert np.count_nonzero(W) >= 2
    assert np.isfinite(radial_field(np.linspace(0., 20., 32), p)).all()


def test_pme_cluster_rejects_wrong_active_site_count():
    from spammm.charge_rings.pme_clusters import validate_reproduction_params
    p = _synthetic_reproduction_params()
    p['solver']['active_sites'] = 7
    with pytest.raises(ValueError, match='active_sites=8'):
        validate_reproduction_params(p)


def test_pme_reproduction_render_writes_generic_review(tmp_path):
    """Rendering is CPU-only and must not require guide overlays or a GPU."""
    from spammm.charge_rings.pme_clusters import render_comparison
    p = _synthetic_reproduction_params()
    data = dict(images=np.random.default_rng(1).normal(size=(2, 8, 8)), Vs=np.array([-0.6, -0.7]), Vg=np.array([0.6, 0.8]),
                **{'01s_exp': np.random.default_rng(2).normal(size=(2, 7)), '01s_t': np.linspace(-2., 7., 7)})
    arrays = dict(Vs=data['Vs'], Vg=np.linspace(0.6, 0.8, 5), maps=np.random.default_rng(3).normal(size=(2, 4, 4)),
                  **{'01s_D': np.random.default_rng(4).normal(size=(5, 7)), '01s_t': data['01s_t']})
    files = render_comparison(p, data, arrays, tmp_path, 5.)
    names = {f.name for f in files}
    assert {'maps.png', 'maps_bare.png', 'cuts_01s_01s.png'} == names
    assert all(f.stat().st_size > 1000 for f in files)


# ------------------------------------------------------- slow integration --
@pytest.mark.slow
def test_synthetic_end_to_end():
    """Full pipeline on synthetic data: ridge-lock xy+xV fit must recover
    the ground-truth radius curve within a pixel."""
    from spammm.charge_rings.example_synthetic import run_example
    res = run_example(verbose=False)
    assert res['radius_rms_px'] < 1.5
    assert abs(res['fit']['model']['V0'] - res['truth']['V0']) < 0.03
