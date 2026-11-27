"""Joint xy+xV ridge-lock fit — the core charge-ring fitting method.

Pure API extracted from the experiment drivers. No dataset names, no
file paths, no CLI defaults: inputs are arrays + dicts, output is a
result dict. The caller loads data and (optionally) renders review
figures with fit_review.py.

Method (see arcs.py for the locking primitives):

- xy: each exclusive-arc support sample locks onto the measured ridge
  peak along the contour normal (arc-consistent locker: nearest peak
  above SNR floor, ambiguity veto, per-arc median corridor, cross-arc
  one-to-one dedup). Model parameters minimise the signed normal
  distance from the same-site same-copy contour to the locked target
  (elastic springs). ICP rounds: support / normals / targets are
  rebuilt at the current model each round.
- xV/yV/diagonal cuts: steered matched-filter ridge response + per-arm
  continuity tracking (matched_map + track_map) lock each model arm to
  its ridge on the tilted cut band over the full voltage span,
  one-to-one per direction family (resolve_conflicts). The band is
  frozen per ICP round; the candidate model is re-expressed on it via
  model_chord(sampling_d=d_ref) — constrains drift/shape beyond the xy
  bias range.
- environment copies: vertex shifts wx/wy/wd enter through
  env_shifts_V; the +wd copy (env 4), when active, is masked to the
  diagonal junctions not claimed by the +wx/+wy-conditioned copies.

Hyperparameter defaults (BND, prior scales) are algorithmic constants,
not experiment values — override freely via `bounds`/`priors`.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares

from .surface import (env_shifts_V, ring_xy, inside_xy, xy_zimg,
                      cut_spec, cut_centers, lattice_grid, nbr_groups,
                      ENV_COLS)
from .ridges import matched_map, track_map, arm_theta_deg, resolve_conflicts
from .guide_curves import cut_band, model_chord
from .arcs import support_masks, ellipse_normals, lock_ridge_targets_arc, arc_ids

ALL_PARAMS = ['A', 'kc', 'ell', 'phi', 'dx', 'dy', 's', 'sy',
              'wx', 'wy', 'wd', 'V0']
BND = dict(A=15., kc=6., ell=.1, phi=8., dx=4., dy=4., s=8., sy=8.,
           wx=20., wy=40., wd=120., V0=.05)          # +- box around the seed
PRIORS = dict(dx=2., dy=2., s=6., sy=6., wx=15., wy=30.)  # weak seed anchor
W_ANG = 10   # angle window around a sample's own index for point-to-curve snap
COLS = {ie: ENV_COLS[ie] for ie in (0, 1, 2, 4)}


def wd_auto(wx, wy):
    """Attractive diagonal hypothesis: +wd shift = -|wx-wy| [mV]
    (always advanced). A heuristic convenience — callers may instead
    measure wd or fit it ('wd' in free)."""
    return -abs(wx - wy)


def xy_support(d, e, biases, cen, nb, iso, ppa, family, shape, ies,
               nth=73, exclusive_gap=2.5, excl_against=None):
    """Exclusive-arc support samples at model (d, e) for every bias.

    Returns {V: (P, N, E, S, K, A)} — sample points, outward normals,
    env-copy index, site index, angle index, arc id. Pure function of
    the model: no image data touched here."""
    H, W = shape
    sh = env_shifts_V(e['wx'], e['wy'], e.get('wd', 0.), d['dV'])
    out = {}
    for V in biases:
        def r0(ie):                              # test-ellipse radius [px]
            u = V - d['V0'] - sh[ie]
            return np.sqrt(max(0., d['A']**2 * u + (d['kc'] * u)**2))
        rings = {ie: ring_xy(V, sh[ie], cen, d, iso, ppa, family, nth)
                 for ie in ies}
        inside = {ie: inside_xy(rings[ie], V - d['V0'], r0(ie), cen, d)
                  for ie in ies}
        masks = support_masks(rings, inside, nb, (W, H),
                              xgap=exclusive_gap, excl_against=excl_against)
        if 4 in masks:
            # +wd is attractive => larger/advanced ring: its same-env
            # vesica over-extends. Realized only where the x/y-conditioned
            # copies have NOT taken over (diagonal junctions).
            v4, e4 = masks[4]
            for je, gk in ((1, 'x'), (2, 'y')):
                r = r0(je)
                if r > 0:
                    inb = inside_xy(rings[4], V - d['V0'], r, cen, d)
                    v4 &= ~(inb & nb[gk][:, None, :]).any(-1)
            masks[4] = (v4, e4 & v4)
        c_all = cen + np.array([d['dx'], d['dy']]) \
            + (V - d['V0']) * np.array([d['s'], d['sy']])
        P, N, E, S, K, A = [], [], [], [], [], []
        for ie, pts in rings.items():
            valid, excl = masks[ie]
            ii, kk, aid = arc_ids(valid & ~excl)
            if not len(ii):
                continue
            p = pts[ii, kk]
            n = ellipse_normals(p, c_all[ii], d['ell'], d['phi'])
            P.append(p); N.append(n)
            E.append(np.full(len(p), ie)); S.append(ii); K.append(kk)
            A.append(aid + ie * 10000)
        if P:
            out[V] = (np.concatenate(P), np.concatenate(N),
                      np.concatenate(E), np.concatenate(S),
                      np.concatenate(K), np.concatenate(A))
    return out


def lock_xy(support, zimg, lock_half=7., verbose=False, round_tag=''):
    """Lock support samples to measured ridge peaks. zimg: {V: hipassed
    image}. Returns {V: (P,N,E,S,K,T,G)} with targets T and good flags."""
    data = {}
    for V, (P, N, E, S, K, A) in support.items():
        T, G, _ = lock_ridge_targets_arc(P, N, zimg[V], A, half=lock_half)
        data[V] = (P, N, E, S, K, T, G)
        if verbose:
            med = np.median(abs(((T - P)[G] * N[G]).sum(1))) if G.any() else float('nan')
            print(f'{round_tag}  {V:.3f} V: locked {G.sum()}/{len(G)} samples, '
                  f'median |resid|={med:.2f} px', flush=True)
    return data


def cut_support(d, e, cut_defs, imgs, volts, px, py, origin, grid,
                iso, ppa, family, cut_corr=6., cut_search=8.):
    """Per ICP round: extract each cut's tilted band at the CURRENT
    geometry, steer ridge responses by the predicted arm tangents, and
    lock every arm onto its ridge (track_map). Returns {name: dict}.
    The band is frozen for the round; residual eval re-expresses the
    candidate model on it via model_chord(sampling_d=d_ref).

    cut_defs: {name: dict(kind='xV'|'yV'|'d1'|'d2', base=<px>, off=<px>,
    env_on=[env indices])} — all explicit, caller-chosen."""
    sh = env_shifts_V(e['wx'], e['wy'], e.get('wd', 0.), d['dV'])
    dxy = np.array([d['dx'], d['dy']])
    dVds = float(np.median(np.diff(volts)))
    out = {}
    for name, c in cut_defs.items():
        spec = cut_spec(c['kind'], c['base'], c.get('off', 0.), dxy, px, py, origin)
        centers = cut_centers(np.array(spec['anchor']), np.array(spec['nv']),
                              grid, dxy, 50)
        xs, raw = cut_band(imgs, volts, spec, d, hw=2, tilted=True)
        arms = []                                   # (ie, j, sg, pred, theta)
        for ie in c['env_on']:
            mid, half = model_chord(spec, volts, sh[ie], centers, d,
                                    iso, ppa, family, dxy, tilted=True)
            for sg in (+1, -1):
                for j in range(len(mid)):
                    p = mid[j] + sg * half[j]
                    th = arm_theta_deg(np.gradient(p, volts), dVds)
                    arms.append((ie, j, sg, p, th))
        resps = {}
        for sg in (+1, -1):
            pa = np.array([q[3] for q in arms if q[2] == sg])
            ta = np.array([q[4] for q in arms if q[2] == sg])
            resps[sg] = matched_map(raw, pa, ta, win=cut_corr + cut_search)
        obs = []
        for sg in (+1, -1):
            fam = [(ie, j, p) for ie, j, s2, p, _ in arms if s2 == sg]
            resp, _, noise = resps[sg]
            tracks = [track_map(resp, noise, p, corr=cut_corr, snr=3.,
                                search=cut_search, min_run=4)
                      for _, _, p in fam]
            # one ridge = one arm (within a direction family): when two
            # arms claim the same peak keep the closer prediction, so a
            # copy cannot collapse onto another copy's ridge
            for (ie, j, _), t in zip(fam, resolve_conflicts(tracks, tol=2.)):
                rows, xs, snr = t['rows'], t['xs'], t['snr']
                # branch partition at the jump/crossing voltage: the base arm
                # physically exists only below the jump, the Coulomb-shifted
                # copies only above it — neither may lock on the other's side
                vj = c.get('vjump')
                if vj is not None and len(rows):
                    keep = volts[rows] < vj if ie == 0 else volts[rows] >= vj
                    rows, xs, snr = rows[keep], xs[keep], snr[keep]
                # upper validity limit: above vjump+vspan the junction
                # outgrows the single-shift model and must stay excluded
                vs = c.get('vspan')
                if vs is not None and vj is not None and ie != 0 and len(rows):
                    keep = volts[rows] <= vj + vs
                    rows, xs, snr = rows[keep], xs[keep], snr[keep]
                if len(rows) < 4:
                    rows, xs, snr = rows[:0], xs[:0], snr[:0]
                obs.append(dict(ie=ie, j=j, sg=sg, rows=rows, xs=xs, snr=snr))
        out[name] = dict(spec=spec, centers=centers, raw=raw, xs=xs,
                         d_ref=dict(d), obs=obs, env_on=c['env_on'],
                         nlocked=int(sum(len(o['rows']) for o in obs)))
    return out


def make_dictd(free, d0, env):
    """Parameter-vector <-> (model dict, env dict) mapping. wx/wy/wd live
    in env, everything else in the model dict."""
    def dictd(x):
        d = dict(d0); e = dict(env)
        for k, v in zip(free, x):
            if k in ('wx', 'wy', 'wd'):
                e[k] = float(v)
            else:
                d[k] = float(v)
        return d, e
    return dictd


def fit_ridgelock(imgs, volts, cen, cell, d0, iso, family, env, ppa,
                  biases=None, cut_defs=None, free=None, priors=None,
                  bounds=None, ies=None, excl_against=None,
                  exclusive_gap=2.5, nth=73, lock_half=7.,
                  cut_corr=6., cut_search=8., cut_weight=2., boost=None,
                  rounds=4, max_nfev=400, verbose=True):
    """Joint xy+xV ridge-lock fit. Pure API — no files, no registries.

    imgs    (nV,H,W) bias stack; volts (nV,) ascending bias labels [V]
    cen     (nsites,2) ring-centre pixels (e.g. sites_px on a registered
            geometry); cell (2,2) lattice cell [A] for lattice_grid
    d0      seed model dict (parabola+cone or iso family keys: A, kc,
            ell, phi, dx, dy, s, sy, V0, dV, ...)
    iso     iso-parameter dict for family 'iso' (else ignored/None)
    family  'parabola+cone' | 'iso' | ... (ring_xy families)
    env     dict with wx, wy [mV] and optionally wd [mV]; if wd is
            present the +wd copy (env 4) joins the xy support
    ppa     pixels per angstrom

    biases  xy bias values to fit (default: all voltages in range —
            PASS EXPLICITLY for real data; the xy range should not span
            the whole xV range)
    cut_defs  {name: dict(kind, base, off, env_on)} — explicit xV/yV/d1/d2
            cut specifications; None or {} disables the cut springs
    free    parameter keys to fit (subset of ALL_PARAMS; default all)
    priors  {key: width} weak seed anchoring; missing/0 disables per key
    bounds  {key: +-box half-width around the seed} (defaults in BND)
    ies     env copies in the xy support (default 0,1,2 + 4 if wd active)
    boost   (cut_name, env, vmin, mult) extra weight on one arm family
    rounds  ICP rounds (support/targets rebuilt per round)

    Returns dict(fit=<fitted free params>, model=<full model dict>,
    env=<fitted env>, history=<per-round free params>, report=<settings
    + convergence info>, nlocked_xy=<per round per bias counts>,
    nlocked_cuts=<per round per cut counts>).
    """
    imgs = np.asarray(imgs); volts = np.asarray(volts, dtype=float)
    H, W = imgs.shape[1:]
    cen = np.asarray(cen, dtype=float)
    lrows, _, px, py, origin, grid = lattice_grid(cen, (H, W), np.array(cell), ppa)
    nb = nbr_groups(cen, px, py)

    env = dict(env)
    wd_active = env.get('wd') is not None
    if ies is None:
        ies = [0, 1, 2] + ([4] if wd_active else [])
    if biases is None:
        biases = sorted(set(float(v) for v in volts))
    biases = sorted(set(float(v) for v in biases))
    iV_ok = [i for i in range(len(volts))]
    vavail = np.array([volts[i] for i in iV_ok])
    biases = [float(vavail[np.argmin(abs(vavail - v))]) for v in biases]
    biases = sorted(set(biases))
    if verbose:
        print('xy biases:', np.round(biases, 3), flush=True)

    zimg = {V: gaussian_filter(np.clip(xy_zimg(imgs[np.argmin(abs(volts - V))]), -5., 5.), .8)
            for V in biases}

    free = list(free) if free else list(ALL_PARAMS)
    assert set(free) <= set(ALL_PARAMS), f'free keys must be subset of {ALL_PARAMS}'
    pri = dict(PRIORS); pri.update(priors or {})
    bnd = dict(BND); bnd.update(bounds or {})
    dictd = make_dictd(free, d0, env)
    denv = dict(env)
    seed_vec = np.array([d0.get(k, denv.get(k)) for k in free], dtype=float)
    LO = seed_vec - np.array([bnd[k] for k in free])
    HI = seed_vec + np.array([bnd[k] for k in free])
    cut_defs = cut_defs or {}

    def residuals(x, data, cuts_data):
        d, e = dictd(x)
        sh = env_shifts_V(e['wx'], e['wy'], e.get('wd', 0.), d['dV'])
        r = []
        dk = np.arange(-W_ANG, W_ANG + 1)
        for V, (P, N, E, S, K, T, G) in data.items():
            if not P.size:
                continue
            rings = {ie: ring_xy(V, sh[ie], cen, d, iso, ppa, family, nth)
                     for ie in ies}
            for ie in ies:
                sel = np.nonzero((E == ie) & G)[0]
                if not len(sel):
                    continue
                seg = rings[ie][S[sel]]                                       # (n,nth,2)
                idx = (K[sel][:, None] + dk) % nth                            # (n,2w+1)
                seg = np.take_along_axis(np.nan_to_num(seg, nan=1e9),
                                         idx[:, :, None], axis=1)             # (n,2w+1,2)
                j = np.argmin(((seg - T[sel][:, None, :])**2).sum(-1), 1)
                mp = seg[np.arange(len(sel)), j]
                r.append(((mp - T[sel]) * N[sel]).sum(1))
        for name, cd in cuts_data.items():
            spec = cd['spec']; centers = cd['centers']
            dxy = np.array([d['dx'], d['dy']])
            for ie in cd['env_on']:
                mid, half = model_chord(spec, volts, sh[ie], centers, d,
                                        iso, ppa, family, dxy, tilted=True,
                                        sampling_d=cd['d_ref'])
                for o in cd['obs']:
                    if o['ie'] != ie or not len(o['rows']):
                        continue
                    pred = mid[o['j']] + o['sg'] * half[o['j']]
                    w = cut_weight
                    if boost and name == boost[0] and ie == boost[1]:
                        w = np.where(volts[o['rows']] >= boost[2],
                                     cut_weight * boost[3], cut_weight)
                    rr = (pred[o['rows']] - o['xs']) * w
                    # no-intersection candidates (ring un-opened/unreached at
                    # a locked row) must not vanish (nan=0 rewards losing the
                    # ring) nor poison the solve — flat penalty keeps finite
                    # pressure; the next ICP round re-locks anyway
                    r.append(np.where(np.isfinite(rr), rr, 5. * w))
        prior = np.array([(x[i] - seed_vec[i]) / pri.get(free[i], 0)
                          for i in range(len(free)) if pri.get(free[i], 0)])
        if prior.size:
            r.append(prior)
        return np.concatenate(r) if r else np.zeros(1)

    x = seed_vec.copy()
    history = []
    lock_log = []
    for rnd in range(rounds):
        sup = xy_support(*dictd(x), biases, cen, nb, iso, ppa, family,
                         (H, W), ies, nth=nth, exclusive_gap=exclusive_gap,
                         excl_against=excl_against)
        data = lock_xy(sup, zimg, lock_half=lock_half, verbose=verbose,
                       round_tag=f'round {rnd}')
        dc, ec = dictd(x)
        cdata = cut_support(dc, ec, cut_defs, imgs, volts, px, py, origin,
                            grid, iso, ppa, family, cut_corr=cut_corr,
                            cut_search=cut_search) if cut_defs else {}
        if verbose:
            for name, cd in cdata.items():
                print(f'round {rnd}  {name}: locked {cd["nlocked"]} arm points', flush=True)
        lock_log.append(dict(xy={float(V): int(G.sum()) for V, (_, _, _, _, _, _, G) in data.items()},
                             cuts={name: cd['nlocked'] for name, cd in cdata.items()}))
        res = least_squares(lambda q: residuals(q, data, cdata), x,
                            bounds=(LO, HI), method='trf', x_scale='jac',
                            max_nfev=max_nfev, loss='soft_l1', f_scale=1.5)
        x = res.x
        row = dict(zip(free, x)); history.append(row)
        if verbose:
            print('  fitted:', {k: round(float(v), 4) for k, v in row.items()}, flush=True)

    dfit, efit = dictd(x)
    report = dict(model=family, free=free,
                  seed={k: float(v) for k, v in zip(free, seed_vec)},
                  fit={k: float(v) for k, v in zip(free, x)},
                  biases=[float(v) for v in biases],
                  exclusive_gap=exclusive_gap, nth=nth,
                  excl_against=excl_against, priors=pri,
                  history=history, lock_log=lock_log,
                  cut_weight=cut_weight, boost=boost,
                  cut_corr=cut_corr, cut_search=cut_search,
                  status='ridge-lock multi-bias arc fit')
    return dict(fit={k: float(v) for k, v in zip(free, x)},
                model=dfit, env=efit, iso=iso, family=family,
                history=history, report=report)


def fit_to_json(result, geometry_sha256=None, parent=None, status=None):
    """Serialize a fit_ridgelock result in the canonical fit-JSON layout
    (model/ui/iso_parameters + provenance). Pure dict — caller writes it."""
    dfit, efit = result['model'], result['env']
    ui = dict(dfit)
    ui.update(wx=float(efit['wx']), wy=float(efit['wy']),
              wd=float(efit.get('wd', 0.)))
    out = dict(model=result['family'], ui=ui,
               iso_parameters=result['iso'],
               status=status or result['report']['status'],
               free=result['report']['free'],
               fit_result=result['fit'])
    if geometry_sha256:
        out['geometry_sha256'] = geometry_sha256
    if parent:
        out['parent'] = str(parent)
    return out
