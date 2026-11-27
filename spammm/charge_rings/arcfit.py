"""Alternating typed-arc assignment + implicit-surface refinement.

Implements the iterative scheme (arc-segment assignment <-> shared-surface
fit): ridge evidence is extracted per voltage row INDEPENDENTLY of the
model except for a matching corridor, each measured arm point receives a
typed identity (env copy x branch — base/wx/wy x forward/backward = 6
feature types), the assignment is then held fixed while a bounded robust
least-squares refines shared-surface parameters, and the loop repeats
with tightening corridors. The residual is the same implicit-surface
first-order distance used by twoarms (edge_resid = -G/(grad G.dv)):
points lie ON the implicit surface G(q,V;theta)=0, not at brightness
maxima.

wd copies are deliberately absent (FIT_ENVS has no diagonal term): no
dataset has a measured wd reference, so claiming wd arcs would be
unverifiable.

Everything reuses measure.ridge_filter / measure.ring_surface — the SAME
shared surface (chord_ellipse / radius_px / ellipse_M) the guide plots
draw, and obs are the twoarms 'edge' type consumed by twoarms.obs_resid.
"""
import numpy as np
from scipy.optimize import least_squares

from .twoarms import extract_arms, obs_resid
from .surface import ENV_IDX, band_cut, chord, hipass

FIT_ENVS = (0, 1, 2)                       # env_shifts_V idx: base, +wx, +wy
BODY_PARAMS = ('V0', 'A', 'kc', 's', 'sy', 'dx', 'dy', 'ell', 'phi')
ENV_PARAMS = ('wx', 'wy')                  # fitted in mV; wd excluded
# 'iso.<key>' entries in free modify the iso (multipole-field) radius
# profile — plate (zVd), mirror (zV0 -> H=h-2*zV0), tip geometry (h,qzz,R).
ISO_PARAMS = ('h', 'qzz', 'zV0', 'zVd', 'R')

# Default bounded window per param (seed-relative deltas unless a range) —
# the update must not jump across a neighbouring ridge, so bounds are tight.
PARAM_BOUNDS = dict(V0=(-.12, .12), A=(-40., 40.), kc=(0., 200.),
                    s=(-40., 40.), sy=(-40., 40.), dx=(-10., 10.), dy=(-10., 10.),
                    ell=(0.6, 1.4), phi=(-60., 60.),
                    wx=(-150., 150.), wy=(-150., 150.))
# iso params: absolute physical ranges (tip/mirror/plate distances in A).
ISO_BOUNDS = {'h': (5., 80.), 'qzz': (0., 2000.), 'zV0': (-25., -0.02),
              'zVd': (10., 800.), 'R': (0.05, 60.)}


def control_point_residuals(points, d, iso, family, ppa, env_mV):
    """Spatial residuals in pixels for fixed physical control-point targets.

    Each point stores point[2], site[2], V, env_idx, and optional sigma_px.
    Environment identities stay fixed; numerical subset shifts are recomputed.
    A cut point stores its actual image coordinates, never a moving cut index.
    """
    from .surface import (env_shifts_V, multipole_value_gradient,
                                             iso_bottom_metric, radius_px)
    if not points:
        return np.empty(0)
    shifts = env_shifts_V(env_mV['wx'], env_mV['wy'], env_mV['wd'], d['dV'])
    V = np.array([p['V'] for p in points])
    env = np.array([shifts[p['env_idx']] for p in points])
    q = (np.array([p['point'] for p in points])-np.array([p['site'] for p in points])
         - [d['dx'], d['dy']] - (V-d['V0'])[:, None]*[d['s'], d['sy']])
    if np.any(V <= 0) or not np.isfinite(np.r_[V,q.ravel(),env]).all():
        raise ValueError('control points require finite coordinates and positive voltages')
    if family == 'multipole':
        iso_bottom_metric(iso)
        f, grad = multipole_value_gradient(q/ppa, iso)
        f0 = multipole_value_gradient(np.zeros(2), iso)[0]
        # First-order normal distance, with a nonzero floor at the vertex.
        norm = np.maximum(np.linalg.norm(grad, axis=1), abs(f0)/iso['h']*1e-6)
        residual = (f-(d['V0']+env)/V*f0)/norm*ppa
    else:
        theta = np.deg2rad(d['phi'])
        c, s = np.cos(theta), np.sin(theta)
        local = q @ np.array([[c, -s], [s, c]])
        rho = np.sqrt(local[:, 0]**2 + (local[:, 1]/d['ell'])**2)
        grad = np.sqrt(local[:, 0]**2 + local[:, 1]**2/d['ell']**4)/np.maximum(rho, 1e-8)
        r = np.array([radius_px(np.array([v]), e, d, iso, ppa, family)[0] for v, e in zip(V, env)])
        residual = (rho-np.where(np.isfinite(r), r, 0.))/np.maximum(grad, 1e-6)
    sigmas = np.array([p.get('sigma_px', 1.) for p in points])
    if np.any(sigmas <= 0) or not np.isfinite(sigmas).all():
        raise ValueError('control point sigma_px must be positive and finite')
    return residual/sigmas


def project_control_points(points, d, iso, family, ppa, env_mV):
    """Project targets onto the shared contour by short spatial Newton steps.

    Intended for residual-line display, not as a replacement for the solver's
    observation targets. Returns NaN for absent rings or stationary gradients.
    """
    from .surface import env_shifts_V, radius_px, multipole_value_gradient
    shifts=env_shifts_V(env_mV['wx'],env_mV['wy'],env_mV['wd'],d['dV'])
    output=[]
    for p in points:
        V=p['V']; env=shifts[p['env_idx']]
        center=np.asarray(p['site'])+[d['dx'],d['dy']]+(V-d['V0'])*np.array([d['s'],d['sy']])
        q=np.array(p['point'],float)-center
        if V <= d['V0']+env:
            output.append([np.nan,np.nan]);continue
        if family != 'multipole':
            from .surface import ellipse_M
            r=radius_px(np.array([V]),env,d,iso,ppa,family)[0]
            if not np.isfinite(r):
                output.append([np.nan,np.nan]);continue
            M=ellipse_M(r,d['ell'],d['phi'])
        else:
            f0=multipole_value_gradient(np.zeros(2),iso)[0]
        for _ in range(12):
            if family=='multipole':
                val,grad=multipole_value_gradient(q/ppa,iso)
                F=val-(d['V0']+env)/V*f0;grad=grad/ppa
            else:
                F=q@M@q-1.;grad=2*M@q
            norm=grad@grad
            if norm<1e-30:
                q[:]=np.nan;break
            delta=F/norm*grad
            q-=delta
            if np.linalg.norm(delta)<1e-7:
                break
        output.append((center+q).tolist())
    return np.asarray(output)


def fit_control_points(points, d, iso, family, ppa, env_mV, free, bounds,
                       *, protect=(), max_nfev=120):
    """Fit fixed-label CPs through the shared model; GUI-independent.

    Free entries are model keys or iso.<key>. Protected points are additional
    finite-uncertainty anchors. Return new dictionaries and honest diagnostics.
    """
    if not points or not free:
        raise ValueError('add control points and select free parameters first')
    base_d, base_iso = dict(d), dict(qxx=0., qyy=0., qxy=0.)
    base_iso.update(iso)
    def unpack(x):
        dd, ii = dict(base_d), dict(base_iso)
        for key, value in zip(free, x):
            (ii if key.startswith('iso.') else dd)[key.split('.')[-1]] = float(value)
        return dd, ii
    x0 = np.array([(base_iso if k.startswith('iso.') else d)[k.split('.')[-1]] for k in free])
    lo, hi = np.array([bounds[k] for k in free]).T
    if np.any(x0 < lo) or np.any(x0 > hi):
        raise ValueError('current parameters are outside selected fit bounds')
    observations = list(points)+list(protect)
    def resid(x):
        dd, ii = unpack(x)
        return control_point_residuals(observations, dd, ii, family, ppa, env_mV)
    before = resid(x0)
    cost = lambda r: float(np.sum(2*(np.sqrt(1+r*r)-1)))
    # Physical trial tensors may be saddles. Fixed-size feasibility penalties
    # allow the bounded solver to return to the admissible region.
    def objective(x):
        try:
            return resid(x)
        except ValueError:
            return np.full(len(observations), 1e5)+np.linalg.norm((x-x0)/(hi-lo))
    start=x0.copy()
    initializer='current model'
    if family=='multipole' and list(free)==['iso.qxx','iso.qyy','iso.qxy'] and len(observations)>=3:
        from .surface import (iso_geom,multipole_coefficients,
            multipole_value_gradient,env_shifts_V)
        from .fields import fit_quadrupole_points
        V=np.array([p['V'] for p in observations])
        q=(np.array([p['point'] for p in observations])-np.array([p['site'] for p in observations])
           -[d['dx'],d['dy']]-(V-d['V0'])[:,None]*[d['s'],d['sy']])/ppa
        shifts=env_shifts_V(env_mV['wx'],env_mV['wy'],env_mV['wd'],d['dV'])
        f0=multipole_value_gradient(np.zeros(2),base_iso)[0]
        levels=np.array([(d['V0']+shifts[p['env_idx']])/p['V']*f0 for p in observations])
        grad=multipole_value_gradient(q,base_iso)[1]
        sigma=np.maximum(np.linalg.norm(grad,axis=1),abs(f0)/base_iso['h']*1e-6)/ppa
        sigma*=np.array([p.get('sigma_px',1.) for p in observations])
        h,H,_,R,P=iso_geom(base_iso)
        try:
            cs,linear_info=fit_quadrupole_points(q,levels,multipole_coefficients(base_iso),h,H,R,P,
                                                sigma=sigma,bounds=(lo,hi))
            candidate=cs[[4,5,9]]
            if cost(objective(candidate))<=cost(before):
                start=candidate;initializer='exact linear-Q fit, then spatial refinement'
            else:
                initializer='linear-Q proposal did not improve spatial cost; current model retained'
        except ValueError as exc:
            initializer=f'linear-Q proposal rejected: {exc}; spatial fit starts from current model'
    sol = least_squares(objective, start, bounds=(lo, hi), x_scale=np.maximum((hi-lo)/10, 1e-8),
                        loss='soft_l1', f_scale=1., max_nfev=max_nfev)
    dd, ii = unpack(sol.x)
    after = resid(sol.x)  # validate; do not accept an invalid final tensor
    if cost(after) > cost(before)+1e-8:
        raise ValueError('fit failed to improve the control-point objective')
    return dd, ii, dict(success=bool(sol.success), message=sol.message, nfev=int(sol.nfev),
                       rank=int(np.linalg.matrix_rank(sol.jac)), free=list(free),
                       bounds={k:list(bounds[k]) for k in free},
                       initializer=initializer,
                       rms_before=float(np.sqrt(np.mean(before[:len(points)]**2))),
                       rms_after=float(np.sqrt(np.mean(after[:len(points)]**2))),
                       residuals=after[:len(points)].tolist(),
                       protected_max=float(np.max(np.abs(after[len(points):]))) if protect else 0.)


def constrained_handle_step(handle_jacobian, protection_jacobian, delta, *, damping=1e-4):
    """Minimum-norm damped handle edit in the nullspace of exact protections.

    Jacobians act on scaled parameter coordinates. Caller must line-search,
    enforce bounds and correct finite-step nonlinear constraint errors.
    """
    from scipy.linalg import null_space
    Jh, Jc = np.asarray(handle_jacobian, float), np.asarray(protection_jacobian, float)
    N = np.eye(Jh.shape[1]) if Jc.size == 0 else null_space(Jc)
    if not N.shape[1]:
        raise ValueError('protected features leave no free edit direction')
    A = Jh@N
    rhs = np.asarray(delta, float)
    z = np.linalg.lstsq(np.vstack((A, np.sqrt(damping)*np.eye(N.shape[1]))),
                        np.r_[rhs, np.zeros(N.shape[1])], rcond=None)[0]
    step = N@z
    return step, dict(rank=int(np.linalg.matrix_rank(A)),
                      unreachable=float(np.linalg.norm(Jh@step-rhs)))


def _axis(spec):
    return 'x' if spec['kind'] == 'xV' else 'y'


def site_pos(xi, spec):
    """2D px position of a site `xi` along the cut."""
    return np.array([xi, spec['anchor'][1]]) if _axis(spec) == 'x' \
        else np.array([spec['anchor'][0], xi])


def extract_typed(hp, volts, spec, centers, d, iso, ppa, family, shifts,
                  ies=FIT_ENVS, win=15, umin=.08, th_lo=45, th_hi=85,
                  rel_thresh=.35):
    """Typed arm rows for every env copy: per (site,V,sg) the response
    argmax within +-win of the model arm, per copy separately, then an
    EXCLUSIVE claim — a measured position claimed by several copies goes
    to the copy whose model arm is nearer (order/conflict resolution;
    unmatched image ridges simply stay unclaimed).

    centers = (nc,2) site pixels (cut_centers output); only their
    projection on the cut is used.  -> (rows (n,5) = xi,V,sg,meas,ie)."""
    dv, anchor = spec['dv'], spec['anchor']
    cenv = centers @ dv
    rows = []
    for ie in ies:
        def arm_fn(V, xi, sg, ie=ie):
            m, h = chord(dv, anchor, np.array([V]), shifts[ie],
                         site_pos(xi, spec)[None], d, iso, ppa, family)
            return float(m[0, 0] + sg * h[0, 0])
        T, _ = extract_arms(hp, volts, arm_fn, list(cenv), win=int(round(win)), umin=umin,
                            th_lo=th_lo, th_hi=th_hi, rel_thresh=rel_thresh)
        for xi, V, em, ep in T:
            rows.append((xi, V, -1, em, ie))
            rows.append((xi, V, +1, ep, ie))
    if not rows:
        return np.zeros((0, 5)), np.zeros((0, 5))
    rows = np.asarray(rows)
    claim = {}
    for j, (xi, V, sg, m, ie) in enumerate(rows):
        mm, hh = chord(dv, anchor, np.array([V]), shifts[int(ie)],
                       site_pos(xi, spec)[None], d, iso, ppa, family)
        dist = abs(m - (mm[0, 0] + sg * hh[0, 0])) if np.isfinite(mm[0, 0]) else np.inf
        k = (xi, V, sg, round(m, 1))
        if k not in claim or dist < claim[k][0]:
            claim[k] = (dist, j)
    keep = np.array(sorted(v[1] for v in claim.values()))
    return rows[keep], rows


def typed_obs(rows, spec, shifts):
    """rows -> twoarms 'edge' obs (implicit-residual type) + 'env_idx'
    so env parameters can be refit by rebuilding env values per call."""
    dv, anchor = spec['dv'], spec['anchor']
    return [dict(kind='edge', site=site_pos(xi, spec), V=float(V), dir=int(sg),
                 meas=float(m), env=float(shifts[int(ie)]), env_idx=int(ie),
                 line=(dv, anchor))
            for xi, V, sg, m, ie in rows]


def anchor_obs(spec, d, iso, ppa, family, centers, volts, u_lo=0.06,
               u_hi=0.45, per_arm=2, env=0.):
    """Synthetic low-V 'edge' obs pinning the vertex branch: arm positions
    of the current model on the site nearest the cut centre, at voltages
    u in (u_lo, u_hi]. meas is precomputed from the SEED model, so these
    hold the low-energy shape fixed while e.g. iso plate/mirror params
    open the top — obs_resid then pulls the candidate surface onto the
    seed parabola at low V."""
    dv, anchor = spec['dv'], spec['anchor']
    cenv = centers @ dv
    xi = float(cenv[np.argmin(abs(cenv - float(np.median(cenv))))])
    site = site_pos(xi, spec)
    vs = volts[(volts > d['V0'] + env + u_lo) & (volts < d['V0'] + env + u_hi)]
    obs = []
    for V in vs:
        m, h = chord(dv, anchor, np.array([V]), env, site[None], d, iso,
                     ppa, family)
        if not np.isfinite(m[0, 0]):
            continue
        for sg in (-1, 1):
            for _ in range(per_arm):
                obs.append(dict(kind='edge', site=site, V=float(V), dir=sg,
                                meas=float(m[0, 0] + sg * h[0, 0]), env=env,
                                env_idx=0, line=(dv, anchor)))
    return obs


def arcfit_fit(obs, d, iso, family, ppa, shifts, free, bounds=None,
               vmin=None, vmax=None):
    """Bounded robust LSQ on implicit-surface residuals (obs_resid).
    free = body param names (BODY_PARAMS), 'wx'/'wy' (mV), and/or
    'iso.<key>' (ISO_PARAMS — plate/mirror/tip-field geometry; family
    must be 'iso' for them to matter).
    vmin/vmax restrict WHICH ARCS enter the residual — the physics
    staging (parabola A is identified by low-V arcs, the cone/plate kc
    by high-V arcs; fitting them jointly lets ellipticity or tilt soak
    up the difference).  -> (d_new, iso_new, shifts_new, info)."""
    if vmin is not None or vmax is not None:
        obs = [o for o in obs
               if (vmin is None or o['V'] >= vmin) and (vmax is None or o['V'] < vmax)]
    if not obs:
        return d, iso, list(shifts), dict(n_obs=0, rms=np.nan, active=[], cost=0.,
                                          status=-1, n_obs_total=0, rms_per_env={})
    free = tuple(free)
    q0, names, sh_names = [], [], []
    for k in free:
        if k in ENV_PARAMS:
            q0.append(shifts[ENV_IDX[k]] * 1000.); sh_names.append(k)
        elif k in BODY_PARAMS:
            q0.append(d[k])
        elif k.startswith('iso.') and k[4:] in ISO_PARAMS:
            q0.append(iso[k[4:]])
        else:
            raise ValueError(f'arcfit: unknown free param {k!r}')
        names.append(k)
    q0 = np.array(q0, float)
    lo = np.empty(len(names)); hi = np.empty(len(names))
    for i, k in enumerate(names):
        if k.startswith('iso.'):
            lo[i], hi[i] = ISO_BOUNDS[k[4:]]
            continue
        bl, bh = PARAM_BOUNDS[k]
        if k in ('ell', 'kc'):                          # absolute ranges
            lo[i], hi[i] = bl, bh
        else:                                           # seed-relative deltas
            lo[i], hi[i] = q0[i] + bl, q0[i] + bh
    if bounds is not None:                              # explicit (lo,hi) per name overrides
        for i, k in enumerate(names):
            if k in bounds:
                lo[i], hi[i] = bounds[k]

    def resid(q):
        dd = dict(d); ii = dict(iso)
        sh = list(shifts)
        for k, v in zip(names, q):
            if k in ENV_PARAMS:
                sh[ENV_IDX[k]] = v / 1000.
            elif k.startswith('iso.'):
                ii[k[4:]] = v
            else:
                dd[k] = v
        for o in obs:
            o['env'] = sh[o['env_idx']]
        return obs_resid(obs, dd, ii, family, ppa) * np.sqrt([o.get('weight', 1.) for o in obs])

    sol = least_squares(resid, q0, loss='soft_l1', f_scale=3., bounds=(lo, hi))
    dd, ii, sh = dict(d), dict(iso), list(shifts)
    for k, v in zip(names, sol.x):
        if k in ENV_PARAMS:
            sh[ENV_IDX[k]] = v / 1000.
        elif k.startswith('iso.'):
            ii[k[4:]] = v
        else:
            dd[k] = v
    res = resid(sol.x)
    kinds = np.array([o.get('env_idx', 0) for o in obs])
    info = dict(status=int(sol.status), cost=float(sol.cost), n_obs=len(obs),
                rms=float(np.sqrt(np.mean(res ** 2))),
                rms_per_env={int(ie): float(np.sqrt(np.mean(res[kinds == ie] ** 2)))
                             for ie in np.unique(kinds)},
                active=[names[i] for i in range(len(names))
                        if sol.x[i] <= lo[i] * (1 + 1e-6) or sol.x[i] >= hi[i] * (1 - 1e-6)])
    return dd, ii, sh, info


def arcfit(band, volts, spec, centers, d, iso, ppa, family, shifts,
           free=(('s', 'dx'), ('A', 'kc', 'ell')), bounds=None,
           wins=(20., 12., 8.), umin=.08, ies=FIT_ENVS, verbose=1,
           anchors=0):
    """The alternating loop on one cut band (nv,nx, raw intensities):
    extract typed arcs within +-win -> exclusive assignment -> joint fit
    -> recompute with the updated model -> next (tighter) corridor.
    wins is the corridor schedule; widening then narrowing is allowed.

    free = list of parameter GROUPS released SEQUENTIALLY each round
    (progressive release: e.g. (s,dx) pin arm midpoints first, then
    (A,kc,ell) the opening halfwidths — a flat release lets tilt and
    opening compensate each other into a wrong basin).
    -> (d, shifts, obs, history) — history has per-round obs counts,
    rms and assignment stability (fraction of claimed points whose
    (ie,sg) label matches the previous round's)."""
    hp = hipass(np.asarray(band, float))
    d_anchor = dict(d)                              # low-V branch pinned to the SEED
    if isinstance(free[0], str):                    # flat list -> one group
        free = (tuple(free),)
    hist, prev_key = [], None
    obs = []
    for win in wins:
        rows, allrows = extract_typed(hp, volts, spec, centers, d, iso, ppa,
                                      family, shifts, ies=ies, win=win, umin=umin)
        if not len(rows):
            hist.append(dict(win=win, n=0, note='no arcs extracted'))
            break
        obs = typed_obs(rows, spec, shifts)
        if anchors:                                 # pin the low-V branch to
            obs = obs + anchor_obs(spec, d_anchor, iso, ppa, 'parabola',  # the SEED parabola
                                   centers, volts, per_arm=anchors)
        key = set((round(r[0], 1), round(r[1], 4), int(r[2]), int(r[4]))
                  for r in rows)
        stab = (len(key & prev_key) / max(len(key | prev_key), 1)
                if prev_key is not None else None)
        infos = []
        for group in free:
            if isinstance(group, dict):             # {'params': (...), 'vmin':, 'vmax':}
                g, vmin, vmax = group['params'], group.get('vmin'), group.get('vmax')
            else:
                g, vmin, vmax = group, None, None
            d, iso, shifts, info = arcfit_fit(obs, d, iso, family, ppa, shifts,
                                              g, bounds, vmin=vmin, vmax=vmax)
            infos.append(info)
        info = infos[-1]
        hist.append(dict(win=win, n=len(rows), n_all=len(allrows),
                         stability=stab, groups=infos, **info))
        prev_key = key
        if verbose:
            print(f'   win={win:g}: {len(rows)} arcs (of {len(allrows)} claims), '
                  f'rms={info["rms"]:.2f} px, stab={f"{stab:.2f}" if stab is not None else "-"}, '
                  f'active={sorted(set(sum((i["active"] for i in infos), [])))}', flush=True)
    return d, iso, shifts, obs, hist, hp


def cut_band_straight(imgs, spec, hw=2):
    """Straight band (nv,nx) at the spec anchor — measured points are
    exactly anchor + m*dv on a fixed line (required by the edge obs)."""
    pos = int(round(float(spec['nv'] @ spec['anchor'])))
    return band_cut(imgs, pos, hw, spec['kind']), pos


def assign_detected_tracks(cuts, d, iso, ppa, family, shifts, corridor=10.):
    """Reassign a fixed detector pool to the current drawn curves.

    Each cut supplies its frozen extraction geometry, centers, candidate
    env_indices and points. Normal drift/register must remain fixed when
    fitting tilt-following measurements with this representation.
    """
    from .ridges import assign_nearest_curves
    from .guide_curves import model_chord
    obs = []
    for cut_name, cut in cuts.items():
        points = cut['points']
        volts = np.unique([p['V'] for p in points])
        spec = {k: (np.asarray(cut[k], float) if k in ('anchor', 'dv', 'nv') else cut[k])
                for k in ('kind', 'anchor', 'dv', 'nv')}
        centers = np.asarray(cut['centers'], float)
        if cut.get('lock_labels'):
            line = (spec['dv'], spec['anchor'], spec['nv']) if cut['tilted'] else (spec['dv'], spec['anchor'])
            for p in points:
                ie = p['env_idx']
                if ie < 0 or p.get('site') is None:
                    continue
                obs.append(dict(kind='edge', site=np.asarray(p['site']), V=p['V'], dir=p['dir'],
                                meas=p['x'], env=shifts[ie], env_idx=ie, line=line,
                                w=p.get('w', 0.), cut=cut_name))
            continue
        for sg in (-1, 1):
            pool = [p for p in points if p['dir'] == sg]
            rows = np.searchsorted(volts, [p['V'] for p in pool])
            preds, labels, sites = [], [], []
            for ie in cut['env_indices']:
                mid, half = model_chord(spec, volts, shifts[ie], centers, d, iso, ppa,
                                         family, np.array([d['dx'], d['dy']]), cut['tilted'])
                for j, curve in enumerate(mid + sg * half):
                    preds.append(curve); labels.append(ie); sites.append(centers[j])
            lab, cur = assign_nearest_curves(rows, [p['x'] for p in pool], preds, labels, tol=corridor)
            line = (spec['dv'], spec['anchor'], spec['nv']) if cut['tilted'] else (spec['dv'], spec['anchor'])
            for p, ie, j in zip(pool, lab, cur):
                if j < 0:
                    continue
                obs.append(dict(kind='edge', site=sites[j], V=p['V'], dir=sg,
                                meas=p['x'], env=shifts[ie], env_idx=int(ie),
                                line=line, w=p.get('w', 0.), cut=cut_name))
    return obs


def extract_xy_ridges(imgs, volts, biases, centers, d, iso, ppa, family,
                      corridor=8., nth=48):
    """Measured base-ring ridge points along normals of seed contours.

    Images and points stay fixed during optimization. Only use isolated
    low-bias rings; no synthetic anchors. Reject profile endpoints,
    weak peaks and image-border points.
    """
    from scipy.ndimage import map_coordinates
    from scipy.signal import find_peaks
    from .surface import ring_xy, xy_zimg
    obs = []
    offsets = np.linspace(-corridor, corridor, int(4 * corridor) + 1)
    phi = np.deg2rad(d['phi']); c, s = np.cos(phi), np.sin(phi)
    rot = np.array([[c, -s], [s, c]])
    for bias in biases:
        i = int(np.argmin(abs(volts - bias))); V = float(volts[i])
        z = xy_zimg(imgs[i]); H, W = z.shape
        rings = ring_xy(V, 0., centers, d, iso, ppa, family, nth=nth + 1)[:, :-1]
        center_v = centers + np.array([d['dx'], d['dy']]) + (V - d['V0']) * np.array([d['s'], d['sy']])
        for site, center, ring in zip(centers, center_v, rings):
            for q in ring:
                local = (q - center) @ rot
                normal = (local / np.array([1., d['ell'] ** 2])) @ rot.T
                normal /= np.linalg.norm(normal)
                samples = q + offsets[:, None] * normal
                if not ((samples[:, 0] >= 2).all() and (samples[:, 0] < W - 2).all()
                        and (samples[:, 1] >= 2).all() and (samples[:, 1] < H - 2).all()):
                    continue
                profile = map_coordinates(z, samples.T[::-1], order=1)
                peaks, _ = find_peaks(profile, prominence=.35)
                if not len(peaks):
                    continue
                best = peaks[np.argmax(profile[peaks])]
                if profile[best] < .7:
                    continue
                obs.append(dict(kind='xy', site=site, V=V, point=samples[best],
                                env=0., env_idx=0, cut='xy'))
    return obs


def arc_image_overlap(panels, xy_panels, d, iso, ppa, family, shifts, flank=4.):
    """Direct subpixel line/image contrast on fixed arc support.

    Each cut panel supplies z, volts, spec, centers and support tuples
    (site index, voltage row, environment index, direction). xy panels
    supply z, V, centers, fixed site/angle indices and nth; pairs
    (site, angle) mean env 0 and triples (site, angle, env) select a copy.
    Support never
    changes in the optimizer. Invalid/off-image samples retain a fixed
    -3 penalty instead of disappearing from the denominator. Independent
    direction/environment blocks are averaged equally within each view.
    Registration and normal drift must stay fixed for these frozen bands.
    """
    from scipy.ndimage import map_coordinates
    from .guide_curves import model_chord
    from .surface import ring_xy
    terms = {}
    def contrast(z, points, normals):
        H, W = z.shape
        inside = np.isfinite(points).all(1) & np.isfinite(normals).all(1)
        inside &= (points[:,0]>=0)&(points[:,0]<=W-1)&(points[:,1]>=0)&(points[:,1]<=H-1)
        score = np.full(len(points), -3.)
        if inside.any():
            q = points[inside]; n = normals[inside]
            center = map_coordinates(z, q[:,::-1].T, order=1, mode='constant', cval=-3.)
            left = map_coordinates(z, (q-flank*n)[:,::-1].T, order=1, mode='nearest')
            right = map_coordinates(z, (q+flank*n)[:,::-1].T, order=1, mode='nearest')
            score[inside] = center-.5*(left+right)
        return score
    for name,p in panels.items():
        blocks = []
        for ie in sorted({s[2] for s in p['support']}):
            mid,half = model_chord(p['spec'],p['volts'],shifts[ie],p['centers'],d,iso,ppa,family,
                                  np.array([d['dx'],d['dy']]),p['tilted'])
            for sg in (-1,1):
                support = [s for s in p['support'] if s[2]==ie and s[3]==sg]
                if not support:
                    continue
                j,r = np.asarray(support,int)[:,:2].T
                x = (mid+sg*half)[j,r]
                points = np.c_[x,r]
                # Spatial profile across the cut; voltage sampling is fixed.
                score = contrast(p['z'],points,np.tile([1.,0.],(len(points),1)))
                blocks.append(float(score.mean()))
        terms[name] = float(np.mean(blocks)) if blocks else -3.
    xy_scores=[]
    for p in xy_panels:
        # Two-tuples retain the original base-copy API; three-tuples select
        # an explicit conditioned copy. Average copies equally within a map.
        grouped = {}
        for item in p['support']:
            if len(item) == 2:
                j, k = item; ie = 0
            else:
                j, k, ie = item
            grouped.setdefault(int(ie), []).append((int(j), int(k)))
        copy_scores = []
        for ie, support in sorted(grouped.items()):
            ring = ring_xy(p['V'],shifts[ie],p['centers'],d,iso,ppa,family,nth=p['nth'])
            j,k=np.asarray(support,int).T
            points=ring[j,k]
            centers=p['centers'][j]+[d['dx'],d['dy']]+(p['V']-d['V0'])*np.array([d['s'],d['sy']])
            phi=np.deg2rad(d['phi']);c,s=np.cos(phi),np.sin(phi);rot=np.array([[c,-s],[s,c]])
            normals=((points-centers)@rot/np.array([1.,d['ell']**2]))@rot.T
            normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
            copy_scores.append(float(contrast(p['z'],points,normals).mean()))
        if copy_scores:
            xy_scores.append(float(np.mean(copy_scores)))
    if xy_scores:
        terms['xy']=float(np.mean(xy_scores))
    return terms


def optimize_image_overlap(objective, initial, bounds, starts=3, maxfev=350, seed=0,
                           callback=None):
    """Bounded Powell ascent with reproducible perturbed starts.

    The unchanged initial model is always a candidate. `objective(q)` is
    a scalar score to maximize; callbacks receive each completed start's
    best state and score for immediate review plots.
    """
    from scipy.optimize import minimize
    keys=tuple(bounds); lo=np.array([bounds[k][0] for k in keys]);hi=np.array([bounds[k][1] for k in keys])
    x0=np.array([initial[k] for k in keys]);rng=np.random.default_rng(seed)
    best=dict(initial);best_score=float(objective(best));history=[]
    for run in range(starts):
        x=x0 if run==0 else np.clip(x0+rng.normal(0,.15,len(x0))*(hi-lo),lo,hi)
        run_best=dict(best);run_score=best_score
        def loss(x):
            nonlocal run_best,run_score
            q=dict(initial,**dict(zip(keys,x)));score=float(objective(q))
            if not np.isfinite(score):
                raise ValueError('nonfinite image-overlap score')
            if score>run_score:
                run_best=q;run_score=score
            return -score
        sol=minimize(loss,x,method='Powell',bounds=list(zip(lo,hi)),
                     options=dict(maxfev=maxfev,xtol=1e-3,ftol=1e-4))
        if run_score>best_score:
            best,best_score=run_best,run_score
        history.append(dict(start=run,nfev=int(sol.nfev),success=bool(sol.success),message=str(sol.message),
                            score=best_score,params=dict(best)))
        if callback:
            callback(dict(best),best_score,history[-1])
    return best,best_score,history
