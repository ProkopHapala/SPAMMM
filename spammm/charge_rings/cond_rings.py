"""Conditional (split) charge rings + stationary-state analysis for PME models.

SHARED MODULE — canonical conventions live here and in
TUTORIAL_PME_model.md §8. All functions take the configured model object
`m` (LocalTipPME / LatticePME with .sites, .cell, .supercell, .W, .scale,
.geometry, .T, .solver, .field_kernel, .buffers, .configure) explicitly;
there are no module globals to set up. Plotting helpers take matplotlib
axes; file IO stays in the caller.

PHYSICS (canonical, do not invert):

Rings bound the POSITIVELY-CHARGED region — inside a ring the molecule
has LOST an electron (hole picture; confirmed by solver dominant
states). The transition of site i conditioned on the hole-occupation
h_j in {0,1} of its interacting neighbors is the iso-contour of the tip
electrostatic paraboloid f(r) (the same field the OpenCL kernel
evaluates) at level

    f(r) = (-E_ref + sum_j W_ij h_j) / (V * es_scale)

i.e. interactions shift the parabola VERTEX, not its shape:
V0(env) = (-E_ref + sum W_ij h_j) / (es_scale * f(0)), and
r(V) = sqrt((V - V0)/K) near the vertex.

    attractive W<0 (neighbor charged) -> V0 lower  -> LARGER ring at
        fixed V  =  ADVANCED
    repulsive  W>0                    -> V0 higher -> SMALLER ring     =
        RETARDED

Conditioning on ELECTRON occupation instead of hole occupation inverts
the direction — an earlier sign bug. Always verify: the dominant state
at a site's ring interior has that site's bit = 0.

PLAQUETTE CONSTRUCTION: with only the central 2x2 sites active (all
other sites treated as uncharged), each site has exactly 3 interacting
neighbors (+a, +b, +a+b diagonal) -> 2^3 = 8 binary environments per
ring. W values must be the model's actual m.W entries (eV -> meV for
labels); degeneracies (e.g. W_a + W_ab = 0 for the 10:5:-10 ratio)
collapse 8 envs onto fewer distinct contours — label all patterns.

STATIONARY-STATE QUANTITIES (from solve_pme8's out_probs, P per pixel):
    mixed weight : 1 - max_s P(s)          (NOT an entropy)
    total charge : <n_e> = sum_s P(s) * popcount(s)
    quad color   : hole-weighted blend of the 4 plaquette corner colors,
                   color = sum_i (h_i/sum h) C_i, h_i = 1 - <n_i>;
                   diagonal pairs distinguishable (s0+s3 vs s1+s2)
    blockade     : top-2 states' Hamming distance >= 2 means no
                   single-electron hop connects the dominant pair
                   (PME allows only single-site flips)

COORDINATES: scan grids here are x-major (flat index axis0=x, axis1=y)
in physical Angstrom; transpose arrays before imshow and use
aspect='equal'. Contours/guides are computed directly in Angstrom and
need no transform. Guide/contour evaluations use min-image PBC wrapping
through m.supercell — drawing one replica already tiles all images. GPU
stationary probabilities instead honor the model's tip_boundary: 'periodic'
uses the same nearest-image wrapping, while 'open' disables it for finite
plaquette calculations.

LINE CONVENTION for overlays: lw=0.25, alpha=0.3, solid;
white = advanced, black = retarded, gray = env-empty base. (On white
backgrounds use tab:blue/tab:red/black for readability.)

Typical usage::

    m = LocalTipPME(params); m.configure(params)
    P = stationary_probs(m, params, 2.2, xy)          # (n_pix, 256)
    mix, nbar, quad = derived_maps(P, plaq=(0,1,2,3))
    conditional_contours(ax, m, params, 2.2, XX, YY, pts)
    specs = cut_specs(m, xy, nS=220)                  # xV/yV/diagonal cuts
    Vvtx = vertex_voltage(m, params)                  # lowest env vertex
"""
import numpy as np
import pyopencl.array as ca


# ------------------------------------------------------------- field ---
def tip_field_f(m, p, dA, V):
    """Mirror-plate radial tip field f(r) — exact CPU copy of the OpenCL
    LocalTipPME kernel formula (monopole + image + Qzz + plate terms over
    the elliptic metric ss). dA = tip-site displacement [A], (n,2) or (2,).

    NOTE: es_Qzz_A2 is AXIALLY SYMMETRIC here (q*h^2*(ss+h^2)^(-5/2)
    depends only on ss) — do not zero it for a 'symmetric tip'. The real
    symmetry breakers are cx/cy (eccentric center + V-drift), ellipse_e/b,
    lateral multipoles and hop_p."""
    T = np.array(m.geometry['screen_transform_xy_to_image'], float)
    sc = m.scale
    t = V - 1.7
    cx = p['cx0'] + t * (p['cx1'] + t * p['cx2'])
    cy = p['cy0'] + t * (p['cy1'] + t * p['cy2'])
    X = (dA[..., 0] * T[0, 0] + dA[..., 1] * T[1, 0]) * sc - cx
    Y = (dA[..., 0] * T[0, 1] + dA[..., 1] * T[1, 1]) * sc - cy
    u = np.exp(p['ellipse_e']) * X
    v = p['ellipse_b'] * X + np.exp(-p['ellipse_e']) * Y
    ss = (u * u + v * v) / (sc * sc)
    h, q, hm = p['es_height_A'], p['es_Qzz_A2'], p['es_height_A'] - 2 * p['zV0']
    a, b = ss + h * h, ss + hm * hm
    return p['Rtip'] * (a ** -0.5 + q * h * h * a ** -2.5 - b ** -0.5 - q * hm * hm * b ** -2.5) \
        - p['zV0'] / (h + p['es_plate_A'] - p['zV0'])


def min_image(dA, supercell):
    """Wrap displacement to the nearest periodic image of `supercell` (2x2)."""
    return dA - np.rint(dA @ np.linalg.inv(supercell)) @ supercell


def symmetric_tip(p):
    """Copy of params with a maximally symmetric tip: keeps es_Qzz_A2
    (axially symmetric — sets radial profile, not shape), zeroes the true
    asymmetries: cx/cy drift, ellipse, lateral multipoles, hop_p."""
    q = dict(p)
    q.update(Qxx=0., Qxy=0., Qyy=0., Q_aniso=0.,
             hop_p_image_x=0., hop_p_image_y=0.,
             cx0=0., cx1=0., cx2=0., cy0=0., cy1=0., cy2=0.,
             ellipse_e=0., ellipse_b=0.)
    return q


# ------------------------------------------------- env / ring levels ---
def plaquette_partners(i, m):
    """The 3 forward-plaquette neighbors of site i (+a, +b, +a+b),
    resolved by displacement (min-image) -> [ja, jb, jab]."""
    cell, sc2 = m.cell, m.supercell
    sitepos = m.sites[:, :2]
    out = []
    for disp in [cell[0], cell[1], cell[0] + cell[1]]:
        d = min_image(sitepos - (sitepos[i] + disp), sc2)
        out.append(int(np.argmin(np.linalg.norm(d, axis=1))))
    return out


def env_shifts(i, m, partners=None):
    """Distinct environment energy shifts dW [eV] for site i over ALL
    binary occupation subsets of `partners` (default: every site with
    W_ij != 0). Plaquette model: partners = plaquette_partners(i, m)
    -> 8 patterns -> <=8 distinct values (degeneracies collapse)."""
    pj = partners if partners is not None else \
        [j for j in range(len(m.sites)) if m.W[i, j] != 0]
    return sorted(set(round(sum(m.W[i, j] for k, j in enumerate(pj) if (e >> k) & 1), 6)
                      for e in range(1 << len(pj))))


def env_shifts_labeled(i, m, partners, names=None):
    """{dW [eV]: [labels]} — every binary env pattern grouped by its
    (rounded) shift, degenerate envs sharing one entry. names[k] labels
    partner k (default '+a','+b','+ab')."""
    names = names or ['+a', '+b', '+ab']
    labs = {}
    for e in range(1 << len(partners)):
        occ = [names[k] for k in range(len(partners)) if (e >> k) & 1]
        dW = round(sum(m.W[i, j] for k, j in enumerate(partners) if (e >> k) & 1), 6)
        labs.setdefault(dW, []).append(''.join(occ) if occ else 'env empty')
    return labs


def contour_level(p, V, dW):
    """Iso-level of f(r) for env shift dW [eV] at bias V:
    f = (-E_ref + dW) / (V * es_scale).  Hole-charging convention."""
    return (-p['E_ref'] + dW) / (V * p['es_scale'])


def vertex_voltage(m, p, i=None, partners=None):
    """Lowest charging vertex over all envs (or of site `i` only):
    V0(env) = (-E_ref + dW) / (es_scale * f(0)).  The most advanced env
    nucleates first."""
    f0 = float(tip_field_f(m, p, np.zeros((1, 2)), 2.0)[0])
    if i is None:
        dWmin = min(min(env_shifts(k, m, partners if partners is None else partners)) for k in range(len(m.sites)))
    else:
        dWmin = min(env_shifts(i, m, partners))
    return (-p['E_ref'] + dWmin) / (p['es_scale'] * f0)


# ------------------------------------------------------- GPU solving ---
def stationary_probs(m, p, V, xy):
    """Stationary distribution P(xy,V) — (n_pix, 256) — via solve_pme8's
    out_probs. Mirrors LocalTipPME.current's buffer layout + kernel call.
    xy = physical positions (n,2) float32, x-major grid convention."""
    m.configure(p)
    s = m.solver
    n = len(xy); ns = len(m.sites)
    cfg = np.array([p['z_charge'], p['decay'], m.scale, p['lever_arm'] / (1000 * p['r1']), m.supercell[0, 0], m.supercell[1, 1],
                    *m.T.ravel(), *[p['r' + str(k)] for k in range(5)], *[p['cx' + str(k)] for k in range(3)],
                    *[p['cy' + str(k)] for k in range(3)], p['ellipse_e'], p['ellipse_b'],
                    p.get('hop_p_image_x', 0.), p.get('hop_p_image_y', 0.),
                    float(p.get('radial_mode') == 'mirror_plate'), p.get('es_height_A', 17.), p.get('es_Qzz_A2', 10.),
                    p.get('es_plate_A', 20.), p.get('zV0', -.9), p.get('Rtip', 3.), p.get('es_scale', 1.),
                    float(p.get('tip_boundary', 'periodic') != 'open')], np.float32)
    gamma = np.float32((p['GammaT'] / np.pi) ** 2)
    chunk = int(s.gmres_chunk_pixels) if s.stationary_method == 'gmres' else n
    mid = {'euler': 0, 'jacobi': 1, 'bicgstab': 2, 'gmres': 3}[s.stationary_method]
    dtype = np.float64 if s.stationary_precision == 'double' else np.float32
    P = np.empty((n, s.nStates), np.float32)
    for st in range(0, n, chunk):
        sl = slice(st, min(st + chunk, n)); nc = sl.stop - sl.start
        b = m.buffers.get(('p', nc))
        if b is None:
            alloc = lambda shape: ca.empty(s.queue, shape, np.float32)
            b = dict(xy=alloc((nc, 2)), v=alloc(nc), sites=alloc((ns, 4)), cfg=alloc(32), E=alloc((nc, ns)), T=alloc((nc, ns)), I=alloc(nc),
                     W=alloc((ns, ns)), leads=alloc(4), H=ca.zeros(s.queue, (ns, ns), np.float32),
                     Pr=ca.zeros(s.queue, (nc * s.nStates,), np.float32),
                     ws=ca.empty(s.queue, (nc * 129 * (256 + 128),), dtype))
            m.buffers[('p', nc)] = b
        for k2, val in [('xy', xy[sl]), ('v', np.full(nc, V, np.float32)), ('sites', m.sites), ('cfg', cfg), ('W', m.W), ('leads', s.lead_params)]:
            b[k2].set(np.ascontiguousarray(val, dtype=np.float32))
        m.field_kernel(s.queue, (nc,), None, np.int32(nc), np.int32(ns), b['xy'].data, b['v'].data, b['sites'].data, b['cfg'].data, b['E'].data, b['T'].data)
        s.krn_solve_pme8(s.queue, (nc * s.nStates,), (s.nStates,), np.int32(nc), np.int32(ns), np.int32(s.nStates), b['E'].data, b['T'].data, b['v'].data,
                         b['leads'].data, b['H'].data, b['W'].data, np.float32(0), gamma, gamma, b['I'].data, b['Pr'].data, None,
                         np.int32(s.max_iter), np.float32(s.tol), np.int32(mid), b['ws'].data)
        P[sl] = b['Pr'].get().reshape(nc, s.nStates)
    return P


# ------------------------------------------- derived stationary maps ---
def classify(P, thr=0.8):
    """Per pixel: (P1, P2, hamming distance of top-2 states, cls).
    cls: 0 = pure, 1 = single-hop mixed boundary (top-2 differ by 1 bit),
    2 = blockade-type coexistence (differ by >=2 -> no single hop)."""
    i1 = np.argmax(P, axis=1)
    P1 = P[np.arange(len(P)), i1]
    P2 = P.copy(); P2[np.arange(len(P)), i1] = -1
    i2 = np.argmax(P2, axis=1); P2v = P2[np.arange(len(P)), i2]
    ham = np.array([bin(int(a) ^ int(b)).count('1') for a, b in zip(i1, i2)])
    cls = np.zeros(len(P1), int)
    cls[(P1 < thr) & (ham == 1)] = 1
    cls[(P1 < thr) & (ham >= 2)] = 2
    return P1, P2v, ham, cls


# Plaquette corner colors: s0(0,0)=R, s1(+a)=G, s2(+b)=B, s3(+a+b)=Black
CORNERS = np.array([[1., 0., 0.], [0., 0.75, 0.], [0., 0.35, 1.], [0., 0., 0.]])


def derived_maps(P, plaq=(0, 1, 2, 3), corners=CORNERS):
    """Derived per-pixel maps of a stationary distribution P (n, 2^ns):
    mix  = 1 - Pmax
    nbar = <n_e> = sum_s P(s) * popcount(s)
    quad = hole-occupancy-weighted blend of `corners` colors for the
           `plaq` sites: color = sum_i (h_i/sum_h) C_i, h_i = 1-<n_i>;
           saturation ~ total hole fraction, gray where fully occupied.
    Returns (mix, nbar, quad) — flat per-pixel arrays ((n,), (n,), (n,3))."""
    ns = int(round(np.log2(P.shape[1])))
    occ = P @ (((np.arange(P.shape[1])[:, None] >> np.arange(ns)) & 1).astype(np.float32))
    mix = 1 - P.max(1)
    nbar = occ.sum(1)
    h = 1 - occ[:, list(plaq)]
    tot = h.sum(1)
    w = np.divide(h, tot[:, None], out=np.full((len(P), len(plaq)), 0.25), where=tot[:, None] > 1e-6)
    sat = np.clip(tot, 0, 1)
    quad = (w @ corners[:len(plaq)]) * sat[:, None] + 0.82 * (1 - sat)[:, None]
    return mix, nbar, quad


# --------------------------------------------------------- overlays ---
RING_LW, RING_ALPHA = 0.25, 0.3          # canonical overlay line style


def ring_color(dW, dark_bg=True):
    """Canonical conditional-ring color: white=advanced, black=retarded,
    gray=env-empty (dark backgrounds); blue/red/black on white."""
    if dark_bg:
        return 'w' if dW < 0 else ('k' if dW > 0 else '0.55')
    return 'tab:blue' if dW < 0 else ('tab:red' if dW > 0 else 'k')


def conditional_contours(ax, m, p, V, XX, YY, pts, lw=RING_LW, alpha=RING_ALPHA, dark_bg=True):
    """Draw all sites' env-conditional ring contours on ax (physical A).
    Field is min-image periodic -> drawn ONCE per site (replica loops
    only stack alpha). pts = flat positions of the XX,YY grid."""
    sc2 = m.supercell
    for i in range(len(m.sites)):
        dA = min_image(pts - m.sites[i, :2], sc2)
        F = tip_field_f(m, p, dA, V).reshape(XX.shape)
        for dW in env_shifts(i, m, plaquette_partners(i, m)):
            L = contour_level(p, V, dW)
            if not (F.min() < L < F.max()):
                continue
            ax.contour(XX, YY, F, levels=[L], colors=ring_color(dW, dark_bg), linewidths=lw, alpha=alpha)


def _guide_V_solve(m, p, dA, s, Lam, vlim, nV=2001, iters=60):
    """All roots of  s*V*f(dA,V) = Lam  per point — needed for drifting-centre
    tips (cx1/cx2/cy1/cy2 != 0 make f V-dependent; V*F can be non-monotonic,
    so a single-Newton solve silently drops branches or returns NaN).
    Dense sign-scan on nV grid brackets every sign change; vectorized
    bisection refines each bracket.  LIMITATION: tangency-born roots (no
    sign change) or double roots thinner than the V grid spacing are missed
    — increase nV for near-tangent cases; 'no root' is not proof that no
    transition exists.
    Returns (n, k) float, roots ascending per position, nan-padded."""
    V = np.linspace(vlim[0], vlim[1], nV)
    G = s * V[None, :] * tip_field_f(m, p, dA[:, None, :], V[None, :]) - Lam
    ii, jj = np.nonzero(G[:, :-1] * G[:, 1:] < 0)
    n = dA.shape[0]
    if len(ii) == 0:
        return np.full((n, 1), np.nan)
    lo, hi = V[jj].astype(float).copy(), V[jj + 1].astype(float).copy()
    glo = G[ii, jj].astype(float).copy()
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        gm = s * mid * tip_field_f(m, p, dA[ii], mid) - Lam
        left = gm * glo < 0                              # root in [lo, mid]
        hi = np.where(left, mid, hi)
        lo = np.where(left, lo, mid)
        glo = np.where(left, glo, gm)
    roots = 0.5 * (lo + hi)
    kmax = int(np.bincount(ii, minlength=n).max())
    out = np.full((n, kmax), np.nan)
    pos_in_row = np.zeros(n, int)
    order = np.lexsort((roots, ii))                      # ascending root per position
    for k in order:
        out[ii[k], pos_in_row[ii[k]]] = roots[k]
        pos_in_row[ii[k]] += 1
    return out


def ring_guides_on_cut(ax, m, p, pos, t, vlim, lw=RING_LW, alpha=RING_ALPHA, dark_bg=True):
    """Analytic conditional-ring guiding curves on a (position,V) cut:
    for site i + env shift dW the contour crosses the cut at
        V(t) = (-E_ref + dW) / (es_scale * f(d(t)))   — exact when f is
    V-independent; with cx/cy drift it is solved implicitly (_guide_V_solve).
    pos = cut positions (nS,2), t = axis parameter (nS,), vlim=(Vlo,Vhi)."""
    s = p['es_scale']
    drift = any(p[k] for k in ('cx1', 'cx2', 'cy1', 'cy2'))
    for i in range(len(m.sites)):
        dA = min_image(pos - m.sites[i, :2], m.supercell)
        F = tip_field_f(m, p, dA, 2.2)       # symmetric tip: f V-independent
        for dW in env_shifts(i, m, plaquette_partners(i, m)):
            Lam = -p['E_ref'] + dW
            if drift:
                Vc2 = _guide_V_solve(m, p, dA, s, Lam, vlim)     # (n,k) all branches
                for j in range(Vc2.shape[1]):
                    if np.isfinite(Vc2[:, j]).sum() >= 3:
                        ax.plot(t, Vc2[:, j], color=ring_color(dW, dark_bg), lw=lw, alpha=alpha)
            else:
                Vc = Lam / (s * F)
                Vc = np.where((Vc > vlim[0]) & (Vc < vlim[1]) & (F > 0), Vc, np.nan)
                if np.isfinite(Vc).sum() < 3:
                    continue
                ax.plot(t, Vc, color=ring_color(dW, dark_bg), lw=lw, alpha=alpha)


# -------------------------------------------------------------- cuts ---
CUT_COLS = ['w', '0.75', 'c', 'lime', 'yellow', 'magenta']


def cut_specs(m, xy, nS=220):
    """Cut definitions through the 2x2 tiled region of the folded grid
    (xy flat, x-major, physical A) -> [(label, t, positions(nS,2), xlabel)]:
    xV/yV through site centers and through the plaquette center, plus the
    diagonal s0->s3 (attractive direction) and anti-diagonal s1->s2."""
    xs = np.unique(xy[:, 0]); ys = np.unique(xy[:, 1])
    tx = np.linspace(xs[0], xs[0] + 2 * (xs[-1] - xs[0] + (xs[1] - xs[0])), nS)
    ty = np.linspace(ys[0], ys[0] + 2 * (ys[-1] - ys[0] + (ys[1] - ys[0])), nS)
    td = np.linspace(-0.25, 1.5, nS)
    a, b = m.cell[0], m.cell[1]
    return [('xV  y=0 (sites)',    tx, np.stack([tx, np.zeros_like(tx)], 1), 'x [A]'),
            ('xV  y=b/2 (center)', tx, np.stack([tx, np.full_like(tx, b[1] / 2)], 1), 'x [A]'),
            ('yV  x=0 (sites)',    ty, np.stack([np.zeros_like(ty), ty], 1), 'y [A]'),
            ('yV  x=a/2 (center)', ty, np.stack([np.full_like(ty, a[0] / 2), ty], 1), 'y [A]'),
            ('diag s0->s3 (Wab<0)', td, np.stack([td * a[0], td * b[1]], 1), 'cell frac'),
            ('adiag s1->s2',        td, np.stack([a[0] - td * a[0], td * b[1]], 1), 'cell frac')]


def draw_cut_lines(ax, m, xy, lw=0.7):
    """Dotted lines at the exact cut positions of cut_specs(); returns
    legend handles (colors = CUT_COLS matching the cut columns)."""
    from matplotlib.lines import Line2D
    hs = []
    for (lab, t, pos, _), col in zip(cut_specs(m, xy, 3), CUT_COLS):
        ax.plot(pos[:, 0], pos[:, 1], ':', color=col, lw=lw, alpha=0.9)
        hs.append(Line2D([], [], color=col, ls=':', lw=lw, label=lab))
    return hs


def simulate_cuts(m, p, Vs, xy, nS=220, plaq=(0, 1, 2, 3), progress=True):
    """PROPER xV/yV simulations: stationary P solved on the GPU at every
    (position, V) point of each cut_specs line — not resampled xy maps.
    Returns (specs, mix, nbar, quad) with shapes (nC,nV,nS[,3])."""
    specs = cut_specs(m, xy, nS)
    allpos = np.ascontiguousarray(np.concatenate([pos for _, _, pos, _ in specs]), np.float32)
    nC, nV = len(specs), len(Vs)
    mix = np.empty((nC, nV, nS), np.float32); nbar = np.empty_like(mix)
    quad = np.empty((nC, nV, nS, 3), np.float32)
    for iv, V in enumerate(Vs):
        mx, nb, qd = derived_maps(stationary_probs(m, p, V, allpos), plaq)
        s = 0
        for c in range(nC):
            mix[c, iv] = mx[s:s + nS]; nbar[c, iv] = nb[s:s + nS]; quad[c, iv] = qd[s:s + nS]
            s += nS
        if progress and (iv % 10 == 0 or iv == nV - 1):
            print(f'  cut-sim V={V:.3f}  ({iv + 1}/{nV})', flush=True)
    return specs, mix, nbar, quad


# ============================================================================
# Parametric guide curves for experimental fitting — canonical
# implementation lives in spammm/quantum/pme_lattice.py (shared with the
# "Guide fit" GUI). Re-exported here.
# ============================================================================
from spammm.quantum.pme_lattice import (guide_r, guide_u, guide_xy,   # noqa: E402,F401
                                        guide_ellipse_points, guide_cut_solve,
                                        expand_family, guide_curves_on_cuts)
