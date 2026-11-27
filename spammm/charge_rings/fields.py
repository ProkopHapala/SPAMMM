"""Analytic tip-field isosurface mathematics — fully generic.

See DESIGN_tip_isosurface.md. The shared axial/monopole+plate field f(rho,z),
multipole field, isosurface parametrisations, ring-boundary predictors and
metric/shape decompositions take params dicts as arguments; no experiment
paths, no PARS_JSON, no drivers here. Verification and audit entry points
live in the package tests.
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq, least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt



# ---------------------------------------------------------------- field ---
def plate_const(h, zV0, es_plate):
    """Constant plate contribution P at the molecular plane."""
    return -zV0 / (h + es_plate - zV0)


def g_field(s, h, H, Q):
    """Radial shape g(s): monopole+Qzz at height h minus image at H (H=inf = no mirror)."""
    a = s + h * h
    g = a ** -0.5 + Q * h * h * a ** -2.5
    if np.isfinite(H):
        b = s + H * H
        g = g - b ** -0.5 - Q * H * H * b ** -2.5
    return g


def f_field(s, h, H, Q, R, P):
    return R * g_field(s, h, H, Q) + P


def g_derivs0(h, H, Q):
    """g(0), g'(0), g''(0) wrt s — needed for the vertex series."""
    g0 = (1 + Q / h**2) / h
    g1 = -(1 + 5 * Q / h**2) / (2 * h**3)
    g2 = .75 / h**5 + 8.75 * Q / h**7
    if np.isfinite(H):
        g0 -= (1 + Q / H**2) / H
        g1 -= -(1 + 5 * Q / H**2) / (2 * H**3)
        g2 -= .75 / H**5 + 8.75 * Q / H**7
    return g0, g1, g2


# -------------------------------------------------- explicit isosurfaces ---
def V_of_rho(rho, es, h, H, Q, R, P, Lam):
    """V(rho) of the charging boundary — explicit for EVERY model."""
    return Lam / (es * f_field(rho * rho, h, H, Q, R, P))


def rho_of_V_monopole(V, es, R, h, Lam):
    """Exact monopole isosurface: rho^2 = (es R V/Lam)^2 - h^2 (hyperbola arm).
    Below the onset voltage (no ring exists) returns NaN — a 0-radius
    onset, an absent ring and an unbounded ring are different states and
    must not be conflated downstream."""
    s = np.asarray((es * R * V / Lam) ** 2 - h * h, float)
    return np.sqrt(np.where(s >= 0, s, np.nan))


def rho_of_V_monopole_plate(V, es, R, h, P, Lam):
    """Exact monopole+plate: rho^2 = (es R V/(Lam-es P V))^2 - h^2.
    Vertical asymptote at V_inf = Lam/(es*P): the uniform plate field alone
    charges the whole plane at finite bias. NaN beyond the asymptote and
    below the onset (no ring)."""
    den = Lam - es * P * V
    s = np.where(den > 0, (es * R * V / np.where(den <= 0, 1., den)) ** 2 - h * h, np.nan)
    return np.sqrt(np.where(s >= 0, s, np.nan))


def iso_param_u(u, es, h, H, Q, R, P, Lam):
    """UNIVERSAL exact parametric isosurface, u = tip-centre distance > h.
    Returns (rho, V); rho is NaN for u <= h (below the field centre — no
    physical ring point). Valid for every combination of mirror/Qzz/plate."""
    s = np.asarray(u * u - h * h, float)
    return np.sqrt(np.where(s > 0, s, np.nan)), Lam / (es * f_field(s, h, H, Q, R, P))


def iso_param_mirror(y, es, h, H, R, P, Lam):
    """Exact parametric for monopole+mirror(+plate), Q=0, y = e^t > y0.
    Derivation: u=sqrt(D)*sinh t, w=sqrt(D)*cosh t, D=H^2-h^2 ->
    1/u - 1/w = 4y/(sqrt(D)(y^4-1)); vertex y0 = sqrt((H+h)/(H-h)).
    rho^2(y), V(y) are rational in y — no root solving, no spline.
    rho is NaN where the parametrization dips below the apex (s<=0)."""
    D = H * H - h * h
    m = 4 * y / (np.sqrt(D) * (y**4 - 1.))            # = 1/u - 1/w
    s = np.asarray(D * (y - 1. / y) ** 2 / 4. - h * h, float)   # = u^2 - h^2
    return np.sqrt(np.where(s > 0, s, np.nan)), Lam / (es * P + es * R * m)


def vertex_series(es, h, H, Q, R, P, Lam):
    """(V0, a, b) of s = a*tau + b*tau^2, tau=V-V0 — the guide-family mapping."""
    g0, g1, g2 = g_derivs0(h, H, Q)
    F0, F1, F2 = es * (R * g0 + P), es * R * g1, es * R * g2
    V0 = Lam / F0
    a = -F0 / (V0 * F1)
    b = -a / V0 - F2 * a * a / (2 * F1)
    return V0, a, b


# ============================================================================
#  EXACT MULTIPOLE FIELD — replica of kernels/PME8.cl eval_multipole (order=2)
#
#  M(d) = [ Q0 + p.d/r^2 + Q(d)/r^4 ] / r,   d = tip - site,  Phi = Rtip*(M(d)
#          - M(d_mir)) + Q0*P,   d_mir = (u, -H),   H = h - 2*zV0
#  cs = [Q0, px,py,pz, Qxx,Qyy,Qzz, Qyz,Qxz, Qxy]  — OFF-DIAGONALS ONCE:
#  Q(d) = Qxx x^2 + Qxy xy + Qyy y^2 + Qxz xz + Qyz yz + Qzz z^2.
#
#  EXACT DECOMPOSITION (no approximation — algebraic identity):
#      Phi(u)/R = A(s) + B(s).u + C(s) * u'Q~u + Q0*P/R ,   s = u.u
#      A = Q0*D1 + pz*Dz + Qzz*Dzz     (radial, even in u)
#      B = p~*D3 + qz*D5p              (linear form: dipoles + cross-quadrupoles)
#      C = D5m                          (radial coefficient of lateral Q~)
#      D1  = 1/r - 1/r'     Dz  = h/r^3 + H/r'^3    Dzz = h^2/r^5 - H^2/r'^5
#      D3  = 1/r^3 - 1/r'^3 D5p = h/r^5 + H/r'^5    D5m = 1/r^5 - 1/r'^5
#      p~ = (px,py), qz = (Qxz,Qyz), Q~ = [[Qxx,Qxy/2],[Qxy/2,Qyy]]
#
#  Only the TRACELESS part q^ of Q~ = qt*I + q^ is anisotropy: the trace qt
#  merges into the radial profile (A + C*qt*s). q^ has 2 dof:
#      angle theta_q = 0.5*atan2(Qxy, Qxx-Qyy)   (Qxy rotates, Qxx-Qyy directs)
#      magnitude qd = sqrt(((Qxx-Qyy)/2)^2 + (Qxy/2)^2)
#  => u'Q~u = qt*s + s*qd*cos(2t-2tq) — quadrupole twists the iso-contour to an
#  ellipse whose AXES ARE V-INDEPENDENT at quadratic order (see conic_params).
# ============================================================================
def multipole_field(u, cs, h, H, R, P):
    """Exact PME8 tip potential for sites in the z=0 plane.
    u (n,2) or (2,) = tip-site lateral displacement [A].  H=inf = no mirror."""
    x, y = np.asarray(u, float)[..., 0], np.asarray(u, float)[..., 1]
    def M(dz):
        ir2 = 1. / (x * x + y * y + dz * dz)
        E = cs[0] + ir2 * (cs[1] * x + cs[2] * y + cs[3] * dz)
        ir4 = ir2 * ir2
        E += ir4 * ((cs[4] * x + cs[9] * y) * x + (cs[5] * y + cs[7] * dz) * y + (cs[6] * dz + cs[8] * x) * dz)
        return np.sqrt(ir2) * E
    return R * (M(h) - M(-H) if np.isfinite(H) else M(h)) + cs[0] * P


def ABC_decompose(s, cs, h, H):
    """Radial coefficients (A, B(2-vector), C) of the exact decomposition.
    H=inf = no mirror (all image terms vanish)."""
    r = np.sqrt(s + h * h)
    r3, r5 = r**3, r**5
    if np.isfinite(H):
        rp = np.sqrt(s + H * H)
        rp3, rp5 = rp**3, rp**5
        d1, dz, dzz = 1 / r - 1 / rp, h / r3 + H / rp3, h * h / r5 - H * H / rp5
        d3, d5p, d5m = 1 / r3 - 1 / rp3, h / r5 + H / rp5, 1 / r5 - 1 / rp5
    else:
        d1, dz, dzz, d3, d5p, d5m = 1 / r, h / r3, h * h / r5, 1 / r3, h / r5, 1 / r5
    A = cs[0] * d1 + cs[3] * dz + cs[6] * dzz
    B = np.stack([cs[1] * d3 + cs[8] * d5p, cs[2] * d3 + cs[7] * d5p], axis=-1)
    return A, B, d5m


def qhat_of(Qxx, Qxy, Qyy):
    """Traceless part q^ of the lateral quadrupole (kernel convention)."""
    return np.array([[(Qxx - Qyy) / 2., Qxy / 2.], [Qxy / 2., -(Qxx - Qyy) / 2.]])


def ellipse_metric(ellipse_e, ellipse_b):
    """det=1 lateral metric M of the local elliptic tip, in screen coordinates."""
    L = np.array([[np.exp(ellipse_e), 0.], [ellipse_b, np.exp(-ellipse_e)]])
    return L.T @ L


def elliptic_bottom_metric(ellipse_e, ellipse_b, h, H, Q, R, P, screen_T=None):
    """Quadratic bottom metric of the mirror/plate field over the elliptic metric.

    screen_T is the row-vector xy->image transform when the result is needed in
    physical lattice coordinates; use identity/None when already in screen axes.
    """
    M = ellipse_metric(ellipse_e, ellipse_b)
    if screen_T is not None:
        T = np.asarray(screen_T, float)
        M = T @ M @ T.T
    g0, g1, _ = g_derivs0(h, H, Q)
    return -R * g1 / (R * g0 + P) * M


def quadrupole_for_elliptic_metric(ellipse_e, ellipse_b, h, H, Q, R, P, screen_T=None):
    """Order-2 multipole coefficients exactly matching the elliptic tip bottom metric."""
    cs = np.zeros(10); cs[0] = 1.; cs[6] = Q
    return quadrupole_for_metric(elliptic_bottom_metric(ellipse_e, ellipse_b, h, H, Q, R, P, screen_T), cs, h, H, R, P)


def multipole_design(u, h, H, R, P):
    """Design matrix D with multipole_field(u, cs) = D @ cs (linearity in cs)."""
    u = np.asarray(u, float).reshape(-1, 2)
    D = np.empty((len(u), 10))
    for j in range(10):
        cs = np.zeros(10); cs[j] = 1.
        D[:, j] = multipole_field(u, cs, h, H, R, P)
    return D


def fit_multipole_coefficients(u, levels, h, H, R, P, *, sigma=None, free=None):
    """Linear least-squares fit of kernel multipole coefficients at fixed h,H,R,P.

    The kernel field is exactly linear in cs, so this is the global weighted
    least-squares optimum for the fixed radial geometry — no nonlinear solver
    or initial coefficient guess is needed. sigma scales field residuals like
    in fit_quadrupole_points. free selects coefficient indices (default all 10).
    """
    u = np.asarray(u, float).reshape(-1, 2)
    levels = np.asarray(levels, float)
    if len(u) != len(levels) or not len(u) or not np.isfinite(np.r_[u.ravel(), levels]).all():
        raise ValueError('finite points and equally many finite field levels required')
    free = np.arange(10) if free is None else np.asarray(free, int)
    D = multipole_design(u, h, H, R, P)[:, free]
    w = np.ones(len(u)) if sigma is None else np.asarray(sigma, float)
    if len(w) != len(u) or np.any(w <= 0) or not np.isfinite(w).all():
        raise ValueError('sigma must be positive and finite')
    sol, *_ = np.linalg.lstsq(D / w[:, None], levels / w, rcond=None)
    cs = np.zeros(10); cs[free] = sol
    return cs, dict(rank=int(np.linalg.matrix_rank(D / w[:, None])), condition=float(np.linalg.cond(D / w[:, None])),
                    field_rms=float(np.sqrt(np.mean((multipole_field(u, cs, h, H, R, P) - levels) ** 2))))


def refit_elliptic_multipole(u, ellipse_e, ellipse_b, h, zV0, Q, R, P, *, screen_T=None, sigma=None, h_bounds=None, h_sigma=None, traceless=False, calibrate_scale=False):
    """Fit a centered elliptic mirror/plate potential on supplied molecular-plane points.

    u is (n,2) physical tip-minus-site displacement in Å at site z=0.
    screen_T maps row vectors from physical to screen axes. R and P include
    any external lever-arm scale when fitting the actual PME shift per volt.
    Q0=1 and the image plane stay fixed. By default Qzz=Q and R, P stay fixed. With
    traceless=True, fit Qzz together with the traceless lateral anisotropy
    and require Qxx+Qyy+Qzz=0. With calibrate_scale=True, the traceless fit
    also estimates a positive monopole scale and nonnegative plate.
    Return PME coefficients and diagnostics including h, H, R and P. Optional h_bounds and h_sigma
    enable a bounded height fit with a Gaussian prior about the reference h.
    """
    u = np.asarray(u, float)
    if u.ndim != 2 or u.shape[1] != 2 or not len(u) or not np.isfinite(u).all():
        raise ValueError('u must be a nonempty finite (n,2) array')
    if not np.isfinite([ellipse_e, ellipse_b, h, zV0, Q, R, P]).all() or h <= 0 or zV0 >= 0 or R <= 0:
        raise ValueError('finite parameters, positive h and R, and image plane below z=0 required')
    if calibrate_scale and not traceless:
        raise ValueError('scale calibration requires traceless=True')
    w = np.ones(len(u)) if sigma is None else np.asarray(sigma, float)
    if w.shape != (len(u),) or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError('sigma must contain one positive finite scale per point')
    T = np.eye(2) if screen_T is None else np.asarray(screen_T, float)
    if T.shape != (2, 2) or not np.isfinite(T).all() or np.linalg.matrix_rank(T) != 2:
        raise ValueError('screen_T must be a finite nonsingular 2x2 matrix')
    xy = u @ T
    s = np.einsum('ni,ij,nj->n', xy, ellipse_metric(ellipse_e, ellipse_b), xy)
    target = f_field(s, h, h - 2*zV0, Q, R, P)
    base = np.zeros(10)
    base[0] = 1.
    if not traceless:
        base[6] = Q
    basis = np.eye(10)[:, [4, 5, 9]]
    if traceless:
        # Axial harmonic, lateral x²−y² harmonic, and the kernel's xy term.
        basis[4:7, :2] = [[-.5, 1.], [-.5, -1.], [1., 0.]]

    def solve(height):
        H = height - 2*zV0
        if calibrate_scale:
            design = multipole_design(u, height, H, 1., 0.)
            mat = np.column_stack([design[:, 0], np.ones(len(u)), design @ basis])
            delta = target
        else:
            design = multipole_design(u, height, H, R, P)
            mat, delta = design @ basis, target - design @ base
        weighted = mat / w[:, None]
        sol, _, rank, singular = np.linalg.lstsq(weighted, delta / w, rcond=None)
        if rank != mat.shape[1]:
            raise ValueError('sample points do not independently constrain the fitted modes')
        scale, plate = R, P
        quad = sol
        if calibrate_scale:
            if sol[0] <= 0 or sol[1] < 0:
                from scipy.optimize import lsq_linear
                bounded = lsq_linear(weighted, delta / w, bounds=([0., 0., -np.inf, -np.inf, -np.inf], np.inf), method='bvls')
                if not bounded.success:
                    raise RuntimeError(f'nonnegative scale calibration failed: {bounded.message}')
                sol = bounded.x
            scale, plate = sol[:2]
            if scale <= 0:
                raise ValueError('fitted monopole scale must be positive to normalize the moments')
            quad = sol[2:] / scale
        error = mat @ sol - delta
        return base + basis @ quad, dict(rank=int(rank), condition=float(singular[0]/singular[-1]), h=height, H=H, R=scale, P=plate, field_rms=float(np.sqrt(np.mean(error**2)))), error

    height = h
    if h_bounds is not None or h_sigma is not None:
        if h_bounds is None or h_sigma is None:
            raise ValueError('height fitting requires both h_bounds and h_sigma')
        lo, hi = h_bounds
        if not np.isfinite([lo, hi, h_sigma]).all() or not 0 < lo <= h <= hi or lo >= hi or h_sigma <= 0:
            raise ValueError('finite positive height bounds containing h and positive h_sigma required')

        def residual(x):
            return np.r_[solve(x[0])[2] / w / np.sqrt(len(u)), (x[0] - h) / h_sigma]

        result = least_squares(residual, [h], bounds=(lo, hi))
        if not result.success:
            raise RuntimeError(f'height refit failed: {result.message}')
        height = float(result.x[0])
    cs, info, _ = solve(height)
    return cs, info


def bottom_metric(cs, h, H, R, P):
    """Normalized positive bottom metric B: V/Vvertex=1+u.T@B@u+O(u^4).

    Even field only. Units are inverse square Angstrom; off-diagonal Qxy
    is counted once in the kernel. Reject a saddle instead of drawing it.
    """
    cs = np.asarray(cs, float)
    if np.any(cs[[1, 2, 7, 8]] != 0):
        raise ValueError('bottom_metric requires an even lateral field')
    g0, g1, _ = g_derivs0(h, H, cs[6])
    # g_derivs0 assumes Q0=1; the interface deliberately fixes that gauge.
    if cs[0] != 1 or R <= 0:
        raise ValueError('bottom_metric requires Q0=1 and R>0')
    C0 = ABC_decompose(np.array(0.), cs, h, H)[2]
    f0 = R * g0 + P
    T = np.array([[cs[4], cs[9]/2], [cs[9]/2, cs[5]]])
    B = -R * (g1 * np.eye(2) + C0 * T) / f0
    if not np.isfinite(B).all() or f0 <= 0 or np.linalg.eigvalsh(B)[0] <= 0:
        raise ValueError('field must have a positive vertex and positive bottom metric')
    return B


def quadrupole_for_metric(B, cs, h, H, R, P):
    """Return a new coefficient vector realizing the exact bottom metric B."""
    B = np.asarray(B, float)
    if B.shape != (2, 2) or not np.allclose(B, B.T) or np.linalg.eigvalsh(B)[0] <= 0:
        raise ValueError('target bottom metric must be symmetric positive definite')
    out = np.array(cs, float, copy=True)
    if out[0] != 1 or R <= 0 or np.any(out[[1,2,7,8]] != 0):
        raise ValueError('metric inversion requires Q0=1, R>0 and an even field')
    g0, g1, _ = g_derivs0(h, H, out[6])
    if R*g0+P <= 0:
        raise ValueError('metric inversion requires a positive vertex field')
    C0 = ABC_decompose(np.array(0.), out, h, H)[2]
    if abs(C0) < 1e-30:
        raise ValueError('lateral quadrupole has zero sensitivity')
    T = (-(R*g0+P)*B/R - g1*np.eye(2)) / C0
    out[4], out[5], out[9] = T[0, 0], T[1, 1], 2*T[0, 1]
    return out


def fit_quadrupole_points(points, levels, cs, h, H, R, P, *, sigma=None,
                          prior=0., bounds=(-np.inf, np.inf)):
    """Exact linear-Q fit to fixed tip-plane points and field levels.

    sigma scales field residuals (use |grad Phi|*spatial uncertainty for
    geometric weighting). prior is Tikhonov weight toward the supplied Q.
    Return coefficients and diagnostics, never modify the caller's array.
    """
    from scipy.optimize import lsq_linear
    points = np.asarray(points, float)
    levels = np.asarray(levels, float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) != len(levels) or not len(points):
        raise ValueError('points must be a nonempty (n,2) array with n levels')
    out = np.array(cs, float, copy=True)
    bottom_metric(out, h, H, R, P)
    x, y = points.T
    A, B, C = ABC_decompose(x*x+y*y, out, h, H)
    mat = R*C[:, None]*np.column_stack((x*x, y*y, x*y))
    rhs = levels - R*(A + np.sum(B*points, axis=-1)) - out[0]*P
    scales = np.ones(len(points)) if sigma is None else np.asarray(sigma, float)
    if np.any(scales <= 0) or not np.isfinite(np.r_[mat.ravel(), rhs, scales]).all():
        raise ValueError('finite observations and positive uncertainties required')
    mat, rhs = mat/scales[:, None], rhs/scales
    rank = int(np.linalg.matrix_rank(mat))
    if rank < 3 and prior <= 0:
        raise ValueError('control points do not independently constrain all three quadrupoles')
    if prior > 0:
        mat = np.vstack((mat, np.sqrt(prior)*np.eye(3)))
        rhs = np.r_[rhs, np.sqrt(prior)*out[[4, 5, 9]]]
    sol = lsq_linear(mat, rhs, bounds=bounds, tol=1e-12)
    if not sol.success:
        raise ValueError(f'quadrupole solve failed: {sol.message}')
    out[[4, 5, 9]] = sol.x
    bottom_metric(out, h, H, R, P)
    return out, dict(rank=rank, condition=float(np.linalg.cond(mat)),
                     field_rms=float(np.sqrt(np.mean((multipole_field(points, out, h, H, R, P)-levels)**2))))


def conic_params(cs, h, H, R, P, es, Lam, V):
    """Quadratic-order isosurface: exact ellipse of
        (u-u0)' K (u-u0) = S,   K = -(A'(0)*I + C0*Qtilde)   (positive definite)
    with the FULL lateral tensor Qtilde = [[Qxx,Qxy/2],[Qxy/2,Qyy]] — its
    trace part C0*qt*I enters K through the identity (isotropic stiffness).
    Returns u0 (center), theta (semi-axis angle), axes (major,minor), S, K.
    Angle and axes-ratio are V-INDEPENDENT at this order; only S grows with V.
    (The exact contour's aspect still drifts with V because A'(s),C(s) vary
    with the ring radius — see ring-level K(s) in axis_drift.)"""
    s0 = np.array(0.)
    A0, B0, C0 = ABC_decompose(s0, cs, h, H)
    ep = 1e-4
    A1 = (ABC_decompose(np.array(ep), cs, h, H)[0] - A0) / ep          # dA/ds at 0
    Qt = np.array([[cs[4], cs[9] / 2.], [cs[9] / 2., cs[5]]])          # full lateral Q tensor
    K = -A1 * np.eye(2) - C0 * Qt
    lam = (Lam / (es * V) - cs[0] * P) / R
    u0 = 0.5 * np.linalg.solve(K, B0.ravel())
    S = A0 - lam + u0 @ K @ u0
    ev, U = np.linalg.eigh(K)
    if ev[0] <= 0 or S <= 0:
        return u0, np.nan, np.array([np.nan, np.nan]), S, K
    axes = np.sqrt(S / ev)                                            # (major, minor)
    theta = np.arctan2(U[1, 0], U[0, 0])                              # major-axis angle
    return u0, theta, axes, S, K


def axis_drift(cs, h, H, R, P, es, Lam, V, *, p_static=None):
    """V-dependent contour midpoint (the 'axis' of the xV boundary):
        delta(V) = 0.5 * K(s)^{-1} B(s),  s = rho^2(V)
    evaluated at the actual ring radius — both B and K decay with s and their
    RATIO sets the drift direction (sign = sign of K^{-1}B ~ dipole direction).

    The finite-radius curvature is NOT the vertex Hessian: with
    Abar(s) = A(s) + qt*s*C(s) the isotropic radial background,
        K(s) = -( Abar'(s)*I + C(s)*qhat ),
        Abar'(s) = A'(s) + qt*C(s) + qt*s*C'(s)
    — the qt*s*C'(s) term is a first-order coefficient of the weak-dipole
    midpoint and must not be dropped. Radial root: Abar(s) = lam.

    p_static is an optional bias-independent in-plane dipole in V Å,
    normalized by the same es*R as cs. Its equivalent coefficient in the
    bias-normalized field is p_static/V. The static term has the same
    source height and image plane as the voltage-driven field.
    """
    if p_static is not None:
        p_static = np.asarray(p_static, float)
        if p_static.shape != (2,) or not np.isfinite(p_static).all() or not np.isfinite(V) or V == 0.:
            raise ValueError('a static lateral dipole requires a finite 2-vector and nonzero finite bias')
        cs = np.array(cs, float, copy=True)
        cs[1:3] += p_static / V
    lam = (Lam / (es * V) - cs[0] * P) / R
    qt = (cs[4] + cs[5]) / 2.
    Aq = lambda s: ABC_decompose(np.asarray(s), cs, h, H)[0] + qt * ABC_decompose(np.asarray(s), cs, h, H)[2] * s
    if Aq(0.) <= lam:
        return np.full(2, np.nan), np.nan
    s = brentq(lambda t: Aq(t) - lam, 0., 1e7)
    ep = 1e-3
    Abar1 = -(Aq(s + ep) - Aq(s - ep)) / (2 * ep)                    # -d/ds [A + qt*s*C]
    A, B, C = ABC_decompose(np.asarray(s), cs, h, H)
    K = Abar1 * np.eye(2) - C * qhat_of(cs[4], cs[9], cs[5])          # -(Abar' I + C qhat)
    return 0.5 * np.linalg.solve(K, B.ravel()), np.sqrt(s)


# -------------------------------------------- EXACT algebraic xy ring ---
def _rays_g_roots(u0, nrays, cs, h, H, R, P, es, Lam, V, rmax, nsub, nrefine):
    """All radial roots of  g(r) = es*V*Phi(u0 + r n) - Lam  on [0, rmax],
    for EVERY direction n in nrays (k,2) — batched over rays.
    Uniform subdivision first (a thin allowed interval can lie INSIDE one
    coarse bin — both endpoints same sign, invisible to a sign scan at
    nsub), then adaptive refinement of bins whose sampled |g| is near the
    level (possible double root / thin annulus between samples) up to
    nrefine times, then vectorized bisection on every sign-change bracket.
    Tangency-exact roots (touch, no sign change) can still be missed —
    increase nsub.  Returns a list of root lists, one per ray."""
    g = lambda us: es * V * multipole_field(np.atleast_2d(us), cs, h, H, R, P) - Lam
    nth = len(nrays)
    rs0 = np.linspace(0., rmax, nsub + 1)
    rs = np.concatenate([np.linspace(rs0[i], rs0[i + 1], 17)[:-1] for i in range(nsub)] + [rs0[-1:]])
    pts = (u0[None, None, :] + rs[:, None, None] * nrays[None, :, :]).reshape(-1, 2)
    gv = g(pts).reshape(len(rs), nth)
    for _ in range(nrefine):
        mx = np.nanmax(np.abs(gv), axis=0)
        tol = 1e-2 * np.where(mx > 0, mx, np.inf)
        bins = np.unique(np.nonzero(np.minimum(np.abs(gv[:-1]), np.abs(gv[1:])) < tol[None, :])[0])
        if len(bins) == 0:
            break
        new_r = np.sort(np.concatenate([rs[b] + (rs[b + 1] - rs[b]) * np.linspace(1 / 9., 8 / 9., 8) for b in bins]))
        ip = np.searchsorted(rs, new_r)
        pn = (u0[None, None, :] + new_r[:, None, None] * nrays[None, :, :]).reshape(-1, 2)
        rs = np.insert(rs, ip, new_r)
        gv = np.insert(gv, ip, g(pn).reshape(len(new_r), nth), axis=0)
    # vectorized bisection of every sign-change bracket
    ii, jj = np.nonzero(gv[:-1] * gv[1:] < 0)
    lo, hi, glo = rs[ii].astype(float).copy(), rs[ii + 1].astype(float).copy(), gv[ii, jj].astype(float).copy()
    for _ in range(60):
        mid = .5 * (lo + hi)
        gm = g(u0[None, :] + mid[:, None] * nrays[jj])
        left = gm * glo < 0
        hi = np.where(left, mid, hi); lo = np.where(left, lo, mid); glo = np.where(left, glo, gm)
    roots = .5 * (lo + hi)
    out = [[] for _ in range(nth)]
    for k in np.lexsort((roots, jj)):
        out[jj[k]].append(roots[k])
    zi, zj = np.nonzero(gv == 0.)                             # exact-zero samples
    for k in np.lexsort((rs[zi], zj)):
        r0, lst = rs[zi[k]], out[zj[k]]
        if not lst or np.abs(np.asarray(lst) - r0).min() > 1e-9:
            lst.append(r0); lst.sort()
    return out


def _ray_g_roots(u0, n, cs, h, H, R, P, es, Lam, V, rmax, nsub, nrefine):
    """Single-ray wrapper of _rays_g_roots (same algorithm, one direction)."""
    return _rays_g_roots(u0, np.asarray(n, float)[None, :], cs, h, H, R, P, es, Lam, V, rmax, nsub, nrefine)[0]


def ring_xy_polar(cs, h, H, R, P, es, Lam, V, ntheta=720, rmax=None, nsub=64, nrefine=2):
    """Robust ring extractor: sweep angle about a centre (the conic centre
    u0 when computable, else the origin) and root-solve the EXACT field
    level  g(u) = es*V*Phi(u) - Lam  along each ray with adaptive radial
    refinement (_rays_g_roots, batched), so near-circular rings, thin annuli and
    displaced eggs are found; a fixed rho-sweep (ring_xy_param) can miss
    narrow allowed-radius intervals.
    Roots are then chained across adjacent rays into connected contour
    components — an annulus returns TWO loops, not one interleaved
    polyline.  Returns a LIST of (m,2) arrays, each sorted by angle about
    its own centroid ([] if the rays find no crossing).  Loops that are
    not star-shaped about u0 may still order imperfectly — a stated
    limitation, not a guarantee."""
    if rmax is None:
        rmax = 4. * h
    try:
        u0 = conic_params(cs, h, H, R, P, es, Lam, V)[0]
        if not np.all(np.isfinite(u0)):
            u0 = np.zeros(2)
    except np.linalg.LinAlgError:
        u0 = np.zeros(2)
    th = np.linspace(0., 2. * np.pi, ntheta, endpoint=False)
    nrays = np.stack([np.cos(th), np.sin(th)], 1)
    rays = _rays_g_roots(u0, nrays, cs, h, H, R, P, es, Lam, V, rmax, nsub, nrefine)
    nodes = [(j, r) for j, rr in enumerate(rays) for r in rr]
    if not nodes:
        return []
    # --- chain roots into components: link each node to the nearest root on
    # the next ray (cyclic) when within tolerance; union-find components.
    parent = list(range(len(nodes)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    def union(a, b):
        parent[find(a)] = find(b)
    idx = {}                                            # (ray, rank) -> node index
    for k, (j, r) in enumerate(nodes):
        idx.setdefault(j, []).append((r, k))
    tol_r = 2. * rmax * (2. * np.pi / ntheta)          # chord between adjacent rays
    for j in range(ntheta):
        j2 = (j + 1) % ntheta
        for r, ka in idx.get(j, []):
            if not idx.get(j2):
                continue
            kb = min(idx[j2], key=lambda x: abs(x[0] - r))
            if abs(kb[0] - r) < tol_r:
                union(ka, kb[1])
    comps = {}
    for k, (j, r) in enumerate(nodes):
        comps.setdefault(find(k), []).append((j, r))
    loops = []
    for members in comps.values():
        pts = np.array([u0 + r * np.array([np.cos(th[j]), np.sin(th[j])]) for j, r in members])
        c = pts.mean(0)
        loops.append(pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))])
    return loops


def ring_xy_param(cs, h, H, R, P, es, Lam, V, nrho=400, rmax=None):
    """Algebraic parametrization of the fixed-V xy iso-ring.

    Polar form of the isosurface  A(r^2) + r*B(r^2).n + r^2*C(r^2)*n'Q~n = lam:

      linear part only (qhat=0):  th = thB +- acos((lam - A - r^2 C qt)/(r |B|))
      quad part only  (B=0):      th = thq +- acos((lam - A - r^2 C qt)/(r^2 C qd))/2 + k*pi
      general:                    self-inversive (conjugate-reciprocal) quartic
                                  in z = e^{i th}
          z4 = r^2 C (qd1 - i qd2)/2,  z3 = r (B1 - i B2)/2,  z2 = A + r^2 C qt - lam,
          z1 = conj(z3),             z0 = conj(z4)
      solved by np.roots (a numerical eigensolver — 'algebraic' refers to the
      closed coefficient form, not to error-free evaluation); roots on the unit
      circle give real angles.  Swept over rho.  LIMITATION: a uniform rho
      sweep misses rings whose allowed-radius interval is narrower than the
      step (near-circular cases) — use ring_xy_polar for robust extraction.
      Returns (m,2) points sorted by angle (empty (0,2) if none found)."""
    lam = (Lam / (es * V) - cs[0] * P) / R
    qt = (cs[4] + cs[5]) / 2.
    qd1, qd2 = (cs[4] - cs[5]) / 2., cs[9] / 2.
    if rmax is None:
        rmax = 4. * h
    if qd1 == 0. and qd2 == 0. and cs[1] == 0. and cs[2] == 0. and cs[7] == 0. and cs[8] == 0.:
        # radial-only field: the ring is a CIRCLE rho=const -> scalar solve
        fa = lambda s: ABC_decompose(np.asarray(s), cs, h, H)[0] + qt * ABC_decompose(np.asarray(s), cs, h, H)[2] * s - lam
        if fa(0.) <= 0:
            return np.zeros((0, 2))
        hi = 1.
        while fa(hi) > 0 and hi < 1e8:
            hi *= 2.
        if fa(hi) > 0:
            return np.zeros((0, 2))
        rr = np.sqrt(brentq(fa, 0., hi, xtol=1e-12))
        th = np.linspace(0, 2 * np.pi, 400)
        return np.stack([rr * np.cos(th), rr * np.sin(th)], -1)
    rho = np.linspace(1e-6, rmax, nrho)
    s = rho * rho
    A, B, C = ABC_decompose(s, cs, h, H)
    alpha = A + s * C * qt - lam                    # z^2 coefficient
    pts = []
    for i in range(nrho):
        c4 = s[i] * C[i] * (qd1 - 1j * qd2) / 2.
        c3 = rho[i] * (B[i, 0] - 1j * B[i, 1]) / 2.
        z = np.roots([c4, c3, alpha[i], np.conj(c3), np.conj(c4)])
        ok = np.abs(np.abs(z) - 1.) < 1e-4
        th = np.angle(z[ok])
        pts.append(np.stack([rho[i] * np.cos(th), rho[i] * np.sin(th)], -1))
    pts = np.concatenate(pts)
    if len(pts) == 0:
        return pts
    c = pts.mean(0)
    return pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]


# ------------------------------------------------- local_tip metric maps ---
def eb_to_metric(e, b):
    """local_tip Cholesky factor L=[[e^e,0],[b,e^-e]] -> metric M=L'L (det=1)."""
    L = np.array([[np.exp(e), 0.], [b, np.exp(-e)]])
    return L.T @ L


def metric_to_eb(M):
    """det-1 metric M -> (e, b) reproducing the kernel parametrization."""
    e = -0.5 * np.log(M[1, 1])
    return e, M[0, 1] * np.exp(e)


def metric_shape(M):
    """(theta_major, aspect>=1) of ellipse (u-c)'M(u-c)=S, any positive-def M."""
    ev, U = np.linalg.eigh(M)
    return np.arctan2(U[1, 0], U[0, 0]), np.sqrt(ev[1] / ev[0])


def K_to_eb(K):
    """Physical conic matrix K -> kernel (e,b): det-normalize K to det=1 first."""
    M = K / np.sqrt(np.linalg.det(K))
    return metric_to_eb(M)


def local_tip_boundary_x(V, y0, cfun, e, b, sc, s_of_tau, V0):
    """EXACT xV boundary of the local_tip elliptic field on a horizontal cut
    y=y0:  (u,v) = L.(x-cx, y0-cy);  |L(x-c)|^2 = sc^2 * s(V), quadratic in x.
    Chord midpoint x0(V) = cx - [b e^-e/(e^2e+b^2)] (y0-cy), so the cut tilt
    dx0/dV = cx' + [b e^-e/(e^2e+b^2)] cy' — equals cx' ONLY if b=0 or cy'=0
    (or a suitably moving cut).  An ellipse does not rotate because its
    centre moves: orientation (e,b) vs chord-midpoint slope vs the apparent
    tilt of an egg-shaped contour must be distinguished."""
    ee = np.exp(e)
    cx, cy = cfun(V)
    w = (y0 - cy) / ee
    A_ = ee * ee + b * b
    S = sc * sc * s_of_tau(V)
    disc = A_ * S - ee * ee * w * w
    ok = disc >= 0
    x0 = cx - b * w / A_
    dx = np.sqrt(np.maximum(disc, 0.)) / A_
    return np.where(ok, x0 - dx, np.nan), np.where(ok, x0 + dx, np.nan)


# ------------------------------------------------------------------ check ---
def numeric_rho_of_V(V, es, h, H, Q, R, P, Lam):
    """Reference: brentq inversion of es*V*f(s) = Lam in s (positive branch)."""
    fun = lambda s: es * V * f_field(s, h, H, Q, R, P) - Lam
    if fun(0.) <= 0:
        return np.nan
    hi, k = 1., 0
    while fun(hi) > 0 and k < 200:
        hi *= 2; k += 1
    return np.sqrt(brentq(fun, 0., hi, xtol=1e-13))


def stage(name, h, H, Q, P, R0, es, Lam, V0_target=1.6):
    """Stage parameters with R rescaled so the vertex sits at V0_target —
    same compensation logic as anchored_tip_opening.py: isolates SHAPE."""
    g0 = g_field(0., h, H, Q)
    R = (Lam / V0_target - es * P) / (es * g0)
    assert R > 0, f'{name}: compensation needs R<0 (plate alone exceeds vertex)'
    return dict(name=name, h=h, H=H, Q=Q, P=P, R=R, es=es, Lam=Lam)


# ============================================================================
#  NUMERIC VERIFICATION — exact kernel field vs analytic curves
# ============================================================================
def kernel_phi(u, cs, h, H, R, P):
    """The full exact tip field (multipole replica; V factored out)."""
    return multipole_field(u, cs, h, H, R, P)


def extract_ring(PhiFun, level, lim=45., n=800):
    """Longest closed iso-contour Phi=level on a [-lim,lim]^2 grid -> (m,2) pts."""
    xs = np.linspace(-lim, lim, n)
    X, Y = np.meshgrid(xs, xs)
    Z = PhiFun(np.stack([X, Y], -1))
    if not (Z.min() < level < Z.max()):
        return None                                             # level outside window — honest None, no mpl warning
    fig, ax = plt.subplots()
    q = ax.contour(X, Y, Z, levels=[level])
    plt.close(fig)
    best = None
    for v in q.allsegs[0]:
        if len(v) > 20 and np.linalg.norm(v[0] - v[-1]) < 0.3 and (best is None or len(v) > len(best)):
            best = v
    return best


def cut_boundary_exact(cs, h, H, R, P, es, Lam, V, y0=0., xlim=80., axis='x'):
    """Exact xV (axis='x', fixed y=y0) or yV (axis='y', fixed x=y0) branches:
    roots of Phi=cut level. Returns the pair of roots bracketing the origin."""
    lam = Lam / (es * V)
    if axis == 'x':
        f = lambda t: kernel_phi(np.stack([t, np.full_like(t, y0)], -1), cs, h, H, R, P) - lam
    else:
        f = lambda t: kernel_phi(np.stack([np.full_like(t, y0), t], -1), cs, h, H, R, P) - lam
    r = []
    for xa, xb in [(-xlim, -1e-3), (1e-3, xlim)]:
        grid = np.linspace(xa, xb, 4000)
        fv = f(grid)
        idx = np.where(np.sign(fv[:-1]) * np.sign(fv[1:]) < 0)[0]
        r.append(brentq(f, grid[idx[0]], grid[idx[0] + 1]) if len(idx) else np.nan)
    return r[0], r[1]


def V_of_cut(t, y0, cs, h, H, R, P, es, Lam, axis='x'):
    """EXPLICIT exact cut boundary: V(t) = Lam/(es*Phi(t,y0)) — the curve drawn
    on an xV/yV scan is a graph, closed form for EVERY parameter set."""
    if axis == 'x':
        u = np.stack([np.atleast_1d(t), np.full_like(np.atleast_1d(t), y0)], -1)
    else:
        u = np.stack([np.full_like(np.atleast_1d(t), y0), np.atleast_1d(t)], -1)
    return Lam / (es * kernel_phi(u, cs, h, H, R, P))


def conic_cut(u0, K, S, v0, axis='x'):
    """Conic boundary on a cut: (u-u0)'K(u-u0)=S with the orthogonal coordinate
    fixed at v0 -> scalar quadratic, closed form pair around u0[axis]."""
    j = 0 if axis == 'x' else 1
    k = 1 - j
    dv = v0 - u0[k]
    A_, B_, C_ = K[j, j], 2 * K[j, k] * dv, K[k, k] * dv * dv - S
    disc = B_ * B_ - 4 * A_ * C_
    if disc < 0:
        return np.nan, np.nan
    tc = u0[j] - B_ / (2 * A_)
    dt = np.sqrt(disc) / (2 * A_)
    return tc - dt, tc + dt


# ============================================================================
#  ONE-SITE PME SIMULATION MAPS + analytic-curve overlay (the visual check)
#
#  occ_map is the SUBSTRATE-EQUILIBRIUM approximation: electron occupation
#  f(E) = 1/(1+exp(E/kT)) with E = w + es*V*Phi(u).  The exact stationary
#  two-state solution of the PME8 rate model is the coupling-weighted
#  two-lead form (occ_two_lead below); for the fitted weak tip coupling
#  (exp(-2*beta*h) ~ 2e-7) the two agree to ~1e-7, but they are NOT
#  identical in general.  The GPU maps (verify_pme_gpu*) are the reference.
# ============================================================================
def occ_map(u, V, cs, h, H, R, P, es, w, kT=0.008):
    """One-site electron occupation, substrate-equilibrium approximation:
    p_e = f(E) = 1/(1+exp(E/kT)), E = w + es*V*Phi.  Hole (charged)
    fraction is 1-p_e.  Neglects the tip-lead channel — see occ_two_lead."""
    E = w + es * V * multipole_field(u, cs, h, H, R, P)
    return 1. / (1. + np.exp(np.clip(E / kT, -60, 60)))


def occ_two_lead(E, mu_T, kT_S, kT_T, gS, gT_t2):
    """EXACT stationary electron occupation of one level coupled to two
    leads (PME8 2-state solution):  p = (gS*fS + gT*t^2*fT)/(gS + gT*t^2),
    f_l = fermi(E, mu_l, T_l), mu_S = 0, mu_T = v_tips, gT_t2 = Gamma1*t^2."""
    fS = 1. / (1. + np.exp(np.clip(E / kT_S, -60, 60)))
    fT = 1. / (1. + np.exp(np.clip((E - mu_T) / kT_T, -60, 60)))
    return (gS * fS + gT_t2 * fT) / (gS + gT_t2)


def ring_cut_crossings(rp, v0, axis='x', tol=0.6):
    """Crossings of the algebraic ring with the cut line (y=v0 for 'x',
    x=v0 for 'y'): walk angle-sorted ring points, linear-interpolate where
    the orthogonal coordinate changes sign. Returns sorted crossing coords."""
    j = 1 if axis == 'x' else 0
    k = 1 - j
    d = rp[:, j] - v0
    out = []
    for i in range(len(rp)):
        i2 = (i + 1) % len(rp)
        if d[i] == 0 or (d[i2] != d[i] and d[i] * d[i2] < 0):
            t = -d[i] / (d[i2] - d[i]) if d[i2] != d[i] else 0.
            out.append(rp[i, k] + t * (rp[i2, k] - rp[i, k]))
    return np.sort(out)


def anchored_y_quadrupole_chords(radii_A, offsets_A, cs, h, H, R, P,
                                  fraction, ell=1., axis='y'):
    """Effective Qyy deformation with frozen x-axis radius calibration.

    The supplied radial radii set levels of the reference radial field.
    Qyy=fraction*Qcritical is added to that field. A y metric compensation
    preserves the reference vertex curvature; x-axis intersections remain
    exactly the supplied radii. This is a calibrated effective deformation,
    not inference of a complete physical tip from the radius calibration.
    Return physical half-chords (n_offsets,n_radii) [A].
    """
    cs=np.asarray(cs,float)
    if np.any(cs[[1,2,4,5,7,8,9]] != 0):
        raise ValueError('reference field must be radially symmetric')
    if not np.isfinite(fraction) or fraction>=1. or ell<=0:
        raise ValueError('fraction must be finite and <1, ell positive')
    # Full radial stiffness, including axial pz/Qzz. No lateral trace is
    # discarded. The finite difference is confined to this local anchor.
    eps=1e-4
    f0=float(multipole_field(np.array([0.,0.]),cs,h,H,R,P))
    f1=(float(multipole_field(np.array([np.sqrt(eps),0.]),cs,h,H,R,P))-f0)/eps
    C0=float(ABC_decompose(np.asarray(0.),cs,h,H)[2])
    if f1>=0 or C0<=0 or R<=0:
        raise ValueError('reference needs negative radial stiffness and positive R*C0')
    q=-f1/(R*C0)*fraction
    trial=cs.copy();trial[5]=q
    stretch=1./np.sqrt(1.-fraction)
    radii=np.asarray(radii_A,float);offsets=np.asarray(offsets_A,float)
    levels=multipole_field(np.stack([np.nan_to_num(radii),np.zeros_like(radii)],-1),cs,h,H,R,P)
    normal=offsets[:,None]*np.ones((len(offsets),len(radii)))
    if axis=='x': normal=normal*stretch/ell
    elif axis!='y': raise ValueError('axis must be x or y')
    def residual(t):
        points=np.stack([normal,t],-1) if axis=='y' else np.stack([t,normal],-1)
        return multipole_field(points,trial,h,H,R,P)-levels[None,:]
    lo=np.zeros_like(normal);hi=np.full_like(normal,max(100.,20.*float(np.nanmax(radii))))
    valid=np.isfinite(radii)[None,:] & (residual(lo)>0) & (residual(hi)<0)
    for _ in range(44):
        mid=.5*(lo+hi);positive=residual(mid)>0
        lo=np.where(positive,mid,lo);hi=np.where(positive,hi,mid)
    half=.5*(lo+hi)
    if axis=='y':half=half*ell/stretch
    return np.where(valid,half,np.nan),dict(Qyy_A2=float(q),y_metric_stretch=float(stretch),curvature_fraction=float(fraction))
