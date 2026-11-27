"""pyOpenCL backend for the exact even-multipole tip field.

One GPU thread per (env, center, voltage) does the whole bracket-scan +
bisection internally, so a panel's worth of chords is a single launch.
Falls back to the NumPy path in ring_surface when no fp64-capable device
or pyopencl is available. Field conventions match multipole_value_gradient:
image-aligned tip-plane coordinates in Angstrom, Qxy counted once.
"""
import numpy as np

_KERNEL_SRC = r'''
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

inline double mfield(double x, double y, __constant double *prm)
{
    // prm: h, -, Q, R, P, -, mirror_on, H, qxx, qyy, qxy, f0
    double s = x * x + y * y;
    double a = s + prm[0] * prm[0];
    double ra = rsqrt(a);
    double g = ra + prm[2] * prm[0] * prm[0] * ra / (a * a);
    double C = ra / (a * a);
    if (prm[6] > 0.) {
        double b = s + prm[7] * prm[7];
        double rb = rsqrt(b);
        g -= rb + prm[2] * prm[7] * prm[7] * rb / (b * b);
        C -= rb / (b * b);
    }
    double quad = prm[8] * x * x + prm[9] * y * y + prm[10] * x * y;
    return prm[3] * (g + C * quad) + prm[4];
}

// field + d/dt along the cut direction (dvx,dvy) — for Newton refinement.
inline double mfield_ddt(double x, double y, double dvx, double dvy,
                         __constant double *prm, double *ddt)
{
    double s = x * x + y * y;
    double a = s + prm[0] * prm[0];
    double ra = rsqrt(a);
    double ra2 = ra * ra, ra3 = ra2 * ra, ra5 = ra3 * ra2, ra7 = ra5 * ra2;
    double g = ra + prm[2] * prm[0] * prm[0] * ra5;
    double C = ra5, Cp = -2.5 * ra7;
    double gp = -.5 * ra3 - 2.5 * prm[2] * prm[0] * prm[0] * ra7;
    if (prm[6] > 0.) {
        double b = s + prm[7] * prm[7];
        double rb = rsqrt(b);
        double rb2 = rb * rb, rb3 = rb2 * rb, rb5 = rb3 * rb2, rb7 = rb5 * rb2;
        g -= rb + prm[2] * prm[7] * prm[7] * rb5;
        C -= rb5;  Cp += 2.5 * rb7;
        gp += .5 * rb3 + 2.5 * prm[2] * prm[7] * prm[7] * rb7;
    }
    double qtx = prm[8] * x + .5 * prm[10] * y;
    double qty = .5 * prm[10] * x + prm[9] * y;
    double quad = prm[8] * x * x + prm[9] * y * y + prm[10] * x * y;
    double f = gp + Cp * quad;
    *ddt = 2. * prm[3] * (f * (x * dvx + y * dvy) + C * (qtx * dvx + qty * dvy));
    return prm[3] * (g + C * quad) + prm[4];
}

// fp32 twin for the bracket scan — only sign changes are needed there
inline float mfieldf(float x, float y, __constant double *prm)
{
    float s = x * x + y * y;
    float h = (float)prm[0];
    float a = s + h * h;
    float ra = rsqrt(a);
    float g = ra + (float)prm[2] * h * h * ra / (a * a);
    float C = ra / (a * a);
    if (prm[6] > 0.) {
        float H = (float)prm[7];
        float b = s + H * H;
        float rb = rsqrt(b);
        g -= rb + (float)prm[2] * H * H * rb / (b * b);
        C -= rb / (b * b);
    }
    float quad = (float)prm[8] * x * x + (float)prm[9] * y * y + (float)prm[10] * x * y;
    return (float)prm[3] * (g + C * quad) + (float)prm[4];
}

// safeguarded Newton: quadratic convergence while a step stays in [lo,hi],
// bisection otherwise. ~8 evals vs 40 bisection iterations.
inline double root_refine(double lo, double hi, double level,
                          double q0x, double q0y, double dvx, double dvy,
                          __constant double *prm)
{
    double ddt;
    double flo = mfield_ddt(q0x + lo * dvx, q0y + lo * dvy, dvx, dvy, prm, &ddt) - level;
    double t = .5 * (lo + hi);
    for (int it = 0; it < 48; it++) {
        double fm = mfield_ddt(q0x + t * dvx, q0y + t * dvy, dvx, dvy, prm, &ddt) - level;
        if ((fm >= 0.) == (flo >= 0.)) { lo = t; flo = fm; } else hi = t;
        double tn = t - fm / ddt;
        if (!(tn > lo && tn < hi)) tn = .5 * (lo + hi);   // NaN/out-of-bracket -> bisect
        t = tn;
        if (hi - lo < 1e-10 * (1. + fabs(t))) break;
    }
    return t;
}

// thread (ie,ic,iv): scan the offset grid along the cut line, bisect the
// first and last crossings; >2 roots -> flag (host raises), else NaN.
__kernel void chord_roots(
        int nc, int nv, int no,
        __global const double *cents,   // (nc,2) px
        __global const double *volts,   // (nv)
        __global const double *envs,    // (ne) V
        __global const double *offs,    // (no) offsets [A]
        __constant double *prm,
        __constant double *geo,         // ax,ay,dvx,dvy,dx,dy,drx,dry,V0,ppa,B00,B01,B11
        __global double *out_mid,
        __global double *out_half,
        __global int *nroots)
{
    int ie = get_global_id(0), ic = get_global_id(1), iv = get_global_id(2);
    int o = (ie * nc + ic) * nv + iv;
    double V = volts[iv], env = envs[ie];
    double V0 = geo[8], ppa = geo[9];
    if (!(V > V0 + env)) { out_mid[o] = NAN; out_half[o] = NAN; nroots[o] = 0; return; }
    double dvx = geo[2], dvy = geo[3];
    double q0x = (geo[0] - cents[2 * ic]     - geo[4] - (V - V0) * geo[6]) / ppa;
    double q0y = (geo[1] - cents[2 * ic + 1] - geo[5] - (V - V0) * geo[7]) / ppa;
    double B00 = geo[10], B01 = geo[11], B11 = geo[12];
    double t0 = -(q0x * (B00 * dvx + B01 * dvy) + q0y * (B01 * dvx + B11 * dvy))
               / (dvx * (B00 * dvx + B01 * dvy) + dvy * (B01 * dvx + B11 * dvy));
    float level = (float)((V0 + env) / V * prm[11]);
    float f_prev = mfieldf((float)(q0x + (t0 + offs[0]) * dvx),
                           (float)(q0y + (t0 + offs[0]) * dvy), prm) - level;
    int cnt = 0, kfirst = -1, klast = -1;
    for (int k = 1; k < no; k++) {
        double t = t0 + offs[k];
        float f = mfieldf((float)(q0x + t * dvx), (float)(q0y + t * dvy), prm) - level;
        if ((f >= 0.f) != (f_prev >= 0.f)) { cnt++; if (kfirst < 0) kfirst = k - 1; klast = k - 1; }
        f_prev = f;
    }
    nroots[o] = cnt;
    if (cnt != 2) { out_mid[o] = NAN; out_half[o] = NAN; return; }
    double lev64 = (V0 + env) / V * prm[11];
    double e0 = root_refine(t0 + offs[kfirst], t0 + offs[kfirst + 1], lev64, q0x, q0y, dvx, dvy, prm);
    double e1 = root_refine(t0 + offs[klast],  t0 + offs[klast + 1],  lev64, q0x, q0y, dvx, dvy, prm);
    out_mid[o] = (e0 + e1) * .5 * ppa;
    out_half[o] = (e1 - e0) * .5 * ppa;
}

// thread (ie,ith): radial scan from the field centre, single crossing
__kernel void radial_roots(
        int nth, int nr,
        __global const double *rays,    // (nth,2) unit
        __global const double *radii,   // (nr) [A]
        __global const double *envs,    // (ne) V
        __constant double *prm,
        __constant double *geo,         // V, V0, ppa
        __global double *out_rho,       // (ne,nth) px
        __global int *nroots)
{
    int ie = get_global_id(0), it = get_global_id(1);
    int o = ie * nth + it;
    double V = geo[0], V0 = geo[1];
    double env = envs[ie];
    if (!(V > V0 + env)) { out_rho[o] = NAN; nroots[o] = 0; return; }
    double level = (V0 + env) / V * prm[11];
    double rx = rays[2 * it], ry = rays[2 * it + 1];
    double f_prev = mfield(radii[0] * rx, radii[0] * ry, prm) - level;
    int cnt = 0, kc = -1;
    for (int k = 1; k < nr; k++) {
        double f = mfield(radii[k] * rx, radii[k] * ry, prm) - level;
        if ((f >= 0.) != (f_prev >= 0.)) { cnt++; kc = k - 1; }
        f_prev = f;
    }
    nroots[o] = cnt;
    if (cnt != 1) { out_rho[o] = NAN; return; }
    double lo = radii[kc], hi = radii[kc + 1];
    double flo = mfield(lo * rx, lo * ry, prm) - level;
    for (int it = 0; it < 40; it++) {
        double mid = (lo + hi) * .5;
        double fm = mfield(mid * rx, mid * ry, prm) - level;
        bool same = (fm >= 0.) == (flo >= 0.);
        lo = same ? mid : lo; hi = same ? hi : mid;
        if (same) flo = fm;
    }
    out_rho[o] = (lo + hi) * .5 * geo[2];
}

// batched field values: q (n,2) A -> val (n)
__kernel void field_vals(int n,
        __global const double *q,
        __constant double *prm,
        __global double *val)
{
    int i = get_global_id(0);
    if (i >= n) return;
    val[i] = mfield(q[2 * i], q[2 * i + 1], prm);
}

// same-ring membership: point ic,ith of env ie inside site jc's field region.
// Broadcast is done on-device — no (ne,nc,nth,nc,2) q array crosses the bus.
__kernel void inside_batch(
        int nc, int nth,
        __global const double *pts,     // (ne,nc,nth,2) px
        __global const double *mov,     // (nc,2) px (moving site centers)
        __global const double *envs,    // (ne) V
        __constant double *prm,
        __constant double *geo,         // V, V0, ppa, f0
        __global uchar *inside)         // (ne,nc,nth,nc)
{
    int ie = get_global_id(0), iit = get_global_id(1), jc = get_global_id(2);
    int ic = iit / nth, it = iit - ic * nth;      // flat (ic,it) — max 3 dims
    int o = (iit * nc) + jc + ie * (nc * nth * nc);
    double V = geo[0], V0 = geo[1], ppa = geo[2], f0 = geo[3];
    double env = envs[ie];
    int pi = (ie * nc * nth + iit) * 2;
    double f = mfield((pts[pi] - mov[2 * jc]) / ppa, (pts[pi + 1] - mov[2 * jc + 1]) / ppa, prm);
    inside[o] = (uchar)((f * V > (V0 + env) * f0) && (V > V0 + env));
}
'''

_CL = None
_CL_FAILED = None


def _cl():
    """Lazy (ctx, queue, kernels). None when pyopencl or an fp64 device is absent."""
    global _CL, _CL_FAILED
    if _CL is not None or _CL_FAILED:
        return _CL
    try:
        import pyopencl as cl
        devs = [d for p in cl.get_platforms() for d in p.get_devices()
                if 'cl_khr_fp64' in d.extensions]
        if not devs:
            raise RuntimeError('no cl_khr_fp64 device')
        devs.sort(key=lambda d: 'nvidia' not in d.platform.name.lower())
        ctx = cl.Context(devs[:1])
        queue = cl.CommandQueue(ctx)
        prg = cl.Program(ctx, _KERNEL_SRC).build()
        _CL = dict(ctx=ctx, q=queue,
                   chord=cl.Kernel(prg, 'chord_roots'),
                   radial=cl.Kernel(prg, 'radial_roots'),
                   field=cl.Kernel(prg, 'field_vals'),
                   inside=cl.Kernel(prg, 'inside_batch'))
    except Exception as e:
        _CL_FAILED = e
        print(f'[multipole_cl] OpenCL unavailable, NumPy path: {e}', flush=True)
        _CL = None
    return _CL


def _prm(iso, f0):
    from .surface import iso_geom
    h, H, Q, R, P = iso_geom(iso)
    return np.array([h, 0., Q, R, P, 0., 1. if np.isfinite(H) else 0.,
                     H if np.isfinite(H) else 0.,
                     iso.get('qxx', 0.), iso.get('qyy', 0.), iso.get('qxy', 0.), f0])


_BUF_CACHE = {}


def _buf(c, arr, const=False):
    """Small-arg device buffer, cached by content — identical arrays across
    successive widget updates (centers/volts/envs/offsets/prm) reuse one
    buffer instead of re-uploading every redraw. Large inputs (point clouds)
    always differ -> fresh buffer, no hashing cost."""
    import pyopencl as cl
    a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
    if a.nbytes <= 65536:
        key = a.tobytes()
        b = _BUF_CACHE.get(key)
        if b is None:
            if len(_BUF_CACHE) > 96:            # bound growth across edit sessions
                _BUF_CACHE.clear()
            b = cl.Buffer(c['ctx'], cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=a)
            _BUF_CACHE[key] = b
        return b
    return cl.Buffer(c['ctx'], cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=a)


def chords_cl(dv, anchor, vv, envs, centers, d, iso, ppa, drift=None):
    """(mid, half) (ne,nc,nv) px for all env copies in ONE launch.
    nroots: >2 marks unsupported topology (host must raise like the NumPy path)."""
    from .surface import iso_bottom_metric, multipole_value_gradient
    c = _cl()
    import pyopencl.array as ca
    vv = np.atleast_1d(np.asarray(vv, float))
    envs = np.atleast_1d(np.asarray(envs, float))
    centers = np.asarray(centers, float)
    drift = np.array([d['s'], d['sy']]) if drift is None else np.asarray(drift, float)
    B = iso_bottom_metric(iso)
    f0 = multipole_value_gradient(np.zeros(2), iso)[0]
    rmax = float(iso.get('rmax_A', 600.))
    h = float(iso['h'])
    offs = np.r_[-np.geomspace(rmax, h * 1e-7, 64), 0., np.geomspace(h * 1e-7, rmax, 64)]
    geo = np.array([anchor[0], anchor[1], dv[0], dv[1], d['dx'], d['dy'],
                    drift[0], drift[1], d['V0'], ppa, B[0, 0], B[0, 1], B[1, 1]])
    ne, nc, nv = len(envs), len(centers), len(vv)
    mid = ca.empty(c['q'], (ne, nc, nv), np.float64)
    half = ca.empty(c['q'], (ne, nc, nv), np.float64)
    nroots = ca.empty(c['q'], (ne, nc, nv), np.int32)
    c['chord'](c['q'], (ne, nc, nv), None,
               np.int32(nc), np.int32(nv), np.int32(len(offs)),
               _buf(c, centers), _buf(c, vv), _buf(c, envs), _buf(c, offs),
               _buf(c, _prm(iso, f0)), _buf(c, geo),
               mid.data, half.data, nroots.data)
    return mid.get(), half.get(), nroots.get()


def outlines_cl(V, envs, d, iso, ppa, nth=97):
    """Relative ring outlines (ne,nth,2) px about the field centre.
    nroots: >1 marks unsupported topology, 0 with partial coverage flags open contour."""
    from .surface import multipole_value_gradient
    c = _cl()
    import pyopencl.array as ca
    envs = np.atleast_1d(np.asarray(envs, float))
    th = np.linspace(0, 2 * np.pi, nth)
    rays = np.column_stack((np.cos(th), np.sin(th)))
    f0 = multipole_value_gradient(np.zeros(2), iso)[0]
    radii = np.r_[0., np.geomspace(float(iso['h']) * 1e-7, float(iso.get('rmax_A', 600.)), 128)]
    geo = np.array([float(V), d['V0'], ppa])
    ne = len(envs)
    rho = ca.empty(c['q'], (ne, nth), np.float64)
    nroots = ca.empty(c['q'], (ne, nth), np.int32)
    c['radial'](c['q'], (ne, nth), None,
                np.int32(nth), np.int32(len(radii)),
                _buf(c, rays), _buf(c, radii), _buf(c, envs),
                _buf(c, _prm(iso, f0)), _buf(c, geo), rho.data, nroots.data)
    rho_h, nr = rho.get(), nroots.get()
    pts = rays[None, :, :] * rho_h[:, :, None]
    return pts, nr


def inside_batch_cl(pts, moving, envs, V, V0, ppa, iso):
    """(ne,nc,nth,nc) bool mask — point of env ie's ring inside site jc's region.
    Identical semantics to surface_inside's multipole branch, one launch."""
    from .surface import multipole_value_gradient
    c = _cl()
    import pyopencl.array as ca
    pts = np.ascontiguousarray(np.asarray(pts, float))
    ne, nc, nth = pts.shape[:3]
    f0 = multipole_value_gradient(np.zeros(2), iso)[0]
    geo = np.array([float(V), float(V0), float(ppa), f0])
    out = ca.empty(c['q'], (ne, nc, nth, nc), np.uint8)
    c['inside'](c['q'], (ne, nc * nth, nc), None,
                np.int32(nc), np.int32(nth),
                _buf(c, pts), _buf(c, moving), _buf(c, np.atleast_1d(envs)),
                _buf(c, _prm(iso, f0)), _buf(c, geo), out.data)
    return out.get().astype(bool)


def field_cl(q, iso):
    """Phi(q) for (...,2) Å points -> (...,) field values in one launch."""
    from .surface import multipole_value_gradient
    c = _cl()
    import pyopencl.array as ca
    qa = np.ascontiguousarray(np.asarray(q, float))
    shp = qa.shape[:-1]
    n = int(np.prod(shp)) if shp else 1
    f0 = multipole_value_gradient(np.zeros(2), iso)[0]
    val = ca.empty(c['q'], (n,), np.float64)
    c['field'](c['q'], (n,), None, np.int32(n),
               _buf(c, qa.reshape(n, 2)), _buf(c, _prm(iso, f0)), val.data)
    return val.get().reshape(shp)
