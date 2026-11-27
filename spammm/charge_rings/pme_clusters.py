"""Fixed-parameter finite-cluster PME8 reproduction of charging-ring data.

This module simulates a fitted vector-contact charging-ring model and renders
experiment/simulation comparisons. It is system-agnostic: the parameter JSON,
aligned image cube, cut arrays, optional guide overlays, and output directory
are all explicit caller inputs. No experiment-specific values are stored here.

Physical approximation: at every tip position the eight electrostatically most
relevant lattice sites are selected from a finite periodic pool and treated as
one independent PME8 cluster. Sites outside the cluster are approximated as
unoccupied; the run metadata reports bounds for that omission. This is a
validation/reproduction tool for a fitted model, not a replacement for the
fitting stage.

Expected parameter schema is `standalone_spatial_contacts_v1`-like:
`electrostatics`, `shape`, `geometry`, `reference_onsite_eV`, `couplings_eV`,
`contacts`, `voltage`, `transport`, `kernel`, `solver`, and `cuts`. Lengths in
the scan geometry are scan length units (normally angstrom); pixel conversion
uses `geometry.pixels_per_scan_unit`. The exact meaning of each key is documented
in `TUTORIAL_PME_REPRODUCTION.md`.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit

KB = 8.617333262e-5  # eV/K


class ScanFrameImageModel:
    """Pixel-to-physical adapter for the scan frame used by reproduction bundles."""

    def __init__(self, shape_img, pixels_per_scan_unit, height):
        self.H, self.W = (int(x) for x in shape_img)
        self.ppa = float(pixels_per_scan_unit)
        self.height = float(height)

    def image_to_physical(self, xy):
        xy = np.asarray(xy, float)
        out = np.empty((len(xy), 3), dtype=float)
        out[:, 0] = (xy[:, 0] - (self.W - 1)/2)/self.ppa
        out[:, 1] = -(xy[:, 1] - (self.H - 1)/2)/self.ppa
        out[:, 2] = self.height
        return out


def radial_field(rho, p):
    """Mirror/plate radial gating field used by the fitted analytic model."""
    iso = p['electrostatics']
    h, H, Q = iso['h'], iso['h'] - 2*iso['zV0'], iso['qzz']
    r = np.sqrt(np.asarray(rho)**2 + h*h)
    ri = np.sqrt(np.asarray(rho)**2 + H*H)
    return iso['R']*((1 + Q*h*h/r**4)/r - (1 + Q*H*H/ri**4)/ri) - iso['zV0']/(h + iso['zVd'] - iso['zV0'])


def shape_metric(p):
    """In-plane ellipse rotation/aspect matrix used for tip coordinates."""
    a = np.deg2rad(p['shape']['phi'])
    c, s = np.cos(a), np.sin(a)
    ell = p['shape']['ell']
    return np.array([[c, -s, 0.], [-s/ell, -c/ell, 0.], [0., 0., 1.]])


def voltage_drift(vg, p):
    """Bias-dependent lateral tip drift in scan length units."""
    z = p['shape']
    d = np.array([z['s'], z['sy']])*(np.asarray(vg)[..., None] - z['V0']) + np.array([z['dx'], z['dy']])
    return d*np.array([1., -1.])/p['geometry']['pixels_per_scan_unit']


def validate_reproduction_params(p):
    """Fail-loud schema validation; returns the number of basis types."""
    for key in ('electrostatics', 'shape', 'geometry', 'reference_onsite_eV', 'couplings_eV', 'contacts', 'voltage', 'transport', 'kernel', 'solver', 'cuts'):
        if key not in p:
            raise KeyError(f'parameter file missing required section {key!r}')
    g = p['geometry']
    for key in ('basis_scan', 'cell_scan', 'pixels_per_scan_unit'):
        if key not in g:
            raise KeyError(f'geometry missing required key {key!r}')
    nb = len(p['reference_onsite_eV'])
    if len(g['basis_scan']) != nb:
        raise ValueError('basis_scan length must equal reference_onsite_eV length')
    if np.asarray(g['cell_scan']).shape != (2, 2):
        raise ValueError('cell_scan must be a 2x2 row-vector matrix')
    active = int(p['solver'].get('active_sites', 8))
    if active != 8:
        raise ValueError('this finite-cluster reproduction currently requires solver.active_sites=8')
    r = p['solver'].get('pool_cell_range', [-2, 2])
    if len(r) != 2 or int(r[0]) > int(r[1]):
        raise ValueError('solver.pool_cell_range must be [min,max]')
    if len(p['contacts']) == 0 or len(p['cuts']) == 0:
        raise ValueError('contacts and cuts must be non-empty')
    for c in p['contacts'] + p['cuts']:
        for key in ('id', 'i', 'j', 'shift', 'coupling'):
            if key not in c:
                raise KeyError(f'contact/cut {c!r} missing key {key!r}')
    if len(p['kernel'].get('coefficients', ())) != 10:
        raise ValueError('kernel.coefficients must contain the 10 multipole coefficients')
    if len(p['kernel'].get('cpp', ())) < 9:
        raise ValueError('kernel.cpp must contain at least 9 transport/kernel scalars')
    return nb


def physical_graph(p):
    """Construct the finite lattice pool, onsite references, and sparse W matrix."""
    nb = validate_reproduction_params(p)
    g = p['geometry']
    basis, cell = np.array(g['basis_scan'], float), np.array(g['cell_scan'], float)
    r0, r1 = (int(x) for x in p['solver'].get('pool_cell_range', [-2, 2]))
    nodes = np.array([(i, a, b) for a in range(r0, r1 + 1) for b in range(r0, r1 + 1) for i in range(nb)], dtype=int)
    pool = np.c_[basis[nodes[:, 0]] + nodes[:, 1:]@cell, np.zeros(len(nodes))]
    law = {(d['i'], d['j'], *d['shift']): p['couplings_eV'][d['coupling']] for d in p['contacts']}
    W = np.zeros((len(nodes), len(nodes)))
    for a, (i, ca, cb) in enumerate(nodes):
        for b, (j, da, db) in enumerate(nodes[:a]):
            if i == j:
                continue
            key = (i, j, da - ca, db - cb) if i < j else (j, i, ca - da, cb - db)
            W[a, b] = W[b, a] = law.get(key, 0.)
    ref = np.array(p['reference_onsite_eV'], float)[nodes[:, 0]]
    return pool, ref, W, nodes


def cluster_current(solver, tips, mu, gate, pool, ref, W, active, cpp, order, cs, rots):
    """Evaluate independent eight-site clusters, grouping repeated active sets."""
    active = np.sort(active, axis=1)
    groups, inv = np.unique(active, axis=0, return_inverse=True)
    currents = np.empty(len(tips))
    minp, norm = 1., 0.
    for k, ids in enumerate(groups):
        sel = np.flatnonzero(inv == k)
        ww = W[np.ix_(ids, ids)]
        sites = np.c_[pool[ids], ref[ids] - ww.sum(1)]
        I, _, _, P, _ = solver.scan_current_tip(tips[sel], mu[sel], sites, cpp, order, cs,
                                                rots=rots[ids], Wij=ww, Vtips_gate=gate[sel],
                                                return_probs=True, apply_validity_cut=False)
        mn, ne = float(P.min()), float(abs(P.sum(1) - 1).max())
        if not np.isfinite(I).all() or not np.isfinite(P).all() or mn < -1e-5 or ne > 1e-5:
            raise FloatingPointError(f'invalid stationary probabilities: minP={mn}, normalization={ne}')
        currents[sel] = I
        minp, norm = min(minp, mn), max(norm, ne)
    return currents, dict(min_probability=minp, max_normalization_error=norm)


class ClusterScan:
    """Fixed-parameter finite-cluster PME8 scan engine.

    The solver is constructed lazily here rather than at module import. Pass an
    existing solver in tests or repeated batch use; otherwise a GMRES/double
    PauliSolverCL8 is created with the requested OpenCL vendor.
    """

    def __init__(self, params, temperature, vendor='nvidia', solver=None, gmres_workspace_bytes=256 << 20):
        validate_reproduction_params(params)
        if temperature <= 0:
            raise ValueError('temperature must be positive')
        self.p, self.temperature = params, float(temperature)
        self.pool, self.ref, self.W, self.nodes = physical_graph(params)
        self.Wcsr = csr_matrix(self.W)
        self.basis = np.array(params['geometry']['basis_scan'], float)
        self.cell = np.array(params['geometry']['cell_scan'], float)
        self.invc = np.linalg.inv(self.cell)
        self.M = shape_metric(params)
        self.rots = np.repeat(self.M[None], len(self.pool), axis=0)
        if solver is None:
            from spammm.quantum.PauliSolverCL8 import PauliSolverCL8
            z = params['solver']
            solver = PauliSolverCL8(nSingle=8, preferred_vendor=vendor, bPrint=False,
                                    max_iter=int(z.get('max_iter', 20000)), tol=float(z.get('tolerance', 1e-10)),
                                    stationary_method=z.get('method', 'gmres'), stationary_precision=z.get('precision', 'double'),
                                    gmres_workspace_bytes=int(gmres_workspace_bytes))
        self.s = solver
        self.s.set_lead(0, 0., KB*self.temperature)
        self.s.set_lead(1, 0., KB*self.temperature)
        self.cpp = np.array(params['kernel']['cpp'], dtype=np.float32)
        self.cs = np.array(params['kernel']['coefficients'], dtype=np.float32)
        self.diag, self.maxhole, self.maxshift = [], 0., 0.

    def current(self, vs, tips):
        """Stationary current at sample biases `vs` and physical tip positions."""
        p = self.p
        vs = np.broadcast_to(vs, len(tips))
        vg = p['voltage']['alpha']*(-vs) + p['voltage']['offset']
        pts = np.array(tips, copy=True)
        pts[:, :2] -= voltage_drift(vg, p)
        pts[:, :2] -= np.floor((pts[:, :2] - self.basis[1])@self.invc)@self.cell
        q = (pts[:, None, :2] - self.pool[None, :, :2])@self.M[:2, :2].T
        e0 = self.ref + vg[:, None]*radial_field(np.linalg.norm(q, axis=-1), p)
        active = np.argpartition(e0, -8, axis=1)[:, -8:]
        outside = expit(e0/(self.temperature*KB))
        outside[np.arange(len(pts))[:, None], active] = 0.
        self.maxhole = max(self.maxhole, float(outside.max()))
        self.maxshift = max(self.maxshift, float(np.take_along_axis(outside@self.Wcsr, active, axis=1).max()))
        I, d = cluster_current(self.s, pts, -vs, vg, self.pool, self.ref, self.W, active,
                               self.cpp, p['kernel']['order'], self.cs, self.rots)
        self.diag.append(d)
        return I

    def derivative(self, vs, tips):
        """Central finite-difference dI/dV using the parameter-file half-step."""
        step = self.p['transport']['finite_difference_halfstep_V']
        vs = np.broadcast_to(vs, len(tips))
        return (self.current(vs + step, tips) - self.current(vs - step, tips))/(2*step)


def cut_guides(ax, c, tt, vg, p):
    """Exact radial inverse plus quadratic ellipse/line intersection for one cut."""
    rr = np.linspace(0, 80, 200001)
    ff = radial_field(rr, p)
    M = shape_metric(p)[:2, :2]
    u = np.array(c['direction'])
    z = voltage_drift(vg, p)
    origin = np.array(c['pi'])
    for bi, center in ((c['i'], c['pi']), (c['j'], c['pj'])):
        q = (origin - np.array(center) - z)@M.T
        v = u@M.T
        A, B = v@v, q@v
        for w, color in ((0., 'red'), (p['couplings_eV'][c['coupling']], 'cyan')):
            target = (-p['reference_onsite_eV'][bi] + w)/vg
            r = np.interp(target, ff[::-1], rr[::-1], left=np.nan, right=np.nan)
            disc = B*B - A*((q*q).sum(1) - r*r)
            root = np.sqrt(np.maximum(disc, 0.))
            for x in ((-B - root)/A, (-B + root)/A):
                good = (disc >= 0) & np.isfinite(r) & (x >= tt[0]) & (x <= tt[-1])
                ax.plot(np.where(good, x, np.nan), vg, color=color, lw=.6)


def _imshow_gray(ax, im, extent, origin):
    lo, hi = np.nanpercentile(im, [2, 98])
    ax.imshow(im, cmap='gray', origin=origin, extent=extent, vmin=lo, vmax=hi, interpolation='nearest')


def render_comparison(p, data, arrays, out, temperature, overlay=None):
    """Render experiment-vs-PME xy maps and contact cuts into `out`.

    `overlay` is an optional loaded npz with user-supplied xy strokes named
    `<frame>_<color>` and site labels named `labels_<basis>`. It is purely
    graphical; simulation output never depends on it.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    images = np.asarray(data['images'])
    H, W = images.shape[1:]
    colors = ['#ff5a5a', '#4da3ff', '#5dff6a', '#ffb000']
    for bare in (False, True):
        fig, axs = plt.subplots(2, len(arrays['Vs']), figsize=(25, 5.5), layout='constrained')
        axs = np.asarray(axs).reshape(2, -1)
        for j, v in enumerate(arrays['Vs']):
            for row, im in enumerate((images[j], arrays['maps'][j])):
                ax = axs[row, j]
                _imshow_gray(ax, im, [0, W - 1, H - 1, 0], 'upper')
                if overlay is not None and not bare:
                    for color in ('red', 'lime'):
                        key = f'{j}_{color}'
                        if key in overlay:
                            a = overlay[key]
                            ax.plot(a[:, 0], a[:, 1], color=color, lw=.5)
                    for bi in range(len(p['reference_onsite_eV'])):
                        key = f'labels_{bi}'
                        if key in overlay:
                            for x, y in overlay[key]:
                                ax.plot(x, y, '+', color=colors[bi % len(colors)], ms=3)
                                ax.text(x, y - 5, f'm{bi}', color=colors[bi % len(colors)], fontsize=5,
                                        ha='center', bbox=dict(facecolor='black', alpha=.6, pad=.2))
                ax.set(xlim=(0, W - 1), ylim=(H - 1, 0), xticks=[], yticks=[])
                ax.set_title(f'{"experiment" if row == 0 else "PME8"} {v:.2f} V', fontsize=8)
        fig.suptitle(f'finite-cluster PME8 reproduction · T={temperature:g} K' + ('' if overlay is not None and not bare else ' · no xy overlay'))
        name = out/('maps_bare.png' if bare else 'maps.png')
        fig.savefig(name, dpi=125)
        plt.close(fig)

    ids = [c['id'] for c in p['cuts']]
    written = []
    for group, st in enumerate(range(0, len(ids), 6), 1):
        sub = ids[st:st + 6]
        fig, axs = plt.subplots(2, len(sub), figsize=(4*len(sub), 8), layout='constrained')
        axs = np.asarray(axs).reshape(2, -1)
        for j, key in enumerate(sub):
            c = next(c for c in p['cuts'] if c['id'] == key)
            for row, (im, tt, vv) in enumerate(((data[key + '_exp'], data[key + '_t'], data['Vg']),
                                                (arrays[key + '_D'], arrays[key + '_t'], arrays['Vg']))):
                ax = axs[row, j]
                _imshow_gray(ax, im, [tt[0], tt[-1], vv[0], vv[-1]], 'lower')
                ax.set_aspect('auto')
                cut_guides(ax, c, tt, np.linspace(vv[0], vv[-1], 240), p)
                ax.set_title(f'{key} · {"experiment" if row == 0 else f"PME8 {temperature:g} K"}', fontsize=9)
                ax.set_xlabel('along contact [scan length units]')
                ax.set_ylabel('gate voltage [V]')
        name = out/f'cuts_{sub[0]}_{sub[-1]}.png'
        fig.savefig(name, dpi=135)
        plt.close(fig)
        written.append(name)
    return [out/'maps.png', out/'maps_bare.png', *written]


def simulate_arrays(p, data, temperature=None, vendor='nvidia', map_size=None, cut_size=96, voltage_size=64,
                    solver=None, gmres_workspace_bytes=256 << 20, verbose=True):
    """Run xy maps and all configured contact cuts; returns arrays and metadata.

    `map_size=None` evaluates every xy output pixel independently at the native
    experimental image pixels. An integer or `[nx,ny]` explicitly selects a
    smaller independent preview grid for fast regression; it is never tiled or
    interpolated into a larger image.
    """
    temperature = float(temperature if temperature is not None else p['transport']['temperature_K'])
    scan = ClusterScan(p, temperature, vendor, solver=solver, gmres_workspace_bytes=gmres_workspace_bytes)
    start = time.time()
    images = np.asarray(data['images'])
    H, W = images.shape[1:]
    ppa = p['geometry']['pixels_per_scan_unit']
    h = p['electrostatics']['h']
    sample_vs = np.asarray(data['Vs'] if 'Vs' in data else data['volts'], float)
    vg_exp = np.asarray(data['Vg'], float) if 'Vg' in data else p['voltage']['alpha']*(-sample_vs) + p['voltage']['offset']
    if map_size is None:
        from spammm.quantum.pme_lattice import native_image_positions
        nx, ny = W, H
        tips = native_image_positions(ScanFrameImageModel((H, W), ppa, h), (H, W))
    else:
        if np.isscalar(map_size):
            nx = ny = int(map_size)
        else:
            nx, ny = (int(x) for x in map_size)
        xpx, ypx = np.meshgrid(np.linspace(0, W - 1, nx), np.linspace(0, H - 1, ny))
        tips = np.c_[(xpx.ravel() - (W - 1)/2)/ppa, -(ypx.ravel() - (H - 1)/2)/ppa, np.full(xpx.size, h)]
    if nx < 1 or ny < 1:
        raise ValueError('map_size dimensions must be positive')
    arrays = dict(Vs=sample_vs, Vg=np.linspace(vg_exp[0], vg_exp[-1], int(voltage_size)), maps=[])
    for vs in sample_vs:
        arrays['maps'].append(scan.derivative(vs, tips).reshape(ny, nx))
        if verbose:
            print(f'map {vs:.3f} V', flush=True)
    arrays['maps'] = np.array(arrays['maps'])
    dense_vs = -(arrays['Vg'] - p['voltage']['offset'])/p['voltage']['alpha']
    for c in p['cuts']:
        t = np.linspace(c['t_min'], c['t_max'], int(cut_size))
        xy = np.array(c['pi']) + t[:, None]*np.array(c['direction'])
        tips = np.c_[np.tile(xy, (len(dense_vs), 1)), np.full(len(dense_vs)*len(t), h)]
        arrays[c['id'] + '_t'] = t
        arrays[c['id'] + '_D'] = scan.derivative(np.repeat(dense_vs, len(t)), tips).reshape(len(dense_vs), len(t))
        if verbose:
            print(f'cut {c["id"]}', flush=True)
    meta = dict(temperature_K=temperature, seconds_scan=time.time() - start,
                min_probability=min(x['min_probability'] for x in scan.diag),
                max_normalization_error=max(x['max_normalization_error'] for x in scan.diag),
                max_omitted_hole_bound=scan.maxhole, max_missing_interaction_bound_eV=scan.maxshift,
                solver_device=str(scan.s.queue.device.name), map_size=[int(nx), int(ny)], native_xy_pixels=map_size is None,
                cut_size=int(cut_size), voltage_size=int(voltage_size),
                gmres_workspace_bytes=int(gmres_workspace_bytes))
    return arrays, meta


def compare_arrays(arrays, reference):
    """Relative maximum absolute differences against a reference simulation npz."""
    errors = {}
    for k in reference.files:
        if k not in arrays:
            raise KeyError(f'simulation missing reference array {k!r}')
        if np.shape(arrays[k]) != np.shape(reference[k]):
            raise ValueError(f'{k}: shape {np.shape(arrays[k])} != reference {np.shape(reference[k])}')
        scale = max(float(abs(reference[k]).max()), 1e-20)
        errors[k] = float(abs(arrays[k] - reference[k]).max()/scale)
    return errors


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        return x.item()
    return x


def _resolve(path, base):
    p = Path(path)
    return p if p.is_absolute() else base/p


def run_reproduction_config(config_path, plot_only=None, verbose=True):
    """Run a JSON-configured finite-cluster reproduction and write review artifacts."""
    config_path = Path(config_path)
    cfg = json.loads(config_path.read_text())
    for key in ('parameters', 'experiment_npz'):
        if key not in cfg:
            raise KeyError(f'configuration missing required key {key!r}')
    base = config_path.parent
    param_path = _resolve(cfg['parameters'], base)
    data_path = _resolve(cfg['experiment_npz'], base)
    out = _resolve(cfg.get('output_dir', 'pme_reproduction'), base)
    out.mkdir(parents=True, exist_ok=True)
    p = json.loads(param_path.read_text())
    validate_reproduction_params(p)
    data = np.load(data_path)
    do_plot_only = bool(cfg.get('plot_only', False) if plot_only is None else plot_only)
    if do_plot_only:
        arrays = dict(np.load(out/'simulation.npz'))
        meta = json.loads((out/'run_metadata.json').read_text())
    else:
        arrays, meta = simulate_arrays(p, data, temperature=cfg.get('temperature_K'), vendor=cfg.get('vendor', 'nvidia'),
                                       map_size=cfg.get('map_size'), cut_size=int(cfg.get('cut_size', 96)),
                                       voltage_size=int(cfg.get('voltage_size', 64)),
                                       gmres_workspace_bytes=int(cfg.get('gmres_workspace_bytes', 256 << 20)), verbose=verbose)
        meta['parameters_sha256'] = hashlib.sha256(param_path.read_bytes()).hexdigest()
        np.savez_compressed(out/'simulation.npz', **arrays)
        (out/'run_metadata.json').write_text(json.dumps(jsonable(meta), indent=2) + '\n')
    parity = None
    if cfg.get('reference_npz'):
        ref = np.load(_resolve(cfg['reference_npz'], base))
        parity = compare_arrays(arrays, ref)
        (out/'parity.json').write_text(json.dumps(jsonable(parity), indent=2) + '\n')
    figures = []
    if cfg.get('plot', True):
        overlay = np.load(_resolve(cfg['overlay_npz'], base)) if cfg.get('overlay_npz') else None
        figures = render_comparison(p, data, arrays, out, float(meta['temperature_K']), overlay=overlay)
        if verbose:
            for f in figures:
                print(f'REVIEW: {f}', flush=True)
    if verbose:
        print(('wrote ' if not do_plot_only else 'using ') + str(out/'simulation.npz'), flush=True)
    if parity is not None:
        worst = max(parity.values())
        tol = float(cfg.get('parity_tolerance', 2e-5))
        if verbose:
            print(f'parity worst relative max error {worst:.3e} (tolerance {tol:.1e})', flush=True)
        if worst > tol:
            raise AssertionError(f'reproduction parity failed: worst relative max error {worst:.3e} > {tol:.1e}')
    return dict(arrays=arrays, metadata=meta, parity=parity, figures=figures)
