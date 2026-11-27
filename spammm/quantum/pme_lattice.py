"""pme_lattice.py — Periodic rectangular-lattice PME8 (Temirov charging-ring model).

Compute backend for the ChargeRings "Lattice PME8 (periodic)" GUI mode. Port of
the export-repo workhorse ``scripts/temirov_pme.py`` (TemirovPME) generalized to
a preset-driven lattice with full tip multipole coefficients. No Qt here.

Conventions (identical to the reference implementation):
- geometry.json supplies ``cell_A`` (rows a,b), ``basis_A``, ``origin_pixel``,
  ``pixels_per_A`` and ``screen_transform_xy_to_image``. Map row-vector physical
  xy -> pixel via ``xy @ T * pixels_per_A + origin_pixel``; inverse for scans.
  Image y points down.
- Supercell = [n1*a, n2*b]; sites = basis + i*a + j*b, ordering
  ``[i,j] for j in range(n2) for i in range(n1)`` per basis site (basis outer).
  Sites sit at z=0, rots identity. Total sites <= 8 (PME8 kernel limit).
- Nearest-replica PBC: the kernel picks ONE translated image per physical site
  (tip_cell / tip_periodic_sites) — replicas are never summed. The supercell is
  an occupation proxy: opposite supercell images share one site occupation.
- Wij policy: minimum-image pair distances INSIDE the supercell
  (delta -= rint(delta @ inv(supercell)) @ supercell); one contact per pair,
  selected by distance shell |a| (long), |b| (short), |a+b| = |a-b| (diagonal).
  W_a/W_b/W_ab are given in meV in the preset and converted to eV here.
- Site energy (occupied-environment convention): E_i = E_ref - W.sum(axis=1).
  Set ``occupied_env_energy=False`` to use E_i = E_ref directly.
- Voltage = tip chemical potential mu_tip = gate (Vtips_gate = Vtips = bias).
- Tip multipole: 10 kernel coefficients cs (order=2), see make_multipole_cs.
  Dipole/quadrupole entries are VOLTAGE-COUPLED kernel coefficients in length
  units relative to Q0 — not permanent moments in Debye. The mirror term uses
  the SAME coefficients (eval(d_mirror) is subtracted, kernel convention).
- Current solver: PauliSolverCL8, NVIDIA required, GMRES/double stationary
  solve, apply_validity_cut=False. dI/dV = (I(V+dV)-I(V-dV))/(2 dV).
- LocalTipPME is the fitted smooth local elliptic/mirror-plate tip-field
  variant. It feeds field/tunnelling arrays directly into the same public
  PME4/PME8 stationary kernels and supports tip_boundary='periodic' or 'open'
  (nearest-image wrapping enabled/disabled). direct_precision='double'
  promotes the internal PME4 elimination without changing public buffers.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.interpolate import RegularGridInterpolator

from spammm.quantum import pauli_scan as ps


def image_ridge_features(image, pixel_step, widths_px=(2.,4.,6.), background_px=12., border_px=12., polarity='signed'):
    """Normalized signed band-pass images; all lengths are original image pixels.

    Same operation on experiment and PME, without translation or circle fitting.
    Optional magnitude features ignore polarity only in the score, never in
    the saved physical signal. Smoothing supplies a positional
    tolerance, not a free registration. Exclude the outer border from the score.
    (Ported verbatim from export scripts/temirov_pme.py.)
    """
    image=np.asarray(image,float)
    background=gaussian_filter(image,background_px/pixel_step)
    border=int(np.ceil(border_px/pixel_step));features=[]
    for width in widths_px:
        a=(gaussian_filter(image,width/pixel_step)-background)[border:-border,border:-border].copy()
        a-=a.mean()
        if polarity=='magnitude':a=np.abs(a);a-=a.mean()
        elif polarity!='signed':raise ValueError('Unknown image feature polarity')
        norm=np.linalg.norm(a)
        if not np.isfinite(norm) or norm<1e-30:raise FloatingPointError('No finite image contrast for matching')
        features.append(a.ravel()/norm)
    return np.array(features)


def bandpass_image(image, pixel_step, width_px=4., background_px=12.):
    """Full-size signed band-pass display image (same filters as ridge features)."""
    image = np.asarray(image, float)
    a = gaussian_filter(image, width_px/pixel_step) - gaussian_filter(image, background_px/pixel_step)
    a -= a.mean()
    return a / max(np.linalg.norm(a), 1e-30)


def _norm2d(a):
    a = a - a.mean(); return a / max(np.linalg.norm(a), 1e-30)


def shift_tolerant_corr(a, b, max_shift_px=8):
    """Max Pearson correlation of 2D feature maps over integer shifts, overlap region only.
    Same normalized band-pass correlation as the MC objective but position-tolerant.
    Returns (best_corr, (dy, dx)) with shift applied to a."""
    best, bshift = -2., (0, 0); H, W = a.shape
    for dy in range(-max_shift_px, max_shift_px + 1):
        for dx in range(-max_shift_px, max_shift_px + 1):
            ya, xa = slice(max(0, dy), H + min(0, dy)), slice(max(0, dx), W + min(0, dx))
            yb, xb = slice(max(0, -dy), H + min(0, -dy)), slice(max(0, -dx), W + min(0, -dx))
            c = float((_norm2d(a[ya, xa]) * _norm2d(b[yb, xb])).sum())
            if c > best: best, bshift = c, (dy, dx)
    return best, bshift


def ridge_chamfer_score(a, b, thresh_frac=0.35, sigma_px=3.):
    """Symmetric signed ridge-proximity score in (0,1]; 1 = every ridge of each map lies on a same-sign ridge of the other.

    a, b: signed band-pass feature maps (any consistent normalization). Ridges = pixels above
    thresh_frac * max(|map|), matched separately for positive and negative polarity, so bright
    features must align with bright and NDR with NDR. A polarity absent from both maps is skipped;
    present in only one it contributes 0 (wrong-sign/missing features penalized). exp(-d/sigma_px)
    gives a few-px positional tolerance; rewards feature geometry (shape + sign + coarse position),
    not pixel-exact amplitude overlap."""
    from scipy.ndimage import distance_transform_edt
    parts = []
    for sgn in (1., -1.):
        ma, mb = (a * sgn > thresh_frac * np.abs(a).max()), (b * sgn > thresh_frac * np.abs(b).max())
        if not ma.any() and not mb.any(): continue                  # polarity absent from both maps: nothing to match
        if not ma.any() or not mb.any(): parts += [0., 0.]; continue  # polarity on one side only: penalize both directions
        da, db = distance_transform_edt(~ma), distance_transform_edt(~mb)
        parts += [float(np.exp(-db[ma] / sigma_px).mean()), float(np.exp(-da[mb] / sigma_px).mean())]
    return float(np.mean(parts)) if parts else 0.


def power_spectrum_corr(a, b):
    """Pearson correlation of log 2D Fourier power maps (periodicity + anisotropy, position-free)."""
    pa = _norm2d(np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(a)))))
    pb = _norm2d(np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(b)))))
    return float((pa * pb).sum())


def branch_signal(a):
    """Signed spatial ridge contrast; same operation for experiment and PME.
    (Ported verbatim from export scripts/fit_temirov_interactions.py.)"""
    smoothed=gaussian_filter(a,(.7,.7))
    signal=smoothed-gaussian_filter(smoothed,(0,5.))
    # Equalize voltage-column weighting without amplifying weak/noisy columns.
    norm=np.linalg.norm(signal,axis=1,keepdims=True)
    floor=.2*np.percentile(norm,75)
    signal=signal/np.maximum(norm,floor)
    return signal/(np.linalg.norm(signal)+1e-30)


def make_multipole_cs(Q0, p=(0., 0., 0.), Qxx=0., Qyy=0., Qzz=0., Qxy=0., Qxz=0., Qyz=0.):
    """PME8 multipole coefficient array (10 floats, order=2).

    Kernel slots (kernels/PME8.cl eval_multipole), d = tip - site:
      E = (1/r) * ( cs0
        + (cs1 dx + cs2 dy + cs3 dz) / r^2
        + (cs4 dx^2 + cs5 dy^2 + cs6 dz^2 + cs9 dx dy + cs7 dy dz + cs8 dz dx) / r^4 )
    Off-diagonal quadrupoles (cs7,cs8,cs9) are SINGLE coefficients — the kernel
    pairs them as (cs9 dx dy + cs7 dy dz + cs8 dz dx), i.e. they are not doubled.
    Temirov's axial quadrupole lives in cs6 = Qzz (dz^2), NOT cs5 — do not use
    pauli_scan.make_quadrupole_Coeffs for this mode (it puts Qzz in cs5=dy^2).
    """
    return np.array([Q0, p[0], p[1], p[2], Qxx, Qyy, Qzz, Qyz, Qxz, Qxy], dtype=np.float32), 2


def load_lattice_params(path):
    """Load a lattice preset JSON; resolve geometry and verify its sha256."""
    p = json.loads(Path(path).read_text())
    p['_preset_path'] = str(path)
    if p.get('geometry_file'):
        gpath = Path(p['geometry_file'])
        if not gpath.is_absolute():
            gpath = Path(path).parent / gpath
        p['geometry_file'] = str(gpath)
        if p.get('geometry_sha256'):
            sha = hashlib.sha256(gpath.read_bytes()).hexdigest()
            if sha != p['geometry_sha256']:
                raise ValueError(f'geometry sha256 mismatch: {gpath} ({sha} != {p["geometry_sha256"]})')
    return p


def available_mV(exp_dir, pattern='{mV}mv.txt'):
    """Sorted integer mV labels with an existing file in exp_dir."""
    out = []
    if not os.path.isdir(exp_dir):
        return np.array([], int)
    prefix, _, suffix = pattern.partition('{mV}')
    for f in os.listdir(exp_dir):
        if f.startswith(prefix) and f.endswith(suffix):
            try:
                out.append(int(f[len(prefix):len(f) - len(suffix)]))
            except ValueError:
                pass
    return np.array(sorted(out))


def load_experiment_image(params, bias):
    """(raw image, mV_used) for the nearest available 5 mV file; raises if missing."""
    exp_dir = params.get('exp_dir')
    if not exp_dir or not os.path.isdir(exp_dir):
        raise FileNotFoundError(f'experiment dir missing: {exp_dir}')
    pattern = params.get('exp_pattern', '{mV}mv.txt')
    mV = available_mV(exp_dir, pattern)
    if len(mV) == 0:
        raise FileNotFoundError(f'no {pattern} files in {exp_dir}')
    use = int(mV[np.argmin(np.abs(mV - round(bias * 1000)))])
    return np.loadtxt(os.path.join(exp_dir, pattern.format(mV=use))), use


class LatticePME:
    """Periodic rectangular-lattice PME8 model (Temirov). See module docstring."""

    def __init__(self, params, solver=None, solvers=None, max_iter=20000):
        self.params = dict(params)
        self.max_iter = max_iter
        # Solver cache keyed (kind, method, precision, tol); 'solvers' lets a
        # caller share solvers across model rebuilds (GUI supercell changes).
        self._solvers = solvers if solvers is not None else {}
        self._padded = {}
        if solver is not None:
            self._solvers[('pme8', 'gmres', 'double', 1e-12, 1 << 30)] = solver
        g = json.loads(Path(params['geometry_file']).read_text())
        self.geometry = g
        self.cell = np.array(g['cell_A'], float)
        self.basis = np.array(g['basis_A'], float)
        self.T = np.array(g['screen_transform_xy_to_image'], float)
        self.scale = float(g['pixels_per_A'])
        self.origin = np.array(g['origin_pixel'], float)
        n1, n2 = (int(x) for x in params.get('supercell', [2, 4]))
        self.ns = (n1, n2)
        self.supercell = np.array([n1 * self.cell[0], n2 * self.cell[1]])
        idx = [(k, i, j) for k in range(len(self.basis)) for j in range(n2) for i in range(n1)]
        sites = np.zeros((len(idx), 4))
        sites[:, :2] = np.array([self.basis[k] + i * self.cell[0] + j * self.cell[1] for k, i, j in idx])
        if len(sites) > 8:
            raise ValueError(f'lattice mode supports at most 8 sites (got {len(sites)})')
        self.sites = sites
        self.rots = np.tile(np.eye(3), (len(sites), 1, 1))
        # Minimum-image pair distances inside the supercell; distance shells
        # |a|, |b|, |a+b| pick long/short/diagonal contacts (one per pair).
        delta = sites[:, None, :2] - sites[None, :, :2]
        delta -= np.rint(delta @ np.linalg.inv(self.supercell)) @ self.supercell
        distance = np.linalg.norm(delta, axis=2)
        self.distance = distance
        a, b = self.cell
        # Contact vectors for the W_a/W_b/W_ab shells: default |a|,|b|,|a+b|; geometry may override
        # (e.g. a centered basis makes |(a+b)/2| the nearest neighbour -> list it first).
        vecs = np.array(g.get('contact_vectors_A', [a, b, a + b]), float)
        self.contact_vectors = vecs
        self.contact_masks = np.array([np.isclose(distance, np.linalg.norm(v), atol=1e-6) for v in vecs], float)
        self.W = np.zeros((len(sites), len(sites)))
        self.configure(params)

    # --- solver selection ---------------------------------------------------
    def _solver_kind(self):
        kind = self.params.get('solver', 'auto')
        if kind == 'auto':
            kind = 'pme4' if len(self.sites) <= 4 else 'pme8'
        if kind not in ('pme4', 'pme8'):
            raise ValueError(f'unknown lattice solver kind {kind!r}')
        if kind == 'pme4' and len(self.sites) > 4:
            raise ValueError(f'pme4 supports at most 4 lattice sites (got {len(self.sites)}; reduce supercell or use pme8)')
        return kind

    def _solver_key(self):
        p = self.params
        kind = self._solver_kind()
        if kind == 'pme4':
            return (kind, 'direct', 'single', 0.)
        prec = p.get('stationary_precision', 'double')
        tol = float(p.get('tol', 1e-12 if prec == 'double' else 1e-6))
        return (kind, p.get('stationary_method', 'gmres'), prec, tol, int(p.get('gmres_workspace_bytes', 1 << 30)))

    def get_solver(self):
        """Lazy solver cache; pme8 honours stationary_method/precision/tol."""
        key = self._solver_key()
        sol = self._solvers.get(key)
        if sol is None:
            if key[0] == 'pme4':
                from spammm.quantum.PauliSolverCL import PauliSolverCL
                sol = PauliSolverCL(nSingle=4, preferred_vendor='nvidia', bPrint=False)
            else:
                from spammm.quantum.PauliSolverCL8 import PauliSolverCL8
                sol = PauliSolverCL8(preferred_vendor='nvidia', bPrint=False, max_iter=self.max_iter, tol=key[3],
                                     stationary_method=key[1], stationary_precision=key[2],
                                     gmres_workspace_bytes=key[4])
            if 'nvidia' not in sol.queue.device.vendor.lower():
                raise RuntimeError('NVIDIA GPU required for lattice PME')
            self._solvers[key] = sol
        return sol

    def _pad(self, kind):
        """Sites/rots/Wij padded to the solver's nSingle with far +E spectators."""
        key = self._solver_kind() if kind is None else kind
        n_single = 4 if key == 'pme4' else 8
        cached = self._padded.get(key)
        if cached is not None:
            return cached
        n = len(self.sites)
        sites = np.full((n_single, 4), 1e3)
        sites[:n] = self.sites
        for i in range(n, n_single):
            sites[i] = [1e3 * (i + 1), 1e3 * (i + 1), 0.0, 10.0]  # far away, +10 eV => always empty
        rots = np.tile(np.eye(3), (n_single, 1, 1))
        mask = np.zeros(n_single, bool)
        mask[:n] = True
        W = np.zeros((n_single, n_single))
        W[:n, :n] = self.W
        cached = dict(n_single=n_single, sites=sites, rots=rots, mask=mask, W=W)
        self._padded[key] = cached
        return cached

    def configure(self, params):
        """Update everything that depends on params (no solver rebuild)."""
        p = self.params = dict(params)
        self.order_cs = make_multipole_cs(float(p.get('Q0', 1.)), p=(float(p.get('px', 0.)), float(p.get('py', 0.)), float(p.get('pz', 0.))),
                                        Qxx=float(p.get('Qxx', 0.)), Qyy=float(p.get('Qyy', 0.)), Qzz=float(p.get('Qzz', 0.)),
                                        Qxy=float(p.get('Qxy', 0.)), Qxz=float(p.get('Qxz', 0.)), Qyz=float(p.get('Qyz', 0.)))
        self.cs, self.order = self.order_cs
        base = ps.ruslan_default_params(nsite=len(self.sites), Temp=float(p.get('Temp', 1.)), Rtip=float(p.get('Rtip', 3.)), zV0=float(p.get('zV0', -.9)),
                                      decay=float(p.get('decay', .3)), GammaS=float(p.get('GammaT', .01)), GammaT=float(p.get('GammaT', .01)),
                                      Esite=0, W=0, bMirror=bool(p.get('bMirror', True)), bRamp=bool(p.get('bRamp', True)))
        w = np.array([float(p.get('W_a_meV', 0.)), float(p.get('W_b_meV', 0.)), float(p.get('W_ab_meV', 0.))]) / 1000.
        self.W = np.tensordot(w, self.contact_masks, axes=1)
        self.sites[:, 3] = float(p.get('E_ref', 0.)) - (self.W.sum(axis=1) if bool(p.get('occupied_env_energy', True)) else 0.)
        for pad in self._padded.values():
            pad['sites'][:len(self.sites)] = self.sites
            pad['W'][:len(self.sites), :len(self.sites)] = self.W
        self.solver = self.get_solver()
        self.device = self.solver.queue.device.name
        ps.configure_leads(self.solver, base)
        self.cpp = ps.make_cpp_params(dict(base, zVd=float(p['zVd'])))
        self.cpp[6] = 0

    # --- coordinate maps ----------------------------------------------------
    def image_to_physical(self, pixel_xy):
        return (np.asarray(pixel_xy, float) - self.origin) @ np.linalg.inv(self.T) / self.scale

    def physical_to_image(self, xy):
        return np.asarray(xy, float) @ self.T * self.scale + self.origin

    # --- core compute -------------------------------------------------------
    def current(self, bias, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        bias = np.broadcast_to(np.asarray(bias, float), len(xy))
        tips = np.column_stack([xy, np.full(len(xy), float(self.params['z_charge']))])
        pad = self._pad(self._solver_kind())
        result = self.solver.scan_current_tip(tips, bias, pad['sites'], self.cpp, self.order, self.cs, rots=pad['rots'], Wij=pad['W'],
                                              Vtips_gate=bias, tip_cell=self.supercell, tip_periodic_sites=pad['mask'],
                                              return_probs=False, return_state_energies=False, apply_validity_cut=False)
        if not np.isfinite(result[0]).all():
            raise FloatingPointError('Nonfinite PME lattice current')
        return result

    def derivative(self, bias, xy, dV=None):
        dV = float(dV if dV is not None else self.params.get('dV', .001))
        bias = np.asarray(bias, float)
        return (self.current(bias + dV, xy)[0] - self.current(bias - dV, xy)[0]) / (2 * dV)

    def _grid_xy(self, npix, width_px, height_px):
        px = np.linspace(0, width_px - 1, int(npix))
        ny = int(npix) if height_px == width_px else max(3, int(round(npix * (height_px - 1) / (width_px - 1))))
        py = np.linspace(0, height_px - 1, ny)
        xx, yy = np.meshgrid(px, py)
        pixelxy = np.column_stack([xx.ravel(), yy.ravel()])
        return px, py, pixelxy, self.image_to_physical(pixelxy)

    def scan_map(self, bias, npix, width_px, height_px):
        """One solver call each at V, V±dV over the whole map. -> dict(I,dIdV,pixels,xy)."""
        px, py, pixelxy, xy = self._grid_xy(npix, width_px, height_px)
        dV = float(self.params.get('dV', .001))
        I = self.current(bias, xy)[0]
        dIdV = (self.current(bias + dV, xy)[0] - self.current(bias - dV, xy)[0]) / (2 * dV)
        return dict(I=I.reshape(len(py), len(px)), dIdV=dIdV.reshape(len(py), len(px)), pixels=(px, py), pixelxy=pixelxy, xy=xy, bias=bias)

    # families: (name, [start0,start1], [dir0,dir1]) — exp averages the two lines
    def _cut_families(self, nfrac):
        a, b = self.cell
        fr = np.linspace(0, 1, int(nfrac))[:, None]
        fams = [('long', [np.zeros(2), b], [a, a]), ('short', [np.zeros(2), a], [b, b]), ('diagonal', [np.zeros(2), b], [a + b, a - b])]
        ends = [a, b, a + b]
        lines = [fr * e for e in ends]
        pix = [[self.physical_to_image(s + fr * d) for s, d in zip(starts, dirs)] for _, starts, dirs in fams]
        return fams, ends, np.vstack(lines), pix

    def scan_cuts(self, voltages, nfrac):
        """dI/dV and I on long/short/diagonal cuts. -> dict(names,dIdV[3,nV,nfrac],I,ends,fractions,pixels)."""
        voltages = np.asarray(voltages, float)
        fams, ends, line, pix = self._cut_families(nfrac)
        allxy = np.tile(line, (len(voltages), 1))
        allv = np.repeat(voltages, len(line))
        dV = float(self.params.get('dV', .001))  # cut_dV is the voltage-grid spacing, not the derivative step
        d = (self.current(allv + dV, allxy)[0] - self.current(allv - dV, allxy)[0]) / (2 * dV)
        I = self.current(allv, allxy)[0]
        nf = len(line) // 3
        return dict(names=[n for n, _, _ in fams], dIdV=d.reshape(len(voltages), 3, nf).transpose(1, 0, 2),
                    I=I.reshape(len(voltages), 3, nf).transpose(1, 0, 2), ends=np.array(ends),
                    fractions=np.linspace(0, 1, nf), voltages=voltages, pixels=pix)

    def site_pixels(self, width, height, margin_cells=1):
        """Pixel coords of all lattice replicas of all basis sites inside the image."""
        n1, n2 = self.ns
        corners_pix = np.array([[0, 0], [width - 1, 0], [0, height - 1], [width - 1, height - 1]])
        fc = self.image_to_physical(corners_pix) @ np.linalg.inv(self.cell)
        i0, i1 = int(np.floor(fc[:, 0].min())) - margin_cells, int(np.ceil(fc[:, 0].max())) + margin_cells
        j0, j1 = int(np.floor(fc[:, 1].min())) - margin_cells, int(np.ceil(fc[:, 1].max())) + margin_cells
        xy = np.array([self.basis[k] + i * self.cell[0] + j * self.cell[1] for k in range(len(self.basis)) for j in range(j0, j1 + 1) for i in range(i0, i1 + 1)])
        pix = self.physical_to_image(xy)
        keep = (pix[:, 0] >= -1) & (pix[:, 0] <= width) & (pix[:, 1] >= -1) & (pix[:, 1] <= height)
        return pix[keep]

    # --- experiment ---------------------------------------------------------
    def experiment_image(self, bias):
        """(raw, mV_used) or (None, None) if exp_dir missing — GUI treats missing as non-fatal."""
        exp_dir = self.params.get('exp_dir')
        if not exp_dir or not os.path.isdir(exp_dir):
            return None, None
        return load_experiment_image(self.params, bias)

    def experiment_on_grid(self, raw, pixelxy, shape):
        """Interpolate raw experiment image onto the scan pixel grid."""
        interp = RegularGridInterpolator((np.arange(raw.shape[0]), np.arange(raw.shape[1])), raw)
        return interp(pixelxy[:, ::-1]).reshape(shape)

    def sample_experiment_cuts(self, voltages, nfrac):
        """Experimental x-V cuts averaged over the two symmetry-related lines.

        Voltages snap to the nearest existing 5 mV TXT file (cached). Returns
        (exp[3,nV,nfrac], mV_used[nV]) or (None, None) if exp_dir missing.
        """
        exp_dir = self.params.get('exp_dir')
        if not exp_dir or not os.path.isdir(exp_dir):
            return None, None
        pattern = self.params.get('exp_pattern', '{mV}mv.txt')
        mV_avail = available_mV(exp_dir, pattern)
        mV_used = np.array([int(mV_avail[np.argmin(np.abs(mV_avail - round(v * 1000)))]) for v in voltages])
        cache = getattr(self, '_exp_txt_cache', None)
        if cache is None:
            cache = self._exp_txt_cache = {}
        _, _, _, pix = self._cut_families(nfrac)
        exp = np.zeros((3, len(voltages), int(nfrac)))
        for iv, mv in enumerate(mV_used):
            if mv not in cache:
                cache[mv] = np.loadtxt(os.path.join(exp_dir, pattern.format(mV=mv)))
            img = cache[mv]
            for f in range(3):
                exp[f, iv] = np.array([map_coordinates(img, [p[:, 1], p[:, 0]], order=1) for p in pix[f]]).mean(axis=0)
        return exp, mV_used

    def image_scores(self, sim, exp, pixel_step):
        """Band-pass correlation scores vs experiment -> dict(signed, magnitude)."""
        return {pol: float(np.mean(np.sum(image_ridge_features(sim, pixel_step, polarity=pol) * image_ridge_features(exp, pixel_step, polarity=pol), axis=1))) for pol in ('signed', 'magnitude')}

    def cut_correlations(self, sim_dIdV, exp):
        """Branch-signal correlation per family -> [3] floats."""
        return [float(np.sum(branch_signal(s) * branch_signal(e))) for s, e in zip(sim_dIdV, exp)]


def native_image_positions(model, shape_img):
    """Physical tip positions at exact integer pixel centers of an image.

    This is the canonical scan grid for simulated xy images: every output
    pixel is an independent solver evaluation, never a tiled/interpolated
    repeat-cell image.
    """
    H, W = shape_img
    xpx, ypx = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    return model.image_to_physical(np.column_stack([xpx.ravel(), ypx.ravel()]))


class LocalTipPME(LatticePME):
    """Lattice PME with the smooth local elliptic/mirror-plate tip field.

    Unlike the plain multipole LatticePME path, this class evaluates site
    electrostatic shifts and distance-dependent tunnelling amplitudes in the
    OpenCL ``local_tip`` kernel, then feeds those arrays directly into the
    public PME4/PME8 stationary solvers. ``tip_boundary='periodic'`` applies
    nearest-image wrapping inside the occupation supercell; ``'open'`` removes
    that wrapping for both the tip field and tunnelling.  The optional
    ``direct_precision='double'`` mode rebuilds the internal elimination of
    the 4-site direct solver in double precision while keeping public buffers
    float32, matching the reference implementation used for charging-ring
    fitting.
    """

    field_source = r'''
    __kernel void local_tip(int n, int ns, __global const float2* xy,
        __global const float* volts, __global const float4* sites,
        __global const float* p, __global float* E, __global float* T) {
        int k=get_global_id(0); if(k>=n)return;
        float t=volts[k]-1.7f;
        float r2=1000.f*(p[10]+t*(p[11]+t*(p[12]+t*(p[13]+t*p[14]))));
        float cx=p[15]+t*(p[16]+t*p[17]), cy=p[18]+t*(p[19]+t*p[20]);
        for(int i=0;i<ns;i++){
            float2 d=xy[k]-sites[i].xy;
            if(p[32]>0.5f){d.x-=rint(d.x/p[4])*p[4];d.y-=rint(d.y/p[5])*p[5];}
            float x=(d.x*p[6]+d.y*p[8])*p[2]-cx;
            float y=(d.x*p[7]+d.y*p[9])*p[2]-cy;
            float u=exp(p[21])*x, v=p[22]*x+exp(-p[21])*y;
            float field=p[3]*(r2-u*u-v*v);
            if(p[25]>0.5f){
                float ss=(u*u+v*v)/(p[2]*p[2]);
                float h=p[26], hm=h-2.f*p[29], q=p[27];
                float a=ss+h*h, b=ss+hm*hm;
                float f=p[30]*(rsqrt(a)+q*h*h*pow(a,-2.5f)
                                   -rsqrt(b)-q*hm*hm*pow(b,-2.5f))
                        -p[29]/(h+p[28]-p[29]);
                field=volts[k]*f*p[31];
            }
            E[ns*k+i]=sites[i].w+field;
            float rr=sqrt(dot(d,d)+p[0]*p[0]);
            float angular=1.f+(p[23]*(d.x*p[6]+d.y*p[8])
                              +p[24]*(d.x*p[7]+d.y*p[9]))/rr;
            T[ns*k+i]=angular*exp(-p[1]*rr);
        }
    }
    '''

    def __init__(self, params):
        boundary = params.get('tip_boundary', 'periodic')
        if boundary not in ('periodic', 'open'):
            raise ValueError(f"tip_boundary must be 'periodic' or 'open', got {boundary!r}")
        super().__init__(params)
        import pyopencl as cl
        self.field_kernel = cl.Kernel(cl.Program(self.solver.ctx, self.field_source).build(), 'local_tip')
        self.direct_source = None
        if params.get('direct_precision') == 'double':
            # Same 16-state direct GPU algorithm and float32 public buffers;
            # promote only internal energies, rates, matrix and elimination.
            import re
            kpath = Path(__file__).resolve().parents[2] / 'kernels' / 'PME.cl'
            source = kpath.read_text()
            kernel = source[source.index('__kernel void solve_pme('):]
            boundary_pos = kernel.index(') {') + 3
            body = re.sub(r'\bfloat\b', 'double', kernel[boundary_pos:]).replace('fermi(', 'fermi64(')
            self.direct_source = '''#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define N_STATES 16
#define N_SITES 4
#define PI 3.14159265358979323846
inline double fermi64(double E,double mu,double T){return 1.0/(1.0+exp((E-mu)/T));}
''' + kernel[:boundary_pos] + body
            self.direct_program = cl.Program(self.solver.ctx, self.direct_source).build()
            self.solver.krn_solve_pme = cl.Kernel(self.direct_program, 'solve_pme')
        self.buffers = {}

    def _cfg32(self):
        p = self.params
        return np.array([p['z_charge'], p['decay'], self.scale, p['lever_arm'] / (1000 * p['r1']), self.supercell[0, 0], self.supercell[1, 1],
                         *self.T.ravel(), *[p['r' + str(k)] for k in range(5)], *[p['cx' + str(k)] for k in range(3)],
                         *[p['cy' + str(k)] for k in range(3)], p['ellipse_e'], p['ellipse_b'],
                         p.get('hop_p_image_x', 0.), p.get('hop_p_image_y', 0.),
                         float(p.get('radial_mode') == 'mirror_plate'), p.get('es_height_A', 17.), p.get('es_Qzz_A2', 10.),
                         p.get('es_plate_A', 20.), p.get('zV0', -.9), p.get('Rtip', 3.), p.get('es_scale', 1.),
                         float(p.get('tip_boundary', 'periodic') != 'open')], np.float32)

    def current(self, bias, xy):
        """Stationary current at arbitrary physical xy positions.

        Every position is evaluated independently; no periodic image tiling or
        interpolation is performed here. Returns the same one-element tuple
        convention as LatticePME.current.
        """
        import pyopencl.array as ca
        p = self.params; s = self.solver
        xy = np.asarray(xy, float).reshape(-1, 2); n = len(xy)
        ns = len(self.sites)
        if n > 500000:
            raise MemoryError('Local PME launch exceeds bounded 500000 pixels; split scan explicitly')
        v = np.ascontiguousarray(np.broadcast_to(np.asarray(bias), n), dtype=np.float32)
        cfg = self._cfg32()
        gamma = np.float32((p['GammaT'] / np.pi) ** 2)
        if ns > 4:
            chunk = int(s.gmres_chunk_pixels) if s.stationary_method == 'gmres' else n
            mid = {'euler': 0, 'jacobi': 1, 'bicgstab': 2, 'gmres': 3}[s.stationary_method]
            I = np.empty(n)
            for st in range(0, n, chunk):
                sl = slice(st, min(st + chunk, n)); nc = sl.stop - sl.start
                b = self.buffers.get(('c', nc))
                if b is None:
                    alloc = lambda shape: ca.empty(s.queue, shape, np.float32)
                    ws = None
                    if s.stationary_method == 'gmres':
                        dtype = np.float64 if s.stationary_precision == 'double' else np.float32
                        ws = ca.empty(s.queue, (nc * 129 * (256 + 128),), dtype)
                    b = dict(xy=alloc((nc, 2)), v=alloc(nc), sites=alloc((ns, 4)), cfg=alloc(len(cfg)), E=alloc((nc, ns)), T=alloc((nc, ns)), I=alloc(nc),
                             W=alloc((ns, ns)), leads=alloc(4), H=ca.zeros(s.queue, (ns, ns), np.float32), ws=ws)
                    self.buffers[('c', nc)] = b
                for name, value in [('xy', xy[sl]), ('v', v[sl]), ('sites', self.sites), ('cfg', cfg), ('W', self.W), ('leads', s.lead_params)]:
                    b[name].set(np.ascontiguousarray(value, dtype=np.float32))
                self.field_kernel(s.queue, (nc,), None, np.int32(nc), np.int32(ns), b['xy'].data, b['v'].data, b['sites'].data, b['cfg'].data, b['E'].data, b['T'].data)
                s.krn_solve_pme8(s.queue, (nc * s.nStates,), (s.nStates,), np.int32(nc), np.int32(ns), np.int32(s.nStates), b['E'].data, b['T'].data, b['v'].data,
                                 b['leads'].data, b['H'].data, b['W'].data, np.float32(0), gamma, gamma, b['I'].data, None, None,
                                 np.int32(s.max_iter), np.float32(s.tol), np.int32(mid), b['ws'].data if b['ws'] is not None else None)
                I[sl] = b['I'].get()
        else:
            b = self.buffers.get(n)
            if b is None:
                if len(self.buffers) >= 2:
                    self.buffers.clear()
                alloc = lambda shape: ca.empty(s.queue, shape, np.float32)
                b = dict(xy=alloc((n, 2)), v=alloc(n), sites=alloc((ns, 4)), cfg=alloc(len(cfg)), E=alloc((n, ns)), T=alloc((n, ns)), I=alloc(n),
                         W=alloc((ns, ns)), leads=alloc(4), H=ca.zeros(s.queue, (ns, ns), np.float32))
                self.buffers[n] = b
            for name, value in [('xy', xy), ('v', v), ('sites', self.sites), ('cfg', cfg), ('W', self.W), ('leads', s.lead_params)]:
                b[name].set(np.ascontiguousarray(value, dtype=np.float32))
            self.field_kernel(s.queue, (n,), None, np.int32(n), np.int32(ns), b['xy'].data, b['v'].data, b['sites'].data, b['cfg'].data, b['E'].data, b['T'].data)
            s.krn_solve_pme(s.queue, (16 * n,), (16,), np.int32(n), np.int32(ns), np.int32(16), b['E'].data, b['T'].data, b['v'].data,
                            b['leads'].data, b['H'].data, b['W'].data, np.float32(0), gamma, gamma, s.state_order_dev.data, b['I'].data, None, None, None, None)
            I = b['I'].get()
        I = I.astype(float)
        if not np.isfinite(I).all():
            raise FloatingPointError('Nonfinite stationary local-potential PME current')
        return (I,)


# ============================================================================
# Parametric guide curves for experimental ring fitting (Stage A).
# See GUIDELINE_FIT_DESIGN.md (export repo) and TUTORIAL_PME_model.md §8.
#
# One ring is a 2D object in the xy plane:
#     r_e^p = a*u + b*u^2 ,  u = V - V0 >= 0
#     r_e^2 = x'^2 + y'^2/q^2   in the frame rotated by theta
# a [A^2/V] = 1/K vertex curvature; b [A^2/V^2] = anharmonic opening
# (b=0 parabola; b>0 linear-asymptote / hyperbolic opening at high V);
# q = ellipse aspect (quadrupole anisotropy), theta = tilt.
# Curves are dicts {'cx','cy','V0','a','b','q','theta', opt 'p','color','on'}.
# ============================================================================


def guide_r(u, a, b, p=2.):
    """Radius r_e(u) of a guide curve: r_e^p = a*u + b*u^2, u = V-V0 >= 0."""
    return np.power(np.maximum(a * u + b * u * u, 0.), 1. / p)


def guide_u(r, a, b, p=2.):
    """Inverse of guide_r: u = V-V0 at radius r (b=0 limit u = r^p/a)."""
    rp = np.power(r, p)
    if b == 0:
        return rp / a
    return (np.sqrt(a * a + 4. * b * rp) - a) / (2. * b)


def guide_xy(X, Y, x0, y0, V0, a, b, q=1., theta=0., p=2.):
    """V(x,y) of a guide ring over xy grids (for map overlays/contours)."""
    ct, st = np.cos(theta), np.sin(theta)
    xr = ct * (X - x0) + st * (Y - y0)
    yr = -st * (X - x0) + ct * (Y - y0)
    re = np.sqrt(xr * xr + yr * yr / (q * q))
    return V0 + guide_u(re, a, b, p)


def guide_ellipse_points(c, re, q=1., theta=0., n=128):
    """(n,2) points of the guide ellipse x'^2 + y'^2/q^2 = re^2 at center c."""
    t = np.linspace(0., 2. * np.pi, n)
    ct, st = np.cos(theta), np.sin(theta)
    xr, yr = re * np.cos(t), re * q * np.sin(t)
    return np.c_[c[0] + ct * xr - st * yr, c[1] + st * xr + ct * yr]


def guide_cut_solve(P0, d, c, V0, a, b, q=1., theta=0., p=2., nV=400, Vmax=None):
    """Intersection of a guide ring ellipse with a cut line P(s)=P0+s*d
    (s in A, |d|=1) — the curve's appearance in an xV panel. Quadratic in s
    per V -> 0..2 roots; off-axis rings get an up-shifted vertex for free.
    Returns (Vs, s1, s2), NaN where the ellipse does not reach the cut."""
    Vs = np.linspace(V0, Vmax if Vmax is not None else V0 + 2., nV)
    res = guide_r(Vs - V0, a, b, p)
    e1 = np.array([np.cos(theta), np.sin(theta)])
    e2 = np.array([-np.sin(theta), np.cos(theta)])
    A = np.asarray(P0, float) - np.asarray(c, float)
    al = (e1 @ d) ** 2 + (e2 @ d) ** 2 / (q * q)
    be = 2. * ((e1 @ A) * (e1 @ d) + (e2 @ A) * (e2 @ d) / (q * q))
    ga = (e1 @ A) ** 2 + (e2 @ A) ** 2 / (q * q) - res * res
    disc = be * be - 4. * al * ga
    ok = disc >= 0
    sq = np.sqrt(np.maximum(disc, 0.))
    s1 = np.where(ok, (-be - sq) / (2. * al), np.nan)
    s2 = np.where(ok, (-be + sq) / (2. * al), np.nan)
    return Vs, s1, s2


def expand_family(base, dVs):
    """Copies of curve dict `base` with vertices V0+dV — a conditional/env
    family (same center + shape, shifted vertices)."""
    return [dict(base, V0=base['V0'] + float(dV)) for dV in np.atleast_1d(dVs)]


def guide_curves_on_cuts(model, curves, nfrac, Vmin, Vmax, nV=300):
    """Evaluate a curve list on the model's 3 canonical cut families.

    Uses the same _cut_families geometry as scan_cuts/sample_experiment_cuts:
    each family averages two parallel member lines — guides are solved on
    BOTH members and overlaid. Returns list per family of
    (fractions, [ (Vs, fr1, fr2) per member line ]) for drawing."""
    fams, ends, line, _ = model._cut_families(nfrac)
    out = []
    for (name, starts, dirs), end in zip(fams, ends):
        L = float(np.linalg.norm(end))
        member_sols = []
        for s0, dd in zip(starts, dirs):
            s0 = np.asarray(s0, float); dd = np.asarray(dd, float)
            Lm = float(np.linalg.norm(dd)); d = dd / Lm
            fam_sol = []
            for c in curves:
                if not c.get('on', True):
                    continue
                Vs, s1, s2 = guide_cut_solve(s0, d, [c['cx'], c['cy']], c['V0'],
                                             c['a'], c['b'], c.get('q', 1.),
                                             c.get('theta', 0.), c.get('p', 2.),
                                             nV=nV, Vmax=Vmax)
                fam_sol.append((Vs, s1 / Lm, s2 / Lm, c.get('color', 'w')))
            member_sols.append(fam_sol)
        out.append((name, member_sols))
    return out
