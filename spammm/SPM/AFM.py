"""
AFM.py — AFMulator: PyOpenCL AFM simulator (LJ/Morse + FDBM).

Purpose: Simulate AFM imaging using GPU acceleration. Computes tip-sample interactions
(van der Waals, electrostatic, Pauli repulsion) and relaxes the tip to generate
constant-force or constant-height images. Supports both simple LJ/Morse+point-charge
and full FDBM (density-based) methods.

Key functionality:
  - LJ/Morse force field computation on 3D grid (evalLJC_QZs_toImg, evalMorseC_QZs_toImg)
  - Probe-particle relaxation: FIRE and damped velocity (relaxStrokesTilted); contact_pme
    also has opt-in quasi-Newton/sphere-constrained solvers (relax_mode='qn'/'sph')
  - FDBM: Pauli overlap, electrostatic convolution, dispersion (FFT-based)
  - CO tip model: precompute tip density from DFTB or pySCF
  - QEq charge equilibration (numpy)

Role in SPAMMM: The AFM physics engine. Used by ModularPipeline.py for stages 3-4
(potentials + relaxation) and by AFMExtension.py for the AFM simulation panel.
The AFM.cl kernel provides probe-particle relaxation.

Major Functionality:
-------------------
1. Force Field Computation
   - make_forcefield(): Compute LJ/Morse force field on 3D grid
   - realloc_forcefield_buffers(): Reallocate atom and parameter buffers
   - Supports both Lennard-Jones and Morse potentials
   - Includes electrostatic convolution with tip charge distribution
   - Dispersion correction via C6/R^6 integration

2. Tip Relaxation
   - run_scan(): Relax tip at each scan point to constant-force equilibrium
   - realloc_scan_buffers(): Reallocate scan point and FE buffers
   - relaxStrokesTilted(): GPU kernel for tip relaxation with tilt
   - get_raw_FE(): Get raw force/energy without relaxation
   - Supports CO-functionalized tip with quadrupole charge distribution
   - Scan volumes remain (x,y,z); compute_df_dir() applies an independent oscillation direction n

3. Molecule Loading
   - load_molecule(): Load molecular structure from XYZ file
   - assign_params(): Assign LJ/Morse parameters from ElementTypes.dat
   - Combination rules for tip-sample parameters

4. Scan Management
   - Generate scan grid over sample surface
   - Compute force/energy at each scan point
   - Output AFM images (constant-force or constant-height)

Optimization Policy:
-------------------
- Load kernels once during initialization (load_program in __init__)
- Use persistent GPU buffers via realloc_forcefield_buffers and realloc_scan_buffers
- Add bAlloc guards in calling functions (make_forcefield, run_scan) to skip allocation
- Default bAlloc=True for safety, set False for hot paths with fixed buffer sizes
- See OpenCLBase.py for full policy details
"""

import numpy as np
import pyopencl as cl
import os, sys, time
from ..globals import debug_print
from ..utils.OpenCLBase import OpenCLBase

COULOMB_CONST = 14.3996448915  # [eV*Ang/e^2]

# ── Stiffness units (SSOT) ────────────────────────────────────────────────────
# Internal PP springs use eV/Å². Literature / GUI prefer N/m.
# 1 eV/Å² = 16.02176634 N/m  (e = 1.602176634e-19 C, Å = 1e-10 m)
EV_A2_PER_N_M = 1.0 / 16.02176634   # N/m → eV/Å²
N_M_PER_EV_A2 = 16.02176634         # eV/Å² → N/m
# Classic Hapala CO tip: K_lat ≈ 0.5 N/m ≈ 0.031 eV/Å²
K_LAT_HAPALA_N_M = 0.5
K_LAT_HAPALA_EV_A2 = K_LAT_HAPALA_N_M * EV_A2_PER_N_M  # ≈ 0.0312

def stiffness_Nm_to_eVA2(k_Nm):
    """Convert spring constant from N/m to eV/Å²."""
    return float(k_Nm) * EV_A2_PER_N_M

def stiffness_eVA2_to_Nm(k_eVA2):
    """Convert spring constant from eV/Å² to N/m."""
    return float(k_eVA2) * N_M_PER_EV_A2


def build_scan_xy_points_vectorized(scan_p0, scan_da, scan_db, nx, ny):
    """Build XY scan starts (n_scan, 4) float32 — NO Python ix/iy loops.

    Same ordering as the old ``for ix: for iy: pts[k]=p0+da*ix+db*iy`` (ix-major).
    """
    p0 = np.asarray(scan_p0, dtype=np.float32).reshape(3)
    da = np.asarray(scan_da, dtype=np.float32).reshape(3)
    db = np.asarray(scan_db, dtype=np.float32).reshape(3)
    ix = np.arange(int(nx), dtype=np.float32)[:, None]
    iy = np.arange(int(ny), dtype=np.float32)[None, :]
    xyz = p0 + da * ix[..., None] + db * iy[..., None]  # (nx, ny, 3)
    pts = np.zeros((int(nx) * int(ny), 4), dtype=np.float32)
    pts[:, :3] = xyz.reshape(-1, 3)
    return pts


def compact_scan_tile(dx, dy, n_threads=256):
    """(tx, ty) with tx*ty = n_threads and the pixel rectangle as square as possible in Å.

    One workgroup shares one local-memory block (atom list + B-spline slab). A long
    rectangle has a longer halo, so it loads more atoms and more mesh nodes than a
    square of the same thread count. 256 threads is the occupancy point: a compute
    unit with 1024 threads and 48 KB local then holds 4 such workgroups, ~12 KB each.
    Span of n samples is (n-1)*pitch, not n*pitch.
    """
    dx, dy = abs(float(dx)), abs(float(dy))
    if dx <= 0.0 or dy <= 0.0:
        raise ValueError(f'pixel pitch must be positive, got dx={dx} dy={dy}')
    n = int(n_threads)
    if n < 1:
        raise ValueError(f'n_threads must be >= 1, got {n}')
    best = None
    for tx in range(1, n + 1):
        if n % tx:
            continue
        ty = n // tx
        Wx = max(tx - 1, 1) * dx
        Hy = max(ty - 1, 1) * dy
        aspect = max(Wx, Hy) / min(Wx, Hy)
        warp = 0 if (tx % 16 == 0 and ty % 16 == 0) else 1
        key = (aspect, warp, abs(tx - ty))
        if best is None or key < best[0]:
            best = (key, tx, ty)
    return best[1], best[2]


def build_scan_points_vectorized(scan_xs, scan_ys, h_scan):
    """Build the shared 3D scan-point grid (nx*ny*nz, 4) float32 via meshgrid.

    Replaces the per-axis Python nested loops in ``run_scan`` (AFM.py:935) and
    ``run_scan_contact`` (AFM.py:1263). Each row is ``(x, y, z, 0.0)`` in
    C-order over ``(nx, ny, nz)`` with ``indexing='ij'`` (ix-major, then iy,
    then iz) — the same ordering the old ``for ix: for iy:`` loops produced
    when extended over the z stack.

    Args:
        scan_xs: (nx,) x scan positions [Å, world coords]
        scan_ys: (ny,) y scan positions [Å, world coords]
        h_scan:  (nz,) probe z heights [Å] — the dense z-approach stack
    Returns:
        pts: (nx*ny*nz, 4) float32, contiguous — (x, y, z, 0.0) per row
    """
    scan_xs = np.asarray(scan_xs, dtype=np.float32)
    scan_ys = np.asarray(scan_ys, dtype=np.float32)
    h_scan = np.asarray(h_scan, dtype=np.float32)
    gx, gy, gz = np.meshgrid(scan_xs, scan_ys, h_scan, indexing='ij')
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel(),
                    np.zeros(gx.size, dtype=np.float32)], axis=1)
    return np.ascontiguousarray(pts, dtype=np.float32)


def _bytes_to_gb(nbytes):
    return nbytes / (1024.0**3)


# ── AFM runtime config / bench (SSOT here — NOT spammm.globals) ───────────────
def _afm_int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except Exception:
        return default

# SPAMMM_AFM_BENCH=0 off | =1 summary table per stage | =2 live >>/<< + table
AFM_BENCH: int = _afm_int_env("SPAMMM_AFM_BENCH", 1)
AFM_BENCH_NO_IO: int = _afm_int_env("SPAMMM_AFM_BENCH_NO_IO", 0)
# Explicit CPU backups (default = GPU; no silent fallback)
AFM_CPU_TASKS: int = _afm_int_env("SPAMMM_AFM_CPU_TASKS", 0)
# DEPRECATED parity backup (2026-10-07): NumPy FFT path is several× slower and allocates
# multi-GB complex128 workspaces. The fused GPU FAST_S3 path is the production default;
# *_cpu helpers emit DeprecationWarning. Never set this for speed-critical work.
AFM_CPU_FFT: int = _afm_int_env("SPAMMM_AFM_CPU_FFT", 0)
AFM_NA_ORBITAL_LOOP: int = _afm_int_env("SPAMMM_AFM_NA_ORBITAL_LOOP", 0)
# Round-2 fast Stage-3 path (fused ES + GPU pad/scale; default ON). Set =0 for legacy S3.
AFM_FAST_S3: int = _afm_int_env("SPAMMM_AFM_FAST_S3", 1)
# Download E/V fields to host (plots/cache). Default off when FAST_S3; force with =1.
AFM_DIAG_DOWNLOAD: int = _afm_int_env("SPAMMM_AFM_DIAG_DOWNLOAD", 0)


def afm_bench_enabled() -> bool:
    return AFM_BENCH > 0


def afm_bench_verbose() -> bool:
    """Live [BENCH] >>/<< lines (SPAMMM_AFM_BENCH>=2)."""
    return AFM_BENCH >= 2


def afm_bench_no_io() -> bool:
    """Skip stage cache writes during bench (SPAMMM_AFM_BENCH_NO_IO=1)."""
    return AFM_BENCH > 0 and AFM_BENCH_NO_IO > 0


def afm_use_cpu_tasks() -> bool:
    """True → CPU build_tasks (SPAMMM_AFM_CPU_TASKS=1). Default False = GPU."""
    return AFM_CPU_TASKS > 0


def afm_use_cpu_fft() -> bool:
    """True → NumPy FFT (SPAMMM_AFM_CPU_FFT=1, DEPRECATED). Default False = gpyFFT."""
    return AFM_CPU_FFT > 0


def afm_use_fast_s3() -> bool:
    """True → Round-2 fused/GPU Stage-3 (SPAMMM_AFM_FAST_S3=1, default). Requires GPU FFT."""
    return AFM_FAST_S3 > 0 and not afm_use_cpu_fft()


def afm_diag_download() -> bool:
    """Download E/V grids to host for plots/cache (SPAMMM_AFM_DIAG_DOWNLOAD=1)."""
    return AFM_DIAG_DOWNLOAD > 0


class AFMBench:
    """Segmented wall-clock timer for ModularAFMPipeline.

    SPAMMM_AFM_BENCH=0 → off
    SPAMMM_AFM_BENCH=1 → summary table at stage end (default, quiet)
    SPAMMM_AFM_BENCH=2 → live >>/<< per segment + table
    """
    _inst = None

    def __init__(self):
        self.records = []
        self._stack = []
        self.t_run0 = None

    @classmethod
    def get(cls):
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    @classmethod
    def reset(cls):
        cls._inst = cls()
        return cls._inst

    def start_run(self):
        import time
        self.t_run0 = time.perf_counter()
        self.records.clear()
        self._stack.clear()

    def begin(self, name: str, where: str = 'CPU'):
        if not afm_bench_enabled():
            return
        import time
        if afm_bench_verbose():
            print(f"[BENCH] >> {name}  ({where})", flush=True)
        self._stack.append((name, where, time.perf_counter()))

    def end(self, name: str = None):
        if not afm_bench_enabled() or not self._stack:
            return
        import time
        n, where, t0 = self._stack.pop()
        if name is not None and name != n:
            n = name
        dt = time.perf_counter() - t0
        self.records.append((n, where, dt))
        if afm_bench_verbose():
            print(f"[BENCH] << {n}  {where}  {dt:.3f}s", flush=True)

    def add(self, name: str, where: str, seconds: float):
        if afm_bench_enabled():
            self.records.append((name, where, float(seconds)))
            if afm_bench_verbose():
                print(f"[BENCH] << {name}  {where}  {float(seconds):.3f}s", flush=True)

    def report(self, title: str = 'AFM BENCH'):
        if not afm_bench_enabled():
            return
        import time
        total_wall = (time.perf_counter() - self.t_run0) if self.t_run0 is not None else sum(r[2] for r in self.records)
        seg = sum(r[2] for r in self.records)
        by_where = {}
        for n, w, s in self.records:
            by_where[w] = by_where.get(w, 0.0) + s
        print(f"\n========== [{title}] ==========", flush=True)
        print(f"{'segment':<42} {'where':<6} {'sec':>10} {'%wall':>7}", flush=True)
        print('-' * 70, flush=True)
        for n, w, s in self.records:
            pct = 100.0 * s / total_wall if total_wall > 0 else 0.0
            print(f"{n:<42} {w:<6} {s:10.4f} {pct:6.1f}%", flush=True)
        print('-' * 70, flush=True)
        print(f"{'SUM segments':<42} {'':6} {seg:10.4f} {100.0*seg/total_wall if total_wall else 0:6.1f}%", flush=True)
        print(f"{'WALL total':<42} {'':6} {total_wall:10.4f} {100.0:6.1f}%", flush=True)
        uncovered = total_wall - seg
        print(f"{'UNCOVERED (outside timers)':<42} {'':6} {uncovered:10.4f} {100.0*uncovered/total_wall if total_wall else 0:6.1f}%", flush=True)
        print("--- by where ---", flush=True)
        for w, s in sorted(by_where.items(), key=lambda x: -x[1]):
            print(f"  {w:<10} {s:10.4f}s  ({100.0*s/total_wall if total_wall else 0:5.1f}%)", flush=True)
        print("================================\n", flush=True)
        return {'wall': total_wall, 'segments': list(self.records), 'by_where': by_where, 'uncovered': uncovered}


class AFMulator(OpenCLBase):
    """
    PyOpenCL AFM simulator (Phase 1: LJ/Morse + point charges).
    Reuses evalLJC_QZs_toImg / evalMorseC_QZs_toImg + relaxStrokesTilted from AFM.cl.
    Phase 2: solve_QEq() numpy QEq charge equilibration.
    Coordinate convention: molecule is shifted so grid occupies [0,L] in all dims,
    making dot(pos, dinv) in [0,1] for normalized image sampling.
    """

    @staticmethod
    def _make_dinv_axis_aligned(L, origin, n):
        """Build (dinvA, dinvB, dinvC) for axis-aligned grid with half-texel correction.

        OpenCL read_imagef with normalized coords maps u=(i+0.5)/n to texel center i.
        Without the +0.5/n offset, u=i/n lands on texel edges → half-voxel shift.
        """
        nx, ny, nz = n
        dinvA = np.array([1./L[0], 0., 0., -origin[0]/L[0] + 0.5/nx], dtype=np.float32)
        dinvB = np.array([0., 1./L[1], 0., -origin[1]/L[1] + 0.5/ny], dtype=np.float32)
        dinvC = np.array([0., 0., 1./L[2], -origin[2]/L[2] + 0.5/nz], dtype=np.float32)
        return dinvA, dinvB, dinvC

    @staticmethod
    def _make_dinv_lvec(invMT, n):
        """Add half-texel offset to .w component of lvec-based inverse transform."""
        nx, ny, nz = n
        dinvA = np.array([invMT[0,0], invMT[0,1], invMT[0,2], 0.5/nx], dtype=np.float32)
        dinvB = np.array([invMT[1,0], invMT[1,1], invMT[1,2], 0.5/ny], dtype=np.float32)
        dinvC = np.array([invMT[2,0], invMT[2,1], invMT[2,2], 0.5/nz], dtype=np.float32)
        return dinvA, dinvB, dinvC
    # Default CO-tip parameters (from OCL_PP.h)
    DEFAULT_tipA       = np.array([ 1., 0., 0., 0.], dtype=np.float32)
    DEFAULT_tipB       = np.array([ 0., 1., 0., 0.], dtype=np.float32)
    DEFAULT_tipC       = np.array([ 0., 0., 1.,-0.1], dtype=np.float32)  # .w=dtip
    DEFAULT_stiffness  = np.array([-0.03,-0.03,-0.03,-1.0], dtype=np.float32)  # eV/Å² (~0.48 N/m lateral)
    DEFAULT_dpos0      = np.array([ 0., 0.,-4.0, 4.0], dtype=np.float32)
    DEFAULT_relax_pars = np.array([ 0.5, 0.1, 0.02, 0.5], dtype=np.float32)
    DEFAULT_surfFF     = np.array([ 0., 0., 0., 0.], dtype=np.float32)
    DEFAULT_tipQs      = np.array([ 0.,-0.1, 0.1, 0.], dtype=np.float32)
    DEFAULT_tipQZs     = np.array([ 0., 1.8, 3.6, 0.], dtype=np.float32)


    def _pme_build_options(self, use_fire, pme_core_basis, pme_poly_R, clamp_lo=False):
        """OpenCL -D build options for the AFM+contact_surface kernels.

        CS_PME_SMOOTH_CORE=1 for 'smooth'; CS_PME_POLY_CORE=1 + CS_PME_POLY_N +
        CS_PME_POLY_R0..R4 ladder for 'poly8'/'poly8sp'; 'poly8sp' additionally
        sets CS_PME_SP_CORE=1 + CS_PME_NMODES=9 (raw/smooth stay unchanged otherwise).
        CS_PME_CORE_CLAMP_LO=1 restores the legacy r<r_lo flat clamp (default 0:
        polynomial continuation into the repulsive core).
        """
        if pme_core_basis not in ('raw', 'smooth', 'poly8', 'poly8sp'):
            raise ValueError("pme_core_basis must be 'raw', 'smooth', 'poly8' or 'poly8sp'")
        poly = pme_core_basis in ('poly8', 'poly8sp')
        opts = ['-D', f'OPT_FIRE={1 if use_fire else 0}',
                '-D', f'CS_PME_SMOOTH_CORE={int(pme_core_basis == "smooth")}',
                '-D', f'CS_PME_POLY_CORE={int(poly)}',
                '-D', f'CS_PME_CORE_CLAMP_LO={int(clamp_lo)}']
        if poly:
            from spammm.surfaces.PICCore import POLY_CORE_N
            R = np.asarray(pme_poly_R, np.float64)
            nR_ok = (5,) if pme_core_basis == 'poly8' else (5, 6)   # poly8sp: 3 s + NP=2|3 p radii
            if R.shape not in [(_n,) for _n in nR_ok] or not np.all(np.isfinite(R)) or np.any(R <= 0):
                raise ValueError(f'{pme_core_basis} requires pme_poly_R of {nR_ok} positive floats, got {pme_poly_R}')
            opts += ['-D', f'CS_PME_POLY_N={POLY_CORE_N}']
            for m in range(len(R)):
                opts += ['-D', f'CS_PME_POLY_R{m}={R[m]:.9e}f']
        if pme_core_basis == 'poly8sp':
            opts += ['-D', 'CS_PME_SP_CORE=1', '-D', f'CS_PME_NMODES={3 * (len(R) - 2)}']
        return opts

    def __init__(self, cl_src_dir=None, use_morse=False, nloc=32, use_fire=True, pme_core_basis='raw', pme_poly_R=None, pme_clamp_lo=False):
        if pme_core_basis not in ('raw', 'smooth', 'poly8', 'poly8sp'):
            raise ValueError("pme_core_basis must be 'raw', 'smooth', 'poly8' or 'poly8sp'")
        self.pme_core_basis = pme_core_basis
        self.pme_poly_R = np.asarray(pme_poly_R, np.float64) if pme_poly_R is not None else None
        self.pme_clamp_lo = bool(pme_clamp_lo)
        super().__init__(nloc=nloc, preferred_vendor='nvidia', bPrint=True)
        self.use_morse = use_morse
        self.use_fire = use_fire
        self._vram_bytes = 0
        if cl_src_dir is None:
            d = os.path.dirname(os.path.abspath(__file__))
            cl_src_dir = os.path.realpath(os.path.join(d,'..','..','kernels'))
        self.cl_src_dir = cl_src_dir
        debug_print(2, f"AFMulator: cl_src_dir={cl_src_dir}")
        dev = self.ctx.devices[0]
        self._max_alloc = dev.get_info(cl.device_info.MAX_MEM_ALLOC_SIZE)
        self._global_mem = dev.get_info(cl.device_info.GLOBAL_MEM_SIZE)
        debug_print(2, f"AFMulator: device max_alloc={_bytes_to_gb(self._max_alloc):.3f} GB global_mem={_bytes_to_gb(self._global_mem):.3f} GB")
        # Build options: -DOPT_FIRE=0 for damped velocity (matches CPU), -DOPT_FIRE=1 for FIRE
        build_options = self._pme_build_options(use_fire, pme_core_basis, pme_poly_R, self.pme_clamp_lo)
        kernel_paths = [
            os.path.join(cl_src_dir, 'common.cl'),
            os.path.join(cl_src_dir, 'Forces.cl'),
            os.path.join(cl_src_dir, 'AFM.cl'),
            os.path.join(cl_src_dir, 'contact_surface.cl'),
        ]
        debug_print(2, f"AFMulator: compiling {kernel_paths}")
        self._pme_kernel_paths = kernel_paths
        self._pme_build_opts = build_options
        self.load_program_multi(kernel_paths, build_options=build_options)
        debug_print(1, f"AFMulator: AFM.cl + contact_surface.cl compiled OK (use_fire={use_fire})")
        # State
        self.mol = self.elem_types = None
        self.atoms_arr = self.cLJs_arr = None
        self.atoms_cl  = self.cLJs_cl  = None
        self.img_FF = self.n = self.p0 = self.L = None
        self.dA = self.dB = self.dC = None
        self.dinvA = self.dinvB = self.dinvC = None
        self.mol_shift = np.zeros(3, dtype=np.float32)
        # Tip params (mutable)
        self.tipA       = self.DEFAULT_tipA.copy()
        self.tipB       = self.DEFAULT_tipB.copy()
        self.tipC       = self.DEFAULT_tipC.copy()
        self.stiffness  = self.DEFAULT_stiffness.copy()
        self.dpos0      = self.DEFAULT_dpos0.copy()
        self.relax_pars = self.DEFAULT_relax_pars.copy()
        self.surfFF     = self.DEFAULT_surfFF.copy()
        self.tipQs      = self.DEFAULT_tipQs.copy()
        self.tipQZs     = self.DEFAULT_tipQZs.copy()
        # FDBM scan state (set by setup_fdbm_grid)
        self.img_FF_fdbm  = None   # cl.Image holding F_total (Fx,Fy,Fz,E)
        self.fdbm_dinvA   = None   # float4 for interpFE normalized coords
        self.fdbm_dinvB   = None
        self.fdbm_dinvC   = None
        self.fdbm_origin  = None   # (3,) grid origin [Ang]
        self.fdbm_step    = None   # grid spacing [Ang]
        self.fdbm_shape   = None   # (nx,ny,nz)
        # Contact-surface state (fit_contact_surface / run_scan_contact; no 3D img_FF)
        self.sep = None
        self.pic = None
        self.cpm = None  # contact_pme (Wave 2 host/API)
        self._cs_fit = None
        self.cs_meta = self.cs_origin_step = self.cs_dy_rc = self.cs_invRc_mstart = None
        self.cs_pic_meta = self.cs_pic_bmeta = None

    # ── buffer management ─────────────────────────────────────────────────────

    def realloc_forcefield_buffers(self, na):
        """(Re-)allocate persistent GPU buffers for make_forcefield via try_make_buffers."""
        sz_f = 4
        clJ_cols = 4 if self.use_morse else 2
        buffs = {
            "atoms": sz_f * 4 * na,       # float4 per atom (pos + charge)
            "cLJs":  sz_f * clJ_cols * na, # LJ or Morse params per atom
        }
        self.try_make_buffers(buffs, suffix="_cl")

    def realloc_scan_buffers(self, n_scan, nz):
        """(Re-)allocate persistent GPU buffers for run_scan / get_raw_FE via try_make_buffers."""
        sz_f = 4
        buffs = {
            "scan_pts": sz_f * 4 * n_scan,         # float4 per scan point
            "scan_FEs": sz_f * 4 * n_scan * nz,    # float4 per (scan_point, z_step)
            "scan_disps": sz_f * 4 * n_scan * nz,  # float4 per (scan_point, z_step)
        }
        self.try_make_buffers(buffs, suffix="_cl")

    def setup_fdbm_grid(self, F_total, origin, step):
        """
        Upload FDBM force-field image to GPU and precompute lattice vectors.
        Call once per new force field; then call scan_fdbm() repeatedly.

        Args:
            F_total: (nx,ny,nz,4) float32  columns=(Fx,Fy,Fz,E), F = -grad(E_total)
            origin:  (3,) float  grid origin [Ang]
            step:    float  grid spacing [Ang]
        """
        nx, ny, nz = F_total.shape[:3]
        Lx, Ly, Lz = nx*step, ny*step, nz*step
        # Reorder (nx,ny,nz,4) -> (nz,ny,nx,4) for OpenCL 3D image layout
        F_img = np.ascontiguousarray(F_total.transpose(2, 1, 0, 3), dtype=np.float32)
        mf  = cl.mem_flags
        fmt = cl.ImageFormat(cl.channel_order.RGBA, cl.channel_type.FLOAT)
        self.img_FF_fdbm = cl.Image(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, fmt, shape=(nx, ny, nz), hostbuf=F_img)
        # Coordinate transform: coord = (pos - origin) / L = pos/L - origin/L
        # dinvA/B/C dot pos gives normalized coord 0..1 within grid
        self.fdbm_dinvA, self.fdbm_dinvB, self.fdbm_dinvC = self._make_dinv_axis_aligned(
            np.array([Lx, Ly, Lz]), np.asarray(origin, dtype=np.float32), (nx, ny, nz))
        self.fdbm_origin = np.asarray(origin, dtype=np.float32)
        self.fdbm_step = float(step)
        self.fdbm_shape = (nx, ny, nz)
        debug_print(1, f"AFMulator.setup_fdbm_grid: grid={nx}x{ny}x{nz}  step={step:.3f}  L=({Lx:.1f},{Ly:.1f},{Lz:.1f}) Ang")

    def setup_fdbm_grid_from_img(self, img_F, shape, origin, step):
        """Device-side FDBM grid setup (no host F_total upload). New path; does not replace setup_fdbm_grid."""
        nx, ny, nz = [int(x) for x in shape[:3]]
        Lx, Ly, Lz = nx * step, ny * step, nz * step
        mf = cl.mem_flags
        fmt = cl.ImageFormat(cl.channel_order.RGBA, cl.channel_type.FLOAT)
        # Persistent image for scan; READ_WRITE so we can device-copy from gradient output
        if getattr(self, 'img_FF_fdbm', None) is None or self.fdbm_shape != (nx, ny, nz):
            self.img_FF_fdbm = cl.Image(self.ctx, mf.READ_WRITE, fmt, shape=(nx, ny, nz))
        cl.enqueue_copy(self.queue, self.img_FF_fdbm, img_F,
                        src_origin=(0, 0, 0), dest_origin=(0, 0, 0), region=(nx, ny, nz))
        self.queue.finish()
        self.fdbm_dinvA, self.fdbm_dinvB, self.fdbm_dinvC = self._make_dinv_axis_aligned(
            np.array([Lx, Ly, Lz]), np.asarray(origin, dtype=np.float32), (nx, ny, nz))
        self.fdbm_origin = np.asarray(origin, dtype=np.float32)
        self.fdbm_step = float(step)
        self.fdbm_shape = (nx, ny, nz)

    def sample_fdbm(self, queries):
        """Trilinear (E,F) at arbitrary world positions from img_FF_fdbm (getFEinPoints).

        queries: (N,3) positions [Ang], inside origin .. origin+(shape-1)*step per axis.
        Out-of-grid points are rejected (sampler_1 is CLK_ADDRESS_REPEAT — no silent wrap).
        Returns: (E (N,), F (N,3)) float32.
        """
        assert self.img_FF_fdbm is not None, "call setup_fdbm_grid() first"
        q = np.asarray(queries, dtype=np.float32)
        if q.ndim != 2 or q.shape[1] != 3 or q.shape[0] == 0:
            raise ValueError(f'queries must be non-empty (N,3), got shape {q.shape}')
        if not np.isfinite(q).all():
            raise ValueError('queries contain non-finite values')
        lo = self.fdbm_origin.astype(np.float32)
        hi = (lo + (np.asarray(self.fdbm_shape, dtype=np.float64) - 1.0) * np.float64(self.fdbm_step)).astype(np.float32)
        if np.any(q < lo) or np.any(q > hi):
            raise ValueError(f'queries outside FDBM grid: allowed origin={lo} max={hi}')
        nq = q.shape[0]
        self.try_make_buffers({'fdbm_pts': nq * 16, 'fdbm_fes': nq * 16}, suffix='_cl')
        pts = np.zeros((nq, 4), dtype=np.float32)
        pts[:, :3] = q
        self.toGPU_(self.fdbm_pts_cl, pts)
        self.prg.getFEinPoints(self.queue, (nq,), (1,), self.img_FF_fdbm, self.fdbm_pts_cl, self.fdbm_fes_cl, self.fdbm_dinvA, self.fdbm_dinvB, self.fdbm_dinvC)
        self.queue.finish()
        out = np.zeros((nq, 4), dtype=np.float32)
        self.fromGPU_(self.fdbm_fes_cl, out)
        return out[:, 3].copy(), out[:, :3].copy()

    def compute_dispersion_to_img_cl(self, atomPos, atomTypes, origin, step, ngrid, C6_atom_dict=None, C6_CO=30.0, RA=1.5):
        """Dispersion → image3d on GPU (no host download). New helper for fast S3."""
        if C6_atom_dict is None:
            C6_atom_dict = {1: 6.5, 6: 24.0, 7: 20.0, 8: 15.0}
        nx, ny, nz = [int(i) for i in ngrid[:3]]
        natoms = len(atomPos)
        atoms_arr = np.zeros((natoms, 4), dtype=np.float32)
        atoms_arr[:, :3] = np.asarray(atomPos, dtype=np.float32)
        C6_atom = np.array([C6_atom_dict.get(z, 1.0) for z in atomTypes], dtype=np.float32)
        C6_params = np.zeros((natoms, 2), dtype=np.float32)
        C6_params[:, 0] = np.sqrt(C6_atom * C6_CO)
        self.realloc_dispersion_buffers(natoms)
        self.toGPU_(self.disp_atoms_cl, atoms_arr)
        self.toGPU_(self.disp_C6_cl, C6_params)
        origin = np.asarray(origin, dtype=np.float32)
        step_f = float(step)
        grid_p0 = np.array([origin[0], origin[1], origin[2], 0.0], dtype=np.float32)
        grid_dA = np.array([step_f, 0.0, 0.0, 0.0], dtype=np.float32)
        grid_dB = np.array([0.0, step_f, 0.0, 0.0], dtype=np.float32)
        grid_dC = np.array([0.0, 0.0, step_f, 0.0], dtype=np.float32)
        nGrid = np.array([nx, ny, nz, nx * ny * nz], dtype=np.int32)
        mf = cl.mem_flags
        fmt = cl.ImageFormat(cl.channel_order.RGBA, cl.channel_type.FLOAT)
        if getattr(self, 'img_disp_fast', None) is None or getattr(self, '_disp_fast_shape', None) != (nx, ny, nz):
            self.img_disp_fast = cl.Image(self.ctx, mf.READ_WRITE, fmt, shape=(nx, ny, nz))
            self._disp_fast_shape = (nx, ny, nz)
        self.prg.evalDispersion_toImg(
            self.queue, (nx * ny * nz,), (32,),
            np.int32(natoms), self.disp_atoms_cl, self.disp_C6_cl, self.img_disp_fast,
            nGrid, grid_p0, grid_dA, grid_dB, grid_dC, np.float32(RA * RA),
        )
        return self.img_disp_fast

    def compose_E_and_gradient_fast_cl(self, E_pauli_cl, E_es_cl, img_vdw, step, shape):
        """Compose E_total on GPU from Pauli+ES buffers + vdW image, then central-diff gradient. No host E transfer."""
        nx, ny, nz = [int(x) for x in shape[:3]]
        mf = cl.mem_flags
        fmt = cl.ImageFormat(cl.channel_order.RGBA, cl.channel_type.FLOAT)
        # READ_WRITE so compose can write then gradient can read (no host / no image copy)
        if getattr(self, 'img_E_compose', None) is None or getattr(self, '_grad_shape', None) != (nx, ny, nz):
            self.img_E_compose = cl.Image(self.ctx, mf.READ_WRITE, fmt, shape=(nx, ny, nz))
            self.img_F_out = cl.Image(self.ctx, mf.WRITE_ONLY, fmt, shape=(nx, ny, nz))
            self._grad_shape = (nx, ny, nz)
        gs = (self._roundup(nx, 8), self._roundup(ny, 8), self._roundup(nz, 4))
        ls = (8, 8, 4)
        self.prg.fdbm_compose_E_to_img(
            self.queue, gs, ls,
            E_pauli_cl.data, E_es_cl.data, img_vdw, self.img_E_compose,
            np.int32(nx), np.int32(ny), np.int32(nz),
        )
        self.prg.gradient_central_diff(self.queue, gs, ls, self.img_E_compose, self.img_F_out, np.float32(step))
        self.queue.finish()
        return self.img_F_out

    def download_image_rgba_xyz(self, img, shape):
        """Download RGBA image3d → (nx,ny,nz,4) host. Diagnostics / cache only."""
        nx, ny, nz = [int(x) for x in shape[:3]]
        host = np.empty((nz, ny, nx, 4), dtype=np.float32)
        cl.enqueue_copy(self.queue, host, img, origin=(0, 0, 0), region=(nx, ny, nz))
        self.queue.finish()
        return np.ascontiguousarray(host.transpose(2, 1, 0, 3))

    def scan_fdbm(self, scan_xs, scan_ys, probe_heights, mol_z=0.0,
                  ppm_mode=True, use_fire=True,
                  K_LAT=0.03, K_RAD=20.0, bond_length=3.0,
                  stiffness=None, dpos0=None, relax_pars=None,
                  osc_dir=(0., 0., 1.), base_pos=(0., 0., 0.),
                  reverse=False, scan_pts=None):
        """
        GPU probe-particle relaxation over a 2D scan using relaxStrokes kernel.
        Requires setup_fdbm_grid() to be called first.

        Two tip models (ppm_mode switch):
          ppm_mode=True  (default, physical PPM):
            Probe on a radial bond of length L below tip-apex.
            dpos0 = (0, 0, -bond_length, bond_length)
            stiffness = (-K_LAT, -K_LAT, -K_LAT, -K_RAD)
            Probe heights are O-apex heights above mol; tip apex = probe + L.
            Stiffness units: eV/Å² (GUI enters N/m → stiffness_Nm_to_eVA2).
            Typical: K_LAT≈0.03 eV/Å² (=0.5 N/m Hapala), K_RAD=20 eV/Å², L=3–4 Å.
            WARNING: entering 0.5 as if N/m but storing eV/Å² → 8 N/m (~17× too stiff, blunt tip).

          ppm_mode=False (linear harmonic):
            Pure 3D harmonic spring, no radial bond (stiffness.w=0).
            dpos0 = (0, 0, 0, 0)  probe at tip position.
            stiffness = (-K_LAT, -K_LAT, -K_LAT, 0)  isotropic lateral spring.
            Scan heights are probe heights directly.

        Integrator modes (use_fire switch):
          use_fire=True  (default): Use FIRE optimizer (fast convergence)
          use_fire=False: Use damped velocity (matches CPU pp_relax_2d behavior)
            CPU uses: v = 0.8*v + 0.3*f, pos += v*0.3
            GPU equivalent: damp=0.2, dt=0.3 (for 50 steps N_RELAX_STEP_MAX)

        Scan direction vs oscillation direction:
          The scan volume is always approached along world z, so axis 2 remains probe height.
          osc_dir is accepted for API compatibility but does not alter this acquisition geometry;
          lateral/arbitrary df is computed afterward from the 3D (x,y,z) force volume.
          base_pos is an optional constant world-coordinate offset of the whole scan.

        Args:
            scan_xs:       (nx_s,) x scan positions [Ang, world coords]
            scan_ys:       (ny_s,) y scan positions [Ang]
            probe_heights: (nz_s,) probe z heights above mol_z [Ang]
            mol_z:         float  z of molecule top [Ang]
            ppm_mode:      bool  True=PPM radial bond, False=simple harmonic
            use_fire:      bool  True=FIRE integrator, False=damped velocity
            K_LAT:         float  lateral stiffness [eV/Å²]
            K_RAD:         float  radial bond stiffness [eV/Å²]
            bond_length:   float  CO bond length [Ang]
            stiffness:     (4,) float4 override; None -> auto from mode
            dpos0:         (4,) float4 override; None -> auto from mode
            relax_pars:    (4,) float4 (dt,damp,tmin,tmax); None -> auto from mode/use_fire
            osc_dir:       (3,) df oscillation direction; scan approach remains along z
            base_pos:      (3,) constant world-coordinate scan offset
            reverse:       bool  True=scan z ascending (backward stroke for dissipation)
            scan_pts:      optional explicit stroke-start points (n_scan,>=3) world
                           coords — overrides the regular scan_xs x scan_ys raster
                           (for warped/rotated raster variants); z is overridden by
                           the stroke start height

        Returns:
            FEs_relax: (nx_s, ny_s, nz_s, 4) float32  relaxed (Fx,Fy,Fz,E) at probe pos
                       iz=0 corresponds to probe_heights[0] (lowest z)
        """
        assert self.img_FF_fdbm is not None, "call setup_fdbm_grid() first"
        nx_s, ny_s, nz_s = len(scan_xs), len(scan_ys), len(probe_heights)
        n_scan = nx_s * ny_s
        origin = self.fdbm_origin

        # Validate the requested df direction here, but do not confuse it with z approach.
        osc_n = np.asarray(osc_dir, dtype=np.float32)
        osc_norm = float(np.linalg.norm(osc_n))
        if osc_n.shape != (3,) or not np.isfinite(osc_norm) or osc_norm <= 0.0:
            raise ValueError(f"osc_dir must be a finite non-zero vector, got {osc_dir!r}")
        base = np.asarray(base_pos, dtype=np.float32)
        if base.shape != (3,) or not np.isfinite(base).all():
            raise ValueError(f"base_pos must contain three finite coordinates, got {base_pos!r}")

        # Physical PPM: probe hangs bond_length below tip-apex along z.
        # probe_heights remain z positions independently of the df oscillation direction.
        stiffness_v  = np.array([-K_LAT, -K_LAT, -K_LAT, -K_RAD], dtype=np.float32) if stiffness is None else np.array(stiffness, dtype=np.float32)
        dpos0_v      = np.array([0., 0., -bond_length, bond_length], dtype=np.float32) if dpos0 is None else np.array(dpos0, dtype=np.float32)
        z_start = float(np.max(probe_heights)) + mol_z + bond_length + float(base[2])

        # --- integrator parameters ---
        if relax_pars is not None:
            relax_pars_v = np.array(relax_pars, dtype=np.float32)
        elif use_fire:
            relax_pars_v = self.relax_pars.copy()  # FIRE: default (dt=0.5, damp=0.1)
        else:
            # Damped velocity: match CPU pp_relax_2d (v=0.8*v+0.3*f, pos+=v*0.3)
            # OpenCL: v*=(1-damp), v+=f*dt, pos+=v*dt -> damp=0.2, dt=0.3
            relax_pars_v = np.array([0.3, 0.2, 0.03, 0.3], dtype=np.float32)

        # --- build scan point buffer (grid-local coordinates) ---
        # Tip starts at highest z and approaches the sample along z (forward).
        # reverse=True: start at lowest z, step upward (backward stroke for dissipation).
        heights_sorted = np.sort(probe_heights)
        dh = float(heights_sorted[-1] - heights_sorted[0]) / max(nz_s - 1, 1) if nz_s > 1 else 0.
        if reverse:
            dTip = np.array([0., 0., +dh, 0.], dtype=np.float32)
            z_start = float(heights_sorted[0]) + mol_z + bond_length + float(base[2])
        else:
            dTip = np.array([0., 0., -dh, 0.], dtype=np.float32)
            z_start = float(heights_sorted[-1]) + mol_z + bond_length + float(base[2])

        # vectorised: outer product of scan_xs, scan_ys -> (nx_s*ny_s, 4)
        # pts must be world coordinates (Ang); interpFE applies the full dinv transform internally
        if scan_pts is None:
            gx, gy = np.meshgrid(scan_xs, scan_ys, indexing='ij')
            pts = np.zeros((n_scan, 4), dtype=np.float32)
            pts[:, 0] = gx.ravel() + base[0]
            pts[:, 1] = gy.ravel() + base[1]
            pts[:, 2] = z_start
        else:
            pts = np.asarray(scan_pts, dtype=np.float32).reshape(-1, np.asarray(scan_pts).shape[-1]).copy()
            assert pts.shape[0] == n_scan, f'scan_pts has {pts.shape[0]} rows, expected n_scan={n_scan}'
            pts = np.pad(pts[:, :3], ((0, 0), (0, 4 - 3)), mode='constant')
            pts[:, 2] = z_start

        # --- allocate/reuse GPU scan buffers ---
        self.realloc_scan_buffers(n_scan, nz_s)
        self.toGPU_(self.scan_pts_cl, pts)

        # --- launch relaxStrokes ---
        self.prg.relaxStrokes(
            self.queue, (max(n_scan, 1),), (1,),
            self.img_FF_fdbm,
            self.scan_pts_cl,
            self.scan_FEs_cl,
            self.scan_disps_cl,
            self.fdbm_dinvA, self.fdbm_dinvB, self.fdbm_dinvC,
            dTip,
            stiffness_v, dpos0_v, relax_pars_v,
            np.int32(nz_s)
        )
        self.queue.finish()

        # --- download and reshape ---
        FEs_h = np.zeros((n_scan * nz_s, 4), dtype=np.float32)
        disps_h = np.zeros((n_scan * nz_s, 4), dtype=np.float32)
        self.fromGPU_(self.scan_FEs_cl, FEs_h)
        self.fromGPU_(self.scan_disps_cl, disps_h)
        self.queue.finish()

        # relaxStrokes: iz=0=highest z (forward) or iz=0=lowest z (reverse); flip forward to iz=0=lowest
        if reverse:
            FEs_relax = FEs_h.reshape(nx_s, ny_s, nz_s, 4)
            disps_relax = disps_h.reshape(nx_s, ny_s, nz_s, 4)
        else:
            FEs_relax = FEs_h.reshape(nx_s, ny_s, nz_s, 4)[:, :, ::-1, :]
            disps_relax = disps_h.reshape(nx_s, ny_s, nz_s, 4)[:, :, ::-1, :]
        Fz = FEs_relax[:,:,:,2]
        debug_print(1, f"  AFMulator.scan_fdbm: Fz min={Fz.min():.4f}  max={Fz.max():.4f}  mean={Fz.mean():.4f} eV/Ang  ppm_mode={ppm_mode}")
        
        tip_disp = {
            'dx': disps_relax[..., 0],
            'dy': disps_relax[..., 1],
            'dz': disps_relax[..., 2]
        }
        return FEs_relax, tip_disp

    def scan_fdbm_2d(self, scan_xs, scan_ys, probe_heights, mol_z=0.0, K_LAT=0.03, dt=0.3, damp=0.2):
        """
        2D lateral-only relaxation using relaxStrokes2D kernel.
        Exactly matches CPU pp_relax_2d: z fixed per slice, only x,y relax with damped MD.
        Damped update: v *= (1-damp); v += F*dt; pos += v*dt
        Probe resets to anchor at start of each height slice (same as CPU).
        Stiffness units: eV/Å²  (0.03 ≈ 0.5 N/m Hapala; GUI converts N/m → eV/Å²)

        Args:
            scan_xs:       (nx_s,) x scan positions [Ang, world coords]
            scan_ys:       (ny_s,) y scan positions [Ang]
            probe_heights: (nz_s,) probe heights above mol_z, ascending [Ang]
            mol_z:         float  z of molecule top [Ang]
            K_LAT:         float  lateral stiffness [eV/Å²]
            dt:            float  time step
            damp:          float  damping coefficient (v *= 1-damp)

        Returns:
            FEs_relax: (nx_s, ny_s, nz_s, 4) float32  (Fx,Fy,Fz,E) at relaxed pos
                       iz=0 = probe_heights[0] (lowest z)
        """
        assert self.img_FF_fdbm is not None, "call setup_fdbm_grid() first"
        nx_s, ny_s, nz_s = len(scan_xs), len(scan_ys), len(probe_heights)
        n_scan = nx_s * ny_s

        # heights descending: iz=0 = highest, iz=nz-1 = lowest
        heights_desc = np.sort(probe_heights)[::-1]
        dh = float(heights_desc[0] - heights_desc[-1]) / max(nz_s - 1, 1) if nz_s > 1 else 0.
        z_start = float(heights_desc[0]) + mol_z   # world z of first (highest) slice

        gx, gy = np.meshgrid(scan_xs, scan_ys, indexing='ij')
        pts = np.zeros((n_scan, 4), dtype=np.float32)
        pts[:, 0] = gx.ravel()
        pts[:, 1] = gy.ravel()
        pts[:, 2] = z_start

        self.realloc_scan_buffers(n_scan, nz_s)
        self.toGPU_(self.scan_pts_cl, pts)
        self.prg.relaxStrokes2D(
            self.queue, (n_scan,), (1,),
            self.img_FF_fdbm,
            self.scan_pts_cl,
            self.scan_FEs_cl,
            self.scan_disps_cl,
            self.fdbm_dinvA, self.fdbm_dinvB, self.fdbm_dinvC,
            np.float32(K_LAT), np.float32(dh),
            np.float32(dt),    np.float32(damp),
            np.int32(nz_s)
        )
        self.queue.finish()
        FEs_h = np.zeros((n_scan * nz_s, 4), dtype=np.float32)
        disps_h = np.zeros((n_scan * nz_s, 4), dtype=np.float32)
        self.fromGPU_(self.scan_FEs_cl, FEs_h)
        self.fromGPU_(self.scan_disps_cl, disps_h)
        self.queue.finish()
        # flip iz so iz=0 = lowest z (matches CPU pp_relax_2d order)
        FEs_relax = FEs_h.reshape(nx_s, ny_s, nz_s, 4)[:, :, ::-1, :]
        disps_relax = disps_h.reshape(nx_s, ny_s, nz_s, 4)[:, :, ::-1, :]
        Fz = FEs_relax[:,:,:,2]
        print(f"  AFMulator.scan_fdbm_2d: Fz min={Fz.min():.4f}  max={Fz.max():.4f}  mean={Fz.mean():.4f} eV/Ang")
        
        tip_disp = {
            'dx': disps_relax[..., 0],
            'dy': disps_relax[..., 1],
            'dz': disps_relax[..., 2]
        }
        return FEs_relax, tip_disp

    def realloc_dispersion_buffers(self, natoms):
        """(Re-)allocate persistent GPU buffers for dispersion computation via try_make_buffers."""
        sz_f = 4
        buffs = {
            "disp_atoms": sz_f * 4 * natoms,      # float4 per atom (pos + charge)
            "disp_C6": sz_f * 2 * natoms,          # float2 per atom (C6_eff, 0)
        }
        self.try_make_buffers(buffs, suffix="_cl")

    # ── molecule loading ──────────────────────────────────────────────────────

    def load_molecule(self, xyz_path):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__),'..','..'))
        from ..AtomicSystem import AtomicSystem
        self.mol = AtomicSystem(fname=xyz_path)
        print(f"AFMulator.load_molecule: {self.mol.natoms} atoms  enames[:5]={self.mol.enames[:5]}")
        return self.mol

    def assign_params(self, params_path=None, tip_R=1.452, tip_E=0.0006808, tip_alpha=-1.8):
        """
        Assign LJ (c6,c12) or Morse (R0,E0,alpha) params from ElementTypes.dat.
        Combination rules: R0_ij = tip_R + R_sample,  E0_ij = sqrt(tip_E * E_sample).
        LJ: c6 = 2*E0*R0^6, c12 = E0*R0^12  (matches getLJ in AFM.cl).
        """
        assert self.mol is not None, "call load_molecule() first"
        if params_path is None:
            params_path = os.path.realpath(
                os.path.join(self.cl_src_dir,'..','..','ElementTypes.dat'))
        from ..topology.FFparams import read_element_types
        et = read_element_types(params_path)
        self.elem_types = et
        na = self.mol.natoms
        atoms = np.zeros((na,4), dtype=np.float32)
        atoms[:,:3] = self.mol.apos[:na,:3].astype(np.float32)
        if self.mol.qs is not None:
            atoms[:,3] = self.mol.qs[:na].astype(np.float32)
        if self.use_morse:
            cMs = np.zeros((na,4), dtype=np.float32)
            for ia,ename in enumerate(self.mol.enames[:na]):
                e = et.get(ename)
                assert e is not None, f"Element '{ename}' not in ElementTypes.dat"
                R0 = tip_R + e.RvdW
                E0 = np.sqrt(abs(tip_E * e.EvdW))
                cMs[ia] = [R0, E0, tip_alpha, 0.]
            self.cLJs_arr = cMs
        else:
            cLJs = np.zeros((na,2), dtype=np.float32)
            for ia,ename in enumerate(self.mol.enames[:na]):
                e = et.get(ename)
                assert e is not None, f"Element '{ename}' not in ElementTypes.dat"
                R0 = tip_R + e.RvdW
                E0 = np.sqrt(abs(tip_E * e.EvdW))
                cLJs[ia] = [2.*E0*R0**6, E0*R0**12]
            self.cLJs_arr = cLJs
        self.atoms_arr = atoms
        print(f"AFMulator.assign_params: {'Morse' if self.use_morse else 'LJ'} for {na} atoms")
        return atoms, self.cLJs_arr

    # ── grid setup ────────────────────────────────────────────────────────────

    def setup_grid(self, n=(100,100,60), L=None, margin=3.0, z_top=12.0, shift_atoms=True):
        """
        Set up 3D force-field grid.
        shift_atoms=True (default): shift molecule so grid origin is (0,0,0), dinv without offset.
        shift_atoms=False: keep world coords (matches ContactSurface fit bbox); dinv includes -p0/L.
        n: (nx,ny,nz)  L: (Lx,Ly,Lz) Ang  margin: xy pad  z_top: extra z above molecule.
        """
        assert self.atoms_arr is not None, "call assign_params() first"
        apos = self.atoms_arr[:,:3]
        mn, mx = apos.min(axis=0), apos.max(axis=0)
        if L is None:
            L = np.array([(mx[0]-mn[0])+2*margin,
                          (mx[1]-mn[1])+2*margin,
                          (mx[2]-mn[2])+margin+z_top], dtype=np.float32)
        else:
            L = np.array(L, dtype=np.float32)
        self.n = np.array(n, dtype=np.int32)
        nx,ny,nz = n
        p0_raw = np.array([mn[0]-margin, mn[1]-margin, mn[2]-margin/2], dtype=np.float32)
        if shift_atoms:
            self.mol_shift = -p0_raw
            self.atoms_arr[:,:3] += self.mol_shift
            self.p0 = np.zeros(4, dtype=np.float32)
            ox, oy, oz = 0., 0., 0.
        else:
            self.mol_shift = np.zeros(3, dtype=np.float32)
            self.p0 = np.array([p0_raw[0], p0_raw[1], p0_raw[2], 0.], dtype=np.float32)
            ox, oy, oz = float(p0_raw[0]), float(p0_raw[1]), float(p0_raw[2])
        self.dA    = np.array([L[0]/nx, 0., 0., 0.], dtype=np.float32)
        self.dB    = np.array([0., L[1]/ny, 0., 0.], dtype=np.float32)
        self.dC    = np.array([0., 0., L[2]/nz, 0.], dtype=np.float32)
        self.dinvA, self.dinvB, self.dinvC = self._make_dinv_axis_aligned(
            L, np.array([ox, oy, oz], dtype=np.float32), (nx, ny, nz))
        self.L = L
        grid_bytes = int(nx*ny*nz*4*4)  # float4 image
        if not hasattr(self, '_vram_bytes'): self._vram_bytes = 0
        warn = "" if grid_bytes <= getattr(self, '_max_alloc', grid_bytes+1) else " [exceeds device max_alloc!]"
        print(f"AFMulator.setup_grid: n={n} L={L} mol_shift={self.mol_shift} | FF image ~{_bytes_to_gb(grid_bytes):.3f} GB{warn}")
        self._grid_bytes = grid_bytes
        return L

    def setup_grid_world(self, p0_xyz, L_xyz, n):
        """World-frame GridFF box (no atom shift) — for comparing scans in assembly/lab coords.

        p0_xyz: (3,) lower corner [Å]; L_xyz: (3,) box size; n: (nx,ny,nz).
        """
        assert self.atoms_arr is not None, "call assign_params() first"
        nx, ny, nz = [int(v) for v in n]
        p0 = np.asarray(p0_xyz, dtype=np.float32).reshape(3)
        L = np.asarray(L_xyz, dtype=np.float32).reshape(3)
        if np.any(L <= 0) or min(nx, ny, nz) < 2:
            raise ValueError(f'setup_grid_world: invalid p0={p0} L={L} n={n}')
        self.n = np.array([nx, ny, nz], dtype=np.int32)
        self.mol_shift = np.zeros(3, dtype=np.float32)
        self.p0 = np.array([p0[0], p0[1], p0[2], 0.], dtype=np.float32)
        self.dA = np.array([L[0] / nx, 0., 0., 0.], dtype=np.float32)
        self.dB = np.array([0., L[1] / ny, 0., 0.], dtype=np.float32)
        self.dC = np.array([0., 0., L[2] / nz, 0.], dtype=np.float32)
        self.dinvA, self.dinvB, self.dinvC = self._make_dinv_axis_aligned(
            L, p0, (nx, ny, nz))
        self.L = L
        grid_bytes = int(nx * ny * nz * 4 * 4)
        warn = "" if grid_bytes <= getattr(self, '_max_alloc', grid_bytes + 1) else " [exceeds device max_alloc!]"
        print(f"AFMulator.setup_grid_world: n=({nx},{ny},{nz}) p0={p0} L={L} | FF image ~{_bytes_to_gb(grid_bytes):.3f} GB{warn}")
        self._grid_bytes = grid_bytes
        return L

    def setup_grid_lvec(self, n=(100, 100, 60), margin_z=2.0, z_top=12.0):
        """Set up primitive-cell force-field grid aligned with mol.lvec.

        - x,y are along mol.lvec[0], mol.lvec[1] (skew cells supported)
        - z is Cartesian along mol.lvec[2] if present, otherwise +z axis
        - grid uses normalized image sampling with periodic wrap (sampler uses repeat/mirrored-repeat)

        This expects atoms_arr to already be in the same coordinate frame as mol.lvec.
        """
        assert self.atoms_arr is not None, "call assign_params() first"
        assert self.mol is not None and getattr(self.mol, 'lvec', None) is not None, \
            "setup_grid_lvec requires mol.lvec (periodic system)"

        nx, ny, nz = [int(x) for x in n]
        if nx <= 1 or ny <= 1 or nz <= 1:
            raise ValueError(f"setup_grid_lvec: invalid n={n}")

        a = self.mol.lvec[0, :3].astype(np.float32)
        b = self.mol.lvec[1, :3].astype(np.float32)
        c = self.mol.lvec[2, :3].astype(np.float32) if self.mol.lvec.shape[0] > 2 else np.array([0., 0., 1.], dtype=np.float32)

        # z extent from atoms + padding
        apos = self.atoms_arr[:, :3]
        zmin = float(apos[:, 2].min())
        zmax = float(apos[:, 2].max())
        Lz = (zmax - zmin) + float(margin_z) + float(z_top)
        if Lz <= 0:
            raise ValueError(f"setup_grid_lvec: invalid Lz={Lz}")

        # Shift atoms so that bottom is near z=margin_z*0.5, keep x,y in cell frame (no bbox shift)
        p0z = zmin - 0.5*float(margin_z)
        self.mol_shift = np.array([0., 0., -p0z], dtype=np.float32)
        self.atoms_arr[:, :3] += self.mol_shift[None, :]

        self.n = np.array([nx, ny, nz], dtype=np.int32)
        self.p0 = np.zeros(4, dtype=np.float32)
        self.dA = np.array([a[0]/nx, a[1]/nx, a[2]/nx, 0.], dtype=np.float32)
        self.dB = np.array([b[0]/ny, b[1]/ny, b[2]/ny, 0.], dtype=np.float32)
        self.dC = np.array([0., 0., Lz/nz, 0.], dtype=np.float32)

        # Inverse mapping for normalized coordinates u,v,w in [0,1]
        # pos = a*u + b*v + (0,0,Lz*w)
        M = np.stack([a, b, np.array([0., 0., Lz], dtype=np.float32)], axis=1).astype(np.float64)  # 3x3
        det = float(np.linalg.det(M))
        if abs(det) < 1e-12:
            raise ValueError(f"setup_grid_lvec: singular cell matrix det={det} for a={a} b={b} Lz={Lz}")
        invMT = np.linalg.inv(M).T.astype(np.float32)
        self.dinvA, self.dinvB, self.dinvC = self._make_dinv_lvec(invMT, (nx, ny, nz))

        self.L = np.array([np.linalg.norm(a), np.linalg.norm(b), Lz], dtype=np.float32)
        grid_bytes = int(nx * ny * nz * 4 * 4)
        warn = "" if grid_bytes <= getattr(self, '_max_alloc', grid_bytes+1) else " [exceeds device max_alloc!]"
        print(f"AFMulator.setup_grid_lvec: n=({nx},{ny},{nz}) a={a} b={b} Lz={Lz:.3f} mol_shift={self.mol_shift} | FF image ~{_bytes_to_gb(grid_bytes):.3f} GB{warn}")
        self._grid_bytes = grid_bytes
        return self.L

    # ── force field ───────────────────────────────────────────────────────────

    def make_forcefield(self, bAlloc=True):
        """Upload atom data to GPU and run evalLJC_QZs_toImg (or evalMorseC_QZs_toImg)."""
        assert self.n is not None, "call setup_grid() first"
        nx,ny,nz = self.n
        na = len(self.atoms_arr)
        nMax = int(nx*ny*nz)
        mf = cl.mem_flags
        img_bytes = nx*ny*nz*4*4
        print(f"AFMulator.make_forcefield: na={na} grid=({nx},{ny},{nz}) img={_bytes_to_gb(img_bytes):.3f} GB")
        if img_bytes > self._max_alloc:
            raise MemoryError(f"FF image needs {img_bytes} bytes ({_bytes_to_gb(img_bytes):.3f} GB) > device max_alloc {_bytes_to_gb(self._max_alloc):.3f} GB")
        # 3D image dimension guard
        max_w = self.ctx.devices[0].get_info(cl.device_info.IMAGE3D_MAX_WIDTH)
        max_h = self.ctx.devices[0].get_info(cl.device_info.IMAGE3D_MAX_HEIGHT)
        max_d = self.ctx.devices[0].get_info(cl.device_info.IMAGE3D_MAX_DEPTH)
        if nx > max_w or ny > max_h or nz > max_d:
            raise MemoryError(f"FF image dims {nx}x{ny}x{nz} exceed device limits {max_w}x{max_h}x{max_d}; reduce spacing/margin/z_top")
        # Persistent atom/cLJ buffers
        if bAlloc:
            self.realloc_forcefield_buffers(na)
        self.toGPU_(self.atoms_cl, self.atoms_arr)
        self.toGPU_(self.cLJs_cl,  self.cLJs_arr)
        # img_FF is a cl.Image (not a Buffer) -- reallocate only when shape changes
        fmt = cl.ImageFormat(cl.channel_order.RGBA, cl.channel_type.FLOAT)
        if self.img_FF is None or getattr(self.img_FF, 'shape', None) != (nx, ny, nz):
            try:
                self.img_FF = cl.Image(self.ctx, mf.READ_WRITE, fmt, shape=(nx,ny,nz))
            except Exception as e:
                print(f"AFMulator.make_forcefield: cl.Image allocation failed for shape {nx}x{ny}x{nz} : {e}")
                raise
        gs  = (self._roundup(nMax, self.nloc),)
        ls  = (self.nloc,)
        nGrid = np.array([nx,ny,nz,nMax], dtype=np.int32)
        print(f"AFMulator.make_forcefield: na={na} nGrid={nGrid[:3]} gs={gs[0]}")
        kernel_name = "evalMorseC_QZs_toImg" if self.use_morse else "evalLJC_QZs_toImg"
        try:
            getattr(self.prg, kernel_name)(
                self.queue, gs, ls,
                np.int32(na),
                self.atoms_cl, self.cLJs_cl,
                self.img_FF,
                nGrid, self.p0,
                self.dA, self.dB, self.dC,
                self.tipQs, self.tipQZs
            )
            self.queue.finish()
        except Exception as e:
            print(f"AFMulator.make_forcefield: kernel {kernel_name} failed: {e}")
            raise
        print("AFMulator.make_forcefield: done")

    # ── scan ──────────────────────────────────────────────────────────────────

    def run_scan(self, nxy=(50,50), nz=60, dtip=-0.1,
                 scan_p0=None, scan_da=None, scan_db=None, bAlloc=True,
                 osc_dir=(0., 0., 1.)):
        """
        Run relaxStrokesTilted for (nx_scan × ny_scan) scan points.
        Returns FEs (nx_scan, ny_scan, nz, 4) and pts (nx_scan, ny_scan, 3).
        scan_p0/da/db: scan grid in kernel-space (post mol_shift); None = auto from bounding box.
        osc_dir: (3,) df direction metadata; acquisition still approaches along world z.
        """
        assert self.img_FF is not None, "call make_forcefield() first"
        nx_s, ny_s = nxy
        n_scan = nx_s * ny_s
        if scan_p0 is None:
            apos = self.atoms_arr[:,:3]
            mn, mx = apos.min(axis=0), apos.max(axis=0)
            x0 = mn[0] + (mx[0]-mn[0])*0.05
            y0 = mn[1] + (mx[1]-mn[1])*0.05
            # tip start = mol_top + clearance + |dpos0_z|  so probe starts clearance above mol
            clearance = 5.0  # Ang above molecule surface where probe begins
            z0 = float(mx[2]) + clearance + abs(float(self.dpos0[2]))
            scan_p0 = np.array([x0, y0, z0], dtype=np.float32)
            scan_da = np.array([(mx[0]-mn[0])*0.9/max(nx_s-1,1), 0., 0.], dtype=np.float32)
            scan_db = np.array([0., (mx[1]-mn[1])*0.9/max(ny_s-1,1), 0.], dtype=np.float32)
        print(f"AFMulator.run_scan: nxy={nxy} nz={nz} dtip={dtip}")
        print(f"  scan_p0={scan_p0}  da={scan_da}  db={scan_db}")
        pts = np.zeros((n_scan,4), dtype=np.float32)
        k = 0
        for ix in range(nx_s):
            for iy in range(ny_s):
                pts[k,:3] = scan_p0 + scan_da*ix + scan_db*iy
                k += 1
        FEs_bytes = n_scan*nz*4*4
        if FEs_bytes > self._max_alloc:
            raise MemoryError(f"run_scan: FEs buffer needs {FEs_bytes} bytes ({_bytes_to_gb(FEs_bytes):.3f} GB) > device max_alloc {_bytes_to_gb(self._max_alloc):.3f} GB")
        if bAlloc:
            self.realloc_scan_buffers(n_scan, nz)
        self.toGPU_(self.scan_pts_cl, pts)
        FEs_h  = np.zeros((n_scan*nz, 4), dtype=np.float32)
        osc_n = np.asarray(osc_dir, dtype=np.float32)
        osc_norm = float(np.linalg.norm(osc_n))
        if osc_n.shape != (3,) or not np.isfinite(osc_norm) or osc_norm <= 0.0:
            raise ValueError(f"osc_dir must be a finite non-zero vector, got {osc_dir!r}")
        # tipC.xyz defines the physical tip frame as well as the kernel stroke direction.
        # Keep that frame unchanged: lateral df is derived from the completed xyz scan volume.
        tipC = self.tipC.copy(); tipC[3] = np.float32(dtip)
        gs = (self._roundup(n_scan, 1),)
        ls = (1,)
        self.prg.relaxStrokesTilted(
            self.queue, gs, ls,
            self.img_FF, self.scan_pts_cl, self.scan_FEs_cl,
            self.dinvA, self.dinvB, self.dinvC,
            self.tipA, self.tipB, tipC,
            self.stiffness, self.dpos0, self.relax_pars, self.surfFF,
            np.int32(nz)
        )
        self.queue.finish()
        self.fromGPU_(self.scan_FEs_cl, FEs_h)
        self.queue.finish()
        FEs = FEs_h.reshape(nx_s, ny_s, nz, 4)
        print(f"AFMulator.run_scan: done FEs.shape={FEs.shape}")
        return FEs, pts[:,:3].reshape(nx_s, ny_s, 3)

    # ── contact surface (memory-efficient Morse PP-AFM) ───────────────────────

    def _cs_fit_helper(self):
        """Lazy ContactSurfaceCL on shared ctx/queue (fit CG only).

        Built with self._pme_build_opts so the core-fit kernels (cs_sp_Av/Atv,
        CS_PME_SP_CORE) match the compiled core basis; recreated if the opts
        changed since it was built (e.g. after set_pme_core_basis)."""
        opts = getattr(self, '_pme_build_opts', None)
        if self._cs_fit is None or getattr(self._cs_fit, '_build_opts_used', None) != opts:
            from spammm.surfaces.ContactSurface import ContactSurfaceCL
            self._cs_fit = ContactSurfaceCL(ctx=self.ctx, queue=self.queue, nloc=64, bPrint=False, build_options=opts)
            self._cs_fit._build_opts_used = opts
        return self._cs_fit

    @staticmethod
    def cMs_to_plqh_reqs(atoms_arr, cMs_arr):
        """Tip-atom Morse (R0,E0 from cMs) as REQ for getMorsePLQH / cs_brute_plqh_points."""
        reqs = np.zeros((len(atoms_arr), 4), dtype=np.float32)
        reqs[:, 0] = cMs_arr[:, 0]
        reqs[:, 1] = cMs_arr[:, 1]
        reqs[:, 2] = atoms_arr[:, 3]
        return reqs

    def _brute_plqh_queries(self, queries, plqh=(1.0, 1.0, 0.0, 0.0), alpha_morse=1.8, r_damp=0.1):
        """GPU Morse PLQH reference (matches ContactSurfaceCL.eval_brute with tip-atom cMs as REQ)."""
        assert self.use_morse and self.atoms_arr is not None
        queries = np.ascontiguousarray(queries, dtype=np.float32).reshape(-1, 3)
        nq = len(queries)
        na = len(self.atoms_arr)
        nG = self._roundup(nq, 32)
        reqs = self.cMs_to_plqh_reqs(self.atoms_arr, self.cLJs_arr)
        self.try_make_buffers({'cs_queries': nG * 3 * 4, 'cs_out_fe': nG * 16, 'cs_reqs': na * 16}, suffix='_cl')
        self.realloc_forcefield_buffers(na)
        self.toGPU_(self.atoms_cl, self.atoms_arr)
        self.toGPU_(self.cs_reqs_cl, reqs)
        self.toGPU_(self.cs_queries_cl, queries.reshape(-1))
        gff = np.array([r_damp, alpha_morse, 0.0, 0.0], dtype=np.float32)
        plqh_v = np.array(plqh, dtype=np.float32)
        self.prg.cs_brute_plqh_points(self.queue, (nG,), (32,), np.int32(na), self.atoms_cl, self.cs_reqs_cl, self.cs_queries_cl, self.cs_out_fe_cl, np.int32(nq), gff, plqh_v)
        self.queue.finish()
        out = np.zeros((nq, 4), dtype=np.float32)
        cl.enqueue_copy(self.queue, out, self.cs_out_fe_cl)
        return out[:, 3], out[:, :3]

    def _brute_afm_morse_c_queries(self, queries):
        """GPU reference matching evalMorseC_QZs_toImg at arbitrary points."""
        assert self.use_morse and self.atoms_arr is not None and self.cLJs_arr is not None
        queries = np.ascontiguousarray(queries, dtype=np.float32).reshape(-1, 3)
        nq = len(queries)
        na = len(self.atoms_arr)
        nG = self._roundup(nq, 32)
        self.try_make_buffers({'cs_queries': nG * 3 * 4, 'cs_out_fe': nG * 16}, suffix='_cl')
        self.realloc_forcefield_buffers(na)
        self.toGPU_(self.atoms_cl, self.atoms_arr)
        self.toGPU_(self.cLJs_cl, self.cLJs_arr)
        self.toGPU_(self.cs_queries_cl, queries.reshape(-1))
        self.prg.cs_brute_afm_morse_c_points(self.queue, (nG,), (32,), np.int32(na), self.atoms_cl, self.cLJs_cl, self.cs_queries_cl, self.cs_out_fe_cl, np.int32(nq), self.tipQs, self.tipQZs)
        self.queue.finish()
        out = np.zeros((nq, 4), dtype=np.float32)
        cl.enqueue_copy(self.queue, out, self.cs_out_fe_cl)
        return out[:, 3], out[:, :3]

    def fit_contact_surface(self, margin=2.0, bspl_dx=0.4, poly_R=10.0, poly_z0=0.0, m_start=4, nz=5, z_offset=1.2, fit_z_half=0.4, fit_z_stack=None, fit_z_adaptive=None, fit_dx=None, fit_dy=None, fit_dz=0.15, fit_boltzmann=True, fit_boltzmann_T=None, fit_force_weight=0.0, n_iter=80, plqh=(1.0, 1.0, 0.0, 0.0), brute_ref='afm', sep=None, bPrint=True, h0_mode='spheres', h0_R_scale=0.75, h0_r_xy=8.0, s_min=None, s_max=None, allow_slow_cg=False):
        """
        Fit quasi-2D separable field to replace img_FF for PP relaxation.
        Default reference matches evalMorseC_QZs_toImg (same cMs, tip charges, and force convention).
        fit_z_adaptive=(z_lo,z_hi,dz_lo,dz_hi): offsets above contact reference z_ref
          (h0_max for spheres, atom zmax for atom_z), dz ramps linearly dz_lo→dz_hi.
        s_min/s_max: surface-following fit domain in local-s coordinates.
          When both are given, fit samples are placed at z=h0(x,y)+s_k for each (x,y),
          ensuring every lateral site gets samples at the same local-s values.
          Internally sets poly_z0=s_min, poly_R=s_max-s_min.
          Overrides fit_z_adaptive/fit_z_stack/z_offset when used.
        poly_z0/poly_R: basis coordinate is (z - h0 - poly_z0) / poly_R.
        h0_mode: 'spheres' = ray vs Morse-R0 spheres (true contact surface); 'atom_z' = legacy max atom z.
        h0_R_scale: multiply Morse R0 for sphere radii. MUST be <1 so clamp sits in hard repulsion
          (scale=1 puts h₀ at the Morse well → no repulsive wall in the basis). Default 0.75.
        fit_boltzmann: diagonal weights w=exp(-(E-E_min)/T) emphasizing low-energy (vdW-well) samples.
        fit_force_weight: optional Fx,Fy,Fz row weight in loss (1.0 = equal to E rows).
        Pass pre-fitted sep to only upload coeffs.
        """
        assert self.use_morse, "fit_contact_surface requires use_morse=True"
        assert self.atoms_arr is not None, "call assign_params() first"
        from spammm.surfaces.ContactSurface import SeparableParams, make_fit_grid, make_fit_grid_zstack, make_fit_z_planes_adaptive, make_fit_grid_surface_following, boltzmann_fit_weights, bspline_n_intervals, build_contact_height_map
        apos = self.atoms_arr[:, :3]
        if sep is not None and sep.coeffs is not None:
            self.sep = sep
            self.setup_contact_surface(sep)
            print(f"AFMulator.fit_contact_surface: reused sep n_coeff={sep.n_coeff}")
            return sep
        x0f = float(apos[:, 0].min()) - margin
        x1f = float(apos[:, 0].max()) + margin
        y0f = float(apos[:, 1].min()) - margin
        y1f = float(apos[:, 1].max()) + margin
        zmax = float(apos[:, 2].max())
        fit_dx = bspl_dx if fit_dx is None else fit_dx
        fit_dy = bspl_dx if fit_dy is None else fit_dy
        bspl_nx = bspline_n_intervals(x1f - x0f, bspl_dx)
        bspl_ny = bspline_n_intervals(y1f - y0f, bspl_dx)
        # --- contact height h0 (build before fit z planes) ---
        Rs = None
        if h0_mode == 'spheres':
            Rs = np.asarray(self.cLJs_arr[:, 0], dtype=np.float64) * float(h0_R_scale)  # Morse R0
        elif h0_mode != 'atom_z':
            raise ValueError(f"unknown h0_mode={h0_mode!r}; use 'spheres' or 'atom_z'")
        h0_dict = build_contact_height_map(apos, x0f, y0f, bspl_dx, bspl_dx, bspl_nx, bspl_ny, r_xy=h0_r_xy, Rs=Rs)
        h0_map = h0_dict['h0_coeffs']       # B-spline control coefficients (for kernel upload / interp)
        h0_samples = h0_dict['h0_samples']  # raw nodal heights (physical contact values)
        # h0_min/h0_max from SAMPLES (physical extent), not from prefiltered coefficients
        # (coefficients can overshoot/undershoot nodal range due to B-spline control-point nature).
        h0_max = float(np.max(h0_samples))
        h0_min = float(np.min(h0_samples))
        # Fit offsets are above CONTACT (h0_max), not bare atom zmax — otherwise samples sit inside the spheres
        z_ref = h0_max if h0_mode == 'spheres' else zmax
        if s_min is not None and s_max is not None:
            # Surface-following: z = h0(x,y) + s_k; poly_z0/poly_R from s-domain
            poly_z0 = float(s_min)
            poly_R = float(s_max) - float(s_min)
            s_offsets = make_fit_z_planes_adaptive(float(s_min), float(s_max), dz_lo=fit_dz, dz_hi=max(fit_dz, 0.5))
            fit_pts = make_fit_grid_surface_following(x0f, x1f, y0f, y1f, s_offsets, fit_dx, fit_dy, h0_map, bspl_dx, x0f, y0f, bspl_nx, bspl_ny)
            z_fit_lo = float(np.min(fit_pts[:, 2]))
            z_fit_hi = float(np.max(fit_pts[:, 2]))
            z_planes = z_ref + s_offsets  # for metadata
            if bPrint:
                print(f"AFMulator.fit_contact_surface: surface-following s=[{s_min:.2f},{s_max:.2f}] ns={len(s_offsets)} poly_z0={poly_z0:.3f} poly_R={poly_R:.3f}")
        elif fit_z_adaptive is not None:
            z_lo, z_hi, dz_lo, dz_hi = fit_z_adaptive
            z_planes = z_ref + make_fit_z_planes_adaptive(z_lo, z_hi, dz_lo, dz_hi)
            fit_pts = make_fit_grid_zstack(x0f, x1f, y0f, y1f, z_planes, fit_dx, fit_dy)
            z_fit_lo, z_fit_hi = float(z_planes.min()), float(z_planes.max())
        elif fit_z_stack is not None:
            z_planes = z_ref + np.asarray(fit_z_stack, dtype=np.float64)
            fit_pts = make_fit_grid_zstack(x0f, x1f, y0f, y1f, z_planes, fit_dx, fit_dy)
            z_fit_lo, z_fit_hi = float(z_planes.min()), float(z_planes.max())
        else:
            z_scan = z_ref + float(z_offset)
            z0_fit, z1_fit = z_scan - fit_z_half, z_scan + fit_z_half
            fit_pts = make_fit_grid(x0f, x1f, y0f, y1f, z0_fit, z1_fit, fit_dx, fit_dy, fit_dz)
            z_fit_lo, z_fit_hi = z0_fit, z1_fit
            z_planes = None
        coeff_n = bspl_nx * bspl_ny * nz
        R0_mean = float(np.mean(self.cLJs_arr[:, 0])) if self.cLJs_arr is not None else float('nan')
        print(f"AFMulator.fit_contact_surface: fit_pts={len(fit_pts)} z=[{z_fit_lo:.2f},{z_fit_hi:.2f}] bspl={bspl_nx}x{bspl_ny} nz={nz} coeffs={coeff_n}")
        print(f"AFMulator.fit_contact_surface: h0_mode={h0_mode} h0=[{h0_min:.3f},{h0_max:.3f}] zmax={zmax:.3f} z_ref={z_ref:.3f} R0_mean={R0_mean:.3f} scale={h0_R_scale}")
        if brute_ref == 'afm':
            E_ref, F_ref = self._brute_afm_morse_c_queries(fit_pts)
        elif brute_ref == 'plqh':
            E_ref, F_ref = self._brute_plqh_queries(fit_pts, plqh=plqh)
        else:
            raise ValueError(f"unknown contact-surface brute_ref={brute_ref!r}")
        sample_weights = None
        T = None
        if fit_boltzmann:
            sample_weights, T, E_shift = boltzmann_fit_weights(E_ref, T=fit_boltzmann_T)
            if bPrint:
                print(f"AFMulator.fit_contact_surface: Boltzmann weights T={T:.4f} eV  E_shift={E_shift:.4f} eV  w∈[{float(sample_weights.min()):.3e},{float(sample_weights.max()):.3e}]")
        sep = SeparableParams(x0f, y0f, bspl_dx, bspl_dx, bspl_nx, bspl_ny, poly_R=poly_R, poly_z0=poly_z0, m_start=m_start, nz=nz, apos=apos, h0_map=h0_dict, h0_r_xy=h0_r_xy, Rs=Rs)
        F_ref_pass = F_ref if fit_force_weight > 0.0 else None
        rmse = self._cs_fit_helper().fit_separable_cg(sep, fit_pts, E_ref, F_ref=F_ref_pass, apos=apos, n_iter=n_iter, sample_weights=sample_weights, force_weight=fit_force_weight, bPrint=bPrint, allow_slow_cg=allow_slow_cg)
        if fit_z_adaptive is not None or fit_z_stack is not None:
            sep.fit_z_offsets = np.asarray(z_planes - z_ref, dtype=np.float64)
        else:
            sep.fit_z_offsets = None
        sep.fit_E_ref = np.asarray(E_ref, dtype=np.float64)
        sep.fit_sample_weights = sample_weights
        sep.fit_boltzmann_T = T
        sep.fit_force_weight = float(fit_force_weight)
        sep.fit_pts_z = fit_pts[:, 2].astype(np.float64)
        sep.h0_mode = h0_mode
        sep.z_ref = z_ref
        sep.h0_R_scale = float(h0_R_scale)
        self.sep = sep
        self.setup_contact_surface(sep)
        print(f"AFMulator.fit_contact_surface: done RMSE={rmse:.4e}")
        return sep

    def fit_contact_field(self, sep, xyz, E_ref, F_ref=None, *, n_iter=200, tol=1e-5, force_weight=1.0, force_equalize=True, sample_weights=None, bPrint=True, allow_slow_cg=False):
        """Fit separable contact field from explicit (E,F) samples (no atom arrays, no use_morse).

        Caller supplies sep (explicit h0_map) and sampled reference field; delegates to
        ContactSurfaceCL.fit_separable_cg. Stores sep.fit_rmse / sep.fit_bounds only.

        DEPRECATED for batch compression (~1200 CG iters ≈ 2 min/mol): prefer the
        ContactPME dense-mesh path — sample_fdbm at h_mesh nodes →
        cpm_params_from_samples (direct _prefilter_3d, ~0.05 s/mol, ~2–3 MB/mol).
        NOTE: dense zero-core is interim — the intended PME split (PAW cores +
        coarse mesh, fit_cores_paw_field) exists but fails df parity as of
        2026-10-08; dense mesh wins on measured accuracy-per-byte today.
        Kept for back-compat and the minimum-bytes (~23 KB) option; see
        doc/export_invAFM/fdbm_compression.md.
        """
        xyz = np.asarray(xyz, dtype=np.float32)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.shape[0] == 0 or not np.isfinite(xyz).all():
            raise ValueError(f'xyz must be non-empty finite (N,3), got {xyz.shape}')
        ns = xyz.shape[0]
        E_ref = np.asarray(E_ref, dtype=np.float32)
        if E_ref.shape != (ns,) or not np.isfinite(E_ref).all():
            raise ValueError(f'E_ref must be finite (N,) matching xyz ({ns},), got {E_ref.shape}')
        if F_ref is not None:
            F_ref = np.asarray(F_ref, dtype=np.float32)
            if F_ref.shape != xyz.shape or not np.isfinite(F_ref).all():
                raise ValueError(f'F_ref must be finite (N,3) matching xyz, got {F_ref.shape}')
        force_weight = float(force_weight)
        tol = float(tol)
        if not np.isfinite(force_weight) or force_weight < 0.0:
            raise ValueError(f'force_weight must be finite >= 0, got {force_weight}')
        if not np.isfinite(tol) or tol <= 0.0:
            raise ValueError(f'tol must be finite > 0, got {tol}')
        if not isinstance(n_iter, (int, np.integer)) or n_iter <= 0:
            raise ValueError(f'n_iter must be a positive integer, got {n_iter!r}')
        if force_weight > 0.0 and F_ref is None:
            raise ValueError('F_ref required when force_weight > 0')
        if sample_weights is not None:
            sample_weights = np.asarray(sample_weights, dtype=np.float32)
            if sample_weights.shape != (ns,) or not np.isfinite(sample_weights).all() or np.any(sample_weights < 0.0) or float(sample_weights.sum()) <= 0.0:
                raise ValueError('sample_weights must be finite non-negative (N,) with positive sum')
        for name in ('x0', 'y0', 'dx', 'dy', 'poly_R', 'poly_z0'):
            if not np.isfinite(getattr(sep, name)):
                raise ValueError(f'sep.{name}={getattr(sep, name)} not finite')
        if not (sep.dx > 0.0 and sep.dy > 0.0 and sep.poly_R > 0.0):
            raise ValueError(f'sep requires positive dx/dy/poly_R, got {sep.dx}/{sep.dy}/{sep.poly_R}')
        if sep.ncx <= 0 or sep.ncy <= 0 or not 1 <= sep.nz <= 8 or sep.m_start <= 0:
            raise ValueError(f'sep requires ncx/ncy>0, 1<=nz<=8 (kernel phi[8]), m_start>0, got {sep.ncx}/{sep.ncy}/{sep.nz}/{sep.m_start}')
        if sep.h0_map is None or len(sep.h0_map) != sep.ncx * sep.ncy or not np.isfinite(sep.h0_map).all():
            raise ValueError('sep.h0_map must be finite with ncx*ncy entries')
        fit_bounds = np.array([xyz.min(axis=0), xyz.max(axis=0)], dtype=np.float64)
        if force_weight > 0.0:
            align_f = max(1, self._cs_fit_helper().ctx.devices[0].get_info(cl.device_info.MEM_BASE_ADDR_ALIGN) // 8 // 4)
            npad = (-ns) % align_f
            if npad:
                xyz = np.vstack([xyz, np.repeat(xyz[:1], npad, axis=0)])
                E_ref = np.concatenate([E_ref, np.zeros(npad, dtype=np.float32)])
                F_ref = np.vstack([F_ref, np.zeros((npad, 3), dtype=np.float32)])
                w = np.ones(ns, dtype=np.float32) if sample_weights is None else sample_weights
                sample_weights = np.concatenate([w, np.zeros(npad, dtype=np.float32)])
        rmse = self._cs_fit_helper().fit_separable_cg(sep, xyz, E_ref, F_ref=F_ref if force_weight > 0.0 else None, apos=None, n_iter=n_iter, tol=tol, sample_weights=sample_weights, force_weight=force_weight, force_equalize=force_equalize, bPrint=bPrint, allow_slow_cg=allow_slow_cg)
        if not np.isfinite(rmse) or not np.isfinite(sep.coeffs).all():
            raise RuntimeError(f'fit_separable_cg returned non-finite result (rmse={rmse})')
        sep.fit_rmse = float(rmse)
        sep.fit_bounds = fit_bounds
        self.sep = sep
        self.setup_contact_surface(sep)
        if bPrint:
            print(f"AFMulator.fit_contact_field: done RMSE={rmse:.4e} bounds={sep.fit_bounds.tolist()}")
        return sep

    def fit_pic_contact_surface(self, margin=2.0, poly_R=10.0, m_start=4, nz=4, cell_size=10.0, z_local=1.2, xy_radius=14.0, fit_z_stack=None, fit_z_adaptive=None, fit_dx=None, fit_dy=None, fit_dz=0.15, fit_boltzmann=True, fit_boltzmann_T=None, n_iter=80, reg=1e-2, brute_ref='afm', pic=None, bPrint=True):
        """Fit radial PIC field on selected contact atoms; replaces img_FF via run_scan_pic."""
        assert self.use_morse, "fit_pic_contact_surface requires use_morse=True"
        assert self.atoms_arr is not None, "call assign_params() first"
        from spammm.surfaces.ContactSurface import PICParams, select_contact_atoms, make_fit_grid, make_fit_grid_zstack, make_fit_z_planes_adaptive, boltzmann_fit_weights
        apos = self.atoms_arr[:, :3]
        if pic is not None and pic.coeffs is not None:
            self.pic = pic
            self.setup_pic_contact(pic)
            print(f"AFMulator.fit_pic_contact_surface: reused pic nat={pic.nat}")
            return pic
        x0f = float(apos[:, 0].min()) - margin
        x1f = float(apos[:, 0].max()) + margin
        y0f = float(apos[:, 1].min()) - margin
        y1f = float(apos[:, 1].max()) + margin
        zmax = float(apos[:, 2].max())
        fit_dx = 0.4 if fit_dx is None else fit_dx
        fit_dy = fit_dx if fit_dy is None else fit_dy
        if fit_z_adaptive is not None:
            z_lo, z_hi, dz_lo, dz_hi = fit_z_adaptive
            z_planes = zmax + make_fit_z_planes_adaptive(z_lo, z_hi, dz_lo, dz_hi)
            fit_pts = make_fit_grid_zstack(x0f, x1f, y0f, y1f, z_planes, fit_dx, fit_dy)
            z_fit_lo, z_fit_hi = float(z_planes.min()), float(z_planes.max())
        elif fit_z_stack is not None:
            z_planes = zmax + np.asarray(fit_z_stack, dtype=np.float64)
            fit_pts = make_fit_grid_zstack(x0f, x1f, y0f, y1f, z_planes, fit_dx, fit_dy)
            z_fit_lo, z_fit_hi = float(z_planes.min()), float(z_planes.max())
        else:
            raise ValueError("fit_pic_contact_surface needs fit_z_adaptive or fit_z_stack")
        contact_idx = select_contact_atoms(apos, z_local=z_local, xy_radius=xy_radius)
        pic = PICParams(apos, contact_idx, poly_R=poly_R, m_start=m_start, nz=nz, cell_size=cell_size, bounds=(x0f, y0f, x1f, y1f))
        pic.contact_indices_full = contact_idx
        print(f"AFMulator.fit_pic_contact_surface: fit_pts={len(fit_pts)} z=[{z_fit_lo:.2f},{z_fit_hi:.2f}] PIC atoms={pic.nat}/{len(apos)} nmodes={nz} coeffs={pic.nat * nz}")
        if brute_ref == 'afm':
            E_ref, _ = self._brute_afm_morse_c_queries(fit_pts)
        elif brute_ref == 'plqh':
            E_ref, _ = self._brute_plqh_queries(fit_pts)
        else:
            raise ValueError(f"unknown brute_ref={brute_ref!r}")
        sample_weights = None
        if fit_boltzmann:
            sample_weights, T, E_shift = boltzmann_fit_weights(E_ref, T=fit_boltzmann_T)
            if bPrint:
                print(f"AFMulator.fit_pic_contact_surface: Boltzmann T={T:.4f} eV  w∈[{float(sample_weights.min()):.3e},{float(sample_weights.max()):.3e}]  (PIC fit: unweighted CG; weights logged only)")
        rmse = self._cs_fit_helper().fit_pic_cg(pic, fit_pts, E_ref, n_iter=n_iter, reg=reg, bPrint=bPrint)
        if fit_z_adaptive is not None:
            pic.fit_z_offsets = np.asarray(z_planes - zmax, dtype=np.float64)
        pic.fit_E_ref = np.asarray(E_ref, dtype=np.float64)
        self.pic = pic
        self.setup_pic_contact(pic)
        print(f"AFMulator.fit_pic_contact_surface: done RMSE={rmse:.4e}")
        return pic

    def scan_bbox(self, margin=4.0, dx=0.2, z_clearance=5.0):
        """Scan grid covering molecule bbox + margin [Å], same frame as atoms_arr."""
        apos = self.atoms_arr[:, :3]
        mn, mx = apos.min(axis=0), apos.max(axis=0)
        x0 = float(mn[0] - margin)
        y0 = float(mn[1] - margin)
        Lx = float((mx[0] - mn[0]) + 2 * margin)
        Ly = float((mx[1] - mn[1]) + 2 * margin)
        nx_s = max(2, int(np.ceil(Lx / dx)))
        ny_s = max(2, int(np.ceil(Ly / dx)))
        z0_tip = float(mx[2]) + z_clearance + abs(float(self.dpos0[2]))
        scan_p0 = np.array([x0, y0, z0_tip], dtype=np.float32)
        scan_da = np.array([dx, 0., 0.], dtype=np.float32)
        scan_db = np.array([0., dx, 0.], dtype=np.float32)
        extent = [x0, x0 + (nx_s - 1) * dx, y0, y0 + (ny_s - 1) * dx]
        return (nx_s, ny_s), scan_p0, scan_da, scan_db, extent, float(mx[2])

    def setup_contact_surface(self, sep=None):
        """Upload fitted SeparableParams (coeffs + h0) for run_scan_contact."""
        from spammm.surfaces.ContactSurface import separable_cl_args
        sep = sep or self.sep
        assert sep is not None and sep.coeffs is not None, "call fit_contact_surface() first"
        self.sep = sep
        n_h0, nc = sep.ncx * sep.ncy, sep.n_coeff
        self.try_make_buffers({'cs_h0': n_h0 * 4, 'cs_coeffs': nc * 4}, suffix='_cl')
        self.toGPU_(self.cs_h0_cl, np.ascontiguousarray(sep.h0_map, dtype=np.float32))
        self.toGPU_(self.cs_coeffs_cl, np.ascontiguousarray(sep.coeffs, dtype=np.float32))
        self.cs_meta, self.cs_origin_step, self.cs_dy_rc, self.cs_invRc_mstart = separable_cl_args(sep)
        print(f"AFMulator.setup_contact_surface: coeffs={nc} h0={n_h0} bbox=({sep.x0:.1f},{sep.y0:.1f}) step={sep.dx:.2f}Å")

    def setup_pic_contact(self, pic=None):
        """Upload fitted PICParams for run_scan_pic."""
        pic = pic or self.pic
        assert pic is not None and pic.coeffs is not None, "call fit_pic_contact_surface() first"
        self.pic = pic
        nat, nm = pic.nat, pic.nmodes
        nc = nat * nm
        self.try_make_buffers({'cs_pic_atoms': nat * 16, 'cs_pic_coeffs': nc * 4, 'cs_pic_buckets': max(len(pic.bucket_atoms), 1) * 4, 'cs_pic_offsets': max(len(pic.bucket_offsets), 1) * 4}, suffix='_cl')
        atoms4 = np.zeros((nat, 4), dtype=np.float32)
        atoms4[:, :3] = pic.atom_pos.astype(np.float32)
        self.toGPU_(self.cs_pic_atoms_cl, atoms4)
        self.toGPU_(self.cs_pic_coeffs_cl, np.ascontiguousarray(pic.coeffs, dtype=np.float32))
        self.toGPU_(self.cs_pic_buckets_cl, np.ascontiguousarray(pic.bucket_atoms, dtype=np.int32))
        self.toGPU_(self.cs_pic_offsets_cl, np.ascontiguousarray(pic.bucket_offsets, dtype=np.int32))
        self.cs_pic_meta, self.cs_pic_bmeta = self._cs_fit_helper()._pic_cl_meta(pic)
        print(f"AFMulator.setup_pic_contact: nat={nat} nmodes={nm} buckets={pic.nbx}x{pic.nby} cell={pic.cell_size:.1f}Å Rc={pic.poly_R:.1f}Å")

    def _scan_grid_auto(self, nxy, clearance=5.0):
        """Default tilted scan grid from atom bbox (kernel-space coords)."""
        apos = self.atoms_arr[:, :3]
        mn, mx = apos.min(axis=0), apos.max(axis=0)
        nx_s, ny_s = nxy
        x0 = mn[0] + (mx[0] - mn[0]) * 0.05
        y0 = mn[1] + (mx[1] - mn[1]) * 0.05
        z0 = float(mx[2]) + clearance + abs(float(self.dpos0[2]))
        scan_p0 = np.array([x0, y0, z0], dtype=np.float32)
        scan_da = np.array([(mx[0] - mn[0]) * 0.9 / max(nx_s - 1, 1), 0., 0.], dtype=np.float32)
        scan_db = np.array([0., (mx[1] - mn[1]) * 0.9 / max(ny_s - 1, 1), 0.], dtype=np.float32)
        return scan_p0, scan_da, scan_db

    def run_scan_contact(self, nxy=(50, 50), nz=60, dtip=-0.1, scan_p0=None, scan_da=None, scan_db=None, bAlloc=True):
        """
        PP-AFM scan using quasi-2D field (relaxStrokesTiltedContact) instead of img_FF.
        Same scan geometry and outputs as run_scan(); field evaluator is cs_eval_separable_fe_at.
        Requires fit_contact_surface() first.
        """
        assert self.sep is not None and self.cs_coeffs_cl is not None, "call fit_contact_surface() first"
        nx_s, ny_s = nxy
        n_scan = nx_s * ny_s
        if scan_p0 is None:
            scan_p0, scan_da, scan_db = self._scan_grid_auto(nxy)
        print(f"AFMulator.run_scan_contact: nxy={nxy} nz={nz} dtip={dtip}")
        print(f"  scan_p0={scan_p0}  da={scan_da}  db={scan_db}")
        IX, IY = np.meshgrid(np.arange(nx_s), np.arange(ny_s), indexing='ij')
        LS = 128                                                     # ls=1 serializes into 1-thread workgroups (~34x slower)
        n_pad = self._roundup(n_scan, LS)                            # kernel has no bounds guard: pad to LS multiple, tail items redo point 0
        pts = np.zeros((n_pad, 4), dtype=np.float32)
        pts[:n_scan, :3] = scan_p0[:3] + IX.reshape(-1, 1) * np.float32(scan_da[:3]) + IY.reshape(-1, 1) * np.float32(scan_db[:3])
        pts[n_scan:, :3] = pts[0, :3]
        FEs_bytes = n_pad * nz * 4 * 4
        if FEs_bytes > self._max_alloc:
            raise MemoryError(f"run_scan_contact: FEs buffer needs {FEs_bytes} bytes ({_bytes_to_gb(FEs_bytes):.3f} GB) > device max_alloc {_bytes_to_gb(self._max_alloc):.3f} GB")
        if bAlloc:
            self.realloc_scan_buffers(n_pad, nz)
        self.toGPU_(self.scan_pts_cl, pts)
        FEs_h = np.zeros((n_pad * nz, 4), dtype=np.float32)
        tipC = self.tipC.copy(); tipC[3] = np.float32(dtip)
        gs = (n_pad,)
        ls = (LS,)
        self.prg.relaxStrokesTiltedContact(self.queue, gs, ls, self.cs_coeffs_cl, self.cs_h0_cl, self.cs_meta, self.cs_origin_step, self.cs_dy_rc, self.cs_invRc_mstart, self.scan_pts_cl, self.scan_FEs_cl, self.tipA, self.tipB, tipC, self.stiffness, self.dpos0, self.relax_pars, self.surfFF, np.int32(nz))
        self.queue.finish()
        self.fromGPU_(self.scan_FEs_cl, FEs_h)
        FEs_h = FEs_h[: n_scan * nz]                                  # drop padding results
        self.queue.finish()
        FEs = FEs_h.reshape(nx_s, ny_s, nz, 4)
        print(f"AFMulator.run_scan_contact: done FEs.shape={FEs.shape}")
        return FEs, pts[:n_scan, :3].reshape(nx_s, ny_s, 3)

    def get_raw_FE_contact(self, nxy=(60, 60), nz=21, dtip=-0.2, scan_p0=None, scan_da=None, scan_db=None, bAlloc=True):
        """Sample contact surface WITHOUT PP relaxation (getFEinStrokesTiltedContact)."""
        assert self.sep is not None, "call fit_contact_surface() first"
        nx_s, ny_s = nxy
        n_scan = nx_s * ny_s
        if scan_p0 is None:
            scan_p0, scan_da, scan_db = self._scan_grid_auto(nxy)
        print(f"AFMulator.get_raw_FE_contact: nxy={nxy} nz={nz} dtip={dtip}")
        IX, IY = np.meshgrid(np.arange(nx_s), np.arange(ny_s), indexing='ij')
        LS = 128                                                     # ls=1 serializes into 1-thread workgroups; kernel has no bounds guard -> pad
        n_pad = self._roundup(n_scan, LS)
        pts = np.zeros((n_pad, 4), dtype=np.float32)
        pts[:n_scan, :3] = scan_p0[:3] + IX.reshape(-1, 1) * np.float32(scan_da[:3]) + IY.reshape(-1, 1) * np.float32(scan_db[:3])
        pts[n_scan:, :3] = pts[0, :3]
        if bAlloc:
            self.realloc_scan_buffers(n_pad, nz)
        self.toGPU_(self.scan_pts_cl, pts)
        FEs_h = np.zeros((n_pad * nz, 4), dtype=np.float32)
        dTip = np.array([0., 0., dtip, 0.], dtype=np.float32)
        gs = (n_pad,)
        ls = (LS,)
        self.prg.getFEinStrokesTiltedContact(self.queue, gs, ls, self.cs_coeffs_cl, self.cs_h0_cl, self.cs_meta, self.cs_origin_step, self.cs_dy_rc, self.cs_invRc_mstart, self.scan_pts_cl, self.scan_FEs_cl, self.tipA, self.tipB, self.tipC, dTip, self.dpos0, np.int32(nz))
        self.queue.finish()
        self.fromGPU_(self.scan_FEs_cl, FEs_h)
        FEs_h = FEs_h[: n_scan * nz]
        FEs = FEs_h.reshape(nx_s, ny_s, nz, 4)
        pts = pts[:n_scan]
        print(f"AFMulator.get_raw_FE_contact: done FEs.shape={FEs.shape}")
        return FEs, pts[:, :3].reshape(nx_s, ny_s, 3)

    def run_scan_pic(self, nxy=(50, 50), nz=60, dtip=-0.1, scan_p0=None, scan_da=None, scan_db=None, bAlloc=True):
        """PP-AFM scan using radial PIC field (relaxStrokesTiltedPIC) instead of img_FF."""
        assert self.pic is not None and self.cs_pic_coeffs_cl is not None, "call fit_pic_contact_surface() first"
        nx_s, ny_s = nxy
        n_scan = nx_s * ny_s
        if scan_p0 is None:
            scan_p0, scan_da, scan_db = self._scan_grid_auto(nxy)
        print(f"AFMulator.run_scan_pic: nxy={nxy} nz={nz} dtip={dtip} PIC nat={self.pic.nat}")
        print(f"  scan_p0={scan_p0}  da={scan_da}  db={scan_db}")
        IX, IY = np.meshgrid(np.arange(nx_s), np.arange(ny_s), indexing='ij')
        LS = 128                                                     # ls=1 serializes into 1-thread workgroups; kernel has no bounds guard -> pad
        n_pad = self._roundup(n_scan, LS)
        pts = np.zeros((n_pad, 4), dtype=np.float32)
        pts[:n_scan, :3] = scan_p0[:3] + IX.reshape(-1, 1) * np.float32(scan_da[:3]) + IY.reshape(-1, 1) * np.float32(scan_db[:3])
        pts[n_scan:, :3] = pts[0, :3]
        FEs_bytes = n_pad * nz * 4 * 4
        if FEs_bytes > self._max_alloc:
            raise MemoryError(f"run_scan_pic: FEs buffer needs {FEs_bytes} bytes")
        if bAlloc:
            self.realloc_scan_buffers(n_pad, nz)
        self.toGPU_(self.scan_pts_cl, pts)
        FEs_h = np.zeros((n_pad * nz, 4), dtype=np.float32)
        tipC = self.tipC.copy(); tipC[3] = np.float32(dtip)
        gs = (n_pad,)
        self.prg.relaxStrokesTiltedPIC(self.queue, gs, (LS,), self.cs_pic_atoms_cl, self.cs_pic_coeffs_cl, self.cs_pic_buckets_cl, self.cs_pic_offsets_cl, self.cs_pic_meta, self.cs_pic_bmeta, np.float32(self.pic.m_start), self.scan_pts_cl, self.scan_FEs_cl, self.tipA, self.tipB, tipC, self.stiffness, self.dpos0, self.relax_pars, self.surfFF, np.int32(nz))
        self.queue.finish()
        self.fromGPU_(self.scan_FEs_cl, FEs_h)
        FEs_h = FEs_h[: n_scan * nz]
        FEs = FEs_h.reshape(nx_s, ny_s, nz, 4)
        pts = pts[:n_scan]
        print(f"AFMulator.run_scan_pic: done FEs.shape={FEs.shape}")
        return FEs, pts[:, :3].reshape(nx_s, ny_s, 3)

    def set_tip_asymmetry(self, dx=0.0, dy=0.0):
        """Asymmetric tip apex (bent CO): shift the lateral-spring rest point
        dpos0.xy by (dx,dy) [Å]. The radial spring still confines the PP to the
        sphere |dpos|≈dpos0.w, but the harmonic minimum is displaced — the PP
        bends preferentially toward (+dx,+dy), producing the one-sided
        bright/dark df contrast seen with real asymmetric tips. Cantilever axis
        and stroke stay vertical (unlike set_tip_tilt). 0,0 restores symmetry."""
        d = self.dpos0.copy(); d[0], d[1] = np.float32(dx), np.float32(dy)
        self.dpos0 = d

    def set_tip_tilt(self, theta_deg=0.0, phi_deg=0.0):
        """Tilt the cantilever/probe axis by theta from +z toward azimuth phi [deg].
        tipA/B/C are the tip-frame rotation rows used by all relaxStrokesTilted*
        kernels; tipC.xyz is also the stroke direction, so the approach axis and
        the PP equilibrium offset tilt together — the physical tilted-cantilever
        scan (asymmetric / 'embossed' df contrast). theta=0 restores default."""
        th, ph = np.deg2rad(theta_deg), np.deg2rad(phi_deg)
        tz = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
        tx = np.array([-np.sin(ph), np.cos(ph), 0.0])
        ty = np.cross(tz, tx)          # orthonormal right-handed frame (tx×ty=tz)
        self.tipA = np.append(tx, 0.0).astype(np.float32)
        self.tipB = np.append(ty, 0.0).astype(np.float32)
        self.tipC = np.append(tz, self.tipC[3]).astype(np.float32)
        return tz

    def compute_df_amp_z_gpu(self, n_scan, nz, dz, amp=1.0):
        """z-oscillation finite-amplitude df on GPU from the LAST scan's FEs buffer
        (scan_FEs_cl must still hold (n_scan*nz) float4). Runs dfAmpZ kernel —
        same math as compute_df_amp_z (Gauss-Chebyshev lerp + central diff).

        Scan buffers are in kernel order (iz=0 = highest tip z, descending), so the
        raw kernel output is +dFz/dz_phys = -df. We negate AND flip the z axis so the
        return is physical df = -dFz/dz in ascending-z order (iz=0 = lowest h_scan),
        matching shared_postprocess/compute_df_amp_z on ascending-z FEs."""
        assert self.scan_FEs_cl is not None, "run a scan first (scan_FEs_cl is empty)"
        n_out = int(n_scan) * int(nz)
        if getattr(self, 'scan_df_cl', None) is None or getattr(self, '_scan_df_n', 0) != n_out:
            self.scan_df_cl = cl.Buffer(self.ctx, cl.mem_flags.WRITE_ONLY, n_out * 4)
            self._scan_df_n = n_out
        self.prg.dfAmpZ(self.queue, (n_out,), None, self.scan_FEs_cl, self.scan_df_cl,
                        np.int32(nz), np.float32(abs(dz)), np.float32(amp))
        df = np.empty(n_out, dtype=np.float32)
        self.fromGPU_(self.scan_df_cl, df)
        self.queue.finish()
        return (-df.reshape(int(n_scan), int(nz))[:, ::-1]).ravel()

    # ═══════════════════════════════════════════════════════════════════════════
    # contact_pme backend — Wave 2 host/API (doc/Tasks/ContactSurface_PME_ParallelPlan.md)
    # Orchestrates PMESplit → CoarseMesh → PICCore; GPU eval falls back to Python.
    # ═══════════════════════════════════════════════════════════════════════════

    def _pme_preflight(self, p, query_bounds, *, max_resident_bytes=None):
        """Host preflight checks (fail-loud). Rejects unsupported/bad configurations.

        - Rejects multi-site tipQs together with a nonzero radial q_tip (both would enter the image).
        - Rejects bad mesh bounds (NaN, inverted, or zero-extent query envelope).
        - Rejects cell_size < r_cut (bucket completeness requires >= r_cut).
        - Rejects metadata/layout mismatch (na mismatch, non-finite atoms).
        - Rejects estimated device allocation overflow (resident > device global).
        """
        # Radial q_tip is the monopole baked into the PME fit. Multi-site tipQs is the
        # GridFF sum (getCoulombAFM at QZs), added at scan time, and is not radial.
        # The two together would put electrostatics in the image twice.
        if np.any(np.abs(self.tipQs) > 1e-12) and abs(float(p.q_tip)) > 1e-12:
            raise ValueError(f"tipQs={self.tipQs} and q_tip={p.q_tip} are both nonzero")
        # Mesh bounds
        qb = np.asarray(query_bounds, dtype=np.float64)
        if qb.shape != (3, 2):
            raise ValueError(f"query_bounds must be (3,2), got {qb.shape}")
        if not np.all(np.isfinite(qb)):
            raise ValueError(f"query_bounds contains non-finite values: {qb}")
        if np.any(qb[:, 1] <= qb[:, 0]):
            raise ValueError(f"query_bounds has zero or inverted extent: {qb}")
        # cell_size >= r_core_max (bucket completeness)
        r_core = float(getattr(p, 'r_core_max', p.r_cut))
        r_lo_max = float(np.max(p.r_lo))
        if r_core <= r_lo_max:
            raise ValueError(f"r_core_max={r_core} <= max(r_lo)={r_lo_max:.4f}; split domain invalid")
        mode = getattr(p, 'split_mode', 'paw')
        if mode == 'plateau' and float(p.delta_b) <= float(p.delta_a):
            raise ValueError(f"delta_b={p.delta_b} must be > delta_a={p.delta_a}")
        if mode in ('paw', 'hermite', 'softcore') and float(p.delta_b) <= 0.0:
            raise ValueError(f"delta_b={p.delta_b} must be > 0 for split_mode={mode!r}")
        # Atom count + finiteness
        na = p.na
        if na < 1:
            raise ValueError(f"SplitParams has na={na} < 1")
        if not np.all(np.isfinite(p.R0)) or not np.all(np.isfinite(p.E0)):
            raise ValueError("SplitParams R0/E0 contains non-finite values")
        # Resident-byte overflow estimate (uses ContactPMEParams accounting if available)
        if max_resident_bytes is not None:
            est = self._pme_estimate_resident_bytes(p, qb)
            if est > max_resident_bytes:
                raise MemoryError(f"contact_pme estimated resident {est} bytes "
                                  f"({_bytes_to_gb(est):.3f} GB) > device limit "
                                  f"{max_resident_bytes} ({_bytes_to_gb(max_resident_bytes):.3f} GB)")

    def _pme_estimate_resident_bytes(self, p, query_bounds, h_mesh=1.0, halo_nodes=6):
        """Estimate device-resident bytes for a contact_pme fit without building it."""
        qb = np.asarray(query_bounds, dtype=np.float64)
        lo = qb[:, 0] - halo_nodes * h_mesh
        hi = qb[:, 1] + halo_nodes * h_mesh
        nx = int(np.round((hi[0] - lo[0]) / h_mesh)) + 1
        ny = int(np.round((hi[1] - lo[1]) / h_mesh)) + 1
        nz = int(np.round((hi[2] - lo[2]) / h_mesh)) + 1
        na = p.na
        n_modes = 5  # CORE_POWERS = [2,4,8,16,32]
        b = 0
        b += nx * ny * nz * 4           # mesh coeffs float32
        b += na * 4 * 4                  # atoms float4
        b += na * n_modes * 4            # core coeffs float32
        b += na * 4                      # r_lo float32
        # Buckets: rough estimate — na atom indices + (nbx*nby+1) offsets
        cell_size = float(getattr(p, 'r_core_max', p.r_cut))
        x0 = float(np.atleast_1d(p.R0).min()) - cell_size  # conservative; real uses atom_pos
        nbx = max(1, int(np.ceil((qb[0, 1] - qb[0, 0] + 2 * cell_size) / cell_size)))
        nby = max(1, int(np.ceil((qb[1, 1] - qb[1, 0] + 2 * cell_size) / cell_size)))
        b += na * 4                      # bucket_atoms (<= na entries, conservative)
        b += (nbx * nby + 1) * 4         # offsets
        return b

    def fit_contact_pme(self, *, r_cut=6.0, h_mesh=1.0, halo_nodes=6, query_bounds=None,
                        margin=2.0, z_above_lo=3.0, z_above_hi=8.0,
                        n_shells=300, n_endpoint=30, n_holdout=80, seed=42, bPrint=True,
                        split_mode='paw', q_tip=0.0, delta_b=None):
        """Orchestrate contact_pme fit: split → coarse mesh → compact core.

        Builds SplitParams from assigned Morse params (R0/E0 from cLJs_arr, q from
        atoms_arr, alpha/r_damp from tip), calls build_coarse_mesh() (CoarseMesh.py)
        and fit_core_1d() (PICCore.py), and stores results in ContactPMEParams.
        Does NOT duplicate the mathematics — just orchestrates.

        Args:
            r_cut: outer split/core cutoff [Å] (legacy rho; compact modes use r_b=R0+Δ_b)
            h_mesh: mesh spacing [Å] (MVP default 1.0)
            halo_nodes: halo padding per side (contract: >= 6)
            query_bounds: (3,2) [[xmin,xmax],[ymin,ymax],[zmin,zmax]] query envelope.
                          If None, derived from atom bbox + margin + z_above range.
            margin: xy margin [Å] when query_bounds is None
            z_above_lo, z_above_hi: z range above zmax when query_bounds is None [Å]
            n_shells, n_endpoint, n_holdout, seed: core fit sampling params
            split_mode: 'paw' (default even-poly), 'hermite', 'plateau', 'rho', 'softcore'
            q_tip: radial monopole baked into the fit (PLQH H). A quadrupole is not
                radial: leave q_tip at 0 and set tipQs/tipQZs, which the local FIRE
                scan sums with getCoulombAFM. Both nonzero is rejected.
        Returns:
            ContactPMEParams
        """
        from spammm.surfaces.PMESplit import SplitParams
        from spammm.surfaces.CoarseMesh import build_coarse_mesh
        from spammm.surfaces.PICCore import fit_core_1d
        from spammm.surfaces.ContactSurface import ContactPMEParams, build_pic_buckets
        if self.pme_core_basis != 'raw':
            raise ValueError('pairwise PAW fitting requires pme_core_basis=raw; smooth kernels evaluate sampled-field fits')
        assert self.use_morse, "fit_contact_pme requires use_morse=True"
        assert self.atoms_arr is not None and self.cLJs_arr is not None, "call assign_params() first"
        apos = self.atoms_arr[:, :3].astype(np.float64)
        cMs = self.cLJs_arr
        qs = self.atoms_arr[:, 3].astype(np.float64) if self.atoms_arr.shape[1] > 3 else np.zeros(len(apos))
        na = len(apos)
        # alpha: tip Morse stiffness (positive scalar; K=-alpha in oracle).
        # cLJs_arr[:,2] holds tip_alpha (negative, e.g. -1.8). PMESplit expects alpha>0.
        alpha = float(abs(cMs[0, 2]))
        r_damp = 0.1  # GFFParams convention (matches cs_brute_plqh_points default)
        q_tip = float(q_tip)
        sp_kw = dict(R0=cMs[:, 0].astype(np.float64), E0=cMs[:, 1].astype(np.float64),
                     q=qs, alpha=alpha, q_tip=q_tip, r_damp=r_damp, r_cut=float(r_cut),
                     split_mode=str(split_mode))
        if delta_b is not None:
            sp_kw['delta_b'] = float(delta_b)
        p = SplitParams(**sp_kw)
        # Query envelope
        if query_bounds is None:
            zmax = float(apos[:, 2].max())
            query_bounds = np.array([[apos[:, 0].min() - margin, apos[:, 0].max() + margin],
                                     [apos[:, 1].min() - margin, apos[:, 1].max() + margin],
                                     [zmax + z_above_lo, zmax + z_above_hi]], dtype=np.float64)
        query_bounds = np.asarray(query_bounds, dtype=np.float64)
        # Preflight (fail-loud)
        self._pme_preflight(p, query_bounds, max_resident_bytes=self._global_mem)
        _t_fit0 = time.perf_counter()
        r_core_max = float(p.r_core_max)
        if bPrint:
            print(f"AFMulator.fit_contact_pme: na={na} mode={p.split_mode} r_core_max={r_core_max:.3f} "
                  f"(legacy r_cut={r_cut}) h_mesh={h_mesh} halo={halo_nodes}")
            print(f"  query_bounds={query_bounds.tolist()} alpha={alpha} r_damp={r_damp} q_tip={q_tip}")
            print(f"  Δ_in={p.delta_in} Δ_a={p.delta_a} Δ_b={p.delta_b}")
        # Build coarse mesh (V_L = Σ v_i^L) — GPU raster when available (PAW)
        _t_mesh = time.perf_counter()
        if hasattr(self.prg, 'fillContactPMEMeshVL') and str(p.split_mode) == 'paw':
            mesh = self._pme_build_coarse_mesh_gpu(apos, p, query_bounds, h_mesh=h_mesh, halo_nodes=halo_nodes)
            if bPrint:
                print(f"  mesh: GPU fillContactPMEMeshVL shape={mesh.coeffs.shape}")
        else:
            mesh = build_coarse_mesh(apos, p, query_bounds, h_mesh=h_mesh, halo_nodes=halo_nodes)
        mesh_ms = (time.perf_counter() - _t_mesh) * 1e3
        if bPrint:
            print(f"  mesh: shape={mesh.coeffs.shape} origin={mesh.origin.tolist()} resident={mesh.coeffs.nbytes} bytes  {mesh_ms:.1f} ms", flush=True)
        # Fit compact core. PAW uses the GPU Chebyshev 5×5; other modes stay on fit_core_1d.
        _t_core = time.perf_counter()
        if str(p.split_mode) == 'paw' and hasattr(self.prg, 'cs_fit_core_paw'):
            core_fit = self._pme_fit_core_gpu(p)
        else:
            core_fit = fit_core_1d(p, n_shells=n_shells, n_endpoint=n_endpoint, n_holdout=n_holdout, seed=seed)
        if bPrint:
            print(f"  core: na={core_fit.coeffs.shape[0]} n_modes={core_fit.coeffs.shape[1]} "
                  f"basis={core_fit.basis} {(time.perf_counter()-_t_core)*1e3:.2f} ms", flush=True)
        # PIC buckets for core evaluation (cell_size >= max r_b)
        cell_size = r_core_max
        x0 = float(apos[:, 0].min()) - cell_size
        y0 = float(apos[:, 1].min()) - cell_size
        x1 = float(apos[:, 0].max()) + cell_size
        y1 = float(apos[:, 1].max()) + cell_size
        bucket_atoms, bucket_offsets, nbx, nby = build_pic_buckets(apos, x0, y0, x1, y1, cell_size)
        params = ContactPMEParams(
            mesh_coeffs=mesh.coeffs, mesh_origin=mesh.origin, mesh_h=mesh.h, mesh_halo=mesh.halo,
            query_interior=mesh.query_interior, core_fit=core_fit, split_params=p,
            atom_pos=apos, bucket_atoms=bucket_atoms, bucket_offsets=bucket_offsets,
            bucket_nbx=nbx, bucket_nby=nby, bucket_cell_size=cell_size, bucket_bounds=(x0, y0, x1, y1))
        self.cpm = params
        self._cpm_upload_id = None  # force re-upload on next GPU eval/scan
        self._cpm_coeffs0 = None    # invalidate pme_set_field's pristine-mesh cache (was: stale mesh from previous fit)
        self.last_pme_times = dict(mesh_ms=mesh_ms, core_ms=(time.perf_counter() - _t_core) * 1e3,
                                   fit_ms=(time.perf_counter() - _t_fit0) * 1e3, na=na,
                                   mesh_shape=tuple(int(x) for x in mesh.coeffs.shape))
        if bPrint:
            print(f"  ContactPMEParams: resident={params.resident_bytes} bytes ({params.resident_kb:.1f} KB) "
                  f"buckets={nbx}x{nby} cell={cell_size:.1f}Å")
        return params

    def _pme_prefilter_gpu(self, buf, nx, ny, nz):
        """In-place separable cubic B-spline prefilter on a device buffer (Thomas).

        buf: cl.Buffer of nx*ny*nz float32, C-order (nx,ny,nz), z fastest.
        Same math as CoarseMesh._prefilter_3d (scipy solve_banded), exact
        tridiag(1,4,1) c = 6 d per axis — no CPU transfer, no iterations.
        Axis mapping: n_inner=1 → z-lines, nz → y-lines, ny*nz → x-lines.
        Skips axes with n<3, matching _prefilter_3d.
        """
        from spammm.surfaces.CoarseMesh import _bspline_thomas_factors
        cache = getattr(self, '_thomas_factor_cl', None)
        if cache is None:
            cache = self._thomas_factor_cl = {}
        kern = getattr(self, '_prefilter_kernel', None)
        if kern is None:
            kern = self._prefilter_kernel = self.prg.cs_bspline_prefilter_lines
        mf = cl.mem_flags
        for line_len, n_inner in ((nz, 1), (ny, nz), (nx, ny * nz)):
            if line_len < 3:
                continue
            key = int(line_len)
            if key not in cache:
                invden, cprime = _bspline_thomas_factors(key)
                cache[key] = (cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=invden),
                              cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=cprime))
            invden_cl, cprime_cl = cache[key]
            n_lines = nx * ny * nz // line_len
            kern(self.queue, (n_lines,), None,
                buf, np.int32(n_lines), np.int32(line_len), np.int32(n_inner),
                invden_cl, cprime_cl)
        self.queue.finish()

    def _pme_fit_core_gpu(self, split_params):
        """PAW core coefficients on the GPU. One thread per atom, 32-node Chebyshev grid.

        Replaces the per-atom Python loop in fit_core_1d for split_mode='paw'.
        Coefficients match PICCore.fit_core_paw_grid (float64 normal equations).
        """
        from spammm.surfaces.PICCore import paw_coeffs_batch, CORE_FIT_NSAMP, CoreFit, CORE_POWERS
        a0, a2, a4, a6, r_b = paw_coeffs_batch(split_params)
        r_lo = np.atleast_1d(np.asarray(split_params.r_lo, np.float64))
        R0 = np.atleast_1d(np.asarray(split_params.R0, np.float64))
        E0 = np.atleast_1d(np.asarray(split_params.E0, np.float64))
        q = np.atleast_1d(np.asarray(split_params.q, np.float64))
        na = len(R0)
        reqs = np.zeros((na, 4), np.float32)
        reqs[:, 0], reqs[:, 1], reqs[:, 2], reqs[:, 3] = R0, E0, q, r_lo
        paw = np.stack([a0, a2, a4, a6], axis=1).astype(np.float32)
        rb = np.ascontiguousarray(r_b, np.float32)
        self.try_make_buffers({
            'cpm_fit_reqs': na * 16, 'cpm_fit_paw': na * 16,
            'cpm_fit_rb': na * 4, 'cpm_fit_coeffs': na * 5 * 4,
        }, suffix='_cl')
        self.toGPU_(self.cpm_fit_reqs_cl, reqs)
        self.toGPU_(self.cpm_fit_paw_cl, paw)
        self.toGPU_(self.cpm_fit_rb_cl, rb)
        wg = 32
        gs = (self._roundup(na, wg),)
        kern = getattr(self, '_fit_core_kernel', None)
        if kern is None:
            kern = self._fit_core_kernel = cl.Kernel(self.prg, 'cs_fit_core_paw')
        kern(self.queue, gs, (wg,),
             self.cpm_fit_reqs_cl, self.cpm_fit_paw_cl, self.cpm_fit_rb_cl,
             np.float32(split_params.alpha), np.float32(split_params.r_damp), np.float32(split_params.q_tip),
             np.int32(na), np.int32(CORE_FIT_NSAMP), self.cpm_fit_coeffs_cl)
        coeffs = np.empty((na, 5), np.float32)
        cl.enqueue_copy(self.queue, coeffs, self.cpm_fit_coeffs_cl)
        self.queue.finish()
        if not np.isfinite(coeffs).all():
            raise RuntimeError(f"cs_fit_core_paw produced non-finite coefficients (na={na})")
        nan = np.full(na, np.nan)
        return CoreFit(coeffs=coeffs.astype(np.float64), r_lo=r_lo, r_b=np.asarray(r_b, np.float64),
                       powers=CORE_POWERS, basis='gpu_paw_grid',
                       cond_raw=nan.copy(), cond_hier=nan.copy(),
                       train_rmse_E=nan.copy(), train_rmse_F=nan.copy(),
                       held_rmse_E=nan.copy(), held_rmse_F=nan.copy(),
                       held_max_E=nan.copy(), held_max_F=nan.copy(), worst_r=nan.copy())

    def _pme_build_coarse_mesh_gpu(self, atom_pos, split_params, query_bounds, h_mesh=1.0, halo_nodes=6, prefilter=True):
        """Raster V_L on the mesh via fillContactPMEMeshVL (one sample per node), then GPU prefilter.

        prefilter=False returns the nodal samples themselves (no spline fit)."""
        from spammm.surfaces.PICCore import paw_coeffs_batch
        from spammm.surfaces.CoarseMesh import CoarseMesh
        atom_pos = np.asarray(atom_pos, dtype=np.float64).reshape(-1, 3)
        qb = np.asarray(query_bounds, dtype=np.float64)
        h = float(h_mesh); halo = int(halo_nodes)
        lo = qb[:, 0] - halo * h; hi = qb[:, 1] + halo * h
        nx = int(np.round((hi[0] - lo[0]) / h)) + 1
        ny = int(np.round((hi[1] - lo[1]) / h)) + 1
        nz = int(np.round((hi[2] - lo[2]) / h)) + 1
        origin = lo.copy()
        na = len(atom_pos)
        atoms4 = np.zeros((na, 4), dtype=np.float32)
        atoms4[:, :3] = atom_pos.astype(np.float32)
        a0, a2, a4, a6, r_b = paw_coeffs_batch(split_params)
        reqs = np.zeros((na, 4), dtype=np.float32)
        R0 = np.atleast_1d(np.asarray(split_params.R0, np.float64))
        E0 = np.atleast_1d(np.asarray(split_params.E0, np.float64))
        qq = np.atleast_1d(np.asarray(split_params.q, np.float64))
        reqs[:, 0], reqs[:, 1], reqs[:, 2] = R0, E0, qq
        paw = np.stack([a0, a2, a4, a6], axis=1).astype(np.float32)
        paw_rb = np.zeros((na, 4), dtype=np.float32)
        paw_rb[:, 0] = r_b
        ntot = nx * ny * nz
        self.try_make_buffers({
            'cpm_fill_samples': ntot * 4, 'cpm_fill_atoms': na * 16, 'cpm_fill_reqs': na * 16,
            'cpm_fill_paw': na * 16, 'cpm_fill_paw_rb': na * 16,
        }, suffix='_cl')
        self.toGPU_(self.cpm_fill_atoms_cl, atoms4)
        self.toGPU_(self.cpm_fill_reqs_cl, reqs)
        self.toGPU_(self.cpm_fill_paw_cl, paw)
        self.toGPU_(self.cpm_fill_paw_rb_cl, paw_rb)
        # zero samples
        cl.enqueue_fill_buffer(self.queue, self.cpm_fill_samples_cl, np.float32(0), 0, ntot * 4)
        wg = 64
        gs = (self._roundup(ntot, wg),)
        mesh_n = np.array([nx, ny, nz, 0], dtype=np.int32)
        origin_h = np.array([origin[0], origin[1], origin[2], h], dtype=np.float32)
        GFFParams = np.array([float(split_params.r_damp), float(split_params.alpha), 0.0, 0.0], dtype=np.float32)
        PLQH = np.array([1.0, 1.0, float(split_params.q_tip), 0.0], dtype=np.float32)
        LATOMS = cl.LocalMemory(wg * 16)
        LREQS = cl.LocalMemory(wg * 16)
        LPAW = cl.LocalMemory(wg * 16)
        LRB = cl.LocalMemory(wg * 16)
        self.queue.finish()
        _t_fill = time.perf_counter()
        self.prg.fillContactPMEMeshVL(
            self.queue, gs, (wg,),
            self.cpm_fill_samples_cl, mesh_n, origin_h,
            self.cpm_fill_atoms_cl, self.cpm_fill_reqs_cl, self.cpm_fill_paw_cl, self.cpm_fill_paw_rb_cl,
            np.int32(na), GFFParams, PLQH, LATOMS, LREQS, LPAW, LRB)
        self.queue.finish()
        fill_ms = (time.perf_counter() - _t_fill) * 1e3
        # GPU prefilter in place (replaces host _prefilter_3d + download-then-solve)
        _t_pf = time.perf_counter()
        if prefilter:
            self._pme_prefilter_gpu(self.cpm_fill_samples_cl, nx, ny, nz)
        pf_ms = (time.perf_counter() - _t_pf) * 1e3
        self.last_raster_ms = dict(fill_ms=fill_ms, prefilter_ms=pf_ms, ntot=ntot, shape=(nx, ny, nz), h=h)
        coeffs_f32 = np.empty(ntot, dtype=np.float32)
        cl.enqueue_copy(self.queue, coeffs_f32, self.cpm_fill_samples_cl)
        self.queue.finish()
        coeffs = coeffs_f32.astype(np.float64).reshape(nx, ny, nz)
        interior_lo = np.array([halo, halo, halo], dtype=np.int64)
        interior_hi = np.array([nx - 1 - halo, ny - 1 - halo, nz - 1 - halo], dtype=np.int64)
        return CoarseMesh(coeffs=coeffs, origin=origin, h=h, halo=halo,
                          query_interior=(interior_lo, interior_hi))

    def pme_set_field(self, V_fn):
        """Superimpose an external slowly-varying potential into the contact-PME
        coarse mesh (e.g. electrostatic background / substrate charge patches).

        V_fn(X, Y, Z) -> V [eV] is evaluated on the mesh nodes, converted to
        B-spline control coefficients by the same separable prefilter used at
        build time, and ADDED to the pristine mesh (pristine coeffs are cached
        on first call, so repeated calls replace — not accumulate — the field;
        V_fn=None restores the pristine mesh). The force contribution enters
        automatically through the analytic tricubic gradient inside
        cs_eval_contact_pme_at/_local_at — i.e. the field acts on the PP during
        relaxation AND appears in the stored relaxed FEs. Mesh spacing is
        h_mesh (default 1.0 Å) tricubic — smooth terms with σ ≳ 2–3 Å are
        well resolved. Note: the mesh domain only covers query_bounds + halo,
        so fields must be significant only inside the scan region."""
        from spammm.surfaces.CoarseMesh import _prefilter_3d
        cpm = self.cpm
        assert cpm is not None, "fit_contact_pme first"
        if getattr(self, '_cpm_coeffs0', None) is None:
            self._cpm_coeffs0 = cpm.mesh_coeffs.copy()
        cpm.mesh_coeffs = self._cpm_coeffs0.copy()
        if V_fn is not None:
            nx, ny, nz = cpm.mesh_coeffs.shape
            xs = cpm.mesh_origin[0] + np.arange(nx) * cpm.mesh_h
            ys = cpm.mesh_origin[1] + np.arange(ny) * cpm.mesh_h
            zs = cpm.mesh_origin[2] + np.arange(nz) * cpm.mesh_h
            X, Y, Z = np.meshgrid(xs, ys, zs, indexing='ij')
            cpm.mesh_coeffs += _prefilter_3d(V_fn(X, Y, Z).astype(np.float64))
        self._cpm_upload_id = None          # force re-upload on next scan/eval
        return cpm

    def set_pme_core_basis(self, basis, poly_R=None):
        """Recompile self.prg for a different contact-PME core basis (e.g. 'poly8')
        if the build options actually changed.

        Needed because FDBMPipeline.ensure_afm() constructs the shared AFMulator
        with default options; the harness switches the core basis AFTER the FDBM
        reference scan. NOTE: pipeline ffts hold bind_afm_program() references to
        the OLD program object — those stay alive and keep working; only calls
        through self.prg (eval/scan/sample) see the newly compiled program.
        No-op when the resulting options equal the current ones.
        """
        if poly_R is None:
            poly_R = self.pme_poly_R
        opts = self._pme_build_options(self.use_fire, basis, poly_R, getattr(self, 'pme_clamp_lo', False))
        if opts == getattr(self, '_pme_build_opts', None):
            self.pme_core_basis = basis
            self.pme_poly_R = np.asarray(poly_R, np.float64) if poly_R is not None else None
            return
        self._pme_rebuild(opts)
        self.pme_core_basis = basis
        self.pme_poly_R = np.asarray(poly_R, np.float64) if poly_R is not None else None

    def set_pme_clamp_lo(self, clamp_lo):
        """Recompile for CS_PME_CORE_CLAMP_LO on/off (legacy r<r_lo flat clamp vs
        continuation). Same rebuild mechanism as set_pme_core_basis."""
        clamp_lo = bool(clamp_lo)
        opts = self._pme_build_options(self.use_fire, self.pme_core_basis, self.pme_poly_R, clamp_lo)
        if opts == getattr(self, '_pme_build_opts', None):
            self.pme_clamp_lo = clamp_lo
            return
        self._pme_rebuild(opts)
        self.pme_clamp_lo = clamp_lo

    def _pme_rebuild(self, opts):
        """Recompile self.prg with new build options; invalidates the cpm upload."""
        source_parts = []
        for path in self._pme_kernel_paths:
            with open(path, 'r') as f:
                source_parts.append(f.read())
        self.prg = cl.Program(self.ctx, '\n'.join(source_parts)).build(options=opts)
        self._pme_build_opts = opts
        self._cpm_upload_id = None          # old program's upload key is stale

    def _pme_n_modes(self):
        """Core coefficient stride per center — must match compiled CS_PME_NMODES."""
        if getattr(self, 'pme_core_basis', 'raw') == 'poly8sp':
            return 3 * (len(self.pme_poly_R) - 2)                  # 3 s slots + 3*NP p slots
        return 5

    def _pme_eval_python(self, params, queries):
        """Python fallback evaluator: eval_mesh + eval_core (CPU, float64).

        Used when the OpenCL contact_pme kernels are not present (Agent_1 W2 not
        integrated yet) or for CPU-only parity testing.
        """
        from spammm.surfaces.CoarseMesh import CoarseMesh, eval_mesh
        from spammm.surfaces.PICCore import eval_core
        mesh = CoarseMesh(coeffs=params.mesh_coeffs, origin=params.mesh_origin,
                          h=params.mesh_h, halo=params.mesh_halo, query_interior=params.query_interior)
        E_m, F_m = eval_mesh(mesh, queries)
        E_c, F_c = eval_core(queries, params.atom_pos, params.core_fit, r_cut=params.r_cut)
        return E_m + E_c, F_m + F_c

    def _pme_gpu_kernel_available(self):
        """Check if Agent_1's Wave 2 OpenCL contact_pme kernels are present."""
        return hasattr(self.prg, 'evalContactPME')

    def _pme_local_kernel_available(self):
        return hasattr(self.prg, 'evalContactPMELocal') and hasattr(self.prg, 'relaxStrokesTiltedContactPMELocal')

    def _pme_select_core_backend(self, params, core_backend='auto'):
        """Choose 'local' (WG + local mem, fastest) vs 'bucket' fallback.

        `auto` → `local` when Local kernels compile and atoms fit in device local mem;
        otherwise `bucket`. Fail loud if `local` is requested but cannot run.
        """
        backend = str(core_backend).lower()
        if backend == 'auto':
            if self._pme_local_kernel_available():
                na = int(params.na)
                n_modes = int(params.core_fit.coeffs.shape[1])
                need = na * (16 + n_modes * 4)
                local_avail = int(self.ctx.devices[0].get_info(cl.device_info.LOCAL_MEM_SIZE))
                backend = 'local' if need <= local_avail else 'bucket'
            else:
                backend = 'bucket'
        if backend == 'local':
            if not self._pme_local_kernel_available():
                raise RuntimeError("contact_pme core_backend='local' requested but Local kernels missing")
            na = int(params.na)
            n_modes = int(params.core_fit.coeffs.shape[1])
            need = na * (16 + n_modes * 4)
            local_avail = int(self.ctx.devices[0].get_info(cl.device_info.LOCAL_MEM_SIZE))
            if need > local_avail:
                raise MemoryError(f"contact_pme local-core needs {need} B local mem for na={na} "
                                  f"> device LOCAL_MEM_SIZE {local_avail} B; use core_backend='bucket'")
            # Per-center coefficient ABI for Local kernels: 9 slots for poly8sp,
            # 5 for everything else (raw/smooth powers / poly8 scalar ladder).
            coeffs = np.asarray(params.core_fit.coeffs)
            powers = np.asarray(params.core_fit.powers, dtype=np.int64)
            nmod = self._pme_n_modes()
            if coeffs.shape != (na, nmod):
                raise ValueError(f"contact_pme Local ABI requires coeffs.shape=(na,{nmod}), got {coeffs.shape}")
            if params.core_fit.basis not in ('poly8', 'poly8sp') and not np.array_equal(powers, np.array([2, 4, 8, 16, 32], dtype=np.int64)):
                raise ValueError(f"contact_pme Local ABI requires powers=[2,4,8,16,32], got {powers}")
        elif backend == 'tile':
            if not hasattr(self.prg, 'relaxStrokesTiltedContactPMETileSph'):
                raise RuntimeError("contact_pme core_backend='tile' requires kernel "
                                   "relaxStrokesTiltedContactPMETileSph — not compiled in")
        elif backend != 'bucket':
            raise ValueError(f"core_backend must be 'auto'|'local'|'bucket'|'tile', got {core_backend!r}")
        return backend

    def _pme_upload_resident(self, params, *, force=False):
        """Upload mesh/atoms/core/buckets once per ContactPMEParams identity."""
        cb = getattr(self, 'pme_core_basis', 'raw')
        fb = params.core_fit.basis
        if cb in ('poly8', 'poly8sp') or fb in ('poly8', 'poly8sp'):
            if cb != fb:
                raise ValueError(f"core basis {fb} mismatches compiled pme_core_basis {cb}; "
                                 f"call set_pme_core_basis({fb!r}, poly_R=R) first")
            R = np.asarray(params.core_fit.poly_R, np.float64)
            if not np.allclose(R, np.asarray(self.pme_poly_R, np.float64)):
                raise ValueError(f'{fb} R ladder {R} differs from compiled pme_poly_R {self.pme_poly_R}')
            if fb == 'poly8':
                if np.any(np.asarray(params.core_fit.r_lo) != 0.0) or not np.allclose(np.asarray(params.core_fit.r_b), float(R.max())):
                    raise ValueError('poly8 CoreFit requires r_lo==0 and r_b==R_max (kernel ABI)')
            else:
                if np.any(np.asarray(params.core_fit.r_lo) <= 0.0) or not np.allclose(np.asarray(params.core_fit.r_b), np.asarray(params.core_fit.r_lo) * float(R[0])):
                    raise ValueError('poly8sp CoreFit requires r_lo=radius scale>0 and r_b==r_lo*R0 (kernel ABI)')
        else:
            basis = 'smooth' if params.core_fit.basis == 'smooth' else 'raw'
            if basis != cb and np.any(params.core_fit.coeffs):
                raise ValueError(f'core basis {basis} mismatches compiled pme_core_basis; construct AFMulator(pme_core_basis={basis!r})')
        na = params.na
        nc_mesh = int(params.mesh_coeffs.size)
        nc_core = int(params.core_fit.coeffs.size)
        n_buck = max(int(params.bucket_atoms.size), 1)
        n_off = max(int(params.bucket_offsets.size), 1)
        self.try_make_buffers({
            'cpm_mesh': nc_mesh * 4, 'cpm_atoms': na * 16, 'cpm_core_coeffs': nc_core * 4,
            'cpm_buckets': n_buck * 4, 'cpm_offsets': n_off * 4, 'cpm_q': na * 4,
        }, suffix='_cl')
        key = id(params)
        if (not force) and getattr(self, '_cpm_upload_id', None) == key:
            return
        atoms4 = np.zeros((na, 4), dtype=np.float32)
        atoms4[:, :3] = params.atom_pos.astype(np.float32)
        atoms4[:, 3] = np.ascontiguousarray(params.core_fit.r_lo, dtype=np.float32)
        sp = getattr(params, 'split_params', None)
        q = np.zeros(na, np.float32) if sp is None or getattr(sp, 'q', None) is None else np.asarray(sp.q, np.float32).ravel()
        if q.shape != (na,) or not np.isfinite(q).all():
            raise ValueError(f'contact_pme charges must be finite length {na}, got {q.shape}')
        self.toGPU_(self.cpm_mesh_cl, np.ascontiguousarray(params.mesh_coeffs, dtype=np.float32).ravel())
        self.toGPU_(self.cpm_atoms_cl, atoms4)
        self.toGPU_(self.cpm_q_cl, np.ascontiguousarray(q))
        self.toGPU_(self.cpm_core_coeffs_cl, np.ascontiguousarray(params.core_fit.coeffs, dtype=np.float32).ravel())
        self.toGPU_(self.cpm_buckets_cl, np.ascontiguousarray(params.bucket_atoms, dtype=np.int32))
        self.toGPU_(self.cpm_offsets_cl, np.ascontiguousarray(params.bucket_offsets, dtype=np.int32))
        self._cpm_upload_id = key

    def _pme_workgroup_size(self, workgroup_size=None):
        wg = int(workgroup_size if workgroup_size is not None else getattr(self, 'cpm_workgroup_size', 32))
        if wg <= 0:
            raise ValueError(f"contact_pme workgroup_size must be positive, got {wg}")
        return wg

    def eval_contact_pme(self, queries, params=None, *, use_gpu=None, core_backend='auto',
                         workgroup_size=None):
        """Evaluate contact_pme (E, F) at query points. F = -∇E.

        Uses the OpenCL kernels (Agent_1 W2: evalContactPME / Local) when available and
        use_gpu is True; falls back to Python eval_mesh + eval_core for CPU-only
        testing. Returns (E, F) with E shape (nq,) and F shape (nq, 3).

        Args:
            queries: (nq, 3) float64/float32 world coordinates
            params: ContactPMEParams (default: self.cpm from fit_contact_pme)
            use_gpu: force GPU (True) or Python (False); default auto-detect
            core_backend: 'auto'|'local'|'bucket' — local = WG + local-mem atoms
            workgroup_size: OpenCL local size for local/bucket launches (default 32)
        Returns:
            (E, F) tuple — E (nq,) float64, F (nq, 3) float64
        """
        from spammm.surfaces.ContactSurface import ContactPMEParams
        params = params or getattr(self, 'cpm', None)
        assert params is not None and isinstance(params, ContactPMEParams), "call fit_contact_pme() first"
        queries = np.asarray(queries, dtype=np.float64).reshape(-1, 3)
        nq = len(queries)
        if nq == 0:
            return np.zeros(0, dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
        # Preflight: query stencil guard (reject queries outside declared interior)
        lo, hi = params.query_interior
        origin = params.mesh_origin
        h = params.mesh_h
        fx = (queries[:, 0] - origin[0]) / h
        fy = (queries[:, 1] - origin[1]) / h
        fz = (queries[:, 2] - origin[2]) / h
        ix = np.floor(fx).astype(np.int64); iy = np.floor(fy).astype(np.int64); iz = np.floor(fz).astype(np.int64)
        i0x = ix - 1; i0y = iy - 1; i0z = iz - 1
        nx, ny, nz = params.mesh_shape
        oob = (i0x < 0) | (i0y < 0) | (i0z < 0) | (i0x + 3 >= nx) | (i0y + 3 >= ny) | (i0z + 3 >= nz)
        if np.any(oob):
            bad_idx = int(np.where(oob)[0][0])
            raise ValueError(f"eval_contact_pme: query {bad_idx} at {queries[bad_idx]} stencil out of bounds "
                             f"i0=({i0x[bad_idx]},{i0y[bad_idx]},{i0z[bad_idx]}) mesh={params.mesh_shape}")
        # Choose path
        if use_gpu is None:
            use_gpu = self._pme_gpu_kernel_available()
        if use_gpu and self._pme_gpu_kernel_available():
            E, F = self._pme_eval_gpu(params, queries, core_backend=core_backend,
                                      workgroup_size=workgroup_size)
        else:
            E, F = self._pme_eval_python(params, queries)
        return E, F

    def _pme_eval_gpu(self, params, queries, *, core_backend='auto', workgroup_size=None):
        """GPU evaluation via evalContactPME or evalContactPMELocal."""
        backend = self._pme_select_core_backend(params, core_backend)
        wg = self._pme_workgroup_size(workgroup_size)
        self._pme_upload_resident(params)
        nq = len(queries)
        self.try_make_buffers({
            'cpm_queries': nq * 3 * 4, 'cpm_out_fe': nq * 16, 'cpm_status': nq * 4,
            'cpm_min_r': nq * 4, 'cpm_offender': nq * 4, 'cpm_overflow': nq * 4,
        }, suffix='_cl')
        self.toGPU_(self.cpm_queries_cl, np.ascontiguousarray(queries, dtype=np.float32))
        na = params.na
        nx, ny, nz = params.mesh_shape
        nbuckets = int(params.bucket_nbx) * int(params.bucket_nby)
        mesh_meta = np.array([nx, ny, nz, 0], dtype=np.int32)
        mesh_origin_h = np.array([params.mesh_origin[0], params.mesh_origin[1],
                                  params.mesh_origin[2], params.mesh_h], dtype=np.float32)
        core_meta = np.array([na, params.bucket_nbx, params.bucket_nby, nbuckets], dtype=np.int32)
        x0, y0, _, _ = params.bucket_bounds
        core_bucket_meta = np.array([x0, y0, params.bucket_cell_size, params.core_d_span], dtype=np.float32)
        nG = self._roundup(nq, wg)
        if backend == 'local':
            LATOMS = cl.LocalMemory(na * 16)
            LCOEFFS = cl.LocalMemory(na * self._pme_n_modes() * 4)
            self.prg.evalContactPMELocal(self.queue, (nG,), (wg,),
                self.cpm_queries_cl, self.cpm_out_fe_cl, self.cpm_status_cl,
                self.cpm_min_r_cl, self.cpm_offender_cl, self.cpm_overflow_cl,
                self.cpm_mesh_cl, mesh_meta, mesh_origin_h,
                self.cpm_atoms_cl, self.cpm_core_coeffs_cl,
                core_meta, core_bucket_meta, np.int32(nq), LATOMS, LCOEFFS)
        else:
            self.prg.evalContactPME(self.queue, (nG,), (wg,),
                self.cpm_queries_cl, self.cpm_out_fe_cl, self.cpm_status_cl,
                self.cpm_min_r_cl, self.cpm_offender_cl, self.cpm_overflow_cl,
                self.cpm_mesh_cl, mesh_meta, mesh_origin_h,
                self.cpm_atoms_cl, self.cpm_core_coeffs_cl,
                self.cpm_buckets_cl, self.cpm_offsets_cl,
                core_meta, core_bucket_meta, np.int32(nq))
        out = np.zeros((nq, 4), dtype=np.float32)
        status = np.zeros(nq, dtype=np.int32)
        min_r = np.zeros(nq, dtype=np.float32)
        offender = np.zeros(nq, dtype=np.int32)
        overflow = np.zeros(nq, dtype=np.int32)
        cl.enqueue_copy(self.queue, out, self.cpm_out_fe_cl)
        cl.enqueue_copy(self.queue, status, self.cpm_status_cl)
        cl.enqueue_copy(self.queue, min_r, self.cpm_min_r_cl)
        cl.enqueue_copy(self.queue, offender, self.cpm_offender_cl)
        cl.enqueue_copy(self.queue, overflow, self.cpm_overflow_cl)
        self.queue.finish()
        self._pme_postflight_status(status, queries, min_r=min_r, offender=offender, overflow=overflow)
        E = out[:, 3].astype(np.float64)
        F = out[:, :3].astype(np.float64)
        return E, F

    def _pme_postflight_status(self, status, queries, *, min_r=None, offender=None, overflow=None):
        """Host postflight: raise on any trajectory-domain, stencil-bound, or bucket-overflow flag.

        status: (nq,) int32 — 0 = OK, bit 0 (1)=mesh stencil OOB, bit 1 (2)=core domain
                violation, bit 2 (4)=bucket overflow. Bit 3 (8)=rho_cap reached is a
                soft invalid marker (tile backend), not a hard error. Reports worst coordinates.
        """
        bad = np.where((status & 7) != 0)[0]
        if len(bad) == 0:
            return
        worst = int(bad[0])
        code = int(status[worst])
        coord = queries[worst] if worst < len(queries) else None
        flags = []
        if code & 1: flags.append('stencil_out_of_bounds')
        if code & 2: flags.append('trajectory_domain_violation')
        if code & 4: flags.append('bucket_overflow')
        extra = ""
        if min_r is not None and worst < len(min_r):
            extra += f" min_r={float(min_r[worst]):.6f}"
        if offender is not None and worst < len(offender):
            extra += f" offender={int(offender[worst])}"
        if overflow is not None and worst < len(overflow):
            extra += f" overflow={int(overflow[worst])}"
        raise RuntimeError(f"contact_pme GPU postflight: {len(bad)} queries flagged. "
                           f"worst={worst} code={code} ({'|'.join(flags)}) coord={coord}{extra}")

    def run_scan_contact_pme(self, nxy=(50, 50), nz=60, dtip=-0.1, scan_p0=None,
                             scan_da=None, scan_db=None, scan_pts=None, bAlloc=True,
                             use_gpu=None, core_backend='auto', workgroup_size=None,
                             relax_mode='fire', qn_cap=0, qn_conv=1.0,
                             tile_xy=None, rho_max=1.0, nzL=5, rho_cap=None,
                             fe0=False, keep_host=True):
        """PP-AFM scan using the contact_pme backend.

        Same scan geometry and outputs as run_scan_contact(), but the field
        evaluator is the contact_pme PME backend (mesh + core). Uses the OpenCL
        relaxation kernel (bucket or Local WG) when available; falls back to a
        Python per-pixel relaxation otherwise.

        Args:
            nxy: (nx_s, ny_s) scan grid
            nz: number of z steps
            dtip: z step per stroke [Å] (negative = approaching)
            scan_p0, scan_da, scan_db: scan geometry (auto if None)
            scan_pts: optional explicit stroke-start points (n_scan,>=3) or
                (nx_s,ny_s,>=3); skips p0/da/db construction — enables warped
                tip-height surfaces via per-column z offsets (e.g. tilted or
                curved scan plane, no refit of the fitted field)
            bAlloc: allocate scan buffers
            use_gpu: force GPU/Python; default auto-detect
            core_backend: 'auto'|'local'|'bucket'|'tile'
                'tile' = tiled WG path (A1–A3): local mesh slab + per-WG atom
                list; relax_mode='sph' + qn_cap=0 only (experimental)
            workgroup_size: OpenCL local size for the non-tile kernels (default 32)
            tile_xy: (tx, ty) pixel tile for the tiled kernel. None picks the
                factorization of 256 threads whose rectangle is most square in Å
                (compact_scan_tile). A long rectangle wastes the shared local block.
            fe0: also write the field at the UNDEFLECTED PP position into an
                iz-major buffer (fire+local only; ~1 extra field eval per masked
                iz). True = all nz slices; or pass an iterable of kernel z-step
                indices (iz=0 = highest) to write only those planes.
                Download slices with download_fe0(izs).
            keep_host: download the full FEs/PP arrays to host (default True —
                legacy behavior). Pass False when only device-side products are
                needed (scan_df_cl via compute_df_amp_z_gpu, fe0 via download_fe0):
                skips ~57 MB of PCIe transfer per scan and the host isfinite pass;
                FEs return value and last_pp are then None. Telemetry/status
                download and postflight checks stay enabled either way.
        Returns:
            FEs (nx_s, ny_s, nz, 4) or None when keep_host=False, pts (nx_s, ny_s, 3)
        """
        from spammm.surfaces.ContactSurface import ContactPMEParams
        params = getattr(self, 'cpm', None)
        assert params is not None and isinstance(params, ContactPMEParams), "call fit_contact_pme() first"
        nx_s, ny_s = nxy
        n_scan = nx_s * ny_s
        if scan_p0 is None:
            scan_p0, scan_da, scan_db = self._scan_grid_auto(nxy)
        if getattr(self, 'verbosity', 0) > 0:
            print(f"AFMulator.run_scan_contact_pme: nxy={nxy} nz={nz} dtip={dtip} use_gpu={use_gpu} "
                  f"core_backend={core_backend}")
            print(f"  scan_p0={scan_p0}  da={scan_da}  db={scan_db}")
        if scan_pts is None:
            pts = build_scan_xy_points_vectorized(scan_p0, scan_da, scan_db, nx_s, ny_s)
        else:
            pts = np.asarray(scan_pts, dtype=np.float32).reshape(-1, np.asarray(scan_pts).shape[-1])
            assert pts.shape[0] == n_scan, f'scan_pts has {pts.shape[0]} rows, expected n_scan={n_scan}'
            if pts.shape[1] < 4:
                pts = np.concatenate([pts[:, :3], np.zeros((pts.shape[0], 4 - pts.shape[1]), np.float32)], axis=1)
            pts = np.ascontiguousarray(pts[:, :4])
        FEs_bytes = n_scan * nz * 4 * 4
        if FEs_bytes > self._max_alloc:
            raise MemoryError(f"run_scan_contact_pme: FEs buffer needs {FEs_bytes} bytes "
                              f"({_bytes_to_gb(FEs_bytes):.3f} GB) > device max_alloc "
                              f"{_bytes_to_gb(self._max_alloc):.3f} GB")
        if tile_xy is None:
            if scan_da is not None and scan_db is not None:
                dx = float(np.hypot(scan_da[0], scan_da[1]))
                dy = float(np.hypot(scan_db[0], scan_db[1]))
            else:
                dx = float(np.hypot(pts[ny_s, 0] - pts[0, 0], pts[ny_s, 1] - pts[0, 1])) if nx_s > 1 else 1.0
                dy = float(np.hypot(pts[1, 0] - pts[0, 0], pts[1, 1] - pts[0, 1])) if ny_s > 1 else 1.0
            tile_xy = compact_scan_tile(dx, dy)
        if use_gpu is None:
            use_gpu = hasattr(self.prg, 'relaxStrokesTiltedContactPME')
        if use_gpu and hasattr(self.prg, 'relaxStrokesTiltedContactPME'):
            FEs = self._pme_scan_gpu(params, pts, nxy, nz, dtip, bAlloc,
                                    core_backend=core_backend, workgroup_size=workgroup_size,
                                    relax_mode=relax_mode, qn_cap=qn_cap, qn_conv=qn_conv,
                                    tile_xy=tile_xy, rho_max=rho_max, nzL=nzL, rho_cap=rho_cap,
                                    fe0=fe0, keep_host=keep_host)
        else:
            if fe0:
                raise ValueError('fe0 output requires the GPU local+fire path')
            FEs = self._pme_scan_python(params, pts, nxy, nz, dtip)
        if getattr(self, 'verbosity', 0) > 0:
            print(f"AFMulator.run_scan_contact_pme: done FEs.shape={FEs.shape if FEs is not None else 'device-only(keep_host=False)'}")
        return FEs, pts[:, :3].reshape(nx_s, ny_s, 3)

    def download_fe0(self, izs):
        """Per-slice field at the UNDEFLECTED PP position, written by the last
        fire/local contact-PME scan launched with fe0=True. The kernel buffer is
        iz-major (plane iz contiguous) so each requested slice is one copy.
        izs: kernel z-step indices (iz=0 = highest stroke). `iz = nz-1-j` maps
        ascending height index j -> kernel step. Returns (K, nx_s, ny_s, 4) f32."""
        meta = getattr(self, '_fe0_meta', None)
        if meta is None:
            raise RuntimeError('no fe0 output — run_scan_contact_pme(..., fe0=True) on the fire/local path first')
        n_scan, nz, nx_s, ny_s, mask = meta
        izs = np.asarray(izs, dtype=np.int64).ravel()
        if izs.size == 0 or izs.min() < 0 or izs.max() >= nz:
            raise ValueError(f'download_fe0: izs {izs.tolist()} outside [0,{nz})')
        unwritten = [int(iz) for iz in izs if not (mask >> int(iz)) & 1]
        if unwritten:
            raise ValueError(f'download_fe0: slices {unwritten} were not in the fe0 mask of the last scan')
        out = np.empty((izs.size, n_scan, 4), np.float32)
        for j, iz in enumerate(izs):
            cl.enqueue_copy(self.queue, out[j], self.cpm_scan_fe0_cl, device_offset=int(iz) * n_scan * 16)
        self.queue.finish()
        return out.reshape(izs.size, nx_s, ny_s, 4)

    def pauli_force_at_relaxed_pp(self, iz, x0, y0, dx, dy):
        """Morse force of each atom on the relaxed PP at the pixel above that atom.

        Requires a fire/local contact-PME scan, which stores the relaxed PP in
        ``last_pp``. Returns (na, 4) float32: r, R0, Fr, Fz. Fr > 0 is repulsive
        (Pauli wall, r < R0). One work-item per atom.
        """
        if getattr(self, 'last_pp', None) is None:
            raise RuntimeError('no relaxed PP positions; last scan ran keep_host=False or stored no deflections')
        pp = np.ascontiguousarray(self.last_pp, np.float32)
        nx, ny, nz = pp.shape[:3]
        iz = int(iz)
        if not (0 <= iz < nz):
            raise ValueError(f'iz={iz} outside the stored deflection stack nz={nz}')
        atoms = np.ascontiguousarray(self.atoms_arr, np.float32)
        rea = np.ascontiguousarray(self.cLJs_arr, np.float32)
        if atoms.shape != rea.shape or atoms.ndim != 2 or atoms.shape[1] != 4:
            raise ValueError(f'atoms {atoms.shape} and Morse REA {rea.shape} must both be (na, 4)')
        na = int(len(atoms))
        out = np.empty((na, 4), np.float32)
        mf = cl.mem_flags
        atoms_cl = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=atoms)
        rea_cl = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=rea)
        out_cl = cl.Buffer(self.ctx, mf.WRITE_ONLY, size=out.nbytes)
        self.toGPU_(self.scan_disps_cl, pp.reshape(-1, 4))
        self.prg.pauliForceAtRelaxedPP(self.queue, (na,), None, atoms_cl, rea_cl, self.scan_disps_cl,
            np.int32(nx), np.int32(ny), np.int32(nz), np.int32(iz),
            np.float32(x0), np.float32(y0), np.float32(dx), np.float32(dy), out_cl)
        cl.enqueue_copy(self.queue, out, out_cl)
        self.queue.finish()
        if not np.isfinite(out).all():
            raise RuntimeError('pauliForceAtRelaxedPP returned a non-finite force')
        return out

    def _pme_build_wg_tiles(self, params, pts, nx_s, ny_s, nz, dtip,
                            tx=8, ty=4, rho_max=1.0, nzL=5):
        """Per-WG tile descriptors for relaxStrokesTiltedContactPMETileSph
        (doc/Tasks/PME_ContactSurface_Opt.md, track A).

        pts: (n_scan,4) float32 ix-major (ipx = ix*ny_s + iy).
        Each (tx,ty) pixel tile gets: lateral mesh window (ix0,iy0,nxL,nyL) covering
        pixel footprint + tip drift + rho_max PP bend + cubic stencil margin;
        a per-iz slab schedule tile_kz (nodes [kz,kz+nzL) covering the analytic
        PP z-range on the bond sphere); and a CSR atom list of r_b-spheres
        intersecting the swept box — preloaded once per whole stroke.
        Returns dict with buffers + dims (nloc_max drives local-mem sizing).
        """
        apos = params.atom_pos
        r_b = np.asarray(params.core_fit.r_lo, np.float64) + float(params.core_d_span)
        ox, oy, oz = (float(v) for v in params.mesh_origin)
        h = float(params.mesh_h)
        nxm, nym, nzm = params.mesh_shape
        L = float(self.dpos0[3])
        pts3 = pts[:, :3].reshape(nx_s, ny_s, 3)
        ntx = (nx_s + tx - 1) // tx
        nty = (ny_s + ty - 1) // ty
        dTip = self.tipC[:3].astype(np.float64) * float(dtip)   # per-iz tip step (tilted scan ok)
        tile_desc = np.zeros((ntx * nty, 4), np.int32)
        tile_kz = np.zeros(ntx * nty * nz, np.int32)
        tile_pix = np.zeros((ntx * nty, 4), np.float64)    # pixel box xl,xh,yl,yh (atoms whose center is here = in-box)
        tile_sweep = np.zeros((ntx * nty, 6), np.float64)  # swept AABB xl,xh,yl,yh,zbl,zbh (sphere must touch this)
        offs = [0]
        ids = []
        nxL_max = nyL_max = nloc_max = 0
        for tyi in range(nty):
            for txi in range(ntx):
                t = tyi * ntx + txi
                x0, x1 = txi * tx, min(txi * tx + tx, nx_s)
                y0, y1 = tyi * ty, min(tyi * ty + ty, ny_s)
                p = pts3[x0:x1, y0:y1].reshape(-1, 3)
                tile_pix[t] = (float(p[:, 0].min()), float(p[:, 0].max()), float(p[:, 1].min()), float(p[:, 1].max()))
                xdr = sorted((0.0, (nz - 1) * dTip[0]))
                ydr = sorted((0.0, (nz - 1) * dTip[1]))
                zdr = sorted((0.0, (nz - 1) * dTip[2]))
                xl = p[:, 0].min() + xdr[0] - rho_max
                xh = p[:, 0].max() + xdr[1] + rho_max
                yl = p[:, 1].min() + ydr[0] - rho_max
                yh = p[:, 1].max() + ydr[1] + rho_max
                i0x = max(0, int(np.floor((xl - ox) / h)) - 2)
                i1x = min(nxm - 1, int(np.floor((xh - ox) / h)) + 3)
                i0y = max(0, int(np.floor((yl - oy) / h)) - 2)
                i1y = min(nym - 1, int(np.floor((yh - oy) / h)) + 3)
                nxL = i1x - i0x + 1
                nyL = i1y - i0y + 1
                tile_desc[t] = (i0x, i0y, nxL, nyL)
                nxL_max = max(nxL_max, nxL)
                nyL_max = max(nyL_max, nyL)
                zlo0 = float(p[:, 2].min())
                zhi0 = float(p[:, 2].max())
                for iz in range(nz):
                    z_lo = zlo0 + iz * dTip[2] - L                # PP bottom (straight-down)
                    j0 = int(np.floor((z_lo - oz) / h))
                    tile_kz[t * nz + iz] = min(max(j0 - 1, 0), max(0, nzm - nzL))
                zbl = zlo0 + zdr[0] - L - 0.25                    # PP bottom + small margin
                zbh = zhi0 + zdr[1] - L + 0.5 * rho_max**2 / L + 0.25  # PP top: sphere lifts PP by rho^2/2L
                tile_sweep[t] = (xl, xh, yl, yh, zbl, zbh)
                c = np.array([(xl + xh) / 2, (yl + yh) / 2, (zbl + zbh) / 2])
                hw = np.array([(xh - xl) / 2, (yh - yl) / 2, (zbh - zbl) / 2])
                d = np.maximum(np.abs(apos - c) - hw, 0.0)
                m = (d * d).sum(axis=1) < r_b * r_b
                ids.extend(np.flatnonzero(m).tolist())
                offs.append(len(ids))
                nloc_max = max(nloc_max, offs[-1] - offs[-2])
        return dict(tile_desc=tile_desc, tile_kz=tile_kz,
                    tile_pix=tile_pix, tile_sweep=tile_sweep,
                    wg_atom_offsets=np.asarray(offs, np.int32),
                    wg_atom_ids=np.asarray(ids, np.int32) if ids else np.zeros(0, np.int32),
                    ntx=ntx, nty=nty, tx=tx, ty=ty, nzL=int(nzL),
                    nxL_max=int(nxL_max), nyL_max=int(nyL_max), nloc_max=int(nloc_max),
                    rho_max=float(rho_max))

    def _pme_tile_local_bytes(self, tiles):
        """Bytes the tile kernel actually allocates. One size for every workgroup:
        nloc_max and the mesh window are each the max over tiles, then multiplied.
        LATOMS = nloc*float4, LCOEFFS = nloc*n_modes floats, LMESH = nxL*nyL*nzL floats.
        """
        nloc = int(tiles['nloc_max'])
        nxL, nyL, nzL = int(tiles['nxL_max']), int(tiles['nyL_max']), int(tiles['nzL'])
        b_at, b_co, b_me = nloc * 16, nloc * self._pme_n_modes() * 4, nxL * nyL * nzL * 4
        desc = np.asarray(tiles['tile_desc'])
        per = desc[:, 2].astype(np.int64) * desc[:, 3].astype(np.int64) * nzL * 4
        return dict(atoms=b_at, coeffs=b_co, mesh=b_me, total=b_at + b_co + b_me,
                    nloc_max=nloc, nxL=nxL, nyL=nyL, nzL=nzL, mesh_max_tile=int(per.max()) if len(per) else 0)

    def _pme_tile_inbox_halo(self, params, tiles):
        """Split each WG atom list into three disjoint sets (same lists the kernel preloads).

        in-box:  center inside the pixel rectangle this workgroup owns
        margin:  center inside the swept box (pixel + tip drift + rho_max) but outside the pixels
                 — loaded for any r_b>0, so shrinking Rcut does not drop them
        halo:    center outside the swept box, included only because the r_b sphere reaches it
        """
        apos = np.asarray(params.atom_pos, np.float64)
        pix, sw = tiles['tile_pix'], tiles['tile_sweep']
        offs, ids = tiles['wg_atom_offsets'], tiles['wg_atom_ids']
        nWG = len(pix)
        n_in = np.zeros(nWG, np.int32)
        n_margin = np.zeros(nWG, np.int32)
        n_halo = np.zeros(nWG, np.int32)
        for t in range(nWG):
            sel = ids[int(offs[t]):int(offs[t + 1])]
            if len(sel) == 0:
                continue
            ap = apos[sel]
            xl, xh, yl, yh = pix[t]
            in_pix = (ap[:, 0] >= xl) & (ap[:, 0] <= xh) & (ap[:, 1] >= yl) & (ap[:, 1] <= yh)
            in_sw = (ap[:, 0] >= sw[t, 0]) & (ap[:, 0] <= sw[t, 1]) & (ap[:, 1] >= sw[t, 2]) & (ap[:, 1] <= sw[t, 3])
            n_in[t] = int(in_pix.sum())
            n_margin[t] = int((in_sw & ~in_pix).sum())
            n_halo[t] = int((~in_sw).sum())
        return n_in, n_margin, n_halo

    def _pme_scan_gpu(self, params, pts, nxy, nz, dtip, bAlloc, *, core_backend='auto',
                      workgroup_size=None, relax_mode='fire', qn_cap=0, qn_conv=1.0,
                      tile_xy=None, rho_max=1.0, nzL=5, rho_cap=None, fe0=False,
                      keep_host=True):
        """GPU PP relaxation via bucket or Local contact-PME kernels.
        relax_mode: 'fire' (default), 'qn' (quasi-Newton), 'sph' (sphere-constrained
        Newton — |dpos|=L enforced analytically, only the 2 soft lateral DOFs solved).
        qn/sph support optional two-pass: pass 1 caps at qn_cap iters; pixels with
        non-converged slices (iters<0 telemetry) are re-scanned in pass 2 with
        the full N_RELAX_STEP_MAX budget. qn_cap=0 (default) = single pass.
        qn_conv scales the |f|^2 convergence tolerance (default 1.0 = F2CONV)."""
        import time as _time
        backend = self._pme_select_core_backend(params, core_backend)
        wg = self._pme_workgroup_size(workgroup_size)
        nx_s, ny_s = nxy
        n_scan = nx_s * ny_s
        if tile_xy is None:
            dx = float(np.hypot(pts[ny_s, 0] - pts[0, 0], pts[ny_s, 1] - pts[0, 1])) if nx_s > 1 else 1.0
            dy = float(np.hypot(pts[1, 0] - pts[0, 0], pts[1, 1] - pts[0, 1])) if ny_s > 1 else 1.0
            tile_xy = compact_scan_tile(dx, dy)
        prof = getattr(self, 'verbosity', 0) > 1
        _tp = [('t0', _time.perf_counter())] if prof else []
        if bAlloc:
            self.realloc_scan_buffers(n_scan, nz)
        if prof: _tp.append(('realloc_scan', _time.perf_counter()))
        self._pme_upload_resident(params)
        if prof: _tp.append(('resident_upload', _time.perf_counter()))
        self.toGPU_(self.scan_pts_cl, pts)
        FEs_h = np.empty((n_scan * nz, 4), dtype=np.float32) if keep_host else None   # fully overwritten by fromGPU_ (or pass-2 lazy dl)
        tipC = self.tipC.copy(); tipC[3] = np.float32(dtip)
        na = params.na
        nx, ny, nz_m = params.mesh_shape
        nbuckets = int(params.bucket_nbx) * int(params.bucket_nby)
        mesh_meta = np.array([nx, ny, nz_m, 0], dtype=np.int32)
        mesh_origin_h = np.array([params.mesh_origin[0], params.mesh_origin[1],
                                  params.mesh_origin[2], params.mesh_h], dtype=np.float32)
        core_meta = np.array([na, params.bucket_nbx, params.bucket_nby, nbuckets], dtype=np.int32)
        x0, y0, _, _ = params.bucket_bounds
        core_bucket_meta = np.array([x0, y0, params.bucket_cell_size, params.core_d_span], dtype=np.float32)
        n_tele = n_scan * nz
        self.try_make_buffers({
            'cpm_scan_status': n_tele * 4, 'cpm_scan_min_r': n_tele * 4,
            'cpm_scan_offender': n_tele * 4, 'cpm_scan_overflow': n_tele * 4,
        }, suffix='_cl')
        if prof: _tp.append(('telemetry_alloc', _time.perf_counter()))
        self._fe0_meta = None
        if fe0 is not False and fe0 is not None and not (relax_mode == 'fire' and backend == 'local'):
            raise ValueError(f"fe0 output implemented only for relax_mode='fire' + core_backend='local' (got relax_mode={relax_mode!r}, backend={backend!r})")
        fe0_mask = 0
        if fe0 is not False and fe0 is not None:
            if nz > 32:
                raise ValueError(f'fe0 bitmask is int32 — nz={nz} > 32 not supported')
            izl = range(nz) if fe0 is True else np.asarray(list(fe0), dtype=np.int64).ravel()
            for iz in izl:
                if not (0 <= int(iz) < nz): raise ValueError(f'fe0 slice iz={int(iz)} outside [0,{nz})')
                fe0_mask |= 1 << int(iz)
        if relax_mode != 'fire' and backend not in ('local', 'tile'):
            raise ValueError(f"relax_mode='{relax_mode}' implemented only for core_backend='local'|'tile' (got '{backend}')")
        if backend == 'tile':
            if relax_mode != 'sph':
                raise ValueError(f"contact_pme tile backend supports relax_mode='sph' only (got '{relax_mode}')")
            if qn_cap > 0:
                raise ValueError("contact_pme tile backend is single-pass (qn_cap>0 unsupported); "
                                 "use core_backend='local' for two-pass")
        rho_cap = float(rho_max if rho_cap is None else rho_cap)
        gs = (self._roundup(n_scan, wg),)
        if backend == 'tile':
            tiles = self._pme_build_wg_tiles(params, pts, nx_s, ny_s, nz, dtip,
                                             tx=tile_xy[0], ty=tile_xy[1],
                                             rho_max=rho_max, nzL=nzL)
            n_tele = n_scan * nz
            self.try_make_buffers({
                'cpm_scan_iters': n_tele * 4, 'cpm_scan_esc': n_tele * 4,
                'cpm_scan_dbg': n_tele * 4,
                'cpm_tile_desc': tiles['tile_desc'].nbytes,
                'cpm_tile_kz': tiles['tile_kz'].nbytes,
                'cpm_wg_off': tiles['wg_atom_offsets'].nbytes,
                'cpm_wg_ids': max(tiles['wg_atom_ids'].nbytes, 4),
            }, suffix='_cl')
            self.toGPU_(self.cpm_tile_desc_cl, tiles['tile_desc'])
            self.toGPU_(self.cpm_tile_kz_cl, tiles['tile_kz'])
            self.toGPU_(self.cpm_wg_off_cl, tiles['wg_atom_offsets'])
            if len(tiles['wg_atom_ids']):
                self.toGPU_(self.cpm_wg_ids_cl, tiles['wg_atom_ids'])
            lmem_avail = int(self.ctx.devices[0].get_info(cl.device_info.LOCAL_MEM_SIZE))
            nmod = self._pme_n_modes()
            need = tiles['nloc_max'] * (16 + nmod * 4) + tiles['nxL_max'] * tiles['nyL_max'] * nzL * 4
            if need > lmem_avail:
                raise MemoryError(f"contact_pme tile: local mem {need} B > {lmem_avail} B "
                                  f"(nloc_max={tiles['nloc_max']}, tile={tiles['nxL_max']}x{tiles['nyL_max']}x{nzL}); "
                                  f"reduce tile_xy/rho_max")
            LATOMS = cl.LocalMemory(tiles['nloc_max'] * 16)
            LCOEFFS = cl.LocalMemory(tiles['nloc_max'] * nmod * 4)
            LMESH = cl.LocalMemory(tiles['nxL_max'] * tiles['nyL_max'] * nzL * 4)
            tile_meta = np.array([tiles['ntx'], int(nzL), 0, 0], dtype=np.int32)
            gs2 = (tiles['ntx'] * tiles['tx'], tiles['nty'] * tiles['ty'])
            rp1 = self.relax_pars.copy(); rp1[2] = np.float32(0); rp1[3] = np.float32(qn_conv)
            self.prg.relaxStrokesTiltedContactPMETileSph(
                self.queue, gs2, (tiles['tx'], tiles['ty']),
                self.cpm_mesh_cl, mesh_meta, mesh_origin_h,
                self.cpm_atoms_cl, self.cpm_core_coeffs_cl,
                self.cpm_buckets_cl, self.cpm_offsets_cl,
                core_meta, core_bucket_meta,
                self.cpm_scan_status_cl, self.cpm_scan_min_r_cl,
                self.cpm_scan_offender_cl, self.cpm_scan_overflow_cl,
                self.cpm_scan_iters_cl, self.cpm_scan_esc_cl, self.cpm_scan_dbg_cl,
                self.scan_pts_cl, self.scan_FEs_cl,
                self.tipA, self.tipB, tipC, self.stiffness,
                self.dpos0, rp1, self.surfFF,
                np.int32(nx_s), np.int32(ny_s), np.int32(nz),
                self.cpm_tile_desc_cl, self.cpm_tile_kz_cl,
                self.cpm_wg_off_cl, self.cpm_wg_ids_cl,
                tile_meta, np.float32(rho_cap), LATOMS, LCOEFFS, LMESH)
            self.last_pme_tiles = tiles
        elif backend == 'local':
            LATOMS = cl.LocalMemory(na * 16)
            LCOEFFS = cl.LocalMemory(na * self._pme_n_modes() * 4)
            if relax_mode in ('qn', 'sph'):
                qn_kname = {'qn': 'relaxStrokesTiltedContactPMELocalQN',
                            'sph': 'relaxStrokesTiltedContactPMELocalSph'}[relax_mode]
                if not hasattr(self.prg, qn_kname):
                    raise RuntimeError(f"relax_mode='{relax_mode}' requires kernel {qn_kname} (contact_surface.cl) — not compiled in")
                n_tele = n_scan * nz
                self.try_make_buffers({'cpm_scan_iters': n_tele * 4}, suffix='_cl')
                rp1 = self.relax_pars.copy(); rp1[2] = np.float32(qn_cap); rp1[3] = np.float32(qn_conv)  # cap | conv-tol scale
                if qn_cap > 0:          # two-pass machinery (iz_start / pix_map / out_pp)
                    self.try_make_buffers({'cpm_izstart': n_scan * 4, 'cpm_pixmap': n_scan * 4}, suffix='_cl')
                    self.toGPU_(self.cpm_izstart_cl, np.zeros(n_scan, np.int32))
                    self.toGPU_(self.cpm_pixmap_cl, np.arange(n_scan, dtype=np.int32))
                    iz1_b, pm1_b, pp_b = self.cpm_izstart_cl, self.cpm_pixmap_cl, self.scan_disps_cl
                else:
                    iz1_b = pm1_b = pp_b = None                          # NULL -> single-pass, no pp writes
                getattr(self.prg, qn_kname)(
                    self.queue, gs, (wg,),
                    self.cpm_mesh_cl, mesh_meta, mesh_origin_h,
                    self.cpm_atoms_cl, self.cpm_core_coeffs_cl,
                    core_meta, core_bucket_meta,
                    self.cpm_scan_status_cl, self.cpm_scan_min_r_cl,
                    self.cpm_scan_offender_cl, self.cpm_scan_overflow_cl,
                    self.cpm_scan_iters_cl, pp_b,                          # out_pp <- scan_disps (per-slice PP pos)
                    self.scan_pts_cl, self.scan_FEs_cl,
                    self.tipA, self.tipB, tipC, self.stiffness,
                    self.dpos0, rp1, self.surfFF,
                    np.int32(n_scan), np.int32(nz),
                    iz1_b, pm1_b,
                    LATOMS, LCOEFFS)
            elif relax_mode == 'fire':
                Qs = np.asarray(self.tipQs, np.float32).reshape(4)
                QZs = np.asarray(self.tipQZs, np.float32).reshape(4)
                LQ = cl.LocalMemory(na * 4)
                if fe0 is not False and fe0 is not None:
                    self.try_make_buffers({'cpm_scan_fe0': n_scan * nz * 16}, suffix='_cl')   # float4 per (iz,gid), iz-major planes
                    fe0_b = self.cpm_scan_fe0_cl
                    self._fe0_meta = (int(n_scan), int(nz), int(nx_s), int(ny_s), int(fe0_mask))
                else:
                    fe0_b = None
                self.prg.relaxStrokesTiltedContactPMELocal(
                    self.queue, gs, (wg,),
                    self.cpm_mesh_cl, mesh_meta, mesh_origin_h,
                    self.cpm_atoms_cl, self.cpm_core_coeffs_cl,
                    core_meta, core_bucket_meta,
                    self.cpm_scan_status_cl, self.cpm_scan_min_r_cl,
                    self.cpm_scan_offender_cl, self.cpm_scan_overflow_cl,
                    self.scan_pts_cl, self.scan_FEs_cl, self.scan_disps_cl, fe0_b, np.int32(fe0_mask),
                    self.tipA, self.tipB, tipC, self.stiffness,
                    self.dpos0, self.relax_pars, self.surfFF,
                    np.int32(n_scan), np.int32(nz),
                    self.cpm_q_cl, Qs, QZs, LATOMS, LCOEFFS, LQ)
            else:
                raise ValueError(f"relax_mode must be 'fire', 'qn' or 'sph', got {relax_mode!r}")
        else:
            self.prg.relaxStrokesTiltedContactPME(
                self.queue, gs, (1,),
                self.cpm_mesh_cl, mesh_meta, mesh_origin_h,
                self.cpm_atoms_cl, self.cpm_core_coeffs_cl,
                self.cpm_buckets_cl, self.cpm_offsets_cl,
                core_meta, core_bucket_meta,
                self.cpm_scan_status_cl, self.cpm_scan_min_r_cl,
                self.cpm_scan_offender_cl, self.cpm_scan_overflow_cl,
                self.scan_pts_cl, self.scan_FEs_cl,
                self.tipA, self.tipB, tipC, self.stiffness,
                self.dpos0, self.relax_pars, self.surfFF, np.int32(nz))
        if prof:
            self.queue.finish(); _tp.append(('kernel_exec', _time.perf_counter()))
        if keep_host:
            self.fromGPU_(self.scan_FEs_cl, FEs_h)
            if relax_mode == 'fire' and backend == 'local':
                PPs_h = np.empty((n_scan * nz, 4), np.float32)
                self.fromGPU_(self.scan_disps_cl, PPs_h)
                self.last_pp = PPs_h.reshape(nx_s, ny_s, nz, 4)
        else:
            self.last_pp = None                 # device buffers only; download_fe0 unaffected
        if prof: _tp.append(('FEs_download_29MB', _time.perf_counter()))
        # Telemetry: download status only; pull detail buffers only on failure (fail-loud).
        status_z = np.empty(n_tele, dtype=np.int32)
        cl.enqueue_copy(self.queue, status_z, self.cpm_scan_status_cl)
        self.last_scan_status = status_z.reshape(nx_s, ny_s, nz)
        if relax_mode in ('qn', 'sph'):                          # iteration telemetry (diagnostics)
            iters_z = np.empty(n_tele, dtype=np.int32)
            cl.enqueue_copy(self.queue, iters_z, self.cpm_scan_iters_cl)
            self.last_relax_iters = iters_z.reshape(nx_s, ny_s, nz)
            if backend == 'tile':
                esc = np.empty(n_tele, dtype=np.int32)
                cl.enqueue_copy(self.queue, esc, self.cpm_scan_esc_cl)
                self.last_pme_esc = esc.reshape(nx_s, ny_s, nz)
                nclamp = np.empty(n_tele, dtype=np.int32)
                cl.enqueue_copy(self.queue, nclamp, self.cpm_scan_dbg_cl)
                self.last_pme_nclamp = nclamp.reshape(nx_s, ny_s, nz)
                if getattr(self, 'verbosity', 0) > 0:
                    print(f'  tile: escapes={int(esc.sum())} evals '
                          f'pixels={int((esc > 0).any(axis=2).sum())}/{n_scan} '
                          f'clamps={int(nclamp.sum())}', flush=True)
        self.queue.finish()
        if prof: _tp.append(('telemetry_dl+finish', _time.perf_counter()))
        if relax_mode in ('qn', 'sph') and qn_cap > 0:
            # pass 2: re-scan pixel columns whose slices hit the pass-1 cap
            # unconverged (iters<0). SIMT: pass-1 warps pay only ~cap iters.
            hard_px = np.where((self.last_relax_iters.reshape(n_scan, nz) < 0).any(axis=1))[0]
            self.last_relax_hard = (self.last_relax_iters.reshape(n_scan, nz) < 0).any(axis=1).reshape(nx_s, ny_s)
            self.last_relax_flagz = (self.last_relax_iters.reshape(n_scan, nz) < 0).sum(axis=0)  # per-slice flag count (pre-merge)
            if len(hard_px):
                if FEs_h is None:                                   # keep_host=False: pass-2 merge needs host copy — download on demand
                    FEs_h = np.empty((n_scan * nz, 4), dtype=np.float32)
                    self.fromGPU_(self.scan_FEs_cl, FEs_h)
                n2 = len(hard_px)
                flag2d = self.last_relax_iters.reshape(n_scan, nz) < 0
                iz0 = np.argmax(flag2d[hard_px], axis=1).astype(np.int32)   # first flagged slice / pixel
                pts2 = np.ascontiguousarray(pts[hard_px])
                mf = cl.mem_flags
                pts2_cl = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=pts2)
                iz2_cl = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=iz0)
                pm2_cl = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=hard_px.astype(np.int32))
                nt2 = n2 * nz
                fe2_cl = cl.Buffer(self.ctx, mf.READ_WRITE, size=nt2 * 16)
                st2_cl = cl.Buffer(self.ctx, mf.READ_WRITE, size=nt2 * 4)
                mr2_cl = cl.Buffer(self.ctx, mf.READ_WRITE, size=nt2 * 4)
                of2_cl = cl.Buffer(self.ctx, mf.READ_WRITE, size=nt2 * 4)
                ov2_cl = cl.Buffer(self.ctx, mf.READ_WRITE, size=nt2 * 4)
                it2_cl = cl.Buffer(self.ctx, mf.READ_WRITE, size=nt2 * 4)
                rp2 = self.relax_pars.copy(); rp2[2] = np.float32(0); rp2[3] = np.float32(qn_conv)  # full budget, same tol
                gs2 = (self._roundup(n2, wg),)
                getattr(self.prg, qn_kname)(
                    self.queue, gs2, (wg,),
                    self.cpm_mesh_cl, mesh_meta, mesh_origin_h,
                    self.cpm_atoms_cl, self.cpm_core_coeffs_cl,
                    core_meta, core_bucket_meta,
                    st2_cl, mr2_cl, of2_cl, ov2_cl, it2_cl, self.scan_disps_cl,
                    pts2_cl, fe2_cl,
                    self.tipA, self.tipB, tipC, self.stiffness,
                    self.dpos0, rp2, self.surfFF,
                    np.int32(n2), np.int32(nz), iz2_cl, pm2_cl, LATOMS, LCOEFFS)
                fe2 = np.empty((nt2, 4), np.float32); it2 = np.empty(nt2, np.int32); st2 = np.empty(nt2, np.int32)
                cl.enqueue_copy(self.queue, fe2, fe2_cl)
                cl.enqueue_copy(self.queue, it2, it2_cl)
                cl.enqueue_copy(self.queue, st2, st2_cl)
                self.queue.finish()
                # merge only the re-scanned slices iz>=iz0 (slices below kept from pass 1)
                slc = np.arange(nz)[None, :] >= iz0[:, None]
                FEv = FEs_h.reshape(n_scan, nz, 4)
                tmp = FEv[hard_px].copy(); tmp[slc] = fe2.reshape(n2, nz, 4)[slc]; FEv[hard_px] = tmp
                sv = status_z.reshape(n_scan, nz)
                tmp = sv[hard_px].copy(); tmp[slc] = st2.reshape(n2, nz)[slc]; sv[hard_px] = tmp
                iv = self.last_relax_iters.reshape(n_scan, nz)
                tmp = iv[hard_px].copy(); tmp[slc] = it2.reshape(n2, nz)[slc]; iv[hard_px] = tmp
                self.toGPU_(self.scan_FEs_cl, FEs_h)                    # device copy now reflects pass-2
                if getattr(self, 'verbosity', 0) > 0:
                    print(f'  qn pass2: {n2}/{n_scan} hard pixels, iz0 median={np.median(iz0):.0f} (slices re-done only iz>=iz0)', flush=True)
        if prof: _tp.append(('pass2', _time.perf_counter()))
        if np.any(status_z):
            min_r_z = np.empty(n_tele, dtype=np.float32)
            offender_z = np.empty(n_tele, dtype=np.int32)
            overflow_z = np.empty(n_tele, dtype=np.int32)
            cl.enqueue_copy(self.queue, min_r_z, self.cpm_scan_min_r_cl)
            cl.enqueue_copy(self.queue, offender_z, self.cpm_scan_offender_cl)
            cl.enqueue_copy(self.queue, overflow_z, self.cpm_scan_overflow_cl)
            self.queue.finish()
            status = np.bitwise_or.reduce(status_z.reshape(n_scan, nz), axis=1)
            min_r = np.min(min_r_z.reshape(n_scan, nz), axis=1)
            iz_min = np.argmin(min_r_z.reshape(n_scan, nz), axis=1)
            offender = offender_z.reshape(n_scan, nz)[np.arange(n_scan), iz_min]
            overflow = np.max(overflow_z.reshape(n_scan, nz), axis=1)
        else:
            status = np.zeros(n_scan, dtype=np.int32)
            min_r = offender = overflow = None
        FEs = FEs_h.reshape(nx_s, ny_s, nz, 4) if keep_host else None
        scan_pts_xy = pts[:, :3].reshape(nx_s, ny_s, 3)
        self._pme_postflight_status(status, scan_pts_xy.reshape(-1, 3), min_r=min_r, offender=offender, overflow=overflow)
        if keep_host and not np.isfinite(FEs).all():
            bad = np.argwhere(~np.isfinite(FEs).all(axis=-1))
            worst = tuple(bad[0]) if len(bad) else None
            raise RuntimeError(f"contact_pme GPU scan: non-finite FEs at {len(bad)} pixels, worst={worst}")
        if prof:
            _tp.append(('end', _time.perf_counter()))
            tot = (_tp[-1][1] - _tp[0][1]) * 1e3
            segs = '  '.join(f'{b}={(c-a)*1e3:.1f}' for (_, a), (b, c) in zip(_tp, _tp[1:]))
            print(f'  scan_prof[{relax_mode}] total={tot:.1f}ms: {segs}', flush=True)
        return FEs

    def _pme_scan_python(self, params, pts, nxy, nz, dtip):
        """Python fallback PP relaxation scan (CPU, slow — for parity testing only).

        Simple damped relaxation: at each z step, relax the probe position laterally
        against F = -∇E from eval_contact_pme. This is NOT the full FIRE/PPM kernel;
        it produces finite FEs for shape/correctness checks when GPU kernels absent.
        """
        nx_s, ny_s = nxy
        n_scan = nx_s * ny_s
        # Tip apex starts at scan_p0; dpos0[2] = -bond_length, dpos0[3] = bond_length
        bond_length = float(self.dpos0[3])
        K_LAT = float(abs(self.stiffness[0]))
        K_RAD = float(abs(self.stiffness[3]))
        damp = float(self.relax_pars[0])
        n_relax = 50
        FEs = np.zeros((nx_s, ny_s, nz, 4), dtype=np.float32)
        print(f"  Python PME scan: n_scan={n_scan} nz={nz} bond={bond_length} K_LAT={K_LAT} K_RAD={K_RAD} n_relax={n_relax}")
        for iz in range(nz):
            z_offset = iz * dtip  # dtip < 0 → approaching
            if iz % max(1, nz // 10) == 0:
                print(f"    iz={iz}/{nz} z_offset={z_offset:.3f}", flush=True)
            # Probe apex positions for this z step
            apex = pts[:, :3].copy()
            apex[:, 2] += z_offset
            # PP displacement (lateral relaxation): start at apex + dpos0[:3]
            disp = np.zeros((n_scan, 3), dtype=np.float64)
            disp[:, 2] = float(self.dpos0[2])  # -bond_length
            vel = np.zeros((n_scan, 3), dtype=np.float64)
            for _ in range(n_relax):
                pp_pos = apex + disp
                E, F = self.eval_contact_pme(pp_pos, params, use_gpu=False)
                # Spring force: -K_LAT * disp_xy - K_RAD * (disp_z - dpos0_z_target)
                # dpos0 = [0,0,-bond_length, bond_length]; target disp_z = -bond_length
                F_spring = np.zeros_like(F)
                F_spring[:, 0] = -K_LAT * disp[:, 0]
                F_spring[:, 1] = -K_LAT * disp[:, 1]
                F_spring[:, 2] = -K_RAD * (disp[:, 2] - float(self.dpos0[2]))
                F_total = F + F_spring
                # Damped velocity update
                vel = damp * vel - F_total * 0.01
                disp += vel * 0.1
            # Final E, F at relaxed position
            pp_pos = apex + disp
            E, F = self.eval_contact_pme(pp_pos, params, use_gpu=False)
            for k in range(n_scan):
                ix, iy = k % nx_s, k // nx_s
                FEs[ix, iy, iz, 0] = F[k, 0]
                FEs[ix, iy, iz, 1] = F[k, 1]
                FEs[ix, iy, iz, 2] = F[k, 2]
                FEs[ix, iy, iz, 3] = E[k]
        # Postflight: finiteness
        if not np.isfinite(FEs).all():
            bad = np.argwhere(~np.isfinite(FEs).all(axis=-1))
            worst = tuple(bad[0]) if len(bad) else None
            raise RuntimeError(f"contact_pme Python scan: non-finite FEs at {len(bad)} pixels, worst={worst}")
        return FEs

    def get_raw_FE_pic(self, nxy=(60, 60), nz=21, dtip=-0.2, scan_p0=None, scan_da=None, scan_db=None, bAlloc=True):
        """Sample PIC field without PP relaxation."""
        assert self.pic is not None, "call fit_pic_contact_surface() first"
        nx_s, ny_s = nxy
        n_scan = nx_s * ny_s
        if scan_p0 is None:
            scan_p0, scan_da, scan_db = self._scan_grid_auto(nxy)
        print(f"AFMulator.get_raw_FE_pic: nxy={nxy} nz={nz} dtip={dtip}")
        pts = np.zeros((n_scan, 4), dtype=np.float32)
        k = 0
        for ix in range(nx_s):
            for iy in range(ny_s):
                pts[k, :3] = scan_p0 + scan_da * ix + scan_db * iy
                k += 1
        if bAlloc:
            self.realloc_scan_buffers(n_scan, nz)
        self.toGPU_(self.scan_pts_cl, pts)
        FEs_h = np.zeros((n_scan * nz, 4), dtype=np.float32)
        dTip = np.array([0., 0., dtip, 0.], dtype=np.float32)
        gs = (self._roundup(n_scan, 1),)
        self.prg.getFEinStrokesTiltedPIC(self.queue, gs, (1,), self.cs_pic_atoms_cl, self.cs_pic_coeffs_cl, self.cs_pic_buckets_cl, self.cs_pic_offsets_cl, self.cs_pic_meta, self.cs_pic_bmeta, np.float32(self.pic.m_start), self.scan_pts_cl, self.scan_FEs_cl, self.tipA, self.tipB, self.tipC, dTip, self.dpos0, np.int32(nz))
        self.queue.finish()
        self.fromGPU_(self.scan_FEs_cl, FEs_h)
        FEs = FEs_h.reshape(nx_s, ny_s, nz, 4)
        print(f"AFMulator.get_raw_FE_pic: done FEs.shape={FEs.shape}")
        return FEs, pts[:, :3].reshape(nx_s, ny_s, 3)

    # ── direct Morse+Coulomb PP-AFM (DifferentiableAFM_ParallelPlan, Wave 1) ──
    # Backend='morse_direct': evaluates the uncapped Morse+Coulomb pair law
    # directly during PP relaxation (no interpolated grid). Aperiodic, nAtoms<=128.
    # Reuses scan_pts_cl / scan_FEs_cl; scan_disps_cl holds PP telemetry for this
    # backend (same (n_scan*nz,4) float32 layout/lifetime — no new buffer added).
    # See kernels/AFM.cl::relaxStrokesTiltedMorseDirect for the frozen contract.

    def run_scan_morse_direct(self, nxy=(50,50), nz=60, dtip=-0.1,
                              scan_p0=None, scan_da=None, scan_db=None,
                              *, workgroup_size=64, bAlloc=True, return_pp=True):
        """
        Direct Morse+Coulomb PP-AFM scan (aperiodic, no grid).

        Evaluates the uncapped getMorse + getCoulombAFM pair law directly during
        FIRE relaxation, one work-item per scan lane, with all atoms preloaded
        once into local memory. Returns sample FEs, the explicit scan raster
        (for VJP reconstruction), and PP telemetry.

        Args:
            nxy: (nx, ny) scan lattice sizes (positive ints).
            nz:  number of z slices (positive int).
            dtip: per-z tip step [Å]; MUST be <0 for the MVP (approach downward).
            scan_p0: (3,) scan origin [Å, world] — MANDATORY (no bbox auto-derive).
            scan_da: (3,) scan a-axis step [Å] — MANDATORY.
            scan_db: (3,) scan b-axis step [Å] — MANDATORY.
            workgroup_size: OpenCL local size (positive int; 32/64/128 typical).
            bAlloc: (re)allocate persistent scan buffers if True.
            return_pp: if True, return PPs telemetry; else return (FEs, points_xyz).

        Returns:
            FEs:       (nx, ny, nz, 4) float32, kernel stroke order, iz=0 = highest
                       tip position (no z flip). Channels (Fx,Fy,Fz,E) are SAMPLE FE
                       after force rotation, uncapped.
            points_xyz:(nx, ny, 3) float32 — scan start positions (iz=0). Pass back
                       to vjp_scan_morse_direct() to reconstruct per-z support.
            PPs:       (nx, ny, nz, 4) float32 — only if return_pp=True.
                       .xyz = final world PP position; .w = +iter on convergence,
                       -iter on non-convergence/nonfinite.

        Raises:
            AssertionError/ValueError on any contract violation (nAtoms out of
            range, missing scan geometry, dtip>=0, non-Morse mode, stale state).
            RuntimeError on any non-converged or nonfinite PP state, reporting the
            first failing (ix,iy,iz) and diagnostic values. No silent fallback.
        """
        # ---- fail-loud input contract (G0) ----
        assert self.use_morse, "run_scan_morse_direct requires use_morse=True (call AFMulator(use_morse=True))"
        assert self.atoms_arr is not None and self.cLJs_arr is not None, "run_scan_morse_direct: call assign_params() first"
        nAtoms = int(len(self.atoms_arr))
        if not (1 <= nAtoms <= 128):
            raise ValueError(f"run_scan_morse_direct: nAtoms={nAtoms} out of range [1,128]; limit is 128 (no silent grid fallback)")
        assert self.atoms_arr.shape == (nAtoms, 4) and self.atoms_arr.dtype == np.float32, \
            f"atoms_arr must be (nAtoms,4) float32, got {self.atoms_arr.shape} {self.atoms_arr.dtype}"
        assert self.cLJs_arr.shape == (nAtoms, 4) and self.cLJs_arr.dtype == np.float32, \
            f"cLJs_arr (Morse) must be (nAtoms,4) float32, got {self.cLJs_arr.shape} {self.cLJs_arr.dtype}"
        # scan geometry: mandatory explicit three-vectors
        if scan_p0 is None or scan_da is None or scan_db is None:
            raise ValueError("run_scan_morse_direct: scan_p0, scan_da, scan_db are MANDATORY (no bbox auto-derive during fitting)")
        scan_p0 = np.asarray(scan_p0, dtype=np.float32).reshape(3)
        scan_da = np.asarray(scan_da, dtype=np.float32).reshape(3)
        scan_db = np.asarray(scan_db, dtype=np.float32).reshape(3)
        assert np.isfinite(scan_p0).all() and np.isfinite(scan_da).all() and np.isfinite(scan_db).all(), \
            "run_scan_morse_direct: scan_p0/da/db must be finite"
        # dtip<0 for the MVP (downward approach)
        if not (float(dtip) < 0.0):
            raise ValueError(f"run_scan_morse_direct: dtip must be <0 for the MVP, got dtip={dtip}")
        # lattice sizes
        try:
            nx_s, ny_s = (int(nxy[0]), int(nxy[1]))
        except Exception as e:
            raise ValueError(f"run_scan_morse_direct: nxy must be a 2-tuple of positive ints, got {nxy!r}") from e
        nz = int(nz)
        assert nx_s > 0 and ny_s > 0 and nz > 0, f"run_scan_morse_direct: nx,ny,nz must be positive, got {nxy} nz={nz}"
        workgroup_size = int(workgroup_size)
        assert workgroup_size > 0, f"run_scan_morse_direct: workgroup_size must be positive, got {workgroup_size}"
        n_scan = nx_s * ny_s

        print(f"AFMulator.run_scan_morse_direct: nAtoms={nAtoms} nxy=({nx_s},{ny_s}) nz={nz} dtip={dtip} wg={workgroup_size}")
        print(f"  scan_p0={scan_p0}  da={scan_da}  db={scan_db}")

        # ---- build scan-points raster (ix outer, iy inner) — matches run_scan ----
        pts = np.zeros((n_scan, 4), dtype=np.float32)
        k = 0
        for ix in range(nx_s):
            for iy in range(ny_s):
                pts[k, :3] = scan_p0 + scan_da * ix + scan_db * iy
                k += 1

        # ---- buffer size guards ----
        FEs_bytes = n_scan * nz * 4 * 4
        if FEs_bytes > self._max_alloc:
            raise MemoryError(f"run_scan_morse_direct: FEs buffer needs {FEs_bytes} bytes ({_bytes_to_gb(FEs_bytes):.3f} GB) > device max_alloc {_bytes_to_gb(self._max_alloc):.3f} GB")
        # local memory: LATOMS + LCMS, each nAtoms*16 bytes (dynamic __local args)
        local_bytes = 2 * nAtoms * 16
        max_local = self.ctx.devices[0].get_info(cl.device_info.LOCAL_MEM_SIZE)
        if local_bytes > max_local:
            raise MemoryError(f"run_scan_morse_direct: local mem {local_bytes} B > device LOCAL_MEM_SIZE {max_local} B for nAtoms={nAtoms}")

        # ---- (re)allocate persistent buffers and upload atom/Morse data ----
        if bAlloc:
            self.realloc_forcefield_buffers(nAtoms)
            self.realloc_scan_buffers(n_scan, nz)
        # morse_direct does NOT use img_FF; upload atoms/cMs directly (no grid needed)
        self.toGPU_(self.atoms_cl, self.atoms_arr)
        self.toGPU_(self.cLJs_cl,  self.cLJs_arr)
        self.toGPU_(self.scan_pts_cl, pts)

        # ---- launch relaxStrokesTiltedMorseDirect ----
        # Padded nScan launch so all padded lanes participate in preload+barrier.
        # scan_disps_cl is reused as the PPs telemetry buffer (same (n_scan*nz,4) layout).
        tipC = self.tipC.copy(); tipC[3] = np.float32(dtip)
        gs = (self._roundup(n_scan, workgroup_size),)
        ls = (workgroup_size,)
        LATOMS = cl.LocalMemory(nAtoms * 16)
        LCMS   = cl.LocalMemory(nAtoms * 16)
        self.prg.relaxStrokesTiltedMorseDirect(
            self.queue, gs, ls,
            np.int32(nAtoms), self.atoms_cl, self.cLJs_cl,
            self.scan_pts_cl, self.scan_FEs_cl, self.scan_disps_cl,
            self.tipA, self.tipB, tipC, self.stiffness, self.dpos0,
            self.relax_pars, self.surfFF, self.tipQs, self.tipQZs,
            np.int32(n_scan), np.int32(nz), LATOMS, LCMS
        )
        self.queue.finish()

        # ---- download FEs and PPs ----
        FEs_h = np.zeros((n_scan * nz, 4), dtype=np.float32)
        PPs_h = np.zeros((n_scan * nz, 4), dtype=np.float32)
        self.fromGPU_(self.scan_FEs_cl, FEs_h)
        self.fromGPU_(self.scan_disps_cl, PPs_h)
        self.queue.finish()
        FEs = FEs_h.reshape(nx_s, ny_s, nz, 4)
        PPs = PPs_h.reshape(nx_s, ny_s, nz, 4)
        points_xyz = pts[:, :3].reshape(nx_s, ny_s, 3)

        # ---- fail-loud PP telemetry check (G2) ----
        # .w = +iter on convergence; -iter on non-convergence/nonfinite.
        # Host raises on any negative/nonfinite entry and reports first (ix,iy,iz).
        finite_mask = np.isfinite(PPs).all(axis=-1)  # (nx,ny,nz)
        neg_mask = PPs[..., 3] < 0.0
        bad_mask = (~finite_mask) | neg_mask
        if bad_mask.any():
            ix, iy, iz = np.unravel_index(np.argmax(bad_mask), bad_mask.shape)
            pp = PPs[ix, iy, iz]
            iters = int(abs(pp[3]))
            reason = "nonfinite" if not finite_mask[ix, iy, iz] else f"non-converged (iters={iters})"
            raise RuntimeError(
                f"run_scan_morse_direct: PP telemetry failed at (ix={ix},iy={iy},iz={iz}): "
                f"{reason}  PP.xyz=({pp[0]:.6f},{pp[1]:.6f},{pp[2]:.6f}) PP.w={pp[3]:.1f}  "
                f"FE=({FEs[ix,iy,iz,0]:.6f},{FEs[ix,iy,iz,1]:.6f},{FEs[ix,iy,iz,2]:.6f},{FEs[ix,iy,iz,3]:.6f})"
            )
        # report iteration stats (telemetry, not a gate)
        iters_all = PPs[..., 3].astype(np.int64)
        print(f"AFMulator.run_scan_morse_direct: converged all {n_scan*nz} states; "
              f"iters min={iters_all.min()} max={iters_all.max()} mean={iters_all.mean():.1f}")
        print(f"AFMulator.run_scan_morse_direct: done FEs.shape={FEs.shape} PPs.shape={PPs.shape}")

        # ---- record forward-generation state for VJP stale-state guard ----
        # vjp_scan_morse_direct compares its inputs/current self state against this
        # snapshot and raises if anything changed between forward and VJP (contract:
        # "validates that PPs, atom/Morse buffers, tip settings, and scan geometry
        # belong to the same forward generation. It raises on a stale or mismatched
        # forward state.").  Cheap content hashes (nAtoms<=128 -> <=2 KB) detect
        # silent atom/parameter mutation.
        self._morse_direct_fwd_state = {
            'nAtoms': nAtoms, 'nx': nx_s, 'ny': ny_s, 'nz': nz, 'dtip': float(dtip),
            'scan_p0': scan_p0.copy(), 'scan_da': scan_da.copy(), 'scan_db': scan_db.copy(),
            'atoms_hash': hash(self.atoms_arr.tobytes()),
            'cLJs_hash':  hash(self.cLJs_arr.tobytes()),
            'tipA': self.tipA.copy(), 'tipB': self.tipB.copy(),
            'stiffness': self.stiffness.copy(), 'dpos0': self.dpos0.copy(),
            'tipQs': self.tipQs.copy(), 'tipQZs': self.tipQZs.copy(),
            'surfFF': self.surfFF.copy(),
        }

        if return_pp:
            return FEs, points_xyz, PPs
        return FEs, points_xyz

    # ── direct Morse+Coulomb VJP (DifferentiableAFM_ParallelPlan, Wave 2) ──────
    # Implicit-equilibrium VJP: given converged PPs + upstream dL/dFEs, solve the
    # 3×3 adjoint system per state and reduce per-atom partials into (nAtoms,6).
    # Three kernel passes: morseDirectStateAdjoint → morseDirectParamPartials →
    # reduceMorseDirectParamPartials.  See kernels/AFM.cl for the frozen contract.

    def vjp_scan_morse_direct(self, PPs, points_xyz, dtip, dL_dFEs,
                              *, workgroup_size=64, bAlloc=True):
        """
        Implicit-equilibrium VJP for the direct Morse+Coulomb PP-AFM backend.

        Given the converged PP telemetry (from run_scan_morse_direct), the scan
        raster, and an upstream derivative dL/dFEs, compute the VJP
        dL/d(theta) with respect to per-atom (x,y,z,R0,E0,Q).

        Args:
            PPs:          (nx, ny, nz, 4) float32 — converged PP telemetry from
                          run_scan_morse_direct.  .xyz = final world PP position;
                          .w = +iter (must be >0, i.e. converged).
            points_xyz:   (nx, ny, 3) float32 — scan start positions (iz=0).
                          Must match the forward-returned array.
            dtip:         float < 0 — per-z tip step [Å] (same as forward).
            dL_dFEs:      (nx, ny, nz, 4) float32 — upstream gradient w.r.t. FEs.
            workgroup_size: OpenCL local size for the adjoint + reduction passes.
            bAlloc:       (re)allocate VJP persistent buffers if True.

        Returns:
            grad_theta:   (nAtoms, 6) float64 — per-atom (dx,dy,dz,dR0,dE0,dQ).
            diagnostics:  dict with keys:
                          'residual_norms'   (nx,ny,nz) float64,
                          'lambda_mins'      (nx,ny,nz) float64,
                          'condition_estimates' (nx,ny,nz) float64,
                          'status_codes'     (nx,ny,nz) int.

        Raises:
            AssertionError/ValueError on any contract violation.
            RuntimeError if any adjoint state fails (status_code != 0), reporting
            the first failing (ix,iy,iz) and diagnostic values.
        """
        # ---- fail-loud input validation (G0) ----
        assert self.use_morse, "vjp_scan_morse_direct requires use_morse=True"
        assert self.atoms_arr is not None and self.cLJs_arr is not None, \
            "vjp_scan_morse_direct: call assign_params() first"
        nAtoms = int(len(self.atoms_arr))
        if not (1 <= nAtoms <= 128):
            raise ValueError(f"vjp_scan_morse_direct: nAtoms={nAtoms} out of range [1,128]")
        PPs = np.asarray(PPs)
        points_xyz = np.asarray(points_xyz)
        dL_dFEs = np.asarray(dL_dFEs)
        if PPs.ndim != 4 or PPs.shape[3] != 4:
            raise ValueError(f"vjp_scan_morse_direct: PPs must be (nx,ny,nz,4), got {PPs.shape}")
        if PPs.dtype != np.float32:
            raise ValueError(f"vjp_scan_morse_direct: PPs must be float32, got {PPs.dtype}")
        if points_xyz.ndim != 3 or points_xyz.shape[2] != 3:
            raise ValueError(f"vjp_scan_morse_direct: points_xyz must be (nx,ny,3), got {points_xyz.shape}")
        if points_xyz.dtype != np.float32:
            raise ValueError(f"vjp_scan_morse_direct: points_xyz must be float32, got {points_xyz.dtype}")
        if dL_dFEs.shape != PPs.shape:
            raise ValueError(f"vjp_scan_morse_direct: dL_dFEs shape {dL_dFEs.shape} != PPs shape {PPs.shape}")
        if dL_dFEs.dtype != np.float32:
            raise ValueError(f"vjp_scan_morse_direct: dL_dFEs must be float32, got {dL_dFEs.dtype}")
        nx, ny, nz = PPs.shape[:3]
        if points_xyz.shape[:2] != (nx, ny):
            raise ValueError(f"vjp_scan_morse_direct: points_xyz ({points_xyz.shape[:2]}) != PPs ({nx},{ny})")
        if not np.isfinite(PPs).all():
            raise ValueError("vjp_scan_morse_direct: PPs contains nonfinite values")
        if not np.isfinite(dL_dFEs).all():
            raise ValueError("vjp_scan_morse_direct: dL_dFEs contains nonfinite values")
        if (PPs[..., 3] <= 0.0).any():
            bad = np.argmax(PPs[..., 3] <= 0.0)
            ix, iy, iz = np.unravel_index(bad, (nx, ny, nz))
            raise ValueError(
                f"vjp_scan_morse_direct: PPs[{ix},{iy},{iz}].w={PPs[ix,iy,iz,3]:.1f} <= 0 "
                f"(non-converged); VJP requires all converged states")
        dtip = float(dtip)
        if dtip >= 0.0:
            raise ValueError(f"vjp_scan_morse_direct: dtip must be <0, got dtip={dtip}")
        workgroup_size = int(workgroup_size)
        assert workgroup_size > 0, f"vjp_scan_morse_direct: workgroup_size must be positive, got {workgroup_size}"
        n_scan = nx * ny
        n_state = n_scan * nz
        n_sa = n_scan * nAtoms
        print(f"AFMulator.vjp_scan_morse_direct: nAtoms={nAtoms} nxy=({nx},{ny}) nz={nz} dtip={dtip} wg={workgroup_size}")

        # ---- stale-forward-state guard (contract: "raises on a stale or mismatched
        # forward state") ----  Compares the current self state against the snapshot
        # recorded by the most recent run_scan_morse_direct.  Detects: missing
        # forward, atom/Morse mutation, tip/stiffness/scan-geometry change, nAtoms
        # mismatch, dtip mismatch.  Cheap content hashes (nAtoms<=128 -> <=2 KB).
        fwd = getattr(self, '_morse_direct_fwd_state', None)
        if fwd is None:
            raise RuntimeError("vjp_scan_morse_direct: no prior run_scan_morse_direct forward state recorded "
                               "(call run_scan_morse_direct first); cannot validate VJP inputs")
        mismatches = []
        if fwd['nAtoms'] != nAtoms:
            mismatches.append(f"nAtoms fwd={fwd['nAtoms']} vs vjp={nAtoms}")
        if fwd['nx'] != nx or fwd['ny'] != ny or fwd['nz'] != nz:
            mismatches.append(f"scan shape fwd=({fwd['nx']},{fwd['ny']},{fwd['nz']}) vs vjp=({nx},{ny},{nz})")
        if abs(fwd['dtip'] - dtip) > 1e-12:
            mismatches.append(f"dtip fwd={fwd['dtip']!r} vs vjp={dtip!r}")
        # scan geometry: the VJP does not receive scan_p0/da/db directly, but
        # points_xyz must match the forward raster; compare against the recorded
        # raster reconstructed from scan_p0/da/db and (nx,ny).
        fwd_pts = np.zeros((fwd['nx'] * fwd['ny'], 3), dtype=np.float32)
        k = 0
        for ix in range(fwd['nx']):
            for iy in range(fwd['ny']):
                fwd_pts[k] = fwd['scan_p0'] + fwd['scan_da'] * ix + fwd['scan_db'] * iy
                k += 1
        fwd_pts = fwd_pts.reshape(fwd['nx'], fwd['ny'], 3)
        if not np.allclose(fwd_pts, points_xyz, atol=0.0, rtol=0.0):
            mismatches.append("points_xyz does not match the forward scan raster "
                              f"(max|diff|={np.abs(fwd_pts - points_xyz).max():.6e})")
        # atom/Morse content hashes — detect silent mutation between fwd and vjp
        if hash(self.atoms_arr.tobytes()) != fwd['atoms_hash']:
            mismatches.append("atoms_arr content changed since forward (atoms_hash mismatch)")
        if hash(self.cLJs_arr.tobytes()) != fwd['cLJs_hash']:
            mismatches.append("cLJs_arr content changed since forward (cLJs_hash mismatch)")
        # tip/stiffness/surfFF — must be byte-identical (no silent tip change)
        for nm in ('tipA', 'tipB', 'stiffness', 'dpos0', 'tipQs', 'tipQZs', 'surfFF'):
            cur = getattr(self, nm)
            if not np.array_equal(cur, fwd[nm]):
                mismatches.append(f"{nm} changed since forward (fwd={fwd[nm]} vs cur={cur})")
        if mismatches:
            raise RuntimeError("vjp_scan_morse_direct: stale or mismatched forward state:\n  - " +
                               "\n  - ".join(mismatches))

        # ---- buffer size guards ----
        state_bytes = n_state * 16  # float4 per state
        sa_bytes = n_sa * 16        # float4 per (scan,atom)
        atom_bytes = nAtoms * 16
        for name, b in [("lambdas", state_bytes), ("adjoint_diag", state_bytes),
                        ("partial_xR", sa_bytes), ("partial_EQ", sa_bytes),
                        ("grad_xR", atom_bytes), ("grad_EQ", atom_bytes)]:
            if b > self._max_alloc:
                raise MemoryError(f"vjp_scan_morse_direct: {name} buffer needs {b} bytes "
                                  f"({_bytes_to_gb(b):.3f} GB) > device max_alloc "
                                  f"{_bytes_to_gb(self._max_alloc):.3f} GB")
        # local memory for adjoint pass: LATOMS + LCMS
        local_bytes = 2 * nAtoms * 16
        max_local = self.ctx.devices[0].get_info(cl.device_info.LOCAL_MEM_SIZE)
        if local_bytes > max_local:
            raise MemoryError(f"vjp_scan_morse_direct: local mem {local_bytes} B > "
                              f"device LOCAL_MEM_SIZE {max_local} B for nAtoms={nAtoms}")
        # local memory for reduction pass: L_xR + L_EQ, each wg*16 bytes
        local_bytes_red = 2 * workgroup_size * 16
        if local_bytes_red > max_local:
            raise MemoryError(f"vjp_scan_morse_direct: reduction local mem {local_bytes_red} B > "
                              f"device LOCAL_MEM_SIZE {max_local} B for wg={workgroup_size}")

        # ---- (re)allocate persistent VJP buffers ----
        if bAlloc:
            # reuse scan buffers for points, dL_dFEs, PPs (same layout/lifetime)
            self.realloc_scan_buffers(n_scan, nz)
            self.realloc_forcefield_buffers(nAtoms)
            # VJP-specific persistent buffers
            self.try_make_buffers({
                "vjp_lambdas":     state_bytes,
                "vjp_adjoint_diag": state_bytes,
                "vjp_partial_xR":  sa_bytes,
                "vjp_partial_EQ":  sa_bytes,
                "vjp_grad_xR":     atom_bytes,
                "vjp_grad_EQ":     atom_bytes,
            }, suffix="_cl")
        # upload atoms/cMs (must match the forward generation)
        self.toGPU_(self.atoms_cl, self.atoms_arr)
        self.toGPU_(self.cLJs_cl,  self.cLJs_arr)
        # upload points (pad .w=0), dL_dFEs, PPs — reuse scan_*_cl buffers
        pts_flat = np.zeros((n_scan, 4), dtype=np.float32)
        pts_flat[:, :3] = points_xyz.reshape(n_scan, 3)
        self.toGPU_(self.scan_pts_cl, pts_flat)
        self.toGPU_(self.scan_FEs_cl, dL_dFEs.reshape(n_state, 4))
        self.toGPU_(self.scan_disps_cl, PPs.reshape(n_state, 4))

        # ---- kernel 1: morseDirectStateAdjoint ----
        # one work-item per (scan,z) state; local mem for atom preload
        tipC = self.tipC.copy(); tipC[3] = np.float32(dtip)
        gs1 = (self._roundup(n_state, workgroup_size),)
        ls1 = (workgroup_size,)
        LATOMS = cl.LocalMemory(nAtoms * 16)
        LCMS   = cl.LocalMemory(nAtoms * 16)
        self.prg.morseDirectStateAdjoint(
            self.queue, gs1, ls1,
            np.int32(nAtoms), self.atoms_cl, self.cLJs_cl,
            self.scan_pts_cl, self.scan_disps_cl,
            self.scan_FEs_cl, self.vjp_lambdas_cl,
            self.vjp_adjoint_diag_cl,
            self.tipA, self.tipB, tipC, self.stiffness, self.dpos0,
            self.surfFF, self.tipQs, self.tipQZs,
            np.int32(n_scan), np.int32(nz), LATOMS, LCMS
        )
        self.queue.finish()

        # ---- download adjoint_diag and check status (fail-loud) ----
        adjoint_diag_h = np.zeros((n_state, 4), dtype=np.float32)
        self.fromGPU_(self.vjp_adjoint_diag_cl, adjoint_diag_h)
        self.queue.finish()
        adjoint_diag = adjoint_diag_h.reshape(nx, ny, nz, 4)
        # host-side nonfinite guard: a kernel that wrote NaN/Inf into the diag
        # channels (residual/lambda_min/cond) before setting a non-zero status
        # must still be caught here, not propagated downstream.
        if not np.isfinite(adjoint_diag).all():
            flat_idx = int(np.argmax(~np.isfinite(adjoint_diag).all(axis=-1)))
            ix, iy, iz = np.unravel_index(flat_idx, (nx, ny, nz))
            raise RuntimeError(
                f"vjp_scan_morse_direct: adjoint_diag nonfinite at (ix={ix},iy={iy},iz={iz}): "
                f"diag={adjoint_diag[ix,iy,iz]}")
        residual_norms   = adjoint_diag[..., 0].astype(np.float64)
        lambda_mins      = adjoint_diag[..., 1].astype(np.float64)
        condition_estimates = adjoint_diag[..., 2].astype(np.float64)
        status_codes     = adjoint_diag[..., 3].astype(np.int64)
        bad_mask = status_codes != 0
        if bad_mask.any():
            flat_idx = int(np.argmax(bad_mask))
            ix, iy, iz = np.unravel_index(flat_idx, (nx, ny, nz))
            raise RuntimeError(
                f"vjp_scan_morse_direct: adjoint failed at (ix={ix},iy={iy},iz={iz}): "
                f"status_code={int(status_codes[ix,iy,iz])} "
                f"residual_norm={residual_norms[ix,iy,iz]:.6e} "
                f"lambda_min={lambda_mins[ix,iy,iz]:.6e} "
                f"condition_estimate={condition_estimates[ix,iy,iz]:.6e}"
            )
        print(f"AFMulator.vjp_scan_morse_direct: adjoint OK; "
              f"residual worst={residual_norms.max():.6e} "
              f"lambda_min worst={lambda_mins.min():.6e} "
              f"cond worst={condition_estimates.max():.6e}")

        # ---- kernel 2: morseDirectParamPartials ----
        # one work-item per (scan,atom); no local memory needed
        gs2 = (n_sa,)
        ls2 = (1,)
        self.prg.morseDirectParamPartials(
            self.queue, gs2, ls2,
            np.int32(nAtoms), self.atoms_cl, self.cLJs_cl,
            self.scan_pts_cl, self.scan_disps_cl,
            self.scan_FEs_cl, self.vjp_lambdas_cl,
            self.vjp_partial_xR_cl, self.vjp_partial_EQ_cl,
            self.tipA, self.tipB, tipC, self.tipQs, self.tipQZs,
            np.int32(n_scan), np.int32(nz)
        )
        self.queue.finish()

        # ---- kernel 3: reduceMorseDirectParamPartials ----
        # one workgroup per atom, reduce over scan dimension
        gs3 = (nAtoms * workgroup_size,)
        ls3 = (workgroup_size,)
        L_xR = cl.LocalMemory(workgroup_size * 16)
        L_EQ = cl.LocalMemory(workgroup_size * 16)
        self.prg.reduceMorseDirectParamPartials(
            self.queue, gs3, ls3,
            np.int32(nAtoms), np.int32(n_scan),
            self.vjp_partial_xR_cl, self.vjp_partial_EQ_cl,
            self.vjp_grad_xR_cl, self.vjp_grad_EQ_cl,
            L_xR, L_EQ
        )
        self.queue.finish()

        # ---- download and pack grad_theta ----
        grad_xR_h = np.zeros((nAtoms, 4), dtype=np.float32)
        grad_EQ_h = np.zeros((nAtoms, 4), dtype=np.float32)
        self.fromGPU_(self.vjp_grad_xR_cl, grad_xR_h)
        self.fromGPU_(self.vjp_grad_EQ_cl, grad_EQ_h)
        self.queue.finish()
        # grad_xR = (dx, dy, dz, dR0); grad_EQ = (dE0, dQ, 0, 0)
        grad_theta = np.zeros((nAtoms, 6), dtype=np.float64)
        grad_theta[:, 0:3] = grad_xR_h[:, 0:3].astype(np.float64)
        grad_theta[:, 3]   = grad_xR_h[:, 3].astype(np.float64)   # dR0
        grad_theta[:, 4]   = grad_EQ_h[:, 0].astype(np.float64)   # dE0
        grad_theta[:, 5]   = grad_EQ_h[:, 1].astype(np.float64)   # dQ
        # fail-loud: a nonfinite gradient indicates a kernel bug (e.g. a NaN partial
        # that slipped past the adjoint status gate); never return silently.
        if not np.isfinite(grad_theta).all():
            bad = np.argmax(~np.isfinite(grad_theta).all(axis=-1))
            raise RuntimeError(
                f"vjp_scan_morse_direct: grad_theta nonfinite at atom {bad}: "
                f"grad_xR={grad_xR_h[bad]} grad_EQ={grad_EQ_h[bad]}")
        diagnostics = {
            'residual_norms':      residual_norms,
            'lambda_mins':         lambda_mins,
            'condition_estimates': condition_estimates,
            'status_codes':        status_codes,
        }
        print(f"AFMulator.vjp_scan_morse_direct: done grad_theta.shape={grad_theta.shape} "
              f"|grad|_max={np.abs(grad_theta).max():.6e}")
        return grad_theta, diagnostics

    # ── raw FF (no PP relaxation) ─────────────────────────────────────────────

    def get_raw_FE(self, nxy=(60,60), nz=21, dtip=-0.2,
                   scan_p0=None, scan_da=None, scan_db=None, bAlloc=True,
                   osc_dir=(0., 0., 1.)):
        """
        Sample force field WITHOUT probe-particle relaxation using getFEinStrokesTilted.
        Probe moves at fixed offset dpos0 below tip, no spring/FIRE minimisation.
        Returns raw_FEs (nx,ny,nz,4) and pts (nx,ny,3).  Same scan grid as run_scan.
        osc_dir: (3,) df direction metadata; acquisition still approaches along world z.
        """
        assert self.img_FF is not None, "call make_forcefield() first"
        nx_s, ny_s = nxy
        n_scan = nx_s * ny_s
        if scan_p0 is None:
            apos = self.atoms_arr[:,:3]
            mn, mx = apos.min(axis=0), apos.max(axis=0)
            x0 = mn[0] + (mx[0]-mn[0])*0.05
            y0 = mn[1] + (mx[1]-mn[1])*0.05
            clearance = 5.0
            z0 = float(mx[2]) + clearance + abs(float(self.dpos0[2]))
            scan_p0 = np.array([x0, y0, z0], dtype=np.float32)
            scan_da = np.array([(mx[0]-mn[0])*0.9/max(nx_s-1,1), 0., 0.], dtype=np.float32)
            scan_db = np.array([0., (mx[1]-mn[1])*0.9/max(ny_s-1,1), 0.], dtype=np.float32)
        print(f"AFMulator.get_raw_FE: nxy={nxy} nz={nz} dtip={dtip}")
        print(f"  scan_p0={scan_p0}  da={scan_da}  db={scan_db}")
        pts = np.zeros((n_scan,4), dtype=np.float32)
        k = 0
        for ix in range(nx_s):
            for iy in range(ny_s):
                pts[k,:3] = scan_p0 + scan_da*ix + scan_db*iy
                k += 1
        FEs_bytes = n_scan*nz*4*4
        if FEs_bytes > self._max_alloc:
            raise MemoryError(f"get_raw_FE: FEs buffer needs {FEs_bytes} bytes ({_bytes_to_gb(FEs_bytes):.3f} GB) > device max_alloc {_bytes_to_gb(self._max_alloc):.3f} GB")
        if bAlloc:
            self.realloc_scan_buffers(n_scan, nz)
        self.toGPU_(self.scan_pts_cl, pts)
        FEs_h  = np.zeros((n_scan*nz, 4), dtype=np.float32)
        osc_n = np.asarray(osc_dir, dtype=np.float32)
        osc_norm = float(np.linalg.norm(osc_n))
        if osc_n.shape != (3,) or not np.isfinite(osc_norm) or osc_norm <= 0.0:
            raise ValueError(f"osc_dir must be a finite non-zero vector, got {osc_dir!r}")
        dTip = np.array([0., 0., dtip, 0.], dtype=np.float32)
        gs = (self._roundup(n_scan, 1),)
        ls = (1,)
        self.prg.getFEinStrokesTilted(
            self.queue, gs, ls,
            self.img_FF, self.scan_pts_cl, self.scan_FEs_cl,
            self.dinvA, self.dinvB, self.dinvC,
            self.tipA, self.tipB, self.tipC,
            dTip, self.dpos0,
            np.int32(nz)
        )
        self.queue.finish()
        self.fromGPU_(self.scan_FEs_cl, FEs_h)
        self.queue.finish()
        FEs = FEs_h.reshape(nx_s, ny_s, nz, 4)
        print(f"AFMulator.get_raw_FE: done FEs.shape={FEs.shape}")
        return FEs, pts[:,:3].reshape(nx_s, ny_s, 3)

    @property
    def mol_z(self):
        """Molecule plane z in kernel-space (after mol_shift). Useful for computing probe heights."""
        if self.atoms_arr is None:
            return 0.0
        return float(self.atoms_arr[:, 2].max())

    # ── frequency shift ───────────────────────────────────────────────────────

    def get_df(self, FEs, k_tip=1800.0):
        """
        Frequency shift from force traces (Sader-Jarvis simplified):
          df(x,y) ≈ -mean_z(dFz/dz) / (2*k_tip)
        FEs: (nx,ny,nz,4); returns df (nx,ny).
        """
        Fz = FEs[:,:,:,2]
        dFzdz = np.gradient(Fz, axis=2)
        return -dFzdz.mean(axis=2) / (2.0 * k_tip)

    # ── Phase 2: QEq ─────────────────────────────────────────────────────────

    def solve_QEq(self, Q_total=0.0):
        """
        CPU numpy Charge Equilibration (QEq).
        Builds screened Coulomb matrix J_ij = COULOMB_CONST / sqrt(r_ij^2 + Ra_ij^2),
        J_ii = Ehard_i, solves [J,1;1^T,0][q;lam]=[-chi;Q_total].
        Updates atoms_arr[:,3] and mol.qs with computed charges.
        """
        assert self.mol is not None and self.elem_types is not None, \
            "call load_molecule() + assign_params() first"
        na = self.mol.natoms
        apos = self.atoms_arr[:,:3]
        et = self.elem_types
        chi = np.zeros(na); hard = np.zeros(na); Ra = np.zeros(na)
        for ia, ename in enumerate(self.mol.enames[:na]):
            e = et.get(ename)
            assert e is not None and e.bQEq, f"No QEq params for element '{ename}'"
            chi[ia]  = -e.Eaff       # electronegativity
            hard[ia] =  e.Ehard      # chemical hardness
            Ra[ia]   =  e.Ra         # screening radius
        dr = apos[:,None,:] - apos[None,:,:]        # (na,na,3)
        r  = np.linalg.norm(dr, axis=2)             # (na,na)
        Ra_ij = 0.5*(Ra[:,None]+Ra[None,:])
        J = COULOMB_CONST / np.sqrt(r**2 + Ra_ij**2)
        np.fill_diagonal(J, hard)
        A = np.zeros((na+1,na+1)); b = np.zeros(na+1)
        A[:na,:na] = J; A[:na,na] = 1.; A[na,:na] = 1.
        b[:na] = -chi; b[na] = Q_total
        sol = np.linalg.solve(A, b)
        qs = sol[:na].astype(np.float32)
        print(f"AFMulator.solve_QEq: sum={qs.sum():.4f} (target {Q_total}) "
              f"range=[{qs.min():.3f},{qs.max():.3f}]")
        self.atoms_arr[:,3] = qs
        if self.mol.qs is not None:
            self.mol.qs[:na] = qs
        # Invalidate cached GPU buffers (need re-upload after charge change)
        self.atoms_cl = None
        return qs

    # ── helpers ───────────────────────────────────────────────────────────────

    def compute_dispersion_grid_cl(self, atomPos, atomTypes, origin, step, ngrid, C6_atom_dict=None, C6_CO=30.0, RA=1.5, bAlloc=True, return_grads=True):
        """
        Compute C6/r^6 dispersion energy grid using OpenCL GPU acceleration.

        Args:
            atomPos: (natoms, 3) atom positions in Angstrom
            atomTypes: (natoms,) atomic numbers
            origin: (3,) grid origin
            step: grid spacing in Angstrom
            ngrid: (3,) grid dimensions
            C6_atom_dict: dict mapping Z to C6 coefficients (default: {1:6.5, 6:24.0, 7:20.0, 8:15.0})
            C6_CO: C6 coefficient for CO tip
            RA: damping radius in Angstrom
            bAlloc: if True, allocate GPU buffers (default True)
            return_grads: if True, compute and return gradients (default True for backward compat)

        Returns:
            E_vdw: (nx, ny, nz) dispersion energy field
            grads: (nx, ny, nz, 3) dispersion gradients (if return_grads=True)
        """
        if C6_atom_dict is None:
            C6_atom_dict = {1: 6.5, 6: 24.0, 7: 20.0, 8: 15.0}

        nx, ny, nz = [int(i) for i in ngrid[:3]]
        natoms = len(atomPos)

        # Prepare atom data
        atoms_arr = np.zeros((natoms, 4), dtype=np.float32)
        atoms_arr[:, :3] = np.asarray(atomPos, dtype=np.float32)
        atoms_arr[:, 3] = 0.0  # charge not used for dispersion

        # Prepare C6 coefficients: C6_eff = sqrt(C6_atom * C6_CO)
        C6_atom = np.array([C6_atom_dict.get(z, 1.0) for z in atomTypes], dtype=np.float32)
        C6_eff = np.sqrt(C6_atom * C6_CO)
        C6_params = np.zeros((natoms, 2), dtype=np.float32)
        C6_params[:, 0] = C6_eff
        C6_params[:, 1] = 0.0

        # Allocate buffers
        if bAlloc:
            self.realloc_dispersion_buffers(natoms)

        # Upload data to GPU
        self.toGPU_(self.disp_atoms_cl, atoms_arr)
        self.toGPU_(self.disp_C6_cl, C6_params)

        # Prepare grid spec
        origin = np.asarray(origin, dtype=np.float32)
        step = np.asarray(step, dtype=np.float32)
        grid_p0 = np.array([origin[0], origin[1], origin[2], 0.0], dtype=np.float32)
        grid_dA = np.array([step, 0.0, 0.0, 0.0], dtype=np.float32)
        grid_dB = np.array([0.0, step, 0.0, 0.0], dtype=np.float32)
        grid_dC = np.array([0.0, 0.0, step, 0.0], dtype=np.float32)
        nMax = int(nx * ny * nz)
        nGrid = np.array([nx, ny, nz, nMax], dtype=np.int32)
        R2damp = RA * RA

        # Allocate output image
        mf = cl.mem_flags
        fmt = cl.ImageFormat(cl.channel_order.RGBA, cl.channel_type.FLOAT)
        img_disp = cl.Image(self.ctx, mf.READ_WRITE, fmt, shape=(nx, ny, nz))

        # Launch kernel
        gs = (nx * ny * nz,)
        ls = (32,)
        self.prg.evalDispersion_toImg(
            self.queue, gs, ls,
            np.int32(natoms),
            self.disp_atoms_cl,
            self.disp_C6_cl,
            img_disp,
            nGrid,
            grid_p0,
            grid_dA,
            grid_dB,
            grid_dC,
            np.float32(R2damp)
        )

        # Read back energy grid
        # OpenCL 3D images have z varying fastest in memory, so we need shape (nz, ny, nx, 4)
        E_vdw_cl = np.zeros((nz, ny, nx, 4), dtype=np.float32)
        cl.enqueue_copy(self.queue, E_vdw_cl, img_disp, origin=(0, 0, 0), region=(nx, ny, nz))
        # Transpose from (nz, ny, nx) to (nx, ny, nz) to match expected layout
        E_vdw = E_vdw_cl.transpose(2, 1, 0, 3)  # (nz, ny, nx, 4) -> (nx, ny, nz, 4)
        E_vdw = E_vdw[:, :, :, 3]  # energy is in .w component

        # Compute gradients using GPU (only if requested)
        if return_grads:
            print("  Computing vdW gradients using GPU...")
            grads_cl = self.compute_gradient_cl(E_vdw, step, bAlloc=False)
            # Extract gradients (negate forces): grad = -F
            grads_E_vdw = -grads_cl[..., :3]
            return E_vdw, grads_E_vdw

        return E_vdw

    def compute_gradient_cl(self, E_field, step, bAlloc=True):
        """
        Compute gradient of scalar field on GPU using central differences.
        
        Args:
            E_field: (nx, ny, nz) numpy array, scalar energy field
            step: grid spacing
            bAlloc: allocate GPU buffers if True
        
        Returns:
            grads: (nx, ny, nz, 4) numpy array, (Fx, Fy, Fz, E) where F = -grad(E)
        """
        import numpy as np
        import pyopencl as cl
        from spammm.globals import debug_print

        nx, ny, nz = E_field.shape
        debug_print(1, f"AFMulator.compute_gradient_cl: grid={nx}x{ny}x{nz}, step={step}")
        # Avoid full-grid min/max scans on large FDBM grids (each pass ~10–20 ms)

        # Pack E into RGBA image host buffer (OpenCL image layout: shape (nz,ny,nx,4))
        # Reuse staging arrays when grid size unchanged
        need = (nz, ny, nx, 4)
        if getattr(self, '_grad_E_host', None) is None or self._grad_E_host.shape != need:
            self._grad_E_host = np.empty(need, dtype=np.float32)
            self._grad_F_host = np.empty(need, dtype=np.float32)
        E_cl = self._grad_E_host
        E_cl[..., 0] = np.ascontiguousarray(E_field.transpose(2, 1, 0))
        # kernel only reads .x — skip clearing unused channels (saves ~50 MB write)
        
        mf = cl.mem_flags
        fmt = cl.ImageFormat(cl.channel_order.RGBA, cl.channel_type.FLOAT)
        
        if bAlloc or not hasattr(self, 'img_E_in') or getattr(self, 'img_E_in', None) is None:
            self.img_E_in = cl.Image(self.ctx, mf.READ_ONLY, fmt, shape=(nx, ny, nz))
        if bAlloc or not hasattr(self, 'img_F_out') or getattr(self, 'img_F_out', None) is None:
            self.img_F_out = cl.Image(self.ctx, mf.WRITE_ONLY, fmt, shape=(nx, ny, nz))

        # Upload input field
        origin = (0, 0, 0)
        region = (nx, ny, nz)
        cl.enqueue_copy(self.queue, self.img_E_in, E_cl, origin=origin, region=region)

        # Launch kernel
        gs = (self._roundup(nx, 8), self._roundup(ny, 8), self._roundup(nz, 4))
        ls = (8, 8, 4)
        self.prg.gradient_central_diff(self.queue, gs, ls, self.img_E_in, self.img_F_out, np.float32(step))

        # Read back results — (Fx, Fy, Fz, E) in .xyzw
        F_cl = self._grad_F_host
        cl.enqueue_copy(self.queue, F_cl, self.img_F_out, origin=origin, region=region)
        self.queue.finish()
        
        # Transpose back to (nx, ny, nz, 4)
        grads = np.ascontiguousarray(F_cl.transpose(2, 1, 0, 3))
        
        debug_print(2, f"AFMulator.compute_gradient_cl: done. grads shape={grads.shape}")
        return grads

    def compute_gradient_fft_cl(self, E_field, step, bAlloc=True, bDebug=True, debug_dir='./fft_debug'):
        """
        Compute gradient of scalar field on GPU using FFT spectral differentiation.
        
        Uses gpyFFT for efficient spectral differentiation:
        ∂f/∂x = iFFT(ik_x * FFT(f))
        
        Args:
            E_field: (nx, ny, nz) numpy array, scalar energy field
            step: grid spacing
            bAlloc: allocate GPU buffers if True
            bDebug: enable debugging plots and prints
            debug_dir: directory to save debug plots
        
        Returns:
            grads: (nx, ny, nz, 4) numpy array, (Fx, Fy, Fz, E) where F = -grad(E)
        """
        import numpy as np
        import pyopencl as cl
        import pyopencl.array as cl_array
        from spammm.utils import clUtils as clu
        import matplotlib.pyplot as plt
        import os
        
        nx, ny, nz = E_field.shape
        nxyz = nx * ny * nz
        print(f"AFMulator.compute_gradient_fft_cl: grid={nx}x{ny}x{nz}, step={step}")
        print(f"  Input E_field range: [{E_field.min():.6f}, {E_field.max():.6f}]")
        
        # Debug: Check input field for non-zero values
        idx_max = np.unravel_index(np.argmax(np.abs(E_field)), E_field.shape)
        print(f"  Input max abs at: {idx_max}, value: {E_field[idx_max]:.6f}")
        
        # Check grid size is FFT-friendly (clFFT requires 2,3,5,7 only)
        def check_fft_friendly(n):
            factors = []
            d = 2
            while d * d <= n:
                while n % d == 0:
                    factors.append(d)
                    n //= d
                d += 1
            if n > 1:
                factors.append(n)
            return all(p <= 7 for p in factors)
        
        for dim, name in [(nx, 'nx'), (ny, 'ny'), (nz, 'nz')]:
            if not check_fft_friendly(dim):
                print(f"WARNING: {name}={dim} not FFT-friendly (factors must be 2,3,5,7 only)")
        
        # Load gpyFFT
        clu.try_load_clFFT()
        FFT = clu.FFT
        if FFT is None:
            raise RuntimeError("gpyFFT required for compute_gradient_fft_cl but failed to load")
        
        # FFT requires complex buffers with reversed shape (nz, ny, nx)
        shape_fft = (nz, ny, nx)
        
        # Create or reuse buffers
        if bAlloc or not hasattr(self, 'fft_field_buf') or self.fft_field_buf is None:
            self.fft_field_buf = cl_array.Array(self.queue, shape_fft, dtype=np.complex64)
            self.fft_kx_buf = cl_array.Array(self.queue, shape_fft, dtype=np.complex64)
            self.fft_ky_buf = cl_array.Array(self.queue, shape_fft, dtype=np.complex64)
            self.fft_kz_buf = cl_array.Array(self.queue, shape_fft, dtype=np.complex64)
        
        # Upload real field to complex buffer (imaginary part = 0)
        # Note: transpose from (nx,ny,nz) to (nz,ny,nx) for FFT
        E_transposed = E_field.transpose(2, 1, 0).astype(np.float32)
        
        # Debug: Check transposed data
        print(f"  E_transposed shape: {E_transposed.shape}, range: [{E_transposed.min():.4f}, {E_transposed.max():.4f}]")
        
        # Create complex data on host and upload
        E_complex = np.zeros(shape_fft, dtype=np.complex64)
        E_complex.real = E_transposed
        self.fft_field_buf.set(E_complex)
        
        # Debug: Verify buffer contents
        buf_check = self.fft_field_buf.get()
        print(f"  Buffer after upload - shape: {buf_check.shape}, range: [{buf_check.real.min():.4f}, {buf_check.real.max():.4f}]")
        
        # Setup FFT plans
        fft_forward = FFT(self.ctx, self.queue, self.fft_field_buf, axes=(0, 1, 2))
        
        # Compute FFT
        event, = fft_forward.enqueue()
        event.wait()
        
        # Get FFT result for debugging
        fft_result = self.fft_field_buf.get()
        print(f"  FFT output shape: {fft_result.shape}, dtype: {fft_result.dtype}")
        print(f"  FFT output range: [{fft_result.real.min():.4e}, {fft_result.real.max():.4e}] + i[{fft_result.imag.min():.4e}, {fft_result.imag.max():.4e}]")
        
        # Find max abs value position in FFT
        fft_abs = np.abs(fft_result)
        idx_fft_max = np.unravel_index(np.argmax(fft_abs), fft_abs.shape)
        print(f"  FFT max abs at: {idx_fft_max}, value: {fft_abs[idx_fft_max]:.6e}")
        
        # Check if FFT has non-zero elements
        non_zero_fft = np.sum(fft_abs > 1e-10)
        print(f"  FFT non-zero elements (|val|>1e-10): {non_zero_fft} / {nxyz}")
        
        # Compute wave numbers for spectral differentiation
        # k = 2π * [0, 1, ..., N/2-1, -N/2, ..., -1] / (N * step)
        kx = 2.0 * np.pi * np.fft.fftfreq(nx, step)
        ky = 2.0 * np.pi * np.fft.fftfreq(ny, step)
        kz = 2.0 * np.pi * np.fft.fftfreq(nz, step)
        
        # Create 3D k-space grids
        # IMPORTANT: FFT output is (nz, ny, nx), so k-grids must match this ordering
        KZ, KY, KX = np.meshgrid(kz, ky, kx, indexing='ij')
        KX = KX.astype(np.complex64)
        KY = KY.astype(np.complex64)
        KZ = KZ.astype(np.complex64)
        
        print(f"  KX range: [{KX.min():.4f}, {KX.max():.4f}]")
        print(f"  KY range: [{KY.min():.4f}, {KY.max():.4f}]")
        print(f"  KZ range: [{KZ.min():.4f}, {KZ.max():.4f}]")
        
        # Multiply by ik in k-space (spectral differentiation)
        # ∂f/∂x → i * k_x * FFT(f) / nxyz (normalization for inverse FFT)
        # Note: Force = -gradient, so we multiply by -i*k
        fft_data = self.fft_field_buf.get()
        
        # Apply spectral derivative with proper normalization
        # The normalization 1/nxyz is needed because gpyFFT doesn't normalize
        kx_deriv = fft_data * (-1j * KX)  # / nxyz
        ky_deriv = fft_data * (-1j * KY)  # / nxyz
        kz_deriv = fft_data * (-1j * KZ)  # / nxyz
        
        print(f"  kx_deriv range: [{np.abs(kx_deriv).min():.4e}, {np.abs(kx_deriv).max():.4e}]")
        
        # Upload back to GPU
        self.fft_kx_buf.set(kx_deriv)
        self.fft_ky_buf.set(ky_deriv)
        self.fft_kz_buf.set(kz_deriv)
        
        # Create output buffers for inverse FFT
        grad_x_complex = cl_array.Array(self.queue, shape_fft, dtype=np.complex64)
        grad_y_complex = cl_array.Array(self.queue, shape_fft, dtype=np.complex64)
        grad_z_complex = cl_array.Array(self.queue, shape_fft, dtype=np.complex64)
        
        # Copy k-space data to output buffers
        grad_x_complex.set(self.fft_kx_buf.get())
        grad_y_complex.set(self.fft_ky_buf.get())
        grad_z_complex.set(self.fft_kz_buf.get())
        
        # Inverse FFTs
        ifft_x = FFT(self.ctx, self.queue, grad_x_complex, axes=(0, 1, 2))
        ifft_y = FFT(self.ctx, self.queue, grad_y_complex, axes=(0, 1, 2))
        ifft_z = FFT(self.ctx, self.queue, grad_z_complex, axes=(0, 1, 2))
        
        event, = ifft_x.enqueue()
        event.wait()
        event, = ifft_y.enqueue()
        event.wait()
        event, = ifft_z.enqueue()
        event.wait()
        
        # Get inverse FFT results
        grad_x_arr = grad_x_complex.get()
        grad_y_arr = grad_y_complex.get()
        grad_z_arr = grad_z_complex.get()
        
        print(f"  After IFFT - grad_x range: [{grad_x_arr.real.min():.4e}, {grad_x_arr.real.max():.4e}]")
        
        # Normalize by 1/nxyz (gpyFFT forward transform is unnormalized)
        grad_x_arr = grad_x_arr / nxyz
        grad_y_arr = grad_y_arr / nxyz
        grad_z_arr = grad_z_arr / nxyz
        
        print(f"  After norm - grad_x range: [{grad_x_arr.real.min():.4e}, {grad_x_arr.real.max():.4e}]")
        
        # Extract real parts and transpose back to (nx, ny, nz)
        grad_x = grad_x_arr.real.transpose(2, 1, 0)
        grad_y = grad_y_arr.real.transpose(2, 1, 0)
        grad_z = grad_z_arr.real.transpose(2, 1, 0)
        
        print(f"  Final grad_x range: [{grad_x.min():.4e}, {grad_x.max():.4e}]")
        
        # Debug plots
        if bDebug:
            os.makedirs(debug_dir, exist_ok=True)
            
            # Plot FFT magnitude (middle slice)
            mid_z = nz // 2
            mid_y = ny // 2
            mid_x = nx // 2
            
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            
            # Input field
            im0 = axes[0, 0].imshow(E_field[:, :, mid_z], cmap='seismic', origin='lower')
            axes[0, 0].set_title(f'Input E_field (z={mid_z})')
            plt.colorbar(im0, ax=axes[0, 0])
            
            # FFT magnitude (log scale)
            fft_mag = np.abs(fft_result)
            im1 = axes[0, 1].imshow(np.log10(fft_mag[:, :, mid_x] + 1e-20), cmap='viridis', origin='lower')
            axes[0, 1].set_title(f'FFT magnitude log10 (x={mid_x})')
            plt.colorbar(im1, ax=axes[0, 1])
            
            # k-space derivative magnitude
            im2 = axes[0, 2].imshow(np.log10(np.abs(kx_deriv[:, :, mid_x]) + 1e-20), cmap='viridis', origin='lower')
            axes[0, 2].set_title(f'k-space d/dx log10 (x={mid_x})')
            plt.colorbar(im2, ax=axes[0, 2])
            
            # Output gradients
            im3 = axes[1, 0].imshow(grad_x[:, :, mid_z], cmap='seismic', origin='lower')
            axes[1, 0].set_title(f'grad_x (z={mid_z})')
            plt.colorbar(im3, ax=axes[1, 0])
            
            im4 = axes[1, 1].imshow(grad_y[:, :, mid_z], cmap='seismic', origin='lower')
            axes[1, 1].set_title(f'grad_y (z={mid_z})')
            plt.colorbar(im4, ax=axes[1, 1])
            
            im5 = axes[1, 2].imshow(grad_z[:, :, mid_z], cmap='seismic', origin='lower')
            axes[1, 2].set_title(f'grad_z (z={mid_z})')
            plt.colorbar(im5, ax=axes[1, 2])
            
            plt.tight_layout()
            plt.savefig(os.path.join(debug_dir, 'fft_gradient_debug.png'), dpi=150)
            plt.close()
            print(f"  Saved debug plot to {debug_dir}/fft_gradient_debug.png")
        
        # Stack into output format (Fx, Fy, Fz, E)
        grads = np.stack([grad_x, grad_y, grad_z, E_field], axis=-1)
        
        print(f"AFMulator.compute_gradient_fft_cl: done. grads shape={grads.shape}, range=[{grads.min():.4f},{grads.max():.4f}]")
        print(f"  Output Fx range: [{grads[...,0].min():.6f}, {grads[...,0].max():.6f}]")
        print(f"  Output Fy range: [{grads[...,1].min():.6f}, {grads[...,1].max():.6f}]")
        print(f"  Output Fz range: [{grads[...,2].min():.6f}, {grads[...,2].max():.6f}]")
        return grads

    @staticmethod
    def _roundup(n, loc):
        loc = max(loc, 1)
        return int(np.ceil(n/loc)*loc)


# ═══════════════════════════════════════════════════════════════════════════════
# Common utilities
# ═══════════════════════════════════════════════════════════════════════════════

ELEM_Z    = {'H':1, 'C':6, 'N':7, 'O':8}
Z_TO_ZVAL = {1:1, 6:4, 7:5, 8:6, 16:6}
RCUT_DEFAULT = {1:2.3, 6:2.6, 7:2.6, 8:2.5}   # Å (.wf rcutoff is Bohr; converted + margin)

def compute_df(Fz, dz):
    """df = -dFz/dz  (frequency-shift proxy).  Fz shape (nx,ny,nz)."""
    return -np.gradient(Fz, abs(dz), axis=2)

def _lerp_axis_clamped(F, izq, axis):
    """Sample array along `axis` at fractional indices (1-D lerp, 'nearest' clamp).
    izq: (n,) float positions; F sampled at those positions along `axis`."""
    F = np.asarray(F, dtype=np.float64)
    n = F.shape[axis]
    izc = np.clip(np.asarray(izq, dtype=np.float64), 0.0, n - 1.0)
    i0 = np.floor(izc).astype(int)
    i1 = np.clip(i0 + 1, 0, n - 1)
    tt = izc - i0
    return F.take(i0, axis=axis) * (1 - tt) + F.take(i1, axis=axis) * tt


def compute_df_amp_z(Fz, dz, amp=1.0):
    """Fast z-only finite-amplitude df — same math as compute_df_amp_dir with
    osc_dir=(0,0,1): per quadrature node, sample F̃(z+uk·amp) by lerp, then
    np.gradient along z. Vectorized equivalent of the map_coordinates version
    (bitwise-identical), ~10x faster."""
    Fz = np.asarray(Fz, dtype=np.float64)
    nz = Fz.shape[2]
    dz_abs = abs(float(dz))
    n_quad = 9
    k = np.arange(n_quad)
    u_k = np.cos((2 * k + 1) / (2 * n_quad) * np.pi)
    iz_grid = np.arange(nz)
    df = np.zeros_like(Fz)
    for uk in u_k:
        Fsh = _lerp_axis_clamped(Fz, iz_grid + uk * amp / dz_abs, axis=2)
        df -= np.gradient(Fsh, dz_abs, axis=2) / n_quad
    return df.astype(np.float32)


def compute_df_amp(Fz, dz, amp=1.0):
    """Frequency shift with finite oscillation amplitude (weighted average of dFz/dz).

    df(z) = -<dFz/dz>_amp = -∫_{-1}^{1} dFz/dz(z + amp*u) * (2/π)*sqrt(1-u^2) du

    Uses Gauss-Chebyshev quadrature with 9 points for the semi-circle weight.
    Fz shape (nx,ny,nz), dz = z-step, amp = oscillation amplitude [Å] (**peak**, not p2p).

    z-reference (see doc/figures/z_reference_geometry.svg):
      - h_Fz = probe atom (O) center position = physical z (Fz/dXY/BR-STM evaluated here)
      - h_df = h_Fz + amp = oscillation center (df extracted here)
      - df at h_df has closest approach at h_df − amp = h_Fz
      - df contrast is dominated by the closest approach point (h_Fz)
      - So df and Fz at the same column h_Fz show consistent contrast features
    """
    # z-only shifted sampling = lerp between slices; identical math, ~10x faster
    return compute_df_amp_z(Fz, dz, amp=amp)

def _df_direction_spacing(spacing, osc_dir):
    """Normalize df direction and xyz grid spacing; fail loud on degenerate input."""
    n = np.asarray(osc_dir, dtype=np.float64)
    if n.shape != (3,) or not np.isfinite(n).all():
        raise ValueError(f"osc_dir must contain three finite components, got {osc_dir!r}")
    norm = float(np.linalg.norm(n))
    if norm <= 0.0:
        raise ValueError(f"osc_dir must be non-zero, got {osc_dir!r}")
    n /= norm
    dr = np.full(3, abs(float(spacing)), dtype=np.float64) if np.ndim(spacing) == 0 else np.abs(np.asarray(spacing, dtype=np.float64))
    if dr.shape != (3,) or not np.isfinite(dr).all() or np.any(dr <= 0.0):
        raise ValueError(f"spacing must be a positive scalar or (dx,dy,dz), got {spacing!r}")
    return n, dr

def compute_df_dir(FEs, spacing, osc_dir=(0., 0., 1.)):
    """df = -∂(F·n)/∂s on an xyz force volume for arbitrary oscillation direction.

    ``FEs`` has shape ``(nx,ny,nz,4)`` and axis 2 always remains z height.
    ``spacing`` is a scalar for an isotropic grid or ``(dx,dy,dz)``.  The
    directional derivative is ``n·∇(F·n)``; lateral oscillation therefore
    differentiates along x/y while preserving every z slice.
    """
    FEs = np.asarray(FEs)
    if FEs.ndim != 4 or FEs.shape[-1] < 3:
        raise ValueError(f"FEs must have shape (nx,ny,nz,>=3), got {FEs.shape}")
    n, dr = _df_direction_spacing(spacing, osc_dir)
    F_n = FEs[..., 0]*n[0] + FEs[..., 1]*n[1] + FEs[..., 2]*n[2]
    df = np.zeros_like(F_n, dtype=np.result_type(F_n.dtype, np.float64))
    for ia in np.flatnonzero(np.abs(n) > 1e-15):
        if F_n.shape[ia] < 2:
            raise ValueError(f"FEs axis {ia} needs at least 2 samples for osc_dir={tuple(n)}")
        df -= n[ia] * np.gradient(F_n, dr[ia], axis=ia)
    return df

def df_loss_seed(FEs, target_df, dtip, weights=None):
    """Exact discrete central-difference df loss and its adjoint (VJP seed).

    Implements the frozen SSOT loss (DifferentiableAFM_ParallelPlan, contract v1):

        df[:,:,iz] = -(Fz[:,:,iz+1] - Fz[:,:,iz-1]) / (2*|dtip|),  iz=1..nz-2
        L = 0.5 * sum(w * (df - target_df)^2) / sum(w)

    Boundary z slices (iz=0, iz=nz-1) have zero weight.  ``dL_dFEs`` is the exact
    transpose (adjoint) of the discrete df operator applied to ``(df - target_df)``,
    with the same shape as ``FEs``; only the ``.z`` channel (index 2) is nonzero.

    Fully vectorized with NumPy — no Python loops over z.

    Args:
        FEs:        (nx, ny, nz, 4) float32 or float64 — force/energy volume.
        target_df:  (nx, ny, nz)    — target df image.
        dtip:       float < 0       — per-z tip step [Å].
        weights:    (nx, ny, nz) or None — per-pixel weights; None ⇒ 1 for
                    interior slices (1..nz-2), 0 for boundaries.

    Returns:
        loss:     float — scalar loss L.
        df:       (nx, ny, nz) float64 — central-difference df (0 at boundaries).
        dL_dFEs:  (nx, ny, nz, 4) float64 — adjoint w.r.t. FEs; only .z nonzero.
    """
    FEs = np.asarray(FEs)
    target_df = np.asarray(target_df, dtype=np.float64)
    nx, ny, nz = FEs.shape[:3]
    if FEs.ndim != 4 or FEs.shape[3] < 3:
        raise ValueError(f"df_loss_seed: FEs must be (nx,ny,nz,>=4), got {FEs.shape}")
    if target_df.shape != (nx, ny, nz):
        raise ValueError(f"df_loss_seed: target_df must be ({nx},{ny},{nz}), got {target_df.shape}")
    dtip = float(dtip)
    if dtip >= 0.0:
        raise ValueError(f"df_loss_seed: dtip must be <0, got dtip={dtip}")
    if nz < 3:
        raise ValueError(f"df_loss_seed: need nz>=3 for central difference, got nz={nz}")
    # weights: default 1 for interior, 0 for boundaries
    if weights is None:
        w = np.ones((nx, ny, nz), dtype=np.float64)
        w[:, :, 0] = 0.0; w[:, :, -1] = 0.0
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (nx, ny, nz):
            raise ValueError(f"df_loss_seed: weights must be ({nx},{ny},{nz}), got {w.shape}")
    Fz = FEs[:, :, :, 2].astype(np.float64)  # (nx,ny,nz) — only z channel matters
    dz_abs = abs(dtip)
    # ---- forward: central difference df ----
    df = np.zeros((nx, ny, nz), dtype=np.float64)
    df[:, :, 1:nz-1] = -(Fz[:, :, 2:nz] - Fz[:, :, 0:nz-2]) / (2.0 * dz_abs)
    # ---- loss ----
    diff = df - target_df  # (nx,ny,nz)
    wsum = float(w.sum())
    if wsum <= 0.0:
        raise ValueError("df_loss_seed: sum(weights) must be > 0")
    loss = 0.5 * float(np.sum(w * diff**2)) / wsum
    # ---- adjoint: dL/dFz via transpose of the central-difference stencil ----
    # dL/d(df[j]) = w[j] * (df[j] - tgt[j]) / wsum
    dL_ddf = w * diff / wsum  # (nx,ny,nz)
    # df[j] = -(Fz[j+1] - Fz[j-1]) / (2*dz)
    # d(df[j])/dFz[iz] = -1/(2dz) if iz=j+1, +1/(2dz) if iz=j-1, 0 otherwise
    # dL/dFz[iz] = sum_j dL/ddf[j] * d(df[j])/dFz[iz]
    #            = dL/ddf[iz-1]*(+1/(2dz)) + dL/ddf[iz+1]*(-1/(2dz))
    dL_dFz = np.zeros((nx, ny, nz), dtype=np.float64)
    coeff = 1.0 / (2.0 * dz_abs)
    # interior iz=1..nz-2: j=iz-1 gives -1/(2dz), j=iz+1 gives +1/(2dz)
    dL_dFz[:, :, 1:nz-1] = (dL_ddf[:, :, 2:nz] - dL_ddf[:, :, 0:nz-2]) * coeff
    # boundary iz=0: only j=1 contributes (iz=j-1=0 → +1/(2dz))
    dL_dFz[:, :, 0] = dL_ddf[:, :, 1] * coeff
    # boundary iz=nz-1: only j=nz-2 contributes (iz=j+1=nz-1 → -1/(2dz))
    dL_dFz[:, :, -1] = -dL_ddf[:, :, nz-2] * coeff
    # ---- pack into dL_dFEs (only .z nonzero) ----
    dL_dFEs = np.zeros((nx, ny, nz, 4), dtype=np.float64)
    dL_dFEs[:, :, :, 2] = dL_dFz
    return loss, df, dL_dFEs


def compute_df_amp_dir(FEs, spacing, osc_dir=(0., 0., 1.), amp=1.0):
    """Frequency shift with finite amplitude for arbitrary oscillation direction.

    Projects force onto osc_dir: F_n = F · n, then computes
    df(s) = -<d(F_n)/ds>_amp  (Gauss-Chebyshev quadrature, 9 points).

    FEs:      (nx, ny, nz, 4) force volume (Fx, Fy, Fz, E); axis 2 is z.
    spacing:  positive scalar or (dx,dy,dz) [Å].
    osc_dir:  (3,) oscillation direction unit vector.
    amp:      oscillation amplitude [Å] (peak, not p2p).
    Returns df (nx, ny, nz), retaining z as the slice direction.
    """
    from scipy.ndimage import map_coordinates
    FEs = np.asarray(FEs)
    if FEs.ndim != 4 or FEs.shape[-1] < 3:
        raise ValueError(f"FEs must have shape (nx,ny,nz,>=3), got {FEs.shape}")
    n, dr = _df_direction_spacing(spacing, osc_dir)
    F_n = FEs[..., 0]*n[0] + FEs[..., 1]*n[1] + FEs[..., 2]*n[2]
    active = np.flatnonzero(np.abs(n) > 1e-15)
    for ia in active:
        if F_n.shape[ia] < 2:
            raise ValueError(f"FEs axis {ia} needs at least 2 samples for osc_dir={tuple(n)}")
    if len(active) == 1 and active[0] == 2:
        # pure-z oscillation: shifted samples are lerps between z slices — vectorized
        return compute_df_amp_z(F_n, dr[2], amp=float(amp))
    n_quad = 9
    k = np.arange(n_quad)
    u_k = np.cos((2*k + 1) / (2*n_quad) * np.pi)
    w_k = np.full(n_quad, 1.0 / n_quad)
    df = np.zeros_like(F_n, dtype=np.float64)
    coords0 = np.indices(F_n.shape, dtype=np.float64)
    shift = (float(amp) * n / dr).reshape(3, 1, 1, 1)
    for uk, wk in zip(u_k, w_k):
        F_n_shifted = map_coordinates(F_n.astype(np.float64), coords0 + uk*shift, order=1, mode='nearest')
        for ia in active:
            df -= wk * n[ia] * np.gradient(F_n_shifted, dr[ia], axis=ia)
    return df.astype(np.float32)

def compute_dissipation(FEs_fwd, FEs_bwd, h_scan, h_df, amp, osc_dir=(0., 0., 1.)):
    """Energy dissipation per oscillation cycle from forward/backward hysteresis.

    E_diss(x,y,h) = |∮ F·n ds| = |∫_{h-A_z}^{h+A_z} (F_n_fwd - F_n_bwd) dz|

    where F_n = F · n (force projected onto oscillation direction) and A_z = amp*|n_z|.
    The absolute value ensures E_diss ≥ 0 (energy lost, never driving).
    The integral is evaluated by trapezoidal rule over the z-scan samples covering
    [h - A_z, h + A_z].

    Args:
        FEs_fwd: (nx, ny, nz_scan, 4) forward-stroke forces (z descending)
        FEs_bwd: (nx, ny, nz_scan, 4) backward-stroke forces (z ascending)
        h_scan:  (nz_scan,) z positions of the scan [Å]
        h_df:    (nz_df,) display heights to extract dissipation at [Å]
        amp:     oscillation amplitude [Å] (peak)
        osc_dir: (3,) oscillation direction unit vector
    Returns:
        E_diss: (nx, ny, nz_df) dissipated energy [eV] per cycle at each display height
    """
    FEs_fwd = np.asarray(FEs_fwd, dtype=np.float64)
    FEs_bwd = np.asarray(FEs_bwd, dtype=np.float64)
    h_scan = np.asarray(h_scan, dtype=np.float64)
    h_df = np.asarray(h_df, dtype=np.float64)
    n = np.asarray(osc_dir, dtype=np.float64)
    n = n / np.linalg.norm(n)
    amp_z = float(amp) * abs(n[2])
    F_n_fwd = FEs_fwd[..., 0]*n[0] + FEs_fwd[..., 1]*n[1] + FEs_fwd[..., 2]*n[2]
    F_n_bwd = FEs_bwd[..., 0]*n[0] + FEs_bwd[..., 1]*n[1] + FEs_bwd[..., 2]*n[2]
    dF = F_n_fwd - F_n_bwd
    nx, ny, nz_scan = dF.shape
    nz_df = len(h_df)
    E_diss = np.zeros((nx, ny, nz_df), dtype=np.float32)
    for i, h in enumerate(h_df):
        lo, hi = h - amp_z, h + amp_z
        mask = (h_scan >= lo) & (h_scan <= hi)
        if mask.sum() < 2:
            mask = np.ones(nz_scan, dtype=bool)
        E_diss[:, :, i] = np.abs(np.trapz(dF[:, :, mask], x=h_scan[mask], axis=2)).astype(np.float32)
    return E_diss


def _deprecate_cpu_fft(fname):
    import warnings
    warnings.warn(f'{fname}: CPU NumPy FFT path is DEPRECATED (parity only) — use the fused GPU path '
                  'stage3_fdbm_fields_fast (FAST_S3). Do NOT set SPAMMM_AFM_CPU_FFT=1 for speed-critical work.',
                  DeprecationWarning, stacklevel=3)


def fft_poisson_cpu(rho, step):
    """CPU NumPy FFT Poisson (parity / backup). V(r) from charge density rho(r).

    ``step`` may be float (isotropic) or (3,) ``(sx,sy,sz)`` for anisotropic cubes.
    Mild pySCF axis anisotropy (~0.1%) must use (3,) — mean-step warps NA vs ρ (see doc/Caveats.md).
    """
    nx, ny, nz = rho.shape
    if np.ndim(step) == 0:
        sx = sy = sz = float(step)
    else:
        sx, sy, sz = (float(x) for x in np.asarray(step, dtype=np.float64).ravel()[:3])
    _deprecate_cpu_fft('fft_poisson_cpu')
    rho_k = np.fft.fftn(rho)
    kx = 2*np.pi * np.fft.fftfreq(nx, d=sx)
    ky = 2*np.pi * np.fft.fftfreq(ny, d=sy)
    kz = 2*np.pi * np.fft.fftfreq(nz, d=sz)
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing='ij')
    k2 = KX**2 + KY**2 + KZ**2;  k2[0,0,0] = 1.0
    V_k = 4.0*np.pi*COULOMB_CONST*rho_k / k2;  V_k[0,0,0] = 0.0
    return np.real(np.fft.ifftn(V_k)).astype(np.float32)


# ── gpyFFT (clFFT) helpers for FDBM — same stack as GridFF ────────────────────
_fdbm_fft_ctx = None

class _FDBMGpyFFT:
    """Reusable gpyFFT context for FDBM Poisson / convolution. Layout: host (nx,ny,nz), GPU (nz,ny,nx).

    Prefer constructing with AFMulator.ctx/queue so fast-S3 kernels share one device context.
    """
    def __init__(self, ctx=None, queue=None):
        import pyopencl.array as cl_array
        from spammm.utils import clUtils as clu
        clu.try_load_clFFT()
        if clu.FFT is None:
            raise RuntimeError(
                "gpyFFT/clFFT required for GPU FDBM FFT but failed to load. "
                "Install gpyfft, or set SPAMMM_AFM_CPU_FFT=1 for explicit NumPy path."
            )
        self.FFT = clu.FFT
        self.cl_array = cl_array
        if ctx is not None and queue is not None:
            self.ctx, self.queue = ctx, queue
        else:
            self.ctx, self.queue = clu.get_nvidia_device("nvidia")
            if self.ctx is None:
                raise RuntimeError(
                    "No NVIDIA OpenCL device for GPU FDBM FFT. "
                    "Set SPAMMM_AFM_CPU_FFT=1 for explicit NumPy path."
                )
        self._shape = None
        self._buf_a = None
        self._buf_b = None
        self._nxyz = 1.0
        self._KX = self._KY = self._KZ = None
        self._k2_inv = None
        self._k2_inv_cl = None  # GPU copy — avoid host get/set on every Poisson
        self._poisson_scale = np.float32(4.0 * np.pi * COULOMB_CONST)
        self._step = None
        self._plan_a = None  # cached gpyFFT plans (recreate only when shape changes)
        self._plan_b = None
        # Fast-S3 scratch (xyz float32)
        self._xyz_a = self._xyz_b = self._xyz_c = None
        self._xyz_tip_tot = self._xyz_tip_del = self._xyz_flip = None
        self._xyz_rho_scf = self._xyz_rho_diff = None
        self._xyz_E_pauli = self._xyz_E_es = None
        self._afm_prg = None  # AFMulator.prg for Round-2 kernels

    def bind_afm_program(self, prg):
        """Attach AFMulator OpenCL program (fdbm_* kernels) and cache kernel objects."""
        self._afm_prg = prg
        self._krn_fdbm_pad_roll_f32 = cl.Kernel(prg, 'fdbm_pad_roll_f32')
        self._krn_fdbm_xyz_to_fft_c64 = cl.Kernel(prg, 'fdbm_xyz_to_fft_c64')
        self._krn_fdbm_fft_real_to_xyz_f32 = cl.Kernel(prg, 'fdbm_fft_real_to_xyz_f32')

    @staticmethod
    def is_fft_friendly(n):
        n = int(n)
        if n <= 0:
            return False
        for p in (2, 3, 5, 7):
            while n % p == 0:
                n //= p
        return n == 1

    @staticmethod
    def round_fft_friendly(n, multiple=8):
        """Round up to multiple of `multiple` with only prime factors 2,3,5,7 (clFFT)."""
        n = int(((int(n) + multiple - 1) // multiple) * multiple)
        while not _FDBMGpyFFT.is_fft_friendly(n):
            n += multiple
        return n

    def ensure(self, shape, step=None):
        nx, ny, nz = [int(x) for x in shape]
        shape = (nx, ny, nz)
        for dim, name in zip(shape, ('nx', 'ny', 'nz')):
            if not self.is_fft_friendly(dim):
                raise RuntimeError(
                    f"GPU FDBM FFT: {name}={dim} not clFFT-friendly (prime factors must be 2,3,5,7 only). "
                    f"Use ModularPipeline grid rounding, or set SPAMMM_AFM_CPU_FFT=1 for explicit NumPy."
                )
        shape_fft = (nz, ny, nx)
        if self._shape != shape:
            self._buf_a = self.cl_array.Array(self.queue, shape_fft, dtype=np.complex64)
            self._buf_b = self.cl_array.Array(self.queue, shape_fft, dtype=np.complex64)
            self._plan_a = self.FFT(self.ctx, self.queue, self._buf_a, axes=(0, 1, 2))
            self._plan_b = self.FFT(self.ctx, self.queue, self._buf_b, axes=(0, 1, 2))
            self._xyz_a = self.cl_array.Array(self.queue, shape, dtype=np.float32)
            self._xyz_b = self.cl_array.Array(self.queue, shape, dtype=np.float32)
            self._xyz_c = self.cl_array.Array(self.queue, shape, dtype=np.float32)
            self._xyz_tip_tot = self.cl_array.Array(self.queue, shape, dtype=np.float32)
            self._xyz_tip_del = self.cl_array.Array(self.queue, shape, dtype=np.float32)
            self._xyz_flip = self.cl_array.Array(self.queue, shape, dtype=np.float32)
            self._xyz_rho_scf = self.cl_array.Array(self.queue, shape, dtype=np.float32)
            self._xyz_rho_diff = self.cl_array.Array(self.queue, shape, dtype=np.float32)
            self._xyz_E_pauli = self.cl_array.Array(self.queue, shape, dtype=np.float32)
            self._xyz_E_es = self.cl_array.Array(self.queue, shape, dtype=np.float32)
            self._shape = shape
            self._nxyz = float(nx * ny * nz)
            self._step = None  # force k-grid rebuild
        if step is not None and self._step != float(step):
            self._step = float(step)
            # k2 = kx²+ky²+kz² broadcast from 1-D vectors — the previous np.meshgrid
            # materialized 3 float64 full-grid arrays + f32 copies kept on self (~8 GB
            # host at ~200 Mvox) for what is only ever used as k2_inv on device.
            kx2 = (2.0 * np.pi * np.fft.fftfreq(nx, d=self._step)).astype(np.float32) ** 2
            ky2 = (2.0 * np.pi * np.fft.fftfreq(ny, d=self._step)).astype(np.float32) ** 2
            kz2 = (2.0 * np.pi * np.fft.fftfreq(nz, d=self._step)).astype(np.float32) ** 2
            k2 = kx2[None, None, :] + ky2[None, :, None] + kz2[:, None, None]   # (nz,ny,nx) f32, one full array
            k2[0, 0, 0] = 1.0
            np.divide(1.0, k2, out=k2)
            k2[0, 0, 0] = 0.0
            self._k2_inv_cl = self.cl_array.to_device(self.queue, np.ascontiguousarray(k2))

    def _gs3(self, shape=None):
        nx, ny, nz = self._shape if shape is None else shape
        return (nx, ny, nz), (8, 8, 4)

    def _to_gpu_complex(self, buf, arr_xyz):
        t = np.ascontiguousarray(np.asarray(arr_xyz, dtype=np.float32).transpose(2, 1, 0))
        buf.set(t.astype(np.complex64))

    def _from_gpu_real(self, buf):
        # This gpyFFT build: ifft(fft(x)) ≈ x (no extra nxyz factor; do NOT divide).
        c = buf.get()
        out = c.real.astype(np.float32)
        return np.ascontiguousarray(out.transpose(2, 1, 0))

    def _xyz_host_to_cl(self, dest_cl, arr_xyz):
        dest_cl.set(np.ascontiguousarray(arr_xyz, dtype=np.float32))

    def _xyz_cl_to_fft(self, xyz_cl, fft_buf):
        prg = self._afm_prg
        if prg is None:
            raise RuntimeError("_FDBMGpyFFT: bind_afm_program() required for device xyz→FFT path")
        gs, ls = self._gs3()
        nx, ny, nz = self._shape
        self._krn_fdbm_xyz_to_fft_c64(self.queue, gs, ls, getattr(xyz_cl, 'data', xyz_cl), fft_buf.data,
                                np.int32(nx), np.int32(ny), np.int32(nz))

    def _fft_real_to_xyz_cl(self, fft_buf, xyz_cl):
        prg = self._afm_prg
        gs, ls = self._gs3()
        nx, ny, nz = self._shape
        self._krn_fdbm_fft_real_to_xyz_f32(self.queue, gs, ls, fft_buf.data, getattr(xyz_cl, 'data', xyz_cl),
                                     np.int32(nx), np.int32(ny), np.int32(nz))

    def fft_forward(self, buf):
        plan = self._plan_a if buf is self._buf_a else self._plan_b
        event, = plan.enqueue(forward=True)
        event.wait()

    def fft_inverse(self, buf):
        plan = self._plan_a if buf is self._buf_a else self._plan_b
        event, = plan.enqueue(forward=False)
        event.wait()

    def poisson(self, rho, step):
        """Legacy API: Poisson on GPU, download V to host."""
        self.ensure(rho.shape, step=step)
        self._to_gpu_complex(self._buf_a, rho)
        self.fft_forward(self._buf_a)
        # k-space multiply on GPU (was: get → NumPy → set — ~100ms+ on large grids)
        self._buf_a *= self._poisson_scale * self._k2_inv_cl
        self._buf_a[0, 0, 0] = np.complex64(0)
        self.fft_inverse(self._buf_a)
        return self._from_gpu_real(self._buf_a)

    def corr_conj(self, a, b):
        """real(ifft(fft(a) * conj(fft(b)))) matching NumPy. Downloads to host."""
        self.ensure(a.shape)
        self._to_gpu_complex(self._buf_a, a)
        self._to_gpu_complex(self._buf_b, b)
        self.fft_forward(self._buf_a)
        self.fft_forward(self._buf_b)
        self._buf_a *= self._buf_b.conj()
        self.fft_inverse(self._buf_a)
        return self._from_gpu_real(self._buf_a)

    def conv(self, a, b):
        """real(ifft(fft(a) * fft(b))) matching NumPy. Downloads to host."""
        self.ensure(a.shape)
        self._to_gpu_complex(self._buf_a, a)
        self._to_gpu_complex(self._buf_b, b)
        self.fft_forward(self._buf_a)
        self.fft_forward(self._buf_b)
        self._buf_a *= self._buf_b
        self.fft_inverse(self._buf_a)
        return self._from_gpu_real(self._buf_a)

    def pad_roll_to_cl(self, src_xyz, target_shape, ox, oy, oz, rx, ry, rz, dest_cl=None):
        """Pad+roll tip into target grid on GPU. Returns xyz float cl_array."""
        self.ensure(target_shape)
        prg = self._afm_prg
        if prg is None:
            raise RuntimeError("pad_roll_to_cl needs bind_afm_program()")
        nx, ny, nz = [int(x) for x in target_shape]
        sx, sy, sz = [int(x) for x in src_xyz.shape]
        src_cl = self.cl_array.to_device(self.queue, np.ascontiguousarray(src_xyz, dtype=np.float32))
        if dest_cl is None:
            dest_cl = self._xyz_a
        gs, ls = self._gs3(target_shape)
        self._krn_fdbm_pad_roll_f32(
            self.queue, gs, ls,
            src_cl.data, np.int32(sx), np.int32(sy), np.int32(sz),
            getattr(dest_cl, 'data', dest_cl), np.int32(nx), np.int32(ny), np.int32(nz),
            np.int32(ox), np.int32(oy), np.int32(oz),
            np.int32(rx), np.int32(ry), np.int32(rz),
        )
        return dest_cl

    def flip3_cl(self, src_cl, dest_cl):
        prg = self._afm_prg
        gs, ls = self._gs3()
        nx, ny, nz = self._shape
        prg.fdbm_flip3_f32(self.queue, gs, ls, getattr(src_cl, 'data', src_cl), getattr(dest_cl, 'data', dest_cl),
                           np.int32(nx), np.int32(ny), np.int32(nz))
        return dest_cl

    def pauli_overlap_scaled_cl(self, rho_xyz_cl, tip_xyz_cl, step, A_pauli, beta_pauli, out_cl=None):
        """Pauli on device: overlap = dV*IFFT(FFT(ρ)·conj(FFT(tip))); then A·overlap^β. No 1/k²."""
        self.ensure(self._shape, step=step)
        prg = self._afm_prg
        if out_cl is None:
            out_cl = self._xyz_E_pauli
        dV = np.float32(float(step) ** 3)
        self._xyz_cl_to_fft(rho_xyz_cl, self._buf_a)
        self._xyz_cl_to_fft(tip_xyz_cl, self._buf_b)
        self.fft_forward(self._buf_a)
        self.fft_forward(self._buf_b)
        self._buf_a *= self._buf_b.conj()
        self.fft_inverse(self._buf_a)
        self._fft_real_to_xyz_cl(self._buf_a, out_cl)
        out_cl *= dV
        n = int(self._nxyz)
        prg.fdbm_scale_pauli_pow_f32(
            self.queue, (n,), (256,),
            out_cl.data, np.int32(n),
            np.float32(A_pauli), np.float32(beta_pauli), np.float32(1e-30),
        )
        return out_cl

    def es_fused_from_rho_cl(self, rho_diff_xyz_cl, tip_delta_xyz_cl, step, out_cl=None):
        """Fused ES: E = dV · IFFT( FFT(ρ_diff) · FFT(tip[::-1]) · 4πC/k² ). Stays on GPU."""
        self.ensure(self._shape, step=step)
        prg = self._afm_prg
        if out_cl is None:
            out_cl = self._xyz_E_es
        # tip_kernel = tip[::-1] (tip already rolled to (0,0,0)); Pauli tip untouched
        self.flip3_cl(tip_delta_xyz_cl, self._xyz_flip)
        self._xyz_cl_to_fft(rho_diff_xyz_cl, self._buf_a)
        self._xyz_cl_to_fft(self._xyz_flip, self._buf_b)
        self.fft_forward(self._buf_a)
        self.fft_forward(self._buf_b)
        dV = float(step) ** 3
        scale = np.float32(self._poisson_scale * dV)
        n = int(self._nxyz)
        prg.fdbm_mul_poisson_tip_c64(
            self.queue, (n,), (256,),
            self._buf_a.data, self._buf_b.data, self._k2_inv_cl.data,
            scale, np.int32(n),
        )
        self.fft_inverse(self._buf_a)
        self._fft_real_to_xyz_cl(self._buf_a, out_cl)
        return out_cl


def _get_fdbm_fft(ctx=None, queue=None):
    """Return shared gpyFFT helper. Pass AFMulator ctx/queue for fast-S3 (same device)."""
    global _fdbm_fft_ctx
    if ctx is not None and queue is not None:
        if _fdbm_fft_ctx is None or getattr(_fdbm_fft_ctx, 'ctx', None) is not ctx:
            _fdbm_fft_ctx = _FDBMGpyFFT(ctx=ctx, queue=queue)
        return _fdbm_fft_ctx
    if _fdbm_fft_ctx is None:
        _fdbm_fft_ctx = _FDBMGpyFFT()
    return _fdbm_fft_ctx


def fft_poisson(rho, step):
    """FFT Poisson solver: V(r) from charge density rho(r).

    Default: gpyFFT (GPU). Set SPAMMM_AFM_CPU_FFT=1 for NumPy (explicit; no silent fallback).
    """
    if afm_use_cpu_fft():
        return fft_poisson_cpu(rho, step)
    return _get_fdbm_fft().poisson(rho, step)


def _prime_factorization(n):
    """Return prime factorization of n as a dict {prime: exponent}."""
    n = int(n)
    factors = {}
    for p in range(2, n + 1):
        while n % p == 0:
            factors[p] = factors.get(p, 0) + 1
            n //= p
        if n == 1:
            break
    return factors


def plan_fft_friendly_grid(atomPos, step, margin, z_vac):
    """Explicit FFT-friendly grid planner for FFT-consuming paths (FDBM Poisson/convolution).

    Builds a COM-centered XY, z-symmetric (about molecular plane) grid with FFT-friendly
    dimensions (multiples of 8, prime factors 2/3/5/7 only via ``round_fft_friendly``).
    Verifies friendliness explicitly and raises ``ValueError`` with the prime factorization
    if any dimension is not clFFT-friendly — never silently falls back to CPU FFT.

    Args:
        atomPos: (natoms, 3+) atom positions [Å]
        step: isotropic grid spacing [Å]
        margin: xy margin around molecule bbox [Å]
        z_vac: half-vacuum extent above/below molecular plane [Å]
    Returns:
        (grid_spec, origin, ngrid, step) where grid_spec is a dict with
        'origin', 'ngrid', 'dA', 'dB', 'dC'; ngrid is (nx, ny, nz) int tuple.
    Raises:
        ValueError: if any rounded dimension is not FFT-friendly (with prime factorization).
    """
    atomPos = np.asarray(atomPos, dtype=np.float64)
    step = float(step); margin = float(margin); z_vac = float(z_vac)
    com = atomPos.mean(axis=0)
    mol_z = float(atomPos[:, 2].mean())
    x0 = float(atomPos[:, 0].min()) - margin
    x1 = float(atomPos[:, 0].max()) + margin
    y0 = float(atomPos[:, 1].min()) - margin
    y1 = float(atomPos[:, 1].max()) + margin
    z0, z1 = mol_z - z_vac, mol_z + z_vac
    nx = _FDBMGpyFFT.round_fft_friendly(int(np.ceil((x1 - x0) / step)) + 1)
    ny = _FDBMGpyFFT.round_fft_friendly(int(np.ceil((y1 - y0) / step)) + 1)
    nz = _FDBMGpyFFT.round_fft_friendly(int(np.ceil((z1 - z0) / step)) + 1)
    # Verify friendliness — fail fast with prime factorization, never silently fall back
    for dim, name in zip((nx, ny, nz), ('nx', 'ny', 'nz')):
        if not _FDBMGpyFFT.is_fft_friendly(dim):
            factors = _prime_factorization(dim)
            raise ValueError(
                f"plan_fft_friendly_grid: {name}={dim} is not clFFT-friendly "
                f"(prime factors must be 2,3,5,7 only). Factorization: {factors}"
            )
    origin = np.array([com[0] - 0.5 * nx * step, com[1] - 0.5 * ny * step, mol_z - 0.5 * nz * step],
                      dtype=np.float64)
    ngrid = (int(nx), int(ny), int(nz))
    grid_spec = {
        'origin': origin, 'ngrid': ngrid,
        'dA': [step, 0.0, 0.0], 'dB': [0.0, step, 0.0], 'dC': [0.0, 0.0, step],
    }
    return grid_spec, origin, ngrid, step

def build_gaussian_tip(grid_shape, step, sigma):
    """Build normalized Gaussian tip density kernel with FFT wrap-around. Returns (nx,ny,nz) float64."""
    nx, ny, nz = grid_shape
    rx = np.where(np.arange(nx) <= nx//2, np.arange(nx), np.arange(nx) - nx).astype(np.float64) * step
    ry = np.where(np.arange(ny) <= ny//2, np.arange(ny), np.arange(ny) - ny).astype(np.float64) * step
    rz = np.where(np.arange(nz) <= nz//2, np.arange(nz), np.arange(nz) - nz).astype(np.float64) * step
    RX, RY, RZ = np.meshgrid(rx, ry, rz, indexing='ij')
    R2 = RX**2 + RY**2 + RZ**2
    kernel = (1.0 / (2*np.pi*sigma**2)**1.5) * np.exp(-R2 / (2*sigma**2))
    dV = step**3
    tip_int = kernel.sum() * dV
    print(f"  Tip kernel: integral={tip_int:.6f} (should be ~1.0), max={kernel.max():.4f} e/Å³")
    return kernel

def _interp3(g, coords):
    """Trilinear interpolation of 3D grid g at fractional coords (N,3). Returns (N,) float32."""
    from scipy.ndimage import map_coordinates
    return _mc(g, coords.T, order=1, mode='nearest').reshape(coords.shape[:-1]).astype(np.float32)

def get_tip_kernel(rho_t):
    """
    Prepare tip density kernel for convolution.
    Reverse the tip density (for correlation) and roll to center it at index (0,0,0).
    """
    nx, ny, nz = rho_t.shape
    rho_t_rev = rho_t[::-1, ::-1, ::-1]
    return np.roll(np.roll(np.roll(rho_t_rev, -(nx//2), axis=0), -(ny//2), axis=1), -(nz//2), axis=2)

def get_pauli_convolution(rho_s, rho_t, dV, A_pauli=16.0, beta_pauli=1.0):
    """
    Compute Pauli repulsion field using FFT convolution.
    E_pauli = A_pauli * dV * (rho_s**beta * rho_t**beta)
    """
    if beta_pauli != 1.0:
        rho_s = rho_s**beta_pauli
        rho_t = rho_t**beta_pauli
    
    rho_s_k = np.fft.fftn(rho_s.astype(np.float64))
    kernel  = get_tip_kernel(rho_t)
    rho_t_k = np.fft.fftn(kernel.astype(np.float64))
    
    conv = np.real(np.fft.ifftn(rho_s_k * rho_t_k))
    return (A_pauli * dV * conv).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
# Fireball SCF + density projection
# ═══════════════════════════════════════════════════════════════════════════════

def run_fireball_scf(xyz_path, fdata_dir, nscf=200, verbosity=0):
    """
    Run Fireball SCF on molecule from xyz_path.
    Returns dict with keys: atomTypes, atomPos, rho_sparse, neighs, q_mulliken, natoms.
    NOTE: changes cwd to tests/pyFireball temporarily (Fireball requirement).
    """
    import spammm.FireCore as fc
    _root = os.path.realpath(os.path.join(os.path.dirname(__file__), '..', '..'))
    _fball_cwd = os.path.join(_root, 'tests', 'pyFireball')
    orig_cwd = os.getcwd()
    os.chdir(_fball_cwd)
    # Ensure Fdata symlink
    fdata_local = os.path.join(_fball_cwd, 'Fdata')
    if not os.path.exists(os.path.join(fdata_local, 'info.dat')):
        if os.path.lexists(fdata_local):
            os.unlink(fdata_local)
        os.symlink(fdata_dir, fdata_local)
        print(f"Created Fdata symlink → {fdata_dir}")
    # Parse xyz
    with open(xyz_path) as f:
        lines = f.readlines()
    natoms = int(lines[0])
    atomTypes = []; atomPos = []
    for line in lines[2:2+natoms]:
        p = line.split()
        atomTypes.append(ELEM_Z[p[0]])
        atomPos.append([float(p[1]), float(p[2]), float(p[3])])
    atomTypes = np.array(atomTypes, dtype=np.int32)
    atomPos   = np.array(atomPos,   dtype=np.float64)
    print(f"Fireball SCF: {natoms} atoms  z=[{atomPos[:,2].min():.2f},{atomPos[:,2].max():.2f}]")
    fc.setVerbosity(verbosity)
    fc.preinit()
    fc.init(atomTypes, atomPos)
    fc.SCF(atomPos, nmax_scf=nscf)
    dims   = fc.get_HS_dims()
    neighs = fc.get_HS_neighs(dims)
    neighs = fc.get_rho_sparse(dims, data=neighs)
    rho_sparse = neighs.rho
    print(f"rho_sparse shape={rho_sparse.shape}  |max|={np.abs(rho_sparse).max():.4f}")
    # Mulliken charges
    charges2d = np.zeros((natoms, 1), dtype=np.float64)
    fc.getCharges(charges2d)
    q_pop = charges2d[:,0]
    z_val = np.array([Z_TO_ZVAL.get(int(z), int(z)) for z in atomTypes], dtype=float)
    q_mulliken = (q_pop - z_val).astype(np.float32)
    print(f"Mulliken charges: sum={q_mulliken.sum():.4f}  range=[{q_mulliken.min():.3f},{q_mulliken.max():.3f}]")
    os.chdir(orig_cwd)
    return dict(atomTypes=atomTypes, atomPos=atomPos, rho_sparse=rho_sparse,
                neighs=neighs, q_mulliken=q_mulliken, natoms=natoms)


def setup_density_grid(atomPos, step=0.1, margin=4.0, z_extra=6.0, block=8):
    """
    Setup 3D grid spec for density projection.
    Grid dimensions are rounded up to multiples of block for GPU performance.
    Margin is increased to accommodate rounding, ensuring at least specified margin around molecule.
    Returns (grid_spec, origin, ngrid).
    """
    pos_min_raw = atomPos.min(axis=0) - margin
    pos_max_raw = atomPos.max(axis=0) + np.array([margin, margin, margin + z_extra])
    span_raw = pos_max_raw - pos_min_raw
    ngrid_raw = np.ceil(span_raw / step)
    ngrid = (np.ceil(ngrid_raw / block).astype(int) * block)
    total_span = ngrid * step
    # Center grid on molecule, extending equally on both sides to accommodate rounding
    origin = (0.5*(pos_min_raw + pos_max_raw) - 0.5*total_span).astype(np.float32)
    grid_spec = {
        'origin': origin,
        'dA': [step, 0., 0.], 'dB': [0., step, 0.], 'dC': [0., 0., step],
        'ngrid': ngrid.astype(int),
    }
    return grid_spec, origin, ngrid


def _onsite_occ(Z):
    """Neutral-atom valence occupations for (s, py, pz, px) kernel convention."""
    if Z == 1:  return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    if Z == 6:  return np.array([2.0, 2.0/3, 2.0/3, 2.0/3], dtype=np.float32)
    if Z == 7:  return np.array([2.0, 1.0, 1.0, 1.0], dtype=np.float32)
    if Z == 8:  return np.array([2.0, 4.0/3, 4.0/3, 4.0/3], dtype=np.float32)
    return np.array([float(Z_TO_ZVAL.get(int(Z), int(Z))), 0.0, 0.0, 0.0], dtype=np.float32)


def build_neutral_atom_rho(atomTypes, neighs, natoms):
    """Build neutral-atom (promolecule) on-site density matrix matching rho_sparse shape."""
    rho_na = np.zeros_like(neighs.rho, dtype=np.float32)
    neigh_j = neighs.neigh_j.reshape(natoms, -1)
    for i in range(natoms):
        slots = np.where(neigh_j[i] == (i+1))[0]
        if len(slots) == 0:
            raise RuntimeError(f"No self-neighbor slot for atom i={i}")
        iself = int(slots[0])
        occ = _onsite_occ(int(atomTypes[i]))
        rho_na[i, iself, :, :] = 0.0
        for k in range(4):
            rho_na[i, iself, k, k] = occ[k]
    return rho_na


def project_density_grids(rho_sparse, rho_na_sparse, neighs, atomTypes, atomPos, grid_spec,
                          fdata_basis_dir, step=0.15, proj_kwargs=None, verbosity=0):
    """
    Project SCF and neutral-atom densities onto grid.
    Returns (rho_grid, rho_na_grid, rho_diff, projector).
    proj_kwargs: dict passed to GridProjector and .project() (e.g. use_tiled, debug flags).
    """
    from spammm.quantum.DFTB import Grid_dftb as ocl_grid
    if proj_kwargs is None:
        proj_kwargs = {}
    # Extract GridProjector constructor kwargs
    gp_kw = {k: proj_kwargs[k] for k in
             ['debug_early_exit','debug_clear_only','debug_return0',
              'debug_read_task','debug_read_grid'] if k in proj_kwargs}
    projector = ocl_grid.GridProjector(fdata_dir=fdata_basis_dir, verbosity=verbosity, **gp_kw)
    projector.load_basis(sorted(set(atomTypes.tolist())))
    atoms_dict = {
        'pos':  atomPos,
        'Rcut': np.array([RCUT_DEFAULT.get(int(z), 4.5) for z in atomTypes]),
        'type': atomTypes,
    }
    use_tiled = proj_kwargs.get('use_tiled', True)
    nMaxAtom  = proj_kwargs.get('nMaxAtom', 64)
    tasks     = proj_kwargs.get('tasks', None)
    print("Projecting SCF density to grid...")
    rho_grid = projector.project(rho_sparse, neighs, atoms_dict, grid_spec,
                                  tasks=tasks, nMaxAtom=nMaxAtom, use_tiled=use_tiled)
    dV = step**3
    print(f"rho_grid shape={rho_grid.shape} range=[{rho_grid.min():.5f},{rho_grid.max():.5f}]")
    print(f"  Integrated electrons = {rho_grid.sum()*dV:.2f}")
    print("Projecting neutral-atom density...")
    rho_na_grid = projector.project(rho_na_sparse, neighs, atoms_dict, grid_spec,
                                     tasks=tasks, nMaxAtom=nMaxAtom, use_tiled=use_tiled)
    rho_diff = (rho_grid - rho_na_grid).astype(np.float32)
    print(f"rho_na_grid: range=[{rho_na_grid.min():.5f},{rho_na_grid.max():.5f}] integral={rho_na_grid.sum()*dV:.2f} e")
    print(f"rho_diff: range=[{rho_diff.min():.5f},{rho_diff.max():.5f}] integral={rho_diff.sum()*dV:.2f} e")
    return rho_grid, rho_na_grid, rho_diff, projector


# ═══════════════════════════════════════════════════════════════════════════════
# FDBM force field computation
# ═══════════════════════════════════════════════════════════════════════════════

def compute_fdbm_forcefield(rho_grid, V_ES, origin, step, atomPos,
                             scan_xs, scan_ys, probe_heights, mol_z=0.0,
                             A_pauli=16.0, C6_CO=30.0, q_CO=-0.05, sigma_tip=0.7,
                             force_model='fdbm', es_model='poisson', q_mulliken=None,
                             rho_smooth=None):
    """
    Compute FDBM/gradient forces on scan grid.
    Returns dict with keys: FEs_raw, Fz_raw, F_pauli, F_vdw, F_es,
        grads_E_Pauli, grads_E_ES (or grads_rho, grads_VES for gradient model),
        E_Pauli_field, E_ES_field (only for fdbm model).
    """
    from scipy.ndimage import gaussian_filter
    nx_d, ny_d, nz_d = rho_grid.shape
    dV = step**3
    nx_s = len(scan_xs);  ny_s = len(scan_ys);  nz = len(probe_heights)
    natoms = len(atomPos)
    # Scan positions
    XX, YY, ZZ = np.meshgrid(scan_xs, scan_ys, probe_heights + mol_z, indexing='ij')
    flat_pos = np.stack([XX.ravel(), YY.ravel(), ZZ.ravel()], axis=1)
    grid_c = (flat_pos - origin) / step
    # Smooth density (for gradient model fallback)
    if rho_smooth is None:
        sigma_elec = 0.8 / step
        rho_smooth = gaussian_filter(rho_grid.astype(np.float64), sigma=sigma_elec).astype(np.float32)
    result = {}
    if force_model == 'fdbm':
        print(f"  Tip model: Gaussian sigma={sigma_tip:.2f} Å")
        rho_tip_kernel = build_gaussian_tip((nx_d, ny_d, nz_d), step, sigma_tip)
        print("  FFT convolution: Pauli (density overlap) and ES (tip in Hartree)...")
        fft_rho_s   = np.fft.rfftn(rho_grid.astype(np.float64))
        fft_rho_tip = np.fft.rfftn(rho_tip_kernel)
        fft_VES     = np.fft.rfftn(V_ES.astype(np.float64))
        E_Pauli_field = (A_pauli * dV * np.fft.irfftn(fft_rho_s * fft_rho_tip, s=(nx_d, ny_d, nz_d))).astype(np.float32)
        E_ES_field    = (q_CO    * dV * np.fft.irfftn(fft_VES   * fft_rho_tip, s=(nx_d, ny_d, nz_d))).astype(np.float32)
        print(f"  E_Pauli field: range=[{E_Pauli_field.min():.4f},{E_Pauli_field.max():.4f}] eV")
        print(f"  E_ES field:    range=[{E_ES_field.min():.4f},{E_ES_field.max():.4f}] eV")
        print("  Computing total energy field and gradient (optimized: one gradient computation)...")
        # Compute total energy and gradient once
        E_total = E_Pauli_field + E_ES_field
        print(f"  E_total range: [{E_total.min():.4f},{E_total.max():.4f}] eV")
        # GPU gradient computation: compute_gradient_cl returns (Fx,Fy,Fz,E) where F = -grad(E)
        # So we need to negate to get gradients: grad = -F
        grads_cl_total = self.compute_gradient_cl(E_total, step, bAlloc=True)
        # Extract gradients (negate forces): grad = -F
        grads_total = [-grads_cl_total[..., a].astype(np.float32) for a in range(3)]
        result['E_Pauli_field'] = E_Pauli_field
        result['E_ES_field']    = E_ES_field
        result['grads_E_Pauli'] = grads_total  # Total gradient contains both Pauli and ES
        result['grads_E_ES']    = grads_total  # Same total gradient (for backward compat)
        result['grads_total']   = grads_total  # New: explicit total gradient
    else:
        print("  Computing gradient-based Pauli force (old model) using GPU (optimized: one gradient computation)...")
        # Compute total potential: A_pauli * rho_smooth + q_CO * V_ES
        E_total = A_pauli * rho_smooth + q_CO * V_ES
        print(f"  E_total range: [{E_total.min():.4f},{E_total.max():.4f}] eV")
        # Compute gradient of total potential once
        grads_cl_total = self.compute_gradient_cl(E_total, step, bAlloc=True)
        # Extract gradients (negate forces): grad = -F
        grads_total = [-grads_cl_total[..., a].astype(np.float32) for a in range(3)]
        result['grads_rho'] = grads_total  # Total gradient (for backward compat)
        result['grads_VES'] = grads_total  # Total gradient (for backward compat)
        result['grads_total'] = grads_total  # New: explicit total gradient
    # Interpolate forces at scan positions
    print("  Interpolating forces at scan positions...")
    F_pauli = np.zeros((flat_pos.shape[0], 3), dtype=np.float32)
    F_vdw   = np.zeros((flat_pos.shape[0], 3), dtype=np.float32)
    F_es    = np.zeros((flat_pos.shape[0], 3), dtype=np.float32)
    if force_model == 'fdbm':
        # Use total gradient for both Pauli and ES (gradient of E_total = gradient of E_Pauli + E_ES)
        for a in range(3):
            F_pauli[:,a] = -_interp3(grads_total[a], grid_c)
        # ES is included in total gradient, set to zero for accounting
        # In practice, F_pauli now contains both Pauli and ES forces
    else:
        # Use total gradient for gradient model
        for a in range(3):
            F_pauli[:,a] = -_interp3(grads_total[a], grid_c)
        if es_model != 'poisson':
            # For non-poisson ES model, still use direct atom loop (ES not in gradient)
            RA2_ES = 2.0**2
            for ia in range(natoms):
                dr = flat_pos - atomPos[ia]; r2 = np.sum(dr**2, axis=1); r3_es = (r2 + RA2_ES)**1.5
                for a in range(3):
                    F_es[:,a] += COULOMB_CONST * q_mulliken[ia] * q_CO * dr[:,a] / r3_es
    # London C6/r^6 atom sum
    print("  Atom loop: London vdW...")
    RA2_VDW = 1.5**2
    for ia in range(natoms):
        dr = flat_pos - atomPos[ia]; r2 = np.sum(dr**2, axis=1); r8 = (r2 + RA2_VDW)**4
        for a in range(3):
            F_vdw[:,a] -= C6_CO * 6.0 * dr[:,a] / r8
    F_fdbm = np.zeros((flat_pos.shape[0], 4), dtype=np.float32)
    F_fdbm[:,:3] = F_pauli + F_vdw + F_es
    FEs_raw = F_fdbm.reshape(nx_s, ny_s, nz, 4)
    Fz_raw  = FEs_raw[:,:,:,2]
    print(f"Fz_raw: min={Fz_raw.min():.4f}  max={Fz_raw.max():.4f}  mean={Fz_raw.mean():.4f} eV/Å")
    result.update(FEs_raw=FEs_raw, Fz_raw=Fz_raw,
                  F_pauli=F_pauli.reshape(nx_s,ny_s,nz,3),
                  F_vdw=F_vdw.reshape(nx_s,ny_s,nz,3),
                  F_es=F_es.reshape(nx_s,ny_s,nz,3),
                  rho_smooth=rho_smooth)
    return result


def make_fdbm_force_func(origin, step, grads_list_pauli, grads_list_es, atomPos,
                          C6_CO=30.0, force_model='fdbm',
                          A_pauli=16.0, q_CO=-0.05,
                          grads_rho=None, grads_VES=None, es_model='poisson', q_mulliken=None):
    """
    Return a callable force_func(positions) → (N,3) float32
    for use in pp_relax_2d.
    """
    RA2_VDW = 1.5**2
    natoms = len(atomPos)
    def force_func(positions):
        gc = (positions - origin) / step
        F = np.zeros((len(positions), 3), dtype=np.float64)
        if force_model == 'fdbm':
            for a in range(3):
                F[:,a] += -_interp3(grads_list_pauli[a], gc).astype(np.float64)
                F[:,a] += -_interp3(grads_list_es[a],    gc).astype(np.float64)
        else:
            for a in range(3):
                F[:,a] += -A_pauli * _interp3(grads_rho[a], gc).astype(np.float64)
            if es_model == 'poisson':
                for a in range(3):
                    F[:,a] += -q_CO * _interp3(grads_VES[a], gc).astype(np.float64)
        for ia in range(natoms):
            dr = positions - atomPos[ia]; r2 = np.sum(dr**2, axis=1); r8 = (r2 + RA2_VDW)**4
            for a in range(3):
                F[:,a] -= C6_CO * 6.0 * dr[:,a] / r8
        return F.astype(np.float32)
    return force_func


def pp_relax_2d(force_func, scan_xs, scan_ys, probe_heights, mol_z=0.0,
                K_LAT=0.03, N_RELAX=30, PP_MARGIN=2.0, step=0.15):
    """
    2D lateral PP relaxation per height slice.
    force_func(positions_Nx3) → (N,3) forces.
    Returns (FEs_relax, tip_disp) where:
        FEs_relax: (nx_s, ny_s, nz, 4) forces at relaxed positions
        tip_disp: dict with 'dx' (nx_s, ny_s, nz) and 'dy' (nx_s, ny_s, nz) displacement arrays
    """
    from scipy.ndimage import map_coordinates as _mc
    nx_s = len(scan_xs); ny_s = len(scan_ys); nz = len(probe_heights)
    XX2, YY2 = np.meshgrid(scan_xs, scan_ys, indexing='ij')
    # Force-map grid with lateral margin
    pp_x0 = scan_xs[0] - PP_MARGIN;  pp_x1 = scan_xs[-1] + PP_MARGIN
    pp_y0 = scan_ys[0] - PP_MARGIN;  pp_y1 = scan_ys[-1] + PP_MARGIN
    pp_nx = int(np.ceil((pp_x1 - pp_x0) / step)) + 1
    pp_ny = int(np.ceil((pp_y1 - pp_y0) / step)) + 1
    pp_xs = pp_x0 + np.arange(pp_nx) * step
    pp_ys = pp_y0 + np.arange(pp_ny) * step
    PP_X, PP_Y = np.meshgrid(pp_xs, pp_ys, indexing='ij')
    def _interp2d(F2d, px, py):
        cx = np.clip((px - pp_x0) / step, 0, F2d.shape[0]-1.001)
        cy = np.clip((py - pp_y0) / step, 0, F2d.shape[1]-1.001)
        return _mc(F2d, [cx.ravel(), cy.ravel()], order=1, mode='nearest').reshape(px.shape).astype(np.float32)
    FEs_relax = np.zeros((nx_s, ny_s, nz, 4), dtype=np.float32)
    tip_disp = {'dx': np.zeros((nx_s, ny_s, nz), dtype=np.float32),
                'dy': np.zeros((nx_s, ny_s, nz), dtype=np.float32)}
    for iz in range(nz):
        probe_z = probe_heights[iz] + mol_z
        PP_Z = np.full_like(PP_X, probe_z)
        pp_flat = np.stack([PP_X.ravel(), PP_Y.ravel(), PP_Z.ravel()], axis=1)
        debug_print(1, f"  iz={iz:2d} h={probe_heights[iz]:.1f} Å  probe_z={probe_z:.2f} Å  building {pp_nx}x{pp_ny} force map...")
        FF = force_func(pp_flat)
        FF_x = FF[:,0].reshape(pp_nx, pp_ny)
        FF_y = FF[:,1].reshape(pp_nx, pp_ny)
        FF_z = FF[:,2].reshape(pp_nx, pp_ny)
        probe_x = XX2.astype(np.float32).copy()
        probe_y = YY2.astype(np.float32).copy()
        vx = np.zeros_like(probe_x); vy = np.zeros_like(probe_y)
        for _ in range(N_RELAX):
            Fx_s = _interp2d(FF_x, probe_x, probe_y) - K_LAT*(probe_x - XX2)
            Fy_s = _interp2d(FF_y, probe_x, probe_y) - K_LAT*(probe_y - YY2)
            vx = 0.8*vx + 0.3*Fx_s;  probe_x += vx*0.3
            vy = 0.8*vy + 0.3*Fy_s;  probe_y += vy*0.3
        # Store displacement (final - initial position)
        tip_disp['dx'][:,:,iz] = probe_x - XX2
        tip_disp['dy'][:,:,iz] = probe_y - YY2
        FEs_relax[:,:,iz,0] = _interp2d(FF_x, probe_x, probe_y)
        FEs_relax[:,:,iz,1] = _interp2d(FF_y, probe_x, probe_y)
        FEs_relax[:,:,iz,2] = _interp2d(FF_z, probe_x, probe_y)
    Fz_relax = FEs_relax[:,:,:,2]
    debug_print(1, f"Fz_relax: min={Fz_relax.min():.4f}  max={Fz_relax.max():.4f}  mean={Fz_relax.mean():.4f} eV/Å")
    return FEs_relax, tip_disp


def pp_relax_2d_cl(afmulator, F_total, origin, step,
                   scan_xs, scan_ys, probe_heights, mol_z=0.0,
                   K_LAT=0.5, dpos0=None, stiffness=None, relax_pars=None,
                   ppm_mode=True):
    """
    Backward-compat wrapper: calls AFMulator.setup_fdbm_grid + scan_fdbm.
    Prefer calling those methods directly for repeated scans (avoids re-uploading image).

    ppm_mode=True:  physical PPM with radial CO bond (L≈3–4 Å, K_RAD stiff in eV/Å²).
    ppm_mode=False: simplified harmonic, probe pinned at scan heights.
    K_LAT in eV/Å² (0.03 ≈ 0.5 N/m). See stiffness_Nm_to_eVA2().
    """
    afmulator.setup_fdbm_grid(F_total, origin, step)
    FEs_relax, tip_disp = afmulator.scan_fdbm(
        scan_xs, scan_ys, probe_heights, mol_z=mol_z,
        ppm_mode=ppm_mode, K_LAT=K_LAT,
        stiffness=stiffness, dpos0=dpos0, relax_pars=relax_pars
    )
    return FEs_relax, tip_disp


# ═══════════════════════════════════════════════════════════════════════════════
# FDBM AFM field computation helpers
# ═══════════════════════════════════════════════════════════════════════════════

# Pauli parameters fitted against Ez reference z-scans with **Gaussian tip** overlap (sigma=0.7 Å)
# E_pauli = A_pauli * overlap_raw^beta_pauli
# Fit method: global log-log linear regression over all curves pooled per method
# Fit range: z = 1.7–2.3 Å above target atoms
# Molecules: C2H4, CH2O, H2O, NH3, CH2NH, benzene, pyridine, pyrrole, PTCDA
# See: tests/ref_data/Ez_FDBM/pauli_fit_results.json
#
# SSOT for FDBM **evaluation** (AFM images / panel-fukui / CLI): pick the entry for
# the active basis and keep it fixed across molecules. Do NOT override per molecule.
#
# **Fit vs evaluate (HARD):**
#   - Fitting scripts may search A,β (and write reports / PTCDA_PAULI_FIT-like tables).
#   - Simulation/evaluation must use these transferable defaults until USER promotes a
#     new global fit into this dict. Never special-case PTCDA (or any mol) in eval paths.
#
# WARNING: Gaussian-tip heritage for some entries — for real CO_O / H2O_O tips, re-fit
# with AFM_utils._fit_pauli_powerlaw vs Kriging/DFT, then update THIS dict (global),
# do not branch in panel code. See tests/SPM/testplot_kriging_vs_fdbm_cube.py --fit_pauli.
PAULI_FITTED_DEFAULTS = {
    'mio-1-1':    {'A': 155.33, 'beta': 1.5507},   # global log-log fit, R²=0.963, 120 points
    '3ob-3-1':    {'A': 124.84, 'beta': 1.4330},   # global log-log fit, R²=0.961, 120 points  ← CLI default
    'pyscf_6-31g*': {'A': 39.53, 'beta': 1.1544},  # avg of PBE (A=39.95,β=1.169) & B3LYP (A=39.11,β=1.140), R²≈0.94
    # Old values (pentacene single-atom fit, kept for reference):
    # 'mio-1-1':    {'A': 787.22, 'beta': 1.2371},
    # '3ob-3-1':    {'A': 509.28, 'beta': 1.0586},
    'pyscf_sto-3g': {'A': 1.15, 'beta': 0.36},  # fitted for pentacene atom 0, pySCF sto-3g, fit range 3.0-6.0 Å
}

def compute_pauli_overlap_cpu(rho_grid, rho_tip_total, step, tip_rolled=False):
    """CPU NumPy Pauli overlap (parity / backup). DEPRECATED — fused GPU path is stage3_fdbm_fields_fast."""
    _deprecate_cpu_fft('compute_pauli_overlap_cpu')
    dV = step**3
    overlap_raw = dV * np.real(np.fft.ifftn(np.fft.fftn(rho_grid) * np.conj(np.fft.fftn(rho_tip_total)))).astype(np.float32)
    return np.clip(overlap_raw, 1e-30, None)


def compute_pauli_overlap(rho_grid, rho_tip_total, step, tip_rolled=False):
    """Compute raw Pauli overlap via FFT cross-correlation (A=1, beta=1).

    overlap(R) = dV * IFFT(FFT(rho_grid) * conj(FFT(rho_tip)))
    Default: gpyFFT. SPAMMM_AFM_CPU_FFT=1 → NumPy (explicit).
    tip_rolled=True: tip already has O at index (0,0,0).
    """
    dV = step**3
    if afm_use_cpu_fft():
        return compute_pauli_overlap_cpu(rho_grid, rho_tip_total, step, tip_rolled=tip_rolled)
    overlap_raw = (dV * _get_fdbm_fft().corr_conj(rho_grid, rho_tip_total)).astype(np.float32)
    return np.clip(overlap_raw, 1e-30, None)


def scale_pauli_field(overlap_raw, step, A_pauli, beta_pauli, return_grads=True):
    """Scale raw overlap into energy field: E_pauli = A_pauli * overlap^beta_pauli.

    Args:
        overlap_raw: (nx, ny, nz) raw overlap field
        step: grid spacing
        A_pauli: Pauli amplitude parameter
        beta_pauli: Pauli exponent parameter
        return_grads: if True, compute and return gradients (default True for backward compat)

    Returns:
        E_pauli: (nx, ny, nz) Pauli energy field
        grads: (nx, ny, nz, 3) Pauli gradients (if return_grads=True)
    """
    E_pauli = A_pauli * (overlap_raw ** beta_pauli)
    if return_grads:
        grads = np.stack([np.gradient(E_pauli, step, axis=i) for i in range(3)], axis=-1)
        return E_pauli, grads
    return E_pauli


def compute_pauli_field(rho_grid, rho_tip_total, step, A_pauli=1.0, beta_pauli=1.0, tip_rolled=False):
    """Compute Pauli repulsion field via FFT cross-correlation.

    Convenience wrapper: compute_pauli_overlap then scale_pauli_field.
    Default A=1, beta=1 returns raw overlap as energy field.
    Returns (E_pauli_field, grads_E_pauli) where grads shape is (nx,ny,nz,3).
    """
    overlap_raw = compute_pauli_overlap(rho_grid, rho_tip_total, step, tip_rolled=tip_rolled)
    return scale_pauli_field(overlap_raw, step, A_pauli, beta_pauli)

def compute_es_conv_field_cpu(V_ES, rho_tip_delta, step, tip_rolled=False, return_grads=True):
    """CPU NumPy ES convolution (parity / backup). DEPRECATED — fused GPU path is stage3_fdbm_fields_fast."""
    _deprecate_cpu_fft('compute_es_conv_field_cpu')
    dV = step**3
    nx_t, ny_t, nz_t = rho_tip_delta.shape
    flipped = rho_tip_delta[::-1, ::-1, ::-1]
    if tip_rolled:
        tip_kernel = flipped
    else:
        tip_kernel = np.roll(np.roll(np.roll(flipped, -(nx_t // 2), axis=0), -(ny_t // 2), axis=1), -(nz_t // 2), axis=2)
    E_es = dV * np.real(np.fft.ifftn(np.fft.fftn(V_ES) * np.fft.fftn(tip_kernel))).astype(np.float32)
    if return_grads:
        grads = np.stack([np.gradient(E_es, step, axis=i) for i in range(3)], axis=-1)
        return E_es, grads
    return E_es


def compute_es_conv_field(V_ES, rho_tip_delta, step, tip_rolled=False, return_grads=True):
    """Electrostatic energy from tip delta-density vs sample potential.

    Physical cross-correlation: E(R)=∫ V(r) ρ_tip(r−R) dr.
    Implemented as convolution with spatially reversed tip:
      E = IFFT( FFT(V) * FFT(tip[::-1,::-1,::-1]) )
    Default: gpyFFT. SPAMMM_AFM_CPU_FFT=1 → NumPy (explicit).
    """
    if afm_use_cpu_fft():
        return compute_es_conv_field_cpu(V_ES, rho_tip_delta, step, tip_rolled=tip_rolled, return_grads=return_grads)
    dV = step**3
    nx_t, ny_t, nz_t = rho_tip_delta.shape
    flipped = rho_tip_delta[::-1, ::-1, ::-1]
    if tip_rolled:
        tip_kernel = flipped
    else:
        tip_kernel = np.roll(np.roll(np.roll(flipped, -(nx_t // 2), axis=0), -(ny_t // 2), axis=1), -(nz_t // 2), axis=2)
    E_es = (dV * _get_fdbm_fft().conv(V_ES, tip_kernel)).astype(np.float32)
    if return_grads:
        grads = np.stack([np.gradient(E_es, step, axis=i) for i in range(3)], axis=-1)
        return E_es, grads
    return E_es


def pad_roll_shifts(co_rho, target_shape):
    """Compute pad origin + roll shifts for tip peak → (0,0,0). Tiny host work on raw tip only."""
    nx_t, ny_t, nz_t = [int(x) for x in target_shape]
    nx_c, ny_c, nz_c = co_rho.shape
    ox = (nx_t - nx_c) // 2
    oy = (ny_t - ny_c) // 2
    oz = (nz_t - nz_c) // 2
    px, py, pz = np.unravel_index(int(np.argmax(np.abs(co_rho))), co_rho.shape)
    # peak in padded coords → roll by -peak so peak lands at (0,0,0)
    rx, ry, rz = ox + int(px), oy + int(py), oz + int(pz)
    return ox, oy, oz, rx, ry, rz


def compute_es_fused_field(rho_diff, rho_tip_delta, step, tip_rolled=True, return_grads=False):
    """Host-facing fused Poisson+ES (parity / diagnostics). New API; legacy is fft_poisson+compute_es_conv_field.

    E_ES(k) ∝ ρ_diff(k) · tip_flip(k) / k²   (no separate V materialization).
    """
    if afm_use_cpu_fft():
        V_ES = fft_poisson_cpu(rho_diff, step)
        return compute_es_conv_field_cpu(V_ES, rho_tip_delta, step, tip_rolled=tip_rolled, return_grads=return_grads)
    # GPU fused via temporary AFMulator program binding not required if we use host transpose path:
    # For parity tests without AFMulator, fall back to two-step GPU (still correct).
    V_ES = fft_poisson(rho_diff, step)
    return compute_es_conv_field(V_ES, rho_tip_delta, step, tip_rolled=tip_rolled, return_grads=return_grads)


def stage3_fdbm_fields_fast(afmulator, rho_scf, rho_diff, tip_total_raw, tip_delta_raw,
                            origin, step, ngrid, atomPos, atomTypes,
                            A_pauli, beta_pauli, C6_CO=30.0,
                            tip_already_rolled=False, download_fields=True,
                            rho_scf_cl=None, rho_diff_cl=None,
                            tip_tot_cl=None, tip_del_cl=None, download_F=True):
    """Round-2 Stage-3 on GPU: pad/roll tip, Pauli+scale, fused ES, vdW, compose+grad — minimal host transfers.

    Returns (V_ES, E_pauli, E_ES, E_vdw, F_total).
    V_ES is None (fused path); E_* downloaded only if download_fields.
    F_total downloaded once when download_F (legacy callers need it; device-resident
    pipelines skip it — setup_fdbm_grid_from_img consumes the device image directly).

    Device-resident inputs: pass rho_scf_cl / rho_diff_cl / tip_tot_cl / tip_del_cl
    (cl_array or raw cl.Buffer on the same context) to skip the host uploads; the
    corresponding host args may then be None.
    """
    target_shape = tuple(int(x) for x in ngrid[:3])
    fft = _get_fdbm_fft(ctx=afmulator.ctx, queue=afmulator.queue)
    fft.bind_afm_program(afmulator.prg)
    fft.ensure(target_shape, step=step)

    # Tip pad/roll on GPU (or upload if already rolled / full-grid gaussian)
    if tip_tot_cl is not None and tip_del_cl is not None:
        tip_tot_use, tip_del_use = tip_tot_cl, tip_del_cl
    elif tip_already_rolled:
        fft._xyz_host_to_cl(fft._xyz_tip_tot, tip_total_raw)
        fft._xyz_host_to_cl(fft._xyz_tip_del, tip_delta_raw)
        tip_tot_use, tip_del_use = fft._xyz_tip_tot, fft._xyz_tip_del
    else:
        for raw, dest in ((tip_total_raw, fft._xyz_tip_tot), (tip_delta_raw, fft._xyz_tip_del)):
            if tuple(raw.shape) == target_shape:
                fft._xyz_host_to_cl(dest, raw)
            else:
                ox, oy, oz, rx, ry, rz = pad_roll_shifts(raw, target_shape)
                fft.pad_roll_to_cl(raw, target_shape, ox, oy, oz, rx, ry, rz, dest_cl=dest)
        tip_tot_use, tip_del_use = fft._xyz_tip_tot, fft._xyz_tip_del

    if rho_scf_cl is None:
        if rho_scf is None:
            raise ValueError("stage3_fdbm_fields_fast: need rho_scf (host) or rho_scf_cl (device)")
        fft._xyz_host_to_cl(fft._xyz_rho_scf, rho_scf)
        rho_scf_cl = fft._xyz_rho_scf
    if rho_diff_cl is None:
        if rho_diff is None:
            raise ValueError("stage3_fdbm_fields_fast: need rho_diff (host) or rho_diff_cl (device)")
        fft._xyz_host_to_cl(fft._xyz_rho_diff, rho_diff)
        rho_diff_cl = fft._xyz_rho_diff

    E_pauli_cl = fft.pauli_overlap_scaled_cl(
        rho_scf_cl, tip_tot_use, step, A_pauli, beta_pauli, out_cl=fft._xyz_E_pauli)
    E_es_cl = fft.es_fused_from_rho_cl(
        rho_diff_cl, tip_del_use, step, out_cl=fft._xyz_E_es)

    img_vdw = afmulator.compute_dispersion_to_img_cl(
        atomPos, atomTypes, origin, step, ngrid, C6_CO=C6_CO)
    img_F = afmulator.compose_E_and_gradient_fast_cl(E_pauli_cl, E_es_cl, img_vdw, step, target_shape)
    afmulator.setup_fdbm_grid_from_img(img_F, target_shape, origin, step)

    F_total = afmulator.download_image_rgba_xyz(afmulator.img_FF_fdbm, target_shape) if download_F else None
    V_ES = E_pauli = E_ES = E_vdw = None
    if download_fields:
        E_pauli = np.ascontiguousarray(E_pauli_cl.get())
        E_ES = np.ascontiguousarray(E_es_cl.get())
        E_vdw = afmulator.download_image_rgba_xyz(img_vdw, target_shape)[..., 3]
        if afm_diag_download() and rho_diff is not None:
            V_ES = fft_poisson(rho_diff, step)
    return V_ES, E_pauli, E_ES, E_vdw, F_total


def compute_vdw_field(atomPos, atomTypes, origin, step, ngrid, C6_table=None, C6_CO=30.0, RA=1.5):
    """Compute vdW dispersion field C6/r^6 on grid.

    Args:
        atomPos: (natoms, 3) positions in Angstrom
        atomTypes: list/array of atomic Z numbers or element symbols
        origin: (3,) grid origin
        step: grid spacing
        ngrid: (3,) grid dimensions
        C6_table: dict mapping Z -> C6 value. Default: {1:6.5, 6:24.0, 7:20.0, 8:15.0}
        C6_CO: C6 value for CO tip
        RA: damping radius in Angstrom

    Returns (E_vdw, grads_vdw).
    """
    if C6_table is None:
        C6_table = {1: 6.5, 6: 24.0, 7: 20.0, 8: 15.0}
    nx, ny, nz = [int(i) for i in ngrid[:3]]
    xs = origin[0] + np.arange(nx)*step
    ys = origin[1] + np.arange(ny)*step
    zs = origin[2] + np.arange(nz)*step
    XX, YY, ZZ = np.meshgrid(xs, ys, zs, indexing='ij')
    E_vdw = np.zeros((nx, ny, nz), dtype=np.float32)
    RA2 = RA**2
    for ia in range(len(atomPos)):
        Z = C6_table.get(atomTypes[ia], 10.0)
        E_vdw -= np.sqrt(Z * C6_CO) / ((XX-atomPos[ia,0])**2 + (YY-atomPos[ia,1])**2 + (ZZ-atomPos[ia,2])**2 + RA2)**3
    grads = np.stack([np.gradient(E_vdw, step, axis=i) for i in range(3)], axis=-1)
    return E_vdw, grads

def read_grid_spec_from_log(log_path):
    """Read grid origin and ngrid from FDBM step1_density/log.txt.

    Args:
        log_path: path to log.txt file

    Returns:
        (origin, ngrid, step) as numpy arrays, or (None, None, None) if not found
    """
    if not os.path.exists(log_path):
        return None, None, None
    with open(log_path, 'r') as f:
        for line in f:
            if 'Grid:' in line and 'origin=' in line and 'ngrid=' in line:
                parts = line.split('ngrid=')
                origin_str = parts[0].split('origin=')[1].strip()
                ngrid_str = parts[1].strip()
                origin = np.array([float(x) for x in origin_str.strip('[]').split()])
                ngrid = np.array([int(x) for x in ngrid_str.strip('[]').split()])
                # step must be present in the log line (no silent default — fragile for wrong dstep)
                if 'step=' not in line:
                    raise ValueError(f"Grid log line missing step=: {line.strip()}")
                step = float(line.split('step=')[1].split()[0])
                return origin, ngrid, step
    return None, None, None

# ═══════════════════════════════════════════════════════════════════════════════
# Single-atom projection test helper
# ═══════════════════════════════════════════════════════════════════════════════

def project_single_atom(Z, rho_4x4, step, margin, fdata_basis_dir, use_tiled=True, verbosity=0):
    """
    Project density for a single atom at origin with given 4x4 density matrix block.
    Returns (rho_grid, grid_spec, integral, projector).
    """
    from spammm.quantum.DFTB import Grid_dftb as ocl_grid
    block = 8
    n = int(np.ceil(2*margin / step / block)) * block
    origin = np.array([-n*step/2, -n*step/2, -n*step/2], dtype=np.float32)
    grid_spec = {
        'origin': origin,
        'dA': [step, 0., 0.], 'dB': [0., step, 0.], 'dC': [0., 0., step],
        'ngrid': np.array([n, n, n], dtype=np.int32),
    }
    atomPos   = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    atomTypes = np.array([Z], dtype=np.int32)
    atoms_dict = {
        'pos': atomPos,
        'Rcut': np.array([RCUT_DEFAULT.get(Z, 4.5)], dtype=np.float64),
        'type': atomTypes,
    }
    neigh_max  = 1; numorb_max = 4
    rho_sparse = np.zeros((1, neigh_max, numorb_max, numorb_max), dtype=np.float32)
    rho_sparse[0, 0, :, :] = rho_4x4
    neigh_j = np.zeros((1, neigh_max), dtype=np.int32)
    neigh_j[0, 0] = 1
    class _FakeNeighs:
        pass
    neighs = _FakeNeighs()
    neighs.rho = rho_sparse; neighs.neigh_j = neigh_j.ravel()
    neighs.neigh_max = neigh_max; neighs.numorb_max = numorb_max
    projector = ocl_grid.GridProjector(fdata_dir=fdata_basis_dir, verbosity=verbosity)
    projector.load_basis([Z])
    print(f"  [project_single_atom] Z={Z} rho_diag={np.diag(rho_4x4)} grid={n}^3 step={step}")
    rho_grid = projector.project(rho_sparse, neighs, atoms_dict, grid_spec, nMaxAtom=64, use_tiled=use_tiled)
    dV = step**3
    integral = float(rho_grid.sum() * dV)
    print(f"  rho_grid shape={rho_grid.shape}  range=[{rho_grid.min():.6f}, {rho_grid.max():.6f}]")
    print(f"  Integrated electrons = {integral:.6f}")
    return rho_grid, grid_spec, integral, projector




# Singleton AFMulator instance for dispersion computation
_dispersion_afmulator = None

def compute_dispersion_grid(atomPos, atomTypes, origin, step, ngrid, C6_atom_dict=None, C6_CO=30.0, RA=1.5, use_opencl=True, return_grads=True, afmulator=None):
    """
    Compute C6/r^6 dispersion energy grid for CO tip.

    Args:
        atomPos: (natoms, 3) atom positions in Angstrom
        atomTypes: (natoms,) atomic numbers
        origin: (3,) grid origin
        step: grid spacing in Angstrom
        ngrid: (3,) grid dimensions
        C6_atom_dict: dict mapping Z to C6 coefficients (default: {1:6.5, 6:24.0, 7:20.0, 8:15.0})
        C6_CO: C6 coefficient for CO tip
        RA: damping radius in Angstrom
        use_opencl: if True, use OpenCL GPU acceleration (default True)
        return_grads: if True, compute and return gradients (default True for backward compat)
        afmulator: optional shared AFMulator (avoids re-compile in ModularPipeline)

    Returns:
        E_vdw: (nx, ny, nz) dispersion energy field
        grads: (nx, ny, nz, 3) dispersion gradients (if return_grads=True)
    """
    if C6_atom_dict is None:
        C6_atom_dict = {1: 6.5, 6: 24.0, 7: 20.0, 8: 15.0}

    # Use OpenCL version if requested
    if use_opencl:
        global _dispersion_afmulator

        if afmulator is not None:
            if not hasattr(afmulator, '_disp_n_atoms') or afmulator._disp_n_atoms != len(atomPos):
                afmulator.realloc_dispersion_buffers(len(atomPos))
                afmulator._disp_n_atoms = len(atomPos)
            disp_afm = afmulator
        else:
            need_recreate = _dispersion_afmulator is None
            if not need_recreate and hasattr(_dispersion_afmulator, '_disp_n_atoms'):
                need_recreate = _dispersion_afmulator._disp_n_atoms != len(atomPos)
            if need_recreate:
                _dispersion_afmulator = AFMulator(use_morse=False, nloc=32)
                _dispersion_afmulator.realloc_dispersion_buffers(len(atomPos))
                _dispersion_afmulator._disp_n_atoms = len(atomPos)
            disp_afm = _dispersion_afmulator

        if return_grads:
            return disp_afm.compute_dispersion_grid_cl(
                atomPos, atomTypes, origin, step, ngrid,
                C6_atom_dict=C6_atom_dict, C6_CO=C6_CO, RA=RA, bAlloc=False, return_grads=True
            )
        else:
            return disp_afm.compute_dispersion_grid_cl(
                atomPos, atomTypes, origin, step, ngrid,
                C6_atom_dict=C6_atom_dict, C6_CO=C6_CO, RA=RA, bAlloc=False, return_grads=False
            )

    # Original Python implementation (backup/reference)
    nx, ny, nz = [int(i) for i in ngrid[:3]]
    xs = origin[0] + np.arange(nx)*step
    ys = origin[1] + np.arange(ny)*step
    zs = origin[2] + np.arange(nz)*step
    XX, YY, ZZ = np.meshgrid(xs, ys, zs, indexing='ij')
    E_vdw = np.zeros((nx, ny, nz), dtype=np.float32)

    C6_atom = np.array([C6_atom_dict.get(z, 1.0) for z in atomTypes])
    RA2 = RA**2
    for ia in range(len(atomPos)):
        r2 = (XX-atomPos[ia,0])**2 + (YY-atomPos[ia,1])**2 + (ZZ-atomPos[ia,2])**2
        E_vdw -= np.sqrt(C6_atom[ia]*C6_CO) / (r2 + RA2)**3

    if return_grads:
        grads_E_vdw = np.stack([np.gradient(E_vdw, step, axis=i) for i in range(3)], axis=-1)
        return E_vdw, grads_E_vdw
    return E_vdw
