"""
dftb_utils.py — DFTB+ integration utilities for SPAMMM.

Purpose: Wrapper and helper functions for running DFTB+ calculations via subprocess
or the C-API. Handles input generation, output parsing, and SK parameter management.

Key functionality:
  - run_dftb_subprocess() — run DFTB+ as external process, parse output
  - parse_dftb_output() — extract energy, forces, charges from output
  - SK_PATHS — dictionary of Slater-Koster parameter directories (two sets: 3ob-3-1 for sample, mio-1-1 for CO tip)
  - make_dftb_input() — generate dftb_in.hsd from atomic geometry

SK path resolution: _get_sk_paths() uses get_dftb_sk_path() from config_utils.py,
which searches firecore_config.json → DFTB_SK_PATH env var with subdir patterns
(mio/, library/) → parent dir fallback. See doc/Caveats.md §7 for full guide.

Role in SPAMMM: DFTB+ integration. Used by ModularPipeline.py (SCF backend)
and any module that needs DFTB+ single-point calculations. Bridges SPAMMM's
Python workflow with the DFTB+ Fortran/C executable.
"""

import sys
import os
import numpy as np
from .. import elements
from .. import atomicUtils as au
from textwrap import dedent,indent
from ..config_utils import get_config, get_path, get_dftb_basis_path, get_dftb_sk_path

def _check_dftb_exe():
    dftb_exe = os.environ.get('DFTB_EXE')
    if dftb_exe is None:                 raise RuntimeError("DFTB_EXE not set. Set: export DFTB_EXE=/path/to/dftb+")
    if not os.path.isfile(dftb_exe):     raise RuntimeError(f"DFTB+ not found: {dftb_exe}")
    if not os.access(dftb_exe, os.X_OK): raise RuntimeError(f"DFTB+ not executable: {dftb_exe}")
    return dftb_exe

def _check_sk_path():
    # Try config.json first, then environment variable
    config = get_config()
    sk_lib_path = get_path('dftb_sk_path') or os.environ.get('DFTB_SK_PATH')
    if sk_lib_path is None:
        raise RuntimeError("DFTB_SK_PATH not set. Set in firecore_config.json or via: export DFTB_SK_PATH=/path/to/library/ (e.g. ~/SIMULATIONS/dftbplus/slakos/). Download: wget https://github.com/dftbparams/3ob/releases/download/v3.1.0/3ob-3-1.tar.xz && tar xf 3ob-3-1.tar.xz. See https://dftb.org/parameters/download.html")
    if not os.path.isdir(sk_lib_path): raise RuntimeError(f"SK library not found: {sk_lib_path}")
    sk_lib_path = sk_lib_path.rstrip('/') + '/'
    # Search direct children AND one level of subdirs (mio/, library/) for SK sets
    available_sets = []
    for d in os.listdir(sk_lib_path):
        full = os.path.join(sk_lib_path, d)
        if not os.path.isdir(full):
            continue
        if any(f.endswith('.skf') for f in os.listdir(full)):
            available_sets.append(d)
        else:
            # Search one level deeper (e.g. mio/mio-1-1, library/3ob-3-1)
            for sub in os.listdir(full):
                sub_full = os.path.join(full, sub)
                if os.path.isdir(sub_full) and any(f.endswith('.skf') for f in os.listdir(sub_full)):
                    available_sets.append(sub)
    if not available_sets:             raise RuntimeError(f"No .skf files in {sk_lib_path}. Contents: {os.listdir(sk_lib_path)}")
    return sk_lib_path, available_sets

# Validate at module load time
DFTB_EXE = _check_dftb_exe()
SK_LIB_PATH, AVAILABLE_SK_SETS = _check_sk_path()
# Prefer 3ob-3-1 (general-purpose, has C/H/N/O/P/S + metals) as default; fall back to first available
DEFAULT_SK_SET = '3ob-3-1' if '3ob-3-1' in AVAILABLE_SK_SETS else (AVAILABLE_SK_SETS[0] if AVAILABLE_SK_SETS else None)

def get_sk_path(sk_set=None):
    sk_set = sk_set or DEFAULT_SK_SET
    if sk_set is None:             raise RuntimeError(f"No SK set specified. Available: {AVAILABLE_SK_SETS}")
    # Use get_dftb_sk_path() for smart subdir resolution (handles mio/mio-1-1, library/3ob-3-1, etc.)
    p = get_dftb_sk_path(sk_set)
    if p and os.path.isdir(p):
        return p.rstrip('/') + '/'
    # Fallback: naive join
    sk_path = os.path.join(SK_LIB_PATH, sk_set)
    if not os.path.isdir(sk_path): raise RuntimeError(f"SK set not found: {sk_path}. Available: {AVAILABLE_SK_SETS}")
    return sk_path.rstrip('/') + '/'

# For backward compatibility - deprecated
DEFAULT_SK_PATH = get_sk_path()

methods=[  'GFN2' ]

methods_XTB  = { 'GFN1', 'GFN2', 'IPEA1' }
methods_dftb = { '3ob', 'D3H5' }


H5Scaling ={
    "O" : 0.06,
    "N" : 0.18,
    "S" : 0.21,
}

default_params={
    "RScaling" : 0.714,
    "WScaling" : 0.25,
    "sr6"      : 1.25,
    "alpha6"   : 29.61,
    "s6"       : 1.0,
    "s8"       : 0.49,
    "HHRepulsion" : "Yes",
    #"Optimizer"  : "Rational{}",
    "Optimizer"  : "LBFGS{  Memory = 20 }",
    #"Optimizer"  : "FIRE{StepSize = 1.0}",       #
    "MaxSteps": 1000,
    "GradElem": 1E-4
    #'Temperature' : 300
}

# >>> Fromn scan_utils.py

def select_atom_index(enames, apos, symbol, axis=1, mode='abs_min', value=0.0):
    idx = [i for i, e in enumerate(enames) if e == symbol]
    assert idx, f"No atoms with symbol '{symbol}'"
    if mode == 'abs_min':
        return idx[int(np.argmin([abs(apos[i, axis] - value) for i in idx]))]
    if mode == 'min':
        return idx[int(np.argmin([apos[i, axis] for i in idx]))]
    if mode == 'max':
        return idx[int(np.argmax([apos[i, axis] for i in idx]))]
    raise ValueError(f"Unknown mode '{mode}'")


def find_closest_indices(enames, apos, target_idx, symbol, n=2):
    idx = [i for i, e in enumerate(enames) if e == symbol]
    assert idx, f"No atoms with symbol '{symbol}'"
    dists = [(i, float(np.linalg.norm(apos[target_idx] - apos[i]))) for i in idx if i != target_idx]
    dists.sort(key=lambda x: x[1])
    assert len(dists) >= n, f"Need at least {n} atoms '{symbol}' (excluding target), got {len(dists)}"
    return [p[0] for p in dists[:n]], [p[1] for p in dists[:n]]


def make_axis_path(p0, p1, svals):
    p0 = np.array(p0, dtype=float)
    p1 = np.array(p1, dtype=float)
    axis = p1 - p0
    L = float(np.linalg.norm(axis))
    assert L > 1e-8, "Axis length too small"
    axis_hat = axis / L
    svals = np.array(svals, dtype=float)
    path = np.zeros((len(svals), 3), dtype=float)
    for i, s in enumerate(svals):
        path[i, :] = p0 + axis_hat * s
    return path


def identify_hbond_transfer(enames, apos, h_symbol='H', heavy_symbol='N', h_select_axis=1, h_select_mode='abs_min', h_select_value=0.0, verbose=True):
    apos = np.array(apos, dtype=float)
    h_scan_idx = select_atom_index(enames, apos, h_symbol, axis=h_select_axis, mode=h_select_mode, value=h_select_value)
    (heavy_idx, heavy_dists) = find_closest_indices(enames, apos, h_scan_idx, heavy_symbol, n=2)
    donor_idx, acceptor_idx = heavy_idx[0], heavy_idx[1]
    fixed_idx = [i for i, e in enumerate(enames) if e == heavy_symbol] + [h_scan_idx]
    if verbose:
        h_idx = [i for i, e in enumerate(enames) if e == h_symbol]
        n_idx = [i for i, e in enumerate(enames) if e == heavy_symbol]
        print(f"  {h_symbol} atoms: {h_idx}  positions y={[f'{apos[i,1]:.2f}' for i in h_idx]}")
        print(f"  {heavy_symbol} atoms: {n_idx}  positions y={[f'{apos[i,1]:.2f}' for i in n_idx]}")
        print(f"  Scanning {h_symbol}: idx={h_scan_idx}, y={apos[h_scan_idx,1]:.3f}")
        print(f"  Donor {heavy_symbol}:    idx={donor_idx}, y={apos[donor_idx,1]:.2f}, d={heavy_dists[0]:.2f}Å")
        print(f"  Acceptor {heavy_symbol}: idx={acceptor_idx}, y={apos[acceptor_idx,1]:.2f}, d={heavy_dists[1]:.2f}Å")
        dNN = np.linalg.norm(apos[donor_idx] - apos[acceptor_idx])
        print(f"  {heavy_symbol}-{heavy_symbol} distance: {dNN:.3f} Å")
        print(f"  H-bond: {heavy_symbol}{donor_idx+1}-{h_symbol}{h_scan_idx+1}...{heavy_symbol}{acceptor_idx+1}  -->  {heavy_symbol}{donor_idx+1}...{h_symbol}{h_scan_idx+1}-{heavy_symbol}{acceptor_idx+1}")
    return h_scan_idx, donor_idx, acceptor_idx, fixed_idx

# <<< Fromn scan_utils.py

def load_molecule(filename, use_ase=True):
    from ase import Atoms
    from ase.io import read
    from spammm.AtomicSystem import AtomicSystem
    if use_ase:
        return read(filename)
    mol = AtomicSystem(fname=filename)
    return Atoms(symbols=mol.enames, positions=mol.apos, cell=mol.lvec if mol.lvec is not None else None, pbc=(mol.lvec is not None))

def get_max_angular_momentum(enames):
    return {ename: elements.ELEMENT_DICT[ename][4] for ename in sorted(set(enames))}

def write_dftb_input_hessian(enames, gname="geo.xyz", fname='dftb_in.hsd', sk_set=None, delta=1e-4, SCCTolerance=1e-7):
    """Write DFTB+ input for Hessian calculation.
    
    Args:
        sk_set: Slater-Koster parametrization name (e.g., '3ob-3-1', 'mio-1-1').
                If None, uses DEFAULT_SK_SET.
    """
    basis_path = get_sk_path(sk_set)
    max_angular = get_max_angular_momentum(enames)
    max_angular_str = '\n'.join([f'        {elem} = "{max_angular[elem]}"' for elem in max_angular])
    with open(fname, 'w') as f:
        f.write(f'''Geometry = xyzFormat {{
    <<< "{gname}"
}}

Driver = SecondDerivatives {{
    Delta = {delta}
    Atoms = 1:-1
}}

Hamiltonian = DFTB {{
    Scc = Yes
    SlaterKosterFiles = Type2FileNames {{
        Prefix = {basis_path}
        Separator = "-"
        Suffix = ".skf"
    }}
    MaxAngularMomentum {{
{max_angular_str}
    }}
    SCCTolerance = {SCCTolerance:.6e}
}}
''')

def write_dftb_input_orbitals(enames, gname="geo.xyz", fname='dftb_in.hsd', sk_set=None, SCCTolerance=1e-7):
    """Write DFTB+ input for orbital analysis.
    
    Args:
        sk_set: Slater-Koster parametrization name (e.g., '3ob-3-1', 'mio-1-1').
                If None, uses DEFAULT_SK_SET.
    """
    basis_path = get_sk_path(sk_set)
    max_angular = get_max_angular_momentum(enames)
    max_angular_str = '\n'.join([f'        {elem} = "{max_angular[elem]}"' for elem in max_angular])
    with open(fname, 'w') as f:
        f.write(f'''Geometry = xyzFormat {{
    <<< "{gname}"
}}

Options {{
  WriteDetailedXml = Yes
}}

Analysis {{
  WriteEigenvectors = Yes
}}

Hamiltonian = DFTB {{
  Scc = Yes
  SlaterKosterFiles = Type2FileNames {{
    Prefix = "{basis_path}"
    Separator = "-"
    Suffix = ".skf"
  }}
  MaxAngularMomentum {{
{max_angular_str}
  }}
  SCCTolerance = {SCCTolerance:.6e}
}}
''')

def read_hessian(filename='hessian.out', n_atoms=None):
    numbers = []
    with open(filename, 'r') as f:
        for line in f:
            for part in line.split():
                try:
                    numbers.append(float(part))
                except ValueError:
                    pass
    data = np.array(numbers)
    if n_atoms is None:
        n_total = int(np.sqrt(len(data)))
        if n_total * n_total != len(data):
            raise ValueError(f"Cannot infer n_atoms from {len(data)} elements")
        n_atoms = n_total // 3
    expected = (3 * n_atoms) ** 2
    if len(data) != expected:
        raise ValueError(f"Expected {expected} elements for {n_atoms} atoms, got {len(data)}")
    return data.reshape((3 * n_atoms, 3 * n_atoms))

def hessian_hartree_bohr_to_eV_angstrom(hessian):
    return hessian * (27.2114 / (0.529177 ** 2))

def parse_energy_out(fname='OUT', allow_unconverged=False):
    """Parse total energy from DFTB+ OUT file. Returns energy in Hartree."""
    import re
    with open(fname, 'r') as f:
        lines = f.readlines()
    hits = [line for line in lines if "Total Energy" in line]
    if hits:
        line = hits[-1]
        m = re.search(r'Total Energy:\s+([\d.eE+-]+)\s+H', line)
        if m:
            return float(m.group(1))
        return float(line[51:70].strip())
    if not allow_unconverged:
        raise AssertionError(f"Could not parse Total Energy from {fname}")
    # Fallback: parse last SCC iteration electronic energy (not a proper total energy).
    # We do NOT hide this: print loud warning.
    print(f"WARNING parse_energy_out(): 'Total Energy' not found in {fname}; using last SCC electronic energy (SCC not converged)")
    in_scc = False
    last_e = None
    for line in lines:
        if 'iSCC Total electronic' in line:
            in_scc = True
            continue
        if in_scc:
            ws = line.split()
            if len(ws) >= 2:
                try:
                    # columns: iSCC, TotalElectronic, DiffElectronic, SCCError
                    last_e = float(ws[1])
                except ValueError:
                    pass
    assert last_e is not None, f"Could not parse SCC electronic energy from {fname}"
    return last_e

def parse_forces(fname='detailed.out', natoms=None):
    assert natoms is not None, "parse_forces() requires natoms"
    forces = np.zeros((natoms, 3))
    HAU2EVA = 51.422067
    with open(fname, 'r') as f:
        lines = f.readlines()
    in_forces = False
    idx = 0
    for line in lines:
        if 'Total Forces' in line:
            in_forces = True
            continue
        if in_forces and idx < natoms:
            parts = line.split()
            if len(parts) >= 3:
                try:
                    forces[idx] = [float(parts[0]), float(parts[1]), float(parts[2])]
                    forces[idx] *= HAU2EVA
                    idx += 1
                except ValueError:
                    continue
    return forces

def read_relaxed_geometry(apos, do_relax=False):
    apos_out = apos.copy()
    if not do_relax:
        return apos_out
    if os.path.exists('geom.out.gen'):
        with open('geom.out.gen') as fgen:
            lines = fgen.readlines()
        n = int(lines[0].split()[0])
        apos_out = np.zeros((n, 3))
        for j in range(n):
            parts = lines[2+j].split()
            apos_out[j] = [float(parts[2]), float(parts[3]), float(parts[4])]
    elif os.path.exists('geom.out.xyz'):
        with open('geom.out.xyz') as fxyz:
            n = int(fxyz.readline())
            fxyz.readline()
            apos_out = np.zeros((n, 3))
            for j in range(n):
                parts = fxyz.readline().split()
                if len(parts) >= 4:
                    apos_out[j] = [float(parts[1]), float(parts[2]), float(parts[3])]
    return apos_out

def run_pbc(apos, enames, lvs, sk_set=None, do_relax=False, fixed_atoms=None, nk=(16,1,1), k_shift=(0.5,0.0,0.0), dftb_exe=DFTB_EXE, workdir=None, Temperature=300, MixingParameter=0.2, MaxScc=200, SCCTolerance=1e-5, params=None, allow_unconverged_energy=False, Mixer=None, SCC=True, extra_hsd='', klist=None, patch_hsd=None, cart_constraints=None):
    """Run DFTB+ calculation for periodic systems.

    Args:
        sk_set: Slater-Koster parametrization name (e.g., '3ob-3-1', 'mio-1-1').
                If None, uses DEFAULT_SK_SET.
        patch_hsd: optional callable (hsd_path, enames) -> None, invoked on the
                written dftb_in.hsd before running dftb+ — use to inject
                Hamiltonian-level keys (e.g. ThirdOrderFull/HubbardDerivs/DampXH
                for 3ob-3-1, SpinPolarisation) that makeDFTBjob_pbc cannot write.
    """
    basis_path = get_sk_path(sk_set)
    if params is None:
        params = default_params
    cwd = os.getcwd()
    if workdir is not None:
        os.makedirs(workdir, exist_ok=True)
        os.chdir(workdir)
    try:
        makeDFTBjob_pbc(enames=enames, apos=apos, lvs=lvs, fname='dftb_in.hsd', sk_set=sk_set, nk=nk, k_shift=k_shift, opt=do_relax, params=params, Temperature=Temperature, MixingParameter=MixingParameter, MaxScc=MaxScc, SCCTolerance=SCCTolerance, fixed_atoms=fixed_atoms, Mixer=Mixer, SCC=SCC, extra_hsd=extra_hsd, klist=klist, cart_constraints=cart_constraints)
        if patch_hsd is not None:
            patch_hsd('dftb_in.hsd', enames)
        # Capture both stdout and stderr
        ierr = os.system(f'{dftb_exe} > OUT 2> ERR')
        if ierr != 0:
            with open('ERR', 'r') as f:
                err_msg = f.read()
            with open('OUT', 'r') as f:
                out_msg = f.read()
            raise RuntimeError(f"DFTB+ command failed with code {ierr}\n=== STDERR ===\n{err_msg}\n=== STDOUT (last 50 lines) ===\n{out_msg[-5000:]}")
        E = parse_energy_out('OUT', allow_unconverged=allow_unconverged_energy)
        apos_out = read_relaxed_geometry(apos, do_relax=do_relax)
        forces = parse_forces('detailed.out', len(enames)) if os.path.exists('detailed.out') else None
        return E, apos_out, forces
    finally:
        if workdir is not None:
            os.chdir(cwd)

def constrained_scan(apos0, enames, lvs, moved_idx, path, fixed_idx=None, outdir='.', do_relax=True, use_prev_relaxed=True, sk_set=None, dftb_exe=DFTB_EXE, nk=(16,1,1), k_shift=(0.5,0.0,0.0), Temperature=300, MixingParameter=0.2, MaxScc=500, SCCTolerance=1e-6, params=None, step_prefix='tmp_scan', results_prefix='scan', save_xyz=True, xyz_fname=None, key_func=None, key_name='s', plot_step_func=None):
    """General constrained scan over a path for selected atoms.

    Args:
        apos0: (natoms,3) starting geometry [Å]
        enames: list[str] length natoms
        lvs: (3,3) lattice vectors [Å]
        moved_idx: list[int] indices of atoms to move according to `path`
        path: ndarray (nMoved, nstep, 3) positions [Å] for moved atoms
        fixed_idx: list[int] indices to keep fixed during relaxation (passed to DFTB+)
        outdir: output directory
        do_relax: if True run geometry optimization with constraints
        use_prev_relaxed: if True, each step starts from previous relaxed geometry
        sk_set: Slater-Koster parametrization name (e.g., '3ob-3-1', 'mio-1-1').
                If None, uses DEFAULT_SK_SET.
        key_func: optional callable(step, apos_out, forces, energy) -> scalar key to store
        plot_step_func: optional callable(step, apos_out, forces, meta_dict) for per-step plots

    Returns:
        results: list of dicts per step with keys: 'E','apos','enames','forces','fixed_idx', plus optional key_name
    """
    basis_path = get_sk_path(sk_set)
    os.makedirs(outdir, exist_ok=True)
    apos0 = np.array(apos0, dtype=float)
    path = np.array(path, dtype=float)
    moved_idx = list(moved_idx)
    nMoved = len(moved_idx)
    assert path.ndim == 3 and path.shape[0] == nMoved and path.shape[2] == 3, f"path must be (nMoved,nstep,3); got {path.shape} for nMoved={nMoved}"
    nstep = path.shape[1]
    if fixed_idx is None:
        fixed_idx = []
    fixed_idx = list(fixed_idx)

    if params is None:
        params = default_params

    results = []
    for istep in range(nstep):
        print(f"\n[constrained_scan] step {istep+1}/{nstep}")
        if use_prev_relaxed and results and do_relax:
            apos_step = results[-1]['apos'].copy()
        else:
            apos_step = apos0.copy()
        for im, ia in enumerate(moved_idx):
            apos_step[ia, :] = path[im, istep, :]

        wdir = os.path.join(outdir, f"{step_prefix}_{istep:03d}")
        E, apos_out, forces = run_pbc(
            apos_step, enames, lvs,
            basis_path=basis_path,
            do_relax=do_relax,
            fixed_atoms=fixed_idx,
            nk=nk, k_shift=k_shift,
            dftb_exe=dftb_exe,
            workdir=wdir,
            Temperature=Temperature,
            MixingParameter=MixingParameter,
            MaxScc=MaxScc,
            SCCTolerance=SCCTolerance,
            params=params,
        )

        r = {'istep': istep, 'E': E, 'apos': apos_out, 'enames': enames, 'forces': forces, 'fixed_idx': fixed_idx}
        if key_func is not None:
            r[key_name] = key_func(istep, apos_out, forces, E)
        results.append(r)

        if plot_step_func is not None:
            plot_step_func(istep, apos_out, forces, r)

    if save_xyz:
        if xyz_fname is None:
            xyz_fname = os.path.join(outdir, f"{results_prefix}.xyz")
        save_xyz_movie(results, xyz_fname, lvs=lvs, key_order=[key_name, 'E'] if key_func is not None else ['E'])
    return results

def save_xyz_movie(results, fname, lvs=None, label=None, key_order=None):
    with open(fname, 'w') as f:
        for r in results:
            apos = r['apos']; enames = r['enames']
            fields = []
            if label is not None:
                fields.append(str(label))
            keys = key_order
            if keys is None:
                keys = [k for k in ('L_Hb', 'L_H', 'E') if k in r]
            for k in keys:
                v = r[k]
                fields.append(f"{k}={v:.6f}" if isinstance(v, (float, np.floating)) else f"{k}={v}")
            if r.get('forces') is not None and r.get('fixed_idx'):
                ff = [np.linalg.norm(r['forces'][i]) for i in r['fixed_idx']]
                fields.append(f"F_fixed={np.mean(ff):.3f}")
            if lvs is not None:
                fields.append(f"Lx={lvs[0,0]:.2f} Ly={lvs[1,1]:.2f} Lz={lvs[2,2]:.2f}")
            f.write(f"{len(enames)}\n")
            f.write(" ".join(fields) + "\n")
            for e, pos in zip(enames, apos):
                f.write(f"{e} {pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}\n")
    print(f"Saved XYZ movie: {fname}")

# ============ AFM / FDBM shared paths
# These are now loaded from config.json, with fallback to hardcoded paths for backward compatibility
def _get_sk_paths():
    """Load SK paths from config.json or construct from dftb_sk_path."""
    config = get_config()
    sk_paths = {}
    if 'dftb' in config and 'basis_sets' in config['dftb']:
        for basis_name, basis_info in config['dftb']['basis_sets'].items():
            if 'sk_path' in basis_info:
                sk_paths[basis_name] = basis_info['sk_path']
    # Fallback: use get_dftb_sk_path() which searches subdirs (mio/, library/, etc.)
    for basis_name in ['mio-1-1', '3ob-3-1']:
        if basis_name not in sk_paths:
            p = get_dftb_sk_path(basis_name)
            if p and os.path.isdir(p):
                sk_paths[basis_name] = p
    if not sk_paths:
        raise RuntimeError("SK paths not configured. Set them in firecore_config.json under dftb.basis_sets or use DFTB_SK_PATH environment variable.")
    return sk_paths

def _get_wfc_hsd_paths():
    """Load WFC HSD paths from config.json or construct from dftb_basis_path."""
    config = get_config()
    wfc_paths = {}
    if 'dftb' in config and 'basis_sets' in config['dftb']:
        for basis_name, basis_info in config['dftb']['basis_sets'].items():
            if 'wfc_path' in basis_info:
                wfc_paths[basis_name] = basis_info['wfc_path']
    # Fallback: construct from dftb_basis_path + known basis names
    if not wfc_paths:
        basis_path = get_path('dftb_basis_path')
        if basis_path and os.path.isdir(basis_path):
            for basis_name in ['mio-1-1', '3ob-3-1']:
                candidate = os.path.join(basis_path, f'wfc.{basis_name}.hsd')
                if os.path.isfile(candidate):
                    wfc_paths[basis_name] = candidate
        # Also try quantum/DFTB/data
        if not wfc_paths:
            _ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
            dftb_data = os.path.join(_ROOT, 'spammm', 'quantum', 'DFTB', 'data')
            if os.path.isdir(dftb_data):
                for basis_name in ['mio-1-1', '3ob-3-1']:
                    candidate = os.path.join(dftb_data, f'wfc.{basis_name}.hsd')
                    if os.path.isfile(candidate):
                        wfc_paths[basis_name] = candidate
    if not wfc_paths:
        raise RuntimeError("WFC paths not configured. Set them in firecore_config.json under dftb.basis_sets or use DFTB_BASIS_PATH environment variable.")
    return wfc_paths

SK_PATHS = _get_sk_paths()
WFC_HSD_PATHS = _get_wfc_hsd_paths()

def _write_dftb_input_base(enames, xyz_path, out_path, sk_prefix, scctol=1e-7, maxscc=200,
                           analysis_block="", options_block="", filling_temp=None, scc=True):
    """Base function to write DFTB+ input HSD file.

    Args:
        enames: list of element symbols
        xyz_path: path to XYZ geometry file
        out_path: output .hsd file path
        sk_prefix: Slater-Koster file prefix directory
        scctol: SCC convergence tolerance
        maxscc: max SCC iterations
        analysis_block: additional Analysis block content
        options_block: additional Options block content
        filling_temp: if set, write Fermi filling (electronic temperature [K]); rescues SCC oscillations
    """
    species = sorted(set(enames))
    max_ang = {s: '"s"' if s == 'H' else '"p"' for s in species}
    max_ang_str = '\n    '.join([f'{s} = {max_ang[s]}' for s in species])
    filling_str = f'  Filling = Fermi {{ Temperature [K] = {filling_temp} }}\n' if filling_temp else ''
    scc_str = f'  SCCTolerance = {scctol}\n  MaxSccIterations = {maxscc}\n' if scc else ''

    if not sk_prefix.endswith('/'):
        sk_prefix = sk_prefix + '/'

    hsd = f"""Geometry = xyzFormat {{
  <<< "{os.path.basename(xyz_path)}"
}}
Hamiltonian = DFTB {{
  SCC = {"Yes" if scc else "No"}
  SlaterKosterFiles = Type2FileNames {{
    Prefix = "{sk_prefix}"
    Separator = "-"
    Suffix = ".skf"
  }}
  MaxAngularMomentum {{
    {max_ang_str}
  }}
{scc_str}{filling_str}}}
Analysis {{
{analysis_block}
}}
Options {{
{options_block}
}}
"""
    with open(out_path, 'w') as f:
        f.write(hsd)


def write_dftb_input_sp(enames, xyz_path, out_path, sk_prefix, scctol=1e-7, maxscc=200, filling_temp=None, scc=True):
    """Write minimal DFTB+ input for single-point SCF calculation."""
    # Removed CalculateForces for DFTB+ compatibility with newer versions
    _write_dftb_input_base(enames, xyz_path, out_path, sk_prefix, scctol, maxscc, analysis_block="", filling_temp=filling_temp, scc=scc)


def write_dftb_input_relax(enames, xyz_path, out_path, sk_prefix, scctol=1e-7, maxscc=400, max_steps=1000, grad_elem=1e-4, fixed_atoms=None, filling_temp=None, mixer_param=None, cart_constraints=None):
    """Write gas-phase DFTB+ geometry optimization input (same Hamiltonian as SP, no D3).

    fixed_atoms: 0-based indices held fixed via MovedAtoms exclusion. filling_temp: Fermi T [K].
    mixer_param: Broyden mixing parameter (e.g. 0.05-0.2) — rescues SCC oscillations on
    near-open-shell systems (pentagon defects, odd pi counts).
    cart_constraints: [(idxs_0based, (vx,vy,vz))] directional constraints — atom may
    NOT move along v (e.g. (0,0,1) locks z => planar xy relax). Only parsed by the
    deprecated LBFGS driver (see makeDFTBjob_pbc), so it replaces GeometryOptimization."""
    if not sk_prefix.endswith('/'):
        sk_prefix = sk_prefix + '/'
    species = sorted(set(enames))
    max_ang = {s: '"s"' if s == 'H' else '"p"' for s in species}
    max_ang_str = '\n    '.join([f'{s} = {max_ang[s]}' for s in species])
    filling_str = f'  Filling = Fermi {{ Temperature [K] = {filling_temp} }}\n' if filling_temp else ''
    mixer_str = f'  Mixer = Broyden {{ MixingParameter = {mixer_param} }}\n' if mixer_param else ''
    if fixed_atoms:
        moved = sorted(set(range(len(enames))) - set(fixed_atoms))
        moved_str = ' '.join(str(i + 1) for i in moved) if moved else '1:-1'
    else:
        moved_str = '1:-1'
    if cart_constraints:
        cons_lines = ''.join(f'    {i + 1} {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n'
                             for idxs, v in cart_constraints for i in idxs)
        driver_str = f"""Driver = LBFGS {{
  Memory = 20
  MovedAtoms = {moved_str}
  MaxSteps = {max_steps}
  MaxForceComponent = {grad_elem}
  OutputPrefix = "geom.out"
  Constraints = {{
{cons_lines}  }}
}}
"""
    else:
        driver_str = f"""Driver = GeometryOptimization {{
  Optimizer = LBFGS {{ Memory = 20 }}
  MovedAtoms = {moved_str}
  MaxSteps = {max_steps}
  OutputPrefix = "geom.out"
  Convergence {{ GradElem = {grad_elem} }}
}}
"""
    hsd = f"""Geometry = xyzFormat {{
  <<< "{os.path.basename(xyz_path)}"
}}
{driver_str}Hamiltonian = DFTB {{
  SCC = Yes
  SlaterKosterFiles = Type2FileNames {{
    Prefix = "{sk_prefix}"
    Separator = "-"
    Suffix = ".skf"
  }}
  MaxAngularMomentum {{
    {max_ang_str}
  }}
{mixer_str}  SCCTolerance = {scctol}
  MaxSccIterations = {maxscc}
{filling_str}}}
"""
    with open(out_path, 'w') as f:
        f.write(hsd)


def write_dftb_input_for_density(enames, xyz_path, out_path, sk_prefix, scctol=1e-7, maxscc=200):
    """Write DFTB+ input for density projection (adds WriteEigenvectors + WriteDetailedXml)."""
    _write_dftb_input_base(enames, xyz_path, out_path, sk_prefix, scctol, maxscc,  analysis_block="  WriteEigenvectors = Yes", options_block="  WriteDetailedXml = Yes")


def run_dftb_for_density(work_dir, enames, apos, sk_prefix, xyz_fname='geom.xyz'):
    """Run DFTB+ SCF in isolated subprocess for density projection.

    Writes input, runs DFTB+ in isolated Process (to avoid library state issues),
    then parses detailed.xml and eigenvec.bin.

    Returns (geo, evecs) where geo is the dict from parse_detailed_xml_custom
    and evecs is from parse_eigenvec_bin_custom.
    """
    from multiprocessing import Process, Queue
    from spammm import atomicUtils as au
    from spammm.quantum.DFTB.DFTBplusParser import parse_detailed_xml_custom, parse_eigenvec_bin_custom

    os.makedirs(work_dir, exist_ok=True)
    xyz_path = os.path.join(work_dir, xyz_fname)
    hsd_path = os.path.join(work_dir, 'dftb_in.hsd')
    au.save_xyz(xyz_path, enames, apos)
    write_dftb_input_for_density(enames, xyz_path, hsd_path, sk_prefix)
    
    # Copy required SK files to work directory (both orders to be safe)
    import shutil
    species = sorted(set(enames))
    for i, elem1 in enumerate(species):
        for elem2 in species[i:]:
            for sk_file in [f"{elem1}-{elem2}.skf", f"{elem2}-{elem1}.skf"]:
                src = os.path.join(sk_prefix, sk_file)
                if os.path.exists(src):
                    shutil.copy(src, work_dir)

    def _worker(work_dir, queue):
        cwd = os.getcwd()
        os.chdir(work_dir)
        try:
            ret = os.system(f'{DFTB_EXE} > OUT 2> ERR')
            if ret != 0:
                raise RuntimeError(f"DFTB+ failed in {work_dir}, see ERR file")
            from spammm.quantum.DFTB.DFTBplusParser import parse_detailed_xml_custom, parse_eigenvec_bin_custom
            geo   = parse_detailed_xml_custom('detailed.xml')
            evecs = parse_eigenvec_bin_custom('eigenvec.bin', geo['nstates'], geo['norb'])
            queue.put((geo, evecs))
        except Exception as e:
            import traceback
            queue.put((False, traceback.format_exc()))
        finally:
            os.chdir(cwd)

    q = Queue()
    p = Process(target=_worker, args=(work_dir, q))
    p.start()
    res = q.get(); p.join()
    if isinstance(res, tuple) and res[0] is False:
        raise RuntimeError(f"run_dftb_for_density failed:\n{res[1]}")
    return res   # (geo, evecs)


_DFTB_STALE = ('OUT', 'ERR', 'dftb_in.hsd', 'geom.xyz', 'charges.bin', 'detailed.out', 'geom.out.gen', 'geom.out.xyz', 'band.out', 'mu.dat', 'eigenvec.bin', 'detailed.xml')


def clean_dftb_workdir(work_dir):
    """Remove stale DFTB+ artifacts so a failed run cannot poison the next attempt."""
    os.makedirs(work_dir, exist_ok=True)
    for fn in _DFTB_STALE:
        p = os.path.join(work_dir, fn)
        if os.path.isfile(p):
            os.remove(p)


def dftb_failure_summary(work_dir, tail=10):
    """Short diagnostic string from DFTB+ OUT/ERR after a non-zero exit."""
    parts = []
    for label, fname in (('OUT', 'OUT'), ('ERR', 'ERR')):
        path = os.path.join(work_dir, fname)
        if not os.path.isfile(path):
            continue
        with open(path) as f:
            lines = [ln.rstrip() for ln in f.readlines() if ln.strip()]
        if not lines:
            continue
        err_hits = [ln for ln in lines if 'ERROR' in ln or 'SCC is NOT' in ln or 'Stop' in ln or 'Geometry step' in ln]
        if err_hits:
            parts.append(f"{label} error: {err_hits[-1]}")
        parts.append(f"{label} tail:\n" + '\n'.join(f"      {ln}" for ln in lines[-tail:]))
    return '\n    '.join(parts) if parts else f"no OUT/ERR in {work_dir}"


def parse_mulliken_charges(fname='detailed.out', natoms=None):
    """Parse last Mulliken gross-charge block from DFTB+ detailed.out."""
    with open(fname) as f:
        lines = f.readlines()
    blocks = []
    i = 0
    while i < len(lines):
        if 'Atom           Charge' in lines[i]:
            charges, j = [], i + 1
            while j < len(lines):
                ws = lines[j].split()
                if len(ws) >= 2:
                    try:
                        charges.append(float(ws[1]))
                        j += 1
                        continue
                    except ValueError:
                        pass
                break
            if charges:
                blocks.append(np.array(charges, dtype=np.float64))
            i = j
        else:
            i += 1
    if not blocks:
        raise ValueError(f"No Mulliken charges found in {fname}")
    q = blocks[-1]
    if natoms is not None and len(q) != natoms:
        raise ValueError(f"Expected {natoms} Mulliken charges, got {len(q)} in {fname}")
    return q


def run_dftb_sp(work_dir, enames, apos, sk_prefix, xyz_fname='geom.xyz', maxscc=200, restart_charges_from=None, return_charges=False, filling_temp=None, scc=True):
    """Run DFTB+ single-point calculation in work_dir.

    Returns energy in Ha.  Raises RuntimeError on failure.
    """
    import os, shutil
    from spammm import atomicUtils as au
    os.makedirs(work_dir, exist_ok=True)
    xyz_path = os.path.join(work_dir, xyz_fname)
    hsd_path = os.path.join(work_dir, 'dftb_in.hsd')
    au.save_xyz(xyz_path, enames, apos)
    write_dftb_input_sp(enames, xyz_path, hsd_path, sk_prefix, maxscc=maxscc, filling_temp=filling_temp, scc=scc)
    if restart_charges_from and os.path.isfile(restart_charges_from):
        shutil.copy(restart_charges_from, os.path.join(work_dir, 'charges.bin'))
    cwd = os.getcwd()
    os.chdir(work_dir)
    try:
        ret = os.system(f'{DFTB_EXE} > OUT 2> ERR')
        if ret != 0:
            raise RuntimeError(f"DFTB+ failed in {work_dir}")
        e_ha = parse_energy_out('OUT')
        if return_charges:
            detailed = os.path.join(work_dir, 'detailed.out')
            q = parse_mulliken_charges(detailed, natoms=len(enames))
            return e_ha, q
        return e_ha
    finally:
        os.chdir(cwd)


def run_dftb_relax(work_dir, enames, apos, sk_set=None, xyz_fname='geom.xyz', restart_charges_from=None, verbose=True, on_fail='raise', clean=True, sp_warmup=True, maxscc=400, fixed_atoms=None, filling_temp=None):
    """Gas-phase DFTB+ geometry optimization. Returns (E_ha, apos_relaxed).

    fixed_atoms: 0-based indices held fixed during relax (MovedAtoms exclusion).
    filling_temp: Fermi electronic temperature [K] for both warmup SP and relax.
    """
    import shutil
    if clean:
        clean_dftb_workdir(work_dir)
    else:
        os.makedirs(work_dir, exist_ok=True)
    enames = list(enames)
    apos = np.asarray(apos, dtype=float)
    sk_prefix = get_sk_path(sk_set)
    xyz_path = os.path.join(work_dir, xyz_fname)
    hsd_path = os.path.join(work_dir, 'dftb_in.hsd')
    au.save_xyz(xyz_path, enames, apos)
    charges_path = os.path.join(work_dir, 'charges.bin')
    if restart_charges_from and os.path.isfile(restart_charges_from):
        shutil.copy(restart_charges_from, charges_path)
    elif sp_warmup:
        try:
            run_dftb_sp(work_dir, enames, apos, sk_prefix, xyz_fname=xyz_fname, maxscc=maxscc, restart_charges_from=restart_charges_from, filling_temp=filling_temp)
        except RuntimeError as exc:
            if verbose:
                print(f"    WARN: SP warmup failed ({exc}); continuing relax without charges")
            if os.path.isfile(charges_path):
                os.remove(charges_path)
    write_dftb_input_relax(enames, xyz_path, hsd_path, sk_prefix, maxscc=maxscc, fixed_atoms=fixed_atoms, filling_temp=filling_temp)
    if verbose:
        print(f"  DFTB relax: {work_dir}  ({len(enames)} atoms)")
    cwd = os.getcwd()
    os.chdir(work_dir)
    try:
        ret = os.system(f'{DFTB_EXE} > OUT 2> ERR')
        if ret != 0:
            diag = dftb_failure_summary(work_dir)
            msg = f"DFTB+ relax failed in {work_dir}\n    {diag}"
            if on_fail == 'skip':
                if verbose:
                    print(f"    SKIP: DFTB+ relax failed in {work_dir}")
                    print(f"    {diag}")
                return np.nan, apos.copy()
            raise RuntimeError(msg)
        e_ha = parse_energy_out('OUT')
        apos_out = read_relaxed_geometry(apos, do_relax=True)
        if verbose:
            print(f"    E = {e_ha * 27.211386245988:.4f} eV")
        return e_ha, apos_out
    finally:
        os.chdir(cwd)

# ============ Setup

def makeDFTBjob( enames=None, fname='dftb_in.hsd', gname="input.xyz", method='D3H5', cell=None, sk_set=None, params=default_params, opt=True ):
    """Write DFTB+ input file.
    
    Args:
        sk_set: Slater-Koster parametrization name (e.g., '3ob-3-1', 'mio-1-1').
                If None, uses DEFAULT_SK_SET.
    """
    basis_path = get_sk_path(sk_set)
    enameset = set( enames )
    #print( "enameset = ", enameset )
    hsd = open(fname,'w')
    hsd.write(dedent("""
    Geometry = xyzFormat {
        <<< "%s"
    }\n""" %gname ))

    if opt:
        hsd.write(dedent(f"""  
        Driver = GeometryOptimization {{
            Optimizer = {params["Optimizer"]}
            MovedAtoms = 1:-1
            MaxSteps = {params["MaxSteps"]}
            OutputPrefix = "geom.out"
            Convergence {{ 
                GradElem = {params["GradElem"]}
        """) )
        if 'DispElem' in params: 
            hsd.write('        DispElem = %e \n' %params['DispElem']  ) 
        if 'EConv' in params: 
            hsd.write('        Energy   = %e \n' %params['EConv']    ) 
        hsd.write("    }\n")
        hsd.write("}\n")

    if method in methods_XTB:
        hsd.write(dedent("""
        Hamiltonian = xTB {
            Method = "%s-xTB"
        }
        """ %method ))
    elif method in methods_dftb:
        hsd.write(dedent("""
        Hamiltonian = DFTB {
            Scc = Yes
            SlaterKosterFiles = Type2FileNames {
                Prefix = %s
                Separator = "-"
                Suffix = ".skf"
            }
        """ %basis_path ))
        
        hsd.write("    MaxAngularMomentum {\n")
        for ename in enameset:  hsd.write(f'        {ename} = "{elements.ELEMENT_DICT[ename][4]}" \n'   )
        hsd.write("    }\n")

        if method=="D3H5":

        
            hsd.write(indent(dedent(f"""          
            HCorrection = H5 {{
                RScaling = {params["RScaling"]}
                WScaling = {params["WScaling"]}
                H5Scaling {{\n""" ), "    "))
            for ename in enameset: 
                if ename in H5Scaling: hsd.write(f'            {ename} = {H5Scaling[ename]} \n' )
            hsd.write("       }\n")
            hsd.write("    }\n")

            hsd.write(indent(dedent(f"""   
            Dispersion = DftD3 {{
                Damping = ZeroDamping {{
                    sr6    = {params["sr6"]}
                    alpha6 = {params["alpha6"]}
                }}
                s6 = {params["s6"]}
                s8 = {params["s8"]}
                HHRepulsion = {params["HHRepulsion"]}
            }}\n"""  ), "    "))

        if 'SCCTolerance' in params: 
            hsd.write('    SCCTolerance = %e \n' %params['SCCTolerance']    )
        if 'MaxSccIterations' in params:
            hsd.write('    MaxSccIterations = %i \n' %params['MaxSccIterations']    )
        if 'Mixer' in params:
            hsd.write('    Mixer = %s \n' %params['Mixer']    ) 
        if 'Temperature' in params:
            hsd.write('    Filling = Fermi {Temperature [K] = %f }\n' %params['Temperature']    )

        hsd.write("}\n")

    return
    #Options { WriteDetailedOut = No }
    #Analysis { CalculateForces = Yes }
    #ParserOptions { ParserVersion = 10 }
    #Parallel { UseOmpThreads = Yes }

def makeDFTBjob_pbc( enames, apos, lvs, fname='dftb_in.hsd', sk_set=None,
                     nk=(1,1,1), k_shift=(0.5,0.0,0.0), opt=False, params=default_params, SCCTolerance=1e-5, MaxScc=200, Temperature=300, MixingParameter=0.2, fixed_atoms=None, Mixer=None, extra_hsd='', SCC=True, klist=None, cart_constraints=None ):
    """Write a DFTB+ input for a periodic calculation using GenFormat (supercell type S).
    
    Args:
        enames: list of element names per atom
        apos:   (natoms,3) array of Cartesian atomic positions [Angstrom]
        lvs:    (3,3) lattice vectors (rows are a1, a2, a3) [Angstrom]
        fname:  output HSD filename
        sk_set: Slater-Koster parametrization name (e.g., '3ob-3-1', 'mio-1-1').
                If None, uses DEFAULT_SK_SET.
        nk:     (3,) k-point folding along a1, a2, a3
        k_shift: (3,) k-point shift (0.5 for Monkhorst-Pack half-shift)
        opt:    if True, add geometry optimization driver
        params: dict with optimizer settings (uses default_params keys)
        SCCTolerance: SCC convergence threshold
        MaxScc: max SCC iterations
        Temperature: electronic temperature [K]
        MixingParameter: Broyden mixing parameter (0.0-1.0)
        fixed_atoms: list of 0-based atom indices to fix during relaxation (adds Constraint block)
    """
    basis_path = get_sk_path(sk_set)
    enameset = sorted(set(enames))
    ename_to_idx = {e: i+1 for i, e in enumerate(enameset)}  # GenFormat: 1-indexed
    natoms = len(enames)
    lvs = np.array(lvs)

    with open(fname, 'w') as hsd:
        # GenFormat geometry block
        hsd.write('Geometry = GenFormat {\n')
        hsd.write(f'  {natoms}  S\n')
        hsd.write('  ' + ' '.join(enameset) + '\n')
        for i, (ename, pos) in enumerate(zip(enames, apos)):
            idx = ename_to_idx[ename]
            hsd.write(f'  {i+1} {idx}   {pos[0]:.10f}   {pos[1]:.10f}   {pos[2]:.10f}\n')
        # Origin + lattice vectors
        hsd.write('  0.000000000  0.000000000  0.000000000\n')
        for row in lvs:
            hsd.write(f'  {row[0]:.10f}  {row[1]:.10f}  {row[2]:.10f}\n')
        hsd.write('}\n\n')

        # Geometry optimization driver
        if opt:
            # MovedAtoms: all atoms except fixed ones
            if fixed_atoms:
                fixed_1based = sorted([i+1 for i in fixed_atoms])  # 1-based for DFTB+
                # Build MovedAtoms as range excluding fixed
                all_idx = set(range(1, natoms+1))
                moved_idx = sorted(all_idx - set(fixed_1based))
                if moved_idx:
                    # Compact representation: list of ranges
                    moved_str = ' '.join(str(i) for i in moved_idx)
                else:
                    moved_str = "1:-1"  # fallback
            else:
                moved_str = "1:-1"
            if cart_constraints:
                # Directional constraints ({atom vx vy vz}: atom can't move along v)
                # are only supported by the DEPRECATED LBFGS driver, not the new
                # GeometryOptimization driver (this build parses no Constraints there).
                hsd.write(dedent(f"""Driver = LBFGS {{
    Memory = 20
    MovedAtoms = {moved_str}
    MaxSteps = {params["MaxSteps"]}
    MaxForceComponent = 1e-4
    OutputPrefix = "geom.out"
    Constraints = {{
"""))
                for idxs, mask in cart_constraints:
                    for i in idxs:
                        hsd.write(f'    {i+1} {mask[0]:.6f} {mask[1]:.6f} {mask[2]:.6f}\n')
                hsd.write('  }\n}\n\n')
            else:
                hsd.write(dedent(f"""Driver = GeometryOptimization {{
    Optimizer = {params["Optimizer"]}
    MovedAtoms = {moved_str}
    MaxSteps = {params["MaxSteps"]}
    OutputPrefix = "geom.out"
    LatticeOpt = No
    Convergence {{ GradElem = {params["GradElem"]} }}
}}\n\n"""))
        
        # Force calculation - removed CalculateForces for DFTB+ compatibility
        # In newer DFTB+ versions, forces are calculated automatically during optimization
        # For single-point calculations, forces can be obtained from detailed.out if needed

        # Parser options for DFTB+ version compatibility
        hsd.write('ParserOptions {\n')
        hsd.write('  ParserVersion = 15\n')
        hsd.write('}\n\n')

        # Hamiltonian
        hsd.write('Hamiltonian = DFTB {\n')
        hsd.write(f'  Scc = {"Yes" if SCC else "No"}\n')
        hsd.write('  SlaterKosterFiles = Type2FileNames {\n')
        hsd.write(f'    Prefix = {basis_path}\n')
        hsd.write('    Separator = "-"\n')
        hsd.write('    Suffix = ".skf"\n')
        hsd.write('  }\n')
        hsd.write('  MaxAngularMomentum {\n')
        for ename in enameset:
            hsd.write(f'    {ename} = "{elements.ELEMENT_DICT[ename][4]}"\n')
        hsd.write('  }\n')
        # K-points: explicit list (fractional coords + weight) or SupercellFolding (Monkhorst-Pack)
        if klist is not None:
            hsd.write('  KPointsAndWeights {\n')
            for k, w in klist:
                hsd.write(f'    {k[0]:.8f} {k[1]:.8f} {k[2]:.8f}  {w:.8f}\n')
            hsd.write('  }\n')
        else:
            hsd.write('  KPointsAndWeights = SupercellFolding {\n')
            hsd.write(f'    {nk[0]} 0 0\n')
            hsd.write(f'    0 {nk[1]} 0\n')
            hsd.write(f'    0 0 {nk[2]}\n')
            hsd.write(f'    {k_shift[0]:.1f} {k_shift[1]:.1f} {k_shift[2]:.1f}\n')
            hsd.write('  }\n')
        if SCC:
            hsd.write(f'  SCCTolerance = {SCCTolerance:.2e}\n')
            hsd.write(f'  MaxSccIterations = {MaxScc}\n')
            if Mixer is not None:
                hsd.write(f'  Mixer = {Mixer}\n')          # e.g. 'DIIS { InitMixParam = 0.2 }'
            else:
                hsd.write('  Mixer = Broyden {\n')
                hsd.write(f'    MixingParameter = {MixingParameter}\n')
                hsd.write('  }\n')
        hsd.write(f'  Filling = Fermi {{ Temperature [K] = {Temperature} }}\n')
        hsd.write('}\n')
        if extra_hsd:
            hsd.write(extra_hsd)               # e.g. 'Options { WriteHS = Yes }' / 'Analysis { WriteEigenvectors = Yes }'


def run( geom=None, params=None, id=0 ):
    idstr = "%03i" %id 
    print( idstr )
    if params['own_dir']:
        cwd = os.getcwd()
        os.mkdir( idstr )
        os.chdir( idstr )
    #try:
    #    os.system( 'cp ../%03i/charges.bin .' %(id-1) )
    #except: pass
    if( id>0 ):
        os.system( 'cp ../%03i/charges.bin .' %(id-1) )
    apos,es = geom
    au.saveXYZ( es=es, xyzs=apos, fname="input.xyz" )
    makeDFTBjob( enames=es, fname='dftb_in.hsd', gname="input.xyz", method=params['method'], cell=params['cell'], basis_path=params['basis'], params=params, opt=params['opt'] )
    os.system('dftb+ > OUT' )
    #os.system( 'grep "Total Energy" OUT | tail -1 | cut -b 52-70' )
    Estr = os.popen('grep "Total Energy" OUT | tail -1 | cut -b 52-70').read()
    E = float(Estr)
    if params['own_dir']:
        os.chdir( cwd )
    return E


# ============ Hessian / Dynamical Matrix ============

def get_hessian_ase(atoms, delta=1e-4, nfree=2):
    """
    Compute Hessian matrix using ASE Vibrations (programmatic, no file I/O).
    
    This uses ASE's finite-difference implementation to compute the Hessian
    directly in memory without reading/writing text files.
    
    Args:
        atoms: ASE Atoms object with calculator attached
        delta: Displacement magnitude (Angstrom)
        nfree: Number of displacements per coordinate (2 or 4)
    
    Returns:
        hessian: (3N, 3N) numpy array in eV/Angstrom²
        vib: ASE Vibrations object (for further analysis if needed)
    
    Example:
        >>> from ase import Atoms
        >>> from ase.calculators.dftb import Dftb
        >>> atoms = Atoms('H2', positions=[[0,0,0], [0,0,0.74]])
        >>> atoms.calc = Dftb(Hamiltonian_SCC='Yes', ...)
        >>> H, vib = get_hessian_ase(atoms)
        >>> print(H.shape)  # (6, 6) for 2 atoms
    """
    from ase.vibrations import Vibrations
    
    vib = Vibrations(atoms, delta=delta, nfree=nfree)
    vib.run()
    vib.read()
    
    # H is stored in vib.H after read()
    # Shape: (3N, 3N) in eV/Angstrom²
    hessian = vib.H.copy()
    
    return hessian, vib


def hessian_to_mass_weighted(hessian, masses):
    """
    Convert Hessian to mass-weighted dynamical matrix.
    
    Args:
        hessian: (3N, 3N) array in eV/Angstrom²
        masses: (N,) array in atomic mass units
    
    Returns:
        D: (3N, 3N) mass-weighted dynamical matrix
        im: (3N,) inverse sqrt masses (repeated 3x per atom)
    """
    import numpy as np
    
    # Inverse sqrt masses, repeated for x,y,z
    im = np.repeat(masses**-0.5, 3)
    
    # Mass-weighted Hessian: D = M^(-1/2) * H * M^(-1/2)
    D = im[:, None] * hessian * im
    
    return D, im


def hessian_to_frequencies(hessian, masses):
    """
    Convert Hessian to vibrational frequencies.
    
    Args:
        hessian: (3N, 3N) array in eV/Angstrom²
        masses: (N,) array in atomic mass units
    
    Returns:
        frequencies: (3N,) array in cm^-1
        modes: (3N, 3N) eigenvectors (normal modes)
    """
    import numpy as np
    from ase import units
    
    D, im = hessian_to_mass_weighted(hessian, masses)
    
    # Diagonalize mass-weighted Hessian
    omega2, modes = np.linalg.eigh(D)
    
    # Convert eigenvalues (eV/amu/Å²) to frequencies (cm^-1)
    # omega = sqrt(k/m) where k is in eV/Å² and m in amu
    # 1 eV = 1.602176634e-19 J
    # 1 amu = 1.66053906660e-27 kg
    # 1 Å = 1e-10 m
    # So eV/amu/Å² = (1.602e-19 J) / (1.661e-27 kg) / (1e-20 m²) = 9.648e33 s^-2
    # sqrt gives s^-1, then convert to cm^-1: divide by (c * 100)
    
    # Simpler approach using ASE units
    # omega2 is in eV/amu/Å²
    # Convert to atomic units (Hartree/Bohr²/amu) first
    # 1 eV/Å² = (1/27.2114) Hartree / (0.529177²) Bohr² = 0.134 Hartree/Bohr²
    # Then use ASE's conversion
    
    # Direct conversion from eV/Å² to cm^-1:
    # omega (cm^-1) = sqrt(omega2 * eV_to_J / (amu_to_kg * Å_to_m²)) / (c * 100)
    eV_to_J = 1.602176634e-19
    amu_to_kg = 1.66053906660e-27
    Å_to_m = 1e-10
    c = 2.99792458e10  # cm/s
    
    omega = np.sqrt(np.abs(omega2) * eV_to_J / (amu_to_kg * Å_to_m**2))
    frequencies = omega / c
    
    return frequencies, modes


# ============ Molecular Orbitals (Waveplot) ============

def run_waveplot(workdir='.', waveplot_exe='waveplot', 
                 sk_wfc_path=None, plotted_levels='1:-1',
                 n_points=(50, 50, 50), resolution=0.01,
                 electrostatic_potential=False):
    """
    Run DFTB+ waveplot utility to generate cube files for molecular orbitals.
    
    Args:
        workdir: Directory containing detailed.xml and eigenvec.bin
        waveplot_exe: Path to waveplot executable
        sk_wfc_path: Path to wavefunction coefficient file (e.g., wfc.mio-1-1.hsd)
        plotted_levels: Which orbitals to plot (e.g., '1:-1' for all, '4' for HOMO)
        n_points: Grid resolution (nx, ny, nz)
        resolution: Grid spacing for wavefunction evaluation
        electrostatic_potential: If True, also calculate electrostatic potential
    
    Returns:
        List of generated cube file paths
    
    Requires:
        - detailed.xml and eigenvec.bin in workdir (from DFTB+ with WriteEigenvectors=Yes)
        - waveplot executable in PATH or specified path
    """
    import subprocess
    from pathlib import Path
    
    cwd = Path(workdir).absolute()
    
    # Generate waveplot_in.hsd dynamically
    if sk_wfc_path:
        # Use <<+ syntax as in working examples
        wfc_include = f'  <<+ "{sk_wfc_path}"'
    else:
        wfc_include = '  <<+ "wfc.mio-1-1.hsd"'
    
    nx, ny, nz = n_points
    esp_option = '  ElectrostaticPotential = Yes' if electrostatic_potential else ''
    
    waveplot_input = f'''
Options {{
  TotalChargeDensity = Yes
  TotalChargeDifference = Yes
  ChargeDensity = Yes
  RealComponent = Yes
  PlottedSpins = 1 -1
  PlottedLevels = {plotted_levels}
  PlottedRegion = OptimalCuboid {{}}
  NrOfPoints = {nx} {ny} {nz}
  NrOfCachedGrids = -1
  Verbose = Yes
{esp_option}
}}

DetailedXml = "detailed.xml"
EigenvecBin = "eigenvec.bin"

Basis {{
  Resolution = {resolution}
  {wfc_include}
}}
'''
    with open(cwd / 'waveplot_in.hsd', 'w') as f:
        f.write(waveplot_input)
    
    # Run waveplot
    result = subprocess.run(
        [waveplot_exe],
        cwd=cwd,
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        raise RuntimeError(f"Waveplot failed: {result.stderr}")
    
    # Collect output cube files
    cubes = list(cwd.glob('wp-*.cube'))
    return cubes


def read_cube(filename):
    """
    Read Gaussian cube file using ASE.
    
    Args:
        filename: Path to .cube file
    
    Returns:
        data: (nx, ny, nz) numpy array of values
        atoms: ASE Atoms object with atomic positions
    
    Requires:
        - ASE (from ase.io.cube import read_cube_data)
    """
    from ase.io.cube import read_cube_data
    
    # ASE returns (data, atoms) where data is (nx, ny, nz)
    data, atoms = read_cube_data(filename)
    
    return data, atoms


def read_cube_with_grid(filename):
    """
    Read Gaussian cube file with full grid information (origin, spacing).
    
    Args:
        filename: Path to .cube file
    
    Returns:
        data: (nx, ny, nz) numpy array of values
        atoms: ASE Atoms object with atomic positions
        origin: (3,) array of grid origin in Angstrom
        spacing: (3,) array of grid spacing in Angstrom
    """
    from ase.io.cube import read_cube_data
    import numpy as np
    
    # Use ASE's read_cube_data which returns grid info
    data, atoms = read_cube_data(filename)
    
    # Extract grid info from the cube file manually for accuracy
    filename = str(filename)
    with open(filename, 'r') as f:
        lines = f.readlines()
    
    # Skip comment lines (waveplot adds header comments)
    line_idx = 0
    while line_idx < len(lines):
        line = lines[line_idx].strip()
        # Skip lines that are comments or don't start with a number
        if (line.startswith('#') or line.startswith('Cube') or 
            line.startswith('Calc-Id') or not line or
            (line.split() and not line.split()[0][0].isdigit())):
            line_idx += 1
        else:
            break
    
    # Line after comments: number of atoms and origin
    natoms = int(lines[line_idx].split()[0])
    origin = np.array([float(lines[line_idx].split()[i]) for i in range(1, 4)])
    line_idx += 1
    
    # Next 3 lines: number of points and spacing vectors
    nx = int(lines[line_idx].split()[0])
    dx = np.array([float(lines[line_idx].split()[i]) for i in range(1, 4)])
    line_idx += 1
    
    ny = int(lines[line_idx].split()[0])
    dy = np.array([float(lines[line_idx].split()[i]) for i in range(1, 4)])
    line_idx += 1
    
    nz = int(lines[line_idx].split()[0])
    dz = np.array([float(lines[line_idx].split()[i]) for i in range(1, 4)])
    
    # Cube file stores coordinates in Bohr - convert to Angstrom
    BOHR_TO_ANG = 0.529177210903
    origin_ang = origin * BOHR_TO_ANG
    
    # Calculate actual spacing (magnitude of vectors) and convert Bohr -> Angstrom
    spacing_ang = np.array([np.linalg.norm(dx), np.linalg.norm(dy), np.linalg.norm(dz)]) * BOHR_TO_ANG
    
    # atoms from ASE read_cube_data are already in Angstrom
    return data, atoms, origin_ang, spacing_ang


def plot_orbital(cube_file, isosurface_level=0.02, axes=(0, 1)):
    """
    Plot molecular orbital isosurface from cube file.
    
    Args:
        cube_file: Path to .cube file
        isosurface_level: Isosurface level (fraction of max value)
        axes: Which 2D plane to plot (0=x, 1=y, 2=z)
    
    Requires matplotlib and mayavi/pyvista for 3D visualization.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    
    data, atoms = read_cube(cube_file)
    
    # Take 2D slice
    if axes == (0, 1):  # xy plane
        slice_data = data[:, :, data.shape[2]//2]
    elif axes == (0, 2):  # xz plane
        slice_data = data[:, data.shape[1]//2, :]
    elif axes == (1, 2):  # yz plane
        slice_data = data[data.shape[0]//2, :, :]
    else:
        raise ValueError(f"Invalid axes: {axes}")
    
    plt.imshow(slice_data.T, origin='lower', cmap='RdBu_r')
    plt.colorbar(label='Orbital value')
    plt.title(f'Orbital slice from {cube_file}')
    plt.show()
    
    return data, atoms


def write_vibration_modes_jmol(filename, atoms, frequencies, modes, 
                                scale=1.0, min_freq=1.0):
    """
    Write vibration modes in Jmol-compatible XYZ format with vectors.
    
    Format: Multi-model XYZ where each frame has coordinates + vibration vectors.
    Each line: element x y z vx vy vz
    
    Args:
        filename: Output .xyz file path
        atoms: ASE Atoms object with positions and symbols
        frequencies: (3N,) array of frequencies in cm^-1
        modes: (3N, 3N) array of eigenvectors (normal modes)
        scale: Scaling factor for vibration vectors
        min_freq: Minimum frequency to include (skip translations/rotations)
    
    Example:
        >>> write_vibration_modes_jmol('modes.xyz', atoms, frequencies, modes)
        >>> # In Jmol: load 'modes.xyz'; vectors on; vibrate on
    """
    import numpy as np
    
    natoms = len(atoms)
    positions = atoms.positions  # Angstrom
    symbols = atoms.get_chemical_symbols()
    
    with open(filename, 'w') as f:
        for i, freq in enumerate(frequencies):
            # Skip near-zero frequencies (translations/rotations)
            if abs(freq) < min_freq:
                continue
            
            # Get eigenvector (column i from modes matrix)
            mode = modes[:, i]
            
            # Write frame header
            f.write(f"{natoms}\n")
            f.write(f"Vibration Frequency: {freq:.2f} cm^-1\n")
            
            # Write atoms with vibration vectors
            # mode is (3N,) vector, reshape to (N, 3)
            mode_reshaped = mode.reshape(natoms, 3)
            
            for j in range(natoms):
                x, y, z = positions[j]
                vx, vy, vz = mode_reshaped[j] * scale
                f.write(f"{symbols[j]} {x:.6f} {y:.6f} {z:.6f} {vx:.6f} {vy:.6f} {vz:.6f}\n")
    
    print(f"Wrote {len([f for f in frequencies if abs(f) >= min_freq])} vibration modes to {filename}")


def evaluate_orbital_at_points(workdir, points, orbital_indices=None):
    """
    Evaluate molecular orbitals at arbitrary points using DFTB+ C API.
    
    Args:
        workdir: Directory containing detailed.xml and eigenvec.bin
        points: (N, 3) array of points in Angstrom where to evaluate orbitals
        orbital_indices: List of orbital indices to evaluate (e.g., [0, 1, 2] for HOMO-2, HOMO-1, HOMO)
                     If None, evaluates all occupied orbitals
    
    Returns:
        values: (N, n_orbitals) array of orbital values at each point
    
    Requires:
        - dftb_lib.py with DftbPlusCalculator
        - detailed.xml and eigenvec.bin from DFTB+ calculation
    """
    import numpy as np
    from spammm import dftb_lib
    
    # Load DFTB+ calculator
    calc = dftb_lib.DftbPlusCalculator()
    
    # Initialize with existing calculation
    calc.initialize_external(workdir)
    
    # Get number of orbitals
    n_orbitals = calc.get_n_orbitals()
    
    if orbital_indices is None:
        # Get occupied orbitals
        nelec = calc.get_n_electrons()
        orbital_indices = list(range(nelec // 2))
    
    # Evaluate orbitals at points
    points = np.asarray(points)
    n_points = points.shape[0]
    n_orb = len(orbital_indices)
    
    values = np.zeros((n_points, n_orb))
    
    for i, point in enumerate(points):
        for j, orb_idx in enumerate(orbital_indices):
            # Get orbital value at point (this requires C API call)
            # For now, use interpolation from cube data
            pass
    
    calc.cleanup()
    
    return values


def interpolate_orbital(cube_file, points):
    """
    Interpolate orbital values at arbitrary points from cube file.
    
    Args:
        cube_file: Path to .cube file
        points: (N, 3) array of points in Angstrom
    
    Returns:
        values: (N,) array of interpolated orbital values
    
    This is a simple nearest-neighbor interpolation. For higher accuracy,
    use scipy.interpolate.RegularGridInterpolator.
    """
    import numpy as np
    from scipy.interpolate import RegularGridInterpolator
    
    data, atoms = read_cube(cube_file)
    
    # Get grid dimensions
    nx, ny, nz = data.shape
    
    # Get grid bounds from cube file header (first two lines after comments)
    # Cube file format: origin (line 2), number of points (line 3)
    # We need to extract the actual grid spacing from the cube file
    # For now, use simple interpolation based on atomic positions
    
    # Use atoms positions to estimate grid bounds
    positions = atoms.positions
    origin = positions.min(axis=0) - 1.0  # Add padding
    max_pos = positions.max(axis=0) + 1.0
    
    # Create grid coordinates
    x = np.linspace(origin[0], max_pos[0], nx)
    y = np.linspace(origin[1], max_pos[1], ny)
    z = np.linspace(origin[2], max_pos[2], nz)
    
    # Create interpolator
    interp = RegularGridInterpolator((x, y, z), data, method='linear', bounds_error=False, fill_value=0.0)
    
    # Interpolate at points
    values = interp(points)
    
    return values







