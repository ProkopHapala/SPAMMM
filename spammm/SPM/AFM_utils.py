#!/usr/bin/env python3
"""
AFM_utils.py — High-level AFM utilities, plotting, and FDBM orchestration.

Purpose: Orchestrate AFM simulations by combining AFM.py physics with QM density
providers (DFTB, pySCF), CO tip models, plotting, and I/O. This module adds
orchestration on top of AFM.py's pure physics.

Key functionality:
  - Plotting: AFM frequency shift maps, tip trajectories, orbital densities
  - FDBM vs Kriging z-layout SSOT: plot_fdbm_vs_kriging_zlayout(), plot_fdbm_methods_zcompare_4panel()
  - FDBM runners: run_fdbm_pp_from_density() (FAST_S3 Stage3–4), run_fukui_panel() / run_fukui_one()
    (cube|stock|prolonged strips), run_morse_coulomb_afm()
  - Plotting SSOT: plot_afm_variant_height_strip(), plot_afm_tip_debug(), plot_afm_fdbm_stages()
  - Lateral AFM: z-approach stacks plus amplitude-padded directional df on the xyz force volume
  - Density providers: get_density_from_dftb(), get_density_from_pyscf(), get_density_from_cube()
  - CO tip: _co_tip_cache_dir(), _compute_co_tip_subprocess()
  - FDBM helpers: fft_poisson(), compute_pauli_field(), compute_es_conv_field()
  - STM/BR-STM: compute_stm(), compute_bond_resolved_stm(), compute_stm_basis_variants(),
    afm_df_height_stacks(), run_br_stm_afm_panel() (3-stage: pure STM → AFM+|dxy|/PP-dots → BR-STM),
    overlay_pp_relaxed_xy() / plot_pp_distortion_strip() (ppafm plotDistortions: every-nth PP xy)
  - Basis tails (talk): run_basis_tails_compare() — central-C ρ(z)+Pauli log (GPAW/pySCF/stock/prolonged)

Role in SPAMMM: AFM orchestration layer. Used by ModularPipeline.py for all
stages and by AFMExtension.py for result visualization. Depends on AFM.py for
physics and DFTB/Grid_dftb.py for density projection.

Design principle: AFM.py contains pure physics (no matplotlib, no QM).
This module depends on AFM.py and adds plotting, I/O, and orchestration.

Open issues / caveats:
  - Oscillation direction never replaces the z stack: only amp*abs(n_z) pads/aligns z;
    x/y amplitude is sampled on padded lateral grids and cropped to the requested image.
  - STM basis compare must use use_exp_basis=False so projector STO (stock vs prolonged)
    is the imaging object; exp(β,r0) bypasses WFC and hides the prolonged-tail effect.
  - Dual-basis AFM rule (prolonged Pauli only) does NOT apply to STM ψ — prolonged radial
    is the map. See doc/Tasks/STM_ExtendedBasis_OrbitalCompare.md.
  - All-electron cube ES: keep cube nodes and (sx,sy,sz); clamp unresolved core cusps,
    then use element-invariant compact compensation. ρ_NA.cube is a diagnostic control,
    not a production dependency. See plot_cube_delta_rho_na_origin_diag / doc/Caveats.md.
"""

import numpy as np
import os
from dataclasses import dataclass, field
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import TwoSlopeNorm

# Import core AFM physics
from . import AFM as afm

# ═══════════════════════════════════════════════════════════════════════════════
# Plotting Utilities (moved from AFM.py)
# ═══════════════════════════════════════════════════════════════════════════════

def safe_norm(data_2d, pct=99):
    """Symmetric ±vabs TwoSlopeNorm for diverging colormaps."""
    vabs = max(float(np.percentile(np.abs(data_2d), pct)), 1e-6)
    return TwoSlopeNorm(vmin=-vabs, vcenter=0, vmax=vabs)


def scan_extent(scan_xs, scan_ys):
    """[xmin,xmax,ymin,ymax] for imshow from 1D scan axes."""
    return [float(scan_xs[0]), float(scan_xs[-1]), float(scan_ys[0]), float(scan_ys[-1])]


def afm_scan_probe_heights(afm, nz, dtip, mol_z=None, z_clearance=5.0):
    """Tip / probe heights [Å above molecular zmax] for PP scan column index iz.

    Reference: mol_z = max atom z (top of sample), NOT substrate.
      z_tip(iz)   = mol_z + z_clearance + |dpos0_z| + iz*dtip
      h_tip       = z_tip - mol_z
      h_probe     = h_tip + dpos0_z   (dpos0_z < 0; lever length L=|dpos0_z|)
    So iz=0 has h_probe = z_clearance (probe that far above zmax).
    """
    apos = afm.atoms_arr[:, :3]
    mol_z = float(apos[:, 2].max()) if mol_z is None else float(mol_z)
    z0_tip = mol_z + float(z_clearance) + abs(float(afm.dpos0[2]))
    h_tip = z0_tip + np.arange(int(nz)) * float(dtip) - mol_z
    h_probe = h_tip + float(afm.dpos0[2])
    return h_tip, h_probe


def afm_height_geometry_note(zmax, tip_R=1.452, R_sample=1.9255, L_lever=4.0, amp=1.0, z_clearance=None):
    """Short SSOT blurb: where heights are measured + rough contact estimate.

    Morse R0 ≈ tip_R + R_vdW(sample). Soft contact / repulsion onset when
    probe–atom distance ~ R0 (laterally above a top atom ≈ h_probe).
    df at labeled h mixes Fz over roughly [h−amp, h+amp] (peak amp).
    """
    R0 = float(tip_R) + float(R_sample)
    lines = [
        f'Heights are Å above molecular zmax={zmax:.3f} (highest atom), not substrate.',
        f'Lever L=|dpos0_z|≈{float(L_lever):.2f}Å → tip = probe + L (labels: tip / probe).',
        f'tip_R≈{float(tip_R):.3f}Å  R_vdW(C)≈{float(R_sample):.3f}Å  → Morse R0≈{R0:.2f}Å '
        f'(probe≲R0 ≈ hard contact above a top atom).',
        f'df amp={float(amp):.2f}Å mixes Fz over ±amp around the labeled probe height.',
    ]
    if z_clearance is not None:
        lines.append(f'Scan starts at h_probe={float(z_clearance):.2f}Å (= --z-clearance).')
    return '\n'.join(lines)


def cell_alat_info(cell_lvs):
    """Return |a|, |b|, angle_deg, area for 2D surface cell (rows = lattice vectors)."""
    a = np.asarray(cell_lvs[0, :2], dtype=np.float64)
    b = np.asarray(cell_lvs[1, :2], dtype=np.float64)
    la, lb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    ang = float(np.degrees(np.arccos(np.clip(np.dot(a, b) / max(la * lb, 1e-30), -1.0, 1.0))))
    area = float(abs(a[0] * b[1] - a[1] * b[0]))
    return la, lb, ang, area


def wrap_atoms_to_cell(apos, cell_lvs, natoms_per_mol=None):
    """Wrap into crystallographic cell [0,1)×[0,1). Prefer whole-molecule wrap if natoms_per_mol set.

    Assembly C6 placements often sit as a ring around origin spanning frac ∈ (−1,1).
    Molecule-COM wrap keeps each molecule intact (no bonds across cell edges).
    """
    apos = np.asarray(apos, dtype=np.float64).copy()
    B = np.column_stack([np.asarray(cell_lvs[0, :2], float), np.asarray(cell_lvs[1, :2], float)])
    Bi = np.linalg.inv(B)
    if natoms_per_mol is not None and natoms_per_mol > 0 and len(apos) % int(natoms_per_mol) == 0:
        n = int(natoms_per_mol)
        for k in range(len(apos) // n):
            sl = slice(k * n, (k + 1) * n)
            com = apos[sl, :2].mean(axis=0)
            f = Bi @ com
            shift = -np.floor(f)
            apos[sl, :2] += (B @ shift)
    else:
        frac = (Bi @ apos[:, :2].T).T
        frac = frac - np.floor(frac)
        apos[:, :2] = (B @ frac.T).T
    return apos


def replicate_cell_pbc(apos, enames, cell_lvs, n_pbc=1):
    """Tile atoms over (2 n_pbc+1)² lattice images. Returns (apos_rep, enames_rep, n_primary).

    enames must match apos length (one name per atom). Fail loud — do not zip-truncate.
    """
    apos = np.asarray(apos, dtype=np.float64)
    enames = list(enames)
    if len(enames) != len(apos):
        raise ValueError(f'replicate_cell_pbc: len(enames)={len(enames)} != len(apos)={len(apos)} '
                         f'(pass per-atom names for the full primary cell, not one molecule template)')
    a = np.asarray(cell_lvs[0], float)
    b = np.asarray(cell_lvs[1], float)
    chunks, names = [], []
    for i in range(-n_pbc, n_pbc + 1):
        for j in range(-n_pbc, n_pbc + 1):
            shift = i * a[:2] + j * b[:2]
            ap = apos.copy()
            ap[:, 0] += shift[0]
            ap[:, 1] += shift[1]
            chunks.append(ap)
            names.extend(enames)
    apos_rep = np.vstack(chunks)
    if len(names) != len(apos_rep):
        raise RuntimeError(f'replicate_cell_pbc internal: names={len(names)} apos={len(apos_rep)}')
    return apos_rep, names, len(apos)


def cell_scan_grid(cell_lvs, mol_z, z_clearance, dpos0_z, dx, margin=1.0):
    """Scan covering crystallographic cell parallelogram AABB + margin [Å]."""
    a = np.asarray(cell_lvs[0, :2], float)
    b = np.asarray(cell_lvs[1, :2], float)
    corners = np.array([[0., 0.], a, a + b, b])
    x0 = float(corners[:, 0].min()) - margin
    y0 = float(corners[:, 1].min()) - margin
    x1 = float(corners[:, 0].max()) + margin
    y1 = float(corners[:, 1].max()) + margin
    nx = max(2, int(np.ceil((x1 - x0) / dx)) + 1)
    ny = max(2, int(np.ceil((y1 - y0) / dx)) + 1)
    z0_tip = float(mol_z) + float(z_clearance) + abs(float(dpos0_z))
    scan_p0 = np.array([x0, y0, z0_tip], dtype=np.float32)
    scan_da = np.array([dx, 0., 0.], dtype=np.float32)
    scan_db = np.array([0., dx, 0.], dtype=np.float32)
    extent = [x0, x0 + (nx - 1) * dx, y0, y0 + (ny - 1) * dx]
    return (nx, ny), scan_p0, scan_da, scan_db, extent


def set_axes_to_cell(ax, cell_lvs, cell_origin=(0.0, 0.0), margin=2.0):
    """Crop view to unit-cell AABB + margin (Å)."""
    o = np.asarray(cell_origin, float)[:2]
    a = np.asarray(cell_lvs[0, :2], float)
    b = np.asarray(cell_lvs[1, :2], float)
    corners = np.array([o, o + a, o + a + b, o + b])
    ax.set_xlim(corners[:, 0].min() - margin, corners[:, 0].max() + margin)
    ax.set_ylim(corners[:, 1].min() - margin, corners[:, 1].max() + margin)
    ax.set_aspect('equal')


def overlay_afm_cell_pbc(ax, cell_lvs, cell_origin=(0.0, 0.0), n_rep=1, lw=0.9, color='0.45', ls='--', zorder=4):
    """Draw n_rep×n_rep periodic unit-cell images (dashed) around primary cell."""
    if cell_lvs is None or n_rep < 1:
        return
    o = np.asarray(cell_origin, dtype=np.float64)[:2]
    a, b = np.asarray(cell_lvs[0, :2], float), np.asarray(cell_lvs[1, :2], float)
    for i in range(-n_rep, n_rep + 1):
        for j in range(-n_rep, n_rep + 1):
            if i == 0 and j == 0:
                continue
            shift = i * a + j * b
            cpts = np.array([o + shift, o + a + shift, o + a + b + shift, o + b + shift, o + shift])
            ax.plot(cpts[:, 0], cpts[:, 1], color=color, ls=ls, lw=lw * 0.85, zorder=zorder)


def molecule_com_sites(apos, natoms_per_mol, labels=None):
    """List of (ix_name, x, y, z) per molecule COM in assembly."""
    apos = np.asarray(apos, dtype=np.float64)
    nmols = len(apos) // int(natoms_per_mol)
    out = []
    for k in range(nmols):
        sl = slice(k * natoms_per_mol, (k + 1) * natoms_per_mol)
        c = apos[sl].mean(axis=0)
        lab = labels[k] if labels and k < len(labels) else f'M{k}'
        out.append((lab, float(c[0]), float(c[1]), float(c[2])))
    return out


def plot_afm_sites_legend(arr_nxny, scan_xs, scan_ys, sites, extent=None, *, title='AFM sites',
                          cmap='gray', fname=None, save_dir='.', apos=None, bonds=None, cell_lvs=None,
                          cell_origin=(0.0, 0.0), show_bonds=False, show_cell=True, show_atoms=False,
                          show_top_atoms=False, top_dz=0.25, cell_pbc=1,
                          bond_lw=0.35, bond_alpha=0.22, dpi=160, **_extra):
    """Single-panel map with numbered site markers + legend (sites = list of (name,x,y[,val]))."""
    fig, ax = plt.subplots(figsize=(7.5, 7))
    imshow_afm(ax, arr_nxny, extent=extent, cmap=cmap, symmetric=False if cmap == 'gray' else True, title=title)
    overlay_afm_geometry(ax, apos=apos, bonds=bonds, cell_lvs=cell_lvs, cell_origin=cell_origin,
                         show_bonds=show_bonds, show_cell=show_cell, show_atoms=show_atoms,
                         show_top_atoms=show_top_atoms, top_dz=top_dz,
                         bond_lw=bond_lw, bond_alpha=bond_alpha)
    if show_cell and cell_lvs is not None and cell_pbc > 0:
        overlay_afm_cell_pbc(ax, cell_lvs, cell_origin, n_rep=int(cell_pbc))
    if cell_lvs is not None:
        set_axes_to_cell(ax, cell_lvs, cell_origin, margin=2.0)
    leg = []
    for si, site in enumerate(sites):
        name = site[0]
        x, y = float(site[1]), float(site[2])
        val = site[3] if len(site) > 3 else None
        ax.plot(x, y, 'o', mec='k', mfc='none', ms=12, mew=1.5, zorder=10)
        ax.annotate(name, (x, y), xytext=(6, 6), textcoords='offset points', fontsize=10, fontweight='bold', color='k',
                    bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='0.3', alpha=0.85), zorder=11)
        leg.append(f'{name}: ({x:.1f}, {y:.1f})' + (f'  df={val:.3e}' if val is not None else ''))
    fig.text(1.02, 0.98, '\n'.join(leg), transform=ax.transAxes, fontsize=8, va='top', ha='left',
             bbox=dict(boxstyle='round', fc='white', alpha=0.9, ec='0.5'))
    fig.tight_layout()
    if fname:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, fname)
        fig.savefig(path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        print(f'REVIEW: {path}')
    return fig, ax


def overlay_top_atoms(ax, apos, highlight_dz, ms=2.5, color='crimson', marker='.', zorder=15, label=None,
                      cell_lvs=None, n_pbc=0):
    """Mark atoms with z > zmax−highlight_dz (AFM contact proxy). Optional PBC images of tops."""
    from spammm.forcefields.AssemblyPlot import select_top_atoms, top_atoms_with_pbc
    apos = np.asarray(apos, dtype=np.float64)
    idx, zmax, z_cut = select_top_atoms(apos, highlight_dz)
    n_prim = len(idx)
    if cell_lvs is not None and n_pbc > 0:
        top_xyz, zmax, z_cut = top_atoms_with_pbc(apos, cell_lvs, highlight_dz, n_pbc=n_pbc)
    else:
        top_xyz = apos[idx] if n_prim else np.zeros((0, 3))
    if len(top_xyz) == 0:
        return top_xyz, zmax, z_cut
    lab = label or f'top z>{z_cut:.2f} (n={n_prim}' + ('+PBC)' if n_pbc else ')')
    ax.plot(top_xyz[:, 0], top_xyz[:, 1], marker, color=color, ms=float(ms), mew=0.0,
            linestyle='none', zorder=zorder, label=lab)
    return top_xyz, zmax, z_cut


def overlay_afm_geometry(ax, apos=None, bonds=None, cell_lvs=None, cell_origin=(0.0, 0.0),
                         show_bonds=True, show_cell=True, show_atoms=False, show_top_atoms=False,
                         top_dz=0.4, bond_lw=0.35, bond_alpha=0.22,
                         atom_ms=2.0, atom_alpha=0.55, atom_color='0.1',
                         top_ms=2.5, top_color='crimson', top_marker='.',
                         cell_lw=0.5, cell_color='lime', zorder=5):
    """Unit cell boundary + optional bond skeleton / atom dots / top-atom markers on AFM XY axes."""
    if apos is not None:
        apos = np.asarray(apos, dtype=np.float64)
    if show_bonds and bonds is not None and apos is not None:
        bonds = np.asarray(bonds, dtype=np.int32)
        segs = [[apos[i, :2], apos[j, :2]] for i, j in bonds]
        lc = LineCollection(segs, colors=[(0.2, 0.2, 0.2, float(bond_alpha))] * len(segs),
                            linewidths=float(bond_lw), capstyle='round', zorder=zorder)
        ax.add_collection(lc)
    if show_atoms and apos is not None:
        n_colors = len(atom_color) if not isinstance(atom_color, str) and hasattr(atom_color, '__len__') else 0
        per_atom_colors = False
        if n_colors == len(apos) and n_colors:
            per_atom_colors = isinstance(atom_color[0], str) or np.asarray(atom_color).ndim == 2
        if per_atom_colors:
            ax.scatter(apos[:, 0], apos[:, 1], c=list(atom_color), s=float(atom_ms)**2, alpha=float(atom_alpha), linewidths=0, zorder=zorder + 1)
        elif n_colors not in (0, 3, 4):
            raise ValueError(f'overlay_afm_geometry: per-atom atom_color length {n_colors} != natoms {len(apos)}')
        else:
            ax.plot(apos[:, 0], apos[:, 1], '.', color=atom_color, ms=float(atom_ms), alpha=float(atom_alpha), zorder=zorder + 1)
    if show_top_atoms and apos is not None and top_dz is not None:
        overlay_top_atoms(ax, apos, top_dz, ms=top_ms, color=top_color, marker=top_marker, zorder=zorder + 3,
                          cell_lvs=cell_lvs, n_pbc=1 if cell_lvs is not None else 0)
    if show_cell and cell_lvs is not None:
        o = np.asarray(cell_origin, dtype=np.float64)[:2]
        a, b = np.asarray(cell_lvs[0, :2], float), np.asarray(cell_lvs[1, :2], float)
        cpts = np.array([o, o + a, o + a + b, o + b, o])
        ax.plot(cpts[:, 0], cpts[:, 1], color=cell_color, ls='-', lw=float(cell_lw), zorder=zorder + 2)


def find_afm_map_extrema(arr_nxny, scan_xs, scan_ys, mode='min', n=3, exclude_edge=2):
    """Return up to n pixel extrema as (ix, iy, x, y, value). mode='min'|'max'."""
    a = np.asarray(arr_nxny, dtype=np.float64)
    xs, ys = np.asarray(scan_xs, float), np.asarray(scan_ys, float)
    mask = np.ones(a.shape, dtype=bool)
    e = int(exclude_edge)
    if e > 0:
        mask[:e, :] = mask[-e:, :] = mask[:, :e] = mask[:, -e:] = False
    work = np.where(mask, a, np.inf if mode == 'min' else -np.inf)
    flat = work.ravel()
    order = np.argsort(flat) if mode == 'min' else np.argsort(-flat)
    out = []
    for k in order:
        if len(out) >= n:
            break
        v = flat[k]
        if not np.isfinite(v):
            break
        ix, iy = np.unravel_index(int(k), a.shape)
        if any(abs(ix - p[0]) < 3 and abs(iy - p[1]) < 3 for p in out):
            continue
        out.append((int(ix), int(iy), float(xs[ix]), float(ys[iy]), float(a[ix, iy])))
    return out


def scan_axes_from_pts(pts3):
    """1D scan axes from run_scan* pts array (nx, ny, 3)."""
    pts3 = np.asarray(pts3, dtype=np.float64)
    return pts3[:, 0, 0], pts3[0, :, 1]


def crop_afm_xy(data, scan_xs, scan_ys, view_extent):
    """Crop (nx,ny[,nz]) AFM volume + axes to [xmin,xmax,ymin,ymax] for fair side-by-side compare.

    Returns (data_c, xs_c, ys_c, extent_c). If view_extent is None, returns inputs unchanged.
    """
    if view_extent is None:
        return np.asarray(data), np.asarray(scan_xs), np.asarray(scan_ys), scan_extent(scan_xs, scan_ys)
    xmin, xmax, ymin, ymax = [float(v) for v in view_extent]
    xs = np.asarray(scan_xs, float)
    ys = np.asarray(scan_ys, float)
    ix0 = int(np.searchsorted(xs, xmin, side='left'))
    ix1 = int(np.searchsorted(xs, xmax, side='right'))
    iy0 = int(np.searchsorted(ys, ymin, side='left'))
    iy1 = int(np.searchsorted(ys, ymax, side='right'))
    ix0 = max(0, min(ix0, len(xs) - 1)); ix1 = max(ix0 + 1, min(ix1, len(xs)))
    iy0 = max(0, min(iy0, len(ys) - 1)); iy1 = max(iy0 + 1, min(iy1, len(ys)))
    d = np.asarray(data)
    d = d[ix0:ix1, iy0:iy1, ...] if d.ndim >= 2 else d
    xs_c, ys_c = xs[ix0:ix1], ys[iy0:iy1]
    return d, xs_c, ys_c, scan_extent(xs_c, ys_c)


def imshow_afm(ax, arr_nxny, extent=None, cmap='bwr', symmetric=True, pct=99, title='', colorbar=True, transpose=True):
    """SSOT: one AFM XY map. `arr_nxny` is (nx,ny) scan layout; transposed for imshow by default.

    Returns the AxesImage. Prefer this over raw `ax.imshow(...)` for E/Fz/df maps.
    """
    data = np.asarray(arr_nxny).T if transpose else np.asarray(arr_nxny)
    kw = dict(origin='lower', cmap=cmap, aspect='equal')
    if extent is not None: kw['extent'] = extent
    if symmetric:
        kw['norm'] = safe_norm(data, pct=pct)
    im = ax.imshow(data, **kw)
    if title: ax.set_title(title)
    if colorbar: plt.colorbar(im, ax=ax, shrink=0.7, fraction=0.04, pad=0.02)
    return im


def plot_afm_height_panel(data, heights, iz=None, extent=None, label='Fz', cmap='bwr', fname=None, save_dir='.', figsize_col=2.8, dpi=150, ylabel=None, transpose=True, h_tip=None, height_label='probe', apos=None, bonds=None, cell_lvs=None, show_bonds=False, show_cell=False, show_atoms=False, show_top_atoms=False, top_dz=0.4, cell_pbc=0, bond_lw=0.35, bond_alpha=0.22, cell_origin=(0.0, 0.0), cell_lw=0.5, top_ms=2.5):
    """SSOT: row of XY maps at selected heights. `data` is (nx,ny,nz).

    Args:
        data: (nx, ny, nz) E/Fz/df volume
        heights: (nz,) probe heights [Å above zmax] when height_label='probe', else tip heights
        h_tip: optional (nz,) tip heights for subtitle when height_label='probe'
        height_label: 'probe' | 'tip' — which height to print in panel titles
        show_bonds / show_cell: optional geometry overlay (bond skeleton + unit cell)
        iz: list of z-indices (default: evenly spaced up to 6)
        extent: [xmin,xmax,ymin,ymax] or None
        label / ylabel: figure / left-axis label
        fname: if set, save under save_dir and close
    Returns:
        fig, axes
    """
    nz = data.shape[2]
    if iz is None:
        n = min(6, nz)
        iz = list(np.linspace(0, nz - 1, n, dtype=int))
    else:
        iz = [i for i in iz if 0 <= i < nz]
    fig, axes = plt.subplots(1, len(iz), figsize=(figsize_col * len(iz), figsize_col), squeeze=False)
    axes = axes[0]
    for ax, i in zip(axes, iz):
        h = float(heights[i]) if heights is not None else float(i)
        if height_label == 'probe' and h_tip is not None:
            title = f'probe {h:.1f}Å\ntip {float(h_tip[i]):.1f}Å'
        elif height_label == 'tip':
            title = f'tip {h:.1f}Å'
        else:
            title = f'h={h:.1f}Å'
        imshow_afm(ax, data[:, :, i], extent=extent, cmap=cmap, title=title, transpose=transpose)
        if show_bonds or show_cell or show_atoms or show_top_atoms:
            overlay_afm_geometry(ax, apos=apos, bonds=bonds, cell_lvs=cell_lvs, cell_origin=cell_origin,
                                 show_bonds=show_bonds, show_cell=show_cell, show_atoms=show_atoms,
                                 show_top_atoms=show_top_atoms, top_dz=top_dz,
                                 bond_lw=bond_lw, bond_alpha=bond_alpha, cell_lw=cell_lw, top_ms=top_ms)
            if show_cell and cell_lvs is not None and cell_pbc > 0:
                overlay_afm_cell_pbc(ax, cell_lvs, cell_origin, n_rep=int(cell_pbc), lw=float(cell_lw))
        ax.tick_params(labelsize=5)
    if ylabel or label:
        axes[0].set_ylabel(ylabel or label, fontsize=8)
    fig.suptitle(label, fontsize=11)
    fig.tight_layout()
    if fname is not None:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, fname)
        fig.savefig(path, dpi=dpi, bbox_inches='tight'); plt.close(fig)
        print(f"  Saved {path}")
    return fig, axes


def plot_afm_df_Fz_height_strip(df, Fz, heights_probe, extent=None, *, iz=None, h_tip=None,
                                title='', apos=None, cell_lvs=None, cell_origin=(0.0, 0.0),
                                top_dz=0.25, cell_lw=0.5, top_ms=2.2, cmap_df='gray', cmap_Fz='bwr',
                                fname=None, save_dir='.', figsize_col=2.2, dpi=150, amp=None):
    """SSOT assembly AFM panel: 2 rows (df, Fz) × selected heights; thin cell + top-atom dots only."""
    nz = int(Fz.shape[2])
    if iz is None:
        n = min(6, nz)
        iz = list(np.linspace(0, nz - 1, n, dtype=int))
    else:
        iz = [int(i) for i in iz if 0 <= int(i) < nz]
    n_h = len(iz)
    fig, axes = plt.subplots(2, n_h, figsize=(figsize_col * n_h, 4.6), squeeze=False)
    rows = [('df', df, cmap_df, False), ('Fz', Fz, cmap_Fz, True)]
    for col, i in enumerate(iz):
        hp = float(heights_probe[i])
        ht = float(h_tip[i]) if h_tip is not None else None
        for row, (ylab, arr, cmap, sym) in enumerate(rows):
            ax = axes[row, col]
            ttl = ''
            if row == 0:
                ttl = f'probe {hp:.1f}Å' + (f'\ntip {ht:.1f}Å' if ht is not None else '')
            imshow_afm(ax, arr[:, :, i], extent=extent, cmap=cmap, symmetric=sym, title=ttl,
                       colorbar=(col == n_h - 1))
            overlay_afm_geometry(ax, apos=apos, bonds=None, cell_lvs=cell_lvs, cell_origin=cell_origin,
                                 show_bonds=False, show_cell=cell_lvs is not None, show_atoms=False,
                                 show_top_atoms=apos is not None, top_dz=top_dz,
                                 cell_lw=cell_lw, top_ms=top_ms)
            if cell_lvs is not None:
                set_axes_to_cell(ax, cell_lvs, cell_origin, margin=1.0)
            ax.set_xticks([]); ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(ylab, fontsize=9)
    note = f'  amp={float(amp):.2f}Å' if amp is not None else ''
    fig.suptitle((title or 'df / Fz') + note + '  (cell lw=0.5; red .= top atoms)', fontsize=10)
    fig.tight_layout()
    if fname is not None:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, fname)
        fig.savefig(path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        print(f'REVIEW: {path}')
    return fig, axes


def afm_panel_clim(arr, *, scale='per_image', pct=99.0, symmetric=False):
    """Color limits for one AFM XY panel.

    scale:
      'per_image' — this array only (experimental-style relative contrast)
      (common / per_column handled by caller who passes a pooled array)
    symmetric: if True, return ±max(|lo|,|hi|) (diverging); else independent min/max.
    """
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return -1e-30, 1e-30
    lo = float(np.percentile(a, 100.0 - float(pct)))
    hi = float(np.percentile(a, float(pct)))
    if not np.isfinite(lo): lo = float(np.nanmin(a)) if np.isfinite(np.nanmin(a)) else -1e-30
    if not np.isfinite(hi): hi = float(np.nanmax(a)) if np.isfinite(np.nanmax(a)) else 1e-30
    if hi <= lo:
        hi = lo + 1e-30
    if symmetric:
        v = max(abs(lo), abs(hi), 1e-30)
        return -v, v
    return lo, hi


def _afm_strip_symmetric(qty):
    """Symmetric color scale only for signed force/energy-like quantities."""
    q = str(qty)
    if q == 'E_diss':
        return False  # dissipation is always ≥ 0
    return q == 'Fz' or q.startswith('E') or q.startswith('F')


def plot_afm_variant_height_strip(variants, row_specs, heights, out_path, *,
                                  scale='per_image', title='', dpi=140, pct=99.0,
                                  colorbar=None, figsize_col=None, figsize_row=None,
                                  amp=None, apos=None, show_atoms=False, extent=None,
                                  atom_ms=2.0, atom_alpha=0.55, amp_align=False, amp_z=None,
                                  long_axis_vertical=True, tight=True, df_share_column_clim=False,
                                  apos_by_key=None, atom_colors_by_key=None):
    """Multi-row × multi-height AFM compare strip (df/Fz/STM/BR-STM × methods).

    USER SSOT defaults (do not regress — skill:`afm-plotting`):
      - scale='per_image': each panel has its own vmin/vmax (esp. df — never shared df clim)
      - long_axis_vertical=True: transpose so molecular long axis is vertical (more z-columns on screen)
      - tight=True: figure aspect matches data so aspect='equal' fills axes (no letterbox gaps)

    Args:
        variants: dict key → {'df': (nx,ny,nz), 'Fz': (nx,ny,nz), ...}
        row_specs: list of (qty, key, ylabel, cmap)
        heights: (nz,) column labels = df probe heights when amp_align
        scale: 'per_image' (default) | 'per_column' | 'common'
        long_axis_vertical: if True, display so max(nx,ny) is the vertical image axis
        tight: pack panels; figure inches ∝ display pixels so no empty bands inside axes
        colorbar: None → False when scale=='per_image' or tight; else True
        apos_by_key / atom_colors_by_key: optional per-row atom positions and per-atom colors
            keyed by variant key (for molecule galleries where rows are different molecules)
        df_share_column_clim: opt-in (codec/compression validation ONLY) — df participates
            in per-column shared clim so amplitude loss stays visible across rows. Forbidden
            for the experiment-style compare strips (USER SSOT: df per-panel there).
            True = plain shared percentile clim (e.g. grayscale); 'symmetric' = shared
            diverging +/-max clim (for bwr difference/artifact panels).
    """
    heights = np.asarray(heights, dtype=np.float64)
    n_h = len(heights)
    n_r = len(row_specs)

    q0, k0, _, _ = row_specs[0]
    a0 = np.asarray(variants[k0][q0][:, :, 0])
    nx0, ny0 = int(a0.shape[0]), int(a0.shape[1])
    # imshow(arr.T): horiz=nx, vert=ny. If nx>=ny and long_axis_vertical → imshow(arr): vert=nx.
    rot90_long = bool(long_axis_vertical) and (nx0 >= ny0)
    disp_h = nx0 if rot90_long else ny0  # image rows
    disp_w = ny0 if rot90_long else nx0  # image cols

    # Figure size from data pixels so aspect='equal' fills each axes (no white letterbox)
    inch_per_px = 0.011
    label_w, title_h = (0.55, 0.42) if tight else (1.2, 0.9)
    if figsize_col is not None and figsize_row is not None:
        fig_w = figsize_col * n_h + label_w
        fig_h = figsize_row * n_r + title_h
    else:
        fig_w = disp_w * inch_per_px * n_h + label_w
        fig_h = disp_h * inch_per_px * n_r + title_h

    if colorbar is None:
        colorbar = not (tight or scale == 'per_image')
    if colorbar:
        fig_w += 0.7

    fig = plt.figure(figsize=(fig_w, fig_h))
    # Grid cells match data aspect (fig inches ∝ disp pixels) → no letterbox; wspace/hspace≈0
    gs = fig.add_gridspec(
        n_r, n_h,
        left=(0.06 if tight else 0.08), right=(0.995 if not colorbar else 0.92),
        bottom=(0.01 if tight else 0.04), top=(0.90 if title else 0.96),
        wspace=(0.0 if tight else 0.05), hspace=(0.0 if tight else 0.08),
    )
    axes = np.empty((n_r, n_h), dtype=object)
    for ir in range(n_r):
        for ih in range(n_h):
            axes[ir, ih] = fig.add_subplot(gs[ir, ih])

    qty_keys = {}
    for qty, key, _, _ in row_specs:
        qty_keys.setdefault(qty, []).append(key)

    common_clim = {}
    if scale == 'common':
        for qty, keys in qty_keys.items():
            stack = np.concatenate([np.asarray(variants[k][qty], dtype=np.float64).ravel() for k in keys])
            common_clim[qty] = afm_panel_clim(stack, pct=pct, symmetric=_afm_strip_symmetric(qty))

    for ih in range(n_h):
        col_clim = {}
        if scale == 'per_column':
            for qty, keys in qty_keys.items():
                if qty == 'df' and not df_share_column_clim:
                    continue  # df never shares column clim (unless codec-validation opt-in)
                stack = np.concatenate([
                    np.asarray(variants[k][qty][:, :, ih], dtype=np.float64).ravel() for k in keys])
                col_clim[qty] = afm_panel_clim(stack, pct=pct, symmetric=_afm_strip_symmetric(qty) or (qty == 'df' and df_share_column_clim == 'symmetric'))

        for ir, (qty, key, ylab, cmap) in enumerate(row_specs):
            ax = axes[ir, ih]
            arr = np.asarray(variants[key][qty][:, :, ih], dtype=np.float64)
            # df: always per-image vmin/vmax (full image range — USER SSOT, never shared df clim)
            if qty == 'df' and not (df_share_column_clim and scale == 'per_column'):
                vmin = float(np.min(arr)); vmax = float(np.max(arr))
                if not np.isfinite(vmin): vmin = -1e-30
                if not np.isfinite(vmax) or vmax <= vmin: vmax = vmin + 1e-30
            elif scale == 'per_image':
                vmin, vmax = afm_panel_clim(arr, pct=pct, symmetric=_afm_strip_symmetric(qty))
            elif scale == 'per_column':
                vmin, vmax = col_clim[qty]
            else:
                vmin, vmax = common_clim[qty]
            view = arr if rot90_long else arr.T
            ext = extent
            if ext is not None and rot90_long:
                ext = (ext[2], ext[3], ext[0], ext[1])
            im = ax.imshow(view, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax, aspect='equal',
                           extent=ext, interpolation='bilinear')
            ax.set_box_aspect(disp_h / max(disp_w, 1))  # no letterbox gaps
            ax.set_xticks([]); ax.set_yticks([])
            for _sp in ax.spines.values():
                _sp.set_linewidth(0.3)
            apos_row = apos_by_key.get(key) if apos_by_key is not None else apos
            atom_color = atom_colors_by_key.get(key, '0.1') if atom_colors_by_key is not None else '0.1'
            if show_atoms and apos_row is not None:
                ap = np.asarray(apos_row, dtype=np.float64)
                if rot90_long and ap.ndim == 2 and ap.shape[1] >= 2:
                    ap_disp = ap.copy()
                    ap_disp[:, 0], ap_disp[:, 1] = ap[:, 1], ap[:, 0]
                    overlay_afm_geometry(ax, apos=ap_disp, show_bonds=False, show_cell=False,
                                         show_atoms=True, atom_ms=atom_ms, atom_alpha=atom_alpha, atom_color=atom_color)
                else:
                    overlay_afm_geometry(ax, apos=apos_row, show_bonds=False, show_cell=False, show_atoms=True,
                                         atom_ms=atom_ms, atom_alpha=atom_alpha, atom_color=atom_color)
            if ir == 0:
                ax.set_title(f'{heights[ih]:.2f}', fontsize=6, pad=1)
            if ih == 0:
                ax.set_ylabel(ylab, fontsize=6)
            if colorbar and ih == n_h - 1:
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            elif qty == 'E_diss' and ih == n_h - 1:
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    scale_note = {
        'per_image': 'clim=per panel (df always)',
        'per_column': ('clim=shared/column ALL rows (codec validation)' if df_share_column_clim
                       else 'Fz clim=shared/column; df=per panel'),
        'common': 'clim=common per qty (df still per panel)',
    }.get(scale, scale)
    amp_note = ''
    if amp is not None and amp_align:
        dz_align = float(amp) if amp_z is None else float(amp_z)
        amp_note = f' | amp={float(amp):.2f}Å Fz@h−{dz_align:.2f}Å'
    elif amp is not None:
        amp_note = f' | amp={float(amp):.2f}Å'
    rot_note = ' | long→vertical' if rot90_long else ''
    fig.suptitle(f'{title}\n{scale_note}{amp_note}{rot_note}', fontsize=8, y=0.995)
    # packing already set via gridspec; do not call tight_layout (reopens gaps)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or '.', exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)
    print(f'REVIEW: {out_path}')
    return out_path


def afm_df_height_stacks(h_min, h_max, h_step, amp=1.0, amp_align=True, osc_dir=(0., 0., 1.)):
    """SSOT AFM height ladders (skill:`afm-plotting` / CLI afm).

    z-reference = h_Fz = probe atom (O) center position above molecule plane (z=0).
    See doc/figures/z_reference_geometry.svg. Contact at h_Fz = R_O + R_C ≈ 3.56 Å.
    Only the z component of the oscillation changes the closest-approach height.
    Pure lateral oscillation therefore keeps h_df, h_Fz, and all displayed slices on z.

    Returns:
        h_df:   oscillation-center z heights (df is extracted here)
        h_Fz:   probe atom (O) center heights = physical z (Fz/dXY/BR-STM here)
        h_scan: dense z approach covering h_df ± amp*abs(n_z) for compute_df_amp_dir
    """
    def _h_stack(h0, h1, dz):
        n = int(round((float(h1) - float(h0)) / float(dz))) + 1
        return (float(h0) + np.arange(n, dtype=np.float64) * float(dz)).astype(np.float32)
    h_df = _h_stack(h_min, h_max, h_step)
    amp = float(amp)
    osc_n = np.asarray(osc_dir, dtype=np.float64)
    osc_norm = float(np.linalg.norm(osc_n))
    if osc_n.shape != (3,) or not np.isfinite(osc_norm) or osc_norm <= 0.0:
        raise ValueError(f'afm_df_height_stacks: osc_dir must be a finite non-zero vector, got {osc_dir!r}')
    osc_n /= osc_norm
    amp_z = amp*abs(float(osc_n[2]))
    h_Fz = (h_df.astype(np.float64) - amp_z).astype(np.float32) if amp_align else h_df.copy()
    h_scan = _h_stack(float(h_df[0]) - amp_z, float(h_df[-1]) + amp_z, h_step)
    if len(h_scan) < 3:
        raise ValueError(f'afm_df_height_stacks: need denser heights for amp={amp}: n_scan={len(h_scan)}')
    return h_df, h_Fz, h_scan


def plot_afm_df_Fz_tworow(
    df_relax, Fz_unrelax, heights_tip, heights_probe, extent=None, *,
    title=None, bond_length=None, cmap_df='gray', cmap_Fz='seismic',
    figsize_col=2.0, dpi=140, fname=None, save_dir='.', apos=None, Fz_relax=None,
    scan_xs=None, scan_ys=None, view_extent=None,
):
    """ Backward-compat wrapper → `plot_afm_Fz_df_threerow` (omit Fz_relax for 2-row)."""
    return plot_afm_Fz_df_threerow(
        Fz_unrelax, Fz_relax, df_relax, heights_tip, heights_probe, extent=extent,
        title=title, bond_length=bond_length, cmap_df=cmap_df, cmap_Fz=cmap_Fz,
        figsize_col=figsize_col, dpi=dpi, fname=fname, save_dir=save_dir, apos=apos,
        scan_xs=scan_xs, scan_ys=scan_ys, view_extent=view_extent,
    )


def plot_afm_Fz_df_threerow(
    Fz_unrelax, Fz_relax, df_relax, heights_tip, heights_probe, extent=None, *,
    title=None, bond_length=None, amp=None, cmap_df='gray', cmap_Fz='seismic',
    figsize_col=1.85, dpi=140, fname=None, save_dir='.', apos=None,
    scan_xs=None, scan_ys=None, view_extent=None,
):
    """SSOT: up to 3×nz panel — Fz_unrelax / Fz_relax / df at probe plane.

    Tip / lever: column i has tip-apex `heights_tip[i]`, probe `heights_probe[i]` (= tip − L).
    All maps at the **probe** plane. Pass `Fz_relax=None` to skip the middle row (2-row mode).

    Row order (top→bottom): Fz unrelax (GridFF) · Fz relax (PP OutFz) · df (amp-averaged).

    Compare consistency:
      - `view_extent=[xmin,xmax,ymin,ymax]` crops all rows to the same XY window (use FDBM
        extent when overlaying Kriging). Prefer over mismatched full GridFF boxes.
      - `apos` must be **atoms** (natoms×2/3), never Kriging `points_clean` sample sites.
    """
    Fu, Fr, df = Fz_unrelax, Fz_relax, df_relax
    if view_extent is not None:
        if scan_xs is None or scan_ys is None:
            raise ValueError('plot_afm_Fz_df_threerow: view_extent requires scan_xs and scan_ys')
        Fu, xs_c, ys_c, extent = crop_afm_xy(Fu, scan_xs, scan_ys, view_extent)
        if Fr is not None:
            Fr, _, _, _ = crop_afm_xy(Fr, scan_xs, scan_ys, view_extent)
        if df is not None:
            df, _, _, _ = crop_afm_xy(df, scan_xs, scan_ys, view_extent)
    elif extent is None and scan_xs is not None and scan_ys is not None:
        extent = scan_extent(scan_xs, scan_ys)

    nz = int(Fu.shape[2])
    assert len(heights_tip) == nz and len(heights_probe) == nz
    rows = [('Fz unrelax', Fu, cmap_Fz)]
    if Fr is not None:
        assert Fr.shape[2] == nz
        rows.append(('Fz relax', Fr, cmap_Fz))
    if df is not None:
        assert df.shape[2] == nz
        rows.append(('df relax', df, cmap_df))
    nrows = len(rows)
    fig, axes = plt.subplots(nrows, nz, figsize=(figsize_col * nz, 2.15 * nrows), squeeze=False)
    Lnote = f'  L={float(bond_length):.2f}Å' if bond_length is not None else ''
    Anote = f'  amp={float(amp):.2f}Å' if amp is not None else ''
    if title is None:
        title = f'Fz unrelax / Fz relax / df{Lnote}{Anote}'
    fig.suptitle(title, fontsize=9)
    for i in range(nz):
        ht, hp = float(heights_tip[i]), float(heights_probe[i])
        for row, (ylab, arr, cmap) in enumerate(rows):
            ax = axes[row, i]
            imshow_afm(ax, arr[:, :, i], extent=extent, cmap=cmap, colorbar=(i == nz - 1),
                       title=(f'tip={ht:.1f}  probe={hp:.1f}' if row == 0 else ''),
                       transpose=True)
            if apos is not None:
                ax.plot(np.asarray(apos)[:, 0], np.asarray(apos)[:, 1], 'c.', ms=1.2, alpha=0.55)
            if view_extent is not None:
                ax.set_xlim(float(view_extent[0]), float(view_extent[1]))
                ax.set_ylim(float(view_extent[2]), float(view_extent[3]))
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_ylabel(ylab, fontsize=8)
    fig.tight_layout()
    if fname is not None:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, fname)
        fig.savefig(path, dpi=dpi, bbox_inches='tight'); plt.close(fig)
        print(f"  Saved {path}")
    return fig, axes


def plot_afm_z_profiles(z, profiles, xlabel='z [Å]', ylabel='value', title=None, fname=None, save_dir='.', ax=None, dpi=150):
    """SSOT: 1D E(z) / Fz(z) / df(z) curves.

    Args:
        z: (nz,) heights
        profiles: dict name->1d array, or list of (y, label, plot_kwargs)
        fname: if set, save under save_dir and close
    Returns:
        fig, ax
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4.5))
    else:
        fig = ax.figure
    if isinstance(profiles, dict):
        items = [(y, name, {}) for name, y in profiles.items()]
    else:
        items = []
        for p in profiles:
            if len(p) == 2: items.append((p[0], p[1], {}))
            else: items.append((p[0], p[1], p[2]))
    for y, lab, kw in items:
        ax.plot(z, y, label=lab, **kw)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    if title: ax.set_title(title)
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    if fname is not None:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, fname)
        fig.savefig(path, dpi=dpi, bbox_inches='tight'); plt.close(fig)
        print(f"  Saved {path}")
    return fig, ax


# ── Canonical FDBM vs reference z-layout (arbitrary probe sites) ───────────────
# SSOT for diagnostic E(z)/V(z) panels (Import_KrigingGridFF / DFT↔DFTB).
# Normalization: E − E(z=6 Å), V − V(z=8 Å). Yellow band marks z ≥ z_well.
#
# Tip / probe (PP lever): tip_z = probe_z + bond_length. AFM GridFF / FDBM volumes
# are sampled at the **probe** (O apex) plane. df uses oscillation amp (peak) so
# closest approach ≈ probe_z − amp — see skill:afm-plotting.

_DEFAULT_SITE_COLORS = ('tab:blue', 'tab:green', 'tab:purple', 'tab:orange', 'tab:red', 'tab:brown', 'tab:pink', 'tab:cyan')


def normalize_probe_sites(sites):
    """Accept list of (name, xy[, color]) or dicts {name, xy, color?} → list of (name, xy[2], color)."""
    out = []
    for i, s in enumerate(sites):
        if isinstance(s, dict):
            name = s['name']
            xy = np.asarray(s['xy'], float).ravel()[:2]
            c = s.get('color', _DEFAULT_SITE_COLORS[i % len(_DEFAULT_SITE_COLORS)])
        else:
            name = s[0]
            xy = np.asarray(s[1], float).ravel()[:2]
            c = s[2] if len(s) > 2 else _DEFAULT_SITE_COLORS[i % len(_DEFAULT_SITE_COLORS)]
        out.append((str(name), xy.copy(), c))
    if not out:
        raise ValueError('normalize_probe_sites: empty sites')
    return out


def fdbm_probe_sites_from_indices(apos, indices, names=None, colors=None):
    """Build probe site list from atom indices (any molecule / any count).

    Args:
        apos: (natoms, 3)
        indices: sequence of atom indices
        names: optional labels (default atom{i})
        colors: optional colors (cycles tab: palette)
    """
    apos = np.asarray(apos, float)
    indices = [int(i) for i in indices]
    if names is None:
        names = [f'atom{i}' for i in indices]
    if colors is None:
        colors = [_DEFAULT_SITE_COLORS[k % len(_DEFAULT_SITE_COLORS)] for k in range(len(indices))]
    if not (len(names) == len(indices) == len(colors)):
        raise ValueError('fdbm_probe_sites_from_indices: names/indices/colors length mismatch')
    return [(names[k], apos[indices[k], :2].copy(), colors[k]) for k in range(len(indices))]


def fdbm_probe_sites_nch(apos, Zs, colors=None):
    """Pyridine helper: N, farthest C from N (para-C), farthest H from N (para-H).

    Opposite-C is carbon (Z==6), never H. For general molecules use
    `fdbm_probe_sites_from_indices` or pass any list to `normalize_probe_sites`.
    """
    apos = np.asarray(apos, float)
    Zs = np.asarray(Zs)
    if colors is None:
        colors = {'N': 'tab:blue', 'para-C': 'tab:green', 'para-H': 'tab:purple'}
    iN = int(np.where(np.isclose(Zs, 7))[0][0])
    iCs = np.where(np.isclose(Zs, 6))[0]
    iHs = np.where(np.isclose(Zs, 1))[0]
    iC = int(iCs[np.argmax(np.sum((apos[iCs, :2] - apos[iN, :2]) ** 2, axis=1))])
    iH = int(iHs[np.argmax(np.sum((apos[iHs, :2] - apos[iN, :2]) ** 2, axis=1))])
    return [
        ('N', apos[iN, :2].copy(), colors['N']),
        ('para-C', apos[iC, :2].copy(), colors['para-C']),
        ('para-H', apos[iH, :2].copy(), colors['para-H']),
    ]


def afm_tip_probe_heights(tip_min, tip_max, tip_step, bond_length):
    """Tip-apex ladder and matching probe heights (probe = tip − L).

    Returns (heights_tip, heights_probe) float arrays.
    """
    tip = np.arange(float(tip_min), float(tip_max) + 0.5 * float(tip_step), float(tip_step))
    L = float(bond_length)
    return tip, tip - L


def sample_field_z_profile(F, origin, step, xy, zs, zref=None, order=1):
    """Sample 3D field along z at fixed XY; optional subtract F(zref).

    order=1 (default): trilinear via map_coordinates — smooth curves for plots.
    order=0: nearest voxel (stair-steps; avoid for diagnostics).
    """
    from scipy.ndimage import map_coordinates
    F = np.asarray(F, float)
    o = np.asarray(origin, float).ravel()[:3]
    s = float(np.asarray(step).reshape(-1)[0])
    zs = np.asarray(zs, float)
    fx = np.full(len(zs), (xy[0] - o[0]) / s)
    fy = np.full(len(zs), (xy[1] - o[1]) / s)
    fz = (zs - o[2]) / s
    out = map_coordinates(F, np.vstack([fx, fy, fz]), order=int(order), mode='nearest')
    if zref is not None:
        out = out - out[np.argmin(np.abs(zs - float(zref)))]
    return out


def _shade_zwell(ax, ylim, z0=2.5, z1=None):
    if z1 is None:
        z1 = ax.get_xlim()[1]
    ax.fill_betweenx([-ylim, ylim], z0, z1, color='yellow', alpha=0.08)


def plot_fdbm_rho_E_sites(
    sites, rho_curves, E_curves, *, mol_z=0.0,
    z_rho=(-2.0, 2.0), z_E=(1.0, 6.0), zref_E=6.0, z_well=2.5,
    ylim_E=0.2, n_z=321, title=None, figsize=None, fname=None, save_dir='.', dpi=140,
):
    """Two-row ρ + E z-profiles for a short probe-site list (default: N and para-H).

    rho_curves / E_curves: list of (label, field, origin, step, style_dict).
    style_dict keys go to Axes.plot (color, ls, lw, alpha, …).
    E curves are zeroed at mol_z+zref_E. Yellow band on E: z ≥ mol_z+z_well.
    ρ z-axis: [mol_z+z_rho[0], mol_z+z_rho[1]]; E: [mol_z+z_E[0], mol_z+z_E[1]].
    """
    sites = normalize_probe_sites(sites)
    n = len(sites)
    if figsize is None:
        figsize = (max(7.5, 3.6 * n), 7.0)
    zs_r = np.linspace(mol_z + float(z_rho[0]), mol_z + float(z_rho[1]), int(n_z))
    zs_e = np.linspace(mol_z + float(z_E[0]), mol_z + float(z_E[1]), int(n_z))
    zref = mol_z + float(zref_E)
    fig, axes = plt.subplots(2, n, figsize=figsize, sharex='row', squeeze=False)
    if title:
        fig.suptitle(title, fontsize=10)
    for ic, (name, xy, _col) in enumerate(sites):
        ax = axes[0, ic]
        for lab, F, origin, step, sty in rho_curves:
            ax.plot(zs_r, sample_field_z_profile(F, origin, step, xy, zs_r),
                    label=lab, **(sty or {}))
        ax.axhline(0, color='k', lw=0.4)
        ax.axvline(mol_z, color='gray', ls=':', lw=0.8)
        ax.set_title(f'{name}  xy=({xy[0]:+.2f},{xy[1]:+.2f})', fontsize=9)
        ax.set_xlim(zs_r[0], zs_r[-1])
        if ic == 0:
            ax.set_ylabel('ρ [e/Å³]', fontsize=8)
            ax.legend(fontsize=6, loc='best')
        ax.grid(True, alpha=0.3)

        ax = axes[1, ic]
        for lab, F, origin, step, sty in E_curves:
            ax.plot(zs_e, sample_field_z_profile(F, origin, step, xy, zs_e, zref=zref),
                    label=lab, **(sty or {}))
        ax.axhline(0, color='k', lw=0.4)
        ax.axvspan(mol_z + float(z_well), zs_e[-1], color='yellow', alpha=0.08)
        ax.set_ylim(-float(ylim_E), float(ylim_E))
        ax.set_xlim(zs_e[0], zs_e[-1])
        ax.set_xlabel('z [Å]')
        if ic == 0:
            ax.set_ylabel(f'E−E(+{float(zref_E):.0f}) [eV] (±{ylim_E})', fontsize=8)
            ax.legend(fontsize=6, loc='best', ncol=2)
        ax.grid(True, alpha=0.3)
    fig.tight_layout(rect=[0, 0.02, 1, 0.94 if title else 0.98])
    if fname:
        import os
        path = fname if os.path.isabs(fname) else os.path.join(save_dir, fname)
        fig.savefig(path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        return path
    return fig


def plot_fdbm_vs_kriging_zlayout(
    sites, origin, step, V_ES, E_pauli, E_es, E_vdw, E_tot, *,
    kriging_E=None, sites_krig=None, A_pauli=None, beta_pauli=None,
    title=None, title_extra='', zs=None, zs_v=None, z_well=2.5,
    ylim_V=0.2, ylim_Ees=0.05, ylim_PauliTot=0.1, ylim_site=0.1,
    zref_E=6.0, zref_V=8.0, figsize=None, fname=None, save_dir='.', dpi=140,
):
    """Canonical FDBM vs Kriging z-profile layout for **any number of probe sites**.

    Top row (3 panels, sites as colored lines):
      V_ES (±ylim_V) · E_es (±ylim_Ees) · E_Pauli(dashed)+E_tot(solid) (±ylim_PauliTot, lw=0.5)
    Bottom row (**one panel per site**): Kriging, E_tot, E_Pauli, E_es, E_vdW (±ylim_site)

    Energies zeroed at zref_E; V at zref_V. Yellow band = z ≥ z_well.

    Args:
        sites: any length — list of (name, xy[, color]) or dicts; see `normalize_probe_sites`
        kriging_E: callable (xy, zs)->1d already zeroed at zref_E, or None
        sites_krig: optional Kriging XY sites (same order/length as sites)
    """
    sites = normalize_probe_sites(sites)
    n_sites = len(sites)
    o = np.asarray(origin, float)
    s = float(np.asarray(step).reshape(-1)[0])
    if zs is None:
        zs = np.arange(1.6, 6.01, 0.1)
    if zs_v is None:
        zs_v = np.arange(1.5, 8.01, 0.1)
    if sites_krig is None:
        sites_krig = sites
    else:
        sites_krig = normalize_probe_sites(sites_krig)
        if len(sites_krig) != n_sites:
            raise ValueError(f'sites_krig length {len(sites_krig)} != sites {n_sites}')

    ncols = max(3, n_sites)
    if figsize is None:
        figsize = (max(11.0, 3.2 * ncols), 7.5)
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, ncols, height_ratios=[1.0, 1.05], hspace=0.32, wspace=0.28)
    ab = ''
    if A_pauli is not None and beta_pauli is not None:
        ab = f'  A={float(A_pauli):.2f} β={float(beta_pauli):.3f}'
    if title is None:
        title = (
            f'FDBM vs Kriging  |  E−E({zref_E:g}), V−V({zref_V:g})  |  n_sites={n_sites}\n'
            f'Top: V_ES ±{ylim_V} · E_es ±{ylim_Ees} · E_Pauli(dashed)+E_tot(solid) ±{ylim_PauliTot}  |  '
            f'Bottom: per-site ±{ylim_site}{ab}  {title_extra}'
        )
    fig.suptitle(title, fontsize=9)

    # Top: 3 component panels (left-aligned if ncols > 3)
    ax = fig.add_subplot(gs[0, 0])
    for name, xy, c in sites:
        ax.plot(zs_v, sample_field_z_profile(V_ES, o, s, xy, zs_v, zref_V), color=c, lw=1.5, label=name)
    ax.axhline(0, color='k', lw=0.5); ax.axvline(z_well, color='gray', ls=':', lw=1)
    ax.set_xlim(float(zs_v[0]), float(zs_v[-1])); ax.set_ylim(-ylim_V, ylim_V)
    ax.set_title('V_ES (sites overlapped)'); ax.set_xlabel('z [Å]'); ax.set_ylabel(f'V−V({zref_V:g}) [eV]')
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3); _shade_zwell(ax, ylim_V, z_well, float(zs_v[-1]))

    ax = fig.add_subplot(gs[0, 1])
    for name, xy, c in sites:
        ax.plot(zs, sample_field_z_profile(E_es, o, s, xy, zs, zref_E), color=c, lw=1.5, label=name)
    ax.axhline(0, color='k', lw=0.5); ax.axvline(z_well, color='gray', ls=':', lw=1)
    ax.set_xlim(float(zs[0]), float(zs[-1])); ax.set_ylim(-ylim_Ees, ylim_Ees)
    ax.set_title('E_es (sites overlapped)'); ax.set_xlabel('z [Å]'); ax.set_ylabel(f'E_es−E({zref_E:g}) [eV]')
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3); _shade_zwell(ax, ylim_Ees, z_well)

    ax = fig.add_subplot(gs[0, 2])
    for name, xy, c in sites:
        ax.plot(zs, sample_field_z_profile(E_tot, o, s, xy, zs, zref_E), color=c, lw=0.5, ls='-', label=f'{name} E_tot')
        ax.plot(zs, sample_field_z_profile(E_pauli, o, s, xy, zs, zref_E), color=c, lw=0.5, ls='--', label=f'{name} E_Pauli')
    ax.axhline(0, color='k', lw=0.5); ax.axvline(z_well, color='gray', ls=':', lw=1)
    ax.set_xlim(float(zs[0]), float(zs[-1])); ax.set_ylim(-ylim_PauliTot, ylim_PauliTot)
    ax.set_title('E_Pauli (dashed) + E_tot (solid)'); ax.set_xlabel('z [Å]'); ax.set_ylabel(f'E−E({zref_E:g}) [eV]')
    ax.legend(fontsize=6, ncol=2); ax.grid(True, alpha=0.3); _shade_zwell(ax, ylim_PauliTot, z_well)

    # Bottom: one panel per site
    for i, ((name, xy, c), (_, xyk, _)) in enumerate(zip(sites, sites_krig)):
        ax = fig.add_subplot(gs[1, i])
        ax.axhline(0, color='k', lw=0.5); ax.axvline(z_well, color='gray', ls=':', lw=1)
        if kriging_E is not None:
            ax.plot(zs, kriging_E(xyk, zs), 'k-', lw=2.2, label='Kriging')
        ax.plot(zs, sample_field_z_profile(E_tot, o, s, xy, zs, zref_E), color='k', lw=1.6, ls='--', label='E_tot')
        ax.plot(zs, sample_field_z_profile(E_pauli, o, s, xy, zs, zref_E), color='tab:blue', lw=1.5, label='E_Pauli')
        ax.plot(zs, sample_field_z_profile(E_es, o, s, xy, zs, zref_E), color='tab:red', lw=1.5, label='E_es')
        ax.plot(zs, sample_field_z_profile(E_vdw, o, s, xy, zs, zref_E), color='tab:green', lw=1.5, label='E_vdW')
        ax.set_xlim(float(zs[0]), float(zs[-1])); ax.set_ylim(-ylim_site, ylim_site)
        ax.set_title(name); ax.set_xlabel('z [Å]'); ax.set_ylabel(f'E−E({zref_E:g}) [eV]')
        ax.legend(fontsize=6); ax.grid(True, alpha=0.3); _shade_zwell(ax, ylim_site, z_well)

    if fname is not None:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, fname)
        fig.savefig(path, dpi=dpi, bbox_inches='tight'); plt.close(fig)
        print(f"  Saved {path}")
    return fig, None


def plot_fdbm_methods_zcompare_4panel(
    methods, sites_per_method, *, keys=('V_ES', 'E_es', 'E_pauli', 'E_tot'),
    styles=None, zs=None, zs_v=None, z_well=2.5,
    ylims=None, zref_E=6.0, zref_V=8.0, title=None, figsize=(11, 8),
    fname=None, save_dir='.', dpi=140,
):
    """4-panel overlay of FDBM methods (e.g. DFT-cube solid vs DFTB dashed).

    methods: list of dicts with keys V_ES, E_es, E_pauli, E_tot, origin, step, label
    sites_per_method: list of site lists parallel to methods (any site count; same chemical order)
    styles: list of linestyle for each method (default ['-', '--', ...])
    """
    n_m = len(methods)
    if styles is None:
        styles = ['-', '--', ':', '-.'][:n_m]
    if zs is None:
        zs = np.arange(1.6, 6.01, 0.1)
    if zs_v is None:
        zs_v = np.arange(1.5, 8.01, 0.1)
    if ylims is None:
        ylims = {'V_ES': 0.2, 'E_es': 0.05, 'E_pauli': 0.1, 'E_tot': 0.1}
    sites_per_method = [normalize_probe_sites(s) for s in sites_per_method]

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    if title is None:
        labs = ' / '.join(m.get('label', f'm{i}') for i, m in enumerate(methods))
        title = f'FDBM method compare ({labs})  |  site color · line style = method\nE−E({zref_E:g}), V−V({zref_V:g})'
    fig.suptitle(title, fontsize=10)
    ax_list = [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]
    ylab = {
        'V_ES': f'V−V({zref_V:g}) [eV]', 'E_es': f'E_es−E({zref_E:g}) [eV]',
        'E_pauli': f'E_Pauli−E({zref_E:g}) [eV]', 'E_tot': f'E_tot−E({zref_E:g}) [eV]',
    }
    for ax, key in zip(ax_list, keys):
        zax = zs_v if key == 'V_ES' else zs
        zref = zref_V if key == 'V_ES' else zref_E
        ylim = float(ylims.get(key, 0.1))
        for m, sites, ls in zip(methods, sites_per_method, styles):
            lab = m.get('label', '')
            for name, xy, c in sites:
                y = sample_field_z_profile(m[key], m['origin'], m['step'], xy, zax, zref)
                ax.plot(zax, y, color=c, lw=1.4, ls=ls, label=f'{name} {lab}'.strip())
        ax.axhline(0, color='k', lw=0.5); ax.axvline(z_well, color='gray', ls=':', lw=1)
        ax.set_xlim(float(zax[0]), float(zax[-1])); ax.set_ylim(-ylim, ylim)
        ax.set_title(key); ax.set_xlabel('z [Å]'); ax.set_ylabel(ylab.get(key, 'E [eV]'))
        ax.legend(fontsize=6, ncol=2); ax.grid(True, alpha=0.3); _shade_zwell(ax, ylim, z_well, float(zax[-1]))
    fig.tight_layout()
    if fname is not None:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, fname)
        fig.savefig(path, dpi=dpi, bbox_inches='tight'); plt.close(fig)
        print(f"  Saved {path}")
    return fig, axes


def mirror_difference_2d(arr, axis=0, center=None):
    """Return ``arr-r(mirror)`` about a possibly fractional pixel center."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 2 or axis not in (0, 1):
        raise ValueError(f'mirror_difference_2d: need 2D and axis 0/1, got {a.shape}, axis={axis}')
    if center is None:
        ij = np.unravel_index(int(np.argmax(np.abs(a))), a.shape)
        center = float(ij[axis])
    c = float(center)
    n = a.shape[axis]
    i = np.arange(n, dtype=np.float64)
    j = 2.0 * c - i
    valid = (j >= 0.0) & (j <= n - 1)
    j0 = np.floor(j[valid]).astype(np.intp)
    j1 = np.minimum(j0 + 1, n - 1)
    w = j[valid] - j0
    if axis == 0:
        mirrored = (1.0 - w)[:, None] * a[j0, :] + w[:, None] * a[j1, :]
        return a[valid, :] - mirrored
    mirrored = (1.0 - w)[None, :] * a[:, j0] + w[None, :] * a[:, j1]
    return a[:, valid] - mirrored


def mirror_asymmetry_2d(arr, axis=0, center=None):
    """Mirror asymmetry of a 2D map about a horizontal (axis=0) or vertical (axis=1) line.

    axis=0: flip along x (rows) about `center` ix → left↔right asymmetry (molecule x-mirror).
    axis=1: flip along y (cols) about `center` iy → top↔bottom.
    center: fractional pixel index; default = peak of |arr| (robust for localized maps).
    Returns float in [0, ~2]: max|arr−mirrored| / (max|arr|+eps).
    """
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f'mirror_asymmetry_2d: need 2D, got {a.shape}')
    peak = float(np.max(np.abs(a))) + 1e-30
    diff = mirror_difference_2d(a, axis=axis, center=center)
    if diff.shape[axis] < 5:
        return 1.0
    return float(np.max(np.abs(diff)) / peak)


def com_pixel_xy(arr_nxny, origin, step):
    """Intensity-weighted COM of |arr| → (ix, iy) and (x, y) Å."""
    a = np.abs(np.asarray(arr, dtype=np.float64))
    nx, ny = a.shape
    s = float(a.sum()) + 1e-30
    ix = float((a.sum(axis=1) * np.arange(nx)).sum() / s)
    iy = float((a.sum(axis=0) * np.arange(ny)).sum() / s)
    x = float(origin[0] + ix * step)
    y = float(origin[1] + iy * step)
    return (ix, iy), (x, y)


def plot_cube_es_chain_diag(
    rho_scf, rho_diff, V_ES, E_ES, tip_tot, tip_del,
    origin, step, atomPos, out_path, *,
    z_above=(1.0, 5.0), title='', dpi=140,
    rho_na=None, compare_VES=None, compare_label='DFTB V_ES'):
    """XY(+XZ) diagnostic for cube FDBM electrostatic chain + tip.

    Confirms path: V_ES = Poisson(Δρ), E_ES = tip_Δρ ⊗ V_ES (not locpot/ESP cube).
    Reports mirror asymmetry about molecule COM for each field at each z_above.
    Tip panels use geometric mid of fftshifted maps (not mol COM).
    tip_tot/tip_del/E_ES may be None → field-only figure (native cube grid).
    ``step`` may be float or (3,) cube spacing.
    """
    if np.ndim(step) == 0:
        sx = sy = sz = float(step)
    else:
        sx, sy, sz = (float(x) for x in np.asarray(step, dtype=np.float64).ravel()[:3])
    mol_z = float(np.asarray(atomPos)[:, 2].mean())
    nx, ny, nz = rho_scf.shape
    z_coords = origin[2] + np.arange(nz, dtype=np.float64) * sz
    com_xy = np.asarray(atomPos, dtype=np.float64)[:, :2].mean(axis=0)
    ix_c = float(np.clip((com_xy[0] - origin[0]) / sx, 0, nx - 1))
    iy_c = float(np.clip((com_xy[1] - origin[1]) / sy, 0, ny - 1))
    has_tip = tip_tot is not None and tip_del is not None
    has_E = E_ES is not None

    z_list = list(z_above)
    n_z = len(z_list)
    field_cols = [
        ('ρ_scf', rho_scf, 'magma', False),
        ('Δρ=ρ−ρ_NA', rho_diff, 'seismic', True),
        ('V_ES=Poisson(Δρ)', V_ES, 'seismic', True),
    ]
    if has_E:
        field_cols.append(('E_ES=tip_Δρ⊗V_ES', E_ES, 'seismic', True))
    if compare_VES is not None:
        field_cols.append((compare_label, compare_VES, 'seismic', True))
    if rho_na is not None:
        field_cols.insert(1, ('ρ_NA', rho_na, 'magma', False))

    n_fc = len(field_cols)
    n_extra = 2 if has_tip else 0
    nrows = n_z + 1 + (1 if has_tip else 0)
    fig, axes = plt.subplots(nrows, n_fc + n_extra, figsize=(2.2 * (n_fc + n_extra) + 1, 2.0 * nrows + 1.2),
                             squeeze=False)
    lines = [title or 'cube ES chain',
             f'path: V_ES=fft_poisson(Δρ)  [NOT esp/locpot cube]; E_ES=conv(tip_Δρ,V_ES)',
             f'grid={nx}x{ny}x{nz} step=({sx:.5f},{sy:.5f},{sz:.5f}) origin={origin}  COM_xy={com_xy} ix,iy=({ix_c},{iy_c})',
             '']

    dV = float(sx * sy * sz)
    tip_q = f'  ∫tip={float(tip_tot.sum()*dV):.4f}  ∫tip_Δρ={float(tip_del.sum()*dV):.4e}' if has_tip else ''
    lines.append(f'∫ρ={float(rho_scf.sum()*dV):.4f}  ∫Δρ={float(rho_diff.sum()*dV):.4e}{tip_q}')

    def _show(ax, sl, cmap, sym, ttl, cx=None, cy=None):
        v = max(float(np.percentile(np.abs(sl), 99)), 1e-30)
        kw = dict(origin='lower', cmap=cmap, aspect='equal')
        if sym:
            kw['vmin'], kw['vmax'] = -v, v
        else:
            kw['vmin'], kw['vmax'] = 0.0, v
        im = ax.imshow(np.asarray(sl).T, **kw)
        ax.set_title(ttl, fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
        cx = ix_c if cx is None else float(cx)
        cy = iy_c if cy is None else float(cy)
        mx = mirror_asymmetry_2d(sl, axis=0, center=cx)
        my = mirror_asymmetry_2d(sl, axis=1, center=cy)
        ax.text(0.02, 0.98, f'mX={mx:.2e}\nmY={my:.2e}', transform=ax.transAxes,
                va='top', fontsize=6, color='w',
                bbox=dict(boxstyle='round', fc='k', alpha=0.45))
        return im, mx, my

    for iz_row, za in enumerate(z_list):
        z_abs = mol_z + float(za)
        iz = int(np.clip(np.argmin(np.abs(z_coords - z_abs)), 0, nz - 1))
        lines.append(f'--- XY @ z_mol+{za:.2f} Å  (iz={iz}, z={z_coords[iz]:.3f}) ---')
        for ic, (name, field, cmap, sym) in enumerate(field_cols):
            sl = field[:, :, iz]
            _, mx, my = _show(axes[iz_row, ic], sl, cmap, sym, f'{name}\nXY z+{za:.1f}')
            lines.append(f'  {name:20s}  mirrorX={mx:.3e}  mirrorY={my:.3e}')
        if has_tip:
            tip_xy = np.fft.fftshift(tip_tot[:, :, 0])
            tipd_xy = np.fft.fftshift(tip_del[:, :, 0])
            mid = (tip_xy.shape[0] // 2, tip_xy.shape[1] // 2)
            _, mx, my = _show(axes[iz_row, n_fc], tip_xy, 'magma', False, f'tip ρ XY@0\n(fftshift)', cx=mid[0], cy=mid[1])
            lines.append(f'  tip ρ XY fftshift     mirrorX={mx:.3e}  mirrorY={my:.3e}')
            _, mx, my = _show(axes[iz_row, n_fc + 1], tipd_xy, 'seismic', True, f'tip Δρ XY@0\n(fftshift)', cx=mid[0], cy=mid[1])
            lines.append(f'  tip Δρ XY fftshift    mirrorX={mx:.3e}  mirrorY={my:.3e}')

    ir = n_z
    iy_slice = int(round(iy_c))
    lines.append(f'--- XZ @ iy={iy_slice} (nearest COM index {iy_c:.3f}) ---')
    for ic, (name, field, cmap, sym) in enumerate(field_cols):
        sl = field[:, iy_slice, :]
        _, mx, my = _show(axes[ir, ic], sl, cmap, sym, f'{name}\nXZ')
        lines.append(f'  {name:20s}  XZ mirrorX={mx:.3e}')
    if has_tip:
        tip_xz = np.fft.fftshift(tip_tot[:, tip_tot.shape[1] // 2, :])
        tipd_xz = np.fft.fftshift(tip_del[:, tip_del.shape[1] // 2, :])
        mid_x = tip_xz.shape[0] // 2
        _, mx, _ = _show(axes[ir, n_fc], tip_xz, 'magma', False, 'tip ρ XZ mid-y\n(fftshift)', cx=mid_x, cy=tip_xz.shape[1] // 2)
        lines.append(f'  tip ρ XZ fftshift     mirrorX={mx:.3e}')
        _, mx, _ = _show(axes[ir, n_fc + 1], tipd_xz, 'seismic', True, 'tip Δρ XZ\n(fftshift)', cx=mid_x, cy=tipd_xz.shape[1] // 2)
        lines.append(f'  tip Δρ XZ fftshift    mirrorX={mx:.3e}')

    if has_tip:
        ir = n_z + 1
        peak = np.unravel_index(int(np.argmax(np.abs(tip_tot))), tip_tot.shape)
        lines.append(f'tip peak index={peak}  (expect near (0,0,0) after roll)')
        for ic in range(n_fc):
            axes[ir, ic].axis('off')
        iz5 = min(5, tip_tot.shape[2] - 1)
        _show(axes[ir, n_fc], tip_tot[:, :, iz5], 'magma', False, f'tip ρ XY iz={iz5}\n(no shift)',
              cx=0, cy=0)
        _show(axes[ir, n_fc + 1], tip_del[:, :, iz5], 'seismic', True, f'tip Δρ XY iz={iz5}',
              cx=0, cy=0)

    fig.suptitle(
        (title or 'cube ES diagnostics') + '\n'
        'V_ES = Poisson(Δρ)  |  E_ES = tip_Δρ ⊗ V_ES  |  mX/mY = mirror asym about mol COM',
        fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or '.', exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f'REVIEW: {out_path}')
    return lines, out_path


def plot_cube_delta_rho_na_origin_diag(
    rho_scf, origin, step, atomPos, atomZ, out_path, *,
    rho_na_cube=None, z_above=1.0, title='', dpi=140, sigma_na=0.3, rc_na=0.6):
    """Canonical diagnostic: where does the Δρ dipole / V_ES asymmetry come from?

    **Preserve this plot** — regenerates the USER-approved smoking-gun figure
    ``debug/fdbm_fukui_panel_flat/pentacene/es_diag/dipole_origin_bisect.png``
    (2026-07-24). See ``doc/Caveats.md`` § all-electron Δρ / NA multipoles.

    Approved 3×4 layout (native cube grid; **no** dipole strip; **no** FDBM project):
      Row0: ρ_N | Δρ=N−NA_cube | Δρ=N−GaussCORNER | Δρ=clamp→compact
      Row1: X-mirror resid of (NA_cube | GaussCORNER | GaussCENTER | clamp)
      Row2: V_ES=Poisson of same four Δρ fields
    CORNER = ``make_gaussian_rho_na`` (origin+i·h); CENTER is retained only as an
    explicit half-voxel A/B diagnostic. Cube fields and reported moments use nodes.

    The compact reference uses element-invariant core compensation because unresolved
    cusp samples must not assign different nuclear charges to equivalent atoms.
    """
    from . import AFM as afm_mod

    rho_scf = np.asarray(rho_scf, dtype=np.float64)
    origin = np.asarray(origin, dtype=np.float64).ravel()[:3]
    if np.ndim(step) == 0:
        sx = sy = sz = float(step)
    else:
        sx, sy, sz = (float(x) for x in np.asarray(step, dtype=np.float64).ravel()[:3])
    step3 = np.array([sx, sy, sz], dtype=np.float64)
    atomPos = np.asarray(atomPos, dtype=np.float64)
    atomZ = np.asarray(atomZ, dtype=np.float64).reshape(-1)
    nx, ny, nz = rho_scf.shape
    dV = float(sx * sy * sz)
    com = atomPos.mean(axis=0)
    mol_z = float(atomPos[:, 2].mean())
    z_coords = origin[2] + sz * np.arange(nz)
    iz = int(np.clip(np.argmin(np.abs(z_coords - (mol_z + float(z_above)))), 0, nz - 1))
    ix_c = float(np.clip((com[0] - origin[0]) / sx, 0, nx - 1))

    q_scf = float(rho_scf.sum() * dV)
    rho_na_g = make_gaussian_rho_na(
        atomPos, atomZ, origin, step3, (nx, ny, nz), sigma=sigma_na, rescale_to_q=q_scf)
    # CENTER-sampled Gauss (diagnostic only — cores miss corner-sampled ρ)
    xs = origin[0] + sx * (np.arange(nx) + 0.5)
    ys = origin[1] + sy * (np.arange(ny) + 0.5)
    zs = origin[2] + sz * (np.arange(nz) + 0.5)
    xs_node = origin[0] + sx * np.arange(nx)
    ys_node = origin[1] + sy * np.arange(ny)
    zs_node = origin[2] + sz * np.arange(nz)
    norm = 1.0 / ((2.0 * np.pi * float(sigma_na) ** 2) ** 1.5)
    inv2s2 = 1.0 / (2.0 * float(sigma_na) ** 2)
    rho_na_gc = np.zeros_like(rho_scf)
    for Zi, p in zip(atomZ, atomPos):
        gx = np.exp(-(xs - p[0]) ** 2 * inv2s2)
        gy = np.exp(-(ys - p[1]) ** 2 * inv2s2)
        gz = np.exp(-(zs - p[2]) ** 2 * inv2s2)
        rho_na_gc += float(Zi) * norm * gx[:, None, None] * gy[None, :, None] * gz[None, None, :]
    qg = float(rho_na_gc.sum() * dV)
    if qg > 1e-30:
        rho_na_gc *= q_scf / qg
    clamp = delta_rho_clamp_compact_na(
        rho_scf.astype(np.float32), origin, step3, atomPos, atomZ, rc_na=rc_na, R_sphere=rc_na)

    if rho_na_cube is None:
        raise ValueError(
            'plot_cube_delta_rho_na_origin_diag requires rho_na_cube '
            '(canonical control: Δρ=ρ_N−ρ_NA.cube). Prefer regenerating with pySCF NA cube.')
    rd_cube = rho_scf - np.asarray(rho_na_cube, dtype=np.float64)
    rd_corner = rho_scf - rho_na_g
    rd_center = rho_scf - rho_na_gc
    rd_clamp = np.asarray(clamp['rho_diff'], dtype=np.float64)

    def _pxy(rd):
        X, Y, Z = np.meshgrid(xs_node, ys_node, zs_node, indexing='ij')
        q = float(np.asarray(rd).sum() * dV)
        px = float((rd * X).sum() * dV) - q * com[0]
        py = float((rd * Y).sum() * dV) - q * com[1]
        return np.hypot(px, py)

    def _resid_x(sl):
        return mirror_difference_2d(sl, axis=0, center=ix_c)

    def _imshow(ax, data, *, cmap, sym, title_s):
        v = max(float(np.percentile(np.abs(data), 99)), 1e-30)
        kw = dict(origin='lower', aspect='equal', cmap=cmap)
        if sym:
            kw['vmin'], kw['vmax'] = -v, v
        else:
            kw['vmin'], kw['vmax'] = 0.0, v
        ax.imshow(data.T, **kw)
        ax.set_title(title_s, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])

    # Row0 density columns; rows1–2 compare four Δρ recipes (CENTER only in resid/V)
    row0 = [
        ('ρ_N', rho_scf[:, :, iz], False, 'magma'),
        ('Δρ=N−NA_cube', rd_cube[:, :, iz], True, 'seismic'),
        ('Δρ=N−GaussCORNER', rd_corner[:, :, iz], True, 'seismic'),
        ('Δρ=clamp→compact', rd_clamp[:, :, iz], True, 'seismic'),
    ]
    resid_fields = [
        ('N−NA_cube resid', _resid_x(rd_cube[:, :, iz])),
        ('N−GaussCORNER resid', _resid_x(rd_corner[:, :, iz])),
        ('N−GaussCENTER resid', _resid_x(rd_center[:, :, iz])),
        ('clamp resid', _resid_x(rd_clamp[:, :, iz])),
    ]
    v_fields = [
        ('V(N−NA_cube)', rd_cube),
        ('V(N−GaussCORNER)', rd_corner),
        ('V(N−GaussCENTER)', rd_center),
        ('V(clamp)', rd_clamp),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(12.8, 9.0), squeeze=False)
    lines = [
        title or 'Δρ / NA origin diagnostic (NO dipole strip)',
        'SSOT: cube nodes + (sx,sy,sz); compact NA uses element-invariant core compensation',
        f'grid={nx}x{ny}x{nz} step=({sx:.5f},{sy:.5f},{sz:.5f}) iz={iz} z_mol+{z_above}',
        '',
    ]
    for ic, (name, sl, sym, cmap) in enumerate(row0):
        mx = mirror_asymmetry_2d(sl, axis=0, center=ix_c)
        _imshow(axes[0, ic], sl, cmap=cmap, sym=sym, title_s=f'{name}\nmX={mx:.2e}')
        lines.append(f'{name}: mX={mx:.3e}')

    for ic, (name, resid) in enumerate(resid_fields):
        _imshow(axes[1, ic], resid, cmap='seismic', sym=True,
                title_s=f'{name}\nmax={np.max(np.abs(resid)):.2e}')

    for ic, (name, rd) in enumerate(v_fields):
        V = afm_mod.fft_poisson_cpu(np.asarray(rd, dtype=np.float32), step3)
        slv = V[:, :, iz]
        mxv = mirror_asymmetry_2d(slv, axis=0, center=ix_c)
        pxy = _pxy(rd)
        _imshow(axes[2, ic], slv, cmap='seismic', sym=True,
                title_s=f'{name}\nmX={mxv:.2e} |pxy|={pxy:.2e}')
        lines.append(f'{name}: |pxy|={pxy:.3e}  V_mX@z+{z_above}={mxv:.3e}')

    fig.suptitle(
        (title or 'NATIVE: where does Δρ dipole come from? (NO manual dipole strip)') + '\n'
        'cube nodes and (sx,sy,sz) retained; compact compensation averaged per element. doc/Caveats.md',
        fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or '.', exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f'REVIEW: {out_path}')
    return lines, out_path


def save_afm_images(df, scan_xs, scan_ys, heights, out_dir, prefix='df', cmap='afmhot'):
    """Save AFM frequency-shift (or Fz/E) images at all heights. SSOT for full-height PNG dumps.

    Args:
        df: (nx, ny, nz) array
        scan_xs, scan_ys: 1D scan coordinate arrays
        heights: 1D probe height array
        out_dir: directory for PNG output
        prefix: filename prefix (e.g. 'df' -> df_h3.0.png)
    """
    ext = scan_extent(scan_xs, scan_ys)
    os.makedirs(out_dir, exist_ok=True)
    for i in range(len(heights)):
        h = heights[i]
        fig, ax = plt.subplots(figsize=(5, 4))
        imshow_afm(ax, df[:, :, i], extent=ext, cmap=cmap, symmetric=(cmap in ('bwr', 'seismic', 'RdBu_r')), title=f"{prefix} at h={h:.1f} A")
        plt.subplots_adjust(left=0.05, right=0.95, bottom=0.05, top=0.9)
        fname = os.path.join(out_dir, f"{prefix}_h{h:.1f}.png")
        plt.savefig(fname, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {fname}")


def plot_slices(data, title, fname, sym=False, cmap='magma', save_dir='.'):
    """Plot central XY/XZ/YZ slices + 1D profiles of a 3D field."""
    nx, ny, nz = data.shape
    cx, cy, cz = nx//2, ny//2, nz//2
    if sym: cmap = 'bwr'
    fig, axes = plt.subplots(2, 3, figsize=(16, 8)); fig.suptitle(title)
    norm = safe_norm(data) if sym else None
    kw = dict(origin='lower', cmap=cmap, aspect='auto', norm=norm)
    for ax, sl, tl in zip(axes[0],
        [data[cx,:,:].T, data[:,cy,:].T, data[:,:,cz].T],
        [f'ix={cx} (YZ)', f'iy={cy} (XZ)', f'iz={cz} (XY)']):
        im = ax.imshow(sl, **kw); ax.set_title(tl); plt.colorbar(im, ax=ax, shrink=0.8)
    axes[1,0].plot(data[cx,cy,:]); axes[1,0].set_xlabel('iz'); axes[1,0].set_title('z-profile center')
    axes[1,1].plot(data[:,cy,cz]); axes[1,1].set_xlabel('ix'); axes[1,1].set_title('x-profile center')
    axes[1,2].plot(data[cx,:,cz]); axes[1,2].set_xlabel('iy'); axes[1,2].set_title('y-profile center')
    for ax in axes[1]: ax.axhline(0, color='k', lw=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, fname), dpi=90, bbox_inches='tight'); plt.close()
    print(f"Saved {fname}")


def plot_grid_Fz(Fz, heights, label, fname, x_ext=None, y_ext=None, ncols=7, save_dir='.', cmap='seismic', symmetric=True):
    """SSOT: full grid of 2D Fz/df/E images at all heights with per-slice colorbars."""
    nz_p = len(heights)
    nrows = int(np.ceil(nz_p / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 4*nrows), squeeze=False,
                             gridspec_kw={'wspace': 0.05, 'hspace': 0.15})
    axes = np.array(axes).reshape(nrows, ncols)
    unit = 'eV/Å' if 'Fz' in label or 'df' in label else 'eV/cycle' if 'E_diss' in label else 'eV/Å'
    fig.suptitle(f"{label} ({unit}) [per-slice]", fontsize=10)
    ext = [x_ext[0], x_ext[1], y_ext[0], y_ext[1]] if x_ext is not None and y_ext is not None else None
    for k in range(nz_p):
        r, c = divmod(k, ncols); ax = axes[r, c]
        if symmetric:
            vabs = max(float(np.percentile(np.abs(Fz[:,:,k]), 99)), 1e-6)
            imshow_afm(ax, Fz[:,:,k], extent=ext, cmap=cmap, symmetric=True, title=f"h={heights[k]:.1f}Å ±{vabs:.2g}")
        else:
            vmax = max(float(np.percentile(Fz[:,:,k], 99)), 1e-6)
            imshow_afm(ax, Fz[:,:,k], extent=ext, cmap=cmap, symmetric=False, title=f"h={heights[k]:.1f}Å max={vmax:.2g}")
        ax.tick_params(labelsize=5)
        ax.title.set_fontsize(7)
    for k in range(nz_p, nrows*ncols):
        r, c = divmod(k, ncols); axes[r, c].set_visible(False)
    plt.savefig(os.path.join(save_dir, fname), dpi=150, bbox_inches='tight'); plt.close()
    print(f"Saved {fname}")


# ═══════════════════════════════════════════════════════════════════════════════
# Density Provider Adapters (standard interface)
# ═══════════════════════════════════════════════════════════════════════════════

def _make_grid_spec(atomPos, step, margin, z_extra):
    """Build grid_spec + return (grid_spec, origin, ngrid, step). Wraps afm.setup_density_grid.

    NOTE: setup_density_grid adds z_extra only on +z → mol plane is NOT box-centered in z
    (offset ≈ −z_extra/2). For cube ES / PBC Poisson use ``make_fdbm_grid_com_zsym`` instead.
    """
    grid_spec, origin, ngrid = afm.setup_density_grid(atomPos, step=step, margin=margin, z_extra=z_extra)
    return grid_spec, origin, ngrid, step


def make_fdbm_grid_com_zsym(atomPos, step, margin, z_vac=7.0):
    """FDBM lattice with COM-centered XY and z-symmetric vacuum about the molecular plane.

    Avoids the fake z-offset of ``setup_density_grid`` (z_extra only on +z), which breaks
    PBC Poisson multipole neutrality for cube Δρ. ngrid rounded FFT-friendly.
    Returns (grid_spec, origin, ngrid, step).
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
    nx = afm._FDBMGpyFFT.round_fft_friendly(int(np.ceil((x1 - x0) / step)) + 1)
    ny = afm._FDBMGpyFFT.round_fft_friendly(int(np.ceil((y1 - y0) / step)) + 1)
    nz = afm._FDBMGpyFFT.round_fft_friendly(int(np.ceil((z1 - z0) / step)) + 1)
    origin = np.array([com[0] - 0.5 * nx * step, com[1] - 0.5 * ny * step, mol_z - 0.5 * nz * step],
                      dtype=np.float64)
    ngrid = (int(nx), int(ny), int(nz))
    grid_spec = {
        'origin': origin, 'ngrid': ngrid,
        'dA': [step, 0.0, 0.0], 'dB': [0.0, step, 0.0], 'dC': [0.0, 0.0, step],
    }
    return grid_spec, origin, ngrid, step


def strip_monopole_dipole(rho, origin, step, center=None):
    """Remove monopole + dipole of a density about ``center`` (default: box geometric center).

    ρ' = ρ − q/V − b·(r−c) with b chosen so ∫ρ'(r−c)=0 on a uniform grid.
    Required before PBC FFT Poisson when Δρ carries *artificial* multipoles (truncated
    all-electron cubes). Physical molecular dipoles are also removed — use only for
    near-symmetric systems / when USER accepts multipole neutralization.

    Returns (rho_stripped float32, info dict with q, p, b).
    """
    rho = np.asarray(rho, dtype=np.float64)
    origin = np.asarray(origin, dtype=np.float64).ravel()[:3]
    if np.ndim(step) == 0:
        sx = sy = sz = float(step)
    else:
        sx, sy, sz = map(float, np.asarray(step).ravel()[:3])
    nx, ny, nz = rho.shape
    dV = sx * sy * sz
    vol = float(nx * ny * nz) * dV
    xs = origin[0] + sx * (np.arange(nx, dtype=np.float64) + 0.5)
    ys = origin[1] + sy * (np.arange(ny, dtype=np.float64) + 0.5)
    zs = origin[2] + sz * (np.arange(nz, dtype=np.float64) + 0.5)
    if center is None:
        center = np.array([xs.mean(), ys.mean(), zs.mean()], dtype=np.float64)
    else:
        center = np.asarray(center, dtype=np.float64).ravel()[:3]
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing='ij')
    dx, dy, dz = X - center[0], Y - center[1], Z - center[2]
    q = float(rho.sum() * dV)
    px = float((rho * X).sum() * dV) - q * center[0]
    py = float((rho * Y).sum() * dV) - q * center[1]
    pz = float((rho * Z).sum() * dV) - q * center[2]
    Ixx = float((dx * dx).sum() * dV)
    Iyy = float((dy * dy).sum() * dV)
    Izz = float((dz * dz).sum() * dV)
    bx = px / Ixx if Ixx > 1e-30 else 0.0
    by = py / Iyy if Iyy > 1e-30 else 0.0
    bz = pz / Izz if Izz > 1e-30 else 0.0
    out = (rho - q / vol - (bx * dx + by * dy + bz * dz)).astype(np.float32)
    return out, {'q': q, 'p': np.array([px, py, pz]), 'b': np.array([bx, by, bz]), 'center': center}


def _project_densities(geo, evecs, basis, grid_spec, verbosity=0):
    """Shared projection logic: returns (rho_scf, rho_na, rho_diff) using Grid_dftb backends."""
    from spammm.quantum.DFTB import Grid_dftb as dg
    dftb_data = {k: geo[k] for k in ('coords_bohr', 'species_per_atom', 'species_names')}
    projector, atoms_dict = dg.setup_gridprojector_from_dftb(dftb_data, basis, verbosity=verbosity)
    rho_scf = dg.project_dftb_density(geo, evecs, projector, atoms_dict, grid_spec, basis)
    rho_na  = dg.project_neutral_density(geo, projector, atoms_dict, grid_spec, basis)
    return rho_scf, rho_na, (rho_scf - rho_na).astype(np.float32)


def build_orbital_layout(basis_data, enames):
    """Build norb_per_atom and orb_offsets from basis data.

    Args:
        basis_data: dict from parse_wfc_hsd (keys are element names)
        enames: list of element names for each atom

    Returns:
        norb_per_atom: (natoms,) number of orbitals per atom
        orb_offsets: (natoms+1,) cumulative orbital offsets
        max_l: maximum angular momentum in system
    """
    norb_per_atom = []
    orb_offsets = [0]
    max_l = 0
    for name in enames:
        sp = basis_data[name]
        norb = sum(2 * orb['AngularMomentum'] + 1 for orb in sp['orbitals'])
        for orb in sp['orbitals']:
            max_l = max(max_l, orb['AngularMomentum'])
        norb_per_atom.append(norb)
        orb_offsets.append(orb_offsets[-1] + norb)
    return (np.array(norb_per_atom, dtype=np.int32),
            np.array(orb_offsets, dtype=np.int32),
            max_l)


# 3ob .skf ships NO spin constants -> mio-1-1 shell-resolved W values
# (documented convention in SPAMMM/doc/topical_audit.md, used by muH runs).
# Shared by every SCC-stable HSD writer (get_density_from_dftb_dense,
# FDBMPipeline.dftb_prep) — single source for the open-shell fallback.
DFTB_SPIN_W_MIO = {'H': '-0.072',
                   'C': '-0.031 -0.025 -0.025 -0.023',
                   'N': '-0.033 -0.027 -0.027 -0.026',
                   'O': '-0.035 -0.030 -0.030 -0.028'}


def get_density_from_dftb_dense(atomPos, atomTypes, basis_hsd_path, work_dir,
                                 grid_spec=None, step=0.1, margin=4.0, z_extra=6.0,
                                 verbosity=0, max_shells=None, projection_basis_ang=None,
                                 project_density=True, need_es=True, need_ves=True,
                                 dm_in=None, ctx=None, queue=None, device_out=False,
                                 max_scc=100, fermi_temp_K=3000.0):
    """Get density grids using DFTBcore dense matrix projection (supports d-orbitals).

    Uses direct DFTBcore library access (no file parsing) and dense density matrix
    projection, enabling support for d-orbitals (e.g., Br in 3ob-3-1 basis).

    NOTE for PP-AFM scans: this host-density entry point is part of the DEPRECATED
    staged orchestration (kept for STM/orbital paths and back-compat). New FDBM
    scan code should use ``spammm.SPM.FDBMPipeline.FDBMPipeline`` (one ctx, one SCF,
    device-resident ρ; see doc/Tasks/FDBM_EndToEnd_GPU_Pipeline.md).

    Args:
        atomPos: (natoms, 3) positions in Angstrom
        atomTypes: (natoms,) atomic numbers
        basis_hsd_path: path to basis HSD file (e.g., 'wfc.3ob-3-1.hsd')
        work_dir: DFTB+ scratch directory for SCF
        grid_spec: dict with 'origin', 'dA', 'dB', 'dC', 'ngrid' (optional)
        step/margin/z_extra: grid parameters (used if grid_spec is None)
        verbosity: logging level
        max_shells: int (2=sp, 3=spd); auto-detected from basis if None
        projection_basis_ang: optional species_list to override basis used for **Pauli**
            projection only (SCF still uses stock mio/3ob). Typical: result of
            `make_slater_tail_species_list` / SA-prolonged STOs.

            DUAL BASIS (mandatory — do not "fix"):
              - Prolonged ρ is for Pauli overlap only. Never charge-normalize it;
                ∫ρ ≉ N_e by design; A,β absorb overall scale.
              - Electrostatics MUST use stock Δρ → V_ES (call this function twice
                or keep stock ρ_diff / V_ES from a separate stock projection).
              - See `make_slater_tail_species_list` docstring and `doc/DFTB_basis_fit.md`.
        project_density: if False, skip ρ/V_ES (STM orbital-only path still returns
            eigvecs + projector).
        need_es: if False, skip rho_na/rho_diff (dual-basis second call wants only rho_scf).
        need_ves: if False, skip the Poisson V_ES (fused-ES callers use rho_diff directly).
        dm_in: precomputed density matrix — skips the whole DFTBcore SCF (dual-basis reuse).
        max_scc: MaxSCCIterations in the generated dftb_in.hsd (SCC non-convergence
            aborts DFTB+ with ERROR STOP — keep small for batch screening).
        fermi_temp_K: Fermi smearing temperature [K], ON BY DEFAULT (3000 K) —
            near-degenerate HOMO/LUMO flakes oscillate SCC to a host-killing
            ERROR STOP without it. Pass None/0 only with a specific reason.
        ctx/queue: share an existing OpenCL context (e.g. the AFMulator's) — enables the
            device-resident path (no GPU→CPU→GPU round trips). Design:
            doc/Tasks/FDBM_EndToEnd_GPU_Pipeline.md
        device_out: if True, rho_scf/rho_na/rho_diff are returned as pyopencl buffers
            (cl.Buffer / cl_array) in the shared context instead of host arrays.
            rho_diff is computed by a device-side subtract. Charge check still runs
            via a small device reduction. V_ES stays host-side (need_ves).

    Returns:
        dict with 'rho_scf', 'rho_na', 'rho_diff', 'V_ES', 'origin', 'ngrid', 'grid_spec'
        (density keys None when project_density=False)
    """
    from spammm.quantum.DFTB.DFTBcore import DFTBcore
    from spammm.quantum.DFTB.DFTBplusParser import parse_wfc_hsd, convert_wfc_to_species_list_ang
    from spammm.quantum.DFTB import Grid_dftb as dg
    from spammm import atomicUtils as au
    import multiprocessing as mp
    import shutil

    _dbg_t = bool(os.environ.get('FDBM_TIME'))
    import time as _time
    _t = [_time.time()]
    def _mark(tag):
        if _dbg_t:
            _t.append(_time.time()); print(f'  [get_density] {tag}: {_t[-1]-_t[-2]:.2f}s', flush=True)

    ELEM_Z = {'H':1,'C':6,'N':7,'O':8,'F':9,'P':15,'S':16,'Cl':17,'Br':35,'I':53}
    inv_z = {v:k for k,v in ELEM_Z.items()}
    # Fail loud on unsupported Z (was .get(z,'C') — silently turned F into C,
    # corrupting electron count -> SCC non-convergence -> DFTB ERROR STOP).
    enames = [inv_z[int(z)] for z in atomTypes]

    # Ensure work_dir exists (use absolute path for subprocess)
    work_dir = os.path.abspath(work_dir)
    os.makedirs(work_dir, exist_ok=True)

    # Setup grid
    if grid_spec is None:
        grid_spec, origin, ngrid, step = _make_grid_spec(atomPos, step, margin, z_extra)
    else:
        origin, ngrid, step = grid_spec['origin'], grid_spec['ngrid'], grid_spec['dA'][0]

    # Load basis
    basis_data = parse_wfc_hsd(basis_hsd_path)
    basis_ang = convert_wfc_to_species_list_ang(basis_data, resolution_bohr=0.04)

    # Build orbital layout
    norb_per_atom, orb_offsets, max_l = build_orbital_layout(basis_data, enames)
    if max_shells is None:
        max_shells = 3 if max_l >= 2 else 2

    # Prepare DFTB data for projector and neutral density
    coords_bohr = atomPos * 1.8897259886  # Ang -> Bohr
    species_per_atom = list(range(len(enames)))  # Each atom is unique species index
    dftb_data = {
        'coords_bohr': coords_bohr,
        'species_per_atom': species_per_atom,
        'species_names': enames
    }

    # Setup projector with max_shells for d-orbital support
    proj_basis = projection_basis_ang if projection_basis_ang is not None else basis_ang
    projector, atoms_dict = dg.setup_gridprojector_from_dftb(dftb_data, proj_basis, ctx=ctx, queue=queue, verbosity=verbosity, max_shells=max_shells)
    _mark('projector setup')

    # Run DFTBcore SCF directly (single molecule - no Fortran state conflicts expected)
    basis_name = os.path.basename(basis_hsd_path).replace('wfc.', '').replace('.hsd', '')

    # Prepare DFTBcore input (minimal, no Analysis/Options blocks like DFTB+ needs)
    from spammm.quantum.DFTB_utils import SK_PATHS as _SK_PATHS
    from spammm.config_utils import get_dftb_sk_path as _get_dftb_sk_path
    sk_dir = _SK_PATHS.get(basis_name) or _get_dftb_sk_path(basis_name) or os.path.join(os.environ.get('DFTB_SK_PATH', ''), basis_name)
    xyz_path = os.path.join(work_dir, 'geom.xyz')
    hsd_path = os.path.join(work_dir, 'dftb_in.hsd')

    # Write XYZ file
    au.save_xyz(xyz_path, enames, atomPos)

    # Compute MaxAngularMomentum from basis_data for each element
    species = sorted(set(enames))
    max_am_map = {0: 's', 1: 'p', 2: 'd'}
    max_ang_lines = []
    for elem in species:
        elem_data = basis_data[elem]
        max_l = max(orb['AngularMomentum'] for orb in elem_data['orbitals'])
        max_ang_lines.append(f'    {elem} = "{max_am_map[max_l]}"')

    # Write minimal DFTBcore-compatible HSD (no Analysis/Options blocks)
    # SCC stability: Anderson mixer + small mixing + loose tol + Fermi smearing is the
    # maximally-conservative setup — SCC non-convergence is a Fortran ERROR STOP that
    # kills the host process (in-process libdftbcore), so we NEVER gamble on defaults.
    max_ang_str = '\n'.join(max_ang_lines)
    filling = f'  Filling = Fermi {{\n    Temperature [Kelvin] = {float(fermi_temp_K)}\n  }}\n' if fermi_temp_K else ''
    ne_tot = int(sum(int(z) for z in atomTypes))                       # neutral electron count
    # odd e- count -> radical: run open-shell (Colinear, 1 unpaired e-) instead of
    # letting SCC oscillate to ERROR STOP. Callers should passivate decode defects
    # upstream; this is the belt-and-suspenders fallback.
    spin = ''
    if ne_tot % 2:
        missing = [e for e in species if e not in DFTB_SPIN_W_MIO]
        if missing:
            raise RuntimeError(f'odd electron count {ne_tot} but no SpinConstants for {missing} — cannot run open-shell')
        spin = '  SpinPolarisation = Colinear {\n    UnpairedElectrons = 1\n  }\n'
        spin += '  SpinConstants {\n    ShellResolvedSpin = Yes\n'
        spin += ''.join(f'    {e} = {{ {DFTB_SPIN_W_MIO[e]} }}\n' for e in species if e in DFTB_SPIN_W_MIO)
        spin += '  }\n'
        if verbosity:
            print(f'[get_density] odd electron count {ne_tot} -> Colinear spin (1 unpaired e-, mio SpinConstants)', flush=True)
    with open(hsd_path, 'w') as f:
        f.write(f'''Geometry = xyzFormat {{
  <<< "geom.xyz"
}}
Hamiltonian = DFTB {{
  SCC = Yes
  SCCTolerance = 1e-5
  MaxSCCIterations = {max_scc}
  Mixer = Anderson {{
    MixingParameter = 0.04
  }}
{spin}{filling}  SlaterKosterFiles = Type2FileNames {{
    Prefix = "{sk_dir}/"
    Separator = "-"
    Suffix = ".skf"
    LowerCaseTypeName = No
  }}
  MaxAngularMomentum = {{
{max_ang_str}
  }}
}}
''')

    # Copy required SK files to work directory (same as sparse method)
    for i, elem1 in enumerate(species):
        for elem2 in species[i:]:
            for sk_file in [f"{elem1}-{elem2}.skf", f"{elem2}-{elem1}.skf"]:
                src = os.path.join(sk_dir, sk_file)
                if os.path.exists(src):
                    shutil.copy(src, work_dir)

    # Run SCF (skipped when caller supplies a precomputed DM — dual-basis reuse)
    if dm_in is not None:
        dm_dense = dm_in; eigvecs = eigvals = None
    else:
        old_cwd = os.getcwd()
        try:
            os.chdir(work_dir)
            dftb = DFTBcore()
            dftb.init('dftb_in.hsd')
            dftb.enable_matrix_collection(dm=True, h=False, s=False)
            energy = dftb.run_scf()
            dm_dense = dftb.get_dm_dense()
            eigvecs, eigvals = dftb.get_eigvecs_dense()  # Get eigenvectors for STM
            dftb.finalize()
            # Note: DM is in non-orthogonal basis, GPU kernel handles this correctly

        finally:
            os.chdir(old_cwd)
    _mark('SCF')

    rho_scf = rho_na = rho_diff = V_ES = None
    if project_density:
        if device_out:
            # Device-resident path (FDBM_EndToEnd_GPU_Pipeline): densities stay in cl buffers.
            nx_d, ny_d, nz_d = [int(v) for v in grid_spec['ngrid'][:3]]
            import pyopencl.array as _cla
            rho_scf = _cla.empty(projector.queue, (nx_d, ny_d, nz_d), dtype=np.float32)
            projector.project_density_dense(dm_dense.astype(np.float32), norb_per_atom, orb_offsets, atoms_dict, grid_spec, out_cl=rho_scf.data)
        else:
            # Project SCF density using dense method (supports d-orbitals)
            rho_scf = projector.project_density_dense(dm_dense.astype(np.float32), norb_per_atom, orb_offsets, atoms_dict, grid_spec)
        _mark('project rho_scf')

        if need_es:
            # Build geo dict for neutral density projection (sparse method)
            geo = {
                'natoms': len(enames),
                'species_per_atom': species_per_atom,
                'species_names': enames,
                'coords_bohr': coords_bohr
            }
            if device_out:
                rho_na = _cla.empty_like(rho_scf)
                dg.project_neutral_density(
                    geo, projector, atoms_dict, grid_spec, proj_basis,
                    norb_per_atom=norb_per_atom, orb_offsets=orb_offsets, out_cl=rho_na.data)
                _mark('project rho_na')
                rho_diff = rho_scf - rho_na            # elementwise on device
            else:
                # Neutral-atom density: diagonal NA DM → one project_density_dense (same physics as AO loop)
                rho_na = dg.project_neutral_density(
                    geo, projector, atoms_dict, grid_spec, proj_basis,
                    norb_per_atom=norb_per_atom, orb_offsets=orb_offsets)
                _mark('project rho_na')
                rho_diff = (rho_scf - rho_na).astype(np.float32)

            # CRITICAL: Check charge conservation - rho_diff should integrate to ~0
            # Both rho_scf and rho_na should contain the same total number of electrons
            cell_volume = step**3
            if device_out:
                q_scf = float(_cla.sum(rho_scf).get()) * cell_volume
                q_na = float(_cla.sum(rho_na).get()) * cell_volume
                q_diff_val = float(_cla.sum(rho_diff).get()) * cell_volume
            else:
                q_scf = rho_scf.sum() * cell_volume
                q_na = rho_na.sum() * cell_volume
                q_diff_val = rho_diff.sum() * cell_volume
            print(f"  [CHARGE CHECK] step={step:.3f} Å, cell_vol={cell_volume:.6f} Å³")
            print(f"  [CHARGE CHECK] q_scf={q_scf:.3f}, q_na={q_na:.3f}, q_diff={q_diff_val:.6f} (should be ~0)")
            if abs(q_diff_val) > 2.0:  # More than 2.0 electron discrepancy is serious
                print(f"  WARNING: Large charge imbalance in rho_diff! Electrostatics may be unreliable.")
                print(f"           Consider increasing grid resolution or checking basis consistency.")

            if need_ves:
                if device_out:
                    V_ES = afm.fft_poisson(np.asarray(rho_diff.get(), dtype=np.float32), step)
                else:
                    V_ES = afm.fft_poisson(rho_diff, step)
                _mark('poisson V_ES')

    return {'rho_scf': rho_scf, 'rho_na': rho_na, 'rho_diff': rho_diff, 'V_ES': V_ES,
            'origin': origin, 'ngrid': ngrid, 'grid_spec': grid_spec,
            'eigvecs': eigvecs, 'eigvals': eigvals, 'dm': dm_dense,
            'norb_per_atom': norb_per_atom, 'orb_offsets': orb_offsets, 'atoms_dict': atoms_dict,
            'projector': projector, 'basis_ang': basis_ang, 'dftb_data': dftb_data,
            'enames': enames, 'basis_hsd_path': basis_hsd_path}


# Cache for atomic density matrices (neutral atom density computation)
_ATOMIC_DM_CACHE = {}

def get_density_from_pyscf(atomPos, atomTypes, grid_spec=None, step=0.1, margin=4.0, z_extra=6.0,
                            basis='sto-3g', method='RHF', xc=None, verbosity=0,
                            skip_na=False, use_df=True, mf=None, dm=None):
    """Get density grids using pySCF for SCF and direct grid evaluation (CPU-based).

    This is the Phase 1 pySCF backend: uses pySCF's eval_ao/eval_rho on CPU.
    Phase 2 (GPU-accelerated GTO projection) would use Grid_dftb with GTO kernels.

    Args:
        atomPos: (natoms, 3) positions in Angstrom
        atomTypes: (natoms,) atomic numbers
        grid_spec: dict with 'origin', 'dA', 'dB', 'dC', 'ngrid' (optional)
        step/margin/z_extra: grid parameters (used if grid_spec is None)
        basis: basis set name (default 'sto-3g' for minimal basis)
        method: 'RHF' or 'RKS' (DFT)
        xc: XC functional for DFT (e.g., 'lda,vwn', 'pbe')
        verbosity: pySCF verbosity level (0=silent)
        skip_na: if True, skip ρ_NA / Δρ / V_ES (Pauli-only FDBM needs ρ_scf only)
        use_df: density-fit SCF (much faster for PTCDA-scale)
        mf, dm: optional precomputed mean-field + DM (skip SCF; use mf.mol for AO eval)

    Returns:
        dict with 'rho_scf', 'rho_na', 'rho_diff', 'V_ES', 'origin', 'ngrid', 'grid_spec',
                 'eigvecs', 'eigvals', 'dm', 'mol', 'mf' (latter three for Phase 2 extension)
    """
    from pyscf import gto, scf, dft
    from pyscf.dft import numint
    import time

    BOHR_PER_ANGSTROM = 1.8897259886

    ELEM_Z = {'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'P': 15, 'S': 16, 'Cl': 17, 'Br': 35, 'I': 53}
    inv_z = {v: k for k, v in ELEM_Z.items()}
    enames = [inv_z[int(z)] for z in atomTypes]      # fail loud on unsupported Z (see get_density_from_dftb_dense)

    # Setup grid
    if grid_spec is None:
        grid_spec, origin, ngrid, step = _make_grid_spec(atomPos, step, margin, z_extra)
    else:
        origin, ngrid, step = grid_spec['origin'], grid_spec['ngrid'], grid_spec['dA'][0]

    t0 = time.time()

    if mf is not None and dm is not None:
        mol = mf.mol
        eigvecs = getattr(mf, 'mo_coeff', None)
        eigvals = getattr(mf, 'mo_energy', None)
        t1 = time.time()
        print(f"  [pySCF] Using precomputed SCF ({t1-t0:.3f}s), energy={float(mf.e_tot):.6f} Hartree")
    else:
        # Build pySCF molecule from atomPos (Angstrom) and enames
        atom_list = [[enames[i], atomPos[i]] for i in range(len(enames))]
        mol = gto.Mole()
        mol.atom = atom_list
        mol.basis = basis
        mol.verbose = verbosity
        mol.spin = 0
        mol.charge = 0
        mol.build()

        # Run SCF
        if method.upper() == 'RHF':
            mf = scf.RHF(mol)
        elif method.upper() == 'RKS':
            mf = dft.RKS(mol)
            if xc is not None:
                mf.xc = xc
        else:
            raise ValueError(f"Unknown method: {method}. Use 'RHF' or 'RKS'.")
        if use_df:
            mf = mf.density_fit()
        mf.kernel()
        dm = mf.make_rdm1()
        eigvecs = mf.mo_coeff
        eigvals = mf.mo_energy

        t1 = time.time()
        print(f"  [pySCF] SCF converged in {t1-t0:.3f}s, energy={mf.e_tot:.6f} Hartree")

    # Chunked density eval — full AO(npts×nao) for PTCDA/def2-SVP is ~20+ GB
    nx, ny, nz = ngrid
    origin_bohr = origin * BOHR_PER_ANGSTROM
    dA_bohr = np.array(grid_spec['dA']) * BOHR_PER_ANGSTROM
    dB_bohr = np.array(grid_spec['dB']) * BOHR_PER_ANGSTROM
    dC_bohr = np.array(grid_spec['dC']) * BOHR_PER_ANGSTROM
    npts = int(nx) * int(ny) * int(nz)
    chunk = max(8192, min(65536, npts))  # ~0.2 GB AO at nao~460
    rho_scf = np.empty(npts, dtype=np.float32)
    print(f"  [pySCF] Density eval chunked: npts={npts} nao={mol.nao_nr()} chunk={chunk}")
    for i0 in range(0, npts, chunk):
        i1 = min(i0 + chunk, npts)
        idx = np.arange(i0, i1)
        ix = idx // (ny * nz)
        rem = idx % (ny * nz)
        iy = rem // nz
        iz = rem % nz
        pts = (origin_bohr + ix[:, None] * dA_bohr + iy[:, None] * dB_bohr + iz[:, None] * dC_bohr)
        ao = numint.eval_ao(mol, pts, deriv=0)
        rho_scf[i0:i1] = numint.eval_rho(mol, ao, dm, xctype='LDA').astype(np.float32)
        if (i0 // chunk) % 20 == 0:
            print(f"    … {i1}/{npts} ({100.0*i1/npts:.0f}%)")
    rho_scf = rho_scf.reshape(nx, ny, nz)
    t2 = time.time()
    print(f"  [pySCF] Density evaluation: {t2-t1:.3f}s for {npts} points")

    if skip_na:
        rho_na = np.zeros_like(rho_scf)
        rho_diff = rho_scf.copy()
        V_ES = None
        cell_volume = step**3
        print(f"  [pySCF] skip_na=True — ρ_NA / V_ES not computed (Pauli-only)")
        print(f"  [pySCF CHARGE CHECK] q_scf={rho_scf.sum()*cell_volume:.3f}")
    else:
        # Compute neutral atom density (rho_NA) by summing isolated atoms
        rho_na = np.zeros_like(rho_scf)

        # Atomic numbers for determining spin
        ATOMIC_NUMBERS = {'H': 1, 'He': 2, 'Li': 3, 'Be': 4, 'B': 5, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'Ne': 10}

        # Cache atomic density matrices per element to avoid re-running SCF
        unique_elements = list(set(enames))
        for elem in unique_elements:
            if elem not in _ATOMIC_DM_CACHE:
                # Determine spin for atom (odd electron count = doublet)
                nelec = ATOMIC_NUMBERS.get(elem, 6)
                spin = 1 if nelec % 2 == 1 else 0
                # Run single-atom SCF and cache the density matrix
                atm = gto.M(atom=f'{elem} 0 0 0', basis=basis, verbose=0, spin=spin)
                atm.build()
                mf_atm = scf.RHF(atm)
                mf_atm.kernel()
                dm_atm = mf_atm.make_rdm1()
                _ATOMIC_DM_CACHE[elem] = (atm, dm_atm, spin)

        # Chunked NA density (same grid walk)
        for i, (elem, pos) in enumerate(zip(enames, atomPos)):
            atm_cache, dm_cache, spin = _ATOMIC_DM_CACHE[elem]
            atm_i = gto.M(atom=[[elem, pos]], basis=basis, verbose=0, spin=spin)
            atm_i.build()
            mf_i = scf.RHF(atm_i)
            mf_i.kernel()
            dm_i = mf_i.make_rdm1()
            rho_i = np.empty(npts, dtype=np.float32)
            for i0 in range(0, npts, chunk):
                i1 = min(i0 + chunk, npts)
                idx = np.arange(i0, i1)
                ix = idx // (ny * nz)
                rem = idx % (ny * nz)
                iy = rem // nz
                iz = rem % nz
                pts = (origin_bohr + ix[:, None] * dA_bohr + iy[:, None] * dB_bohr + iz[:, None] * dC_bohr)
                ao_i = numint.eval_ao(atm_i, pts, deriv=0)
                rho_i[i0:i1] = numint.eval_rho(atm_i, ao_i, dm_i, xctype='LDA').astype(np.float32)
            rho_na += rho_i.reshape(nx, ny, nz)

        rho_na = rho_na.astype(np.float32)

        t3 = time.time()
        print(f"  [pySCF] Neutral atom density: {t3-t2:.3f}s")

        rho_diff = (rho_scf - rho_na).astype(np.float32)

        # Charge check (same as DFTB path)
        cell_volume = step**3
        q_scf = rho_scf.sum() * cell_volume
        q_na = rho_na.sum() * cell_volume
        q_diff_val = rho_diff.sum() * cell_volume
        print(f"  [pySCF CHARGE CHECK] q_scf={q_scf:.3f}, q_na={q_na:.3f}, q_diff={q_diff_val:.6f}")

        # Electrostatic potential from rho_diff
        V_ES = afm.fft_poisson(rho_diff, step)

    print(f"  [pySCF] Total time: {time.time()-t0:.3f}s")

    # Return same format as get_density_from_dftb_dense
    # For Phase 1, we don't have a projector (CPU-based)
    # Phase 2 would include GTO basis data and a GTO-capable projector
    return {
        'rho_scf': rho_scf,
        'rho_na': rho_na,
        'rho_diff': rho_diff,
        'V_ES': V_ES,
        'origin': origin,
        'ngrid': ngrid,
        'grid_spec': grid_spec,
        'eigvecs': eigvecs,
        'eigvals': eigvals,
        'dm': dm,
        'mol': mol,
        'mf': mf,
        # These are None for pySCF backend (no STO projector)
        'norb_per_atom': None,
        'orb_offsets': None,
        'atoms_dict': None,
        'projector': None
    }


# ── Cube density provider (Psi4 / Gaussian Dt) + Gaussian ρ_NA ────────────────
BOHR_TO_ANG = 0.529177249
ANG_TO_BOHR = 1.0 / BOHR_TO_ANG


# soft_clamp_density (tanh clamp) removed 2026-07-21 — only served deleted prepare_delta_rho_clamped.
# All-electron clamp SSOT: soft_clamp_rational → delta_rho_clamp_compact_na.

def soft_clamp_rational(y, y1, y2, dy=None, smoothness=1):
    """Rational soft clamp (USER SSOT): above y1, approach y2 via 1/(1+z).

    For y > y1:  y' = y1 + (y2-y1)·(1 − 1/(1+z)),  z=(y−y1)/(y2−y1)
    dy' = dy / (1+z)²  (chain rule) if dy given.
    smoothness=2: replace z/(1+z) by z/sqrt(1+z²), preserving the
    identity through its second derivative at y1. For bounded field fitting;
    the existing all-electron density clamp keeps smoothness=1 by default.

    Same formula as `spammm.utils.test_utils.soft_clamp` — non-mutating copy here.
    Use for all-electron nuclear cusps before compact NA subtraction (CO guinea-pig).
    """
    y = np.asarray(y, dtype=np.float64)
    y1, y2 = float(y1), float(y2)
    if not (y2 > y1):
        raise ValueError(f'soft_clamp_rational: need y2 > y1, got y1={y1}, y2={y2}')
    if smoothness not in (1, 2):
        raise ValueError('soft_clamp_rational: smoothness must be 1 or 2')
    y_new = y.copy()
    dy_new = None if dy is None else np.asarray(dy, dtype=np.float64).copy()
    mask = y_new > y1
    if not np.any(mask):
        return (y_new.astype(np.float32), dy_new)
    y12 = y2 - y1
    z = (y_new[mask] - y1) / y12
    if smoothness == 2:
        den = np.hypot(1.0, z)
        y_new[mask] = y1 + y12*z/den
        if dy_new is not None:
            dy_new[mask] *= den**-3
        return y_new.astype(np.float32), dy_new
    y_new[mask] = y1 + y12 * (1.0 - 1.0 / (1.0 + z))
    if dy_new is not None:
        dy_new[mask] *= 1.0 / (1.0 + z) ** 2
    return y_new.astype(np.float32), dy_new


def delta_rho_clamp_compact_na(rho_scf, origin, step, atomPos, atomZ, *,
                               y1=None, y2=None, R_sphere=0.6, rc_na=0.6,
                               profile='r2', valence_Z=None, q_na_mode='element_mean'):
    """All-electron Δρ recipe (CO guinea-pig): soft-clamp cores → compact NA.

    Distinguishes **all-electron** (Psi4/pySCF cubes, ∫ρ≈∑Z) from **DFTB valence**
    (∫ρ≈∑Z_val) — this path is for all-electron; DFTB already has orbital ρ_NA.

    Steps:
      1. ρ_c = soft_clamp_rational(ρ_scf; y1,y2) — kill nuclear spikes
      2. Per nucleus, Q_rem_i = ∫(ρ_scf−ρ_c) inside sphere R_sphere (diagnostic)
      3. ρ_NA from compact f(r)=(1-(r/rc)^2)^2 (profile='r2') with per-atom charge
         q_i = Z_i − mean_element(Q_rem_i). The element mean prevents sub-voxel
         sampling of unresolved all-electron cores from assigning different nuclear
         compensation to symmetry-equivalent atoms. q_na_mode='per_atom' is legacy.
      4. Δρ = ρ_c − ρ_NA; require |∫Δρ| small (neutrality check)

    This removes the dominant pentacene alias dipole without requiring rho_NA.cube;
    rho_NA.cube remains a useful diagnostic reference when available.

    Returns dict: rho_clamped, rho_na, rho_diff, Q_*, y1,y2, per-atom Q_rem, …
    """
    rho_scf = np.asarray(rho_scf, dtype=np.float64)
    atomPos = np.asarray(atomPos, dtype=np.float64)
    atomZ = np.asarray(atomZ, dtype=np.float64).reshape(-1)
    origin = np.asarray(origin, dtype=np.float64).ravel()[:3]
    if np.ndim(step) == 0:
        dx = dy = dz = float(step)
    else:
        dx, dy, dz = float(step[0]), float(step[1]), float(step[2])
    dV = dx * dy * dz
    nx, ny, nz = rho_scf.shape
    R_sphere = float(R_sphere); rc_na = float(rc_na)

    # Default clamp: y1 ~ high valence (percentile away from nuclei), y2 = 2 y1
    if y1 is None or y2 is None:
        xs = origin[0] + dx * np.arange(nx)
        ys = origin[1] + dy * np.arange(ny)
        zs = origin[2] + dz * np.arange(nz)
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing='ij')
        near = np.zeros(rho_scf.shape, dtype=bool)
        for p in atomPos:
            near |= ((X - p[0]) ** 2 + (Y - p[1]) ** 2 + (Z - p[2]) ** 2) < (0.35 ** 2)
        far = rho_scf[~near & (rho_scf > 0)]
        y1_auto = float(np.percentile(far, 99.0)) if far.size else 5.0
        y1 = float(y1_auto if y1 is None else y1)
        y2 = float(2.0 * y1 if y2 is None else y2)

    rho_c, _ = soft_clamp_rational(rho_scf, y1, y2)
    rho_c64 = np.asarray(rho_c, dtype=np.float64)
    removed = rho_scf - rho_c64  # ≥0 where clamped

    xs = origin[0] + dx * np.arange(nx)
    ys = origin[1] + dy * np.arange(ny)
    zs = origin[2] + dz * np.arange(nz)
    X, Y, Zg = np.meshgrid(xs, ys, zs, indexing='ij')

    Q_rem = np.zeros(len(atomZ), dtype=np.float64)
    for i, (p, Zi) in enumerate(zip(atomPos, atomZ)):
        m = ((X - p[0]) ** 2 + (Y - p[1]) ** 2 + (Zg - p[2]) ** 2) <= (R_sphere ** 2)
        Q_rem[i] = float(removed[m].sum() * dV)

    Q_scf = float(rho_scf.sum() * dV)
    Q_c = float(rho_c64.sum() * dV)
    Q_rem_tot = float(Q_rem.sum())
    # Prefer sphere accounting; fall back to global excess if spheres miss
    Q_ex_global = Q_scf - Q_c
    Z_use = atomZ if valence_Z is None else np.asarray(valence_Z, dtype=np.float64).reshape(-1)
    if q_na_mode == 'element_mean':
        Q_comp = Q_rem.copy()
        for Zi in np.unique(atomZ):
            m = atomZ == Zi
            Q_comp[m] = np.mean(Q_rem[m])
    elif q_na_mode == 'per_atom':
        Q_comp = Q_rem.copy()
    else:
        raise ValueError(f"delta_rho_clamp_compact_na: q_na_mode must be 'element_mean' or 'per_atom', got {q_na_mode!r}")
    q_na = np.maximum(Z_use - Q_comp, 0.0)
    # If sphere Q_rem under-counts vs global excess, scale q_na to match Q_c
    # Target: ∫ρ_NA = Q_c  ⇒  ∫Δρ = 0
    q_na_sum = float(q_na.sum())
    if q_na_sum > 1e-12:
        q_na = q_na * (Q_c / q_na_sum)

    rho_na = make_compact_rho_na(
        atomPos, q_na, origin, (dx, dy, dz) if (dx != dy or dy != dz) else dx,
        (nx, ny, nz), rc=rc_na, rescale_to_q=Q_c, profile=profile)
    rho_diff = (rho_c64 - np.asarray(rho_na, dtype=np.float64)).astype(np.float32)
    Q_diff = float(rho_diff.sum() * dV)

    return {
        'rho_scf_clamped': rho_c64.astype(np.float32),
        'rho_na': np.asarray(rho_na, dtype=np.float32),
        'rho_diff': rho_diff,
        'y1': float(y1), 'y2': float(y2),
        'R_sphere': R_sphere, 'rc_na': rc_na, 'profile': profile,
        'Q_scf': Q_scf, 'Q_clamped': Q_c, 'Q_ex_global': float(Q_ex_global),
        'Q_rem_spheres': Q_rem, 'Q_rem_compensation': Q_comp, 'Q_rem_tot': Q_rem_tot,
        'q_na_mode': q_na_mode,
        'q_na_per_atom': q_na, 'Q_na': float(np.asarray(rho_na).sum() * dV),
        'Q_diff': Q_diff,
        'atomPos': atomPos, 'atomZ': atomZ,
    }


# REMOVED 2026-07-21: prepare_delta_rho_clamped (rescale cube ρ_NA to clamped ρ).
# That recipe inverted V_ES morphology vs USER SSOT delta_rho_clamp_compact_na
# (soft-clamp → element-mean compact NA). Do not reintroduce per-atom Q_rem→q_i.
# All-electron Δρ SSOT: delta_rho_clamp_compact_na(q_na_mode='element_mean')


def make_gaussian_rho_na(atomPos, atomZ, origin, step, ngrid, sigma=0.3, rescale_to_q=None):
    """Neutral-atom density as sum of spherical Gaussians centered on atoms.

    Samples at voxel **corners** ``origin + i·h`` (same as OpenCL add_gaussian).
    Each atom Z contributes ∫ρ = Z (before optional rescale). Used for Δρ = ρ_scf − ρ_NA
    so that ∫Δρ ≈ 0 (charge neutrality for FFT Poisson). Shape is **not** physical DFT NA.

    Caveat (2026-07-24): all-e ρ − this Gauss leaves a huge fake XY dipole → PBC V_ES
    L–R slope (CORNER: strong x; CENTER-sampled Gauss: smoother but diagonal slope).
    Prefer ρ_N−ρ_NA.cube. Diagnostic: ``plot_cube_delta_rho_na_origin_diag``. See ``doc/Caveats.md``.
    Default σ=0.3 Å (pyridine same-cell: σ≲0.5 saturates AFM-height V).

    Returns:
        rho_na: (nx, ny, nz) float32  e/Å³
    """
    atomPos = np.asarray(atomPos, dtype=np.float64)
    atomZ = np.asarray(atomZ, dtype=np.float64).reshape(-1)
    nx, ny, nz = [int(x) for x in ngrid]
    if np.ndim(step) == 0:
        dx = dy = dz = float(step)
    else:
        dx, dy, dz = float(step[0]), float(step[1]), float(step[2])
    origin = np.asarray(origin, dtype=np.float64).ravel()[:3]
    sigma = float(sigma)
    if sigma <= 0:
        raise ValueError(f"make_gaussian_rho_na: sigma must be > 0, got {sigma}")

    xs = origin[0] + dx * np.arange(nx, dtype=np.float64)
    ys = origin[1] + dy * np.arange(ny, dtype=np.float64)
    zs = origin[2] + dz * np.arange(nz, dtype=np.float64)
    # Broadcast: evaluate each atom with separable 1D Gaussians (exact for isotropic σ)
    norm = 1.0 / ((2.0 * np.pi * sigma ** 2) ** 1.5)
    inv2s2 = 1.0 / (2.0 * sigma ** 2)
    rho_na = np.zeros((nx, ny, nz), dtype=np.float64)
    for i in range(len(atomZ)):
        Zi = float(atomZ[i])
        if Zi == 0.0:
            continue
        px, py, pz = atomPos[i]
        gx = np.exp(-(xs - px) ** 2 * inv2s2)
        gy = np.exp(-(ys - py) ** 2 * inv2s2)
        gz = np.exp(-(zs - pz) ** 2 * inv2s2)
        # outer: gx[:,None,None] * gy[None,:,None] * gz[None,None,:]
        rho_na += Zi * norm * gx[:, None, None] * gy[None, :, None] * gz[None, None, :]

    dV = dx * dy * dz
    q_na = float(rho_na.sum() * dV)
    if rescale_to_q is not None and q_na != 0.0:
        rho_na *= float(rescale_to_q) / q_na
        q_na = float(rho_na.sum() * dV)
    return rho_na.astype(np.float32)


def compact_core_profile(r, rc, power=4):
    """Finite-support core shape f=(1-(r/rc)^p)^2 for r<rc, else 0.

    power=4: older default (same-cell V_ES sweeps).
    power=2: USER SSOT for all-electron NA after soft-clamp (smoother) — CO guinea-pig.
    """
    r = np.asarray(r, dtype=np.float64)
    rc = float(rc)
    p = int(power)
    if rc <= 0:
        raise ValueError(f"compact_core_profile: rc must be > 0, got {rc}")
    if p not in (2, 4):
        raise ValueError(f"compact_core_profile: power must be 2 or 4, got {p}")
    u = (r / rc) ** p
    f = np.where(r < rc, (1.0 - u) ** 2, 0.0)
    return f


def _compact_core_integral_unit(rc, power=4):
    """∫ f(r) 4π r² dr for unit amplitude, f=(1-(r/rc)^p)^2 on [0,rc]."""
    rc = float(rc)
    if power == 4:
        # ∫_0^rc (1-(r/rc)^4)^2 4π r² dr = 128 π rc³ / 231
        return 128.0 * np.pi * rc ** 3 / 231.0
    if power == 2:
        # ∫_0^rc (1-(r/rc)^2)^2 4π r² dr = 32 π rc³ / 105
        return 32.0 * np.pi * rc ** 3 / 105.0
    raise ValueError(f'_compact_core_integral_unit: power={power}')


def make_compact_rho_na(atomPos, atomZ, origin, step, ngrid, rc=0.5, rescale_to_q=None,
                        profile='r4'):
    """Neutral-atom density as sum of compact cores on atoms.

    profile:
      'r4' / power 4 — f=(1-(r/rc)^4)^2  (legacy)
      'r2' / power 2 — f=(1-(r/rc)^2)^2  (USER SSOT after soft-clamp)

    Support strictly r < rc. Amplitude so ∫ρ = Z (or atom charge) before optional rescale.

    Args:
        atomPos, atomZ, origin, step, ngrid: same as make_gaussian_rho_na
        rc: cutoff / core radius [Å]
        rescale_to_q: if set, scale so ∫ρ_NA = rescale_to_q
        profile: 'r2' or 'r4'

    Returns:
        rho_na: (nx, ny, nz) float32  e/Å³
    """
    atomPos = np.asarray(atomPos, dtype=np.float64)
    atomZ = np.asarray(atomZ, dtype=np.float64).reshape(-1)
    nx, ny, nz = [int(x) for x in ngrid]
    if np.ndim(step) == 0:
        dx = dy = dz = float(step)
    else:
        dx, dy, dz = float(step[0]), float(step[1]), float(step[2])
    origin = np.asarray(origin, dtype=np.float64).ravel()[:3]
    rc = float(rc)
    if rc <= 0:
        raise ValueError(f"make_compact_rho_na: rc must be > 0, got {rc}")
    prof = str(profile).lower()
    power = 2 if prof in ('r2', '2', 'quad') else 4
    I1 = _compact_core_integral_unit(rc, power=power)

    xs = origin[0] + dx * np.arange(nx, dtype=np.float64)
    ys = origin[1] + dy * np.arange(ny, dtype=np.float64)
    zs = origin[2] + dz * np.arange(nz, dtype=np.float64)
    # local stamp
    n_pad = int(np.ceil(rc / min(dx, dy, dz))) + 2
    rho_na = np.zeros((nx, ny, nz), dtype=np.float64)
    for pos, Zi in zip(atomPos, atomZ):
        Zi = float(Zi)
        if abs(Zi) < 1e-30:
            continue
        A = Zi / I1
        ix = int(round((pos[0] - origin[0]) / dx))
        iy = int(round((pos[1] - origin[1]) / dy))
        iz = int(round((pos[2] - origin[2]) / dz))
        i0, i1 = max(0, ix - n_pad), min(nx, ix + n_pad + 1)
        j0, j1 = max(0, iy - n_pad), min(ny, iy + n_pad + 1)
        k0, k1 = max(0, iz - n_pad), min(nz, iz + n_pad + 1)
        xx = xs[i0:i1][:, None, None]
        yy = ys[j0:j1][None, :, None]
        zz = zs[k0:k1][None, None, :]
        r = np.sqrt((xx - pos[0]) ** 2 + (yy - pos[1]) ** 2 + (zz - pos[2]) ** 2)
        rho_na[i0:i1, j0:j1, k0:k1] += A * compact_core_profile(r, rc, power=power)

    if rescale_to_q is not None:
        q = float(rho_na.sum() * dx * dy * dz)
        if abs(q) > 1e-30:
            rho_na *= float(rescale_to_q) / q
    return rho_na.astype(np.float32)


def get_density_from_cube(cube_path_or_dir, *, esp_path=None, sigma_na=0.3,
                          rescale_na=True, use_esp_cube=False, verbosity=0,
                          na_kind='gaussian', rc_na=0.5):
    """Load Dt.cube / rho_N.cube (+ optional ESP) → density dict for FDBM.

    ρ_scf from cube (e/a0³ → e/Å³). Default ρ_NA is **synthetic** (`na_kind`):
      - 'gaussian': Σ Z_i Gaussians (CORNER samples) — LEGACY for ES; see Caveats
      - 'compact': Σ Z_i (1-(r/rc_na)^4)^2 for r<rc_na
    ρ_diff = ρ_scf − ρ_NA; rescale_na forces ∫ρ_diff≈0.

    Caveat: synthetic NA does **not** cancel multipoles of all-e ρ → fake dipole in
    V_ES. Prefer sibling ``rho_NA.cube`` via ``plot_cube_delta_rho_na_origin_diag`` /
    future cube-NA path. Atom positions from **cube header** (density frame).
    See ``doc/Caveats.md``.

    Returns:
        dict with rho_scf, rho_na, rho_diff, V_ES, origin, ngrid, grid_spec, atomPos, atomZ, …
    """
    from spammm.quantum.DFTB.DFTBplusParser import read_cube

    path = cube_path_or_dir
    _RHO_NAMES = ('Dt.cube', 'rho_N.cube', 'rho.cube')
    _ESP_NAMES = ('ESP.cube', 'esp_N.cube', 'esp.cube')
    if os.path.isdir(path):
        dt_path = None
        for name in _RHO_NAMES:
            cand = os.path.join(path, name)
            if os.path.isfile(cand):
                dt_path = cand
                break
        if dt_path is None:
            raise FileNotFoundError(f"get_density_from_cube: no density cube in {path} (tried {_RHO_NAMES})")
        if esp_path is None:
            for name in _ESP_NAMES:
                cand = os.path.join(path, name)
                if os.path.isfile(cand):
                    esp_path = cand
                    break
    else:
        dt_path = path
        if esp_path is None:
            dname = os.path.dirname(path)
            base = os.path.basename(path)
            # rho_N.cube → esp_N.cube; Dt.cube → ESP.cube
            paired = None
            if base.startswith('rho_') and base.endswith('.cube'):
                paired = os.path.join(dname, 'esp_' + base[4:])
            for cand in ([paired] if paired else []) + [os.path.join(dname, n) for n in _ESP_NAMES]:
                if cand and os.path.isfile(cand):
                    esp_path = cand
                    break
    if not os.path.isfile(dt_path):
        raise FileNotFoundError(f"get_density_from_cube: missing Dt cube: {dt_path}")

    rho_b, origin_b, step_b, nPoints, atoms_b = read_cube(dt_path)
    nx, ny, nz = nPoints
    # Density e/a0³ → e/Å³: ρ_A = ρ_B * (a0/Å)³ = ρ_B / BOHR_TO_ANG³? 
    # ∫ ρ_B dV_B = N_e with dV_B in a0³. Same N_e = ∫ ρ_A dV_A with dV_A in Å³
    # ⇒ ρ_A = ρ_B * (dV_B/dV_A) = ρ_B / BOHR_TO_ANG³
    b3 = BOHR_TO_ANG ** 3
    rho_scf = (rho_b / b3).astype(np.float32)
    origin = np.asarray(origin_b, dtype=np.float64) * BOHR_TO_ANG
    step_vec = np.asarray(step_b, dtype=np.float64).ravel()[:3] * BOHR_TO_ANG
    step_mean = float(np.mean(step_vec))
    aniso = float(np.max(np.abs(step_vec - step_mean)) / max(step_mean, 1e-30))
    # Keep full (sx,sy,sz). Collapsing to mean warps NA vs ρ and injects fake Δρ dipoles
    # even at ~0.1% aniso (pentacene 2026-07-24). Fail only if wildly non-ortho-cubic.
    if aniso > 0.05:
        raise ValueError(f"get_density_from_cube: cube step too anisotropic {step_vec} (aniso={aniso:.3e})")
    step = step_vec.copy()  # (3,) Å — SSOT for native cube ops
    atomZ = np.array([a[0] for a in atoms_b], dtype=np.float64)
    atomPos = np.array([[a[1], a[2], a[3]] for a in atoms_b], dtype=np.float64) * BOHR_TO_ANG

    dV = float(np.prod(step_vec))
    q_scf = float(rho_scf.sum() * dV)
    na_kind = str(na_kind).lower().strip()
    if na_kind == 'gaussian':
        rho_na = make_gaussian_rho_na(
            atomPos, atomZ, origin, step, (nx, ny, nz),
            sigma=sigma_na, rescale_to_q=(q_scf if rescale_na else None),
        )
        na_tag = f'sigma_na={sigma_na}'
    elif na_kind == 'compact':
        rho_na = make_compact_rho_na(
            atomPos, atomZ, origin, step, (nx, ny, nz),
            rc=rc_na, rescale_to_q=(q_scf if rescale_na else None),
        )
        na_tag = f'rc_na={rc_na}'
    else:
        raise ValueError(f"get_density_from_cube: na_kind must be 'gaussian' or 'compact', got {na_kind!r}")
    rho_diff = (rho_scf - rho_na).astype(np.float32)
    q_na = float(rho_na.sum() * dV)
    q_diff = float(rho_diff.sum() * dV)

    if verbosity >= 0:
        print(f"  [cube] {dt_path}")
        print(f"  [cube] grid={nx}x{ny}x{nz} step_vec={step_vec} Å (mean={step_mean:.5f}, aniso={aniso:.3e})")
        print(f"  [cube] origin={origin}")
        print(f"  [cube] natoms={len(atomZ)} Zsum={atomZ.sum():.1f} na_kind={na_kind} {na_tag}")
        print(f"  [CHARGE CHECK] q_scf={q_scf:.6f} q_na={q_na:.6f} q_diff={q_diff:.6e}")
        if abs(q_diff) > 0.05:
            print(f"  WARNING: |q_diff|={abs(q_diff):.4f} > 0.05 e — ES may be unreliable")

    V_ES = None
    if use_esp_cube and esp_path and os.path.isfile(esp_path):
        V_b, o2, s2, n2, _ = read_cube(esp_path)
        if n2 != nPoints:
            raise ValueError(f"ESP cube shape {n2} != Dt {nPoints}")
        # Psi4 ESP typically Hartree/e; convert later if needed — store raw for now as float32
        V_ES = V_b.astype(np.float32)
        if verbosity >= 0:
            print(f"  [cube] V_ES from {esp_path} (file units)")
    else:
        # Cube ngrid often has prime factors clFFT rejects; CPU Poisson is explicit here.
        # After resample onto FDBM-friendly grids, callers can re-Poisson on GPU.
        V_ES = afm.fft_poisson_cpu(rho_diff, step)
        if verbosity >= 0:
            print(f"  [cube] V_ES from fft_poisson_cpu (native cube grid, aniso kx/ky/kz)")

    sx, sy, sz = (float(x) for x in step_vec)
    grid_spec = {
        'origin': origin.copy(),
        'dA': np.array([sx, 0.0, 0.0]),
        'dB': np.array([0.0, sy, 0.0]),
        'dC': np.array([0.0, 0.0, sz]),
        'ngrid': np.array([nx, ny, nz], dtype=int),
    }
    return {
        'rho_scf': rho_scf,
        'rho_na': rho_na,
        'rho_diff': rho_diff,
        'V_ES': V_ES,
        'origin': origin,
        'ngrid': np.array([nx, ny, nz], dtype=int),
        'grid_spec': grid_spec,
        'step': step,           # (3,) Å — never collapse mild cube aniso to a mean
        'step_mean': step_mean, # convenience for isotropic FDBM dest sizing only
        'atomPos': atomPos,
        'atomZ': atomZ,
        'q_scf': q_scf,
        'q_na': q_na,
        'q_diff': q_diff,
        'sigma_na': float(sigma_na),
        'rc_na': float(rc_na),
        'na_kind': na_kind,
        'cube_path': dt_path,
        'esp_path': esp_path,
        'aniso': aniso,
    }


def plot_cube_density_diagnostics(d, save_dir, tag='cube', z_above=0.0):
    """XY slices of ρ_scf, ρ_NA, ρ_diff with atom markers; write CHARGE snippet.

    Atoms must sit on ρ_NA peaks. ∫ρ_diff must be ~0 (printed on figure).
    """
    import matplotlib.pyplot as plt
    os.makedirs(save_dir, exist_ok=True)
    rho_scf, rho_na, rho_diff = d['rho_scf'], d['rho_na'], d['rho_diff']
    origin, step = d['origin'], float(d.get('step', d['grid_spec']['dA'][0]))
    atomPos, atomZ = d['atomPos'], d['atomZ']
    nx, ny, nz = rho_scf.shape
    z_mol = float(atomPos[:, 2].mean())
    z_target = z_mol + float(z_above)
    zs = origin[2] + step * np.arange(nz)
    iz = int(np.clip(np.argmin(np.abs(zs - z_target)), 0, nz - 1))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    extent = [origin[0], origin[0] + (nx - 1) * step, origin[1], origin[1] + (ny - 1) * step]
    panels = [
        (rho_scf[:, :, iz], 'ρ_scf', 'magma', False),
        (rho_na[:, :, iz], 'ρ_NA (Gaussians)', 'magma', False),
        (rho_diff[:, :, iz], 'ρ_diff = scf−NA', 'bwr', True),
    ]
    for ax, (sl, title, cmap, sym) in zip(axes, panels):
        arr = sl.T
        if sym:
            v = max(float(np.percentile(np.abs(arr), 99)), 1e-12)
            im = ax.imshow(arr, origin='lower', extent=extent, cmap=cmap, vmin=-v, vmax=v, aspect='equal')
        else:
            im = ax.imshow(arr, origin='lower', extent=extent, cmap=cmap, aspect='equal')
        ax.scatter(atomPos[:, 0], atomPos[:, 1], c='cyan', s=40, marker='x', linewidths=1.5, label='atoms')
        for j, Z in enumerate(atomZ):
            ax.annotate(str(int(Z)), (atomPos[j, 0], atomPos[j, 1]), color='w', fontsize=7,
                        xytext=(3, 3), textcoords='offset points')
        ax.set_title(f'{title}\nz={zs[iz]:.2f}Å', fontsize=9)
        ax.set_xlabel('x [Å]'); ax.set_ylabel('y [Å]')
        plt.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(
        f'{tag}  q_scf={d["q_scf"]:.4f}  q_na={d["q_na"]:.4f}  q_diff={d["q_diff"]:.3e}  σ_NA={d["sigma_na"]}Å',
        fontsize=10,
    )
    fig.tight_layout()
    out = os.path.join(save_dir, f'{tag}_rho_scf_na_diff.png')
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f'Saved {out}')

    # Peak of ρ_NA vs atom XY distance (must be small)
    peak = np.unravel_index(int(np.argmax(rho_na)), rho_na.shape)
    peak_xy = np.array([origin[0] + peak[0] * step, origin[1] + peak[1] * step])
    dmin = float(np.min(np.linalg.norm(atomPos[:, :2] - peak_xy[None, :], axis=1)))
    # Per-atom: nearest voxel should be a local max of ρ_NA (Gaussian sits on nucleus).
    # Allow ~1 voxel; H near O may shift slightly in the *combined* field.
    atom_dists = []
    for j in range(len(atomZ)):
        ix = int(np.clip(round((atomPos[j, 0] - origin[0]) / step), 0, nx - 1))
        iy = int(np.clip(round((atomPos[j, 1] - origin[1]) / step), 0, ny - 1))
        iz_a = int(np.clip(round((atomPos[j, 2] - origin[2]) / step), 0, nz - 1))
        grid_xyz = origin + step * np.array([ix, iy, iz_a], dtype=float)
        atom_dists.append(float(np.linalg.norm(atomPos[j] - grid_xyz)))
        x0, x1 = max(0, ix - 2), min(nx, ix + 3)
        y0, y1 = max(0, iy - 2), min(ny, iy + 3)
        z0, z1 = max(0, iz_a - 2), min(nz, iz_a + 3)
        local = rho_na[x0:x1, y0:y1, z0:z1]
        # value at atom voxel vs local max
        v_atom = float(rho_na[ix, iy, iz_a])
        v_max = float(local.max())
        if v_atom < 0.5 * v_max:
            atom_dists[-1] = 1e9  # fail marker
    max_atom_grid_dist = max(atom_dists) if atom_dists else float('nan')
    lines = [
        f'tag={tag}',
        f'cube={d.get("cube_path")}',
        f'q_scf={d["q_scf"]:.8f} q_na={d["q_na"]:.8f} q_diff={d["q_diff"]:.8e}',
        f'sigma_na={d["sigma_na"]} step={step}',
        f'rho_na global peak index={peak} peak_xy={peak_xy} min_dist_to_atom_xy={dmin:.4f} Å',
        f'max_atom_to_nearest_voxel={max_atom_grid_dist:.4f} Å (inf => NA not peaked at atom)',
        f'PASS_charge={abs(d["q_diff"]) < 0.05}',
        f'PASS_atoms_on_NA={max_atom_grid_dist < 0.75 * step * np.sqrt(3)}',
    ]
    out_txt = os.path.join(save_dir, f'{tag}_CHARGE.out')
    with open(out_txt, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'REVIEW: {out_txt}')
    return out, out_txt


def resample_field_to_grid(field, origin_src, step_src, origin_dst, step_dst, ngrid_dst, order=1):
    """DEPRECATED for densities/Δρ — scipy trilinear *sample* (map_coordinates).

    **Do not use for charge densities.** Sampling does not conserve ∫ρ or dipole
    (pyridine lesson: broke ∫Δρ). For densities use ``project_density_to_grid``
    (GridsOCL / kernels/grids.cl trilinear *scatter* with atomic_add).

    Kept only for non-charge fields (e.g. already-solved V) or legacy tests.
    """
    from scipy.ndimage import map_coordinates
    field = np.asarray(field, dtype=np.float64)
    origin_src = np.asarray(origin_src, dtype=np.float64).ravel()[:3]
    origin_dst = np.asarray(origin_dst, dtype=np.float64).ravel()[:3]
    step_src = float(step_src) if np.ndim(step_src) == 0 else float(step_src[0])
    step_dst = float(step_dst) if np.ndim(step_dst) == 0 else float(step_dst[0])
    nx, ny, nz = [int(x) for x in ngrid_dst]
    ix = np.arange(nx, dtype=np.float64)
    iy = np.arange(ny, dtype=np.float64)
    iz = np.arange(nz, dtype=np.float64)
    X, Y, Z = np.meshgrid(ix, iy, iz, indexing='ij')
    wx = origin_dst[0] + X * step_dst
    wy = origin_dst[1] + Y * step_dst
    wz = origin_dst[2] + Z * step_dst
    coords = np.stack([
        (wx - origin_src[0]) / step_src,
        (wy - origin_src[1]) / step_src,
        (wz - origin_src[2]) / step_src,
    ], axis=0)
    out = map_coordinates(field, coords, order=order, mode='constant', cval=0.0)
    return out.astype(np.float32)


def project_density_to_grid(field, origin_src, step_src, origin_dst, step_dst, ngrid_dst, *,
                            grids=None, src_convention='nodes'):
    """Charge+dipole-preserving densify/downsample via GridsOCL (grids.cl).

    Each source sample charge Q=ρ·dV is scattered onto 8 destination nodes. The
    low-level kernel locates sources at ``origin+(i+1/2)step``; cube fields are
    node-sampled, so the default adapter shifts the kernel origin by ``-step/2``.
    Pass ``src_convention='centers'`` only for actual cell-centered input.

    Returns (dst_field, grids_ocl_instance).
    """
    from spammm.utils.GridsOCL import GridsOCL
    if grids is None:
        grids = GridsOCL(preferred_vendor='nvidia')
    origin_project = np.asarray(origin_src, dtype=np.float64).ravel()[:3]
    if np.ndim(step_src) == 0:
        step3 = np.full(3, float(step_src), dtype=np.float64)
    else:
        step3 = np.asarray(step_src, dtype=np.float64).ravel()[:3]
    if src_convention == 'nodes':
        origin_project = origin_project - 0.5 * step3
    elif src_convention != 'centers':
        raise ValueError(f"project_density_to_grid: src_convention must be 'nodes' or 'centers', got {src_convention!r}")
    dst = grids.project_density(
        field, origin_project, step_src, origin_dst, step_dst, ngrid_dst)
    return dst, grids


def allelectron_cube_to_fdbm_grid(rho_scf, origin_src, step_src, atomPos, atomZ,
                                 origin_dst, step_dst, ngrid_dst, *,
                                 rc_na=0.6, R_sphere=0.6, profile='r2',
                                 strip_dipole=False, verbosity=0, grids=None):
    """All-electron cube → FDBM grid (clamp→compact + GridsOCL project).

    1. ``delta_rho_clamp_compact_na`` on the **native** cube grid.
    2. Optional ``strip_monopole_dipole`` (DEFAULT OFF — masks root cause; do not enable
       as a "fix").
    3. ``project_density_to_grid`` for ρ_scf (Pauli) and Δρ (ES); its cube-node
       adapter matches the center-source convention of the low-level kernel.
    4. Tiny monopole strip after project if |∫Δρ| still large.

    Returns dict with rho_scf, rho_diff, clamp, q_*, p_diff, grids, …
    """
    from spammm.utils.GridsOCL import grid_moments

    atomPos = np.asarray(atomPos, dtype=np.float64)
    com = atomPos.mean(axis=0)
    clamp = delta_rho_clamp_compact_na(
        rho_scf, origin_src, step_src, atomPos, atomZ,
        rc_na=float(rc_na), R_sphere=float(R_sphere), profile=profile)
    if verbosity >= 0:
        print(f"  [cube-SSOT] clamp→compact_NA[{clamp['q_na_mode']}]  Q_scf={clamp['Q_scf']:.3f} "
              f"Q_c={clamp['Q_clamped']:.3f} ∫Δρ_native={clamp['Q_diff']:.3e} "
              f"y1={clamp['y1']:.3g} y2={clamp['y2']:.3g} rc={rc_na}")

    rho_diff_src = clamp['rho_diff']
    strip_info = None
    if strip_dipole:
        rho_diff_src, strip_info = strip_monopole_dipole(
            rho_diff_src, origin_src, step_src, center=com)
        if verbosity >= 0:
            p = strip_info['p']
            print(f"  [cube-SSOT] strip monopole+dipole about COM  "
                  f"q={strip_info['q']:.3e} p_before={p} |pxy|={np.hypot(p[0], p[1]):.3e}")

    rho_scf_d, grids = project_density_to_grid(
        rho_scf, origin_src, step_src, origin_dst, step_dst, ngrid_dst, grids=grids)
    rho_diff_d, grids = project_density_to_grid(
        rho_diff_src, origin_src, step_src, origin_dst, step_dst, ngrid_dst, grids=grids)

    step = float(step_dst) if np.ndim(step_dst) == 0 else float(step_dst[0])
    nx, ny, nz = [int(x) for x in ngrid_dst]
    dV = step ** 3
    vol = float(nx * ny * nz) * dV
    q_diff = float(np.asarray(rho_diff_d, dtype=np.float64).sum() * dV)
    if abs(q_diff) > 1e-4:
        if verbosity >= 0:
            print(f"  [cube-SSOT] strip monopole after project q_diff={q_diff:.3e}")
        rho_diff_d = (rho_diff_d - q_diff / vol).astype(np.float32)
        q_diff = float(np.asarray(rho_diff_d, dtype=np.float64).sum() * dV)
    _, p_world = grid_moments(rho_diff_d, origin_dst, step)
    p_diff = p_world - q_diff * com
    if verbosity >= 0:
        print(f"  [cube-SSOT] after project: q_scf={float(rho_scf_d.sum()*dV):.3f} "
              f"q_diff={q_diff:.3e} p_com={p_diff}")

    return {
        'rho_scf': rho_scf_d.astype(np.float32),
        'rho_diff': rho_diff_d.astype(np.float32),
        'rho_na_native': clamp['rho_na'],
        'rho_diff_native': clamp['rho_diff'],
        'rho_scf_clamped_native': clamp['rho_scf_clamped'],
        'clamp': clamp,
        'strip_info': strip_info,
        'q_diff': q_diff,
        'p_diff': p_diff,
        'grids': grids,
        'origin_src': np.asarray(origin_src, dtype=np.float64),
        'step_src': float(step_src) if np.ndim(step_src) == 0 else float(np.asarray(step_src).ravel()[0]),
    }


def tip_density_apex_down(rho, atomPos, atomZ, apex_Z, origin, step, z_tol=0.15):
    """Ensure tip apex atom has the lowest z (AFM approach along +z from above).

    Mithun cubes: CO_O/HF_*/NH3_H already apex-down along z — leave unchanged.
    Planar tips (H2O_O/H2O_H, all z≈0): permute (x,y,z)→(x,z,−y) then flip if needed.

    Returns (rho_out, atomPos_out, origin_out, reoriented:bool).
    """
    atomPos = np.asarray(atomPos, dtype=np.float64)
    atomZ = np.asarray(atomZ, dtype=np.float64)
    origin = np.asarray(origin, dtype=np.float64).ravel()[:3]
    step = float(step)
    apex_mask = np.isclose(atomZ, float(apex_Z))
    if not np.any(apex_mask):
        raise ValueError(f"tip_density_apex_down: no atom with Z={apex_Z}")
    z_apex = float(atomPos[apex_mask, 2].mean())
    z_min = float(atomPos[:, 2].min())
    z_span = float(atomPos[:, 2].max() - atomPos[:, 2].min())
    # Already apex-down (apex near global min z, molecule has z extent)
    if z_span > z_tol and z_apex <= z_min + z_tol:
        return rho.astype(np.float32), atomPos.copy(), origin.copy(), False

    # Planar / wrong-axis: (x,y,z) → (x,z,−y)
    nx, ny, nz = rho.shape
    rho2 = np.transpose(rho, (0, 2, 1))[:, :, ::-1].copy()
    apos2 = atomPos.copy()
    apos2[:, 0] = atomPos[:, 0]
    apos2[:, 1] = atomPos[:, 2]
    apos2[:, 2] = -atomPos[:, 1]
    # out2[i,j,k] = in[i, ny-1-k, j] → origin_y'=oz, origin_z'=-(oy+(ny-1)*s)
    origin2 = np.array([origin[0], origin[2], -(origin[1] + (ny - 1) * step)], dtype=np.float64)
    if float(apos2[apex_mask, 2].mean()) > float(apos2[:, 2].mean()):
        rho2 = rho2[:, :, ::-1].copy()
        apos2[:, 2] = -apos2[:, 2]
        nzz = rho2.shape[2]
        origin2[2] = -origin2[2] - (nzz - 1) * step
    return rho2.astype(np.float32), apos2, origin2, True


def build_fdbm_grid_from_cubes(sample_cube_dir, tip_cube_dir, *, step=0.1, margin_xy=4.0,
                               z_min=-15.0, z_max=15.0, sigma_na=0.3, apex_Z=None,
                               A_pauli=None, beta_pauli=None, tip_name=None,
                               use_esp_cube=False, verbosity=0,
                               clamp_cores=True, clamp_percentile=99.0, clamp_rho_max=None,
                               use_gpu_project=True, z_symmetric=True,
                               na_kind='gaussian', rc_na=0.5):
    """Build FDBM F_total on a tall AFM grid from sample+tip Dt cubes.

    Pipeline (dipole-safe):
      1. All-electron Δρ SSOT: delta_rho_clamp_compact_na (soft-clamp → rebuild compact NA)
      2. GPU *project* (trilinear scatter) onto dest grid — preserves charge + dipole
         (not scipy sample, which breaks ∫Δρ)
      3. z-box **symmetric** about the molecular plane by default (avoids fake pz from
         uniform monopole strip on an asymmetric cell)
      4. Poisson(Δρ); tip Δρ rolled to apex; no monopole strip unless |q| is large

    Tip: apex-down only if cube is planar; then roll density peak to (0,0,0).
    na_kind/rc_na/sigma_na: forwarded to get_density_from_cube for sample+tip NA.

    Caveat (CO tip vs DFTB, 2026-07-21): all-electron cube tip Δρ has huge nuclear-cusp
    residuals vs compact/Gaussian NA even when ∫Δρ≈0; DFTB tip is valence-only (CO q≈10
    not 14) with mild Δρ. Project tip onto the **full AFM cell** (do not crop tip with a
    tight bbox — margin≲1 Å on CO fabricated q_del≈−0.7 and wrecked E_es). E_es bend of
    cube path is tip_Δρ ⊗ V_sample; see `doc/Tasks/Import_KrigingGridFF.md` session notes.
    """
    from . import AFM as afm_mod
    from spammm.utils.GridsOCL import grid_moments

    d_s = get_density_from_cube(
        sample_cube_dir, sigma_na=sigma_na, rescale_na=True,
        use_esp_cube=use_esp_cube, verbosity=verbosity,
        na_kind=na_kind, rc_na=rc_na)
    d_t = get_density_from_cube(
        tip_cube_dir, sigma_na=sigma_na, rescale_na=True, verbosity=verbosity,
        na_kind=na_kind, rc_na=rc_na)

    if apex_Z is None and tip_name:
        suf = tip_name.split('_')[-1]
        apex_Z = {'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9}.get(suf, int(d_t['atomZ'][np.argmax(d_t['atomZ'])]))
    if apex_Z is None:
        apex_Z = int(d_t['atomZ'][np.argmax(d_t['atomZ'])])

    # ── Sample Δρ: USER SSOT clamp→compact NA (Pauli still uses full ρ_scf) ────
    if clamp_cores:
        clamp_s = delta_rho_clamp_compact_na(
            d_s['rho_scf'], d_s['origin'], d_s['step'], d_s['atomPos'], d_s['atomZ'],
            rc_na=float(rc_na), profile='r2')
        rho_diff_src = clamp_s['rho_diff']
        if verbosity >= 0:
            print(f"  [fdbm-cube] sample Δρ=clamp→compact_NA  Q_scf={clamp_s['Q_scf']:.3f} "
                  f"Q_c={clamp_s['Q_clamped']:.3f} ∫Δρ={clamp_s['Q_diff']:.3e}")
    else:
        rho_diff_src = d_s['rho_diff']
        clamp_s = None

    # ── Tip: apex-down, then same Δρ SSOT (do NOT rescale cube ρ_NA) ───────────
    tip_rho, tip_apos, tip_origin, tip_reoriented = tip_density_apex_down(
        d_t['rho_scf'], d_t['atomPos'], d_t['atomZ'], apex_Z, d_t['origin'], d_t['step'])
    if clamp_cores:
        clamp_t = delta_rho_clamp_compact_na(
            tip_rho, tip_origin, d_t['step'], tip_apos, d_t['atomZ'],
            rc_na=float(rc_na), profile='r2')
        tip_diff = clamp_t['rho_diff']
        if verbosity >= 0:
            print(f"  [fdbm-cube] tip Δρ=clamp→compact_NA  Q_scf={clamp_t['Q_scf']:.3f} "
                  f"Q_c={clamp_t['Q_clamped']:.3f} ∫Δρ={clamp_t['Q_diff']:.3e}")
    else:
        tip_diff, _, _, _ = tip_density_apex_down(
            d_t['rho_diff'], d_t['atomPos'], d_t['atomZ'], apex_Z, d_t['origin'], d_t['step'])
        clamp_t = None

    # ── Destination grid: cover sample cube AABB + margin; z symmetric ────────
    spos = d_s['atomPos']
    z_mol = float(spos[:, 2].mean())
    # XY: union of atom bbox and density cube footprint
    so, ss, sn = d_s['origin'], np.asarray(d_s['step'], dtype=np.float64).ravel()[:3], d_s['rho_scf'].shape
    if ss.size == 1:
        ss = np.array([float(ss), float(ss), float(ss)])
    x0 = min(float(spos[:, 0].min()) - margin_xy, so[0] - 0.5)
    x1 = max(float(spos[:, 0].max()) + margin_xy, so[0] + (sn[0] - 1) * ss[0] + 0.5)
    y0 = min(float(spos[:, 1].min()) - margin_xy, so[1] - 0.5)
    y1 = max(float(spos[:, 1].max()) + margin_xy, so[1] + (sn[1] - 1) * ss[1] + 0.5)
    Lz = float(z_max - z_min)
    if Lz < 12.0:
        raise ValueError(
            f"build_fdbm_grid_from_cubes: z span {Lz:.1f} Å too small for periodic FFT "
            f"(need ≳12 Å). Got z_min={z_min}, z_max={z_max}."
        )
    if z_symmetric:
        z_half = 0.5 * Lz
        z0, z1 = z_mol - z_half, z_mol + z_half
    else:
        z0, z1 = float(z_min), float(z_max)
    nx = afm_mod._FDBMGpyFFT.round_fft_friendly(int(np.ceil((x1 - x0) / step)) + 1)
    ny = afm_mod._FDBMGpyFFT.round_fft_friendly(int(np.ceil((y1 - y0) / step)) + 1)
    nz = afm_mod._FDBMGpyFFT.round_fft_friendly(int(np.ceil((z1 - z0) / step)) + 1)
    origin = np.array([x0, y0, z0], dtype=np.float64)
    ngrid = np.array([nx, ny, nz], dtype=int)
    dV = step ** 3
    vol = float(nx * ny * nz) * dV

    def _to_dest(field, origin_src, step_src, grids=None):
        if use_gpu_project:
            return project_density_to_grid(
                field, origin_src, step_src, origin, step, ngrid, grids=grids)
        # Explicit opt-out only — scipy sample breaks ∫Δρ (do not use for densities)
        return resample_field_to_grid(field, origin_src, step_src, origin, step, ngrid), None

    grids = None
    rho_scf, grids = _to_dest(d_s['rho_scf'], d_s['origin'], d_s['step'], grids)
    rho_diff, grids = _to_dest(rho_diff_src, d_s['origin'], d_s['step'], grids)
    tip_tot, grids = _to_dest(tip_rho, tip_origin, d_t['step'], grids)
    tip_del, grids = _to_dest(tip_diff, tip_origin, d_t['step'], grids)

    tip_tot, tip_del = _pad_and_roll_co_tip_pair(tip_tot, tip_del, (nx, ny, nz))

    q_scf = float(rho_scf.sum() * dV)
    q_diff = float(rho_diff.sum() * dV)
    q_tip_del = float(tip_del.sum() * dV)
    _, p_diff = grid_moments(rho_diff, origin, step)
    # Only strip monopole if large; on a z-symmetric box this does not inject fake pz
    if abs(q_diff) > 1e-4:
        if verbosity >= 0:
            print(f"  [fdbm-cube] WARNING stripping sample monopole q_diff={q_diff:.3e} (z_symmetric={z_symmetric})")
        rho_diff = (rho_diff - q_diff / vol).astype(np.float32)
        q_diff = float(rho_diff.sum() * dV)
    if abs(q_tip_del) > 1e-4:
        if verbosity >= 0:
            print(f"  [fdbm-cube] WARNING stripping tip monopole q_tip_del={q_tip_del:.3e}")
        tip_del = (tip_del - q_tip_del / vol).astype(np.float32)
        q_tip_del = float(tip_del.sum() * dV)
    _, p_diff = grid_moments(rho_diff, origin, step)

    if A_pauli is None or beta_pauli is None:
        pa = afm_mod.PAULI_FITTED_DEFAULTS.get('pyscf_6-31g*', {'A': 40.0, 'beta': 1.15})
        A_pauli = float(pa['A'] if A_pauli is None else A_pauli)
        beta_pauli = float(pa['beta'] if beta_pauli is None else beta_pauli)

    if verbosity >= 0:
        print(f"  [fdbm-cube] grid={nx}x{ny}x{nz} step={step} origin={origin} Lz={nz*step:.1f}Å "
              f"z_sym={z_symmetric} gpu_project={use_gpu_project}")
        print(f"  [fdbm-cube] q_scf={q_scf:.4f} q_diff={q_diff:.3e} q_tip_del={q_tip_del:.3e} "
              f"p_diff={p_diff} A={A_pauli} beta={beta_pauli} apex_Z={apex_Z} reoriented={tip_reoriented}")
        print(f"  [fdbm-cube] tip peak after roll={np.unravel_index(int(np.argmax(np.abs(tip_tot))), tip_tot.shape)}")

    # NOTE: GPU FFT (gpyfft) is the default; no SPAMMM_AFM_CPU_FFT forcing (deprecated CPU path)
    overlap = afm_mod.compute_pauli_overlap(rho_scf, tip_tot, step, tip_rolled=True)
    E_pauli = afm_mod.scale_pauli_field(overlap, step, A_pauli, beta_pauli, return_grads=False)
    if use_esp_cube and d_s.get('V_ES') is not None and d_s.get('esp_path'):
        HARTREE_TO_EV = 27.211386
        V_ES, _ = _to_dest(np.asarray(d_s['V_ES'], dtype=np.float32) * np.float32(HARTREE_TO_EV),
                           d_s['origin'], d_s['step'], grids)
        tip_del_es = (-tip_del).astype(np.float32)
        if verbosity >= 0:
            print(f"  [fdbm-cube] V_ES from ESP.cube (Ha→eV), tip_del → −Δρ for charge convention")
    else:
        V_ES = afm_mod.fft_poisson_cpu(rho_diff, step)
        tip_del_es = tip_del
    E_es = afm_mod.compute_es_conv_field(V_ES, tip_del_es, step, tip_rolled=True, return_grads=False)
    atomTypes = d_s['atomZ'].astype(np.int32)
    E_vdw = afm_mod.compute_dispersion_grid(
        spos, atomTypes, origin, step, ngrid, C6_CO=30.0, return_grads=False, use_opencl=False)
    E_total = (E_pauli + E_es + E_vdw).astype(np.float32)

    afmulator = afm_mod.AFMulator(use_morse=False, nloc=32)
    F_total = afmulator.compute_gradient_cl(E_total, step, bAlloc=True)

    return {
        'F_total': F_total,
        'E_total': E_total,
        'E_pauli': E_pauli,
        'E_es': E_es,
        'E_vdw': E_vdw,
        'V_ES': V_ES,
        'overlap_raw': overlap,
        'rho_scf': rho_scf,
        'rho_diff': rho_diff,
        'tip_tot': tip_tot,
        'tip_del': tip_del,
        'origin': origin,
        'step': step,
        'ngrid': ngrid,
        'atomPos': spos,
        'atomZ': atomTypes,
        'A_pauli': A_pauli,
        'beta_pauli': beta_pauli,
        'q_scf': q_scf,
        'q_diff': q_diff,
        'q_tip_del': q_tip_del,
        'p_diff': p_diff,
        'tip_reoriented': tip_reoriented,
        'use_esp_cube': bool(use_esp_cube),
        'clamp_cores': bool(clamp_cores),
        'use_gpu_project': bool(use_gpu_project),
        'z_symmetric': bool(z_symmetric),
        'clamp_s': clamp_s,
        'afmulator': afmulator,
    }


def get_density_from_dftb_plus(atomPos, atomTypes, basis, slako_prefix, work_dir,
                                grid_spec=None, step=0.1, margin=4.0, z_extra=6.0, verbosity=0):
    """
    Run DFTB+ SCF for density projection and return density grids.

    Returns dict with 'rho_scf', 'rho_na', 'rho_diff', 'V_ES', 'origin', 'ngrid', 'grid_spec'.
    """
    from spammm.quantum.DFTB_utils import SK_PATHS as _SK_PATHS, WFC_HSD_PATHS as _WFC_HSD_PATHS
    from spammm.quantum.DFTB_utils import run_dftb_for_density as _run_dftb_for_density
    ELEM_Z = {'H':1,'C':6,'N':7,'O':8,'F':9,'P':15,'S':16,'Cl':17,'Br':35,'I':53}
    inv_z = {v:k for k,v in ELEM_Z.items()}
    enames = [inv_z[int(z)] for z in atomTypes]      # fail loud on unsupported Z

    if grid_spec is None:
        grid_spec, origin, ngrid, step = _make_grid_spec(atomPos, step, margin, z_extra)
    else:
        origin, ngrid, step = grid_spec['origin'], grid_spec['ngrid'], grid_spec['dA'][0]

    geo, evecs = _run_dftb_for_density(work_dir, enames, atomPos, slako_prefix)
    
    # Parse basis HSD file for density projection
    # Use waveplot_in.hsd from DFTB output if it exists (matches actual calculation)
    # Otherwise fall back to pre-defined basis file
    from spammm.quantum.DFTB.DFTBplusParser import parse_basis_hsd_ang
    waveplot_hsd = os.path.join(work_dir, 'waveplot_in.hsd')
    if os.path.exists(waveplot_hsd):
        species_list_ang = parse_basis_hsd_ang(waveplot_hsd)
    else:
        basis_hsd_path = _WFC_HSD_PATHS.get(basis)
        if basis_hsd_path is None:
            raise ValueError(f"No basis HSD file defined for basis '{basis}'. Available: {list(_WFC_HSD_PATHS.keys())}")
        species_list_ang = parse_basis_hsd_ang(basis_hsd_path)
    
    # Validate that all atoms in the molecule are present in the basis
    basis_species = set(sp['name'] for sp in species_list_ang)
    molecule_species = set(geo['species_names'])
    missing_species = molecule_species - basis_species
    if missing_species:
        raise ValueError( f"Atoms in molecule not supported by basis '{basis}': {missing_species}.  Basis contains: {sorted(basis_species)}")
    
    rho_scf, rho_na, rho_diff = _project_densities(geo, evecs, species_list_ang, grid_spec, verbosity)
    V_ES = afm.fft_poisson(rho_diff, step)
    return {'rho_scf': rho_scf, 'rho_na': rho_na, 'rho_diff': rho_diff, 'V_ES': V_ES,
            'origin': origin, 'ngrid': ngrid, 'grid_spec': grid_spec}


def get_density_from_dftb(atomPos, atomTypes, dftb_dir, basis=None,
                           grid_spec=None, step=0.15, margin=4.0, z_extra=6.0, verbosity=0):
    """
    Get density grids from pre-computed DFTB+ output files (detailed.xml + eigenvec.bin).

    Returns dict with 'rho_scf', 'rho_na', 'rho_diff', 'V_ES', 'origin', 'ngrid', 'grid_spec'.
    """
    from spammm.quantum.DFTB.DFTBplusParser import parse_detailed_xml_custom, parse_eigenvec_bin_custom, parse_basis_hsd_ang

    if grid_spec is None:
        grid_spec, origin, ngrid, step = _make_grid_spec(atomPos, step, margin, z_extra)
    else:
        origin, ngrid, step = grid_spec['origin'], grid_spec['ngrid'], grid_spec['dA'][0]

    geo   = parse_detailed_xml_custom(os.path.join(dftb_dir, 'detailed.xml'))
    evecs = parse_eigenvec_bin_custom(os.path.join(dftb_dir, 'eigenvec.bin'), geo['nstates'], geo['norb'])

    if basis is None:
        hsd = os.path.join(dftb_dir, 'waveplot_in.hsd')
        if not os.path.exists(hsd):
            raise FileNotFoundError(f"waveplot_in.hsd not found in {dftb_dir}")
        basis = parse_basis_hsd_ang(hsd)

    rho_scf, rho_na, rho_diff = _project_densities(geo, evecs, basis, grid_spec, verbosity)
    V_ES = afm.fft_poisson(rho_diff, step)
    return {'rho_scf': rho_scf, 'rho_na': rho_na, 'rho_diff': rho_diff, 'V_ES': V_ES,
            'origin': origin, 'ngrid': ngrid, 'grid_spec': grid_spec}


def get_density_from_fireball(atomPos, atomTypes, grid_spec, fdata_dir, fc_instance=None, step=0.15, margin=4.0, z_extra=6.0, verbosity=0):
    """
    Get electron density from Fireball SCF.
    
    Args:
        atomPos: (natoms, 3) positions in Angstrom
        atomTypes: (natoms,) atomic numbers
        grid_spec: dict with origin, dA, dB, dC, ngrid (optional, will auto-generate if None)
        fdata_dir: directory with Fireball basis files
        fc_instance: optional FireCore instance (will create if None)
        step: grid spacing in Angstrom (if grid_spec not provided)
        margin: margin around molecule for grid
        z_extra: extra margin in z direction
        verbosity: logging level
        
    Returns:
        dict with 'rho_scf', 'rho_na', 'rho_diff', 'V_ES', 'origin', 'ngrid', 'grid_spec'
    """
    from spammm.quantum.DFTB import Grid_dftb as ocl_grid
    
    # Auto-generate grid spec if not provided
    if grid_spec is None:
        origin, ngrid, step = afm.setup_density_grid(atomPos, step=step, margin=margin, z_extra=z_extra)
        grid_spec = {
            'origin': origin,
            'dA': [step, 0., 0.], 'dB': [0., step, 0.], 'dC': [0., 0., step],
            'ngrid': ngrid.astype(int),
        }
    else:
        origin = grid_spec['origin']
        ngrid = grid_spec['ngrid']
        step = grid_spec['dA'][0]
    
    if fc_instance is None:
        raise NotImplementedError("Fireball density provider needs FireCore instance to compute SCF and get density matrices")
    
    # Get density from FireCore and project using Grid projector
    # This would require:
    # 1. Get sparse density matrices from FireCore
    # 2. Convert to format expected by Grid projector
    # 3. Project to grid
    
    raise NotImplementedError("Fireball density provider needs implementation with density matrix extraction and projection")


# ═══════════════════════════════════════════════════════════════════════════════
# Orchestration Functions (glue AFM.py physics with I/O and plotting)
# ═══════════════════════════════════════════════════════════════════════════════

def compose_and_relax(grads_pauli, grads_es, grads_vdw, scan_xs, scan_ys, heights,
                     origin, step, atomPos, K_LAT=0.5):
    """
    Compose force fields and run probe particle relaxation to get AFM frequency shift.
    
    This is orchestration - combines AFM.py physics functions with force interpolation.
    
    Args:
        grads_pauli: (nx, ny, nz, 3) Pauli gradients from afm.compute_pauli_field
        grads_es: (nx, ny, nz, 3) Electrostatic gradients from afm.compute_es_conv_field
        grads_vdw: (nx, ny, nz, 3) Dispersion gradients from afm.compute_dispersion_grid
        scan_xs: (nx_s,) scan x coordinates
        scan_ys: (ny_s,) scan y coordinates
        heights: (nz_s,) probe heights
        origin: (3,) grid origin
        step: grid spacing
        atomPos: (natoms, 3) atom positions (for mol_z)
        K_LAT: lateral stiffness
        
    Returns:
        df: (nx_s, ny_s, nz_s) frequency shift array
        tip_disp: dict with 'dx' and 'dy' displacement arrays (nx_s, ny_s, nz_s)
    """
    from scipy.ndimage import map_coordinates
    
    # F = -grad E
    F_total = -(grads_pauli + grads_es + grads_vdw)
    
    def force_func(positions):
        """Interpolate forces at arbitrary positions from scan-grid force field."""
        ix = (positions[:, 0] - origin[0]) / step
        iy = (positions[:, 1] - origin[1]) / step
        iz = (positions[:, 2] - origin[2]) / step
        coords = np.vstack([ix, iy, iz])
        fx = map_coordinates(F_total[..., 0], coords, order=1)
        fy = map_coordinates(F_total[..., 1], coords, order=1)
        fz = map_coordinates(F_total[..., 2], coords, order=1)
        return np.stack([fx, fy, fz], axis=-1)
    
    mol_z = atomPos[:,2].max()
    FEs_relax, tip_disp = afm.pp_relax_2d(force_func, scan_xs, scan_ys, heights, mol_z=mol_z, K_LAT=K_LAT, N_RELAX=50, step=step)
    df = afm.compute_df(FEs_relax[:,:,:,2], heights[1]-heights[0])
    return df, tip_disp


def compose_and_relax_total(F_total, scan_xs, scan_ys, heights, origin, step, atomPos, K_LAT=None,  K_RAD=20.0, bond_length=4.0,  use_gpu_relax=True, ppm_mode=False, afmulator=None, reuse_fdbm_grid=False, osc_dir=(0.,0.,1.), base_pos=(0.,0.,0.)):
    """
    Compose force field from total force field and run probe particle relaxation.

    Args:
        F_total:       (nx, ny, nz, 4) total force field (Fx, Fy, Fz, E) where F = -grad(E)
        scan_xs:       (nx_s,) scan x coordinates
        scan_ys:       (ny_s,) scan y coordinates
        heights:       (nz_s,) probe/tip-apex z heights above mol_z
        origin:        (3,) grid origin
        step:          grid spacing
        atomPos:       (natoms, 3) atom positions (for mol_z)
        K_LAT:         lateral stiffness [eV/Å²]; default Hapala 0.5 N/m ≈ 0.031 eV/Å²
        K_RAD:         radial stiffness [eV/Å²]
        use_gpu_relax: True (default) = GPU relaxStrokes; False = legacy CPU scipy
        ppm_mode:      False (default) = 2D lateral-only relaxation (z fixed per slice);
                       True = spherical PPM radial bond (CO-tip, L=bond_length, Kr=K_RAD)
        afmulator:     AFMulator instance; created if None
        reuse_fdbm_grid: if True, skip setup_fdbm_grid (fast-S3 already uploaded img_FF_fdbm)
        osc_dir:       (3,) force-projection/oscillation direction; independent of z approach
        base_pos:      (3,) constant world-coordinate scan offset

    Returns:
        df:        (nx_s, ny_s, nz_s) frequency shift array
        tip_disp:  dict with 'dx','dy','dz' (nx_s, ny_s, nz_s) tip displacement
        FEs_relax: (nx_s, ny_s, nz_s, 4) forces at relaxed positions
    """
    if K_LAT is None:
        K_LAT = afm.K_LAT_HAPALA_EV_A2
    mol_z     = float(atomPos[:,2].max())
    nx, ny, nz_ff = F_total.shape[:3]

    if use_gpu_relax:
        if ppm_mode:
            from spammm.globals import debug_print
            debug_print(1, "  [compose_and_relax_total] GPU relaxStrokes spherical PPM "
                  f"(L={bond_length}Å, K_LAT={K_LAT:.4f} eV/Å² = {afm.stiffness_eVA2_to_Nm(K_LAT):.2f} N/m, K_RAD={K_RAD})")
            if afmulator is None:
                afmulator = afm.AFMulator(use_morse=False, nloc=32, use_fire=True)
            if not reuse_fdbm_grid:
                afmulator.setup_fdbm_grid(F_total, origin, step)
            # CLI / GUI SSOT: FIRE defaults (same as AFMulator.scan_fdbm use_fire=True).
            # Do NOT soft-override relax_pars — that broke GUI↔CLI tip_disp / sharpness parity.
            FEs_relax, tip_disp = afmulator.scan_fdbm(
                scan_xs, scan_ys, heights, mol_z=mol_z,
                K_LAT=K_LAT, K_RAD=K_RAD, bond_length=bond_length,
                ppm_mode=True, use_fire=True,
                osc_dir=osc_dir, base_pos=base_pos,
            )
            # Diagnostic: report maximum displacement for each z-height
            from spammm.globals import DEBUG_PRINT_LEVEL
            if DEBUG_PRINT_LEVEL >= 2:
                print("  [compose_and_relax_total] Tip displacement diagnostics:")
                for iz, h in enumerate(heights):
                    dx_max = np.abs(tip_disp['dx'][:,:,iz]).max()
                    dy_max = np.abs(tip_disp['dy'][:,:,iz]).max()
                    print(f"    z={h:.2f}A: max|dx|={dx_max:.4f}A, max|dy|={dy_max:.4f}A")
        else:
            print("  [compose_and_relax_total] GPU relaxStrokes2D 2D lateral-only")
            if afmulator is None:
                afmulator = afm.AFMulator(use_morse=False, nloc=32, use_fire=False)
            if not reuse_fdbm_grid:
                afmulator.setup_fdbm_grid(F_total, origin, step)
            FEs_relax, tip_disp = afmulator.scan_fdbm_2d(scan_xs, scan_ys, heights, mol_z=mol_z, K_LAT=K_LAT)
            # Diagnostic: report maximum displacement for each z-height
            from spammm.globals import DEBUG_PRINT_LEVEL
            if DEBUG_PRINT_LEVEL >= 2:
                print("  [compose_and_relax_total] Tip displacement diagnostics:")
                for iz, h in enumerate(heights):
                    dx_max = np.abs(tip_disp['dx'][:,:,iz]).max()
                    dy_max = np.abs(tip_disp['dy'][:,:,iz]).max()
                    print(f"    z={h:.2f}A: max|dx|={dx_max:.4f}A, max|dy|={dy_max:.4f}A")
    else:
        print("  [compose_and_relax_total] CPU scipy relaxation (legacy)")
        from scipy.ndimage import map_coordinates
        F_total_3 = F_total[..., :3]  # Extract (Fx,Fy,Fz) for CPU interpolation
        def force_func(positions):
            # -0.5 offset to match GPU corner convention (cell-center vs cell-corner)
            ix = (positions[:, 0] - origin[0]) / step - 0.5
            iy = (positions[:, 1] - origin[1]) / step - 0.5
            iz = (positions[:, 2] - origin[2]) / step - 0.5
            coords = np.vstack([ix, iy, iz])
            fx = map_coordinates(F_total_3[..., 0], coords, order=1)
            fy = map_coordinates(F_total_3[..., 1], coords, order=1)
            fz = map_coordinates(F_total_3[..., 2], coords, order=1)
            return np.stack([fx, fy, fz], axis=-1)
        FEs_relax, tip_disp = afm.pp_relax_2d(force_func, scan_xs, scan_ys, heights, mol_z=mol_z, K_LAT=K_LAT, N_RELAX=50, step=step)

    spacing = (float(scan_xs[1] - scan_xs[0]), float(scan_ys[1] - scan_ys[0]), float(heights[1] - heights[0]))
    df = afm.compute_df_dir(FEs_relax, spacing, osc_dir=osc_dir)
    return df, tip_disp, FEs_relax


def _afm_mirror_asym(sl, axis=0):
    """Mirror asymmetry about the peak of a 2D slice (crop), not array center."""
    a = np.asarray(sl, float)
    if a.ndim != 2:
        return float('nan')
    peak_ij = np.unravel_index(int(np.argmax(np.abs(a))), a.shape)
    r = int(min(peak_ij[0], peak_ij[1], a.shape[0] - 1 - peak_ij[0], a.shape[1] - 1 - peak_ij[1], 20))
    if r < 2:
        return 1.0
    c = a[peak_ij[0] - r:peak_ij[0] + r + 1, peak_ij[1] - r:peak_ij[1] + r + 1]
    peak = np.max(np.abs(c)) + 1e-30
    if axis == 0:
        return float(np.max(np.abs(c - c[::-1, :])) / peak)
    return float(np.max(np.abs(c - c[:, ::-1])) / peak)


def plot_afm_tip_debug(rho, rho_d, outdir, tag, step):
    """Debug tip total/delta XY/XZ/YZ (fftshift wrap). Shared CLI/GUI diagnostic."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    peak = np.unravel_index(int(np.argmax(np.abs(rho))), rho.shape)
    q = float(rho.sum() * step ** 3)
    qd = float(rho_d.sum() * step ** 3)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    def show_wrap(ax, sl, title):
        im = ax.imshow(np.fft.fftshift(sl).T, origin='lower', cmap='magma')
        ax.set_title(title)
        plt.colorbar(im, ax=ax, fraction=0.046)

    show_wrap(axes[0, 0], rho[:, :, 0], f'{tag} total XY@z=0 (fftshift)')
    show_wrap(axes[0, 1], rho[:, 0, :], f'{tag} total XZ@y=0')
    show_wrap(axes[0, 2], rho[0, :, :], f'{tag} total YZ@x=0')
    show_wrap(axes[1, 0], rho_d[:, :, 0], f'{tag} delta XY@z=0')
    show_wrap(axes[1, 1], rho_d[:, 0, :], f'{tag} delta XZ@y=0')
    show_wrap(axes[1, 2], rho_d[0, :, :], f'{tag} delta YZ@x=0')
    mx = _afm_mirror_asym(np.fft.fftshift(rho[:, :, 0]), 0)
    my = _afm_mirror_asym(np.fft.fftshift(rho[:, :, 0]), 1)
    n = np.asarray(rho.shape, int).ravel()[:3]
    fig.suptitle(
        f'Tip {tag}: peak={peak} q={q:.3f} Δq={qd:.4f}  XY mX={mx:.2e} mY={my:.2e}\n'
        f'dstep={step:.3f}Å  ngrid={n[0]}×{n[1]}×{n[2]}',
        fontsize=10)
    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f'tip_{tag}.png')
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f'REVIEW: {path}')
    return {'peak': peak, 'q': q, 'dq': qd, 'mirrorX': mx, 'mirrorY': my, 'path': path}


def plot_afm_fdbm_stages(fields, origin, step, atomPos, outdir, tag, z_above=2.5):
    """Stage XY/XZ debug strip (ρ, Pauli, ES, vdW, E_tot, Fz). Shared CLI diagnostic."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    mol_z = float(atomPos[:, 2].max())
    nz = next(iter(fields.values())).shape[2]
    z_coords = origin[2] + np.arange(nz) * step
    iz = int(np.clip(np.argmin(np.abs(z_coords - (mol_z + z_above))), 0, nz - 1))
    names = ['rho_scf', 'E_pauli', 'E_ES', 'E_vdw', 'E_total', 'Fz']
    fig, axes = plt.subplots(2, len(names), figsize=(3.2 * len(names), 6.5))
    for col, name in enumerate(names):
        data = fields[name]
        xy = data[:, :, iz]
        xz = data[:, data.shape[1] // 2, :]
        for row, (sl, lab) in enumerate([(xy, f'XY z={z_coords[iz] - mol_z:.1f}Å'), (xz, 'XZ mid-y')]):
            ax = axes[row, col]
            vmax = np.percentile(np.abs(sl), 99) or 1e-30
            cmap = 'magma' if name.startswith('rho') or name == 'E_pauli' else 'seismic'
            if name == 'E_vdw':
                im = ax.imshow(sl.T, origin='lower', cmap='viridis')
            else:
                im = ax.imshow(sl.T, origin='lower', cmap=cmap, vmin=-vmax, vmax=vmax)
            ax.set_title(f'{name}\n{lab}', fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
            plt.colorbar(im, ax=ax, fraction=0.046)
            if row == 0:
                ax.text(0.02, 0.98, f'mX={_afm_mirror_asym(sl, 0):.2e}', transform=ax.transAxes,
                        va='top', fontsize=7, color='w',
                        bbox=dict(boxstyle='round', fc='k', alpha=0.4))
    shape = next(iter(fields.values())).shape
    n = np.asarray(shape, int).ravel()[:3]
    o = np.asarray(origin, float).ravel()
    fig.suptitle(
        f'Stages tip_mode={tag}  (iz={iz})\n'
        f'dstep={step:.3f}Å  ngrid={n[0]}×{n[1]}×{n[2]}  origin=({o[0]:.2f},{o[1]:.2f},{o[2]:.2f})',
        fontsize=10)
    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f'stage_{tag}.png')
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f'REVIEW: {path}')
    return path


# ═══════════════════════════════════════════════════════════════════════════════
# Shared scan/result contract — Unify_Morse_FDBM_Pipeline (Agent_1 Wave 1)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ScanSpec:
    """Frozen scan/grid contract shared by FDBM, Morse+Q, and contact 2.5D backends.

    All backends receive the same ScanSpec and return a ScanResult via
    ``shared_postprocess``. Fields are frozen once the Wave 1 handoff is accepted
    (see doc/Tasks/Unify_Morse_FDBM_Pipeline.md § Orchestration Contract).
    """
    scan_xs: np.ndarray        # (nx,) x scan axis [Å, world coords]
    scan_ys: np.ndarray        # (ny,) y scan axis [Å, world coords]
    h_df: np.ndarray           # (nz_df,) df display heights [Å]
    h_Fz: np.ndarray           # (nz_Fz,) Fz extraction heights [Å]
    h_scan: np.ndarray         # (nz_scan,) dense z-approach stack [Å]
    amplitude: float           # oscillation amplitude [Å, peak]
    osc_dir: tuple             # (3,) oscillation direction (need not be unit)
    K_LAT: float               # lateral stiffness [eV/Å²]
    K_RAD: float               # radial bond stiffness [eV/Å²]
    bond_length: float         # PP bond length [Å]
    scan_margin: float = 2.0   # xy margin around molecule bbox [Å]


@dataclass
class ScanResult:
    """Backend-independent scan result, produced by ``shared_postprocess``.

    Mirrors the dict returned by ``run_fdbm_pp_from_density`` so existing
    plotters (``plot_afm_variant_height_strip``) consume it with minimal glue.
    """
    df: np.ndarray             # (nx, ny, nz_df) frequency shift
    Fz: np.ndarray             # (nx, ny, nz_Fz) vertical force
    heights: np.ndarray        # (nz_df,) df heights
    heights_Fz: np.ndarray     # (nz_Fz,) Fz heights
    scan_xs: np.ndarray        # (nx,)
    scan_ys: np.ndarray        # (ny,)
    amp_align: bool            # whether h_Fz was amp-aligned
    FEs: np.ndarray            # (nx, ny, nz_scan, 4) force volume
    tip_disp: dict             # {'dx','dy','dz'} each (nx,ny,nz_scan)
    E_diss: np.ndarray         # (nx, ny, nz_df) dissipation per cycle [eV]
    backend_name: str = 'unknown'  # 'fdbm'|'morse'|'contact'
    fft_path: str = 'none'     # 'GPU'|'CPU'|'none'

    def __getitem__(self, key):
        """Dict-style access for backward compat with plot_afm_variant_height_strip
        and existing CLI code that does ``variant['df']`` / ``variant['Fz']``.
        Falls back to dynamic attributes attached by backends (e.g. df_z_slice_rms)."""
        return getattr(self, key)

    def __contains__(self, key):
        """Dict-style ``in`` for backward compat (``'df' in variant``)."""
        return hasattr(self, key)

    def get(self, key, default=None):
        """Dict-style .get() for backward compat."""
        return getattr(self, key, default)


def shared_postprocess(FEs_full, scan_spec, *, FEs_bwd=None, tip_disp=None,
                       df_precomputed=None, backend_name='unknown', fft_path='none'):
    """Backend-agnostic df / Fz / E_diss extraction from a relaxed force volume.

    Replicates the postprocessing in ``run_fdbm_pp_from_density`` (AFM_utils.py
    :3437-3478) so FDBM, Morse+Q, and contact 2.5D share one df/Fz/dissipation
    path. The backend is responsible for any lateral amplitude padding/cropping
    — ``FEs_full`` must already be the final ``(nx, ny, nz_scan, 4)`` volume over
    ``scan_spec.scan_xs × scan_spec.scan_ys × scan_spec.h_scan``.

    Args:
        FEs_full: (nx, ny, nz_scan, 4) relaxed force volume (Fx, Fy, Fz, E)
        scan_spec: ScanSpec (h_df, h_Fz, h_scan, amplitude, osc_dir)
        FEs_bwd: optional (nx, ny, nz_scan, 4) backward stroke for E_diss;
                 None → E_diss is zeros
        tip_disp: optional {'dx','dy','dz'} dict; None → zeros
        df_precomputed: optional (nx, ny, nz_scan) or flat df volume already computed
                 (e.g. on GPU by AFMulator.compute_df_amp_z_gpu) — skips host df
        backend_name: 'fdbm' | 'morse' | 'contact'
        fft_path: 'GPU' | 'CPU' | 'none'
    Returns:
        ScanResult
    """
    FEs_full = np.asarray(FEs_full, dtype=np.float32)
    nx, ny, nz_scan = FEs_full.shape[:3]
    sx = float(scan_spec.scan_xs[1] - scan_spec.scan_xs[0]) if len(scan_spec.scan_xs) > 1 else 0.0
    sy = float(scan_spec.scan_ys[1] - scan_spec.scan_ys[0]) if len(scan_spec.scan_ys) > 1 else 0.0
    sz = float(scan_spec.h_scan[1] - scan_spec.h_scan[0]) if len(scan_spec.h_scan) > 1 else 0.0
    spacing = (sx, sy, sz)
    osc_n = np.asarray(scan_spec.osc_dir, dtype=np.float64)
    osc_n = osc_n / np.linalg.norm(osc_n)
    if df_precomputed is not None:
        df_full = np.asarray(df_precomputed, dtype=np.float32).reshape(nx, ny, nz_scan)
    else:
        df_full = afm.compute_df_amp_dir(FEs_full, spacing, osc_dir=osc_n, amp=float(scan_spec.amplitude))
    idx_df = [int(np.argmin(np.abs(scan_spec.h_scan - h))) for h in scan_spec.h_df]
    idx_Fz = [int(np.argmin(np.abs(scan_spec.h_scan - h))) for h in scan_spec.h_Fz]
    Fz = FEs_full[..., 2][:, :, idx_Fz]
    df = df_full[:, :, idx_df]
    if FEs_bwd is not None:
        E_diss = afm.compute_dissipation(FEs_full, FEs_bwd, scan_spec.h_scan, scan_spec.h_df,
                                         float(scan_spec.amplitude), osc_dir=osc_n)
    else:
        E_diss = np.zeros((nx, ny, len(scan_spec.h_df)), dtype=np.float32)
    if tip_disp is None:
        tip_disp = {'dx': np.zeros((nx, ny, nz_scan), dtype=np.float32),
                    'dy': np.zeros((nx, ny, nz_scan), dtype=np.float32),
                    'dz': np.zeros((nx, ny, nz_scan), dtype=np.float32)}
    amp_align = bool(abs(float(osc_n[2])) > 1e-12)
    return ScanResult(
        df=df, Fz=Fz, heights=np.asarray(scan_spec.h_df, dtype=np.float32),
        heights_Fz=np.asarray(scan_spec.h_Fz, dtype=np.float32),
        scan_xs=np.asarray(scan_spec.scan_xs, dtype=np.float32),
        scan_ys=np.asarray(scan_spec.scan_ys, dtype=np.float32),
        amp_align=amp_align, FEs=FEs_full, tip_disp=tip_disp, E_diss=E_diss,
        backend_name=backend_name, fft_path=fft_path,
    )


def run_fdbm_pp_from_density(tag, rho_scf, atomPos, atomTypes, origin, step, ngrid,
                             A, beta, tip_mode, outdir, *,
                             rho_diff=None, V_ES=None,
                             basis='3ob-3-1', margin=4.0,
                             h_min=3.7, h_max=4.7, h_step=0.1, amp=1.0, amp_align=True,
                             K_LAT_Nm=0.5, K_RAD=20.0, bond_length=3.0, scan_margin=2.0,
                             plots=None, df_cmap='gray', cmap='seismic', stage_height=4.2,
                             use_fast_s3=True, C6_CO=30.0,
                             osc_dir=(0., 0., 1.), base_pos=(0., 0., 0.),
                             bend=(0.0, 0.0), need_ediss=True):
    """Shared CLI/GUI FDBM Stage3–4 from precomputed ρ (FAST_S3 by default).

    Product path (default ``use_fast_s3=True``): ``stage3_fdbm_fields_fast`` + FIRE ``scan_fdbm``
    + ``compute_df_amp`` — same physics as ModularPipeline / GUI. Requires ``rho_diff`` for ES.

    Dual-basis: pass prolonged ``rho_scf`` for Pauli and **stock** ``rho_diff`` for ES.

    ``plots``: set/list of {'tip','stage','df','fz'} — optional diagnostic PNGs (SSOT helpers).
    Returns ``ScanResult`` (shared contract) with diagnostic extras attached as dynamic
    attributes (``df_z_slice_rms``, ``stage_path``, ``tip``, ``A``, ``beta``, ``tag``,
    ``path``, ``atomPos``, ``origin``, ``step``, ``h_scan``, ``osc_dir``) for CLI/GUI compat.
    """
    import warnings
    warnings.warn("run_fdbm_pp_from_density: staged host-density orchestration is DEPRECATED — "
                  "use spammm.SPM.FDBMPipeline.FDBMPipeline (device-resident; CLI default "
                  "--pipeline gpu). Kept for debugging/back-compat/parity.", DeprecationWarning,
                  stacklevel=2)
    rho_scf = np.asarray(rho_scf, dtype=np.float32)
    atomPos = np.asarray(atomPos, dtype=np.float64)
    atomTypes = np.asarray(atomTypes, dtype=np.int32)
    origin = np.asarray(origin, dtype=np.float64).ravel()[:3]
    step = float(step)
    ngrid = tuple(int(x) for x in ngrid[:3])
    plots = set(plots or ())
    os.makedirs(outdir, exist_ok=True)
    sub = os.path.join(outdir, tag)
    os.makedirs(sub, exist_ok=True)
    print(f"\n=== {tag}  A={A:.3f} β={beta:.4f}  tip={tip_mode}  grid={ngrid}  "
          f"path={'FAST_S3' if use_fast_s3 else 'LEGACY'} ===")

    tip_tot, tip_del = get_tip_densities(
        tip_mode=tip_mode, target_shape=ngrid, step=step, margin=margin,
        basis=basis, output_dir=sub, backend='dftb', pad_mode='cpu',
    )
    tip_info = plot_afm_tip_debug(tip_tot, tip_del, outdir, tag, step) if 'tip' in plots else {
        'peak': None, 'q': float(tip_tot.sum() * step ** 3),
        'dq': float(tip_del.sum() * step ** 3), 'mirrorX': None, 'mirrorY': None, 'path': None,
    }

    afmulator = afm.AFMulator(use_morse=False, nloc=32, use_fire=True)
    if use_fast_s3:
        if rho_diff is None:
            raise ValueError("run_fdbm_pp_from_density(use_fast_s3=True) requires rho_diff for fused ES")
        rho_diff = np.asarray(rho_diff, dtype=np.float32)
        # Ensure GPU FFT path (FAST_S3 disabled when SPAMMM_AFM_CPU_FFT=1)
        os.environ.pop('SPAMMM_AFM_CPU_FFT', None)
        afm.AFM_CPU_FFT = 0
        afm.AFM_FAST_S3 = 1
        need_E = 'stage' in plots
        _V, E_pauli, E_ES, E_vdw, F_total = afm.stage3_fdbm_fields_fast(
            afmulator, rho_scf, rho_diff, tip_tot, tip_del,
            origin, step, ngrid, atomPos, atomTypes, float(A), float(beta), C6_CO=float(C6_CO),
            tip_already_rolled=True, download_fields=need_E,
        )
        afmulator.queue.finish()
        reuse_grid = True
    else:
        # Legacy host FFT path (parity / --cpu-fft) — DEPRECATED, several× slower and much
        # heavier on RAM (complex128 workspaces). Use the fused GPU FAST_S3 path above.
        import warnings
        warnings.warn("run_fdbm_pp_from_density(use_fast_s3=False): legacy CPU-FFT path is DEPRECATED "
                      "(parity backup only); use the fused GPU FAST_S3 path.", DeprecationWarning)
        os.environ['SPAMMM_AFM_CPU_FFT'] = '1'
        afm.AFM_CPU_FFT = 1
        if V_ES is None:
            if rho_diff is None:
                raise ValueError("legacy path needs V_ES or rho_diff")
            V_ES = afm.fft_poisson(np.asarray(rho_diff, dtype=np.float32), step)
        overlap = afm.compute_pauli_overlap(rho_scf, tip_tot, step, tip_rolled=True)
        E_pauli = afm.scale_pauli_field(overlap, step, A, beta, return_grads=False)
        E_ES = afm.compute_es_conv_field(V_ES, tip_del, step, tip_rolled=True, return_grads=False)
        E_vdw = afm.compute_dispersion_grid(
            atomPos, atomTypes, origin, step, ngrid, C6_CO=C6_CO, return_grads=False, afmulator=afmulator)
        E_total = E_pauli + E_ES + E_vdw
        F_total = afmulator.compute_gradient_cl(E_total, step, bAlloc=True)
        afmulator.queue.finish()
        afmulator.setup_fdbm_grid(F_total, origin, step)
        reuse_grid = True

    stage_path = None
    if 'stage' in plots:
        E_total = E_pauli + E_ES + E_vdw
        fields = {
            'rho_scf': rho_scf, 'E_pauli': E_pauli, 'E_ES': E_ES, 'E_vdw': E_vdw,
            'E_total': E_total, 'Fz': -F_total[..., 2],
        }
        stage_path = plot_afm_fdbm_stages(fields, origin, step, atomPos, outdir, tag, z_above=float(stage_height))

    h_df, h_Fz, h_scan = afm_df_height_stacks(h_min, h_max, h_step, amp=amp, amp_align=amp_align, osc_dir=osc_dir)
    # The scan grid and stack stay (x,y,z) for every oscillation direction.
    osc_n = np.asarray(osc_dir, dtype=np.float64)
    osc_norm = float(np.linalg.norm(osc_n))
    if not np.isfinite(osc_norm) or osc_norm <= 0.0:
        raise ValueError(f"osc_dir must be a finite non-zero vector, got {osc_dir!r}")
    osc_n /= osc_norm
    scan_xs = np.arange(float(atomPos[:, 0].min() - scan_margin),
                        float(atomPos[:, 0].max() + scan_margin), step, dtype=np.float32)
    scan_ys = np.arange(float(atomPos[:, 1].min() - scan_margin),
                        float(atomPos[:, 1].max() + scan_margin), step, dtype=np.float32)
    # Sample the complete finite-amplitude path, then crop back to the requested XY image.
    # This is the lateral analogue of h_scan padding for vertical oscillation.
    pad_x = int(np.ceil(abs(float(amp)*osc_n[0])/step - 1e-12))
    pad_y = int(np.ceil(abs(float(amp)*osc_n[1])/step - 1e-12))
    base = np.asarray(base_pos, dtype=np.float64)
    if base.shape != (3,) or not np.isfinite(base).all():
        raise ValueError(f"base_pos must contain three finite coordinates, got {base_pos!r}")
    required_margin_xy = np.array([scan_margin + pad_x*step + abs(float(base[0])), scan_margin + pad_y*step + abs(float(base[1]))])
    if np.any(required_margin_xy > float(margin) + 1e-9):
        raise ValueError(f"lateral amplitude leaves the force-field grid: required xy margins={required_margin_xy} Å exceed density margin={margin} Å")
    scan_xs_full = (float(scan_xs[0]) + (np.arange(len(scan_xs) + 2*pad_x, dtype=np.float64) - pad_x)*step).astype(np.float32)
    scan_ys_full = (float(scan_ys[0]) + (np.arange(len(scan_ys) + 2*pad_y, dtype=np.float64) - pad_y)*step).astype(np.float32)
    mol_z = float(atomPos[:, 2].max())
    K_LAT = afm.stiffness_Nm_to_eVA2(float(K_LAT_Nm))
    print(f"  K_LAT={K_LAT_Nm:.3f} N/m → {K_LAT:.4f} eV/Å²  K_RAD={K_RAD}  L={bond_length} Å")
    print(f"  df h=[{float(h_df[0]):.2f},{float(h_df[-1]):.2f}]  "
          f"Fz h=[{float(h_Fz[0]):.2f},{float(h_Fz[-1]):.2f}]  "
          f"z-scan=[{float(h_scan[0]):.2f},{float(h_scan[-1]):.2f}] amp={amp} align={amp_align} "
          f"osc_n=({osc_n[0]:.3f},{osc_n[1]:.3f},{osc_n[2]:.3f})")

    if not reuse_grid:
        afmulator.setup_fdbm_grid(F_total, origin, step)
    bend = (float(bend[0]), float(bend[1]))
    dpos0 = (bend[0], bend[1], -float(bond_length), float(bond_length))
    print(f"  dpos0=({dpos0[0]:+.3f},{dpos0[1]:+.3f},{dpos0[2]:+.3f},{dpos0[3]:.3f})  sphere radius L=dpos0.w")
    FEs_full, tip_disp_full = afmulator.scan_fdbm(
        scan_xs_full, scan_ys_full, h_scan, mol_z=mol_z,
        K_LAT=K_LAT, K_RAD=float(K_RAD), bond_length=float(bond_length),
        dpos0=dpos0,
        ppm_mode=True, use_fire=True,
        osc_dir=osc_dir, base_pos=base_pos,
    )
    afmulator.queue.finish()
    FEs_bwd_full = None
    if need_ediss:
        FEs_bwd_full, _ = afmulator.scan_fdbm(
            scan_xs_full, scan_ys_full, h_scan, mol_z=mol_z,
            K_LAT=K_LAT, K_RAD=float(K_RAD), bond_length=float(bond_length),
            dpos0=dpos0,
            ppm_mode=True, use_fire=True,
            osc_dir=osc_dir, base_pos=base_pos,
            reverse=True,
        )
        afmulator.queue.finish()
    spacing = (float(scan_xs_full[1] - scan_xs_full[0]), float(scan_ys_full[1] - scan_ys_full[0]), float(h_scan[1] - h_scan[0]))
    df_full = afm.compute_df_amp_dir(FEs_full, spacing, osc_dir=osc_n, amp=float(amp))
    idx_df = [int(np.argmin(np.abs(h_scan - h))) for h in h_df]
    idx_Fz = [int(np.argmin(np.abs(h_scan - h))) for h in h_Fz]
    sx = slice(pad_x, pad_x + len(scan_xs))
    sy = slice(pad_y, pad_y + len(scan_ys))
    FEs = FEs_full[sx, sy]
    tip_disp = {key: val[sx, sy] for key, val in tip_disp_full.items()}
    Fz = FEs[..., 2][:, :, idx_Fz]
    df = df_full[sx, sy][:, :, idx_df]
    heights = h_df
    x_ext = [float(scan_xs[0]), float(scan_xs[-1])]
    y_ext = [float(scan_ys[0]), float(scan_ys[-1])]
    if 'df' in plots:
        plot_grid_Fz(df, heights, f'df n=({osc_n[0]:.2f},{osc_n[1]:.2f},{osc_n[2]:.2f}) {tag} A={A:.2f} β={beta:.3f}', f'df_{tag}.png',
                     x_ext=x_ext, y_ext=y_ext, save_dir=outdir, cmap=df_cmap)
    if 'fz' in plots:
        plot_grid_Fz(Fz, h_Fz, f'Fz {tag} A={A:.2f} β={beta:.3f}', f'Fz_{tag}.png',
                     x_ext=x_ext, y_ext=y_ext, save_dir=outdir, cmap=cmap)
    # Energy dissipation from forward/backward hysteresis
    ih = len(heights) // 2
    if FEs_bwd_full is None:
        E_diss = np.zeros((len(scan_xs), len(scan_ys), len(h_df)), dtype=np.float32)
    else:
        E_diss_full = afm.compute_dissipation(FEs_full, FEs_bwd_full, h_scan, h_df, amp=float(amp), osc_dir=osc_n)
        E_diss = E_diss_full[sx, sy]
    if 'ediss' in plots:
        plot_grid_Fz(E_diss, heights, f'E_diss {tag} A={A:.2f} β={beta:.3f} amp={amp:.2f}', f'Ediss_{tag}.png',
                     x_ext=x_ext, y_ext=y_ext, save_dir=outdir, cmap='hot', symmetric=False)
    print(f"  E_diss @h={heights[ih]:.2f}: [{E_diss.min():.3e},{E_diss.max():.3e}] eV/cycle")
    df_lo, df_hi = df[:, :, 0], df[:, :, -1]
    df_slice_rms = float(np.sqrt(np.mean((df_hi - df_lo)**2)))
    df_slice_scale = max(float(np.sqrt(np.mean(df_lo**2))), float(np.sqrt(np.mean(df_hi**2))), 1e-30)
    df_slice_corr = float(np.corrcoef(df_lo.ravel(), df_hi.ravel())[0, 1]) if np.std(df_lo) > 0.0 and np.std(df_hi) > 0.0 else np.nan
    print(f"  df @h={heights[ih]:.2f} / Fz @h={float(h_Fz[ih]):.2f}: "
          f"df=[{df.min():.3e},{df.max():.3e}] Fz=[{Fz.min():.3e},{Fz.max():.3e}]")
    print(f"  df z-slice first→last: RMSΔ={df_slice_rms:.3e} relative={df_slice_rms/df_slice_scale:.3f} corr={df_slice_corr:.6f}")
    # Build shared ScanSpec/ScanResult contract (Unify_Morse_FDBM_Pipeline Wave 2)
    scan_spec = ScanSpec(
        scan_xs=scan_xs, scan_ys=scan_ys, h_df=h_df, h_Fz=h_Fz, h_scan=h_scan,
        amplitude=float(amp), osc_dir=tuple(osc_dir),
        K_LAT=K_LAT, K_RAD=float(K_RAD), bond_length=float(bond_length),
        scan_margin=float(scan_margin),
    )
    result = ScanResult(
        df=df, Fz=Fz, heights=heights, heights_Fz=h_Fz,
        scan_xs=scan_xs, scan_ys=scan_ys,
        amp_align=bool(amp_align and abs(float(osc_n[2])) > 1e-12),
        FEs=FEs, tip_disp=tip_disp, E_diss=E_diss,
        backend_name='fdbm', fft_path='GPU' if use_fast_s3 else 'CPU',
    )
    # Diagnostic extras (not part of frozen contract; attached for CLI/GUI backward compat)
    result.tip = tip_info
    result.stage_path = stage_path
    result.atomPos = atomPos
    result.origin = origin
    result.step = step
    result.A = A
    result.beta = beta
    result.tag = tag
    result.h_scan = h_scan
    result.osc_dir = osc_n.copy()
    result.df_z_slice_rms = df_slice_rms
    result.df_z_slice_relative = df_slice_rms / df_slice_scale
    result.df_z_slice_corr = df_slice_corr
    result.path = 'FAST_S3' if use_fast_s3 else 'LEGACY'
    return result


# ── Fukui panel: cube | prolonged | stock (product CLI + gallery) ─────────────
# USER 2026-07-24: flat geometries; cubes under FUKUI_CUBE_ROOTS
# USER 2026-07-27: H-bonded dimers under …/Fukui_AFM/new
FUKUI_CUBE_ROOTS = [
    '/home/prokop/SIMULATIONS/Fukui_AFM/new',
    '/home/prokop/SIMULATIONS/Fukui_AFM/pyscf_fukui_cluster',
]
FUKUI_CUBE_ROOT = FUKUI_CUBE_ROOTS[0]
_FUKUI_NEW = '/home/prokop/SIMULATIONS/Fukui_AFM/new'
FUKUI_PANEL = [
    ('adenine-uracil', f'{_FUKUI_NEW}/adenine-uracil_PBE_def2-SVP/adenine-uracil_opt.xyz'),
    ('adenine-uracil-iso', f'{_FUKUI_NEW}/adenine-uracil-iso_PBE_def2-SVP/adenine-uracil-iso_opt.xyz'),
    ('azaindol_dimer', f'{_FUKUI_NEW}/azaindol_dimer_PBE_def2-SVP/azaindol_dimer_opt.xyz'),
    ('azaindol_isodimer', f'{_FUKUI_NEW}/azaindol_isodimer_PBE_def2-SVP/azaindol_isodimer_opt.xyz'),
    ('benzoicacid_dimer', 'data/xyz/benzoicacid_dimer.xyz'),
    ('benzoicamid_dimer', 'data/xyz/benzoicamid_dimer.xyz'),
    ('pentacene', 'data/xyz/pentacene.xyz'),
    ('PTCDA', 'data/xyz/PTCDA.xyz'),
    ('phtalo_1-dftb-relax', 'data/xyz/phtalo_1.xyz'),
    ('phtalo_2-dftb-relax', 'data/xyz/phtalo_2.xyz'),
]


def fukui_cube_dir(mol):
    """First root with ``rho_N.cube`` for ``<mol>_PBE_def2-SVP``, else preferred path."""
    tag = f'{mol}_PBE_def2-SVP'
    for root in FUKUI_CUBE_ROOTS:
        d = os.path.join(root, tag)
        if os.path.isfile(os.path.join(d, 'rho_N.cube')):
            return d
    return os.path.join(FUKUI_CUBE_ROOTS[0], tag)


def run_fukui_one(mol, xyz_rel, outdir_root, *,
                  step=0.15, margin=4.0, z_vac=6.0, basis='3ob-3-1', tip_mode='co',
                  h_min=3.7, h_max=4.7, h_step=0.1, amp=1.0, amp_align=True,
                  K_LAT=0.5, K_RAD=20.0, bond_length=3.0, scan_margin=2.0, height=4.2,
                  cmap='seismic', df_cmap='gray', use_fast_s3=True, plots=None,
                  repo_root=None):
    """One molecule: DFT-cube FDBM + DFTB stock + prolonged (dual ES). FAST_S3 by default.

    Shared by ``run_spm.py panel-fukui`` and visual demos — not a test-only helper.
    """
    from spammm.config_utils import get_dftb_basis_path
    from spammm.quantum.DFTB.DFTBplusParser import (
        parse_wfc_hsd, convert_wfc_to_species_list_ang, make_slater_tail_species_list,
    )
    import spammm.atomicUtils as au

    if repo_root is None:
        repo_root = os.path.realpath(os.path.join(os.path.dirname(__file__), '..', '..'))
    cube_dir = fukui_cube_dir(mol)
    xyz = xyz_rel if os.path.isabs(xyz_rel) else os.path.join(repo_root, xyz_rel)
    outdir = os.path.join(outdir_root, mol)
    os.makedirs(outdir, exist_ok=True)
    plots = set(plots or ())

    ELEM_Z = {'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'P': 15, 'S': 16, 'Cl': 17, 'Br': 35, 'I': 53}
    pos, _, names, _, _ = au.load_xyz(xyz)
    atomPos_xyz = np.array(pos, dtype=np.float64)
    enames = list(names)
    atomTypes_xyz = np.array([ELEM_Z[e] for e in enames], dtype=np.int32)

    lines = [
        f'Fukui FDBM panel: {mol}',
        f'cube_dir={cube_dir}',
        f'xyz={xyz}',
        f'step={step}  tip={tip_mode}  basis={basis}  Stage3={"FAST_S3" if use_fast_s3 else "LEGACY"}',
        'variants: cube (pySCF ρ_N) | stock 3ob | prolonged Slater-tail (Pauli only; ES=stock)',
        '',
    ]
    print(f'\n######## {mol} ########')

    rho_cube_path = os.path.join(cube_dir, 'rho_N.cube')
    has_cube = os.path.isfile(rho_cube_path)
    if has_cube:
        d_cube = get_density_from_cube(rho_cube_path, use_esp_cube=False, verbosity=0)
        atomPos = np.asarray(d_cube['atomPos'], dtype=np.float64)
        atomZ = np.asarray(d_cube['atomZ'], dtype=np.float64)
        atomTypes = np.array([int(round(z)) for z in atomZ], dtype=np.int32)
        if len(atomPos) != len(atomPos_xyz):
            print(f'  WARNING: cube natom={len(atomPos)} != xyz {len(atomPos_xyz)}; using cube')
    else:
        print(f'  WARNING: no rho_N.cube under {cube_dir} — DFTB stock+prolonged only')
        lines.append(f'WARNING: missing {rho_cube_path} — skipped DFT cube variant')
        atomPos = atomPos_xyz
        atomTypes = atomTypes_xyz
        atomZ = atomTypes.astype(np.float64)
        d_cube = None

    grid_spec, origin, ngrid, step = make_fdbm_grid_com_zsym(atomPos, step, margin, z_vac=float(z_vac))
    nx, ny, nz = [int(x) for x in ngrid]
    lines.append(f'grid={nx}x{ny}x{nz} step={step} origin={origin}')
    dV = float(step) ** 3

    rho_cube_g = rho_diff_cube = V_ES_cube = None
    if has_cube:
        lines.append('cube ES: clamp→compact_NA + GridsOCL.project')
        cube_prep = allelectron_cube_to_fdbm_grid(
            d_cube['rho_scf'], d_cube['origin'], d_cube['step'], atomPos, atomZ,
            origin, step, ngrid, rc_na=0.6, R_sphere=0.6, verbosity=0)
        rho_cube_g = cube_prep['rho_scf']
        rho_diff_cube = cube_prep['rho_diff']
        V_ES_cube = None if use_fast_s3 else afm.fft_poisson_cpu(rho_diff_cube, step)
        lines.append(
            f'cube q_scf={float(rho_cube_g.sum()*dV):.2f} q_diff={cube_prep["q_diff"]:.3e} '
            f'p_diff={cube_prep["p_diff"]}')
    else:
        lines.append('cube ES: SKIPPED (no rho_N.cube)')

    basis_hsd = get_dftb_basis_path(basis)
    print(f'\n[{mol}] DFTB stock {basis}...')
    res_stock = get_density_from_dftb_dense(
        atomPos, atomTypes, basis_hsd, os.path.join(outdir, 'dftb_work_stock'),
        grid_spec=grid_spec, step=step, verbosity=0)
    rho_stock = res_stock['rho_scf']
    rho_diff_stock = res_stock['rho_diff']
    V_ES = res_stock['V_ES']
    dens_dir = os.path.join(repo_root, 'debug', 'densities')
    os.makedirs(dens_dir, exist_ok=True)
    np.save(os.path.join(dens_dir, f'rho_{mol}_dftb_3ob.npy'), rho_stock)
    np.savez(os.path.join(dens_dir, f'rho_{mol}_dftb_3ob.meta.npz'),
             origin=origin, ngrid=ngrid, step=step,
             atom_pos=atomPos, atom_names=np.array(enames[:len(atomPos)] if len(enames) >= len(atomPos) else enames))
    lines.append(f'stock q_scf={float(rho_stock.sum()*dV):.2f}')

    basis_data = parse_wfc_hsd(basis_hsd)
    basis_ang = convert_wfc_to_species_list_ang(basis_data, resolution_bohr=0.04)
    proj_prolonged = make_slater_tail_species_list(basis_ang)
    print(f'\n[{mol}] DFTB prolonged Slater-tail (Pauli ρ)...')
    res_prol = get_density_from_dftb_dense(
        atomPos, atomTypes, basis_hsd, os.path.join(outdir, 'dftb_work_prolonged'),
        grid_spec=grid_spec, step=step, verbosity=0, projection_basis_ang=proj_prolonged)
    rho_prol = res_prol['rho_scf']
    np.save(os.path.join(dens_dir, f'rho_{mol}_dftb_3ob_prolonged.npy'), rho_prol)
    np.savez(os.path.join(dens_dir, f'rho_{mol}_dftb_3ob_prolonged.meta.npz'),
             origin=origin, ngrid=ngrid, step=step, atom_pos=atomPos)
    lines.append(f'prolonged q_scf={float(rho_prol.sum()*dV):.2f} (NOT charge-normalized; Pauli only)')

    pa = dict(afm.PAULI_FITTED_DEFAULTS.get(basis, afm.PAULI_FITTED_DEFAULTS['3ob-3-1']))
    A, beta = float(pa['A']), float(pa['beta'])
    lines.append(f'Pauli EVAL defaults ({basis}): A={A:.3f} β={beta:.4f}  '
                 f'(same for cube|stock|prolonged)')

    plot_diag = plots & {'tip', 'stage', 'df', 'fz'}
    variants = {}
    specs = []
    if has_cube:
        specs.append(('cube', rho_cube_g, rho_diff_cube, V_ES_cube))
    specs += [
        ('stock', rho_stock, rho_diff_stock, V_ES),
        ('prolonged', rho_prol, rho_diff_stock, V_ES),
    ]
    for key, rho, rho_d, Ves in specs:
        r = run_fdbm_pp_from_density(
            key, rho, atomPos, atomTypes, origin, step, ngrid, A, beta, tip_mode, outdir,
            rho_diff=rho_d, V_ES=Ves, basis=basis, margin=margin,
            h_min=h_min, h_max=h_max, h_step=h_step, amp=amp, amp_align=amp_align,
            K_LAT_Nm=K_LAT, K_RAD=K_RAD, bond_length=bond_length, scan_margin=scan_margin,
            plots=plot_diag, df_cmap=df_cmap, cmap=cmap, stage_height=height,
            use_fast_s3=use_fast_s3,
        )
        variants[key] = r
        lines.append(f'[{key}] A={A:.3f} β={beta:.4f}  df=[{r["df"].min():.3e},{r["df"].max():.3e}]')

    heights = variants['stock']['heights']           # h_df (oscillation center)
    heights_Fz = variants['stock']['heights_Fz']     # h_Fz (O center, physical z)
    row_specs = []
    if has_cube:
        row_specs.append(('df', 'cube', f'df  DFT cube\nA={A:.1f} β={beta:.2f}\namp={amp:.1f}', df_cmap))
    row_specs += [
        ('df', 'prolonged', f'df  prolonged\nA={A:.1f} β={beta:.2f}\namp={amp:.1f}', df_cmap),
        ('df', 'stock', f'df  stock 3ob\nA={A:.1f} β={beta:.2f}\namp={amp:.1f}', df_cmap),
    ]
    if has_cube:
        row_specs.append(('Fz', 'cube', 'Fz  DFT cube', cmap))
    for k, lab in (('prolonged', 'prolonged'), ('stock', 'stock 3ob')):
        row_specs.append(('Fz', k, f'Fz  {lab}', cmap))

    title = (f'{mol} FDBM {tip_mode} tip | '
             + ('DFT cube → ' if has_cube else '(no cube) ')
             + f'prolonged → stock 3ob\n'
             f'DUAL BASIS: prolonged ρ → Pauli only; ES = stock Δρ  |  z = h_Fz (O center)'
             + ('  |  PBE/def2-SVP cubes' if has_cube else '  |  DFTB-only'))
    cmp_name = 'compare_cube_stock_prolonged.png' if has_cube else 'compare_stock_prolonged.png'
    cmp = os.path.join(outdir, cmp_name)
    plot_afm_variant_height_strip(
        variants, row_specs, heights_Fz, cmp, scale='per_image', title=title,
        dpi=140, amp=None, amp_align=False, long_axis_vertical=True, tight=True)
    lines.append(f'REVIEW: {cmp}')
    per_dir = os.path.join(outdir, 'per_column_Fz')
    os.makedirs(per_dir, exist_ok=True)
    cmp_pi = os.path.join(per_dir, cmp_name)
    plot_afm_variant_height_strip(
        variants, row_specs, heights_Fz, cmp_pi, scale='per_column', title=title + ' [Fz per_column]',
        dpi=140, amp=None, amp_align=False, long_axis_vertical=True, tight=True)
    lines.append(f'REVIEW: {cmp_pi}')
    lines.append(f'height SSOT: df=[{float(heights[0]):.2f},{float(heights[-1]):.2f}] dz={h_step} '
                 f'amp={amp} amp_align={amp_align}')

    save_kw = dict(
        heights=heights, heights_Fz=heights_Fz, amp=float(amp),
        df_stock=variants['stock']['df'], Fz_stock=variants['stock']['Fz'],
        df_prolonged=variants['prolonged']['df'], Fz_prolonged=variants['prolonged']['Fz'],
        A_stock=A, beta_stock=beta, A_prolonged=A, beta_prolonged=beta,
        has_cube=has_cube, cube_dir=cube_dir, xyz=xyz,
    )
    if has_cube:
        save_kw.update(df_cube=variants['cube']['df'], Fz_cube=variants['cube']['Fz'],
                       A_cube=A, beta_cube=beta)
    np.savez(os.path.join(outdir, 'scan_cube_stock_prolonged.npz'), **save_kw)
    summary = os.path.join(outdir, 'SUMMARY.out')
    lines += ['', f'REVIEW: {summary}', f'heights={list(map(float, heights))}']
    open(summary, 'w').write('\n'.join(lines) + '\n')
    print(f'REVIEW: {summary}')
    return variants


def run_fukui_panel(outdir, *, molecules=None, use_fast_s3=True, **kwargs):
    """Run Fukui molecule panel (all or subset of ``FUKUI_PANEL`` names)."""
    mols = FUKUI_PANEL
    if molecules:
        want = set(molecules)
        mols = [(m, x) for m, x in FUKUI_PANEL if m in want]
        missing = want - {m for m, _ in mols}
        if missing:
            raise ValueError(f'Unknown molecule {missing}; choose from {[m for m, _ in FUKUI_PANEL]}')
    os.makedirs(outdir, exist_ok=True)
    panel_lines = [f'Fukui FDBM panel  outdir={outdir}  Stage3={"FAST_S3" if use_fast_s3 else "LEGACY"}', '']
    for mol, xyz in mols:
        run_fukui_one(mol, xyz, outdir, use_fast_s3=use_fast_s3, **kwargs)
        panel_lines.append(f'REVIEW: {os.path.join(outdir, mol, "compare_cube_stock_prolonged.png")}')
        panel_lines.append(f'REVIEW: {os.path.join(outdir, mol, "compare_stock_prolonged.png")}')
        panel_lines.append(f'REVIEW: {os.path.join(outdir, mol, "per_column_Fz", "compare_cube_stock_prolonged.png")}')
        panel_lines.append(f'REVIEW: {os.path.join(outdir, mol, "SUMMARY.out")}')
    panel_sum = os.path.join(outdir, 'SUMMARY.out')
    open(panel_sum, 'w').write('\n'.join(panel_lines) + '\n')
    print(f'\nREVIEW: {panel_sum}')
    print(f'REVIEW: {os.path.abspath(outdir)}/')
    return panel_sum


def replot_fukui_per_image(panel_dir, molecules=None, cmap='seismic', df_cmap='gray'):
    """Replot existing scan_*.npz strips with SSOT display defaults."""
    mols = molecules or [m for m, _ in FUKUI_PANEL]
    lines = [f'Replot SSOT display from {panel_dir}', '']
    for mol in mols:
        npz = os.path.join(panel_dir, mol, 'scan_cube_stock_prolonged.npz')
        if not os.path.isfile(npz):
            print(f'  skip {mol}: missing {npz}')
            continue
        d = np.load(npz)
        heights = d['heights']
        heights_Fz = d['heights_Fz'] if 'heights_Fz' in d else heights - float(d['amp']) if 'amp' in d else heights
        variants = {
            'cube': {'df': d['df_cube'], 'Fz': d['Fz_cube']},
            'stock': {'df': d['df_stock'], 'Fz': d['Fz_stock']},
            'prolonged': {'df': d['df_prolonged'], 'Fz': d['Fz_prolonged']},
        }
        A_c, b_c = float(d['A_cube']), float(d['beta_cube'])
        A_s, b_s = float(d['A_stock']), float(d['beta_stock'])
        A_p, b_p = float(d['A_prolonged']), float(d['beta_prolonged'])
        amp_val = float(d['amp']) if 'amp' in d else 1.0
        row_specs = [
            ('df', 'cube', f'df  DFT cube\nA={A_c:.1f} β={b_c:.2f}\namp={amp_val:.1f}', df_cmap),
            ('df', 'prolonged', f'df  prolonged\nA={A_p:.1f} β={b_p:.2f}\namp={amp_val:.1f}', df_cmap),
            ('df', 'stock', f'df  stock 3ob\nA={A_s:.1f} β={b_s:.2f}\namp={amp_val:.1f}', df_cmap),
            ('Fz', 'cube', 'Fz  DFT cube', cmap),
            ('Fz', 'prolonged', 'Fz  prolonged', cmap),
            ('Fz', 'stock', 'Fz  stock 3ob', cmap),
        ]
        title = f'{mol} FDBM CO tip | DFT cube → prolonged → stock  |  z = h_Fz (O center)'
        out_main = os.path.join(panel_dir, mol, 'compare_cube_stock_prolonged.png')
        plot_afm_variant_height_strip(
            variants, row_specs, heights_Fz, out_main, scale='per_image', title=title, dpi=140,
            long_axis_vertical=True, tight=True, amp=None, amp_align=False)
        lines.append(f'REVIEW: {out_main}')
        per_dir = os.path.join(panel_dir, mol, 'per_column_Fz')
        os.makedirs(per_dir, exist_ok=True)
        out_col = os.path.join(per_dir, 'compare_cube_stock_prolonged.png')
        plot_afm_variant_height_strip(
            variants, row_specs, heights_Fz, out_col, scale='per_column',
            title=f'{title} [Fz per_column]', dpi=140,
            long_axis_vertical=True, tight=True, amp=None, amp_align=False)
        lines.append(f'REVIEW: {out_col}')
    sum_path = os.path.join(panel_dir, 'SUMMARY_replot.out')
    open(sum_path, 'w').write('\n'.join(lines) + '\n')
    print(f'REVIEW: {sum_path}')
    return lines


def run_morse_coulomb_afm(xyz_path, outdir, *,
                          params_path=None, use_morse=True,
                          n=(150, 150, 80), margin=5.0, z_top=8.0,
                          nxy=(100, 100), nz_scan=20, dtip=-0.1,
                          slice_indices=None, save_png=True):
    """Classic Morse (or LJ) + point-charge Coulomb AFM — shared CLI/GUI backend.

    No electron density / FDBM. Uses ``AFMulator(use_morse=...)``.
    Returns dict with Fz, df, heights, paths.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    xyz_path = os.path.abspath(xyz_path)
    os.makedirs(outdir, exist_ok=True)
    if params_path is None:
        _ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
        params_path = os.path.join(_ROOT, 'data', 'ElementTypes.dat')
    params_path = os.path.abspath(params_path)

    afmulator = afm.AFMulator(use_morse=bool(use_morse))
    afmulator.load_molecule(xyz_path)
    afmulator.assign_params(params_path=params_path)
    afmulator.setup_grid(n=tuple(int(x) for x in n), margin=float(margin), z_top=float(z_top))
    afmulator.make_forcefield()

    nz_scan = int(nz_scan)
    dtip = float(dtip)
    FEs, _pts = afmulator.run_scan(nxy=tuple(int(x) for x in nxy), nz=nz_scan, dtip=dtip)
    Fz = FEs[:, :, :, 2]
    df = afm.compute_df(Fz, abs(dtip))
    mol_z = afmulator.mol_z
    z0_tip = mol_z + 5.0 + abs(float(afmulator.dpos0[2]))
    heights = z0_tip + np.arange(nz_scan) * dtip - mol_z
    pot = 'Morse' if use_morse else 'LJ'
    mol_tag = os.path.splitext(os.path.basename(xyz_path))[0]

    if slice_indices is None:
        slice_indices = [max(0, nz_scan // 4), nz_scan // 2, min(nz_scan - 1, 3 * nz_scan // 4)]
    sel = [i for i in slice_indices if 0 <= int(i) < nz_scan]
    if not sel:
        sel = [nz_scan // 2]

    # Scan axes for extent (physical coordinates, not pixel indices)
    # Reproduce run_scan auto geometry: 90% of molecule span, 5% margin
    nx_s, ny_s = int(nxy[0]), int(nxy[1])
    apos = afmulator.atoms_arr[:, :3]
    mn, mx = apos.min(axis=0), apos.max(axis=0)
    x0 = mn[0] + (mx[0] - mn[0]) * 0.05
    y0 = mn[1] + (mx[1] - mn[1]) * 0.05
    dx_scan = (mx[0] - mn[0]) * 0.9 / max(nx_s - 1, 1)
    dy_scan = (mx[1] - mn[1]) * 0.9 / max(ny_s - 1, 1)
    scan_xs = x0 + np.arange(nx_s) * dx_scan
    scan_ys = y0 + np.arange(ny_s) * dy_scan
    extent = scan_extent(scan_xs, scan_ys)

    pngs = []
    if save_png:
        for kind, data, cmap in (('Fz', Fz, 'bwr'), ('df', df, 'bwr')):
            out_png = os.path.join(outdir, f'afm_{kind}_{mol_tag}.png')
            plot_afm_height_panel(
                data, heights, iz=sel, extent=extent, label=kind, cmap=cmap,
                fname=os.path.basename(out_png), save_dir=outdir, dpi=150,
                transpose=True,
            )
            print(f'REVIEW: {out_png}')
            pngs.append(out_png)

    npz = os.path.join(outdir, f'afm_morse_{mol_tag}.npz')
    np.savez(npz, Fz=Fz, df=df, heights=heights)
    summary = os.path.join(outdir, 'SUMMARY.out')
    with open(summary, 'w') as f:
        f.write(f'AFM {pot}+Coulomb  xyz={xyz_path}\nREVIEW: {outdir}/\n')
    print(f'REVIEW: {summary}')
    return {
        'Fz': Fz, 'df': df, 'heights': heights, 'pot': pot,
        'pngs': pngs, 'npz': npz, 'summary': summary,
        'afmulator': afmulator,
    }


def _morse_atoms_from_Z(atomPos, atomTypes, params_path=None,
                        tip_R=1.452, tip_E=0.0006808, tip_alpha=-1.8):
    """Build (atoms_arr, cLJs_arr) for Morse from atomPos/atomTypes (Z) + ElementTypes.dat.

    Same combination rules as ``AFMulator.assign_params``: R0_ij = tip_R + R_sample,
    E0_ij = sqrt(tip_E * E_sample). Returns (atoms_arr (na,4), cLJs_arr (na,4)).
    """
    from ..topology.FFparams import read_element_types
    if params_path is None:
        _ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
        params_path = os.path.join(_ROOT, 'data', 'ElementTypes.dat')
    et = read_element_types(params_path)
    z_map = {int(e.iZ): e for e in et.values() if hasattr(e, 'iZ')}
    na = len(atomPos)
    atoms = np.zeros((na, 4), dtype=np.float32)
    atoms[:, :3] = np.asarray(atomPos, dtype=np.float32)
    cMs = np.zeros((na, 4), dtype=np.float32)
    for ia in range(na):
        z = int(atomTypes[ia])
        e = z_map.get(z)
        assert e is not None, f"_morse_atoms_from_Z: no ElementTypes entry for Z={z}"
        R0 = tip_R + e.RvdW
        E0 = np.sqrt(abs(tip_E * e.EvdW))
        cMs[ia] = [R0, E0, tip_alpha, 0.]
    return atoms, cMs


def run_morse_pp_afm(tag, atomPos, atomTypes, origin, step, ngrid, outdir, *,
                     scan_spec, params_path=None,
                     margin=4.0, plots=None, df_cmap='gray', cmap='seismic',
                     stage_height=4.2):
    """Morse+Q PP-AFM via the shared ScanSpec/ScanResult contract (Unify_Morse_FDBM_Pipeline).

    Builds a Morse+point-charge force field on the same grid as FDBM, then routes
    through ``scan_fdbm`` (PPM relaxStrokes + FIRE) and ``shared_postprocess`` —
    the same scan/postprocessing path as ``run_fdbm_pp_from_density``. This gives
    identical scan geometry, df amplitude convolution, and Fz extraction across
    backends, differing only in the force-field preparation.

    Args:
        tag:         label for diagnostic prints/plots
        atomPos:     (na, 3+) atom positions [Å, world coords]
        atomTypes:   (na,) atomic numbers Z
        origin:      (3,) grid origin [Å]
        step:        grid spacing [Å]
        ngrid:       (nx, ny, nz) grid dimensions
        outdir:      output directory for diagnostic PNGs
        scan_spec:   ScanSpec (scan_xs, scan_ys, h_df, h_Fz, h_scan, amplitude,
                     osc_dir, K_LAT, K_RAD, bond_length, scan_margin)
        params_path: ElementTypes.dat path (default: repo data/)
        margin:      xy margin [Å] (for validation vs scan_spec)
        plots:       set/list of {'stage','df','fz','ediss'} diagnostic PNGs
    Returns:
        ScanResult with backend_name='morse', fft_path='none'
    """
    atomPos = np.asarray(atomPos, dtype=np.float64)
    atomTypes = np.asarray(atomTypes, dtype=np.int32)
    origin = np.asarray(origin, dtype=np.float64).ravel()[:3]
    step = float(step)
    ngrid = tuple(int(x) for x in ngrid[:3])
    plots = set(plots or ())
    os.makedirs(outdir, exist_ok=True)

    print(f"\n=== {tag}  Morse+Q  grid={ngrid}  step={step} ===")

    afmulator = afm.AFMulator(use_morse=True, nloc=32, use_fire=True)
    atoms_arr, cLJs_arr = _morse_atoms_from_Z(atomPos, atomTypes, params_path=params_path)
    afmulator.atoms_arr = atoms_arr
    afmulator.cLJs_arr = cLJs_arr
    afmulator.use_morse = True

    # Grid setup: world frame (no atom shift) so scan_fdbm world coords match
    nx, ny, nz = ngrid
    L = np.array([nx * step, ny * step, nz * step], dtype=np.float32)
    afmulator.setup_grid_world(origin, L, ngrid)
    afmulator.make_forcefield()
    # Copy Morse img_FF → img_FF_fdbm so scan_fdbm (relaxStrokes) can use it
    afmulator.setup_fdbm_grid_from_img(afmulator.img_FF, ngrid, origin, step)
    afmulator.queue.finish()

    # Lateral amplitude padding (same as run_fdbm_pp_from_density)
    osc_n = np.asarray(scan_spec.osc_dir, dtype=np.float64)
    osc_n = osc_n / np.linalg.norm(osc_n)
    amp = float(scan_spec.amplitude)
    scan_xs = np.asarray(scan_spec.scan_xs, dtype=np.float32)
    scan_ys = np.asarray(scan_spec.scan_ys, dtype=np.float32)
    # Scan spacing may differ from grid step — pad/rebuild must use SCAN spacing
    dxs = float(scan_xs[1] - scan_xs[0]) if len(scan_xs) > 1 else step
    dys = float(scan_ys[1] - scan_ys[0]) if len(scan_ys) > 1 else step
    pad_x = int(np.ceil(abs(amp * osc_n[0]) / dxs - 1e-12))
    pad_y = int(np.ceil(abs(amp * osc_n[1]) / dys - 1e-12))
    scan_xs_full = (float(scan_xs[0]) + (np.arange(len(scan_xs) + 2 * pad_x, dtype=np.float64) - pad_x) * dxs).astype(np.float32)
    scan_ys_full = (float(scan_ys[0]) + (np.arange(len(scan_ys) + 2 * pad_y, dtype=np.float64) - pad_y) * dys).astype(np.float32)
    required_margin_xy = np.array([scan_spec.scan_margin + pad_x * dxs, scan_spec.scan_margin + pad_y * dys])
    if np.any(required_margin_xy > float(margin) + 1e-9):
        raise ValueError(f"lateral amplitude leaves the force-field grid: required xy margins={required_margin_xy} Å exceed margin={margin} Å")

    mol_z = float(atomPos[:, 2].max())
    h_scan = np.asarray(scan_spec.h_scan, dtype=np.float32)
    print(f"  K_LAT={scan_spec.K_LAT:.4f} eV/Å²  K_RAD={scan_spec.K_RAD}  L={scan_spec.bond_length} Å")
    print(f"  scan=({len(scan_xs)}×{len(scan_ys)})  pad=({pad_x},{pad_y})  z-scan=[{float(h_scan[0]):.2f},{float(h_scan[-1]):.2f}]")

    FEs_full, tip_disp_full = afmulator.scan_fdbm(
        scan_xs_full, scan_ys_full, h_scan, mol_z=mol_z,
        K_LAT=float(scan_spec.K_LAT), K_RAD=float(scan_spec.K_RAD),
        bond_length=float(scan_spec.bond_length),
        ppm_mode=True, use_fire=True,
        osc_dir=scan_spec.osc_dir, base_pos=(0., 0., 0.),
    )
    afmulator.queue.finish()
    FEs_bwd_full, _ = afmulator.scan_fdbm(
        scan_xs_full, scan_ys_full, h_scan, mol_z=mol_z,
        K_LAT=float(scan_spec.K_LAT), K_RAD=float(scan_spec.K_RAD),
        bond_length=float(scan_spec.bond_length),
        ppm_mode=True, use_fire=True,
        osc_dir=scan_spec.osc_dir, base_pos=(0., 0., 0.),
        reverse=True,
    )
    afmulator.queue.finish()

    # Crop to requested image
    sx = slice(pad_x, pad_x + len(scan_xs))
    sy = slice(pad_y, pad_y + len(scan_ys))
    FEs = FEs_full[sx, sy]
    FEs_bwd = FEs_bwd_full[sx, sy]
    tip_disp = {key: val[sx, sy] for key, val in tip_disp_full.items()}

    # Shared postprocessing → ScanResult
    result = shared_postprocess(FEs, scan_spec, FEs_bwd=FEs_bwd, tip_disp=tip_disp,
                                backend_name='morse', fft_path='none')

    # Diagnostic extras (same as run_fdbm_pp_from_density for CLI compat)
    result.tag = tag
    result.atomPos = atomPos
    result.origin = origin
    result.step = step
    result.h_scan = h_scan
    result.osc_dir = osc_n.copy()
    result.path = 'Morse'
    result.stage_path = None
    result.tip = {'peak': None, 'q': 0.0, 'dq': 0.0, 'mirrorX': None, 'mirrorY': None, 'path': None}
    ih = len(result.heights) // 2
    df_lo, df_hi = result.df[:, :, 0], result.df[:, :, -1]
    result.df_z_slice_rms = float(np.sqrt(np.mean((df_hi - df_lo) ** 2)))
    df_slice_scale = max(float(np.sqrt(np.mean(df_lo ** 2))), float(np.sqrt(np.mean(df_hi ** 2))), 1e-30)
    result.df_z_slice_relative = result.df_z_slice_rms / df_slice_scale
    result.df_z_slice_corr = float(np.corrcoef(df_lo.ravel(), df_hi.ravel())[0, 1]) if np.std(df_lo) > 0.0 and np.std(df_hi) > 0.0 else np.nan
    print(f"  E_diss @h={result.heights[ih]:.2f}: [{result.E_diss.min():.3e},{result.E_diss.max():.3e}] eV/cycle")
    print(f"  df @h={result.heights[ih]:.2f} / Fz @h={float(result.heights_Fz[ih]):.2f}: "
          f"df=[{result.df.min():.3e},{result.df.max():.3e}] Fz=[{result.Fz.min():.3e},{result.Fz.max():.3e}]")

    # Optional diagnostic PNGs
    x_ext = [float(scan_xs[0]), float(scan_xs[-1])]
    y_ext = [float(scan_ys[0]), float(scan_ys[-1])]
    if 'df' in plots:
        plot_grid_Fz(result.df, result.heights, f'df Morse {tag}', f'df_{tag}.png',
                     x_ext=x_ext, y_ext=y_ext, save_dir=outdir, cmap=df_cmap)
    if 'fz' in plots:
        plot_grid_Fz(result.Fz, result.heights_Fz, f'Fz Morse {tag}', f'Fz_{tag}.png',
                     x_ext=x_ext, y_ext=y_ext, save_dir=outdir, cmap=cmap)
    if 'ediss' in plots:
        plot_grid_Fz(result.E_diss, result.heights, f'E_diss Morse {tag}', f'Ediss_{tag}.png',
                     x_ext=x_ext, y_ext=y_ext, save_dir=outdir, cmap='hot', symmetric=False)
    return result


def run_contact_pp_afm(tag, atomPos, atomTypes, origin, step, ngrid, outdir, *,
                       scan_spec, params_path=None,
                       margin=2.0, plots=None, df_cmap='gray', cmap='seismic',
                       cs_margin=4.0, bspl_dx=1.0, h0_R_scale=0.75,
                       fit_z_lo=0.05, fit_z_hi=8.0, fit_dz_lo=0.1, fit_dz_hi=1.0,
                       poly_R=4.0, poly_z0=0.0,
                       n_iter=120, nz_cs=6, fit_force_weight=1.0,
                       scan_margin_cs=4.0, dx_scan=0.1):
    """Contact-surface 2.5D PP-AFM via the shared ScanSpec/ScanResult contract.

    Fits a quasi-2D separable field to the Morse+Q potential (no 3D img_FF),
    then scans with ``run_scan_contact`` (relaxStrokesTiltedContact kernel).
    Routes through ``shared_postprocess`` for df/Fz/E_diss — same path as FDBM
    and Morse. Memory-efficient: no 3D force-field image is allocated.

    Uses the SAME fit parameters as ``tests/testplot_contact_surface.py`` which
    produced good parity vs Morse+Q brute reference:
      - bspl_dx=1.0, margin=4.0, fit_z_adaptive=[0.05,8.0] with dz 0.1→1.0
      - poly_R=4.0, poly_z0=0.0, nz=6, n_iter=120, force_weight=1.0
      - h0_mode='spheres', h0_R_scale=0.75

    Args:
        tag:         label for diagnostic prints/plots
        atomPos:     (na, 3+) atom positions [Å, world coords]
        atomTypes:   (na,) atomic numbers Z
        origin:      (3,) grid origin [Å] (unused for contact — fit uses its own margin)
        step:        grid spacing [Å] (unused for contact — fit uses bspl_dx)
        ngrid:       (nx, ny, nz) grid dimensions (unused for contact)
        outdir:      output directory for diagnostic PNGs
        scan_spec:   ScanSpec (scan_xs, scan_ys, h_df, h_Fz, h_scan, amplitude,
                     osc_dir, K_LAT, K_RAD, bond_length, scan_margin)
        params_path: ElementTypes.dat path (default: repo data/)
        margin:      xy margin for scan validation [Å]
        cs_margin:   contact-surface fit margin [Å] (testplot default=4.0)
        bspl_dx:     B-spline grid spacing for contact fit [Å] (testplot default=1.0)
        h0_R_scale:  scale Morse R0 for sphere radii (must be <1)
        fit_z_lo:    fit z-range lower offset above contact [Å]
        fit_z_hi:    fit z-range upper offset above contact [Å]
        fit_dz_lo:   adaptive dz at bottom of fit range [Å]
        fit_dz_hi:   adaptive dz at top of fit range [Å]
        poly_R:      polynomial z-basis range [Å]
        poly_z0:     polynomial z-basis offset [Å]
        n_iter:      CG iterations for contact fit
        nz_cs:       number of z-basis modes in the separable fit
        fit_force_weight: weight for Fx,Fy,Fz rows in fit loss
        scan_margin_cs: scan margin for scan_bbox [Å]
        dx_scan:     scan pixel size [Å]
    Returns:
        ScanResult with backend_name='contact', fft_path='none',
        clamp_occupancy attached as dynamic attribute
    """
    from spammm.surfaces.ContactSurface import make_fit_z_planes_adaptive
    atomPos = np.asarray(atomPos, dtype=np.float64)
    atomTypes = np.asarray(atomTypes, dtype=np.int32)
    plots = set(plots or ())
    os.makedirs(outdir, exist_ok=True)

    fit_z_planes = make_fit_z_planes_adaptive(fit_z_lo, fit_z_hi, fit_dz_lo, fit_dz_hi)
    print(f"\n=== {tag}  Contact-2.5D  fit_z=[{fit_z_lo},{fit_z_hi}]  bspl_dx={bspl_dx}  margin={cs_margin} ===")

    afmulator = afm.AFMulator(use_morse=True, nloc=32, use_fire=True)
    atoms_arr, cLJs_arr = _morse_atoms_from_Z(atomPos, atomTypes, params_path=params_path)
    afmulator.atoms_arr = atoms_arr
    afmulator.cLJs_arr = cLJs_arr
    afmulator.use_morse = True
    afmulator.tipQs[:] = 0.0

    # CRITICAL: Set dpos0/stiffness from scan_spec to match scan_fdbm convention.
    # run_scan_contact uses self.dpos0/self.stiffness (not passed as args like scan_fdbm).
    # Defaults are bond_length=4.0, K_RAD=1.0 — WRONG for our scan_spec.
    bond_length = float(scan_spec.bond_length)
    K_LAT = float(scan_spec.K_LAT)
    K_RAD = float(scan_spec.K_RAD)
    afmulator.dpos0 = np.array([0., 0., -bond_length, bond_length], dtype=np.float32)
    afmulator.stiffness = np.array([-K_LAT, -K_LAT, -K_LAT, -K_RAD], dtype=np.float32)
    print(f"  dpos0={afmulator.dpos0}  stiffness={afmulator.stiffness}")

    # Fit contact surface using testplot-tested parameters (fit_z_adaptive mode, NOT s_min/s_max)
    sep = afmulator.fit_contact_surface(
        margin=cs_margin, bspl_dx=bspl_dx,
        poly_R=poly_R, poly_z0=poly_z0,
        m_start=4, nz=nz_cs,
        fit_z_adaptive=(fit_z_lo, fit_z_hi, fit_dz_lo, fit_dz_hi),
        fit_dx=bspl_dx, fit_dy=bspl_dx,
        fit_boltzmann=True, fit_boltzmann_T=None,
        fit_force_weight=fit_force_weight, n_iter=n_iter,
        brute_ref='afm', bPrint=True, allow_slow_cg=True,
        h0_mode='spheres', h0_R_scale=float(h0_R_scale),
    )
    afmulator.queue.finish()

    # Use scan_spec scan_xs/ys directly (same grid as FDBM/Morse) — NOT scan_bbox.
    # This ensures identical lateral grid and correct ScanResult.scan_xs/ys.
    scan_xs = np.asarray(scan_spec.scan_xs, dtype=np.float32)
    scan_ys = np.asarray(scan_spec.scan_ys, dtype=np.float32)
    h_scan = np.asarray(scan_spec.h_scan, dtype=np.float32)
    nx_s, ny_s, nz_s = len(scan_xs), len(scan_ys), len(h_scan)
    dx = float(scan_xs[1] - scan_xs[0]) if nx_s > 1 else float(step)
    dy = float(scan_ys[1] - scan_ys[0]) if ny_s > 1 else float(step)
    dz = float(h_scan[1] - h_scan[0]) if nz_s > 1 else 0.1
    mol_z = float(atomPos[:, 2].max())
    # Tip apex starts at highest probe height + mol_z + bond_length (same as scan_fdbm)
    z_start = mol_z + float(np.max(h_scan)) + bond_length
    scan_p0 = np.array([float(scan_xs[0]), float(scan_ys[0]), z_start], dtype=np.float32)
    scan_da = np.array([dx, 0., 0.], dtype=np.float32)
    scan_db = np.array([0., dy, 0.], dtype=np.float32)
    dtip = -abs(dz)

    print(f"  K_LAT={K_LAT:.4f} eV/Å²  K_RAD={K_RAD}  L={bond_length} Å")
    print(f"  scan=({nx_s}×{ny_s})  nz={nz_s}  z_start={z_start:.2f}  dtip={dtip:.3f}")

    FEs, pts = afmulator.run_scan_contact(
        nxy=(nx_s, ny_s), nz=nz_s, dtip=dtip,
        scan_p0=scan_p0, scan_da=scan_da, scan_db=scan_db,
    )
    afmulator.queue.finish()

    # run_scan_contact: iz=0 = highest z (first step). Flip to iz=0 = lowest z
    # (matching scan_fdbm convention used by shared_postprocess)
    FEs = FEs[:, :, ::-1, :]

    # Clamp occupancy: fraction of scan points where s = z_probe - h0 - poly_z0 < 0
    clamp_occupancy = float('nan')
    if sep.h0_samples is not None and sep.poly_z0 is not None:
        h0_samples_2d = sep.h0_samples.reshape(sep.ncy, sep.ncx)
        ix = np.clip(np.round((scan_xs - sep.x0) / sep.dx).astype(int), 0, sep.ncx - 1)
        iy = np.clip(np.round((scan_ys - sep.y0) / sep.dx).astype(int), 0, sep.ncy - 1)
        h0_at_scan = h0_samples_2d[np.ix_(iy, ix)].T  # (nx, ny)
        z_probe = mol_z + h_scan[None, None, :]  # (1, 1, nz)
        s = z_probe - h0_at_scan[:, :, None] - float(sep.poly_z0)
        clamp_occupancy = float(np.mean(s < 0))
        print(f"  clamp_occupancy={clamp_occupancy:.4f}  (s<0 fraction)")

    # No backward stroke for contact → E_diss = zeros
    result = shared_postprocess(FEs, scan_spec, FEs_bwd=None, tip_disp=None,
                                backend_name='contact', fft_path='none')

    # Diagnostic extras
    result.tag = tag
    result.atomPos = atomPos
    result.origin = origin
    result.step = step
    result.h_scan = h_scan
    osc_n = np.asarray(scan_spec.osc_dir, dtype=np.float64)
    osc_n = osc_n / np.linalg.norm(osc_n)
    result.osc_dir = osc_n.copy()
    result.path = 'Contact2.5D'
    result.stage_path = None
    result.tip = {'peak': None, 'q': 0.0, 'dq': 0.0, 'mirrorX': None, 'mirrorY': None, 'path': None}
    result.clamp_occupancy = clamp_occupancy
    result.sep = sep
    ih = len(result.heights) // 2
    df_lo, df_hi = result.df[:, :, 0], result.df[:, :, -1]
    result.df_z_slice_rms = float(np.sqrt(np.mean((df_hi - df_lo) ** 2)))
    df_slice_scale = max(float(np.sqrt(np.mean(df_lo ** 2))), float(np.sqrt(np.mean(df_hi ** 2))), 1e-30)
    result.df_z_slice_relative = result.df_z_slice_rms / df_slice_scale
    result.df_z_slice_corr = float(np.corrcoef(df_lo.ravel(), df_hi.ravel())[0, 1]) if np.std(df_lo) > 0.0 and np.std(df_hi) > 0.0 else np.nan
    print(f"  df @h={result.heights[ih]:.2f} / Fz @h={float(result.heights_Fz[ih]):.2f}: "
          f"df=[{result.df.min():.3e},{result.df.max():.3e}] Fz=[{result.Fz.min():.3e},{result.Fz.max():.3e}]")

    # Optional diagnostic PNGs
    x_ext = [float(scan_xs[0]), float(scan_xs[-1])]
    y_ext = [float(scan_ys[0]), float(scan_ys[-1])]
    if 'df' in plots:
        plot_grid_Fz(result.df, result.heights, f'df Contact {tag}', f'df_{tag}.png',
                     x_ext=x_ext, y_ext=y_ext, save_dir=outdir, cmap=df_cmap)
    if 'fz' in plots:
        plot_grid_Fz(result.Fz, result.heights_Fz, f'Fz Contact {tag}', f'Fz_{tag}.png',
                     x_ext=x_ext, y_ext=y_ext, save_dir=outdir, cmap=cmap)
    return result


def run_contact_pme_pp_afm(tag, atomPos, atomTypes, origin, step, ngrid, outdir, *,
                           scan_spec, params_path=None,
                           margin=2.0, plots=None, df_cmap='gray', cmap='seismic',
                           r_cut=6.0, h_mesh=1.0, halo_nodes=6,
                           z_above_lo=3.0, z_above_hi=8.0,
                           n_shells=300, n_endpoint=30, n_holdout=80, seed=42,
                           split_mode='paw', q_tip=0.0):
    """Contact-PME PP-AFM via the shared ScanSpec/ScanResult contract (Wave 2 host/API).

    Fits a contact_pme particle-mesh field (coarse 3D B-spline mesh + compact PIC
    cores) to the Morse+Q potential, then scans with ``run_scan_contact_pme``.
    Routes through ``shared_postprocess`` for df/Fz/E_diss — same path as FDBM,
    Morse, and contact 2.5D. Memory-efficient: no 3D force-field image is allocated.

    Does NOT rebuild scan geometry with scan_bbox() when ScanSpec is supplied —
    uses scan_spec.scan_xs/scan_ys/h_scan directly (same grid as FDBM/Morse/contact).

    Args:
        tag:         label for diagnostic prints/plots
        atomPos:     (na, 3+) atom positions [Å, world coords]
        atomTypes:   (na,) atomic numbers Z (unused for PME fit — uses cLJs from assign_params)
        origin:      (3,) grid origin [Å] (unused for contact_pme — fit derives its own bounds)
        step:        grid spacing [Å] (unused for contact_pme — fit uses h_mesh)
        ngrid:       (nx, ny, nz) grid dimensions (unused for contact_pme)
        outdir:      output directory for diagnostic PNGs
        scan_spec:   ScanSpec (scan_xs, scan_ys, h_df, h_Fz, h_scan, amplitude,
                     osc_dir, K_LAT, K_RAD, bond_length, scan_margin)
        params_path: ElementTypes.dat path (default: repo data/)
        margin:      xy margin [Å] for query envelope derivation
        r_cut:       outer split/core cutoff [Å] (MVP default 6.0)
        h_mesh:      mesh spacing [Å] (MVP default 1.0)
        halo_nodes:  halo padding per side (contract: >= 6)
        z_above_lo, z_above_hi: z range above zmax for query envelope [Å]
        n_shells, n_endpoint, n_holdout, seed: core fit sampling params
        split_mode:  PMESplit mode ('paw' default, 'hermite', 'plateau', 'rho', 'softcore')
        q_tip:       tip charge for radial damped Coulomb (PLQH H); tipQs forced to 0
    Returns:
        ScanResult with backend_name='contact_pme', fft_path='none',
        ContactPMEParams attached as .cpm
    """
    atomPos = np.asarray(atomPos, dtype=np.float64)
    atomTypes = np.asarray(atomTypes, dtype=np.int32)
    plots = set(plots or ())
    os.makedirs(outdir, exist_ok=True)

    print(f"\n=== {tag}  Contact-PME  mode={split_mode} q_tip={q_tip}  "
          f"r_cut={r_cut}  h_mesh={h_mesh}  halo={halo_nodes} ===")

    afmulator = afm.AFMulator(use_morse=True, nloc=32, use_fire=True)
    atoms_arr, cLJs_arr = _morse_atoms_from_Z(atomPos, atomTypes, params_path=params_path)
    afmulator.atoms_arr = atoms_arr
    afmulator.cLJs_arr = cLJs_arr
    afmulator.use_morse = True
    afmulator.tipQs[:] = 0.0  # MVP: zero multi-site tip charges (radial oracle only)

    # CRITICAL: Set dpos0/stiffness from scan_spec to match scan_fdbm convention.
    # run_scan_contact_pme uses self.dpos0/self.stiffness (not passed as args).
    bond_length = float(scan_spec.bond_length)
    K_LAT = float(scan_spec.K_LAT)
    K_RAD = float(scan_spec.K_RAD)
    afmulator.dpos0 = np.array([0., 0., -bond_length, bond_length], dtype=np.float32)
    afmulator.stiffness = np.array([-K_LAT, -K_LAT, -K_LAT, -K_RAD], dtype=np.float32)
    print(f"  dpos0={afmulator.dpos0}  stiffness={afmulator.stiffness}")

    # Query envelope from ScanSpec (SSOT) — must cover CLI h_Fz (amp-aligned down to h_min−amp)
    # and lateral scan_xs/ys. Do NOT use fixed z_above_lo=3 which misses closest approach.
    scan_xs = np.asarray(scan_spec.scan_xs, dtype=np.float64)
    scan_ys = np.asarray(scan_spec.scan_ys, dtype=np.float64)
    h_scan = np.asarray(scan_spec.h_scan, dtype=np.float64)
    mol_z = float(atomPos[:, 2].max())
    z_pad = 1.5  # PP can dip below tip height during relaxation
    query_bounds = np.array([
        [float(scan_xs.min()), float(scan_xs.max())],
        [float(scan_ys.min()), float(scan_ys.max())],
        [mol_z + float(h_scan.min()) - z_pad, mol_z + float(h_scan.max()) + z_pad],
    ], dtype=np.float64)
    print(f"  query_bounds from ScanSpec: {query_bounds.tolist()}  "
          f"(h_scan=[{h_scan.min():.2f},{h_scan.max():.2f}])")

    # Fit contact_pme (split → mesh → core); does NOT duplicate mathematics
    cpm = afmulator.fit_contact_pme(
        r_cut=r_cut, h_mesh=h_mesh, halo_nodes=halo_nodes,
        query_bounds=query_bounds, margin=margin,
        z_above_lo=z_above_lo, z_above_hi=z_above_hi,
        n_shells=n_shells, n_endpoint=n_endpoint, n_holdout=n_holdout, seed=seed,
        split_mode=split_mode, q_tip=float(q_tip), bPrint=True)
    afmulator.queue.finish()

    # Use scan_spec scan_xs/ys/h_scan directly (same grid as FDBM/Morse/contact)
    # — NOT scan_bbox. This ensures identical lateral grid and correct ScanResult.
    scan_xs = np.asarray(scan_spec.scan_xs, dtype=np.float32)
    scan_ys = np.asarray(scan_spec.scan_ys, dtype=np.float32)
    h_scan = np.asarray(scan_spec.h_scan, dtype=np.float32)
    nx_s, ny_s, nz_s = len(scan_xs), len(scan_ys), len(h_scan)
    dx = float(scan_xs[1] - scan_xs[0]) if nx_s > 1 else float(step)
    dy = float(scan_ys[1] - scan_ys[0]) if ny_s > 1 else float(step)
    dz = float(h_scan[1] - h_scan[0]) if nz_s > 1 else 0.1
    # Tip apex starts at highest probe height + mol_z + bond_length (same as scan_fdbm)
    z_start = mol_z + float(np.max(h_scan)) + bond_length
    scan_p0 = np.array([float(scan_xs[0]), float(scan_ys[0]), z_start], dtype=np.float32)
    scan_da = np.array([dx, 0., 0.], dtype=np.float32)
    scan_db = np.array([0., dy, 0.], dtype=np.float32)
    dtip = -abs(dz)

    print(f"  K_LAT={K_LAT:.4f} eV/Å²  K_RAD={K_RAD}  L={bond_length} Å")
    print(f"  scan=({nx_s}×{ny_s})  nz={nz_s}  z_start={z_start:.2f}  dtip={dtip:.3f}")

    FEs, pts = afmulator.run_scan_contact_pme(
        nxy=(nx_s, ny_s), nz=nz_s, dtip=dtip,
        scan_p0=scan_p0, scan_da=scan_da, scan_db=scan_db,
        core_backend='local',  # Codex WG+local — fastest path for pyridine/PTCDA class
    )
    afmulator.queue.finish()

    # run_scan_contact_pme: iz=0 = highest z (first step). Flip to iz=0 = lowest z
    # (matching scan_fdbm convention used by shared_postprocess)
    FEs = FEs[:, :, ::-1, :]

    # No backward stroke for contact_pme → E_diss = zeros
    result = shared_postprocess(FEs, scan_spec, FEs_bwd=None, tip_disp=None,
                                backend_name='contact_pme', fft_path='none')

    # Diagnostic extras
    result.tag = tag
    result.atomPos = atomPos
    result.origin = origin
    result.step = step
    result.h_scan = h_scan
    osc_n = np.asarray(scan_spec.osc_dir, dtype=np.float64)
    osc_n = osc_n / np.linalg.norm(osc_n)
    result.osc_dir = osc_n.copy()
    result.path = 'ContactPME'
    result.stage_path = None
    result.tip = {'peak': None, 'q': float(q_tip), 'dq': 0.0, 'mirrorX': None, 'mirrorY': None, 'path': None}
    result.cpm = cpm
    result.split_mode = str(split_mode)
    result.q_tip = float(q_tip)
    result.resident_bytes = int(cpm.resident_bytes)
    result.resident_kb = float(cpm.resident_kb)
    ih = len(result.heights) // 2
    df_lo, df_hi = result.df[:, :, 0], result.df[:, :, -1]
    result.df_z_slice_rms = float(np.sqrt(np.mean((df_hi - df_lo) ** 2)))
    df_slice_scale = max(float(np.sqrt(np.mean(df_lo ** 2))), float(np.sqrt(np.mean(df_hi ** 2))), 1e-30)
    result.df_z_slice_relative = result.df_z_slice_rms / df_slice_scale
    result.df_z_slice_corr = float(np.corrcoef(df_lo.ravel(), df_hi.ravel())[0, 1]) if np.std(df_lo) > 0.0 and np.std(df_hi) > 0.0 else np.nan
    print(f"  resident={result.resident_bytes} bytes ({result.resident_kb:.1f} KB)")
    print(f"  df @h={result.heights[ih]:.2f} / Fz @h={float(result.heights_Fz[ih]):.2f}: "
          f"df=[{result.df.min():.3e},{result.df.max():.3e}] Fz=[{result.Fz.min():.3e},{result.Fz.max():.3e}]")

    # Optional diagnostic PNGs (SSOT helpers — same as Morse/contact)
    x_ext = [float(scan_xs[0]), float(scan_xs[-1])]
    y_ext = [float(scan_ys[0]), float(scan_ys[-1])]
    if 'df' in plots:
        plot_grid_Fz(result.df, result.heights, f'df ContactPME {tag}', f'df_{tag}.png',
                     x_ext=x_ext, y_ext=y_ext, save_dir=outdir, cmap=df_cmap)
    if 'fz' in plots:
        plot_grid_Fz(result.Fz, result.heights_Fz, f'Fz ContactPME {tag}', f'Fz_{tag}.png',
                     x_ext=x_ext, y_ext=y_ext, save_dir=outdir, cmap=cmap)
    return result


def plot_zcurves(variants, sample_points, out_path, *, atomPos=None,
                 title='', dpi=140, bond_length=3.0):
    """Plot E(z) and Fz(z) curves at selected scan points for multiple backends.

    Each variant is a ScanResult with .FEs (nx, ny, nz, 4), .scan_xs, .scan_ys,
    .h_scan, and .heights. Curves are extracted at the nearest scan grid point
    to each requested (x, y) position.

    Args:
        variants:     dict {backend_name: ScanResult}
        sample_points: list of (ix, iy, label, color) tuples (pre-resolved indices)
        out_path:     output PNG path
        atomPos:      (na, 3) atom positions for annotation (optional)
        title:        plot title
        dpi:          output DPI
        bond_length:  for converting probe height → tip height in labels
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axE, axFz = axes

    for bname, res in variants.items():
        FEs = res.FEs
        h_scan = np.asarray(res.h_scan, dtype=np.float64)
        ls = '-' if bname == 'fdbm' else ('--' if bname == 'morse' else ':')
        lw = 1.5 if bname == 'fdbm' else 1.0
        for ix, iy, label, col in sample_points:
            E = FEs[ix, iy, :, 3].astype(np.float64)
            Fz = FEs[ix, iy, :, 2].astype(np.float64)
            axE.plot(h_scan, E, ls=ls, lw=lw, color=col,
                     label=f'{label} {bname}')
            axFz.plot(h_scan, Fz, ls=ls, lw=lw, color=col,
                      label=f'{label} {bname}')

    axE.axhline(0.0, c='k', lw=0.5, alpha=0.4)
    axFz.axhline(0.0, c='k', lw=0.5, alpha=0.4)
    axE.set_xlabel('h_probe [Å above mol plane]')
    axE.set_ylabel('E [eV]')
    axFz.set_xlabel('h_probe [Å above mol plane]')
    axFz.set_ylabel('Fz [eV/Å]')
    axE.set_title('E(z) — per backend, per sample point')
    axFz.set_title('Fz(z) — per backend, per sample point')
    axE.legend(fontsize=7, loc='best', ncol=2)
    axFz.legend(fontsize=7, loc='best', ncol=2)
    axE.grid(alpha=0.25)
    axFz.grid(alpha=0.25)
    if title:
        fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f'REVIEW: {out_path}')


def _parse_zcurves_arg(zcurves_str, atomPos, scan_xs, scan_ys):
    """Parse --zcurves CLI string into list of (ix, iy, label, color) tuples.

    Format: "atoms:0,1,5" (atom indices) or "xy:3.5,2.0;1.0,1.0" (x,y pairs).
    Returns list of (ix, iy, label, color) ready for plot_zcurves.
    """
    if zcurves_str is None:
        return None
    colors = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5']
    pts = []
    if zcurves_str.startswith('atoms:'):
        indices = [int(x) for x in zcurves_str[6:].split(',')]
        for i, ia in enumerate(indices):
            x, y = float(atomPos[ia, 0]), float(atomPos[ia, 1])
            ix = int(np.argmin(np.abs(scan_xs - x)))
            iy = int(np.argmin(np.abs(scan_ys - y)))
            col = colors[i % len(colors)]
            pts.append((ix, iy, f'atom {ia}', col))
    elif zcurves_str.startswith('xy:'):
        pairs = zcurves_str[3:].split(';')
        for i, pair in enumerate(pairs):
            x, y = [float(v) for v in pair.split(',')]
            ix = int(np.argmin(np.abs(scan_xs - x)))
            iy = int(np.argmin(np.abs(scan_ys - y)))
            col = colors[i % len(colors)]
            pts.append((ix, iy, f'({x:.1f},{y:.1f})', col))
    else:
        raise ValueError(f'--zcurves: expected "atoms:..." or "xy:...", got {zcurves_str!r}')
    return pts


def plot_backend_comparison(variants_dict, out_path, *, reference_key=None,
                            qty='df', cmap='gray', diff_cmap='seismic',
                            title='', dpi=140, extent=None, apos=None,
                            show_atoms=False, long_axis_vertical=True, tight=True):
    """Compare multiple backend ScanResults side-by-side with common colorscale + difference rows.

    Args:
        variants_dict: {name: ScanResult} — each must have the ``qty`` field (e.g. 'df')
        out_path: output PNG path
        reference_key: which backend is the reference for difference rows (default: first)
        qty: quantity to compare ('df' or 'Fz')
        cmap: colorscale for backend rows
        diff_cmap: colorscale for difference rows (symmetric)
    """
    keys = list(variants_dict.keys())
    if reference_key is None:
        reference_key = keys[0]
    ref = variants_dict[reference_key]
    heights = ref.heights

    plot_variants = {}
    row_specs = []
    for k in keys:
        plot_variants[k] = variants_dict[k]
        row_specs.append((qty, k, k, cmap))
    for k in keys:
        if k == reference_key:
            continue
        diff_key = f'{reference_key}−{k}'
        plot_variants[diff_key] = type('Diff', (), {
            '__getitem__': lambda self, key, _r=ref, _o=variants_dict[k]: getattr(_r, key) - getattr(_o, key),
            '__contains__': lambda self, key: hasattr(ref, key),
            'get': lambda self, key, default=None, _r=ref: getattr(_r, key, default),
        })()
        row_specs.append((qty, diff_key, f'Δ({reference_key}−{k})', diff_cmap))

    plot_afm_variant_height_strip(
        plot_variants, row_specs, heights, out_path,
        scale='common', title=title, dpi=dpi,
        extent=extent, apos=apos, show_atoms=show_atoms,
        long_axis_vertical=long_axis_vertical, tight=tight,
    )
    print(f'REVIEW: {out_path}')


# ═══════════════════════════════════════════════════════════════════════════════
# GPU vs CPU Interpolation Debugging Functions
# ═══════════════════════════════════════════════════════════════════════════════

def compare_gpu_cpu_interpolation(grads_total, origin, step, atomPos,
                                  z_levels=[2.5, 3.0, 3.5], nxy=(80, 80),
                                  marker_point=None,
                                  output_path='/tmp/gpu_cpu_interp_comparison.png'):
    """
    Compare GPU OpenCL image sampling vs CPU scipy map_coordinates interpolation.
    
    Uses EXACT same scan box as AFM.run_scan():
    - Scan covers 90% of molecule span with 5% margins
    - Each panel has independent symmetric diverging colormap (vmin=-vmax, vcenter=0)
    - Shows CPU vs GPU for XY slices and XZ/YZ cross-sections
    
    Args:
        grads_total: (nx, ny, nz, 3) total gradient
        origin: (3,) grid origin
        step: grid spacing
        atomPos: (natoms, 3) atom positions
        z_levels: list of heights above molecule to sample for XY slices
        nxy: (nx, ny) scan grid resolution
        marker_point: (x, y) tuple to mark on XY slices
        output_path: path to save comparison plot
    """
    from scipy.ndimage import map_coordinates
    from spammm.SPM import AFM as afm
    import pyopencl as cl
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    F_total = -grads_total  # F = -grad(E)
    nx, ny, nz = F_total.shape[:3]
    mol_z = atomPos[:,2].max()
    
    # Compute scan box with 4A margin (consistent with AFM conventions)
    MARGIN = 4.0  # Angstrom margin around molecule
    mn, mx = atomPos.min(axis=0), atomPos.max(axis=0)
    x0 = mn[0] - MARGIN
    y0 = mn[1] - MARGIN
    x1 = mx[0] + MARGIN
    y1 = mx[1] + MARGIN
    dx = (x1 - x0) / max(nxy[0]-1, 1)
    dy = (y1 - y0) / max(nxy[1]-1, 1)
    
    xs = np.array([x0 + dx*ix for ix in range(nxy[0])])
    ys = np.array([y0 + dy*iy for iy in range(nxy[1])])
    XX, YY = np.meshgrid(xs, ys, indexing='ij')
    
    print(f"Molecule bbox: x=[{mn[0]:.2f},{mx[0]:.2f}], y=[{mn[1]:.2f},{mx[1]:.2f}], z_max={mol_z:.2f}")
    print(f"Scan box (4A margin): x=[{xs[0]:.2f},{xs[-1]:.2f}], y=[{ys[0]:.2f},{ys[-1]:.2f}]")
    print(f"Force field: {nx}x{ny}x{nz}, origin={origin}, step={step}")
    
    # Setup GPU
    afmulator = afm.AFMulator(use_morse=False, nloc=32, use_fire=False)
    F_total_4 = np.zeros((nx, ny, nz, 4), dtype=np.float32)
    F_total_4[..., :3] = F_total
    afmulator.setup_fdbm_grid(F_total_4, origin, step)
    
    # GPU sampling using the same interpFE from AFM.cl as used in relaxStrokes
    import os as _os
    kernel_dir = _os.path.join(_os.path.dirname(afm.__file__), '..', '..', 'kernels')
    afm_cl_path = _os.path.join(kernel_dir, 'AFM.cl')
    with open(afm_cl_path) as f: afm_cl_src = f.read()
    kernel_src = afm_cl_src + '''
__kernel void sampleFE(__read_only image3d_t img, __global float4* pts, __global float4* out, float4 dA, float4 dB, float4 dC){
    int gid = get_global_id(0);
    out[gid] = interpFE(pts[gid].xyz, dA, dB, dC, img);
}'''
    prg = cl.Program(afmulator.ctx, kernel_src).build()

    def sample_gpu(pts_flat):
        """Sample force field at given points using GPU interpFE (same as relaxStrokes)."""
        n_pts = pts_flat.shape[0]
        pts_buf = cl.Buffer(afmulator.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=pts_flat)
        out_buf = cl.Buffer(afmulator.ctx, cl.mem_flags.WRITE_ONLY, size=n_pts * 16)
        prg.sampleFE(afmulator.queue, (n_pts,), (1,), afmulator.img_FF_fdbm, pts_buf, out_buf,
                     afmulator.fdbm_dinvA, afmulator.fdbm_dinvB, afmulator.fdbm_dinvC)
        fe_out = np.zeros(n_pts * 4, dtype=np.float32)
        cl.enqueue_copy(afmulator.queue, fe_out, out_buf)
        return fe_out.reshape(n_pts, 4)
    
    # Z grid for XZ/YZ cuts - relative to mol_z (probe positions, not tip positions)
    z_range = 8.0  # z span for cuts
    zs_cut = np.linspace(mol_z - 1.0, mol_z + z_range, 60)
    y_cut = (mn[1] + mx[1]) * 0.5  # Center y of molecule
    x_cut = (mn[0] + mx[0]) * 0.5  # Center x of molecule
    
    # Create figure: rows for z_levels, columns: XY_CPU, XY_GPU, XZ_CPU, XZ_GPU, YZ_CPU, YZ_GPU
    n_z = len(z_levels)
    fig, axes = plt.subplots(n_z, 6, figsize=(24, 4*n_z))
    if n_z == 1:
        axes = axes.reshape(1, -1)
    
    for iz, z_level in enumerate(z_levels):
        probe_z = z_level + mol_z
        iz_coord = (probe_z - origin[2]) / step
        
        # CPU XY interpolation at this height (with -0.5 offset for GPU corner convention)
        ix_coords = (XX - origin[0]) / step - 0.5
        iy_coords = (YY - origin[1]) / step - 0.5
        coords = np.array([ix_coords.ravel(), iy_coords.ravel(), np.full(ix_coords.size, iz_coord - 0.5)])
        fz_cpu_xy = map_coordinates(F_total[..., 2], coords, order=1).reshape(XX.shape)
        
        # GPU XY sampling
        pts_xy = np.zeros((XX.size, 4), dtype=np.float32)
        pts_xy[:, 0] = XX.ravel()
        pts_xy[:, 1] = YY.ravel()
        pts_xy[:, 2] = probe_z
        fe_gpu_xy = sample_gpu(pts_xy)
        fz_gpu_xy = fe_gpu_xy[:, 2].reshape(XX.shape)
        
        # XZ cut at y=y_cut (2D: x vs z)
        XX_xz, ZZ_xz = np.meshgrid(xs, zs_cut, indexing='ij')
        coords_xz = np.array([(XX_xz.ravel() - origin[0]) / step - 0.5,
                              np.full(XX_xz.size, (y_cut - origin[1]) / step - 0.5),
                              (ZZ_xz.ravel() - origin[2]) / step - 0.5])
        fz_cpu_xz = map_coordinates(F_total[..., 2], coords_xz, order=1).reshape(XX_xz.shape)
        
        pts_xz = np.zeros((XX_xz.size, 4), dtype=np.float32)
        pts_xz[:, 0] = XX_xz.ravel()
        pts_xz[:, 1] = y_cut
        pts_xz[:, 2] = ZZ_xz.ravel()
        fe_gpu_xz = sample_gpu(pts_xz)
        fz_gpu_xz = fe_gpu_xz[:, 2].reshape(XX_xz.shape)
        
        # YZ cut at x=x_cut (2D: y vs z)
        YY_yz, ZZ_yz = np.meshgrid(ys, zs_cut, indexing='ij')
        coords_yz = np.array([np.full(YY_yz.size, (x_cut - origin[0]) / step - 0.5),
                              (YY_yz.ravel() - origin[1]) / step - 0.5,
                              (ZZ_yz.ravel() - origin[2]) / step - 0.5])
        fz_cpu_yz = map_coordinates(F_total[..., 2], coords_yz, order=1).reshape(YY_yz.shape)
        
        pts_yz = np.zeros((YY_yz.size, 4), dtype=np.float32)
        pts_yz[:, 0] = x_cut
        pts_yz[:, 1] = YY_yz.ravel()
        pts_yz[:, 2] = ZZ_yz.ravel()
        fe_gpu_yz = sample_gpu(pts_yz)
        fz_gpu_yz = fe_gpu_yz[:, 2].reshape(YY_yz.shape)
        
        # Helper to plot with per-panel symmetric diverging colormap
        def plot_panel(ax, data, title, extent):
            vmax = max(np.abs(data.min()), np.abs(data.max()), 1e-6)
            im = ax.imshow(data.T, origin='lower', cmap='RdBu_r', 
                          vmin=-vmax, vmax=vmax, extent=extent, aspect='auto')
            ax.set_title(f'{title}\n±{vmax:.2f}')
            plt.colorbar(im, ax=ax, shrink=0.7)
            return vmax
        
        ext_xy = [xs[0], xs[-1], ys[0], ys[-1]]
        ext_xz = [xs[0], xs[-1], zs_cut[0], zs_cut[-1]]
        ext_yz = [ys[0], ys[-1], zs_cut[0], zs_cut[-1]]
        
        # Row iz: XY_CPU, XY_GPU, XZ_CPU, XZ_GPU, YZ_CPU, YZ_GPU
        plot_panel(axes[iz, 0], fz_cpu_xy, f'CPU XY z={z_level:.1f}A', ext_xy)
        plot_panel(axes[iz, 1], fz_gpu_xy, f'GPU XY z={z_level:.1f}A', ext_xy)
        plot_panel(axes[iz, 2], fz_cpu_xz, f'CPU XZ y={y_cut:.1f}A', ext_xz)
        plot_panel(axes[iz, 3], fz_gpu_xz, f'GPU XZ y={y_cut:.1f}A', ext_xz)
        plot_panel(axes[iz, 4], fz_cpu_yz, f'CPU YZ x={x_cut:.1f}A', ext_yz)
        plot_panel(axes[iz, 5], fz_gpu_yz, f'GPU YZ x={x_cut:.1f}A', ext_yz)
        
        axes[iz, 0].set_ylabel('y [A]')
        for col in [2, 3]:
            axes[iz, col].set_ylabel('z [A]')
        for col in [4, 5]:
            axes[iz, col].set_ylabel('z [A]')
        
        if iz == n_z - 1:
            for col in range(6):
                axes[iz, col].set_xlabel('x [A]' if col < 4 else 'y [A]')
        
        # Stats
        print(f"\nz={z_level:.1f}A: CPU [{fz_cpu_xy.min():.2f}, {fz_cpu_xy.max():.2f}], "
              f"GPU [{fz_gpu_xy.min():.2f}, {fz_gpu_xy.max():.2f}]")
        diff = fz_gpu_xy - fz_cpu_xy
        print(f"  Diff: RMS={np.sqrt(np.mean(diff**2)):.3f}, max|diff|={np.abs(diff).max():.3f}")
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f'\nSaved comparison to {output_path}')
    
    # Additional: Separate figure for XY slices only
    fig_xy, axes_xy = plt.subplots(n_z, 3, figsize=(18, 4*n_z))
    if n_z == 1:
        axes_xy = axes_xy.reshape(1, -1)
    for iz, z_level in enumerate(z_levels):
        probe_z = z_level + mol_z
        ix_coords = (XX - origin[0]) / step - 0.5
        iy_coords = (YY - origin[1]) / step - 0.5
        iz_coord = (probe_z - origin[2]) / step - 0.5
        coords = np.array([ix_coords.ravel(), iy_coords.ravel(), np.full(ix_coords.size, iz_coord)])
        fz_cpu = map_coordinates(F_total[..., 2], coords, order=1).reshape(XX.shape)
        pts_xy = np.zeros((XX.size, 4), dtype=np.float32)
        pts_xy[:, 0] = XX.ravel(); pts_xy[:, 1] = YY.ravel(); pts_xy[:, 2] = probe_z
        fz_gpu = sample_gpu(pts_xy)[:, 2].reshape(XX.shape)
        diff = fz_gpu - fz_cpu
        for col, (data, title) in enumerate([(fz_cpu, f'CPU Fz z={z_level:.1f}Å'),
                                              (fz_gpu, f'GPU Fz z={z_level:.1f}Å'),
                                              (diff, f'Diff z={z_level:.1f}Å')]):
            ax = axes_xy[iz, col]
            vmax = max(np.abs(data.min()), np.abs(data.max()), 1e-6)
            im = ax.imshow(data.T, origin='lower', cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                          extent=[xs[0], xs[-1], ys[0], ys[-1]], aspect='auto')
            ax.set_title(title)
            plt.colorbar(im, ax=ax, shrink=0.7)
            # Add marker if specified
            if marker_point is not None:
                ax.plot(marker_point[0], marker_point[1], 'g+', markersize=15, markeredgewidth=2)
    plt.tight_layout()
    fig_xy_path = output_path.replace('.png', '_XYonly.png')
    plt.savefig(fig_xy_path, dpi=150)
    plt.close()
    print(f'Saved XY only to {fig_xy_path}')
    
    # Additional: Separate figure for XZ/YZ center cuts only
    fig_cuts, axes_cuts = plt.subplots(2, 2, figsize=(14, 12))
    # XZ cut (with -0.5 offset)
    XX_xz, ZZ_xz = np.meshgrid(xs, zs_cut, indexing='ij')
    coords_xz = np.array([(XX_xz.ravel() - origin[0]) / step - 0.5, np.full(XX_xz.size, (y_cut - origin[1]) / step - 0.5), (ZZ_xz.ravel() - origin[2]) / step - 0.5])
    fz_cpu_xz = map_coordinates(F_total[..., 2], coords_xz, order=1).reshape(XX_xz.shape)
    pts_xz = np.zeros((XX_xz.size, 4), dtype=np.float32); pts_xz[:, 0] = XX_xz.ravel(); pts_xz[:, 1] = y_cut; pts_xz[:, 2] = ZZ_xz.ravel()
    fz_gpu_xz = sample_gpu(pts_xz)[:, 2].reshape(XX_xz.shape)
    # YZ cut (with -0.5 offset)
    YY_yz, ZZ_yz = np.meshgrid(ys, zs_cut, indexing='ij')
    coords_yz = np.array([np.full(YY_yz.size, (x_cut - origin[0]) / step - 0.5), (YY_yz.ravel() - origin[1]) / step - 0.5, (ZZ_yz.ravel() - origin[2]) / step - 0.5])
    fz_cpu_yz = map_coordinates(F_total[..., 2], coords_yz, order=1).reshape(YY_yz.shape)
    pts_yz = np.zeros((YY_yz.size, 4), dtype=np.float32); pts_yz[:, 0] = x_cut; pts_yz[:, 1] = YY_yz.ravel(); pts_yz[:, 2] = ZZ_yz.ravel()
    fz_gpu_yz = sample_gpu(pts_yz)[:, 2].reshape(YY_yz.shape)
    for row, (name, x_coords, z_coords, f_cpu, f_gpu) in enumerate([('XZ', xs, zs_cut, fz_cpu_xz, fz_gpu_xz), ('YZ', ys, zs_cut, fz_cpu_yz, fz_gpu_yz)]):
        for col, (data, title) in enumerate([(f_cpu, f'{name} CPU'), (f_gpu, f'{name} GPU')]):
            ax = axes_cuts[row, col]
            vmax = max(np.abs(data.min()), np.abs(data.max()), 1e-6)
            im = ax.imshow(data.T, origin='lower', cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                          extent=[x_coords[0], x_coords[-1], z_coords[0], z_coords[-1]], aspect='auto')
            ax.set_title(f'{title} (center cut)')
            ax.axhline(y=mol_z, color='g', linestyle='--', linewidth=0.5)
            plt.colorbar(im, ax=ax, shrink=0.7)
    plt.tight_layout()
    fig_cuts_path = output_path.replace('.png', '_Cuts.png')
    plt.savefig(fig_cuts_path, dpi=150)
    plt.close()
    print(f'Saved center cuts to {fig_cuts_path}')
    
    # Additional: High-res 1D profiles at center (all force components)
    x_center = (mn[0] + mx[0]) * 0.5
    y_center = (mn[1] + mx[1]) * 0.5
    z_range_1d = np.arange(mol_z - 1.0, mol_z + 8.0, 0.02)  # 0.02A step
    # CPU (with -0.5 offset)
    coords_1d = np.array([np.full(z_range_1d.size, (x_center - origin[0]) / step - 0.5), np.full(z_range_1d.size, (y_center - origin[1]) / step - 0.5), (z_range_1d - origin[2]) / step - 0.5])
    fx_cpu_1d = map_coordinates(F_total[..., 0], coords_1d, order=1)
    fy_cpu_1d = map_coordinates(F_total[..., 1], coords_1d, order=1)
    fz_cpu_1d = map_coordinates(F_total[..., 2], coords_1d, order=1)
    # GPU
    pts_1d = np.zeros((z_range_1d.size, 4), dtype=np.float32)
    pts_1d[:, 0] = x_center; pts_1d[:, 1] = y_center; pts_1d[:, 2] = z_range_1d
    fe_gpu_1d = sample_gpu(pts_1d)
    fx_gpu_1d, fy_gpu_1d, fz_gpu_1d = fe_gpu_1d[:, 0], fe_gpu_1d[:, 1], fe_gpu_1d[:, 2]
    # Plot
    fig_1d, axes_1d = plt.subplots(2, 2, figsize=(14, 10))
    for i, (comp, f_cpu, f_gpu) in enumerate([('Fx', fx_cpu_1d, fx_gpu_1d), ('Fy', fy_cpu_1d, fy_gpu_1d), ('Fz', fz_cpu_1d, fz_gpu_1d)]):
        ax = axes_1d[i // 2, i % 2]
        ax.plot(z_range_1d - mol_z, f_cpu, 'b-', linewidth=0.5, label='CPU')
        ax.plot(z_range_1d - mol_z, f_gpu, 'r-', linewidth=0.5, label='GPU')
        diff = f_gpu - f_cpu
        ax.set_title(f'{comp} 1D profile center (x={x_center:.2f}, y={y_center:.2f})  RMS={np.sqrt(np.mean(diff**2)):.4f}')
        ax.set_xlabel('z - mol_z [Å]'); ax.set_ylabel(f'{comp} [eV/Å]')
        ax.axvline(x=0, color='g', linestyle='--', linewidth=0.5, alpha=0.7)
        ax.legend(loc='best'); ax.grid(True, alpha=0.3)
    # 4th panel: all |F| together
    ax = axes_1d[1, 1]
    ax.plot(z_range_1d - mol_z, np.abs(fx_cpu_1d), 'b-', linewidth=0.5, label='|Fx| CPU')
    ax.plot(z_range_1d - mol_z, np.abs(fx_gpu_1d), 'r-', linewidth=0.5, label='|Fx| GPU')
    ax.plot(z_range_1d - mol_z, np.abs(fy_cpu_1d), 'b--', linewidth=0.5, label='|Fy| CPU')
    ax.plot(z_range_1d - mol_z, np.abs(fy_gpu_1d), 'r--', linewidth=0.5, label='|Fy| GPU')
    ax.plot(z_range_1d - mol_z, np.abs(fz_cpu_1d), 'b:', linewidth=0.5, label='|Fz| CPU')
    ax.plot(z_range_1d - mol_z, np.abs(fz_gpu_1d), 'r:', linewidth=0.5, label='|Fz| GPU')
    ax.set_title('|F| components at center'); ax.set_xlabel('z - mol_z [Å]'); ax.set_ylabel('|F| [eV/Å]')
    ax.axvline(x=0, color='g', linestyle='--', linewidth=0.5, alpha=0.7)
    ax.legend(loc='best', fontsize=8); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_1d_path = output_path.replace('.png', '_1D.png')
    plt.savefig(fig_1d_path, dpi=150)
    plt.close()
    print(f'Saved 1D profiles to {fig_1d_path}')
    
    return output_path


def compare_1d_at_position(grads_total, origin, step, atomPos, x_pos, y_pos, mol_z=0.0,
                          z_min=-1.0, z_max=8.0, z_step=0.02, E_total=None,
                          output_path='/tmp/gpu_cpu_1d_test.png'):
    """Test CPU vs GPU 1D profiles at specific (x,y) position using existing interpFE kernel.
    
    Args:
        grads_total: (nx, ny, nz, 3) gradient of total energy
        origin: (3,) grid origin
        step: grid spacing
        atomPos: (natoms, 3) atom positions
        x_pos, y_pos: position for 1D scan
        mol_z: molecule z reference
        z_min, z_max, z_step: z range and step
        E_total: (nx, ny, nz) total energy field (optional, for energy interpolation)
        output_path: path to save plot
    """
    import sys
    from spammm.SPM import AFM as afm
    import pyopencl as cl
    from scipy.ndimage import map_coordinates
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    F_total = -grads_total
    afmulator = afm.AFMulator(use_morse=False, nloc=32, use_fire=False)
    nx, ny, nz = F_total.shape[:3]
    F_total_4 = np.zeros((nx, ny, nz, 4), dtype=np.float32)
    F_total_4[..., :3] = F_total
    if E_total is not None:
        F_total_4[..., 3] = E_total  # Energy in 4th component
    afmulator.setup_fdbm_grid(F_total_4, origin, step)

    z_range = np.arange(mol_z + z_min, mol_z + z_max, z_step)

    # CPU sampling - interpolate from SAME F_total_4 array as GPU
    # Adjust by -0.5 to match GPU corner-based interpolation
    coords_1d = np.array([
        np.full(z_range.size, (x_pos - origin[0]) / step - 0.5),
        np.full(z_range.size, (y_pos - origin[1]) / step - 0.5),
        (z_range - origin[2]) / step - 0.5
    ])
    fx_cpu = map_coordinates(F_total_4[..., 0], coords_1d, order=1)
    fy_cpu = map_coordinates(F_total_4[..., 1], coords_1d, order=1)
    fz_cpu = map_coordinates(F_total_4[..., 2], coords_1d, order=1)
    if E_total is not None:
        E_cpu = map_coordinates(F_total_4[..., 3], coords_1d, order=1)

    # GPU sampling using existing interpFE kernel from relax.cl
    pts_1d = np.zeros((z_range.size, 4), dtype=np.float32)
    pts_1d[:, 0] = x_pos
    pts_1d[:, 1] = y_pos
    pts_1d[:, 2] = z_range
    pts_1d[:, 3] = 1.0  # w component for coordinate transform

    # Include full AFM.cl source to use interpFE function
    import os
    kernel_dir = os.path.join(os.path.dirname(afm.__file__), '..', '..', 'kernels')
    afm_cl_path = os.path.join(kernel_dir, 'AFM.cl')
    with open(afm_cl_path) as f:
        afm_cl_src = f.read()
    
    # Add sampling kernel at end of AFM.cl source
    kernel_src = afm_cl_src + '''
__kernel void sample_interpFE(__read_only image3d_t img, __global float4* pts, __global float4* out, float4 dA, float4 dB, float4 dC, int n){
    int gid = get_global_id(0);
    if (gid >= n) return;
    float3 p = pts[gid].xyz;
    out[gid] = interpFE(p, dA, dB, dC, img);
}'''
    prg = cl.Program(afmulator.ctx, kernel_src).build()
    n_pts = z_range.size
    pts_buf = cl.Buffer(afmulator.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=pts_1d)
    out_buf = cl.Buffer(afmulator.ctx, cl.mem_flags.WRITE_ONLY, size=n_pts * 16)
    prg.sample_interpFE(afmulator.queue, (n_pts,), (1,), afmulator.img_FF_fdbm, pts_buf, out_buf,
                        afmulator.fdbm_dinvA, afmulator.fdbm_dinvB, afmulator.fdbm_dinvC, np.int32(n_pts))
    fe_out = np.zeros(n_pts * 4, dtype=np.float32)
    cl.enqueue_copy(afmulator.queue, fe_out, out_buf)
    fe_out = fe_out.reshape(n_pts, 4)
    fx_gpu, fy_gpu, fz_gpu = fe_out[:, 0], fe_out[:, 1], fe_out[:, 2]
    if E_total is not None:
        E_gpu = fe_out[:, 3]

    # Plot - 4 panels: Fx, Fy, Fz, E (matching float4 layout)
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    # Fx, Fy, Fz
    for i, (comp, f_cpu, f_gpu) in enumerate([('Fx', fx_cpu, fx_gpu), ('Fy', fy_cpu, fy_gpu), ('Fz', fz_cpu, fz_gpu)]):
        ax = axes[i]
        ax.plot(z_range - mol_z, f_cpu, 'b-', linewidth=0.5, label='CPU')
        ax.plot(z_range - mol_z, f_gpu, 'r-', linewidth=0.5, label='GPU')
        diff = f_gpu - f_cpu
        rms = np.sqrt(np.mean(diff**2))
        ratio = np.abs(f_gpu).max() / (np.abs(f_cpu).max() + 1e-10)
        ax.set_title(f'{comp} at ({x_pos:.1f},{y_pos:.1f})\\nRMS={rms:.4f}, ratio={ratio:.2f}')
        ax.set_xlabel('z - mol_z [Å]')
        ax.set_ylabel(f'{comp} [eV/Å]')
        ax.legend()
        ax.grid(True, alpha=0.3)

    # Energy (4th component)
    ax = axes[3]
    if E_total is not None:
        ax.plot(z_range - mol_z, E_cpu, 'b-', linewidth=0.5, label='CPU')
        ax.plot(z_range - mol_z, E_gpu, 'r-', linewidth=0.5, label='GPU')
        diff = E_gpu - E_cpu
        rms = np.sqrt(np.mean(diff**2))
        ax.set_title(f'E at ({x_pos:.1f},{y_pos:.1f})\\nRMS={rms:.4f}')
        ax.set_xlabel('z - mol_z [Å]')
        ax.set_ylabel('E [eV]')
        ax.legend()
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'Energy not available\\n(pass E_total parameter)', 
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title('E (not available)')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f'Saved {output_path}')
    print(f'  Fx: CPU={np.abs(fx_cpu).max():.3f}, GPU={np.abs(fx_gpu).max():.3f}, ratio={np.abs(fx_gpu).max()/np.abs(fx_cpu).max():.2f}')
    print(f'  Fy: CPU={np.abs(fy_cpu).max():.3f}, GPU={np.abs(fy_gpu).max():.3f}, ratio={np.abs(fy_gpu).max()/np.abs(fy_cpu).max():.2f}')
    print(f'  Fz: CPU={np.abs(fz_cpu).max():.3f}, GPU={np.abs(fz_gpu).max():.3f}, ratio={np.abs(fz_gpu).max()/np.abs(fz_cpu).max():.2f}')

    return output_path


# ═══════════════════════════════════════════════════════════════════════════════
# Step Plotting Functions (separate from computation)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_step1_outputs(rho_grid, rho_na_grid, rho_diff, step_dir, origin, step):
    """Plot step 1 density outputs."""
    from spammm import plotUtils as pu
    z_slice = 2.0
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Step 1: Density Projection')
    
    pu.plot_field_slice(axes[0], rho_grid, origin, step, z_slice, cmap='magma', 
                       title='SCF Density [e/Å³]')
    pu.plot_field_slice(axes[1], rho_na_grid, origin, step, z_slice, cmap='magma',
                       title='Neutral Atom Density [e/Å³]')
    pu.plot_field_slice(axes[2], rho_diff, origin, step, z_slice, cmap='bwr', sym=True,
                       title='Delta Density [e/Å³]')
    
    plt.tight_layout()
    plt.savefig(os.path.join(step_dir, 'step1_rho_slices.png'), dpi=120, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved step1 density plots")


def plot_step2_outputs(V_ES, step_dir, origin, step):
    """Plot step 2 electrostatics outputs."""
    from spammm import plotUtils as pu
    z_slice = 2.0
    
    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    pu.plot_field_slice(ax, V_ES, origin, step, z_slice, cmap='bwr', sym=True,
                       title='Electrostatic Potential [eV]')
    plt.tight_layout()
    plt.savefig(os.path.join(step_dir, 'step2_VES_slices.png'), dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saved step2 electrostatics plot")


def plot_step3_outputs(E_pauli_field, grads_pauli, step_dir, origin, step, A_pauli, beta_pauli):
    """Plot step 3 Pauli outputs."""
    from spammm import plotUtils as pu
    z_slice = 2.0
    
    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    pu.plot_field_slice(ax, E_pauli_field, origin, step, z_slice, cmap='magma',
                       title=f'Pauli Energy [eV] (A={A_pauli:.1f}, b={beta_pauli:.3f})')
    plt.tight_layout()
    plt.savefig(os.path.join(step_dir, 'step3_Epauli_slices.png'), dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saved step3 Pauli plot")


def plot_step4_outputs(E_ES_field, grads_ES, step_dir, origin, step):
    """Plot step 4 electrostatics convolution outputs."""
    from spammm import plotUtils as pu
    z_slice = 2.0
    
    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    pu.plot_field_slice(ax, E_ES_field, origin, step, z_slice, cmap='bwr', sym=True,
                       title='ES Energy [eV]')
    plt.tight_layout()
    plt.savefig(os.path.join(step_dir, 'step4_EES_slices.png'), dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saved step4 ES convolution plot")


def plot_step5_outputs(E_vdw, grads_vdw, step_dir, origin, step):
    """Plot step 5 dispersion outputs."""
    from spammm import plotUtils as pu
    z_slice = 2.0
    
    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    pu.plot_field_slice(ax, E_vdw, origin, step, z_slice, cmap='magma',
                       title='Dispersion Energy [eV]')
    plt.tight_layout()
    plt.savefig(os.path.join(step_dir, 'step5_Evdw_slices.png'), dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saved step5 dispersion plot")


def plot_step6_outputs(df, scan_xs, scan_ys, heights, step_dir):
    """Plot step 6 final AFM images."""
    save_afm_images(df, scan_xs, scan_ys, heights, step_dir, prefix='df')
    print(f"  Saved step6 AFM images")


def plot_tip_displacement(tip_disp, scan_xs, scan_ys, heights, output_dir, prefix='tip_disp'):
    """Plot tip displacement (dx, dy, total) for each height.

    For each height, creates a row of 3 images:
    - dx displacement (seismic colormap, symmetric around zero)
    - dy displacement (seismic colormap, symmetric around zero)
    - total displacement r = sqrt(dx^2 + dy^2)

    Args:
        tip_disp: dict with 'dx' and 'dy' arrays, each (nx_s, ny_s, nz_s)
        scan_xs: (nx_s,) scan x coordinates
        scan_ys: (ny_s,) scan y coordinates
        heights: (nz_s,) probe heights
        output_dir: directory for PNG output
        prefix: filename prefix
    """
    dx = tip_disp['dx']
    dy = tip_disp['dy']
    nz = len(heights)
    
    # Total displacement
    r = np.sqrt(dx**2 + dy**2)
    
    # Create figure with nz rows, 3 columns
    fig, axes = plt.subplots(nz, 3, figsize=(15, 5*nz))
    if nz == 1:
        axes = axes.reshape(1, 3)
    
    for iz in range(nz):
        h = heights[iz]
        
        # dx with seismic colormap (symmetric)
        vmax_dx = max(abs(dx[:,:,iz].min()), abs(dx[:,:,iz].max()))
        norm_dx = TwoSlopeNorm(vmin=-vmax_dx, vcenter=0, vmax=vmax_dx)
        im_dx = axes[iz, 0].imshow(dx[:,:,iz].T, origin='lower',
                                   extent=[scan_xs[0], scan_xs[-1], scan_ys[0], scan_ys[-1]],
                                   cmap='seismic', norm=norm_dx, aspect='equal')
        axes[iz, 0].set_title(f'dx at h={h:.1f} Å')
        axes[iz, 0].set_xlabel('x [Å]')
        axes[iz, 0].set_ylabel('y [Å]')
        plt.colorbar(im_dx, ax=axes[iz, 0], fraction=0.03, pad=0.02)
        
        # dy with seismic colormap (symmetric)
        vmax_dy = max(abs(dy[:,:,iz].min()), abs(dy[:,:,iz].max()))
        norm_dy = TwoSlopeNorm(vmin=-vmax_dy, vcenter=0, vmax=vmax_dy)
        im_dy = axes[iz, 1].imshow(dy[:,:,iz].T, origin='lower',
                                   extent=[scan_xs[0], scan_xs[-1], scan_ys[0], scan_ys[-1]],
                                   cmap='seismic', norm=norm_dy, aspect='equal')
        axes[iz, 1].set_title(f'dy at h={h:.1f} Å')
        axes[iz, 1].set_xlabel('x [Å]')
        axes[iz, 1].set_ylabel('y [Å]')
        plt.colorbar(im_dy, ax=axes[iz, 1], fraction=0.03, pad=0.02)
        
        # total displacement (magma colormap, non-negative)
        im_r = axes[iz, 2].imshow(r[:,:,iz].T, origin='lower',
                                 extent=[scan_xs[0], scan_xs[-1], scan_ys[0], scan_ys[-1]],
                                 cmap='magma', aspect='equal')
        axes[iz, 2].set_title(f'r = sqrt(dx²+dy²) at h={h:.1f} Å')
        axes[iz, 2].set_xlabel('x [Å]')
        axes[iz, 2].set_ylabel('y [Å]')
        plt.colorbar(im_r, ax=axes[iz, 2], fraction=0.03, pad=0.02)
    
    plt.tight_layout()
    fname = os.path.join(output_dir, f'{prefix}.png')
    plt.savefig(fname, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saved tip displacement plot: {fname}")


def overlay_pp_relaxed_xy(ax, tip_disp, scan_xs, scan_ys, iz, *,
                          stride=4, color='lime', zorder=6, extent=None):
    """Overlay every-nth relaxed PP (x,y) as true 1-screen-pixel marks.

    Rasterizes into an RGBA overlay (``interpolation='nearest'``) — no circle
    markers. Call after ``fig.canvas.draw()`` so axes pixel size is known.
    Absolute positions ``scan + tip_disp``.
    """
    from matplotlib.colors import to_rgb
    s = max(1, int(stride))
    xs = np.asarray(scan_xs, dtype=np.float64)
    ys = np.asarray(scan_ys, dtype=np.float64)
    dx = np.asarray(tip_disp['dx'][:, :, int(iz)], dtype=np.float64)
    dy = np.asarray(tip_disp['dy'][:, :, int(iz)], dtype=np.float64)
    XX, YY = np.meshgrid(xs, ys, indexing='ij')
    x = (XX[::s, ::s] + dx[::s, ::s]).ravel()
    y = (YY[::s, ::s] + dy[::s, ::s]).ravel()
    if extent is None:
        extent = (float(xs[0]), float(xs[-1]), float(ys[0]), float(ys[-1]))
    x0, x1, y0, y1 = map(float, extent)
    bbox = ax.get_window_extent()
    W = max(8, int(round(bbox.width)))
    H = max(8, int(round(bbox.height)))
    rgba = np.zeros((H, W, 4), dtype=np.float32)
    px = np.rint((x - x0) / max(x1 - x0, 1e-30) * (W - 1)).astype(np.int32)
    py = np.rint((y - y0) / max(y1 - y0, 1e-30) * (H - 1)).astype(np.int32)
    m = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    r, g, b = to_rgb(color)
    rgba[py[m], px[m], 0] = r
    rgba[py[m], px[m], 1] = g
    rgba[py[m], px[m], 2] = b
    rgba[py[m], px[m], 3] = 1.0
    ax.imshow(rgba, origin='lower', extent=extent, interpolation='nearest',
              aspect='equal', zorder=zorder, resample=False)


def plot_pp_distortion_strip(tip_disp, scan_xs, scan_ys, heights, out_path, *,
                             bg=None, bg_cmap='magma', stride=4, color='lime',
                             title='', apos=None, show_atoms=False, dpi=140,
                             figsize_col=1.55, figsize_row=1.55, colorbar=True):
    """Height strip: optional BG (df/Fz/|dxy|) + every-nth relaxed PP xy pixels.

    SSOT of the classic ppafm ``plotDistortions`` mode (``by=stride``).
    """
    heights = np.asarray(heights, dtype=np.float64)
    n_h = len(heights)
    extent = scan_extent(scan_xs, scan_ys)
    fig, axes = plt.subplots(1, n_h, figsize=(figsize_col * n_h + 1.2, figsize_row + 0.8),
                             squeeze=False, dpi=dpi)
    for ih in range(n_h):
        ax = axes[0, ih]
        if bg is not None:
            arr = np.asarray(bg[:, :, ih], dtype=np.float64)
            vmin, vmax = afm_panel_clim(arr, pct=99.0, symmetric=False)
            im = ax.imshow(arr.T, origin='lower', cmap=bg_cmap, vmin=vmin, vmax=vmax,
                           aspect='equal', extent=extent)
            if colorbar:
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        else:
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            ax.set_aspect('equal')
        if show_atoms and apos is not None:
            overlay_afm_geometry(ax, apos=apos, show_bonds=False, show_cell=False, show_atoms=True,
                                 atom_ms=2.0, atom_alpha=0.55)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f'h={heights[ih]:.2f}Å', fontsize=8)
    fig.suptitle(title or f'PP relaxed xy every {int(stride)}th pixel ({color})', fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.canvas.draw()  # needed so overlay knows axes pixel size
    for ih in range(n_h):
        overlay_pp_relaxed_xy(axes[0, ih], tip_disp, scan_xs, scan_ys, ih,
                              stride=stride, color=color, extent=extent)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or '.', exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f'REVIEW: {out_path}')
    return out_path


# ═══════════════════════════════════════════════════════════════════════════════
# STM Computation Functions
# ═══════════════════════════════════════════════════════════════════════════════

def compute_stm(projector, eigvecs, eigvals, scan_xs, scan_ys, heights,
                norb_per_atom, orb_offsets, atoms_dict,
                lumo_offsets=None, mo_indices=None, field='ldos', use_exp_basis=True,
                exp_beta=1.0, exp_r0=3.0):
    """
    Compute STM signal by projecting LUMO orbitals with exponential radial decay.

    Args:
        projector: GridProjector instance
        eigvecs: (nstates, norb_total) eigenvector matrix
        eigvals: (nstates,) eigenvalue array
        scan_xs: (nx_s,) scan x coordinates
        scan_ys: (ny_s,) scan y coordinates
        heights: (nz_s,) probe heights
        norb_per_atom: (natoms,) orbital counts
        orb_offsets: (natoms+1,) orbital offsets
        atoms_dict: atom data dict
        lumo_offsets: list of HOMO offsets (e.g., [1,2,3] for HOMO+1,+2,+3)
        use_exp_basis: use exponential decay (True) or spline basis (False)
        exp_beta: exponential decay constant (Å^-1)
        exp_r0: reference distance (Å)

    Returns:
        stm_grid: (nx_s, ny_s, nz_s) STM signal (sum of LUMO^2)
    """
    nx_s, ny_s, nz_s = len(scan_xs), len(scan_ys), len(heights)

    homo_idx = None
    if mo_indices is not None:
        mo_list = [int(i) for i in mo_indices]
    else:
        if lumo_offsets is None:
            lumo_offsets = [1, 2, 3]
        # CAVEAT: never use eigvals<0 as HOMO for DFTB (see dftb_frontier_mo_indices).
        if atoms_dict is not None and 'type' in atoms_dict:
            homo_idx, _ = dftb_frontier_mo_indices(eigvals, atomTypes=atoms_dict['type'])
        else:
            raise ValueError(
                "STM: need atoms_dict['type'] for valence HOMO; "
                "eigvals<0 is wrong for DFTB (picks near-zero virtuals). "
                "See dftb_frontier_mo_indices / doc/Reports/STM_ExtendedBasis_OrbitalCompare.md")
        mo_list = [homo_idx + int(off) for off in lumo_offsets]

    nmo = int(eigvecs.shape[0])
    bad = [int(i) for i in mo_list if (int(i) < 0 or int(i) >= nmo)]
    if len(bad) > 0:
        raise ValueError(f"STM: MO indices out of range {bad}; valid=[0,{nmo-1}]")

    if field != 'ldos' and len(mo_list) != 1:
        raise ValueError(f"STM: field='{field}' requires exactly 1 MO, got mo_list={mo_list}")

    if homo_idx is None:
        print(f"  [STM] MOs: {mo_list}")
    else:
        print(f"  [STM] HOMO index: {homo_idx}, MOs: {mo_list}")

    # Generate 2D point grid for each height
    XX, YY = np.meshgrid(scan_xs, scan_ys, indexing='ij')
    stm_grid = np.zeros((nx_s, ny_s, nz_s), dtype=np.float32)

    for iz, h in enumerate(heights):
        points = np.stack([XX.ravel(), YY.ravel(), np.full_like(XX.ravel(), h)], axis=1)
        points = points.astype(np.float32)

        # Project each selected MO
        for imo_i, imo in enumerate(mo_list):
            coeffs = eigvecs[imo].astype(np.float32)
            if iz == 0 and imo_i == 0:
                cmin = float(np.min(coeffs)); cmax = float(np.max(coeffs)); cn = float(np.linalg.norm(coeffs))
                print(f"  [STM] coeffs MO#{imo}: min={cmin:+.3e} max={cmax:+.3e} norm={cn:.6f}")
            if use_exp_basis:
                psi = projector.project_orbital_dense_points_exp(
                    points, coeffs, norb_per_atom, orb_offsets, atoms_dict,
                    beta=exp_beta, r0=exp_r0
                )
            else:
                psi = projector.project_orbital_dense_points(
                    points, coeffs, norb_per_atom, orb_offsets, atoms_dict
                )
            psi_2d = psi.reshape(nx_s, ny_s)
            if field == 'psi':
                stm_grid[:, :, iz] += psi_2d
            elif field == 'psi2':
                stm_grid[:, :, iz] += psi_2d ** 2
            else:  # 'ldos'
                stm_grid[:, :, iz] += psi_2d ** 2

    print(f"  [STM] STM grid shape: {stm_grid.shape}, range: [{stm_grid.min():.4e}, {stm_grid.max():.4e}]")
    return stm_grid


def compute_stm_fgr(projector, eigvecs, eigvals, scan_xs, scan_ys, heights,
                    atoms_dict, basis_ang, enames, species_per_atom,
                    tables, tip_type0, name_to_smp,
                    mo_indices, *, tip_orbital='s', tip_elem='C',
                    mode='tau', rcut=15.0, taper_w=2.0,
                    degen_thresh_eV=0.005):
    """Standard (flat, constant-height) STM with the FGR transfer kernel (H−E·S).

    Mirrors ``compute_stm`` but uses ``project_mo_stm_fgr_slice`` (long-tail SK
    ``stm_fgr_sk_tau_scan_real``) instead of the legacy ``project_orbital_dense_points_exp``.
    ``tables/tip_type0/name_to_smp`` are prebuilt by ``_stm_fgr_prepare_tables``.

    When ``degen_thresh_eV > 0``, each requested MO is expanded to its near-degenerate
    cluster (|E−E0| ≤ thresh) and I is summed over the union — the physically correct
    sum over a degenerate manifold (PTCDA HOMO 1.8 meV split etc.). Set 0 to disable.

    ``field`` is not accepted: FGR always returns intensity I=|c_t†(H−ES)c_s|² (ldos-like).

    Returns:
        stm_grid: (nx_s, ny_s, nz_s) FGR STM intensity
    """
    mo_list = [int(i) for i in mo_indices]
    nmo = int(eigvecs.shape[0])
    bad = [int(i) for i in mo_list if (int(i) < 0 or int(i) >= nmo)]
    if len(bad) > 0:
        raise ValueError(f"STM(FGR): MO indices out of range {bad}; valid=[0,{nmo-1}]")

    degen_thresh = float(degen_thresh_eV)
    if degen_thresh > 0:
        ev = np.asarray(eigvals, dtype=np.float64)
        expanded = set(mo_list)
        for m in list(mo_list):
            E0 = float(ev[m])
            expanded.update(i for i in range(len(ev)) if abs(float(ev[i]) - E0) <= degen_thresh)
        mo_list = sorted(expanded)
    n_partners = len(mo_list) - len(mo_indices)
    print(f"  [STM(FGR)] MOs={mo_list}  mode={mode}  rcut={rcut}  taper_w={taper_w}")
    if n_partners > 0:
        print(f"  [STM(FGR)] summing I over {len(mo_list)} MOs (degen thresh={degen_thresh} eV, +{n_partners} partners)")

    nx_s, ny_s, nz_s = len(scan_xs), len(scan_ys), len(heights)
    stm_grid = np.zeros((nx_s, ny_s, nz_s), dtype=np.float32)
    for iz, h in enumerate(heights):
        for imo in mo_list:
            arr = project_mo_stm_fgr_slice(
                projector, eigvecs[imo], atoms_dict, basis_ang, enames, species_per_atom,
                scan_xs, scan_ys, float(h), tables, tip_type0, name_to_smp,
                E_tunnel_Ha=float(eigvals[imo]), tip_orbital=tip_orbital, tip_elem=tip_elem,
                mode=mode, rcut=float(rcut), taper_w=float(taper_w), intensity=True)
            stm_grid[:, :, iz] += arr
        if iz == 0:
            print(f"  [STM(FGR)] z={h:.3f} Å  I range=[{stm_grid[:,:,iz].min():.3e},"
                  f"{stm_grid[:,:,iz].max():.3e}]")
    print(f"  [STM(FGR)] STM grid shape: {stm_grid.shape}, range: "
          f"[{stm_grid.min():.4e}, {stm_grid.max():.4e}]")
    return stm_grid


def compute_bond_resolved_stm(projector, eigvecs, eigvals, scan_xs, scan_ys, heights,
                              tip_disp, norb_per_atom, orb_offsets, atoms_dict,
                              lumo_offsets=None, mo_indices=None, field='ldos', use_exp_basis=True,
                              exp_beta=1.0, exp_r0=3.0):
    """
    Compute bond-resolved STM: STM at tip-displaced positions.

    The AFM relaxation displaces the tip laterally (dx, dy). This function
    computes the STM signal at these displaced positions, simulating the
    effect of CO tip bending on the STM image.

    Args:
        tip_disp: dict with 'dx' and 'dy' arrays (nx_s, ny_s, nz_s)
        [other args same as compute_stm]

    Returns:
        stm_grid: (nx_s, ny_s, nz_s) STM signal at displaced positions
    """
    homo_idx = None
    if mo_indices is not None:
        mo_list = [int(i) for i in mo_indices]
    else:
        if lumo_offsets is None:
            lumo_offsets = [1, 2, 3]
        # CAVEAT: never use eigvals<0 as HOMO for DFTB (see dftb_frontier_mo_indices).
        if atoms_dict is not None and 'type' in atoms_dict:
            homo_idx, _ = dftb_frontier_mo_indices(eigvals, atomTypes=atoms_dict['type'])
        else:
            raise ValueError(
                "BR-STM: need atoms_dict['type'] for valence HOMO; "
                "eigvals<0 is wrong for DFTB. See dftb_frontier_mo_indices.")
        mo_list = [homo_idx + int(off) for off in lumo_offsets]

    nmo = int(eigvecs.shape[0])
    bad = [int(i) for i in mo_list if (int(i) < 0 or int(i) >= nmo)]
    if len(bad) > 0:
        raise ValueError(f"BR-STM: MO indices out of range {bad}; valid=[0,{nmo-1}]")

    if field != 'ldos' and len(mo_list) != 1:
        raise ValueError(f"BR-STM: field='{field}' requires exactly 1 MO, got mo_list={mo_list}")

    if homo_idx is None:
        print(f"  [BR-STM] MOs: {mo_list}")
    else:
        print(f"  [BR-STM] HOMO index: {homo_idx}, MOs: {mo_list}")
    print(f"  [BR-STM] Applying tip displacement from AFM relaxation")

    nx_s = len(scan_xs)
    ny_s = len(scan_ys)
    nz_s = len(heights)

    XX, YY = np.meshgrid(scan_xs, scan_ys, indexing='ij')
    stm_grid = np.zeros((nx_s, ny_s, nz_s), dtype=np.float32)

    for iz, h in enumerate(heights):
        # Apply displacement to grid positions
        X_disp = XX + tip_disp['dx'][:, :, iz]
        Y_disp = YY + tip_disp['dy'][:, :, iz]

        points = np.stack([X_disp.ravel(), Y_disp.ravel(), np.full_like(X_disp.ravel(), h)], axis=1)
        points = points.astype(np.float32)

        # Project each selected MO at displaced positions
        for imo_i, imo in enumerate(mo_list):
            coeffs = eigvecs[imo].astype(np.float32)
            if iz == 0 and imo_i == 0:
                cmin = float(np.min(coeffs)); cmax = float(np.max(coeffs)); cn = float(np.linalg.norm(coeffs))
                print(f"  [BR-STM] coeffs MO#{imo}: min={cmin:+.3e} max={cmax:+.3e} norm={cn:.6f}")
            if use_exp_basis:
                psi = projector.project_orbital_dense_points_exp(
                    points, coeffs, norb_per_atom, orb_offsets, atoms_dict,
                    beta=exp_beta, r0=exp_r0
                )
            else:
                psi = projector.project_orbital_dense_points(
                    points, coeffs, norb_per_atom, orb_offsets, atoms_dict
                )
            psi_2d = psi.reshape(nx_s, ny_s)
            if field == 'psi':
                stm_grid[:, :, iz] += psi_2d
            elif field == 'psi2':
                stm_grid[:, :, iz] += psi_2d ** 2
            else:
                stm_grid[:, :, iz] += psi_2d ** 2

    print(f"  [BR-STM] STM grid shape: {stm_grid.shape}, range: [{stm_grid.min():.4e}, {stm_grid.max():.4e}]")
    return stm_grid


def compute_bond_resolved_stm_fgr(projector, eigvecs, eigvals, scan_xs, scan_ys, heights,
                                  tip_disp, atoms_dict, basis_ang, enames, species_per_atom,
                                  tables, tip_type0, name_to_smp,
                                  mo_indices, *, tip_orbital='s', tip_elem='C',
                                  mode='tau', rcut=15.0, taper_w=2.0,
                                  degen_thresh_eV=0.0, degen_partner_count=0):
    """Bond-resolved STM with the FGR transfer kernel (H−E·S) at displaced tip positions.

    Like ``compute_bond_resolved_stm`` but uses ``stm_fgr_sk_tau_scan_real`` instead of
    the legacy ``project_orbital_dense_points_exp``. The AFM relaxation displaces the tip
    laterally (dx, dy); the FGR kernel evaluates M = c_t†(H−ES)c_s at the displaced
    tip centers, so the bond-resolved contrast reflects the physically correct tunneling
    matrix element distorted by CO bending.

    Args:
        tip_disp: dict with 'dx' and 'dy' arrays (nx_s, ny_s, nz_s)
        tables, tip_type0, name_to_smp: prebuilt by ``_stm_fgr_prepare_tables``
        mo_indices: list of MO indices to sum (caller handles degeneracy clustering)
        degen_thresh_eV, degen_partner_count: only used for the log line

    Returns:
        stm_grid: (nx_s, ny_s, nz_s) FGR STM intensity at displaced positions
    """
    mo_list = [int(i) for i in mo_indices]
    nmo = int(eigvecs.shape[0])
    bad = [int(i) for i in mo_list if (int(i) < 0 or int(i) >= nmo)]
    if len(bad) > 0:
        raise ValueError(f"BR-STM(FGR): MO indices out of range {bad}; valid=[0,{nmo-1}]")
    print(f"  [BR-STM(FGR)] MOs={mo_list}  mode={mode}  rcut={rcut}  taper_w={taper_w}")
    if degen_partner_count > 0:
        print(f"  [BR-STM(FGR)] summing I over {len(mo_list)} MOs (degen thresh={degen_thresh_eV} eV)")
    print(f"  [BR-STM(FGR)] Applying tip displacement from AFM relaxation")

    nx_s, ny_s, nz_s = len(scan_xs), len(scan_ys), len(heights)
    XX, YY = np.meshgrid(scan_xs, scan_ys, indexing='ij')
    stm_grid = np.zeros((nx_s, ny_s, nz_s), dtype=np.float32)

    for iz, h in enumerate(heights):
        X_disp = XX + tip_disp['dx'][:, :, iz]
        Y_disp = YY + tip_disp['dy'][:, :, iz]
        for imo in mo_list:
            arr = project_mo_stm_fgr_points(
                projector, eigvecs[imo], atoms_dict, basis_ang, enames, species_per_atom,
                X_disp, Y_disp, float(h), tables, tip_type0, name_to_smp,
                E_tunnel_Ha=float(eigvals[imo]), tip_orbital=tip_orbital, tip_elem=tip_elem,
                mode=mode, rcut=rcut, taper_w=taper_w, intensity=True)
            stm_grid[:, :, iz] += arr
        if iz == 0:
            print(f"  [BR-STM(FGR)] z={h:.3f} Å  I range=[{stm_grid[:,:,iz].min():.3e},"
                  f"{stm_grid[:,:,iz].max():.3e}]")

    print(f"  [BR-STM(FGR)] STM grid shape: {stm_grid.shape}, range: "
          f"[{stm_grid.min():.4e}, {stm_grid.max():.4e}]")
    return stm_grid


def project_mo_stm_fgr_points(projector, mo_coeff, atoms_dict, basis_ang, enames, species_per_atom,
                              X_disp, Y_disp, z_A, tables, tip_type0, name_to_smp,
                              E_tunnel_Ha, *, tip_orbital='s', tip_elem='C',
                              mode='tau', rcut=15.0, taper_w=2.0, intensity=True):
    """FGR STM current at arbitrary (non-grid) tip positions — used by BR-STM.

    ``X_disp``, ``Y_disp`` are 2D arrays (nx, ny) of tip xy coordinates (already
    displaced by AFM relaxation). The z coordinate is the scalar ``z_A``.
    """
    from spammm.quantum.DFTB.DFTBplusParser import evec_to_kernel_coeffs
    tip_orbital = str(tip_orbital).lower()
    if tip_orbital not in STM_TIP_ORBITALS:
        raise ValueError(f"tip_orbital must be one of {tuple(STM_TIP_ORBITALS)}, got {tip_orbital!r}")
    if mode not in ('tau', 'S', 'H'):
        raise ValueError(f"mode must be tau|S|H, got {mode!r}")
    natoms = len(enames)
    coeffs_smp = evec_to_kernel_coeffs(
        np.asarray(mo_coeff, dtype=np.float64).ravel(), natoms,
        species_per_atom, list(enames), basis_ang)
    coeffs_tip = np.tile(STM_TIP_ORBITALS[tip_orbital], (1, 1))
    nx, ny = X_disp.shape
    tip_centers = np.stack(
        [X_disp.ravel(), Y_disp.ravel(), np.full(X_disp.size, float(z_A))], axis=1).astype(np.float32)
    tip_pos_rel = np.zeros((1, 3), dtype=np.float32)
    smp_pos = np.asarray(atoms_dict['pos'][:natoms], dtype=np.float32)
    tip_atom_type = np.array([int(tip_type0)], dtype=np.int32)
    smp_atom_type = np.array([name_to_smp[enames[i]] for i in range(natoms)], dtype=np.int32)

    H4, Hpi = tables['H4'], tables['Hpp_pi']
    S4, Spi = tables['S4'], tables['Spp_pi']
    if mode == 'S':
        tau4, taupi = S4, Spi
    elif mode == 'H':
        tau4, taupi = H4, Hpi
    else:
        tau4, taupi = projector.build_stm_transfer_sk_tables_gpu(
            H4, Hpi, S4, Spi, float(E_tunnel_Ha))

    t, I, _np = projector.stm_fgr_sk_tau_scan_real(
        tip_centers, tip_pos_rel, smp_pos,
        tip_atom_type, smp_atom_type,
        tables['pair_map'], tables['n_sample_types'],
        coeffs_tip, coeffs_smp,
        tau4, taupi, tables['n_r'], tables['r_grid0'], tables['inv_dr'],
        rcut=float(rcut), taper_w=float(taper_w))
    return (I if intensity else t).reshape(nx, ny)


def run_br_stm_afm_panel(atomPos, enames, outdir, *,
                         basis='3ob-3-1', step=0.1, margin=4.0, z_extra=6.0,
                         scan_range=3.0, scan_step=None,
                         h_min=3.7, h_max=4.7, h_step=0.1, amp=1.0, amp_align=True,
                         stm_heights=(0.5, 1.5, 2.5),
                         K_LAT_Nm=0.5, K_RAD=20.0, bond_length=3.0,
                         mo_relative=(0, 1), field='psi2',
                         projection='prolonged',
                         tip_mode='co', pauli_A=None, pauli_beta=None, C6_CO=30.0,
                         df_cmap='gray', fz_cmap='seismic', stm_cmap='viridis',
                         scale='per_image', show_atoms=True, force_recompute=False,
                         pp_stride=4,
                         stm_mode='overlap', tip_orbital='s', tip_elem='C',
                         eh_K=1.75, rcut=15.0, taper_w=2.0, degen_thresh_eV=0.005):
    """Three-stage BR-STM campaign (separate figures; do not mash STM into AFM strip).

    Stage 1 — pure STM (orbital identity), prolonged STO, ``use_exp_basis=False``.
              One row per requested MO (never auto-sum near-deg partners).
    Stage 2 — AFM df + Fz(amp-align) + |dxy|; plus ppafm-style every-nth PP xy dots.
    Stage 3 — flat STM vs BR-STM vs |Δ| at Fz heights (closer → larger PP bend).
              When ``stm_mode='fgr'``, uses the FGR transfer kernel (H−E·S) instead
              of the legacy overlap-exp kernel, and sums I over degenerate MO clusters.

    Returns dict with paths ``png_stm``, ``png_afm``, ``png_pp_dots``, ``png_brstm``.
    """
    import matplotlib
    matplotlib.use('Agg')
    from spammm.SPM import AFM as afm_mod
    from spammm.SPM.ModularPipeline import ModularAFMPipeline
    from spammm.config_utils import get_dftb_basis_path
    from spammm.quantum.DFTB.DFTBplusParser import (
        parse_wfc_hsd, convert_wfc_to_species_list_ang, make_slater_tail_species_list,
    )

    atomPos = np.asarray(atomPos, dtype=np.float64)
    enames = list(enames)
    os.makedirs(outdir, exist_ok=True)
    if scan_step is None:
        scan_step = float(step)
    projection = str(projection).lower()
    if projection not in ('stock', 'prolonged'):
        raise ValueError(f"projection must be 'stock' or 'prolonged', got {projection!r}")

    h_df, h_Fz, h_scan = afm_df_height_stacks(h_min, h_max, h_step, amp=amp, amp_align=amp_align)
    h_stm = np.asarray(stm_heights, dtype=np.float32)
    print(f"[BR-STM] Stage heights: STM_pure={list(h_stm)}  "
          f"AFM df=[{float(h_df[0]):.2f},{float(h_df[-1]):.2f}]  "
          f"Fz/BR=[{float(h_Fz[0]):.2f},{float(h_Fz[-1]):.2f}]  scan=[{float(h_scan[0]):.2f},{float(h_scan[-1]):.2f}]")

    pipe = ModularAFMPipeline(
        xyz_file=None, output_dir=outdir, atomPos=atomPos, enames=enames,
        basis=basis, slako_prefix=basis, tip_mode=tip_mode,
        step=float(step), margin=float(margin), z_extra=float(z_extra),
        scan_range=float(scan_range), scan_step=float(scan_step),
        height_range=(float(h_scan[0]), float(h_scan[-1]) + 0.5 * float(h_step)),
        height_step=float(h_step),
        work_dir=os.path.join(outdir, 'dftb_work'), backend='dftb',
    )
    pipe.heights = np.asarray(h_scan, dtype=np.float64)
    pipe.cache_stage3 = os.path.join(outdir, f'cache_stage3_potentials_{projection}.npz')
    pipe.cache_stage4 = os.path.join(outdir, f'cache_stage4_relax_{projection}.npz')

    pa = dict(afm_mod.PAULI_FITTED_DEFAULTS.get(basis, afm_mod.PAULI_FITTED_DEFAULTS['3ob-3-1']))
    if pauli_A is not None:
        pa['A'] = float(pauli_A)
    if pauli_beta is not None:
        pa['beta'] = float(pauli_beta)

    dm, eigvecs, eigvals = pipe.stage1_scf(force_recompute=force_recompute)
    rho_scf_stock, rho_na, rho_diff_stock = pipe.stage2_project(dm, force_recompute=force_recompute)

    basis_hsd = get_dftb_basis_path(basis)
    basis_data = parse_wfc_hsd(basis_hsd)
    basis_ang = convert_wfc_to_species_list_ang(basis_data, resolution_bohr=0.04)
    prol_ang = make_slater_tail_species_list(basis_ang)
    sto_ang = prol_ang if projection == 'prolonged' else basis_ang

    # ── AFM dual basis (prolonged Pauli / stock ES) ──────────────────────────
    if projection == 'prolonged':
        print("[BR-STM] AFM dual basis: prolonged Pauli ρ / stock Δρ→ES")
        _set_projector_species_basis(pipe.projector, pipe.atoms_dict, prol_ang, rc_max=6.0)
        rho_scf_pauli = pipe.projector.project_density_dense(
            dm.astype(np.float32), pipe.norb_per_atom, pipe.orb_offsets, pipe.atoms_dict, pipe.grid_spec)
        if hasattr(pipe.projector, 'queue'):
            pipe.projector.queue.finish()
    else:
        rho_scf_pauli = rho_scf_stock
        _set_projector_species_basis(pipe.projector, pipe.atoms_dict, basis_ang, rc_max=6.0)

    V_ES, E_pauli, E_ES, E_vdw, F_total = pipe.stage3_potentials(
        rho_scf_pauli, rho_na, rho_diff_stock, force_recompute=force_recompute,
        pauli_params={'A': pa['A'], 'beta': pa['beta']},
        vdw_params={'C6_CO': float(C6_CO)},
    )
    K_LAT = afm_mod.stiffness_Nm_to_eVA2(float(K_LAT_Nm))
    s4_force = bool(force_recompute) or (not os.path.exists(pipe.cache_stage4))
    if (not s4_force) and os.path.exists(pipe.cache_stage4):
        if int(np.load(pipe.cache_stage4)['FEs_relax'].shape[2]) != int(len(h_scan)):
            s4_force = True
    _df_legacy, tip_disp, FEs_relax = pipe.stage4_relax(
        F_total, force_recompute=s4_force,
        relax_params={'K_LAT': K_LAT, 'K_RAD': float(K_RAD), 'bond_length': float(bond_length)},
        ppm_mode=True,
    )
    del _df_legacy, V_ES, E_pauli, E_ES, E_vdw

    Fz_full = np.asarray(FEs_relax[:, :, :, 2], dtype=np.float32)
    dz = float(h_scan[1] - h_scan[0])
    df_full = afm_mod.compute_df_amp(Fz_full, dz, amp=float(amp))
    idx_df = [int(np.argmin(np.abs(h_scan - h))) for h in h_df]
    idx_Fz = [int(np.argmin(np.abs(h_scan - h))) for h in h_Fz]
    df = df_full[:, :, idx_df]
    Fz = Fz_full[:, :, idx_Fz]
    tip_disp_df = {'dx': tip_disp['dx'][:, :, idx_df], 'dy': tip_disp['dy'][:, :, idx_df]}
    tip_disp_Fz = {'dx': tip_disp['dx'][:, :, idx_Fz], 'dy': tip_disp['dy'][:, :, idx_Fz]}
    dxy_df = np.hypot(tip_disp_df['dx'], tip_disp_df['dy']).astype(np.float32)
    dxy_Fz = np.hypot(tip_disp_Fz['dx'], tip_disp_Fz['dy']).astype(np.float32)
    print(f"[BR-STM] |dxy| max @df-h={float(dxy_df.max()):.3f}Å  @Fz-h={float(dxy_Fz.max()):.3f}Å")

    homo, lumo = dftb_frontier_mo_indices(eigvals, atomTypes=pipe.atoms_dict['type'])
    mo_list = [int(homo) + int(d) for d in mo_relative]
    ev = np.asarray(eigvals, dtype=np.float64)
    for imo in mo_list:
        E0 = float(ev[imo])
        partners = [i for i in range(len(ev)) if abs(float(ev[i]) - E0) <= 0.002]
        if len(partners) > 1:
            print(f"[BR-STM] WARNING: MO#{imo} near-deg with {partners} "
                  f"(DFTB may break symmetry). Plotting alone — pass partners via --mo to sum.")
    print(f"[BR-STM] HOMO={homo} E={float(eigvals[homo])*27.2114:.3f} eV  "
          f"LUMO={lumo} E={float(eigvals[lumo])*27.2114:.3f} eV  MOs={mo_list}")

    extent = scan_extent(pipe.scan_xs, pipe.scan_ys)
    amp_f = float(amp)

    def _mo_ylab(imo):
        if imo == homo:
            return f'HOMO\n#{imo}'
        if imo == lumo:
            return f'LUMO\n#{imo}'
        if imo < homo:
            return f'HOMO{imo - homo}\n#{imo}'
        return f'LUMO+{imo - lumo}\n#{imo}'

    # ═══════════════ Stage 1: pure STM (working prolonged-STO path) ═══════════
    print("\n[BR-STM] === Stage 1: pure STM (prolonged STO, use_exp_basis=False) ===")
    _set_projector_species_basis(pipe.projector, pipe.atoms_dict, sto_ang, rc_max=6.0)
    stm_rows = {}
    row_specs_stm = []
    for imo in mo_list:
        key = f'mo{imo}'
        stm_1 = compute_stm(
            pipe.projector, eigvecs, eigvals, pipe.scan_xs, pipe.scan_ys, h_stm,
            pipe.norb_per_atom, pipe.orb_offsets, pipe.atoms_dict,
            mo_indices=[imo], field=field, use_exp_basis=False,
        )
        stm_rows[key] = {'stm': stm_1}
        row_specs_stm.append(('stm', key, _mo_ylab(imo), stm_cmap))
        print(f"  pure STM MO#{imo} @h={list(h_stm)} range=[{stm_1.min():.3e},{stm_1.max():.3e}]")
    png_stm = os.path.join(outdir, '01_stm_pure.png')
    plot_afm_variant_height_strip(
        stm_rows, row_specs_stm, h_stm, png_stm, scale='per_image',
        title=(f'Stage 1 — pure STM  {basis}/{projection} STO  field={field}  '
               f'(same path as stm panel; no PP, no exp tails)'),
        dpi=140, apos=atomPos if show_atoms else None, show_atoms=show_atoms,
        extent=extent, amp=None, amp_align=False, figsize_row=1.4,
    )

    # ═══════════════ Stage 2: df + Fz + |dxy| ═════════════════════════════════
    print("\n[BR-STM] === Stage 2: AFM df / Fz / tip |dxy| ===")
    # z-reference = h_Fz (probe atom O center, unrelaxed). See doc/figures/z_reference_geometry.svg
    # df extracted at h_df = h_Fz + amp; contrast dominated by closest approach at h_Fz.
    variants_afm = {'pipe': {'df': df, 'Fz': Fz, 'dxy': dxy_Fz}}
    row_specs_afm = [
        ('df', 'pipe', f'df\n({projection})\namp={amp_f:.1f}', df_cmap),
        ('Fz', 'pipe', 'Fz', fz_cmap),
        ('dxy', 'pipe', '|dxy|', 'magma'),
    ]
    png_afm = os.path.join(outdir, '02_afm_df_tipdisp.png')
    plot_afm_variant_height_strip(
        variants_afm, row_specs_afm, h_Fz, png_afm,
        scale=scale if scale in ('per_image', 'per_column', 'common') else 'per_image',
        title=(f'Stage 2 — AFM  tip={tip_mode} K_LAT={K_LAT_Nm:.2f} N/m L={bond_length:.1f}Å  '
               f'z = h_Fz (O center); df: Giessibl amp={amp_f:.1f} (closest approach = h_Fz)'),
        dpi=140, apos=atomPos if show_atoms else None, show_atoms=show_atoms,
        extent=extent, amp=None, amp_align=False, figsize_row=1.3,
        long_axis_vertical=True, tight=True,
    )
    # also full tip_disp gallery at Fz heights (where bending is large)
    plot_tip_displacement(tip_disp_Fz, pipe.scan_xs, pipe.scan_ys, h_Fz, outdir,
                          prefix='02_tip_disp_Fz_heights')
    # classic ppafm plotDistortions: every-nth relaxed PP xy as tiny red dots
    png_pp = os.path.join(outdir, '02_pp_xy_dots.png')
    plot_pp_distortion_strip(
        tip_disp_Fz, pipe.scan_xs, pipe.scan_ys, h_Fz, png_pp,
        bg=dxy_Fz, bg_cmap='magma', stride=int(pp_stride), color='lime',
        title=(f'Stage 2b — relaxed PP xy every {int(pp_stride)}th pixel (lime, 1px) on |dxy|  '
               f'(ppafm plotDistortions)'),
        apos=atomPos if show_atoms else None, show_atoms=show_atoms, dpi=140,
    )

    # ═══════════════ Stage 3: STM vs BR-STM at Fz heights (PP effect) ═════════
    print("\n[BR-STM] === Stage 3: STM flat vs BR-STM at Fz heights (PP bend) ===")
    # Prefer LUMO for BR-STM when present: DFTB HOMO is often a broken-symmetry
    # partner of a near-degenerate pair (see frontier_diag). Orbital identity first.
    if int(lumo) in mo_list:
        imo_br = int(lumo)
    else:
        imo_br = int(mo_list[0])
    print(f"[BR-STM] Stage3 BR compare MO#{imo_br} ({'LUMO' if imo_br == lumo else 'from --mo'})")

    # Degenerate cluster for imo_br (sum I over near-degenerate manifold)
    ev = np.asarray(eigvals, dtype=np.float64)
    degen_thresh = float(degen_thresh_eV)
    if degen_thresh > 0:
        E0 = float(ev[imo_br])
        br_cluster = [i for i in range(len(ev)) if abs(float(ev[i]) - E0) <= degen_thresh]
    else:
        br_cluster = [int(imo_br)]
    if len(br_cluster) > 1:
        print(f"[BR-STM] degen cluster for MO#{imo_br}: {br_cluster} "
              f"(thresh={degen_thresh} eV) → summing I over cluster")

    if stm_mode == 'fgr':
        # Build FGR tables once (prolonged STO long-tail SK)
        from spammm.quantum.DFTB.DFTBplusParser import (
            make_slater_tail_species_list, prolonged_sto_params,
        )
        print(f"[BR-STM] Stage3 STM mode=fgr  K={eh_K}  tip_elem={tip_elem}  "
              f"rcut={rcut}  taper_w={taper_w}  tip_orbital={tip_orbital}")
        sample_elems = sorted(set(enames))
        tables, tip_type0_fgr, name_to_smp, _prol, _sto = _stm_fgr_prepare_tables(
            pipe.projector, os.path.join(outdir, 'dftb_work'), basis_ang,
            tip_elem=tip_elem, K=float(eh_K), rcut_table=float(rcut),
            sample_elems=sample_elems)
        # atoms_dict from setup_gridprojector_from_dftb lacks species_per_atom/names;
        # rebuild from enames (each atom is its own species index, species_names=enames).
        species_per_atom = list(range(len(enames)))
        # Flat STM (no displacement) via FGR
        stm_flat = np.zeros((len(pipe.scan_xs), len(pipe.scan_ys), len(h_Fz)), dtype=np.float32)
        XX0, YY0 = np.meshgrid(pipe.scan_xs, pipe.scan_ys, indexing='ij')
        for iz, h in enumerate(h_Fz):
            for imo in br_cluster:
                arr = project_mo_stm_fgr_points(
                    pipe.projector, eigvecs[imo], pipe.atoms_dict, basis_ang, enames,
                    species_per_atom, XX0, YY0, float(h), tables, tip_type0_fgr, name_to_smp,
                    E_tunnel_Ha=float(ev[imo]), tip_orbital=tip_orbital, tip_elem=tip_elem,
                    mode='tau', rcut=float(rcut), taper_w=float(taper_w), intensity=True)
                stm_flat[:, :, iz] += arr
        # BR-STM (displaced tip) via FGR
        br_stm = compute_bond_resolved_stm_fgr(
            pipe.projector, eigvecs, eigvals, pipe.scan_xs, pipe.scan_ys, h_Fz,
            tip_disp_Fz, pipe.atoms_dict, basis_ang, enames, species_per_atom,
            tables, tip_type0_fgr, name_to_smp, mo_indices=br_cluster,
            tip_orbital=tip_orbital, tip_elem=tip_elem, mode='tau',
            rcut=float(rcut), taper_w=float(taper_w),
            degen_thresh_eV=degen_thresh, degen_partner_count=len(br_cluster) - 1)
        stage3_title_extra = f'FGR H−ES  K={eh_K}  tip={tip_orbital}/{tip_elem}'
    else:
        _set_projector_species_basis(pipe.projector, pipe.atoms_dict, sto_ang, rc_max=6.0)
        stm_flat = compute_stm(
            pipe.projector, eigvecs, eigvals, pipe.scan_xs, pipe.scan_ys, h_Fz,
            pipe.norb_per_atom, pipe.orb_offsets, pipe.atoms_dict,
            mo_indices=[imo_br], field=field, use_exp_basis=True, exp_beta=1.0, exp_r0=3.0,
        )
        br_stm = compute_bond_resolved_stm(
            pipe.projector, eigvecs, eigvals, pipe.scan_xs, pipe.scan_ys, h_Fz,
            tip_disp_Fz, pipe.norb_per_atom, pipe.orb_offsets, pipe.atoms_dict,
            mo_indices=[imo_br], field=field, use_exp_basis=True, exp_beta=1.0, exp_r0=3.0,
        )
        stage3_title_extra = 'exp tails for vacuum amp'
    stm_diff = np.abs(br_stm - stm_flat).astype(np.float32)
    print(f"  MO#{imo_br}: STM=[{stm_flat.min():.3e},{stm_flat.max():.3e}]  "
          f"BR=[{br_stm.min():.3e},{br_stm.max():.3e}]  |Δ|max={float(stm_diff.max()):.3e}")
    variants_br = {'pipe': {'stm': stm_flat, 'br_stm': br_stm, 'dxy': dxy_Fz}}
    br_label = f'BR-STM\n{_mo_ylab(imo_br)}'
    if len(br_cluster) > 1:
        br_label = f'BR-STM×{len(br_cluster)}\n{_mo_ylab(imo_br)}'
    row_specs_br = [
        ('stm', 'pipe', f'STM flat\n{_mo_ylab(imo_br)}', stm_cmap),
        ('br_stm', 'pipe', br_label, stm_cmap),
        ('dxy', 'pipe', '|dxy|', 'magma'),
    ]
    png_br = os.path.join(outdir, '03_brstm_vs_stm.png')
    plot_afm_variant_height_strip(
        variants_br, row_specs_br, h_Fz, png_br, scale='per_image',
        title=(f'Stage 3 — BR-STM vs flat STM @ Fz heights  MO#{imo_br}  '
               f'|dxy|_max={float(dxy_Fz.max()):.2f}Å  ({stage3_title_extra})'),
        dpi=140, apos=atomPos if show_atoms else None, show_atoms=show_atoms,
        extent=extent, amp=None, amp_align=False, figsize_row=1.25,
    )

    npz_path = os.path.join(outdir, 'brstm_stages.npz')
    np.savez_compressed(
        npz_path, df=df, Fz=Fz, dxy_df=dxy_df, dxy_Fz=dxy_Fz,
        stm_flat_Fz=stm_flat, br_stm_Fz=br_stm, stm_diff_Fz=stm_diff,
        heights_df=h_df, heights_Fz=h_Fz, heights_stm=h_stm, heights_scan=h_scan,
        scan_xs=pipe.scan_xs, scan_ys=pipe.scan_ys,
        tip_disp_dx_Fz=tip_disp_Fz['dx'], tip_disp_dy_Fz=tip_disp_Fz['dy'],
        eigvals=eigvals, mo_list=np.asarray(mo_list, dtype=np.int32),
        mo_br=np.int32(imo_br), homo=np.int32(homo), lumo=np.int32(lumo),
        br_cluster=np.asarray(br_cluster, dtype=np.int32),
        atomPos=atomPos, projection=np.asarray(projection),
        stm_mode=np.asarray(stm_mode), tip_orbital=np.asarray(tip_orbital),
        tip_elem=np.asarray(tip_elem), eh_K=np.float32(eh_K),
        rcut=np.float32(rcut), taper_w=np.float32(taper_w),
        degen_thresh_eV=np.float32(degen_thresh_eV),
    )
    summary = os.path.join(outdir, 'SUMMARY.out')
    with open(summary, 'w') as f:
        f.write('BR-STM three-stage campaign\n')
        f.write(f'basis={basis} projection={projection} tip={tip_mode} field={field}\n')
        f.write(f'HOMO={homo} LUMO={lumo} Stage1 MOs={mo_list} Stage3 MO={imo_br}\n')
        f.write(f'Stage1 STM heights={list(h_stm)} prolonged STO use_exp=False\n')
        f.write(f'Stage2 AFM df=[{h_min},{h_max}] Fz amp_align={amp_align} amp={amp}\n')
        f.write(f'Stage3 BR-STM at Fz heights |dxy|_max={float(dxy_Fz.max()):.3f}Å\n')
        f.write(f'REVIEW: {png_stm}\nREVIEW: {png_afm}\nREVIEW: {png_pp}\nREVIEW: {png_br}\n')
        f.write(f'REVIEW: {os.path.join(outdir, "02_tip_disp_Fz_heights.png")}\n')
        f.write(f'REVIEW: {npz_path}\n')
    print(f'REVIEW: {png_stm}')
    print(f'REVIEW: {png_afm}')
    print(f'REVIEW: {png_pp}')
    print(f'REVIEW: {png_br}')
    print(f'REVIEW: {summary}')
    return {
        'df': df, 'Fz': Fz, 'dxy_df': dxy_df, 'dxy_Fz': dxy_Fz,
        'stm_flat': stm_flat, 'br_stm': br_stm, 'stm_diff': stm_diff,
        'heights': h_df, 'heights_Fz': h_Fz, 'heights_stm': h_stm,
        'scan_xs': pipe.scan_xs, 'scan_ys': pipe.scan_ys,
        'mo_list': mo_list, 'mo_br': imo_br, 'homo': homo, 'lumo': lumo,
        'png_stm': png_stm, 'png_afm': png_afm, 'png_pp_dots': png_pp, 'png_brstm': png_br,
        'out_png': png_br, 'npz': npz_path, 'summary': summary,
        'pipe': pipe, 'projection': projection,
    }


def _set_projector_species_basis(projector, atoms_dict, species_list_ang, *, rc_max=None, max_shells=None):
    """Reload/update STO radial table + atom Rcut for orbital projection.

    Always load with rc_max covering prolonged tails (default ≥6 Å) so stock→prolonged
    swaps via the same n_nodes grid; then Rcut matches per-atom orbital cutoffs.
    """
    if rc_max is None:
        rc_max = max(float(orb['cutoff']) for sp in species_list_ang for orb in sp['orbitals'])
        rc_max = max(rc_max, 6.0)
    if max_shells is None:
        max_shells = projector.basis_meta.get('max_shells', 2) if getattr(projector, 'basis_meta', None) else 2
    projector.load_basis_sto(species_list_ang, rc_max=rc_max, max_shells=max_shells)
    sp_by_nz = {sp['atomic_number']: sp for sp in species_list_ang}
    cutoffs = []
    for Z in atoms_dict['type']:
        sp = sp_by_nz[int(Z)]
        cutoffs.append(max(float(orb['cutoff']) for orb in sp['orbitals']))
    atoms_dict['Rcut'] = np.asarray(cutoffs, dtype=np.float64)
    return atoms_dict


# DFTB+/mio/3ob valence electrons per element (SCC filling). Not Z!
DFTB_VALENCE_ELEC = {'H': 1, 'C': 4, 'N': 5, 'O': 6, 'F': 7, 'P': 5, 'S': 6, 'Cl': 7, 'Br': 7, 'I': 7}


def dftb_n_valence_electrons(enames=None, atomTypes=None):
    """Total valence electrons for DFTB occupation (closed-shell → n_occ = n_elec//2)."""
    if enames is not None:
        return int(sum(DFTB_VALENCE_ELEC[str(e)] for e in enames))
    if atomTypes is not None:
        inv = {1: 'H', 6: 'C', 7: 'N', 8: 'O', 9: 'F', 15: 'P', 16: 'S', 17: 'Cl', 35: 'Br', 53: 'I'}
        return int(sum(DFTB_VALENCE_ELEC[inv[int(z)]] for z in atomTypes))
    raise ValueError('dftb_n_valence_electrons: need enames or atomTypes')


def plot_brstm_compare_slice(df_2d, stm_2d, br_2d, tip_disp, scan_xs, scan_ys, iz, *,
                             apos=None, title='', dpi=120, fig=None,
                             pp_stride=4, stm_cmap='viridis', df_cmap='gray'):
    """2×2 BR-STM product panel at one height:

    1. AFM df   2. |dxy| + lime PP xy pixels (one panel)
    3. STM flat 4. BR-STM (PP-relaxed)

    Shared by GUI and headless stills.
    """
    xs = np.asarray(scan_xs, dtype=np.float64)
    ys = np.asarray(scan_ys, dtype=np.float64)
    extent = scan_extent(xs, ys)
    dx = np.asarray(tip_disp['dx'][:, :, int(iz)], dtype=np.float64)
    dy = np.asarray(tip_disp['dy'][:, :, int(iz)], dtype=np.float64)
    dxy = np.hypot(dx, dy)
    if fig is None:
        fig, axes = plt.subplots(2, 2, figsize=(9.5, 8.5), dpi=dpi)
    else:
        fig.clf()
        axes = np.array(fig.subplots(2, 2))

    # (1) AFM df
    ax = axes[0, 0]
    arr = np.asarray(df_2d, dtype=np.float64)
    vmin, vmax = afm_panel_clim(arr, pct=99.0, symmetric=False)
    im = ax.imshow(arr.T, origin='lower', cmap=df_cmap, vmin=vmin, vmax=vmax,
                   aspect='equal', extent=extent)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title('AFM df', fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    if apos is not None:
        overlay_afm_geometry(ax, apos=apos, show_bonds=False, show_cell=False, show_atoms=True,
                             atom_ms=2.0, atom_alpha=0.55)

    # (2) |dxy| + green PP dots (single panel — do not split)
    ax = axes[0, 1]
    vmin, vmax = afm_panel_clim(dxy, pct=99.0, symmetric=False)
    im = ax.imshow(dxy.T, origin='lower', cmap='magma', vmin=vmin, vmax=vmax,
                   aspect='equal', extent=extent)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(f'|dxy| + PP xy (lime)  max={float(dxy.max()):.3f}Å', fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    if apos is not None:
        overlay_afm_geometry(ax, apos=apos, show_bonds=False, show_cell=False, show_atoms=True,
                             atom_ms=2.0, atom_alpha=0.55)
    fig.canvas.draw()
    tip_iz = {'dx': tip_disp['dx'][:, :, int(iz):int(iz) + 1],
              'dy': tip_disp['dy'][:, :, int(iz):int(iz) + 1]}
    overlay_pp_relaxed_xy(ax, tip_iz, xs, ys, 0, stride=int(pp_stride), color='lime', extent=extent)

    # (3) STM flat  (4) BR-STM
    for ax, arr, ylab in (
        (axes[1, 0], np.asarray(stm_2d, dtype=np.float64), 'STM (flat, no PP)'),
        (axes[1, 1], np.asarray(br_2d, dtype=np.float64), 'BR-STM (PP-relaxed)'),
    ):
        vmin, vmax = afm_panel_clim(arr, pct=99.0, symmetric=False)
        im = ax.imshow(arr.T, origin='lower', cmap=stm_cmap, vmin=vmin, vmax=vmax,
                       aspect='equal', extent=extent)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(ylab, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        if apos is not None:
            overlay_afm_geometry(ax, apos=apos, show_bonds=False, show_cell=False, show_atoms=True,
                                 atom_ms=2.0, atom_alpha=0.55)

    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95] if title else None)
    return fig


def dftb_frontier_mo_indices(eigvals, n_elec=None, enames=None, atomTypes=None):
    """HOMO / LUMO from valence electron count (NOT eigvals<0).

    CAVEAT (SSOT — do not “fix” back to eigvals<0):
      DFTB eigenvalues sit near the Fermi level (~−4 eV for aromatics). Using
      ``eigvals < 0`` wrongly counts empty states between E_F and 0 as occupied and
      returns a near-gap *virtual* as “HOMO” (e.g. pentacene #56 @ −0.18 eV instead of
      #50 @ −4.79 eV). That broke STM/orbital morphology vs pySCF.
      Always use valence n_elec // 2 (DFTB_VALENCE_ELEC / detailed.out “Nr. of up electrons”).
      Report: doc/Reports/STM_ExtendedBasis_OrbitalCompare.md
    """
    eigvals = np.asarray(eigvals)
    if n_elec is None:
        n_elec = dftb_n_valence_electrons(enames=enames, atomTypes=atomTypes)
    if n_elec % 2 != 0:
        raise ValueError(f'dftb_frontier_mo_indices: odd n_elec={n_elec} (open shell not handled)')
    n_occ = n_elec // 2
    if n_occ < 1 or n_occ >= len(eigvals):
        raise ValueError(f'dftb_frontier_mo_indices: n_occ={n_occ} invalid for nMO={len(eigvals)}')
    homo = int(n_occ - 1)
    lumo = homo + 1
    return homo, lumo


def project_mo_xy_slice(projector, coeffs, norb_per_atom, orb_offsets, atoms_dict,
                        scan_xs, scan_ys, z_A, *, use_exp_basis=False):
    """Project one DFTB MO onto a constant-height xy plane (Å). Returns (nx,ny) ψ.

    DFTB STO via OpenCL ``project_orbital_dense_points`` (kernels/LCAO_grid.cl).
    For pySCF / any GTO (incl. def2-SVP double-ζ) use
    ``spammm.quantum.pySCF_utils-new.eval_mo_on_xy_slice`` — full ``numint.eval_ao``,
    no AO truncation (not the DFTB STO kernels).
    """
    XX, YY = np.meshgrid(scan_xs, scan_ys, indexing='ij')
    points = np.stack([XX.ravel(), YY.ravel(), np.full(XX.size, float(z_A))], axis=1).astype(np.float32)
    c = np.asarray(coeffs, dtype=np.float32).ravel()
    if use_exp_basis:
        psi = projector.project_orbital_dense_points_exp(
            points, c, norb_per_atom, orb_offsets, atoms_dict)
    else:
        psi = projector.project_orbital_dense_points(
            points, c, norb_per_atom, orb_offsets, atoms_dict)
    return psi.reshape(len(scan_xs), len(scan_ys))


# STM tip orbital coeffs in OpenCL [px, py, pz, s] order (mo_overlap_points_exp_sk).
# φ_tip selects which tip orbital; STM **current** is always ≥0: I ~ |⟨φ_s|H'|φ_t⟩|²
# (kernel returns t and I=t²). Orbital **phase maps** use project_mo_xy_slice (signed ψ).
STM_TIP_ORBITALS = {
    's':  np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    'pz': np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
    'px': np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
    'py': np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
}


def project_mo_stm_sk_slice(projector, mo_coeff, atoms_dict, basis_ang, enames, species_per_atom,
                            scan_xs, scan_ys, z_A, *, tip_orbital='s',
                            beta=1.0, r0=3.0, rcut=8.0, intensity=True):
    """DFTB MO-resolved STM **current** at constant z (always ≥0).

    Point tip φ_t ∈ {s, pz, py} couples to sample MO φ_s via exp+SK (mo_overlap_points_exp_sk).
    Returns (nx,ny) intensity I=t². Set ``intensity=False`` only for debugging (signed t).
    For signed orbital ψ maps use ``project_mo_xy_slice`` (field='psi').
    """
    from spammm.quantum.DFTB.DFTBplusParser import evec_to_kernel_coeffs
    tip_orbital = str(tip_orbital).lower()
    if tip_orbital not in STM_TIP_ORBITALS:
        raise ValueError(f"tip_orbital must be one of {tuple(STM_TIP_ORBITALS)}, got {tip_orbital!r}")
    natoms = len(enames)
    species_names = list(enames)
    coeffs_smp = evec_to_kernel_coeffs(
        np.asarray(mo_coeff, dtype=np.float64).ravel(), natoms,
        species_per_atom, species_names, basis_ang)
    coeffs_tip = np.tile(STM_TIP_ORBITALS[tip_orbital], (1, 1))
    XX, YY = np.meshgrid(scan_xs, scan_ys, indexing='ij')
    tip_centers = np.stack(
        [XX.ravel(), YY.ravel(), np.full(XX.size, float(z_A))], axis=1).astype(np.float32)
    tip_pos_rel = np.zeros((1, 3), dtype=np.float32)
    smp_pos = np.asarray(atoms_dict['pos'][:natoms], dtype=np.float32)
    t, I = projector.mo_overlap_points_exp_sk(
        tip_centers, tip_pos_rel, smp_pos, coeffs_tip, coeffs_smp,
        beta=float(beta), r0=float(r0), rcut=float(rcut))
    nx, ny = len(scan_xs), len(scan_ys)
    out = I if intensity else t
    return out.reshape(nx, ny)


def _stm_fgr_prepare_tables(projector, work_dir, basis_ang, tip_elem='C',
                            zeta_override=None, K=1.75, rcut_table=10.0,
                            r_grid0=0.5, dr=0.1, sample_elems=None):
    """Build prolonged Level-B H/S tables + tip/sample type maps for FGR STM.

    Returns (tables_dict, tip_type0, name_to_smp, prol_ang, sto_params).
    tip is a single phantom atom of element tip_elem (type index 0 in tip table).
    sample_elems: element names in the molecule (filters full HSD species list).
    """
    from spammm.quantum.DFTB.DFTBplusParser import (
        make_slater_tail_species_list, prolonged_sto_params,
        build_longtail_eh_sk_tables, read_skf_onsite_sp,
    )
    prol_all = make_slater_tail_species_list(basis_ang, zeta_override=zeta_override)
    if sample_elems is None:
        smp_names = [sp['name'] for sp in prol_all]
    else:
        want = set(sample_elems)
        smp_names = [sp['name'] for sp in prol_all if sp['name'] in want]
        if not smp_names:
            raise ValueError(f'no sample species matched {sample_elems!r} in basis')
    prol = [sp for sp in prol_all if sp['name'] in set(smp_names) | {tip_elem}]
    names_have = {sp['name'] for sp in prol}
    if tip_elem not in names_have:
        tip_sp = next((sp for sp in prol_all if sp['name'] == tip_elem), None)
        if tip_sp is None:
            raise ValueError(f'tip_elem={tip_elem!r} not in basis species')
        prol = list(prol) + [tip_sp]
    sto = prolonged_sto_params(prol)
    if tip_elem not in sto:
        raise ValueError(f"tip_elem={tip_elem!r} not in prolonged species {list(sto)}")
    tip_names = [tip_elem]
    onsite = {}
    for el in set(smp_names + tip_names):
        skf = os.path.join(work_dir, f'{el}-{el}.skf')
        if not os.path.isfile(skf):
            raise FileNotFoundError(f'need homoatomic SKF for onsite: {skf}')
        onsite[el] = read_skf_onsite_sp(skf)
    n_r = int(np.ceil((rcut_table - r_grid0) / dr)) + 2
    tables = build_longtail_eh_sk_tables(
        tip_names, smp_names, sto, onsite,
        r_grid0=r_grid0, dr=dr, n_r=n_r, K=K)
    name_to_smp = {n: i for i, n in enumerate(smp_names)}
    return tables, 0, name_to_smp, prol, sto


def project_mo_stm_fgr_slice(projector, mo_coeff, atoms_dict, basis_ang, enames, species_per_atom,
                             scan_xs, scan_ys, z_A, tables, tip_type0, name_to_smp,
                             E_tunnel_Ha, *, tip_orbital='s', tip_elem='C',
                             mode='tau', rcut=10.0, taper_w=2.0, intensity=True):
    """FGR STM current with long-tail SK tables: mode in {'tau','S','H'}.

    mode='tau' → |c†(H−E S)c|²; 'S' → |c† S c|²; 'H' → |c† H c|².
    Point tip φ_t ∈ {s,pz,py}; E_tunnel_Ha must share energy zero with H (DFTB Ha).
    taper_w: cosine taper width [Å] at rcut (eliminates hard-cutoff ring artifacts).
    """
    from spammm.quantum.DFTB.DFTBplusParser import evec_to_kernel_coeffs
    tip_orbital = str(tip_orbital).lower()
    if tip_orbital not in STM_TIP_ORBITALS:
        raise ValueError(f"tip_orbital must be one of {tuple(STM_TIP_ORBITALS)}, got {tip_orbital!r}")
    if mode not in ('tau', 'S', 'H'):
        raise ValueError(f"mode must be tau|S|H, got {mode!r}")
    natoms = len(enames)
    coeffs_smp = evec_to_kernel_coeffs(
        np.asarray(mo_coeff, dtype=np.float64).ravel(), natoms,
        species_per_atom, list(enames), basis_ang)
    coeffs_tip = np.tile(STM_TIP_ORBITALS[tip_orbital], (1, 1))
    XX, YY = np.meshgrid(scan_xs, scan_ys, indexing='ij')
    tip_centers = np.stack(
        [XX.ravel(), YY.ravel(), np.full(XX.size, float(z_A))], axis=1).astype(np.float32)
    tip_pos_rel = np.zeros((1, 3), dtype=np.float32)
    smp_pos = np.asarray(atoms_dict['pos'][:natoms], dtype=np.float32)
    tip_atom_type = np.array([int(tip_type0)], dtype=np.int32)
    smp_atom_type = np.array([name_to_smp[enames[i]] for i in range(natoms)], dtype=np.int32)

    H4, Hpi = tables['H4'], tables['Hpp_pi']
    S4, Spi = tables['S4'], tables['Spp_pi']
    if mode == 'S':
        tau4, taupi = S4, Spi
    elif mode == 'H':
        tau4, taupi = H4, Hpi
    else:
        tau4, taupi = projector.build_stm_transfer_sk_tables_gpu(
            H4, Hpi, S4, Spi, float(E_tunnel_Ha))

    t, I, _np = projector.stm_fgr_sk_tau_scan_real(
        tip_centers, tip_pos_rel, smp_pos,
        tip_atom_type, smp_atom_type,
        tables['pair_map'], tables['n_sample_types'],
        coeffs_tip, coeffs_smp,
        tau4, taupi, tables['n_r'], tables['r_grid0'], tables['inv_dr'],
        rcut=float(rcut), taper_w=float(taper_w))
    nx, ny = len(scan_xs), len(scan_ys)
    return (I if intensity else t).reshape(nx, ny)


def plot_stm_fgr_method_panel(maps_by_col, scan_xs, scan_ys, height, row_labels,
                              col_titles, out_path, *, atom_pos=None, title=None):
    """Rows = MOs / tips; columns = transfer methods (overlap_exp, I_S, I_H, I_τ)."""
    return plot_stm_basis_compare_panel(
        maps_by_col, scan_xs, scan_ys, height, row_labels, col_titles, out_path,
        field='psi2', atom_pos=atom_pos, title=title, share_row_scale=False)


def plot_eigspectrum_compare(E_dftb_eV, homo_d, E_pyscf_eV, homo_p, out_path, *,
                             n_near=5, title=None, mark_indices_d=None, mark_indices_p=None):
    """Side-by-side eigenvalue ladders. Energy grows **up** (unoccupied above occupied).

    Prefer ``plot_spectrum_with_orbitals`` when orbital maps are available.
    """
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 6.5), sharey=True)
    specs = [
        (axes[0], E_dftb_eV, homo_d, 'DFTB', mark_indices_d),
        (axes[1], E_pyscf_eV, homo_p, 'pySCF', mark_indices_p),
    ]
    for ax, E, homo, tag, marks in specs:
        E = np.asarray(E, dtype=np.float64)
        nmo = len(E)
        lumo = homo + 1
        if marks is None:
            lo = max(0, homo - n_near)
            hi = min(nmo - 1, lumo + n_near)
            marks = list(range(lo, hi + 1))
        for i, e in enumerate(E):
            ax.hlines(e, 0.10, 0.55, colors='0.8', lw=0.5, zorder=1)
        for i in marks:
            e = float(E[i])
            col = 'C0' if i <= homo else 'C3'
            ax.hlines(e, 0.15, 0.60, colors=col, lw=2.2, zorder=2)
            rel = i - homo
            if rel == 0:
                lab = 'HOMO'
            elif rel == 1:
                lab = 'LUMO'
            elif rel < 0:
                lab = f'H{rel:+d}'
            else:
                lab = f'L+{rel-1}'
            ax.annotate(f'{lab} #{i}\n{e:.2f} eV',
                        xy=(0.60, e), xytext=(0.72, e),
                        fontsize=6.5, color=col, va='center',
                        arrowprops=dict(arrowstyle='->', color=col, lw=0.9))
        ax.set_xlim(0, 1.35)
        ax.set_xticks([])
        ax.set_title(f'{tag}  HOMO#{homo}  gap={float(E[lumo]-E[homo]):.3f} eV', fontsize=9)
        if tag == 'DFTB':
            ax.set_ylabel('E (eV)  ↑')
        ax.axhline(float(E[homo]), color='C0', ls=':', lw=0.8, alpha=0.4)
        ax.axhline(float(E[lumo]), color='C3', ls=':', lw=0.8, alpha=0.4)
        ymin = float(E[marks[0]]) - 1.0
        ymax = float(E[marks[-1]]) + 1.0
        ax.set_ylim(ymin, ymax)  # low E bottom, high E top
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.95] if title else None)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_spectrum_with_orbitals(E_dftb_eV, homo_d, maps_dftb, E_pyscf_eV, homo_p, maps_pyscf,
                                mo_rel_indices, scan_xs, scan_ys, out_path, *,
                                atom_pos=None, title=None, field='psi', layout='vertical'):
    """Shared center spectrum + maps on both sides; sloped E↔map connectors.

    ``field``:
      - ``'psi'``  — **orbital** map: signed phase (RdBu). No STM tip coupling.
      - ``'psi2'`` / ``'stm'`` / ``'ldos'`` — **STM current** (viridis, ≥0): I∝|matrix element|².

    ``layout``: ``'vertical'`` (E↑) or ``'horizontal'`` (E→, ψ/STM upright).
    """
    from matplotlib.patches import ConnectionPatch
    from matplotlib.ticker import MultipleLocator

    def _lab(k):
        if k == 0:
            return 'HOMO'
        if k == 1:
            return 'LUMO'
        if k < 0:
            return f'H{k:+d}'
        return f'L+{k-1}'

    layout = str(layout).lower().strip()
    if layout not in ('vertical', 'horizontal'):
        raise ValueError(f"layout must be 'vertical' or 'horizontal', got {layout!r}")

    rels_hi = sorted(mo_rel_indices, reverse=True)
    rels_lo = sorted(mo_rel_indices)
    n = len(rels_hi)
    E_d = np.asarray(E_dftb_eV, dtype=np.float64)
    E_p = np.asarray(E_pyscf_eV, dtype=np.float64)
    e_marked = [float(E_d[homo_d + k]) for k in rels_hi] + [float(E_p[homo_p + k]) for k in rels_hi]
    e_lo, e_hi = min(e_marked) - 0.15, max(e_marked) + 0.15
    signed_map = str(field).lower() == 'psi'
    cmap = 'RdBu_r' if signed_map else 'viridis'
    xs0, xs1 = float(scan_xs[0]), float(scan_xs[-1])
    ys0, ys1 = float(scan_ys[0]), float(scan_ys[-1])
    Lx, Ly = xs1 - xs0, ys1 - ys0
    e_ticks = np.arange(np.floor(e_lo * 2) / 2.0, np.ceil(e_hi * 2) / 2.0 + 1e-9, 0.5)

    def _strip_spines(ax):
        ax.set_frame_on(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.patch.set_visible(False)

    def _imshow_psi(ax, arr, *, rotate=False):
        a = np.asarray(arr)
        vmax = float(np.percentile(np.abs(a), 99)) or 1e-30
        vmin = -vmax if signed_map else 0.0
        if rotate:
            ax.imshow(a, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax,
                      extent=[ys0, ys1, xs0, xs1], aspect='auto')
            if atom_pos is not None:
                ax.scatter(atom_pos[:, 1], atom_pos[:, 0], c='k', s=1.2, alpha=0.3, zorder=5)
        else:
            ax.imshow(a.T, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax,
                      extent=[xs0, xs1, ys0, ys1], aspect='auto')
            if atom_pos is not None:
                ax.scatter(atom_pos[:, 0], atom_pos[:, 1], c='k', s=1.2, alpha=0.3, zorder=5)
        ax.set_xticks([]); ax.set_yticks([])
        _strip_spines(ax)

    def _paint_E_scale(ax, axis='y'):
        if axis == 'y':
            ax.set_yticks(e_ticks)
            ax.set_yticklabels([])
            ax.tick_params(axis='y', which='major', length=2.0, width=0.5, direction='in')
            ax.yaxis.set_minor_locator(MultipleLocator(0.25))
            ax.tick_params(axis='y', which='minor', length=1.0, width=0.4, direction='in')
            for t in e_ticks:
                if abs(t - round(t)) < 1e-9:
                    ax.text(0.5, t, f'{t:.0f}', fontsize=4.2, ha='center', va='center',
                            color='0.25', zorder=5, clip_on=True)
        else:
            ax.set_xticks(e_ticks)
            ax.set_xticklabels([])
            ax.tick_params(axis='x', which='major', length=2.0, width=0.5, direction='in')
            ax.xaxis.set_minor_locator(MultipleLocator(0.25))
            ax.tick_params(axis='x', which='minor', length=1.0, width=0.4, direction='in')
            for t in e_ticks:
                if abs(t - round(t)) < 1e-9:
                    ax.text(t, 0.5, f'{t:.0f}', fontsize=4.2, ha='center', va='center',
                            color='0.25', zorder=5, clip_on=True)
        _strip_spines(ax)

    if layout == 'vertical':
        # small gap (inches) so sloped connectors are visible — not flush, not huge
        gap_in = 0.10
        panel_aspect = Ly / max(Lx, 1e-12)
        row_h_in = 0.52
        panel_w_in = row_h_in / max(panel_aspect, 1e-12)
        spec_w_in = 0.30
        fig_w = 2 * panel_w_in + spec_w_in + 2 * gap_in + 0.10
        fig_h = row_h_in * n + 0.42
        fig = plt.figure(figsize=(fig_w, fig_h))
        top_m, bot_m, side_m = 0.045, 0.01, 0.012
        usable_h = 1.0 - top_m - bot_m
        row_h = usable_h / n
        lab_h = 0.10 * row_h   # room above each ψ for label
        img_h = row_h - lab_h
        gap = gap_in / fig_w
        spec_w = spec_w_in / fig_w
        panel_w = panel_w_in / fig_w
        left_x = side_m
        spec_left = left_x + panel_w + gap
        right_x = spec_left + spec_w + gap
        ax_spec = fig.add_axes([spec_left, bot_m, spec_w, usable_h])
        ax_spec.set_xlim(0.0, 1.0)
        ax_spec.set_ylim(e_lo, e_hi)
        ax_spec.set_xticks([])
        _paint_E_scale(ax_spec, 'y')
        ax_spec.text(0.22, e_hi, 'D', fontsize=5.5, ha='center', va='bottom', color='0.35')
        ax_spec.text(0.78, e_hi, 'P', fontsize=5.5, ha='center', va='bottom', color='0.35')
        ax_spec.axvline(0.5, color='0.85', ls=':', lw=0.3, zorder=0)
        for e in E_d:
            ax_spec.hlines(float(e), 0.00, 0.45, colors='0.9', lw=0.2, zorder=1)
        for e in E_p:
            ax_spec.hlines(float(e), 0.55, 1.00, colors='0.9', lw=0.2, zorder=1)

        for ir, k in enumerate(rels_hi):
            imo_d, imo_p = homo_d + k, homo_p + k
            ed, ep = float(E_d[imo_d]), float(E_p[imo_p])
            col = 'C0' if k <= 0 else 'C3'
            ax_spec.hlines(ed, 0.00, 0.42, colors=col, lw=1.35, zorder=3)
            ax_spec.hlines(ep, 0.58, 1.00, colors=col, lw=1.35, zorder=3)
            y0 = bot_m + (n - 1 - ir) * row_h
            ax_d = fig.add_axes([left_x, y0, panel_w, img_h])
            ax_p = fig.add_axes([right_x, y0, panel_w, img_h])
            _imshow_psi(ax_d, maps_dftb[imo_d])
            _imshow_psi(ax_p, maps_pyscf[imo_p])
            # labels in the lab strip above the image (not inside imshow axes)
            fig.text(left_x + 0.5 * panel_w, y0 + img_h + 0.15 * lab_h,
                     f'{_lab(k)} D#{imo_d} {ed:.2f}', fontsize=4.6, ha='center', va='bottom', color=col)
            fig.text(right_x + 0.5 * panel_w, y0 + img_h + 0.15 * lab_h,
                     f'{_lab(k)} P#{imo_p} {ep:.2f}', fontsize=4.6, ha='center', va='bottom', color=col)
            fig.add_artist(ConnectionPatch(
                xyA=(0.0, ed), coordsA=ax_spec.transData,
                xyB=(1.0, 0.5), coordsB=ax_d.transAxes,
                color=col, lw=0.7, alpha=0.9, zorder=4, arrowstyle='-'))
            fig.add_artist(ConnectionPatch(
                xyA=(1.0, ep), coordsA=ax_spec.transData,
                xyB=(0.0, 0.5), coordsB=ax_p.transAxes,
                color=col, lw=0.7, alpha=0.9, zorder=4, arrowstyle='-'))
    else:
        # DFTB = TOP half (ψ + ticks toward top); pySCF = BOTTOM half — no cross-midline links
        gap_in = 0.08
        panel_aspect = Lx / max(Ly, 1e-12)
        col_w_in = 0.68
        panel_h_in = col_w_in * panel_aspect
        spec_h_in = 0.34
        lab_in = 0.22          # label strip above DFTB / below pySCF
        title_in = 0.28        # room for fig.suptitle — no overlap with labels
        fig_w = col_w_in * n + 0.30
        fig_h = 2 * panel_h_in + spec_h_in + 2 * gap_in + 2 * lab_in + title_in
        fig = plt.figure(figsize=(fig_w, fig_h))
        left_m, right_m = 0.02, 0.005
        usable_w = 1.0 - left_m - right_m
        col_w = usable_w / n
        img_h = panel_h_in / fig_h
        spec_h = spec_h_in / fig_h
        gap = gap_in / fig_h
        lab_h = lab_in / fig_h
        title_h = title_in / fig_h
        # top → bottom: title | lab_D | ψ_D | gap | spectrum | gap | ψ_P | lab_P
        y_lab_d = 1.0 - title_h - lab_h
        y_d = y_lab_d - img_h
        y_spec = y_d - gap - spec_h
        y_p = y_spec - gap - img_h
        y_lab_p = y_p - lab_h
        ax_spec = fig.add_axes([left_m, y_spec, usable_w, spec_h])
        ax_spec.set_ylim(0.0, 1.0)
        ax_spec.set_xlim(e_lo, e_hi)
        ax_spec.set_yticks([])
        _paint_E_scale(ax_spec, 'x')
        # TOP half of spectrum = DFTB; BOTTOM half = pySCF
        ax_spec.axhline(0.5, color='0.85', ls=':', lw=0.3, zorder=0)
        ax_spec.text(e_lo, 0.78, 'DFTB', fontsize=5.5, ha='left', va='center', color='0.35')
        ax_spec.text(e_lo, 0.22, 'pySCF', fontsize=5.5, ha='left', va='center', color='0.35')
        for e in E_d:
            ax_spec.vlines(float(e), 0.55, 1.00, colors='0.9', lw=0.2, zorder=1)
        for e in E_p:
            ax_spec.vlines(float(e), 0.00, 0.45, colors='0.9', lw=0.2, zorder=1)

        for ic, k in enumerate(rels_lo):
            imo_d, imo_p = homo_d + k, homo_p + k
            ed, ep = float(E_d[imo_d]), float(E_p[imo_p])
            col = 'C0' if k <= 0 else 'C3'
            # DFTB ticks on TOP half; pySCF on BOTTOM half
            ax_spec.vlines(ed, 0.55, 1.00, colors=col, lw=1.35, zorder=3)
            ax_spec.vlines(ep, 0.00, 0.45, colors=col, lw=1.35, zorder=3)
            x0 = left_m + ic * col_w + 0.01 * col_w
            pw = 0.98 * col_w
            ax_d = fig.add_axes([x0, y_d, pw, img_h])
            ax_p = fig.add_axes([x0, y_p, pw, img_h])
            _imshow_psi(ax_d, maps_dftb[imo_d], rotate=True)
            _imshow_psi(ax_p, maps_pyscf[imo_p], rotate=True)
            fig.text(x0 + 0.5 * pw, y_lab_d + 0.15 * lab_h,
                     f'{_lab(k)} D#{imo_d}\n{ed:.2f}', fontsize=4.6, ha='center', va='bottom', color=col)
            fig.text(x0 + 0.5 * pw, y_lab_p + 0.55 * lab_h,
                     f'{_lab(k)} P#{imo_p}\n{ep:.2f}', fontsize=4.6, ha='center', va='top', color=col)
            # connectors stay on their half: top edge of spectrum ↔ DFTB; bottom ↔ pySCF
            fig.add_artist(ConnectionPatch(
                xyA=(ed, 1.0), coordsA=ax_spec.transData,
                xyB=(0.5, 0.0), coordsB=ax_d.transAxes,
                color=col, lw=0.7, alpha=0.9, zorder=4, arrowstyle='-'))
            fig.add_artist(ConnectionPatch(
                xyA=(ep, 0.0), coordsA=ax_spec.transData,
                xyB=(0.5, 1.0), coordsB=ax_p.transAxes,
                color=col, lw=0.7, alpha=0.9, zorder=4, arrowstyle='-'))

    if title:
        fig.suptitle(title, fontsize=7.5, y=0.995)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path



def plot_frontier_orbital_gallery(maps_dftb, maps_pyscf, mo_labels, scan_xs, scan_ys, z_A,
                                  out_path, *, atom_pos=None, title=None, field='psi'):
    """Rows = MO labels, cols = DFTB | pySCF. maps_*[label] = (nx,ny).

    For energy-up spectrum↔orbital links use ``plot_spectrum_with_orbitals``.
    """
    nrows = len(mo_labels)
    fig, axes = plt.subplots(nrows, 2, figsize=(7.2, 1.55 * nrows + 0.8), squeeze=False)
    extent = [scan_xs[0], scan_xs[-1], scan_ys[0], scan_ys[-1]]
    cmap = 'RdBu_r' if field == 'psi' else 'viridis'
    for ir, lab in enumerate(mo_labels):
        for ic, (tag, mp) in enumerate((('DFTB', maps_dftb), ('pySCF', maps_pyscf))):
            ax = axes[ir, ic]
            arr = np.asarray(mp[lab])
            vmax = float(np.percentile(np.abs(arr), 99)) or 1e-30
            vmin = -vmax if field == 'psi' else 0.0
            im = ax.imshow(arr.T, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax,
                           extent=extent, aspect='equal')
            if ir == 0:
                ax.set_title(tag, fontsize=10)
            if ic == 0:
                ax.set_ylabel(lab, fontsize=7)
            if atom_pos is not None:
                ax.scatter(atom_pos[:, 0], atom_pos[:, 1], c='k', s=3, alpha=0.35, zorder=5)
            ax.set_xticks([]); ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    if title is None:
        title = f'Frontier orbitals ψ  z={z_A:.2f}Å (per-panel scale)'
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def compute_stm_basis_variants(atomPos, atomTypes, basis_hsd_path, work_dir,
                               scan_xs, scan_ys, heights, *,
                               projection_variants=None, zeta_override=None,
                               cutoff_extend=6.0, field='psi2', verbosity=0):
    """DFTB SCF once (stock WFC) → HOMO/LUMO STM maps for stock + prolonged projection.

    SCF DM/MOs always from stock mio/3ob. Projection radial is swapped:
      - 'stock'     : native multi-ζ WFC
      - 'prolonged' : make_slater_tail_species_list (optional SA zeta_override)

    STM uses the STO table (use_exp_basis=False) — not generic exp(β,r0).

    Returns dict with eigvals, mo indices, and maps[variant][label] = (nx,ny,nz) float32.
    """
    from spammm.quantum.DFTB.DFTBplusParser import make_slater_tail_species_list

    if projection_variants is None:
        projection_variants = ('stock', 'prolonged')

    d = get_density_from_dftb_dense(
        atomPos, atomTypes, basis_hsd_path, work_dir,
        step=0.5, margin=0.5, z_extra=0.5, verbosity=verbosity, project_density=False)
    # Density unused — STM needs SCF MOs + projector only.
    projector = d['projector']
    atoms_dict = d['atoms_dict']
    basis_ang = d['basis_ang']
    eigvecs, eigvals = d['eigvecs'], d['eigvals']
    norb_per_atom, orb_offsets = d['norb_per_atom'], d['orb_offsets']
    enames = d.get('enames')
    homo, lumo = dftb_frontier_mo_indices(eigvals, enames=enames, atomTypes=atomTypes)
    mo_map = {'HOMO': homo, 'LUMO': lumo}

    prolonged = None
    if 'prolonged' in projection_variants:
        prolonged = make_slater_tail_species_list(
            basis_ang, zeta_override=zeta_override, cutoff_extend=cutoff_extend)

    maps = {}
    for variant in projection_variants:
        if variant == 'stock':
            _set_projector_species_basis(projector, atoms_dict, basis_ang, rc_max=cutoff_extend)
        elif variant == 'prolonged':
            if prolonged is None:
                raise ValueError("projection_variants contains 'prolonged' but list not built")
            _set_projector_species_basis(projector, atoms_dict, prolonged, rc_max=cutoff_extend)
        else:
            raise ValueError(f"unknown projection variant {variant!r} (use stock|prolonged)")

        maps[variant] = {}
        for lab, imo in mo_map.items():
            stm = compute_stm(
                projector, eigvecs, eigvals, scan_xs, scan_ys, heights,
                norb_per_atom, orb_offsets, atoms_dict,
                mo_indices=[imo], field=field, use_exp_basis=False)
            maps[variant][lab] = stm
            if verbosity:
                print(f"  [STM-basis] {variant}/{lab} MO#{imo} range=[{stm.min():.3e},{stm.max():.3e}]")

    return {
        'maps': maps,
        'homo': homo, 'lumo': lumo,
        'eigvals': eigvals, 'eigvecs': eigvecs,
        'E_homo': float(eigvals[homo]), 'E_lumo': float(eigvals[lumo]),
        'basis_hsd_path': basis_hsd_path,
        'zeta_override': zeta_override,
        'field': field,
        'dftb': d,
    }


def plot_stm_basis_compare_panel(maps_by_col, scan_xs, scan_ys, height, labels,
                                 col_titles, out_path, *, field='psi2', atom_pos=None,
                                 title=None, share_row_scale=False):
    """L2 gallery: rows = HOMO/LUMO (labels), columns = basis channels.

    maps_by_col: list of dict {label: (nx,ny) or (nx,ny,nz)}; 3D → slice [:,:,0].
    share_row_scale: if True, one vmax per row (cross-column intensity). Default False
        (per-column vmax) — absolute |ψ| scales differ DFTB↔pySCF; morphology needs local scale.
    """
    nrows, ncols = len(labels), len(maps_by_col)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.8 * ncols, 2.6 * nrows), squeeze=False)
    extent = [scan_xs[0], scan_xs[-1], scan_ys[0], scan_ys[-1]]
    cmap = 'RdBu_r' if field == 'psi' else 'viridis'
    for ir, lab in enumerate(labels):
        if share_row_scale:
            row_abs = []
            for j in range(ncols):
                arr = maps_by_col[j][lab]
                if arr.ndim == 3:
                    arr = arr[:, :, 0]
                row_abs.append(float(np.percentile(np.abs(arr), 99)))
            shared_max = max(row_abs) or 1e-30
        for ic, col in enumerate(maps_by_col):
            ax = axes[ir, ic]
            arr = col[lab]
            if arr.ndim == 3:
                arr = arr[:, :, 0]
            vmax = shared_max if share_row_scale else (float(np.percentile(np.abs(arr), 99)) or 1e-30)
            vmin = -vmax if field == 'psi' else 0.0
            im = ax.imshow(arr.T, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax,
                           extent=extent, aspect='equal')
            if ir == 0:
                ax.set_title(col_titles[ic], fontsize=9)
            if ic == 0:
                ax.set_ylabel(f'{lab}\nz={height:.1f}Å', fontsize=8)
            if atom_pos is not None:
                ax.scatter(atom_pos[:, 0], atom_pos[:, 1], c='k', s=4, alpha=0.4, zorder=5)
            ax.set_xticks([]); ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94] if title else None)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_stm(stm_grid, scan_xs, scan_ys, heights, output_dir, prefix='stm'):
    """Plot STM signal for each height.

    Args:
        stm_grid: (nx_s, ny_s, nz_s) STM signal array
        scan_xs: (nx_s,) scan x coordinates
        scan_ys: (ny_s,) scan y coordinates
        heights: (nz_s,) probe heights
        output_dir: directory for output plots
        prefix: filename prefix
    """
    nz = len(heights)
    ncols = min(7, nz)
    nrows = int(np.ceil(nz / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(2.5*ncols, 2.8*nrows))
    axes = np.array(axes).reshape(nrows, ncols)
    fig.suptitle(f"STM Signal (LUMO^2)", fontsize=10)

    ext = [scan_xs[0], scan_xs[-1], scan_ys[0], scan_ys[-1]]
    kw = dict(origin='lower', cmap='viridis', aspect='equal', extent=ext)

    for k in range(nz):
        r, c = divmod(k, ncols)
        ax = axes[r, c]
        im = ax.imshow(stm_grid[:, :, k].T, **kw)
        ax.set_title(f"h={heights[k]:.1f}Å", fontsize=8)
        ax.tick_params(labelsize=4)
        plt.colorbar(im, ax=ax, shrink=0.8)

    # Hide unused subplots
    for k in range(nz, nrows*ncols):
        r, c = divmod(k, ncols)
        axes[r, c].set_visible(False)

    plt.tight_layout()
    fname = os.path.join(output_dir, f'{prefix}.png')
    plt.savefig(fname, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saved STM plot: {fname}")


# ═══════════════════════════════════════════════════════════════════════════════
# I/O Utilities
# ═══════════════════════════════════════════════════════════════════════════════

def save_grid_spec(grid_spec, step_dir):
    """Save grid specification to file."""
    np.save(os.path.join(step_dir, 'origin.npy'), grid_spec['origin'])
    np.save(os.path.join(step_dir, 'ngrid.npy'), grid_spec['ngrid'])
    with open(os.path.join(step_dir, 'step.txt'), 'w') as f:
        f.write(str(grid_spec['dA'][0]))  # step is same for all axes


def load_grid_spec(step_dir):
    """Load grid specification from file."""
    origin = np.load(os.path.join(step_dir, 'origin.npy'))
    ngrid = np.load(os.path.join(step_dir, 'ngrid.npy'))
    with open(os.path.join(step_dir, 'step.txt'), 'r') as f:
        step = float(f.read().strip())
    grid_spec = {
        'origin': origin,
        'dA': [step, 0., 0.], 'dB': [0., step, 0.], 'dC': [0., 0., step],
        'ngrid': ngrid.astype(int),
    }
    return grid_spec, origin, step


# ═══════════════════════════════════════════════════════════════════════════════
def run_afm_pipeline(
    rho_grid, rho_na_grid, rho_diff, V_ES,
    rho_tip_total, rho_tip_delta,
    atomPos, atomTypes,
    origin, step, ngrid,
    scan_xs, scan_ys, heights,
    output_dir,
    pauli_params={'A': None, 'beta': None},
    pauli_fit_params=None,
    fit_pauli=False,
    fit_pauli_params=None,  # Dict with zscan_dir, target_indices, z_min, z_max, basis
    vdw_params={'C6_CO': 30.0},
    relax_params={'K_LAT': 0.5},
    plot_steps=True,
    stm_params=None,  # Dict with STM parameters for Step 7
    use_gpu_gradient=True,  # Use GPU for total gradient computation
    use_gpu_relax=True,     # Use GPU relaxStrokes kernel (now with damped velocity matching CPU)
    ppm_mode=False,         # True = PPM radial bond (CO-tip, L=3A); False = linear harmonic
    afmulator=None,  # AFMulator instance for GPU gradient/relax (created if None)
    projector=None,  # GridProjector for STM (required if stm_params is set)
    norb_per_atom=None,  # Required for STM
    orb_offsets=None,  # Required for STM
    atoms_dict=None,  # Required for STM
    eigvecs=None,  # Required for STM
    eigvals=None  # Required for STM
):
    """
    High-level AFM simulation pipeline using pre-computed densities.

    This function runs steps 2-6 of the AFM simulation, assuming step 1
    (density projection) has already been done separately.
    Optionally computes Step 7: STM simulation.

    Args:
        rho_grid: (nx, ny, nz) sample SCF density
        rho_na_grid: (nx, ny, nz) neutral atom density
        rho_diff: (nx, ny, nz) delta density
        V_ES: (nx, ny, nz) electrostatic potential (optional, can compute)
        rho_tip_total: (nx, ny, nz) CO tip total density
        rho_tip_delta: (nx, ny, nz) CO tip delta density
        atomPos: (natoms, 3) atom positions
        atomTypes: (natoms,) atomic numbers
        origin: (3,) grid origin
        step: grid spacing
        ngrid: (3,) grid dimensions
        scan_xs: (nx_s,) scan x coordinates
        scan_ys: (ny_s,) scan y coordinates
        heights: (nz_s,) probe heights
        output_dir: directory for outputs
        pauli_params: dict with 'A', 'beta'
        pauli_fit_params: dict with fitted 'A', 'beta' (from external fit)
        fit_pauli: if True, fit Pauli parameters internally after computing raw overlap
        fit_pauli_params: dict with 'zscan_dir', 'target_indices', 'z_min', 'z_max', 'basis'
        vdw_params: dict with 'C6_CO'
        relax_params: dict with 'K_LAT'
        plot_steps: whether to generate plots
        stm_params: dict with STM parameters:
            - 'compute': bool (default: False)
            - 'lumo_offsets': list (default: [1,2,3])
            - 'use_exp_basis': bool (default: True)
            - 'exp_beta': float (default: 1.0)
            - 'exp_r0': float (default: 3.0)
            - 'bond_resolved': bool (default: False)
        projector: GridProjector instance (required for STM)
        norb_per_atom: (natoms,) orbital counts (required for STM)
        orb_offsets: (natoms+1,) orbital offsets (required for STM)
        atoms_dict: atom data dict (required for STM)
        eigvecs: (nstates, norb_total) eigenvectors (required for STM)
        eigvals: (nstates,) eigenvalues (required for STM)

    Returns:
        dict with 'df', 'intermediates', 'grid_spec'
    """
    os.makedirs(output_dir, exist_ok=True)
    from spammm.globals import debug_save_enabled
    
    # Step 2: Electrostatics (if V_ES not provided)
    if V_ES is None:
        print("\nStep 2: Computing electrostatics...")
        V_ES = afm.fft_poisson(rho_diff, step)
        if plot_steps:
            plot_step2_outputs(V_ES, output_dir, origin, step)
        if debug_save_enabled(2):
            np.save(os.path.join(output_dir, 'V_ES.npy'), V_ES)
    else:
        print("\nStep 2: Using provided V_ES")
        if plot_steps:
            plot_step2_outputs(V_ES, output_dir, origin, step)
    
    # Step 3a: Compute raw Pauli overlap (A=1, beta=1 — pure density convolution)
    print("\nStep 3a: Computing raw Pauli overlap (A=1, beta=1)...")
    overlap_raw = afm.compute_pauli_overlap(rho_grid, rho_tip_total, step, tip_rolled=True)
    if debug_save_enabled(2):
        np.save(os.path.join(output_dir, 'overlap_raw.npy'), overlap_raw)
    print(f"  overlap_raw: shape={overlap_raw.shape}  range=[{overlap_raw.min():.4e}, {overlap_raw.max():.4e}]")
    
    # Step 3b: Fit Pauli parameters or use provided / default values
    A_pauli = pauli_params.get('A') if pauli_params else None
    beta_pauli = pauli_params.get('beta') if pauli_params else None
    
    if fit_pauli and fit_pauli_params is not None:
        # Fit Pauli parameters internally using DFTB reference
        print("\nStep 3b: Fitting Pauli parameters using DFTB z-scan reference...")
        zscan_dir = fit_pauli_params['zscan_dir']
        target_indices = fit_pauli_params['target_indices']
        z_min = fit_pauli_params.get('z_min', 2.0)
        z_max = fit_pauli_params.get('z_max', 3.0)
        
        from spammm.quantum.DFTB import TestUtils as tu
        
        # Load DFTB reference for each target atom
        all_A, all_beta = [], []
        for idx in target_indices:
            atom_dir = os.path.join(zscan_dir, f'atom_{idx}')
            z_ref = np.load(os.path.join(atom_dir, 'zscan_z.npy'))
            e_ref_abs = np.load(os.path.join(atom_dir, 'zscan_energy_eV.npy'))
            e_ref = e_ref_abs - e_ref_abs[-1]  # Reference to far distance
            
            target_pos = atomPos[idx]
            overlap_profile = tu.extract_z_profile(overlap_raw, target_pos, origin, step, z_distances=z_ref)
            
            # Fit power law (returns tuple: A, beta, r2, e_pred)
            A_fit, beta_fit, r2_fit, _ = _fit_pauli_powerlaw(z_ref, overlap_profile, e_ref, z_min, z_max)
            all_A.append(A_fit)
            all_beta.append(beta_fit)
            
            print(f"  Atom {idx}: A={A_fit:.2f}, beta={beta_fit:.4f}, R2={r2_fit:.4f}")
        
        A_pauli = np.mean(all_A)
        beta_pauli = np.mean(all_beta)
        print(f"\nStep 3b: Fitted Pauli params: A={A_pauli:.4f}, beta={beta_pauli:.4f}")
    elif pauli_fit_params is not None:
        # Fit was done externally; use those results
        A_pauli   = pauli_fit_params['A']
        beta_pauli = pauli_fit_params['beta']
        print(f"\nStep 3b: Using externally fitted Pauli params: A={A_pauli:.4f}, beta={beta_pauli:.4f}")
    elif A_pauli is None or beta_pauli is None:
        raise ValueError(
            "Pauli parameters A and beta must be provided via pauli_params or pauli_fit_params, "
            "or set fit_pauli=True with fit_pauli_params."
        )
    else:
        print(f"\nStep 3b: Using provided Pauli params: A={A_pauli:.4f}, beta={beta_pauli:.4f}")
    
    # Step 3c: Scale overlap into energy field (energy only, no gradients)
    print(f"\nStep 3c: Scaling E_pauli = {A_pauli:.4f} * overlap^{beta_pauli:.4f}")
    E_pauli_field = afm.scale_pauli_field(overlap_raw, step, A_pauli, beta_pauli, return_grads=False)

    # Consistency diagnostics
    print(f"  overlap_raw at max: {overlap_raw.max():.4e}")
    print(f"  E_pauli_field: range=[{E_pauli_field.min():.4e}, {E_pauli_field.max():.4e}]")
    print(f"  Check: A*overlap_max^beta = {A_pauli:.4f}*{overlap_raw.max():.4e}^{beta_pauli:.4f} = {A_pauli * float(overlap_raw.max())**beta_pauli:.4e}")

    if plot_steps:
        plot_step3_outputs(E_pauli_field, None, output_dir, origin, step, A_pauli, beta_pauli)
    if debug_save_enabled(2):
        np.save(os.path.join(output_dir, 'E_Pauli_field.npy'), E_pauli_field)

    # Step 4: Electrostatic convolution (energy only, no gradients)
    print("\nStep 4: Computing electrostatic convolution...")
    E_ES_field = afm.compute_es_conv_field(V_ES, rho_tip_delta, step, tip_rolled=True, return_grads=False)
    if plot_steps:
        plot_step4_outputs(E_ES_field, None, output_dir, origin, step)
    if debug_save_enabled(2):
        np.save(os.path.join(output_dir, 'E_ES_field.npy'), E_ES_field)

    # Step 5: Dispersion (energy only, no gradients)
    print("\nStep 5: Computing dispersion...")
    E_vdw = afm.compute_dispersion_grid(
        atomPos, atomTypes, origin, step, ngrid,
        C6_CO=vdw_params['C6_CO'], return_grads=False
    )
    if plot_steps:
        plot_step5_outputs(E_vdw, None, output_dir, origin, step)
    if debug_save_enabled(2):
        np.save(os.path.join(output_dir, 'E_vdw_field.npy'), E_vdw)

    # Step 5b: Compute total energy and gradient
    print("\nStep 5b: Computing total energy field and gradient...")
    E_total = E_pauli_field + E_ES_field + E_vdw
    print(f"  E_total range: [{E_total.min():.4e}, {E_total.max():.4e}]")

    # Compute gradient of total energy (CPU or GPU)
    if use_gpu_gradient:
        print("  Using GPU for gradient computation...")
        if afmulator is None:
            # Create AFMulator instance if not provided
            afmulator = afm.AFMulator(use_morse=False, nloc=32)
        grads_cl = afmulator.compute_gradient_cl(E_total, step, bAlloc=True)
        # grads_cl is (Fx, Fy, Fz, E) where F = -grad(E)
        # This is already the force field F_total we need
        F_total = grads_cl  # (Fx, Fy, Fz, E) - full force field
    else:
        print("  Using CPU (numpy) for gradient computation...")
        # Compute gradient, then convert to force F = -grad(E)
        grads = np.stack([np.gradient(E_total, step, axis=i) for i in range(3)], axis=-1)
        # Build full array (Fx, Fy, Fz, E) where F = -grad
        F_total = np.zeros(E_total.shape + (4,), dtype=np.float32)
        F_total[..., :3] = -grads  # F = -grad(E)
        F_total[..., 3] = E_total   # E

    # Save intermediates
    if debug_save_enabled(2):
        np.save(os.path.join(output_dir, 'E_total_field.npy'), E_total)
        np.save(os.path.join(output_dir, 'F_total.npy'), F_total)

    # Step 6: Compose and relax using total force field
    print("\nStep 6: Composing force fields and running probe relaxation...")
    df, tip_disp, FEs_relax = compose_and_relax_total(
        F_total,
        scan_xs, scan_ys, heights,
        origin, step, atomPos, K_LAT=relax_params['K_LAT'],
        use_gpu_relax=use_gpu_relax, ppm_mode=ppm_mode, afmulator=afmulator
    )
    if debug_save_enabled(2):
        np.save(os.path.join(output_dir, 'df.npy'), df)
        np.save(os.path.join(output_dir, 'tip_disp_dx.npy'), tip_disp['dx'])
        np.save(os.path.join(output_dir, 'tip_disp_dy.npy'), tip_disp['dy'])
    if plot_steps:
        plot_step6_outputs(df, scan_xs, scan_ys, heights, output_dir)

    # Step 7: STM (optional)
    stm_grid = None
    stm_meta = None
    if stm_params and stm_params.get('compute', False):
        print("\nStep 7: Computing STM...")
        if projector is None or eigvecs is None or eigvals is None:
            raise ValueError("STM computation requires projector, eigvecs, and eigvals")

        lumo_offsets = stm_params.get('lumo_offsets', [1, 2, 3])
        mo_indices   = stm_params.get('mo_indices', None)
        use_exp_basis = stm_params.get('use_exp_basis', True)
        exp_beta = stm_params.get('exp_beta', 1.0)
        exp_r0 = stm_params.get('exp_r0', 3.0)
        bond_resolved = stm_params.get('bond_resolved', False)
        stm_field = stm_params.get('field', 'ldos')

        if atoms_dict is not None and 'type' in atoms_dict:
            homo, lumo = dftb_frontier_mo_indices(eigvals, atomTypes=atoms_dict['type'])
            n_occ = int(homo) + 1
        else:
            raise ValueError(
                "STM pipeline: need atoms_dict['type'] for valence HOMO; "
                "eigvals<0 is wrong for DFTB. See dftb_frontier_mo_indices.")
        if mo_indices is not None:
            mo_list = [int(i) for i in mo_indices]
            mode = 'mo_indices'
        else:
            mo_list = [int(homo) + int(off) for off in (lumo_offsets or [])] if homo is not None else []
            mode = 'lumo_offsets'
        E_homo = float(eigvals[homo]) if homo is not None else None
        E_lumo = float(eigvals[lumo]) if lumo is not None else None
        stm_meta = {
            'nmo': int(eigvecs.shape[0]),
            'norb': int(eigvecs.shape[1]),
            'nocc': n_occ,
            'homo': homo,
            'lumo': lumo,
            'E_homo': E_homo,
            'E_lumo': E_lumo,
            'mo_list': mo_list,
            'mode': mode,
            'bond_resolved': bool(bond_resolved),
            'field': str(stm_field),
            'height_min': float(heights[0]) if len(heights) > 0 else None,
            'height_max': float(heights[-1]) if len(heights) > 0 else None,
            'n_heights': int(len(heights)),
        }

        if bond_resolved:
            print(f"  Computing bond-resolved STM (displaced positions)...")
            stm_grid = compute_bond_resolved_stm(
                projector, eigvecs, eigvals, scan_xs, scan_ys, heights,
                tip_disp, norb_per_atom, orb_offsets, atoms_dict,
                lumo_offsets=lumo_offsets, mo_indices=mo_indices, field=stm_field, use_exp_basis=use_exp_basis,
                exp_beta=exp_beta, exp_r0=exp_r0
            )
        else:
            print(f"  Computing standard STM...")
            stm_grid = compute_stm(
                projector, eigvecs, eigvals, scan_xs, scan_ys, heights,
                norb_per_atom, orb_offsets, atoms_dict,
                lumo_offsets=lumo_offsets, mo_indices=mo_indices, field=stm_field, use_exp_basis=use_exp_basis,
                exp_beta=exp_beta, exp_r0=exp_r0
            )

        if debug_save_enabled(2):
            np.save(os.path.join(output_dir, 'stm_grid.npy'), stm_grid)
        if plot_steps:
            plot_stm(stm_grid, scan_xs, scan_ys, heights, output_dir, prefix='stm')

    # Return results
    grid_spec_out = {
        'origin': origin,
        'dA': [step, 0., 0.], 'dB': [0., step, 0.], 'dC': [0., 0., step],
        'ngrid': ngrid.astype(int),
    }

    result = {
        'df': df,
        'scan_xs': scan_xs,
        'scan_ys': scan_ys,
        'heights': heights,
        'intermediates': {
            'V_ES': V_ES,
            'E_pauli_field': E_pauli_field,
            'grads_pauli': None,  # Not computed in optimized mode (use F_total)
            'E_ES_field': E_ES_field,
            'grads_ES': None,  # Not computed in optimized mode (use F_total)
            'E_vdw': E_vdw,
            'grads_vdw': None,  # Not computed in optimized mode (use F_total)
            'F_total': F_total,  # Full force field (Fx,Fy,Fz,E) from GPU
            'tip_disp': tip_disp,
        },
        'grid_spec': grid_spec_out,
    }

    if stm_grid is not None:
        result['intermediates']['stm_grid'] = stm_grid
        if stm_meta is not None:
            result['intermediates']['stm_meta'] = stm_meta

    return result


def _compute_co_tip_grid(step=0.1, margin=4.0):
    """Return grid_spec for CO tip computation with O at grid center."""
    co_span = np.array([0.0, 0.0, 1.13])  # C is at z=1.13 relative to O
    ngrid = np.ceil((2 * margin + co_span) / step).astype(np.int32)
    # Round up to nearest multiple of 8 for GPU
    ngrid = ((ngrid + 7) // 8) * 8
    origin = np.array([-margin, -margin, -margin], dtype=np.float32)
    grid_spec = {
        'origin': origin,
        'dA': np.array([step, 0.0, 0.0], dtype=np.float32),
        'dB': np.array([0.0, step, 0.0], dtype=np.float32),
        'dC': np.array([0.0, 0.0, step], dtype=np.float32),
        'ngrid': ngrid,
    }
    return grid_spec, ngrid, origin


def _co_tip_cache_dir():
    """Return global CO tip cache directory."""
    return os.path.join(os.path.expanduser('~'), '.cache', 'firecore', 'co_tips')


def _co_tip_cache_key(step, margin, fdata_dir, fdata_basis, backend='dftb'):
    """Compute a deterministic cache key for CO tip parameters.

    Version suffix invalidates broken caches from manual MO outer-product DM (pre-v2).
    """
    import hashlib
    # Normalize paths for portability
    fdata_dir_abs = os.path.normpath(os.path.abspath(fdata_dir))
    fdata_basis_abs = os.path.normpath(os.path.abspath(fdata_basis))
    # v2→v3: O snapped to voxel n//2 (not half-voxel geometric center)
    key_str = f"v3:step={step:.6f}:margin={margin:.6f}:backend={backend}:fdata={fdata_dir_abs}:basis={fdata_basis_abs}"
    return hashlib.sha256(key_str.encode('utf-8')).hexdigest()[:16]


def _get_cached_co_tip(step, margin, fdata_dir, fdata_basis, backend='dftb'):
    """Load cached CO tip if available; return (co_rho_total, co_rho_delta) or None."""
    cache_dir = _co_tip_cache_dir()
    key = _co_tip_cache_key(step, margin, fdata_dir, fdata_basis, backend)
    cache_subdir = os.path.join(cache_dir, key)
    total_path = os.path.join(cache_subdir, 'co_rho_total.npy')
    delta_path = os.path.join(cache_subdir, 'co_rho_delta.npy')
    if os.path.isfile(total_path) and os.path.isfile(delta_path):
        return np.load(total_path), np.load(delta_path)
    return None


def _save_cached_co_tip(co_rho_total, co_rho_delta, step, margin, fdata_dir, fdata_basis, backend='dftb'):
    """Save CO tip densities to global cache."""
    cache_dir = _co_tip_cache_dir()
    key = _co_tip_cache_key(step, margin, fdata_dir, fdata_basis, backend)
    cache_subdir = os.path.join(cache_dir, key)
    os.makedirs(cache_subdir, exist_ok=True)
    np.save(os.path.join(cache_subdir, 'co_rho_total.npy'), co_rho_total)
    np.save(os.path.join(cache_subdir, 'co_rho_delta.npy'), co_rho_delta)


def _call_compute_co_tip_script(out_dir, grid_spec, step, nscf, fdata_dir, fdata_basis, backend='dftb'):
    """Call compute_co_tip.py as subprocess.
    
    Args:
        backend: 'dftb' or 'firecore' (default: 'dftb')
    """
    import json, subprocess, sys
    _THIS_FILE = os.path.abspath(__file__)
    # compute_co_tip.py is in the same directory as AFM_utils.py (spammm/SPM/)
    script = os.path.join(os.path.dirname(_THIS_FILE), 'compute_co_tip.py')

    # Convert numpy arrays to lists for JSON serialization
    grid_spec_json = {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in grid_spec.items()}
    grid_spec_str = json.dumps(grid_spec_json)

    cmd = [sys.executable, script, out_dir, grid_spec_str, str(step), str(nscf), fdata_dir, fdata_basis, backend]
    print(f"  Running CO tip computation (backend={backend}): {' '.join(cmd[:5])} ...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"compute_co_tip.py failed:\n{result.stderr}\n{result.stdout}")
    print(result.stdout)
    return out_dir


def _pad_and_roll_co_tip(co_rho, target_shape):
    """Pad CO density with zeros to target grid and roll so O peak is at (0,0,0).

    FFT convolution convention: tip origin (O atom) must sit at array index (0,0,0).
    Finds the actual density peak after centering (robust to odd/even ngrid), then rolls.
    """
    tip_tot, _ = _pad_and_roll_co_tip_pair(co_rho, None, target_shape)
    return tip_tot


def _pad_and_roll_co_tip_pair(tip_tot, tip_del, target_shape):
    """Pad+roll tip_tot (and tip_del) so tip_tot peak → (0,0,0); **same** shift for both.

    Never roll tip_del on its own |Δρ| peak — that misaligns ES vs Pauli (diagnosed 2026-07-21).
    tip_del=None → only tip_tot returned as (tot, None).
    """
    nx_t, ny_t, nz_t = target_shape

    def _pad(src):
        if src is None:
            return None
        src = np.asarray(src, dtype=np.float32)
        nx_c, ny_c, nz_c = src.shape
        ox = (nx_t - nx_c) // 2
        oy = (ny_t - ny_c) // 2
        oz = (nz_t - nz_c) // 2
        padded = np.zeros(target_shape, dtype=np.float32)
        padded[ox:ox + nx_c, oy:oy + ny_c, oz:oz + nz_c] = src
        return padded

    tot = _pad(tip_tot)
    dele = _pad(tip_del)
    peak = np.unravel_index(int(np.argmax(np.abs(tot))), tot.shape)
    for ax, p in enumerate(peak):
        if p != 0:
            tot = np.roll(tot, -int(p), axis=ax)
            if dele is not None:
                dele = np.roll(dele, -int(p), axis=ax)
    return tot, dele


# Apex van der Waals radii from ElementTypes.dat (the atom that points at the sample).
# TIP_DH_EXTRA is the residual, measured on the Svec set_3 molecule (2026-10-31), that
# RvdW alone did not cover: Cl still inverted ~0.2 Å late and Br ~0.3 Å late versus CO.
# tip_height_offset is what `run_spm.py afm` adds to --h-min/--h-max for those tips.
TIP_APEX_RVDW = {'co': 1.7500, 'clh': 1.9735, 'brh': 2.0000}
TIP_DH_EXTRA = {'co': 0.0, 'clh': 0.20, 'brh': 0.30}
# Halogen-down diatomics. Bonds are experimental gas-phase H–X. q_val is the 3ob
# valence count (H 1 + halogen 7), not the nuclear charge. mio-1-1 has no Cl/Br SKFs,
# so these tips are always 3ob-3-1 even when the sample basis is mio.
HX_TIP_SPEC = {
    'clh': {'Z': 17, 'bond': 1.2746, 'q_val': 8.0, 'elem': 'Cl'},
    'brh': {'Z': 35, 'bond': 1.4144, 'q_val': 8.0, 'elem': 'Br'},
}


def tip_height_offset(tip_mode):
    """Å added to a CO probe-height window so this tip inverts in the same column.

    Zero for ``co`` and ``gaussian``. ClH/BrH = (RvdW_apex − RvdW_O) + the residual
    in ``TIP_DH_EXTRA``. Pauli A,β and C6 stay the CO calibration; only the apex
    density and this height change.
    """
    t = str(tip_mode).lower()
    if t in ('co', 'gaussian'):
        return 0.0
    if t not in TIP_APEX_RVDW:
        raise ValueError(f"no height offset for tip_mode={tip_mode!r}")
    return (TIP_APEX_RVDW[t] - TIP_APEX_RVDW['co']) + float(TIP_DH_EXTRA.get(t, 0.0))


def _hx_tip_cache_dir(tip_mode, step, margin):
    spec = HX_TIP_SPEC[tip_mode]
    tag = f"v1_step{float(step):.4f}_m{float(margin):.2f}_b{spec['bond']:.4f}"
    return os.path.join(os.path.expanduser('~'), '.cache', 'firecore', 'hx_tips', tip_mode, tag)


def _hx_tip_geometry(spec, step, margin):
    """Halogen on a voxel, H along +z (away from the sample after the peak roll)."""
    bond = float(spec['bond'])
    step = float(step)
    pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, bond]], dtype=np.float64)
    lo = pos.min(0) - float(margin)
    hi = pos.max(0) + float(margin)
    ijk_apex = np.round(-lo / step).astype(np.int32)
    origin = -ijk_apex.astype(np.float64) * step
    ngrid = np.ceil((hi - origin) / step).astype(np.int32) + 1
    if np.any(ijk_apex < 0) or np.any(ijk_apex >= ngrid):
        raise RuntimeError(f"apex voxel {ijk_apex} outside ngrid {ngrid}")
    return pos, origin, ngrid, ijk_apex


def _hx_tip_densities(tip_mode, target_shape, step, margin=4.0, output_dir=None,
                      force_recompute=False, pad_mode='cpu'):
    """3ob DFTB total ρ and Δρ for a halogen-down HX tip. Peak is the halogen."""
    spec = HX_TIP_SPEC[tip_mode]
    step = float(step)
    cache = _hx_tip_cache_dir(tip_mode, step, margin)
    tot_path = os.path.join(cache, 'rho_total.npy')
    del_path = os.path.join(cache, 'rho_delta.npy')
    if (not force_recompute) and os.path.isfile(tot_path) and os.path.isfile(del_path):
        print(f"  Loading cached {tip_mode} tip ({cache})...")
        rho_tot = np.load(tot_path)
        rho_del = np.load(del_path)
    else:
        from spammm.config_utils import get_dftb_basis_path
        basis_hsd = get_dftb_basis_path('3ob-3-1')
        if not basis_hsd:
            raise RuntimeError("3ob-3-1 basis HSD not found; ClH/BrH tips cannot use mio-1-1")
        pos, origin, ngrid, ijk_apex = _hx_tip_geometry(spec, step, margin)
        types = np.array([int(spec['Z']), 1], dtype=np.int32)
        grid_spec = {
            'origin': origin.astype(np.float32),
            'dA': np.array([step, 0.0, 0.0], dtype=np.float32),
            'dB': np.array([0.0, step, 0.0], dtype=np.float32),
            'dC': np.array([0.0, 0.0, step], dtype=np.float32),
            'ngrid': ngrid,
        }
        work = output_dir or os.path.join(cache, 'dftb_work')
        os.makedirs(work, exist_ok=True)
        print(f"  Computing {tip_mode} tip on 3ob-3-1 "
              f"({spec['elem']} at z=0, H at z=+{spec['bond']:.4f} Å, grid={tuple(int(v) for v in ngrid)})...")
        res = get_density_from_dftb_dense(
            pos, types, basis_hsd, work, grid_spec=grid_spec, step=step, margin=margin,
            z_extra=0.0, verbosity=0, need_ves=False)
        rho_tot = np.asarray(res['rho_scf'], dtype=np.float32)
        rho_del = np.asarray(res['rho_scf'] - res['rho_na'], dtype=np.float32)
        q_tot = float(rho_tot.sum() * step ** 3)
        q_del = float(rho_del.sum() * step ** 3)
        peak = np.unravel_index(int(np.argmax(rho_tot)), rho_tot.shape)
        print(f"  {tip_mode} q_scf={q_tot:.3f} (valence {spec['q_val']:.0f})  "
              f"q_Δρ={q_del:+.4f}  peak={peak}  apex={tuple(int(v) for v in ijk_apex)}")
        if abs(q_tot - spec['q_val']) > 1.5:
            raise RuntimeError(
                f"{tip_mode}: integrated density {q_tot:.3f} e is not the 3ob valence "
                f"count {spec['q_val']:.0f}")
        if any(abs(int(peak[i]) - int(ijk_apex[i])) > 1 for i in range(3)):
            raise RuntimeError(f"{tip_mode}: density peak {peak} is not on the halogen voxel {tuple(ijk_apex)}")
        os.makedirs(cache, exist_ok=True)
        np.save(tot_path, rho_tot)
        np.save(del_path, rho_del)

    if pad_mode == 'none':
        return rho_tot.astype(np.float32), rho_del.astype(np.float32)
    rho_total = _pad_and_roll_co_tip(rho_tot, target_shape)
    rho_delta = _pad_and_roll_co_tip(rho_del, target_shape)
    peak = np.unravel_index(int(np.argmax(np.abs(rho_total))), rho_total.shape)
    if peak != (0, 0, 0):
        print(f"  WARNING: {tip_mode} tip peak not at (0,0,0) after roll: {peak}")
    return rho_total.astype(np.float32), rho_delta.astype(np.float32)


def get_tip_densities(tip_mode, target_shape, step, margin=4.0, sigma=0.7,
                      basis='mio-1-1', output_dir=None, co_tip_dir=None,
                      fdata_dir=None, fdata_basis=None, backend='dftb',
                      force_recompute=False, pad_mode='cpu'):
    """Prepare tip densities for FDBM Pauli/ES convolution.

    tip_mode:
      'gaussian' — isotropic Gaussian at (0,0,0) (fast; ES uses same as Pauli)
      'co'       — real CO tip density (O at (0,0,0) after roll, C along +z)
      'clh'      — HCl, Cl down (3ob DFTB total ρ + Δρ; H along +z)
      'brh'      — HBr, Br down (same). mio-1-1 cannot build these.

    Both channels of one tip come from that tip. Pauli uses total ρ, electrostatics
    use Δρ. A, β and the CO dispersion scalar are not part of the density.

    pad_mode:
      'cpu'  — pad+roll on host to target_shape (legacy)
      'none' — return raw arrays (possibly smaller); caller pads on GPU (fast S3)

    Returns (rho_tip_total, rho_tip_delta) as float32.
    """
    tip_mode = tip_mode.lower()
    nx, ny, nz = target_shape

    if tip_mode == 'gaussian':
        rho_total = afm.build_gaussian_tip((nx, ny, nz), step, sigma).astype(np.float32)
        rho_delta = rho_total  # no NA subtraction for Gaussian model
        print(f"  Tip mode=gaussian  sigma={sigma}  shape={rho_total.shape}  peak@{(0,0,0)}  q≈{rho_total.sum()*step**3:.3f}")
        return rho_total, rho_delta

    if tip_mode in HX_TIP_SPEC:
        return _hx_tip_densities(tip_mode, target_shape, step, margin=margin,
                                 output_dir=output_dir, force_recompute=force_recompute,
                                 pad_mode=pad_mode)

    if tip_mode != 'co':
        raise ValueError(f"Unknown tip_mode={tip_mode!r}; use 'gaussian', 'co', 'clh', or 'brh'")

    if fdata_dir is None:
        fdata_dir = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tests', 'pyFireball', 'Fdata'))
    if fdata_basis is None:
        fdata_basis = os.path.join(fdata_dir, 'basis')
    if output_dir is None:
        output_dir = os.path.join(os.path.expanduser('~'), '.cache', 'firecore', 'co_tip_work')
    os.makedirs(output_dir, exist_ok=True)

    co_rho_total_raw = co_rho_delta_raw = None
    if co_tip_dir is not None and os.path.isdir(co_tip_dir) and not force_recompute:
        print(f"  Loading precomputed CO tip from {co_tip_dir}...")
        co_rho_total_raw = np.load(os.path.join(co_tip_dir, 'co_rho_total.npy'))
        co_rho_delta_raw = np.load(os.path.join(co_tip_dir, 'co_rho_delta.npy'))
    if co_rho_total_raw is None and not force_recompute:
        cached = _get_cached_co_tip(step, margin, fdata_dir, fdata_basis, backend=backend)
        if cached is not None:
            from spammm.globals import debug_print
            debug_print(1, f"  Loading cached CO tip (step={step}, margin={margin}, backend={backend})...")
            co_rho_total_raw, co_rho_delta_raw = cached
    if co_rho_total_raw is None:
        print(f"  Computing CO tip on-the-fly (step={step}, backend={backend})...")
        co_tip_work = os.path.join(output_dir, 'co_tip_work')
        os.makedirs(co_tip_work, exist_ok=True)
        co_grid_spec, co_ngrid, co_origin = _compute_co_tip_grid(step=step, margin=margin)
        print(f"  CO grid: ngrid={co_ngrid}, origin={co_origin}")
        _call_compute_co_tip_script(co_tip_work, co_grid_spec, step, 100, fdata_dir, fdata_basis, backend=backend)
        co_rho_total_raw = np.load(os.path.join(co_tip_work, 'co_rho_total.npy'))
        co_rho_delta_raw = np.load(os.path.join(co_tip_work, 'co_rho_delta.npy'))
        _save_cached_co_tip(co_rho_total_raw, co_rho_delta_raw, step, margin, fdata_dir, fdata_basis, backend=backend)

    if pad_mode == 'none':
        from spammm.globals import debug_print
        debug_print(1, f"  Tip mode=co  raw={co_rho_total_raw.shape} (GPU pad/roll deferred)")
        return co_rho_total_raw.astype(np.float32), co_rho_delta_raw.astype(np.float32)

    rho_total = _pad_and_roll_co_tip(co_rho_total_raw, target_shape)
    rho_delta = _pad_and_roll_co_tip(co_rho_delta_raw, target_shape)
    peak = np.unravel_index(int(np.argmax(np.abs(rho_total))), rho_total.shape)
    q = float(rho_total.sum() * step**3)
    from spammm.globals import debug_print
    debug_print(1, f"  Tip mode=co  raw={co_rho_total_raw.shape} → rolled={rho_total.shape}  peak={peak}  q={q:.3f}")
    if peak != (0, 0, 0):
        print(f"  WARNING: CO tip peak not at (0,0,0) after roll: {peak}")
    return rho_total.astype(np.float32), rho_delta.astype(np.float32)


def _plot_co_tip_diagnostics(co_rho_total, co_rho_delta, output_dir, origin, step, title_suffix=""):
    """Plot diagnostic slices of padded+rolled CO tip density."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f'CO Tip Diagnostics {title_suffix}')

    def _plot_slice(ax, data, axis, idx, title):
        if axis == 0:
            sl = data[idx, :, :].T
            exts = [origin[1], origin[1] + data.shape[1]*step, origin[2], origin[2] + data.shape[2]*step]
            xl, yl = 'y [A]', 'z [A]'
        elif axis == 1:
            sl = data[:, idx, :].T
            exts = [origin[0], origin[0] + data.shape[0]*step, origin[2], origin[2] + data.shape[2]*step]
            xl, yl = 'x [A]', 'z [A]'
        else:
            sl = data[:, :, idx].T
            exts = [origin[0], origin[0] + data.shape[0]*step, origin[1], origin[1] + data.shape[1]*step]
            xl, yl = 'x [A]', 'y [A]'
        im = ax.imshow(sl, origin='lower', extent=exts, cmap='magma', aspect='equal')
        ax.set_title(title)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        # NOTE: always aspect='equal' for spatial maps (1 Å x = 1 Å y/z). Never aspect='auto'.
        plt.colorbar(im, ax=ax, fraction=0.03)

    nx, ny, nz = co_rho_total.shape
    # Slice through origin (0,0,0) where oxygen should be after roll
    ix, iy, iz = 0, 0, 0

    _plot_slice(axes[0, 0], co_rho_total, 0, ix, f'Total YZ (ix={ix} - through origin)')
    _plot_slice(axes[0, 1], co_rho_total, 1, iy, f'Total XZ (iy={iy} - through origin)')
    _plot_slice(axes[0, 2], co_rho_total, 2, iz, f'Total XY (iz={iz} - through origin)')

    _plot_slice(axes[1, 0], co_rho_delta, 0, ix, f'Delta YZ (ix={ix} - through origin)')
    _plot_slice(axes[1, 1], co_rho_delta, 1, iy, f'Delta XZ (iy={iy} - through origin)')
    _plot_slice(axes[1, 2], co_rho_delta, 2, iz, f'Delta XY (iz={iz} - through origin)')

    fname = os.path.join(output_dir, f'co_tip_diagnostics{title_suffix.replace(" ", "_")}.png')
    plt.tight_layout()
    plt.savefig(fname, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  CO tip diagnostic plot: {fname}")


def run_afm_from_xyz(
    xyz_file,
    output_dir,
    basis,
    slako_prefix='mio-1-1',
    co_tip_dir=None,
    fdata_dir=None,
    fdata_basis=None,
    work_dir=None,
    step=0.1, margin=4.0, z_extra=6.0,
    scan_range=3.0, scan_step=0.1,
    height_range=(3.0, 6.5), height_step=0.1,
    pauli_params=None,
    pauli_fit_params=None,
    fit_pauli=False,
    fit_pauli_params=None,
    vdw_params={'C6_CO': 30.0},
    relax_params={'K_LAT': 0.5},
    plot_steps=True,
    use_dense_projection=False,
    max_shells=None,
    stm_params=None,
    ppm_mode=False,
    backend='dftb'
):
    """
    Full AFM simulation pipeline from .xyz to AFM images via DFTB+ density.

    Args:
        xyz_file: path to .xyz file
        output_dir: all outputs go here
        basis: basis list from parse_basis_hsd_ang (required)
        slako_prefix: Slater-Koster prefix for DFTB+
        co_tip_dir: directory with co_rho_total.npy + co_rho_delta.npy (optional;
                    if not provided or missing, CO is computed on-the-fly)
        fdata_dir: Fireball Fdata directory (required if co_tip_dir not provided)
        fdata_basis: OpenCL basis directory (required if co_tip_dir not provided)
        work_dir: DFTB+ scratch dir (default: output_dir/dftb_work)
        step/margin/z_extra: grid parameters
        scan_range/scan_points/height_range/height_step: scan parameters
        pauli_params/vdw_params/relax_params: physics parameters
        plot_steps: save intermediate plots
        use_dense_projection: use dense matrix projection (supports d-orbitals, faster)
        max_shells: max angular momentum shells (2=sp, 3=spd); auto-detected if None
        stm_params: dict with STM parameters for optional STM computation

    Returns:
        dict with 'df', 'intermediates', 'grid_spec'
    """
    import spammm.atomicUtils as au
    ELEM_Z = {'H':1,'C':6,'N':7,'O':8,'F':9,'P':15,'S':16,'Cl':17,'Br':35,'I':53}

    os.makedirs(output_dir, exist_ok=True)
    if work_dir is None:
        work_dir = os.path.join(output_dir, 'dftb_work')

    # Load molecule
    print(f"\nLoading molecule from {xyz_file}")
    pos, _, names, _, _ = au.load_xyz(xyz_file)
    atomPos  = np.array(pos, dtype=np.float64)
    atomTypes = np.array([ELEM_Z[e] for e in names], dtype=np.int32)
    print(f"  {len(atomPos)} atoms")

    # Scan grid (compute points from step size)
    x_min, x_max = atomPos[:,0].min()-scan_range, atomPos[:,0].max()+scan_range
    y_min, y_max = atomPos[:,1].min()-scan_range, atomPos[:,1].max()+scan_range
    scan_points_x = int(np.ceil((x_max - x_min) / scan_step))
    scan_points_y = int(np.ceil((y_max - y_min) / scan_step))
    scan_xs = np.linspace(x_min, x_max, scan_points_x)
    scan_ys = np.linspace(y_min, y_max, scan_points_y)
    heights  = np.arange(height_range[0], height_range[1], height_step)

    # Set up Slater-Koster path
    from spammm.quantum.DFTB_utils import SK_PATHS as _SK_PATHS
    if slako_prefix == 'mio-1-1':
        slako_prefix = _SK_PATHS.get('mio-1-1', slako_prefix)
    elif slako_prefix == '3ob-3-1':
        slako_prefix = _SK_PATHS.get('3ob-3-1', slako_prefix)

    # Get densities from DFTB+ (sparse or dense method)
    if work_dir is None:
        work_dir = os.path.join(output_dir, 'dftb_work')

    if use_dense_projection:
        # Use dense matrix projection (supports d-orbitals, faster)
        print("\nUsing dense matrix projection (supports d-orbitals)")
        # Use wfc.*.hsd file from spammm/DFTB/data/ (STO basis parameters, not waveplot_in.hsd)
        # Extract basis name from slako_prefix path (e.g., '/path/to/3ob-3-1/' -> '3ob-3-1')
        basis_name = slako_prefix.rstrip('/').split('/')[-1] if '/' in slako_prefix else slako_prefix
        if not basis_name:
            basis_name = '3ob-3-1'  # Default fallback
        _ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
        basis_hsd_path = os.path.join(_ROOT, 'spammm', 'DFTB', 'data', f'wfc.{basis_name}.hsd')
        if not os.path.exists(basis_hsd_path):
            raise FileNotFoundError(f"Basis file not found: {basis_hsd_path}. Make sure wfc.{basis_name}.hsd exists in spammm/DFTB/data/")
        print(f"  Using basis file: {basis_hsd_path}")
        d = get_density_from_dftb_dense(atomPos, atomTypes, basis_hsd_path, work_dir,
                                          step=step, margin=margin, z_extra=z_extra,
                                          verbosity=1 if plot_steps else 0, max_shells=max_shells)
    else:
        # Use standard sparse projection
        d = get_density_from_dftb_plus(atomPos, atomTypes, basis, slako_prefix, work_dir,
                                          step=step, margin=margin, z_extra=z_extra)

    # Plot density slices to check anisotropy
    if plot_steps:
        z_heights = [0.0, 2.0, 2.5]
        for z in z_heights:
            iz = int(np.clip(np.round((z - d['origin'][2]) / step), 0, d['rho_scf'].shape[2]-1))
            plot_xy_slice(d['rho_scf'], d['origin'], step, iz, f'SCF Density z={z}A', f'step1_rho_scf_z{z:.1f}.png', output_dir)
            plot_xy_slice(d['rho_na'], d['origin'], step, iz, f'Neutral Atom Density z={z}A', f'step1_rho_na_z{z:.1f}.png', output_dir)
            plot_xy_slice(d['rho_diff'], d['origin'], step, iz, f'Delta Density z={z}A', f'step1_rho_diff_z{z:.1f}.png', output_dir, sym=True, cmap='bwr')

    # Save grid spec for later fitting
    grid_spec_path = os.path.join(output_dir, 'grid_spec.txt')
    with open(grid_spec_path, 'w') as f:
        f.write(f"origin = {d['origin'].tolist()}\n")
        f.write(f"ngrid = {d['ngrid'].tolist()}\n")
        f.write(f"step = {step}\n")
    print(f"  Saved grid spec to {grid_spec_path}")

    # CO tip: load precomputed or compute on-the-fly
    target_shape = tuple(d['ngrid'])
    co_origin = None
    if co_tip_dir is not None and os.path.isdir(co_tip_dir):
        print(f"\nLoading precomputed CO tip from {co_tip_dir}...")
        co_rho_total_raw = np.load(os.path.join(co_tip_dir, 'co_rho_total.npy'))
        co_rho_delta_raw = np.load(os.path.join(co_tip_dir, 'co_rho_delta.npy'))
        print(f"  Raw CO tip shape: {co_rho_total_raw.shape}")
    else:
        # Check global cache first
        if fdata_dir is None or fdata_basis is None:
            _ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
            fdata_dir = fdata_dir or os.path.join(_ROOT, 'tests', 'pyFireball', 'Fdata')
            fdata_basis = fdata_basis or os.path.join(fdata_dir, 'basis')

        cached = _get_cached_co_tip(step, margin, fdata_dir, fdata_basis, backend)
        if cached is not None:
            print(f"\nLoading cached CO tip (step={step}, margin={margin})...")
            co_rho_total_raw, co_rho_delta_raw = cached
            print(f"  Raw CO tip shape: {co_rho_total_raw.shape}")
        else:
            print(f"\nComputing CO tip on-the-fly (step={step})...")
            co_tip_work = os.path.join(output_dir, 'co_tip_work')
            os.makedirs(co_tip_work, exist_ok=True)
            co_grid_spec, co_ngrid, co_origin = _compute_co_tip_grid(step=step, margin=margin)
            print(f"  CO grid: ngrid={co_ngrid}, origin={co_origin}")
            _call_compute_co_tip_script(co_tip_work, co_grid_spec, step, 100, fdata_dir, fdata_basis, backend=backend)
            co_rho_total_raw = np.load(os.path.join(co_tip_work, 'co_rho_total.npy'))
            co_rho_delta_raw = np.load(os.path.join(co_tip_work, 'co_rho_delta.npy'))
            print(f"  Raw CO tip shape: {co_rho_total_raw.shape}")
            # Save to global cache for future runs
            _save_cached_co_tip(co_rho_total_raw, co_rho_delta_raw, step, margin, fdata_dir, fdata_basis, backend)
            print(f"  Cached CO tip for future runs.")

    # Pad with zeros and roll so O atom is at index 0
    print(f"  Padding CO tip to target shape {target_shape}...")
    co_rho_total = _pad_and_roll_co_tip(co_rho_total_raw, target_shape)
    co_rho_delta = _pad_and_roll_co_tip(co_rho_delta_raw, target_shape)
    print(f"  Padded+rolled CO tip shape: {co_rho_total.shape}")

    # Diagnostic plots
    if plot_steps:
        co_diag_dir = os.path.join(output_dir, 'co_tip_diagnostics')
        os.makedirs(co_diag_dir, exist_ok=True)
        if co_origin is not None:
            _plot_co_tip_diagnostics(co_rho_total_raw, co_rho_delta_raw, co_diag_dir, co_origin, step, title_suffix="_raw")
        _plot_co_tip_diagnostics(co_rho_total, co_rho_delta, co_diag_dir, d['origin'], step, title_suffix="_padded_rolled")
        # Also save central profiles to verify symmetry
        nx, ny, nz = co_rho_total.shape
        cx, cy, cz = nx // 2, ny // 2, nz // 2
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        xs = np.arange(nx) * step + d['origin'][0]
        axes[0].plot(xs, co_rho_total[:, cy, cz], 'b-', label='x profile')
        axes[0].axvline(xs[cx], color='r', ls='--', label='center')
        axes[0].set_title('X profile through center')
        axes[0].set_xlabel('x [A]')
        axes[0].legend()
        ys = np.arange(ny) * step + d['origin'][1]
        axes[1].plot(ys, co_rho_total[cx, :, cz], 'g-', label='y profile')
        axes[1].axvline(ys[cy], color='r', ls='--', label='center')
        axes[1].set_title('Y profile through center')
        axes[1].set_xlabel('y [A]')
        axes[1].legend()
        zs = np.arange(nz) * step + d['origin'][2]
        axes[2].plot(zs, co_rho_total[cx, cy, :], 'm-', label='z profile')
        axes[2].axvline(zs[cz], color='r', ls='--', label='center')
        axes[2].set_title('Z profile through center')
        axes[2].set_xlabel('z [A]')
        axes[2].legend()
        plt.tight_layout()
        prof_path = os.path.join(co_diag_dir, 'co_tip_center_profiles.png')
        plt.savefig(prof_path, dpi=120, bbox_inches='tight')
        plt.close()
        print(f"  CO tip profiles: {prof_path}")

    # Prepare STM parameters for run_afm_pipeline
    stm_kwargs = {}
    if stm_params and stm_params.get('compute', False):
        # STM requires dense projection data
        if not use_dense_projection:
            raise ValueError("STM computation requires use_dense_projection=True")
        print(f"[run_afm_from_xyz] STM requested: stm_params keys={list(stm_params.keys())} use_dense_projection={use_dense_projection}")
        if d.get('projector') is None or d.get('eigvecs') is None or d.get('eigvals') is None:
            raise ValueError(f"STM requested but missing dense projection outputs: projector={d.get('projector') is not None} eigvecs={d.get('eigvecs') is not None} eigvals={d.get('eigvals') is not None}. This indicates get_density_from_dftb_plus() didn't return them.")
        stm_kwargs['stm_params'] = stm_params
        stm_kwargs['projector'] = d.get('projector')
        stm_kwargs['norb_per_atom'] = d.get('norb_per_atom')
        stm_kwargs['orb_offsets'] = d.get('orb_offsets')
        stm_kwargs['atoms_dict'] = d.get('atoms_dict')
        stm_kwargs['eigvecs'] = d.get('eigvecs')
        stm_kwargs['eigvals'] = d.get('eigvals')

    return run_afm_pipeline(
        d['rho_scf'], d['rho_na'], d['rho_diff'], d['V_ES'],
        co_rho_total, co_rho_delta,
        atomPos, atomTypes,
        d['origin'], step, d['ngrid'],
        scan_xs, scan_ys, heights,
        output_dir,
        pauli_params=pauli_params, pauli_fit_params=pauli_fit_params,
        fit_pauli=fit_pauli, fit_pauli_params=fit_pauli_params,
        vdw_params=vdw_params, relax_params=relax_params, plot_steps=plot_steps,
        ppm_mode=ppm_mode,
        **stm_kwargs
    )


def plot_diagnostic_panel(E_pauli, E_es, E_vdw, E_total, origin, step, heights, output_dir):
    """Plot diagnostic panel with 4 columns (Total, Pauli, Electrostatics, vdW) and n-rows for heights.

    Each subplot has symmetric vmin/vmax zero-centered with its own colorbar (seismic colormap).
    Shows field slices at z=0 (molecular plane) for all heights to show field structure.
    """
    import matplotlib.pyplot as plt
    from scipy.ndimage import map_coordinates
    n_heights = len(heights)
    fig, axes = plt.subplots(n_heights, 4, figsize=(16, 3*n_heights))
    if n_heights == 1:
        axes = axes.reshape(1, -1)

    # Use z=0 slice (molecular plane) for all heights to show field structure
    iz_0 = int(np.clip(np.round((0.0 - origin[2]) / step), 0, E_total.shape[2]-1))
    
    for iz, z in enumerate(heights):
        # Compute actual z-index from physical z coordinate
        iz_grid = int(np.clip(np.round((z - origin[2]) / step), 0, E_total.shape[2]-1))
        for icol, (field, title) in enumerate([
            (E_total, 'Total'),
            (E_pauli, 'Pauli'),
            (E_es, 'Electrostatics'),
            (E_vdw, 'vdW'),
        ]):
            ax = axes[iz, icol]
            slice_data = field[:, :, iz_grid]
            vmax = np.max(np.abs(slice_data))
            im = ax.imshow(slice_data.T, origin='lower', cmap='seismic', vmin=-vmax, vmax=vmax)
            ax.set_title(f'{title} z={z:.1f}Å iz={iz_grid}')
            plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)

    plt.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.95, wspace=0.25, hspace=0.2)
    plt.savefig(os.path.join(output_dir, 'diagnostic_panel.png'), dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved diagnostic panel: {os.path.join(output_dir, 'diagnostic_panel.png')}")


def plot_diagnostic_slices(E_pauli, E_es, E_vdw, origin, step, heights, output_dir):
    """Plot 3x3 diagnostic: Pauli, ES, vdW with XY, XZ, YZ slices through origin.

    All slices pass through origin (0,0,0) to show field structure.
    Probe heights are marked with gray dotted lines on XZ and YZ slices.
    """
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    fig.suptitle('Energy Field Slices Through Origin (0,0,0)')
    
    # Slice indices through origin
    ix = 0
    iy = 0
    iz = int(np.clip(np.round((0.0 - origin[2]) / step), 0, E_pauli.shape[2]-1))
    
    fields = [(E_pauli, 'Pauli'), (E_es, 'Electrostatics'), (E_vdw, 'vdW')]
    
    for row, (field, title) in enumerate(fields):
        # XY slice
        xy_slice = field[:, :, iz].T
        vmax = np.max(np.abs(xy_slice))
        x_min = origin[0]
        x_max = origin[0] + field.shape[0] * step
        y_min = origin[1]
        y_max = origin[1] + field.shape[1] * step
        im = axes[row, 0].imshow(xy_slice, origin='lower', extent=[x_min, x_max, y_min, y_max], 
                                 cmap='seismic', vmin=-vmax, vmax=vmax, aspect='equal')
        axes[row, 0].set_title(f'{title} XY (iz={iz})')
        axes[row, 0].set_xlabel('x [Å]')
        axes[row, 0].set_ylabel('y [Å]')
        plt.colorbar(im, ax=axes[row, 0], fraction=0.03, pad=0.02)
        
        # XZ slice
        xz_slice = field[ix, :, :].T
        vmax = np.max(np.abs(xz_slice))
        y_min = origin[1]
        y_max = origin[1] + field.shape[1] * step
        z_min = origin[2]
        z_max = origin[2] + field.shape[2] * step
        im = axes[row, 1].imshow(xz_slice, origin='lower', extent=[y_min, y_max, z_min, z_max], 
                                 cmap='seismic', vmin=-vmax, vmax=vmax, aspect='equal')
        axes[row, 1].set_title(f'{title} XZ (ix={ix})')
        axes[row, 1].set_xlabel('y [Å]')
        axes[row, 1].set_ylabel('z [Å]')
        plt.colorbar(im, ax=axes[row, 1], fraction=0.03, pad=0.02)
        # Mark probe heights with gray dotted lines
        for h in heights:
            axes[row, 1].axhline(y=h, color='gray', linestyle=':', alpha=0.7, linewidth=1)
        
        # YZ slice
        yz_slice = field[:, iy, :].T
        vmax = np.max(np.abs(yz_slice))
        x_min = origin[0]
        x_max = origin[0] + field.shape[0] * step
        im = axes[row, 2].imshow(yz_slice, origin='lower', extent=[x_min, x_max, z_min, z_max], 
                                 cmap='seismic', vmin=-vmax, vmax=vmax, aspect='equal')
        axes[row, 2].set_title(f'{title} YZ (iy={iy})')
        axes[row, 2].set_xlabel('x [Å]')
        axes[row, 2].set_ylabel('z [Å]')
        plt.colorbar(im, ax=axes[row, 2], fraction=0.03, pad=0.02)
        # Mark probe heights with gray dotted lines
        for h in heights:
            axes[row, 2].axhline(y=h, color='gray', linestyle=':', alpha=0.7, linewidth=1)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'diagnostic_panel_slices.png'), dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved diagnostic panel slices: {os.path.join(output_dir, 'diagnostic_panel_slices.png')}")


# ═══════════════════════════════════════════════════════════════════════════════
# Pauli Parameter Fitting (modular, reusable, portable)
# ═══════════════════════════════════════════════════════════════════════════════

def _fit_pauli_powerlaw(z, overlap_raw, e_ref, z_min=2.0, z_max=3.5):
    """Contact-wall Pauli fit (original / default): E_ref(z) ≈ A * overlap(z)^beta.

    Keeps only points with overlap>0 and E_ref>0 in [z_min, z_max] (typically
    ~1.5–2.0 or 2.0–3.0 Å where Pauli dominates and ES/vdW are assumed small).
    Seed: log-linear; refine: scipy curve_fit OLS on those positive points.

    For AFM-range residual fit (Kriging−ES−vdW, signed, z~[2.5,5]) use
    `_fit_pauli_powerlaw_residual` instead — do not change this function.
    """
    from scipy.optimize import curve_fit

    z = np.asarray(z, dtype=np.float64)
    overlap_raw = np.asarray(overlap_raw, dtype=np.float64)
    e_ref = np.asarray(e_ref, dtype=np.float64)
    mask = (z >= z_min) & (z <= z_max) & np.isfinite(overlap_raw) & np.isfinite(e_ref)
    if mask.sum() < 3:
        raise ValueError(f"Need >=3 points in fit range [{z_min},{z_max}]")
    o_fit = overlap_raw[mask]
    e_fit = e_ref[mask]
    pos_mask = (o_fit > 1e-15) & (e_fit > 1e-15)
    if pos_mask.sum() < 3:
        raise ValueError("Not enough positive points")
    o_pos, e_pos = o_fit[pos_mask], e_fit[pos_mask]
    log_o = np.log(o_pos)
    log_e = np.log(e_pos)
    beta_ll, lnA_ll = np.polyfit(log_o, log_e, 1)
    A_ll = np.exp(lnA_ll)
    def model(overlap, A, beta):
        return A * overlap**beta
    try:
        popt, _ = curve_fit(model, o_pos, e_pos, p0=[A_ll, beta_ll],
                            bounds=([0.0, 0.0], [1e6, 5.0]))
        A_nls, beta_nls = popt
        e_pred = model(o_pos, A_nls, beta_nls)
        ss_res = np.sum((e_pos - e_pred)**2)
        ss_tot = np.sum((e_pos - np.mean(e_pos))**2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    except Exception as e:
        print(f"  WARNING: Nonlinear fit failed ({e}), using log-linear")
        A_nls, beta_nls = A_ll, beta_ll
        e_pred = model(o_pos, A_nls, beta_nls)
        ss_res = np.sum((e_pos - e_pred)**2)
        ss_tot = np.sum((e_pos - np.mean(e_pos))**2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return A_nls, beta_nls, r2, e_pred


def _fit_pauli_powerlaw_residual(z, overlap_raw, e_ref, z_min=2.5, z_max=5.0):
    """AFM-range residual Pauli fit: E_ref(z) ≈ A * overlap(z)^beta with signed E_ref.

    Intended target: E_ref = Kriging − E_es − E_vdw on z ∈ [2.5, 5.0] Å (typical).
    Allows negative E_ref (OLS over all finite points with overlap>0). Model A·S^β
    stays ≥0, so negative residual regions pull toward weaker Pauli.

    Switch vs contact wall: use `_fit_pauli_powerlaw` for close-range E_ref>0 only.
    Returns (A, beta, R², e_pred_on_fit_mask) same as `_fit_pauli_powerlaw`.
    """
    from scipy.optimize import curve_fit

    z = np.asarray(z, dtype=np.float64)
    overlap_raw = np.asarray(overlap_raw, dtype=np.float64)
    e_ref = np.asarray(e_ref, dtype=np.float64)
    mask = ((z >= z_min) & (z <= z_max) & np.isfinite(overlap_raw) & np.isfinite(e_ref)
            & (overlap_raw > 1e-15))
    if mask.sum() < 3:
        raise ValueError(f"Need >=3 points in residual fit range [{z_min},{z_max}]")
    o_fit = overlap_raw[mask]
    e_fit = e_ref[mask]
    pos = e_fit > 1e-15
    if pos.sum() >= 3:
        beta_ll, lnA_ll = np.polyfit(np.log(o_fit[pos]), np.log(e_fit[pos]), 1)
        A_ll, beta_ll = float(np.exp(lnA_ll)), float(beta_ll)
    else:
        A_ll, beta_ll = 10.0, 0.8
    def model(overlap, A, beta):
        return A * overlap**beta
    try:
        popt, _ = curve_fit(model, o_fit, e_fit, p0=[A_ll, beta_ll],
                            bounds=([0.0, 0.0], [1e6, 5.0]))
        A_nls, beta_nls = float(popt[0]), float(popt[1])
    except Exception as e:
        print(f"  WARNING: residual nonlinear fit failed ({e}), using seed")
        A_nls, beta_nls = A_ll, beta_ll
    e_pred = model(o_fit, A_nls, beta_nls)
    ss_res = np.sum((e_fit - e_pred)**2)
    ss_tot = np.sum((e_fit - np.mean(e_fit))**2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return A_nls, beta_nls, r2, e_pred


def _load_fdbm_grids(fdbm_dir):
    """Load FDBM forcefield grids from directory.
    
    Loads overlap_raw (raw Pauli overlap, A=1 beta=1) for fitting,
    plus E_Pauli_field, E_ES_field, E_vdw_field for diagnostics.
    """
    paths = {
        'overlap_raw': os.path.join(fdbm_dir, 'overlap_raw.npy'),
        'pauli': os.path.join(fdbm_dir, 'E_Pauli_field.npy'),
        'es':    os.path.join(fdbm_dir, 'E_ES_field.npy'),
        'vdw':   os.path.join(fdbm_dir, 'E_vdw_field.npy'),
    }
    grids = {}
    for key, path in paths.items():
        grids[key] = np.load(path) if os.path.exists(path) else None
    return grids


def _load_dftb_zscan(zscan_dir):
    """Load DFTB z-scan reference data."""
    z_path = os.path.join(zscan_dir, 'zscan_z.npy')
    e_path = os.path.join(zscan_dir, 'zscan_energy_eV.npy')
    if not (os.path.exists(z_path) and os.path.exists(e_path)):
        return None, None
    z = np.load(z_path)
    e = np.load(e_path)
    return z, e - e[-1]  # Relative energy


def _plot_pauli_fit(z, e_ref, e_fitted, A, beta, fname, title, z_min=2.0, z_max=3.5, ref_label='Ref'):
    """Plot per-atom Pauli fit (linear + log)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    mask = (z >= z_min) & (z <= z_max)
    # Linear
    ax = axes[0]
    ax.plot(z, e_ref, 'o-', color='tab:blue', markersize=3, label=ref_label, zorder=3)
    ax.plot(z[mask], e_fitted[mask], 's--', color='tab:red', markersize=3, label=f'Fit A={A:.2f} b={beta:.3f}', zorder=2)
    ax.axvspan(z_min, z_max, alpha=0.08, color='gray', label='Fit range')
    ax.set_xlabel('z [Å]')
    ax.set_ylabel('Energy [eV]')
    ax.set_title(f'{title} (Linear)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    # Log
    ax = axes[1]
    pos = e_ref > 1e-12
    ax.semilogy(z[pos], e_ref[pos], 'o-', color='tab:blue', markersize=3, label=ref_label)
    ax.semilogy(z[mask], e_fitted[mask], 's--', color='tab:red', markersize=3, label='Fit')
    ax.axvspan(z_min, z_max, alpha=0.08, color='gray')
    ax.set_xlabel('z [Å]')
    ax.set_ylabel('Energy [eV]')
    ax.set_title(f'{title} (Log)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {fname}")


def _plot_fitting_summary(all_results, fname, basis, z_min, z_max):
    """Plot summary comparing all atoms."""
    import matplotlib.pyplot as plt
    n_atoms = len(all_results)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    # Panel 1: A_pauli per atom
    ax = axes[0, 0]
    idxs = [r['idx'] for r in all_results]
    As = [r['A'] for r in all_results]
    ax.bar(idxs, As, color='tab:orange')
    ax.set_xlabel('Atom index')
    ax.set_ylabel('A_pauli')
    ax.set_title(f'A_pauli per atom ({basis})')
    ax.grid(True, alpha=0.3, axis='y')
    # Panel 2: beta per atom
    ax = axes[0, 1]
    betas = [r['beta'] for r in all_results]
    ax.bar(idxs, betas, color='tab:green')
    ax.set_xlabel('Atom index')
    ax.set_ylabel('beta_pauli')
    ax.set_title(f'beta_pauli per atom ({basis})')
    ax.grid(True, alpha=0.3, axis='y')
    # Panel 3: RMSE per atom
    ax = axes[1, 0]
    rmses = [r['rmse_fit'] for r in all_results]
    ax.bar(idxs, rmses, color='tab:red')
    ax.set_xlabel('Atom index')
    ax.set_ylabel('RMSE fit [eV]')
    ax.set_title(f'RMSE(fit range) per atom ({basis})')
    ax.grid(True, alpha=0.3, axis='y')
    # Panel 4: All fitted curves overlaid
    ax = axes[1, 1]
    for r in all_results:
        z = r['z']
        e_fit = r['e_fitted']
        ax.plot(z, e_fit, '-', lw=1.0, label=f"atom {r['idx']}")
    ax.set_xlabel('z [Å]')
    ax.set_ylabel('Fitted Pauli [eV]')
    ax.set_title(f'Fitted Pauli curves ({basis})')
    ax.set_yscale('log')
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.axvspan(z_min, z_max, alpha=0.08, color='gray')
    plt.suptitle(f'Multi-Atom Summary: {basis}', fontsize=12)
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved summary: {fname}")


def _run_dftb_zscan_for_atom(target_idx, mol_names, mol_pos, tip_names, sk_prefix, 
                             z_distances, out_dir, xyz_path, tip_path):
    """Run DFTB z-scan for a single target atom. Returns z_vals, e_vals."""
    import time
    from spammm.quantum.DFTB_utils import SK_PATHS as _SK_PATHS, run_dftb_sp as _run_dftb_sp
    from spammm import atomicUtils as au
    
    HAU2EV = 27.211386245988
    target_name = mol_names[target_idx]
    target_pos = mol_pos[target_idx]
    atom_dir = os.path.join(out_dir, f'atom_{target_idx}')
    os.makedirs(atom_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Target atom {target_idx}: {target_name} at [{target_pos[0]:.4f}, {target_pos[1]:.4f}, {target_pos[2]:.4f}]")
    print(f"Output: {atom_dir}")
    print(f"{'='*60}")

    cache_path = os.path.join(atom_dir, 'zscan_results_cache.npz')
    results = []
    if os.path.exists(cache_path):
        print(f"Loading cache: {cache_path}")
        cache = np.load(cache_path, allow_pickle=True)
        cached_z = cache['z_distances']
        if np.allclose(cached_z, z_distances):
            results = cache['results'].tolist()
            print(f"  Using {len(results)} cached results")
        else:
            print("  Cache z-range mismatch, recomputing")

    if len(results) != len(z_distances):
        combined_names = list(mol_names) + list(tip_names)
        for iz, z in enumerate(z_distances):
            print(f"\n[z-scan {iz+1}/{len(z_distances)}] z = {z:.2f} Å")
            o_pos = np.array([target_pos[0], target_pos[1], target_pos[2] + z])
            c_pos = np.array([target_pos[0], target_pos[1], target_pos[2] + z + 1.13])
            co_pos_shifted = np.array([o_pos, c_pos])
            combined_pos = np.vstack([mol_pos, co_pos_shifted])

            work_dir = os.path.join(atom_dir, f'zscan_z{z:.2f}')
            t_start = time.time()
            try:
                energy_ha = _run_dftb_sp(work_dir, combined_names, combined_pos, sk_prefix)
                energy_ev = energy_ha * HAU2EV
                t_elapsed = time.time() - t_start
                print(f"  Energy: {energy_ha:.8f} Ha = {energy_ev:.6f} eV  ({t_elapsed:.1f}s)")
                results.append({'z': float(z), 'energy_Ha': float(energy_ha), 'energy_eV': float(energy_ev)})
            except Exception as e:
                print(f"  ERROR: {e}")
                raise

        np.savez(cache_path, results=results, z_distances=z_distances)
        print(f"\nSaved cache to {cache_path}")

    z_vals = np.array([r['z'] for r in results])
    e_vals = np.array([r['energy_eV'] for r in results])
    np.save(os.path.join(atom_dir, 'zscan_z.npy'), z_vals)
    np.save(os.path.join(atom_dir, 'zscan_energy_eV.npy'), e_vals)

    with open(os.path.join(atom_dir, 'zscan_results.txt'), 'w') as f:
        f.write("DFTB Z-Scan Results\n")
        f.write("="*70 + "\n")
        f.write(f"Target: {target_name} [{target_pos[0]:.4f}, {target_pos[1]:.4f}, {target_pos[2]:.4f}]\n")
        f.write(f"CO bond: 1.13 Å\n\n")
        f.write(f"{'z [Å]':>10}  {'E [Ha]':>16}  {'E [eV]':>16}\n")
        f.write("-"*70 + "\n")
        for r in results:
            f.write(f"{r['z']:10.2f}  {r['energy_Ha']:16.8f}  {r['energy_eV']:16.6f}\n")

    e_rel = e_vals - e_vals[-1]
    print(f"\nAtom {target_idx} complete: {len(z_vals)} points")
    print(f"  Rel energy at contact: {e_rel[0]:.4f} eV")
    return z_vals, e_vals


def fit_pauli_parameters(xyz_file, basis='mio-1-1', target_indices=[0], 
                         fdbm_dir=None, zscan_dir=None, output_dir='fit_pauli',
                         z_min=2.0, z_max=3.0, generate_ref=False,
                         step=0.1, margin=4.0, z_extra=6.0,
                         sk_prefix=None, tip_xyz='CO.xyz',
                         scan_range=3.0, scan_step=0.1, height_range=[2.8, 3.6], height_step=0.1):
    """High-level modular function to fit Pauli parameters against DFTB reference.
    
    This function integrates the full fitting workflow:
    1. If fdbm_dir is None/missing: run FDBM pipeline with new CO tip handling
    2. If zscan_dir is None/missing and generate_ref=True: run DFTB z-scan
    3. Load FDBM grids and DFTB z-scan data
    4. For each target atom: extract profile, fit power-law, save results
    5. Generate summary plots and table
    
    Args:
        xyz_file: Path to molecule XYZ file
        basis: DFTB+ basis set (mio-1-1, 3ob-3-1, etc.)
        target_indices: List of atom indices to fit (e.g., [0, 1, 20, 21])
        fdbm_dir: Pre-computed FDBM grid directory (if None, generates on-the-fly)
        zscan_dir: Pre-computed DFTB z-scan directory (if None and generate_ref=True, generates)
        output_dir: Output directory for fitting results
        z_min, z_max: Fit range in Å (contact region)
        generate_ref: Whether to generate DFTB z-scan if missing
        step, margin, z_extra: Grid parameters for FDBM generation
        sk_prefix: DFTB+ Slater-Koster path (if None, uses default from dftb_utils)
        tip_xyz: Tip molecule XYZ file (default: CO.xyz)
        scan_range, scan_step: AFM scan parameters (for FDBM grid generation)
        height_range, height_step: AFM height parameters (for FDBM grid generation)
    
    Returns:
        dict: Fitting results with keys:
            - 'basis': basis set name
            - 'atoms': list of per-atom results (dict with A, beta, rmse, etc.)
            - 'A_mean', 'beta_mean': mean values across atoms
            - 'A_std', 'beta_std': standard deviations
    """
    import json
    import time
    from spammm import atomicUtils as au
    from spammm.quantum.DFTB import TestUtils as tu
    from spammm.quantum.DFTB_utils import SK_PATHS as _SK_PATHS
    
    A_PAULI_DEFAULT = 16.0
    t0 = time.time()
    os.makedirs(output_dir, exist_ok=True)
    
    # Load molecule
    mol_pos, _, mol_names, _, _ = au.load_xyz(xyz_file)
    mol_pos = np.array(mol_pos, dtype=np.float64)
    for idx in target_indices:
        if idx < 0 or idx >= len(mol_names):
            raise ValueError(f"Target index {idx} out of range (0-{len(mol_names)-1})")
    
    # Set up SK path
    if sk_prefix is None:
        if basis in _SK_PATHS:
            sk_prefix = _SK_PATHS[basis]
        else:
            raise ValueError(f"Basis '{basis}' not found in DFTB_utils.SK_PATHS; provide sk_prefix explicitly")
    
    # Step 1: Generate FDBM grids if needed
    if fdbm_dir is None or not os.path.isdir(fdbm_dir):
        print(f"\nGenerating FDBM grids for {basis}...")
        fdbm_dir = os.path.join(output_dir, f'fdbm_grids_{basis.replace("-", "_")}')
        os.makedirs(fdbm_dir, exist_ok=True)
        
        run_afm_from_xyz(
            xyz_file, output_dir=fdbm_dir, basis=basis,
            step=step, margin=margin, z_extra=z_extra,
            scan_range=scan_range, scan_step=scan_step,
            height_range=height_range, height_step=height_step,
            co_tip_dir=None,  # Force on-the-fly CO computation with new padding/rolling
            plot_steps=False
        )
        print(f"  FDBM grids saved to: {fdbm_dir}")
    
    # Load FDBM grids
    grids = _load_fdbm_grids(fdbm_dir)
    if grids['overlap_raw'] is None:
        raise FileNotFoundError(f"overlap_raw.npy not found in {fdbm_dir}. Run pipeline first (it saves raw overlap).")
    
    # Read grid spec
    log_path_grid = os.path.join(fdbm_dir, 'step1_density', 'log.txt')
    grid_spec_path = os.path.join(fdbm_dir, 'grid_spec.txt')
    origin, ngrid, step_grid = afm.read_grid_spec_from_log(log_path_grid)
    
    # Try grid_spec.txt (new format)
    if origin is None and os.path.exists(grid_spec_path):
        with open(grid_spec_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                if line.startswith('origin ='):
                    origin = np.array(eval(line.split('=')[1].strip()))
                elif line.startswith('ngrid ='):
                    ngrid = np.array(eval(line.split('=')[1].strip()))
                elif line.startswith('step ='):
                    step_grid = float(line.split('=')[1].strip())
    
    if origin is None:
        # Fallback: compute from grid shape and molecule
        pauli_shape = grids['pauli'].shape
        ngrid = pauli_shape
        step_grid = step  # Use the step parameter
        # Better estimate: center grid on molecule
        mol_center = mol_pos.mean(axis=0)
        grid_size = np.array(ngrid) * step_grid
        origin = mol_center - 0.5 * grid_size
        print(f"  WARNING: Could not read grid spec, estimated from molecule center")
    print(f"  Grid: origin={origin.round(2)} ngrid={ngrid} step={step_grid}")
    
    # Step 2: Generate DFTB z-scan if needed
    zscan_dir_base = zscan_dir if zscan_dir else os.path.join(output_dir, f'zscan_{basis.replace("-", "_")}')
    
    if generate_ref:
        print(f"\nGenerating DFTB z-scan reference for {basis}...")
        tip_path = os.path.join(os.path.dirname(xyz_file), tip_xyz)
        tip_pos, _, tip_names, _, _ = au.load_xyz(tip_path)
        
        z_distances = np.arange(2.0, 10.0 + 0.15*0.5, 0.15)
        print(f"  Z-scan: {len(z_distances)} points from {z_distances.min():.2f} to {z_distances.max():.2f} Å")
        
        for target_idx in target_indices:
            _run_dftb_zscan_for_atom(
                target_idx, mol_names, mol_pos, tip_names, sk_prefix,
                z_distances, zscan_dir_base, xyz_file, tip_path
            )
        print(f"  DFTB z-scan saved to: {zscan_dir_base}")
    
    # Step 3: Fit each atom
    all_results = []
    for target_idx in target_indices:
        target_name = mol_names[target_idx]
        target_pos = mol_pos[target_idx]
        atom_out_dir = os.path.join(output_dir, f'atom_{target_idx}')
        zscan_atom_dir = os.path.join(zscan_dir_base, f'atom_{target_idx}')
        os.makedirs(atom_out_dir, exist_ok=True)
        
        print(f"\nAtom {target_idx} ({target_name}) at [{target_pos[0]:.4f}, {target_pos[1]:.4f}, {target_pos[2]:.4f}]")
        
        # Load DFTB z-scan
        z_ref, e_ref = _load_dftb_zscan(zscan_atom_dir)
        if z_ref is None:
            raise FileNotFoundError(f"No z-scan found in {zscan_atom_dir}. Generate with --fit_generate_ref or provide valid --fit_zscan_dir")
        
        # Extract raw overlap profile at atom XY, at absolute z = target_pos[2] + z_ref
        # z_ref are distances ABOVE the atom (e.g. 2.0..10.0 Å)
        # extract_z_profile uses: z_abs = atom_pos[2] + z_distances
        overlap_col = tu.extract_z_profile(grids['overlap_raw'], target_pos, origin, step_grid, z_distances=z_ref)
        if overlap_col is None:
            raise ValueError(f"overlap_raw extraction failed for atom {target_idx}")
        overlap_safe = np.clip(overlap_col, 1e-30, None)
        
        # Diagnostics: verify z-grid alignment
        grid_z_range = [origin[2], origin[2] + grids['overlap_raw'].shape[2] * step_grid]
        print(f"  Grid z: [{grid_z_range[0]:.2f}, {grid_z_range[1]:.2f}] Å")
        print(f"  z_ref: [{z_ref.min():.2f}, {z_ref.max():.2f}] Å (above atom at z={target_pos[2]:.2f})")
        print(f"  z_abs at contact: {target_pos[2] + z_ref.min():.2f} Å")
        print(f"  overlap at z_ref[0]={z_ref[0]:.2f}: {overlap_col[0]:.4e}")
        idx_z3 = np.argmin(np.abs(z_ref - 3.0))
        print(f"  overlap at z_ref~3.0 (={z_ref[idx_z3]:.2f}): {overlap_col[idx_z3]:.4e}")
        print(f"  e_ref at z_ref~3.0: {e_ref[idx_z3]:.4e} eV")
        
        # Fit: E_DFTB = A_fit * overlap^beta_fit
        A_fit, beta_fit, r2, e_fitted_range = _fit_pauli_powerlaw(
            z_ref, overlap_safe, e_ref, z_min=z_min, z_max=z_max
        )
        
        e_fitted_all = A_fit * overlap_safe**beta_fit
        mask_fit = (z_ref >= z_min) & (z_ref <= z_max)
        rmse_fit = np.sqrt(np.mean((e_ref[mask_fit] - e_fitted_range)**2))
        rmse_all = np.sqrt(np.mean((e_ref - e_fitted_all)**2))
        
        print(f"  Fit: A={A_fit:.4f}, beta={beta_fit:.4f}, R2={r2:.6f}, RMSE(fit)={rmse_fit:.4e} eV")
        print(f"  Consistency check at z_ref~3.0: E_fit={e_fitted_all[idx_z3]:.4e} vs E_DFTB={e_ref[idx_z3]:.4e} eV")
        
        # Save
        params = {
            'basis': basis, 'atom_idx': target_idx, 'atom_name': target_name,
            'A_pauli': float(A_fit), 'beta_pauli': float(beta_fit),
            'R2_fit': float(r2), 'RMSE_fit': float(rmse_fit), 'RMSE_all': float(rmse_all),
            'fit_z_min': z_min, 'fit_z_max': z_max,
        }
        with open(os.path.join(atom_out_dir, 'params.json'), 'w') as f:
            json.dump(params, f, indent=2)
        
        np.save(os.path.join(atom_out_dir, 'z_ref.npy'), z_ref)
        np.save(os.path.join(atom_out_dir, 'e_ref.npy'), e_ref)
        np.save(os.path.join(atom_out_dir, 'overlap_col.npy'), overlap_col)
        np.save(os.path.join(atom_out_dir, 'e_fitted.npy'), e_fitted_all)
        
        # Plot
        _plot_pauli_fit(
            z_ref, e_ref, e_fitted_all, A_fit, beta_fit,
            fname=os.path.join(atom_out_dir, 'fit_pauli.png'),
            title=f'{target_name}{target_idx} ({basis})',
            z_min=z_min, z_max=z_max
        )
        
        all_results.append({
            'idx': target_idx, 'name': target_name, 'pos': target_pos,
            'A': A_fit, 'beta': beta_fit, 'r2': r2,
            'rmse_fit': rmse_fit, 'rmse_all': rmse_all,
            'z': z_ref, 'e_fitted': e_fitted_all, 'e_ref': e_ref,
        })
    
    # Step 4: Summary
    if len(all_results) > 1:
        _plot_fitting_summary(all_results, os.path.join(output_dir, 'summary_all_atoms.png'), basis, z_min, z_max)
    
    # Write summary table
    with open(os.path.join(output_dir, 'summary.txt'), 'w') as f:
        f.write("FDBM Pauli Fitting Summary\n")
        f.write("="*70 + "\n")
        f.write(f"Basis: {basis}\n")
        f.write(f"Atoms: {[r['idx'] for r in all_results]}\n")
        f.write(f"Fit range: z=[{z_min}, {z_max}] Å\n\n")
        f.write(f"{'Atom':>6} {'Name':>4} {'A_pauli':>10} {'beta':>8} {'R2':>10} {'RMSE_fit':>10} {'RMSE_all':>10}\n")
        f.write("-"*70 + "\n")
        for r in all_results:
            f.write(f"{r['idx']:6d} {r['name']:>4} {r['A']:10.2f} {r['beta']:8.4f} {r['r2']:10.6f} {r['rmse_fit']:10.4f} {r['rmse_all']:10.4f}\n")
        
        if len(all_results) > 1:
            As = [r['A'] for r in all_results]
            betas = [r['beta'] for r in all_results]
            f.write(f"\nMean ± std:\n")
            f.write(f"  A_pauli: {np.mean(As):.2f} ± {np.std(As):.2f}\n")
            f.write(f"  beta:    {np.mean(betas):.4f} ± {np.std(betas):.4f}\n")
        f.write(f"\nTime: {time.time()-t0:.1f}s\n")
    
    print(f"\nAll results saved to: {output_dir}/")
    
    # Return structured results
    result_dict = {
        'basis': basis,
        'atoms': all_results,
        'A_mean': np.mean([r['A'] for r in all_results]) if all_results else None,
        'beta_mean': np.mean([r['beta'] for r in all_results]) if all_results else None,
        'A_std': np.std([r['A'] for r in all_results]) if all_results else None,
        'beta_std': np.std([r['beta'] for r in all_results]) if all_results else None,
    }
    return result_dict


# =============================================================================
# pySCF-Specific Pauli Fitting
# =============================================================================

def _run_pyscf_zscan_for_atom(atom_name, atom_pos, tip_pos, tip_names, 
                              z_distances, output_dir, pyscf_method='RHF', 
                              pyscf_basis='sto-3g', pyscf_xc=None):
    """Run pySCF z-scan for isolated atom with CO tip.
    
    Computes interaction energy between isolated atom and CO tip at various heights.
    
    Args:
        atom_name: Element symbol (e.g., 'C', 'H', 'O')
        atom_pos: Atom position (3,) array in Angstrom
        tip_pos: CO tip atomic positions (N,3) array in Angstrom
        tip_names: CO tip element names (list of N strings)
        z_distances: Array of tip heights above atom (in Angstrom)
        output_dir: Directory to save results
        pyscf_method: pySCF SCF method ('RHF' or 'RKS')
        pyscf_basis: pySCF basis set (e.g., 'sto-3g', '6-31g')
        pyscf_xc: DFT XC functional for RKS (e.g., 'lda,vwn', 'pbe')
    
    Returns:
        z_array: Array of z distances (Å)
        e_array: Array of interaction energies (eV)
    """
    import pyscf
    from pyscf import gto, scf, dft
    import time
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Build isolated atom pySCF molecule at origin
    atom_z = int(gto.charge(atom_name))
    mol_atom = gto.M(
        atom=f'{atom_name} 0.0 0.0 0.0',
        basis=pyscf_basis,
        charge=0,
        spin=1 if atom_z % 2 == 1 else 0,  # Handle odd-electron atoms
        unit='Ang'
    )
    
    # Run SCF for isolated atom
    if pyscf_method.upper() == 'RHF':
        mf_atom = scf.RHF(mol_atom)
    elif pyscf_method.upper() == 'RKS':
        mf_atom = dft.RKS(mol_atom)
        if pyscf_xc is not None:
            mf_atom.xc = pyscf_xc
    else:
        raise ValueError(f"Unknown method: {pyscf_method}")
    
    mf_atom.kernel()
    e_atom = mf_atom.e_tot
    
    # Tip-only SCF (CO at origin)
    tip_str = '\n'.join([f'{name} {pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}' 
                         for name, pos in zip(tip_names, tip_pos)])
    mol_tip = gto.M(
        atom=tip_str,
        basis=pyscf_basis,
        charge=0,
        spin=0,  # CO is closed-shell
        unit='Ang'
    )
    
    if pyscf_method.upper() == 'RHF':
        mf_tip = scf.RHF(mol_tip)
    elif pyscf_method.upper() == 'RKS':
        mf_tip = dft.RKS(mol_tip)
        if pyscf_xc is not None:
            mf_tip.xc = pyscf_xc
    
    mf_tip.kernel()
    e_tip = mf_tip.e_tot
    
    # Scan tip heights
    z_array = []
    e_array = []
    
    print(f"  Running pySCF z-scan for {atom_name}: {len(z_distances)} heights")
    t0 = time.time()
    
    for i, z in enumerate(z_distances):
        # Position tip above atom at height z (oxygen at z above atom)
        # Maintain relative tip geometry
        tip_pos_shifted = tip_pos.copy()
        tip_pos_shifted[:, 2] = tip_pos_shifted[:, 2] + z  # Add z offset to maintain relative geometry
        
        tip_str_shifted = '\n'.join([f'{name} {pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}' 
                                     for name, pos in zip(tip_names, tip_pos_shifted)])
        
        # Combined system
        mol_combined = gto.M(
            atom=f'{atom_name} 0.0 0.0 0.0\n' + tip_str_shifted,
            basis=pyscf_basis,
            charge=0,
            spin=1 if atom_z % 2 == 1 else 0,  # Use atom spin
            unit='Ang'
        )
        
        if pyscf_method.upper() == 'RHF':
            mf_combined = scf.RHF(mol_combined)
        elif pyscf_method.upper() == 'RKS':
            mf_combined = dft.RKS(mol_combined)
            if pyscf_xc is not None:
                mf_combined.xc = pyscf_xc
        
        mf_combined.kernel()
        e_combined = mf_combined.e_tot
        
        # Interaction energy (Hartree -> eV)
        HARTREE_TO_EV = 27.2114
        e_int = (e_combined - e_atom - e_tip) * HARTREE_TO_EV
        
        z_array.append(z)
        e_array.append(e_int)
        
        if (i + 1) % 5 == 0:
            print(f"    {i+1}/{len(z_distances)}: z={z:.2f} Å, E_int={e_int:.4f} eV")
    
    print(f"  pySCF z-scan done in {time.time()-t0:.1f}s")
    
    # Reference energies to farthest distance (makes all positive, like DFTB)
    e_array = np.array(e_array)
    e_array = e_array - e_array[-1]
    
    # Take absolute value for Pauli repulsion (always repulsive)
    e_array = np.abs(e_array)
    
    # Save results
    np.save(os.path.join(output_dir, 'zscan_z.npy'), np.array(z_array))
    np.save(os.path.join(output_dir, 'zscan_energy_eV.npy'), e_array)
    
    return np.array(z_array), np.array(e_array)


def _load_pyscf_zscan(zscan_dir):
    """Load pySCF z-scan reference data."""
    z_path = os.path.join(zscan_dir, 'zscan_z.npy')
    e_path = os.path.join(zscan_dir, 'zscan_energy_eV.npy')
    if not (os.path.exists(z_path) and os.path.exists(e_path)):
        return None, None
    z = np.load(z_path)
    e = np.load(e_path)
    return z, e - e[-1]  # Reference to farthest distance


def fit_pauli_parameters_pyscf(xyz_file, pyscf_basis='sto-3g', pyscf_method='RHF', 
                                pyscf_xc=None, target_indices=[0], 
                                fdbm_dir=None, zscan_dir=None, output_dir='fit_pauli_pyscf',
                                z_min=2.0, z_max=3.0, generate_ref=False,
                                step=0.15, margin=4.0, z_extra=5.0,
                                tip_xyz='CO.xyz',
                                scan_range=3.0, scan_step=0.15, 
                                height_range=[2.8, 3.6], height_step=0.15):
    """Fit Pauli parameters for pySCF backend against pySCF reference.
    
    This function integrates the full fitting workflow for pySCF:
    1. If fdbm_dir is None/missing: run FDBM pipeline with pySCF backend
    2. If zscan_dir is None/missing and generate_ref=True: run pySCF z-scan
    3. Load FDBM grids (raw overlap) and pySCF z-scan data
    4. For each target atom: extract profile, fit power-law, save results
    5. Generate summary plots and table
    
    Fitting model (NO magic numbers):
        E_ref(z) = A * overlap(z)^beta
    where overlap(z) is the raw density overlap integral (A=1, beta=1)
    
    Args:
        xyz_file: Path to molecule XYZ file
        pyscf_basis: pySCF basis set (sto-3g, 6-31g, etc.)
        pyscf_method: pySCF SCF method ('RHF' or 'RKS')
        pyscf_xc: DFT XC functional for RKS (e.g., 'lda,vwn', 'pbe')
        target_indices: List of atom indices to fit (e.g., [0, 1, 20, 21])
        fdbm_dir: Pre-computed FDBM grid directory (if None, generates on-the-fly)
        zscan_dir: Pre-computed pySCF z-scan directory (if None and generate_ref=True, generates)
        output_dir: Output directory for fitting results
        z_min, z_max: Fit range in Å (contact region)
        generate_ref: Whether to generate pySCF z-scan if missing
        step, margin, z_extra: Grid parameters for FDBM generation
        tip_xyz: Tip molecule XYZ file (default: CO.xyz)
        scan_range, scan_step: AFM scan parameters (for FDBM grid generation)
        height_range, height_step: AFM height parameters (for FDBM grid generation)
    
    Returns:
        dict: Fitting results with keys:
            - 'basis': pySCF basis set name
            - 'method': pySCF SCF method
            - 'atoms': list of per-atom results (dict with A, beta, rmse, etc.)
            - 'A_mean', 'beta_mean': mean values across atoms
            - 'A_std', 'beta_std': standard deviations
    """
    import json
    import time
    from spammm import atomicUtils as au
    from spammm.quantum.DFTB import TestUtils as tu
    
    t0 = time.time()
    os.makedirs(output_dir, exist_ok=True)
    
    # Load molecule
    mol_pos, _, mol_names, _, _ = au.load_xyz(xyz_file)
    mol_pos = np.array(mol_pos, dtype=np.float64)
    for idx in target_indices:
        if idx < 0 or idx >= len(mol_names):
            raise ValueError(f"Target index {idx} out of range (0-{len(mol_names)-1})")
    
    # Load CO tip
    tip_path = os.path.join(os.path.dirname(xyz_file), tip_xyz)
    tip_pos, _, tip_names, _, _ = au.load_xyz(tip_path)
    tip_pos = np.array(tip_pos, dtype=np.float64)
    
    # Step 1: Generate FDBM grids with pySCF backend if needed
    if fdbm_dir is None or not os.path.isdir(fdbm_dir):
        print(f"\nGenerating FDBM grids with pySCF backend ({pyscf_basis})...")
        fdbm_dir = os.path.join(output_dir, f'fdbm_grids_pyscf_{pyscf_basis}')
        os.makedirs(fdbm_dir, exist_ok=True)
        
        # Use ModularPipeline with pySCF backend
        from spammm.SPM import ModularPipeline as mp_mod
        
        pipeline = mp_mod.ModularAFMPipeline(
            xyz_file=xyz_file,
            output_dir=fdbm_dir,
            basis=None,  # Not used for pySCF
            slako_prefix=None,
            step=step, margin=margin, z_extra=z_extra,
            scan_range=scan_range, scan_step=scan_step,
            height_range=height_range, height_step=height_step,
            backend='pyscf',
            pyscf_params={'method': pyscf_method, 'basis': pyscf_basis, 'xc': pyscf_xc}
        )
        
        # Run stages 1-3 (SCF, density, potentials) to get overlap_raw
        dm_dense, eigvecs, eigvals = pipeline.stage1_scf(force_recompute=True)
        rho_scf, rho_na, rho_diff = pipeline.stage2_project(dm_dense, force_recompute=True)
        V_ES, E_pauli, E_ES, E_vdw, F_total = pipeline.stage3_potentials(
            rho_scf, rho_na, rho_diff, force_recompute=True,
            pauli_params={'A': 1.0, 'beta': 1.0}  # Raw overlap (no scaling)
        )
        
        # Save raw overlap for fitting
        np.save(os.path.join(fdbm_dir, 'overlap_raw.npy'), E_pauli)
        np.save(os.path.join(fdbm_dir, 'E_Pauli_field.npy'), E_pauli)
        np.save(os.path.join(fdbm_dir, 'E_ES_field.npy'), E_ES)
        np.save(os.path.join(fdbm_dir, 'E_vdw_field.npy'), E_vdw)
        
        # Save grid spec
        np.savez(os.path.join(fdbm_dir, 'grid_spec.npz'),
                 origin=pipeline.origin, ngrid=pipeline.ngrid, step=pipeline.step)
        
        print(f"  FDBM grids saved to: {fdbm_dir}")
    
    # Load FDBM grids
    grids = _load_fdbm_grids(fdbm_dir)
    if grids['overlap_raw'] is None:
        raise FileNotFoundError(f"overlap_raw.npy not found in {fdbm_dir}")
    
    # Read grid spec
    grid_spec_path = os.path.join(fdbm_dir, 'grid_spec.npz')
    if os.path.exists(grid_spec_path):
        grid_data = np.load(grid_spec_path, allow_pickle=True)
        origin = grid_data['origin']
        ngrid = grid_data['ngrid']
        step_grid = float(grid_data['step'])
    else:
        # Fallback: estimate from grid shape
        pauli_shape = grids['overlap_raw'].shape
        ngrid = pauli_shape
        step_grid = step
        mol_center = mol_pos.mean(axis=0)
        grid_size = np.array(ngrid) * step_grid
        origin = mol_center - 0.5 * grid_size
        print(f"  WARNING: Could not read grid spec, estimated from molecule center")
    
    print(f"  Grid: origin={origin.round(2)} ngrid={ngrid} step={step_grid}")
    
    # Step 2: Generate pySCF z-scan if needed
    zscan_dir_base = zscan_dir if zscan_dir else os.path.join(output_dir, f'zscan_pyscf_{pyscf_basis}')
    
    if generate_ref:
        print(f"\nGenerating pySCF z-scan reference ({pyscf_basis})...")
        z_distances = np.arange(2.0, 30.0 + 0.15*0.5, 0.15)
        print(f"  Z-scan: {len(z_distances)} points from {z_distances.min():.2f} to {z_distances.max():.2f} Å")
        
        for target_idx in target_indices:
            target_name = mol_names[target_idx]
            atom_out_dir = os.path.join(zscan_dir_base, f'atom_{target_idx}')
            os.makedirs(atom_out_dir, exist_ok=True)
            
            _run_pyscf_zscan_for_atom(
                target_name, mol_pos[target_idx], tip_pos, tip_names,
                z_distances, atom_out_dir, pyscf_method, pyscf_basis, pyscf_xc
            )
        print(f"  pySCF z-scan saved to: {zscan_dir_base}")
    
    # Step 3: Fit each atom
    all_results = []
    for target_idx in target_indices:
        target_name = mol_names[target_idx]
        target_pos = mol_pos[target_idx]
        atom_out_dir = os.path.join(output_dir, f'atom_{target_idx}')
        zscan_atom_dir = os.path.join(zscan_dir_base, f'atom_{target_idx}')
        os.makedirs(atom_out_dir, exist_ok=True)
        
        print(f"\nAtom {target_idx} ({target_name}) at [{target_pos[0]:.4f}, {target_pos[1]:.4f}, {target_pos[2]:.4f}]")
        
        # Load pySCF z-scan
        z_ref, e_ref = _load_pyscf_zscan(zscan_atom_dir)
        if z_ref is None:
            raise FileNotFoundError(f"No z-scan found in {zscan_atom_dir}. Generate with generate_ref=True or provide valid zscan_dir")
        
        # Extract raw overlap profile at atom XY
        overlap_col = tu.extract_z_profile(grids['overlap_raw'], target_pos, origin, step_grid, z_distances=z_ref)
        if overlap_col is None:
            raise ValueError(f"overlap_raw extraction failed for atom {target_idx}")
        overlap_safe = np.clip(overlap_col, 1e-30, None)
        
        # Diagnostics
        grid_z_range = [origin[2], origin[2] + grids['overlap_raw'].shape[2] * step_grid]
        print(f"  Grid z: [{grid_z_range[0]:.2f}, {grid_z_range[1]:.2f}] Å")
        print(f"  z_ref: [{z_ref.min():.2f}, {z_ref.max():.2f}] Å (above atom at z={target_pos[2]:.2f})")
        print(f"  overlap at z_ref[0]={z_ref[0]:.2f}: {overlap_col[0]:.4e}")
        idx_z3 = np.argmin(np.abs(z_ref - 3.0))
        print(f"  overlap at z_ref~3.0 (={z_ref[idx_z3]:.2f}): {overlap_col[idx_z3]:.4e}")
        print(f"  e_ref at z_ref~3.0: {e_ref[idx_z3]:.4e} eV")
        
        # Fit: E_pySCF = A_fit * overlap^beta_fit (NO magic numbers)
        A_fit, beta_fit, r2, e_fitted_range = _fit_pauli_powerlaw(
            z_ref, overlap_safe, e_ref, z_min=z_min, z_max=z_max
        )
        
        e_fitted_all = A_fit * overlap_safe**beta_fit
        mask_fit = (z_ref >= z_min) & (z_ref <= z_max)
        rmse_fit = np.sqrt(np.mean((e_ref[mask_fit] - e_fitted_range)**2))
        rmse_all = np.sqrt(np.mean((e_ref - e_fitted_all)**2))
        
        print(f"  Fit: A={A_fit:.4f}, beta={beta_fit:.4f}, R2={r2:.6f}, RMSE(fit)={rmse_fit:.4e} eV")
        print(f"  Consistency check at z_ref~3.0: E_fit={e_fitted_all[idx_z3]:.4e} vs E_pySCF={e_ref[idx_z3]:.4e} eV")
        
        # Save
        params = {
            'basis': pyscf_basis, 'method': pyscf_method, 'xc': pyscf_xc,
            'atom_idx': target_idx, 'atom_name': target_name,
            'A_pauli': float(A_fit), 'beta_pauli': float(beta_fit),
            'R2_fit': float(r2), 'RMSE_fit': float(rmse_fit), 'RMSE_all': float(rmse_all),
            'fit_z_min': z_min, 'fit_z_max': z_max,
        }
        with open(os.path.join(atom_out_dir, 'params.json'), 'w') as f:
            json.dump(params, f, indent=2)
        
        np.save(os.path.join(atom_out_dir, 'z_ref.npy'), z_ref)
        np.save(os.path.join(atom_out_dir, 'e_ref.npy'), e_ref)
        np.save(os.path.join(atom_out_dir, 'overlap_col.npy'), overlap_col)
        np.save(os.path.join(atom_out_dir, 'e_fitted.npy'), e_fitted_all)
        
        # Plot
        _plot_pauli_fit(
            z_ref, e_ref, e_fitted_all, A_fit, beta_fit,
            fname=os.path.join(atom_out_dir, 'fit_pauli.png'),
            title=f'{target_name}{target_idx} (pySCF {pyscf_basis})',
            z_min=z_min, z_max=z_max,
            ref_label='pySCF Ref'
        )
        
        all_results.append({
            'idx': target_idx, 'name': target_name, 'pos': target_pos,
            'A': A_fit, 'beta': beta_fit, 'r2': r2,
            'rmse_fit': rmse_fit, 'rmse_all': rmse_all,
            'z': z_ref, 'e_fitted': e_fitted_all, 'e_ref': e_ref,
        })
    
    # Step 4: Summary
    if len(all_results) > 1:
        _plot_fitting_summary(all_results, os.path.join(output_dir, 'summary_all_atoms.png'), 
                            f'pySCF {pyscf_basis}', z_min, z_max)
    
    # Write summary table
    with open(os.path.join(output_dir, 'summary.txt'), 'w') as f:
        f.write("pySCF Pauli Fitting Summary\n")
        f.write("="*70 + "\n")
        f.write(f"Basis: {pyscf_basis}\n")
        f.write(f"Method: {pyscf_method}\n")
        f.write(f"XC: {pyscf_xc if pyscf_xc else 'N/A'}\n")
        f.write(f"Atoms: {[r['idx'] for r in all_results]}\n")
        f.write(f"Fit range: z=[{z_min}, {z_max}] Å\n\n")
        f.write(f"{'Atom':>6} {'Name':>4} {'A_pauli':>10} {'beta':>8} {'R2':>10} {'RMSE_fit':>10} {'RMSE_all':>10}\n")
        f.write("-"*70 + "\n")
        for r in all_results:
            f.write(f"{r['idx']:6d} {r['name']:>4} {r['A']:10.2f} {r['beta']:8.4f} {r['r2']:10.6f} {r['rmse_fit']:10.4f} {r['rmse_all']:10.4f}\n")
        
        if len(all_results) > 1:
            As = [r['A'] for r in all_results]
            betas = [r['beta'] for r in all_results]
            f.write(f"\nMean ± std:\n")
            f.write(f"  A_pauli: {np.mean(As):.2f} ± {np.std(As):.2f}\n")
            f.write(f"  beta:    {np.mean(betas):.4f} ± {np.std(betas):.4f}\n")
        f.write(f"\nTime: {time.time()-t0:.1f}s\n")
    
    print(f"\nAll results saved to: {output_dir}/")
    
    # Return structured results
    result_dict = {
        'basis': pyscf_basis,
        'method': pyscf_method,
        'xc': pyscf_xc,
        'atoms': all_results,
        'A_mean': np.mean([r['A'] for r in all_results]) if all_results else None,
        'beta_mean': np.mean([r['beta'] for r in all_results]) if all_results else None,
        'A_std': np.std([r['A'] for r in all_results]) if all_results else None,
        'beta_std': np.std([r['beta'] for r in all_results]) if all_results else None,
    }
    return result_dict


# ═══════════════════════════════════════════════════════════════════════════════
# Basis-tail compare — ρ(z) + Pauli log (SSOT for ``run_spm.py basis-tails``)
# ═══════════════════════════════════════════════════════════════════════════════

_BASIS_TAILS_GPAW = '/home/prokop/SIMULATIONS/Fukui_AFM/gpaw_fukui_cluster/jobs/results'
_BASIS_TAILS_PYSCF = '/home/prokop/SIMULATIONS/Fukui_AFM/pyscf_fukui_cluster/jobs/results'
_BASIS_TAILS_COLORS = {
    'GPAW PBE': '#d62728',
    'pySCF PBE/def2-SVP': '#2ca02c',
    'DFTB 3ob stock': '#1f77b4',
    'DFTB prolonged': '#9467bd',
}
_BASIS_TAILS_MOL = {
    'pentacene': {'gpaw': 'pentacene_PBE_500eV', 'pyscf': 'pentacene_PBE_def2-SVP'},
    'PTCDA': {'gpaw': 'PTCDA_PBE_500eV', 'pyscf': 'PTCDA_PBE_def2-SVP'},
}


def _basis_tails_parse_cube(cube_path, bohr_to_ang=0.529177):
    with open(cube_path) as f:
        lines = f.readlines()
    p = lines[2].split()
    natoms = int(p[0])
    origin = np.array([float(p[1]), float(p[2]), float(p[3])]) * bohr_to_ang
    nx, dx = int(lines[3].split()[0]), float(lines[3].split()[1]) * bohr_to_ang
    ny, dy = int(lines[4].split()[0]), float(lines[4].split()[2]) * bohr_to_ang
    nz, dz = int(lines[5].split()[0]), float(lines[5].split()[3]) * bohr_to_ang
    atoms = []
    for i in range(natoms):
        p = lines[6 + i].split()
        atoms.append((int(p[0]), float(p[2]) * bohr_to_ang, float(p[3]) * bohr_to_ang, float(p[4]) * bohr_to_ang))
    return atoms, origin, np.array([dx, dy, dz]), np.array([nx, ny, nz])


def _basis_tails_parse_gpaw_txt(txt_path):
    import re
    with open(txt_path) as f:
        text = f.read()
    pos_section = re.search(r'Positions:\s*\n(.*?)\n\s*\n', text, re.DOTALL)
    atoms = []
    for line in pos_section.group(1).strip().split('\n'):
        parts = line.split()
        atoms.append((int(parts[0]), parts[1], float(parts[2]), float(parts[3]), float(parts[4])))
    cell_lines = re.findall(r'\d+\.\s*axis:\s+yes\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+([\d.]+)', text)
    cell = np.array([[float(c[0]), float(c[1]), float(c[2])] for c in cell_lines])
    fine_match = re.search(r'Fine grid:\s*(\d+)\*(\d+)\*(\d+)', text)
    fine_grid = np.array([int(fine_match.group(i)) for i in range(1, 4)])
    return atoms, cell, fine_grid


def _basis_tails_central_C(atoms):
    """atoms: (idx, sym, x, y, z) — return index into atoms list + atom tuple."""
    C = [(i, a) for i, a in enumerate(atoms) if a[1] == 'C']
    xy = np.array([[a[2], a[3]] for _, a in C])
    com = xy.mean(0)
    j = int(np.argmin(np.linalg.norm(xy - com, axis=1)))
    return C[j][0], C[j][1]


def _basis_tails_fit_slope(z, rho, lo=0.5, hi=1.5):
    r = np.maximum(np.asarray(rho), 1e-30)
    m = (z >= lo) & (z <= hi) & (r > 1e-30)
    if m.sum() < 3:
        return None, None, None
    a, b = np.polyfit(z[m], np.log(r[m]), 1)
    return float(a), float(b), (lo, hi)


def _basis_tails_six_decade_ylim(curves, floor=1e-20):
    peaks = []
    for y in curves:
        y = np.asarray(y, float)
        y = y[np.isfinite(y) & (y > floor)]
        if y.size:
            peaks.append(float(y.max()))
    if not peaks:
        return (1e-6, 1.0)
    ymax = max(peaks)
    return (ymax / 1e6, ymax * 1.5)


def _basis_tails_pauli_line(rho, origin, step, tip_mode, sigma, A, beta, xy, zs, tip_cache):
    """Pauli E(z) above xy for one density grid (tip kernel cached by shape/step)."""
    s = float(np.asarray(step).reshape(-1)[0])
    key = (rho.shape, s, tip_mode, float(sigma))
    if key not in tip_cache:
        tip_tot, _ = get_tip_densities(tip_mode, rho.shape, s, sigma=sigma)
        tip_cache[key] = tip_tot
    overlap = afm.compute_pauli_overlap(rho, tip_cache[key], s, tip_rolled=True)
    E = afm.scale_pauli_field(overlap, s, A, beta, return_grads=False)
    o = np.asarray(origin, float).ravel()[:3]
    return sample_field_z_profile(E, o, s, xy, zs)



def _basis_tails_rho_line(rho, origin, step, xy, zs):
    """Trilinear ρ(z) sample (avoids nearest-voxel stair-steps / kinks)."""
    s = float(np.asarray(step).reshape(-1)[0]) if np.size(step) == 1 else None
    o = np.asarray(origin, float).ravel()[:3]
    if s is None:
        # anisotropic step → use map_coordinates with per-axis spacing
        from scipy.ndimage import map_coordinates
        st = np.asarray(step, float).ravel()[:3]
        fx = np.full(len(zs), (xy[0] - o[0]) / st[0])
        fy = np.full(len(zs), (xy[1] - o[1]) / st[1])
        fz = (np.asarray(zs, float) - o[2]) / st[2]
        return np.maximum(map_coordinates(np.asarray(rho, float), np.vstack([fx, fy, fz]), order=1, mode='nearest'), 1e-30)
    return np.maximum(sample_field_z_profile(rho, o, s, xy, zs), 1e-30)


def run_basis_tails_compare(
    molecules=('pentacene', 'PTCDA'),
    outdir='debug/presentation_basis_tails',
    basis='3ob-3-1',
    tip_mode='gaussian',
    sigma=0.35,
    A_pauli=1.0,
    beta_pauli=1.0,
    z_max=3.0,
    dz=0.05,
    ylim_rho=(1e-5, 1e1),
    formats=('svg', 'png'),
    gpaw_dir=None,
    pyscf_dir=None,
    dftb_step=0.1,
    pyscf_basis='def2-SVP',
    pyscf_xc='pbe',
    pyscf_z_extra=6.0,
    force_pyscf=False,
    verbosity=1,
):
    """Central-carbon ρ(z) + Pauli E(z) on log scale: GPAW / pySCF / DFTB stock / prolonged.

    Talk / presentation SSOT. Writes SVG+PNG under ``outdir``.
    pySCF ρ via ``get_density_from_pyscf`` (tall ``pyscf_z_extra``, not Fukui short cube).
    Pauli uses the same (A,β) for all channels so tails track density (default A=β=1 → raw overlap).
    """
    from spammm.config_utils import get_dftb_basis_path
    from spammm.quantum.DFTB.DFTBplusParser import (
        parse_wfc_hsd, convert_wfc_to_species_list_ang, make_slater_tail_species_list)
    from spammm.quantum.DFTB.basis_optimizer import extract_z_profiles

    # NOTE: GPU FFT (gpyfft) is the default; no SPAMMM_AFM_CPU_FFT forcing (deprecated CPU path)
    gpaw_dir = gpaw_dir or _BASIS_TAILS_GPAW
    pyscf_dir = pyscf_dir or _BASIS_TAILS_PYSCF
    outdir = os.path.abspath(outdir)
    os.makedirs(outdir, exist_ok=True)

    z_to_sym = {1: 'H', 6: 'C', 7: 'N', 8: 'O'}
    elem_z = {'H': 1, 'C': 6, 'N': 7, 'O': 8}
    basis_hsd = get_dftb_basis_path(basis)
    basis_ang = convert_wfc_to_species_list_ang(parse_wfc_hsd(basis_hsd), resolution_bohr=0.04)
    prol_basis = make_slater_tail_species_list(basis_ang)

    mols = []
    for raw in molecules:
        for part in str(raw).split(','):
            part = part.strip()
            if part:
                mols.append(part)
    if not mols:
        raise ValueError('No molecules given')

    tip_cache = {}
    pyscf_label = f'pySCF {pyscf_xc.upper()}/{pyscf_basis}'
    order = ['GPAW PBE', pyscf_label, 'DFTB 3ob stock', 'DFTB prolonged']
    _BASIS_TAILS_COLORS[pyscf_label] = '#2ca02c'

    summary_lines = [
        'Central-C ρ(z) + Pauli log (fit 0.5–1.5 Å)',
        f'basis={basis} tip={tip_mode} σ={sigma} A={A_pauli} β={beta_pauli}',
        f'ylim_ρ={ylim_rho}  formats={formats}',
    ]
    results = {}

    for label in mols:
        if label not in _BASIS_TAILS_MOL:
            raise KeyError(f'Unknown molecule {label!r}; known={list(_BASIS_TAILS_MOL)}')
        meta = _BASIS_TAILS_MOL[label]
        if verbosity:
            print(f'=== basis-tails {label} ===', flush=True)

        gdir = os.path.join(gpaw_dir, meta['gpaw'])
        atoms, cell, fine_grid = _basis_tails_parse_gpaw_txt(os.path.join(gdir, 'N.txt'))
        z0 = float(np.mean([a[4] for a in atoms]))
        dL_gpaw = np.array([cell[i, i] for i in range(3)]) / fine_grid
        ci, ca = _basis_tails_central_C(atoms)
        xy = (ca[2], ca[3])
        if verbosity:
            print(f'  central C atom {ci} @ ({ca[2]:.3f},{ca[3]:.3f},{ca[4]:.3f})', flush=True)

        channels = []
        cube_z_end = 1e9
        z_vals = np.arange(0.0, z_max + dz / 2, dz)
        zs_abs = z0 + z_vals

        rho_gpaw = np.load(os.path.join(gdir, 'rho_N.npy'))
        rho_g = _basis_tails_rho_line(rho_gpaw, np.zeros(3), dL_gpaw, xy, zs_abs)
        E_g = _basis_tails_pauli_line(rho_gpaw, np.zeros(3), dL_gpaw, tip_mode, sigma, A_pauli, beta_pauli, xy, zs_abs, tip_cache)
        channels.append(('GPAW PBE', rho_g, E_g))
        del rho_gpaw

        atomPos = np.array([[a[2], a[3], a[4]] for a in atoms], dtype=np.float64)
        atomTypes = np.array([elem_z[a[1]] for a in atoms], dtype=np.int32)
        work = os.path.join(outdir, f'{label}_dftb')
        if verbosity:
            print('  DFTB stock density...', flush=True)
        d_stock = get_density_from_dftb_dense(
            atomPos, atomTypes, basis_hsd, work + '_stock',
            step=dftb_step, margin=6.0, z_extra=6.0, verbosity=0)
        if verbosity:
            print('  DFTB prolonged density...', flush=True)
        d_prol = get_density_from_dftb_dense(
            atomPos, atomTypes, basis_hsd, work + '_prol',
            step=dftb_step, margin=6.0, z_extra=6.0, verbosity=0,
            projection_basis_ang=prol_basis)
        E_s = _basis_tails_pauli_line(
            d_stock['rho_scf'], d_stock['origin'], dftb_step, tip_mode, sigma, A_pauli, beta_pauli, xy, zs_abs, tip_cache)
        E_p = _basis_tails_pauli_line(
            d_prol['rho_scf'], d_prol['origin'], dftb_step, tip_mode, sigma, A_pauli, beta_pauli, xy, zs_abs, tip_cache)
        channels.append(('DFTB 3ob stock', _basis_tails_rho_line(d_stock['rho_scf'], d_stock['origin'], dftb_step, xy, zs_abs), E_s))
        channels.append(('DFTB prolonged', _basis_tails_rho_line(d_prol['rho_scf'], d_prol['origin'], dftb_step, xy, zs_abs), E_p))

        # Live pySCF on same geometry — tall vacuum (z_extra), NOT Fukui short cube
        pyscf_cache = os.path.join(outdir, f'{label}_pyscf_live_rho.npz')
        if os.path.isfile(pyscf_cache) and not force_pyscf:
            if verbosity:
                print(f'  pySCF: load cache {pyscf_cache}', flush=True)
            c = np.load(pyscf_cache)
            rho_pyscf = c['rho_scf']; pyscf_origin = c['origin']; pyscf_step = float(c['step'])
        else:
            if verbosity:
                print(f'  pySCF live SCF+ρ  basis={pyscf_basis} xc={pyscf_xc} z_extra={pyscf_z_extra}...', flush=True)
            d_py = get_density_from_pyscf(
                atomPos, atomTypes, step=dftb_step, margin=6.0, z_extra=pyscf_z_extra,
                basis=pyscf_basis, method='RKS', xc=pyscf_xc, verbosity=0, skip_na=True, use_df=True)
            # eval_rho is e/a0³ → e/Å³ for parity with GPAW/DFTB
            b3 = 0.529177249 ** 3
            rho_pyscf = (d_py['rho_scf'] / b3).astype(np.float32)
            pyscf_origin = np.asarray(d_py['origin'], float)
            pyscf_step = float(dftb_step)
            np.savez_compressed(pyscf_cache, rho_scf=rho_pyscf, origin=pyscf_origin, step=pyscf_step,
                                basis=pyscf_basis, xc=pyscf_xc)
            if verbosity:
                print(f'  pySCF cache → {pyscf_cache}  shape={rho_pyscf.shape} q≈{rho_pyscf.sum()*pyscf_step**3:.2f}', flush=True)
            del d_py
        E_y = _basis_tails_pauli_line(
            rho_pyscf, pyscf_origin, pyscf_step, tip_mode, sigma, A_pauli, beta_pauli, xy, zs_abs, tip_cache)
        channels.append((f'pySCF {pyscf_xc.upper()}/{pyscf_basis}',
                         _basis_tails_rho_line(rho_pyscf, pyscf_origin, pyscf_step, xy, zs_abs), E_y))
        cube_z_end = 1e9  # live grid has tall vacuum — no cube cliff
        del rho_pyscf

        ch_map = {n: (r, e) for n, r, e in channels}
        channels = [(n, *ch_map[n]) for n in order if n in ch_map]

        np.savez(os.path.join(outdir, f'{label}_central_C_profiles.npz'),
                 z=z_vals, atom=ci,
                 **{f'rho_{n.replace(" ", "_")}': r for n, r, _ in channels},
                 **{f'pauli_{n.replace(" ", "_")}': e for n, _, e in channels})

        ylim_E = _basis_tails_six_decade_ylim([e for _, _, e in channels])
        slopes = {}
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0))
        for ax, kind, ylab, ylim in (
            (axes[0], 'rho', r'$\rho$ (e/Å$^3$)', ylim_rho),
            (axes[1], 'pauli', rf'$E_{{\mathrm{{Pauli}}}}$ (eV)  A={A_pauli:g} β={beta_pauli:g}', ylim_E),
        ):
            for name, rho, Epauli in channels:
                y = rho if kind == 'rho' else Epauli
                color = _BASIS_TAILS_COLORS.get(name, None)
                ax.plot(z_vals, np.maximum(y, 1e-30), '-', color=color, lw=2.4, label=name)
                a, b, win = _basis_tails_fit_slope(z_vals, y)
                if a is not None:
                    if kind == 'rho':
                        slopes[name] = a
                    fz = np.linspace(win[0], win[1], 40)
                    ax.plot(fz, np.exp(a * fz + b), '--', color=color, lw=1.1, alpha=0.8,
                            label=f'fit {a:.2f}/Å')
            ax.set_yscale('log'); ax.set_ylim(*ylim); ax.set_xlim(0, z_max)
            ax.set_xlabel('z above plane (Å)'); ax.set_ylabel(ylab)
            ax.set_title('ρ(z)' if kind == 'rho' else 'Pauli E(z) (same tip, all ρ)')
            if cube_z_end < z_max:
                ax.axvline(cube_z_end, color='0.4', ls=':', lw=1.0, alpha=0.8, label=f'pySCF cube end {cube_z_end:.1f}Å')
            ax.legend(fontsize=7.5, loc='upper right', framealpha=0.92)
            ax.grid(True, which='major', alpha=0.35); ax.grid(True, which='minor', alpha=0.15)
        fig.suptitle(f'{label}: central C (atom {ci}) — stock dies; prolonged ≈ DFT  (log, 6 decades)', fontsize=12)
        fig.tight_layout()
        for ext in formats:
            path = os.path.join(outdir, f'{label}_central_C_rho_pauli_log.{ext}')
            fig.savefig(path, dpi=220, bbox_inches='tight')
            print(f'REVIEW: {path}')
        plt.close(fig)

        for kind, ylab, ylim, tag in (
            ('rho', r'$\rho$ (e/Å$^3$)', ylim_rho, 'rho'),
            ('pauli', rf'$E_{{\mathrm{{Pauli}}}}$ (eV)', ylim_E, 'pauli'),
        ):
            fig2, ax = plt.subplots(figsize=(6.4, 5.2))
            for name, rho, Epauli in channels:
                y = rho if kind == 'rho' else Epauli
                color = _BASIS_TAILS_COLORS.get(name, None)
                ax.plot(z_vals, np.maximum(y, 1e-30), '-', color=color, lw=2.6, label=name)
                a, b, win = _basis_tails_fit_slope(z_vals, y)
                if a is not None:
                    fz = np.linspace(win[0], win[1], 40)
                    ax.plot(fz, np.exp(a * fz + b), '--', color=color, lw=1.15, alpha=0.8,
                            label=f'fit {a:.2f}/Å')
            ax.set_yscale('log'); ax.set_ylim(*ylim); ax.set_xlim(0, z_max)
            ax.set_xlabel('z above plane (Å)', fontsize=12); ax.set_ylabel(ylab, fontsize=12)
            ttl = (f'{label}: ρ(z) above central C (atom {ci})\nstock cuts off; prolonged ≈ GPAW/pySCF'
                   if kind == 'rho' else
                   f'{label}: Pauli E(z) above central C (atom {ci})\ntip={tip_mode}  A={A_pauli:g} β={beta_pauli:g}  (tracks ρ tails)')
            if cube_z_end < z_max:
                ax.axvline(cube_z_end, color='0.4', ls=':', lw=1.0, alpha=0.8, label=f'pySCF cube end {cube_z_end:.1f}Å')
            ax.set_title(ttl, fontsize=12)
            ax.legend(fontsize=8.5, loc='upper right'); ax.grid(True, which='both', alpha=0.25)
            if kind == 'rho':
                ax.set_yticks([1e1, 1e0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5])
            fig2.tight_layout()
            for ext in formats:
                path = os.path.join(outdir, f'{label}_central_C_{tag}_z_log.{ext}')
                fig2.savefig(path, dpi=220, bbox_inches='tight')
                print(f'REVIEW: {path}')
            plt.close(fig2)

        summary_lines.append(f'\n{label} central C atom {ci}')
        for name, a in slopes.items():
            summary_lines.append(f'  {name}: β_ρ={a:.3f}/Å')
        results[label] = {'atom': ci, 'slopes_rho': slopes, 'ylim_pauli': ylim_E}

    if len(mols) >= 2:
        fig, axes = plt.subplots(1, len(mols), figsize=(5.5 * len(mols), 4.8), squeeze=False)
        for ax, label in zip(axes[0], mols):
            d = np.load(os.path.join(outdir, f'{label}_central_C_profiles.npz'))
            z = d['z']; atom = int(d['atom'])
            for name in order:
                key = f'rho_{name.replace(" ", "_")}'
                if key not in d.files:
                    continue
                color = _BASIS_TAILS_COLORS.get(name, None)
                ax.plot(z, np.maximum(d[key], 1e-30), '-', color=color, lw=2.3, label=name)
                a, b, win = _basis_tails_fit_slope(z, d[key])
                if a is not None:
                    fz = np.linspace(win[0], win[1], 40)
                    ax.plot(fz, np.exp(a * fz + b), '--', color=color, lw=1.0, alpha=0.8,
                            label=f'fit {a:.2f}/Å')
            ax.set_yscale('log'); ax.set_ylim(*ylim_rho); ax.set_xlim(0, z_max)
            ax.set_xlabel('z above plane (Å)'); ax.set_ylabel(r'$\rho$ (e/Å$^3$)')
            ax.set_title(f'{label} — central C (atom {atom})')
            ax.legend(fontsize=7, loc='upper right'); ax.grid(True, which='both', alpha=0.25)
            ax.set_yticks([1e1, 1e0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5])
        fig.suptitle(r'Electron density $\rho(z)$ above central carbon (log, 6 decades)', fontsize=13)
        fig.tight_layout()
        for ext in formats:
            path = os.path.join(outdir, f'central_C_rho_z_log_GPAW_pySCF_DFTB.{ext}')
            fig.savefig(path, dpi=200, bbox_inches='tight')
            print(f'REVIEW: {path}')
        plt.close(fig)

    sum_path = os.path.join(outdir, 'SUMMARY.out')
    with open(sum_path, 'w') as f:
        f.write('\n'.join(summary_lines) + '\n')
    print(f'REVIEW: {sum_path}')
    return {'outdir': outdir, 'molecules': results, 'summary': sum_path}
