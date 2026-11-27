"""PME-physics synthetic end-to-end example — overlapping rings + Coulomb copies.

The simple synthetic example (example_synthetic.py) renders rings from the
analytic model itself — it validates the optimizer numerics but NOT the
essential physics the fit must handle:

- neighbouring rings OVERLAP and cross at higher bias,
- inside a neighbour's ring the neighbour is charged, so the ring continues
  as a COPY — the same isosurface vertex-shifted by the Coulomb coupling W
  (the wx/wy/dV environment copies).

Here the ground truth is a proper PME8 many-body simulation (LatticePME /
PauliSolverCL8 on GPU): coupled charging sites on a lattice patch, scanned
as a dense I(x,y,V) volume, then blurred and noised like real data. The fit
must recover the ring surface AND the copy shifts wx/wy — the quantities
that carry the physical coupling.

Requires: NVIDIA GPU (PauliSolverCL8). No experiment data anywhere.

CLI:
    python3 -m spammm.charge_rings.example_pme probe --out /tmp/cr_pme
    python3 -m spammm.charge_rings.example_pme run   --out /tmp/cr_pme
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------- ground truth ---
# Algorithmic synthetic choices — a square-lattice coupled-site patch in a
# ring-overlap regime. Not tied to any experiment.
TRUTH = dict(
    cell_A=[[13.0, 0.0], [0.0, 13.0]],     # square lattice, 13 A pitch
    basis_A=[[6.5, 6.5]],                  # one site at cell centre
    supercell=[2, 4],                      # 2x4 = 8 sites -> PME8
    # electrostatics / transport
    z_charge=8.0, zV0=-0.9, zVd=15.0, Rtip=3.0,
    Q0=1.0, Qzz=10.0,
    px=0.0, py=0.0, Qxx=0.0, Qyy=0.0, Qxy=0.0, Qxz=0.0, Qyz=0.0,   # lateral dipole/quadrupole -> tilted elliptical rings
    E_ref=-0.17,                           # site charging energy [eV]
    W_a_meV=10.0, W_b_meV=10.0, W_ab_meV=4.0,   # Coulomb couplings (weak-coupling regime)
    Temp=1.0, decay=0.3, GammaT=0.01,
    dV=0.01,                               # current derivative step [V]
    # scan volume
    ppa=6.0,                               # pixels per angstrom
    width_px=156, height_px=208,           # 26 x 34.7 A — central patch region
    Vmin=1.1, Vmax=2.6, dVscan=0.01,       # dense-V stack capturing the parabola bottom
    blur_px=1.2, noise=0.25,               # measurement realism
)


def make_geometry(out_dir, truth=TRUTH):
    """Write the synthetic geometry JSON LatticePME expects. Generated file —
    not experiment data."""
    t = truth
    g = dict(cell_A=t['cell_A'], basis_A=t['basis_A'],
             screen_transform_xy_to_image=[[1., 0.], [0., 1.]],
             pixels_per_A=t['ppa'], origin_pixel=[0., 0.])
    path = Path(out_dir) / 'synth_geometry.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(g, indent=2))
    return path


def make_lattice_pme(out_dir, truth=TRUTH):
    from spammm.quantum.pme_lattice import LatticePME
    t = truth
    gpath = make_geometry(out_dir, t)
    params = dict(geometry_file=str(gpath), supercell=t['supercell'],
                  z_charge=t['z_charge'], zV0=t['zV0'], zVd=t['zVd'], Rtip=t['Rtip'],
                  Q0=t['Q0'], Qzz=t['Qzz'],
                  px=t.get('px', 0.), py=t.get('py', 0.), Qxx=t.get('Qxx', 0.), Qyy=t.get('Qyy', 0.),
                  Qxy=t.get('Qxy', 0.), Qxz=t.get('Qxz', 0.), Qyz=t.get('Qyz', 0.), E_ref=t['E_ref'],
                  W_a_meV=t['W_a_meV'], W_b_meV=t['W_b_meV'], W_ab_meV=t['W_ab_meV'],
                  Temp=t['Temp'], decay=t['decay'], GammaT=t['GammaT'], dV=t['dV'])
    return LatticePME(params)


def scan_stack(pme, truth=TRUTH, verbose=True):
    """Dense-V xy volume: the same data real grid spectroscopy measures.
    Returns imgs[nV,H,W] (dI/dV), volts, currents."""
    t = truth
    volts = np.arange(t['Vmin'], t['Vmax'] + 1e-9, t['dVscan'])
    H, W = t['height_px'], t['width_px']
    imgs = np.zeros((len(volts), H, W))
    cur = np.zeros_like(imgs)
    t0 = time.time()
    for i, V in enumerate(volts):
        m = pme.scan_map(float(V), W, W, H)
        imgs[i] = m['dIdV'].reshape(H, W)
        cur[i] = m['I'].reshape(H, W)
        if verbose and (i % 10 == 0 or i == len(volts) - 1):
            print(f'  scan {i + 1}/{len(volts)}  V={V:.2f}  ({time.time() - t0:.0f} s)', flush=True)
    return imgs, cur, volts


def add_measurement(imgs, truth=TRUTH, seed=42):
    """Blur + noise — the fitting must work on measurement-like data."""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(seed)
    t = truth
    sc = np.abs(imgs).max()
    out = gaussian_filter(imgs, (0, t['blur_px'], t['blur_px']))
    out = out + rng.normal(0, t['noise'] * np.abs(out).max() * 0.1, out.shape)
    return out, sc


def lattice_centers(truth=TRUTH):
    """Ring-centre pixels of all lattice replicas inside the scan image."""
    t = truth
    cell = np.array(t['cell_A'])
    H, W = t['height_px'], t['width_px']
    pts = []
    for j in range(-1, int(np.ceil(H / t['ppa'] / cell[1, 1])) + 2):
        for i in range(-1, int(np.ceil(W / t['ppa'] / cell[0, 0])) + 2):
            xy = np.array(t['basis_A'][0]) + i * cell[0] + j * cell[1]
            px = xy * t['ppa']
            if -5 <= px[0] < W + 5 and -5 <= px[1] < H + 5:
                pts.append(px)
    return np.array(pts)


def xv_line(pme, yrow_px, width_px, volts):
    """Cheap xV line scan (dI/dV) through one image row — physics debugging."""
    pix = np.column_stack([np.arange(width_px), np.full(width_px, yrow_px)])
    xyp = pme.image_to_physical(pix)
    xv = np.zeros((len(volts), width_px))
    for i, V in enumerate(volts):
        xv[i] = pme.derivative(float(V), xyp, dV=0.01)
    return xv


# ----------------------------------------------------------------- probe ---
def probe(out_dir, truth=TRUTH):
    """Quick physics-regime check: 3 xy frames + an xV line, one figure."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pme = make_lattice_pme(out, truth)
    print('device:', pme.device, flush=True)
    t = truth
    H, W = t['height_px'], t['width_px']
    Vs = [1.6, 1.9, 2.2]
    fig, axs = plt.subplots(2, 4, figsize=(15, 8))
    for k, V in enumerate(Vs):
        m = pme.scan_map(V, W, W, H)
        dIdV = m['dIdV'].reshape(H, W)
        axs[0, k].imshow(dIdV, cmap='bwr', vmin=-np.abs(dIdV).max(), vmax=np.abs(dIdV).max())
        axs[0, k].set_title(f'dI/dV  {V:.2f} V')
        axs[1, k].imshow(m['I'].reshape(H, W), cmap='inferno')
        axs[1, k].set_title(f'I  {V:.2f} V')
    volts = np.arange(t['Vmin'], t['Vmax'] + 1e-9, 0.015)
    yrow = int(round(t['basis_A'][0][1] * t['ppa']))      # exact site row
    xv = xv_line(pme, yrow, W, volts)
    vv = np.abs(xv).max()
    axs[0, 3].imshow(xv, cmap='bwr', vmin=-vv, vmax=vv, aspect='auto', origin='lower',
                     extent=[0, W, volts[0], volts[-1]])
    axs[0, 3].set_title(f'xV line @row {yrow}')
    axs[1, 3].axis('off')
    cen = lattice_centers(truth)
    for ax in axs[0, :3]:
        ax.plot(cen[:, 0], cen[:, 1], 'g+', ms=6)
    fig.tight_layout()
    p = out / 'pme_probe.png'
    fig.savefig(p, dpi=120)
    plt.close(fig)
    print('REVIEW:', p, flush=True)
    return p


# ------------------------------------------------------------- full run ----
def generate(out_dir, truth=TRUTH, verbose=True):
    """Scan (or load cached) the dense-V volume and add measurement realism.
    Returns imgs, volts, cen, noise-free reference."""
    out = Path(out_dir)
    cache = out / 'pme_stack.npz'
    phys = {k: truth[k] for k in ('E_ref', 'W_a_meV', 'W_b_meV', 'W_ab_meV', 'Temp', 'Q0', 'Qzz',
                                  'px', 'py', 'Qxx', 'Qyy', 'Qxy', 'Qxz', 'Qyz',
                                  'z_charge', 'zV0', 'zVd', 'Rtip', 'decay', 'GammaT')}
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        imgs, volts = z['imgs'], z['volts']
        old = z['truth'].item() if 'truth' in z else {}
        same = all(float(old.get(k, np.nan)) == float(v) for k, v in phys.items())
        if same and len(volts) and abs(volts[0] - truth['Vmin']) < 1e-9 and abs(volts[-1] - truth['Vmax']) < 1e-9:
            if verbose:
                print(f'loaded cached stack {imgs.shape}', flush=True)
        else:
            print('cache physics mismatch — rescanning', flush=True)
            cache.unlink()
            return generate(out_dir, truth, verbose)
    else:
        pme = make_lattice_pme(out, truth)
        print('device:', pme.device, flush=True)
        imgs, cur, volts = scan_stack(pme, truth, verbose)
        np.savez(cache, imgs=imgs, cur=cur, volts=volts, truth={k: v for k, v in truth.items()})
    noisy, _ = add_measurement(imgs, truth)
    return noisy, volts, lattice_centers(truth), imgs


def run(out_dir, truth=TRUTH, verbose=True):
    """Full pipeline: PME8 ground truth -> measurement noise -> ridge-lock fit
    with free copy shifts wx/wy -> iso promotion -> review figure.

    Validation: the copy shifts must come out near the physical expectation
    vertex_shift = W / lever  (lever ~ 0.1 eV/V by the kernel gauge), and the
    locked-residual RMS must stay at the noise level."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .fit_ridgelock import fit_ridgelock
    from .surface import env_shifts_V, lattice_grid
    from .fit_review import fit_review_figure

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t = truth
    imgs, volts, cen, clean = generate(out, t, verbose)
    cell = np.array(t['cell_A'])
    ppa = t['ppa']
    H, W = imgs.shape[1:]

    # --- seed: what a user would guess from looking at the xV slice --------
    # vertex visible ~1.3 V; opening rate rough. Copies unknown to the user
    # at seed time — start at zero and let the fit find them (the real test).
    d0 = dict(A=45., kc=25., ell=1.0, phi=0., dx=0., dy=0., s=0., sy=0.,
              V0=1.35, dV=0.0)
    env0 = dict(wx=0., wy=0.)

    # xy fit biases: rings well-opened but not yet overlapping-saturated
    biases = [1.70, 1.90, 2.10, 2.30]
    # cuts through site rows/columns (row 39 px = first site row)
    ys = sorted(set(np.round(cen[:, 1]).astype(int)))
    xs = sorted(set(np.round(cen[:, 0]).astype(int)))
    ybase = float(min(ys, key=lambda y: abs(y - H / 2)))
    xbase = float(min(xs, key=lambda x: abs(x - W / 2)))
    cut_defs = {f'xV@{ybase:.0f}': dict(kind='xV', base=ybase, off=0., env_on=[0, 1, 2]),
                f'yV@{xbase:.0f}': dict(kind='yV', base=xbase, off=0., env_on=[0, 1, 2])}

    res = fit_ridgelock(imgs, volts, cen, cell, d0, None, 'parabola', env0, ppa,
                        biases=biases, cut_defs=cut_defs,
                        free=['A', 'kc', 'ell', 'phi', 'dx', 'dy', 's', 'sy', 'V0', 'wx', 'wy'],
                        ies=[0, 1, 2], rounds=3, max_nfev=200, verbose=verbose)

    # --- validation ---------------------------------------------------------
    # physical expectation: energy shift W [meV] -> vertex shift W/(lever)
    # with lever = 0.1 eV/V (kernel gauge) -> shift_mV = W_meV x 10
    wx_phys = t['W_b_meV'] * 10.
    wy_phys = t['W_a_meV'] * 10.
    rep = dict(fit=res['fit'], model={k: float(v) for k, v in res['model'].items()},
               env=res['env'], wx_phys_mV=wx_phys, wy_phys_mV=wy_phys)
    if verbose:
        print(f"fitted wx={res['env']['wx']:+.1f} mV (physical {wx_phys:+.0f})  "
              f"wy={res['env']['wy']:+.1f} mV (physical {wy_phys:+.0f})", flush=True)
        print(f"vertex V0={res['model']['V0']:.3f} V", flush=True)

    # --- review figure ------------------------------------------------------
    sh = env_shifts_V(res['env']['wx'], res['env']['wy'], 0., res['model'].get('dV', 0.))
    fig = fit_review_figure(imgs, volts, res['model'], None, 'parabola',
                            cen, cell, ppa, sh, ies=(0, 1, 2), rows=(tuple(biases),),
                            cuts=(('xV', ybase), ('yV', xbase)),
                            title='PME8 synthetic — joint ridge-lock fit (copies free)')
    fig.savefig(out / 'pme_review.png', dpi=120)
    plt.close(fig)
    (out / 'pme_report.json').write_text(json.dumps(rep, indent=2, default=float))
    print('REVIEW:', out / 'pme_review.png', flush=True)
    return dict(res=res, report=rep, imgs=imgs, volts=volts, cen=cen)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    mode = argv[0] if argv and not argv[0].startswith('-') else 'probe'
    if mode in argv:
        argv.remove(mode)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/tmp/cr_pme')
    a = ap.parse_args(argv)
    if mode == 'probe':
        probe(a.out)
    else:
        run(a.out)


if __name__ == '__main__':
    main()
