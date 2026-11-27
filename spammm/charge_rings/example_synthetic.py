"""Minimal end-to-end charge-ring fitting example on SYNTHETIC data.

Demonstrates the complete pipeline using only spammm.charge_rings:
    synthetic lattice + bias stack (known ground truth)
      -> ridge-lock xy+xV fit (fit_ridgelock)
      -> exact-isosurface promotion (fit_iso)
      -> parameter recovery report + review figure

No experimental data anywhere — every array is generated here. Run:

    python3 -m spammm.charge_rings.example_synthetic [--out DIR]

The synthetic renderer uses the same contour primitives as the fitter,
so this tests the MACHINERY (locking, exclusivity, ICP convergence,
parameter recovery), not the physics — physics validation is the PME
bridge. Ring validity (vesica notches at ring-ring contact) emerges
from the model itself, exactly as in the real analysis.
"""
import sys
import numpy as np
from scipy.ndimage import gaussian_filter

from .surface import ring_xy, lattice_grid, nbr_groups  # noqa: F401  (documented pieces)
from .sites import sites_px
from .fit_ridgelock import fit_ridgelock
from .fit_iso import promote_exact_isosurface


def truth_model():
    """Ground-truth parabola+cone model (image-frame px units)."""
    return dict(A=45., kc=30., ell=0.85, phi=25., dx=2., dy=-1.,
                s=-12., sy=5., V0=1.70, dV=0.05)


def make_geometry(shape=(256, 256), pitch_A=18., ppa=6.):
    """Simple square-lattice registered geometry + site centres in px."""
    geo = dict(cell_A=[[pitch_A, 0.], [0., pitch_A]],
               basis_A=[[0., 0.]],
               screen_transform_xy_to_image=[[1., 0.], [0., 1.]],
               pixels_per_A=ppa, origin_pixel=[64., 64.])
    cen = sites_px(geo, shape, margin=80, basis_sel=[0])
    return geo, cen


def render_stack(volts, cen, d, shape=(256, 256), amp=4.0, noise=0.4,
                 blur=1.0, seed=0):
    """Synthetic dI/dV-like bias stack: bright ring ridges + noise.

    volts (nV,) ascending; returns (nV,H,W) float32."""
    rng = np.random.default_rng(seed)
    H, W = shape
    imgs = np.empty((len(volts), H, W), dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    for iv, V in enumerate(volts):
        acc = np.zeros((H, W), dtype=np.float64)
        rings = ring_xy(V, 0., cen, d, None, 1.0, 'parabola', nth=160)
        for site in rings:
            fin = site[np.isfinite(site[:, 0])]
            ix, iy = np.round(fin[:, 0]).astype(int), np.round(fin[:, 1]).astype(int)
            ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
            np.add.at(acc, (iy[ok], ix[ok]), 1.0)
        im = amp * gaussian_filter(acc, blur) + noise * rng.standard_normal((H, W))
        imgs[iv] = im
    return imgs


def run_example(out_dir=None, verbose=True):
    """Full pipeline. Returns dict(truth=..., fit=..., iso_report=...)."""
    shape = (256, 256)
    geo, cen = make_geometry(shape)
    ppa = geo['pixels_per_A']
    d_true = truth_model()

    volts = np.arange(1.62, 2.42, 0.02)          # dense axis: xV cuts need it
    imgs = render_stack(volts, cen, d_true, shape)
    if verbose:
        print(f'synthetic stack: {imgs.shape}, {len(cen)} lattice sites', flush=True)

    # --- seed: deliberately perturbed truth (real seeds come from fit_seed) --
    d0 = dict(d_true, A=52., kc=26., ell=0.95, phi=20., dx=0., dy=0.,
              s=-8., sy=2., V0=1.68)
    env0 = dict(wx=0., wy=0.)                     # single-copy synthetic
    biases = [1.80, 1.95, 2.10, 2.25]             # xy fit range

    # xV/yV cuts through the site rows/columns — the joint xy+xV fit.
    # base must lie ON a lattice row/column (cut_centers reach is +-50 px;
    # a between-rows cut crosses no ring centres)
    lrows, _, px, py, origin, grid = lattice_grid(cen, shape,
                                                  np.array(geo['cell_A']), ppa)
    ybase = float(min(np.unique(np.round(cen[:, 1])), key=lambda y: abs(y - shape[0] / 2)))
    xbase = float(min(np.unique(np.round(cen[:, 0])), key=lambda x: abs(x - shape[1] / 2)))
    cut_defs = {f'xV@{ybase:.0f}': dict(kind='xV', base=ybase, off=0., env_on=[0]),
                f'yV@{xbase:.0f}': dict(kind='yV', base=xbase, off=0., env_on=[0])}

    res = fit_ridgelock(imgs, volts, cen, np.array(geo['cell_A']), d0, None,
                        'parabola', env0, ppa,
                        biases=biases, cut_defs=cut_defs,
                        free=['A', 'kc', 'ell', 'phi', 'dx', 'dy', 's', 'sy', 'V0'],
                        ies=[0], rounds=3, max_nfev=200, verbose=verbose)

    # --- verification: radius-curve agreement, not just parameter values ---
    from .surface import radius_px
    vv = np.linspace(1.75, 2.35, 60)
    r_true = radius_px(vv, 0., d_true, None, 1.0, 'parabola')
    r_fit = radius_px(vv, 0., res['model'], None, 1.0, 'parabola')
    rms = float(np.sqrt(np.nanmean((r_fit - r_true) ** 2)))
    if verbose:
        print(f'radius-curve RMS truth-vs-fit: {rms:.3f} px over {vv[0]}-{vv[-1]} V')
        for k in ('V0', 'ell', 'phi', 'dx', 'dy', 's', 'sy'):
            print(f'  {k:4s} truth {d_true[k]:+9.3f}   fit {res["model"][k]:+9.3f}'
                  f'   err {res["model"][k] - d_true[k]:+9.3f}')

    # --- exact-isosurface promotion (stage 2 of the canonical pipeline) -----
    env_mV = dict(wx=0., wy=0., wd=0.)
    ui, iso, iso_rep = promote_exact_isosurface(res['model'], env_mV, ppa,
                                                zV0=-0.9, vmax=2.35)
    if verbose:
        print(f'iso promotion: overall RMS {iso_rep["overall_rms_px"]:.2f} px;'
              f' h={iso["h"]:.2f} A qzz={iso["qzz"]:.2f} zVd={iso["zVd"]:.1f} A')

    out = dict(truth=d_true, fit=res, iso=iso, ui=ui,
               iso_report=iso_rep, radius_rms_px=rms, volts=volts, imgs=imgs,
               cen=cen, geo=geo)

    if out_dir:
        from pathlib import Path
        import json
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from .fit_review import fit_review_figure
        from .surface import env_shifts_V
        outd = Path(out_dir); outd.mkdir(parents=True, exist_ok=True)
        sh = env_shifts_V(0., 0., 0., res['model']['dV'])
        fig = fit_review_figure(imgs, volts, res['model'], None, 'parabola',
                                cen, np.array(geo['cell_A']), ppa, sh,
                                ies=(0,), rows=(tuple(biases),),
                                cuts=(('xV', ybase), ('yV', xbase)),
                                title='synthetic ridge-lock fit review')
        fig.savefig(outd / 'synthetic_review.png', dpi=120)
        plt.close(fig)
        rep = dict(radius_rms_px=rms, truth=d_true,
                   fit={k: float(v) for k, v in res['fit'].items()},
                   iso=iso, iso_rms_px=iso_rep['overall_rms_px'])
        (outd / 'synthetic_report.json').write_text(json.dumps(rep, indent=2))
        print('wrote', outd / 'synthetic_review.png')
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default=None, help='output dir for review figure + report')
    a = ap.parse_args(argv)
    res = run_example(out_dir=a.out)
    ok = res['radius_rms_px'] < 1.5
    print('PASS' if ok else 'FAIL', f"(radius RMS {res['radius_rms_px']:.3f} px)")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
