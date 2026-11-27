"""Canonical multi-bias fit-review figure (docs/VISUAL_STYLE.md).

THE canonical review of a final guide fit = ONE figure: two rows x 4 xy
panels + one cut panel per cut column (xV, yV, d1, d2). xy panels draw
the fitted arcs (never whole rings), scored dots, ridge-lock residual
springs, vertex/centre markers and dashed cut lines (diagonals get a
+-dstrip px swath); cut panels draw the env guide curves on the
tilt-following hipass band plus dashed hlines at the displayed xy
biases (the cross-reference to the cut lines on the xy panels).

The lower part of the module also provides multi-basis validation figures:
model-free Gaussian xV centers, valid conditional-copy xy overlays, and
vector-contact fit review. These are plotting/validation helpers only — no
fitting logic is hidden in them.

System-agnostic: the caller supplies the image stack, the model dict,
the lattice geometry and the env shifts.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

from .surface import (cut_spec, cut_centers, ring_xy,
                                          inside_xy, xy_zimg, hipass,
                                          tilt_axis_normal, snap_diag_base,
                                          lattice_grid, nbr_groups, ENV_COLS,
                                          surface_inside)
from .arcs import (support_masks, ellipse_normals,
                                     lock_ridge_targets_arc, arc_ids,
                                     draw_fitted_arcs, draw_springs)
from .guide_curves import (draw_cut_panel, cut_band, line_pts,
                                      CUT_COLS)

COLS = {ie: ENV_COLS[ie] for ie in (0, 1, 2, 4)}
EXCL_AGAINST = {0: [1, 2], 1: [0], 2: [0, 1]}


def fit_review_figure(imgs, volts, d, iso, family, cen, cell, ppa, sh,
                      ies=(0, 1, 2), excl_against=None,
                      rows=(), cuts=(), diag_env=None,
                      clip=1., exclusive_gap=2.5, nth=73, lock_half=7.,
                      dstrip=10., noglyphs=False, title=None, cut_data=None):
    """Build the canonical review figure, return matplotlib Figure.

    imgs, volts     (nV,H,W) map stack + bias per map
    d, iso, family  model dict (V0,A,kc,ell,phi,dx,dy,s,sy,dV), tip
                    iso params, family name for ring_xy
    cen             (nsite,2) ring-bearing site centres [px]
    cell, ppa       lattice cell vectors [A] + pixels-per-A (grid/diag snap)
    sh              env vertex shifts [V], index i&1=wx i&2=wy i&4=wd
    ies             env copies drawn/fitted (include 4 to draw +wd)
    excl_against    selective exclusivity (None -> default, +wd yields)
    rows            tuple of bias tuples -> one row of 4 xy panels each
    cuts            tuple of (kind, base) or (name, kind, base); d1/d2
                    bases are snapped to site-threading diagonals
    diag_env        env copies on the d1/d2 panels; None -> {0,2}+wd —
                    per-dataset override (e.g. {0,1,4} = base,+wx,+wd
                    when the lattice is transposed)
    clip            xy display percentile clip (canonical 1-99 lims)
    noglyphs        data only: same layout, no arcs/springs/markers
    cut_data        optional {kind: (xs, volts, raw)} direct simulated cuts;
                    these replace map-stack band extraction, never reslice maps
    """
    H, W = imgs.shape[1:]
    lrows, _, px, py, origin, grid = lattice_grid(cen, (H, W), cell, ppa)
    nb = nbr_groups(cen, px, py)
    if excl_against is None:
        excl_against = dict(EXCL_AGAINST)
        if 4 in ies:
            excl_against[4] = [0, 1, 2]    # +wd yields to all fitted copies

    def snap(kind, base):                # d-cuts: snap to site-threading diag
        if kind in ('d1', 'd2'):
            bs, m = snap_diag_base(kind, base, px, py, origin, lrows[0],
                                   cx=W / 2)
            if abs(bs - base) > 1e-6:
                print(f'{kind}@{base}: snapped to site diagonal m={m}, '
                      f'base {bs:.1f}')
            return bs
        return base

    cut_defs = []                        # [(name, kind, base)]
    for c in cuts:
        name, kind, base = (f'{c[0]}@{c[1]}', *c) if len(c) == 2 else c
        cut_defs.append((name, kind, snap(kind, base)))
    cspecs = [cut_spec(k, b, 0., np.array([d['dx'], d['dy']]), px, py, origin)
              for _, k, b in cut_defs]
    dxy = np.array([d['dx'], d['dy']])

    nrow = len(rows) + bool(cut_defs)
    fig = plt.figure(figsize=(26, 6.5 * nrow))
    gs = fig.add_gridspec(nrow, 4, height_ratios=[1.15] * len(rows) + ([1.] if cut_defs else []))

    def draw_xy(ax, V):
        im = imgs[np.argmin(abs(volts - V))]
        lo, hi = np.percentile(im, [clip, 100. - clip])
        ax.imshow(im, cmap='gray', origin='lower', vmin=lo, vmax=hi)
        if not noglyphs:
            rings = {ie: ring_xy(V, sh[ie], cen, d, iso, ppa, family, nth)
                     for ie in ies}
            inside = {ie: surface_inside(rings[ie], V, sh[ie], cen, d, iso, ppa, family)
                      for ie in ies}
            masks = support_masks(rings, inside, nb, (W, H),
                                  xgap=exclusive_gap,
                                  excl_against=excl_against)
            if 4 in masks:
                # +wd is attractive => larger/advanced ring: its same-env
                # vesica over-extends. The copy is realized only where the
                # x/y-conditioned copies have NOT taken over — i.e.
                # strictly around the diagonal junctions.
                v4, e4 = masks[4]
                for je, gk in ((1, 'x'), (2, 'y')):
                    if V > d['V0'] + sh[je]:
                        inb = surface_inside(rings[4], V, sh[je], cen, d, iso, ppa, family)
                        v4 &= ~(inb & nb[gk][:, None, :]).any(-1)
                masks[4] = (v4, e4 & v4)
                # The advanced-copy diagnostic is displayed in the actual
                # tilt-following diagonal swaths, not as complete green rings.
                diag = [spec for spec in cspecs if spec['kind'] in ('d1', 'd2')]
                if diag:
                    instr = np.zeros(rings[4].shape[:2], bool)
                    for spec in diag:
                        normal = tilt_axis_normal(spec, 0., d, [V])[0]
                        instr |= abs(rings[4] @ spec['nv'] - normal) <= max(dstrip, 2.)
                    pts4 = rings[4]
                    instr &= ((pts4[..., 0] >= 0) & (pts4[..., 0] < W)
                              & (pts4[..., 1] >= 0) & (pts4[..., 1] < H))
                    masks[4] = (instr, np.zeros_like(instr))
            draw_fitted_arcs(ax, rings, masks, COLS, lw=1.4, ms=1.2,
                             alpha=.5, show_excluded=False)
            cenV0 = cen + dxy                          # vertex c(V0)
            cenV = cenV0 + (V - d['V0']) * np.array([d['s'], d['sy']])
            ax.scatter(cenV0[:, 0], cenV0[:, 1], marker='x', s=18,
                       c='white', lw=.7)
            ax.scatter(cenV[:, 0], cenV[:, 1], marker='+', s=18,
                       c='yellow', lw=.7)
            for p0_, p1_ in zip(cenV0, cenV):
                ax.plot([p0_[0], p1_[0]], [p0_[1], p1_[1]], 'y-',
                        lw=.4, alpha=.5)
            zimg = gaussian_filter(np.clip(xy_zimg(im), -5., 5.), .8)
            c_all = cen + dxy + (V - d['V0']) * np.array([d['s'], d['sy']])
            for ie, pts in rings.items():
                valid, excl = masks[ie]
                ii, kk, aid = arc_ids(valid & ~excl)
                if not len(ii):
                    continue
                p = pts[ii, kk]
                n = ellipse_normals(p, c_all[ii], d['ell'], d['phi'])
                T, G, _ = lock_ridge_targets_arc(p, n, zimg, aid,
                                                 half=lock_half)
                draw_springs(ax, p, T, G, ms=0, lw=.5)
            dlines = []
            for spec in cspecs:                    # where each cut is taken
                p = tilt_axis_normal(spec, 0., d, [V])[0]
                a2 = (spec['anchor']
                      + spec['nv'] * (p - spec['nv'] @ spec['anchor']))
                p0, p1 = line_pts(a2, spec['dv'], W, H)
                if spec['kind'] in ('d1', 'd2'):
                    dlines.append((a2, spec['nv']))
                    if dstrip > 0:
                        off = spec['nv'] * dstrip
                        ax.fill([p0[0] + off[0], p1[0] + off[0],
                                 p1[0] - off[0], p0[0] - off[0]],
                                [p0[1] + off[1], p1[1] + off[1],
                                 p1[1] - off[1], p0[1] - off[1]],
                                color=CUT_COLS[spec['kind']], alpha=.10,
                                lw=0)
                ax.plot([p0[0], p1[0]], [p0[1], p1[1]],
                        color=CUT_COLS[spec['kind']], ls='--', lw=.8,
                        alpha=.85)
            if 4 in rings and dlines:
                # Complete +wd arc segments inside the diagonal strips
                # (solid) — its vesica/junction
                # support would otherwise hide them, esp. at high bias
                pts4 = rings[4]
                nanr = np.full((len(pts4), 1), np.nan)
                instr = np.zeros(pts4.shape[:2], bool)
                for a2, nv in dlines:
                    instr |= np.abs((pts4 - a2) @ nv) <= max(dstrip, 2.)
                sel = np.where(instr[:, :, None], pts4, np.nan)
                ax.plot(np.c_[sel[:, :, 0], nanr].ravel(),
                        np.c_[sel[:, :, 1], nanr].ravel(),
                        color=COLS[4], lw=1.8, alpha=.5)
        ax.set_xlim(0, W); ax.set_ylim(H, 0)
        ax.set_title(f'{V:.3f} V', fontsize=13)
        ax.set_xticks([]); ax.set_yticks([])

    for r, Vshow in enumerate(rows):
        for j, V in enumerate(Vshow):
            draw_xy(fig.add_subplot(gs[r, j]), V)

    shown_V = sorted({V for row in rows for V in row})
    wd_on = 4 in ies
    if diag_env is None:                       # canonical: base,+wy,+wd
        diag_env = {0, 2} | ({4} if wd_on else set())

    def draw_cut(ax, name, kind, base):
        spec = cut_spec(kind, base, 0., dxy, px, py, origin)
        band = None if cut_data is None else cut_data[kind]
        band_volts = volts if band is None else band[1]
        if noglyphs:                           # band image only, same frame
            xs, raw = (cut_band(imgs, volts, spec, d, hw=2, tilted=True)
                       if band is None else (band[0], band[2]))
            hp = hipass(raw)
            lim = np.nanpercentile(abs(hp), 98)
            ax.imshow(hp, origin='lower', aspect='auto', cmap='gray',
                      extent=[xs[0], xs[-1], band_volts[0], band_volts[-1]],
                      vmin=-lim, vmax=lim)
            ax.set_xlim(xs[0], xs[-1]); ax.set_ylim(band_volts[0], band_volts[-1])
            ax.set_ylabel('V [V]')
        else:
            centers = cut_centers(np.array(spec['anchor']),
                                  np.array(spec['nv']), grid,
                                  [d['dx'], d['dy']], 50)
            if kind == 'xV':
                env_on, pitch, angle = {0, 1}, px, 0.
            elif kind == 'yV':
                env_on, pitch, angle = {0, 1, 2}, py, 90.
            else:                            # diagonal -> diag_env set
                env_on = set(diag_env)
                pitch, angle = (np.hypot(px, py),
                                45. if kind == 'd1' else -45.)
            draw_cut_panel(ax, imgs, volts, spec, centers,
                           nbr_groups(centers, px, py),
                           d, iso, ppa, family, sh, env_on, pitch, angle,
                           dots=False, lw=.9, alpha=1., band=band)
            for Vv in shown_V:                   # where each xy panel sits
                ax.axhline(Vv, color='white', ls='--', lw=.5, alpha=.45)
        if kind in ('d1', 'd2'):                 # crop to band signal
            xs, raw = (cut_band(imgs, volts, spec, d, hw=2, tilted=True)
                       if band is None else (band[0], band[2]))
            hp = hipass(raw)
            noise = 1.4826 * np.median(abs(hp - np.median(hp)))
            span = np.nonzero((abs(hp) > 3 * noise).mean(0) > .01)[0]
            if len(span):
                ax.set_xlim(max(xs[span[0]] - 25, xs[0]),
                            min(xs[span[-1]] + 25, xs[-1]))
        ax.set_title(name, fontsize=13)

    if len(cut_defs) > 2:                        # one cut panel per column
        for j, (name, kind, base) in enumerate(cut_defs):
            nm = (f'{kind}@{base:.1f}' if kind in ('d1', 'd2') else name)
            draw_cut(fig.add_subplot(gs[-1, j]), nm, kind, base)
    elif cut_defs:
        for ax, (name, kind, base) in zip(
                (fig.add_subplot(gs[-1, :2]),
                 fig.add_subplot(gs[-1, 2:])), cut_defs):
            draw_cut(ax, name, kind, base)

    if title:
        fig.suptitle(title, fontsize=13)
        plt.tight_layout(rect=[0, 0, 1, .965])
    else:
        plt.tight_layout()
    return fig


def xv_gaussian_figure(specs, model, ppa, ncols=3, nV=240, title=None):
    """Review xV bands, model-free Gaussian centers and exact iso guide curves.

    This is the mandatory visual check before fit_multibasis_through(): cyan
    points are lower/base-wedge Gaussian centers, lime points are upper/+W
    centers; red/cyan curves are the corresponding exact-isosurface guides."""
    from .multibasis import iso_tab, line_roots
    tab = iso_tab(model['iso'])
    n = len(specs)
    if not n:
        raise ValueError('xv_gaussian_figure needs at least one cut spec')
    ncols = min(ncols, n); nrows = int(np.ceil(n / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(5.1 * ncols, 4.5 * nrows), squeeze=False)
    for ax in axs.ravel()[n:]:
        ax.axis('off')
    for ax, c in zip(axs.ravel(), specs):
        z = np.asarray(c['zband']); volts = np.asarray(c['Vd']); tA = np.asarray(c['t']) / ppa
        lim = np.nanpercentile(np.abs(z), 98.) if np.isfinite(z).any() else 1.
        ax.imshow(z, cmap='gray', origin='lower', aspect='auto', vmin=-lim, vmax=lim,
                  extent=[tA[0], tA[-1], volts[0], volts[-1]])
        for leg in c.get('gauss', ()):
            col = 'lime' if leg['kind'] == 'plus' else 'deepskyblue'
            ax.plot((c['t'][0] + leg['xs'] * (c['t'][1] - c['t'][0])) / ppa,
                    c['Vd'][leg['rows']], '.', color=col, ms=2.5)
        vd = np.linspace(volts[0], volts[-1], nV)
        for si, (bi, _, c0) in enumerate(c['sites'][:2]):
            partner = c['j'] if bi == c['i'] else c['i']
            for kind, col in (('base', 'red'), ('plus', 'cyan')):
                shift = 0. if kind == 'base' else model['w'].get(f'w{min(bi, partner)}{max(bi, partner)}', 0.)
                lo, hi = line_roots(model, tab, c['u0'], c0, c['dirv'], vd,
                                    model['Vv'][bi] + shift, ppa)
                for tt in (lo, hi):
                    ok = np.isfinite(tt)
                    if ok.sum() > 2:
                        ax.plot(tt[ok] / ppa, vd[ok], color=col, lw=.8, alpha=.75)
        npts = sum(len(L['rows']) for L in c.get('gauss', ()))
        ax.set_title(f"m{c.get('i', '?')}→m{c.get('j', '?')}  {npts} Gaussian pts", fontsize=9)
        ax.set_xlabel('position along cut [Å]'); ax.set_ylabel('bias [V]')
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def multibasis_xy_figure(imgs, volts, model, cen, ppa, biases, copies=None,
                         nth=97, ncols=4, title=None):
    """Review valid multi-basis conditional-copy contours over xy bias frames.

    This is a geometric overlay, not a fit by itself: colors distinguish
    environment copies and invalid same-env/vesica segments are omitted."""
    from .multibasis import COPY_COLS, copy_validity, default_copies, iso_tab, rings_at
    biases = list(biases)
    if not biases:
        raise ValueError('multibasis_xy_figure needs at least one bias')
    tab = iso_tab(model['iso']); nb = len(model['Vv'])
    copies = copies or default_copies(nb)
    ncols = min(ncols, len(biases)); nrows = int(np.ceil(len(biases) / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4.5 * nrows), squeeze=False)
    for ax in axs.ravel()[len(biases):]:
        ax.axis('off')
    volts = np.asarray(volts)
    for ax, V in zip(axs.ravel(), biases):
        im = imgs[int(np.argmin(abs(volts - V)))]
        lo, hi = np.nanpercentile(im, [1., 99.])
        ax.imshow(im, cmap='gray', origin='upper', vmin=lo, vmax=hi)
        rings = rings_at(V, model, cen, tab, ppa, nth=nth)
        valid = copy_validity(V, model, cen, tab, ppa, rings)
        for key in copies:
            if key not in rings:
                continue
            pts, v = rings[key], valid[key]
            col = COPY_COLS[key[1] % len(COPY_COLS)]
            for si in range(len(pts)):
                p = np.where(v[si][:, None], pts[si], np.nan)
                ax.plot(p[:, 0], p[:, 1], '.', color=col, ms=.7, alpha=.75)
        for bi in range(nb):
            cc = np.asarray(cen[bi])
            ax.plot(cc[:, 0], cc[:, 1], '+', color='white', ms=3, mew=.5)
        ax.set_xlim(0, im.shape[1]); ax.set_ylim(im.shape[0], 0)
        ax.set_title(f'{V:.3f} V'); ax.set_xticks([]); ax.set_yticks([])
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def contact_fit_figure(specs, model, ppa, ncols=6, nV=240, title=None):
    """Review measured contact bands, exact base/+W guide curves and locked targets.

    specs are contact_cut_data()/fit_vector_contacts() entries in image-pixel
    coordinates. Positions are displayed in angstrom (t/ppa) for physical
    readability; fitting itself remains in px. Returns a matplotlib Figure."""
    from .multibasis import iso_tab, line_roots
    tab = iso_tab(model['iso'])
    n = len(specs); ncols = min(ncols, n); nrows = int(np.ceil(n / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(4.1 * ncols, 4.4 * nrows), squeeze=False)
    for ax in axs.ravel()[n:]:
        ax.axis('off')
    for ax, c in zip(axs.ravel(), specs):
        raw = np.asarray(c['raw']); volts = np.asarray(c['Vd']); tA = np.asarray(c['t']) / ppa
        lo, hi = np.nanpercentile(raw, [1., 99.])
        ax.imshow(raw, cmap='gray', origin='lower', aspect='auto',
                  extent=[tA[0], tA[-1], volts[0], volts[-1]], vmin=lo, vmax=hi)
        vd = np.linspace(volts[0], volts[-1], nV)
        for bi, _, c0 in c['sites']:
            for shift, col, lw in ((0., 'red', 1.2), (c.get('w', 0.), 'cyan', 1.0)):
                lo_t, hi_t = line_roots(model, tab, c['u0'], c0, c['dirv'], vd,
                                        model['Vv'][bi] + shift, ppa)
                for tt in (lo_t, hi_t):
                    ok = np.isfinite(tt)
                    if ok.sum() > 2:
                        ax.plot(tt[ok] / ppa, vd[ok], color=col, lw=lw, alpha=.85)
        pts = c.get('targets', ())
        if pts:
            ax.scatter([p['t'] / ppa for p in pts], [p['Vg'] for p in pts],
                       c='lime', s=11, edgecolors='black', linewidths=.3, zorder=5)
        rms = c.get('rms_px')
        rms_txt = '—' if rms is None else f'{rms:.2f} px'
        ax.set_title(f"{c.get('id', 'contact')}  {c.get('coupling', '')}\n"
                     f"n={len(pts)}  rms={rms_txt}", fontsize=8)
        ax.set_xlabel('along contact [Å]'); ax.set_ylabel('bias [V]')
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
