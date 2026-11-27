"""Generic dataset overview figure: strip of xy slices + xV cut per stack.

Takes stack paths and per-slice render params; no dataset registry here.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt



def overview(name, imgs, labels, out):
    """imgs (n,H,W); labels per slice (mV string or index)."""
    n, H, W = imgs.shape
    fig = plt.figure(figsize=(12, 10))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 2.2])
    ax = fig.add_subplot(gs[0])
    band = imgs[:, H // 2 - 2:H // 2 + 3, :].mean(axis=1)
    hp = band - gaussian_filter1d(band, 6., axis=1)
    lim = np.nanpercentile(abs(hp), 99)
    ax.imshow(hp, aspect='auto', cmap='gray', vmin=-lim, vmax=lim,
              extent=[0, W, n, 0])
    ax.set_yticks(np.linspace(0, n - 1, 6))
    ax.set_yticklabels([labels[int(round(i))] for i in np.linspace(0, n - 1, 6)])
    ax.set_title(f'{name}  |  xV cut @ row {H // 2} ({n} slices, {W}x{H})', fontsize=9)
    g2 = gs[1].subgridspec(3, 3, wspace=.05, hspace=.15)
    for k, i in enumerate(np.linspace(0, n - 1, 9).astype(int)):
        a = fig.add_subplot(g2[k // 3, k % 3])
        im = imgs[i]
        if im.min() < 0 < im.max():                    # signed (dIdV) -> symmetric around 0
            l = np.nanpercentile(abs(im), 99.5)
            vmin, vmax = -l, l
        else:                                          # unsigned (I, uint8) -> real data range
            vmin, vmax = np.nanpercentile(im, (0.5, 99.5))
        a.imshow(im, cmap='gray', vmin=vmin, vmax=vmax)
        a.set_title(labels[i], fontsize=8)
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print('wrote', out, flush=True)
