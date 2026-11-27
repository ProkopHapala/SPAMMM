"""Matched-filter ring-centre detection in bias-voltage image stacks.

Search frames with a radius/width bank of zero-mean, unit-L2 radial LoG
kernels. Validate proposals against measured hollow rims, fit local
circles, and follow outward rim motion. Select the most complete frame in
a short window after the first validated ring frame.

The common radius is a proposal prior; individual fitted radii may differ.
Partial kernels are re-centred and normalized on acquired pixels at edges.
This detector does not establish crystallographic geometry: accepted
centres must only group into >=2 columns and >=2 rows.

Input/output contract
---------------------
    i, radius, response, points, meta = scan(images, volts)

* ``images``: float-convertible ``(n_frames, H, W)`` array, ``[frame, y, x]``;
  analysed frames must contain finite values.
* ``volts``: one finite label per frame, strictly increasing; magnitudes do
  not enter the detector, ordering does.
* ``points``: ``(n, 3)`` of ``(x, y, quality)`` in full original-image
  pixels (image y downward). Ordering has no physical meaning; quality is
  a diagnostic, not a calibrated uncertainty.
* ``radius``: selected kernel proposal radius (not a mean of fitted radii).
* ``response``: z-scored response of the selected hypothesis, full image
  shape; pixels outside the observed rectangle are NaN for plotting.
* ``meta``: ``width``, ``fitted_radii``, ``coverage`` (fraction of observed
  angular sectors passing rim checks), ``observed_arc_fraction`` (fraction
  of the full circle sampled), ``circle_rms_px``, ``support_bounds``,
  ``score``, ``growth_checked``.
* Failure: ``(None, None, None, None, {})``. Invalid input raises.

Pipeline per frame: observed-support crop -> 1..99.8 percentile normalize
-> gaussian sigma 1 -> kernel-bank response -> loose local-maxima
proposals -> 48-sector measured-rim evidence -> robust circle fit ->
>=2x2 coordinate grouping -> outward-rim growth 4 frames later -> keep the
most complete frame in a lookahead window. No lattice extrapolation, no
blob fallback: every reported centre is measured.
"""
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve
from scipy.ndimage import gaussian_filter, maximum_filter, map_coordinates, uniform_filter
from scipy.optimize import least_squares

# Single source of truth for every evidence/validation threshold, shared by
# the CPU path here and the CUDA twin (ring_detect_torch). Units: pixels for
# *_px, fractions of the normalized (1..99.8 pct) intensity for contrasts.
# Override per call via scan(..., rim=dict(RIM, key=value)).
RIM = dict(
    n_sectors=48, n_radial=9,               # angular rays x radial samples of the rim annulus
    band_w=1.25, band_r=.4,                 # annulus half-width = min(band_w*width, band_r*radius)
    inner_t=(0., .3, .55),                  # interior samples at t*radius
    min_sectors=12,                         # >= quarter circle on acquired pixels
    min_scale=.04,                          # rim/interior 10..90 pct spread; flat patches rejected
    sector_contrast=.25, prominence=.035,   # per-sector: hollow contrast, rim must be a radial PEAK
    min_coverage=.7, min_hollow=.35, min_rim_drop=.18,
    spread_px=1.8, spread_frac=.12,         # rim-radius MAD <= max(spread_px, spread_frac*r)
    shift_px=6., shift_frac=.3,             # circle-fit centre shift bound min(shift_px, shift_frac*r)
    rms_px=1.5, rms_frac=.04,               # circle-fit rms <= max(rms_px, rms_frac*r)
    grow_frames=4, grow_px=.7,              # rim must move outward by > grow_px within grow_frames
    grow_window=(-8., 20.),                 # radial search window around r for the later rim
    group_gap_px=20.,                       # >=2 coordinate groups along x and y (completeness only)
)


def check_scan_args(img_stack, volts, radii, widths, i0, ns, lookahead, nmin, nms, frac):
    """Shared fail-loud validation for both backends. -> (stack, volts, radii, widths, start)."""
    img_stack, volts = np.asarray(img_stack), np.asarray(volts)
    radii, widths = np.asarray(radii, dtype=float), np.asarray(widths, dtype=float)
    if img_stack.ndim != 3 or len(img_stack) != len(volts) or not len(volts):
        raise ValueError('Expected a nonempty (frame, y, x) stack and one voltage per frame')
    if not np.isfinite(volts).all() or np.any(np.diff(volts) <= 0):
        raise ValueError('Frames must have finite, strictly increasing voltage labels')
    if not len(radii) or not len(widths) or not np.isfinite(radii).all() or not np.isfinite(widths).all() or np.any(radii <= 0) or np.any(widths <= 0):
        raise ValueError('Radius and width banks must be nonempty, finite and positive')
    start = 0 if i0 is None else i0
    if start < 0 or ns <= start or lookahead < 0 or nmin < 4 or nms < 1 or not 0 < frac <= 1:
        raise ValueError('Invalid scan range, lookahead, minimum count, NMS or proposal fraction')
    return img_stack, volts, radii, widths, start


def ring_kernel(r, sigma):
    """Radial 1D-LoG revolved to 2D: g(d-r) = (1-u^2/w^2)exp(-u^2/2w^2),
    u=d-r. Absolute width w=sigma is independent of radius. Positive ring at
    d=r, symmetric negative dips inside AND outside. Integral is zero to
    floating-point precision; unit-L2."""
    if not np.isfinite(r) or not np.isfinite(sigma) or r <= 0 or sigma <= 0:
        raise ValueError('Ring radius and width must be finite and positive')
    w = sigma
    R = int(np.ceil(r + 4 * w))
    y, x = np.mgrid[-R:R + 1, -R:R + 1]
    u = np.hypot(x, y) - r
    k = (1 - u ** 2 / w ** 2) * np.exp(-u ** 2 / (2 * w ** 2))
    k -= k.mean()                                 # integral exactly 0
    return k / np.linalg.norm(k)


def conv_same(img, k):
    """fftconvolve with reflect-padded borders: output = input size,
    NO border band destroyed (replaces 'same' + border masking).

    Compatibility utility only — production detection uses conv_observed:
    reflected arcs must not count as measured ring evidence."""
    R = k.shape[0] // 2
    return fftconvolve(np.pad(img, R, mode='reflect'), k, 'valid')


def conv_observed(img, k):
    """Zero-DC, unit-energy matched response on each *observed* kernel part.

    Near an edge the full zero-sum kernel is truncated. Re-centre that
    truncated kernel and normalize its energy, rather than treating reflected
    ring arcs as independent measurements. Every image pixel has a response.
    The expression is <I,k>-sum(I)*sum(k)/n, divided by the corresponding
    norm sqrt(sum(k^2)-sum(k)^2/n), with all sums over acquired pixels only.
    """
    mask = np.ones(img.shape)
    n = uniform_filter(mask, k.shape[0], mode='constant')*k.size
    sum_i = uniform_filter(img, k.shape[0], mode='constant')*k.size
    sum_k = fftconvolve(mask, k, 'same')
    energy = fftconvolve(mask, k*k, 'same')-sum_k*sum_k/n
    numerator = fftconvolve(img, k, 'same')-sum_i*sum_k/n
    return numerator/np.sqrt(np.maximum(energy, 1e-15))


def image_support(img):
    """Observed rectangle, excluding constant acquisition padding, not edges.

    Padding means constant complete rows/columns, not merely dark ring
    interiors. Returns (y0, y1, x0, x1) or None for a constant/nonfinite
    image. This is not a general missing-pixel mask."""
    img = np.asarray(img, float)
    span = float(np.ptp(img))
    if not np.isfinite(img).all():
        raise ValueError('Ring detection requires finite image pixels')
    if span == 0:
        return None
    rows = np.flatnonzero(np.ptp(img, axis=1) > span * 1e-10)
    cols = np.flatnonzero(np.ptp(img, axis=0) > span * 1e-10)
    if not len(rows) or not len(cols):
        return None
    return int(rows[0]), int(rows[-1] + 1), int(cols[0]), int(cols[-1] + 1)


def ring_evidence(sm, x, y, radius, width, bounds, refine=False, rim=RIM):
    """Local annulus-vs-interior contrast on observed angular sectors only.

    Dots fail the hollow-centre contrast. Voids fail angular rim coverage.
    The rim search width follows the actual kernel width, not a fixed +-3 px.
    At least rim['min_sectors'] of rim['n_sectors'] angular sectors must be
    measured. Thresholds: see RIM.

    Returns (x, y, radius, quality, coverage, observed_arc, rms) or None."""
    P = rim
    y0, y1, x0, x1 = bounds
    theta = np.linspace(0., 2*np.pi, P['n_sectors'], endpoint=False)
    nx, ny = np.cos(theta), np.sin(theta)
    hb = min(P['band_w']*width, P['band_r']*radius)
    rr = radius + np.linspace(-hb, hb, P['n_radial'])
    xx = x + nx[:, None]*rr
    yy = y + ny[:, None]*rr
    observed = ((xx >= x0) & (xx <= x1-1) & (yy >= y0) & (yy <= y1-1)).all(1)
    if observed.sum() < P['min_sectors']:
        return None
    rim_samples = map_coordinates(sm, [yy, xx], order=1, mode='nearest')
    ix = rim_samples.argmax(1)
    rimv = rim_samples[np.arange(len(theta)), ix]
    inner = np.mean([map_coordinates(sm, [y+ny*t*radius, x+nx*t*radius],
                                     order=1, mode='nearest') for t in P['inner_t']], axis=0)
    values = np.r_[rimv[observed], inner[observed]]
    scale = np.percentile(values, 90)-np.percentile(values, 10)
    if scale < P['min_scale']:
        return None
    contrast = (rimv-inner)/max(scale, 1e-12)
    # A rim must be a radial maximum, not merely the rising side of one
    # neighbouring blob. Narrow-bank responses to a periodic background
    # otherwise imitate circles at interstitial points.
    prominence = rimv - .5*(rim_samples[:, 0]+rim_samples[:, -1])
    good = observed & (contrast > P['sector_contrast']) & (ix > 0) & (ix < len(rr)-1) & (prominence > P['prominence'])
    coverage = float(good.sum()/observed.sum())
    hollow = float(np.median(contrast[observed]))
    radii = rr[ix[good]]
    if coverage < P['min_coverage'] or hollow < P['min_hollow'] or np.median((rimv-inner)[observed]) < P['min_rim_drop'] or len(radii) < P['min_sectors']:
        return None
    spread = float(np.median(abs(radii-np.median(radii))))
    if spread > max(P['spread_px'], P['spread_frac']*radius):
        return None
    rms = np.nan
    if refine:
        px, py = xx[np.arange(len(theta)), ix][good], yy[np.arange(len(theta)), ix][good]
        delta = min(P['shift_px'], P['shift_frac']*radius)
        fit = least_squares(lambda v: np.hypot(px-v[0], py-v[1])-v[2],
                            [x, y, np.median(radii)], loss='soft_l1', f_scale=1.,
                            bounds=([x-delta, y-delta, max(2., radius-2*width)],
                                    [x+delta, y+delta, radius+2*width]))
        x, y, radius = fit.x
        if not (x0 <= x < x1 and y0 <= y < y1):
            return None
        rms = np.sqrt(np.mean((np.hypot(px-x, py-y)-radius)**2))
        if rms > max(P['rms_px'], P['rms_frac']*radius):
            return None
    quality = coverage * hollow * np.sqrt(observed.mean())
    return (float(x), float(y), float(radius), float(quality), coverage,
            float(observed.mean()), float(rms))


def coordinate_groups(values, gap=RIM['group_gap_px']):
    """Cluster 1-D coordinates into groups separated by >gap; return group means."""
    values = np.sort(values)
    return np.array([g.mean() for g in np.split(values, np.flatnonzero(np.diff(values)>gap)+1)])


def frame_ring_candidates(img, radii, widths, frac=.7, nms=15, rim=RIM):
    """Best validated (radius, width) hypothesis for one frame.

    Returns (score, r, width, pts, Z, sm, bounds) or None. pts rows are
    (x, y, radius, quality, coverage, observed_arc, rms)."""
    bounds = image_support(img)
    if bounds is None:
        return None
    y0, y1, x0, x1 = bounds
    crop = np.asarray(img[y0:y1, x0:x1], float)
    lo, hi = np.percentile(crop, [1., 99.8])
    if hi <= lo:
        return None
    sm = gaussian_filter((np.asarray(img, float)-lo)/(hi-lo), 1.)
    observed = sm[y0:y1, x0:x1]
    best = None
    for width in widths:
        for r in radii:
            if r < 3.*width:
                continue                      # broad central blobs are not annuli
            response = conv_observed(observed, ring_kernel(r, width))
            Z = (response-np.median(response))/(response.std()+1e-12)
            # Loose proposal threshold; measured rim evidence is the decision.
            peaks = (Z == maximum_filter(Z, max(9, nms))) & (Z > max(1., .25*frac*Z.max()))
            ys, xs = np.nonzero(peaks)
            order = np.argsort(Z[ys, xs])[::-1][:36]
            accepted = []
            for j in order:
                ev = ring_evidence(sm, xs[j]+x0, ys[j]+y0, r, width, bounds, refine=True, rim=rim)
                if ev is not None:
                    accepted.append(ev)
            if len(accepted) < 4:
                continue
            # Rank whole-slice/same-radius hypotheses, not the first passing r.
            pts = np.asarray(accepted)
            cols = coordinate_groups(pts[:, 0], rim['group_gap_px'])
            rows = coordinate_groups(pts[:, 1], rim['group_gap_px'])
            if len(cols) < 2 or len(rows) < 2:
                continue
            score = len(pts)*float(np.median(pts[:, 3]))
            if best is None or score > best[0]:
                fullz = np.full(img.shape, np.nan)
                fullz[y0:y1, x0:x1] = Z
                best = score, r, width, pts, fullz, sm, bounds
    return best


def rim_radius(sm, x, y, radius, bounds, rim=RIM):
    """Follow the median observed radial profile even after rings overlap.

    This deliberately does not re-test darkness of the later interior: another
    ring can enter that interior while the original rim keeps expanding.
    Returns the later rim radius or None."""
    y0, y1, x0, x1 = bounds
    theta = np.linspace(0., 2*np.pi, rim['n_sectors'], endpoint=False)
    rr = np.arange(max(3., radius+rim['grow_window'][0]), radius+rim['grow_window'][1], .5)
    xx = x+np.cos(theta)[:, None]*rr
    yy = y+np.sin(theta)[:, None]*rr
    observed = ((xx >= x0) & (xx <= x1-1) & (yy >= y0) & (yy <= y1-1)).all(1)
    if observed.sum() < rim['min_sectors']:
        return None
    samples = map_coordinates(sm, [yy[observed], xx[observed]], order=1)
    profile = np.median(samples, axis=0)
    j = int(profile.argmax())
    if j == 0 or j == len(rr)-1:
        return None
    return float(rr[j])


def scan(img_stack, volts, radii=np.arange(8, 152, 4), ns=48, frac=.7,
         i0=None, nmin=4, nms=15, widths=(3., 6., 10., 14.), lookahead=4, rim=RIM):
    """Select a complete early hollow-ring frame using radius AND width banks.

    Centres come from actual rim evidence, including partially observed rings;
    no grid extrapolation or unvalidated 'best effort' detections are returned.
    Returns (i, radius, response, points, meta); failure ->
    (None, None, None, None, {}). See module docstring for the contract.

    Units are PIXELS: radii, widths, nms and the *_px entries of ``rim``
    (growth window, grouping gap, circle-fit bounds) are pixel-scale
    constants — retune for other resolutions via ``rim=dict(RIM, ...)``.
    ``ns`` is the exclusive last frame index, ``lookahead`` extends the
    search past the first validated frame."""
    img_stack, volts, radii, widths, start = check_scan_args(img_stack, volts, radii, widths, i0, ns, lookahead, nmin, nms, frac)
    best = None
    first_valid = None
    for i in range(start, min(ns, len(img_stack))):
        if first_valid is not None and i > first_valid+lookahead:
            break
        result = frame_ring_candidates(img_stack[i], radii, widths, frac, nms, rim)
        if result is None:
            continue
        score, r, width, pts, Z, sm, bounds = result
        refined = pts
        if len(refined) < nmin:
            continue
        # Follow the measured rims at the same centres, without reflecting
        # or inventing extra pixels. Static background rings do not expand.
        later = min(i+rim['grow_frames'], len(img_stack)-1)
        if len(img_stack) > 1 and later == i:
            continue
        if later > i:
            b2 = image_support(img_stack[later])
            if b2 is None:
                continue
            yy0, yy1, xx0, xx1 = b2
            lo, hi = np.percentile(img_stack[later, yy0:yy1, xx0:xx1], [1., 99.8])
            sm2 = gaussian_filter((img_stack[later].astype(float)-lo)/max(hi-lo, 1e-12), 1.)
            growth = []
            for p in refined:
                rr = rim_radius(sm2, *p[:3], b2, rim)
                growth.append(rr is not None and rr > p[2]+rim['grow_px'])
            refined = refined[np.asarray(growth)]
            if len(refined) < nmin:
                continue
        if first_valid is None:
            first_valid = i
        rank = (len(refined), float(np.median(refined[:, 3])))
        if best is None or rank > best[0]:
            best = rank, (i, r, Z, refined[:, [0, 1, 3]], dict(width=width,
                  fitted_radii=refined[:, 2].tolist(), coverage=refined[:, 4].tolist(),
                  observed_arc_fraction=refined[:, 5].tolist(),
                  circle_rms_px=refined[:, 6].tolist(),
                  support_bounds=list(bounds), score=score, growth_checked=later > i))
    return best[1] if best else (None, None, None, None, {})


def gpu_available():
    """True iff torch imports and sees a CUDA device (cheap probe, no allocation)."""
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def get_scan(backend='cpu', verbose=1):
    """Return the scan() function of a backend: 'cpu', 'gpu' or 'auto'.

    'gpu' fails loudly without torch+CUDA; 'auto' picks gpu when available
    and reports the choice (never a silent switch)."""
    if backend not in ('cpu', 'gpu', 'auto'):
        raise ValueError(f"backend must be 'cpu', 'gpu' or 'auto', got {backend!r}")
    if backend == 'auto':
        backend = 'gpu' if gpu_available() else 'cpu'
        if verbose:
            print(f'[ring_detect] backend=auto -> {backend}', flush=True)
    if backend == 'gpu':
        from .detect_torch import scan as scan_gpu
        return scan_gpu
    return scan


def detect_ring_sites(img_stack, volts, i0=None, backend='cpu', **scan_kwargs):
    """Thin adapter: -> (slice_idx, pts (n,2)) or (None, None)."""
    res = get_scan(backend)(img_stack, volts, i0=i0, **scan_kwargs)
    return (res[0], res[3][:, :2]) if res[0] is not None else (None, None)


def save_diagnostic(label, volts, imgs, result, out, note=None, stack_path=None):
    """Render the actual selected response; save auditable detection metadata.

    Writes ``out`` (PNG) and ``out.with_suffix('.json')``. ``label`` is a
    free-form record tag; ``note`` marks assumed (uncalibrated) bias labels."""
    import hashlib
    import json
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    i, r, Z, pts, meta = result
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    record = dict(label=label, detected=i is not None,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  stack_path=str(stack_path), bias_note=note)
    if i is None:
        record.update(slice=None, centres_px=[], metadata=meta)
        out.with_suffix('.json').write_text(json.dumps(record, indent=2)+'\n')
        print(f'{label}: no validated ring frame', flush=True)
        return record
    record.update(slice=int(i), voltage_label=float(volts[i]), kernel_radius_px=float(r),
                  centres_px=pts[:, :2].tolist(), quality=pts[:, 2].tolist(), metadata=meta)
    out.with_suffix('.json').write_text(json.dumps(record, indent=2)+'\n')
    y0, y1, x0, x1 = meta['support_bounds']
    lo, hi = np.percentile(imgs[i, y0:y1, x0:x1], [1, 99.8])
    fig, axs = plt.subplots(1, 3, figsize=(13, 5.5))
    for ax in (axs[0], axs[2]):
        ax.imshow(imgs[i], cmap='gray', vmin=lo, vmax=hi)
    axs[0].set_title('Measured image')
    axs[1].imshow(Z, cmap='inferno')
    axs[1].set_title(f'Actual response: r={r:g}, w={meta["width"]:g} px')
    axs[2].plot(pts[:, 0], pts[:, 1], 'r+', ms=10, mew=1.3)
    for j, (p, radius) in enumerate(zip(pts, meta['fitted_radii'])):
        axs[2].add_patch(Circle(p[:2], radius, fill=False, color='cyan', lw=.7))
        axs[2].text(p[0]+3, p[1]+3, str(j+1), color='yellow', fontsize=8)
    axs[2].add_patch(Rectangle((x0-.5, y0-.5), x1-x0, y1-y0,
                               fill=False, edgecolor='lime', lw=.7))
    axs[2].set_title(f'{len(pts)} measured centres; fitted rims')
    for ax in axs:
        ax.set_aspect('equal')
        ax.set_xlim(-.5, imgs.shape[2]-.5)
        ax.set_ylim(imgs.shape[1]-.5, -.5)
        ax.set_xlabel('x [pixel]')
    axs[0].set_ylabel('image y [pixel, downward]')
    fig.suptitle(f'{label}: slice {i}, {volts[i]:.3f} V' +
                 (' (ASSUMED bias labels)' if note else ''))
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f'{label}: slice {i}, {len(pts)} centres, r={r:g}, w={meta["width"]:g}; {out}', flush=True)
    return record


def plot_bank(radii=np.arange(10, 152, 8), sigma=8.0, out='ring_bank.png'):
    """Bank montage at NATIVE pixel scale: each kernel padded into the
    same-size cell, 1 kernel px = 1 montage px -> the ring width w is
    visually identical for every r0 (imshow-per-subplot rescales and
    fakes different widths)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ks = [ring_kernel(r, sigma) for r in radii]
    n = len(ks)
    nc = 6
    nr = int(np.ceil(n / nc))
    cs = max(k.shape[0] for k in ks)                    # cell side = biggest kernel
    pad = 6
    M = np.zeros((nr * (cs + pad), nc * (cs + pad)))
    for j, k in enumerate(ks):
        r0, c0 = (j // nc) * (cs + pad), (j % nc) * (cs + pad)
        m = (cs - k.shape[0]) // 2
        M[r0 + m:r0 + m + k.shape[0], c0 + m:c0 + m + k.shape[1]] = k
    vm = abs(M).max()
    fig, ax = plt.subplots(figsize=(13, 13 * M.shape[0] / M.shape[1] + 1))
    ax.imshow(M, cmap='RdBu_r', vmin=-vm, vmax=vm, interpolation='nearest')
    for j, (k, r) in enumerate(zip(ks, radii)):
        c0 = (j % nc) * (cs + pad) + cs / 2
        r0 = (j // nc) * (cs + pad) + 8
        ax.text(c0, r0, f'r={r}', ha='center', fontsize=8)
    ax.set_title(f'ring bank, NATIVE pixel scale: g(d-r0) = (1-u^2/w^2)exp(-u^2/2w^2), w={sigma}px for EVERY r0')
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f'saved {out}')


def main(argv=None, backend='cpu'):
    """CLI: python3 -m spammm.charge_rings.detect STACK [--i0 N] [--out P] [--backend cpu|gpu|auto]

    STACK is a dir of '<mV>mv.txt' maps or a multi-frame .tif (bias labels
    via --v0/--dv, marked assumed). --bank plots the kernel bank instead.
    ring_detect_torch's CLI is this one with backend='gpu'."""
    import argparse
    ap = argparse.ArgumentParser(description=main.__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stack', nargs='?', help='dir of <mV>mv.txt maps, or a .tif stack')
    ap.add_argument('--backend', default=backend, choices=('cpu', 'gpu', 'auto'))
    ap.add_argument('--bank', nargs='?', const='ring_bank.png', metavar='OUT.png',
                    help='plot kernel bank and exit')
    ap.add_argument('--i0', type=int, default=None, help='first slice to search')
    ap.add_argument('--ns', type=int, default=48, help='exclusive last slice to search')
    ap.add_argument('--widths', type=float, nargs='+', default=[3., 6., 10., 14.])
    ap.add_argument('--rmin', type=float, default=8.)
    ap.add_argument('--rmax', type=float, default=148.)
    ap.add_argument('--rstep', type=float, default=4.)
    ap.add_argument('--v0', type=float, default=None, help='.tif: first bias [V]')
    ap.add_argument('--dv', type=float, default=None, help='.tif: bias step [V/frame]')
    ap.add_argument('--label', default=None, help='record label (default: stack dir name)')
    ap.add_argument('--out', default='ring_detect.png')
    a = ap.parse_args(argv)
    if a.bank is not None:
        plot_bank(out=a.bank)
        return
    if not a.stack:
        ap.error('a stack path is required (or use --bank)')
    from .io import load_tif_stack, load_txt_stack
    note = None
    if a.stack.lower().endswith(('.tif', '.tiff')):
        volts, imgs = load_tif_stack(a.stack)
        if a.v0 is not None:
            volts = a.v0 + (a.dv or 0.) * np.arange(len(imgs))
            note = f'{a.v0}V + {(a.dv or 0.)*1e3:g}mV/slice program assumed'
    else:
        volts, imgs = load_txt_stack(a.stack)
    res = get_scan(a.backend)(imgs, volts, i0=a.i0, ns=a.ns, widths=a.widths,
                              radii=np.arange(a.rmin, a.rmax + .5 * a.rstep, a.rstep))
    save_diagnostic(a.label or Path(a.stack).name, volts, imgs, res, a.out,
                    note=note, stack_path=a.stack)


if __name__ == '__main__':
    main()
