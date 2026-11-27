"""Arc-support & ridge-lock geometry primitives — fit layer, no matplotlib.

Compute half: exclusive arc support masks, ellipse normals, ridge locking
along contour normals (independent and arc-consistent), arc identity.
These are the scoring primitives of the ridge-lock objective
(fit_ridgelock.py) — importable with zero plotting dependencies.

Rendering half: small ax-level helpers (draw_fitted_arcs, draw_springs)
used by fit_review to draw only the scored arc segments (never whole
rings), the locked ridge targets and the residual springs. This is how a
fit is judged: short springs riding on white ridges.

Layout contract (see docs/VISUAL_STYLE.md):
    arcs    = contiguous runs of env_valid samples, coloured per env copy
    dots    = scored samples (env_valid & exclusive), same colour
    excl    = env_valid but within xgap of another copy (magenta, optional)
    green + = locked ridge target (measured on the image data)
    lime    = residual spring from model sample to its target

System-agnostic: no experiment paths, no fit-JSON knowledge.
"""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from .surface import env_valid, ellipse_M


def support_masks(rings, inside, nbrs, frame_wh, xgap=0., margin=5.,
                  excl_against=None):
    """Per-copy sample masks.

    rings   {ie: (nc,nth,2)}   model ring samples (e.g. ring_xy output)
    inside  {ie: (nc,nth,nc)}  same-env inside-flags (inside_xy/surface_inside)
    nbrs    dict from nbr_groups
    excl_against  {ie: iterable of je} or None -> which OTHER copies may
        exclude this copy's samples; default all. E.g. {1:[0]} keeps +wx
        samples that overlap +wy (useful while +wy arcs are not fitted).
    return  {ie: (valid, excl)} both (nc,nth) bool:
        valid = env_valid & inside frame margin & non-wrap angles  -> the
                physically real boundary arc of this copy (draw these!)
        excl  = valid & closer than xgap px to ANOTHER copy's VALID arc
                samples -> dropped from the score on BOTH competing copies
                (a copy can only claim a ridge where its arc is drawn;
                testing against the full ellipse wrongly annihilates
                near-degenerate copies, e.g. wy ~ a few mV)
    """
    W, H = frame_wh
    # trees built only over VALID (drawn) samples of each copy — see excl doc
    valids = {}
    for ie, pts in rings.items():
        valid = env_valid(inside[ie], ie, nbrs)
        valid &= (pts[..., 0] >= margin) & (pts[..., 0] <= W - margin - 1) \
               & (pts[..., 1] >= margin) & (pts[..., 1] <= H - margin - 1)
        valid[:, -1] = False                      # wrap-around sample
        valids[ie] = valid
    trees = {ie: cKDTree(np.nan_to_num(r[valids[ie]], nan=1e9))
             for ie, r in rings.items() if valids[ie].any()}
    out = {}
    for ie, pts in rings.items():
        valid = valids[ie]
        excl = np.zeros_like(valid)
        if xgap > 0.:
            against = (excl_against.get(ie) if excl_against is not None
                       else [je for je in rings if je != ie])
            for je in against:
                if je not in trees:
                    continue
                excl |= trees[je].query(np.nan_to_num(pts, nan=1e9)
                                        .reshape(-1, 2))[0].reshape(pts.shape[:2]) < xgap
        out[ie] = (valid, excl & valid)
    return out


def ellipse_normals(points, centers, ell, phi_deg):
    """Outward unit normals of the implicit ellipse at points (...,2).
    centers broadcastable to points.shape. ellipse_M already IS the
    implicit matrix G (point c: (p-c)^T G (p-c)=1); normal = G(p-c)."""
    G = ellipse_M(1., ell, np.deg2rad(phi_deg))
    n = np.einsum('ij,...j->...i', G, points - centers)
    nn = np.linalg.norm(n, axis=-1, keepdims=True)
    nn[nn < 1e-12] = 1.
    return n / nn


def lock_ridge_targets(points, normals, z, half=7., nscan=57):
    """Snap each sample to the ridge peak along its normal (spring target).

    Scans [-half,+half] px along `normals` in `z` (high-passed image),
    sub-pixel parabolic refine. Rejects peaks at the scan boundary and
    non-local maxima. Returns (targets (n,2), good (n,) bool)."""
    t = np.linspace(-half, half, nscan)
    xs = points[:, 0, None] + t[None, :] * normals[:, 0, None]
    ys = points[:, 1, None] + t[None, :] * normals[:, 1, None]
    prof = map_coordinates(z, [ys.ravel(), xs.ravel()], order=1,
                           mode='constant', cval=-5).reshape(len(points), nscan)
    j = prof.argmax(1)
    i0 = (nscan - 1) / 2
    a, b, c = prof[np.arange(len(points)), j - 1], prof[np.arange(len(points)), j], prof[np.arange(len(points)), np.minimum(j + 1, nscan - 1)]
    dn = a - 2 * b + c
    dj = np.where(dn < 0, .5 * (a - c) / dn, 0.)
    local_max = (b >= np.take_along_axis(prof, np.clip(j[:, None] + np.arange(-4, 5), 0, nscan - 1), 1).max(1)) & (b > np.median(prof, 1))
    interior = (j >= 1) & (j <= nscan - 2)
    good = interior & local_max
    targets = points + np.clip(t[j] + dj, -half, half)[:, None] * normals
    return targets, good


def arc_ids(scored):
    """Arc identity per scored sample of one site: (ii,kk) indices +
    a run label per contiguous run of angle indices (samples of the
    same ring split at support gaps -> distinct arcs must not mix)."""
    ii, kk = np.nonzero(scored)
    aid = np.zeros(len(ii), int)
    run = 0
    for s in np.unique(ii):
        m = np.flatnonzero(ii == s)
        ks = kk[m]
        groups = np.split(np.arange(len(ks)), np.flatnonzero(np.diff(ks) > 1) + 1)
        for j, g in enumerate(groups):
            aid[m[g]] = run + j
        run += len(groups)
    return ii, kk, aid


def lock_ridge_targets_arc(points, normals, z, aid, half=7., nscan=57,
                           corr=2.5, snr=2., amb=.7, med_win=7,
                           max_off=4.5, dedup=1.5):
    """Arc-consistent ridge locking (replaces independent argmax locking).

    Pass 1 per sample: nearest local max above an SNR floor along the
    normal (distance-decayed argmax would re-admit far mis-locks).
    Pass 2 per arc (samples sharing `aid`, i.e. one contiguous run on
    one ring): running-median offset along the arc, re-lock each sample
    within +-corr px of the predicted offset — adjacent samples cannot
    jump to a parallel ridge. Ambiguity veto: a second candidate
    >= amb*strength and >1.5 px away drops the sample instead of
    randomly picking a ridge. Returns (targets, good, strength)."""
    t = np.linspace(-half, half, nscan)
    xs = points[:, 0, None] + t[None, :] * normals[:, 0, None]
    ys = points[:, 1, None] + t[None, :] * normals[:, 1, None]
    prof = map_coordinates(z, [ys.ravel(), xs.ravel()], order=1,
                           mode='constant', cval=-5).reshape(len(points), nscan)
    noise = 1.4826 * np.median(np.abs(z - np.median(z))) + 1e-30
    floor = snr * noise
    i0 = (nscan - 1) / 2

    def local_maxima(row):
        m = (row >= np.maximum(np.roll(row, 1), np.roll(row, -1)))
        m[0] = m[-1] = False
        return np.flatnonzero(m & (row >= floor))

    def pick(row, lo, hi):
        """(scan index, strength) of best local max in index window."""
        c = local_maxima(row)
        c = c[(c >= lo) & (c <= hi)]
        if not len(c):
            return -1, 0.
        j = c[np.argmin(np.abs(c - i0))]
        alt = c[c != j]
        if len(alt) and np.max(row[alt]) >= amb * row[j] \
                and np.min(np.abs(alt - j)) * (2 * half / (nscan - 1)) > 1.5:
            return -1, row[j]                     # ambiguous -> veto
        return j, row[j]

    def refine(row, j):
        a, b, c = row[j - 1], row[j], row[j + 1]
        dn = a - 2 * b + c
        return .5 * (a - c) / dn if dn < 0 else 0.

    n = len(points)
    off = np.full(n, np.nan); str1 = np.zeros(n)
    for i in range(n):
        j, s = pick(prof[i], 1, nscan - 2)
        if j >= 0:
            off[i] = t[j] + refine(prof[i], j); str1[i] = s
        else:                                     # fallback: interior argmax
            j = int(np.argmax(prof[i]))
            if 1 <= j <= nscan - 2 and prof[i, j] >= floor:
                off[i] = t[j] + refine(prof[i], j); str1[i] = prof[i, j]

    good = np.zeros(n, bool); out_off = np.full(n, np.nan)
    strength = np.zeros(n)
    step = t[1] - t[0]
    ct = int(round(corr / step))
    for a_ in np.unique(aid):
        m = aid == a_
        o = off[m]
        fin = np.isfinite(o)
        if fin.sum() < 3:
            good[m] = fin; out_off[m] = o; strength[m] = str1[m]
            continue
        k = min(med_win, fin.sum() | 1)
        med = np.full(len(o), np.nan)
        fi = np.flatnonzero(fin)
        for q in range(len(o)):
            w = fi[np.abs(fi - q) <= k // 2]
            med[q] = np.median(o[w]) if len(w) else np.nan
        gi = np.flatnonzero(m)
        for ql, q in enumerate(gi):
            c0 = med[ql]
            if not np.isfinite(c0):
                continue
            j0 = int(round(i0 + c0 / step))
            j, s = pick(prof[q], max(1, j0 - ct), min(nscan - 2, j0 + ct))
            if j >= 0:
                good[q] = True; out_off[q] = t[j] + refine(prof[q], j)
                strength[q] = s

    good &= np.abs(out_off) <= max_off          # distant ridge = wrong arc

    # cross-arc one-to-one: two samples (esp. different arcs) landing on
    # the same ridge point -> keep the claim with the smaller offset
    if dedup > 0 and good.sum() > 1:
        tgt = points + np.nan_to_num(out_off)[:, None] * normals
        pairs = cKDTree(tgt[good]).query_pairs(dedup)
        gi = np.flatnonzero(good)
        drop = set()
        for a_, b_ in pairs:
            qa, qb = gi[a_], gi[b_]
            if qa in drop or qb in drop:
                continue
            drop.add(qa if abs(out_off[qa]) >= abs(out_off[qb]) else qb)
        if drop:
            good[list(drop)] = False

    targets = points + np.clip(np.nan_to_num(out_off), -half, half)[:, None] * normals
    return targets, good, strength


def draw_fitted_arcs(ax, rings, masks, colors, lw=1.6, ms=3., alpha=1.,
                     excl_color='magenta', excl_ms=2., show_excluded=True):
    """Draw ONLY the relevant arc segments — never whole rings.

    Solid arcs run through contiguous runs of env_valid samples (full
    lens — including zones later excluded from the score); dots mark the
    scored (exclusive) samples; excluded valid samples get small
    excl_color dots so the blind spots are visible."""
    for ie, pts in rings.items():
        if ie not in masks: continue
        valid, excl = masks[ie]
        scored = valid & ~excl
        col = colors[ie] if isinstance(colors, (list, tuple)) else colors.get(ie)
        for s in range(pts.shape[0]):
            ring = pts[s]
            for ksub, marker in ((np.nonzero(valid[s])[0], False),):
                for rseg in np.split(ksub, np.nonzero(np.diff(ksub) > 1)[0] + 1):
                    if len(rseg) >= 2:
                        ax.plot(ring[rseg, 0], ring[rseg, 1], color=col, lw=lw,
                                alpha=alpha)
            ks = np.nonzero(scored[s])[0]
            if len(ks):
                ax.plot(ring[ks, 0], ring[ks, 1], 'o', color=col, ms=ms,
                        mec='k', mew=.3, alpha=alpha)
            if show_excluded:
                ke = np.nonzero(excl[s])[0]
                if len(ke):
                    ax.plot(ring[ke, 0], ring[ke, 1], '.', color=excl_color,
                            ms=excl_ms, alpha=.6)


def draw_springs(ax, points, targets, ok=None, target_color='g',
                 spring_color='lime', ms=5., lw=.7, alpha=.8):
    """Residual springs: lime segment from each model sample to its locked
    data target; ms=0 draws only the springs (targets implicit at the
    segment ends on the data)."""
    if ok is None:
        ok = np.ones(len(points), bool)
    if ms > 0:
        ax.plot(targets[ok, 0], targets[ok, 1], target_color + '+', ms=ms, mew=1.)
    for p, t in zip(points[ok], targets[ok]):
        ax.plot([p[0], t[0]], [p[1], t[1]], color=spring_color, lw=lw,
                alpha=alpha)
