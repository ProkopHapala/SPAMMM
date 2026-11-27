"""Canonical guide-curve rendering (see docs/VISUAL_STYLE.md).

Reusable panel renderers for ring-surface fits — shared by all plotting
entry points so every figure gets the same conventions:

- cut panels show TILT-FOLLOWING bands (band_cut_tilted): the cut normal
  tracks the ring axis c(V) = site + d + s*u, so rings are sliced through
  their centres at every voltage; model curves drop the normal drift
  component (the cut plane tracks it), keeping only the along-cut part.
- env copies share ENV_COLS/ENV_LABELS across cut and xy panels; valid
  segments solid, continuations dashed at reduced alpha.
- markers: gray '+' static site, white 'x' paraboloid vertex c(V0),
  yellow '+' ring centre c(V) at the map bias, short yellow segment =
  drift direction; white dotted line on cut panels = tilted axis
  pos(V) = (c+d)·dv + (s·dv)·u through the vertex cusps.

Set `tilted=False` for the legacy fixed-position band.
"""
import numpy as np

from .surface import (ENV_COLS, ENV_LABELS, band_cut,
                                          band_cut_tilted, band_diag,
                                          band_diag_tilted, chord, chord_ellipse,
                                          contact_voltage, env_valid, hipass,
                                          inside_cut, inside_xy, radius_px,
                                          ring_xy, tilt_axis_normal, tilt_axis_P)

BRANCH_COLS = {-1: 'magenta', 1: 'gold'}           # -/+ arm trace dots
CUT_COLS = {'xV': 'cyan', 'yV': 'orange', 'd1': 'darkgreen', 'd2': 'darkgreen'}
CONTACT_ENV = {'xV': 1, 'yV': 2, 'd1': 4, 'd2': 4}  # env copy whose contact line is drawn


def line_pts(anchor, dv, W, H):
    """Endpoints of line anchor + t*dv clipped to the image rect."""
    ts = []
    for c, dc, lo, hi in ((anchor[0], dv[0], 0, W - 1), (anchor[1], dv[1], 0, H - 1)):
        if abs(dc) < 1e-9:
            ts.append((-1e9, 1e9)); continue
        t1, t2 = (lo - c) / dc, (hi - c) / dc
        ts.append((min(t1, t2), max(t1, t2)))
    return anchor + dv * max(t[0] for t in ts), anchor + dv * min(t[1] for t in ts)


def cut_band(imgs, volts, spec, d, off=0, hw=2, tilted=True):
    """(xs, raw band) for a cut spec: tilt-following for xV/yV when
    `tilted`, diagonal band for d1/d2 (always straight)."""
    kind = spec['kind']
    if kind == 'xV':
        xs = np.arange(imgs.shape[2])
        raw = (band_cut_tilted(imgs, tilt_axis_P('xV', spec['base'], off, d, volts), hw, 'xV')
               if tilted else band_cut(imgs, int(round(spec['anchor'][1])), hw, 'xV'))
    elif kind == 'yV':
        xs = np.arange(imgs.shape[1])
        raw = (band_cut_tilted(imgs, tilt_axis_P('yV', spec['base'], off, d, volts), hw, 'yV')
               if tilted else band_cut(imgs, int(round(spec['anchor'][0])), hw, 'yV'))
    else:
        if tilted:                                   # diagonal also follows the axis normal
            P = tilt_axis_normal(spec, off, d, volts)
            ks, raw = band_diag_tilted(imgs, P, spec['dv'], spec['nv'], hw)
            # band col k -> point nv*P + k*dv -> model s-coord k - anchor·dv
            xs = ks - float(spec['anchor'] @ spec['dv'])
        else:
            xs, raw = band_diag(imgs, spec['anchor'], spec['dv'], spec['nv'], hw)
    return xs, raw


def model_chord(spec, vv, env, centers, d, iso, ppa, family, dxy, tilted=True, sampling_d=None):
    """(mid, half) of the surface on the displayed cut. On a tilted xV/yV
    panel the cut plane follows the centre along nv, so only the
    along-cut drift component survives."""
    if tilted and spec['kind'] in ('xV', 'yV', 'd1', 'd2'):
        drift = np.array([d['s'], d['sy']])
        if sampling_d is None:
            drift = drift - (drift @ spec['nv']) * spec['nv']
            anchor = spec['anchor']
        else:
            # Fixed experimental tilted band; model drift remains free.
            ref = sampling_d
            sn = np.dot([ref['s'], ref['sy']], spec['nv'])
            normal = spec.get('n_base', spec['base'])+spec['off']+np.dot([ref['dx'],ref['dy']],spec['nv'])
            anchor = (spec['anchor'] + spec['nv']*(normal-spec['anchor']@spec['nv']
                      + sn*(d['V0']-ref['V0'])))
            drift = drift-sn*spec['nv']
        if family == 'multipole':
            from .surface import multipole_chord
            return multipole_chord(spec['dv'], anchor, vv, env, centers, d, iso, ppa, drift)
        return chord_ellipse(spec['dv'], anchor, vv - d['V0'],
                             radius_px(vv, env, d, iso, ppa, family),
                             centers, drift, dxy, d['ell'], d['phi'])
    return chord(spec['dv'], spec['anchor'], vv, env, centers, d, iso, ppa, family)


def draw_cut_panel(ax, imgs, volts, spec, centers, nbrs, d, iso, ppa, family,
                   shifts, env_on, pitch, dir_deg, off=0, lw=.6, alpha=.9,
                   dots=True, tilted=True, hw=2, band=None):
    """Canonical cut panel: hipass band + env guide curves + contact lines
    + tilted axis lines. Returns (contact, contact_w)."""
    kind = spec['kind']
    if band is None:
        xs, raw = cut_band(imgs, volts, spec, d, off=off, hw=hw, tilted=tilted)
    else:
        xs, volts, raw = band
    # xs are pixel distances: preserve the six-pixel filter width when a
    # direct simulation supplies more spatial samples than the image grid.
    hp = hipass(raw, sigma=6./abs(float(np.median(np.diff(xs)))))
    vv = np.linspace(volts[0], volts[-1], 601)
    dxy = np.array([d['dx'], d['dy']])
    lim = np.nanpercentile(abs(hp), 98)
    ax.imshow(hp, origin='lower', extent=[xs[0], xs[-1], volts[0], volts[-1]],
              aspect='auto', cmap='gray', vmin=-lim, vmax=lim)
    for ie, de in enumerate(shifts):
        if ie not in env_on:
            continue
        mid, half = model_chord(spec, vv, de, centers, d, iso, ppa, family, dxy, tilted)
        for sg in (-1, 1):
            segs = mid + sg * half
            if dots:
                ds = np.where(np.isfinite(segs[:, ::6]), segs[:, ::6], np.nan)
                ax.plot(ds.ravel(), np.tile(vv[::6], len(ds)), '.', ms=2, alpha=.6,
                        color=BRANCH_COLS[sg], zorder=6)
            segs[(segs < xs[0]) | (segs > xs[-1])] = np.nan
            valid = env_valid(inside_cut(segs, mid, half), ie, nbrs)
            V_ = np.c_[np.tile(vv, (len(mid), 1)), np.full(len(mid), np.nan)].ravel()
            ax.plot(np.c_[np.where(~valid, segs, np.nan), np.full(len(segs), np.nan)].ravel(), V_,
                    color=ENV_COLS[ie], lw=lw, ls='--', alpha=alpha * .55)
            ax.plot(np.c_[np.where(valid, segs, np.nan), np.full(len(segs), np.nan)].ravel(), V_,
                    color=ENV_COLS[ie], lw=lw, alpha=alpha,
                    label=ENV_LABELS[ie] if sg > 0 else None)
    contact = contact_voltage(family, d, iso, ppa, pitch, dir_deg)
    w_env = CONTACT_ENV[kind]
    contact_w = contact_voltage(family, dict(d, V0=d['V0'] + shifts[w_env]),
                                iso, ppa, pitch, dir_deg)
    ax.axhline(contact, color='yellow', ls=':', lw=.8)
    ax.axhline(contact_w, color=ENV_COLS[w_env], ls=':', lw=.8)
    s_vec = np.array([d['s'], d['sy']])
    for c in centers:                                # tilted paraboloid axis
        ax.plot(((c + dxy) @ spec['dv']) + (s_vec @ spec['dv']) * (vv - d['V0']), vv,
                ':', color='white', lw=.7, alpha=.85)
    ax.text(.02, .03, f'Vtouch {contact:.3f}   +W {contact_w:.3f}', transform=ax.transAxes,
            fontsize=7, color='yellow')
    ax.set_xlim(xs[0], xs[-1]); ax.set_ylim(volts[0], volts[-1])
    ax.set_ylabel('V [V]'); ax.legend(fontsize=6, loc='upper left', ncol=3)
    return contact, contact_w


def draw_xy_panel(ax, img, V, cen, nbrs_xy, d, iso, ppa, family, shifts,
                  env_on, dxy, specs=None, off=0, lw=.6, alpha=.9,
                  markers=True, tilted=True):
    """Canonical xy panel: env ring outlines + site/vertex/centre markers
    + drift segments + cut lines (at the tilted position for this V)."""
    lo, hi = np.percentile(img, [1, 99])
    ax.imshow(img, origin='upper', cmap='gray', vmin=lo, vmax=hi, aspect='equal')
    for ie, de in enumerate(shifts):
        if ie not in env_on:
            continue
        pts = ring_xy(V, de, cen, d, iso, ppa, family)
        from .surface import surface_inside
        valid = env_valid(surface_inside(pts, V, de, cen, d, iso, ppa, family), ie, nbrs_xy)
        pv = np.where(valid[:, :, None], pts, np.nan)
        ax.plot(np.c_[pts[:, :, 0], np.full(len(pts), np.nan)].ravel(),
                np.c_[pts[:, :, 1], np.full(len(pts), np.nan)].ravel(),
                color=ENV_COLS[ie], lw=lw, ls=':', alpha=alpha * .55)
        ax.plot(np.c_[pv[:, :, 0], np.full(len(pts), np.nan)].ravel(),
                np.c_[pv[:, :, 1], np.full(len(pts), np.nan)].ravel(),
                color=ENV_COLS[ie], lw=lw, alpha=alpha)
    H, W = img.shape
    for spec in (specs or []):                                   # cut lines at
        a2 = spec['anchor']                                      # this V's tilt
        if tilted:
            a2 = a2 + spec['nv'] * (tilt_axis_normal(spec, off, d, [V])[0]
                                    - spec['nv'] @ a2)
        p0, p1 = line_pts(a2, spec['dv'], W, H)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=CUT_COLS[spec['kind']],
                ls='--', lw=1.)
    if markers:
        cenV0 = cen + dxy                                        # vertex c(V0)
        cenV = cenV0 + (V - d['V0']) * np.array([d['s'], d['sy']])
        ax.scatter(cenV0[:, 0], cenV0[:, 1], marker='x', s=18, c='white', lw=.7)
        ax.scatter(cenV[:, 0], cenV[:, 1], marker='+', s=18, c='yellow', lw=.7)
        for p0_, p1_ in zip(cenV0, cenV):
            ax.plot([p0_[0], p1_[0]], [p0_[1], p1_[1]], 'y-', lw=.4, alpha=.5)
    ax.set_xlim(0, W - 1); ax.set_ylim(H - 1, 0)
