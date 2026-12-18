#!/usr/bin/env python3
"""Ball-and-stick molecule rendering demo — any molecule, any camera angle, three backends.

Shows the high-level use of spammm/molrender.py: load any XYZ (or pass arrays), pick a
camera angle (azim/elev in degrees), render a glossy plastic ball-and-stick PNG on a
seamless white background with soft path-traced shadows (blender/Cycles), plus fast
sculta previews and the baku agent-daemon backend.

Backends:
  - blender : final quality. Cycles GI + shadow-catcher floor, GPU (OPTIX) or CPU.
              Uses Blender 4.x (auto-detected; SPAMMM_BLENDER overrides). GPU needs
              Blender 4.x on this machine — Blender 5.x requires NVIDIA driver >= 580.
  - sculta  : ~50 ms rasterized preview for geometry/camera checks. No GI/shadows.
  - baku    : Baku daemon (embedded Blender 5.3), CPU Cycles on this machine.

Artifacts -> debug/testplot_molrender/   (REVIEW paths printed at the end)

Usage:
  python3 tests/testplot_molrender.py                     # PTCDA multi-angle + backend comparison
  python3 tests/testplot_molrender.py --xyz data/xyz/uracil.xyz --azim 60 --elev 20
  python3 tests/testplot_molrender.py --xyz data/xyz/PTCDA.xyz --width 1200 --height 900 --samples 64
  python3 tests/testplot_molrender.py --backends sculta   # fast preview only, no blender
"""
import argparse
import os
import sys
import time

sys.stdout.reconfigure(line_buffering=True)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from spammm import molrender as mr

OUT = os.path.join(REPO, 'debug', 'testplot_molrender')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--xyz', default=os.path.join(REPO, 'data', 'xyz', 'PTCDA.xyz'))
    ap.add_argument('--azim', type=float, default=35.0)
    ap.add_argument('--elev', type=float, default=30.0)
    ap.add_argument('--width', type=int, default=640)
    ap.add_argument('--height', type=int, default=480)
    ap.add_argument('--samples', type=int, default=32)
    ap.add_argument('--backends', default='blender,sculta,baku')
    ap.add_argument('--angles', default='', help='comma azim:elev list for a multi-angle series, e.g. 0:30,120:30,240:30; empty = single --azim/--elev')
    ap.add_argument('--device', default='GPU', help='blender device GPU|CPU (baku uses CPU on this machine)')
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    mol = os.path.splitext(os.path.basename(args.xyz))[0]
    spec = mr.load_xyz_molecule(args.xyz)
    print(f'[testplot_molrender] {mol}: {len(spec["atoms"])} atoms, {len(spec["bonds"])} bonds, span {spec["span"]} A', flush=True)

    views = [(args.azim, args.elev)]
    if args.angles:
        views = [tuple(float(x) for x in v.split(':')) for v in args.angles.split(',')]

    backends = [b.strip() for b in args.backends.split(',')]
    reviews = []
    for azim, elev in views:
        for be in backends:
            tag = f'{mol}_{be}_az{azim:g}_el{elev:g}'
            out = os.path.join(OUT, tag + '.png')
            dev = args.device if be == 'blender' else 'CPU'
            xkw = {'device': dev} if be in ('blender', 'baku') else {}
            t0 = time.time()
            try:
                info = mr.render_molecule(spec=spec, out=out, backend=be, azim=azim, elev=elev, width=args.width, height=args.height, samples=args.samples, white=True, verbose=0, **xkw)
            except (FileNotFoundError, RuntimeError) as ex:
                print(f'[testplot_molrender] {be} az{azim:g}/el{elev:g} FAILED: {ex}', flush=True)
                continue
            dt = time.time() - t0
            print(f'[testplot_molrender] {be:8s} az{azim:6g} el{elev:6g} -> {info["png"]}  ({dt:.2f} s)', flush=True)
            reviews.append(info.get('white_png', info['png']))

    print('\nREVIEW:', flush=True)
    for p in reviews:
        print(f'  REVIEW: {p}', flush=True)


if __name__ == '__main__':
    main()
