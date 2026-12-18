"""
molrender.py — High-quality ball-and-stick molecule rendering via external headless 3D engines.

Purpose: Render molecules as glossy plastic ball-and-stick models on a seamless white
background (soft path-traced shadows, global illumination) through headless Blender/Cycles,
with lightweight preview backends for Baku and Sculta. One high-level call takes any
molecule (XYZ file or arrays) and any camera angle and produces a publication-style PNG.

Key functionality:
  - load_xyz_molecule()  — XYZ -> centered atom/bond spec (bond inference via atomicUtils.findBondsNP)
  - molecule_spec()      — same from arrays (apos, enames); optional bond orders
  - fit_camera()         — azimuth/elevation -> eye/target + auto ortho_scale fit
  - render_molecule()    — high-level one-call render, backend='blender'|'baku'|'sculta'
  - write_*_script()     — generate self-contained backend scripts next to the output PNG
    (never /tmp — the .py/.js/.sculta sources stay with the image for reproducibility)

Backends:
  - 'blender' (quality, default): standalone Blender 4.x headless, Cycles path tracing,
    OPTIX/CUDA GPU or CPU, shadow-catcher floor composited on pure white. On this machine
    use Blender 4.5.1 (~/SW/blender-4.5.1-linux-x64) — Blender >= 5.x requires NVIDIA
    driver >= 580 which this machine (550.120) does not have. Binary search order:
    $SPAMMM_BLENDER, PATH, ~/SW/blender-*/blender (newest first).
  - 'baku' (agent workflow): Baku daemon (embedded Blender 5.3) driven by generated
    Psychoscript. Same scene/look, but GPU Cycles needs driver >= 580, so on this machine
    it runs CPU Cycles (~250-400 MB RSS daemon, slower). Good when a persistent .blend
    scene or MCP/agent workflow is wanted.
  - 'sculta' (fast preview): pure-Rust rasterized studio preview, ~ms, a few MB RAM.
    No GI/shadows/raytracing — use for quick geometry/camera checks, not final figures.

Caveats:
  - Bond orders are a simple length-ratio heuristic (order 2 if r < 0.92*(Rcov1+Rcov2));
    pass explicit orders (bonds shape (n,3)) for chemistry-critical figures.
  - Studio lighting positions/energies are scaled from the tuned PTCDA setup by
    (ortho_scale/13.8); extreme molecule sizes may need style tuning.
  - Molecule is recentered to its centroid internally; floor is a horizontal
    shadow-catcher plane just below the lowest atom.
  - Colors default to a glossy-plastic tuned palette for H/C/N/O and canonical
    elements.ELEMENT_DICT colors for everything else (override via style={'colors':...}).

Usage:
  from spammm import molrender
  molrender.render_molecule('data/xyz/PTCDA.xyz', out='debug/molrender/ptcda.png',
                            backend='blender', azim=35, elev=30, width=1200, height=900)
  # multiple angles of any molecule:
  for az in (0, 120, 240):
      molrender.render_molecule('data/xyz/uracil.xyz', out=f'debug/molrender/uracil_az{az}.png', azim=az)

Open issues:
  - Sculta tube() end caps and strictness for intersecting parts not yet validated on all molecules.
  - No perspective-camera auto-fit yet (ortho only); perspective possible via projection='persp' is NOT implemented.
"""

import json
import math
import os
import shutil
import subprocess
import sys

import numpy as np

from spammm import atomicUtils as au
from spammm import elements

# ---------------------------------------------------------------- data spec

def order_heuristic(e1, e2, r):
    """Guess bond order from length ratio r/(Rcov1+Rcov2); <0.92 -> double. Heuristic!"""
    rc = elements.ELEMENT_DICT[e1][elements.index_Rcov] + elements.ELEMENT_DICT[e2][elements.index_Rcov]
    return 2.0 if r < 0.92 * rc else 1.0


def molecule_spec(apos, enames, bonds=None, infer_orders=True, RvdwCut=1.2, center=True):
    """Build centered render spec dict from arrays. bonds: None|(n,2)|(n,3 with order)."""
    apos = np.asarray(apos, dtype=np.float64)
    enames = [str(e) for e in enames]
    if bonds is None:
        atypes = np.asarray([elements.ELEMENT_DICT[e][elements.index_Z] for e in enames], dtype=np.int32) - 1
        bonds, lengths = au.findBondsNP(apos, atypes, RvdwCut=RvdwCut)
        bonds = np.asarray(bonds, dtype=np.int32).reshape(-1, 2)
        orders = np.array([order_heuristic(enames[i], enames[j], r) for (i, j), r in zip(bonds, lengths)]) if infer_orders else np.ones(len(bonds))
    else:
        bonds = np.asarray(bonds)
        if bonds.ndim != 2 or bonds.shape[1] not in (2, 3):
            raise ValueError(f'bonds must be (n,2) or (n,3), got shape {bonds.shape}')
        if bonds.shape[1] == 3:
            orders = bonds[:, 2].astype(np.float64)
            bonds = bonds[:, :2].astype(np.int32)
        else:
            bonds = bonds.astype(np.int32)
            orders = np.ones(len(bonds))
    if center:
        apos = apos - apos.mean(axis=0)[None, :]
    atoms = [{'element': e, 'position': [float(x) for x in p]} for e, p in zip(enames, apos)]
    bnds = []
    for (i, j), o in zip(bonds, orders):
        pa, pb = apos[i], apos[j]
        bnds.append({'a': int(i), 'b': int(j), 'length': float(np.linalg.norm(pb - pa)), 'order': float(o)})
    return {'atoms': atoms, 'bonds': bnds, 'span': [float(x) for x in np.ptp(apos, axis=0)]}


def load_xyz_molecule(path, **kw):
    """Load XYZ file -> render spec (bond inference + order heuristic)."""
    apos, Zs, enames, qs, comment = au.load_xyz(path)
    spec = molecule_spec(apos, enames, **kw)
    spec['source'] = os.path.abspath(path)
    spec['comment'] = str(comment).strip()
    return spec

# ---------------------------------------------------------------- style

def hex_rgb(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def default_style():
    """Glossy-plastic ball-and-stick style. colors: element -> (r,g,b) 0..1 overrides."""
    colors = {}
    for e in elements.ELEMENT_DICT:
        colors[e] = hex_rgb(elements.ELEMENT_DICT[e][elements.index_color])
    colors.update({  # tuned glossy-plastic palette (approved on PTCDA render 2026-12-18)
        'C': (0.035, 0.045, 0.060),
        'O': (0.72, 0.018, 0.012),
        'H': (0.91, 0.90, 0.84),
        'N': (0.10, 0.20, 0.65),
    })
    return {
        'colors': colors,
        'ball_scale': 0.52,          # atom radius = Rcov * ball_scale
        'ball_scale_elem': {'H': 0.63},
        'bond_radius': 0.105,
        'double_rod_radius': 0.070,
        'double_rod_offset': 0.075,
        'roughness': 0.18,
        'coat': 0.55,
        'bond_color': (0.50, 0.53, 0.58),
        'floor': True,               # shadow-catcher floor + transparent world
        'world_strength': 0.20,
    }


def atom_radius(elem, style):
    sc = style.get('ball_scale_elem', {}).get(elem, style['ball_scale'])
    return elements.ELEMENT_DICT[elem][elements.index_Rcov] * sc

# ---------------------------------------------------------------- camera

def fit_camera(spec, azim=35.0, elev=30.0, width=800, height=600, margin=1.18, dist=None, ortho_scale=None):
    """azim/elev (deg) -> eye,target,ortho_scale auto-fitted to molecule extent + atom radii.

    azim: rotation about world z (0 = looking along +y toward origin from -y side);
    elev: elevation above xy plane. Orho auto-fit projects atoms onto camera right/up.
    """
    pos = np.array([a['position'] for a in spec['atoms']], dtype=np.float64)
    rmax = max(atom_radius(a['element'], default_style()) for a in spec['atoms'])
    az, el = math.radians(azim), math.radians(elev)
    d = np.array([math.cos(el) * math.sin(az), -math.cos(el) * math.cos(az), math.sin(el)])  # eye direction from center
    if dist is None:
        dist = 4.0 * max(np.ptp(pos, axis=0).max(), 5.0)
    eye = (d * dist).tolist()
    f = -d
    upw = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(f, upw)) > 0.99:
        upw = np.array([0.0, 1.0, 0.0])
    right = np.cross(f, upw); right /= np.linalg.norm(right)
    up = np.cross(right, f); up /= np.linalg.norm(up)
    if ortho_scale is None:
        hw = max(abs(np.dot(p, right)) for p in pos) + rmax
        hh = max(abs(np.dot(p, up)) for p in pos) + rmax
        aspect = width / height
        ortho_scale = max(2.0 * hw, 2.0 * hh * aspect) * margin
    return {'eye': eye, 'target': [0.0, 0.0, 0.0], 'up': up.tolist(), 'ortho_scale': float(ortho_scale), 'dist': float(dist)}


def floor_z(spec, style):
    return min(a['position'][2] - atom_radius(a['element'], style) for a in spec['atoms']) - 0.01

# ---------------------------------------------------------------- blender backend

def find_blender():
    cands = []
    env = os.environ.get('SPAMMM_BLENDER')
    if env:
        cands.append(env)
    w = shutil.which('blender')
    if w:
        cands.append(w)
    home = os.path.expanduser('~')
    import glob as _glob
    cands += sorted(_glob.glob(os.path.join(home, 'SW', 'blender-*-linux-x64', 'blender')), reverse=True)
    for c in cands:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError('no blender binary found; set SPAMMM_BLENDER or install Blender 4.x (5.x needs NVIDIA driver >= 580)')


_BLENDER_TEMPLATE = r'''
import json, math, os, sys, time
import bpy
from mathutils import Vector

DATA = json.loads(r###DATA###)
CFG = json.loads(r###CFG###)
OUT = CFG['out']; WIDTH = CFG['width']; HEIGHT = CFG['height']; SAMPLES = CFG['samples']

bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)

scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.render.resolution_x = WIDTH
scene.render.resolution_y = HEIGHT
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'
scene.render.film_transparent = True
scene.render.filepath = OUT
scene.view_settings.view_transform = 'Standard'
scene.view_settings.look = 'None'

prefs = bpy.context.preferences.addons['cycles'].preferences
if CFG['device'] == 'GPU':
    chosen = None
    for ctype in ('OPTIX', 'CUDA'):
        prefs.compute_device_type = ctype
        prefs.get_devices()
        gpu = [d for d in prefs.devices if d.type == ctype]
        if gpu:
            chosen = ctype
            break
    if chosen is None:
        raise RuntimeError('no CUDA/OPTIX GPU visible to Cycles; use device="CPU" (Blender 5.x needs NVIDIA driver >= 580)')
    for d in prefs.devices:
        d.use = (d.type == chosen)
    scene.cycles.device = 'GPU'
    print('Cycles GPU device type:', chosen, flush=True)
else:
    scene.cycles.device = 'CPU'
scene.cycles.samples = SAMPLES
scene.cycles.use_denoising = True
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.02
scene.cycles.max_bounces = 8
scene.cycles.diffuse_bounces = 4
scene.cycles.glossy_bounces = 4

def set_input(node, name, value):
    sock = node.inputs.get(name)
    if sock is not None:
        sock.default_value = value

def plastic(name, rgb, roughness, coat):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get('Principled BSDF')
    set_input(bsdf, 'Base Color', (rgb[0], rgb[1], rgb[2], 1.0))
    set_input(bsdf, 'Metallic', 0.0)
    set_input(bsdf, 'Roughness', roughness)
    set_input(bsdf, 'IOR', 1.48)
    set_input(bsdf, 'Specular IOR Level', 0.5)
    set_input(bsdf, 'Coat Weight', coat)
    set_input(bsdf, 'Coat Roughness', 0.10)
    return mat

sty = CFG['style']
mats = {}
for e in sorted({a['element'] for a in DATA['atoms']}):
    rgb = sty['colors'][e]
    mats[e] = plastic('mol_' + e, rgb, sty['roughness'], sty['coat'])
mat_b = plastic('mol_bond', sty['bond_color'], min(sty['roughness'] + 0.02, 1.0), sty['coat'] * 0.8)
mat_floor = plastic('mol_floor', (1.0, 1.0, 1.0), 0.58, 0.0)

def assign(ob, mat):
    ob.data.materials.append(mat)
    return ob

def sphere(name, pos, radius, mat, segments, rings):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segments, ring_count=rings, radius=radius, location=pos)
    ob = bpy.context.object
    ob.name = name
    assign(ob, mat)
    for poly in ob.data.polygons:
        poly.use_smooth = True
    return ob

def cylinder(name, a, b, radius, mat, vertices):
    direction = Vector(b) - Vector(a)
    length = direction.length
    mid = tuple((x + y) * 0.5 for x, y in zip(a, b))
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=length, end_fill_type='NGON', location=mid)
    ob = bpy.context.object
    ob.name = name
    ob.rotation_mode = 'QUATERNION'
    ob.rotation_quaternion = direction.to_track_quat('Z', 'Y')
    assign(ob, mat)
    for poly in ob.data.polygons:
        poly.use_smooth = True
    return ob

def bond_perp(pa, pb):
    dx, dy, dz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    dx, dy, dz = dx / length, dy / length, dz / length
    if abs(dz) < 0.9:
        nx, ny, nz = -dy, dx, 0.0
    else:
        nx, ny, nz = 0.0, -dz, dy
    nl = math.sqrt(nx * nx + ny * ny + nz * nz)
    return nx / nl, ny / nl, nz / nl

def bond(name, pa, pb, order):
    if order >= 1.9:
        nx, ny, nz = bond_perp(pa, pb)
        off = sty['double_rod_offset']
        cylinder(name + '_a', [pa[0] + nx * off, pa[1] + ny * off, pa[2] + nz * off], [pb[0] + nx * off, pb[1] + ny * off, pb[2] + nz * off], sty['double_rod_radius'], mat_b, 24)
        cylinder(name + '_b', [pa[0] - nx * off, pa[1] - ny * off, pa[2] - nz * off], [pb[0] - nx * off, pb[1] - ny * off, pb[2] - nz * off], sty['double_rod_radius'], mat_b, 24)
    else:
        cylinder(name, pa, pb, sty['bond_radius'], mat_b, 32)

for bi, bd in enumerate(DATA['bonds']):
    bond('bond_%03d' % bi, DATA['atoms'][bd['a']]['position'], DATA['atoms'][bd['b']]['position'], bd['order'])

for i, atom in enumerate(DATA['atoms']):
    e = atom['element']
    r = atom['radius']
    big = e != 'H'
    sphere('%s_%02d' % (e, i), atom['position'], r, mats[e], 48 if big else 32, 24 if big else 16)

if CFG['floor']:
    bpy.ops.mesh.primitive_plane_add(size=CFG['floor_size'], location=(0.0, 0.0, CFG['floor_z']))
    floor = bpy.context.object
    floor.name = 'Cycles shadow catcher floor'
    assign(floor, mat_floor)
    floor.is_shadow_catcher = True

def point_at(ob, target):
    ob.rotation_euler = (Vector(target) - ob.location).to_track_quat('-Z', 'Y').to_euler()

def area_light(name, location, energy, size, color):
    bpy.ops.object.light_add(type='AREA', location=location)
    ob = bpy.context.object
    ob.name = name
    ob.data.energy = energy
    ob.data.shape = 'DISK'
    ob.data.size = size
    ob.data.color = color
    point_at(ob, (0.0, 0.0, 0.0))
    return ob

ls = CFG['light_scale']
le = CFG['light_energy_scale']
area_light('Large softbox key', tuple(x * ls for x in (-4.5, -6.0, 11.0)), 700.0 * le, 5.0 * ls, (1.0, 0.93, 0.84))
area_light('Cool fill', tuple(x * ls for x in (5.5, -1.0, 7.0)), 150.0 * le, 4.0 * ls, (0.78, 0.88, 1.0))
area_light('Top rim', tuple(x * ls for x in (0.5, 5.0, 9.0)), 320.0 * le, 3.5 * ls, (1.0, 1.0, 1.0))

world = bpy.data.worlds.new('White studio world')
scene.world = world
world.use_nodes = True
world.node_tree.nodes['Background'].inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
world.node_tree.nodes['Background'].inputs['Strength'].default_value = CFG['world_strength']

camcfg = CFG['camera']
bpy.ops.object.camera_add(location=camcfg['eye'])
cam = bpy.context.object
cam.name = 'molrender ortho camera'
cam.data.type = 'ORTHO'
cam.data.ortho_scale = camcfg['ortho_scale']
point_at(cam, camcfg['target'])
scene.camera = cam

os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
t0 = time.time()
bpy.ops.render.render(write_still=True)
print('RENDER_DONE path=%s width=%d height=%d samples=%d elapsed_s=%.3f device=%s atoms=%d bonds=%d' % (OUT, WIDTH, HEIGHT, SAMPLES, time.time() - t0, scene.cycles.device, len(DATA['atoms']), len(DATA['bonds'])), flush=True)
'''


def _embed_spec(spec, style):
    """spec copy with per-atom radii baked in."""
    atoms = []
    for a in spec['atoms']:
        atoms.append({'element': a['element'], 'position': a['position'], 'radius': atom_radius(a['element'], style)})
    return {'atoms': atoms, 'bonds': spec['bonds']}


def blender_cfg(spec, style, out, width, height, samples, camera, device):
    cam = dict(camera)
    s = cam['ortho_scale'] / 13.8  # PTCDA-tuned reference size
    return {
        'out': os.path.abspath(out), 'width': int(width), 'height': int(height), 'samples': int(samples),
        'device': device, 'style': style, 'camera': cam,
        'floor': bool(style.get('floor', True)), 'floor_z': floor_z(spec, style),
        'floor_size': max(10.0 * cam['ortho_scale'], 40.0),
        'world_strength': style.get('world_strength', 0.2),
        'light_scale': s, 'light_energy_scale': s * s,
    }


def write_blender_script(spec, path, cfg):
    data = _embed_spec(spec, cfg['style'])
    src = _BLENDER_TEMPLATE.replace('r###DATA###', 'r\'\'\'' + json.dumps(data) + '\'\'\'').replace('r###CFG###', 'r\'\'\'' + json.dumps(cfg) + '\'\'\'')
    with open(path, 'w') as f:
        f.write(src)
    return path


def render_blender(spec, out, width=800, height=600, samples=64, camera=None, device='GPU', style=None, blender=None, keep_script=True, verbose=1):
    """Render spec through headless Blender Cycles -> RGBA PNG with transparent shadow-catcher bg."""
    style = style or default_style()
    camera = camera or fit_camera(spec, width=width, height=height)
    blender = blender or find_blender()
    out = os.path.abspath(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cfg = blender_cfg(spec, style, out, width, height, samples, camera, device)
    spath = os.path.splitext(out)[0] + '_blender.py'
    write_blender_script(spec, spath, cfg)
    cmd = [blender, '-b', '--python', spath]
    if verbose:
        print(f'[molrender] blender: {blender}', flush=True)
        print(f'[molrender] script:  {spath}', flush=True)
        print(f'[molrender] running: {" ".join(cmd)}', flush=True)
    t0 = __import__('time').time()
    res = subprocess.run(cmd, capture_output=True, text=True)
    if verbose:
        print(res.stdout, flush=True)
    if res.returncode != 0 or not os.path.isfile(out):
        print(res.stderr, file=sys.stderr, flush=True)
        raise RuntimeError(f'blender render failed (rc={res.returncode}); script kept at {spath}')
    if verbose:
        print(f'[molrender] wrote {out} in {__import__("time").time() - t0:.2f} s', flush=True)
    return {'png': out, 'script': spath, 'backend': 'blender', 'device': device}


def composite_on_white(rgba_path, out_path=None):
    """Alpha-composite a transparent RGBA render onto pure white (shadow-catcher output)."""
    from PIL import Image
    out_path = out_path or os.path.splitext(rgba_path)[0] + '_white.png'
    im = Image.open(rgba_path)
    if im.mode != 'RGBA':
        raise RuntimeError(f'{rgba_path} is not RGBA (mode {im.mode})')
    a = np.asarray(im).astype(np.float32) / 255.0
    rgb = a[:, :, :3] * a[:, :, 3:4] + (1.0 - a[:, :, 3:4])
    Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8), 'RGB').save(out_path)
    return out_path

# ---------------------------------------------------------------- sculta backend

def write_sculta_script(spec, path, style=None):
    """Write Sculta-pipe script: one named part per atom (sphere) / bond (tube). Render with --scene."""
    style = style or default_style()
    lines = ['# generated by spammm.molrender — ball-and-stick molecule', '']
    for bi, bd in enumerate(spec['bonds']):
        pa = spec['atoms'][bd['a']]['position']
        pb = spec['atoms'][bd['b']]['position']
        fmt = lambda p: '({:.5f},{:.5f},{:.5f})'.format(*p)
        br = style['bond_radius']
        c = style['bond_color']
        if bd['order'] >= 1.9:
            d = np.array(pb) - np.array(pa)
            d = d / np.linalg.norm(d)
            ref = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            n = np.cross(d, ref); n /= np.linalg.norm(n)
            off = style['double_rod_offset']
            rr = style['double_rod_radius']
            for si, sgn in (('a', 1.0), ('b', -1.0)):
                p0 = (np.array(pa) + n * off * sgn).tolist()
                p1 = (np.array(pb) + n * off * sgn).tolist()
                lines.append('bond_{:03d}{} = tube([{},{}], r={:.4f}) | mat("bond", color=({:.3f},{:.3f},{:.3f}), metallic=0, roughness=0.25)'.format(bi, si, fmt(p0), fmt(p1), rr, *c))
        else:
            lines.append('bond_{:03d} = tube([{},{}], r={:.4f}) | mat("bond", color=({:.3f},{:.3f},{:.3f}), metallic=0, roughness=0.25)'.format(bi, fmt(pa), fmt(pb), br, *c))
    for i, a in enumerate(spec['atoms']):
        r = atom_radius(a['element'], style)
        c = style['colors'][a['element']]
        fmt = '({:.5f},{:.5f},{:.5f})'.format(*a['position'])
        lines.append('atom_{:03d} = sphere({:.4f}, segs=32, at={}) | mat("{e}", color=({:.3f},{:.3f},{:.3f}), metallic=0, roughness=0.2)'.format(i, r, fmt, *c, e=a['element']))
    lines.append('')
    with open(path, 'w') as f:
        f.write('\n'.join(lines))
    return path


def write_sculta_camera(camera, path, width, height):
    cam = {
        'eye': camera['eye'], 'target': camera['target'], 'up': camera['up'],
        'width': int(width), 'height': int(height),
        'ortho_height': camera['ortho_scale'] * height / width,
    }
    with open(path, 'w') as f:
        json.dump(cam, f, indent=2)
    return path


def render_sculta(spec, out, width=800, height=600, samples=None, camera=None, style=None, sculta=None, verbose=1):
    """Fast rasterized studio preview through sculta (no GI/shadows — geometry/camera check only)."""
    style = style or default_style()
    camera = camera or fit_camera(spec, width=width, height=height)
    sculta = sculta or shutil.which('sculta')
    if not sculta:
        raise FileNotFoundError('sculta binary not found in PATH')
    out = os.path.abspath(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    base = os.path.splitext(out)[0]
    spath = base + '_sculta.sculta'
    cpath = base + '_sculta_camera.json'
    write_sculta_script(spec, spath, style)
    write_sculta_camera(camera, cpath, width, height)
    cmd = [sculta, 'render', '--scene', '--camera', cpath, '--out', out, spath]
    if verbose:
        print(f'[molrender] running: {" ".join(cmd)}', flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if verbose:
        print(res.stdout, flush=True)
    if res.returncode != 0 or not os.path.isfile(out):
        print(res.stderr, file=sys.stderr, flush=True)
        raise RuntimeError(f'sculta render failed (rc={res.returncode}); script kept at {spath}')
    return {'png': out, 'script': spath, 'camera': cpath, 'backend': 'sculta'}

# ---------------------------------------------------------------- baku backend

_BAKU_TEMPLATE = r'''
const DATA = ###DATA###;
const CFG = ###CFG###;

await ba.session.reset({width: CFG.width, height: CFG.height, fps: 24, samples: 4});

function set_input(node, name, value) {
  const sock = node.inputs.get(name);
  if (sock !== null) sock.default_value = value;
}
function plastic(name, rgb, roughness, coat) {
  const mat = D.materials.new(name);
  mat.use_nodes = true;
  const bsdf = mat.node_tree.nodes.get('Principled BSDF');
  set_input(bsdf, 'Base Color', [rgb[0], rgb[1], rgb[2], 1.0]);
  set_input(bsdf, 'Metallic', 0.0);
  set_input(bsdf, 'Roughness', roughness);
  set_input(bsdf, 'IOR', 1.48);
  set_input(bsdf, 'Specular IOR Level', 0.5);
  set_input(bsdf, 'Coat Weight', coat);
  set_input(bsdf, 'Coat Roughness', 0.10);
  return mat;
}
const sty = CFG.style;
const mats = {};
for (const e of Object.keys(sty.colors_used)) {
  mats[e] = plastic('mol_' + e, sty.colors_used[e], sty.roughness, sty.coat);
}
const matB = plastic('mol_bond', sty.bond_color, Math.min(sty.roughness + 0.02, 1.0), sty.coat * 0.8);
const matFloor = plastic('mol_floor', [1.0, 1.0, 1.0], 0.58, 0.0);

function assign(ob, mat) { ob.data.materials.append(mat); return ob; }
function sphere(name, pos, radius, mat, segments, rings) {
  bpy.ops.mesh.primitive_uv_sphere_add({segments: segments, ring_count: rings, radius: radius, location: pos});
  const ob = C.object;
  ob.name = name;
  assign(ob, mat);
  ob.data.shade_smooth();
  return ob;
}
function cylinder(name, a, b, radius, mat, vertices) {
  const d = Vector(b).sub(Vector(a));
  const mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5];
  bpy.ops.mesh.primitive_cylinder_add({vertices: vertices, radius: radius, depth: d.length, end_fill_type: 'NGON', location: mid});
  const ob = C.object;
  ob.name = name;
  ob.rotation_mode = 'QUATERNION';
  ob.rotation_quaternion = d.to_track_quat('Z', 'Y');
  assign(ob, mat);
  ob.data.shade_smooth();
  return ob;
}
function bondPerp(pa, pb) {
  let dx = pb[0] - pa[0], dy = pb[1] - pa[1], dz = pb[2] - pa[2];
  const len = Math.sqrt(dx * dx + dy * dy + dz * dz);
  dx /= len; dy /= len; dz /= len;
  let nx, ny, nz;
  if (Math.abs(dz) < 0.9) { nx = -dy; ny = dx; nz = 0.0; } else { nx = 0.0; ny = -dz; nz = dy; }
  const nl = Math.sqrt(nx * nx + ny * ny + nz * nz);
  return [nx / nl, ny / nl, nz / nl];
}
function bond(name, pa, pb, order) {
  if (order >= 1.9) {
    const n = bondPerp(pa, pb);
    const off = sty.double_rod_offset;
    const rr = sty.double_rod_radius;
    cylinder(name + '_a', [pa[0] + n[0] * off, pa[1] + n[1] * off, pa[2] + n[2] * off], [pb[0] + n[0] * off, pb[1] + n[1] * off, pb[2] + n[2] * off], rr, matB, 20);
    cylinder(name + '_b', [pa[0] - n[0] * off, pa[1] - n[1] * off, pa[2] - n[2] * off], [pb[0] - n[0] * off, pb[1] - n[1] * off, pb[2] - n[2] * off], rr, matB, 20);
  } else {
    cylinder(name, pa, pb, sty.bond_radius, matB, 24);
  }
}
for (let bi = 0; bi < DATA.bonds.length; bi++) {
  const bd = DATA.bonds[bi];
  bond('bond_' + bi, DATA.atoms[bd.a].position, DATA.atoms[bd.b].position, bd.order);
}
for (let i = 0; i < DATA.atoms.length; i++) {
  const a = DATA.atoms[i];
  const big = a.element !== 'H';
  sphere(a.element + '_' + i, a.position, a.radius, mats[a.element], big ? 40 : 28, big ? 20 : 14);
}

if (CFG.floor) {
  bpy.ops.mesh.primitive_plane_add({size: CFG.floor_size, location: [0.0, 0.0, CFG.floor_z]});
  const floor = C.object;
  floor.name = 'Cycles shadow catcher floor';
  assign(floor, matFloor);
  floor.is_shadow_catcher = true;
}
function point_at(ob, target) {
  ob.rotation_euler = Vector(target).sub(ob.location).to_track_quat('-Z', 'Y').to_euler();
}
function area_light(name, location, energy, size, color) {
  bpy.ops.object.light_add({type: 'AREA', location: location});
  const ob = C.object;
  ob.name = name;
  ob.data.energy = energy;
  ob.data.shape = 'DISK';
  ob.data.size = size;
  ob.data.color = color;
  point_at(ob, [0.0, 0.0, 0.0]);
  return ob;
}
const ls = CFG.light_scale, le = CFG.light_energy_scale;
area_light('Large softbox key', [-4.5 * ls, -6.0 * ls, 11.0 * ls], 700.0 * le, 5.0 * ls, [1.0, 0.93, 0.84]);
area_light('Cool fill', [5.5 * ls, -1.0 * ls, 7.0 * ls], 150.0 * le, 4.0 * ls, [0.78, 0.88, 1.0]);
area_light('Top rim', [0.5 * ls, 5.0 * ls, 9.0 * ls], 320.0 * le, 3.5 * ls, [1.0, 1.0, 1.0]);

const world = D.worlds.new('White studio world');
C.scene.world = world;
world.use_nodes = true;
world.node_tree.nodes.get('Background').inputs.get('Color').default_value = [1.0, 1.0, 1.0, 1.0];
world.node_tree.nodes.get('Background').inputs.get('Strength').default_value = CFG.world_strength;

bpy.ops.object.camera_add({location: CFG.camera.eye});
const cam = C.object;
cam.name = 'molrender ortho camera';
cam.data.type = 'ORTHO';
cam.data.ortho_scale = CFG.camera.ortho_scale;
point_at(cam, CFG.camera.target);
C.scene.camera = cam;

C.scene.render.film_transparent = true;
C.scene.view_settings.view_transform = 'Standard';
C.scene.view_settings.look = 'None';
C.scene.cycles.use_denoising = true;
C.scene.cycles.use_adaptive_sampling = true;
C.scene.cycles.adaptive_threshold = 0.02;
C.scene.cycles.max_bounces = 8;
C.scene.cycles.diffuse_bounces = 4;
C.scene.cycles.glossy_bounces = 4;

const still = await ba.render.frame({
  path: CFG.out,
  preset: 'scene',
  engine: 'CYCLES',
  device: CFG.device,
  width: CFG.width,
  height: CFG.height,
  samples: CFG.samples,
  attach: 'none',
  camera: cam.name
});
return {render: still.path, width: still.width, height: still.height, samples: still.samples, render_ms: still.render_ms, device: still.device, atoms: DATA.atoms.length, bonds: DATA.bonds.length};
'''


def write_baku_script(spec, path, cfg):
    data = _embed_spec(spec, cfg['style'])
    cfg = dict(cfg)
    sty = dict(cfg['style'])
    sty['colors_used'] = {e: sty['colors'][e] for e in sorted({a['element'] for a in spec['atoms']})}
    sty.pop('colors', None)
    cfg['style'] = sty
    src = _BAKU_TEMPLATE.replace('###DATA###', json.dumps(data)).replace('###CFG###', json.dumps(cfg))
    with open(path, 'w') as f:
        f.write(src)
    return path


def render_baku(spec, out, width=800, height=600, samples=32, camera=None, device='CPU', style=None, ba=None, session=None, verbose=1):
    """Render spec through Baku daemon (Psychoscript, embedded Blender 5.3).

    Note: GPU Cycles in Blender >= 5.x requires NVIDIA driver >= 580; on machines with
    older drivers use device='CPU' (default) or the 'blender' backend with Blender 4.x.
    """
    style = style or default_style()
    camera = camera or fit_camera(spec, width=width, height=height)
    ba = ba or shutil.which('ba')
    if not ba:
        raise FileNotFoundError('baku `ba` binary not found in PATH')
    out = os.path.abspath(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cfg = blender_cfg(spec, style, out, width, height, samples, camera, device)
    spath = os.path.splitext(out)[0] + '_baku.js'
    write_baku_script(spec, spath, cfg)
    session = session or f'spammm-molrender-{os.getpid()}'
    root = os.path.dirname(out)
    cmd = [ba, '--session', session, 'script', '--root', root, spath]
    if verbose:
        print(f'[molrender] running: {" ".join(cmd)}', flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if verbose:
        print(res.stdout, flush=True)
    shut = subprocess.run([ba, '--session', session, 'session.shutdown'], capture_output=True, text=True)
    if verbose and shut.stdout.strip():
        print(shut.stdout, flush=True)
    if res.returncode != 0 or not os.path.isfile(out):
        print(res.stderr, file=sys.stderr, flush=True)
        raise RuntimeError(f'baku render failed (rc={res.returncode}); script kept at {spath}')
    return {'png': out, 'script': spath, 'backend': 'baku', 'device': device, 'session': session}

# ---------------------------------------------------------------- high level

_BACKENDS = {'blender': render_blender, 'sculta': render_sculta, 'baku': render_baku}


def render_molecule(xyz=None, apos=None, enames=None, bonds=None, out='molecule.png', backend='blender', azim=35.0, elev=30.0, ortho_scale=None, width=800, height=600, samples=64, style=None, spec=None, white=False, margin=1.18, verbose=1, **kw):
    """One-call ball-and-stick render of any molecule from any camera angle.

    Args:
        xyz: path to XYZ file (or pass apos+enames arrays, or a ready spec dict)
        bonds: None (infer via findBondsNP) | (n,2) indices | (n,3) with bond order column
        backend: 'blender' (Cycles GI+shadows, default) | 'sculta' (fast preview) | 'baku' (agent daemon)
        azim, elev: camera angles in degrees about the molecule centroid
        ortho_scale: explicit ortho width in Angstrom; None = auto-fit with `margin`
        white: also write '<out>_white.png' composited on pure white (blender/baku RGBA)
        kw: backend extras — device='GPU'/'CPU', blender=..., sculta=..., ba=...
    Returns: dict with png/script paths and backend info.
    """
    if spec is None:
        if xyz is not None:
            spec = load_xyz_molecule(xyz, bonds=bonds)
        elif apos is not None and enames is not None:
            spec = molecule_spec(apos, enames, bonds=bonds)
        else:
            raise ValueError('pass xyz=..., or apos=+enames=, or spec=...')
    style = style or default_style()
    camera = fit_camera(spec, azim=azim, elev=elev, width=width, height=height, ortho_scale=ortho_scale, margin=margin)
    fn = _BACKENDS.get(backend)
    if fn is None:
        raise ValueError(f'unknown backend {backend!r}; choose from {sorted(_BACKENDS)}')
    info = fn(spec, out, width=width, height=height, samples=samples, camera=camera, style=style, verbose=verbose, **kw)
    if white and backend in ('blender', 'baku'):
        info['white_png'] = composite_on_white(info['png'])
    return info
