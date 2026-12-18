#!/usr/bin/env python3
"""L0 assertions for spammm.molrender — spec building, camera fit, script generation.

Render-launching smoke tests are marked `slow` (they start external binaries);
the fast default suite only checks data/script generation. Visual comparison of
actual renders is the job of tests/testplot_molrender.py (L2 human review).

Run: pytest tests/test_molrender.py -v
     pytest tests/test_molrender.py -v -m slow   # include real backend renders
"""
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from spammm import molrender as mr

XYZ_PTCDA = os.path.join(REPO, 'data', 'xyz', 'PTCDA.xyz')
OUT = os.path.join(REPO, 'debug', 'test_molrender')


def test_ptcda_spec_topology():
    spec = mr.load_xyz_molecule(XYZ_PTCDA)
    assert len(spec['atoms']) == 38
    assert len(spec['bonds']) == 44
    ndouble = sum(1 for b in spec['bonds'] if b['order'] >= 1.9)
    assert ndouble == 4, f'expected 4 carbonyl double bonds, got {ndouble}'
    cnt = {}
    for a in spec['atoms']:
        cnt[a['element']] = cnt.get(a['element'], 0) + 1
    assert cnt == {'C': 24, 'O': 6, 'H': 8}
    c = np.mean([a['position'] for a in spec['atoms']], axis=0)
    assert np.abs(c).max() < 1e-9, 'spec must be centered'


def test_order_heuristic():
    assert mr.order_heuristic('C', 'O', 1.23) == 2.0   # carbonyl
    assert mr.order_heuristic('C', 'O', 1.41) == 1.0   # anhydride single
    assert mr.order_heuristic('C', 'C', 1.42) == 1.0   # aromatic ring bond stays single
    assert mr.order_heuristic('C', 'C', 1.33) == 2.0   # true double
    assert mr.order_heuristic('C', 'H', 1.10) == 1.0


def test_explicit_bond_orders():
    apos = np.array([[0., 0., 0.], [1.23, 0., 0.], [-1.10, 0., 0.]])
    enames = ['C', 'O', 'H']
    bonds = np.array([[0, 1, 2.0], [0, 2, 1.0]])
    spec = mr.molecule_spec(apos, enames, bonds=bonds, infer_orders=False)
    assert spec['bonds'][0]['order'] == 2.0
    assert spec['bonds'][1]['order'] == 1.0


def test_camera_fit_angles():
    spec = mr.load_xyz_molecule(XYZ_PTCDA)
    for azim, elev in ((0, 0), (35, 30), (90, 10), (180, 60), (270, 89)):
        cam = mr.fit_camera(spec, azim=azim, elev=elev, width=800, height=600)
        assert cam['ortho_scale'] > 5.0
        assert np.isfinite(cam['eye']).all() if hasattr(np, 'isfinite') else True
        d = np.array(cam['eye'])
        assert abs(np.linalg.norm(d) - cam['dist']) < 1e-6
    c1 = mr.fit_camera(spec, azim=0, elev=90, width=800, height=600)
    assert c1['ortho_scale'] > 0
    # wider aspect -> larger required scale for same molecule (width-driven fit is min)
    cA = mr.fit_camera(spec, azim=35, elev=30, width=800, height=600)
    cB = mr.fit_camera(spec, azim=35, elev=30, width=800, height=300)
    assert cB['ortho_scale'] >= cA['ortho_scale'] - 1e-9


def test_blender_script_generation_compiles(tmp_path):
    spec = mr.load_xyz_molecule(XYZ_PTCDA)
    cam = mr.fit_camera(spec, width=400, height=300)
    cfg = mr.blender_cfg(spec, mr.default_style(), str(tmp_path / 'x.png'), 400, 300, 8, cam, 'CPU')
    spath = tmp_path / 'gen.py'
    mr.write_blender_script(spec, str(spath), cfg)
    src = spath.read_text()
    compile(src, 'gen', 'exec')
    assert 'RENDER_DONE' in src and 'is_shadow_catcher' in src


def test_sculta_script_generation(tmp_path):
    spec = mr.load_xyz_molecule(XYZ_PTCDA)
    spath = tmp_path / 'gen.sculta'
    mr.write_sculta_script(spec, str(spath))
    txt = spath.read_text()
    assert txt.count('atom_') >= 38
    assert 'tube(' in txt and 'sphere(' in txt


def test_baku_script_generation(tmp_path):
    spec = mr.load_xyz_molecule(XYZ_PTCDA)
    cam = mr.fit_camera(spec, width=400, height=300)
    cfg = mr.blender_cfg(spec, mr.default_style(), str(tmp_path / 'x.png'), 400, 300, 8, cam, 'CPU')
    spath = tmp_path / 'gen.js'
    mr.write_baku_script(spec, str(spath), cfg)
    txt = spath.read_text()
    assert 'await ba.session.reset' in txt and 'primitive_uv_sphere_add' in txt
    import json as _json
    line = txt.splitlines()[1]
    payload = line.split('=', 1)[1].strip().rstrip(';')
    _json.loads(payload)  # embedded DATA must be valid JSON


@pytest.mark.slow
def test_sculta_render_smoke():
    os.makedirs(OUT, exist_ok=True)
    spec = mr.load_xyz_molecule(XYZ_PTCDA)
    info = mr.render_molecule(spec=spec, out=os.path.join(OUT, 'ptcda_sculta.png'), backend='sculta', width=240, height=180, verbose=0)
    assert os.path.isfile(info['png']) and os.path.getsize(info['png']) > 1000


@pytest.mark.slow
def test_blender_render_smoke():
    os.makedirs(OUT, exist_ok=True)
    spec = mr.load_xyz_molecule(XYZ_PTCDA)
    info = mr.render_molecule(spec=spec, out=os.path.join(OUT, 'ptcda_blender.png'), backend='blender', width=240, height=180, samples=4, device='CPU', white=True, verbose=0)
    assert os.path.isfile(info['png']) and os.path.getsize(info['png']) > 1000
    assert os.path.isfile(info['white_png'])
