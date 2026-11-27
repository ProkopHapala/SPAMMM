"""Generic vector-contact coupling fit from an explicit JSON configuration.

This is a thin public workflow wrapper around spammm.charge_rings.multibasis.
It contains no experiment data, names, seeds, or geometry. The caller supplies
all of those in the JSON file; relative data paths are resolved relative to
that file. Run:

    python3 -m spammm.charge_rings.example_vector_contacts config.json

Expected configuration schema (all lengths in angstrom except pixel fields):

{
  "stack_npz": "path/to/stack.npz",
  "image_key": "images",             # optional, default images
  "voltage_key": "volts",            # optional, default volts
  "output_dir": "vector_fit_out",   # optional
  "geometry": {
    "basis_A": [[x0,y0], ...],
    "cell_A": [[ax,ay], [bx,by]],
    "screen_transform_xy_to_image": [[1,0], [0,-1]],
    "origin_pixel": [ox,oy],
    "pixels_per_A": 6.0
  },
  "model": {
    "Vv": [v0,v1,...],
    "w": {"w01": 0.1, ...},
    "iso": {"h":..., "qzz":..., "R":..., "zV0":..., "zVd":...,
            "mirror":true, "plate":true},
    "s":0.0, "sy":0.0, "dx":0.0, "dy":0.0,
    "ell":1.0, "phi":0.0, "V0":0.0,
    "w_ties": {}
  },
  "inversion_ties": {"2,3": "01", "1,3": "02"},   # optional
  "pair_w": {"w01": 0.1, ...},                    # optional seed source
  "contact_seed": {"w01s": 0.1, ...},             # optional explicit seeds
  "pad_A": 3.0, "nS": 192, "zsign": -1.0,
  "plot": true
}

The output JSON contains fitted couplings, target counts, per-contact RMS,
seeds and provenance. contact_fit.png is the mandatory visual review artifact.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .io import load_npz_stack
from .multibasis import fit_vector_contacts
from .fit_review import contact_fit_figure


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        return x.item()
    return x


def parse_inversion_ties(d):
    """JSON {'2,3':'01'} -> {(2,3):'01'}; fail loudly on malformed keys."""
    out = {}
    for k, v in (d or {}).items():
        try:
            ij = tuple(int(s) for s in str(k).split(','))
        except ValueError as e:
            raise ValueError(f'inversion_ties key {k!r} must have the form "i,j"') from e
        if len(ij) != 2:
            raise ValueError(f'inversion_ties key {k!r} must have exactly two basis indices')
        out[ij] = str(v)
    return out


def validate_config(cfg):
    for key in ('stack_npz', 'geometry', 'model'):
        if key not in cfg:
            raise KeyError(f'configuration missing required key {key!r}')
    geo = cfg['geometry']
    for key in ('basis_A', 'cell_A', 'screen_transform_xy_to_image', 'origin_pixel', 'pixels_per_A'):
        if key not in geo:
            raise KeyError(f'geometry missing required key {key!r}')
    model = cfg['model']
    for key in ('Vv', 'w', 'iso', 's', 'sy', 'dx', 'dy', 'ell', 'phi', 'V0'):
        if key not in model:
            raise KeyError(f'model missing required key {key!r}')
    return geo, model


def run_config(config_path, no_plot=False, verbose=True):
    """Run the vector-contact fit described by config_path. Returns the result dict."""
    config_path = Path(config_path)
    cfg = json.loads(config_path.read_text())
    geo, model = validate_config(cfg)
    data_path = Path(cfg['stack_npz'])
    if not data_path.is_absolute():
        data_path = config_path.parent / data_path
    volts, imgs = load_npz_stack(data_path, cfg.get('image_key', 'images'), cfg.get('voltage_key', 'volts'))
    ties = parse_inversion_ties(cfg.get('inversion_ties'))
    seed = cfg.get('contact_seed')
    if seed is not None:
        seed = {str(k): float(v) for k, v in seed.items()}
    pair_w = cfg.get('pair_w')
    if pair_w is not None:
        pair_w = {str(k): float(v) for k, v in pair_w.items()}
    ppa = float(geo['pixels_per_A'])
    if verbose:
        print(f'loaded stack {imgs.shape}, {len(volts)} bias frames; ppa={ppa}', flush=True)
    res = fit_vector_contacts(imgs, volts, geo, model, ppa, pair_w=pair_w, seed=seed,
                              inversion_ties=ties, pad_A=float(cfg.get('pad_A', 3.)),
                              nS=int(cfg.get('nS', 192)), zsign=float(cfg.get('zsign', -1.)))
    outdir = Path(cfg.get('output_dir', 'vector_contact_fit'))
    if not outdir.is_absolute():
        outdir = config_path.parent / outdir
    outdir.mkdir(parents=True, exist_ok=True)
    spec_summary = [dict(id=c['id'], coupling=c['coupling'], shift=c['shift'],
                         length_A=c['length_A'], w_V=res['couplings'][c['coupling']],
                         n_targets=len(c['targets']), rms_px=c['rms_px'])
                    for c in res['specs']]
    doc = dict(schema='generic_vector_contact_fit_v1',
               config=str(config_path), stack_npz=str(data_path),
               geometry=geo, model=model, inversion_ties={f'{a},{b}': v for (a, b), v in ties.items()},
               seed=res['seed'], couplings_V=res['couplings'], reports=res['reports'],
               contacts=spec_summary,
               warning='Ridge-locking is an ICP-like local method. Inspect contact_fit.png; '
                       'a converged scalar fit is not proof of correct ridge assignment.')
    out_json = outdir / 'vector_contact_fit.json'
    out_json.write_text(json.dumps(_jsonable(doc), indent=2) + '\n')
    if verbose:
        print('fitted couplings [bias units]:', flush=True)
        for k in sorted(res['couplings']):
            r = res['reports'][k]
            print(f"  {k}: {res['couplings'][k]:.9f}   n={r['n']}   {r['status']}", flush=True)
        print(f'wrote {out_json}', flush=True)
    if cfg.get('plot', True) and not no_plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig = contact_fit_figure(res['specs'], model, ppa, title='vector-contact fit review')
        out_png = outdir / 'contact_fit.png'
        fig.savefig(out_png, dpi=150)
        plt.close(fig)
        if verbose:
            print(f'REVIEW: {out_png}', flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config', help='JSON configuration file')
    ap.add_argument('--no-plot', action='store_true', help='skip contact_fit.png')
    a = ap.parse_args(argv)
    run_config(a.config, no_plot=a.no_plot)


if __name__ == '__main__':
    main()
