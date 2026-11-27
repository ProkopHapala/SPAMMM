"""JSON-configured fixed-parameter PME experiment/simulation reproduction.

This is a thin public CLI around `spammm.charge_rings.pme_clusters`. It contains
no experiment data, names, paths, seeds, or fitted parameters. The caller supplies
a fitted parameter JSON and an aligned experimental npz bundle explicitly.

Run:

    python3 -m spammm.charge_rings.example_pme_reproduction config.json

Configuration schema (relative paths resolve against the config file):

{
  "parameters": "parameters.json",        # fitted vector-contact model
  "experiment_npz": "aligned_stack.npz",   # aligned images + contact-cut arrays
  "output_dir": "pme_reproduction",
  "temperature_K": null,                   # null => parameters.transport.temperature_K
  "vendor": "nvidia",
  "map_size": null,                        # null => native experiment pixels; use 64 or [64,64] for fast preview
  "cut_size": 96,
  "voltage_size": 64,
  "gmres_workspace_bytes": 268435456,
  "overlay_npz": null,                     # optional xy guide strokes/labels
  "reference_npz": null,                   # optional regression reference
  "parity_tolerance": 2e-5,
  "plot": true,
  "plot_only": false
}

Outputs: simulation.npz, run_metadata.json, maps.png, maps_bare.png, and
cuts_<first>_<last>.png. The experiment bundle must contain `images`, `Vs` (or
`volts`), `Vg` (or enough information to derive it through the parameter-file
voltage equation), and `<cut_id>_exp` plus `<cut_id>_t` arrays for every cut.
"""
import argparse

from .pme_clusters import run_reproduction_config


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config', help='JSON configuration file')
    ap.add_argument('--plot-only', action='store_true', help='render from an existing output_dir/simulation.npz')
    a = ap.parse_args(argv)
    run_reproduction_config(a.config, plot_only=True if a.plot_only else None)


if __name__ == '__main__':
    main()
