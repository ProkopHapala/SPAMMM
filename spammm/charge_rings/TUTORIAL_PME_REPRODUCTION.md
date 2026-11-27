# Fixed-parameter PME reproduction tutorial

This tutorial shows how to reproduce experiment-vs-simulation charging-ring
images from an already fitted vector-contact model using **only public SPAMMM
code**. No private fitting repository is imported.

The inputs are experiment-specific and must be supplied as an external bundle.
SPAMMM provides the deterministic simulator, comparison renderer, schema
validation, and regression machinery.

This is the final validation stage, not the fitting stage. For fitting the
model itself, read `TUTORIAL_VECTOR_FIT.md` first.

---

## 1. What the reproduction does

At every tip position the engine:

1. evaluates the fitted radial/elliptic tip gate at lattice sites;
2. selects the eight electrostatically most relevant sites;
3. constructs their vector-contact interaction matrix `Wij`;
4. solves the stationary 8-site Pauli master equation with `PauliSolverCL8`;
5. finite-differences current to obtain `dI/dV`;
6. renders experimental and simulated xy maps and contact cuts side by side.

This is an **independent finite-cluster approximation**. Sites outside the
active eight-site cluster are treated as unoccupied. The metadata file reports:

- `max_omitted_hole_bound` — largest thermal hole probability omitted outside
  the active cluster;
- `max_missing_interaction_bound_eV` — largest omitted interaction shift bound;
- `min_probability` and `max_normalization_error` — stationary-solve sanity
  diagnostics.

Always inspect these numbers. The reproduction is not a proof that the
finite-cluster approximation is physically sufficient.

---

## 2. Required external bundle

A complete bundle contains at least:

```text
my_bundle/
  parameters.json
  aligned_stack.npz
  reproduction_config.json
```

Optionally it may contain:

```text
  guide_strokes.npz       # xy overlay strokes/labels, graphical only
  reference_simulation.npz # regression reference
```

These files are inputs. They are not part of SPAMMM.

### 2.1 `aligned_stack.npz`

Required keys:

```python
images   # (nV,H,W) experimental xy frames
Vs       # (nV,) sample bias of each xy frame
Vg       # (nV,) corresponding gate voltage
```

`volts` is accepted as an alias for `Vs`. If `Vg` is absent, it is derived as:

```text
Vg = alpha*(-Vs) + offset
```

using `parameters.json -> voltage`.

For every cut with `id` in `parameters.json -> cuts`, the npz must also contain:

```python
<cut_id>_exp   # experimental band, normally (nV,nT)
<cut_id>_t     # contact coordinate samples, shape (nT,)
```

The renderer is deliberately strict: missing cut arrays are errors, not silent
blank panels.

### 2.2 `parameters.json`

The schema is `standalone_spatial_contacts_v1`-like. Required sections:

```python
electrostatics = dict(h=..., qzz=..., R=..., zV0=..., zVd=..., mirror=..., plate=...)
shape          = dict(s=..., sy=..., dx=..., dy=..., ell=..., phi=..., V0=...)
geometry       = dict(basis_scan=..., cell_scan=..., pixels_per_scan_unit=...)
reference_onsite_eV = [...]
couplings_eV   = {'w01s': ..., ...}
contacts       = [dict(id=..., i=..., j=..., shift=..., coupling=...), ...]
voltage        = dict(alpha=..., offset=...)
transport      = dict(temperature_K=..., finite_difference_halfstep_V=...)
kernel         = dict(cpp=[...], coefficients=[... 10 entries ...], order=2)
solver         = dict(active_sites=8, pool_cell_range=[-2,2], method='gmres',
                      precision='double', max_iter=..., tolerance=...)
cuts           = [dict(id=..., i=..., j=..., shift=..., coupling=...,
                       pi=..., pj=..., direction=..., t_min=..., t_max=...), ...]
```

Conventions:

- `basis_scan` and `cell_scan` are row-vector coordinates in scan length units,
  normally angstrom.
- `pixels_per_scan_unit` converts scan length units to image pixels.
- `contacts` define sparse vector-indexed interactions. Unlisted interactions
  are zero.
- `couplings_eV` are energies, not bias units.
- `voltage.alpha` and `voltage.offset` define the experimental sample-bias to
  gate-voltage transformation.
- `solver.active_sites` must currently be exactly `8`. The OpenCL kernel is a
  256-state PME8 solver.

---

## 3. Minimal configuration

Create `reproduction_config.json` in the bundle:

```json
{
  "parameters": "parameters.json",
  "experiment_npz": "aligned_stack.npz",
  "output_dir": "pme_reproduction",
  "temperature_K": null,
  "vendor": "nvidia",
  "map_size": null,
  "cut_size": 96,
  "voltage_size": 64,
  "gmres_workspace_bytes": 268435456,
  "overlay_npz": null,
  "reference_npz": null,
  "parity_tolerance": 2e-5,
  "plot": true,
  "plot_only": false
}
```

Relative paths are resolved relative to the configuration file.

Important knobs:

- `map_size` — simulated xy pixels. Use `null` for final review: every native
  experimental image pixel is then solved independently. Use `64` or `[64,64]`
  only as a fast regression preview; the smaller image is never tiled,
  interpolated, or upsampled. Native-pixel runs scale with image pixel count
  and can be much slower.
- `cut_size` — simulated samples along each contact.
- `voltage_size` — dense gate-voltage samples in simulated cuts.
- `gmres_workspace_bytes` — hard GPU-workspace bound. The default here is
  256 MiB. Do not raise it on a memory-limited desktop without estimating the
  memory footprint.
- `temperature_K` — `null` means use `parameters.json`.
- `plot_only` — render again from an existing `simulation.npz` without GPU.

---

## 4. Run

From any directory with SPAMMM importable:

```bash
python3 -m spammm.charge_rings.example_pme_reproduction my_bundle/reproduction_config.json
```

Expected progress output:

```text
map -0.600 V
map -0.650 V
...
cut 01s
cut 01l
...
REVIEW: my_bundle/pme_reproduction/maps.png
REVIEW: my_bundle/pme_reproduction/maps_bare.png
REVIEW: my_bundle/pme_reproduction/cuts_<first>_<last>.png
using/wrote my_bundle/pme_reproduction/simulation.npz
```

Outputs:

```text
pme_reproduction/
  simulation.npz
  run_metadata.json
  maps.png
  maps_bare.png
  cuts_<first>_<last>.png
```

To replot without recomputation:

```bash
python3 -m spammm.charge_rings.example_pme_reproduction \
  --plot-only my_bundle/reproduction_config.json
```

The plot-only path does not create the PME solver and therefore does not need
a GPU.

---

## 5. Regression against a saved reference

Set:

```json
"reference_npz": "reference_simulation.npz",
"parity_tolerance": 2e-5
```

The runner then writes `parity.json` containing relative maximum absolute
errors for every array. If the worst error exceeds the tolerance, the command
fails loudly after writing the review artifacts.

This is the recommended validation when a collaborator supplies both fitted
parameters and a reference simulation.

---

## 6. How to inspect the images

### xy maps

Top row: experimental frames. Bottom row: simulated PME8 frames at the same
sample biases.

Check:

1. ring centers and lattice registration;
2. ring radius growth with bias;
3. splitting/conditional-copy ordering;
4. whether bright/dark contrast polarity matches;
5. whether failures are localized to particular lattice directions or bias
   ranges.

`maps_bare.png` omits optional overlays so the raw comparison is visible.

### contact cuts

Top row: experimental contact bands. Bottom row: dense simulated contact
bands. Red and cyan curves are analytic base and interaction-shifted guide
curves; they are visual guides, not additional fits.

Check especially:

- whether upper-wedge splitting follows the measured band;
- whether short and long contact classes differ in the correct direction;
- whether the onset/nose position matches;
- whether the finite-cluster approximation produces artifacts at high bias.

---

## 7. Limitations and common mistakes

- This script does **not** fit anything. It evaluates a frozen parameter file.
- It is not a general periodic boundary-condition solver. It uses independent
  eight-site clusters selected from a finite lattice pool.
- `active_sites` must currently be exactly 8.
- The optional xy overlay npz is graphical only. It must never change the
  simulation.
- Dense high-resolution runs can use substantial GPU memory. Keep
  `gmres_workspace_bytes` bounded.
- The fitting-stage couplings in bias units must not be inserted into
  `couplings_eV`. Use energies, or convert them with the documented lever arm
  before creating `parameters.json`.

---

## 8. Dependencies

Runtime:

- public SPAMMM;
- NumPy, SciPy, Matplotlib;
- pyOpenCL and an OpenCL device for recomputation.

No private fitting repository, private Python package, or experiment-specific
SPAMMM branch is required. The only non-public objects are the user's input
bundle files.
