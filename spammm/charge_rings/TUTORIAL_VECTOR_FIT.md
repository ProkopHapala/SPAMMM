# Vector-contact charging-ring fitting tutorial

This tutorial explains how to fit a multi-basis charging-ring model using only
`spammm.charge_rings`. It is written for a student starting from an aligned STM
bias stack and a calibrated molecular-lattice registration.

The public package contains **infrastructure only**. Experimental images,
experiment names, private paths, geometry files, seeds, and fitted parameters
must remain outside the package and are supplied explicitly by the user.

No GPU is needed for the fitting workflow described here. pyOpenCL/GPU is only
needed later for full PME current-map simulation.

---

## 1. What is being fitted?

There are two different levels of the model.

### 1.1 Shared-field multi-basis model

Every basis site `i` has a charging threshold `Vv[i]`. A conditional ring copy
of site `i` is labeled by the set `e` of neighbouring basis types already
discharged. Its vertex is shifted upward by

```
Vcopy(i,e) = Vv[i] + sum_{j in e} W_ij
```

In the implementation all couplings are stored in **bias units** (usually V),
because they shift ring vertices directly. A physical energy estimate requires
an independent lever arm `f0`:

```
E_ij = f0 * W_ij
```

`f0` is in eV/V if `W_ij` is in V. Do not silently treat a bias shift as an
energy.

The scalar tip/isosurface parameters are shared by all ring copies:

```
iso = dict(h=..., qzz=..., R=..., zV0=..., zVd=..., mirror=True, plate=True)
ell, phi          # in-plane ellipse aspect and orientation
s, sy             # xV/yV axis tilt / cross-quadrupole-like terms
dx, dy            # voltage-dependent lateral displacement
V0                # constant offset in the exact gating coordinate
```

### 1.2 Vector-contact refinement

The first multi-basis fit normally uses one pair coupling per unordered basis
pair, for example `w01`. Distinct lattice vectors connecting the same two basis
types can nevertheless have different interaction strengths. The second stage
therefore splits

```
w01 -> w01s, w01l
```

where `s` and `l` are the shorter and longer contact vectors in the chosen
neighbourhood.

For an inversion-symmetric lattice, contact vectors related by inversion should
normally share one coupling. This is expressed with `inversion_ties`. Example:
in a four-basis centrosymmetric lattice one may tie `(2,3)` to the `01` class
and `(1,3)` to the `02` class. Then the independent keys are, for example,

```
w01s w01l w02s w02l w03s w03l w12s w12l
```

The exact tie table is a geometric choice and must be documented for each
project. There is no hidden experiment-specific default in SPAMMM.

---

## 2. Required inputs

### 2.1 Bias stack

Use one aligned image cube and one voltage per frame:

```python
imgs   # float array (nV, H, W), image y downward
volts  # float array (nV,)
```

The generic loader accepts an `.npz` file:

```python
from spammm.charge_rings.io import load_npz_stack
volts, imgs = load_npz_stack('my_aligned_stack.npz', image_key='images', voltage_key='volts')
```

The npz schema is deliberately generic. Any voltage conversion, drift
correction, cropping, or lattice alignment is the caller's responsibility and
must happen before fitting.

### 2.2 Registered lattice geometry

The multi-basis machinery expects a geometry dictionary in angstrom plus the
screen-to-image transform:

```python
geo = dict(
    basis_A=[[x0, y0], [x1, y1], ...],       # physical lattice positions in the primitive cell
    cell_A=[[ax, ay], [bx, by]],             # two lattice vectors in angstrom
    screen_transform_xy_to_image=[[sxx, sxy], [syx, syy]],
    origin_pixel=[ox, oy],
    pixels_per_A=ppa,
)
```

Physical row-vector coordinates are mapped to image pixels by

```
xy @ screen_transform_xy_to_image * pixels_per_A + origin_pixel
```

Image y increases downward. Geometry, scale, and origin should be fixed before
ring fitting; do not refine them implicitly as part of the ring parameters.

### 2.3 Initial model

A minimal two-basis model looks like this:

```python
model0 = dict(
    Vv=[0.50, 0.52],
    w={'w01': 0.08},
    iso=dict(h=9.0, qzz=6.5, R=3.0, zV0=-0.9, zVd=23.4,
             mirror=True, plate=True),
    s=0.0, sy=0.0, dx=0.0, dy=0.0,
    ell=1.0, phi=0.0, V0=0.0,
    w_ties={},
)
```

For more basis sites, `Vv` and `w` must cover all sites/pairs. `w_ties` may
constrain pairs during the scalar fit. Ties are never applied implicitly: an
omitted or empty `w_ties` means all pair couplings are independent. Inspect
`fit_multibasis` for the exact parameterization before using a complicated tie
table.

---

## 3. Stage A — Gaussian xV prefit and joint xy+xV fit

The canonical workflow is:

1. construct nearest-neighbour xV cut bands;
2. extract model-free Gaussian ridge centers;
3. inspect them visually;
4. run an xV-only prefit;
5. run the joint xy+xV ridge-lock fit;
6. inspect the final xy and xV review figures.

### 3.1 Construct cut specs

```python
from spammm.charge_rings.io import load_npz_stack
from spammm.charge_rings.sites import sites_px
from spammm.charge_rings.multibasis import xv_cut_specs, prepare_gauss

volts, imgs = load_npz_stack('my_aligned_stack.npz')
shape = imgs.shape[1:]
ppa = float(geo['pixels_per_A'])

# Image-pixel positions of every replica of each basis type.
cen = {bi: sites_px(geo, shape, margin=60., basis_sel=[bi])
       for bi in range(len(geo['basis_A']))}

specs = xv_cut_specs(imgs, volts, geo, shape, cen, ppa,
                     vup=3,       # bias interpolation factor
                     pad_A=3.,    # extra cut length in angstrom
                     reach_A=0.,  # keep 0 initially: only the two endpoint sites
                     zsign=-1.)   # -1 for dark rings, +1 for bright rings
```

### 3.2 Extract model-free Gaussian centers

```python
vsplit = 0.80                       # explicit bias separating lower and upper wedges
specs = prepare_gauss(specs, vsplit=vsplit)
```

`vsplit` is measured in the same bias coordinate as `volts`. Choose it by
inspecting the xV bands and the seed physics: tracks that never rise above it
are treated as the lower/base wedge; tracks reaching higher bias are treated as
the upper `+W` wedge. There is intentionally no experiment-specific default.

Each spec receives `spec['gauss']`: four branches in the simple endpoint case

- base lower wedge, left endpoint;
- base lower wedge, right endpoint;
- upper `+W` wedge, left endpoint;
- upper `+W` wedge, right endpoint.

These are measurements, not model curves. They let the xV prefit recover
vertices and pair couplings before any model-steered ridge locking.

### 3.3 Mandatory visual inspection

```python
import matplotlib.pyplot as plt
from spammm.charge_rings.fit_review import xv_gaussian_figure

fig = xv_gaussian_figure(specs, model0, ppa, title='model-free xV Gaussian centers')
fig.savefig('xv_gaussian_review.png', dpi=150)
plt.close(fig)
```

Inspect this figure before optimizing. Cyan points are lower/base-wedge
centers; lime points are upper/`+W` centers. If points jump between ridges or
follow noise, fix the preprocessing/contrast before fitting. No optimizer can
repair wrong ridge assignment.

### 3.4 Run the prefit and joint fit

```python
from spammm.charge_rings.multibasis import fit_multibasis_through

biases = [0.75, 0.85, 0.95]       # choose xy frames with visible rings
free = ['Vv0', 'Vv1', 'w01',
        'h', 'zVd', 'ell', 'phi', 's', 'sy', 'dx', 'dy']

res = fit_multibasis_through(
    model0, specs, imgs, volts, cen, ppa, biases,
    free=free,
    zsign=-1.,
    xv_weight=4.,
    rounds=2,
    verbose=True,
)
model = res['model']
print(res['report'])
```

`fit_multibasis_through()` performs the xV-only Gaussian prefit first and then
the joint xy+xV fit. The xV prefit is important because it gives the xy locking
stage a physically plausible starting model.

Bounds should be supplied explicitly for real data. In this API `bounds` are
algorithmic **half-widths around the seed**, not `(lower, upper)` pairs;
`floors` are absolute lower bounds keyed by parameter family:

```python
bounds = dict(Vv=0.15, w=0.10, h=3.0, qzz=10.0, zVd=25.0,
              ell=0.35, phi=30.0)
floors = dict(w=0.0, h=2.0)
res = fit_multibasis_through(..., bounds=bounds, floors=floors)
```

The exact names accepted by the parameter packer are visible in
`fit_multibasis()` and `param_bounds()` in `multibasis.py`.

### 3.5 Inspect xy overlays

```python
from spammm.charge_rings.fit_review import multibasis_xy_figure

fig = multibasis_xy_figure(imgs, volts, model, cen, ppa, biases,
                           title='joint-fit xy validation')
fig.savefig('xy_multibasis_review.png', dpi=150)
plt.close(fig)
```

This figure is a geometric overlay, not a proof of correctness. Check:

- whether contours lie on measured ring ridges;
- whether conditional copies have the correct ordering;
- whether invalid same-environment/vesica segments are absent;
- whether failures occur at particular lattice directions or biases.

Do not use an optimizer-report number as a substitute for these figures.

---

## 4. Stage B — vector-contact coupling refinement

After the scalar multi-basis model is accepted, split pair couplings by lattice
contact vector.

### 4.1 Direct Python API

```python
from spammm.charge_rings.multibasis import fit_vector_contacts

inversion_ties = {
    # Example only. Derive the correct table from the registered geometry.
    (2, 3): '01',
    (1, 3): '02',
}

res = fit_vector_contacts(
    imgs, volts, geo, model, ppa,
    pair_w=model['w'],              # scalar-pair seeds
    inversion_ties=inversion_ties,
    pad_A=3.0,
    nS=192,
    zsign=-1.0,
)

print(res['contacts'])
print(res['seed'])
print(res['couplings'])
print(res['reports'])
```

`fit_vector_contacts()` performs four steps:

1. `vector_contacts()` constructs short/long vector contacts and applies
   inversion ties;
2. `contact_cut_data()` samples narrow bands along each contact;
3. `contact_ridge_targets()` locks measured upper-wedge peaks near the seed
   model;
4. `fit_contact_couplings()` solves one scalar coupling per contact class.

If no seed is supplied, the shorter contact starts from the pair coupling and
the longer contact is scaled as

```
W_long / W_short = (r_short / r_long)^3
```

This is only an initial guess, not a physical law imposed on the fit.

### 4.2 JSON-configured command-line runner

The package also provides a thin generic runner:

```bash
python3 -m spammm.charge_rings.example_vector_contacts my_fit_config.json
```

A configuration skeleton is:

```json
{
  "stack_npz": "my_aligned_stack.npz",
  "image_key": "images",
  "voltage_key": "volts",
  "output_dir": "vector_fit_out",
  "geometry": {
    "basis_A": [[0.0, 0.0], [5.0, 0.0]],
    "cell_A": [[15.0, 0.0], [0.0, 15.0]],
    "screen_transform_xy_to_image": [[1.0, 0.0], [0.0, 1.0]],
    "origin_pixel": [128.0, 128.0],
    "pixels_per_A": 6.0
  },
  "model": {
    "Vv": [0.50, 0.52],
    "w": {"w01": 0.08},
    "iso": {"h": 9.0, "qzz": 6.5, "R": 3.0,
            "zV0": -0.9, "zVd": 23.4,
            "mirror": true, "plate": true},
    "s": 0.0, "sy": 0.0, "dx": 0.0, "dy": 0.0,
    "ell": 1.0, "phi": 0.0, "V0": 0.0,
    "w_ties": {}
  },
  "inversion_ties": {},
  "pair_w": {"w01": 0.08},
  "pad_A": 3.0,
  "nS": 192,
  "zsign": -1.0,
  "plot": true
}
```

This skeleton is not a fit result; it only shows the schema. Replace every
value with project-specific input.

Outputs are:

```
vector_fit_out/vector_contact_fit.json
vector_fit_out/contact_fit.png
```

The JSON includes target counts, per-contact RMS, seeds, final couplings, and
provenance. The PNG is mandatory visual review.

---

## 5. How to judge the vector-contact fit

For every contact class inspect the report:

```python
for key, report in sorted(res['reports'].items()):
    print(key, 'n =', report['n'], 'seed =', report['seed_V'],
          'fitted =', report['fitted_V'], report['status'])
```

Essential checks:

1. **Target count.** A coupling with zero or one target is effectively
   unconstrained. Do not interpret its fitted number physically.
2. **Review image.** Locked green points should follow the measured upper
   wedge, not noise or a neighbouring ridge.
3. **Symmetry.** Inversion-tied contacts must use the same coupling key. Keys
   such as an unexpected untied pair usually mean the tie table was not passed.
4. **Units.** Target distances and RMS values in contact reports are in pixels;
   contact lengths and tolerances are in angstrom. Conversion uses `ppa`.
5. **Sign convention.** Positive `W` retards a conditional copy to higher bias
   in the present implementation. Confirm the sign against conditional-ring
   ordering before interpreting interactions as attraction/repulsion.
6. **Local locking.** The algorithm is ICP-like. A converged scalar fit is not
   proof of correct ridge assignment.

---

## 6. Reproducing a collaborator's fit

To reproduce an externally supplied vector-contact fit, request or prepare the
following files:

1. aligned bias stack (`.npz`, TIFF+labels, or text maps);
2. registered geometry dictionary;
3. scalar multi-basis model JSON after the joint xy+xV fit;
4. inversion-tie table;
5. pair-level coupling seeds or explicit contact seeds;
6. expected contact target counts and/or final couplings for comparison.

Then run the JSON CLI or the Python API above. Because SPAMMM does not store
experiment-specific inputs, a public clone cannot know these files. That is
intentional: reproducibility means the collaborator supplies the data bundle
and configuration, while SPAMMM supplies the deterministic machinery.

For exact regression comparison, compare at least:

- contact vectors, lengths, and cell shifts;
- inversion-class labels;
- number of locked targets per coupling;
- final couplings in the original bias units;
- the contact review figure.

Small floating-point differences at the `1e-10`-bias-unit level are normally
irrelevant. Differences in target counts or coupling-class labels are not.

---

## 7. Known limitations and honest scope

- The pipeline reproduces the **main vector-contact fitting machinery**:
  Gaussian xV prefit, joint xy+xV multi-basis fitting, contact-band extraction,
  inversion-class propagation, and scalar contact-coupling refinement.
- It does not encode hidden manual decisions, accelerator-specific hacks, or
  undocumented experiment-specific preprocessing.
- High-bias rosette/manual refinement is not a canonical public stage yet. If
  needed for a particular project, document it separately rather than hiding it
  in the generic package.
- The contact fit assumes the scalar shared-field model is already reasonable.
  It is not a substitute for fitting the tip potential and site vertices.
- Couplings are effective model parameters. Their physical interpretation
  depends on the lever arm, geometry, screening, orbital occupancy model, and
  the subsequent PME validation.

---

## 8. Minimal test before using real data

Run the public synthetic tests:

```bash
pytest tests/test_charge_rings.py -m "not slow"
```

These tests check package purity, exact field inversion, contact inversion-tie
propagation, physical angstrom/pixel tolerance scaling, synthetic coupling
recovery, and the Gaussian-xV/joint-fit orchestration. They use no experimental
or private data.
