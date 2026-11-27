# spammm.charge_rings — charging-ring fitting package

System-agnostic machinery for fitting molecular charging rings in scanning
tunnelling spectroscopy data: joint xy-map + xV/yV-cut ridge-lock fitting of a
shared ring surface, exact electrostatic-isosurface promotion, multi-basis
copies, and validation review figures.

**Purity contract:** this package contains no experiment-specific data, names,
paths, seeds, or fitted parameters. Everything is driven by explicit inputs.
`tests/test_charge_rings.py::test_purity_no_private_names` enforces it.

## The core idea — xy and xV are ONE surface

A charging ring is the intersection of a single surface `V(r)` with a voltage
plane. An xy map at bias `V` shows a contour; an xV cut shows the opening of
the same surface along one line. Fitting them separately is wrong — the joint
fit constrains one shared parameter set:

```
              seed (fit_seed)        joint fit (fit_ridgelock)        promotion (fit_iso)
 stack ---->  two-arm xV fit  ---->  xy arcs + xV/yV arm springs  --->  exact isosurface
                   ellipse params    multi-round ICP-style locking      h, qzz, zVd
```

## Module map

| module            | contents |
|-------------------|----------|
| `fields.py`       | mirror/plate fields, inversion, and `refit_elliptic_multipole()` for projecting the elliptic gating field onto PME quadrupoles |
| `surface.py`      | shared ring-surface geometry: `radius_px`, `ring_xy`, chord/cut specs, environment copies, parabola seed family |
| `ridges.py`       | steered ridge filtering, peak locking, arm assignment in xV/yV cuts |
| `sites.py`        | lattice geometry: centres, replicas, `lattice_grid`, nearest-site lookups |
| `detect.py`       | automatic ring-centre detection in xy maps |
| `detect_torch.py` | optional GPU/torch backend for detection |
| `arcs.py`         | exclusive-arc machinery: per-ring angular support, arc identity, xy ridge locking |
| `fit_seed.py`     | initial seed estimation: two-arm/overlap fits of xV vertices |
| `twoarms.py`      | low-level two-arm line-curve fitting used by the seeder |
| `fit_ridgelock.py`| **the core joint fit** — multi-round xy+xV ridge-lock least-squares with bounds/priors |
| `fit_iso.py`      | exact-isosurface promotion: convert accepted parabola fit → physical field params `(h, Qzz, zVd)` |
| `multibasis.py`   | multi-basis-site rings: per-basis vertices, conditional copies `w_ij`, bond-direction xV cuts, Gaussian ridge tracking, vector-contact coupling fitting |
| `fit_review.py`   | review figures (xy overlays, xV Gaussian centers, contact fits) — fitting is useless without visual validation |
| `guide_curves.py` | analytic guide-curve rendering for review/simulator comparison |
| `io.py`           | generic bias-stack loading (text/TIFF/npz) |
| `cond_rings.py`   | lazy re-export of conditional-ring (split-ring) guide-curve machinery living in `spammm.quantum.pme_lattice` |
| `arcfit.py`       | typed-arc/control-point fitting helpers (interactive refinement) |
| `example_synthetic.py` | end-to-end synthetic test: known truth → noisy stack → seed → joint fit → iso promotion → review figure |
| `example_vector_contacts.py` | JSON-configured vector-contact coupling fit; all geometry/data/seeds are explicit user inputs |
| `pme_clusters.py`   | fixed-parameter finite-cluster PME8 reproduction engine for experiment/simulation comparison |
| `example_pme_reproduction.py` | JSON-configured reproduction CLI; writes simulation arrays, metadata, and xy/cut comparison figures |
| `TUTORIAL_VECTOR_FIT.md` | student workflow for Gaussian xV prefit, joint xy+xV fit, and vector-contact refinement |
| `TUTORIAL_PME_REPRODUCTION.md` | student workflow for reproducing experiment-vs-PME images from a frozen fitted model |

## Input schemas

For PME coefficient transfer, use `ellipse_metric()`, `bottom_metric()`,
`quadrupole_for_metric()`, `fit_quadrupole_points()`, and
`refit_elliptic_multipole()` in `fields.py`. Their docstrings define the
molecular-plane coordinates, bias scaling, image/mirror geometry, and the
native ramp mapping; `tests/test_charge_rings.py` contains controlled dipole,
quadrupole, and mirror/plate checks.

### Bias stack

```python
imgs   # float array (nV, H, W) — dI/dV or current maps, image y DOWN
volts  # float array (nV,) — bias of each frame, monotonic
```

### Geometry

```python
cen     # (n,2) float — ring-centre pixels (image coords), one per lattice site
cell_A  # (2,2) float — lattice vectors in ANGSTROM (rows), defines replicas of cen
ppa     # float — pixels per angstrom of the scan
```

`lattice_grid(cen, shape, cell_A, ppa)` derives rows/columns/diagonals used to
anchor cuts. Centres can come from `detect.py` or be user-supplied.

### Cut specification (`cut_defs` for `fit_ridgelock`)

```python
{
  'xV@172': dict(kind='xV', base=172.0, off=0.0, env_on=[0]),
  'yV@96':  dict(kind='yV', base=96.0,  off=0.0, env_on=[0]),
}
```

- `kind='xV'` — horizontal cut: image row `base`, curve x-pixel vs V.
- `kind='yV'` — vertical cut: image column `base`.
- `base` must lie ON a lattice row/column — locking reaches only ±~50 px
  along the cut, so a between-rows cut crosses no centres and finds nothing.
- `env_on` — which environment copies participate in this cut.

### Model parameter dict (parabola seed family)

```python
dict(
  V0=1.68,    # vertex voltage [V] — ring appears above this bias
  A=52.0,     # xy curvature: r² ≈ A·(V−V0) at small radius  [px²/V]
  kc=30.0,    # cone admixture — large-radius opening shape
  ell=0.95,   # ellipse aspect ratio (1 = circle)
  phi=20.0,   # ellipse rotation [deg]
  dx=1.0, dy=0.0,   # centre drift with voltage [px/V-ish, lateral dipole]
  s=-8.0, sy=2.0,   # axis tilt in xV/yV cuts (cross-quadrupole)
  dV=0.09,    # environment-copy vertex spacing scale [V]
)
```

Environment copies: `env=dict(wx=…, wy=…, wd=…)` — copies shifted in the
lattice x / y / diagonal directions, sharing ALL shape parameters (only their
vertex is displaced by `dV`-scaled shifts).

### Exact isosurface parameter dict (fit_iso output)

```python
dict(
  h=9.0,      # effective tip-charge height above molecular plane [Å]
  qzz=6.5,    # axial quadrupole [e·Å²-ish, model units]
  R=3.0,      # mirror plane distance below molecular plane [Å]
  zV0=-0.9,   # vertex offset in z-field parametrization
  zVd=23.4,   # plate distance scale [Å]
  mirror=True, plate=True,   # active electrostatic terms
)
```

### Fit-result JSON (as written by `example_synthetic`)

```json
{
  "radius_rms_px": 0.402,
  "truth":  { "...": "ground truth model dict" },
  "fit":    { "V0": 1.71, "A": 47.1, "...": "fitted scalars" },
  "iso":    { "h": 9.97, "qzz": 3.36, "zVd": 19.8 },
  "iso_rms_px": 0.03
}
```

## Quickstart — reproduce the full pipeline in one command

```bash
python3 -m spammm.charge_rings.example_synthetic --out /tmp/cr_synth
```

Generates a synthetic noisy stack from a known ground-truth ring surface
(no private data anywhere), seeds it with deliberately wrong parameters,
runs the joint xy+xV ridge-lock fit, promotes to the exact isosurface, and
writes `synthetic_review.png` + `synthetic_report.json`. Exit status is 0 iff
the radius curve is recovered within 1.5 px. Runtime a few minutes on CPU.

For real data the single-ring workflow is the same, replacing the synthetic
generation. For a periodic multi-basis lattice and vector-contact interactions,
follow [TUTORIAL_VECTOR_FIT.md](TUTORIAL_VECTOR_FIT.md); it covers the
Gaussian-xV prefit, joint xy+xV fit, inversion-tied contact classes, and the
mandatory review figures. After a model is accepted,
[TUTORIAL_PME_REPRODUCTION.md](TUTORIAL_PME_REPRODUCTION.md) shows how to
evaluate the frozen vector-contact parameters with the finite-cluster PME8
engine and render experiment/simulation xy and contact-cut comparisons:

```bash
python3 -m spammm.charge_rings.example_pme_reproduction reproduction_config.json
```

Set `"map_size": null` for final xy review so every native experimental image
pixel is solved independently; integer or `[nx,ny]` values are only smaller
independent regression previews.

```python
from spammm.charge_rings.io import load_tif_stack, load_txt_stack, load_npz_stack  # your data
from spammm.charge_rings.fit_seed import fit_all                    # staged seed, or seed manually
from spammm.charge_rings.fit_ridgelock import fit_ridgelock
from spammm.charge_rings.fit_iso import promote_exact_isosurface
from spammm.charge_rings.fit_review import fit_review_figure
```

## Failure modes (read before trusting numbers)

- **Bound hits** — `ell`, `phi` etc. pinned at bounds mean the data don't
  constrain them; widen bounds or fix them.
- **Missing vertex** — if the stack doesn't cover the ring-opening bias, `V0`
  and curvature are degenerate. Check the xV cut panels visually.
- **Cut base off-row** — zero arm points locked; the cut contributes nothing.
- **Degenerate kernel** — `A`/`kc` trade off strongly on finite windows;
  judge fits by the radius CURVE (`radius_px`), not parameter values.
- **Assignment flips** — ridge locking is ICP-like; a bad seed can lock onto
  the wrong ridge/arm. The review figure exists precisely to catch this.

## Tests

```bash
pytest tests/test_charge_rings.py -m "not slow"   # fast: purity, field numerics, xV/contact fitting (~1 s)
pytest tests/test_charge_rings.py -m slow          # end-to-end synthetic single-ring fit
```
