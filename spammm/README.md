# spammm/

Core Python package for SPAMMM — Scanning Probe Accelerated Modeling of Microscopy and Manipulation. Contains molecular topology, force fields, SPM simulation, quantum chemistry backends, surface interaction models, and GUI.

- **AtomicSystem.py** — Array-based molecular representation for force field evaluation (flat NumPy arrays: positions, types, bonds)
- **atomicUtils.py** — Molecular I/O (XYZ, MOL, MOL2), bond finding, geometry utilities
- **elements.py** — Periodic table data (Z, mass, radii, colors, electronegativity) for all 118 elements
- **molrender.py** — Publication-quality ball-and-stick molecule rendering via external headless engines. `render_molecule(xyz, out, backend, azim, elev, ...)` — one call renders any molecule from any camera angle as glossy plastic balls-and-sticks on seamless white with soft GI shadows. Backends: `blender` (Cycles path tracing + shadow catcher, GPU OPTIX, final quality), `sculta` (~50 ms raster preview for geometry/camera checks), `baku` (agent daemon, CPU Cycles here). Bonds auto-inferred (`atomicUtils.findBondsNP`), element colors/radii from `elements.py`. Generated backend scripts stay beside the output PNG for reproducibility. Example: `python3 tests/testplot_molrender.py --xyz data/xyz/uracil.xyz --angles 0:30,120:30,240:30`
- **globals.py** — Centralized debug/verbosity controls, dependency-free
- **config_utils.py** — JSON config loading, path resolution for DFTB basis sets and SK parameters
- **plotUtils.py** — Pure-matplotlib 1D/2D plotting; `overlay_atoms` defaults to small `'.'` markers
- **topology/** — Editable molecular topology: AtomicGraph (SSOT), Kekule backend, heterocycle generation
- **forcefields/** — UFF, SPFFsp3, QEq, rigid body dynamics, FFController orchestrator
- **SPM/** — AFM/STM: AFMulator, ModularPipeline S1–S6, FDBM FAST_S3 (`doc/Tasks/PerfBenchmark_FDBM.md`)
- **quantum/** — DFTB+ and pySCF integration for electron density computation
- **surfaces/** — GridFF, 2D Ewald, substrate builder, relaxed PES scanning
- **GUI/** — PyQt5 application: molecular editor, 3D viewers, extension system (AFM panel = FDBM)
- **utils/** — OpenCL base class, device selection, linear algebra, test utilities
