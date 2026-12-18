# CODEMAP — SPAMMM Repository Structure

SPAMMM is a Python + PyOpenCL scientific simulation package for AFM/STM, molecular topology, forcefields, and surface interactions. No C++, no JavaScript, no Fortran — all compute is in Python orchestration + OpenCL kernels.

## Top-level

- `spammm/` — main library package
- `kernels/` — OpenCL `.cl` kernel sources
- `tests/` — pytest suite + standalone diagnostic scripts
- `data/` — molecular structures, FF parameter files, substrates
- `doc/` — documentation, design docs, topical audits, skills, protocols
- `examples/` — usage examples (density comparison, basis optimization)
- `scripts/` — utility scripts
- `run_gui.sh` — GUI launcher
- `pytest.ini` — pytest configuration (markers: `slow`, `gpu`)

## spammm/ — Core Library

### spammm/topology/ — Molecular Topology (SSOT: AtomicGraph)
- `AtomicGraph.py` — `Atom`, `Bond`, `Ring` classes; `to_arrays()`. **Authoritative** molecular structure (see skill:`molecular-structure-sync`)
- `MoleculeEditorBackend.py` — molecular editor backend: graph ↔ dense arrays; hex grid, editing ops, `_sync_sys()`, export; `build_zigzag_ribbon` (PBC zigzag GNRs, `bPeriodicX=True`; `PASSIVATION_GROUPS` per-edge-site chemistry CH/N/NH/CH2/C=O/C-OH/CHOH — `H*` marker bonds to host, not chained; char encoding `n/N/o/O/H/h/m`)
- `ribbon_pbc.py` — periodic ribbon builders: `build_ribbon_cell` (single ribbon → atoms/lvs/seam), `build_ribbon_junction_cell` (two-ribbon N···H-N junction cell, PBC x/y, {p,d,0} site states, HbondRecords), `scan_junction_gap` (d_DA scan via run_pbc, 3-pt parabola, p↔d parity), `check_degrees`, `save_xyz_lvs`; MEB keeps lazy shims for the moved functions
- `KekulePure.py` — Kekule pi-bond order solver; feasibility precheck, multi-seed localization, 6-ring validation; writes results back to `Bond.order`
- `PackedMolecule.py` — compact molecule representation
- `FFparams.py` — forcefield parameter assignment from topology
- `HexGrid.py` — hexagonal grid for graphene/2D structures
- `ascii_art_heterocycle.py` — ASCII art heterocycle builder; `:` H-bond marks, `resolve_hbond_pairs()`, `ASCII_EXAMPLES`
- `hbond_utils.py` — H-bond discovery on `AtomicGraph`/`AtomicSystem`; `HbondRecord`, `find_hbonds_graph`, control→fraction mapping
- `scan_dataset.py` — `ScanDataset` `.npz` I/O for reaction-coordinate trajectories (geometry, Mulliken charges, optional ESP stack)
- `scan_kekule.py` — C–C bond length vs control on scan trajectories (Kekulé analysis helper)
- `heterocycle_generator.py` — heterocycle structure generation

### spammm/forcefields/ — Interatomic Force Fields
- `FFController.py` — forcefield controller/orchestrator (`spff` / `uff` / `lff`)
- `FFEvaluator.py` — single-point UFF/SPFF E,F evaluator for FD Hessians
- `SPFF_cl.py` — SPFF forcefield (PyOpenCL)
- `UFF_cl.py` — UFF forcefield (PyOpenCL); fused multi-step + optional FAF
- `LFFSolver.py` — linearized projective Jacobi (K₁₂/K₁₃/K₁₄ from UFF; soft FAF)
- `SPFFbuilder.py` — SPFF topology/buffer builder
- `UFFbuilder.py` — UFF topology/buffer builder
- `RigidBodyDynamics.py` — rigid body dynamics integrator; `RigidBodyPairFF` with per-body state (dynamic/static/deleted), mixed-species packs, factorized PLQH, `body_state` GPU buffer, `eval_probe_grid_gpu` (GPU grid map via kernel 18)
- `RigidBodyUtils.py` — shared helpers: `build_mixed_species_assembly` (round-robin body order), `compute_combined_probe_map` (PairFF static + FAF, honest params from `rbd.pairff_params_host`, returns `exclude_mask`), `nuclear_exclusion_mask` (1 Å around real atoms, for vmin/vmax only), `plan_probe_grid` (RA margin + view aspect), `graph_to_rigid_fragments` (connected-components split)
- `RigidBodyAFM.py` — rigid body AFM tip dynamics
- `Assembly.py` — hexagonal SAM rigid-body packing search (orchestration + `AssemblyOCL`)
- `AssemblyPlot.py` — assembly top views, clash/strain diagnostics, XYZ export
- `QEq.py` — charge equilibration
- `README.md` — module index; three relax paths + Assembly

### spammm/dynamics/ — Vibrational Analysis
- `Vibrations.py` — Hessian assembly (DFTB / UFF / SPFF), rigid-mode projection, mode analysis, unit conversion
- `VibrationPlot.py` — top-view mode plots (in-plane arrows + seismic z circles)
- `README.md` — module index; see `doc/Topics/Vibrations.md`

### spammm/surfaces/ — Surface Interactions
- `GridFF.py` — grid force field (B-spline interpolation on periodic substrates)
- `ContactSurface.py` — **quasi-2D contact field** for aperiodic AFM: separable B-spline×poly + radial PIC; also `ContactPMEParams` for particle-mesh backend
- `PMESplit.py` — atomwise PAW/hermite/plateau/rho soft long/short split (default `paw`, `Δ_in=1.0`); `precompute_split_cache`
- `CoarseMesh.py` — coarse 3D cubic B-spline mesh of V_L; batched prefilter; CPU raster oracle
- `PICCore.py` — compact doubling-power core of v_S (`fit_core_1d` host; paw oracle `fit_core_paw_grid`; GPU `cs_fit_core_paw`); core+mesh bases: poly8 scalar (`fit_core_poly_shell`, `eval_core_poly`) and poly8sp angular s/p (`fit_core_sp_shell`, `eval_core_sp`, `sp_ladder`; kernel `CS_PME_SP_CORE`, NMODES=3+3·NP); GPU fit solvers in `ContactSurfaceCL`: matrix-free CGLS `fit_core_sp_cg` and **direct Gram `fit_core_sp_gram`** (production default, ~0.3–1.9 s flat) via kernels `cs_sp_Av`/`cs_sp_Atv`/`cs_reduce_groups`; `inpaint_residual` for omit-by-inpaint mesh fit; `min_dist_to_atoms`
- `CoreBasisStudy.py` — experimental angular core-basis survey machinery: spec grammar `A:s3p2+B:s1`, design matrix, weighted LSQ (force rows), core-only residual study vs oracle grid
- `GridFFRelaxedScan.py` — relaxed scan over surface grid
- `FoldedRigid.py` — folded basis rigid body relaxation
- `Ewald2D.py` — 2D Ewald summation for surfaces
- `SurfaceEwald.py` — Ewald surface potential (GPU)
- `Surface_utils.py` — surface utility functions
- `SubstrateBuilder.py` — substrate crystal builder
- `surface_plots.py` — surface visualization (plotting only)
- `README.md` — module index; contact-surface + **contact_pme** API

### spammm/SPM/ — Scanning Probe Microscopy (AFM/STM)
- `AFM.py` — AFMulator; **contact_pme**: `fit_contact_pme` (GPU mesh fill), `run_scan_contact_pme` (`core_backend` local/bucket), vectorized scan pts. FDBM Stage-3: `stage3_fdbm_fields_fast` (**fused GPU FAST_S3 — production default**); the NumPy `*_cpu` FFT helpers (`fft_poisson_cpu`, `compute_pauli_overlap_cpu`, `compute_es_conv_field_cpu`) are **DEPRECATED** — parity backup only, emit `DeprecationWarning`.
- `AFM_utils.py` — tip densities (`co`, `clh`, `brh`, `gaussian`; halogen tips are 3ob-only, halogen-down, and `tip_height_offset` is the CO-column shift), FDBM; `run_contact_pme_pp_afm` (CLI SSOT, forces `core_backend='local'`); `run_fdbm_pp_from_density` defaults to `use_fast_s3=True`, legacy branch warns (deprecated); `get_density_from_dftb_dense(dm_in/need_es/need_ves)` — dual-basis callers reuse one SCF. End-to-end GPU-pipeline design: `doc/Tasks/FDBM_EndToEnd_GPU_Pipeline.md`.
- `FDBMPipeline.py` — **end-to-end device-resident FDBM, CLI default** (`afm --pipeline gpu`): ONE OpenCL ctx shared by AFMulator/projectors/FFT; one DFTB SCF; ρ_diff projected from `(dm_scf−dm_na)` straight into FFT scratch (zero host density copies); per-shape FFT/tip/projector caches — reuse ONE instance across molecules (batch contract: different natoms/positions OK; same ngrid+step → warm ~0.1–0.2 s/mol); `run_fields`/`fields_for_fit` = potentials-only mode for FDBM→2.5D-contact/PME encode (skips scan machinery; oracle=`sample_fdbm` GPU queries). Parity vs legacy: df corr ≥0.9996 (azaindol/pentacene/PTCDA), ~2.2× single-shot / 4–6.6× warm speedup, ~3× less host RSS. Legacy (`--pipeline legacy`) deprecated — kept for debugging/back-compat, `run_fdbm_pp_from_density` warns; design+results: `doc/Tasks/FDBM_EndToEnd_GPU_Pipeline.md`.
- `ModularPipeline.py` — modular AFM/STM pipeline (S1–S6, GUI backend) with dual Stage-3 (FAST_S3 default; legacy = debug only). Projector shares the AFMulator ctx/queue (one OpenCL context per pipeline). CPU FFT (`SPAMMM_AFM_CPU_FFT=1`, `--cpu-fft`) deprecated — never `setdefault` it at module level.
- Perf: `doc/Tasks/PerfBenchmark_FDBM.md`; contact-PME: `doc/Reports/ContactPME_PAW_AFM_MemSpeed_2026-08-11.md`
- `ManipulationPathOpt.py` — manipulation path optimization
- `ScanUtils.py` — scan grid utilities

### spammm/charge_rings/ — Charging-ring fitting
- `README.md` — package index, schemas, purity contract, tests
- `TUTORIAL_VECTOR_FIT.md` — student workflow for Gaussian xV prefit, joint xy+xV multi-basis fit, and inversion-tied vector-contact couplings
- `fit_ridgelock.py` / `fit_iso.py` — single-ring joint xy+xV ridge-lock fit and exact-isosurface promotion
- `multibasis.py` — multi-basis conditional copies, model-free Gaussian xV prefit/joint fit, vector-contact extraction and coupling refinement
- `fit_review.py` — xy/xV/contact visual validation figures (mandatory review artifacts)
- `example_vector_contacts.py` — JSON-configured generic vector-contact CLI; experiment data/seeds stay outside the package
- `pme_clusters.py` / `example_pme_reproduction.py` — fixed-parameter finite-cluster PME8 reproduction and experiment/simulation comparison renderer
- `TUTORIAL_PME_REPRODUCTION.md` — exact external-bundle schema and run instructions
- audit/context: `doc/TopicalAudit/ChargeRings_PME.md`

### spammm/quantum/ — Quantum Mechanics Integration
- `DFTB/DFTBcore.py` — DFTB+ core interface
- `DFTB/DFTBplusParser.py` — DFTB+ output parser
- `DFTB/Grid_dftb.py` — DFTB orbital grid projection (OpenCL)
- `DFTB/basis_optimizer.py` — DFTB basis set optimization
- `DFTB_utils.py` — DFTB+ utilities: `run_dftb_sp`, `run_dftb_relax`, `parse_mulliken_charges`, Hessian I/O, constrained scan helpers; `run_pbc`/`makeDFTBjob_pbc` periodic runs (`k_shift` Γ-centred mesh incl. BZ edge, `klist=` explicit kpts, `do_relax`, `Mixer`, `extra_hsd` → `eigenvec.bin`)
- `coordinate_scan.py` — reaction-coordinate paths: control grids, pm-NEB (relax + interp), rigid DFTB scan → `ScanDataset`
- `esp_grid.py` — Coulomb ESP on 2D grids from atomic charges (same KE/r as QEq); stack precompute for animation
- `hbond_scan.py` — rigid DFTB H-bond proton-transfer scan for ASCII `:` systems (0.1 Å path grid)
- `pi_bond_order.py` — π bond orders from DFTB density matrix + **band unfolding**: `run_dftbcore_sp` → dense DM+S, `pi_bond_order_matrix` (p⊥ Lowdin), `pi_bond_orders_pbc` (periodic BO via `oversqr.dat`/`eigenvec.bin` + ICELL phases), `subcell_group_indices` + `unfold_T_weights` (supercell→primitive unfolding via subcell-translation spectral projectors in the true S(k) metric — canonical; `unfold_spectral_weights_DEPRECATED` = old Euclidean formula, wrong for S≠I), `plot_bond_scalar_map` (bond colormaps); drivers `tests/topology/testplot_bond_order.py` → `debug/test_bond_order/`, `tests/quantum/testplot_unfold.py` → `debug/unfold/` (`doc/TopicalAudit/BandUnfolding_Ribbons.md`)
- `pySCF_utils.py` — pySCF integration utilities
- `pme_lattice.py` — rectangular-lattice charging-ring PME models: multipole `LatticePME`, smooth local-tip `LocalTipPME`, periodic/open tip boundary, PME4/PME8 stationary solver glue; audit `doc/TopicalAudit/ChargeRings_PME.md`

### spammm/GUI/ — Graphical User Interface (VisPy)
- `SPAMMM_GUI.py` — main GUI application
- `BaseGUI.py` — base GUI class
- `GLGUI.py` — OpenGL-based GUI
- `VispyUtils.py` — VisPy 3D rendering (`AtomScene`, atom/bond visualization)
- `MoleculeViewer.py` — molecule viewer widget
- `MolecularBrowser.py` — molecular file browser
- `MolecularBrowserVispy.py` — Vispy-based browser
- `DirectoryNavigator.py` — directory tree navigator
- `ThumbnailCache.py` — thumbnail caching for browser
- `ExtensionManager.py` — plugin/extension manager
- `KekuleExtension.py` — Kekule solver GUI extension
- `AsciiArtExtension.py` — ASCII art → molecule + Kekule + H-bond resolution GUI
- `AFMExtension.py` — FDBM AFM/STM GUI (ModularPipeline); plot z=3.0 Å default; atom overlay
- `FFExtension.py` — forcefield GUI extension
- `VibrationExtension.py` — normal-mode analysis GUI (DFTB / UFF / SPFF, clickable mode table)
- `QEqExtension.py` — QEq GUI extension
- `ReactionCoordinateExtension.py` — H-bond reaction-coordinate scan panel (DFTB, slider, bond Δ viz, ESP animation)
- `rc_esp_view.py` — blitted ESP animation synced to RC slider
- `mpl_blit.py` — reusable matplotlib blit helper for Qt embedded plots (see `doc/Takeways.md`)
- `rc_scan_gui_script.py` — programmatic RC review setup for `--script` launcher
- `gui_script_runner.py` — runs control scripts after `window.show()`
- `gui_script_utils.py` — script helpers; demo overlays; `capture_window_png` / `frames_to_gif`
- `azaindol_draw_sequence.py` — shared hex→azaindol→dimer draw sequence (SVG + GUI hosts)
- `gui_scripts/` — `rc_scan_*`, `azaindol_draw_demo.py` / `azaindol_draw_offline.py`, `folded_rigid_setup.py`, `ptcda_drag_demo.py`, `static_obstacle_drag_demo.py` (dimer split + static/dynamic toggle + combined probe map)
- `plotutils.py` — Qt 2D plot window wrapper; re-exports `spammm.plotUtils` ESP helpers
- `CollapsibleSection.py` — UI collapsible section widget
- `shaders/` — GLSL shaders

### spammm/utils/ — Utilities
- `OpenCLBase.py` — OpenCL base class (kernel caching, buffer management)
- `clUtils.py` — OpenCL utility functions
- `Lingebra_ocl.py` — linear algebra OpenCL kernels wrapper
- `test_utils.py` — test utility functions

### spammm/ — Root Modules
- `AtomicSystem.py` — atomic system container (dense arrays: `apos`, `enames`, `bonds`)
- `atomicUtils.py` — atomic utility functions (file I/O, MOL/MOL2/XYZ, bond detection)
- `elements.py` — periodic table data
- `molrender.py` — publication-quality ball-and-stick rendering through external headless engines: `render_molecule()` one-call API (any XYZ/arrays, any azim/elev camera, auto ortho fit); backends `blender` (Cycles GI + shadow-catcher white studio, GPU OPTIX, final quality), `baku` (agent daemon, Psychoscript), `sculta` (fast raster preview); generated `.py/.js/.sculta` sources kept beside the PNG; demo `tests/testplot_molrender.py`, L0 `tests/test_molrender.py`
- `plotUtils.py` — plotting utilities
- `config_utils.py` — configuration file handling
- `globals.py` — global constants

## kernels/ — OpenCL Kernel Sources
- `UFF.cl` — UFF forcefield kernels (incl. fused multi-step + FAF)
- `SPFF.cl` — SPFF forcefield kernels (incl. fused multi-step + FAF)
- `LFF.cl` — projective Jacobi on linearized springs (K₁₂/K₁₃/K₁₄ + FAF outer)
- `Forces.cl` — general force computation
- `AFM.cl` — AFM PP relax + FDBM Stage-3 `fdbm_*` helpers (FAST_S3)
- `gridFF.cl` — grid force field kernels
- `surface.cl` — surface interaction kernels
- `contact_surface.cl` — quasi-2D contact + **contact_pme**: bucket/local eval+FIRE (`relaxStrokesTiltedContactPME*`), GPU mesh FIT (`fillContactPMEMeshVL`); opt-in fast relaxers `…LocalQN`/`…LocalSph` (report `doc/Reports/ContactPME_RelaxQuasiNewton_Sph_2026-10-03.md`)
- `rigid.cl` — rigid body dynamics kernels (14: energy replica, 15: multimol MD, 16: persistent, 17: single-WG, 18: `rigid_body_pairff_probe_grid` — 2D grid PairFF energy via shared `pairff_unified_site_EF` inline primitive)
- `assembly.cl` — rigid-body SAM packing: `emit_configuration_xyz`, `evaluate_packing_3d`
- `nonbonded.cl` — non-bonded interaction kernels
- `nonbonded_grid.cl` — grid-based non-bonded kernels
- `LCAO_STM.cl` — LCAO STM simulation kernels
- `LCAO_grid.cl` — LCAO orbital grid projection kernels
- `lingebra.cl` — linear algebra kernels
- `common.cl` — shared OpenCL utilities
- `README.md` — OpenCL kernel index and composition rules

## tests/ — Test Suite
- `conftest.py` — pytest fixtures (data paths, molecule loader, `--update-refs`)
- `test_topology.py` — bond/angle/hybridization/type assignment
- `test_forcefield.py` — UFF/SPFF optimization, NVE conservation, energy–force correspondence
- `test_relax_serial.py` — SPFF serial vs batch parity
- `test_relax_flat1.py` — flat_1 PAH vacuum/substrate timing
- `test_relax_ptcda_faf.py` — PTCDA+FAF: SPFF/UFF fused + LFF topology/sweep
- `test_body_state.py` — PairFF body-state L0 tests (all-dynamic parity, frozen invariant, static interaction, deletion parity k14+k15, mixed-species FAF, map decomposition)
- `GUI/test_rigid_assembly_extension.py` — RA extension GUI tests (build, display index, drag step, MC parity, gestures, mixed-species)
- `test_vibrations.py` — normal modes (H2O fast; benzene/PTCDA slow); `debug/test_vibrations/`
- `test_surface.py` — Ewald vs brute, GridFF, folded function
- `test_folded_relax.py` — rigid body relaxation + manipulation
- `test_lingebra.py` — linear algebra eigenvalue tests
- `testplot_tensor_parity.py` — GPU vs CPU tensor kernel parity (visual demo)
- `testplot_folded_surface_scan.py` — folded basis fitting + plots (visual demo)
- `testplot_assembly.py` — hexagonal SAM assembly search + clash/strain diagnostics (visual demo; Class 2)
- `testplot_pairff_energy_mc.py` — PairFF+FAF rigid-body greedy MC assembly (8 mols, multi-species `--mol adenine,uracil`, charge colors, GIF trajectory); `debug/testplot_pairff_energy_mc/<mol>/`
- `testplot_contact_surface.py` — contact-surface fit + parity (separable + PIC + PP relaxed); `debug/testplot_contact_surface/`
- `test_export_import.py` — MOL/MOL2/XYZ round-trip
- `test_clipboard_undo.py` — clipboard/undo operations
- `test_packed_molecule.py` — packed molecule representation
- `test_molecule_viewer.py` — molecule viewer tests
- `test_directory_navigator.py` — directory navigator tests
- `test_thumbnail_cache.py` — thumbnail cache tests
- `test_relax_serial.py` — serial relaxation
- `test_integration.py` — (removed, stubs were never implemented)
- `run_manipulation.py` — CLI relaxed scan, export .xyz movie (Class 2)
- `ref_data/` — git-tracked reference files (`.ref.json`, `.ref.xyz`)
- `helpers/` — test utility modules (`parity.py`, `geometry.py`, `scan.py`, `folded_rigid.py`, `topology_test.py`)
- `SPM/` — AFM/STM tests and plots (`test_afm_contact_surface.py`, `testplot_afm_contact_surface.py`)
- `topology/` — topology editing, Kekule (`test_kekule.py`), H-bond DFTB scan (`test_hbond_scan.py`), RC scan (`test_scan_dataset.py`, `testplot_hbond_scan.py`), PBC ribbons (`testplot_ribbon.py` → `debug/ribbon/`), π bond orders (`testplot_bond_order.py` → `debug/test_bond_order/`), hydrogen chemical potentials (`testplot_muH.py` → `debug/muH/`; monomer μ1/μ2/J/μ2H table, dimer calibration, closed-shell 2H matrix — see `doc/ERC_private/muH_monomers.md`), symmetric PAH flakes (`testplot_mol_flakes.py` → `debug/mol_flakes/`; see `doc/ERC_private/task_Molecules.md`), PAH flake DFTB battery + bond maps (`testplot_mol_flakes_dftb.py` → `debug/mol_flakes_dftb/`; `--maps` = per-backbone π-BO/BL maps, `battery_reservoir.png` = electron-reservoir corrected energies), PySCF B3LYP benchmark driver (`run_pyscf_b3lyp.py`)
- `GUI/` — `test_rc_scan_gui_script.py` (offscreen RC review script)
- `surfaces/` — surface-specific tests
- `forcefields/` — forcefield-specific tests
- `quantum/` — quantum integration tests; `testplot_unfold.py` — ribbon bands + supercell unfolding (`--passiv`/`--switch`/`--sys3` modes) → `debug/unfold/` + `index.html`

## data/ — Data Files
- `mol/` — molecule files (`.mol2`)
- `xyz/` — molecule files (`.xyz`)
- `substrates/` — substrate crystal structures (`.xyz`)
- `AtomTypes.dat`, `BondTypes.dat`, `AngleTypes.dat`, `DihedralTypes.dat` — FF parameters

## doc/ — Documentation
- `Caveats.md` — recurring scientific/numerical traps (all-e Δρ/NA, corner vs center, sample vs project)
- `topical_audit.md` — cross-implementation maps per scientific topic
- `Takeways.md` — resolved pitfalls (blit, GUI vs test geometry, DFTB, **contact-surface z/sign/buffers**)
- `TEST_DESIGN.md` — test system design
- `TEST_RESULTS.md` (in `tests/`) — test results log
- `AGENTS/` — agent instructions, skills, protocols, workflows
- `HowTo/` — how-to guides (`FDBM_Compression_CoreMesh.md` — coremesh fit/usage recipe)
- `Reports/` — measurement/benchmark reports (`FDBM_CoreMesh_Compression_Benchmark_2026-10-09.md` — dense GridFF vs coremesh disk/speed)
- `Tasks/` — task design documents (e.g. `ReactionCoordinateExtension_Design.md`)
- `Reports/` — durable scientific handoffs (e.g. Fukui panel ES notes)
- `TopicalAudit/` — per-topic implementation maps (e.g. `AFM_FDBM.md`)
- `Topics/AFM/ContactSurface_Static.md` — **quasi-2D AFM field** (separable + PIC): API, tutorial, parity
- `Topics/AFM/ContactSurface_Elastic.md` — elastic extension (future)
- `Tasks/ContactSurface_PME_ParallelPlan.md` — **contact_pme** particle-mesh plan (PAW split, mesh+core, harness packet)
- `Reports/ContactPME_PAW_AFM_MemSpeed_2026-08-11.md` — memory/speed report; local-kernel SCAN + GPU mesh FIT
- `Reports/ContactPME_Split_Rcut_Locality_2026-10-04.md` — split mechanics (PAW=damping), Rcut=Δ_b sweep (residual dead by ~4 Å → r_b is locality knob), mesh-first-residual failure, layer pruning
- `Reports/ContactPME_Supersample_Scale_2026-10-04.md` — fit vs scan scale, GridFF voxel build, 1×1×1 spline sufficient (USER 2026-10-04)
- `Reports/ContactPME_RelaxQuasiNewton_Sph_2026-10-03.md` — opt-in quasi-Newton and sphere-constrained Newton (`relax_mode='qn'|'sph'`); graphene size sweep, tile sphere vs local/bucket (USER 2026-10-04)
- `TopicalAudit/AFM_ContactSurface.md` — contact surface + contact_pme implementation map
- `Topics/ForceFields/LFF_ProjectiveRelax.md` — LFF projective Jacobi (springs + FAF outer); 3rd relax path
- `Topics/Vibrations.md` — normal-mode analysis (Hessian, GUI, units, tests)
- `Topics/ReactionCoordinateScan.md` — H-bond RC scan, pm-NEB, ScanDataset, ESP animation
- `Tasks/PerfBenchmark_Relaxation.md` — UFF/SPFF/LFF relax perf + PTCDA+FAF session log
- `Ideas/` — research ideas
- Various topic-specific `.md` files (forcefields, topology, surfaces, AFM, GUI)
