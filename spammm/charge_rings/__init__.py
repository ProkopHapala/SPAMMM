"""spammm.charge_rings — reusable charge-ring (Coulomb-ring) fitting package.

System-agnostic: no experiment names, dataset paths, fitted seeds, or
owner defaults anywhere in this package. All inputs arrive as explicit
arguments (arrays, geometry dicts, parameter dicts). See README.md.

Layered modules (dependencies point downward only):

    io            bias-stack loading ('<mV>mv.txt' dirs, tif stacks, npz)
    fields        exact tip-electrostatics isosurface field & inversion
    surface       shared ring-surface geometry: xy rings, xV/yV/diag cuts,
                  environment copies (THE xy+xV-are-one-surface SSOT)
    ridges        steerable ridge filter, arm assignment (xV measurement)
    detect        matched-filter ring-centre detection (CPU)
    detect_torch  optional CUDA-batched detection backend
    sites         lattice/sites measurement helpers on registered geometry
    twoarms       two-arm xV decomposition -> seed fit
    fit_seed      staged seeding pipeline (axis bootstrap -> body fit)
    arcfit        typed-arc / control-point refinement
    arcs          exclusive-arc support, ridge-lock geometry primitives
    fit_ridgelock joint xy+xV ridge-lock objective (the best-method core)
    fit_iso       exact-isosurface promotion + guide/simulator export
    multibasis    multi-basis conditional-copy + vector-contact fitting
    pme_clusters  fixed-parameter finite-cluster PME8 reproduction engine
    fit_review / guide_curves / overview   review plotting (no fitting logic)
    multipole_cl  optional OpenCL multipole chord evaluation

Importing any module is cheap: no GPU kernels, data loading, or
simulations at import time.
"""

__version__ = '0.1.0'
