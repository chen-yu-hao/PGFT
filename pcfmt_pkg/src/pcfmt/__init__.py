"""PC-FMT v2: Pair-Canonical Fermionic Hypermatching Theory & Intruder-Free PC-FMT(T).

Standalone first-principles multireference electronic structure package with
zero DFT, zero libxc, zero real-space quadrature grids, and zero active-space picking.
"""

from __future__ import annotations

from pcfmt.api import PCFMTResult, backend_info, run_pcfmt
from pcfmt.localization import (
    DEFAULT_LOCALIZATION_SEED,
    OrbitalPartition,
    fragment_additive_partition,
    localize_deterministic,
    localize_vrem_ex2v,
    make_partition,
)
from pcfmt.solver import has_cpp_backend, has_cuda_backend, resolve_backend

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "PCFMTResult",
    "OrbitalPartition",
    "DEFAULT_LOCALIZATION_SEED",
    "run_pcfmt",
    "backend_info",
    "has_cpp_backend",
    "has_cuda_backend",
    "resolve_backend",
    "make_partition",
    "fragment_additive_partition",
    "localize_deterministic",
    "localize_vrem_ex2v",
]
