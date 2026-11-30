"""Ergonomic, PySCF-native public API for PC-FMT v2 and Intruder-Free PC-FMT(T)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple

from pyscf import gto

from pcfmt.localization import DEFAULT_LOCALIZATION_SEED
from pcfmt.solver import get_backend_info, solve_pcfmt_v2


@dataclass
class PCFMTResult:
    """Structured result returned by :func:`run_pcfmt`."""

    energy: float
    energy_v2: float
    energy_t: float
    e_spin: float
    de_dyn: float
    de_t: float
    s2: float
    target_s2: float
    converged: bool
    gnorm_l12: float
    gnorm_l3: float
    tr_rdm1: float
    tr_rdm2: float
    occ_min: float
    occ_max: float
    n_dyn: int
    n_ao: int
    n_elec: Tuple[int, int]
    method: str
    backend: str
    n_threads: Optional[int]
    gauge: str
    time_s: float
    time_l12_s: float
    time_l3_s: float
    time_t_s: float
    triples_info: Optional[Dict[str, Any]] = None
    state: Optional[Dict[str, Any]] = None

    @property
    def spin_error(self) -> float:
        """Absolute deviation ``|<S^2> - S(S+1)|``."""
        return abs(self.s2 - self.target_s2)

    def to_dict(self, include_state: bool = False) -> Dict[str, Any]:
        """Serialize scalar and diagnostic fields to a JSON-friendly dictionary."""
        d = asdict(self)
        d["n_elec"] = list(self.n_elec)
        if not include_state:
            d.pop("state", None)
        return d

    def summary(self) -> str:
        """Return a concise multi-line summary of energies and convergence diagnostics."""
        lines = [
            f"PC-FMT {self.method} [{self.backend}]  (N_AO={self.n_ao}, nelec={self.n_elec}, n_dyn={self.n_dyn})",
            f"  E_spin (L1+2) : {self.e_spin: .10f} Ha  (|g12|={self.gnorm_l12:.2e}, {self.time_l12_s:.3f}s)",
            f"  dE_dyn (L3)   : {self.de_dyn * 1000.0:+10.4f} mHa (|g3| ={self.gnorm_l3:.2e}, {self.time_l3_s:.3f}s)",
            f"  E_v2          : {self.energy_v2: .10f} Ha",
        ]
        if self.method == "v2_t":
            lines.append(
                f"  dE_(T)        : {self.de_t * 1000.0:+10.4f} mHa ({self.time_t_s:.3f}s)"
            )
            lines.append(f"  E_v2(T)       : {self.energy_t: .10f} Ha")
        lines.append(
            f"  <S^2>         : {self.s2:.12f} (target {self.target_s2:.6f}, err={self.spin_error:.2e})"
        )
        lines.append(
            f"  Status        : {'CONVERGED' if self.converged else 'NOT CONVERGED'} "
            f"(gauge={self.gauge}, total={self.time_s:.3f}s)"
        )
        return "\n".join(lines)


def backend_info() -> Dict[str, Any]:
    """Return available computational backends (C++20/OpenMP, CUDA FP64, JAX FP64)."""
    return get_backend_info()


def run_pcfmt(
    mol: gto.Mole,
    method: str = "v2_t",
    backend: str = "auto",
    n_threads: Optional[int] = None,
    verbose: int = 0,
    gtol_l12: float = 1e-9,
    return_state: bool = False,
    seed: int = DEFAULT_LOCALIZATION_SEED,
) -> PCFMTResult:
    """Run Pair-Canonical Fermionic Hypermatching Theory (``PC-FMT v2`` or ``PC-FMT v2(T)``).

    Parameters
    ----------
    mol:
        A built :class:`pyscf.gto.Mole` object.
    method:
        ``"v2_t"`` (default) for ``PC-FMT v2`` + Intruder-Free ``PC-FMT(T)`` connected triples,
        or ``"v2"`` for variational ``PC-FMT v2`` base without triples.
    backend:
        ``"auto"`` (prefers CUDA FP64 if available, else C++20/OpenMP, else bundled JAX FP64),
        ``"cpp"`` (C++20/OpenMP + BLAS), ``"cuda"`` (CUDA/cuBLAS FP64), or ``"jax"`` (JAX FP64 reference).
    n_threads:
        Optional OpenMP thread count for the C++20 backend (restored after the call).
    verbose:
        Verbosity level (``0`` silent, ``>= 1`` prints energy and timing summary).
    gtol_l12:
        Layer 1+2 infinity-norm gradient convergence tolerance (Hartree).
    return_state:
        If ``True``, attaches internal solver state (``part``, ``l12``, ``sys3``, ``l3``) to
        ``result.state``.
    seed:
        Deterministic fixed seed for orbital localization symmetry-breaking.

    Returns
    -------
    PCFMTResult
        Typed result object containing total energies, energy components, ``<S^2>``,
        RDM traces, gradient norms, and timings.
    """
    m = str(method).strip().lower()
    if m not in ("v2", "v2_t"):
        raise ValueError(f"Unsupported method={method!r}. Expected 'v2' or 'v2_t'.")
    if not isinstance(mol, gto.Mole):
        raise TypeError(f"Expected a built pyscf.gto.Mole instance, got {type(mol).__name__}.")
    if not getattr(mol, "_built", False):
        mol.build()

    with_triples = (m == "v2_t")
    raw = solve_pcfmt_v2(
        mol,
        verbose=int(verbose),
        v1_compat=False,
        with_triples=with_triples,
        gtol_l12=float(gtol_l12),
        return_state=bool(return_state),
        backend=backend,
        n_threads=n_threads,
        seed=int(seed),
    )

    return PCFMTResult(
        energy=float(raw["energy"]),
        energy_v2=float(raw["energy_v2"]),
        energy_t=float(raw["energy_t"]),
        e_spin=float(raw["e_spin"]),
        de_dyn=float(raw["de_dyn"]),
        de_t=float(raw["de_t"]),
        s2=float(raw["s2"]),
        target_s2=float(raw["target_s2"]),
        converged=bool(raw["converged"]),
        gnorm_l12=float(raw["gnorm_l12"]),
        gnorm_l3=float(raw["gnorm_l3"]),
        tr_rdm1=float(raw["tr_rdm1"]),
        tr_rdm2=float(raw["tr_rdm2"]),
        occ_min=float(raw["occ_min"]),
        occ_max=float(raw["occ_max"]),
        n_dyn=int(raw["n_dyn"]),
        n_ao=int(raw["n_ao"]),
        n_elec=(int(raw["n_elec"][0]), int(raw["n_elec"][1])),
        method=m,
        backend=str(raw["backend"]),
        n_threads=raw.get("n_threads"),
        gauge=str(raw["gauge"]),
        time_s=float(raw["time_s"]),
        time_l12_s=float(raw["time_l12_s"]),
        time_l3_s=float(raw["time_l3_s"]),
        time_t_s=float(raw["time_t_s"]),
        triples_info=raw.get("triples_info"),
        state=raw.get("state"),
    )
