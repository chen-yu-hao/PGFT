"""Deterministic orbital partitioning, fixed-seed localization, and EX2-V/EX2-O gauges.

This module implements:
  1. Automatic zero-active-space, fragment-additive orbital partitioning
     ``[C | G | O | U | E]`` (``OrbitalPartition``, ``fragment_additive_partition``).
  2. Deterministic fixed-seed Boys / Edmiston-Ruedenberg orbital localization
     (``localize_deterministic``) with canonical orbital sign and column ordering,
     eliminating BLAS-thread sensitivity near symmetry saddles and avoided crossings
     (such as ``BeH2/6-31G z = 3.00 bohr``).
  3. Smooth, strictly SO(3)-invariant, fragment-additive, parameter-free
     Exchange-Squared Virtual & SOMO Gauges (``EX2-O`` and ``EX2-V``), with
     optional C++20/OpenMP acceleration via ``_pcfmt_cpp``.

Pure wavefunction / integral operations only — zero DFT, zero libxc, zero grids.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Any, Iterator, List, Optional, Tuple

import numpy as np
import scipy.linalg
import scipy.optimize
from pyscf import gto, lib, lo, scf


DEFAULT_LOCALIZATION_SEED = 20261127


@contextlib.contextmanager
def _small_linalg_single_thread(enabled: bool = True, limit_omp: bool = True) -> Iterator[None]:
    """Run small-matrix PySCF/NumPy/SciPy operations single-threaded.

    Prevents OpenBLAS/OpenMP futex spinlock contention on multi-core Linux hosts
    and eliminates thread-dependent floating-point reduction jitter in SCF and
    orbital localization, while restoring the caller's thread pools on exit.
    """
    if not enabled:
        yield
        return
    with contextlib.ExitStack() as stack:
        if limit_omp:
            stack.enter_context(lib.with_omp_threads(1))
        try:
            from threadpoolctl import threadpool_limits  # type: ignore

            stack.enter_context(threadpool_limits(limits=1, user_api="blas"))
        except Exception:
            pass
        yield


def _try_load_cpp() -> Any:
    try:
        from pcfmt import _pcfmt_cpp  # type: ignore
        return _pcfmt_cpp
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# 1. Zero-Active-Space Orbital Partition
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OrbitalPartition:
    """Automatic zero-active-space MO partition ``[C | G | O | U | E]``."""

    n_mo: int
    n_alpha: int
    n_beta: int
    n_c: int   # unpaired doubly-occupied cores C
    n_p: int   # 1-to-1 correlated pairs P = {(g_I, u_I)}
    n_s: int   # high-spin alpha SOMOs O
    n_e: int   # external virtuals E

    @property
    def n_d(self) -> int:
        return self.n_beta

    @property
    def n_v(self) -> int:
        return self.n_mo - self.n_alpha

    @property
    def spin_s(self) -> float:
        return 0.5 * self.n_s

    @property
    def target_s2(self) -> float:
        s = self.spin_s
        return s * (s + 1.0)

    @property
    def c_idx(self) -> np.ndarray:
        return np.arange(0, self.n_c, dtype=int)

    @property
    def g_idx(self) -> np.ndarray:
        return np.arange(self.n_c, self.n_c + self.n_p, dtype=int)

    @property
    def o_idx(self) -> np.ndarray:
        return np.arange(self.n_c + self.n_p, self.n_alpha, dtype=int)

    @property
    def u_idx(self) -> np.ndarray:
        return np.arange(self.n_alpha, self.n_alpha + self.n_p, dtype=int)

    @property
    def e_idx(self) -> np.ndarray:
        return np.arange(self.n_alpha + self.n_p, self.n_mo, dtype=int)

    @property
    def n_occ_groups(self) -> int:
        return self.n_c + self.n_p + self.n_s

    @property
    def occ_group_orbitals(self) -> List[List[int]]:
        """Spatial MO indices in each occupied group (C, then P, then O)."""
        groups: List[List[int]] = []
        for c in self.c_idx:
            groups.append([int(c)])
        for i in range(self.n_p):
            groups.append([int(self.g_idx[i]), int(self.u_idx[i])])
        for w in self.o_idx:
            groups.append([int(w)])
        return groups

    @property
    def occ_group_types(self) -> List[str]:
        return (["C"] * self.n_c) + (["P"] * self.n_p) + (["O"] * self.n_s)


def make_partition(n_mo: int, n_alpha: int, n_beta: int) -> OrbitalPartition:
    if not (n_alpha >= n_beta >= 0):
        raise ValueError(f"Invalid electron counts: n_alpha={n_alpha}, n_beta={n_beta}")
    n_d = n_beta
    n_s = n_alpha - n_beta
    n_v = n_mo - n_alpha
    n_p = min(n_d, n_v)
    n_c = n_d - n_p
    n_e = n_v - n_p
    return OrbitalPartition(
        n_mo=int(n_mo),
        n_alpha=int(n_alpha),
        n_beta=int(n_beta),
        n_c=int(n_c),
        n_p=int(n_p),
        n_s=int(n_s),
        n_e=int(n_e),
    )


def connected_fragments(mol: gto.Mole, tol: float = 1e-10) -> List[List[int]]:
    """Return connected atom components of the AO overlap graph ``|S_{mu,nu}| > tol``."""
    natm = mol.natm
    if natm <= 1:
        return [list(range(natm))]
    S = mol.intor("int1e_ovlp")
    ao_slices = mol.aoslice_by_atom()
    adj = [[False] * natm for _ in range(natm)]
    for i in range(natm):
        i0, i1 = int(ao_slices[i, 2]), int(ao_slices[i, 3])
        adj[i][i] = True
        for j in range(i + 1, natm):
            j0, j1 = int(ao_slices[j, 2]), int(ao_slices[j, 3])
            if np.max(np.abs(S[i0:i1, j0:j1])) > tol:
                adj[i][j] = adj[j][i] = True
    visited = [False] * natm
    comps: List[List[int]] = []
    for i in range(natm):
        if not visited[i]:
            stack = [i]
            visited[i] = True
            comp: List[int] = []
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in range(natm):
                    if adj[u][v] and not visited[v]:
                        visited[v] = True
                        stack.append(v)
            comps.append(sorted(comp))
    return comps


def fragment_additive_partition(mol: gto.Mole, mf: scf.hf.SCF) -> OrbitalPartition:
    """Fragment-additive zero-active-space orbital partition.

    On every connected molecule, reduces identically to ``make_partition``.
    On strictly disconnected fragments ``A ... B``, computes
    ``n_p = sum_k min(n_d^(k), n_v^(k))`` to prevent cross-fragment pseudo-pairs
    and guarantee exact fragment additivity / size consistency.
    """
    n_a, n_b = mol.nelec
    n_mo = mol.nao
    base = make_partition(n_mo, n_a, n_b)
    if mol.natm <= 1 or base.n_p == 0:
        return base

    comps = connected_fragments(mol, tol=1e-10)
    if len(comps) <= 1:
        return base

    S = mol.intor("int1e_ovlp")
    ao_slices = mol.aoslice_by_atom()
    C = mf.mo_coeff
    C_d = C[:, :n_b]
    C_o = C[:, n_b:n_a]
    D_d = C_d @ C_d.T
    D_o = C_o @ C_o.T if n_a > n_b else np.zeros((n_mo, n_mo))
    DS_d = D_d @ S
    DS_o = D_o @ S
    n_p_sum = 0
    for comp in comps:
        aos = [a for atm in comp for a in range(int(ao_slices[atm, 2]), int(ao_slices[atm, 3]))]
        n_ao_k = len(aos)
        n_d_k = int(round(float(np.sum(np.diag(DS_d)[aos]))))
        n_s_k = int(round(float(np.sum(np.diag(DS_o)[aos]))))
        n_v_k = max(0, n_ao_k - n_d_k - n_s_k)
        n_p_sum += min(n_d_k, n_v_k)

    n_p = min(base.n_p, n_p_sum)
    return OrbitalPartition(
        n_mo=n_mo,
        n_alpha=n_a,
        n_beta=n_b,
        n_c=n_b - n_p,
        n_p=n_p,
        n_s=n_a - n_b,
        n_e=(n_mo - n_a) - n_p,
    )


# ---------------------------------------------------------------------------
# 2. Canonical Sign / Column Ordering & Deterministic Fixed-Seed Localization
# ---------------------------------------------------------------------------

def canonicalize_orbital_signs(C: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Fix each MO column's overall phase deterministically across BLAS thread counts.

    Finds the first AO index whose magnitude is within ``tol`` of the column maximum
    (robust against exact symmetry ties) and enforces a positive sign on that entry.
    """
    C_out = np.array(C, dtype=np.float64, copy=True)
    if C_out.ndim != 2 or C_out.shape[1] == 0:
        return C_out
    for col in range(C_out.shape[1]):
        v = C_out[:, col]
        amax = float(np.max(np.abs(v)))
        if amax < 1e-15:
            continue
        # First index achieving (nearly) the maximum magnitude breaks exact symmetry ties cleanly
        idxs = np.nonzero(np.abs(v) >= amax * (1.0 - 1e-7) - tol)[0]
        k = int(idxs[0]) if idxs.size > 0 else int(np.argmax(np.abs(v)))
        if v[k] < 0.0:
            C_out[:, col] = -v
    return C_out


def _boys_objective(mol: gto.Mole, X: np.ndarray) -> float:
    r_ao = mol.intor("int1e_r")
    tot = 0.0
    for axis in range(3):
        d = np.einsum("pi,pq,qi->i", X, r_ao[axis], X)
        tot += float(np.sum(d * d))
    return tot


def _er_objective(mol: gto.Mole, X: np.ndarray) -> float:
    """Exact Edmiston-Ruedenberg self-repulsion objective sum_i (ii|ii)."""
    # Compact O(N^4) contraction via PySCF ao2mo (no full MO ERI build needed)
    from pyscf import ao2mo

    nb = X.shape[1]
    if nb == 0:
        return 0.0
    eri_sub = ao2mo.restore(1, ao2mo.full(mol, X, verbose=0), nb)
    return float(np.sum(np.einsum("iiii->i", eri_sub)))


def _canonical_sort_localized_columns(mol: gto.Mole, X: np.ndarray) -> np.ndarray:
    """Sort localized orbitals canonically by (h_ii, r_x, r_y, r_z) to avoid thread-dependent permutations."""
    nb = X.shape[1]
    if nb <= 1:
        return canonicalize_orbital_signs(X)
    X_c = canonicalize_orbital_signs(X)
    h_ao = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    r_ao = mol.intor("int1e_r")
    h_diag = np.einsum("pi,pq,qi->i", X_c, h_ao, X_c)
    rx = np.einsum("pi,pq,qi->i", X_c, r_ao[0], X_c)
    ry = np.einsum("pi,pq,qi->i", X_c, r_ao[1], X_c)
    rz = np.einsum("pi,pq,qi->i", X_c, r_ao[2], X_c)
    # Round to 1e-8 so floating-point noise at 1e-15 never swaps degenerate symmetry partners
    keys = [
        (round(float(h_diag[i]), 7), round(float(rz[i]), 7), round(float(ry[i]), 7), round(float(rx[i]), 7), i)
        for i in range(nb)
    ]
    order = [k[-1] for k in sorted(keys)]
    return X_c[:, order]


def localize_deterministic(
    mol: gto.Mole,
    C: np.ndarray,
    method: str = "boys",
    seed: int = DEFAULT_LOCALIZATION_SEED,
    conv_tol: float = 1e-9,
    max_cycle: int = 100,
    n_starts: int = 2,
) -> np.ndarray:
    """Deterministic, thread-invariant Boys or Edmiston-Ruedenberg localization.

    Addresses multi-thread BLAS sensitivity near exact symmetry saddles (e.g.
    ``BeH2/6-31G z = 3.00 bohr``) by:
      1. Canonicalizing input MO column signs before generating starting rotations.
      2. Running deterministic multi-start seeds (canonical ``pi/8`` skew rotation
         plus a fixed-seed ``PCG64`` skew perturbation that breaks exact symmetry
         saddles identically on 1, 2, 4, or 8 threads) inside a single-threaded
         small-matrix context to avoid OpenBLAS/OpenMP contention and jitter.
      3. Selecting the strictly highest localization objective deterministically and
         canonicalizing output column phases & ordering.
      4. Separating strictly disconnected AO overlap fragments first so localization
         remains 100% fragment-additive and size-consistent.
    """
    n = C.shape[1]
    if n < 2:
        return canonicalize_orbital_signs(C)

    def _loc_block(Cb: np.ndarray) -> np.ndarray:
        Cb_c = canonicalize_orbital_signs(Cb)
        nb = Cb_c.shape[1]
        if nb < 2:
            return Cb_c

        ang = 0.39269908169872414  # pi/8: maximal |sin(4*theta)| = 1.0
        A_pi8 = np.zeros((nb, nb), dtype=np.float64)
        for i in range(nb - 1):
            A_pi8[i, i + 1] = ang
            A_pi8[i + 1, i] = -ang

        # Fixed-seed deterministic skew perturbation (depends ONLY on block size nb & seed)
        rng = np.random.default_rng(int(seed) + 97 * nb + (17 if method == "er" else 0))
        R = rng.normal(0.0, 1.0, size=(nb, nb))
        A_pert = 0.05 * (R - R.T) / math.sqrt(nb)

        start_mats = [Cb_c @ scipy.linalg.expm(A_pi8)]
        if n_starts >= 2:
            start_mats.append(Cb_c @ scipy.linalg.expm(A_pi8 + A_pert))

        best_C: Optional[np.ndarray] = None
        best_obj = -1e300
        with _small_linalg_single_thread(enabled=True):
            for C0 in start_mats:
                try:
                    loc = lo.ER(mol, C0) if method == "er" else lo.Boys(mol, C0)
                    loc.init_guess = None
                    loc.conv_tol = float(conv_tol)
                    loc.max_cycle = int(max_cycle)
                    loc.verbose = 0
                    C_cand = loc.kernel()
                except Exception:
                    C_cand = C0
                obj = _er_objective(mol, C_cand) if method == "er" else _boys_objective(mol, C_cand)
                if best_C is None or obj > best_obj + 1e-9:
                    best_obj = obj
                    best_C = C_cand

        assert best_C is not None
        return _canonical_sort_localized_columns(mol, best_C)

    comps = connected_fragments(mol)
    if len(comps) > 1:
        S = mol.intor("int1e_ovlp")
        ao_slices = mol.aoslice_by_atom()
        C_c = canonicalize_orbital_signs(C)
        # Exact overlap-projector fragment split first (100% deterministic, no Boys randomness!)
        frag_blocks: List[np.ndarray] = []
        tot_cols = 0
        for comp in comps:
            aos = [a for atm in comp for a in range(int(ao_slices[atm, 2]), int(ao_slices[atm, 3]))]
            P_k = C_c[aos, :].T @ S[np.ix_(aos, aos)] @ C_c[aos, :]
            P_k = 0.5 * (P_k + P_k.T)
            evals, evecs = np.linalg.eigh(P_k)
            keep = evals > 0.5
            if np.any(keep):
                Mk = C_c @ evecs[:, keep]
                Mk_clean = np.zeros_like(Mk)
                Mk_clean[aos, :] = Mk[aos, :]
                ov = Mk_clean.T @ S @ Mk_clean
                ev_o, V_o = np.linalg.eigh(0.5 * (ov + ov.T))
                Mk_clean = Mk_clean @ (V_o @ np.diag(1.0 / np.sqrt(np.maximum(ev_o, 1e-15))) @ V_o.T)
                frag_blocks.append(Mk_clean)
                tot_cols += Mk_clean.shape[1]

        if tot_cols == n:
            return np.hstack([_loc_block(Mk) for Mk in frag_blocks])

        # Fallback if a subspace spans fragments non-trivially
        C_sep = C_c.copy()
        try:
            b0 = lo.Boys(mol, C_c)
            b0.conv_tol = 1e-11
            b0.max_cycle = 250
            b0.verbose = 0
            C_sep = b0.kernel()
        except Exception:
            pass
        frag_cols: List[List[int]] = [[] for _ in comps]
        SC = S @ C_sep
        for col in range(n):
            weights = [
                float(np.sum(C_sep[aos, col] * SC[aos, col]))
                for comp in comps
                for aos in [[a for atm in comp for a in range(int(ao_slices[atm, 2]), int(ao_slices[atm, 3]))]]
            ]
            frag_cols[int(np.argmax(weights))].append(col)
        return np.hstack([_loc_block(C_sep[:, cols]) for cols in frag_cols if cols])

    return _loc_block(C)


def localize_vrem_post_l12(mol: gto.Mole, C: np.ndarray, part: OrbitalPartition) -> np.ndarray:
    """Legacy v1 post-L1+2 ``V_rem`` localization (used ONLY when ``v1_compat=True``)."""
    if part.n_e < 2:
        return C
    C_new = C.copy()
    Ce = C[:, part.e_idx]
    comps = connected_fragments(mol)

    def _boys_multi_atom(M: np.ndarray) -> np.ndarray:
        if M.shape[1] < 2:
            return M
        try:
            b1 = lo.Boys(mol, M)
            b1.conv_tol = 1e-10
            b1.max_cycle = 250
            b1.verbose = 0
            M1 = b1.kernel()
            M2 = localize_deterministic(mol, M, method="boys")
            return M1 if _boys_objective(mol, M1) >= _boys_objective(mol, M2) else M2
        except Exception:
            return M

    if len(comps) == 1:
        if len(comps[0]) >= 2:
            C_new[:, part.e_idx] = _boys_multi_atom(Ce)
        else:
            h_ao = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
            _, U = np.linalg.eigh(Ce.T @ h_ao @ Ce)
            C_new[:, part.e_idx] = canonicalize_orbital_signs(Ce @ U)
        return C_new

    S = mol.intor("int1e_ovlp")
    h_ao = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    ao_slices = mol.aoslice_by_atom()
    C_sep = Ce.copy()
    try:
        b0 = lo.Boys(mol, Ce)
        b0.conv_tol = 1e-10
        b0.max_cycle = 250
        b0.verbose = 0
        C_sep = b0.kernel()
    except Exception:
        pass
    frag_cols: List[List[int]] = [[] for _ in comps]
    SC = S @ C_sep
    for col in range(C_sep.shape[1]):
        weights = []
        for comp in comps:
            aos = [a for atm in comp for a in range(int(ao_slices[atm, 2]), int(ao_slices[atm, 3]))]
            weights.append(float(np.sum(C_sep[aos, col] * SC[aos, col])))
        frag_cols[int(np.argmax(weights))].append(col)
    out_blocks = []
    for comp, cols in zip(comps, frag_cols):
        if not cols:
            continue
        Mb = C_sep[:, cols]
        if len(comp) >= 2:
            out_blocks.append(_boys_multi_atom(Mb))
        else:
            _, U = np.linalg.eigh(Mb.T @ h_ao @ Mb)
            out_blocks.append(canonicalize_orbital_signs(Mb @ U))
    C_new[:, part.e_idx] = np.hstack(out_blocks)
    return C_new


# ---------------------------------------------------------------------------
# 3. Initial Orbital Gauges (Deterministic, Zero Active Space)
# ---------------------------------------------------------------------------

def make_uno_orbitals(mol: gto.Mole, mf: scf.hf.SCF) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Broken-symmetry UHF Natural Orbitals (Pulay-Hamilton UNO) when UHF < RHF."""
    if mol.spin != 0:
        return None
    na, nb = mol.nelec
    n_mo = mol.nao
    if na == 0 or na >= n_mo:
        return None
    C = canonicalize_orbital_signs(mf.mo_coeff)
    Ca, Cb = C.copy(), C.copy()
    k = min(3, na, n_mo - na)
    inv_s2 = 1.0 / math.sqrt(2.0)
    for m in range(k):
        i, a = na - 1 - m, na + m
        Ca[:, i] = (C[:, i] + C[:, a]) * inv_s2
        Ca[:, a] = (C[:, i] - C[:, a]) * inv_s2
        Cb[:, i] = (C[:, i] - C[:, a]) * inv_s2
        Cb[:, a] = (C[:, i] + C[:, a]) * inv_s2
    dm_a = Ca[:, :na] @ Ca[:, :na].T
    dm_b = Cb[:, :nb] @ Cb[:, :nb].T

    with _small_linalg_single_thread(enabled=(n_mo <= 32)):
        mf_u = scf.UHF(mol)
        mf_u.conv_tol = 1e-10
        mf_u.max_cycle = 200
        mf_u.verbose = 0
        mf_u.kernel(dm0=(dm_a, dm_b))

        mf_u2 = scf.UHF(mol)
        mf_u2.conv_tol = 1e-10
        mf_u2.max_cycle = 200
        mf_u2.verbose = 0
        mf_u2.kernel()
        if mf_u2.converged:
            for _ in range(2):
                try:
                    mo1, _, stable, _ = mf_u2.stability(external=False, return_status=True)
                    if stable:
                        break
                    mf_u2.kernel(dm0=mf_u2.make_rdm1(mo1, mf_u2.mo_occ))
                except Exception:
                    break
    if mf_u2.converged and ((not mf_u.converged) or mf_u2.e_tot < mf_u.e_tot - 1e-10):
        mf_u = mf_u2

    if (not mf_u.converged) or (mf_u.e_tot >= mf.e_tot - 1e-5):
        return None
    S = mol.intor("int1e_ovlp")
    ev, V = np.linalg.eigh(S)
    Sh = V @ np.diag(np.sqrt(np.maximum(ev, 1e-15))) @ V.T
    Sh_inv = V @ np.diag(1.0 / np.sqrt(np.maximum(ev, 1e-15))) @ V.T
    da, db = mf_u.make_rdm1()
    occ, U = np.linalg.eigh(Sh @ (da + db) @ Sh)
    idx = np.argsort(-occ)
    C_uno = canonicalize_orbital_signs(Sh_inv @ U[:, idx])
    fa, fb = mf_u.get_fock()
    return C_uno, 0.5 * (fa + fb)


def pair_orbitals_hungarian(
    mol: gto.Mole,
    fock_ao: np.ndarray,
    C_occ_d: np.ndarray,
    C_somo: np.ndarray,
    C_virt: np.ndarray,
    part: OrbitalPartition,
    localize_virt: bool = True,
    gap_weighted: bool = True,
    reverse_energy: bool = False,
    seed: int = DEFAULT_LOCALIZATION_SEED,
    B_ao: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Match ``n_p = min(n_d, n_v)`` pairs ``(g_I, u_I)`` and order as ``[C | G | O | U | E]``."""
    n_d, n_p, n_v = part.n_d, part.n_p, part.n_v
    C_occ_d = canonicalize_orbital_signs(C_occ_d)
    C_somo = canonicalize_orbital_signs(C_somo)
    if n_p == 0:
        return np.hstack([x for x in [C_occ_d, C_somo, canonicalize_orbital_signs(C_virt)] if x.shape[1] > 0])

    Cv = canonicalize_orbital_signs(C_virt)
    if localize_virt and n_v >= 2:
        if n_v > 8:
            Cv = localize_deterministic(mol, Cv, method="boys", seed=seed, conv_tol=1e-7, max_cycle=50, n_starts=1)
        else:
            Cv = localize_deterministic(mol, Cv, method="boys", seed=seed)

    if reverse_energy:
        matched_occ = list(range(n_d - 1, n_d - 1 - n_p, -1))
        unmatched_occ = list(range(0, n_d - n_p))
        matched_virt = list(range(0, n_p))
        unmatched_virt = list(range(n_p, n_v))
    else:
        if B_ao is not None:
            # O(N_chol * M^2 * n_d) exchange matrix K_ov without touching M^4 eri_ao!
            n_chol, n_ao = B_ao.shape[0], B_ao.shape[1]
            t1 = (B_ao.reshape(n_chol * n_ao, n_ao) @ C_occ_d).reshape(n_chol, n_ao, n_d)
            B_ov = np.einsum("Lmi,ma->Lia", t1, Cv, optimize=True)
            K_ov = np.einsum("Lia,Lia->ia", B_ov, B_ov)
        else:
            eri_ao = mol.intor("int2e", aosym="s1")
            t1 = np.einsum("pi,pqrs->iqrs", C_occ_d, eri_ao, optimize=True)
            t2 = np.einsum("qa,iqrs->iars", Cv, t1, optimize=True)
            K_ov = np.einsum("ri,sa,iars->ia", C_occ_d, Cv, t2, optimize=True)

        if gap_weighted:
            eps_o = np.diag(C_occ_d.T @ fock_ao @ C_occ_d)
            eps_v = np.diag(Cv.T @ fock_ao @ Cv)
            gap = np.maximum(eps_v[None, :] - eps_o[:, None], 0.0) + 0.02
            score = (K_ov ** 2) / gap
        else:
            score = K_ov

        # Round to 1e-11 for thread-deterministic Hungarian tie-breaking
        score_det = np.round(score, 11)
        row_ind, col_ind = scipy.optimize.linear_sum_assignment(-score_det)
        order = np.argsort(-score_det[row_ind, col_ind], kind="mergesort")[:n_p]
        row_ind, col_ind = row_ind[order], col_ind[order]
        matched_occ = list(row_ind)
        unmatched_occ = [i for i in range(n_d) if i not in set(matched_occ)]
        matched_virt = list(col_ind)
        unmatched_virt = [a for a in range(n_v) if a not in set(matched_virt)]

    blocks = []
    if unmatched_occ:
        blocks.append(C_occ_d[:, unmatched_occ])
    blocks.append(C_occ_d[:, matched_occ])
    if C_somo.shape[1] > 0:
        blocks.append(C_somo)
    blocks.append(Cv[:, matched_virt])
    if unmatched_virt:
        blocks.append(Cv[:, unmatched_virt])
    return np.hstack(blocks)


def generate_initial_gauges(
    mol: gto.Mole,
    mf: scf.hf.SCF,
    part: OrbitalPartition,
    seed: int = DEFAULT_LOCALIZATION_SEED,
    B_ao: Optional[np.ndarray] = None,
) -> List[Tuple[str, np.ndarray]]:
    """Generate deterministic multi-gauge initial MO guesses ``[C | G | O | U | E]``."""
    gauges: List[Tuple[str, np.ndarray]] = []
    C_hf = canonicalize_orbital_signs(mf.mo_coeff)
    fock_ao = mf.get_fock()
    n_d, n_s, n_p, n_v = part.n_d, part.n_s, part.n_p, part.n_v
    C_occ_d = C_hf[:, :n_d]
    C_somo = C_hf[:, n_d : n_d + n_s]
    C_virt = C_hf[:, n_d + n_s :]

    # Gauge 1: Deterministic ER localized occupied + valence-virtual ER
    Co_er = localize_deterministic(mol, C_occ_d, method="er", seed=seed) if n_d >= 2 else C_occ_d.copy()
    if n_p >= 2 and n_v >= n_p:
        Cv_er = np.hstack([localize_deterministic(mol, C_virt[:, :n_p], method="er", seed=seed), C_virt[:, n_p:]])
    else:
        Cv_er = C_virt.copy()
    gauges.append((
        "er_val",
        pair_orbitals_hungarian(mol, fock_ao, Co_er, C_somo, Cv_er, part, localize_virt=False, gap_weighted=True, seed=seed, B_ao=B_ao),
    ))

    # Gauge 2: Deterministic Boys localized (all occ + all virt)
    Co_boys = localize_deterministic(mol, C_occ_d, method="boys", seed=seed) if n_d >= 2 else C_occ_d.copy()
    gauges.append((
        "boys_mp2",
        pair_orbitals_hungarian(mol, fock_ao, Co_boys, C_somo, C_virt, part, localize_virt=True, gap_weighted=True, seed=seed, B_ao=B_ao),
    ))

    # Gauge 3: Reverse-energy canonical (HOMO<->LUMO; captures avoided crossings & D4h degeneracy cleanly!)
    if n_p >= 2:
        C_rev = pair_orbitals_hungarian(
            mol, fock_ao, C_occ_d, C_somo, C_virt, part,
            localize_virt=False, reverse_energy=True, seed=seed, B_ao=B_ao,
        )
        gauges.append(("canon_rev", C_rev))
        # Gauge 3b: Deterministic fixed-seed symmetry-broken reverse-canonical gauge
        # Escapes exact point-group saddles (e.g. C2v avoided crossing at BeH2/6-31G z=3.00)
        # deterministically across all BLAS/OpenMP thread counts while preserving exact
        # fragment additivity (since disconnected dimers build gauges per fragment).
        if len(connected_fragments(mol)) == 1 and mol.natm >= 2:
            rng_sb = np.random.default_rng(int(seed) + 7919 + 131 * part.n_mo)
            R_sb = rng_sb.normal(0.0, 1.0, size=(part.n_mo, part.n_mo))
            A_sb = 0.05 * (R_sb - R_sb.T) / math.sqrt(part.n_mo)
            gauges.append(("canon_rev_sb", C_rev @ scipy.linalg.expm(A_sb)))

    # Gauge 4: Symmetry-enforced RHF (or canon_mp2 if C1)
    added_sym = False
    if mol.spin == 0 and 2 <= mol.natm <= 6:
        try:
            mol_sym = gto.Mole()
            mol_sym.atom = mol.atom
            mol_sym.basis = mol.basis
            mol_sym.charge = mol.charge
            mol_sym.spin = mol.spin
            mol_sym.unit = mol.unit
            mol_sym.symmetry = True
            mol_sym.verbose = 0
            mol_sym.build()
            if mol_sym.topgroup != "C1":
                with _small_linalg_single_thread(enabled=(mol.nao <= 32)):
                    mf_sym = scf.RHF(mol_sym)
                    mf_sym.conv_tol = 1e-11
                    mf_sym.max_cycle = 200
                    mf_sym.verbose = 0
                    mf_sym.kernel()
                if mf_sym.converged:
                    Cs = canonicalize_orbital_signs(mf_sym.mo_coeff)
                    fs = mf_sym.get_fock()
                    gauges.append((
                        "sym_mp2",
                        pair_orbitals_hungarian(
                            mol, fs, Cs[:, :n_d], Cs[:, n_d : n_d + n_s], Cs[:, n_d + n_s :],
                            part, localize_virt=False, gap_weighted=True, seed=seed, B_ao=B_ao,
                        ),
                    ))
                    added_sym = True
        except Exception:
            pass
    if not added_sym:
        gauges.append((
            "canon_mp2",
            pair_orbitals_hungarian(mol, fock_ao, C_occ_d, C_somo, C_virt, part, localize_virt=False, gap_weighted=True, seed=seed, B_ao=B_ao),
        ))

    # Gauge 5: Broken-symmetry UHF Natural Orbitals (UNO) + active-block deterministic ER
    uno = make_uno_orbitals(mol, mf)
    if uno is not None:
        C_uno, f_uno = uno
        n_c = part.n_c
        if n_p >= 2:
            Co_act = localize_deterministic(mol, C_uno[:, n_c:n_d], method="er", seed=seed)
            Co_u = np.hstack([C_uno[:, :n_c], Co_act]) if n_c > 0 else Co_act
        else:
            Co_u = C_uno[:, :n_d]
        Cv_u0 = C_uno[:, n_d + n_s :]
        if n_p >= 2 and n_v >= n_p:
            Cv_u = np.hstack([localize_deterministic(mol, Cv_u0[:, :n_p], method="er", seed=seed), Cv_u0[:, n_p:]])
        else:
            Cv_u = Cv_u0
        gauges.append((
            "uno_er",
            pair_orbitals_hungarian(
                mol, f_uno, Co_u, C_uno[:, n_d : n_d + n_s], Cv_u,
                part, localize_virt=False, gap_weighted=True, seed=seed, B_ao=B_ao,
            ),
        ))

    return gauges


def generate_fragment_direct_sum_gauges(
    mol: gto.Mole,
    mf: scf.hf.SCF,
    part: OrbitalPartition,
    seed: int = DEFAULT_LOCALIZATION_SEED,
) -> Optional[List[Tuple[str, np.ndarray]]]:
    """Block-diagonal direct-sum initial guesses on strictly disconnected fragments."""
    comps = connected_fragments(mol)
    if len(comps) <= 1:
        return None
    S = mol.intor("int1e_ovlp")
    ao_slices = mol.aoslice_by_atom()
    dm = mf.make_rdm1()
    if isinstance(dm, np.ndarray) and dm.ndim == 2:
        dm_a = 0.5 * dm
        dm_b = 0.5 * dm
    else:
        dm_a, dm_b = dm[0], dm[1]

    frag_info = []
    tot_c = tot_p = tot_s = tot_e = 0
    for comp in comps:
        aos = [a for atm in comp for a in range(int(ao_slices[atm, 2]), int(ao_slices[atm, 3]))]
        S_k = S[np.ix_(aos, aos)]
        na_f = float(np.trace(dm_a[np.ix_(aos, aos)] @ S_k))
        nb_f = float(np.trace(dm_b[np.ix_(aos, aos)] @ S_k))
        na_k, nb_k = int(round(na_f)), int(round(nb_f))
        if abs(na_f - na_k) > 1e-3 or abs(nb_f - nb_k) > 1e-3:
            return None
        atom_list_k = [(mol.atom_symbol(atm), tuple(mol.atom_coord(atm, unit="ANG"))) for atm in comp]
        mol_k = gto.Mole()
        mol_k.atom = atom_list_k
        mol_k.basis = mol.basis
        mol_k.spin = abs(na_k - nb_k)
        mol_k.charge = int(sum(mol.atom_charge(atm) for atm in comp)) - (na_k + nb_k)
        mol_k.unit = "Angstrom"
        mol_k.verbose = 0
        mol_k.build()
        if mol_k.nao != len(aos):
            return None
        with _small_linalg_single_thread(enabled=(mol_k.nao <= 32)):
            mf_k = scf.RHF(mol_k) if mol_k.spin == 0 else scf.ROHF(mol_k)
            mf_k.conv_tol = 1e-12
            mf_k.max_cycle = 200
            mf_k.verbose = 0
            mf_k.kernel()
        part_k = fragment_additive_partition(mol_k, mf_k)
        gauges_k = generate_initial_gauges(mol_k, mf_k, part_k, seed=seed)
        frag_info.append((aos, part_k, gauges_k))
        tot_c += part_k.n_c
        tot_p += part_k.n_p
        tot_s += part_k.n_s
        tot_e += part_k.n_e

    if (tot_c, tot_p, tot_s, tot_e) != (part.n_c, part.n_p, part.n_s, part.n_e):
        return None

    def _assemble_direct_sum(chosen: List[Tuple[str, np.ndarray]]) -> Tuple[str, np.ndarray]:
        n_mo = part.n_mo
        C_c, C_g, C_o, C_u, C_e = [], [], [], [], []
        names = []
        for (aos, pk, _), (gn, Ck) in zip(frag_info, chosen):
            names.append(gn)

            def _embed(sub: np.ndarray) -> np.ndarray:
                blk = np.zeros((n_mo, sub.shape[1]), dtype=np.float64)
                blk[aos, :] = sub
                return blk

            if pk.n_c > 0:
                C_c.append(_embed(Ck[:, pk.c_idx]))
            if pk.n_p > 0:
                C_g.append(_embed(Ck[:, pk.g_idx]))
            if pk.n_s > 0:
                C_o.append(_embed(Ck[:, pk.o_idx]))
            if pk.n_p > 0:
                C_u.append(_embed(Ck[:, pk.u_idx]))
            if pk.n_e > 0:
                C_e.append(_embed(Ck[:, pk.e_idx]))
        blocks = [np.hstack(lst) for lst in (C_c, C_g, C_o, C_u, C_e) if lst]
        return "+".join(names), np.hstack(blocks)

    n_frag = len(frag_info)
    out_gauges: List[Tuple[str, np.ndarray]] = []
    seen_names = set()
    max_g = max(len(fi[2]) for fi in frag_info)
    for gi in range(max_g):
        chosen = [fi[2][min(gi, len(fi[2]) - 1)] for fi in frag_info]
        name, C_sum = _assemble_direct_sum(chosen)
        if name not in seen_names:
            seen_names.add(name)
            out_gauges.append((name, C_sum))
    if n_frag == 2:
        g0_list, g1_list = frag_info[0][2], frag_info[1][2]
        for a in g0_list[:3]:
            for b in g1_list[:3]:
                name, C_sum = _assemble_direct_sum([a, b])
                if name not in seen_names:
                    seen_names.add(name)
                    out_gauges.append((name, C_sum))
    return out_gauges


# ---------------------------------------------------------------------------
# 4. C^inf-Smooth, Strictly SO(3)-Invariant Exchange-Squared Gauge (EX2-O/EX2-V)
# ---------------------------------------------------------------------------

def ex2v_value_and_grad_kappa(
    M: np.ndarray,
    C_act: np.ndarray,
    B_ao: np.ndarray,
    backend: str = "auto",
) -> Tuple[float, np.ndarray]:
    """Evaluate EX2-V objective ``J_EX2(M)`` and exact Riemannian gradient ``dJ/dkappa|_{0}``."""
    M_c = np.ascontiguousarray(M, dtype=np.float64)
    C_act_c = np.ascontiguousarray(C_act, dtype=np.float64)
    B_ao_c = np.ascontiguousarray(B_ao, dtype=np.float64)
    n_e = M_c.shape[1]
    if n_e < 2:
        return 0.0, np.zeros((0,), dtype=np.float64)

    if backend in ("auto", "cpp", "cuda"):
        cpp_mod = _try_load_cpp()
        if cpp_mod is not None and hasattr(cpp_mod, "ex2v_value_and_grad_kappa"):
            jv, gk = cpp_mod.ex2v_value_and_grad_kappa(M_c, C_act_c, B_ao_c)
            return float(jv), np.asarray(gk, dtype=np.float64)

    n_chol, n_ao = B_ao_c.shape[0], B_ao_c.shape[1]
    n_act = C_act_c.shape[1]
    B_flat = B_ao_c.reshape(n_chol * n_ao, n_ao)
    t_e = (B_flat @ M_c).reshape(n_chol, n_ao, n_e)
    B_ee = np.einsum("Lma,mb->Lab", t_e, M_c, optimize=True)
    B_ea = np.einsum("Lma,mp->Lap", t_e, C_act_c, optimize=True) if n_act > 0 else np.zeros((n_chol, n_e, 0))

    K_ee = np.einsum("Lab,Lab->ab", B_ee, B_ee)
    K_ea = np.einsum("Lap,Lap->ap", B_ea, B_ea) if n_act > 0 else np.zeros((n_e, 0))
    J_val = float(np.sum(K_ee * K_ee) + 2.0 * np.sum(K_ea * K_ea))

    W_ee = (B_ee * K_ee[None, :, :]).transpose(1, 0, 2).reshape(n_e, n_chol * n_e)
    X_ee = B_ee.transpose(1, 0, 2).reshape(n_e, n_chol * n_e)
    M_tot = W_ee @ X_ee.T
    if n_act > 0:
        W_ea = (B_ea * K_ea[None, :, :]).transpose(1, 0, 2).reshape(n_e, n_chol * n_act)
        X_ea = B_ea.transpose(1, 0, 2).reshape(n_e, n_chol * n_act)
        M_tot = M_tot + W_ea @ X_ea.T

    iu, ju = np.triu_indices(n_e, k=1)
    grad_kap = -8.0 * (M_tot[iu, ju] - M_tot[ju, iu])
    return J_val, grad_kap


def _optimize_ex2v_block(
    mol: gto.Mole,
    M: np.ndarray,
    C_act: np.ndarray,
    B_ao: np.ndarray,
    h_ao: np.ndarray,
    backend: str = "auto",
) -> np.ndarray:
    """Maximize ``J_EX2(U)`` over ``U in O(n_ek)`` on one connected fragment block."""
    M = canonicalize_orbital_signs(M)
    n_ek = M.shape[1]
    if n_ek < 2:
        return M.copy()
    n_chol, n_ao = B_ao.shape[0], B_ao.shape[1]
    n_act = C_act.shape[1]

    cpp_mod = _try_load_cpp() if backend in ("auto", "cpp", "cuda") else None
    use_cpp_cayley = cpp_mod is not None and hasattr(cpp_mod, "ex2v_cayley_value_and_grad")

    B_flat = B_ao.reshape(n_chol * n_ao, n_ao)
    t_e0 = (B_flat @ M).reshape(n_chol, n_ao, n_ek)
    B_ee0 = np.einsum("Lma,mb->Lab", t_e0, M, optimize=True)
    B_ee0 = 0.5 * (B_ee0 + B_ee0.transpose(0, 2, 1))
    B_ea0 = np.einsum("Lma,mp->Lap", t_e0, C_act, optimize=True) if n_act > 0 else np.zeros((n_chol, n_ek, 0))

    iu_s, ju_s = np.triu_indices(n_ek)
    n_pair_ee = len(iu_s)
    if n_chol > n_pair_ee:
        _, R_ee = np.linalg.qr(B_ee0[:, iu_s, ju_s], mode="reduced")
        n_c_ee = R_ee.shape[0]
        B_ee_opt = np.zeros((n_c_ee, n_ek, n_ek), dtype=np.float64)
        B_ee_opt[:, iu_s, ju_s] = R_ee
        B_ee_opt[:, ju_s, iu_s] = R_ee
    else:
        n_c_ee = n_chol
        B_ee_opt = B_ee0

    if n_act > 0:
        B_ea_t0 = np.ascontiguousarray(B_ea0.transpose(0, 2, 1))
        if n_chol > n_act * n_ek:
            _, R_ea = np.linalg.qr(B_ea_t0.reshape(n_chol, n_act * n_ek), mode="reduced")
            n_c_ea = R_ea.shape[0]
            B_ea_t_opt = R_ea.reshape(n_c_ea, n_act, n_ek)
        else:
            n_c_ea = n_chol
            B_ea_t_opt = B_ea_t0
    else:
        n_c_ea = 0
        B_ea_t_opt = np.zeros((0, 0, n_ek), dtype=np.float64)

    iu, ju = np.triu_indices(n_ek, k=1)
    n_kap = len(iu)
    I_e = np.eye(n_ek, dtype=np.float64)

    def _maximize_from_U0(
        U_init: np.ndarray, n_passes: int = 3, maxiter: int = 200, ftol: float = 0.0, gtol: float = 1e-12
    ) -> Tuple[float, np.ndarray]:
        U_cur = U_init.copy()
        for _pass in range(n_passes):
            t_ee = (B_ee_opt.reshape(n_c_ee * n_ek, n_ek) @ U_cur).reshape(n_c_ee, n_ek, n_ek)
            Bee_c = np.ascontiguousarray(
                (np.ascontiguousarray(t_ee.transpose(0, 2, 1)).reshape(n_c_ee * n_ek, n_ek) @ U_cur).reshape(n_c_ee, n_ek, n_ek),
                dtype=np.float64,
            )
            Bee_c_flat = Bee_c.reshape(n_c_ee * n_ek, n_ek)
            Bea_tc_flat = np.ascontiguousarray(
                (B_ea_t_opt.reshape(n_c_ea * n_act, n_ek) @ U_cur) if n_act > 0 else np.zeros((0, n_ek), dtype=np.float64),
                dtype=np.float64,
            )
            Bea_tc = Bea_tc_flat.reshape(n_c_ea, n_act, n_ek) if n_act > 0 else np.zeros((0, 0, n_ek), dtype=np.float64)

            if use_cpp_cayley:
                def neg_obj_and_grad(kap: np.ndarray) -> Tuple[float, np.ndarray]:
                    neg_j, gk = cpp_mod.ex2v_cayley_value_and_grad(
                        np.ascontiguousarray(kap, dtype=np.float64), Bee_c, Bea_tc
                    )
                    return float(neg_j), np.asarray(gk, dtype=np.float64)
            else:
                def neg_obj_and_grad(kap: np.ndarray) -> Tuple[float, np.ndarray]:
                    K = np.zeros((n_ek, n_ek), dtype=np.float64)
                    K[iu, ju] = kap
                    K[ju, iu] = -kap
                    A = I_e - 0.5 * K
                    A_inv = np.linalg.inv(A)
                    U_loc = A_inv @ (I_e + 0.5 * K)

                    t1 = (Bee_c_flat @ U_loc).reshape(n_c_ee, n_ek, n_ek)
                    Bee_flat = np.ascontiguousarray(t1.transpose(0, 2, 1)).reshape(n_c_ee * n_ek, n_ek) @ U_loc
                    Bee = Bee_flat.reshape(n_c_ee, n_ek, n_ek)
                    K_ee = np.einsum("Lij,Lij->ij", Bee, Bee)
                    J_v = float(np.sum(K_ee * K_ee))

                    W_ee_flat = (Bee * K_ee[None, :, :]).reshape(n_c_ee * n_ek, n_ek)
                    M_tot = W_ee_flat.T @ Bee_flat

                    if n_act > 0:
                        Bea_t_flat = Bea_tc_flat @ U_loc
                        Bea_t = Bea_t_flat.reshape(n_c_ea, n_act, n_ek)
                        K_ea = np.einsum("Lpi,Lpi->pi", Bea_t, Bea_t)
                        J_v += 2.0 * float(np.sum(K_ea * K_ea))
                        W_ea_flat = (Bea_t * K_ea[None, :, :]).reshape(n_c_ea * n_act, n_ek)
                        M_tot = M_tot + W_ea_flat.T @ Bea_t_flat

                    H_skew = 4.0 * (M_tot - M_tot.T)
                    G_K = A_inv @ H_skew @ A_inv.T
                    return -J_v, 2.0 * G_K[iu, ju]

            res = scipy.optimize.minimize(
                neg_obj_and_grad,
                np.zeros(n_kap, dtype=np.float64),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": maxiter, "ftol": ftol, "gtol": gtol},
            )
            K_opt = np.zeros((n_ek, n_ek), dtype=np.float64)
            K_opt[iu, ju] = res.x
            K_opt[ju, iu] = -res.x
            U_step = np.linalg.solve(I_e - 0.5 * K_opt, I_e + 0.5 * K_opt)
            U_cur = U_cur @ U_step
            u_s, _, vt_s = np.linalg.svd(U_cur)
            U_cur = u_s @ vt_s
            if float(np.max(np.abs(res.x))) < 1e-3 and (
                res.jac is not None and float(np.max(np.abs(res.jac))) < max(gtol * 10.0, 1e-11)
            ):
                break

        t_ee = (B_ee_opt.reshape(n_c_ee * n_ek, n_ek) @ U_cur).reshape(n_c_ee, n_ek, n_ek)
        Bee_f = (np.ascontiguousarray(t_ee.transpose(0, 2, 1)).reshape(n_c_ee * n_ek, n_ek) @ U_cur).reshape(n_c_ee, n_ek, n_ek)
        K_ee_f = np.einsum("Lij,Lij->ij", Bee_f, Bee_f)
        J_final = float(np.sum(K_ee_f * K_ee_f))
        if n_act > 0:
            Bea_tf = (B_ea_t_opt.reshape(n_c_ea * n_act, n_ek) @ U_cur).reshape(n_c_ea, n_act, n_ek)
            K_ea_f = np.einsum("Lpi,Lpi->pi", Bea_tf, Bea_tf)
            J_final += 2.0 * float(np.sum(K_ea_f * K_ea_f))
        return J_final, U_cur

    # Deterministic multi-seed start (ZERO single-atom vs multi-atom branching)
    _, U_h = np.linalg.eigh(M.T @ h_ao @ M)
    U_h = canonicalize_orbital_signs(U_h)
    A_pi8 = np.zeros((n_ek, n_ek), dtype=np.float64)
    for idx_i in range(n_ek - 1):
        A_pi8[idx_i, idx_i + 1] = 0.39269908169872414
        A_pi8[idx_i + 1, idx_i] = -0.39269908169872414
    seeds_U: List[np.ndarray] = [
        U_h @ scipy.linalg.expm(A_pi8),
        U_h @ scipy.linalg.expm(-A_pi8),
    ]
    if n_act > 0:
        act_norms = np.einsum("Lap,Lap->p", B_ea0, B_ea0)
        loc_act = [p for p in range(n_act) if float(act_norms[p]) > 1e-10]
        if loc_act:
            loc_act.sort(key=lambda p: -float(act_norms[p]))
            E_w = np.zeros((n_ek, n_ek), dtype=np.float64)
            for idx_p, p in enumerate(loc_act):
                wt_p = 1.0 + 0.3719 * (idx_p + 1) + 0.0531 * ((idx_p + 1) ** 2)
                Bp = B_ea0[:, :, p]
                E_w += wt_p * (Bp.T @ Bp)
            _, U_act = np.linalg.eigh(0.5 * (E_w + E_w.T))
            U_act = canonicalize_orbital_signs(U_act)
            seeds_U.append(U_act)
            seeds_U.append(U_act @ scipy.linalg.expm(A_pi8))
    if n_ek <= 24:
        rng_ex = np.random.default_rng(DEFAULT_LOCALIZATION_SEED + 31 * n_ek)
        for _ in range(4):
            Q_r, _ = np.linalg.qr(rng_ex.normal(size=(n_ek, n_ek)))
            seeds_U.append(U_h @ Q_r)
    try:
        M_boys = localize_deterministic(
            mol, M, method="boys", conv_tol=1e-6, max_cycle=40, n_starts=1
        )
        S_ao = mol.intor("int1e_ovlp")
        U_boys = M.T @ S_ao @ M_boys
        u_b, _, vt_b = np.linalg.svd(U_boys)
        seeds_U.append(u_b @ vt_b)
    except Exception:
        pass

    best_J = -1.0
    best_U = I_e
    with _small_linalg_single_thread(enabled=(n_ek <= 32), limit_omp=False):
        if n_ek <= 12:
            for U0 in seeds_U:
                Jv, Uv = _maximize_from_U0(U0)
                if Jv > best_J + 1e-11:
                    best_J = Jv
                    best_U = Uv
        else:
            screened = [_maximize_from_U0(U0, n_passes=1, maxiter=40, ftol=1e-8, gtol=1e-4) for U0 in seeds_U]
            screened.sort(key=lambda x: -x[0])
            top_seeds = [screened[0][1]]
            for J_s, U_s in screened[1:]:
                if J_s >= screened[0][0] - 2e-2 and len(top_seeds) < 2:
                    top_seeds.append(U_s)
            for U_top in top_seeds:
                Jv, Uv = _maximize_from_U0(U_top, n_passes=2, maxiter=120, ftol=0.0, gtol=1e-10)
                if Jv > best_J + 1e-11:
                    best_J = Jv
                    best_U = Uv

    return canonicalize_orbital_signs(M @ best_U)


def localize_vrem_ex2v(
    mol: gto.Mole,
    C: np.ndarray,
    part: OrbitalPartition,
    B_ao: Optional[np.ndarray] = None,
    backend: str = "auto",
) -> np.ndarray:
    """Apply smooth, strictly SO(3)-invariant, fragment-additive ``EX2-O`` + ``EX2-V`` gauges.

    Leaves ``E_spin``, ``theta``, ``c_tt``, ``gamma^(s)``, ``Gamma^(s)``, and ``<S^2>``
    invariant to machine precision (``< 1e-15``).
    """
    if part.n_e < 2 and part.n_s < 2:
        return C
    if B_ao is None:
        from pcfmt.solver import cholesky_eri_exact

        B_ao = cholesky_eri_exact(mol.intor("int2e", aosym="s1"), tol=1e-15, pad_multiple=1, backend=backend)

    C_new = C.copy()
    h_ao = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    comps = connected_fragments(mol)

    def _split_and_opt_block(C_blk: np.ndarray, C_ref: np.ndarray, n_cols: int) -> np.ndarray:
        if n_cols < 2:
            return C_blk
        if len(comps) == 1:
            return _optimize_ex2v_block(mol, C_blk, C_ref, B_ao, h_ao, backend=backend)
        S = mol.intor("int1e_ovlp")
        ao_slices = mol.aoslice_by_atom()
        frag_blocks: List[np.ndarray] = []
        tot_cols = 0
        for comp in comps:
            aos = [a for atm in comp for a in range(int(ao_slices[atm, 2]), int(ao_slices[atm, 3]))]
            P_k = C_blk[aos, :].T @ S[np.ix_(aos, aos)] @ C_blk[aos, :]
            P_k = 0.5 * (P_k + P_k.T)
            evals, evecs = np.linalg.eigh(P_k)
            keep = evals > 0.5
            if np.any(keep):
                Mk = C_blk @ evecs[:, keep]
                Mk_clean = np.zeros_like(Mk)
                Mk_clean[aos, :] = Mk[aos, :]
                ov = Mk_clean.T @ S @ Mk_clean
                ev_o, V_o = np.linalg.eigh(0.5 * (ov + ov.T))
                Mk_clean = Mk_clean @ (V_o @ np.diag(1.0 / np.sqrt(np.maximum(ev_o, 1e-15))) @ V_o.T)
                frag_blocks.append(Mk_clean)
                tot_cols += Mk_clean.shape[1]
        if tot_cols != n_cols:
            C_sep = C_blk.copy()
            try:
                b0 = lo.Boys(mol, C_blk)
                b0.conv_tol = 1e-11
                b0.max_cycle = 250
                b0.verbose = 0
                C_sep = b0.kernel()
            except Exception:
                pass
            frag_cols: List[List[int]] = [[] for _ in comps]
            SC = S @ C_sep
            for col in range(C_sep.shape[1]):
                weights = []
                for comp in comps:
                    aos = [a for atm in comp for a in range(int(ao_slices[atm, 2]), int(ao_slices[atm, 3]))]
                    weights.append(float(np.sum(C_sep[aos, col] * SC[aos, col])))
                frag_cols[int(np.argmax(weights))].append(col)
            frag_blocks = [C_sep[:, cols] for cols in frag_cols if cols]
        out_blocks = [_optimize_ex2v_block(mol, Mk, C_ref, B_ao, h_ao, backend=backend) for Mk in frag_blocks]
        return np.hstack(out_blocks)

    if part.n_s >= 2:
        gu_cols = list(part.c_idx) + list(part.g_idx) + list(part.u_idx)
        C_gu = C_new[:, gu_cols] if gu_cols else np.zeros((C_new.shape[0], 0), dtype=np.float64)
        C_new[:, part.o_idx] = _split_and_opt_block(C_new[:, part.o_idx], C_gu, part.n_s)

    if part.n_e >= 2:
        n_act = part.n_alpha + part.n_p
        C_act = C_new[:, :n_act]
        C_new[:, part.e_idx] = _split_and_opt_block(C_new[:, part.e_idx], C_act, part.n_e)

    return C_new
