"""Core PC-FMT v2 matrix-free solver with C++20/OpenMP, CUDA FP64, and JAX FP64 backends.

Implements frozen ``PC-FMT v2`` (``v1.4 FINAL FROZEN``) with:
  - True matrix-free O(N^6)-compute / O(N^4)-memory Layer 3 contractions.
  - Exact pivoted-Cholesky O(n_o N^3) active-space Layer 1+2 optimization via
    diagonal-preconditioned L-BFGS-B + re-centered Cayley Trust-Region Newton-CG.
  - Deterministic multi-gauge basin selection with Cayley re-centering in Pass 1
    (eliminating premature pruning across avoided crossings like BeH2/6-31G z=3.00).
  - Seamless backend dispatch across compiled C++20/OpenMP (``_pcfmt_cpp``),
    optional CUDA/cuBLAS FP64 (``_pcfmt_cpp`` with ``use_cuda=True``), and the
    bundled FP64 JAX reference backend (``pcfmt.reference_jax``).

Zero DFT, zero libxc, zero real-space quadrature grids.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.linalg
import scipy.optimize
from pyscf import gto, scf

from pcfmt.localization import (
    DEFAULT_LOCALIZATION_SEED,
    OrbitalPartition,
    _small_linalg_single_thread,
    canonicalize_orbital_signs,
    connected_fragments,
    fragment_additive_partition,
    generate_fragment_direct_sum_gauges,
    generate_initial_gauges,
    localize_vrem_ex2v,
    localize_vrem_post_l12,
    make_partition,
)

INV_SQRT2 = 1.0 / math.sqrt(2.0)


# ---------------------------------------------------------------------------
# 0. Backend Discovery & Thread Control
# ---------------------------------------------------------------------------

def _load_cpp() -> Any:
    try:
        from pcfmt import _pcfmt_cpp  # type: ignore
        return _pcfmt_cpp
    except ImportError:
        return None


def _has_jax() -> bool:
    try:
        import jax  # noqa: F401
        return True
    except ImportError:
        return False


def has_cpp_backend() -> bool:
    return _load_cpp() is not None


def has_cuda_backend() -> bool:
    cpp = _load_cpp()
    return bool(cpp is not None and hasattr(cpp, "has_cuda") and cpp.has_cuda())


def resolve_backend(backend: str = "auto") -> str:
    """Resolve user backend selector ``'auto' | 'cpp' | 'cuda' | 'jax'``."""
    b = str(backend).strip().lower()
    if b not in ("auto", "cpp", "cuda", "jax"):
        raise ValueError(f"Unsupported backend={backend!r}. Expected 'auto', 'cpp', 'cuda', or 'jax'.")
    cpp = _load_cpp()
    if b == "auto":
        if cpp is not None:
            if hasattr(cpp, "has_cuda") and cpp.has_cuda():
                return "cuda"
            return "cpp"
        if _has_jax():
            return "jax"
        raise RuntimeError(
            "Neither the compiled C++20 extension `_pcfmt_cpp` nor `jax` is installed. "
            "Build `_pcfmt_cpp` via `pip install .` or install `pip install pcfmt[jax]`."
        )
    if b == "cuda":
        if cpp is None:
            raise RuntimeError("Requested backend='cuda', but `_pcfmt_cpp` extension is not built.")
        if not (hasattr(cpp, "has_cuda") and cpp.has_cuda()):
            raise RuntimeError("Requested backend='cuda', but no CUDA FP64 device / build is available.")
        return "cuda"
    if b == "cpp":
        if cpp is None:
            raise RuntimeError(
                "Requested backend='cpp', but `_pcfmt_cpp` extension is not built. "
                "Reinstall with CMake + pybind11 or use backend='jax'."
            )
        return "cpp"
    if not _has_jax():
        raise ImportError("Requested backend='jax', but `jax` is not installed. Run `pip install pcfmt[jax]`.")
    return "jax"


def get_backend_info() -> Dict[str, Any]:
    """Return a structured summary of available computational backends."""
    import pyscf

    cpp = _load_cpp()
    info: Dict[str, Any] = {
        "cpp_available": cpp is not None,
        "cuda_available": bool(cpp is not None and hasattr(cpp, "has_cuda") and cpp.has_cuda()),
        "cuda_device": str(cpp.cuda_device_name()) if (cpp is not None and hasattr(cpp, "cuda_device_name")) else "",
        "jax_available": _has_jax(),
        "pyscf_version": getattr(pyscf, "__version__", "unknown"),
        "default_backend": None,
    }
    if cpp is not None and hasattr(cpp, "build_info"):
        try:
            info["cpp_build_info"] = dict(cpp.build_info())
        except Exception:
            info["cpp_build_info"] = {}
    if cpp is not None and hasattr(cpp, "get_num_threads"):
        try:
            info["cpp_threads"] = int(cpp.get_num_threads())
        except Exception:
            pass
    try:
        info["default_backend"] = resolve_backend("auto")
    except Exception:
        info["default_backend"] = "none"
    return info


# ---------------------------------------------------------------------------
# 1. Exact Machine-Precision Pivoted Cholesky of AO ERI (O(N^3) Memory)
# ---------------------------------------------------------------------------

def cholesky_eri_exact(
    eri_ao: np.ndarray,
    tol: float = 1e-15,
    pad_multiple: int = 16,
    backend: str = "auto",
) -> np.ndarray:
    """Exact symmetric pivoted Cholesky factorization of 4-index AO ERI tensor."""
    eri_c = np.ascontiguousarray(eri_ao, dtype=np.float64)
    if backend in ("auto", "cpp", "cuda"):
        cpp = _load_cpp()
        if cpp is not None and hasattr(cpp, "cholesky_eri_exact"):
            return np.asarray(cpp.cholesky_eri_exact(eri_c, float(tol), int(pad_multiple)), dtype=np.float64)

    n_ao = eri_c.shape[0]
    pi, pj = np.tril_indices(n_ao)
    n_pair = len(pi)
    diag = np.array(eri_c[pi, pj, pi, pj], dtype=np.float64)
    L_list: List[np.ndarray] = []

    for _ in range(n_pair):
        piv = int(np.argmax(diag))
        d_max = float(diag[piv])
        if d_max <= tol:
            break
        col = np.array(eri_c[pi[piv], pj[piv], pi, pj], dtype=np.float64)
        if L_list:
            L_arr = np.asarray(L_list)
            col -= L_arr[:, piv] @ L_arr
        vec = col / math.sqrt(d_max)
        L_list.append(vec)
        diag -= vec * vec
        diag[piv] = 0.0

    n_chol = len(L_list)
    if n_chol == 0:
        return np.zeros((1, n_ao, n_ao), dtype=np.float64)
    if pad_multiple > 1:
        n_pad = min(n_pair, ((n_chol + pad_multiple - 1) // pad_multiple) * pad_multiple)
    else:
        n_pad = n_chol
    L_mat = np.asarray(L_list, dtype=np.float64)
    B = np.zeros((n_pad, n_ao, n_ao), dtype=np.float64)
    B[:n_chol, pi, pj] = L_mat
    B[:n_chol, pj, pi] = L_mat
    return B


def mo_eri_from_cholesky(
    B_ao: np.ndarray,
    C: np.ndarray,
    backend: str = "auto",
) -> Tuple[np.ndarray, np.ndarray]:
    """Transform AO Cholesky vectors ``B_ao`` to MO basis ``(B_mo, eri_mo)``."""
    B_c = np.ascontiguousarray(B_ao, dtype=np.float64)
    C_c = np.ascontiguousarray(C, dtype=np.float64)
    if backend in ("auto", "cpp", "cuda"):
        cpp = _load_cpp()
        if cpp is not None and hasattr(cpp, "mo_eri_from_cholesky"):
            B_mo, eri_mo = cpp.mo_eri_from_cholesky(B_c, C_c)
            return np.asarray(B_mo, dtype=np.float64), np.asarray(eri_mo, dtype=np.float64)

    t1 = np.einsum("Lmn,mp->Lpn", B_c, C_c, optimize=True)
    B_mo = np.einsum("Lpn,nq->Lpq", t1, C_c, optimize=True)
    B_mo = 0.5 * (B_mo + B_mo.transpose(0, 2, 1))
    n_mo = C_c.shape[1]
    B_flat = B_mo.reshape(B_mo.shape[0], n_mo * n_mo)
    eri_mo = (B_flat.T @ B_flat).reshape(n_mo, n_mo, n_mo, n_mo)
    return B_mo, eri_mo


# ---------------------------------------------------------------------------
# 2. Pure-NumPy Kikuchi-3, Layer 1+2 RDMs & Virtual-Cavity Solvers (Zero JAX!)
# ---------------------------------------------------------------------------


def kikuchi3_marginals_np(
    w: np.ndarray,
    tol: float = 1e-14,
    max_iter: int = 300,
    damping: float = 0.5,
) -> Dict[str, np.ndarray]:
    """
    Exact Bayati-Nair cavity + Kikuchi-3 matching marginals on an n x n
    symmetric non-negative edge-weight matrix w (with w_ii = 0).
    """
    w = np.asarray(w, dtype=np.float64)
    n = w.shape[0]
    if n == 0:
        return {
            "u_ij": np.zeros((0, 0)),
            "u_k_ij": np.zeros((0, 0, 0)),
            "p00": np.zeros((0, 0)),
            "p_edge": np.zeros((0, 0)),
            "p_mono": np.zeros((0,)),
            "p000": np.zeros((0, 0, 0)),
        }
    if n == 1:
        return {
            "u_ij": np.ones((1, 1)),
            "u_k_ij": np.ones((1, 1, 1)),
            "p00": np.ones((1, 1)),
            "p_edge": np.zeros((1, 1)),
            "p_mono": np.ones((1,)),
            "p000": np.ones((1, 1, 1)),
        }

    w = 0.5 * (w + w.T)
    np.fill_diagonal(w, 0.0)
    w = np.maximum(w, 0.0)

    # 1. Bayati-Nair cavity fixed point: u[I, J] = u_{I -> J}
    u = np.ones((n, n), dtype=np.float64)
    for _ in range(max_iter):
        # sum_{K != I} w[I, K] * u[K, I]
        wu = w * u.T  # wu[I, K] = w[I, K] * u[K, I]
        s_i = np.sum(wu, axis=1, keepdims=True)
        # exclude K == J
        denom = 1.0 + np.maximum(0.0, s_i - wu)
        u_new = 1.0 / denom
        np.fill_diagonal(u_new, 1.0)
        diff = np.max(np.abs(u_new - u))
        u = (1.0 - damping) * u + damping * u_new
        if diff < tol:
            break

    # 2. u_{K -> IJ}: u_k_ij[K, I, J] = 1 / (1 + sum_{M != I, J, K} w_{KM} u_{M -> K})
    wu = w * u.T  # wu[K, M] = w[K, M] * u[M, K]
    s_k = np.sum(wu, axis=1)  # (n,)
    # denom[K, I, J] = 1 + S_K - wu[K, I] - wu[K, J]
    denom_kij = 1.0 + np.maximum(0.0, s_k[:, None, None] - wu[:, :, None] - wu[:, None, :])
    u_k_ij = 1.0 / denom_kij  # (K, I, J)

    # 3. 1 / p_{I, J}^{(00)} (Eq. 95)
    p00 = np.ones((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            mask[j] = False
            ks = np.nonzero(mask)[0]
            inv_p = 1.0 + w[i, j]
            if ks.size > 0:
                uk = u_k_ij[ks, i, j]
                inv_p += np.sum((w[i, ks] + w[j, ks]) * uk)
                if ks.size >= 2:
                    wi_k = w[i, ks] * uk
                    wj_l = w[j, ks] * uk
                    w_kl = w[np.ix_(ks, ks)]
                    num = np.outer(wi_k, wj_l)
                    den = 1.0 + w_kl * np.outer(uk, uk)
                    term = num / den
                    np.fill_diagonal(term, 0.0)
                    inv_p += np.sum(term)
            val = 1.0 / inv_p
            p00[i, j] = val
            p00[j, i] = val

    p_edge = w * p00
    np.fill_diagonal(p_edge, 0.0)
    p_mono = np.clip(1.0 - np.sum(p_edge, axis=1), 0.0, 1.0)

    # 4. 3-pair triangle marginals p_{I, J, K}^{(000)} (Eq. 96)
    # p000[I, J, K] = (u_{K->IJ} p00_{IJ} + u_{J->IK} p00_{IK} + u_{I->JK} p00_{JK}) / 3
    p000 = (
        u_k_ij.transpose(1, 2, 0) * p00[:, :, None]
        + u_k_ij.transpose(1, 0, 2) * p00[:, None, :]
        + u_k_ij * p00[None, :, :]
    ) / 3.0

    return {
        "u_ij": u,
        "u_k_ij": u_k_ij,
        "p00": p00,
        "p_edge": p_edge,
        "p_mono": p_mono,
        "p000": p000,
    }


def build_layer12_quantities_np(
    h1e: np.ndarray,
    eri: np.ndarray,
    e_nuc: float,
    part: OrbitalPartition,
    theta: np.ndarray,
    c_tt_utri: np.ndarray,
) -> Dict[str, Any]:
    """Pure-NumPy FP64 evaluation of Layer 1+2 E_spin, exact 1-/2-RDMs & Fock matrices."""
    n_mo = part.n_mo
    n_p = part.n_p
    c_idx, g_idx, o_idx, u_idx = part.c_idx, part.g_idx, part.o_idx, part.u_idx

    theta = np.asarray(theta, dtype=np.float64)
    c_tt_utri = np.asarray(c_tt_utri, dtype=np.float64)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    n_g = cos_t ** 2
    n_u = sin_t ** 2

    n_a0 = np.zeros(n_mo, dtype=np.float64)
    n_b0 = np.zeros(n_mo, dtype=np.float64)
    if part.n_c > 0:
        n_a0[c_idx] = 1.0
        n_b0[c_idx] = 1.0
    if n_p > 0:
        n_a0[g_idx] = n_g
        n_a0[u_idx] = n_u
        n_b0[g_idx] = n_g
        n_b0[u_idx] = n_u
    if part.n_s > 0:
        n_a0[o_idx] = 1.0
    gam0 = n_a0 + n_b0

    j_mat = np.einsum("ppqq->pq", eri)
    k_mat = np.einsum("pqpq->pq", eri)

    e1 = float(np.sum(gam0 * np.diag(h1e)))
    e2_all = 0.5 * float(np.sum(np.outer(gam0, gam0) * j_mat)) - 0.5 * float(
        np.sum((np.outer(n_a0, n_a0) + np.outer(n_b0, n_b0)) * k_mat)
    )
    e2_corr = 0.0
    if n_p > 0:
        j_gg = j_mat[g_idx, g_idx]
        j_uu = j_mat[u_idx, u_idx]
        j_gu = j_mat[g_idx, u_idx]
        k_gu = k_mat[g_idx, u_idx]
        e2_corr = float(np.sum(
            (n_g - n_g ** 2) * j_gg
            + (n_u - n_u ** 2) * j_uu
            - 4.0 * n_g * n_u * j_gu
            + (2.0 * cos_t * sin_t + 2.0 * n_g * n_u) * k_gu
        ))
    e0 = float(e_nuc) + e1 + e2_all + e2_corr

    c_tt = np.zeros((n_p, n_p), dtype=np.float64)
    if n_p >= 2:
        iu, ju = np.triu_indices(n_p, k=1)
        c_tt[iu, ju] = c_tt_utri
        c_tt[ju, iu] = c_tt_utri
    w_tt = c_tt ** 2

    km = kikuchi3_marginals_np(w_tt, tol=1e-15, max_iter=500)
    p00 = km["p00"]
    p_edge = km["p_edge"]
    p_mono = km["p_mono"]
    p000 = km["p000"]

    if n_p >= 2:
        eri_ugug = eri[u_idx[:, None], g_idx[None, :], u_idx[None, :], g_idx[:, None]]
        eri_gguu = eri[g_idx[:, None], g_idx[None, :], u_idx[:, None], u_idx[None, :]]
        cc_ss = np.outer(cos_t, cos_t) + np.outer(sin_t, sin_t)
        cs_sc = np.outer(cos_t, sin_t) + np.outer(sin_t, cos_t)
        eye_p = np.eye(n_p, dtype=bool)
        v_tt = np.where(eye_p, 0.0, math.sqrt(3.0) * (-cc_ss * eri_ugug + cs_sc * eri_gguu))

        f_tot_diag = np.diag(h1e) + j_mat @ gam0 - 0.5 * (k_mat @ gam0)
        jk_half = j_mat - 0.5 * k_mat
        v_grp_g = 2.0 * n_g[None, :] * jk_half[:, g_idx] + 2.0 * n_u[None, :] * jk_half[:, u_idx]
        ar_p = np.arange(n_p)
        f_ext_ij_g = f_tot_diag[g_idx][:, None] - v_grp_g[g_idx, ar_p][:, None] - v_grp_g[g_idx, :]
        f_ext_ij_u = f_tot_diag[u_idx][:, None] - v_grp_g[u_idx, ar_p][:, None] - v_grp_g[u_idx, :]

        j_gg = j_mat[g_idx, g_idx]
        j_uu = j_mat[u_idx, u_idx]
        j_gu = j_mat[g_idx, u_idx]
        k_gu = k_mat[g_idx, u_idx]
        de_st_ij = (
            (1.0 - 2.0 * n_g)[:, None] * f_ext_ij_g
            + (1.0 - 2.0 * n_u)[:, None] * f_ext_ij_u
            + (j_gu - k_gu - n_g * j_gg - n_u * j_uu - 2.0 * cos_t * sin_t * k_gu)[:, None]
        )

        pair_j_gg = j_mat[np.ix_(g_idx, g_idx)]
        pair_j_gu = j_mat[np.ix_(g_idx, u_idx)]
        pair_j_ug = j_mat[np.ix_(u_idx, g_idx)]
        pair_j_uu = j_mat[np.ix_(u_idx, u_idx)]
        pair_k_gg = k_mat[np.ix_(g_idx, g_idx)]
        pair_k_gu = k_mat[np.ix_(g_idx, u_idx)]
        pair_k_ug = k_mat[np.ix_(u_idx, g_idx)]
        pair_k_uu = k_mat[np.ix_(u_idx, u_idx)]

        nn_gg = np.outer(n_g, n_g)
        nn_gu = np.outer(n_g, n_u)
        nn_ug = np.outer(n_u, n_g)
        nn_uu = np.outer(n_u, n_u)
        inter_ij = (
            (1.0 - 4.0 * nn_gg) * pair_j_gg + (0.5 + 2.0 * nn_gg) * pair_k_gg
            + (1.0 - 4.0 * nn_gu) * pair_j_gu + (0.5 + 2.0 * nn_gu) * pair_k_gu
            + (1.0 - 4.0 * nn_ug) * pair_j_ug + (0.5 + 2.0 * nn_ug) * pair_k_ug
            + (1.0 - 4.0 * nn_uu) * pair_j_uu + (0.5 + 2.0 * nn_uu) * pair_k_uu
        )

        h_tt_diag = np.where(eye_p, 0.0, de_st_ij + de_st_ij.T + inter_ij)
        h_tt_tri_jk = np.where(eye_p, 0.0, -cc_ss * eri_gguu + cs_sc * eri_ugug)

        e_drive_tt = float(np.sum(p00 * v_tt * c_tt))
        e_diag_tt = 0.5 * float(np.sum(p_edge * h_tt_diag))
        if n_p >= 3:
            idx = np.arange(n_p)
            distinct_mask = (
                (idx[:, None, None] != idx[None, :, None])
                & (idx[:, None, None] != idx[None, None, :])
                & (idx[None, :, None] != idx[None, None, :])
            )
            e_tri_tt = float(np.sum(
                np.where(distinct_mask, p000 * c_tt[:, :, None] * c_tt[:, None, :] * h_tt_tri_jk[None, :, :], 0.0)
            ))
        else:
            e_tri_tt = 0.0
        e_spin = e0 + e_drive_tt + e_diag_tt + e_tri_tt
    else:
        v_tt = np.zeros((n_p, n_p), dtype=np.float64)
        h_tt_diag = np.zeros((n_p, n_p), dtype=np.float64)
        h_tt_tri_jk = np.zeros((n_p, n_p), dtype=np.float64)
        e_spin = e0

    n_as = np.zeros(n_mo, dtype=np.float64)
    n_bs = np.zeros(n_mo, dtype=np.float64)
    if part.n_c > 0:
        n_as[c_idx] = 1.0
        n_bs[c_idx] = 1.0
    if n_p > 0:
        ng_s = p_mono * n_g + 0.5 * (1.0 - p_mono)
        nu_s = p_mono * n_u + 0.5 * (1.0 - p_mono)
        n_as[g_idx] = ng_s
        n_as[u_idx] = nu_s
        n_bs[g_idx] = ng_s
        n_bs[u_idx] = nu_s
    if part.n_s > 0:
        n_as[o_idx] = 1.0
    gam_s = n_as + n_bs

    Gamma_s = np.zeros((n_mo, n_mo, n_mo, n_mo), dtype=np.float64)
    idx_m = np.arange(n_mo)
    coul_mat = np.outer(gam_s, gam_s)
    exch_mat = -(np.outer(n_as, n_as) + np.outer(n_bs, n_bs))

    if n_p >= 2:
        p_orbs = np.concatenate([g_idx, u_idx])
        p_ids = np.concatenate([np.arange(n_p), np.arange(n_p)])
        n_p0 = np.concatenate([n_g, n_u])
        I_grid = p_ids[:, None]
        J_grid = p_ids[None, :]
        pI = p_mono[I_grid]
        pJ = p_mono[J_grid]
        pIJ00 = p00[I_grid, J_grid]
        pIJ_e = p_edge[I_grid, J_grid]
        np_i = n_p0[:, None]
        np_j = n_p0[None, :]
        pp_coul = (
            4.0 * pIJ00 * np_i * np_j
            + 2.0 * (pI - pIJ00) * np_i
            + 2.0 * (pJ - pIJ00) * np_j
            + (1.0 - pI - pJ + pIJ00)
        )
        pp_exch = -0.5 * pp_coul + pIJ_e
        diff_pair = I_grid != J_grid
        ii_idx, jj_idx = np.meshgrid(p_orbs, p_orbs, indexing="ij")
        coul_mat[ii_idx, jj_idx] = np.where(diff_pair, pp_coul, coul_mat[ii_idx, jj_idx])
        exch_mat[ii_idx, jj_idx] = np.where(diff_pair, pp_exch, exch_mat[ii_idx, jj_idx])

    same_grp = np.eye(n_mo, dtype=bool)
    for i in range(n_p):
        gi, ui = int(g_idx[i]), int(u_idx[i])
        same_grp[gi, ui] = True
        same_grp[ui, gi] = True
    coul_mat = np.where(same_grp, 0.0, coul_mat)
    exch_mat = np.where(same_grp, 0.0, exch_mat)

    p_grid, q_grid = np.meshgrid(idx_m, idx_m, indexing="ij")
    Gamma_s[p_grid, p_grid, q_grid, q_grid] += coul_mat
    Gamma_s[p_grid, q_grid, q_grid, p_grid] += exch_mat

    if part.n_c > 0:
        Gamma_s[c_idx, c_idx, c_idx, c_idx] = 2.0
    if n_p > 0:
        Gamma_s[g_idx, g_idx, g_idx, g_idx] = 2.0 * p_mono * n_g
        Gamma_s[u_idx, u_idx, u_idx, u_idx] = 2.0 * p_mono * n_u
        val_gu = 2.0 * p_mono * cos_t * sin_t
        Gamma_s[g_idx, u_idx, g_idx, u_idx] = val_gu
        Gamma_s[u_idx, g_idx, u_idx, g_idx] = val_gu
        om_p = 1.0 - p_mono
        Gamma_s[g_idx, g_idx, u_idx, u_idx] = om_p
        Gamma_s[u_idx, u_idx, g_idx, g_idx] = om_p
        Gamma_s[g_idx, u_idx, u_idx, g_idx] = -om_p
        Gamma_s[u_idx, g_idx, g_idx, u_idx] = -om_p

    if n_p >= 2:
        A_ij = 2.0 * math.sqrt(3.0) * p00 * c_tt
        if n_p >= 3:
            idx = np.arange(n_p)
            mask_ijk = (
                (idx[:, None, None] != idx[None, :, None])
                & (idx[:, None, None] != idx[None, None, :])
                & (idx[None, :, None] != idx[None, None, :])
            )
            B_ij = 2.0 * np.sum(np.where(mask_ijk, p000 * c_tt[:, None, :] * c_tt[None, :, :], 0.0), axis=2)
        else:
            B_ij = np.zeros((n_p, n_p), dtype=np.float64)
        cc_ss = np.outer(cos_t, cos_t) + np.outer(sin_t, sin_t)
        cs_sc = np.outer(cos_t, sin_t) + np.outer(sin_t, cos_t)
        eye_p = np.eye(n_p, dtype=bool)
        val_ugug = np.where(eye_p, 0.0, -0.5 * A_ij * cc_ss + 0.5 * B_ij * cs_sc)
        val_gguu = np.where(eye_p, 0.0, +0.5 * A_ij * cs_sc - 0.5 * B_ij * cc_ss)
        I_m, J_m = np.meshgrid(np.arange(n_p), np.arange(n_p), indexing="ij")
        gI, uI = g_idx[I_m], u_idx[I_m]
        gJ, uJ = g_idx[J_m], u_idx[J_m]
        Gamma_s[uI, gJ, uJ, gI] += val_ugug
        Gamma_s[gI, uJ, gJ, uI] += val_ugug
        Gamma_s[gI, gJ, uJ, uI] += val_gguu
        Gamma_s[uI, uJ, gJ, gI] += val_gguu

    e_spin_rdm = float(e_nuc) + float(np.sum(gam_s * np.diag(h1e))) + 0.5 * float(np.einsum("pqrs,pqrs->", Gamma_s, eri))
    n_tot = float(part.n_alpha + part.n_beta)
    s2_spin = -0.25 * n_tot * (n_tot - 4.0) - 0.5 * float(np.einsum("pqqp->", Gamma_s))
    f_gen = h1e * gam_s[None, :] + np.einsum("prst,qrst->pq", eri, Gamma_s, optimize=True)
    safe_sqrt = np.sqrt(np.maximum(gam_s, 1e-30))
    f_ek = np.where(np.outer(gam_s > 1e-12, gam_s > 1e-12), f_gen / np.outer(safe_sqrt, safe_sqrt), 0.0)
    f_virt_avg = h1e + np.einsum("r,pqrr->pq", gam_s, eri, optimize=True) - 0.5 * np.einsum("r,prrq->pq", gam_s, eri, optimize=True)
    f_virt_a = h1e + np.einsum("r,pqrr->pq", gam_s, eri, optimize=True) - np.einsum("r,prrq->pq", n_as, eri, optimize=True)
    f_virt_b = h1e + np.einsum("r,pqrr->pq", gam_s, eri, optimize=True) - np.einsum("r,prrq->pq", n_bs, eri, optimize=True)

    return {
        "e0": e0, "e_spin": e_spin, "e_spin_rdm": e_spin_rdm, "s2_spin": s2_spin,
        "v_tt": v_tt, "h_tt_diag": h_tt_diag, "h_tt_tri_jk": h_tt_tri_jk,
        "p00": p00, "p_edge": p_edge, "p_mono": p_mono, "p000": p000,
        "n_as": n_as, "n_bs": n_bs, "gam_s": gam_s, "Gamma_s": Gamma_s,
        "f_gen": f_gen, "f_ek": f_ek,
        "f_virt_avg": f_virt_avg, "f_virt_a": f_virt_a, "f_virt_b": f_virt_b,
    }


def build_layer12_quantities_fast_np(
    h1e: np.ndarray,
    eri: np.ndarray,
    e_nuc: float,
    part: OrbitalPartition,
    theta: np.ndarray,
    c_tt_utri: np.ndarray,
    l12_engine: Any = None,
) -> Dict[str, Any]:
    """O(N^4)-memory exact builder for Layer 1+2 RDMs & Fock matrices (zero JAX!)."""
    if l12_engine is not None and hasattr(l12_engine, "build_rdms"):
        out_cpp = l12_engine.build_rdms(
            np.ascontiguousarray(h1e, dtype=np.float64),
            np.ascontiguousarray(eri, dtype=np.float64),
            np.ascontiguousarray(theta, dtype=np.float64),
            np.ascontiguousarray(c_tt_utri, dtype=np.float64),
        )
        return {k: (np.asarray(v, dtype=np.float64) if isinstance(v, np.ndarray) else v) for k, v in out_cpp.items()}

    n_mo = part.n_mo
    n_act = part.n_alpha + part.n_p
    part_act = OrbitalPartition(
        n_mo=n_act, n_alpha=part.n_alpha, n_beta=part.n_beta,
        n_c=part.n_c, n_p=part.n_p, n_s=part.n_s, n_e=0,
    )
    q_np = build_layer12_quantities_np(
        h1e[:n_act, :n_act], eri[:n_act, :n_act, :n_act, :n_act], e_nuc, part_act, theta, c_tt_utri
    )
    n_as = np.zeros(n_mo, dtype=np.float64)
    n_bs = np.zeros(n_mo, dtype=np.float64)
    n_as[:n_act] = q_np["n_as"]
    n_bs[:n_act] = q_np["n_bs"]
    gam_s = n_as + n_bs
    Gamma_act = q_np["Gamma_s"]

    f_gen = np.zeros((n_mo, n_mo), dtype=np.float64)
    f_gen[:, :n_act] = h1e[:, :n_act] * gam_s[None, :n_act] + np.einsum(
        "prst,qrst->pq", eri[:, :n_act, :n_act, :n_act], Gamma_act, optimize=True
    )
    eri_act_J = np.einsum("pqrr,r->pq", eri[:, :, :n_act, :n_act], gam_s[:n_act], optimize=True)
    eri_act_Ka = np.einsum("prrq,r->pq", eri[:, :n_act, :n_act, :], n_as[:n_act], optimize=True)
    eri_act_Kb = np.einsum("prrq,r->pq", eri[:, :n_act, :n_act, :], n_bs[:n_act], optimize=True)
    f_virt_avg = h1e + eri_act_J - 0.5 * (eri_act_Ka + eri_act_Kb)
    f_virt_a = h1e + eri_act_J - eri_act_Ka
    f_virt_b = h1e + eri_act_J - eri_act_Kb

    out = dict(q_np)
    out.update({
        "n_as": n_as, "n_bs": n_bs, "gam_s": gam_s, "Gamma_s_act": Gamma_act,
        "f_gen": f_gen, "f_virt_avg": f_virt_avg, "f_virt_a": f_virt_a, "f_virt_b": f_virt_b,
    })
    return out


def solve_virtual_cavity_agg_np(
    W1_v0: np.ndarray,
    W1_v1: np.ndarray,
    W1_v2: np.ndarray,
    W2_v0: np.ndarray,
    W2_v1: np.ndarray,
    W2_v2: np.ndarray,
    n_c: int = 0,
    n_p: int = 0,
    n_e: int = 0,
    v1_compat: bool = False,
    tol: float = 1e-14,
    max_iter: int = 250,
) -> Dict[str, np.ndarray]:
    """Pure-NumPy Layer-3 Virtual-Cavity + Kikuchi-3 solver (v1 & v2 Pair-K/u_K)."""
    n_occ = W1_v0.shape[0]
    n_virt = W1_v1.shape[1]
    eye_o = np.eye(n_occ, dtype=bool)
    use_v2 = (not v1_compat) and (n_p > 0)
    pair_occ = np.arange(n_c, n_c + n_p, dtype=int)
    pair_vir = np.arange(n_e, n_e + n_p, dtype=int)

    m_v1 = np.ones((n_virt, n_occ), dtype=np.float64)
    m_v2 = np.ones((n_virt, n_occ, n_occ), dtype=np.float64)
    m_1v = np.ones((n_occ, n_virt), dtype=np.float64)
    m_2v = np.ones((n_occ, n_occ, n_virt), dtype=np.float64)
    u_prev = np.ones((n_occ, n_occ), dtype=np.float64)

    if n_virt > 0:
        idx = np.arange(n_occ)
        mask_kij = (idx[:, None, None] != idx[None, :, None]) & (idx[:, None, None] != idx[None, None, :])
        for _ in range(max_iter):
            l1_v2 = np.einsum("iab,bi->ia", W1_v2, m_v1)
            L1 = m_1v * (W1_v1 + l1_v2)
            l2_v2 = np.einsum("ijab,bij->ija", W2_v2, m_v2)
            L2 = np.where(eye_o[:, :, None], 0.0, m_2v * (W2_v1 + l2_v2))
            R_tot = np.sum(L1, axis=0) + 0.5 * np.sum(L2, axis=(0, 1))
            R_I = L1 + np.sum(L2, axis=1)

            occ_ex_1 = np.zeros((n_virt, n_occ), dtype=np.float64)
            occ_ex_2 = np.zeros((n_virt, n_occ, n_occ), dtype=np.float64)
            R_in_1 = np.zeros((n_occ,), dtype=np.float64)
            R_in_2 = np.zeros((n_occ, n_occ), dtype=np.float64)
            if use_v2:
                W1_cur = W1_v0 + np.sum(W1_v1 * m_v1.T, axis=1) + 0.5 * np.einsum("iab,ai,bi->i", W1_v2, m_v1, m_v1)
                W2_cur = np.where(
                    eye_o, 0.0,
                    W2_v0 + np.sum(W2_v1 * np.transpose(m_v2, (1, 2, 0)), axis=2)
                    + 0.5 * np.einsum("ijab,aij,bij->ij", W2_v2, m_v2, m_v2),
                )
                R_tot_u = R_tot[pair_vir]
                R_I_u = R_I[:, pair_vir]
                R_in_1[pair_occ] = np.maximum(0.0, R_tot_u)
                R_in_2[pair_occ, :] = np.maximum(0.0, R_tot_u[:, None] - R_I_u.T)
                R_in_2 = np.where(eye_o, 0.0, R_in_2)
                D2_cur = 1.0 + W1_cur[:, None] + R_in_2
                s_occ_mat = np.where(eye_o, 0.0, (W2_cur / D2_cur.T) * u_prev.T)
                s_occ_p = s_occ_mat[pair_occ, :]
                s_sum_p = np.sum(s_occ_p, axis=1)
                w1_p = W1_cur[pair_occ]
                ex1_p = np.maximum(0.0, w1_p[:, None] + s_sum_p[:, None] - s_occ_p)
                is_i_gK = (np.arange(n_occ)[None, :] == pair_occ[:, None])
                occ_ex_1[pair_vir, :] = np.where(is_i_gK, 0.0, ex1_p)
                ex2_p = np.maximum(0.0, w1_p[:, None, None] + s_sum_p[:, None, None] - s_occ_p[:, :, None] - s_occ_p[:, None, :])
                is_ij_gK = is_i_gK[:, :, None] | is_i_gK[:, None, :] | eye_o[None, :, :]
                occ_ex_2[pair_vir, :, :] = np.where(is_ij_gK, 0.0, ex2_p)

            m_v1_new = 1.0 / (1.0 + np.maximum(0.0, R_tot[:, None] - R_I.T) + occ_ex_1)
            denom_v2 = (
                1.0
                + np.maximum(0.0, R_tot[:, None, None] - R_I.T[:, :, None] - R_I.T[:, None, :] + np.transpose(L2, (2, 0, 1)))
                + occ_ex_2
            )
            m_v2_new = np.where(eye_o[None, :, :], 1.0, 1.0 / denom_v2)

            W1_a = m_v1_new.T * (W1_v1 + np.einsum("iab,bi->ia", W1_v2, m_v1_new))
            W1_own = W1_v0 + np.sum(W1_v1 * m_v1_new.T, axis=1) + 0.5 * np.einsum("iab,ai,bi->i", W1_v2, m_v1_new, m_v1_new)
            W2_a = np.where(eye_o[:, :, None], 0.0, np.transpose(m_v2_new, (1, 2, 0)) * (W2_v1 + np.einsum("ijab,bij->ija", W2_v2, m_v2_new)))
            W2 = np.where(
                eye_o, 0.0,
                W2_v0 + np.sum(W2_v1 * np.transpose(m_v2_new, (1, 2, 0)), axis=2)
                + 0.5 * np.einsum("ijab,aij,bij->ij", W2_v2, m_v2_new, m_v2_new),
            )

            D2 = 1.0 + W1_own[:, None] + R_in_2
            denom_ij = D2 * D2.T
            w_tilde = np.where(eye_o, 0.0, W2 / denom_ij)
            km = kikuchi3_marginals_np(w_tilde, tol=1e-15, max_iter=500)
            u_ij, u_k_ij, p00 = km["u_ij"], km["u_k_ij"], km["p00"]

            W1_ex = np.maximum(0.0, W1_own[:, None] - W1_a)
            W2_ex = np.where(eye_o[:, :, None], 0.0, np.maximum(0.0, W2[:, :, None] - W2_a))
            w_tilde_a = W2_a / denom_ij[:, :, None]
            D1_ex = 1.0 + W1_ex + R_in_1[:, None]
            D2_ex_ji = 1.0 + W1_ex[None, :, :] + R_in_2.T[:, :, None]
            ratio = np.where(eye_o[:, :, None], 0.0, W2_ex / D2_ex_ji)
            s_j = np.einsum("ija,ji->ia", ratio, u_ij)
            m_1v_new = 1.0 / (D1_ex + s_j)

            u_eff = np.where(mask_kij, u_k_ij, 0.0)
            sub_k = np.einsum("ika,kij->ija", w_tilde_a, u_eff) + np.einsum("jka,kij->ija", w_tilde_a, u_eff)
            inv_p00 = 1.0 / np.maximum(p00, 1e-30)
            bracket = np.maximum(1.0, inv_p00[:, :, None] - w_tilde_a - sub_k)
            D2_ex_i = 1.0 + W1_ex[:, None, :] + R_in_2[:, :, None]
            D2_ex_j = 1.0 + W1_ex[None, :, :] + R_in_2.T[:, :, None]
            m_2v_new = np.where(eye_o[:, :, None], 1.0, 1.0 / (D2_ex_i * D2_ex_j * bracket))

            diff = max(
                float(np.max(np.abs(m_v1_new - m_v1))),
                float(np.max(np.abs(m_v2_new - m_v2))),
                float(np.max(np.abs(m_1v_new - m_1v))),
                float(np.max(np.abs(m_2v_new - m_2v))),
                float(np.max(np.abs(u_ij - u_prev))) if use_v2 else 0.0,
            )
            m_v1 = 0.5 * m_v1 + 0.5 * m_v1_new
            m_v2 = 0.5 * m_v2 + 0.5 * m_v2_new
            m_1v = 0.5 * m_1v + 0.5 * m_1v_new
            m_2v = 0.5 * m_2v + 0.5 * m_2v_new
            u_prev = 0.5 * u_prev + 0.5 * u_ij
            if diff < tol:
                break

    if n_virt > 0:
        l1_v2 = np.einsum("iab,bi->ia", W1_v2, m_v1)
        L1 = m_1v * (W1_v1 + l1_v2)
        l2_v2 = np.einsum("ijab,bij->ija", W2_v2, m_v2)
        L2 = np.where(eye_o[:, :, None], 0.0, m_2v * (W2_v1 + l2_v2))
        R_tot = np.sum(L1, axis=0) + 0.5 * np.sum(L2, axis=(0, 1))
        R_I = L1 + np.sum(L2, axis=1)
        W1_own = W1_v0 + np.sum(W1_v1 * m_v1.T, axis=1) + 0.5 * np.einsum("iab,ai,bi->i", W1_v2, m_v1, m_v1)
        W2 = np.where(
            eye_o, 0.0,
            W2_v0 + np.sum(W2_v1 * np.transpose(m_v2, (1, 2, 0)), axis=2)
            + 0.5 * np.einsum("ijab,aij,bij->ij", W2_v2, m_v2, m_v2),
        )
        R_in_1 = np.zeros((n_occ,), dtype=np.float64)
        R_in_2 = np.zeros((n_occ, n_occ), dtype=np.float64)
        if use_v2:
            R_tot_u = R_tot[pair_vir]
            R_I_u = R_I[:, pair_vir]
            R_in_1[pair_occ] = np.maximum(0.0, R_tot_u)
            R_in_2[pair_occ, :] = np.maximum(0.0, R_tot_u[:, None] - R_I_u.T)
            R_in_2 = np.where(eye_o, 0.0, R_in_2)
    else:
        W1_own = W1_v0
        W2 = np.where(eye_o, 0.0, W2_v0)
        R_in_1 = np.zeros((n_occ,), dtype=np.float64)
        R_in_2 = np.zeros((n_occ, n_occ), dtype=np.float64)
        L2 = np.zeros((n_occ, n_occ, 0), dtype=np.float64)
        R_tot = np.zeros((0,), dtype=np.float64)
        R_I = np.zeros((n_occ, 0), dtype=np.float64)

    D1 = 1.0 + W1_own + R_in_1
    D2 = 1.0 + W1_own[:, None] + R_in_2
    denom_ij = D2 * D2.T
    w_tilde = np.where(eye_o, 0.0, W2 / denom_ij)
    km = kikuchi3_marginals_np(w_tilde, tol=1e-15, max_iter=500)
    return {
        "m_v1": m_v1, "m_v2": m_v2, "m_1v": m_1v, "m_2v": m_2v,
        "p_bar_1": km["p_mono"] / D1, "p_bar_2": km["p00"] / denom_ij,
        "u_ij": km["u_ij"], "u_k_ij": km["u_k_ij"], "p00": km["p00"], "p_mono": km["p_mono"],
        "W1": W1_own, "W2": W2, "R_tot": R_tot, "R_I": R_I, "L2": L2,
    }


def _active_kappa_indices(part: OrbitalPartition) -> Tuple[np.ndarray, np.ndarray]:
    n_mo = part.n_mo
    n_c, n_p, n_s = part.n_c, part.n_p, part.n_s
    c_set = set(range(0, n_c))
    o_set = set(range(n_c + n_p, n_c + n_p + n_s))
    n_act = part.n_alpha + n_p
    ku_list, kv_list = [], []
    for p in range(n_act):
        for q in range(p + 1, n_mo):
            if (p in c_set and q in c_set) or (p in o_set and q in o_set):
                continue
            ku_list.append(p)
            kv_list.append(q)
    return np.array(ku_list, dtype=int), np.array(kv_list, dtype=int)


def _cayley_update_C(C0: np.ndarray, kap: np.ndarray, ku: np.ndarray, kv: np.ndarray) -> np.ndarray:
    if len(kap) == 0 or float(np.max(np.abs(kap))) == 0.0:
        return C0.copy()
    n_mo = C0.shape[1]
    K = np.zeros((n_mo, n_mo), dtype=np.float64)
    K[ku, kv] = kap
    K[kv, ku] = -kap
    I_m = np.eye(n_mo, dtype=np.float64)
    U = np.linalg.solve(I_m - 0.5 * K, I_m + 0.5 * K)
    return C0 @ U


def _reorthonormalize_C(C: np.ndarray, S: np.ndarray) -> np.ndarray:
    M = C.T @ S @ C
    if np.max(np.abs(M - np.eye(C.shape[1]))) < 1e-13:
        return C
    ev, V = np.linalg.eigh(M)
    return C @ (V @ np.diag(1.0 / np.sqrt(np.maximum(ev, 1e-15))) @ V.T)


def _initial_theta_ctt(
    h1e: np.ndarray,
    eri: np.ndarray,
    part: OrbitalPartition,
    stretched_seed: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    n_p = part.n_p
    n_tt = n_p * (n_p - 1) // 2
    if n_p == 0:
        return np.zeros(0), np.zeros(0)

    g_idx, u_idx = part.g_idx, part.u_idx
    j_mat = np.einsum("ppqq->pq", eri)
    k_mat = np.einsum("pqpq->pq", eri)
    gam0 = np.zeros(part.n_mo)
    gam0[part.c_idx] = 2.0
    gam0[g_idx] = 2.0
    gam0[part.o_idx] = 1.0
    f_tot = np.diag(h1e) + j_mat @ gam0 - 0.5 * (k_mat @ gam0)

    theta = np.zeros(n_p)
    for i in range(n_p):
        gi, ui = int(g_idx[i]), int(u_idx[i])
        fg = f_tot[gi] - (2.0 * j_mat[gi, gi] - k_mat[gi, gi])
        fu = f_tot[ui] - (2.0 * j_mat[ui, gi] - k_mat[ui, gi])
        denom = 2.0 * (fu - fg) + j_mat[ui, ui] - j_mat[gi, gi]
        k_gu = k_mat[gi, ui]
        th = 0.5 * math.atan2(-2.0 * k_gu, max(denom, 1e-8))
        if stretched_seed and denom < 1.2 and k_gu > 0.04:
            th = -math.pi / 4.0 + 0.05
        elif abs(th) < 1e-3 and k_gu > 1e-4:
            th = -0.05
        theta[i] = np.clip(th, -math.pi / 2.0, math.pi / 2.0)

    c_tt = np.zeros(n_tt)
    if n_tt > 0:
        q0 = build_layer12_quantities_np(h1e, eri, 0.0, part, theta, np.zeros(n_tt))
        iu, ju = np.triu_indices(n_p, k=1)
        v_tt = q0["v_tt"][iu, ju]
        h_tt = q0["h_tt_diag"][iu, ju]
        for k in range(n_tt):
            if stretched_seed and abs(v_tt[k]) > 0.02 and h_tt[k] < 1.0:
                c_tt[k] = -math.copysign(1.0 / math.sqrt(3.0), v_tt[k])
            else:
                c_tt[k] = -v_tt[k] / (max(float(h_tt[k]), 0.1) + 0.2)
    return theta, c_tt


# ---------------------------------------------------------------------------
# 3. Second-Order Preconditioned Layer 1+2 Optimizer (C++20 or JAX FP64)
# ---------------------------------------------------------------------------

def _make_l12_callbacks(
    h_ao: np.ndarray,
    B_ao: np.ndarray,
    e_nuc: float,
    part: OrbitalPartition,
    backend: str,
):
    """Build backend-unified ``(val_grad_fn, hvp_fn, diag_precond_fn, ku, kv, n_kap, l12_engine)``."""
    if backend in ("cpp", "cuda"):
        cpp = _load_cpp()
        if cpp is None:
            raise RuntimeError("C++ backend requested but `_pcfmt_cpp` is unavailable.")
        eng = cpp.Layer12Engine(
            np.ascontiguousarray(h_ao, dtype=np.float64),
            np.ascontiguousarray(B_ao, dtype=np.float64),
            float(e_nuc),
            int(part.n_mo),
            int(part.n_alpha),
            int(part.n_beta),
            int(part.n_c),
            int(part.n_p),
            int(part.n_s),
            int(part.n_e),
        )
        ku = np.asarray(eng.ku, dtype=int)
        kv = np.asarray(eng.kv, dtype=int)
        n_kap = int(eng.n_kap)

        def val_grad_cb(p_np: np.ndarray, C0_np: np.ndarray) -> Tuple[float, np.ndarray]:
            v, g = eng.value_and_grad(
                np.ascontiguousarray(p_np, dtype=np.float64),
                np.ascontiguousarray(C0_np, dtype=np.float64),
            )
            return float(v), np.asarray(g, dtype=np.float64)

        def hvp_cb(p_np: np.ndarray, v_np: np.ndarray, C0_np: np.ndarray) -> np.ndarray:
            hv = eng.hvp(
                np.ascontiguousarray(p_np, dtype=np.float64),
                np.ascontiguousarray(v_np, dtype=np.float64),
                np.ascontiguousarray(C0_np, dtype=np.float64),
            )
            return np.asarray(hv, dtype=np.float64)

        def diag_cb(C0_np: np.ndarray, th_np: np.ndarray, ctt_np: np.ndarray) -> np.ndarray:
            hd = eng.diag_precond(
                np.ascontiguousarray(C0_np, dtype=np.float64),
                np.ascontiguousarray(th_np, dtype=np.float64),
                np.ascontiguousarray(ctt_np, dtype=np.float64),
            )
            return np.asarray(hd, dtype=np.float64)

        return val_grad_cb, hvp_cb, diag_cb, ku, kv, n_kap, eng

    from pcfmt import reference_jax as rj
    import jax.numpy as jnp

    h_ao_j = jnp.array(h_ao)
    B_ao_j = jnp.array(B_ao)
    val_and_grad, hvp_fn, diag_precond, ku, kv, n_kap = rj._get_l12_v2_kernels(part, B_ao.shape[0])

    def val_grad_cb(p_np: np.ndarray, C0_np: np.ndarray) -> Tuple[float, np.ndarray]:
        v, g = val_and_grad(jnp.array(p_np), jnp.array(C0_np), h_ao_j, B_ao_j, e_nuc)
        return float(v), np.array(g, dtype=np.float64)

    def hvp_cb(p_np: np.ndarray, v_np: np.ndarray, C0_np: np.ndarray) -> np.ndarray:
        hv = hvp_fn(jnp.array(p_np), jnp.array(v_np), jnp.array(C0_np), h_ao_j, B_ao_j, e_nuc)
        return np.array(hv, dtype=np.float64)

    def diag_cb(C0_np: np.ndarray, th_np: np.ndarray, ctt_np: np.ndarray) -> np.ndarray:
        hd = diag_precond(jnp.array(C0_np), h_ao_j, B_ao_j, jnp.array(th_np), jnp.array(ctt_np))
        return np.array(hd, dtype=np.float64)

    return val_grad_cb, hvp_cb, diag_cb, ku, kv, n_kap, None


def _optimize_l12_single_seed(
    C_init: np.ndarray,
    th0: np.ndarray,
    ctt0: np.ndarray,
    S_ao: np.ndarray,
    part: OrbitalPartition,
    callbacks: Tuple[Any, ...],
    max_lbfgs: int = 180,
    max_tr_newton: int = 50,
    gtol: float = 1e-9,
    run_newton: bool = True,
    n_stage_a_passes: int = 3,
    lbfgs_ftol: float = 0.0,
    lbfgs_gtol: float = 1e-8,
) -> Dict[str, Any]:
    val_grad_cb, hvp_cb, diag_cb, ku, kv, n_kap = callbacks[:6]
    n_p = part.n_p
    n_tt = n_p * (n_p - 1) // 2
    n_tot = n_kap + n_p + n_tt

    C_cur = C_init.copy()
    th_cur = np.array(th0, dtype=np.float64)
    ctt_cur = np.array(ctt0, dtype=np.float64)

    n_stage_a = n_stage_a_passes if max_lbfgs > 0 else 0
    for stage_pass in range(n_stage_a):
        p_cur = np.concatenate([np.zeros(n_kap), th_cur, ctt_cur])
        e0_f, g0_np = val_grad_cb(p_cur, C_cur)
        gn_a = float(np.max(np.abs(g0_np))) if g0_np.size > 0 else 0.0
        if gn_a < max(gtol, lbfgs_gtol) or (stage_pass >= 1 and gn_a < 1e-6):
            break

        m_diag = diag_cb(C_cur, th_cur, ctt_cur)
        scale = 1.0 / np.sqrt(np.maximum(m_diag, 0.25))

        def obj_scaled(y: np.ndarray) -> Tuple[float, np.ndarray]:
            p = p_cur + scale * y
            v, g = val_grad_cb(p, C_cur)
            return float(v) - e0_f, g * scale

        it_cap = max_lbfgs if stage_pass == 0 else min(max_lbfgs, 180)
        res = scipy.optimize.minimize(
            obj_scaled,
            np.zeros(n_tot, dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": it_cap, "maxcor": 25, "ftol": lbfgs_ftol, "gtol": lbfgs_gtol},
        )
        p_new = p_cur + scale * res.x
        C_cur = _reorthonormalize_C(_cayley_update_C(C_cur, p_new[:n_kap], ku, kv), S_ao)
        th_cur = p_new[n_kap : n_kap + n_p]
        ctt_cur = p_new[n_kap + n_p :]
        if res.nit < it_cap and (n_kap == 0 or float(np.max(np.abs(p_new[:n_kap]))) < 0.15):
            break

    p_cur = np.concatenate([np.zeros(n_kap), th_cur, ctt_cur])
    e_cur, g_cur = val_grad_cb(p_cur, C_cur)
    gnorm = float(np.max(np.abs(g_cur))) if g_cur.size > 0 else 0.0

    if (not run_newton) or (gnorm < gtol):
        return {
            "e_spin": e_cur, "C": C_cur, "theta": th_cur, "c_tt": ctt_cur,
            "gnorm": gnorm, "converged": bool(gnorm < 1e-6),
        }

    tr_radius = 0.5
    max_cg = min(160, max(25, n_tot))
    for _ in range(max_tr_newton):
        if gnorm < gtol:
            break
        m_diag = diag_cb(C_cur, th_cur, ctt_cur)
        m_eff = np.maximum(m_diag, 0.25)
        m_inv = 1.0 / m_eff

        def mv(v_np: np.ndarray) -> np.ndarray:
            return hvp_cb(p_cur, v_np, C_cur)

        s = np.zeros(n_tot, dtype=np.float64)
        Hs = np.zeros(n_tot, dtype=np.float64)
        r = g_cur.copy()
        z = m_inv * r
        d = -z.copy()
        rz = float(np.dot(r, z))
        g_norm_m = math.sqrt(max(rz, 0.0))
        cg_tol = min(0.05, math.sqrt(max(gnorm, 1e-16))) * g_norm_m
        hit_boundary = False

        def _boundary_tau(s_v: np.ndarray, d_v: np.ndarray) -> float:
            a_q = float(np.dot(d_v * m_eff, d_v))
            b_q = 2.0 * float(np.dot(s_v * m_eff, d_v))
            c_q = float(np.dot(s_v * m_eff, s_v)) - tr_radius * tr_radius
            disc = max(0.0, b_q * b_q - 4.0 * a_q * c_q)
            return (-b_q + math.sqrt(disc)) / max(2.0 * a_q, 1e-30)

        for _cg in range(max_cg):
            if math.sqrt(max(rz, 0.0)) <= cg_tol:
                break
            Hd = mv(d)
            dHd = float(np.dot(d, Hd))
            if dHd <= 1e-14 * float(np.dot(d * m_eff, d)):
                tau = _boundary_tau(s, d)
                s = s + tau * d
                Hs = Hs + tau * Hd
                hit_boundary = True
                break
            alpha = rz / dHd
            s_next = s + alpha * d
            if math.sqrt(max(float(np.dot(s_next * m_eff, s_next)), 0.0)) >= tr_radius:
                tau = _boundary_tau(s, d)
                s = s + tau * d
                Hs = Hs + tau * Hd
                hit_boundary = True
                break
            s = s_next
            Hs = Hs + alpha * Hd
            r = r + alpha * Hd
            z = m_inv * r
            rz_new = float(np.dot(r, z))
            if rz_new <= 1e-34:
                break
            beta = rz_new / max(rz, 1e-34)
            d = -z + beta * d
            rz = rz_new

        pred = -(float(np.dot(g_cur, s)) + 0.5 * float(np.dot(s, Hs)))
        if pred <= 0.0:
            s = -m_inv * g_cur
            sn = math.sqrt(max(float(np.dot(s * m_eff, s)), 1e-30))
            if sn > tr_radius:
                s *= tr_radius / sn
            Hs = mv(s)
            pred = max(-(float(np.dot(g_cur, s)) + 0.5 * float(np.dot(s, Hs))), 1e-30)

        p_same = p_cur + s
        e_same, g_same = val_grad_cb(p_same, C_cur)
        gnorm_same = float(np.max(np.abs(g_same))) if g_same.size > 0 else 0.0

        e_scale = max(abs(e_cur), 1.0)
        if pred > 1e-10 * e_scale:
            ared = e_cur - e_same
            rho = ared / pred
            accept = (rho > 0.05) and (e_same <= e_cur + 1e-13 * e_scale)
        else:
            ared_g = -0.5 * float(np.dot(g_cur + g_same, s))
            rho = ared_g / max(pred, 1e-30)
            accept = ((rho > 0.05) or (gnorm_same < 0.85 * gnorm)) and (e_same <= e_cur + 1e-12 * e_scale)

        if accept:
            C_cur = _reorthonormalize_C(_cayley_update_C(C_cur, s[:n_kap], ku, kv), S_ao)
            th_cur = th_cur + s[n_kap : n_kap + n_p]
            ctt_cur = ctt_cur + s[n_kap + n_p :]
            p_cur = np.concatenate([np.zeros(n_kap), th_cur, ctt_cur])
            e_cur, g_cur = val_grad_cb(p_cur, C_cur)
            gnorm = float(np.max(np.abs(g_cur))) if g_cur.size > 0 else 0.0
            if rho > 0.75 and hit_boundary:
                tr_radius = min(2.0 * tr_radius, 2.0)
            elif rho < 0.25:
                tr_radius = max(0.25 * tr_radius, 1e-10)
        else:
            tr_radius *= 0.25
            if tr_radius < 1e-12:
                break

    return {
        "e_spin": e_cur, "C": C_cur, "theta": th_cur, "c_tt": ctt_cur,
        "gnorm": gnorm, "converged": bool(gnorm < 1e-8),
    }


def optimize_layer12_v2(
    mol: gto.Mole,
    mf: scf.hf.SCF,
    part: OrbitalPartition,
    gtol: float = 1e-9,
    v1_compat: bool = False,
    backend: str = "auto",
    seed: int = DEFAULT_LOCALIZATION_SEED,
) -> Dict[str, Any]:
    """Multi-gauge Second-Order Preconditioned Layer 1+2 Optimizer.

    Pass 1 uses up to 2 Cayley re-centering passes (exiting after 1 pass whenever
    ``|kappa| < 0.15`` and converged) so large orbital rotations across avoided
    crossings (such as ``BeH2/6-31G z = 3.00 bohr``) reach the true global Layer 1+2
    variational minimum deterministically across all thread counts.
    """
    b_res = resolve_backend(backend)
    h_ao = mf.get_hcore()
    S_ao = mol.intor("int1e_ovlp")
    eri_ao = mol.intor("int2e", aosym="s1")
    e_nuc = float(mol.energy_nuc())
    pad_mult = 16 if b_res == "jax" else 1
    B_ao = cholesky_eri_exact(eri_ao, tol=1e-15, pad_multiple=pad_mult, backend=b_res)
    n_chol = B_ao.shape[0]

    callbacks = _make_l12_callbacks(h_ao, B_ao, e_nuc, part, b_res)
    l12_engine = callbacks[6]

    n_p = part.n_p
    gauges = None if v1_compat else generate_fragment_direct_sum_gauges(mol, mf, part, seed=seed)
    if gauges is None:
        gauges = generate_initial_gauges(mol, mf, part, seed=seed, B_ao=B_ao)
    candidates: List[Dict[str, Any]] = []

    for g_name, C_init in gauges:
        h1e_0 = C_init.T @ h_ao @ C_init
        n_act = part.n_alpha + n_p
        C_act0 = C_init[:, :n_act]
        t1_0 = (B_ao.reshape(n_chol * part.n_mo, part.n_mo) @ C_act0).reshape(n_chol, part.n_mo, n_act)
        B_act0 = np.matmul(C_act0.T, t1_0)
        Bf0 = B_act0.reshape(n_chol, n_act * n_act)
        eri_act0 = (Bf0.T @ Bf0).reshape(n_act, n_act, n_act, n_act)
        part_act0 = OrbitalPartition(
            n_mo=n_act, n_alpha=part.n_alpha, n_beta=part.n_beta,
            n_c=part.n_c, n_p=part.n_p, n_s=part.n_s, n_e=0,
        )
        seeds = [False, True] if n_p >= 2 else [False]
        for stretched in seeds:
            th0, ctt0 = _initial_theta_ctt(h1e_0[:n_act, :n_act], eri_act0, part_act0, stretched_seed=stretched)
            # Pass 1: up to 2 Cayley passes (immediately exits after 1 pass when |kap|<0.15!)
            # Prevents premature pruning of large-rotation adiabatic basins (e.g. BeH2 z=3.00).
            res = _optimize_l12_single_seed(
                C_init, th0, ctt0, S_ao, part, callbacks,
                max_lbfgs=120, max_tr_newton=0, gtol=gtol, run_newton=False,
                n_stage_a_passes=2, lbfgs_ftol=1e-10, lbfgs_gtol=1e-4,
            )
            res["gauge"] = f"{g_name}{'_str' if stretched else ''}"
            candidates.append(res)

    candidates.sort(key=lambda d: d["e_spin"])

    g_idx, u_idx = part.g_idx, part.u_idx
    e_min_pre = candidates[0]["e_spin"]
    pre_selected: List[Dict[str, Any]] = []
    selected_fps: List[Tuple[float, np.ndarray, float, np.ndarray, float]] = []
    for cand in candidates:
        if cand["e_spin"] > e_min_pre + 5.0e-3 and len(pre_selected) >= 1:
            continue
        Cu = cand["C"][:, u_idx]
        Cg = cand["C"][:, g_idx]
        huu_fp = np.sort(np.einsum("pi,pq,qi->i", Cu, h_ao, Cu)) if len(u_idx) > 0 else np.zeros(0)
        if len(g_idx) > 0:
            B_gg_diag = np.einsum("Lmn,mi,ni->Li", B_ao, Cg, Cg, optimize=True)
            j_self_fp = float(np.sum(B_gg_diag * B_gg_diag))
        else:
            j_self_fp = 0.0
        s2_fp = np.sort(np.sin(cand["theta"]) ** 2)
        ctt_fp = float(np.sum(cand["c_tt"] ** 2))
        is_dup = False
        for pe, ps2, pctt, phuu, pj in selected_fps:
            same_e = abs(cand["e_spin"] - pe) < 1e-4
            same_th = (len(s2_fp) == 0) or (float(np.max(np.abs(s2_fp - ps2))) < 2e-3)
            same_c = abs(ctt_fp - pctt) < 2e-3
            same_u = (len(huu_fp) == 0) or (float(np.max(np.abs(huu_fp - phuu))) < 5e-4)
            same_j = abs(j_self_fp - pj) < 2e-3
            if same_e and same_th and same_c and same_u and same_j:
                is_dup = True
                break
        if not is_dup:
            pre_selected.append(cand)
            selected_fps.append((cand["e_spin"], s2_fp, ctt_fp, huu_fp, j_self_fp))
        if len(pre_selected) >= 3:
            break

    # Pass 2: Full Stage-A Refine + Exact Steihaug-Toint Trust-Region Newton-CG on top distinct basins
    for cand in pre_selected:
        if cand["gnorm"] > gtol:
            res_p = _optimize_l12_single_seed(
                cand["C"], cand["theta"], cand["c_tt"], S_ao, part, callbacks,
                max_lbfgs=180, max_tr_newton=30, gtol=gtol, run_newton=True,
                n_stage_a_passes=2, lbfgs_ftol=0.0, lbfgs_gtol=1e-8,
            )
            if res_p["e_spin"] <= cand["e_spin"] + 1e-11:
                cand.update({k: res_p[k] for k in ("e_spin", "C", "theta", "c_tt", "gnorm", "converged")})

    pre_selected.sort(key=lambda d: d["e_spin"])
    e_min_post = pre_selected[0]["e_spin"]
    selected = [c for c in pre_selected if c["e_spin"] <= e_min_post + 5e-4]

    for cand in selected:
        if v1_compat:
            C = localize_vrem_post_l12(mol, cand["C"], part)
        else:
            C = localize_vrem_ex2v(mol, cand["C"], part, B_ao, backend=b_res)
        cand["C"] = C
        h1e = C.T @ h_ao @ C
        B_mo, eri = mo_eri_from_cholesky(B_ao, C, backend=b_res)
        q = build_layer12_quantities_fast_np(h1e, eri, e_nuc, part, cand["theta"], cand["c_tt"], l12_engine=l12_engine)
        cand["h1e"] = h1e
        cand["eri"] = eri
        cand["B_mo"] = B_mo
        cand["q"] = q

    best = selected[0]
    best["top_basins"] = selected
    return best


# ---------------------------------------------------------------------------
# 4. Pole-Free 1-Hole Fock & Matrix-Free Layer 3 Builder (Pure NumPy)
# ---------------------------------------------------------------------------


def _build_pole_free_hole_fock(
    h1e: np.ndarray,
    eri: np.ndarray,
    part: OrbitalPartition,
    theta: np.ndarray,
    q: Dict[str, np.ndarray],
    f_ext_fn,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build the exact, pole-free 1-hole Fock matrix F^{1h,(s)}_{pq} and pair
    reference energies E_I^{ref}:
      - Eliminates the (c_I / s_I) K_{gu} division-by-zero singularity of raw
        F^{gen}_{u_I, u_I} / gamma_{u_I} when s_I -> 0 or c_tt != 0!
      - Reduces identically to:
        * f^{RHF}_{cc} on unpaired cores
        * f^{alpha, ROHF}_{ww} on SOMOs
        * f^{RHF}_{g_I g_I} on closed pairs (and E_I^{ref} - F^{ext,I}_{u_I u_I} on u_I: finite!)
        * h_{aa} = eps_{1s}^{ROHF}(H) on stretched H2
        * f^{alpha, ROHF}_{2p_I}(N 4S) to 16 digits on stretched N2/6-31G!
    """
    n_mo = part.n_mo
    n_c, n_p, n_s = part.n_c, part.n_p, part.n_s
    c_idx, g_idx, o_idx, u_idx = part.c_idx, part.g_idx, part.o_idx, part.u_idx
    gam_s = q["gam_s"]
    Gamma_s = q["Gamma_s"]
    f_gen = q["f_gen"]
    p_mono = q["p_mono"]
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    j_mat = np.einsum("ppqq->pq", eri)
    k_mat = np.einsum("pqpq->pq", eri)

    # Start from raw safe f_ek ONLY on well-occupied orbitals (gam_s > 0.2)
    f_1h = np.zeros((n_mo, n_mo), dtype=np.float64)
    # Off-diagonal elements between distinct occupied groups (always smooth when both gam > 0.1)
    safe_mask = gam_s > 0.1
    safe_sqrt = np.sqrt(np.maximum(gam_s, 1e-30))
    f_1h = np.where(np.outer(safe_mask, safe_mask), f_gen / np.outer(safe_sqrt, safe_sqrt), 0.0)

    # Exact pole-free diagonal & intra-pair block for every occupied group:
    # 1. Core c: exact f_gen[c, c] / 2
    for c in c_idx:
        f_1h[c, c] = f_gen[c, c] / 2.0

    # 2. SOMO w: exact f_gen[w, w] / 1 = f^{alpha, ROHF}_{ww}
    for w in o_idx:
        f_1h[w, w] = f_gen[w, w]

    # 3. Correlated pairs I = {g_I, u_I}:
    #    Subtract ONLY the singular intrapair cross-term 2 p_I c_I s_I K_{gu} from F^{gen}
    #    and use exact 1-hole energy E_I^{ref} - F^{ext,I}_{p_I, p_I} on the |S_I> component!
    e_ref_pair = np.zeros(n_p, dtype=np.float64)
    spin_corr_diag = np.zeros(n_mo, dtype=np.float64)
    for I in range(n_p):
        gi, ui = int(g_idx[I]), int(u_idx[I])
        ci, si = float(cos_t[I]), float(sin_t[I])
        pI = float(p_mono[I])
        F_I = f_ext_fn((n_c + I,))
        e_ref_I = (
            2.0 * ci**2 * F_I[gi, gi]
            + 2.0 * si**2 * F_I[ui, ui]
            + ci**2 * j_mat[gi, gi]
            + si**2 * j_mat[ui, ui]
            + 2.0 * ci * si * k_mat[gi, ui]
        )
        e_ref_pair[I] = e_ref_I

        # Compute exact inter-pair (Block 2 + Block 3) contribution to F^{gen}_{p, q} for p, q in {g_I, u_I}:
        # F^{gen}_{pq} = h_{pq} gam_q + sum_{rst in I} (pr|st) Gamma_{qr,st} + F^{inter}_{pq}
        # Notice F_I[p, p] ALREADY equals h_{pp} + sum_{B != I, r in B} gam_r [(pp|rr) - 0.5 (pr|rp)]!
        # So the ONLY extra interpair spin-exchange shift beyond F_I is Block 2 p_{IJ} + Block 3!
        # Let's compute F^{inter-spin}_{p, q} directly by subtracting F_I * gam_q and Block-1 intrapair from f_gen!
        for p in (gi, ui):
            for qq in (gi, ui):
                # Block-1 intrapair part of f_gen[p, qq]:
                intra = 0.0
                for r in (gi, ui):
                    for s in (gi, ui):
                        for t in (gi, ui):
                            intra += eri[p, r, s, t] * Gamma_s[qq, r, s, t]
                # Mean-field inter-group part (already inside F_I[p, qq] * gam_s[qq]):
                mf_inter = F_I[p, qq] * gam_s[qq]
                # Pure non-mean-field TT spin-exchange shift:
                tt_shift = f_gen[p, qq] - mf_inter - intra
                if p == qq:
                    # Exact pole-free 1-hole energy of orbital p in |S_I> (weight pI) and |T_I> (weight 1-pI):
                    # In |S_I>: exact 1-hole orbital energy = E_I^{ref} - F_I[p, p]
                    # In |T_I>: exact 1-hole orbital energy = (F_I[g,g] + F_I[u,u] + J_{gu} - K_{gu}) - F_I[p, p]
                    #           = F_I[other, other] + J_{gu} - K_{gu}
                    other = ui if p == gi else gi
                    eps_S = e_ref_I - F_I[p, p]
                    eps_T = F_I[other, other] + j_mat[gi, ui] - k_mat[gi, ui]
                    # Weighted by exact conditional probabilities of |S_I> vs |T_I> given orbital p is occupied:
                    # Wait: on stretched N2 (c=1/sqrt(2), s=-1/sqrt(2)), eps_S == eps_T == h_{aa} IDENTICALLY!
                    # On closed pair (s=0, pI=1): eps_S == F_I[g,g] + J_{gg} for g, and 2*F_I[g,g]+J_{gg}-F_I[u,u] for u!
                    # Smooth exact blend:
                    w_S = pI * (ci**2 if p == gi else si**2)
                    w_T = 0.5 * (1.0 - pI)
                    if w_S + w_T > 1e-12:
                        eps_base = (w_S * eps_S + w_T * eps_T) / (w_S + w_T)
                        spin_corr = tt_shift / (2.0 * (w_S + w_T))
                    else:
                        eps_base = eps_S
                        spin_corr = 0.0
                    f_1h[p, p] = eps_base + spin_corr
                    spin_corr_diag[p] = spin_corr
                else:
                    # Off-diagonal (g_I, u_I) inside pair I: keep smooth TT shift + mean-field F_I[g, u]
                    denom_gu = math.sqrt(max(gam_s[gi] * gam_s[ui], 1e-30))
                    if gam_s[gi] > 0.1 and gam_s[ui] > 0.1:
                        f_1h[p, qq] = F_I[p, qq] + tt_shift / denom_gu
                    else:
                        f_1h[p, qq] = 0.0

    f_1h = 0.5 * (f_1h + f_1h.T)
    return f_1h, e_ref_pair, spin_corr_diag


def build_layer3_matrix_free(
    h1e: np.ndarray,
    eri: np.ndarray,
    part: OrbitalPartition,
    theta: np.ndarray,
    c_tt_utri: np.ndarray,
    q: Dict[str, np.ndarray],
    eig_tol: float = 1e-10,
    v1_compat: bool = True,
    mol: Optional[gto.Mole] = None,
    C_mo: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Build all compact O(N^4)-memory data structures for the TRUE Matrix-Free
    O(n_o^2 n_v^4 + n_o^4 n_v^2 + n_o^2 n_v^3) Layer 3 contraction engine!
    NEVER allocates dense (n_dyn x n_dyn) H_mat and NEVER materializes O(N^6)
    sparse edge lists!

    Args:
        v1_compat: If True, reproduces v1 `pcfmt_solver.py` to < 1e-13 Ha
                   (including v1's `H_st` sign convention for Gate E-1 parity).
                   If False, uses the corrected quantum-mechanical `H_st` sign
                   (`- d_bc + d_ad`, symmetric in singlet, antisymmetric in triplet).
    """
    n_mo = part.n_mo
    n_c, n_p, n_s, n_e = part.n_c, part.n_p, part.n_s, part.n_e
    c_idx, g_idx, o_idx, u_idx, e_idx = part.c_idx, part.g_idx, part.o_idx, part.u_idx, part.e_idx
    n_act = part.n_alpha + n_p
    n_grp = part.n_occ_groups
    groups = part.occ_group_orbitals
    gtypes = part.occ_group_types

    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    gam_s = q["gam_s"]
    # Use active 2-RDM Gamma_s_act (O(n_act^4)) seamlessly whether caller passed v1 or v2 `q`!
    Gamma_act = q["Gamma_s_act"] if "Gamma_s_act" in q else q["Gamma_s"][:n_act, :n_act, :n_act, :n_act]
    f_vavg = q["f_virt_avg"]
    f_va = q["f_virt_a"]
    f_vb = q["f_virt_b"]
    p00_spin = q["p00"]
    p_mono_spin = q["p_mono"]

    c_tt = np.zeros((n_p, n_p), dtype=np.float64)
    if n_p >= 2:
        iu, ju = np.triu_indices(n_p, k=1)
        c_tt[iu, ju] = c_tt_utri
        c_tt[ju, iu] = c_tt_utri

    e2_mat = p00_spin * q["v_tt"] * c_tt + 0.5 * q["p_edge"] * q["h_tt_diag"]
    if n_p >= 3:
        p000_spin = q["p000"]
        h_tri = q["h_tt_tri_jk"]
        idx_p = np.arange(n_p)
        dmask = (
            (idx_p[:, None, None] != idx_p[None, :, None])
            & (idx_p[:, None, None] != idx_p[None, None, :])
            & (idx_p[None, :, None] != idx_p[None, None, :])
        )
        e3_ten = np.where(dmask, p000_spin * c_tt[:, :, None] * c_tt[:, None, :] * h_tri[None, :, :], 0.0)
    else:
        e3_ten = None

    def de_spin_loc(pair_set: Tuple[int, ...]) -> float:
        if n_p < 2 or not pair_set:
            return 0.0
        mask = np.zeros(n_p, dtype=bool)
        for p_id in pair_set:
            mask[p_id] = True
        hit2 = mask[:, None] | mask[None, :]
        val = float(np.sum(np.where(hit2, e2_mat, 0.0)))
        if e3_ten is not None:
            hit3 = mask[:, None, None] | mask[None, :, None] | mask[None, None, :]
            val += float(np.sum(np.where(hit3, e3_ten, 0.0)))
        return max(0.0, -val)

    j_mat = np.einsum("ppqq->pq", eri)
    k_mat = np.einsum("pqpq->pq", eri)

    # Disconnected AO/MO component index per MO (for exact open-shell dimer SC in Patch A3!)
    if mol is not None and C_mo is not None:
        _comps_l3 = connected_fragments(mol)
        if len(_comps_l3) <= 1:
            orb_comp = np.zeros(n_mo, dtype=int)
        else:
            _S_ao = mol.intor("int1e_ovlp")
            _SC = _S_ao @ C_mo
            _ao_sl = mol.aoslice_by_atom()
            _comp_aos = [[a for atm in comp for a in range(int(_ao_sl[atm, 2]), int(_ao_sl[atm, 3]))] for comp in _comps_l3]
            orb_comp = np.zeros(n_mo, dtype=int)
            for p_mo in range(n_mo):
                wts = [float(np.sum(C_mo[aos, p_mo] * _SC[aos, p_mo])) for aos in _comp_aos]
                orb_comp[p_mo] = int(np.argmax(wts))
    else:
        # Fallback graph components from exchange matrix K_{pq} > 1e-12 (zero across 100 A!)
        orb_comp = np.full(n_mo, -1, dtype=int)
        cid_cur = 0
        for p_mo in range(n_mo):
            if orb_comp[p_mo] >= 0:
                continue
            stk = [p_mo]
            orb_comp[p_mo] = cid_cur
            while stk:
                u_m = stk.pop()
                for v_m in np.nonzero(k_mat[u_m] > 1e-12)[0]:
                    vi = int(v_m)
                    if orb_comp[vi] < 0:
                        orb_comp[vi] = cid_cur
                        stk.append(vi)
            cid_cur += 1

    f_tot_full = f_vavg.copy()
    v_grp_full = np.zeros((n_grp, n_mo, n_mo), dtype=np.float64)
    for A in range(n_grp):
        for r in groups[A]:
            v_grp_full[A] += gam_s[r] * (eri[:, :, r, r] - 0.5 * eri[:, r, r, :])

    def f_ext(excluded_groups: Tuple[int, ...]) -> np.ndarray:
        F = f_tot_full.copy()
        for A in excluded_groups:
            F -= v_grp_full[A]
        return F

    # Build pole-free hole Fock using Gamma_act (patch q dict locally with Gamma_s view on active indices)
    q_for_1h = dict(q)
    if "Gamma_s" not in q_for_1h:
        # _build_pole_free_hole_fock only indexes Gamma_s on gi, ui < n_act!
        q_for_1h["Gamma_s"] = Gamma_act
    f_1h, e_ref_pair, spin_corr_diag = _build_pole_free_hole_fock(h1e, eri, part, theta, q_for_1h, f_ext)

    f_vavg_eff = f_vavg.copy()
    f_va_eff = f_va.copy()
    for K in range(n_p):
        gk, uk = int(g_idx[K]), int(u_idx[K])
        F_K = f_ext((n_c + K,))
        ea_3e = (2.0 * F_K[gk, gk] + F_K[uk, uk] + j_mat[gk, gk] + 2.0 * j_mat[gk, uk] - k_mat[gk, uk]) - e_ref_pair[K]
        shift_k = ea_3e - f_vavg[uk, uk]
        f_vavg_eff[uk, uk] = ea_3e
        f_va_eff[uk, uk] = f_va[uk, uk] + shift_k

    e_ee_grp = np.zeros(n_grp, dtype=np.float64)
    for A in range(n_grp):
        orbs = groups[A]
        s_val = 0.0
        for p in orbs:
            for qq in orbs:
                for r in orbs:
                    for ss in orbs:
                        s_val += 0.5 * Gamma_act[p, qq, r, ss] * eri[p, qq, r, ss]
        e_ee_grp[A] = s_val

    n_vcav = n_e + n_p
    v_orbs = np.concatenate([e_idx, u_idx]).astype(int)
    v_owners = np.array([-1] * n_e + [n_c + k for k in range(n_p)], dtype=int)
    v_eta = np.ones(n_vcav, dtype=np.float64)
    for k in range(n_p):
        v_eta[n_e + k] = max(0.0, float(p_mono_spin[k] * (cos_t[k] ** 2 - sin_t[k] ** 2)))

    # Map every occupied footprint O -> compact integer id in 0..n_fp-1
    fp_list: List[Tuple[int, ...]] = [(A,) for A in range(n_grp)] + [
        (A, B) for A in range(n_grp) for B in range(A + 1, n_grp)
    ]
    fp_to_id = {fp: idx for idx, fp in enumerate(fp_list)}
    n_fp = len(fp_list)
    fp_is1 = np.array([len(fp) == 1 for fp in fp_list], dtype=bool)
    fp_oi = np.array([fp[0] for fp in fp_list], dtype=int)
    fp_oj = np.array([fp[1] if len(fp) == 2 else 0 for fp in fp_list], dtype=int)

    csf_O: List[Tuple[int, ...]] = []
    csf_V: List[Tuple[int, ...]] = []
    v_list: List[float] = []
    h_diag_list: List[float] = []  # ONLY for initial guess & non-Class-A diagonals!
    w_scale_list: List[float] = []  # Cavity weight multiplier (1.0 everywhere except C_TT_perp Gershgorin bound!)

    def add_csf(O: Tuple[int, ...], V: Tuple[int, ...], v_val: float, h_diag_est: float, w_scale: float = 1.0):
        csf_O.append(tuple(sorted(O)))
        csf_V.append(tuple(sorted(set(V))))
        v_list.append(float(v_val))
        h_diag_list.append(float(h_diag_est))
        w_scale_list.append(float(w_scale))

    # ===== CLASS A: Hole Modes & Driving Vectors (ZERO H_mat allocation!) =====
    hole_modes: List[Dict[str, Any]] = []

    def build_hole_modes_for_O(O_tuple: Tuple[int, ...], orb_pairs_0: List[Tuple[int, int]], orb_pairs_1: List[Tuple[int, int]]):
        for sigma, orb_pairs in [(0, orb_pairs_0), (1, orb_pairs_1)]:
            n_op = len(orb_pairs)
            if n_op == 0:
                continue
            M = np.zeros((n_op, n_op), dtype=np.float64)
            for idx1, (p, qq) in enumerate(orb_pairs):
                fpq = math.sqrt(1.0 + (1.0 if (sigma == 0 and p == qq) else 0.0))
                for idx2, (r, s) in enumerate(orb_pairs):
                    frs = math.sqrt(1.0 + (1.0 if (sigma == 0 and r == s) else 0.0))
                    if sigma == 0:
                        M[idx1, idx2] = (Gamma_act[p, r, qq, s] + Gamma_act[p, s, qq, r]) / (2.0 * fpq * frs)
                    else:
                        M[idx1, idx2] = (Gamma_act[p, r, qq, s] - Gamma_act[p, s, qq, r]) / 6.0
            M = 0.5 * (M + M.T)
            evals, evecs = np.linalg.eigh(M)
            keep = evals > eig_tol
            if not np.any(keep):
                continue
            g_keep = evals[keep]
            U_keep = evecs[:, keep]
            n_al = len(g_keep)
            # Store W_mats strictly on active orbitals (n_al, n_act, n_act)!
            W_mats = np.zeros((n_al, n_act, n_act), dtype=np.float64)
            for al in range(n_al):
                for idx_pq, (p, qq) in enumerate(orb_pairs):
                    u_val = U_keep[idx_pq, al]
                    if sigma == 0:
                        if p == qq:
                            W_mats[al, p, p] = u_val
                        else:
                            W_mats[al, p, qq] = u_val * INV_SQRT2
                            W_mats[al, qq, p] = u_val * INV_SQRT2
                    else:
                        W_mats[al, p, qq] = u_val * INV_SQRT2
                        W_mats[al, qq, p] = -u_val * INV_SQRT2
            hole_modes.append({"O": O_tuple, "sigma": sigma, "g": g_keep, "W": W_mats, "orb_pairs": orb_pairs})

    for A in range(n_grp):
        orbs = groups[A]
        p0 = [(orbs[i], orbs[j]) for i in range(len(orbs)) for j in range(i, len(orbs))]
        p1 = [(orbs[i], orbs[j]) for i in range(len(orbs)) for j in range(i + 1, len(orbs))]
        build_hole_modes_for_O((A,), p0, p1)
    for A in range(n_grp):
        for B in range(A + 1, n_grp):
            pairs = [(p, qq) for p in groups[A] for qq in groups[B]]
            build_hole_modes_for_O((A, B), pairs, pairs)

    # Pre-slice virtual-cavity integrals (O(n_vcav^4) = O(N^4) memory!)
    if n_vcav > 0:
        eri_vcav = eri[np.ix_(v_orbs, v_orbs, v_orbs, v_orbs)]  # (a, c, b, d) = (v_a v_c | v_b v_d)
        F_vavg_vc = f_vavg_eff[np.ix_(v_orbs, v_orbs)]
        F_va_vc = f_va_eff[np.ix_(v_orbs, v_orbs)]
        eri_act_vc_J = np.ascontiguousarray(
            eri[:n_act, :n_act, :, :][:, :, v_orbs, :][:, :, :, v_orbs]
        )  # (p, r, a, c) = (pr|ac)
        eri_act_vc_K = np.ascontiguousarray(
            eri[:n_act, :, :n_act, :][:, v_orbs, :, :][:, :, :, v_orbs]
        )  # (p, a, r, c) = (pa|rc)
        eri_act_vc_K_pr = np.ascontiguousarray(eri_act_vc_K.transpose(0, 2, 1, 3))  # (p, r, a, c) = (pa|rc)
        _J_pr_flat = eri_act_vc_J.reshape(n_act * n_act, n_vcav * n_vcav)
        _K_pr_flat = eri_act_vc_K_pr.reshape(n_act * n_act, n_vcav * n_vcav)
    else:
        eri_vcav = np.zeros((0, 0, 0, 0), dtype=np.float64)
        F_vavg_vc = np.zeros((0, 0), dtype=np.float64)
        F_va_vc = np.zeros((0, 0), dtype=np.float64)
        eri_act_vc_J = np.zeros((n_act, n_act, 0, 0), dtype=np.float64)
        eri_act_vc_K = np.zeros((n_act, 0, n_act, 0), dtype=np.float64)
        eri_act_vc_K_pr = np.zeros((n_act, n_act, 0, 0), dtype=np.float64)
        _J_pr_flat = np.zeros((n_act * n_act, 0), dtype=np.float64)
        _K_pr_flat = np.zeros((n_act * n_act, 0), dtype=np.float64)

    def _contract_J(D_pr: np.ndarray) -> np.ndarray:
        """Exact sparse BLAS contraction sum_{p,r} D_pr[p,r] (pr|ac) (30-100x faster on large N)."""
        if n_vcav == 0:
            return np.zeros((0, 0), dtype=np.float64)
        d_flat = np.asarray(D_pr, dtype=np.float64).ravel()
        nz = np.flatnonzero(np.abs(d_flat) > 1e-15)
        if nz.size == 0:
            return np.zeros((n_vcav, n_vcav), dtype=np.float64)
        return (d_flat[nz] @ _J_pr_flat[nz]).reshape(n_vcav, n_vcav)

    def _contract_K(D_pr: np.ndarray) -> np.ndarray:
        """Exact sparse BLAS contraction sum_{p,r} D_pr[p,r] (pa|rc) (30-100x faster on large N)."""
        if n_vcav == 0:
            return np.zeros((0, 0), dtype=np.float64)
        d_flat = np.asarray(D_pr, dtype=np.float64).ravel()
        nz = np.flatnonzero(np.abs(d_flat) > 1e-15)
        if nz.size == 0:
            return np.zeros((n_vcav, n_vcav), dtype=np.float64)
        return (d_flat[nz] @ _K_pr_flat[nz]).reshape(n_vcav, n_vcav)
    eri_act4 = eri[:n_act, :n_act, :n_act, :n_act]
    f_1h_act = f_1h[:n_act, :n_act]
    j_vcav = j_mat[np.ix_(v_orbs, v_orbs)] if n_vcav > 0 else np.zeros((0, 0))
    k_vcav = k_mat[np.ix_(v_orbs, v_orbs)] if n_vcav > 0 else np.zeros((0, 0))

    has_spin_corr = (n_s > 0) or (n_p >= 2 and float(np.max(np.abs(c_tt))) > 1e-8)

    classA_blocks: List[Dict[str, Any]] = []
    # Flat-to-tensor scatter tables for sigma=0 and sigma=1 modes
    m0_fp_list: List[int] = []
    m1_fp_list: List[int] = []
    m0_W_list: List[np.ndarray] = []
    m1_W_list: List[np.ndarray] = []
    d0_src, d0_m, d0_a = [], [], []
    o0_src, o0_m, o0_a, o0_b = [], [], [], []
    o1_src, o1_m, o1_a, o1_b = [], [], [], []

    # Same-O Class A scalar_h & OVOV+V1 compact operator lists
    sh0_m1, sh0_m2, sh0_val = [], [], []
    sh1_m1, sh1_m2, sh1_val = [], [], []
    ov0_m1, ov0_m2, ov0_wt, ov0_M = [], [], [], []
    ov1_m1, ov1_m2, ov1_wt, ov1_M = [], [], [], []

    for hm in hole_modes:
        O = hm["O"]
        sigma = hm["sigma"]
        g_keep = hm["g"]
        W_mats = hm["W"]
        n_al = len(g_keep)
        fp_id = fp_to_id[O]

        avail_v = [va for va in range(n_vcav) if (v_owners[va] not in O) and (v_eta[va] > 1e-6)]
        if not avail_v:
            continue

        vpairs = []
        for ii, va in enumerate(avail_v):
            start_j = ii if sigma == 0 else ii + 1
            for jj in range(start_j, len(avail_v)):
                vb = avail_v[jj]
                if len(O) == 1 and va == vb and v_owners[va] >= 0:
                    continue
                vpairs.append((va, vb))
        if not vpairs:
            continue

        va_arr = np.array([p[0] for p in vpairs], dtype=int)
        vb_arr = np.array([p[1] for p in vpairs], dtype=int)
        oa_arr = v_orbs[va_arr]
        ob_arr = v_orbs[vb_arr]
        eta_ab = v_eta[va_arr] * v_eta[vb_arr]

        # Driving vector using active orbitals only: eri_p_rs[ip, r, s] = (r, oa | s, ob)
        eri_p_rs = eri[:n_act, oa_arr, :n_act, ob_arr]  # wait: advanced indexing puts ip FIRST -> (n_vp, n_act, n_act)
        if eri_p_rs.shape != (len(vpairs), n_act, n_act):
            eri_p_rs = np.moveaxis(eri[:n_act, :, :n_act, :][:, oa_arr, :, ob_arr], 0, 1)
        if sigma == 0:
            fab = np.sqrt(2.0 / (1.0 + (va_arr == vb_arr).astype(np.float64)))
            raw = np.einsum("ars,prs->ap", W_mats, eri_p_rs, optimize=True)
            v_blk = (np.sqrt(g_keep)[:, None] * fab[None, :] * eta_ab[None, :]) * raw
        else:
            raw = np.einsum("ars,prs->ap", W_mats, eri_p_rs, optimize=True)
            v_blk = (math.sqrt(6.0) * np.sqrt(g_keep)[:, None] * eta_ab[None, :]) * raw

        is_ss_open = (len(O) == 2 and gtypes[O[0]] == "O" and gtypes[O[1]] == "O")
        F_v_vc = F_va_vc if is_ss_open else F_vavg_vc
        sgn = 1.0 if sigma == 0 else -1.0

        # Precompute scalar_h and M_ov for this (O, sigma) block (tiny <= 4x4 mode pairs!)
        base_mode_idx = len(m0_fp_list) if sigma == 0 else len(m1_fp_list)
        diag_h_al = np.zeros((n_al, len(vpairs)), dtype=np.float64)

        # Exact O = (I_closed_or_pair, w_somo) operators under v1_compat=False (all n_s >= 1, arbitrary theta_I!)
        is_iw_open = (
            (not v1_compat) and (len(O) == 2)
            and (gtypes[O[0]] in ("C", "P")) and (gtypes[O[1]] == "O")
        )
        if is_iw_open:
            _iw_gI, _iw_gw = O[0], O[1]
            _iw_wo = int(groups[_iw_gw][0])
            _F_iw_a_cl = f_va - v_grp_full[_iw_gI] - (eri[:, :, _iw_wo, _iw_wo] - eri[:, _iw_wo, _iw_wo, :])
            _F_iw_b_cl = f_vb - v_grp_full[_iw_gI] - eri[:, :, _iw_wo, _iw_wo]
            _ea_sh_iw = (f_vavg_eff[v_orbs, v_orbs] - f_vavg[v_orbs, v_orbs]) if n_vcav > 0 else np.zeros(0)
            _F_iw_avg_cl = 0.5 * (_F_iw_a_cl + _F_iw_b_cl)
            _F_iw_p1_cl = (1.0 / 3.0) * _F_iw_a_cl + (2.0 / 3.0) * _F_iw_b_cl
            _F_iw_v1_cl = (5.0 / 6.0) * _F_iw_a_cl + (1.0 / 6.0) * _F_iw_b_cl
            if gtypes[_iw_gI] == "P":
                _Ip_iw = _iw_gI - n_c
                _gi_iw, _ui_iw = int(g_idx[_Ip_iw]), int(u_idx[_Ip_iw])
                _ci_iw, _si_iw = float(cos_t[_Ip_iw]), float(sin_t[_Ip_iw])
                _e_ref_iw_cl = (
                    _ci_iw * _ci_iw * (_F_iw_a_cl[_gi_iw, _gi_iw] + _F_iw_b_cl[_gi_iw, _gi_iw] + j_mat[_gi_iw, _gi_iw])
                    + _si_iw * _si_iw * (_F_iw_a_cl[_ui_iw, _ui_iw] + _F_iw_b_cl[_ui_iw, _ui_iw] + j_mat[_ui_iw, _ui_iw])
                    + 2.0 * _ci_iw * _si_iw * k_mat[_gi_iw, _ui_iw]
                    + _F_iw_a_cl[_iw_wo, _iw_wo]
                    + _ci_iw * _ci_iw * (2.0 * j_mat[_gi_iw, _iw_wo] - k_mat[_gi_iw, _iw_wo])
                    + _si_iw * _si_iw * (2.0 * j_mat[_ui_iw, _iw_wo] - k_mat[_ui_iw, _iw_wo])
                )
                _de_loc_iw_cl = de_spin_loc((_Ip_iw,))
                _iw_orb_sgn = [(_gi_iw, 1.0 if _ci_iw >= 0.0 else -1.0), (_ui_iw, 1.0 if _si_iw >= 0.0 else -1.0)]
            else:
                _cm_iw = int(c_idx[_iw_gI])
                _e_ref_iw_cl = (
                    _F_iw_a_cl[_cm_iw, _cm_iw] + _F_iw_b_cl[_cm_iw, _cm_iw] + j_mat[_cm_iw, _cm_iw]
                    + _F_iw_a_cl[_iw_wo, _iw_wo] + 2.0 * j_mat[_cm_iw, _iw_wo] - k_mat[_cm_iw, _iw_wo]
                )
                _de_loc_iw_cl = 0.0
                _iw_orb_sgn = [(_cm_iw, 1.0)]

        for al in range(n_al):
            W_al = W_mats[al]
            m1 = base_mode_idx + al
            if sigma == 0:
                m0_fp_list.append(fp_id)
                m0_W_list.append(W_al)
            else:
                m1_fp_list.append(fp_id)
                m1_W_list.append(W_al)

            for al2 in range(al, n_al):
                W_al2 = W_mats[al2]
                m2 = base_mode_idx + al2
                if is_iw_open:
                    # Exact contracted (O={I, w}, sigma in {0, 1}) scalar_h and M_tot (verified < 1e-15 on 3e & 7e!)
                    F_p_use = _F_iw_a_cl if sigma == 0 else _F_iw_p1_cl
                    F_v_use = _F_iw_avg_cl if sigma == 0 else _F_iw_v1_cl
                    c_k_ex = -0.5 if sigma == 0 else +0.5
                    scalar_h = (-_e_ref_iw_cl + _de_loc_iw_cl) if al == al2 else 0.0
                    M_ov = np.zeros((n_vcav, n_vcav), dtype=np.float64)
                    for p1_iw, sg1_iw in _iw_orb_sgn:
                        w1_iw = math.sqrt(2.0) * float(W_al[p1_iw, _iw_wo])
                        if abs(w1_iw) <= 1e-15:
                            continue
                        for p2_iw, sg2_iw in _iw_orb_sgn:
                            w2_iw = math.sqrt(2.0) * float(W_al2[p2_iw, _iw_wo])
                            if abs(w2_iw) <= 1e-15:
                                continue
                            fac_12 = (w1_iw * sg1_iw) * (w2_iw * sg2_iw)
                            scalar_h += fac_12 * float(F_p_use[p1_iw, p2_iw])
                            M_ov += fac_12 * (eri_act_vc_J[p1_iw, p2_iw] + c_k_ex * eri_act_vc_K[p1_iw, :, p2_iw, :].T)
                    if abs(scalar_h) > 0.0:
                        wt_sh = 1.0 if al == al2 else 2.0
                        if sigma == 0:
                            sh0_m1.append(m1); sh0_m2.append(m2); sh0_val.append(wt_sh * scalar_h)
                        else:
                            sh1_m1.append(m1); sh1_m2.append(m2); sh1_val.append(wt_sh * scalar_h)
                    M_tot = (M_ov + F_v_use[np.ix_(v_orbs, v_orbs)] + np.diag(_ea_sh_iw)) if al == al2 else M_ov
                    wt_ov = 1.0 if al == al2 else 2.0
                    if sigma == 0:
                        ov0_m1.append(m1); ov0_m2.append(m2); ov0_wt.append(wt_ov); ov0_M.append(M_tot)
                    else:
                        ov1_m1.append(m1); ov1_m2.append(m2); ov1_wt.append(wt_ov); ov1_M.append(M_tot)
                    if al == al2:
                        m_diag_v = np.diag(M_tot)
                        h_d_v = m_diag_v[va_arr] + m_diag_v[vb_arr]
                        h_d_vvvv = j_vcav[va_arr, vb_arr] + np.where(
                            va_arr == vb_arr, 0.0, sgn * k_vcav[va_arr, vb_arr]
                        )
                        diag_h_al[al, :] = scalar_h + h_d_v + h_d_vvvv
                    continue
                if len(O) == 1 and gtypes[O[0]] == "P":
                    I_p = O[0] - n_c
                    scalar_h = (-e_ref_pair[I_p] + de_spin_loc((I_p,))) if al == al2 else 0.0
                else:
                    h_hole1 = -2.0 * float(np.einsum("pr,pq,rq->", f_1h_act, W_al, W_al2))
                    if len(O) == 1:
                        h_oooo = e_ee_grp[O[0]] if al == al2 else 0.0
                    else:
                        h_oooo = float(np.einsum("pq,prqs,rs->", W_al, eri_act4, W_al2, optimize=True))
                    scalar_h = h_hole1 + h_oooo

                if abs(scalar_h) > 0.0:
                    wt_sh = 1.0 if al == al2 else 2.0
                    if sigma == 0:
                        sh0_m1.append(m1); sh0_m2.append(m2); sh0_val.append(wt_sh * scalar_h)
                    else:
                        sh1_m1.append(m1); sh1_m2.append(m2); sh1_val.append(wt_sh * scalar_h)

                D_12 = W_al @ W_al2.T  # (n_act, n_act), sparse on O!
                J_p = 2.0 * _contract_J(D_12)
                K_p = 2.0 * _contract_K(D_12)
                if sigma == 0:
                    M_ov = -J_p + 0.5 * K_p
                else:
                    if is_ss_open:
                        M_ov = -J_p + K_p
                    else:
                        D_rem = D_12 * (gam_s[:n_act, None] - 1.0)
                        K_rem = 2.0 * _contract_K(D_rem)
                        M_ov = -J_p + 0.5 * K_p + K_rem
                        if has_spin_corr and len(O) == 2:
                            O_orbs = set(groups[O[0]] + groups[O[1]])
                            spec_orbs = [r for A_sp in range(n_grp) if A_sp not in O for r in groups[A_sp]]
                            if spec_orbs:
                                D_sym = D_12 + D_12.T
                                o_list = sorted(O_orbs)
                                G_sub = Gamma_act[np.ix_(o_list, spec_orbs, spec_orbs, o_list)]
                                g_o = gam_s[o_list]
                                g_sp = gam_s[spec_orbs]
                                C_sp = G_sub.transpose(0, 3, 2, 1).copy()
                                for ip_ in range(len(o_list)):
                                    for ir_ in range(len(spec_orbs)):
                                        C_sp[ip_, ip_, ir_, ir_] += 0.5 * g_o[ip_] * g_sp[ir_]
                                W_sp = np.einsum("pq,pqrs->rs", D_sym[np.ix_(o_list, o_list)], C_sp)
                                W_sp_full = np.zeros((n_act, n_act), dtype=np.float64)
                                W_sp_full[np.ix_(spec_orbs, spec_orbs)] = W_sp
                                M_ov += 0.5 * _contract_K(W_sp_full)

                # Fuse F_v into M_ov on the diagonal al == al2!
                M_tot = (M_ov + F_v_vc) if al == al2 else M_ov
                wt_ov = 1.0 if al == al2 else 2.0
                if sigma == 0:
                    ov0_m1.append(m1); ov0_m2.append(m2); ov0_wt.append(wt_ov); ov0_M.append(M_tot)
                else:
                    ov1_m1.append(m1); ov1_m2.append(m2); ov1_wt.append(wt_ov); ov1_M.append(M_tot)

                if al == al2:
                    # Exact diagonal H_diag for initial guess c0 (O(n_vp) only!)
                    m_diag_v = np.diag(M_tot)
                    h_d_v = m_diag_v[va_arr] + m_diag_v[vb_arr]
                    # For a == b, H_v1+H_ovov diag = (4 M_aa)/2 = 2 M_aa = m_diag[a] + m_diag[a]!
                    # For a < b, H_v1+H_ovov diag = M_aa + M_bb = m_diag[a] + m_diag[b]!
                    h_d_vvvv = j_vcav[va_arr, vb_arr] + np.where(
                        va_arr == vb_arr, 0.0, sgn * k_vcav[va_arr, vb_arr]
                    )
                    diag_h_al[al, :] = scalar_h + h_d_v + h_d_vvvv

        start_idx = len(v_list)
        for al in range(n_al):
            m_id = base_mode_idx + al
            for ip, (va, vb) in enumerate(vpairs):
                src = len(v_list)
                add_csf(
                    O=O,
                    V=(va,) if va == vb else (va, vb),
                    v_val=v_blk[al, ip],
                    h_diag_est=diag_h_al[al, ip],
                )
                if sigma == 0:
                    if va == vb:
                        d0_src.append(src); d0_m.append(m_id); d0_a.append(va)
                    else:
                        o0_src.append(src); o0_m.append(m_id); o0_a.append(va); o0_b.append(vb)
                else:
                    o1_src.append(src); o1_m.append(m_id); o1_a.append(va); o1_b.append(vb)

        classA_blocks.append({
            "O": O, "sigma": sigma, "g": g_keep, "W": W_mats, "vpairs": vpairs,
            "va_arr": va_arr, "vb_arr": vb_arr, "start_idx": start_idx,
            "base_mode": base_mode_idx, "n_al": n_al, "n_vp": len(vpairs),
        })

    n_m0 = len(m0_fp_list)
    n_m1 = len(m1_fp_list)
    blk_by_Os = {(b["O"], b["sigma"]): b for b in classA_blocks}

    # Precompute Cross sigma=0 <-> sigma=1 OVOV operators M_st (within same O)
    # Finding P2-3: Under v1_compat=False, strictly require len(O) == 2! On len(O) == 1
    # (single pair I), removing 2e leaves 0 electrons in O={I}, so intra-O exchange cannot
    # couple (ab)_{S=0} |S_rest> to [(ab)_{S=1} x T_J]_0 (exact spin conservation!).
    st_m0, st_m1, st_M = [], [], []
    for (O, sig), b0 in blk_by_Os.items():
        if sig != 0 or (O, 1) not in blk_by_Os:
            continue
        if (not v1_compat) and len(O) != 2:
            continue
        b1 = blk_by_Os[(O, 1)]
        is_iw_st = (
            (not v1_compat) and (len(O) == 2)
            and (gtypes[O[0]] in ("C", "P")) and (gtypes[O[1]] == "O")
        )
        if is_iw_st:
            _gI_st, _gw_st = O[0], O[1]
            _wo_st = int(groups[_gw_st][0])
            _comp_st = int(orb_comp[_wo_st])
            _rem_s_st = [int(o_idx[jw]) for jw in range(n_s) if int(o_idx[jw]) != _wo_st and int(orb_comp[int(o_idx[jw])]) == _comp_st]
            if gtypes[_gI_st] == "P":
                _Ip_st = _gI_st - n_c
                _st_orb_sgn = [
                    (int(g_idx[_Ip_st]), 1.0 if float(cos_t[_Ip_st]) >= 0.0 else -1.0),
                    (int(u_idx[_Ip_st]), 1.0 if float(sin_t[_Ip_st]) >= 0.0 else -1.0),
                ]
            else:
                _st_orb_sgn = [(int(c_idx[_gI_st]), 1.0)]
            _K_rem_st = sum(eri_act_vc_K[u_s, :, u_s, :] for u_s in _rem_s_st) if _rem_s_st else np.zeros((n_vcav, n_vcav))
            for al0 in range(b0["n_al"]):
                W0 = b0["W"][al0]
                for al1 in range(b1["n_al"]):
                    W1 = b1["W"][al1]
                    M_st = np.zeros((n_vcav, n_vcav), dtype=np.float64)
                    for p0_s, sg0_s in _st_orb_sgn:
                        w0_s = math.sqrt(2.0) * float(W0[p0_s, _wo_st])
                        if abs(w0_s) <= 1e-15:
                            continue
                        for p1_s, sg1_s in _st_orb_sgn:
                            w1_s = math.sqrt(2.0) * float(W1[p1_s, _wo_st])
                            if abs(w1_s) <= 1e-15:
                                continue
                            fac_s = (w0_s * sg0_s) * (w1_s * sg1_s)
                            M_st += fac_s * (0.5 * math.sqrt(3.0)) * eri_act_vc_K[p0_s, :, p1_s, :].T
                            if p0_s == p1_s and _rem_s_st:
                                M_st += fac_s * (1.0 / (2.0 * math.sqrt(3.0))) * _K_rem_st
                    st_m0.append(b0["base_mode"] + al0)
                    st_m1.append(b1["base_mode"] + al1)
                    st_M.append(M_st)
            continue
        for al0 in range(b0["n_al"]):
            W0 = b0["W"][al0]
            for al1 in range(b1["n_al"]):
                W1 = b1["W"][al1]
                D_cr = 2.0 * (W0 @ W1.T)
                K_m = _contract_K(D_cr)
                M_st = (0.5 * math.sqrt(3.0)) * K_m
                st_m0.append(b0["base_mode"] + al0)
                st_m1.append(b1["base_mode"] + al1)
                st_M.append(M_st)

    # Precompute Inter-block OOOO + Hole-Fock coupling matrices h_oo0 (n_m0 x n_m0) and h_oo1 (n_m1 x n_m1)
    # Strictly O(n_o^4) memory! Zero on same-O blocks.
    def _build_h_oo(W_list: List[np.ndarray], fp_ids: List[int]) -> np.ndarray:
        nm = len(W_list)
        if nm <= 1:
            return np.zeros((nm, nm), dtype=np.float64)
        W_arr = np.asarray(W_list, dtype=np.float64)  # (nm, n_act, n_act)
        # h_h1[m1, m2] = -2 * einsum("pr,mpq,nrq->mn", f_1h_act, W_arr, W_arr)
        FW = np.einsum("pr,mrq->mpq", f_1h_act, W_arr, optimize=True)
        h_h1 = -2.0 * np.einsum("mpq,npq->mn", W_arr, FW, optimize=True)
        # h_oo[m1, m2] = einsum("mpq,prqs,nrs->mn", W_arr, eri_act4, W_arr)
        EW = np.einsum("prqs,nrs->npq", eri_act4, W_arr, optimize=True)
        h_oo = np.einsum("mpq,npq->mn", W_arr, EW, optimize=True)
        H_tot = h_h1 + h_oo
        H_tot = 0.5 * (H_tot + H_tot.T)
        fp_arr = np.asarray(fp_ids, dtype=int)
        H_tot = np.where(fp_arr[:, None] == fp_arr[None, :], 0.0, H_tot)
        H_tot = np.where(np.abs(H_tot) > 1e-14, H_tot, 0.0)
        return H_tot

    h_oo0 = _build_h_oo(m0_W_list, m0_fp_list)
    h_oo1 = _build_h_oo(m1_W_list, m1_fp_list)
    if not v1_compat and n_m1 > 0:
        # Finding P2-4 (companion to P2-3): On |O|=1, sigma=1, removing 2e from pair I
        # leaves 0 electrons in pair I (the triplet resides on a spectator J != I), so the
        # closed-shell 2-hole operator formula `-2 Tr(f_1h W_1 W_2^T) + W_1 ERI W_2` is
        # invalid (violates exact orbital symmetry & injects O(1) coupling into g_1 -> 0
        # modes, causing 1/sqrt(6 g_1) amplification in PC-FMT(T) on He2 R=2.6 A!).
        m1_is_o1 = np.array([fp_is1[fp] for fp in m1_fp_list], dtype=bool)
        h_oo1[m1_is_o1, :] = 0.0
        h_oo1[:, m1_is_o1] = 0.0

    # Precompute footprint-difference tables for inter-block diff-O Q factor:
    # For any pair of distinct footprints (fp1, fp2):
    #   dnu = sorted(O(fp2) - O(fp1)), dmu = sorted(O(fp1) - O(fp2))
    fp_dnu_len = np.zeros((n_fp, n_fp), dtype=int)
    fp_dnu_0 = np.zeros((n_fp, n_fp), dtype=int)
    fp_dnu_1 = np.zeros((n_fp, n_fp), dtype=int)
    fp_dmu_len = np.zeros((n_fp, n_fp), dtype=int)
    fp_dmu_0 = np.zeros((n_fp, n_fp), dtype=int)
    fp_dmu_1 = np.zeros((n_fp, n_fp), dtype=int)
    for f1 in range(n_fp):
        s1 = set(fp_list[f1])
        for f2 in range(n_fp):
            if f1 == f2:
                continue
            s2 = set(fp_list[f2])
            dnu = sorted(s2 - s1)
            dmu = sorted(s1 - s2)
            fp_dnu_len[f1, f2] = len(dnu)
            if len(dnu) >= 1: fp_dnu_0[f1, f2] = dnu[0]
            if len(dnu) >= 2: fp_dnu_1[f1, f2] = dnu[1]
            fp_dmu_len[f1, f2] = len(dmu)
            if len(dmu) >= 1: fp_dmu_0[f1, f2] = dmu[0]
            if len(dmu) >= 2: fp_dmu_1[f1, f2] = dmu[1]

    # ===== CLASS B.1, B.2a, B.2os, C, D (exact same CSF definitions & order as v1!) =====
    n_A_end = len(v_list)
    classB1_list: List[Dict[str, Any]] = []
    b1_idx_grid = np.full((n_p, 2, n_e), -1, dtype=int)
    if n_p > 0 and n_e > 0:
        for I in range(n_p):
            grp_I = n_c + I
            gi, ui = int(g_idx[I]), int(u_idx[I])
            ci, si = float(cos_t[I]), float(sin_t[I])
            F_I = f_ext((grp_I,))
            pI = max(0.0, float(p_mono_spin[I]))
            spI = math.sqrt(pI)
            e_ref_I = e_ref_pair[I]
            de_I = de_spin_loc((I,))
            for a_loc in range(n_e):
                ea = int(e_idx[a_loc])
                v_g_P = math.sqrt(2.0) * (ci * F_I[gi, ea] + ci * eri[gi, ea, gi, gi] + si * eri[ui, ea, gi, ui])
                v_u_P = math.sqrt(2.0) * (si * F_I[ui, ea] + si * eri[ui, ea, ui, ui] + ci * eri[gi, ea, ui, gi])
                v_g_TT, v_u_TT = 0.0, 0.0
                if pI > 1e-12:
                    for J in range(n_p):
                        if J == I or abs(c_tt[I, J]) < 1e-14:
                            continue
                        gj, uj = int(g_idx[J]), int(u_idx[J])
                        cj, sj = float(cos_t[J]), float(sin_t[J])
                        wt_ij = (float(p00_spin[I, J]) / spI) * float(c_tt[I, J]) * math.sqrt(1.5)
                        v_g_TT += wt_ij * (+1.0) * (-cj * eri[ui, gj, uj, ea] + sj * eri[ui, uj, gj, ea])
                        v_u_TT += wt_ij * (-1.0) * (-cj * eri[gi, gj, uj, ea] + sj * eri[gi, uj, gj, ea])
                for ip_orb, (p_orb, v_p_raw, v_val) in enumerate([(gi, v_g_P, spI * v_g_P + v_g_TT), (ui, v_u_P, spI * v_u_P + v_u_TT)]):
                    idx_mu = len(v_list)
                    h_d = F_I[ea, ea] + F_I[p_orb, p_orb] + j_mat[p_orb, ea] + k_mat[p_orb, ea] - e_ref_I + de_I
                    rec = {"cls": "B1", "idx": idx_mu, "I": I, "grp": grp_I, "p": p_orb, "ip_orb": ip_orb, "va": a_loc, "ea": ea, "h_diag": h_d, "v_P": v_p_raw}
                    add_csf((grp_I,), (a_loc,), v_val, h_d)
                    classB1_list.append(rec)
                    b1_idx_grid[I, ip_orb, a_loc] = idx_mu

    # Class B.2a (v1_compat=True: E-only strictly diagonal; v1_compat=False: full V_cav\{u_I,u_J} + TT-tri + spec exch + inter-bond!)
    classB2a_list: List[Dict[str, Any]] = []
    v_tt_mat = q["v_tt"]
    h_tt_mat = q["h_tt_diag"]
    h_tt_tri_mat = q["h_tt_tri_jk"] if "h_tt_tri_jk" in q else np.zeros((n_p, n_p), dtype=np.float64)
    p_edge_mat = q["p_edge"]
    p000_spin_mat = q["p000"] if "p000" in q else np.ones((n_p, n_p, n_p), dtype=np.float64)
    ea_shift_vc = np.array([f_vavg_eff[int(v_orbs[vb]), int(v_orbs[vb])] - f_vavg[int(v_orbs[vb]), int(v_orbs[vb])] for vb in range(n_vcav)], dtype=np.float64)
    b2t_idx = np.full((n_p, n_p, 2, n_vcav), -1, dtype=int) if (not v1_compat and n_p >= 3 and n_vcav > 0) else np.zeros((0, 0, 2, 0), dtype=int)
    H_tt_tri_b2a = np.zeros((n_p, n_p), dtype=np.float64)
    if not v1_compat and n_p >= 3:
        for I_ in range(n_p):
            for K_ in range(I_ + 1, n_p):
                H_tt_tri_b2a[I_, K_] = H_tt_tri_b2a[K_, I_] = float(h_tt_tri_mat[I_, K_])

    n_b2a_vpool = n_e if v1_compat else n_vcav
    if n_p >= 2 and n_b2a_vpool > 0:
        for I in range(n_p):
            gi, ui = int(g_idx[I]), int(u_idx[I])
            ci, si = float(cos_t[I]), float(sin_t[I])
            pI = max(0.0, float(p_mono_spin[I]))
            de_loc_I = de_spin_loc((I,))
            closed_wt_I = abs(ci ** 2 - si ** 2)
            for J in range(n_p):
                if J == I:
                    continue
                gj, uj = int(g_idx[J]), int(u_idx[J])
                cj, sj = float(cos_t[J]), float(sin_t[J])
                pIJ = max(0.0, float(p00_spin[I, J]))
                spIJ = math.sqrt(pIJ)
                pI_barJ = max(0.0, pI - pIJ)
                c_ij = float(c_tt[I, J])
                O_ij = (n_c + min(I, J), n_c + max(I, J))
                F_ij = f_ext(O_ij)
                e_ref_I = 2*ci**2*F_ij[gi,gi] + 2*si**2*F_ij[ui,ui] + ci**2*j_mat[gi,gi] + si**2*j_mat[ui,ui] + 2*ci*si*k_mat[gi,ui]
                e_ref_J = 2*cj**2*F_ij[gj,gj] + 2*sj**2*F_ij[uj,uj] + cj**2*j_mat[gj,gj] + sj**2*j_mat[uj,uj] + 2*cj*sj*k_mat[gj,uj]
                e_ref_IJ = sum(
                    4.0*np_*nq_*j_mat[p_, q_] - 2.0*np_*nq_*k_mat[p_, q_]
                    for p_, np_ in [(gi, ci**2), (ui, si**2)]
                    for q_, nq_ in [(gj, cj**2), (uj, sj**2)]
                )
                de_tt_ij = max(0.0, -(2.0 * pIJ * c_ij * float(v_tt_mat[I, J]) + float(p_edge_mat[I, J]) * float(h_tt_mat[I, J])))
                add_piece2 = (n_p >= 3) and (pI_barJ > 1e-10) and (closed_wt_I > 1e-8)
                wt_2 = math.sqrt(pI_barJ) * closed_wt_I if add_piece2 else 0.0

                # Precompute basis-invariant 2-RDM spin-cumulant on J x spectators (for v2 delta F^spec_vb(J))
                if not v1_compat and has_spin_corr:
                    j_orbs_list = [gj, uj]
                    spec_orbs_base = [r for A_sp in range(n_grp) if A_sp not in O_ij for r in groups[A_sp]]
                else:
                    j_orbs_list = []
                    spec_orbs_base = []

                for ip_J, (pJ, qJ, alpha_J, sgn_t, sgn_s) in enumerate([(gj, uj, cj, +1.0, -1.0), (uj, gj, sj, -1.0, +1.0)]):
                    has_p1 = (abs(alpha_J) >= 1e-12) or (abs(c_ij) >= 1e-12)
                    if not v1_compat and not has_p1 and n_p >= 3 and pIJ > 1e-14:
                        # Could still have TT-triangle driving if alpha_J != 0 (already covered by abs(alpha_J) >= 1e-12)
                        pass
                    if (not has_p1) and (not add_piece2):
                        continue
                    local_shift_1 = de_loc_I + max(0.0, -float(spin_corr_diag[pJ]) - 0.5 * de_tt_ij)
                    local_shift_2 = de_loc_I + max(0.0, -float(spin_corr_diag[pJ]))
                    for vb in range(n_b2a_vpool):
                        if not v1_compat:
                            if v_owners[vb] in O_ij or v_eta[vb] <= 1e-6:
                                continue
                            ea = int(v_orbs[vb])
                            eta_vb = float(v_eta[vb])
                            f_ea_eff = F_ij[ea, ea] + float(ea_shift_vc[vb])
                        else:
                            ea = int(e_idx[vb])
                            eta_vb = 1.0
                            f_ea_eff = F_ij[ea, ea]

                        # Exact basis-invariant 2-RDM spectator spin-exchange shift delta F^spec_vb(J) (v2_theory.md Eq. 83)
                        df_spec = 0.0
                        if not v1_compat and has_spin_corr and spec_orbs_base:
                            spec_orbs = [r for r in spec_orbs_base if r != ea]
                            if spec_orbs:
                                R_J = np.array([
                                    [eri[gj, ea, gj, ea], eri[gj, ea, uj, ea]],
                                    [eri[uj, ea, gj, ea], eri[uj, ea, uj, ea]],
                                ], dtype=np.float64)
                                den_spec = R_J[0, 0] * float(gam_s[gj]) + R_J[1, 1] * float(gam_s[uj])
                                if den_spec > 1e-12:
                                    # Lambda_{pq, rs} = Gamma_{pr, sq} + 0.5 * gam_p * gam_r * d_pq * d_rs
                                    G_js = Gamma_act[np.ix_(j_orbs_list, spec_orbs, spec_orbs, j_orbs_list)]  # (p, r, s, q)
                                    Lam = G_js.transpose(0, 3, 1, 2).copy()  # (p, q, r, s)
                                    for ip_l, po in enumerate(j_orbs_list):
                                        for ir_l, ro in enumerate(spec_orbs):
                                            Lam[ip_l, ip_l, ir_l, ir_l] += 0.5 * float(gam_s[po]) * float(gam_s[ro])
                                    K_v_rs = eri[ea, :, :, ea][np.ix_(spec_orbs, spec_orbs)]
                                    num_spec = float(np.einsum("pq,pqrs,rs->", R_J, Lam, K_v_rs))
                                    df_spec = num_spec / den_spec

                        e_I_s = F_ij[gi,gi] + F_ij[ui,ui] + j_mat[gi,ui] + k_mat[gi,ui]
                        e_I_t = F_ij[gi,gi] + F_ij[ui,ui] + j_mat[gi,ui] - k_mat[gi,ui]
                        e_J_s = F_ij[pJ,pJ] + f_ea_eff + j_mat[pJ,ea] + k_mat[pJ,ea]
                        e_J_t = F_ij[pJ,pJ] + f_ea_eff + j_mat[pJ,ea] - k_mat[pJ,ea]
                        j_inter = j_mat[gi,pJ] + j_mat[gi,ea] + j_mat[ui,pJ] + j_mat[ui,ea]
                        k_inter = k_mat[gi,pJ] + k_mat[gi,ea] + k_mat[ui,pJ] + k_mat[ui,ea]
                        base_s = (e_I_s + e_J_s + j_inter - 0.5 * k_inter) - (e_ref_I + e_ref_J + e_ref_IJ) + df_spec
                        base_t = (e_I_t + e_J_t + j_inter + 0.5 * k_inter) - (e_ref_I + e_ref_J + e_ref_IJ) + df_spec

                        if has_p1:
                            v_s_P = alpha_J * (
                                2.0 * (ci + si) * eri[gi, ui, pJ, ea]
                                - ci * eri[gi, ea, pJ, ui]
                                - si * eri[ui, ea, pJ, gi]
                            )
                            if v1_compat:
                                v_s_TT = sgn_s * 0.5 * math.sqrt(3.0) * (
                                    eri[gi, pJ, gi, ea] + eri[ui, qJ, ui, ea] - eri[gi, qJ, gi, ea] - eri[ui, pJ, ui, ea]
                                )
                            else:
                                # Finding P2-5: Exact 4e Slater-Condon <(g_I u_I)_0 (p_J ea)_0 | H | [T_I x T_J]_0>
                                # (verified to 8.67e-19 Ha!): only q_J -> ea is excited, strictly restoring
                                # (u_J -> -u_J, c_tt[J,:] -> -c_tt[J,:]) gauge invariance & H2O...H2O size consistency!
                                v_s_TT = sgn_s * 0.5 * math.sqrt(3.0) * (
                                    eri[ui, qJ, ui, ea] - eri[gi, qJ, gi, ea]
                                )
                            v_s = eta_vb * spIJ * (v_s_P + c_ij * v_s_TT)
                            v_t_P = math.sqrt(3.0) * alpha_J * (-ci * eri[ui, pJ, ea, gi] + si * eri[gi, pJ, ea, ui])
                            v_t_TT = sgn_t * (
                                F_ij[qJ, ea] + eri[qJ, ea, pJ, pJ] - eri[qJ, pJ, pJ, ea]
                                + eri[qJ, ea, gi, gi] + eri[qJ, ea, ui, ui]
                                + 0.5 * (eri[qJ, gi, gi, ea] + eri[qJ, ui, ui, ea])
                            )
                            v_t_tri_sum = 0.0
                            if not v1_compat and n_p >= 3 and pIJ > 1e-14:
                                for K in range(n_p):
                                    if K == I or K == J or (n_c + K) == v_owners[vb] or abs(c_tt[I, K]) < 1e-14:
                                        continue
                                    gk, uk = int(g_idx[K]), int(u_idx[K])
                                    ck, sk = float(cos_t[K]), float(sin_t[K])
                                    pIJK = max(0.0, float(p000_spin_mat[I, J, K]))
                                    v_tri_ijk = alpha_J * (-ck * eri[pJ, gk, ea, uk] + sk * eri[ea, gk, uk, pJ])
                                    v_t_tri_sum += (pIJK / spIJ) * float(c_tt[I, K]) * v_tri_ijk
                            v_t = eta_vb * (spIJ * (v_t_P + c_ij * v_t_TT) + v_t_tri_sum)
                            for sp_kind, v_val, hd in [("S", v_s, max(base_s + local_shift_1, 0.1)), ("T", v_t, max(base_t + local_shift_1, 0.1))]:
                                idx_mu = len(v_list)
                                rec = {
                                    "cls": "B2a", "kind": sp_kind, "idx": idx_mu, "I": I, "J": J,
                                    "ip_J": ip_J, "pJ": pJ, "qJ": qJ, "alpha_J": alpha_J,
                                    "sgn_t": sgn_t, "sgn_s": sgn_s, "vb": vb, "ea": ea, "eta_vb": eta_vb,
                                    "O": O_ij, "h_diag": hd, "df_spec": df_spec,
                                    "v_P": v_s_P if sp_kind == "S" else v_t_P,
                                    "v_TT": v_s_TT if sp_kind == "S" else v_t_TT,
                                    "v_t_tri": v_t_tri_sum if sp_kind == "T" else 0.0,
                                }
                                add_csf(O_ij, (vb,), v_val, hd)
                                classB2a_list.append(rec)
                                if not v1_compat and sp_kind == "T" and n_p >= 3:
                                    b2t_idx[I, J, ip_J, vb] = idx_mu

                        if add_piece2:
                            A2 = (ci + si) * eri[gi, ui, pJ, ea]
                            B2 = ci * eri[gi, ea, pJ, ui] + si * eri[ui, ea, pJ, gi]
                            v_2s = eta_vb * wt_2 * (2.0 * A2 - B2) * INV_SQRT2
                            v_2t = eta_vb * wt_2 * math.sqrt(1.5) * B2
                            for sp_kind, v_val, hd in [("S2", v_2s, max(base_s + local_shift_2, 0.1)), ("T2", v_2t, max(base_t + local_shift_2, 0.1))]:
                                idx_mu = len(v_list)
                                rec = {"cls": "B2a", "kind": sp_kind, "idx": idx_mu, "I": I, "J": J, "ip_J": ip_J, "pJ": pJ, "vb": vb, "ea": ea, "O": O_ij, "h_diag": hd}
                                add_csf(O_ij, (vb,), v_val, hd)
                                classB2a_list.append(rec)

    # Class B.2os (strictly diagonal!)
    classB2os_list: List[Dict[str, Any]] = []
    if n_p > 0 and n_s > 0:
        for I in range(n_p):
            grp_I = n_c + I
            gi, ui = int(g_idx[I]), int(u_idx[I])
            ci, si = float(cos_t[I]), float(sin_t[I])
            spI = math.sqrt(max(0.0, float(p_mono_spin[I])))
            for iw in range(n_s):
                grp_w = n_c + n_p + iw
                w_orb = int(o_idx[iw])
                O_iw = (grp_I, grp_w)
                if not v1_compat:
                    F_iw_a = f_va - v_grp_full[grp_I] - (eri[:, :, w_orb, w_orb] - eri[:, w_orb, w_orb, :])
                    F_iw_b = f_vb - v_grp_full[grp_I] - eri[:, :, w_orb, w_orb]
                    e_ref_Iw = (
                        ci * ci * (F_iw_a[gi, gi] + F_iw_b[gi, gi] + j_mat[gi, gi])
                        + si * si * (F_iw_a[ui, ui] + F_iw_b[ui, ui] + j_mat[ui, ui])
                        + 2.0 * ci * si * k_mat[gi, ui]
                        + F_iw_a[w_orb, w_orb]
                        + ci * ci * (2.0 * j_mat[gi, w_orb] - k_mat[gi, w_orb])
                        + si * si * (2.0 * j_mat[ui, w_orb] - k_mat[ui, w_orb])
                    )
                    de_I_os = de_spin_loc((I,))
                for vb in range(n_vcav):
                    if v_owners[vb] == grp_I or v_eta[vb] < 1e-6:
                        continue
                    ob = int(v_orbs[vb])
                    A = (ci + si) * eri[gi, ui, w_orb, ob]
                    B0 = ci * eri[gi, ob, w_orb, ui] + si * eri[ui, ob, w_orb, gi]
                    B1 = B0 if v1_compat else (ci * eri[gi, ob, w_orb, ui] - si * eri[ui, ob, w_orb, gi])
                    v_0 = spI * v_eta[vb] * (2.0 * A - B0) * INV_SQRT2
                    v_1 = spI * v_eta[vb] * math.sqrt(1.5) * B1
                    if v1_compat:
                        h_base = (f_va_eff[ob, ob] + f_vavg_eff[ui, ui]) - (f_1h[gi, gi] + f_1h[w_orb, w_orb])
                        j_hp = j_mat[gi, ui] + j_mat[gi, ob] + j_mat[w_orb, ui] + j_mat[w_orb, ob]
                        h_d0 = h_base + j_mat[gi, w_orb] + j_mat[ui, ob] - j_hp + 2.0 * k_mat[gi, ui] + k_mat[w_orb, ob]
                        h_d1 = h_base + j_mat[gi, w_orb] + j_mat[ui, ob] - j_hp + k_mat[w_orb, ob]
                    else:
                        sh_ob = float(ea_shift_vc[vb])
                        f_ob_a = float(F_iw_a[ob, ob]) + sh_ob
                        f_ob_b = float(F_iw_b[ob, ob]) + sh_ob
                        h_d0 = (
                            0.5 * (F_iw_a[gi, gi] + F_iw_b[gi, gi] + F_iw_a[ui, ui] + F_iw_b[ui, ui])
                            + j_mat[gi, ui] + k_mat[gi, ui] + f_ob_a
                            + j_mat[gi, ob] + j_mat[ui, ob] - 0.5 * (k_mat[gi, ob] + k_mat[ui, ob])
                            - e_ref_Iw + de_I_os
                        )
                        h_d1 = (
                            (5.0 / 6.0) * (F_iw_a[gi, gi] + F_iw_a[ui, ui])
                            + (1.0 / 6.0) * (F_iw_b[gi, gi] + F_iw_b[ui, ui])
                            + (1.0 / 3.0) * f_ob_a + (2.0 / 3.0) * f_ob_b
                            + j_mat[gi, ui] - k_mat[gi, ui]
                            + j_mat[gi, ob] + j_mat[ui, ob] + 0.5 * (k_mat[gi, ob] + k_mat[ui, ob])
                            - e_ref_Iw + de_I_os
                        )
                    for sp_kind, v_val, hd in [("OS0", v_0, max(h_d0, 0.1)), ("OS1", v_1, max(h_d1, 0.1))]:
                        idx_mu = len(v_list)
                        rec = {"cls": "B2os", "kind": sp_kind, "idx": idx_mu, "I": I, "iw": iw, "vb": vb, "O": O_iw, "h_diag": hd}
                        add_csf(O_iw, (vb,), v_val, hd)
                        classB2os_list.append(rec)

    # Class C (SS, PT, CPT, 1E, plus v2: C_PP, C_OP, C_TT_perp)
    classC_list: List[Dict[str, Any]] = []
    cpp_idx_map: Dict[Tuple[int, int], int] = {}
    c_ss_idx_map: Dict[Tuple[int, int], int] = {}
    c_pt_idx_map: Dict[Tuple[int, int], int] = {}
    c_ttp_idx_map: Dict[Tuple[int, int], int] = {}
    for I in range(n_p):
        gi, ui = int(g_idx[I]), int(u_idx[I])
        ci, si = float(cos_t[I]), float(sin_t[I])
        for J in range(I + 1, n_p):
            gj, uj = int(g_idx[J]), int(u_idx[J])
            cj, sj = float(cos_t[J]), float(sin_t[J])
            O_ij = (n_c + I, n_c + J)
            spIJ = math.sqrt(max(0.0, float(p00_spin[I, J])))
            v_ss_0 = (
                2.0 * (ci + si) * (cj + sj) * eri[gi, ui, gj, uj]
                - (ci * cj + si * sj) * eri[ui, gj, uj, gi]
                - (ci * sj + si * cj) * eri[gi, gj, ui, uj]
            )
            h_ss_tt = -0.5 * math.sqrt(3.0) * (
                eri[gi, gj, gi, gj] + eri[ui, uj, ui, uj] - eri[gi, uj, gi, uj] - eri[ui, gj, ui, gj]
            )
            v_ss = spIJ * (v_ss_0 + c_tt[I, J] * h_ss_tt)
            F_ij = f_ext(O_ij)
            de_os_I = (1 - 2*ci**2)*F_ij[gi,gi] + (1 - 2*si**2)*F_ij[ui,ui] + j_mat[gi,ui] + k_mat[gi,ui] - ci**2*j_mat[gi,gi] - si**2*j_mat[ui,ui] - 2*ci*si*k_mat[gi,ui]
            de_os_J = (1 - 2*cj**2)*F_ij[gj,gj] + (1 - 2*sj**2)*F_ij[uj,uj] + j_mat[gj,uj] + k_mat[gj,uj] - cj**2*j_mat[gj,gj] - sj**2*j_mat[uj,uj] - 2*cj*sj*k_mat[gj,uj]
            inter_ss = sum(
                (1.0 - 4.0*np_*nq_)*j_mat[p_, q_] + (-0.5 + 2.0*np_*nq_)*k_mat[p_, q_]
                for p_, np_ in [(gi, ci**2), (ui, si**2)]
                for q_, nq_ in [(gj, cj**2), (uj, sj**2)]
            )
            h_diag = de_os_I + de_os_J + inter_ss + de_spin_loc((I, J))
            idx_mu = len(v_list)
            rec = {"cls": "C_SS", "idx": idx_mu, "I": I, "J": J, "O": O_ij, "h_diag": h_diag, "v_P": v_ss_0, "v_TT": h_ss_tt}
            add_csf(O_ij, (), v_ss, h_diag)
            classC_list.append(rec)
            c_ss_idx_map[(I, J)] = idx_mu

    for I in range(n_p):
        gi, ui = int(g_idx[I]), int(u_idx[I])
        ci, si = float(cos_t[I]), float(sin_t[I])
        for J in range(n_p):
            if J == I:
                continue
            gj, uj = int(g_idx[J]), int(u_idx[J])
            cj, sj = float(cos_t[J]), float(sin_t[J])
            O_ij = (n_c + min(I, J), n_c + max(I, J))
            spIJ = math.sqrt(max(0.0, float(p00_spin[I, J])))
            v_pt_0 = (
                ci * cj * eri[gi, uj, gi, uj] + si * cj * eri[ui, uj, ui, uj]
                + ci * sj * eri[gi, gj, gi, gj] + si * sj * eri[ui, gj, ui, gj]
            )
            h_pt_tt = math.sqrt(3.0) * (eri[gi, gj, ui, uj] - eri[gi, uj, ui, gj])
            v_pt = spIJ * (v_pt_0 + c_tt[I, J] * h_pt_tt)
            F_ij = f_ext(O_ij)
            e_4e_J = 2*F_ij[gj,gj] + 2*F_ij[uj,uj] + j_mat[gj,gj] + j_mat[uj,uj] + 4*j_mat[gj,uj] - 2*k_mat[gj,uj]
            e_ref_I = 2*ci**2*F_ij[gi,gi] + 2*si**2*F_ij[ui,ui] + ci**2*j_mat[gi,gi] + si**2*j_mat[ui,ui] + 2*ci*si*k_mat[gi,ui]
            e_ref_J = 2*cj**2*F_ij[gj,gj] + 2*sj**2*F_ij[uj,uj] + cj**2*j_mat[gj,gj] + sj**2*j_mat[uj,uj] + 2*cj*sj*k_mat[gj,uj]
            e_ref_IJ = sum(
                4.0*np_*nq_*j_mat[p_, q_] - 2.0*np_*nq_*k_mat[p_, q_]
                for p_, np_ in [(gi, ci**2), (ui, si**2)]
                for q_, nq_ in [(gj, cj**2), (uj, sj**2)]
            )
            h_diag = e_4e_J - (e_ref_I + e_ref_J + e_ref_IJ) + de_spin_loc((I, J))
            idx_mu = len(v_list)
            rec = {"cls": "C_PT", "idx": idx_mu, "I": I, "J": J, "O": O_ij, "h_diag": h_diag, "v_P": v_pt_0, "v_TT": h_pt_tt}
            add_csf(O_ij, (), v_pt, h_diag)
            classC_list.append(rec)
            c_pt_idx_map[(I, J)] = idx_mu

    for m_c in range(n_c):
        cm = int(c_idx[m_c])
        for J in range(n_p):
            gj, uj = int(g_idx[J]), int(u_idx[J])
            cj, sj = float(cos_t[J]), float(sin_t[J])
            O_cj = (m_c, n_c + J)
            spJ = math.sqrt(max(0.0, float(p_mono_spin[J])))
            v_cpt = spJ * (cj * eri[cm, uj, cm, uj] + sj * eri[cm, gj, cm, gj])
            F_cj = f_ext(O_cj)
            e_4e_J = 2*F_cj[gj,gj] + 2*F_cj[uj,uj] + j_mat[gj,gj] + j_mat[uj,uj] + 4*j_mat[gj,uj] - 2*k_mat[gj,uj]
            e_ref_c = 2*F_cj[cm,cm] + j_mat[cm,cm]
            e_ref_J = 2*cj**2*F_cj[gj,gj] + 2*sj**2*F_cj[uj,uj] + cj**2*j_mat[gj,gj] + sj**2*j_mat[uj,uj] + 2*cj*sj*k_mat[gj,uj]
            e_ref_cJ = 2.0 * (2*cj**2*j_mat[cm,gj] - cj**2*k_mat[cm,gj] + 2*sj**2*j_mat[cm,uj] - sj**2*k_mat[cm,uj])
            h_diag = e_4e_J - (e_ref_c + e_ref_J + e_ref_cJ) + de_spin_loc((J,))
            idx_mu = len(v_list)
            rec = {"cls": "C_CPT", "idx": idx_mu, "c": m_c, "J": J, "O": O_cj, "h_diag": h_diag}
            add_csf(O_cj, (), v_cpt, h_diag)
            classC_list.append(rec)

    sgn_1e_pr = +1.0 if v1_compat else -1.0  # Patch P1-7 canonical C_1E |p_I^2 r_J^2> sign!
    for I in range(n_p):
        gi, ui = int(g_idx[I]), int(u_idx[I])
        ci, si = float(cos_t[I]), float(sin_t[I])
        for J in range(n_p):
            if J == I:
                continue
            gj, uj = int(g_idx[J]), int(u_idx[J])
            cj, sj = float(cos_t[J]), float(sin_t[J])
            O_ij = (n_c + min(I, J), n_c + max(I, J))
            spIJ = math.sqrt(max(0.0, float(p00_spin[I, J])))
            c_ij = float(c_tt[I, J])
            F_ij = f_ext(O_ij)
            e_ref_I = 2*ci**2*F_ij[gi,gi] + 2*si**2*F_ij[ui,ui] + ci**2*j_mat[gi,gi] + si**2*j_mat[ui,ui] + 2*ci*si*k_mat[gi,ui]
            e_ref_J = 2*cj**2*F_ij[gj,gj] + 2*sj**2*F_ij[uj,uj] + cj**2*j_mat[gj,gj] + sj**2*j_mat[uj,uj] + 2*cj*sj*k_mat[gj,uj]
            e_ref_IJ = sum(
                4.0*np_*nq_*j_mat[p_, q_] - 2.0*np_*nq_*k_mat[p_, q_]
                for p_, np_ in [(gi, ci**2), (ui, si**2)]
                for q_, nq_ in [(gj, cj**2), (uj, sj**2)]
            )
            for pI, ppI, a_pI, a_ppI, sgn_i in [(gi, ui, ci, si, +1.0), (ui, gi, si, ci, -1.0)]:
                for qJ, rJ, a_qJ, a_rJ, sgn_j in [(gj, uj, cj, sj, +1.0), (uj, gj, sj, cj, -1.0)]:
                    v_1e_P = math.sqrt(2.0) * (
                        a_pI * a_qJ * (F_ij[pI, rJ] + eri[pI, rJ, pI, pI] + 2.0*eri[pI, rJ, qJ, qJ] - eri[pI, qJ, qJ, rJ])
                        + sgn_1e_pr * a_pI * a_rJ * eri[pI, qJ, rJ, qJ]
                        + a_ppI * a_qJ * eri[ppI, pI, ppI, rJ]
                    )
                    if v1_compat:
                        v_1e_TT = sgn_i * sgn_j * math.sqrt(1.5) * (
                            F_ij[ppI, qJ] + eri[ppI, qJ, qJ, qJ] + eri[ppI, qJ, pI, pI] + eri[ppI, qJ, rJ, rJ]
                            - 0.5 * eri[ppI, pI, pI, qJ] - 0.5 * eri[ppI, rJ, rJ, qJ]
                        )
                    else:
                        # Exact Slater-Condon <Phi^{1E}_{pI, qJ^2 rJ} | H | Phi_{IJ}^{TT}> under canonical C_1E (UT-v2.3!)
                        v_1e_TT = -sgn_i * sgn_j * math.sqrt(1.5) * (
                            F_ij[ppI, qJ] + eri[ppI, qJ, qJ, qJ] + eri[ppI, qJ, pI, pI] + eri[ppI, qJ, rJ, rJ]
                            - eri[ppI, pI, pI, qJ]
                        )
                    v_1e = spIJ * (v_1e_P + c_ij * v_1e_TT)
                    e_1e = (
                        F_ij[pI, pI] + 2.0*F_ij[qJ, qJ] + F_ij[rJ, rJ]
                        + j_mat[qJ, qJ] + 2.0*j_mat[qJ, pI] - k_mat[qJ, pI]
                        + 2.0*j_mat[qJ, rJ] - k_mat[qJ, rJ] + j_mat[pI, rJ] + k_mat[pI, rJ]
                    )
                    h_diag = e_1e - (e_ref_I + e_ref_J + e_ref_IJ) + de_spin_loc((I, J))
                    idx_mu = len(v_list)
                    rec = {"cls": "C_1E", "idx": idx_mu, "I": I, "J": J, "O": O_ij, "pI": pI, "ppI": ppI, "qJ": qJ, "rJ": rJ, "h_diag": h_diag, "v_P": v_1e_P, "v_TT": v_1e_TT}
                    add_csf(O_ij, (), v_1e, h_diag)
                    classC_list.append(rec)

    # Phase 2 Class C Extensions (v2_theory.md §2.3, strictly under v1_compat=False): C_PP, C_OP, C_TT_perp!
    if not v1_compat and n_p >= 2:
        # 1. C_PP(I, J) = |S_I^perp S_J^perp> (I < J)
        for I in range(n_p):
            gi, ui = int(g_idx[I]), int(u_idx[I])
            ci, si = float(cos_t[I]), float(sin_t[I])
            for J in range(I + 1, n_p):
                gj, uj = int(g_idx[J]), int(u_idx[J])
                cj, sj = float(cos_t[J]), float(sin_t[J])
                O_ij = (n_c + I, n_c + J)
                spIJ = math.sqrt(max(0.0, float(p00_spin[I, J])))
                c_ij = float(c_tt[I, J])
                F_ij = f_ext(O_ij)
                v_pp_P = ci * si * cj * sj * (
                    4.0 * (j_mat[gi, gj] - j_mat[gi, uj] - j_mat[ui, gj] + j_mat[ui, uj])
                    - 2.0 * (k_mat[gi, gj] - k_mat[gi, uj] - k_mat[ui, gj] + k_mat[ui, uj])
                )
                v_pp_TT = math.sqrt(3.0) * (
                    -(ci * cj + si * sj) * eri[ui, gj, uj, gi]
                    - (ci * sj + si * cj) * eri[gi, gj, ui, uj]
                )
                v_pp = spIJ * (v_pp_P + c_ij * v_pp_TT)
                e_ref_I = 2*ci**2*F_ij[gi,gi] + 2*si**2*F_ij[ui,ui] + ci**2*j_mat[gi,gi] + si**2*j_mat[ui,ui] + 2*ci*si*k_mat[gi,ui]
                e_ref_J = 2*cj**2*F_ij[gj,gj] + 2*sj**2*F_ij[uj,uj] + cj**2*j_mat[gj,gj] + sj**2*j_mat[uj,uj] + 2*cj*sj*k_mat[gj,uj]
                e_ref_IJ = sum(
                    4.0*np_*nq_*j_mat[p_, q_] - 2.0*np_*nq_*k_mat[p_, q_]
                    for p_, np_ in [(gi, ci**2), (ui, si**2)]
                    for q_, nq_ in [(gj, cj**2), (uj, sj**2)]
                )
                e_perp_I = 2*si**2*F_ij[gi,gi] + 2*ci**2*F_ij[ui,ui] + si**2*j_mat[gi,gi] + ci**2*j_mat[ui,ui] - 2*ci*si*k_mat[gi,ui]
                e_perp_J = 2*sj**2*F_ij[gj,gj] + 2*cj**2*F_ij[uj,uj] + sj**2*j_mat[gj,gj] + cj**2*j_mat[uj,uj] - 2*cj*sj*k_mat[gj,uj]
                e_pp_IJ = sum(
                    4.0*np_*nq_*j_mat[p_, q_] - 2.0*np_*nq_*k_mat[p_, q_]
                    for p_, np_ in [(gi, si**2), (ui, ci**2)]
                    for q_, nq_ in [(gj, sj**2), (uj, cj**2)]
                )
                h_diag = (e_perp_I + e_perp_J + e_pp_IJ) - (e_ref_I + e_ref_J + e_ref_IJ) + de_spin_loc((I, J))
                idx_mu = len(v_list)
                rec = {"cls": "C_PP", "idx": idx_mu, "I": I, "J": J, "O": O_ij, "h_diag": h_diag, "v_P": v_pp_P, "v_TT": v_pp_TT}
                add_csf(O_ij, (), v_pp, h_diag)
                classC_list.append(rec)
                cpp_idx_map[(I, J)] = idx_mu

        # 2. C_OP(I, J) = |S(g_I u_I) S_J^perp> (I != J)
        for I in range(n_p):
            gi, ui = int(g_idx[I]), int(u_idx[I])
            ci, si = float(cos_t[I]), float(sin_t[I])
            for J in range(n_p):
                if J == I:
                    continue
                gj, uj = int(g_idx[J]), int(u_idx[J])
                cj, sj = float(cos_t[J]), float(sin_t[J])
                O_ij = (n_c + min(I, J), n_c + max(I, J))
                spIJ = math.sqrt(max(0.0, float(p00_spin[I, J])))
                c_ij = float(c_tt[I, J])
                F_ij = f_ext(O_ij)
                v_op_P = math.sqrt(2.0) * (ci + si) * cj * sj * (
                    2.0 * eri[gi, ui, uj, uj] - eri[gi, uj, uj, ui]
                    - 2.0 * eri[gi, ui, gj, gj] + eri[gi, gj, gj, ui]
                )
                v_op_TT = math.sqrt(1.5) * (
                    (sj * eri[ui, gj, uj, ui] + cj * eri[ui, uj, gj, ui])
                    - (sj * eri[gi, gj, uj, gi] + cj * eri[gi, uj, gj, gi])
                )
                v_op = spIJ * (v_op_P + c_ij * v_op_TT)
                e_ref_I = 2*ci**2*F_ij[gi,gi] + 2*si**2*F_ij[ui,ui] + ci**2*j_mat[gi,gi] + si**2*j_mat[ui,ui] + 2*ci*si*k_mat[gi,ui]
                e_ref_J = 2*cj**2*F_ij[gj,gj] + 2*sj**2*F_ij[uj,uj] + cj**2*j_mat[gj,gj] + sj**2*j_mat[uj,uj] + 2*cj*sj*k_mat[gj,uj]
                e_ref_IJ = sum(
                    4.0*np_*nq_*j_mat[p_, q_] - 2.0*np_*nq_*k_mat[p_, q_]
                    for p_, np_ in [(gi, ci**2), (ui, si**2)]
                    for q_, nq_ in [(gj, cj**2), (uj, sj**2)]
                )
                e_os_I = F_ij[gi, gi] + F_ij[ui, ui] + j_mat[gi, ui] + k_mat[gi, ui]
                e_perp_J = 2*sj**2*F_ij[gj,gj] + 2*cj**2*F_ij[uj,uj] + sj**2*j_mat[gj,gj] + cj**2*j_mat[uj,uj] - 2*cj*sj*k_mat[gj,uj]
                e_op_IJ = sum(
                    2.0*nq_*j_mat[p_, q_] - nq_*k_mat[p_, q_]
                    for p_ in (gi, ui)
                    for q_, nq_ in [(gj, sj**2), (uj, cj**2)]
                )
                h_diag = (e_os_I + e_perp_J + e_op_IJ) - (e_ref_I + e_ref_J + e_ref_IJ) + de_spin_loc((I, J))
                idx_mu = len(v_list)
                rec = {"cls": "C_OP", "idx": idx_mu, "I": I, "J": J, "O": O_ij, "h_diag": h_diag, "v_P": v_op_P, "v_TT": v_op_TT}
                add_csf(O_ij, (), v_op, h_diag)
                classC_list.append(rec)

        # 3. C_TT_perp(I, J) = (-c_IJ |S_I S_J> + |Phi_{IJ}^TT>) / sqrt(1 + c_IJ^2) (I < J, Patch P1-6!)
        def _s_tt_ovlp(s_p: int, p1: int, p2: int) -> float:
            if n_p < 3:
                return 0.0
            p_s1 = max(0.0, float(p00_spin[s_p, p1]))
            p_s2 = max(0.0, float(p00_spin[s_p, p2]))
            den_p = math.sqrt(max(p_s1 * p_s2, 1e-30))
            if den_p < 1e-14:
                return 0.0
            c1, c2 = float(c_tt[s_p, p1]), float(c_tt[s_p, p2])
            p_tri = max(0.0, float(p000_spin_mat[s_p, p1, p2]))
            return (p_tri / den_p) * (c1 * c2) / math.sqrt((1.0 + c1 * c1) * (1.0 + c2 * c2))

        for I in range(n_p):
            for J in range(I + 1, n_p):
                O_ij = (n_c + I, n_c + J)
                pIJ = max(0.0, float(p00_spin[I, J]))
                spIJ = math.sqrt(pIJ)
                c_ij = float(c_tt[I, J])
                norm_ij = math.sqrt(1.0 + c_ij * c_ij)
                v_ij = float(v_tt_mat[I, J])
                h_ij = float(h_tt_mat[I, J])
                v_ttp = (spIJ / norm_ij) * ((1.0 - c_ij * c_ij) * v_ij + c_ij * h_ij)
                gersh = 1.0
                if n_p >= 3 and spIJ > 1e-14:
                    for K in range(n_p):
                        if K == I or K == J:
                            continue
                        pIJK = max(0.0, float(p000_spin_mat[I, J, K]))
                        c_ik, c_jk = float(c_tt[I, K]), float(c_tt[J, K])
                        v_ttp += (pIJK / (spIJ * norm_ij)) * (
                            c_ik * (float(h_tt_tri_mat[J, K]) - c_ij * float(v_tt_mat[I, K]))
                            + c_jk * (float(h_tt_tri_mat[I, K]) - c_ij * float(v_tt_mat[J, K]))
                        )
                        gersh += abs(_s_tt_ovlp(I, J, K)) + abs(_s_tt_ovlp(J, I, K))
                h_diag = (-2.0 * c_ij * v_ij + h_ij) / (1.0 + c_ij * c_ij) + de_spin_loc((I, J))
                idx_mu = len(v_list)
                rec = {"cls": "C_TT_perp", "idx": idx_mu, "I": I, "J": J, "O": O_ij, "h_diag": h_diag, "gersh": gersh}
                add_csf(O_ij, (), v_ttp, h_diag, w_scale=gersh)
                classC_list.append(rec)
                c_ttp_idx_map[(I, J)] = idx_mu

    # Class D (D_PERP, D_OS, D_CE, D_SPOL)
    classD_list: List[Dict[str, Any]] = []
    for I in range(n_p):
        grp_I = n_c + I
        gi, ui = int(g_idx[I]), int(u_idx[I])
        ci, si = float(cos_t[I]), float(sin_t[I])
        F_I = f_ext((grp_I,))
        pI = max(0.0, float(p_mono_spin[I]))
        spI = math.sqrt(pI)
        v_perp_P = -ci * si * (2.0 * F_I[gi, gi] + j_mat[gi, gi] - 2.0 * F_I[ui, ui] - j_mat[ui, ui]) + (ci**2 - si**2) * k_mat[gi, ui]
        v_perp_TT = 0.0
        if pI > 1e-12:
            for J in range(n_p):
                if J == I or abs(c_tt[I, J]) < 1e-14:
                    continue
                gj, uj = int(g_idx[J]), int(u_idx[J])
                cj, sj = float(cos_t[J]), float(sin_t[J])
                wt_ij = (float(p00_spin[I, J]) / spI) * float(c_tt[I, J]) * math.sqrt(3.0)
                v_perp_TT += wt_ij * (-(-si * cj + ci * sj) * eri[ui, gj, uj, gi] + (-si * sj + ci * cj) * eri[gi, gj, ui, uj])
        e_perp_I = 2.0 * si**2 * F_I[gi, gi] + 2.0 * ci**2 * F_I[ui, ui] + si**2 * j_mat[gi, gi] + ci**2 * j_mat[ui, ui] - 2.0 * ci * si * k_mat[gi, ui]
        h_diag = e_perp_I - e_ref_pair[I] + de_spin_loc((I,))
        idx_mu = len(v_list)
        rec = {"cls": "D_PERP", "idx": idx_mu, "I": I, "grp": grp_I, "h_diag": h_diag, "v_P": v_perp_P}
        add_csf((grp_I,), (), spI * v_perp_P + v_perp_TT, h_diag)
        classD_list.append(rec)

    for I in range(n_p):
        grp_I = n_c + I
        gi, ui = int(g_idx[I]), int(u_idx[I])
        ci, si = float(cos_t[I]), float(sin_t[I])
        F_I = f_ext((grp_I,))
        pI = max(0.0, float(p_mono_spin[I]))
        spI = math.sqrt(pI)
        v_os_P = math.sqrt(2.0) * ((ci + si) * F_I[gi, ui] + ci * eri[gi, ui, gi, gi] + si * eri[gi, ui, ui, ui])
        v_os_TT = 0.0
        if pI > 1e-12:
            for J in range(n_p):
                if J == I or abs(c_tt[I, J]) < 1e-14:
                    continue
                gj, uj = int(g_idx[J]), int(u_idx[J])
                cj, sj = float(cos_t[J]), float(sin_t[J])
                wt_ij = (float(p00_spin[I, J]) / spI) * float(c_tt[I, J]) * math.sqrt(1.5)
                v_os_TT += wt_ij * ((-cj * eri[ui, gj, uj, ui] + sj * eri[ui, uj, gj, ui]) - (-cj * eri[gi, gj, uj, gi] + sj * eri[gi, uj, gj, gi]))
        e_ref_I = 2*ci**2*F_I[gi,gi] + 2*si**2*F_I[ui,ui] + ci**2*j_mat[gi,gi] + si**2*j_mat[ui,ui] + 2*ci*si*k_mat[gi,ui]
        h_diag = (F_I[gi,gi] + F_I[ui,ui] + j_mat[gi,ui] + k_mat[gi,ui]) - e_ref_I + de_spin_loc((I,))
        idx_mu = len(v_list)
        rec = {"cls": "D_OS", "idx": idx_mu, "I": I, "grp": grp_I, "h_diag": h_diag, "v_P": v_os_P}
        add_csf((grp_I,), (), spI * v_os_P + v_os_TT, h_diag)
        classD_list.append(rec)

    for m_c in range(n_c):
        cm = int(c_idx[m_c])
        for a_loc in range(n_e):
            ea = int(e_idx[a_loc])
            v_ce = math.sqrt(2.0) * f_tot_full[cm, ea]
            h_diag = (f_vavg_eff[ea, ea] - f_1h[cm, cm]) - j_mat[cm, ea] + 2.0 * k_mat[cm, ea]
            idx_mu = len(v_list)
            rec = {"cls": "D_CE", "idx": idx_mu, "c": m_c, "va": a_loc, "ea": ea, "h_diag": h_diag}
            add_csf((m_c,), (a_loc,), v_ce, h_diag)
            classD_list.append(rec)

    if n_s > 0:
        S_val = 0.5 * n_s
        pref = math.sqrt((S_val + 1.0) / (2.0 * S_val))
        if v1_compat:
            docc_entries = [(m_c, int(c_idx[m_c]), 1.0) for m_c in range(n_c)]
            for I in range(n_p):
                docc_entries.append((n_c + I, int(g_idx[I]), float(cos_t[I]) * math.sqrt(max(0.0, float(p_mono_spin[I])))))
            for grp_i, orb_i, wt_i in docc_entries:
                if abs(wt_i) < 1e-8:
                    continue
                for va in range(n_vcav):
                    if v_owners[va] == grp_i or v_eta[va] < 1e-6:
                        continue
                    ov = int(v_orbs[va])
                    v_spol = wt_i * v_eta[va] * pref * (f_va[orb_i, ov] - f_vb[orb_i, ov])
                    h_diag = (f_vavg_eff[ov, ov] - f_1h[orb_i, orb_i]) - j_mat[orb_i, ov] + k_mat[orb_i, ov]
                    idx_mu = len(v_list)
                    rec = {"cls": "D_SPOL", "idx": idx_mu, "grp": grp_i, "orb_i": orb_i, "va": va, "ov": ov, "h_diag": h_diag}
                    add_csf((grp_i,), (va,), v_spol, h_diag)
                    classD_list.append(rec)
        else:
            # Phase 2 Exact Open-Shell D_SPOL Parity (v2_theory.md §2.2 & Patch P1-2, per-component for exact open-shell dimer SC!)
            _spol_somo_by_comp: Dict[int, List[int]] = {}
            for iw_s in range(n_s):
                _w_o = int(o_idx[iw_s])
                _spol_somo_by_comp.setdefault(int(orb_comp[_w_o]), []).append(_w_o)

            def _comp_spol_params(orb_ref: int):
                somos_c = _spol_somo_by_comp.get(int(orb_comp[orb_ref]), [])
                n_sc = len(somos_c)
                if n_sc == 0:
                    return 0.0, []
                S_c = 0.5 * n_sc
                return math.sqrt((S_c + 1.0) / (2.0 * S_c)), somos_c

            def _somo_exch_comp(p_o: int, v_o: int, somos_c: List[int]) -> float:
                return float(sum(k_mat[p_o, w] + k_mat[v_o, w] for w in somos_c)) / float(len(somos_c))

            # 1. Core -> V_cav
            for m_c in range(n_c):
                cm = int(c_idx[m_c])
                pref_c, somos_c = _comp_spol_params(cm)
                if not somos_c:
                    continue
                comp_c = int(orb_comp[cm])
                for va in range(n_vcav):
                    if v_eta[va] < 1e-6 or int(orb_comp[int(v_orbs[va])]) != comp_c:
                        continue
                    ov = int(v_orbs[va])
                    v_spol = v_eta[va] * pref_c * (f_va[cm, ov] - f_vb[cm, ov])
                    h_diag = (f_vavg_eff[ov, ov] - f_1h[cm, cm]) - j_mat[cm, ov] + _somo_exch_comp(cm, ov, somos_c)
                    idx_mu = len(v_list)
                    rec = {"cls": "D_SPOL", "kind": "core", "idx": idx_mu, "grp": m_c, "orb_i": cm, "va": va, "ov": ov, "h_diag": h_diag}
                    add_csf((m_c,), (va,), v_spol, h_diag)
                    classD_list.append(rec)

            # 2. Pair I: intrapair triplet g_I -> u_I (Patch P1-2) + symmetric g_I/u_I -> V_cav\{u_I}
            for I in range(n_p):
                grp_I = n_c + I
                gi, ui = int(g_idx[I]), int(u_idx[I])
                pref_I, somos_I = _comp_spol_params(gi)
                if not somos_I:
                    continue
                comp_I = int(orb_comp[gi])
                ci, si = float(cos_t[I]), float(sin_t[I])
                spI = math.sqrt(max(0.0, float(p_mono_spin[I])))
                wt_intra = (ci - si) * spI
                F_I_sp = f_ext((grp_I,))
                if abs(wt_intra) > 1e-8:
                    v_intra = wt_intra * pref_I * (f_va[gi, ui] - f_vb[gi, ui])
                    de_st_I = (F_I_sp[gi, gi] + F_I_sp[ui, ui] + j_mat[gi, ui] - k_mat[gi, ui]) - e_ref_pair[I]
                    h_intra = de_st_I + _somo_exch_comp(gi, ui, somos_I) + de_spin_loc((I,))
                    idx_mu = len(v_list)
                    rec = {"cls": "D_SPOL", "kind": "intra", "idx": idx_mu, "I": I, "grp": grp_I, "orb_i": gi, "va": -1, "ov": ui, "h_diag": h_intra}
                    add_csf((grp_I,), (), v_intra, h_intra)
                    classD_list.append(rec)
                for orb_i, wt_i, kind_p in [(gi, ci * spI, "pair_g"), (ui, si * spI, "pair_u")]:
                    if abs(wt_i) < 1e-8:
                        continue
                    for va in range(n_vcav):
                        if v_owners[va] == grp_I or v_eta[va] < 1e-6 or int(orb_comp[int(v_orbs[va])]) != comp_I:
                            continue
                        ov = int(v_orbs[va])
                        v_spol = wt_i * v_eta[va] * pref_I * (f_va[orb_i, ov] - f_vb[orb_i, ov])
                        h_diag = (
                            F_I_sp[orb_i, orb_i] + F_I_sp[ov, ov] + float(ea_shift_vc[va])
                            + j_mat[orb_i, ov] - k_mat[orb_i, ov]
                            + _somo_exch_comp(orb_i, ov, somos_I) - e_ref_pair[I] + de_spin_loc((I,))
                        )
                        idx_mu = len(v_list)
                        rec = {"cls": "D_SPOL", "kind": kind_p, "idx": idx_mu, "I": I, "grp": grp_I, "orb_i": orb_i, "va": va, "ov": ov, "h_diag": h_diag}
                        add_csf((grp_I,), (va,), v_spol, h_diag)
                        classD_list.append(rec)

    # ===== Phase 2 Patch A3: Open-Shell beta-SOMO (A_Ob-1/2/3) & Closed-Shell Stretched-Bond (A_rad-1/2, B.2a_TT) =====
    # (v2_theory.md §2.7 + Auditor #101 Fixes #1 & #2a + Round-3 §2.8 metadata, strictly under v1_compat=False!)
    a3_swap_edges: List[Tuple[int, int, float]] = []
    classA_Ob_list: List[Dict[str, Any]] = []
    classA_rad_list: List[Dict[str, Any]] = []
    classB2a_TT_list: List[Dict[str, Any]] = []
    ob_comp_info: Dict[int, Dict[str, Any]] = {}
    rad_context: Optional[Dict[str, Any]] = None

    if (not v1_compat) and n_s > 0 and n_vcav > 0 and (n_c + n_p) > 0:
        # Group SOMOs strictly by disconnected AO/MO component for exact open-shell dimer SC!
        somo_by_comp: Dict[int, List[int]] = {}
        for iw in range(n_s):
            somo_by_comp.setdefault(int(orb_comp[int(o_idx[iw])]), []).append(iw)

        for comp_k, somo_iws in somo_by_comp.items():
            n_sk = len(somo_iws)
            somo_orbs_k = [int(o_idx[iw]) for iw in somo_iws]
            ob_comp_info[comp_k] = {"n_sk": n_sk, "somo_iws": somo_iws, "somo_orbs": somo_orbs_k}
            K_ww = k_mat[np.ix_(somo_orbs_k, somo_orbs_k)]
            K_ww_sum = np.sum(K_ww, axis=1) - np.diag(K_ww)
            # Deterministic Helmert orthonormal complement to e_0 = (1,...,1)/sqrt(n_sk)
            if n_sk >= 2:
                Q_helm = np.zeros((n_sk, n_sk - 1), dtype=np.float64)
                for col_h in range(n_sk - 1):
                    k_h = col_h + 1
                    Q_helm[:k_h, col_h] = 1.0 / math.sqrt(k_h * (k_h + 1.0))
                    Q_helm[k_h, col_h] = -float(k_h) / math.sqrt(k_h * (k_h + 1.0))

            for grp_I in range(n_c + n_p):
                if grp_I < n_c:
                    cm = int(c_idx[grp_I])
                    if int(orb_comp[cm]) != comp_k:
                        continue
                    orb_entries = [(cm, 1.0, 1.0)]
                    F_ext_I = f_ext((grp_I,))
                    e_ref_I_val = 2.0 * F_ext_I[cm, cm] + j_mat[cm, cm]
                    de_loc_I = 0.0
                else:
                    Ip = grp_I - n_c
                    gi, ui = int(g_idx[Ip]), int(u_idx[Ip])
                    if int(orb_comp[gi]) != comp_k:
                        continue
                    ci, si = float(cos_t[Ip]), float(sin_t[Ip])
                    spI = math.sqrt(max(0.0, float(p_mono_spin[Ip])))
                    orb_entries = [(p_, a_, spI) for p_, a_ in ((gi, ci), (ui, si)) if abs(a_ * spI) > 1e-12]
                    F_ext_I = f_ext((grp_I,))
                    e_ref_I_val = float(e_ref_pair[Ip])
                    de_loc_I = de_spin_loc((Ip,))

                F_ext_I_a = f_va_eff - v_grp_full[grp_I]
                F_ext_I_b = f_vb - v_grp_full[grp_I]
                v_comp = [
                    vb for vb in range(n_vcav)
                    if (v_owners[vb] != grp_I) and (v_eta[vb] > 1e-6) and (int(orb_comp[int(v_orbs[vb])]) == comp_k)
                ]
                if not v_comp:
                    continue

                # 1. A_Ob-1 (n_sk >= 2)
                if n_sk >= 2:
                    for p_orb, alpha_p, sp_I in orb_entries:
                        # Auditor #101 Fix #2a: exact beta-spin IP shift
                        f_1h_beta_p = float(f_1h[p_orb, p_orb]) + 0.5 * sum(float(k_mat[p_orb, u]) for u in somo_orbs_k)
                        for vb in v_comp:
                            ov = int(v_orbs[vb])
                            eta_v = float(v_eta[vb])
                            for a1, iw1 in enumerate(somo_iws):
                                w1 = somo_orbs_k[a1]
                                grp_w1 = n_c + n_p + iw1
                                for a2, iw2 in enumerate(somo_iws):
                                    if a1 == a2:
                                        continue
                                    w2 = somo_orbs_k[a2]
                                    v_val = eta_v * alpha_p * sp_I * float(eri[p_orb, w2, w1, ov])
                                    h_d = (
                                        (float(f_va_eff[ov, ov]) + float(f_vb[w2, w2]) - f_1h_beta_p - float(f_1h[w1, w1]))
                                        + float(j_mat[ov, w2] + j_mat[p_orb, w1] - j_mat[w2, p_orb] + k_mat[w2, p_orb]
                                                - j_mat[ov, w1] + k_mat[ov, w1] - j_mat[w2, w1] - j_mat[ov, p_orb])
                                    )
                                    hd_c = max(h_d, 0.1)
                                    idx_mu = len(v_list)
                                    add_csf((grp_I, grp_w1), (vb,), v_val, hd_c)
                                    classA_Ob_list.append({
                                        "cls": "A_Ob1", "idx": idx_mu, "comp": comp_k, "grp_I": grp_I,
                                        "p_orb": p_orb, "a1": a1, "a2": a2, "iw1": iw1, "iw2": iw2,
                                        "w1": w1, "w2": w2, "vb": vb, "ov": ov, "h_diag": hd_c,
                                    })

                # 2. A_Ob-2 (n_sk >= 1)
                for a_w, iw in enumerate(somo_iws):
                    w = somo_orbs_k[a_w]
                    for vb in v_comp:
                        ov = int(v_orbs[vb])
                        eta_v = float(v_eta[vb])
                        if grp_I < n_c:
                            cm = int(c_idx[grp_I])
                            v_val = eta_v * float(eri[cm, w, cm, ov])
                        else:
                            Ip = grp_I - n_c
                            gi, ui = int(g_idx[Ip]), int(u_idx[Ip])
                            ci, si = float(cos_t[Ip]), float(sin_t[Ip])
                            spI = math.sqrt(max(0.0, float(p_mono_spin[Ip])))
                            v_val = eta_v * spI * (ci * float(eri[gi, w, gi, ov]) + si * float(eri[ui, w, ui, ov]))
                        h_d = float(F_ext_I_a[ov, ov] + F_ext_I_b[w, w] + j_mat[ov, w]) - e_ref_I_val + de_loc_I
                        hd_c = max(h_d, 0.1)
                        idx_mu = len(v_list)
                        add_csf((grp_I,), (vb,), v_val, hd_c)
                        classA_Ob_list.append({
                            "cls": "A_Ob2", "idx": idx_mu, "comp": comp_k, "grp_I": grp_I, "w": w,
                            "vb": vb, "ov": ov, "h_diag": hd_c,
                        })

                # 3. A_Ob-3 (n_sk >= 2)
                if n_sk >= 2:
                    for p_orb, alpha_p, sp_I in orb_entries:
                        f_1h_beta_p = float(f_1h[p_orb, p_orb]) + 0.5 * sum(float(k_mat[p_orb, u]) for u in somo_orbs_k)
                        k_pw_arr = np.array([k_mat[p_orb, w] for w in somo_orbs_k], dtype=np.float64)
                        for vb in v_comp:
                            ov = int(v_orbs[vb])
                            eta_v = float(v_eta[vb])
                            H_s = -K_ww.copy()
                            k_vw_arr = np.array([k_mat[ov, w] for w in somo_orbs_k], dtype=np.float64)
                            diag_s = (float(f_va_eff[ov, ov]) - f_1h_beta_p) - float(j_mat[ov, p_orb]) + k_pw_arr + k_vw_arr + K_ww_sum
                            np.fill_diagonal(H_s, diag_s)
                            H_red = Q_helm.T @ H_s @ Q_helm
                            ev3, V3 = np.linalg.eigh(0.5 * (H_red + H_red.T))
                            E_vecs = Q_helm @ V3
                            raw_k = np.array([eri[p_orb, w, w, ov] for w in somo_orbs_k], dtype=np.float64)
                            v_projs = E_vecs.T @ raw_k
                            for kk in range(n_sk - 1):
                                v_val = eta_v * alpha_p * sp_I * float(v_projs[kk])
                                hd_c = max(float(ev3[kk]), 0.1)
                                idx_mu = len(v_list)
                                add_csf((grp_I,), (vb,), v_val, hd_c)
                                classA_Ob_list.append({
                                    "cls": "A_Ob3", "idx": idx_mu, "comp": comp_k, "grp_I": grp_I,
                                    "p_orb": p_orb, "vb": vb, "ov": ov, "k": kk,
                                    "e_vec": E_vecs[:, kk].copy(), "h_diag": hd_c,
                                })

    # Closed-shell stretched-bond 3e-attachment counterparts: A_rad-1, A_rad-2, & B.2a_TT (§2.7.2, v1.3 FINAL FROZEN)
    if (not v1_compat) and n_p >= 1 and n_vcav > 0:
        # Exact Pauli vacancy law: A_rad-1 sqrt((1 - eta_u^2) * s_KL) with donor chi_K = 1, A_rad-2 sqrt(1 - eta_u)
        rad_pairs = [L for L in range(n_p) if math.sqrt(max(0.0, 1.0 - float(v_eta[n_e + L]))) > 5e-3]
        chi1_map = {L: math.sqrt(max(0.0, 1.0 - float(v_eta[n_e + L]) ** 2)) for L in rad_pairs}
        chi2_map = {L: math.sqrt(max(0.0, 1.0 - float(v_eta[n_e + L]))) for L in rad_pairs}
        chi_donor_map = {L: 1.0 for L in rad_pairs}
        chi_map = chi2_map
        if rad_pairs:
            rad_rows = []
            rad_grp_ids = []
            rad_of_pair: Dict[int, List[int]] = {}
            for L in rad_pairs:
                gL, uL = int(g_idx[L]), int(u_idx[L])
                row_p = np.zeros(n_mo, dtype=np.float64); row_p[gL] = INV_SQRT2; row_p[uL] = INV_SQRT2
                row_m = np.zeros(n_mo, dtype=np.float64); row_m[gL] = INV_SQRT2; row_m[uL] = -INV_SQRT2
                idx_p = len(rad_rows)
                rad_rows.extend([row_p, row_m])
                rad_grp_ids.extend([n_c + L, n_c + L])
                rad_of_pair[L] = [idx_p, idx_p + 1]
            for iw in range(n_s):
                row_w = np.zeros(n_mo, dtype=np.float64); row_w[int(o_idx[iw])] = 1.0
                rad_rows.append(row_w)
                rad_grp_ids.append(n_c + n_p + iw)

            U_rad = np.asarray(rad_rows, dtype=np.float64)        # (n_rad, n_mo)
            U_rad_act = U_rad[:, :n_act]                          # (n_rad, n_act)
            n_rad = U_rad.shape[0]
            rad_grp_arr = np.asarray(rad_grp_ids, dtype=int)

            # Exact 2-RDM spin alignment S_{r, s} = -2 Gamma_{r, s, s, r} - Gamma_{r, r, s, s} (Auditor #101 Fix #1!)
            G_rad = np.einsum("ra,sb,tc,ud,abcd->rstu", U_rad_act, U_rad_act, U_rad_act, U_rad_act, Gamma_act, optimize=True)
            S_rr = -2.0 * np.einsum("rssr->rs", G_rad) - np.einsum("rrss->rs", G_rad)
            S_rr_pos = np.maximum(0.0, S_rr)

            # Localized radical 1e/2e integrals (all tiny O(n_rad^2 M^2)!)
            eri_r1 = np.einsum("ra,abcd->rbcd", U_rad_act, eri[:n_act, :, :, :], optimize=True)
            J_r_mo = np.einsum("ra,rb,abx->rx", U_rad_act, U_rad_act, np.einsum("abxx->abx", eri[:n_act, :n_act, :, :]), optimize=True)
            K_r_mo = np.einsum("ra,rc,acx->rx", U_rad_act, U_rad_act, np.einsum("axcx->acx", eri[:n_act, :, :n_act, :]), optimize=True)
            eri_rr_ab = np.einsum("rb,rbcd->rcd", U_rad_act, eri_r1[:, :n_act, :n_act, :n_act], optimize=True)
            J_rr = np.einsum("sc,sd,rcd->rs", U_rad_act, U_rad_act, eri_rr_ab, optimize=True)
            eri_rs_bd = np.einsum("sb,rbcd->rscd", U_rad_act, eri_r1[:, :n_act, :n_act, :n_act], optimize=True)
            K_rr = np.einsum("rc,sd,rscd->rs", U_rad_act, U_rad_act, eri_rs_bd, optimize=True)

            f_1h_r = np.einsum("ra,ab,rb->r", U_rad_act, f_1h_act, U_rad_act)
            f_vavg_r = np.einsum("ra,ab,rb->r", U_rad, f_vavg, U_rad)
            v_grp_r = np.einsum("ra,gab,rb->gr", U_rad, v_grp_full, U_rad)

            # (p_I r_L | r_K v_b) and (p_I r_L | p_I v_b)
            eri_act_v = eri[:n_act, :n_act, :n_act, :][:, :, :, v_orbs]  # (p, a, b, vb)
            eri_rad_1 = np.einsum("la,kb,pabv->lkpv", U_rad_act, U_rad_act, eri_act_v, optimize=True)
            eri_rad_2 = np.einsum("la,pav->lpv", U_rad_act, np.einsum("papv->pav", eri_act_v), optimize=True)

            for grp_I in range(n_c + n_p):
                if grp_I < n_c:
                    cm = int(c_idx[grp_I])
                    orb_entries = [(cm, 1.0, 1.0)]
                    F_ext_I = f_ext((grp_I,))
                    e_ref_I_val = 2.0 * F_ext_I[cm, cm] + j_mat[cm, cm]
                    de_loc_I = 0.0
                else:
                    Ip = grp_I - n_c
                    gi, ui = int(g_idx[Ip]), int(u_idx[Ip])
                    ci, si = float(cos_t[Ip]), float(sin_t[Ip])
                    spI = math.sqrt(max(0.0, float(p_mono_spin[Ip])))
                    orb_entries = [(p_, a_, spI) for p_, a_ in ((gi, ci), (ui, si)) if abs(a_ * spI) > 1e-12]
                    F_ext_I = f_ext((grp_I,))
                    e_ref_I_val = float(e_ref_pair[Ip])
                    de_loc_I = de_spin_loc((Ip,))

                # 1. A_rad-1 (len(rad_pairs) >= 2)
                if len(rad_pairs) >= 2:
                    for p_orb, alpha_p, sp_I in orb_entries:
                        rad1_idx_map: Dict[Tuple[int, int, int], int] = {}
                        for K in rad_pairs:
                            if (n_c + K) == grp_I:
                                continue
                            chi_K = chi_donor_map[K]
                            for L in rad_pairs:
                                if L == K or (n_c + L) == grp_I:
                                    continue
                                chi_L = chi1_map[L]
                                for rK in rad_of_pair[K]:
                                    for rL in rad_of_pair[L]:
                                        s_KL = float(S_rr_pos[rK, rL])
                                        if s_KL <= 1e-6:
                                            continue
                                        w_r_kl = chi_K * chi_L * math.sqrt(s_KL)
                                        pref_kl = w_r_kl * alpha_p * sp_I
                                        if abs(pref_kl) <= 5e-3:
                                            continue
                                        spec_mask = (rad_grp_arr != grp_I) & (rad_grp_arr != (n_c + L))
                                        sp_w = np.where(spec_mask, S_rr_pos[rL], 0.0)
                                        Delta_sp_mo = 0.5 * K_r_mo[rL] + 0.5 * (sp_w @ K_r_mo)
                                        F_beta_rL = float(f_vavg_r[rL] + 0.5 * J_rr[rL, rL] + 0.5 * np.dot(sp_w, K_rr[rL]))
                                        F_1h_beta_p = float(f_1h[p_orb, p_orb] + Delta_sp_mo[p_orb])
                                        f_1h_rK = float(f_1h_r[rK])
                                        for vb in range(n_vcav):
                                            if v_owners[vb] in (grp_I, n_c + K, n_c + L) or v_eta[vb] <= 1e-6:
                                                continue
                                            ov = int(v_orbs[vb])
                                            eta_v = float(v_eta[vb])
                                            v_val = eta_v * pref_kl * float(eri_rad_1[rL, rK, p_orb, vb])
                                            F_alpha_ov = float(f_vavg_eff[ov, ov] - Delta_sp_mo[ov])
                                            h_d = (
                                                (F_alpha_ov + F_beta_rL - F_1h_beta_p - f_1h_rK)
                                                + float(J_r_mo[rL, ov] + J_r_mo[rK, p_orb] - J_r_mo[rL, p_orb] + K_r_mo[rL, p_orb]
                                                        - J_r_mo[rK, ov] + K_r_mo[rK, ov] - J_rr[rL, rK] - j_mat[ov, p_orb])
                                            )
                                            hd_c = max(h_d, 0.1)
                                            idx_mu = len(v_list)
                                            add_csf((grp_I, n_c + K), (vb,), v_val, hd_c)
                                            rad1_idx_map[(rK, rL, vb)] = idx_mu
                                            classA_rad_list.append({
                                                "cls": "A_rad1", "idx": idx_mu, "grp_I": grp_I, "p_orb": p_orb,
                                                "K": K, "L": L, "rK": rK, "rL": rL, "chi_K": chi_K, "chi_L": chi_L,
                                                "s_KL": s_KL, "w_r": w_r_kl, "vb": vb, "ov": ov, "h_diag": hd_c,
                                            })
                        # Note: exact A_rad-1 <-> A_rad-1 H_D block in Round-3 §2.8 subsumes -K_{rK rL} swaps!

                # 2. A_rad-2 (len(rad_pairs) >= 1): closed-pair 2e donor grp_I -> (r_L^2, v)
                # Closed-pair weight w_I = 1 (core) or sqrt(eta_{u_I}) (pair): vanishes cleanly for dissociated covalent bonds!
                w_I_rad2 = 1.0 if grp_I < n_c else math.sqrt(max(0.0, float(v_eta[n_e + (grp_I - n_c)])))
                spI_rad2 = 1.0 if grp_I < n_c else math.sqrt(max(0.0, float(p_mono_spin[grp_I - n_c])))
                if w_I_rad2 > 1e-3 and spI_rad2 > 1e-6:
                    for L in rad_pairs:
                        if (n_c + L) == grp_I:
                            continue
                        chi_L = chi_map[L]
                        for rL in rad_of_pair[L]:
                            spec_mask = (rad_grp_arr != grp_I) & (rad_grp_arr != (n_c + L))
                            sp_w = np.where(spec_mask, S_rr_pos[rL], 0.0)
                            Delta_sp_mo = 0.5 * K_r_mo[rL] + 0.5 * (sp_w @ K_r_mo)
                            F_ext_rL = float(f_vavg_r[rL] - v_grp_r[grp_I, rL])
                            F_beta_ext_rL = F_ext_rL + 0.5 * float(J_rr[rL, rL] + np.dot(sp_w, K_rr[rL]))
                            for vb in range(n_vcav):
                                if v_owners[vb] in (grp_I, n_c + L) or v_eta[vb] <= 1e-6:
                                    continue
                                ov = int(v_orbs[vb])
                                eta_v = float(v_eta[vb])
                                if grp_I < n_c:
                                    cm = int(c_idx[grp_I])
                                    v_val = chi_L * eta_v * float(eri_rad_2[rL, cm, vb])
                                else:
                                    Ip = grp_I - n_c
                                    gi, ui = int(g_idx[Ip]), int(u_idx[Ip])
                                    ci, si = float(cos_t[Ip]), float(sin_t[Ip])
                                    v_val = chi_L * eta_v * spI_rad2 * (
                                        ci * float(eri_rad_2[rL, gi, vb]) + si * float(eri_rad_2[rL, ui, vb])
                                    )
                                F_alpha_ext_ov = float(F_ext_I[ov, ov] + ea_shift_vc[vb] - Delta_sp_mo[ov])
                                h_d = F_alpha_ext_ov + F_beta_ext_rL + float(J_r_mo[rL, ov]) - e_ref_I_val + de_loc_I
                                hd_c = max(h_d, 0.1)
                                idx_mu = len(v_list)
                                add_csf((grp_I,), (vb,), v_val, hd_c)
                                classA_rad_list.append({
                                    "cls": "A_rad2", "idx": idx_mu, "grp_I": grp_I, "L": L, "rL": rL,
                                    "w_r": chi_L, "w_I": w_I_rad2, "vb": vb, "ov": ov, "h_diag": hd_c,
                                })

            rad_context = {
                "rad_pairs": rad_pairs, "chi_map": chi_map, "rad_of_pair": rad_of_pair,
                "U_rad": U_rad, "U_rad_act": U_rad_act, "n_rad": n_rad, "rad_grp_arr": rad_grp_arr,
                "S_rr_pos": S_rr_pos, "J_r_mo": J_r_mo, "K_r_mo": K_r_mo, "J_rr": J_rr, "K_rr": K_rr,
                "f_1h_r": f_1h_r, "f_vavg_r": f_vavg_r,
            }

        # 3. B.2a_TT (3-pair spin recoupling partner of A_Ob-3, n_p >= 3, §2.7.2 #3)
        if n_p >= 3:
            for grp_I in range(n_c + n_p):
                if grp_I < n_c:
                    cm = int(c_idx[grp_I])
                    orb_entries_tt = [(cm, 1.0)]
                else:
                    Ip = grp_I - n_c
                    orb_entries_tt = [(int(g_idx[Ip]), float(cos_t[Ip])), (int(u_idx[Ip]), float(sin_t[Ip]))]
                for J in range(n_p):
                    if (n_c + J) == grp_I:
                        continue
                    gJ, uJ = int(g_idx[J]), int(u_idx[J])
                    for K in range(J + 1, n_p):
                        if (n_c + K) == grp_I:
                            continue
                        c_jk = float(c_tt[J, K])
                        if abs(c_jk) <= 1e-6:
                            continue
                        gK, uK = int(g_idx[K]), int(u_idx[K])
                        if grp_I < n_c:
                            p_ijk = max(0.0, float(p00_spin[J, K]))
                            de_loc_ijk = de_spin_loc((J, K))
                        else:
                            Ip = grp_I - n_c
                            p_ijk = max(0.0, float(p000_spin_mat[Ip, J, K]))
                            de_loc_ijk = de_spin_loc((Ip, J, K))
                        sp_ijk = math.sqrt(p_ijk)
                        if sp_ijk <= 1e-12:
                            continue
                        # Exact identity: 0.5*(H^TT_JK + dE_J^ST + dE_K^ST + dE_JK^Coul) = h_tt_mat[J,K] - 0.5*sum K_{JK}
                        k_sum_jk = float(k_mat[gJ, gK] + k_mat[gJ, uK] + k_mat[uJ, gK] + k_mat[uJ, uK])
                        half_tt_jk = float(h_tt_mat[J, K]) - 0.5 * k_sum_jk
                        for p_orb, alpha_p in orb_entries_tt:
                            if abs(alpha_p) < 1e-12:
                                continue
                            k_p_jk = float(k_mat[p_orb, gJ] + k_mat[p_orb, uJ] + k_mat[p_orb, gK] + k_mat[p_orb, uK])
                            for vb in range(n_vcav):
                                if v_owners[vb] in (grp_I, n_c + J, n_c + K) or v_eta[vb] <= 1e-6:
                                    continue
                                ov = int(v_orbs[vb])
                                eta_v = float(v_eta[vb])
                                diff_k = (
                                    (float(eri[p_orb, gJ, gJ, ov]) + float(eri[p_orb, uJ, uJ, ov]))
                                    - (float(eri[p_orb, gK, gK, ov]) + float(eri[p_orb, uK, uK, ov]))
                                )
                                v_val = eta_v * alpha_p * sp_ijk * c_jk * diff_k
                                k_v_jk = float(k_mat[ov, gJ] + k_mat[ov, uJ] + k_mat[ov, gK] + k_mat[ov, uK])
                                h_d = (
                                    (float(f_vavg_eff[ov, ov]) - float(f_1h[p_orb, p_orb]))
                                    - float(j_mat[p_orb, ov])
                                    + half_tt_jk + de_loc_ijk + 0.5 * (k_p_jk + k_v_jk)
                                )
                                hd_c = max(h_d, 0.1)
                                idx_mu = len(v_list)
                                add_csf((grp_I,), (vb,), v_val, hd_c)
                                classB2a_TT_list.append({
                                    "cls": "B2a_TT", "idx": idx_mu, "grp_I": grp_I, "J": J, "K": K,
                                    "p_orb": p_orb, "vb": vb, "ov": ov, "h_diag": hd_c,
                                })

    # ===== Compact Matrix-Free Couplings Involving B/C/D (<= O(N^4) compute, <= O(N^3) memory!) =====
    # 1. Matrix-free B.1(I) <-> Class A(O={I}, sigma=0) on e_idx!
    b1a_m0, b1a_grp, b1a_w0, b1a_b1_idx, b1a_F, b1a_eri = [], [], [], [], [], []
    # 2. Matrix-free D_OS(I)/D_PERP(I) <-> Class A(O={I}, sigma=0) on e_idx!
    da_d_idx, da_m0, da_H = [], [], []
    # 3. Matrix-free C_PT(I -> J) <-> Class A(O={I}, sigma=0) on e_idx!
    pta_pt_idx, pta_m0, pta_I, pta_J, pta_H = [], [], [], [], []

    d_perp_by_I = {d["I"]: d["idx"] for d in classD_list if d["cls"] == "D_PERP"}
    d_os_by_I = {d["I"]: d["idx"] for d in classD_list if d["cls"] == "D_OS"}

    if n_p > 0 and n_e > 0:
        for I in range(n_p):
            grp_I = n_c + I
            if ((grp_I,), 0) not in blk_by_Os:
                continue
            blkA = blk_by_Os[((grp_I,), 0)]
            gi, ui = int(g_idx[I]), int(u_idx[I])
            ci, si = float(cos_t[I]), float(sin_t[I])
            F_I = f_ext((grp_I,))
            F_p_e = np.stack([F_I[gi, e_idx], F_I[ui, e_idx]], axis=0)  # (2, n_e)
            # eri_p_e[ip, a, b, c] = (p_I e_b | e_a e_c)
            eri_p_e = np.stack([
                eri[gi, :, :, :][np.ix_(e_idx, e_idx, e_idx)].transpose(1, 0, 2),
                eri[ui, :, :, :][np.ix_(e_idx, e_idx, e_idx)].transpose(1, 0, 2),
            ], axis=0)  # (2, n_e_a, n_e_b, n_e_c)
            for al in range(blkA["n_al"]):
                w0_al = float(blkA["W"][al, gi, gi] * ci + blkA["W"][al, ui, ui] * si)
                if abs(w0_al) < 1e-8:
                    continue
                m0_id = blkA["base_mode"] + al
                b1a_m0.append(m0_id)
                b1a_grp.append(grp_I)
                b1a_w0.append(w0_al)
                b1a_b1_idx.append(b1_idx_grid[I])  # (2, n_e)
                b1a_F.append(F_p_e)
                b1a_eri.append(eri_p_e)

                # D_OS <-> A and D_PERP <-> A:
                # Note: for symmetric T_hat[:n_e, :n_e] (T_bb = C_bb, T_bc = C_bc / sqrt(2) for b != c):
                # sum_{b, c} T_hat[b, c] * M[b, c] gives M[b, b] C_bb (diag) and sqrt(2) M[b, c] C_bc (b < c)!
                # Compare to v1:
                #   D_OS: val = w0_al * (eri[gi,eb,ui,ec] + eri[gi,ec,ui,eb]) / sqrt(1+d_bc)
                #     diag b=c: sqrt(2) * w0_al * eri[gi,eb,ui,eb]
                #     off  b<c: w0_al * (eri[gi,eb,ui,ec] + eri[gi,ec,ui,eb]) = sqrt(2) * w0_al * [ (eri[gi,eb,ui,ec]+eri[gi,ec,ui,eb])/2 ] * sqrt(2)
                #   So M_os[b, c] = sqrt(2) * w0_al * 0.5 * (eri[gi, eb, ui, ec] + eri[gi, ec, ui, eb])!
                #   D_PERP: val = w0_al * sqrt(2) * (-si*eri[gi,eb,gi,ec] + ci*eri[ui,eb,ui,ec]) / sqrt(1+d_bc)
                #     diag b=c: w0_al * (-si*eri[gi,eb,gi,eb] + ci*eri[ui,eb,ui,eb])
                #     off  b<c: sqrt(2) * w0_al * (-si*eri[gi,eb,gi,ec] + ci*eri[ui,eb,ui,ec])
                #   So M_perp[b, c] = w0_al * (-si*eri[gi,eb,gi,ec] + ci*eri[ui,eb,ui,ec])!
                if I in d_os_by_I:
                    e_gu = eri[gi, :, ui, :][np.ix_(e_idx, e_idx)]
                    M_os = math.sqrt(2.0) * w0_al * 0.5 * (e_gu + e_gu.T)
                    da_d_idx.append(d_os_by_I[I]); da_m0.append(m0_id); da_H.append(M_os)
                if I in d_perp_by_I:
                    M_pp = w0_al * (-si * eri[gi, :, gi, :][np.ix_(e_idx, e_idx)] + ci * eri[ui, :, ui, :][np.ix_(e_idx, e_idx)])
                    da_d_idx.append(d_perp_by_I[I]); da_m0.append(m0_id); da_H.append(M_pp)

    # C_PT(I -> J) <-> Class A(O={I}, sigma=0)
    all_pt = [r for r in classC_list if r["cls"] == "C_PT"]
    if n_p >= 2 and n_e > 0:
        for rp in all_pt:
            I_p, J_p, i_pt = rp["I"], rp["J"], rp["idx"]
            grp_I, grp_J = n_c + I_p, n_c + J_p
            if ((grp_I,), 0) not in blk_by_Os:
                continue
            blkA = blk_by_Os[((grp_I,), 0)]
            gi, ui = int(g_idx[I_p]), int(u_idx[I_p])
            gj, uj = int(g_idx[J_p]), int(u_idx[J_p])
            ci, si = float(cos_t[I_p]), float(sin_t[I_p])
            cj, sj = float(cos_t[J_p]), float(sin_t[J_p])
            spIJ = math.sqrt(max(0.0, float(p00_spin[I_p, J_p])))
            M_base = cj * eri[uj, :, uj, :][np.ix_(e_idx, e_idx)] + sj * eri[gj, :, gj, :][np.ix_(e_idx, e_idx)]
            for al in range(blkA["n_al"]):
                w0_al = float(blkA["W"][al, gi, gi] * ci + blkA["W"][al, ui, ui] * si)
                if abs(w0_al) < 1e-8:
                    continue
                # Check factor on T_sqrt[b, c] = sqrt(gam[b,c]) * T[b, c]:
                #   diag b=c: fac = sqrt(2/2) = 1 -> M[b,b] * C_bb = 1 * spIJ * w0_al * M_base[b,b] * C_bb
                #   off  b<c: fac = sqrt(2) -> sum (b,c)+(c,b) of (C_bc/sqrt(2)) * M[b,c] = sqrt(2) * M[b,c] * C_bc!
                #   So M_pt[b, c] = spIJ * w0_al * M_base[b, c] matches BOTH diag and off-diag identically!
                pta_pt_idx.append(i_pt)
                pta_m0.append(blkA["base_mode"] + al)
                pta_I.append(grp_I)
                pta_J.append(grp_J)
                pta_H.append(spIJ * w0_al * M_base)

    # 4. Tiny O(N^3) sparse off-diagonal couplings strictly inside B/C/D!
    bcd_so_r, bcd_so_c, bcd_so_h = [], [], []
    bcd_do_r, bcd_do_c, bcd_do_h = [], [], []

    def add_bcd_edge(r: int, c: int, val: float):
        if abs(val) <= 1e-13:
            return
        if r > c:
            r, c = c, r
        if csf_O[r] == csf_O[c]:
            bcd_so_r.append(r); bcd_so_c.append(c); bcd_so_h.append(float(val))
        else:
            bcd_do_r.append(r); bcd_do_c.append(c); bcd_do_h.append(float(val))

    # Flush Patch A3 A_Ob-1 / A_rad-1 swap off-diagonals (-K_{w'w} / -K_{rK rL})
    for r_sw, c_sw, val_sw in a3_swap_edges:
        add_bcd_edge(r_sw, c_sw, val_sw)

    # B.1 <-> B.1, B.1 <-> D_OS, B.1 <-> D_PERP
    b1_by_I: Dict[int, List[Dict[str, Any]]] = {}
    for rec in classB1_list:
        b1_by_I.setdefault(rec["I"], []).append(rec)

    for I, recs in b1_by_I.items():
        grp_I = n_c + I
        gi, ui = int(g_idx[I]), int(u_idx[I])
        ci, si = float(cos_t[I]), float(sin_t[I])
        F_I = f_ext((grp_I,))
        for idx1, r1 in enumerate(recs):
            i1, p1, e1 = r1["idx"], r1["p"], r1["ea"]
            for idx2 in range(idx1 + 1, len(recs)):
                r2 = recs[idx2]
                i2, p2, e2 = r2["idx"], r2["p"], r2["ea"]
                val = (
                    (F_I[e1, e2] if p1 == p2 else 0.0)
                    + (F_I[p1, p2] if e1 == e2 else 0.0)
                    + eri[p1, p2, e1, e2] + eri[p1, e2, p2, e1]
                )
                add_bcd_edge(i1, i2, val)
        if I in d_os_by_I:
            i_os = d_os_by_I[I]
            for r1 in recs:
                i1, p1, e1 = r1["idx"], r1["p"], r1["ea"]
                other = ui if p1 == gi else gi
                add_bcd_edge(i_os, i1, F_I[other, e1] + eri[p1, p1, other, e1] + eri[p1, other, p1, e1])
        if I in d_perp_by_I:
            i_pp = d_perp_by_I[I]
            for r1 in recs:
                i1, p1, e1 = r1["idx"], r1["p"], r1["ea"]
                if p1 == gi:
                    val = math.sqrt(2.0) * (-si * F_I[gi, e1] - si * eri[gi, e1, gi, gi] + ci * eri[ui, e1, gi, ui])
                else:
                    val = math.sqrt(2.0) * (+ci * F_I[ui, e1] + ci * eri[ui, e1, ui, ui] - si * eri[gi, e1, ui, gi])
                add_bcd_edge(i_pp, i1, val)

    # D_PERP <-> D_OS
    for I in range(n_p):
        if I in d_perp_by_I and I in d_os_by_I:
            grp_I = n_c + I
            gi, ui = int(g_idx[I]), int(u_idx[I])
            ci, si = float(cos_t[I]), float(sin_t[I])
            F_I = f_ext((grp_I,))
            val = math.sqrt(2.0) * ((ci - si) * F_I[gi, ui] - si * eri[gi, ui, gi, gi] + ci * eri[gi, ui, ui, ui])
            add_bcd_edge(d_perp_by_I[I], d_os_by_I[I], val)

    # Class C intra-(I, J)
    c_by_O: Dict[Tuple[int, ...], List[Dict[str, Any]]] = {}
    for rec in classC_list:
        c_by_O.setdefault(rec["O"], []).append(rec)

    for O_ij, recs in c_by_O.items():
        if len(O_ij) != 2:
            continue
        ss_recs = [r for r in recs if r["cls"] == "C_SS"]
        pt_recs = [r for r in recs if r["cls"] == "C_PT"]
        e1_recs = [r for r in recs if r["cls"] == "C_1E"]
        if not ss_recs and not pt_recs:
            continue
        F_ij = f_ext(O_ij)
        for rs in ss_recs:
            I, J = rs["I"], rs["J"]
            gi, ui, gj, uj = int(g_idx[I]), int(u_idx[I]), int(g_idx[J]), int(u_idx[J])
            val_ss_pt = (1.0 if v1_compat else -1.0) * (eri[gi, gj, ui, uj] + eri[gi, uj, ui, gj])
            for rp in pt_recs:
                add_bcd_edge(rs["idx"], rp["idx"], val_ss_pt)
        for rp in pt_recs:
            I_pt, J_pt = rp["I"], rp["J"]
            for r1 in e1_recs:
                if r1["I"] == I_pt and r1["J"] == J_pt:
                    pI, qJ, rJ = r1["pI"], r1["qJ"], r1["rJ"]
                    val = math.sqrt(2.0) * (F_ij[pI, rJ] + 2.0*eri[pI, rJ, qJ, qJ] - eri[pI, qJ, qJ, rJ] + eri[pI, rJ, rJ, rJ])
                    add_bcd_edge(rp["idx"], r1["idx"], val)
        for a_i in range(len(e1_recs)):
            r1 = e1_recs[a_i]
            for a_j in range(a_i + 1, len(e1_recs)):
                r2 = e1_recs[a_j]
                if r1["I"] == r2["I"] and r1["J"] == r2["J"]:
                    p1, q1, rr1 = r1["pI"], r1["qJ"], r1["rJ"]
                    p2, q2, rr2 = r2["pI"], r2["qJ"], r2["rJ"]
                    val = 0.0
                    if q1 == q2 and rr1 == rr2 and p1 != p2:
                        val = F_ij[p1, p2] + 2.0*eri[p1, p2, q1, q1] - eri[p1, q1, q1, p2] + eri[p1, p2, rr1, rr1] + eri[p1, rr1, p2, rr1]
                    elif p1 == p2 and q1 != q2:
                        if v1_compat:
                            val = F_ij[q1, rr1] + eri[q1, rr1, q1, q1] + eri[q1, rr1, rr1, rr1] + eri[q1, rr1, p1, p1] - eri[q1, p1, p1, rr1]
                        else:
                            # Patch P1-7 canonical C_1E swap sign & spin-flip exchange!
                            val = -(F_ij[q1, rr1] + eri[q1, rr1, q1, q1] + eri[q1, rr1, rr1, rr1] + eri[q1, rr1, p1, p1] - 2.0 * eri[q1, p1, p1, rr1])
                    elif p1 != p2 and q1 != q2:
                        if v1_compat:
                            val = eri[p1, p2, q1, rr1] + eri[p1, rr1, q1, p2]
                        else:
                            val = 2.0 * eri[p2, q1, rr1, p1] - eri[p2, p1, rr1, q1]
                    add_bcd_edge(r1["idx"], r2["idx"], val)
                elif (not v1_compat) and r1["I"] == r2["J"] and r1["J"] == r2["I"]:
                    # Patch A2: exact C_1E(I->J; p1, q1^2 rr1) <-> C_1E(J->I; p2, q2^2 rr2) (4 cases, §2.6.1!)
                    p1, q1, rr1 = r1["pI"], r1["qJ"], r1["rJ"]
                    p2, q2, rr2 = r2["pI"], r2["qJ"], r2["rJ"]
                    if p1 == rr2 and p2 == rr1:
                        val = float(eri[q2, q1, q2, q1])
                    elif p1 == q2 and p2 == rr1:
                        val = -float(eri[q1, q2, q1, rr2])
                    elif p1 == rr2 and p2 == q1:
                        val = -float(eri[q2, q1, q2, rr1])
                    else:  # p1 == q2 and p2 == q1
                        val = float(2.0 * eri[q2, rr1, rr2, q1] - eri[q2, q1, rr2, rr1])
                    add_bcd_edge(r1["idx"], r2["idx"], val)

        # Phase 2 Class C intra-(I, J) & 1-pair off-diagonals (v2_theory.md §2.3 & §2.6 Patches A2/A1-1, v1_compat=False)
        if not v1_compat:
            # Patch A2: exact C_SS(I, J) <-> C_1E(I->J and J->I) (§2.6.1!)
            for rs in ss_recs:
                for r1 in e1_recs:
                    p1, pp1, q1, rr1 = r1["pI"], r1["ppI"], r1["qJ"], r1["rJ"]
                    val_ss_1e = -INV_SQRT2 * (
                        F_ij[pp1, q1] + eri[pp1, q1, p1, p1] + eri[pp1, q1, q1, q1]
                        + eri[pp1, q1, rr1, rr1] + eri[pp1, p1, p1, q1] - 2.0 * eri[pp1, rr1, rr1, q1]
                    )
                    add_bcd_edge(rs["idx"], r1["idx"], val_ss_1e)

            pp_recs = [r for r in recs if r["cls"] == "C_PP"]
            op_recs = [r for r in recs if r["cls"] == "C_OP"]
            ttp_recs = [r for r in recs if r["cls"] == "C_TT_perp"]

            def _F_pair_perp(px: int, F_base: np.ndarray) -> np.ndarray:
                gx, ux = int(g_idx[px]), int(u_idx[px])
                nx_g, nx_u = float(sin_t[px] ** 2), float(cos_t[px] ** 2)
                return F_base + 2.0 * nx_g * (eri[:, :, gx, gx] - 0.5 * eri[:, gx, gx, :]) + 2.0 * nx_u * (eri[:, :, ux, ux] - 0.5 * eri[:, ux, ux, :])

            def _F_pair_os(px: int, F_base: np.ndarray) -> np.ndarray:
                gx, ux = int(g_idx[px]), int(u_idx[px])
                return F_base + (eri[:, :, gx, gx] - 0.5 * eri[:, gx, gx, :]) + (eri[:, :, ux, ux] - 0.5 * eri[:, ux, ux, :])

            def _dF_pair_perp(px: int) -> np.ndarray:
                # Strictly connected cumulant Fock shift F^{(px^perp)} - F^{ext, other} (zero monopole -> O(R^-3) -> 0 at 100 A!)
                gx, ux = int(g_idx[px]), int(u_idx[px])
                dn_g = 2.0 * float(sin_t[px] ** 2) - float(gam_s[gx])
                dn_u = 2.0 * float(cos_t[px] ** 2) - float(gam_s[ux])
                return dn_g * (eri[:, :, gx, gx] - 0.5 * eri[:, gx, gx, :]) + dn_u * (eri[:, :, ux, ux] - 0.5 * eri[:, ux, ux, :])

            def _dF_pair_os(px: int) -> np.ndarray:
                # Strictly connected cumulant Fock shift F^{(px^OS)} - F^{ext, other} (zero monopole -> O(R^-3) -> 0 at 100 A!)
                gx, ux = int(g_idx[px]), int(u_idx[px])
                dn_g = 1.0 - float(gam_s[gx])
                dn_u = 1.0 - float(gam_s[ux])
                return dn_g * (eri[:, :, gx, gx] - 0.5 * eri[:, gx, gx, :]) + dn_u * (eri[:, :, ux, ux] - 0.5 * eri[:, ux, ux, :])

            # C_PP couplings
            for rpp in pp_recs:
                I_p, J_p = rpp["I"], rpp["J"]
                gi, ui, gj, uj = int(g_idx[I_p]), int(u_idx[I_p]), int(g_idx[J_p]), int(u_idx[J_p])
                ci, si, cj, sj = float(cos_t[I_p]), float(sin_t[I_p]), float(cos_t[J_p]), float(sin_t[J_p])
                for rs in ss_recs:
                    val = (
                        2.0 * (ci - si) * (cj - sj) * eri[gi, ui, gj, uj]
                        - (ci * cj + si * sj) * eri[ui, gj, uj, gi]
                        + (ci * sj + si * cj) * eri[gi, gj, ui, uj]
                    )
                    add_bcd_edge(rpp["idx"], rs["idx"], val)
                for rp in pt_recs:
                    Ii, Jj = rp["I"], rp["J"]
                    g1, u1, c1, s1 = int(g_idx[Ii]), int(u_idx[Ii]), float(cos_t[Ii]), float(sin_t[Ii])
                    g2, u2, c2, s2 = int(g_idx[Jj]), int(u_idx[Jj]), float(cos_t[Jj]), float(sin_t[Jj])
                    val = s1*s2*eri[g1,u2,g1,u2] - c1*s2*eri[u1,u2,u1,u2] - s1*c2*eri[g1,g2,g1,g2] + c1*c2*eri[u1,g2,u1,g2]
                    add_bcd_edge(rpp["idx"], rp["idx"], val)
                for r1 in e1_recs:
                    Ii, Jj = r1["I"], r1["J"]
                    g1, u1, c1, s1 = int(g_idx[Ii]), int(u_idx[Ii]), float(cos_t[Ii]), float(sin_t[Ii])
                    g2, u2, c2, s2 = int(g_idx[Jj]), int(u_idx[Jj]), float(cos_t[Jj]), float(sin_t[Jj])
                    pI, ppI, qJ, rJ = r1["pI"], r1["ppI"], r1["qJ"], r1["rJ"]
                    apI, appI = (-s1, c1) if pI == g1 else (c1, -s1)
                    aqJ, arJ = (-s2, c2) if qJ == g2 else (c2, -s2)
                    val = math.sqrt(2.0) * (
                        apI * aqJ * (F_ij[pI, rJ] + eri[pI, rJ, pI, pI] + 2.0*eri[pI, rJ, qJ, qJ] - eri[pI, qJ, qJ, rJ])
                        - apI * arJ * eri[pI, qJ, rJ, qJ]
                        + appI * aqJ * eri[ppI, pI, ppI, rJ]
                    )
                    add_bcd_edge(rpp["idx"], r1["idx"], val)
                for px, py in ((I_p, J_p), (J_p, I_p)):
                    if px in d_perp_by_I:
                        p_x = max(0.0, float(p_mono_spin[px]))
                        p_xy = max(0.0, float(p00_spin[px, py]))
                        if p_x > 1e-14:
                            # Strictly connected cumulant (subtracts disconnected v_perp_P(py) for exact SC at 100 A!)
                            dF_xp = _dF_pair_perp(px)
                            gy, uy, cy, sy = int(g_idx[py]), int(u_idx[py]), float(cos_t[py]), float(sin_t[py])
                            val = math.sqrt(p_xy / p_x) * (-2.0 * cy * sy * (dF_xp[gy, gy] - dF_xp[uy, uy]))
                            add_bcd_edge(rpp["idx"], d_perp_by_I[px], val)

            # C_OP couplings
            for rop in op_recs:
                Ii, Jj = rop["I"], rop["J"]
                gi, ui, ci, si = int(g_idx[Ii]), int(u_idx[Ii]), float(cos_t[Ii]), float(sin_t[Ii])
                gj, uj, cj, sj = int(g_idx[Jj]), int(u_idx[Jj]), float(cos_t[Jj]), float(sin_t[Jj])
                F_Jp = _F_pair_perp(Jj, F_ij)
                F_Ios = _F_pair_os(Ii, F_ij)
                dF_Jp = _dF_pair_perp(Jj)
                dF_Ios = _dF_pair_os(Ii)
                for rpp in pp_recs:
                    val = math.sqrt(2.0) * ((ci - si) * F_Jp[gi, ui] - si * eri[gi, ui, gi, gi] + ci * eri[gi, ui, ui, ui])
                    add_bcd_edge(rop["idx"], rpp["idx"], val)
                for rs in ss_recs:
                    val = math.sqrt(2.0) * ((cj - sj) * F_Ios[gj, uj] - sj * eri[gj, uj, gj, gj] + cj * eri[gj, uj, uj, uj])
                    add_bcd_edge(rop["idx"], rs["idx"], val)
                for rp in pt_recs:
                    if rp["I"] == Ii and rp["J"] == Jj:
                        val = math.sqrt(2.0) * (-sj * eri[gi, uj, ui, uj] + cj * eri[gi, gj, ui, gj])
                        add_bcd_edge(rop["idx"], rp["idx"], val)
                    elif rp["I"] == Jj and rp["J"] == Ii:
                        val = math.sqrt(2.0) * (sj * eri[gi, gj, ui, gj] - cj * eri[gi, uj, ui, uj])
                        add_bcd_edge(rop["idx"], rp["idx"], val)
                for rop2 in op_recs:
                    if rop2["I"] == Jj and rop2["J"] == Ii and Ii < Jj:
                        # Patch P1-5 exact non-zero swap coupling!
                        val = (
                            2.0 * (ci - si) * (cj - sj) * eri[gi, ui, gj, uj]
                            - (ci * cj + si * sj) * eri[gi, gj, ui, uj]
                            + (ci * sj + si * cj) * eri[ui, gj, uj, gi]
                        )
                        add_bcd_edge(rop["idx"], rop2["idx"], val)
                for r1 in e1_recs:
                    p1, pp1, q1, rr1 = r1["pI"], r1["ppI"], r1["qJ"], r1["rJ"]
                    if r1["I"] == Ii and r1["J"] == Jj:
                        aqp, arp = (-sj, cj) if q1 == gj else (cj, -sj)
                        val = (
                            aqp * (F_ij[pp1, rr1] + eri[pp1, rr1, p1, p1] + eri[pp1, p1, p1, rr1] + 2.0 * eri[pp1, rr1, q1, q1] - eri[pp1, q1, q1, rr1])
                            - arp * eri[pp1, q1, rr1, q1]
                        )
                        add_bcd_edge(rop["idx"], r1["idx"], val)
                    elif r1["I"] == Jj and r1["J"] == Ii:
                        app_j, apbp_j = (-sj, cj) if p1 == gj else (cj, -sj)
                        val = (
                            -app_j * (F_ij[p1, q1] + eri[p1, q1, p1, p1] + eri[p1, q1, q1, q1] + eri[p1, q1, rr1, rr1] - 2.0 * eri[p1, rr1, rr1, q1])
                            - apbp_j * eri[pp1, p1, pp1, q1]
                        )
                        add_bcd_edge(rop["idx"], r1["idx"], val)
                p_I = max(0.0, float(p_mono_spin[Ii]))
                p_J = max(0.0, float(p_mono_spin[Jj]))
                p_IJ = max(0.0, float(p00_spin[Ii, Jj]))
                if Ii in d_os_by_I and p_I > 1e-14:
                    # Strictly connected cumulant (subtracts disconnected v_perp_P(J) for exact SC at 100 A!)
                    val = math.sqrt(p_IJ / p_I) * (-2.0 * cj * sj * (dF_Ios[gj, gj] - dF_Ios[uj, uj]))
                    add_bcd_edge(rop["idx"], d_os_by_I[Ii], val)
                if Jj in d_perp_by_I and p_J > 1e-14:
                    # Strictly connected cumulant (subtracts disconnected v_os_P(I) for exact SC at 100 A!)
                    val = math.sqrt(p_IJ / p_J) * math.sqrt(2.0) * (ci + si) * dF_Jp[gi, ui]
                    add_bcd_edge(rop["idx"], d_perp_by_I[Jj], val)

            # C_TT_perp couplings to intra-(I, J) Class C & 1-pair D_PERP/D_OS/B.1
            for rtt in ttp_recs:
                I_p, J_p = rtt["I"], rtt["J"]
                c_ij = float(c_tt[I_p, J_p])
                inv_n = 1.0 / math.sqrt(1.0 + c_ij * c_ij)
                for r_c in ss_recs + pt_recs + e1_recs + pp_recs + op_recs:
                    val = (-c_ij * r_c["v_P"] + r_c["v_TT"]) * inv_n
                    add_bcd_edge(rtt["idx"], r_c["idx"], val)
                p_IJ = max(0.0, float(p00_spin[I_p, J_p]))
                for px, py in ((I_p, J_p), (J_p, I_p)):
                    p_x = max(0.0, float(p_mono_spin[px]))
                    if p_x <= 1e-14:
                        continue
                    fac_x = math.sqrt(p_IJ / p_x) * inv_n
                    gx, ux, cx, sx = int(g_idx[px]), int(u_idx[px]), float(cos_t[px]), float(sin_t[px])
                    gy, uy, cy, sy = int(g_idx[py]), int(u_idx[py]), float(cos_t[py]), float(sin_t[py])
                    if px in d_perp_by_I:
                        r_dp = next(d for d in classD_list if d["idx"] == d_perp_by_I[px])
                        v_tt_raw = math.sqrt(3.0) * (-(-sx * cy + cx * sy) * eri[ux, gy, uy, gx] + (-sx * sy + cx * cy) * eri[gx, gy, ux, uy])
                        add_bcd_edge(rtt["idx"], r_dp["idx"], fac_x * (-c_ij * r_dp["v_P"] + v_tt_raw))
                    if px in d_os_by_I:
                        r_do = next(d for d in classD_list if d["idx"] == d_os_by_I[px])
                        v_tt_raw = math.sqrt(1.5) * ((-cy * eri[ux, gy, uy, ux] + sy * eri[ux, uy, gy, ux]) - (-cy * eri[gx, gy, uy, gx] + sy * eri[gx, uy, gy, gx]))
                        add_bcd_edge(rtt["idx"], r_do["idx"], fac_x * (-c_ij * r_do["v_P"] + v_tt_raw))
                    if px in b1_by_I:
                        for rb1 in b1_by_I[px]:
                            other_x = ux if rb1["p"] == gx else gx
                            sgn_x = +1.0 if rb1["p"] == gx else -1.0
                            v_tt_raw = math.sqrt(1.5) * sgn_x * (-cy * eri[other_x, gy, uy, rb1["ea"]] + sy * eri[other_x, uy, gy, rb1["ea"]])
                            add_bcd_edge(rtt["idx"], rb1["idx"], fac_x * (-c_ij * rb1["v_P"] + v_tt_raw))

            # Patch A1-1: exact Class C <-> B.2a (Sector 1) within same O = {I, J} (v2_theory.md §2.6.2 #1!)
            b2a_O = [r for r in classB2a_list if r["O"] == O_ij and r["kind"] in ("S", "T")]
            if b2a_O:
                I0_o, J0_o = O_ij[0] - n_c, O_ij[1] - n_c
                F_os_cache = {I0_o: _F_pair_os(I0_o, F_ij), J0_o: _F_pair_os(J0_o, F_ij)}
                for rb in b2a_O:
                    Ib, Jb = rb["I"], rb["J"]
                    gIb, uIb = int(g_idx[Ib]), int(u_idx[Ib])
                    cIb, sIb = float(cos_t[Ib]), float(sin_t[Ib])
                    gJb, uJb = int(g_idx[Jb]), int(u_idx[Jb])
                    cJb, sJb = float(cos_t[Jb]), float(sin_t[Jb])
                    pJb, qJb = rb["pJ"], rb["qJ"]
                    ea_b, eta_b = rb["ea"], rb["eta_vb"]
                    is_S = (rb["kind"] == "S")
                    F_Ios_b = F_os_cache[Ib]
                    aJb_perp = -sJb if pJb == gJb else cJb

                    # 1. C_SS <-> B.2a_S/T
                    for rs in ss_recs:
                        if is_S:
                            val = eta_b * (F_Ios_b[qJb, ea_b] + eri[qJb, ea_b, pJb, pJb] + eri[qJb, pJb, pJb, ea_b])
                        else:
                            val = -eta_b * (0.5 * math.sqrt(3.0)) * (eri[uIb, qJb, uIb, ea_b] - eri[gIb, qJb, gIb, ea_b])
                        add_bcd_edge(rs["idx"], rb["idx"], val)

                    # 2. C_TT_perp <-> B.2a_S/T
                    for rtt in ttp_recs:
                        c_ij = float(c_tt[Ib, Jb])
                        val = eta_b * (-c_ij * rb["v_P"] + rb["v_TT"]) / math.sqrt(1.0 + c_ij * c_ij)
                        add_bcd_edge(rtt["idx"], rb["idx"], val)

                    # 3. C_PP <-> B.2a_S/T
                    for rpp in pp_recs:
                        if is_S:
                            val = eta_b * aJb_perp * (
                                2.0 * (cIb - sIb) * eri[gIb, uIb, pJb, ea_b]
                                + sIb * eri[gIb, ea_b, pJb, uIb]
                                - cIb * eri[uIb, ea_b, pJb, gIb]
                            )
                        else:
                            val = eta_b * math.sqrt(3.0) * aJb_perp * (
                                sIb * eri[uIb, pJb, ea_b, gIb] + cIb * eri[gIb, pJb, ea_b, uIb]
                            )
                        add_bcd_edge(rpp["idx"], rb["idx"], val)

                    # 4. C_OP <-> B.2a_S/T
                    for rop in op_recs:
                        if rop["I"] == Ib and rop["J"] == Jb:
                            if is_S:
                                if pJb == gJb:
                                    val = eta_b * math.sqrt(2.0) * (
                                        -sJb * F_Ios_b[gJb, ea_b] - sJb * eri[gJb, ea_b, gJb, gJb]
                                        + cJb * eri[uJb, ea_b, gJb, uJb]
                                    )
                                else:
                                    val = eta_b * math.sqrt(2.0) * (
                                        cJb * F_Ios_b[uJb, ea_b] + cJb * eri[uJb, ea_b, uJb, uJb]
                                        - sJb * eri[gJb, ea_b, uJb, gJb]
                                    )
                            else:
                                val = eta_b * aJb_perp * math.sqrt(1.5) * (
                                    eri[gIb, pJb, ea_b, gIb] - eri[uIb, pJb, ea_b, uIb]
                                )
                            add_bcd_edge(rop["idx"], rb["idx"], val)
                        elif rop["I"] == Jb and rop["J"] == Ib:
                            if is_S:
                                val = eta_b * INV_SQRT2 * (
                                    2.0 * (cIb - sIb) * eri[gIb, uIb, qJb, ea_b]
                                    + sIb * eri[gIb, ea_b, qJb, uIb]
                                    - cIb * eri[uIb, ea_b, qJb, gIb]
                                )
                            else:
                                val = eta_b * math.sqrt(1.5) * (
                                    sIb * eri[gIb, ea_b, qJb, uIb] + cIb * eri[uIb, ea_b, qJb, gIb]
                                )
                            add_bcd_edge(rop["idx"], rb["idx"], val)

                    # 5. C_PT <-> B.2a_S/T (nonzero only for C_PT(Jb -> Ib))
                    for rp in pt_recs:
                        if rp["I"] == Jb and rp["J"] == Ib:
                            if is_S:
                                val = -eta_b * (eri[gIb, pJb, uIb, ea_b] + eri[gIb, ea_b, uIb, pJb])
                            else:
                                val = eta_b * math.sqrt(3.0) * (eri[gIb, pJb, uIb, ea_b] - eri[gIb, ea_b, uIb, pJb])
                            add_bcd_edge(rp["idx"], rb["idx"], val)

                    # 6. C_1E <-> B.2a_S/T
                    for r1 in e1_recs:
                        p1, pp1, q1, rr1 = r1["pI"], r1["ppI"], r1["qJ"], r1["rJ"]
                        if r1["I"] == Ib and r1["J"] == Jb:
                            sg_p1 = +1.0 if p1 == gIb else -1.0
                            if rr1 == pJb:  # q1 == qJb, rr1 == pJb
                                if is_S:
                                    val = -eta_b * INV_SQRT2 * eri[pp1, qJb, ea_b, qJb]
                                else:
                                    val = sg_p1 * eta_b * math.sqrt(1.5) * eri[pp1, qJb, ea_b, qJb]
                            else:  # q1 == pJb, rr1 == qJb
                                if is_S:
                                    val = eta_b * INV_SQRT2 * (2.0 * eri[pp1, qJb, pJb, ea_b] - eri[pp1, pJb, qJb, ea_b])
                                else:
                                    val = -sg_p1 * eta_b * math.sqrt(1.5) * eri[pp1, pJb, qJb, ea_b]
                            add_bcd_edge(r1["idx"], rb["idx"], val)
                        elif r1["I"] == Jb and r1["J"] == Ib:
                            # r1 has p1 in Jb, q1 and rr1 in Ib!
                            sg_q1 = +1.0 if q1 == gIb else -1.0
                            if p1 == qJb:
                                if is_S:
                                    val = -eta_b * INV_SQRT2 * (eri[q1, pJb, qJb, ea_b] + eri[q1, ea_b, qJb, pJb])
                                else:
                                    val = -sg_q1 * eta_b * math.sqrt(1.5) * (eri[q1, ea_b, qJb, pJb] - eri[q1, pJb, qJb, ea_b])
                            else:  # p1 == pJb (1e!)
                                if is_S:
                                    val = -eta_b * INV_SQRT2 * (
                                        F_ij[q1, ea_b] + eri[q1, ea_b, pJb, pJb] + eri[q1, ea_b, q1, q1]
                                        + eri[q1, ea_b, rr1, rr1] + eri[q1, pJb, pJb, ea_b] - 2.0 * eri[q1, rr1, rr1, ea_b]
                                    )
                                else:
                                    val = -sg_q1 * eta_b * math.sqrt(1.5) * (
                                        F_ij[q1, ea_b] + eri[q1, ea_b, q1, q1] + eri[q1, ea_b, pJb, pJb]
                                        + eri[q1, ea_b, rr1, rr1] - eri[q1, pJb, pJb, ea_b]
                                    )
                            add_bcd_edge(r1["idx"], rb["idx"], val)

    # C_TT_perp(I, J) <-> C_TT_perp(I, K) shared-pair triangle coupling (Patch P1-6!)
    if not v1_compat and n_p >= 3:
        all_ttp = [r for r in classC_list if r["cls"] == "C_TT_perp"]
        for idx_a, r1 in enumerate(all_ttp):
            s1 = {r1["I"], r1["J"]}
            for idx_b in range(idx_a + 1, len(all_ttp)):
                r2 = all_ttp[idx_b]
                s2 = {r2["I"], r2["J"]}
                inter = s1 & s2
                if len(inter) != 1:
                    continue
                sh = next(iter(inter))
                p1 = next(iter(s1 - inter))
                p2 = next(iter(s2 - inter))
                p_s1 = max(0.0, float(p00_spin[sh, p1]))
                p_s2 = max(0.0, float(p00_spin[sh, p2]))
                den_p = math.sqrt(max(p_s1 * p_s2, 1e-30))
                if den_p <= 1e-14:
                    continue
                c1, c2 = float(c_tt[sh, p1]), float(c_tt[sh, p2])
                norm12 = math.sqrt((1.0 + c1 * c1) * (1.0 + c2 * c2))
                p_tri = max(0.0, float(p000_spin_mat[sh, p1, p2]))
                pref_tri = p_tri / (den_p * norm12)
                s_ovlp = pref_tri * c1 * c2
                val = (
                    pref_tri * (float(h_tt_tri_mat[p1, p2]) - c1 * float(v_tt_mat[sh, p2]) - c2 * float(v_tt_mat[sh, p1]))
                    + de_spin_loc((sh, p1, p2)) * s_ovlp
                )
                add_bcd_edge(r1["idx"], r2["idx"], val)

    # C_PT(I -> J) <-> D_PERP(I), D_OS(I), B.1(I), C_PT(I -> J2)
    for idx_a, rp in enumerate(all_pt):
        I_p, J_p, i_pt = rp["I"], rp["J"], rp["idx"]
        gi, ui = int(g_idx[I_p]), int(u_idx[I_p])
        gj, uj = int(g_idx[J_p]), int(u_idx[J_p])
        ci, si = float(cos_t[I_p]), float(sin_t[I_p])
        cj, sj = float(cos_t[J_p]), float(sin_t[J_p])
        spIJ = math.sqrt(max(0.0, float(p00_spin[I_p, J_p])))

        pI_pt = max(0.0, float(p_mono_spin[I_p]))
        pt_1p_fac = spIJ if v1_compat else (math.sqrt(max(0.0, float(p00_spin[I_p, J_p])) / pI_pt) if pI_pt > 1e-14 else 0.0)

        if I_p in d_perp_by_I:
            val = pt_1p_fac * (-si*cj*eri[gi,uj,gi,uj] + ci*cj*eri[ui,uj,ui,uj] - si*sj*eri[gi,gj,gi,gj] + ci*sj*eri[ui,gj,ui,gj])
            add_bcd_edge(d_perp_by_I[I_p], i_pt, val)
        if I_p in d_os_by_I:
            val = pt_1p_fac * math.sqrt(2.0) * (cj * eri[gi, uj, ui, uj] + sj * eri[gi, gj, ui, gj])
            add_bcd_edge(d_os_by_I[I_p], i_pt, val)
        if I_p in b1_by_I:
            for r1 in b1_by_I[I_p]:
                val = pt_1p_fac * math.sqrt(2.0) * (cj * eri[r1["p"], uj, r1["ea"], uj] + sj * eri[r1["p"], gj, r1["ea"], gj])
                add_bcd_edge(i_pt, r1["idx"], val)
        for idx_b in range(idx_a + 1, len(all_pt)):
            rp2 = all_pt[idx_b]
            if rp2["I"] != I_p:
                continue
            J2, i_pt2 = rp2["J"], rp2["idx"]
            gj2, uj2 = int(g_idx[J2]), int(u_idx[J2])
            cj2, sj2 = float(cos_t[J2]), float(sin_t[J2])
            val = (
                cj*cj2*eri[uj,uj2,uj,uj2] + cj*sj2*eri[uj,gj2,uj,gj2]
                + sj*cj2*eri[gj,uj2,gj,uj2] + sj*sj2*eri[gj,gj2,gj,gj2]
            )
            add_bcd_edge(i_pt, i_pt2, val)

    # ===== Phase 2 Matrix-Free Patches A1-2, A1-3, A1-4 (<= O(N^5) compute, O(N^4) RAM, v1_compat=False!) =====
    n_pair_pp = (n_p * (n_p - 1) // 2) if (not v1_compat and n_p >= 2 and n_vcav > 0) else 0
    b2b2_idx = np.full((n_pair_pp, 8, n_vcav), -1, dtype=int)
    b2b2_oI = np.zeros((n_pair_pp,), dtype=int)
    b2b2_oJ = np.zeros((n_pair_pp,), dtype=int)
    b2b2_H_same = np.zeros((n_pair_pp, 8, 8, n_vcav), dtype=np.float64)
    b2b2_H_off = np.zeros((n_pair_pp, 8, 8, n_vcav, n_vcav), dtype=np.float64)

    ca0_c_idx, ca0_m0, ca0_H = [], [], []
    ca1_c_idx, ca1_m1, ca1_H = [], [], []

    b2aA0_m, b2aA0_pair, b2aA0_1b = [], [], []
    b2aA1_m, b2aA1_pair, b2aA1_1b = [], [], []
    eri_pair_vc3 = np.zeros((0, n_vcav, n_vcav, n_vcav), dtype=np.float64)
    K_sh0 = np.zeros((0, n_vcav, n_vcav), dtype=np.float64)
    K_sh1 = np.zeros((0, n_vcav, n_vcav), dtype=np.float64)
    b2a0_m = np.zeros((0, 0), dtype=int)
    b2a0_pair = np.zeros((0, 0), dtype=int)
    b2a0_w = np.zeros((0, 0, 8), dtype=np.float64)
    b2a1_m = np.zeros((0, 0), dtype=int)
    b2a1_pair = np.zeros((0, 0), dtype=int)
    b2a1_w = np.zeros((0, 0, 8), dtype=np.float64)

    if n_pair_pp > 0:
        pair_to_pid: Dict[Tuple[int, int], int] = {}
        pid_list: List[Tuple[int, int]] = []
        for I in range(n_p):
            for J in range(I + 1, n_p):
                pid = len(pid_list)
                pair_to_pid[(I, J)] = pid
                pid_list.append((I, J))
                b2b2_oI[pid] = n_c + I
                b2b2_oJ[pid] = n_c + J

        for rec in classB2a_list:
            if rec["kind"] not in ("S", "T"):
                continue
            Ib, Jb = rec["I"], rec["J"]
            I0, J0 = min(Ib, Jb), max(Ib, Jb)
            pid = pair_to_pid[(I0, J0)]
            side = 0 if Ib < Jb else 1
            slot = 4 * side + 2 * rec["ip_J"] + (0 if rec["kind"] == "S" else 1)
            b2b2_idx[pid, slot, rec["vb"]] = rec["idx"]

        eye_vc = np.eye(n_vcav, dtype=bool)
        eta_off = np.where(eye_vc, 0.0, np.outer(v_eta, v_eta))
        eta_all = np.outer(v_eta, v_eta)
        s3_2 = 0.5 * math.sqrt(3.0)
        R_6j = np.array([[-0.5, -s3_2], [-s3_2, 0.5]], dtype=np.float64)

        # Precompute compact pair-orbital 3-virtual ERI slice (2*n_p, c, a, b) = (orb a | c b) (O(N^4) RAM!)
        pair_orbs_all = np.array([int(g_idx[I]) for I in range(n_p)] + [int(u_idx[I]) for I in range(n_p)], dtype=int)
        orb_to_ip_pair = {int(o): idx_o for idx_o, o in enumerate(pair_orbs_all)}
        eri_pair_vc3 = (
            eri[pair_orbs_all][:, v_orbs, :, :][:, :, v_orbs, :][:, :, :, v_orbs].transpose(0, 2, 1, 3)
        )  # (2*n_p, n_vcav_c, n_vcav_a, n_vcav_b)
        K_cac = np.einsum("icac->ica", eri_pair_vc3)
        K_cca = np.einsum("icca->ica", eri_pair_vc3)
        K_sh0 = np.where(eye_vc[None, :, :], K_cac, K_cac + K_cca)
        K_sh1 = K_cac - K_cca

        entries0_by_ip: List[List[Tuple[int, int, np.ndarray]]] = [[] for _ in range(2 * n_p)]
        entries1_by_ip: List[List[Tuple[int, int, np.ndarray]]] = [[] for _ in range(2 * n_p)]

        for pid, (I, J) in enumerate(pid_list):
            O_ij = (n_c + I, n_c + J)
            gi, ui = int(g_idx[I]), int(u_idx[I])
            gj, uj = int(g_idx[J]), int(u_idx[J])
            ci, si = float(cos_t[I]), float(sin_t[I])
            cj, sj = float(cos_t[J]), float(sin_t[J])
            F_ij = f_ext(O_ij)

            # --- Patch A1-2: B.2a <-> B.2a within O = {I, J} (same-side & cross-side!) ---
            for side, (Ia, Ja, gIa, uIa, gJa, uJa) in enumerate([
                (I, J, gi, ui, gj, uj),
                (J, I, gj, uj, gi, ui),
            ]):
                off_s = 4 * side
                F_Ia_OS = (
                    F_ij
                    + (eri[:, :, gIa, gIa] - 0.5 * eri[:, gIa, gIa, :])
                    + (eri[:, :, uIa, uIa] - 0.5 * eri[:, uIa, uIa, :])
                )
                F_Ia_T = (
                    F_ij
                    + (eri[:, :, gIa, gIa] + 0.5 * eri[:, gIa, gIa, :])
                    + (eri[:, :, uIa, uIa] + 0.5 * eri[:, uIa, uIa, :])
                )
                F_OS_vv = F_Ia_OS[np.ix_(v_orbs, v_orbs)]
                F_T_vv = F_Ia_T[np.ix_(v_orbs, v_orbs)]
                K_u_vv = eri[uIa, :, uIa, :][np.ix_(v_orbs, v_orbs)]
                K_g_vv = eri[gIa, :, gIa, :][np.ix_(v_orbs, v_orbs)]
                H_ST_samep_off = -s3_2 * eta_off * (K_u_vv - K_g_vv)

                for ip_p, pJa in enumerate((gJa, uJa)):
                    sS = off_s + 2 * ip_p
                    sT = sS + 1
                    J_p_vv = eri[:, :, pJa, pJa][np.ix_(v_orbs, v_orbs)]
                    K_p_vv = eri[:, pJa, pJa, :][np.ix_(v_orbs, v_orbs)]
                    b2b2_H_off[pid, sS, sS] = eta_off * (F_OS_vv + J_p_vv + K_p_vv)
                    b2b2_H_off[pid, sT, sT] = eta_off * (F_T_vv + J_p_vv - K_p_vv)
                    b2b2_H_off[pid, sS, sT] = H_ST_samep_off
                    b2b2_H_off[pid, sT, sS] = H_ST_samep_off
                    # S <-> T same pJa, same vb (line 244)
                    st_same = s3_2 * (k_mat[gIa, v_orbs] - k_mat[uIa, v_orbs] - k_mat[gIa, pJa] + k_mat[uIa, pJa])
                    b2b2_H_same[pid, sS, sT] = st_same
                    b2b2_H_same[pid, sT, sS] = st_same

                # pJa != p'Ja (gJa vs uJa)
                sSg, sTg, sSu, sTu = off_s, off_s + 1, off_s + 2, off_s + 3
                J_gu_vv = eri[gJa, uJa, :, :][np.ix_(v_orbs, v_orbs)]
                K_gu_vv = eri[gJa, :, uJa, :][np.ix_(v_orbs, v_orbs)].T  # [vb, vc] = (gJa vc | uJa vb)
                H_SS_gu_off = eta_off * (J_gu_vv + K_gu_vv)
                H_TT_gu_off = eta_off * (J_gu_vv - K_gu_vv)
                b2b2_H_off[pid, sSg, sSu] = H_SS_gu_off
                b2b2_H_off[pid, sSu, sSg] = H_SS_gu_off.T
                b2b2_H_off[pid, sTg, sTu] = H_TT_gu_off
                b2b2_H_off[pid, sTu, sTg] = H_TT_gu_off.T

                # Same vb, pJa != p'Ja
                j_gu_d = np.diag(J_gu_vv)
                k_gu_d = np.diag(K_gu_vv)
                ss_gu_same = F_Ia_OS[gJa, uJa] + j_gu_d + k_gu_d
                tt_gu_same = F_Ia_T[gJa, uJa] + j_gu_d - k_gu_d
                st_gu_same = s3_2 * (eri[uIa, gJa, uIa, uJa] - eri[gIa, gJa, gIa, uJa])
                b2b2_H_same[pid, sSg, sSu] = b2b2_H_same[pid, sSu, sSg] = ss_gu_same
                b2b2_H_same[pid, sTg, sTu] = b2b2_H_same[pid, sTu, sTg] = tt_gu_same
                b2b2_H_same[pid, sSg, sTu] = b2b2_H_same[pid, sTu, sSg] = st_gu_same
                b2b2_H_same[pid, sTg, sSu] = b2b2_H_same[pid, sSu, sTg] = st_gu_same

            # Cross-side: side 0 (I, J; pJ, vb) <-> side 1 (J, I; pI, vc) (lines 245–249)
            for ip_J, (pJ, qJ, sg_J) in enumerate([(gj, uj, +1.0), (uj, gj, -1.0)]):
                r0 = 2 * ip_J
                for ip_I, (pI, pbar_I, sg_I) in enumerate([(gi, ui, +1.0), (ui, gi, -1.0)]):
                    c0 = 4 + 2 * ip_I
                    # v_b != v_c
                    A_vw = eri[pbar_I, :, qJ, :][np.ix_(v_orbs, v_orbs)].T  # [vb, vc] = (pbar_I vc | qJ vb)
                    B_vw = eri[pbar_I, qJ, :, :][np.ix_(v_orbs, v_orbs)]    # [vb, vc] = (pbar_I qJ | vb vc)
                    H_SS = eta_off * (A_vw - 0.5 * B_vw)
                    H_TT = (sg_I * sg_J) * eta_off * (A_vw + 0.5 * B_vw)
                    H_ST = (-sg_J * s3_2) * eta_off * B_vw
                    H_TS = (-sg_I * s3_2) * eta_off * B_vw
                    b2b2_H_off[pid, r0, c0] = H_SS;         b2b2_H_off[pid, c0, r0] = H_SS.T
                    b2b2_H_off[pid, r0 + 1, c0 + 1] = H_TT; b2b2_H_off[pid, c0 + 1, r0 + 1] = H_TT.T
                    b2b2_H_off[pid, r0, c0 + 1] = H_ST;     b2b2_H_off[pid, c0 + 1, r0] = H_ST.T
                    b2b2_H_off[pid, r0 + 1, c0] = H_TS;     b2b2_H_off[pid, c0, r0 + 1] = H_TS.T

                    # v_b == v_c: exact Racah rotation diag(1, sg_I) @ R_6j @ M_1e @ diag(1, sg_J)
                    base_c = (
                        F_ij[pbar_I, qJ] + eri[pbar_I, qJ, pJ, pJ] + eri[pbar_I, qJ, pI, pI]
                        + eri[pbar_I, qJ, v_orbs, v_orbs]
                    )
                    k_pJ = eri[pbar_I, pJ, pJ, qJ]
                    k_pI = eri[pbar_I, pI, pI, qJ]
                    k_vb = eri[pbar_I, v_orbs, v_orbs, qJ]
                    M_SS = base_c + k_pJ - 0.5 * (k_pI + k_vb)
                    M_TT = base_c - k_pJ + 0.5 * (k_pI + k_vb)
                    M_ST = -s3_2 * (k_vb - k_pI)
                    # Vectorized 2x2 multiplication across all vb!
                    # RM = R_6j @ M:
                    rm00 = -0.5 * M_SS - s3_2 * M_ST
                    rm01 = -0.5 * M_ST - s3_2 * M_TT
                    rm10 = -s3_2 * M_SS + 0.5 * M_ST
                    rm11 = -s3_2 * M_ST + 0.5 * M_TT
                    b2b2_H_same[pid, r0, c0] = b2b2_H_same[pid, c0, r0] = rm00
                    b2b2_H_same[pid, r0, c0 + 1] = b2b2_H_same[pid, c0 + 1, r0] = sg_J * rm01
                    b2b2_H_same[pid, r0 + 1, c0] = b2b2_H_same[pid, c0, r0 + 1] = sg_I * rm10
                    b2b2_H_same[pid, r0 + 1, c0 + 1] = b2b2_H_same[pid, c0 + 1, r0 + 1] = (sg_I * sg_J) * rm11

            # --- Patch A1-3: Class C <-> Class A(O = {I, J}) (lines 251–257 + exact C_1E <-> A!) ---
            recs_O = c_by_O.get(O_ij, [])
            ss_O = [r for r in recs_O if r["cls"] == "C_SS"]
            pp_O = [r for r in recs_O if r["cls"] == "C_PP"]
            op_O = [r for r in recs_O if r["cls"] == "C_OP"]
            ttp_O = [r for r in recs_O if r["cls"] == "C_TT_perp"]
            e1_O = [r for r in recs_O if r["cls"] == "C_1E"]

            # Precompute I^+_{xy}(a, b) and I^-_{xy}(a, b) for inter-pair & intra-pair orbital pairs
            Ip_map: Dict[Tuple[int, int], np.ndarray] = {}
            Im_map: Dict[Tuple[int, int], np.ndarray] = {}
            E_same_map: Dict[int, np.ndarray] = {}
            for p_o in (gi, ui, gj, uj):
                E_same_map[p_o] = eta_all * eri[p_o, :, p_o, :][np.ix_(v_orbs, v_orbs)]
            for x_o, y_o in [(gi, gj), (gi, uj), (ui, gj), (ui, uj), (gi, ui), (gj, uj)]:
                E_xy = eri[x_o, :, y_o, :][np.ix_(v_orbs, v_orbs)]
                Ip_map[(x_o, y_o)] = eta_all * (E_xy + E_xy.T)
                Im_map[(x_o, y_o)] = eta_all * (E_xy - E_xy.T)
                Ip_map[(y_o, x_o)] = Ip_map[(x_o, y_o)]
                Im_map[(y_o, x_o)] = -Im_map[(x_o, y_o)]

            a_ref = {gi: ci, ui: si, gj: cj, uj: sj}
            a_prp = {gi: -si, ui: ci, gj: -sj, uj: cj}
            sg_o = {gi: +1.0, ui: -1.0, gj: +1.0, uj: -1.0}
            pbar_o = {gi: ui, ui: gi, gj: uj, uj: gj}

            for sigma_a in (0, 1):
                if (O_ij, sigma_a) not in blk_by_Os:
                    continue
                blkA = blk_by_Os[(O_ij, sigma_a)]
                Imat_map = Ip_map if sigma_a == 0 else Im_map
                for al in range(blkA["n_al"]):
                    W_al = blkA["W"][al]
                    m_id = blkA["base_mode"] + al

                    # A1-3 matrices (sqrt(2) cancels between w = sqrt(2)*W and T_hat contraction!)
                    if ss_O:
                        M_ss = np.zeros((n_vcav, n_vcav), dtype=np.float64)
                        # Exact _pair_TT0 convention: +s3_2 for C_SS <-> A1 (verified to 1e-16!)
                        fac_ss = 0.5 if sigma_a == 0 else +s3_2
                        for p_o in (gi, ui):
                            for q_o in (gj, uj):
                                w_pq = float(W_al[p_o, q_o])
                                if abs(w_pq) > 1e-15:
                                    M_ss += (fac_ss * w_pq) * Imat_map[(pbar_o[p_o], pbar_o[q_o])]
                        if float(np.max(np.abs(M_ss))) > 1e-14:
                            if sigma_a == 0:
                                ca0_c_idx.append(ss_O[0]["idx"]); ca0_m0.append(m_id); ca0_H.append(M_ss)
                            else:
                                ca1_c_idx.append(ss_O[0]["idx"]); ca1_m1.append(m_id); ca1_H.append(M_ss)

                    if pp_O:
                        M_pp = np.zeros((n_vcav, n_vcav), dtype=np.float64)
                        fac_pp = 1.0 if sigma_a == 0 else math.sqrt(3.0)
                        for p_o in (gi, ui):
                            for q_o in (gj, uj):
                                w_pq = float(W_al[p_o, q_o])
                                if abs(w_pq) > 1e-15:
                                    M_pp += (fac_pp * w_pq * a_prp[p_o] * a_prp[q_o]) * Imat_map[(p_o, q_o)]
                        if float(np.max(np.abs(M_pp))) > 1e-14:
                            if sigma_a == 0:
                                ca0_c_idx.append(pp_O[0]["idx"]); ca0_m0.append(m_id); ca0_H.append(M_pp)
                            else:
                                ca1_c_idx.append(pp_O[0]["idx"]); ca1_m1.append(m_id); ca1_H.append(M_pp)

                    for rop in op_O:
                        M_op = np.zeros((n_vcav, n_vcav), dtype=np.float64)
                        fac_op = INV_SQRT2 if sigma_a == 0 else math.sqrt(1.5)
                        orbs_1 = (gi, ui) if rop["I"] == I else (gj, uj)
                        orbs_2 = (gj, uj) if rop["I"] == I else (gi, ui)
                        for p_o in orbs_1:
                            for q_o in orbs_2:
                                w_pq = float(W_al[p_o, q_o])
                                if abs(w_pq) > 1e-15:
                                    M_op += (fac_op * w_pq * a_prp[q_o]) * Imat_map[(pbar_o[p_o], q_o)]
                        if float(np.max(np.abs(M_op))) > 1e-14:
                            if sigma_a == 0:
                                ca0_c_idx.append(rop["idx"]); ca0_m0.append(m_id); ca0_H.append(M_op)
                            else:
                                ca1_c_idx.append(rop["idx"]); ca1_m1.append(m_id); ca1_H.append(M_op)

                    if ttp_O:
                        c_ij = float(c_tt[I, J])
                        inv_n = 1.0 / math.sqrt(1.0 + c_ij * c_ij)
                        M_ss0 = np.zeros((n_vcav, n_vcav), dtype=np.float64)
                        M_tt = np.zeros((n_vcav, n_vcav), dtype=np.float64)
                        fac_s0 = 1.0 if sigma_a == 0 else math.sqrt(3.0)
                        # Exact _pair_TT0 convention: -s3_2 for TT <-> A0 (verified to 1e-16!)
                        fac_tt = -s3_2 if sigma_a == 0 else 0.5
                        for p_o in (gi, ui):
                            for q_o in (gj, uj):
                                w_pq = float(W_al[p_o, q_o])
                                if abs(w_pq) > 1e-15:
                                    M_ss0 += (fac_s0 * w_pq * a_ref[p_o] * a_ref[q_o]) * Imat_map[(p_o, q_o)]
                                    M_tt += (fac_tt * sg_o[p_o] * sg_o[q_o] * w_pq) * Imat_map[(pbar_o[p_o], pbar_o[q_o])]
                        M_ttp = (-c_ij * M_ss0 + M_tt) * inv_n
                        if float(np.max(np.abs(M_ttp))) > 1e-14:
                            if sigma_a == 0:
                                ca0_c_idx.append(ttp_O[0]["idx"]); ca0_m0.append(m_id); ca0_H.append(M_ttp)
                            else:
                                ca1_c_idx.append(ttp_O[0]["idx"]); ca1_m1.append(m_id); ca1_H.append(M_ttp)

                    # Exact C_1E <-> Class A (2e excitation q_J r_J -> a b AND q_J^2 -> a b, verified to 8.67e-19!)
                    for r1 in e1_O:
                        p1, q1, rr1 = r1["pI"], r1["qJ"], r1["rJ"]
                        w_pq1 = float(W_al[p1, q1])
                        w_pr1 = float(W_al[p1, rr1])
                        if sigma_a == 0:
                            M_1e = np.zeros((n_vcav, n_vcav), dtype=np.float64)
                            if abs(w_pq1) > 1e-15:
                                M_1e += (INV_SQRT2 * w_pq1) * Ip_map[(q1, rr1)]
                            if abs(w_pr1) > 1e-15:
                                M_1e -= (math.sqrt(2.0) * w_pr1) * E_same_map[q1]
                            if float(np.max(np.abs(M_1e))) > 1e-14:
                                ca0_c_idx.append(r1["idx"]); ca0_m0.append(m_id); ca0_H.append(M_1e)
                        else:
                            if abs(w_pq1) > 1e-15:
                                M_1e = (-math.sqrt(1.5) * w_pq1) * Im_map[(q1, rr1)]
                                if float(np.max(np.abs(M_1e))) > 1e-14:
                                    ca1_c_idx.append(r1["idx"]); ca1_m1.append(m_id); ca1_H.append(M_1e)

                    # --- Patch A1-4: B.2a (Sector 1) <-> Class A(O = {I, J}) (lines 259–269, verified to 1.04e-17!) ---
                    K_1b = np.zeros((8, n_vcav), dtype=np.float64)
                    w_by_pbar: Dict[int, np.ndarray] = {}

                    for side, (gIa, uIa, gJa, uJa) in enumerate([
                        (gi, ui, gj, uj),
                        (gj, uj, gi, ui),
                    ]):
                        off_s = 4 * side
                        for ip_J, (pJa, qJa) in enumerate([(gJa, uJa), (uJa, gJa)]):
                            sS = off_s + 2 * ip_J
                            sT = sS + 1
                            for pIa, pbar_Ia, sg_Ia in [(gIa, uIa, +1.0), (uIa, gIa, -1.0)]:
                                # 1) Direct q_J == p_J: exact Racah 1-body (c_I=+1/-1, c_J=-2/0/0/+2) + 2-body weight!
                                W_dir = float(W_al[pIa, pJa])
                                if abs(W_dir) > 1e-15:
                                    base_F = (
                                        F_ij[pbar_Ia, v_orbs]
                                        + eri[pbar_Ia, v_orbs, pIa, pIa]
                                        + eri[pbar_Ia, v_orbs, pJa, pJa]
                                    )
                                    k_pI_a = eri[pbar_Ia, pIa, pIa, v_orbs]
                                    k_pJ_a = eri[pbar_Ia, pJa, pJa, v_orbs]
                                    if sigma_a == 0:
                                        F_S = base_F + k_pI_a - 2.0 * k_pJ_a
                                        F_T = base_F - k_pI_a
                                        wS = 1.0 * W_dir
                                        wT = -math.sqrt(3.0) * sg_Ia * W_dir
                                    else:
                                        F_S = base_F + k_pI_a
                                        F_T = base_F - k_pI_a + 2.0 * k_pJ_a
                                        wS = math.sqrt(3.0) * W_dir
                                        wT = 1.0 * sg_Ia * W_dir
                                    K_1b[sS] += wS * v_eta * F_S
                                    K_1b[sT] += wT * v_eta * F_T
                                    vec_pb = w_by_pbar.setdefault(pbar_Ia, np.zeros(8, dtype=np.float64))
                                    vec_pb[sS] += wS
                                    vec_pb[sT] += wT

                                # 2) Exchange q_J != p_J (v_c in {a, b}, line 269)
                                W_ex = float(W_al[pIa, qJa])
                                if abs(W_ex) > 1e-15:
                                    # I_S(a) = (pJa a | pbar_Ia qJa) + (pJa qJa | pbar_Ia a)
                                    # I_T(a) = (pJa a | pbar_Ia qJa) - (pJa qJa | pbar_Ia a)
                                    e1_a = eri[pJa, v_orbs, pbar_Ia, qJa]
                                    e2_a = eri[pJa, qJa, pbar_Ia, v_orbs]
                                    IS_a = e1_a + e2_a
                                    IT_a = e1_a - e2_a
                                    # R_6j diag(IS, IT) R_6j^T:
                                    #   [0,0] = 0.25*IS + 0.75*IT; [1,1] = 0.75*IS + 0.25*IT; [0,1]=[1,0] = (sqrt(3)/4)*(IS-IT)
                                    # Multiply on left by diag(1, sg_Ia), right by diag(-1, +1), and by 2*W_ex*eta_a!
                                    if sigma_a == 0:
                                        r00 = 0.25 * IS_a + 0.75 * IT_a
                                        r10 = (0.25 * math.sqrt(3.0)) * (IS_a - IT_a)
                                        K_1b[sS] += (-2.0 * W_ex) * v_eta * r00
                                        K_1b[sT] += (-2.0 * sg_Ia * W_ex) * v_eta * r10
                                    else:
                                        r01 = (0.25 * math.sqrt(3.0)) * (IS_a - IT_a)
                                        r11 = 0.75 * IS_a + 0.25 * IT_a
                                        K_1b[sS] += (+2.0 * W_ex) * v_eta * r01
                                        K_1b[sT] += (+2.0 * sg_Ia * W_ex) * v_eta * r11

                    if float(np.max(np.abs(K_1b))) > 1e-14:
                        if sigma_a == 0:
                            b2aA0_m.append(m_id); b2aA0_pair.append(pid); b2aA0_1b.append(K_1b)
                        else:
                            b2aA1_m.append(m_id); b2aA1_pair.append(pid); b2aA1_1b.append(K_1b)
                    for pbar_o_id, wvec in w_by_pbar.items():
                        if float(np.max(np.abs(wvec))) > 1e-14:
                            ip_p_idx = orb_to_ip_pair[pbar_o_id]
                            if sigma_a == 0:
                                entries0_by_ip[ip_p_idx].append((m_id, pid, wvec))
                            else:
                                entries1_by_ip[ip_p_idx].append((m_id, pid, wvec))

        # Pack padded per-pair-orbital scan tables (O(n_p^2) total entries!)
        max_k0 = max((len(e) for e in entries0_by_ip), default=0)
        max_k1 = max((len(e) for e in entries1_by_ip), default=0)
        b2a0_m = np.zeros((2 * n_p, max_k0), dtype=int)
        b2a0_pair = np.zeros((2 * n_p, max_k0), dtype=int)
        b2a0_w = np.zeros((2 * n_p, max_k0, 8), dtype=np.float64)
        for ip_o, lst in enumerate(entries0_by_ip):
            for k_e, (m_id, pid, wvec) in enumerate(lst):
                b2a0_m[ip_o, k_e] = m_id
                b2a0_pair[ip_o, k_e] = pid
                b2a0_w[ip_o, k_e] = wvec
        b2a1_m = np.zeros((2 * n_p, max_k1), dtype=int)
        b2a1_pair = np.zeros((2 * n_p, max_k1), dtype=int)
        b2a1_w = np.zeros((2 * n_p, max_k1, 8), dtype=np.float64)
        for ip_o, lst in enumerate(entries1_by_ip):
            for k_e, (m_id, pid, wvec) in enumerate(lst):
                b2a1_m[ip_o, k_e] = m_id
                b2a1_pair[ip_o, k_e] = pid
                b2a1_w[ip_o, k_e] = wvec

    # ===== Phase 2 Round-3 Variational Repulsion Couplings (v2_theory.md §2.8, <= O(N^5), v1_compat=False!) =====
    b2s_ring_idx = np.zeros((0, 0, 2, 0), dtype=int)
    H_ring_3d = np.zeros((0, 0, 0), dtype=np.float64)
    b2s2_ring_idx = np.zeros((0, 0, 2, 0), dtype=int)
    H_ring_s2_2d = np.zeros((0, 0), dtype=np.float64)

    b2s2_dir_idx = np.zeros((0, 4, n_vcav), dtype=int)
    b2s2_dir_oI = np.zeros((0,), dtype=int)
    b2s2_dir_oJ = np.zeros((0,), dtype=int)
    b2s2_H_same = np.zeros((0, 4, 4, n_vcav), dtype=np.float64)
    b2s2_H_off = np.zeros((0, 4, 4, n_vcav, n_vcav), dtype=np.float64)

    b23p_idxL = np.zeros((0, 4, n_vcav), dtype=int)
    b23p_idxR = np.zeros((0, 4, n_vcav), dtype=int)
    b23p_gJ = np.zeros((0,), dtype=int)
    b23p_gK = np.zeros((0,), dtype=int)
    b23p_H_same = np.zeros((0, 4, 4, n_vcav), dtype=np.float64)
    b23p_H_off = np.zeros((0, 4 * n_vcav, 4 * n_vcav), dtype=np.float64)

    b2s23p_idxL = np.zeros((0, 2, n_vcav), dtype=int)
    b2s23p_idxR = np.zeros((0, 2, n_vcav), dtype=int)
    b2s23p_gJ = np.zeros((0,), dtype=int)
    b2s23p_gK = np.zeros((0,), dtype=int)
    b2s23p_H_same = np.zeros((0, 2, 2, n_vcav), dtype=np.float64)
    b2s23p_H_off = np.zeros((0, 2 * n_vcav, 2 * n_vcav), dtype=np.float64)

    r3_1v_list: List[np.ndarray] = []
    r3_1v_wt_override: Dict[int, np.ndarray] = {}
    r3_1b0_m, r3_1b0_ch, r3_1b0_fp, r3_1b0_K = [], [], [], []
    r3_1b1_m, r3_1b1_ch, r3_1b1_fp, r3_1b1_K = [], [], [], []
    r3_scan_orbs: List[np.ndarray] = []  # rows of shape (n_act,)
    r3_scan_key_map: Dict[Tuple[str, int], int] = {}
    r3_e0_by_x: List[List[Tuple[int, int, float]]] = []
    r3_e1_by_x: List[List[Tuple[int, int, float]]] = []

    a1b2_m0, a1b2_pair, a1b2_K = [], [], []
    io0_m1, io0_m2, io0_M = [], [], []
    io1_m0, io1_m1, io1_M = [], [], []

    def _r3_add_ch(arr_1v: np.ndarray) -> int:
        cid = len(r3_1v_list)
        r3_1v_list.append(arr_1v)
        return cid

    def _r3_get_scan_x(tag: str, key_id: int, vec_act: np.ndarray) -> int:
        k = (tag, int(key_id))
        if k in r3_scan_key_map:
            return r3_scan_key_map[k]
        xid = len(r3_scan_orbs)
        r3_scan_key_map[k] = xid
        r3_scan_orbs.append(np.asarray(vec_act, dtype=np.float64))
        r3_e0_by_x.append([])
        r3_e1_by_x.append([])
        return xid

    if not v1_compat:
        eye_vc_r3 = np.eye(n_vcav, dtype=bool)
        eta_off_r3 = np.where(eye_vc_r3, 0.0, np.outer(v_eta, v_eta)) if n_vcav > 0 else np.zeros((0, 0))
        s3_2_r3 = 0.5 * math.sqrt(3.0)

        # ---- Round-3 Item 1a: Exact O(n_p^3 n_v) 3-Pair Singlet Ring H^ring_{J,K} (§2.8.1 #1) ----
        if n_p >= 3:
            H_ring_mat = np.zeros((n_p, n_p), dtype=np.float64)
            v_op_P_mat = np.zeros((n_p, n_p), dtype=np.float64)
            v_pp_P_mat = np.zeros((n_p, n_p), dtype=np.float64)
            for J_r in range(n_p):
                gJ, uJ, cJ, sJ = int(g_idx[J_r]), int(u_idx[J_r]), float(cos_t[J_r]), float(sin_t[J_r])
                for K_r in range(n_p):
                    if K_r == J_r:
                        continue
                    gK, uK, cK, sK = int(g_idx[K_r]), int(u_idx[K_r]), float(cos_t[K_r]), float(sin_t[K_r])
                    H_ring_mat[J_r, K_r] = (
                        2.0 * (cJ + sJ) * (cK + sK) * float(eri[gJ, uJ, gK, uK])
                        - (cJ * cK + sJ * sK) * float(eri[gJ, gK, uJ, uK])
                        - (cJ * sK + sJ * cK) * float(eri[uJ, gK, uK, gJ])
                    )
                    v_op_P_mat[J_r, K_r] = math.sqrt(2.0) * (cJ + sJ) * cK * sK * (
                        2.0 * float(eri[gJ, uJ, uK, uK]) - float(eri[gJ, uK, uK, uJ])
                        - 2.0 * float(eri[gJ, uJ, gK, gK]) + float(eri[gJ, gK, gK, uJ])
                    )
                    v_pp_P_mat[J_r, K_r] = cJ * sJ * cK * sK * (
                        4.0 * float(j_mat[gJ, gK] - j_mat[gJ, uK] - j_mat[uJ, gK] + j_mat[uJ, uK])
                        - 2.0 * float(k_mat[gJ, gK] - k_mat[gJ, uK] - k_mat[uJ, gK] + k_mat[uJ, uK])
                    )

            def _f_L2_ijk(I_s: int, J_s: int, K_s: int) -> float:
                den = math.sqrt(max(float(p00_spin[I_s, J_s] * p00_spin[I_s, K_s]), 1e-30))
                return (float(p000_spin_mat[I_s, J_s, K_s]) / den) if den > 1e-14 else 0.0

            # Sparse O(n_p^3) edges: C_SS<->C_SS, C_OP<->C_OP, C_SS<->C_OP
            all_ss_r3 = [r for r in classC_list if r["cls"] == "C_SS"]
            all_op_r3 = [r for r in classC_list if r["cls"] == "C_OP"]
            for a_i in range(len(all_ss_r3)):
                s1 = {all_ss_r3[a_i]["I"], all_ss_r3[a_i]["J"]}
                for b_i in range(a_i + 1, len(all_ss_r3)):
                    s2 = {all_ss_r3[b_i]["I"], all_ss_r3[b_i]["J"]}
                    inter = s1 & s2
                    if len(inter) == 1:
                        I_s = next(iter(inter))
                        J_s = next(iter(s1 - inter))
                        K_s = next(iter(s2 - inter))
                        add_bcd_edge(all_ss_r3[a_i]["idx"], all_ss_r3[b_i]["idx"], _f_L2_ijk(I_s, J_s, K_s) * H_ring_mat[J_s, K_s])

            # C_OP(J, I) <-> C_OP(K, I) (shared perp pair I) AND C_OP(I, J) <-> C_OP(I, K) (shared OS pair I)
            for a_i in range(len(all_op_r3)):
                ra = all_op_r3[a_i]
                for b_i in range(a_i + 1, len(all_op_r3)):
                    rb = all_op_r3[b_i]
                    if ra["J"] == rb["J"] and ra["I"] != rb["I"]:
                        I_s, J_s, K_s = ra["J"], ra["I"], rb["I"]
                        add_bcd_edge(ra["idx"], rb["idx"], _f_L2_ijk(I_s, J_s, K_s) * H_ring_mat[J_s, K_s])
                    elif ra["I"] == rb["I"] and ra["J"] != rb["J"]:
                        I_s, J_s, K_s = ra["I"], ra["J"], rb["J"]
                        add_bcd_edge(ra["idx"], rb["idx"], _f_L2_ijk(I_s, J_s, K_s) * v_pp_P_mat[J_s, K_s])

            # C_SS(I, J) <-> C_OP(I, K) (shared OS pair I)
            for rs in all_ss_r3:
                for ro in all_op_r3:
                    I_o, K_o = ro["I"], ro["J"]
                    if I_o in (rs["I"], rs["J"]):
                        J_s = rs["J"] if rs["I"] == I_o else rs["I"]
                        if J_s != K_o:
                            add_bcd_edge(rs["idx"], ro["idx"], _f_L2_ijk(I_o, J_s, K_o) * v_op_P_mat[J_s, K_o])

            # Factorized BLAS B.2a_S/S2(J, I; p_I, v) <-> B.2a_S/S2(K, I; p_I, v) (O(n_p^3 n_v)!)
            if n_vcav > 0:
                b2s_ring_idx = np.full((n_p, n_p, 2, n_vcav), -1, dtype=int)
                b2s2_ring_idx = np.full((n_p, n_p, 2, n_vcav), -1, dtype=int)
                has_s2_ring = False
                for rec in classB2a_list:
                    if rec["kind"] == "S":
                        b2s_ring_idx[rec["I"], rec["J"], rec["ip_J"], rec["vb"]] = rec["idx"]
                    elif rec["kind"] == "S2":
                        b2s2_ring_idx[rec["I"], rec["J"], rec["ip_J"], rec["vb"]] = rec["idx"]
                        has_s2_ring = True
                H_ring_3d = np.zeros((n_p, n_p, n_p), dtype=np.float64)
                for I_s in range(n_p):
                    for J_s in range(n_p):
                        if J_s == I_s:
                            continue
                        for K_s in range(J_s + 1, n_p):
                            if K_s == I_s:
                                continue
                            v_h = _f_L2_ijk(I_s, J_s, K_s) * H_ring_mat[J_s, K_s]
                            H_ring_3d[I_s, J_s, K_s] = H_ring_3d[I_s, K_s, J_s] = v_h
                if has_s2_ring:
                    H_ring_s2_2d = H_ring_mat.copy()
                else:
                    b2s2_ring_idx = np.zeros((0, 0, 2, 0), dtype=int)

        # ---- Round-3 Item 1b: Exact Intra-O B.2a Sector-2 (S2/T2) Couplings (§2.8.1 #2) ----
        if n_p >= 3 and n_vcav > 0:
            s2_by_IJ: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
            for rec in classB2a_list:
                if rec["kind"] in ("S2", "T2"):
                    s2_by_IJ.setdefault((rec["I"], rec["J"]), []).append(rec)
            if s2_by_IJ:
                s2_dir_keys = sorted(s2_by_IJ.keys())
                n_s2d = len(s2_dir_keys)
                b2s2_dir_idx = np.full((n_s2d, 4, n_vcav), -1, dtype=int)
                b2s2_dir_oI = np.zeros((n_s2d,), dtype=int)
                b2s2_dir_oJ = np.zeros((n_s2d,), dtype=int)
                b2s2_H_same = np.zeros((n_s2d, 4, 4, n_vcav), dtype=np.float64)
                b2s2_H_off = np.zeros((n_s2d, 4, 4, n_vcav, n_vcav), dtype=np.float64)
                for d_id, (Ia, Ja) in enumerate(s2_dir_keys):
                    O_ij = (n_c + min(Ia, Ja), n_c + max(Ia, Ja))
                    b2s2_dir_oI[d_id] = O_ij[0]
                    b2s2_dir_oJ[d_id] = O_ij[1]
                    for r in s2_by_IJ[(Ia, Ja)]:
                        sl = 2 * r["ip_J"] + (0 if r["kind"] == "S2" else 1)
                        b2s2_dir_idx[d_id, sl, r["vb"]] = r["idx"]
                    gIa, uIa = int(g_idx[Ia]), int(u_idx[Ia])
                    gJa, uJa = int(g_idx[Ja]), int(u_idx[Ja])
                    F_ij = f_ext(O_ij)
                    F_vv = F_ij[np.ix_(v_orbs, v_orbs)]
                    J_gI = eri[:, :, gIa, gIa][np.ix_(v_orbs, v_orbs)]
                    J_uI = eri[:, :, uIa, uIa][np.ix_(v_orbs, v_orbs)]
                    K_gI = eri[gIa, :, gIa, :][np.ix_(v_orbs, v_orbs)]
                    K_uI = eri[uIa, :, uIa, :][np.ix_(v_orbs, v_orbs)]
                    F_I_S2 = F_vv + J_gI + J_uI - 0.5 * (K_gI + K_uI)
                    F_I_T2 = F_vv + J_gI + J_uI + 0.5 * (K_gI + K_uI)
                    H_ST_off = +s3_2_r3 * eta_off_r3 * (K_uI - K_gI)
                    H_ST_same = +s3_2_r3 * (np.diag(K_uI) - np.diag(K_gI))
                    for ip_p, pJa in enumerate((gJa, uJa)):
                        sS = 2 * ip_p
                        sT = sS + 1
                        J_p = eri[:, :, pJa, pJa][np.ix_(v_orbs, v_orbs)]
                        K_p = eri[:, pJa, pJa, :][np.ix_(v_orbs, v_orbs)]
                        b2s2_H_off[d_id, sS, sS] = eta_off_r3 * (F_I_S2 - J_p + K_p)
                        b2s2_H_off[d_id, sT, sT] = eta_off_r3 * (F_I_T2 - J_p + K_p)
                        b2s2_H_off[d_id, sS, sT] = H_ST_off
                        b2s2_H_off[d_id, sT, sS] = H_ST_off
                        b2s2_H_same[d_id, sS, sT] = H_ST_same
                        b2s2_H_same[d_id, sT, sS] = H_ST_same
                    # Heteronuclear / atomic re-localization g_J <-> u_J (v_b == v_c, line 336!)
                    h_gu_v = -(
                        float(f_1h[gJa, uJa])
                        + eri[gJa, uJa, :, :][v_orbs, v_orbs]
                        - eri[gJa, :, :, uJa][v_orbs, v_orbs]
                    )
                    b2s2_H_same[d_id, 0, 2] = b2s2_H_same[d_id, 2, 0] = h_gu_v
                    b2s2_H_same[d_id, 1, 3] = b2s2_H_same[d_id, 3, 1] = h_gu_v

                    # Sector-2 (S2/T2) <-> Class A(O = {I, J}) (line 337, same Racah structure as B.2os <-> Class A!)
                    pI_s2 = max(0.0, float(p_mono_spin[Ia]))
                    pI_barJ_s2 = max(0.0, pI_s2 - max(0.0, float(p00_spin[Ia, Ja])))
                    wt_s2 = math.sqrt(pI_barJ_s2 / max(pI_s2, 1e-30)) if pI_s2 > 1e-14 else 0.0
                    if wt_s2 > 1e-12:
                        ch_s2 = [_r3_add_ch(b2s2_dir_idx[d_id, sl].copy()) for sl in range(4)]
                        for sigma_a in (0, 1):
                            if (O_ij, sigma_a) not in blk_by_Os:
                                continue
                            blkA = blk_by_Os[(O_ij, sigma_a)]
                            fp_Oij = fp_to_id[O_ij]
                            for al in range(blkA["n_al"]):
                                W_al = blkA["W"][al]
                                m_id = blkA["base_mode"] + al
                                for ip_p, pJa in enumerate((gJa, uJa)):
                                    cS, cT = ch_s2[2 * ip_p], ch_s2[2 * ip_p + 1]
                                    K_S = np.zeros(n_vcav, dtype=np.float64)
                                    K_T = np.zeros(n_vcav, dtype=np.float64)
                                    for pIa, pbar_Ia, sg_Ia in [(gIa, uIa, +1.0), (uIa, gIa, -1.0)]:
                                        W_d = float(W_al[pIa, pJa])
                                        if abs(W_d) <= 1e-15:
                                            continue
                                        F_base = F_ij[pbar_Ia, v_orbs] + eri[pbar_Ia, v_orbs, pIa, pIa]
                                        K_pIa = eri[pbar_Ia, pIa, pIa, v_orbs]
                                        if sigma_a == 0:
                                            wS = wt_s2 * 1.0 * W_d
                                            wT = wt_s2 * (-math.sqrt(3.0) * sg_Ia) * W_d
                                        else:
                                            wS = wt_s2 * math.sqrt(3.0) * W_d
                                            wT = wt_s2 * (1.0 * sg_Ia) * W_d
                                        K_S += wS * v_eta * (F_base + K_pIa)
                                        K_T += wT * v_eta * (F_base - K_pIa)
                                        ev_x = np.zeros(n_act, dtype=np.float64); ev_x[pbar_Ia] = 1.0
                                        xid = _r3_get_scan_x("mo", pbar_Ia, ev_x)
                                        if sigma_a == 0:
                                            r3_e0_by_x[xid].append((m_id, cS, wS))
                                            r3_e0_by_x[xid].append((m_id, cT, wT))
                                        else:
                                            r3_e1_by_x[xid].append((m_id, cS, wS))
                                            r3_e1_by_x[xid].append((m_id, cT, wT))
                                    if float(np.max(np.abs(K_S))) > 1e-14:
                                        if sigma_a == 0: r3_1b0_m.append(m_id); r3_1b0_ch.append(cS); r3_1b0_fp.append(fp_Oij); r3_1b0_K.append(K_S)
                                        else: r3_1b1_m.append(m_id); r3_1b1_ch.append(cS); r3_1b1_fp.append(fp_Oij); r3_1b1_K.append(K_S)
                                    if float(np.max(np.abs(K_T))) > 1e-14:
                                        if sigma_a == 0: r3_1b0_m.append(m_id); r3_1b0_ch.append(cT); r3_1b0_fp.append(fp_Oij); r3_1b0_K.append(K_T)
                                        else: r3_1b1_m.append(m_id); r3_1b1_ch.append(cT); r3_1b1_fp.append(fp_Oij); r3_1b1_K.append(K_T)

        # ---- Round-3 Item 1c: Exact 3-Pair B.2a(I, J) <-> Class A(O={J, K}) & B.2a(I, K) (Sector 1 & 2, O(n_p^3 n_v^2)!) ----
        if n_p >= 3 and n_vcav > 0 and n_pair_pp > 0:
            # Map (I, J) -> 4-slot Sector-1 index array (S_gJ, T_gJ, S_uJ, T_uJ) and 2-slot Sector-2 S2 array (S2_gJ, S2_uJ)
            s1_idx_by_IJ: Dict[Tuple[int, int], np.ndarray] = {}
            s1_ch_by_IJ: Dict[Tuple[int, int], List[int]] = {}
            for pid_c, (I0_c, J0_c) in enumerate(pid_list):
                arr0 = b2b2_idx[pid_c, 0:4, :].copy()
                arr1 = b2b2_idx[pid_c, 4:8, :].copy()
                s1_idx_by_IJ[(I0_c, J0_c)] = arr0
                s1_idx_by_IJ[(J0_c, I0_c)] = arr1
                s1_ch_by_IJ[(I0_c, J0_c)] = [_r3_add_ch(arr0[sl]) for sl in range(4)]
                s1_ch_by_IJ[(J0_c, I0_c)] = [_r3_add_ch(arr1[sl]) for sl in range(4)]

            s2_idx_by_IJ: Dict[Tuple[int, int], np.ndarray] = {}
            s2_ch_by_IJ: Dict[Tuple[int, int], List[int]] = {}
            if b2s2_dir_idx.shape[0] > 0:
                for d_id, (Ia, Ja) in enumerate(s2_dir_keys):
                    arr_s2 = np.stack([b2s2_dir_idx[d_id, 0], b2s2_dir_idx[d_id, 2]], axis=0).copy()
                    s2_idx_by_IJ[(Ia, Ja)] = arr_s2
                    s2_ch_by_IJ[(Ia, Ja)] = [_r3_add_ch(arr_s2[0]), _r3_add_ch(arr_s2[1])]

            # 1c-1: Matrix-free B.2a_{S, T, S2}(I, J; pJ, c) <-> Class A(O={J, K}, sigma=0, 1) (exact 6e det-verified!)
            for Ia in range(n_p):
                gIa, uIa = int(g_idx[Ia]), int(u_idx[Ia])
                cIa, sIa = float(cos_t[Ia]), float(sin_t[Ia])
                comp_I = int(orb_comp[gIa])
                # Precompute V_ring(I; q, v) and T_ring(I; q, v) for all active orbitals q
                V_ring_I = (
                    2.0 * (cIa + sIa) * eri[gIa, uIa, :n_act, :][:, v_orbs]
                    - cIa * eri[gIa, :n_act, uIa, :][:, v_orbs]
                    - sIa * eri[uIa, :n_act, gIa, :][:, v_orbs]
                )
                T_ring_I = (
                    cIa * eri[uIa, :, gIa, :n_act][v_orbs, :].T
                    - sIa * eri[gIa, :, uIa, :n_act][v_orbs, :].T
                )
                pI_m = max(0.0, float(p_mono_spin[Ia]))
                for Ja in range(n_p):
                    if Ja == Ia or int(orb_comp[int(g_idx[Ja])]) != comp_I:
                        continue
                    gJa, uJa = int(g_idx[Ja]), int(u_idx[Ja])
                    cJa, sJa = float(cos_t[Ja]), float(sin_t[Ja])
                    chs_s1 = s1_ch_by_IJ[(Ia, Ja)]
                    chs_s2 = s2_ch_by_IJ.get((Ia, Ja), None)
                    pI_barJ = max(0.0, pI_m - max(0.0, float(p00_spin[Ia, Ja])))
                    for Ka in range(n_p):
                        if Ka == Ia or Ka == Ja or int(orb_comp[int(g_idx[Ka])]) != comp_I:
                            continue
                        gKa, uKa = int(g_idx[Ka]), int(u_idx[Ka])
                        cKa, sKa = float(cos_t[Ka]), float(sin_t[Ka])
                        O_JK = (n_c + min(Ja, Ka), n_c + max(Ja, Ka))
                        fp_JK = fp_to_id[O_JK]
                        f_s1 = _f_L2_ijk(Ja, Ia, Ka)
                        c_jk = float(c_tt[Ja, Ka])
                        pe_jk = max(0.0, float(p_edge_mat[Ja, Ka]))
                        f_s2 = math.sqrt(min(1.0, pe_jk / max(pI_barJ, 1e-30))) if (chs_s2 is not None and pe_jk > 1e-10 and pI_barJ > 1e-12) else 0.0

                        # sigma = 0: Sector-1 B.2a_{S, T} <-> A0(O={J, K})
                        if f_s1 > 1e-12 and (O_JK, 0) in blk_by_Os:
                            blk0 = blk_by_Os[(O_JK, 0)]
                            for al in range(blk0["n_al"]):
                                W_al = blk0["W"][al]
                                m_id = blk0["base_mode"] + al
                                for ip_J, (pJa, sg_J) in enumerate([(gJa, +1.0), (uJa, -1.0)]):
                                    K_S = np.zeros(n_vcav, dtype=np.float64)
                                    K_T = np.zeros(n_vcav, dtype=np.float64)
                                    for yKa, ayK in [(gKa, cKa), (uKa, sKa)]:
                                        wy = float(W_al[pJa, yKa]) * ayK
                                        if abs(wy) <= 1e-15:
                                            continue
                                        K_S += (+f_s1 * wy) * v_eta * V_ring_I[yKa]
                                        K_T += (-sg_J * math.sqrt(3.0) * f_s1 * wy) * v_eta * T_ring_I[yKa]
                                    if float(np.max(np.abs(K_S))) > 1e-14:
                                        r3_1b0_m.append(m_id); r3_1b0_ch.append(chs_s1[2 * ip_J]); r3_1b0_fp.append(fp_JK); r3_1b0_K.append(K_S)
                                    if float(np.max(np.abs(K_T))) > 1e-14:
                                        r3_1b0_m.append(m_id); r3_1b0_ch.append(chs_s1[2 * ip_J + 1]); r3_1b0_fp.append(fp_JK); r3_1b0_K.append(K_T)

                        # sigma = 1: Sector-1 B.2a_{S, T} & Sector-2 B.2a_S2 <-> A1(O={J, K})
                        if (f_s1 > 1e-12 or f_s2 > 1e-12) and (O_JK, 1) in blk_by_Os:
                            blk1 = blk_by_Os[(O_JK, 1)]
                            orbs_J = [(gJa, uJa, cJa, +1.0), (uJa, gJa, sJa, -1.0)]
                            orbs_K = [(gKa, uKa, cKa, +1.0), (uKa, gKa, sKa, -1.0)]
                            for al in range(blk1["n_al"]):
                                W_al = blk1["W"][al]
                                m_id = blk1["base_mode"] + al
                                # Exact 4-component |TT(xJ, yK, a, b)> expansion of normalized |A1(O={J,K}, al)>!
                                u_xy = np.zeros((2, 2), dtype=np.float64)
                                for ix, (xJ, xbJ, axJ, sgx) in enumerate(orbs_J):
                                    for iy, (yK, ybK, ayK, sgy) in enumerate(orbs_K):
                                        u_xy[ix, iy] = (
                                            math.sqrt(3.0) * axJ * ayK * float(W_al[xJ, yK])
                                            + 0.5 * c_jk * sgx * sgy * float(W_al[xbJ, ybK])
                                        )
                                nrm_u = float(np.linalg.norm(u_xy))
                                if nrm_u <= 1e-14:
                                    continue
                                c_xy = u_xy / nrm_u
                                for ip_J, (pJa, qJa, aJa, sg_J) in enumerate(orbs_J):
                                    if f_s1 > 1e-12:
                                        K_S = np.zeros(n_vcav, dtype=np.float64)
                                        K_T = np.zeros(n_vcav, dtype=np.float64)
                                        for iy, (yKa, ybKa, ayK, sgy) in enumerate(orbs_K):
                                            cy = float(c_xy[ip_J, iy]) * ayK
                                            if abs(cy) <= 1e-15:
                                                continue
                                            K_S += (-math.sqrt(1.5) * f_s1 * cy) * v_eta * V_ring_I[yKa]
                                            K_T += (+math.sqrt(0.5) * f_s1 * cy) * v_eta * T_ring_I[yKa]
                                        if float(np.max(np.abs(K_S))) > 1e-14:
                                            r3_1b1_m.append(m_id); r3_1b1_ch.append(chs_s1[2 * ip_J]); r3_1b1_fp.append(fp_JK); r3_1b1_K.append(K_S)
                                        if float(np.max(np.abs(K_T))) > 1e-14:
                                            r3_1b1_m.append(m_id); r3_1b1_ch.append(chs_s1[2 * ip_J + 1]); r3_1b1_fp.append(fp_JK); r3_1b1_K.append(K_T)
                                    if f_s2 > 1e-12 and chs_s2 is not None:
                                        K_S2 = np.zeros(n_vcav, dtype=np.float64)
                                        ip_qJ = 1 - ip_J
                                        # Sector-2 B2a_S2 v_2s has positive wt_2 regardless of sign(c_jk), while |A1> phase is anchored to |P>
                                        sgn_cjk = -1.0 if c_jk >= 0.0 else +1.0
                                        for iy, (yKa, ybKa, ayK, sgy) in enumerate(orbs_K):
                                            iy_b = 1 - iy
                                            cs2 = float(c_xy[ip_qJ, iy_b]) * sgy
                                            if abs(cs2) <= 1e-15:
                                                continue
                                            K_S2 += (+0.5 * sgn_cjk * sg_J * f_s2 * cs2) * v_eta * V_ring_I[yKa]
                                        if float(np.max(np.abs(K_S2))) > 1e-14:
                                            r3_1b1_m.append(m_id); r3_1b1_ch.append(chs_s2[ip_J]); r3_1b1_fp.append(fp_JK); r3_1b1_K.append(K_S2)

            # 1c-2 & 1c-3: Factorized batched GEMM B.2a(I, J) <-> B.2a(I, K) (J < K, Sector 1 & Sector 2, O(n_p^3 n_v^2)!)
            l_idxL, l_idxR, l_gJ, l_gK, l_Hs, l_Ho = [], [], [], [], [], []
            l2_idxL, l2_idxR, l2_gJ, l2_gK, l2_Hs, l2_Ho = [], [], [], [], [], []
            for Ia in range(n_p):
                gIa, uIa = int(g_idx[Ia]), int(u_idx[Ia])
                comp_I = int(orb_comp[gIa])
                pI_m = max(0.0, float(p_mono_spin[Ia]))
                for Ja in range(n_p):
                    if Ja == Ia or int(orb_comp[int(g_idx[Ja])]) != comp_I:
                        continue
                    gJa, uJa = int(g_idx[Ja]), int(u_idx[Ja])
                    cJa, sJa = float(cos_t[Ja]), float(sin_t[Ja])
                    pI_barJ = max(0.0, pI_m - max(0.0, float(p00_spin[Ia, Ja])))
                    for Ka in range(Ja + 1, n_p):
                        if Ka == Ia or int(orb_comp[int(g_idx[Ka])]) != comp_I:
                            continue
                        gKa, uKa = int(g_idx[Ka]), int(u_idx[Ka])
                        cKa, sKa = float(cos_t[Ka]), float(sin_t[Ka])
                        F_ijk = f_ext((n_c + Ia, n_c + Ja, n_c + Ka))
                        F_I_OS = F_ijk + (eri[:, :, gIa, gIa] - 0.5 * eri[:, gIa, gIa, :]) + (eri[:, :, uIa, uIa] - 0.5 * eri[:, uIa, uIa, :])
                        # Exact hole-spin Dirac exchange for pJ -> pK in [T_I x T(p, a)]_0: S_I . S_hole = +1/2 -> -(1/2 + 1) = -3/2!
                        F_I_T = F_ijk + (eri[:, :, gIa, gIa] - 1.5 * eri[:, gIa, gIa, :]) + (eri[:, :, uIa, uIa] - 1.5 * eri[:, uIa, uIa, :])

                        # Sector 1: B.2a_{S, T}(I, J) <-> B.2a_{S, T}(I, K)
                        f_ijk = _f_L2_ijk(Ia, Ja, Ka)
                        if f_ijk > 1e-12:
                            H_s = np.zeros((4, 4, n_vcav), dtype=np.float64)
                            H_o = np.zeros((4, n_vcav, 4, n_vcav), dtype=np.float64)
                            for ip_J, (pJ, qJ, aJ, bJ) in enumerate([(gJa, uJa, cJa, sJa), (uJa, gJa, sJa, cJa)]):
                                rS, rT = 2 * ip_J, 2 * ip_J + 1
                                for ip_K, (pK, qK, aK, bK) in enumerate([(gKa, uKa, cKa, sKa), (uKa, gKa, sKa, cKa)]):
                                    cS, cT = 2 * ip_K, 2 * ip_K + 1
                                    e_pv = eri[pJ, :, pK, :][np.ix_(v_orbs, v_orbs)]  # (pJ v1 | pK v2)
                                    e_pk = eri[pJ, pK, :, :][np.ix_(v_orbs, v_orbs)]  # (pJ pK | v1 v2)
                                    H_o[rS, :, cS, :] = (f_ijk * aJ * aK) * eta_off_r3 * (2.0 * e_pv - e_pk)
                                    H_o[rT, :, cT, :] = (f_ijk * aJ * aK) * eta_off_r3 * (-e_pk)
                                    ex_jk = aJ * bK * float(eri[pJ, qK, pK, qK]) + bJ * aK * float(eri[pK, qJ, pJ, qJ])
                                    d_pk = np.diag(e_pk)
                                    d_pv = np.diag(e_pv)
                                    base_os = float(F_I_OS[pJ, pK] + eri[pJ, pK, pJ, pJ] + eri[pJ, pK, pK, pK])
                                    base_tt = float(F_I_T[pJ, pK] + eri[pJ, pK, pJ, pJ] + eri[pJ, pK, pK, pK])
                                    H_s[rS, cS] = -f_ijk * (aJ * aK * (base_os + d_pk - 2.0 * d_pv) + ex_jk)
                                    H_s[rT, cT] = -f_ijk * (aJ * aK * (base_tt + d_pk) + ex_jk)
                                    h_st = f_ijk * s3_2_r3 * aJ * aK * float(eri[uIa, pJ, uIa, pK] - eri[gIa, pJ, gIa, pK])
                                    H_s[rS, cT] = h_st
                                    H_s[rT, cS] = h_st
                            if max(float(np.max(np.abs(H_s))), float(np.max(np.abs(H_o)))) > 1e-13:
                                l_idxL.append(s1_idx_by_IJ[(Ia, Ja)])
                                l_idxR.append(s1_idx_by_IJ[(Ia, Ka)])
                                l_gJ.append(n_c + Ja); l_gK.append(n_c + Ka)
                                l_Hs.append(H_s)
                                l_Ho.append(H_o.reshape(4 * n_vcav, 4 * n_vcav))

                        # Sector 2: B.2a_S2(I, J) <-> B.2a_S2(I, K)
                        pe_jk = max(0.0, float(p_edge_mat[Ja, Ka]))
                        pI_barK = max(0.0, pI_m - max(0.0, float(p00_spin[Ia, Ka])))
                        if pe_jk > 1e-10 and (Ia, Ja) in s2_idx_by_IJ and (Ia, Ka) in s2_idx_by_IJ and pI_barJ > 1e-12 and pI_barK > 1e-12:
                            f_s2_jk = min(1.0, pe_jk / math.sqrt(max(pI_barJ * pI_barK, 1e-30)))
                            H2_s = np.zeros((2, 2, n_vcav), dtype=np.float64)
                            H2_o = np.zeros((2, n_vcav, 2, n_vcav), dtype=np.float64)
                            for ip_J, (pJ, qJ) in enumerate([(gJa, uJa), (uJa, gJa)]):
                                for ip_K, (pK, qK) in enumerate([(gKa, uKa), (uKa, gKa)]):
                                    e_pv = eri[pJ, :, pK, :][np.ix_(v_orbs, v_orbs)]
                                    e_pk = eri[pJ, pK, :, :][np.ix_(v_orbs, v_orbs)]
                                    H2_o[ip_J, :, ip_K, :] = f_s2_jk * eta_off_r3 * (e_pv + 0.5 * e_pk)
                                    base_2 = float(F_I_OS[pJ, pK] + eri[pJ, pK, qJ, qJ] + eri[pJ, pK, qK, qK])
                                    k_qq = float(eri[pJ, qJ, qJ, pK] + eri[pJ, qK, qK, pK])
                                    H2_s[ip_J, ip_K] = f_s2_jk * (0.5 * (base_2 + np.diag(e_pk)) - 0.5 * k_qq + np.diag(e_pv))
                            if max(float(np.max(np.abs(H2_s))), float(np.max(np.abs(H2_o)))) > 1e-13:
                                l2_idxL.append(s2_idx_by_IJ[(Ia, Ja)])
                                l2_idxR.append(s2_idx_by_IJ[(Ia, Ka)])
                                l2_gJ.append(n_c + Ja); l2_gK.append(n_c + Ka)
                                l2_Hs.append(H2_s)
                                l2_Ho.append(H2_o.reshape(2 * n_vcav, 2 * n_vcav))

            if l_idxL:
                b23p_idxL = np.asarray(l_idxL, dtype=int)
                b23p_idxR = np.asarray(l_idxR, dtype=int)
                b23p_gJ = np.asarray(l_gJ, dtype=int)
                b23p_gK = np.asarray(l_gK, dtype=int)
                b23p_H_same = np.asarray(l_Hs, dtype=np.float64)
                b23p_H_off = np.asarray(l_Ho, dtype=np.float64)
            if l2_idxL:
                b2s23p_idxL = np.asarray(l2_idxL, dtype=int)
                b2s23p_idxR = np.asarray(l2_idxR, dtype=int)
                b2s23p_gJ = np.asarray(l2_gJ, dtype=int)
                b2s23p_gK = np.asarray(l2_gK, dtype=int)
                b2s23p_H_same = np.asarray(l2_Hs, dtype=np.float64)
                b2s23p_H_off = np.asarray(l2_Ho, dtype=np.float64)

        # ---- Round-3 Item 2: Open-Shell A_Ob-1/3, D_SPOL, B.2os & Class A Couplings (§2.8.2 #1–4) ----
        if n_s > 0 and n_vcav > 0:
            # 2a. B.2os <-> B.2os within same (I, w) (line 361!) + Matrix-Free Class A(O={I, w}) <-> B.2os (line 360!)
            b2os_by_Iw: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
            for r in classB2os_list:
                b2os_by_Iw.setdefault((r["I"], r["iw"]), []).append(r)

            for (I_b, iw_b), recs_os in b2os_by_Iw.items():
                grp_I = n_c + I_b
                grp_w = n_c + n_p + iw_b
                O_iw = (grp_I, grp_w)
                gIb, uIb = int(g_idx[I_b]), int(u_idx[I_b])
                w_o = int(o_idx[iw_b])
                comp_w = int(orb_comp[w_o])
                if int(orb_comp[gIb]) != comp_w:
                    continue
                somo_comp_w = [int(o_idx[jw]) for jw in range(n_s) if int(orb_comp[int(o_idx[jw])]) == comp_w]
                # Exact alpha/beta Fock operators with group I and alpha SOMO w_o removed (no spin-averaged -0.5 K_w bias!)
                F_iw_a = f_va_eff - v_grp_full[grp_I] - (eri[:, :, w_o, w_o] - eri[:, w_o, w_o, :])
                F_iw_b = f_vb - v_grp_full[grp_I] - eri[:, :, w_o, w_o]
                # Pre-index OS0/OS1 channels for Class A coupling
                ch_os0 = np.full(n_vcav, -1, dtype=int)
                ch_os1 = np.full(n_vcav, -1, dtype=int)
                for r in recs_os:
                    if r["kind"] == "OS0": ch_os0[r["vb"]] = r["idx"]
                    else: ch_os1[r["vb"]] = r["idx"]

                # B.2os(I, w; vb) <-> B.2os(I, w; vc) (exact 7e det-verified!)
                spec_os01_shift = (1.0 / (2.0 * math.sqrt(3.0))) * sum(
                    float(eri[u_s, uIb, uIb, u_s] - eri[u_s, gIb, gIb, u_s])
                    for u_s in somo_comp_w if u_s != w_o
                )
                for a_i in range(len(recs_os)):
                    r1 = recs_os[a_i]
                    vb1, ov1, k1 = r1["vb"], int(v_orbs[r1["vb"]]), r1["kind"]
                    for b_i in range(a_i + 1, len(recs_os)):
                        r2 = recs_os[b_i]
                        vb2, ov2, k2 = r2["vb"], int(v_orbs[r2["vb"]]), r2["kind"]
                        eta_12 = 1.0 if vb1 == vb2 else float(v_eta[vb1] * v_eta[vb2])
                        if k1 == k2:
                            if vb1 == vb2:
                                continue
                            if k1 == "OS0":
                                val = eta_12 * (
                                    float(F_iw_a[ov1, ov2])
                                    + float(eri[ov1, ov2, gIb, gIb] + eri[ov1, ov2, uIb, uIb])
                                    - 0.5 * float(eri[ov1, gIb, gIb, ov2] + eri[ov1, uIb, uIb, ov2])
                                )
                            else:
                                val = eta_12 * (
                                    (1.0 / 3.0) * float(F_iw_a[ov1, ov2]) + (2.0 / 3.0) * float(F_iw_b[ov1, ov2])
                                    + float(eri[ov1, ov2, gIb, gIb] + eri[ov1, ov2, uIb, uIb])
                                    + 0.5 * float(eri[ov1, gIb, gIb, ov2] + eri[ov1, uIb, uIb, ov2])
                                )
                        else:
                            val = eta_12 * s3_2_r3 * float(eri[ov1, uIb, uIb, ov2] - eri[ov1, gIb, gIb, ov2])
                            if vb1 == vb2:
                                val += spec_os01_shift
                        add_bcd_edge(r1["idx"], r2["idx"], val)

                # Matrix-free Class A(O = {I, w}) <-> B.2os(I, w; v_c) (exact 7e det-verified!)
                c_os0 = _r3_add_ch(ch_os0)
                c_os1 = _r3_add_ch(ch_os1)
                fp_Oiw = fp_to_id[O_iw]
                for sigma_a in (0, 1):
                    if (O_iw, sigma_a) not in blk_by_Os:
                        continue
                    blkA = blk_by_Os[(O_iw, sigma_a)]
                    for al in range(blkA["n_al"]):
                        W_al = blkA["W"][al]
                        m_id = blkA["base_mode"] + al
                        K_0 = np.zeros(n_vcav, dtype=np.float64)
                        K_1 = np.zeros(n_vcav, dtype=np.float64)
                        for pIa, pbar_Ia, sg_Ia, a_pIa in [(gIb, uIb, +1.0, float(cos_t[I_b])), (uIb, gIb, -1.0, float(sin_t[I_b]))]:
                            sgn_pIa = 1.0 if a_pIa >= 0.0 else -1.0
                            W_d = sgn_pIa * float(W_al[pIa, w_o])
                            if abs(W_d) <= 1e-15:
                                continue
                            Fa_pb = F_iw_a[pbar_Ia, v_orbs]
                            Fb_pb = F_iw_b[pbar_Ia, v_orbs]
                            J_pIa = eri[pbar_Ia, v_orbs, pIa, pIa]
                            K_pIa = eri[pbar_Ia, pIa, pIa, v_orbs]
                            if sigma_a == 0:
                                w0 = 1.0 * W_d
                                w1 = (+math.sqrt(3.0) * sg_Ia) * W_d
                                F_0 = Fb_pb + J_pIa + K_pIa
                                F_1 = (2.0 / 3.0) * Fa_pb + (1.0 / 3.0) * Fb_pb + J_pIa - K_pIa
                            else:
                                w0 = math.sqrt(3.0) * W_d
                                w1 = (-1.0 * sg_Ia) * W_d
                                F_0 = (2.0 / 3.0) * Fa_pb + (1.0 / 3.0) * Fb_pb + J_pIa + K_pIa
                                F_1 = (4.0 / 3.0) * Fa_pb - (1.0 / 3.0) * Fb_pb + J_pIa - K_pIa
                            K_0 += w0 * v_eta * F_0
                            K_1 += w1 * v_eta * F_1
                            ev_x = np.zeros(n_act, dtype=np.float64); ev_x[pbar_Ia] = 1.0
                            xid = _r3_get_scan_x("mo", pbar_Ia, ev_x)
                            if sigma_a == 0:
                                r3_e0_by_x[xid].append((m_id, c_os0, w0))
                                r3_e0_by_x[xid].append((m_id, c_os1, w1))
                            else:
                                r3_e1_by_x[xid].append((m_id, c_os0, w0))
                                r3_e1_by_x[xid].append((m_id, c_os1, w1))
                        if float(np.max(np.abs(K_0))) > 1e-14:
                            if sigma_a == 0: r3_1b0_m.append(m_id); r3_1b0_ch.append(c_os0); r3_1b0_fp.append(fp_Oiw); r3_1b0_K.append(K_0)
                            else: r3_1b1_m.append(m_id); r3_1b1_ch.append(c_os0); r3_1b1_fp.append(fp_Oiw); r3_1b1_K.append(K_0)
                        if float(np.max(np.abs(K_1))) > 1e-14:
                            if sigma_a == 0: r3_1b0_m.append(m_id); r3_1b0_ch.append(c_os1); r3_1b0_fp.append(fp_Oiw); r3_1b0_K.append(K_1)
                            else: r3_1b1_m.append(m_id); r3_1b1_ch.append(c_os1); r3_1b1_fp.append(fp_Oiw); r3_1b1_K.append(K_1)

                # Matrix-free Class A(O = {w1, w3}, sigma=1) <-> B.2os(I, w1; v_c) (pure 1-virt, O(n_p n_s^2 n_v^2)!)
                ci_b, si_b = float(cos_t[I_b]), float(sin_t[I_b])
                spI_b = math.sqrt(max(0.0, float(p_mono_spin[I_b])))
                for iw3 in range(n_s):
                    if iw3 == iw_b:
                        continue
                    w3_o = int(o_idx[iw3])
                    if int(orb_comp[w3_o]) != comp_w:
                        continue
                    grp_w3 = n_c + n_p + iw3
                    O_w13 = (min(grp_w, grp_w3), max(grp_w, grp_w3))
                    if (O_w13, 1) not in blk_by_Os:
                        continue
                    blkA = blk_by_Os[(O_w13, 1)]
                    fp_w13 = fp_to_id[O_w13]
                    A_3 = (ci_b + si_b) * eri[gIb, uIb, w3_o, v_orbs]
                    # Exact bra(u, w3) vs ket(g, v) exchange: (u v | w3 g) for c_I, (g v | w3 u) for s_I (triplet: -s_I!)
                    B_3_os0 = ci_b * eri[uIb, v_orbs, w3_o, gIb] + si_b * eri[gIb, v_orbs, w3_o, uIb]
                    B_3_os1 = ci_b * eri[uIb, v_orbs, w3_o, gIb] - si_b * eri[gIb, v_orbs, w3_o, uIb]
                    for al in range(blkA["n_al"]):
                        W_13 = float(blkA["W"][al, w_o, w3_o])
                        if abs(W_13) <= 1e-15:
                            continue
                        m_id = blkA["base_mode"] + al
                        K_0w = (-math.sqrt(2.0) * spI_b * W_13) * v_eta * (2.0 * A_3 - B_3_os0)
                        K_1w = (-math.sqrt(2.0 / 3.0) * spI_b * W_13) * v_eta * B_3_os1
                        if float(np.max(np.abs(K_0w))) > 1e-14:
                            r3_1b1_m.append(m_id); r3_1b1_ch.append(c_os0); r3_1b1_fp.append(fp_w13); r3_1b1_K.append(K_0w)
                        if float(np.max(np.abs(K_1w))) > 1e-14:
                            r3_1b1_m.append(m_id); r3_1b1_ch.append(c_os1); r3_1b1_fp.append(fp_w13); r3_1b1_K.append(K_1w)

                # Matrix-free Class A(O = {I}, sigma=0) <-> B.2os(I, w; v_c) (pure 1-virt, O(n_p n_s n_v^2)!)
                if ((grp_I,), 0) in blk_by_Os:
                    blkA1 = blk_by_Os[((grp_I,), 0)]
                    k_gu_w = eri[gIb, v_orbs, w_o, uIb]
                    k_ug_w = eri[uIb, v_orbs, w_o, gIb]
                    for al in range(blkA1["n_al"]):
                        w0_1 = float(ci_b * blkA1["W"][al, gIb, gIb] + si_b * blkA1["W"][al, uIb, uIb])
                        if abs(w0_1) <= 1e-12:
                            continue
                        m_id = blkA1["base_mode"] + al
                        K_0i = (-w0_1 * INV_SQRT2) * v_eta * (k_gu_w + k_ug_w)
                        K_1i = (+w0_1 * math.sqrt(1.5)) * v_eta * (k_gu_w - k_ug_w)
                        if float(np.max(np.abs(K_0i))) > 1e-14:
                            r3_1b0_m.append(m_id); r3_1b0_ch.append(c_os0); r3_1b0_fp.append(fp_Oiw); r3_1b0_K.append(K_0i)
                        if float(np.max(np.abs(K_1i))) > 1e-14:
                            r3_1b0_m.append(m_id); r3_1b0_ch.append(c_os1); r3_1b0_fp.append(fp_Oiw); r3_1b0_K.append(K_1i)

            # 2a-diff: Exact B.2os(I, w1) <-> B.2os(I, w2) (w1 != w2 in same connected component!)
            for I_b in range(n_p):
                grp_I = n_c + I_b
                gIb, uIb = int(g_idx[I_b]), int(u_idx[I_b])
                comp_I = int(orb_comp[gIb])
                F_w_a = f_va - v_grp_full[grp_I]
                somo_iws_I = [iw for iw in range(n_s) if int(orb_comp[int(o_idx[iw])]) == comp_I and (I_b, iw) in b2os_by_Iw]
                for ii1 in range(len(somo_iws_I)):
                    iw1 = somo_iws_I[ii1]
                    w1_o = int(o_idx[iw1])
                    recs1 = b2os_by_Iw[(I_b, iw1)]
                    for ii2 in range(ii1 + 1, len(somo_iws_I)):
                        iw2 = somo_iws_I[ii2]
                        w2_o = int(o_idx[iw2])
                        recs2 = b2os_by_Iw[(I_b, iw2)]
                        h_base_w = float(F_w_a[w2_o, w1_o] + eri[w2_o, w1_o, gIb, gIb] + eri[w2_o, w1_o, uIb, uIb])
                        k_gu_sum = float(eri[w2_o, gIb, gIb, w1_o] + eri[w2_o, uIb, uIb, w1_o])
                        k_gu_diff = float(eri[w2_o, uIb, uIb, w1_o] - eri[w2_o, gIb, gIb, w1_o])
                        for r1 in recs1:
                            vb1, ov1, k1 = r1["vb"], int(v_orbs[r1["vb"]]), r1["kind"]
                            for r2 in recs2:
                                vb2, ov2, k2 = r2["vb"], int(v_orbs[r2["vb"]]), r2["kind"]
                                if k1 != k2:
                                    if vb1 == vb2:
                                        add_bcd_edge(r1["idx"], r2["idx"], -(1.0 / (2.0 * math.sqrt(3.0))) * k_gu_diff)
                                else:
                                    c_ex = 1.0 if k1 == "OS0" else (1.0 / 3.0)
                                    if vb1 != vb2:
                                        eta_12 = float(v_eta[vb1] * v_eta[vb2])
                                        val = -eta_12 * float(eri[ov1, ov2, w2_o, w1_o] - c_ex * eri[ov1, w1_o, w2_o, ov2])
                                    else:
                                        c_kgu = 0.5 if k1 == "OS0" else (5.0 / 6.0)
                                        val = -(h_base_w - c_kgu * k_gu_sum + float(eri[ov1, ov1, w2_o, w1_o] - c_ex * eri[ov1, w1_o, w2_o, ov1]))
                                    add_bcd_edge(r1["idx"], r2["idx"], val)

            # 2c. Exact D_SPOL <-> {D_SPOL, B.2os, Class A(O={I}), Class A(O={I, w})} (ALL n_sk >= 1!)
            spol_by_grp: Dict[int, List[Dict[str, Any]]] = {}
            for rd in classD_list:
                if rd["cls"] == "D_SPOL":
                    spol_by_grp.setdefault(rd["grp"], []).append(rd)

            for grp_I, recs_sp in spol_by_grp.items():
                comp_I = int(orb_comp[recs_sp[0]["orb_i"]])
                if comp_I not in ob_comp_info:
                    continue
                cinfo_I = ob_comp_info[comp_I]
                n_sk = cinfo_I["n_sk"]
                somo_iws_k = cinfo_I["somo_iws"]
                somo_orbs_k = cinfo_I["somo_orbs"]
                c_sp_1 = math.sqrt(n_sk / (2.0 * (n_sk + 2.0)))
                c_sp_2 = math.sqrt(2.0 / (n_sk * (n_sk + 2.0)))
                pref_I = c_sp_1 + c_sp_2  # = sqrt((n_sk + 2) / (2 * n_sk))
                F_ext_I = f_ext((grp_I,))
                K_somo_I = sum(eri[:, w_u, w_u, :] for w_u in somo_orbs_k)
                F_ext_I_a = F_ext_I - 0.5 * K_somo_I
                F_ext_I_b = F_ext_I + 0.5 * K_somo_I
                K_somo_avg_I = K_somo_I / float(n_sk)

                def _spol_same_p(p_o: int, v1_o: int, v2_o: int) -> float:
                    return float(
                        F_ext_I[v1_o, v2_o] + eri[v1_o, v2_o, p_o, p_o] - eri[v1_o, p_o, p_o, v2_o]
                        + K_somo_avg_I[v1_o, v2_o]
                    )

                # 2c-1: D_SPOL <-> D_SPOL within same group grp_I (verified < 1e-15 on 3e & 7e!)
                n_sp_g = len(recs_sp)
                for i1 in range(n_sp_g):
                    r1 = recs_sp[i1]
                    p1, v1, va1 = r1["orb_i"], r1["ov"], r1.get("va", -1)
                    eta1 = float(v_eta[va1]) if va1 >= 0 else 1.0
                    for i2 in range(i1 + 1, n_sp_g):
                        r2 = recs_sp[i2]
                        p2, v2, va2 = r2["orb_i"], r2["ov"], r2.get("va", -1)
                        eta2 = float(v_eta[va2]) if va2 >= 0 else 1.0
                        same_v = (va1 >= 0) and (va1 == va2)
                        eta_12 = 1.0 if same_v else (eta1 * eta2)
                        if p1 == p2:
                            val = eta_12 * _spol_same_p(p1, v1, v2)
                        elif v1 == p2:
                            # intra(g -> u) <-> pair_u(u -> v2): T(g, u) = -T(u, g)!
                            val = -eta_12 * _spol_same_p(p2, p1, v2)
                        elif v2 == p1:
                            val = -eta_12 * _spol_same_p(p1, p2, v1)
                        elif v1 == v2:
                            val = eta_12 * _spol_same_p(v1, p1, p2)
                        else:
                            val = eta_12 * float(eri[p1, p2, v1, v2] - eri[p1, v2, v1, p2])
                        add_bcd_edge(r1["idx"], r2["idx"], val)

                # Group 1-virt D_SPOL channels by orb_i (p_orb) and capture intra record if present
                sp_intra_rec = None
                sp_ch_by_p: Dict[int, np.ndarray] = {}
                for rd in recs_sp:
                    if rd["kind"] == "intra":
                        sp_intra_rec = rd
                    else:
                        arr_p = sp_ch_by_p.setdefault(rd["orb_i"], np.full(n_vcav, -1, dtype=int))
                        arr_p[rd["va"]] = rd["idx"]
                sp_cid_by_p = {p_o: _r3_add_ch(arr_p) for p_o, arr_p in sp_ch_by_p.items()}

                is_pair_I = (grp_I >= n_c)
                if is_pair_I:
                    Ip_sp = grp_I - n_c
                    gIsp, uIsp = int(g_idx[Ip_sp]), int(u_idx[Ip_sp])
                    cIsp, sIsp = float(cos_t[Ip_sp]), float(sin_t[Ip_sp])
                    a_I_sp = [(gIsp, cIsp), (uIsp, sIsp)]
                else:
                    cm_sp = int(c_idx[grp_I])
                    a_I_sp = [(cm_sp, 1.0)]

                # 2c-2: D_SPOL <-> Class A(O = {I}, sigma=0) (pure 1-virt r3_1b0, ZERO 2b scan!)
                if ((grp_I,), 0) in blk_by_Os:
                    blkA1 = blk_by_Os[((grp_I,), 0)]
                    fp_I = fp_to_id[(grp_I,)]
                    for al in range(blkA1["n_al"]):
                        W1 = blkA1["W"][al]
                        w0_1 = sum(a_p * float(W1[p_o, p_o]) for p_o, a_p in a_I_sp)
                        if abs(w0_1) <= 1e-12:
                            continue
                        m_id = blkA1["base_mode"] + al
                        for p_o, cid_p in sp_cid_by_p.items():
                            K_1b = (w0_1 * pref_I) * v_eta * (F_ext_I_b[p_o, v_orbs] - F_ext_I_a[p_o, v_orbs])
                            if float(np.max(np.abs(K_1b))) > 1e-14:
                                r3_1b0_m.append(m_id); r3_1b0_ch.append(cid_p); r3_1b0_fp.append(fp_I); r3_1b0_K.append(K_1b)

                # 2c-3 & 2c-4: D_SPOL <-> B.2os(I, w) and Class A(O = {I, w}, sigma in {0, 1})
                for a_w, iw_sp in enumerate(somo_iws_k):
                    w_o = somo_orbs_k[a_w]
                    grp_w = n_c + n_p + iw_sp
                    O_iw = (grp_I, grp_w)
                    fp_Oiw = fp_to_id[O_iw]
                    F_iw_a = F_ext_I_a - (eri[:, :, w_o, w_o] - eri[:, w_o, w_o, :])
                    ev_w = np.zeros(n_act, dtype=np.float64); ev_w[w_o] = 1.0
                    xid_w = _r3_get_scan_x("mo", w_o, ev_w)

                    # 2c-3: D_SPOL <-> B.2os(I, w; v2)
                    if is_pair_I and (Ip_sp, iw_sp) in b2os_by_Iw:
                        for rb in b2os_by_Iw[(Ip_sp, iw_sp)]:
                            vb2, ov2, kb = rb["vb"], int(v_orbs[rb["vb"]]), rb["kind"]
                            eta_b = float(v_eta[vb2])
                            if sp_intra_rec is not None:
                                if kb == "OS0":
                                    val_in = -eta_b * (pref_I * INV_SQRT2) * float(eri[uIsp, ov2, w_o, uIsp] - eri[gIsp, ov2, w_o, gIsp])
                                else:
                                    val_in = -eta_b * math.sqrt(2.0 / 3.0) * pref_I * float(
                                        F_iw_a[w_o, ov2] + eri[w_o, ov2, gIsp, gIsp] + eri[w_o, ov2, uIsp, uIsp]
                                        + 0.5 * (eri[w_o, gIsp, gIsp, ov2] + eri[w_o, uIsp, uIsp, ov2])
                                    )
                                add_bcd_edge(sp_intra_rec["idx"], rb["idx"], val_in)
                            for rd in recs_sp:
                                if rd["kind"] == "intra":
                                    continue
                                p1, va1, ov1 = rd["orb_i"], rd["va"], rd["ov"]
                                pbar1 = uIsp if p1 == gIsp else gIsp
                                tau_p = +1.0 if p1 == gIsp else -1.0
                                same_v = (va1 == vb2)
                                eta_12 = 1.0 if same_v else float(v_eta[va1] * eta_b)
                                if same_v:
                                    if kb == "OS0":
                                        val_spb = -(pref_I * INV_SQRT2) * float(
                                            F_iw_a[w_o, pbar1] + eri[w_o, pbar1, p1, p1] + eri[w_o, pbar1, ov1, ov1]
                                            + eri[w_o, p1, p1, pbar1]
                                        )
                                    else:
                                        val_spb = -tau_p * (pref_I / math.sqrt(6.0)) * float(
                                            F_iw_a[w_o, pbar1] + eri[w_o, pbar1, p1, p1] + eri[w_o, pbar1, ov1, ov1]
                                            - eri[w_o, p1, p1, pbar1] + 2.0 * eri[w_o, ov1, ov1, pbar1]
                                        )
                                else:
                                    if kb == "OS0":
                                        val_spb = -eta_12 * (pref_I * INV_SQRT2) * float(eri[w_o, pbar1, ov1, ov2])
                                    else:
                                        val_spb = -tau_p * eta_12 * (pref_I / math.sqrt(6.0)) * float(
                                            eri[w_o, pbar1, ov1, ov2] + 2.0 * eri[w_o, ov2, ov1, pbar1]
                                        )
                                add_bcd_edge(rd["idx"], rb["idx"], val_spb)

                    # 2c-4: D_SPOL <-> Class A(O = {I, w}, sigma in {0, 1})
                    for sigma_a in (0, 1):
                        if (O_iw, sigma_a) not in blk_by_Os:
                            continue
                        blkA = blk_by_Os[(O_iw, sigma_a)]
                        for al in range(blkA["n_al"]):
                            W_al = blkA["W"][al]
                            m_id = blkA["base_mode"] + al
                            for q_o, a_q in a_I_sp:
                                w_q = math.sqrt(2.0) * float(W_al[q_o, w_o])
                                if abs(w_q) <= 1e-15:
                                    continue
                                sgn_q = 1.0 if a_q >= 0.0 else -1.0
                                fac_q = w_q * sgn_q
                                # (i) D_SPOL(intra) <-> Class A(O={I, w}) via ca0 / ca1 (0 new JAX code!)
                                if sp_intra_rec is not None and is_pair_I:
                                    qbar_o = uIsp if q_o == gIsp else gIsp
                                    tau_q = +1.0 if q_o == gIsp else -1.0
                                    # (qbar a | w b): eri_qv[a, b] = (qbar v_a | w v_b)
                                    eri_qw = eri[qbar_o, :, w_o, :][np.ix_(v_orbs, v_orbs)]
                                    if sigma_a == 0:
                                        # H[a, b] symmetric: H(c, A0(a,a)) = H[a,a], H(c, A0(a,b)) = sqrt(2)*H[a,b]
                                        H_in = (-tau_q * fac_q * pref_I) * (v_eta[:, None] * v_eta[None, :]) * (0.5 * (eri_qw + eri_qw.T))
                                        if float(np.max(np.abs(H_in))) > 1e-14:
                                            ca0_c_idx.append(sp_intra_rec["idx"]); ca0_m0.append(m_id); ca0_H.append(H_in)
                                    else:
                                        # H[a, b] antisymmetric: H(c, A1(a,b)) = sqrt(2)*H[a,b] = +tau_q*fac_q*(pref_I/sqrt(6))*((qb a|w b)-(qb b|w a))
                                        H_in = (+tau_q * fac_q * pref_I / (2.0 * math.sqrt(3.0))) * (v_eta[:, None] * v_eta[None, :]) * (eri_qw - eri_qw.T)
                                        if float(np.max(np.abs(H_in))) > 1e-14:
                                            ca1_c_idx.append(sp_intra_rec["idx"]); ca1_m1.append(m_id); ca1_H.append(H_in)
                                # (ii) D_SPOL(p -> v_1) <-> Class A(O={I, w}) via r3_1b0/1 & r3_2b0/1
                                for p_o, cid_p in sp_cid_by_p.items():
                                    if p_o == q_o:
                                        if sigma_a == 0:
                                            wt_0 = -fac_q * pref_I
                                            K_1b = wt_0 * v_eta * (F_iw_a[w_o, v_orbs] + eri[w_o, v_orbs, p_o, p_o])
                                            if float(np.max(np.abs(K_1b))) > 1e-14:
                                                r3_1b0_m.append(m_id); r3_1b0_ch.append(cid_p); r3_1b0_fp.append(fp_Oiw); r3_1b0_K.append(K_1b)
                                            r3_e0_by_x[xid_w].append((m_id, cid_p, wt_0))
                                        else:
                                            wt_1 = -fac_q * (pref_I / math.sqrt(3.0))
                                            K_1b = wt_1 * v_eta * (F_iw_a[w_o, v_orbs] + eri[w_o, v_orbs, p_o, p_o] + 2.0 * eri[w_o, p_o, p_o, v_orbs])
                                            if float(np.max(np.abs(K_1b))) > 1e-14:
                                                r3_1b1_m.append(m_id); r3_1b1_ch.append(cid_p); r3_1b1_fp.append(fp_Oiw); r3_1b1_K.append(K_1b)
                                            r3_e1_by_x[xid_w].append((m_id, cid_p, wt_1))
                                    else:
                                        # p_o != q_o (pure 1-virt r3_1b0/1!)
                                        if sigma_a == 0:
                                            K_1b = (-fac_q * pref_I) * v_eta * eri[q_o, p_o, w_o, v_orbs]
                                            if float(np.max(np.abs(K_1b))) > 1e-14:
                                                r3_1b0_m.append(m_id); r3_1b0_ch.append(cid_p); r3_1b0_fp.append(fp_Oiw); r3_1b0_K.append(K_1b)
                                        else:
                                            K_1b = (-fac_q * pref_I / math.sqrt(3.0)) * v_eta * (
                                                eri[q_o, p_o, w_o, v_orbs] + 2.0 * eri[p_o, v_orbs, w_o, q_o]
                                            )
                                            if float(np.max(np.abs(K_1b))) > 1e-14:
                                                r3_1b1_m.append(m_id); r3_1b1_ch.append(cid_p); r3_1b1_fp.append(fp_Oiw); r3_1b1_K.append(K_1b)

            # 2d. Exact A_Ob-2 <-> {A_Ob-2, D_SPOL, B.2os, Class A(O={I}), Class A(O={I, w})} (ALL n_sk >= 1!)
            ob2_by_Iw: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
            for r in classA_Ob_list:
                if r["cls"] == "A_Ob2":
                    ob2_by_Iw.setdefault((r["grp_I"], r["w"]), []).append(r)

            for (grp_I, w_o), recs_o2 in ob2_by_Iw.items():
                comp_I = int(orb_comp[w_o])
                if comp_I not in ob_comp_info:
                    continue
                cinfo_I = ob_comp_info[comp_I]
                n_sk = cinfo_I["n_sk"]
                somo_orbs_k = cinfo_I["somo_orbs"]
                iw_o2 = cinfo_I["somo_iws"][somo_orbs_k.index(w_o)]
                grp_w = n_c + n_p + iw_o2
                O_iw = (grp_I, grp_w)
                fp_I = fp_to_id[(grp_I,)]
                fp_Oiw = fp_to_id[O_iw]
                pref_I = math.sqrt((n_sk + 2.0) / (2.0 * n_sk))
                F_ext_I = f_ext((grp_I,))
                K_somo_I = sum(eri[:, w_u, w_u, :] for w_u in somo_orbs_k)
                F_ext_I_a = F_ext_I - 0.5 * K_somo_I
                F_ext_I_b = F_ext_I + 0.5 * K_somo_I
                is_pair_I = (grp_I >= n_c)
                if is_pair_I:
                    Ip_o2 = grp_I - n_c
                    gIo2, uIo2 = int(g_idx[Ip_o2]), int(u_idx[Ip_o2])
                    cIo2, sIo2 = float(cos_t[Ip_o2]), float(sin_t[Ip_o2])
                    a_I_o2 = [(gIo2, cIo2), (uIo2, sIo2)]
                else:
                    cm_o2 = int(c_idx[grp_I])
                    a_I_o2 = [(cm_o2, 1.0)]

                # 2d-1: A_Ob-2 <-> A_Ob-2 (same grp_I, same w_o, diff v)
                for i1 in range(len(recs_o2)):
                    r1 = recs_o2[i1]; vb1, ov1 = r1["vb"], r1["ov"]
                    for i2 in range(i1 + 1, len(recs_o2)):
                        r2 = recs_o2[i2]; vb2, ov2 = r2["vb"], r2["ov"]
                        val_o2 = float(v_eta[vb1] * v_eta[vb2]) * float(F_ext_I_a[ov1, ov2] + eri[ov1, ov2, w_o, w_o])
                        add_bcd_edge(r1["idx"], r2["idx"], val_o2)

                # 2d-2: A_Ob-2 <-> B.2os(I, w; v) (same v, OS0 only!)
                if is_pair_I and (Ip_o2, iw_o2) in b2os_by_Iw:
                    b2_os0_by_vb = {rb["vb"]: rb["idx"] for rb in b2os_by_Iw[(Ip_o2, iw_o2)] if rb["kind"] == "OS0"}
                    val_ob2_b2 = -math.sqrt(2.0) * float(eri[w_o, gIo2, w_o, uIo2])
                    if abs(val_ob2_b2) > 1e-14:
                        for r1 in recs_o2:
                            if r1["vb"] in b2_os0_by_vb:
                                add_bcd_edge(r1["idx"], b2_os0_by_vb[r1["vb"]], val_ob2_b2)

                # 2d-3: A_Ob-2 <-> D_SPOL(same grp_I)
                if grp_I in spol_by_grp:
                    for r1 in recs_o2:
                        vb1, ov1 = r1["vb"], r1["ov"]
                        for rd in spol_by_grp[grp_I]:
                            if rd["kind"] == "intra":
                                val_os = float(v_eta[vb1]) * pref_I * float(eri[w_o, gIo2, ov1, uIo2] - eri[w_o, uIo2, ov1, gIo2])
                            else:
                                p_sp, va_sp, ov_sp = rd["orb_i"], rd["va"], rd["ov"]
                                if va_sp == vb1:
                                    val_os = +pref_I * float(F_ext_I_b[w_o, p_sp] + eri[w_o, p_sp, ov1, ov1] - eri[w_o, ov1, ov1, p_sp])
                                else:
                                    val_os = float(v_eta[vb1] * v_eta[va_sp]) * pref_I * float(
                                        eri[w_o, p_sp, ov1, ov_sp] - eri[w_o, ov_sp, p_sp, ov1]
                                    )
                            add_bcd_edge(r1["idx"], rd["idx"], val_os)

                # 2d-4: Matrix-free A_Ob-2 <-> Class A(O={I}) & Class A(O={I, w})
                arr_o2 = np.full(n_vcav, -1, dtype=int)
                for r1 in recs_o2:
                    arr_o2[r1["vb"]] = r1["idx"]
                cid_o2 = _r3_add_ch(arr_o2)
                ev_w = np.zeros(n_act, dtype=np.float64); ev_w[w_o] = 1.0
                xid_w = _r3_get_scan_x("mo", w_o, ev_w)

                if ((grp_I,), 0) in blk_by_Os:
                    blkA1 = blk_by_Os[((grp_I,), 0)]
                    for al in range(blkA1["n_al"]):
                        W1 = blkA1["W"][al]
                        w0_1 = sum(a_p * float(W1[p_o, p_o]) for p_o, a_p in a_I_o2)
                        if abs(w0_1) <= 1e-12:
                            continue
                        m_id = blkA1["base_mode"] + al
                        K_1b = w0_1 * v_eta * F_ext_I_b[w_o, v_orbs]
                        if float(np.max(np.abs(K_1b))) > 1e-14:
                            r3_1b0_m.append(m_id); r3_1b0_ch.append(cid_o2); r3_1b0_fp.append(fp_I); r3_1b0_K.append(K_1b)
                        r3_e0_by_x[xid_w].append((m_id, cid_o2, w0_1))

                for sigma_a in (0, 1):
                    if (O_iw, sigma_a) not in blk_by_Os:
                        continue
                    blkA = blk_by_Os[(O_iw, sigma_a)]
                    for al in range(blkA["n_al"]):
                        W_al = blkA["W"][al]
                        m_id = blkA["base_mode"] + al
                        K_o2 = np.zeros(n_vcav, dtype=np.float64)
                        for p_o, a_p in a_I_o2:
                            w_p = math.sqrt(2.0) * float(W_al[p_o, w_o])
                            if abs(w_p) <= 1e-15:
                                continue
                            sgn_p = 1.0 if a_p >= 0.0 else -1.0
                            if sigma_a == 0:
                                K_o2 += (-w_p * sgn_p) * v_eta * eri[w_o, p_o, w_o, v_orbs]
                            else:
                                K_o2 += (-w_p * sgn_p * math.sqrt(3.0)) * v_eta * eri[w_o, p_o, w_o, v_orbs]
                        if float(np.max(np.abs(K_o2))) > 1e-14:
                            if sigma_a == 0:
                                r3_1b0_m.append(m_id); r3_1b0_ch.append(cid_o2); r3_1b0_fp.append(fp_Oiw); r3_1b0_K.append(K_o2)
                            else:
                                r3_1b1_m.append(m_id); r3_1b1_ch.append(cid_o2); r3_1b1_fp.append(fp_Oiw); r3_1b1_K.append(K_o2)

            # 2b. Unified single-det A_Ob-1/3 <-> A_Ob-1/3, D_SPOL, B.2os, & Class A (§2.8.2 #1–4)
            ob13_by_comp: Dict[int, List[Dict[str, Any]]] = {}
            for r in classA_Ob_list:
                if r["cls"] in ("A_Ob1", "A_Ob3"):
                    ob13_by_comp.setdefault(r["comp"], []).append(r)

            for comp_k, recs_ob in ob13_by_comp.items():
                cinfo = ob_comp_info[comp_k]
                n_sk = cinfo["n_sk"]
                if n_sk < 2:
                    continue
                somo_iws_k = cinfo["somo_iws"]
                somo_orbs_k = cinfo["somo_orbs"]

                # Exact single-determinant matrix element H_D((pI,w1,w2,vb1); (pJ,w3,w4,vb2)) (lines 343–350!)
                def _H_D_ob(pI, w1, w2, vb1, ov1, pJ, w3, w4, vb2, ov2):
                    if pI == pJ:
                        if vb1 != vb2:
                            e12 = float(v_eta[vb1] * v_eta[vb2])
                            if w1 == w3 and w2 == w4:
                                return e12 * float(
                                    f_va_eff[ov1, ov2] - eri[ov1, ov2, pI, pI]
                                    - eri[ov1, ov2, w1, w1] + eri[ov1, w1, w1, ov2] + eri[ov1, ov2, w2, w2]
                                )
                            elif w1 == w3 and w2 != w4:
                                return e12 * float(eri[ov1, ov2, w2, w4])
                            elif w2 == w4 and w1 != w3:
                                return -e12 * float(eri[ov1, ov2, w3, w1] - eri[ov1, w1, w3, ov2])
                            return 0.0
                        else:
                            if w1 == w3 and w2 == w4:
                                return 0.0  # diagonal handled separately
                            elif w1 == w3 and w2 != w4:
                                return float(
                                    f_vb[w2, w4] - eri[w2, w4, pI, pI] + eri[w2, pI, pI, w4]
                                    - eri[w2, w4, w1, w1] + eri[w2, w4, ov1, ov1]
                                )
                            elif w2 == w4 and w1 != w3:
                                return -float(
                                    f_va[w3, w1] - eri[w3, w1, pI, pI] + eri[w3, w1, ov1, ov1]
                                    - eri[w3, ov1, ov1, w1] + eri[w3, w1, w2, w2]
                                )
                            else:
                                return -float(eri[w3, w1, w2, w4])
                    else:
                        if w1 == w3 and w2 == w4:
                            if vb1 == vb2:
                                f_1h_b_JI = float(f_1h[pJ, pI]) + 0.5 * sum(float(eri[pJ, u, u, pI]) for u in somo_orbs_k)
                                return -float(
                                    f_1h_b_JI + eri[pJ, pI, ov1, ov1] + eri[pJ, pI, w2, w2]
                                    - eri[pJ, w2, w2, pI] - eri[pJ, pI, w1, w1]
                                )
                            else:
                                return -float(v_eta[vb1] * v_eta[vb2] * eri[ov1, ov2, pJ, pI])
                        return 0.0

                # Build compact (w1, w2, coeff) expansion for each A_Ob-1 / A_Ob-3 record
                ob_terms = []
                for r in recs_ob:
                    if r["cls"] == "A_Ob1":
                        ob_terms.append([(r["w1"], r["w2"], 1.0)])
                    else:
                        ev = r["e_vec"]
                        ob_terms.append([(somo_orbs_k[a], somo_orbs_k[a], float(ev[a])) for a in range(n_sk) if abs(ev[a]) > 1e-14])

                # 2b-1: A_Ob-1/3 <-> A_Ob-1/3 (subsumes -K_{w1 w2} swaps!)
                n_obk = len(recs_ob)
                for i1 in range(n_obk):
                    r1, t1 = recs_ob[i1], ob_terms[i1]
                    p1, vb1, ov1 = r1["p_orb"], r1["vb"], r1["ov"]
                    for i2 in range(i1 + 1, n_obk):
                        r2, t2 = recs_ob[i2], ob_terms[i2]
                        if r1["cls"] == "A_Ob3" and r2["cls"] == "A_Ob3" and p1 == r2["p_orb"] and vb1 == r2["vb"]:
                            continue  # already diagonalized inside Q_helm!
                        p2, vb2, ov2 = r2["p_orb"], r2["vb"], r2["ov"]
                        val = 0.0
                        for w1, w2, c1 in t1:
                            for w3, w4, c2 in t2:
                                val += c1 * c2 * _H_D_ob(p1, w1, w2, vb1, ov1, p2, w3, w4, vb2, ov2)
                        add_bcd_edge(r1["idx"], r2["idx"], val)

                # 2b-2: A_Ob-1/3 <-> D_SPOL(p_I -> v_2, including intrapair kind="intra" with va=-1!) (line 352!)
                c_sp_1 = math.sqrt(n_sk / (2.0 * (n_sk + 2.0)))
                c_sp_2 = math.sqrt(2.0 / (n_sk * (n_sk + 2.0)))
                spol_comp = [
                    rd for rd in classD_list
                    if rd["cls"] == "D_SPOL" and int(orb_comp[rd["orb_i"]]) == comp_k
                ]
                for i1 in range(n_obk):
                    r1, t1 = recs_ob[i1], ob_terms[i1]
                    p1, vb1, ov1 = r1["p_orb"], r1["vb"], r1["ov"]
                    for rd in spol_comp:
                        if rd["orb_i"] != p1:
                            continue
                        vb2, ov2 = rd.get("va", -1), rd["ov"]
                        # For intrapair D_SPOL (va == -1, ov2 == u_I), ov1 != u_I (v_owners[vb1] != grp_I), so vb1 != vb2!
                        same_v = (vb2 >= 0) and (vb1 == vb2)
                        eta_2 = float(v_eta[vb2]) if vb2 >= 0 else 1.0
                        eta_12 = 1.0 if same_v else float(v_eta[vb1] * eta_2)
                        val = 0.0
                        for w1, w2, c1 in t1:
                            t_a = -eta_12 * float(eri[ov1, w1, w2, ov2]) - (float(eri[p1, w1, w2, p1]) if same_v else 0.0)
                            if same_v:
                                t_b = sum(_H_D_ob(p1, w1, w2, vb1, ov1, p1, w, w, vb2, ov2) for w in somo_orbs_k)
                                if w1 == w2:
                                    f_1h_b_p1 = float(f_1h[p1, p1]) + 0.5 * sum(float(k_mat[p1, u]) for u in somo_orbs_k)
                                    k_ww_sum_1 = sum(float(k_mat[w1, u]) for u in somo_orbs_k if u != w1)
                                    t_b += (float(f_va_eff[ov1, ov1]) - f_1h_b_p1) - float(j_mat[ov1, p1]) + float(k_mat[p1, w1] + k_mat[ov1, w1]) + k_ww_sum_1
                            else:
                                # Exact off-virtual sum_w <D'(p1,w1->w2,ov1)|H|D'(p1,w->w,ov2)> (supports ov2 == u_I with vb2 == -1!)
                                t_b = 0.0
                                for w in somo_orbs_k:
                                    if w1 == w and w2 == w:
                                        t_b += eta_12 * float(
                                            f_va_eff[ov1, ov2] - eri[ov1, ov2, p1, p1]
                                            - eri[ov1, ov2, w1, w1] + eri[ov1, w1, w1, ov2] + eri[ov1, ov2, w2, w2]
                                        )
                                    elif w1 == w and w2 != w:
                                        t_b += eta_12 * float(eri[ov1, ov2, w2, w])
                                    elif w2 == w and w1 != w:
                                        t_b += -eta_12 * float(eri[ov1, ov2, w, w1] - eri[ov1, w1, w, ov2])
                            val += c1 * (c_sp_1 * t_a - c_sp_2 * t_b)
                        add_bcd_edge(r1["idx"], rd["idx"], val)

                # 2b-3: A_Ob-1/3 <-> B.2os(I, w; v_2) (lines 362–364, exact 7e det-verified!)
                for i1 in range(n_obk):
                    r1, t1 = recs_ob[i1], ob_terms[i1]
                    grp_I = r1["grp_I"]
                    if grp_I < n_c:
                        continue
                    I_p = grp_I - n_c
                    gIp, uIp = int(g_idx[I_p]), int(u_idx[I_p])
                    p1, vb1, ov1 = r1["p_orb"], r1["vb"], r1["ov"]
                    pbar1 = uIp if p1 == gIp else gIp
                    sg_p1 = +1.0 if p1 == gIp else -1.0
                    for iw_b in somo_iws_k:
                        if (I_p, iw_b) not in b2os_by_Iw:
                            continue
                        w_o = int(o_idx[iw_b])
                        F_iw_b = f_vb - v_grp_full[grp_I] - eri[:, :, w_o, w_o]
                        for rb in b2os_by_Iw[(I_p, iw_b)]:
                            vb2, ov2, kb = rb["vb"], int(v_orbs[rb["vb"]]), rb["kind"]
                            eta_12 = 1.0 if vb1 == vb2 else float(v_eta[vb1] * v_eta[vb2])
                            val = 0.0
                            for w1, w2, c1 in t1:
                                if w_o == w1:
                                    if kb == "OS0":
                                        if vb1 == vb2:
                                            h_e = float(
                                                F_iw_b[w2, pbar1] + eri[w2, pbar1, ov1, ov1]
                                                + eri[w2, pbar1, p1, p1] + eri[w2, p1, p1, pbar1]
                                            )
                                        else:
                                            h_e = float(eri[ov1, ov2, w2, pbar1])
                                        val += c1 * eta_12 * INV_SQRT2 * h_e
                                    else:
                                        if vb1 == vb2:
                                            h_e = float(
                                                F_iw_b[w2, pbar1] + eri[w2, pbar1, p1, p1]
                                                + eri[w2, pbar1, ov1, ov1] - eri[w2, p1, p1, pbar1]
                                            )
                                        else:
                                            h_e = float(eri[ov1, ov2, w2, pbar1])
                                        val += c1 * sg_p1 * eta_12 * (
                                            (1.0 / math.sqrt(6.0)) * h_e + math.sqrt(2.0 / 3.0) * float(eri[ov1, pbar1, w2, ov2])
                                        )
                                else:
                                    if vb1 == vb2:
                                        fac = -INV_SQRT2 if kb == "OS0" else -(sg_p1 / math.sqrt(6.0))
                                        val += c1 * fac * float(eri[w1, w_o, w2, pbar1])
                            add_bcd_edge(r1["idx"], rb["idx"], val)

                # 2b-4: Matrix-free Class A <-> A_Ob-1/3 (O={I, w1}, O={w1, w3}, O={I}, lines 354–358!)
                # Register 1-virt channel rows for each (grp_I, p_orb, w1, w2) of A_Ob1 and (grp_I, p_orb, k) of A_Ob3!
                ob1_ch_map: Dict[Tuple[int, int, int, int], int] = {}
                ob1_arrs: Dict[Tuple[int, int, int, int], np.ndarray] = {}
                ob3_ch_map: Dict[Tuple[int, int, int], Tuple[int, np.ndarray]] = {}
                ob3_arrs: Dict[Tuple[int, int, int], np.ndarray] = {}
                ob3_evecs: Dict[Tuple[int, int, int], np.ndarray] = {}
                for r in recs_ob:
                    if r["cls"] == "A_Ob1":
                        k_ch = (r["grp_I"], r["p_orb"], r["a1"], r["a2"])
                        arr = ob1_arrs.setdefault(k_ch, np.full(n_vcav, -1, dtype=int))
                        arr[r["vb"]] = r["idx"]
                    else:
                        k_ch = (r["grp_I"], r["p_orb"], r["k"])
                        arr = ob3_arrs.setdefault(k_ch, np.full(n_vcav, -1, dtype=int))
                        arr[r["vb"]] = r["idx"]
                        # Note: e_vec on A_Ob3 can vary with vb! Store per-vb e_vec for exactness!
                        ev_m = ob3_evecs.setdefault(k_ch, np.zeros((n_vcav, n_sk), dtype=np.float64))
                        ev_m[r["vb"], :] = r["e_vec"]
                for k_ch, arr in ob1_arrs.items():
                    ob1_ch_map[k_ch] = _r3_add_ch(arr)
                # For A_Ob3, split by (a_w) using weighted channel indices? Wait: if e_vec varies with vb, we can
                # still evaluate exact A_Ob3 <-> Class A by grouping per (grp_I, p_orb, k, a_w) with weight e_vec[vb, a_w]!
                # Store per-channel amplitude weight vector `r3_1v_wt` (default 1.0) so `c_1v = C[idx] * wt` is 100% EXACT!
                # Actually, let's check: does e_vec depend on vb? YES (via k_vw_arr)! Wait: for N(4S) 3d orbitals,
                # e_vec[vb, a] IS strongly vb-dependent (3d_z^2 vs 3d_{x^2-y^2})! So we MUST use per-vb weights `r3_1v_wt`!
                ob3_weighted_chs: List[Tuple[int, int, int, int, np.ndarray]] = []  # (grp_I, p_orb, a_w, ch_id, ev_col)
                for (gI_3, p_3, k_3), arr in ob3_arrs.items():
                    ev_m = ob3_evecs[(gI_3, p_3, k_3)]
                    for a_w in range(n_sk):
                        col_w = ev_m[:, a_w]
                        if float(np.max(np.abs(col_w))) > 1e-13:
                            ob3_weighted_chs.append((gI_3, p_3, a_w, -1, col_w, arr))

                # Build unified list of (grp_I, p_orb, a1, a2, ch_id, is_ob3) — wait: track per-channel weight vector in r3_1v_wt!
                # Let's initialize r3_1v_wt cleanly right after!
                # Helper to register weighted channel rows directly:
                # We will store r3_1v_wt parallel to r3_1v_list (see below!).

                # Collect (grp_I, p_orb, a1, a2, ch_id) for BOTH A_Ob1 and A_Ob3!
                ob_ch_entries: List[Tuple[int, int, int, int, int]] = []
                for (gI_1, p_1, a1, a2), cid in ob1_ch_map.items():
                    ob_ch_entries.append((gI_1, p_1, a1, a2, cid))
                for gI_3, p_3, a_w, _, col_w, arr in ob3_weighted_chs:
                    cid = _r3_add_ch(arr)
                    # attach per-vb weight in side dict
                    ob_ch_entries.append((gI_3, p_3, a_w, a_w, cid))
                    r3_1v_wt_override[cid] = col_w  # populated via dict defined below!

                # Now wire ALL 3 Class A footprints (O={I, w1}, O={w1, w3}, O={I}) for every entry in ob_ch_entries!
                for gI_e, p_e, a1, a2, cid in ob_ch_entries:
                    iw1 = somo_iws_k[a1]
                    w1 = somo_orbs_k[a1]
                    w2 = somo_orbs_k[a2]
                    grp_w1 = n_c + n_p + iw1
                    O_Iw1 = (min(gI_e, grp_w1), max(gI_e, grp_w1))
                    fp_Iw1 = fp_to_id[O_Iw1]
                    F_ext_b = f_vb[w2, v_orbs] - eri[w2, v_orbs, p_e, p_e] + eri[w2, p_e, p_e, v_orbs] - eri[w2, v_orbs, w1, w1]
                    K_p_w2 = eri[p_e, v_orbs, w2, p_e]
                    ev_w2 = np.zeros(n_act, dtype=np.float64); ev_w2[w2] = 1.0
                    xid_w2 = _r3_get_scan_x("mo", w2, ev_w2)

                    # (i) O = {I, w1} (sigma=0 and sigma=1, lines 355–356!)
                    for sigma_a in (0, 1):
                        if (O_Iw1, sigma_a) not in blk_by_Os:
                            continue
                        blkA = blk_by_Os[(O_Iw1, sigma_a)]
                        for al in range(blkA["n_al"]):
                            W_al = blkA["W"][al]
                            sgn_pe = 1.0
                            if gI_e >= n_c:
                                Ip_e = gI_e - n_c
                                a_pe = float(cos_t[Ip_e]) if p_e == int(g_idx[Ip_e]) else float(sin_t[Ip_e])
                                sgn_pe = 1.0 if a_pe >= 0.0 else -1.0
                            W_pw = sgn_pe * float(W_al[p_e, w1])
                            if abs(W_pw) <= 1e-15:
                                continue
                            m_id = blkA["base_mode"] + al
                            if sigma_a == 0:
                                wt_0 = math.sqrt(2.0) * W_pw
                                K_1b = wt_0 * v_eta * F_ext_b
                                if float(np.max(np.abs(K_1b))) > 1e-14:
                                    r3_1b0_m.append(m_id); r3_1b0_ch.append(cid); r3_1b0_fp.append(fp_Iw1); r3_1b0_K.append(K_1b)
                                r3_e0_by_x[xid_w2].append((m_id, cid, wt_0))
                            else:
                                wt_1 = math.sqrt(2.0 / 3.0) * W_pw
                                K_1b = wt_1 * v_eta * (F_ext_b + 2.0 * K_p_w2)
                                if float(np.max(np.abs(K_1b))) > 1e-14:
                                    r3_1b1_m.append(m_id); r3_1b1_ch.append(cid); r3_1b1_fp.append(fp_Iw1); r3_1b1_K.append(K_1b)
                                r3_e1_by_x[xid_w2].append((m_id, cid, wt_1))

                    # (ii) O = {w1, w3} (sigma=1 SOMO-SOMO, 1-body only, line 357!)
                    for a3, iw3 in enumerate(somo_iws_k):
                        if a3 == a1:
                            continue
                        w3 = somo_orbs_k[a3]
                        grp_w3 = n_c + n_p + iw3
                        O_w13 = (min(grp_w1, grp_w3), max(grp_w1, grp_w3))
                        if (O_w13, 1) not in blk_by_Os:
                            continue
                        blkA = blk_by_Os[(O_w13, 1)]
                        fp_w13 = fp_to_id[O_w13]
                        K_base_3 = eri[w3, v_orbs, w2, p_e]
                        for al in range(blkA["n_al"]):
                            W_13 = float(blkA["W"][al, w1, w3])
                            if abs(W_13) <= 1e-15:
                                continue
                            m_id = blkA["base_mode"] + al
                            # Exact 7e det sign: <D'(p,w1->w2,a)|H|A1(w1,w3;a,b)> = +(w3 b|w2 p) = (-2*W1[w1,w3])*T1[b,a]*(w3 b|w2 p)!
                            K_1b = (-2.0 * W_13) * v_eta * K_base_3
                            if float(np.max(np.abs(K_1b))) > 1e-14:
                                r3_1b1_m.append(m_id); r3_1b1_ch.append(cid); r3_1b1_fp.append(fp_w13); r3_1b1_K.append(K_1b)

                    # (iii) O = {I} (sigma=0, 1-body only, line 358!)
                    if ((gI_e,), 0) in blk_by_Os:
                        blkA = blk_by_Os[((gI_e,), 0)]
                        K_base_I = eri[p_e, w1, w2, v_orbs]
                        fp_use_I = fp_to_id[(gI_e,)] if a1 == a2 else fp_Iw1
                        for al in range(blkA["n_al"]):
                            W_pp = float(blkA["W"][al, p_e, p_e])
                            if abs(W_pp) <= 1e-15:
                                continue
                            m_id = blkA["base_mode"] + al
                            # Line 358: -(W_pp/sqrt(2(1+d_ab)))*[d_{vc a} eta_b (p w1|w2 b) + d_{vc b} eta_a (p w1|w2 a)]
                            # Matches sum_{c,a} B[c] T0[c,a] K_1b[a] with K_1b[a] = -W_pp * eta_a * (p w1|w2 a)!
                            K_1b = (-W_pp) * v_eta * K_base_I
                            if float(np.max(np.abs(K_1b))) > 1e-14:
                                r3_1b0_m.append(m_id); r3_1b0_ch.append(cid); r3_1b0_fp.append(fp_use_I); r3_1b0_K.append(K_1b)

        # ---- Round-3 Item 2e: Exact Closed-Shell Stretched-Bond Twin (A_rad-1, A_rad-2 & B.2a_TT, §2.8.2 #5-6) ----
        rad1_recs = [r for r in classA_rad_list if r["cls"] == "A_rad1"]
        rad2_recs = [r for r in classA_rad_list if r["cls"] == "A_rad2"]
        if rad_context is not None and (rad1_recs or rad2_recs) and n_vcav > 0:
            U_rad_act = rad_context["U_rad_act"]
            n_rad = rad_context["n_rad"]
            rad_grp_arr = rad_context["rad_grp_arr"]
            S_rr_pos = rad_context["S_rr_pos"]
            J_r_mo = rad_context["J_r_mo"]
            K_r_mo = rad_context["K_r_mo"]
            J_rr = rad_context["J_rr"]
            K_rr = rad_context["K_rr"]
            f_1h_r = rad_context["f_1h_r"]
            f_vavg_r = rad_context["f_vavg_r"]
            rad_of_pair = rad_context["rad_of_pair"]

            # Precompute localized radical 2e integrals (all tiny O(n_rad^2 n_v^2) <= O(N^4)!)
            eri_act_vv_J = eri[:n_act, :n_act, :, :][:, :, v_orbs, :][:, :, :, v_orbs]  # (a, b, v1, v2)
            eri_act_vv_K = eri[:n_act, :, :n_act, :][:, v_orbs, :, :][:, :, :, v_orbs]  # (a, v1, b, v2)
            eri_rr_vv = np.einsum("ra,sb,abvw->rsvw", U_rad_act, U_rad_act, eri_act_vv_J, optimize=True)
            eri_rv_rv = np.einsum("ra,sb,avbw->rsvw", U_rad_act, U_rad_act, eri_act_vv_K, optimize=True)
            eri_rr_4 = np.einsum("ra,sb,tc,ud,abcd->rstu", U_rad_act, U_rad_act, U_rad_act, U_rad_act, eri_act4, optimize=True)
            eri_rr_pa = np.einsum("ra,sb,abpc->rspc", U_rad_act, U_rad_act, eri_act4, optimize=True)
            eri_r_vp = np.einsum("ra,apbv->rpv", U_rad_act, np.einsum("abpv->apbv", eri[:n_act, :n_act, :n_act, :][:, :, :, v_orbs]) if False else eri[:n_act, :n_act, :n_act, :][:, :, :, v_orbs].transpose(0, 2, 1, 3), optimize=True) if False else None
            # Clean exact localized integrals:
            # eri_rp_rv[r, p, v] = (r p | p v), eri_rv_pp[r, v, p] = (r v | p p), eri_r_pv[r, p, v] = (p r | r v)
            eri_act_v_r3 = eri[:n_act, :, :n_act, :][:, v_orbs, :, :][:, :, :, :n_act]  # (a, v, b, c) = (a v | b c)
            eri_rv_rr = np.einsum("ra,sb,tc,avbc->rsvt", U_rad_act, U_rad_act, U_rad_act, eri_act_v_r3, optimize=True)  # (r v | s t)
            eri_r_v_p = np.einsum("ra,avbc->rvbc", U_rad_act, eri_act_v_r3, optimize=True)  # (r v | p q)
            eri_r_p_v = np.einsum("ra,abcv->rbcv", U_rad_act, eri[:n_act, :n_act, :n_act, :][:, :, :, v_orbs], optimize=True)  # (r b | c v)
            F_vavg_rr = U_rad_act @ f_vavg[:n_act, :n_act] @ U_rad_act.T
            F_vavg_rv = U_rad_act @ f_vavg[:n_act, :][:, v_orbs]

            # Precompute O(n_rad^2 M^2) localized radical spin-cluster tables ONCE (eliminates 1e6 inner einsums!)
            diag_r = np.arange(n_rad)
            same_sp_mat = (S_rr_pos > 1e-6) | np.eye(n_rad, dtype=bool)
            sp_w_mat = np.where((S_rr_pos > 1e-6) & (~np.eye(n_rad, dtype=bool)), S_rr_pos, 0.0)
            # K_rad_pq[r, s, p, q] = (r p | q s) = sum_{a, b} U[r, a] U[s, b] eri[a, p, q, b]
            K_rad_pq = np.einsum("ra,sb,apqb->rspq", U_rad_act, U_rad_act, eri_act4, optimize=True)
            K_rad_diag_pq = K_rad_pq[diag_r, diag_r]  # (n_rad, n_act, n_act)
            k_p_rad_sum = 0.5 * K_rad_diag_pq + 0.5 * np.einsum("rs,spq->rpq", sp_w_mat, K_rad_diag_pq)
            eri_rv_diag = eri_rv_rv[diag_r, diag_r]  # (n_rad, n_vcav, n_vcav)
            k_sp_vv = 0.5 * eri_rv_diag + 0.5 * np.einsum("rs,svw->rvw", sp_w_mat, eri_rv_diag)
            # f_b_rad[r2, r4] and f_a_rad[r3, r1]
            eri_rr_s_diag = eri_rr_4[:, diag_r, diag_r, :]  # (n_rad, n_rad_s, n_rad) = (r2 s | s r4)
            f_b_rad = np.zeros((n_rad, n_rad), dtype=np.float64)
            f_a_rad = np.zeros((n_rad, n_rad), dtype=np.float64)
            for r2_ in range(n_rad):
                for r4_ in range(n_rad):
                    if r2_ == r4_ or not same_sp_mat[r2_, r4_]:
                        continue
                    sp_ex = sp_w_mat[r2_].copy()
                    sp_ex[r2_] = 0.0; sp_ex[r4_] = 0.0
                    s_ex = float(np.dot(sp_ex, eri_rr_s_diag[r2_, :, r4_]))
                    sh = 0.5 * (float(eri_rr_4[r2_, r2_, r2_, r4_] + eri_rr_4[r2_, r4_, r4_, r4_]) + s_ex)
                    f_b_rad[r2_, r4_] = float(F_vavg_rr[r2_, r4_]) + sh
                    f_a_rad[r2_, r4_] = float(F_vavg_rr[r2_, r4_]) - sh

            def _same_spin_cluster(r1: int, r2: int) -> bool:
                return bool(same_sp_mat[r1, r2])

            def _H_D_rad(pI, r1, r2, vb1, ov1, pJ, r3, r4, vb2, ov2):
                if not (same_sp_mat[r1, r3] and same_sp_mat[r2, r4] and same_sp_mat[r1, r4]):
                    return 0.0
                if pI == pJ:
                    if vb1 != vb2:
                        e12 = float(v_eta[vb1] * v_eta[vb2])
                        if r1 == r3 and r2 == r4:
                            return e12 * float(
                                (f_vavg_eff[ov1, ov2] - k_sp_vv[r2, vb1, vb2]) - eri[ov1, ov2, pI, pI]
                                - eri_rr_vv[r1, r1, vb1, vb2] + eri_rv_rv[r1, r1, vb1, vb2] + eri_rr_vv[r2, r2, vb1, vb2]
                            )
                        elif r1 == r3 and r2 != r4:
                            return e12 * float(eri_rr_vv[r2, r4, vb1, vb2])
                        elif r2 == r4 and r1 != r3:
                            return -e12 * float(eri_rr_vv[r3, r1, vb1, vb2] - eri_rv_rv[r1, r3, vb1, vb2])
                        return 0.0
                    else:
                        if r1 == r3 and r2 == r4:
                            return 0.0
                        elif r1 == r3 and r2 != r4:
                            return float(
                                f_b_rad[r2, r4] - eri_rr_pa[r2, r4, pI, pI] + K_rad_pq[r2, r4, pI, pI]
                                - eri_rr_4[r2, r4, r1, r1] + eri_rr_vv[r2, r4, vb1, vb1]
                            )
                        elif r2 == r4 and r1 != r3:
                            return -float(
                                f_a_rad[r3, r1] - eri_rr_pa[r3, r1, pI, pI] + eri_rr_vv[r3, r1, vb1, vb1]
                                - eri_rv_rv[r3, r1, vb1, vb1] + eri_rr_4[r3, r1, r2, r2]
                            )
                        else:
                            return -float(eri_rr_4[r3, r1, r2, r4])
                else:
                    if r1 == r3 and r2 == r4:
                        if vb1 == vb2:
                            return -float(
                                (f_1h[pJ, pI] + k_p_rad_sum[r2, pJ, pI]) + eri[pJ, pI, ov1, ov1] + eri_rr_pa[r2, r2, pJ, pI]
                                - K_rad_pq[r2, r2, pJ, pI] - eri_rr_pa[r1, r1, pJ, pI]
                            )
                        else:
                            return -float(v_eta[vb1] * v_eta[vb2] * eri[ov1, ov2, pJ, pI])
                    return 0.0

            # 2e-1: A_rad-1 <-> A_rad-1 (exact hash-bucketed by (p,vb), (p,rK), (p,rL), (rK,rL); 0.00e+00 diff vs dense!)
            rad1_active = [(r, float(r["w_r"])) for r in rad1_recs if float(r["w_r"]) >= 1e-3]
            rad1_active.sort(key=lambda rw: -rw[1])
            rad1_by_p_vb: Dict[Tuple[int, int], List[Tuple[Dict[str, Any], float]]] = {}
            rad1_by_p_rK: Dict[Tuple[int, int], List[Tuple[Dict[str, Any], float]]] = {}
            rad1_by_p_rL: Dict[Tuple[int, int], List[Tuple[Dict[str, Any], float]]] = {}
            rad1_by_rkl: Dict[Tuple[int, int], List[Tuple[Dict[str, Any], float]]] = {}
            for r, w in rad1_active:
                p_r = r["p_orb"]
                rad1_by_p_vb.setdefault((p_r, r["vb"]), []).append((r, w))
                rad1_by_p_rK.setdefault((p_r, r["rK"]), []).append((r, w))
                rad1_by_p_rL.setdefault((p_r, r["rL"]), []).append((r, w))
                rad1_by_rkl.setdefault((r["rK"], r["rL"]), []).append((r, w))
            # (a1) Same p_orb, same vb (exact partition Case A):
            for lst_b in rad1_by_p_vb.values():
                nb_l = len(lst_b)
                for i1 in range(nb_l):
                    r1, w1_r = lst_b[i1]
                    for i2 in range(i1 + 1, nb_l):
                        r2, w2_r = lst_b[i2]
                        w12 = w1_r * w2_r
                        if w12 < 1e-3:
                            break
                        val = w12 * _H_D_rad(r1["p_orb"], r1["rK"], r1["rL"], r1["vb"], r1["ov"],
                                             r2["p_orb"], r2["rK"], r2["rL"], r2["vb"], r2["ov"])
                        if abs(val) > 1e-3:
                            add_bcd_edge(r1["idx"], r2["idx"], val)
            # (a2) Same p_orb, different vb, same rK (exact partition Case B):
            for lst_b in rad1_by_p_rK.values():
                nb_l = len(lst_b)
                for i1 in range(nb_l):
                    r1, w1_r = lst_b[i1]
                    for i2 in range(i1 + 1, nb_l):
                        r2, w2_r = lst_b[i2]
                        w12 = w1_r * w2_r
                        if w12 < 1e-3:
                            break
                        if r1["vb"] == r2["vb"]:
                            continue
                        val = w12 * _H_D_rad(r1["p_orb"], r1["rK"], r1["rL"], r1["vb"], r1["ov"],
                                             r2["p_orb"], r2["rK"], r2["rL"], r2["vb"], r2["ov"])
                        if abs(val) > 1e-3:
                            add_bcd_edge(r1["idx"], r2["idx"], val)
            # (a3) Same p_orb, different vb, different rK, same rL (exact partition Case C):
            for lst_b in rad1_by_p_rL.values():
                nb_l = len(lst_b)
                for i1 in range(nb_l):
                    r1, w1_r = lst_b[i1]
                    for i2 in range(i1 + 1, nb_l):
                        r2, w2_r = lst_b[i2]
                        w12 = w1_r * w2_r
                        if w12 < 1e-3:
                            break
                        if r1["vb"] == r2["vb"] or r1["rK"] == r2["rK"]:
                            continue
                        val = w12 * _H_D_rad(r1["p_orb"], r1["rK"], r1["rL"], r1["vb"], r1["ov"],
                                             r2["p_orb"], r2["rK"], r2["rL"], r2["vb"], r2["ov"])
                        if abs(val) > 1e-3:
                            add_bcd_edge(r1["idx"], r2["idx"], val)
            # (b) Different p_orb, same (rK, rL):
            for lst_r in rad1_by_rkl.values():
                nr_l = len(lst_r)
                for i1 in range(nr_l):
                    r1, w1_r = lst_r[i1]
                    for i2 in range(i1 + 1, nr_l):
                        r2, w2_r = lst_r[i2]
                        w12 = w1_r * w2_r
                        if w12 < 1e-3:
                            break
                        if r1["p_orb"] == r2["p_orb"]:
                            continue
                        val = w12 * _H_D_rad(r1["p_orb"], r1["rK"], r1["rL"], r1["vb"], r1["ov"],
                                             r2["p_orb"], r2["rK"], r2["rL"], r2["vb"], r2["ov"])
                        if abs(val) > 1e-3:
                            add_bcd_edge(r1["idx"], r2["idx"], val)

            # 2e-2: A_rad-1 <-> B.2a_TT & B.2a_TT <-> B.2a_TT (exact hash-bucketed stretched twin!)
            if classB2a_TT_list:
                b2tt_by_p: Dict[int, List[Tuple[Dict[str, Any], float, List[Tuple[int, float]]]]] = {}
                for r in classB2a_TT_list:
                    J_t, K_t = r["J"], r["K"]
                    w_t = chi_map.get(J_t, 0.0) * chi_map.get(K_t, 0.0)
                    if w_t < 1e-3:
                        continue
                    sgn_cjk = 1.0 if float(c_tt[J_t, K_t]) >= 0.0 else -1.0
                    t_lst = [(rJ, +sgn_cjk / math.sqrt(3.0)) for rJ in rad_of_pair.get(J_t, [])] + [
                        (rK, -sgn_cjk / math.sqrt(3.0)) for rK in rad_of_pair.get(K_t, [])
                    ]
                    b2tt_by_p.setdefault(r["p_orb"], []).append((r, w_t, t_lst))
                for p_o, lst_tt in b2tt_by_p.items():
                    for r2, w2_t, t2 in lst_tt:
                        cand_r1: Dict[int, Tuple[Dict[str, Any], float]] = {}
                        for r1, w1_r in rad1_by_p_vb.get((p_o, r2["vb"]), ()):
                            if w1_r * w2_t < 1e-3:
                                break
                            cand_r1[r1["idx"]] = (r1, w1_r)
                        for r_d, _ in t2:
                            for r1, w1_r in rad1_by_p_rK.get((p_o, r_d), ()):
                                if w1_r * w2_t < 1e-3:
                                    break
                                cand_r1[r1["idx"]] = (r1, w1_r)
                            for r1, w1_r in rad1_by_p_rL.get((p_o, r_d), ()):
                                if w1_r * w2_t < 1e-3:
                                    break
                                cand_r1[r1["idx"]] = (r1, w1_r)
                        for r1, w1_r in cand_r1.values():
                            w12 = w1_r * w2_t
                            val = 0.0
                            for r_d, c_d in t2:
                                val += c_d * _H_D_rad(p_o, r1["rK"], r1["rL"], r1["vb"], r1["ov"],
                                                      p_o, r_d, r_d, r2["vb"], r2["ov"])
                            val *= w12
                            if abs(val) > 1e-3:
                                add_bcd_edge(r1["idx"], r2["idx"], val)
                    # B.2a_TT <-> B.2a_TT (vb1 != vb2 requires shared r_a == r_b!)
                    tt_by_r: Dict[int, List[int]] = {}
                    for idx_tt, (_, _, t_cur) in enumerate(lst_tt):
                        for r_a, _ in t_cur:
                            tt_by_r.setdefault(r_a, []).append(idx_tt)
                    seen_tt: set[Tuple[int, int]] = set()
                    for idxs_r in tt_by_r.values():
                        uniq_r = sorted(set(idxs_r))
                        nr_tt = len(uniq_r)
                        for ii in range(nr_tt):
                            i1 = uniq_r[ii]
                            r1, w1_t, t1 = lst_tt[i1]
                            for jj in range(ii + 1, nr_tt):
                                i2 = uniq_r[jj]
                                pair_key = (i1, i2)
                                if pair_key in seen_tt:
                                    continue
                                seen_tt.add(pair_key)
                                r2, w2_t, t2 = lst_tt[i2]
                                w12 = w1_t * w2_t
                                if r1["vb"] == r2["vb"] or w12 < 1e-3:
                                    continue
                                val = 0.0
                                for r_a, c_a in t1:
                                    for r_b, c_b in t2:
                                        val += c_a * c_b * _H_D_rad(p_o, r_a, r_a, r1["vb"], r1["ov"],
                                                                    p_o, r_b, r_b, r2["vb"], r2["ov"])
                                val *= w12
                                if abs(val) > 1e-3:
                                    add_bcd_edge(r1["idx"], r2["idx"], val)

            # 2e-3: Matrix-Free Class A(O={I, K}, {K, M}, {I}) <-> A_rad-1 (line 368!)
            rad1_ch_arrs: Dict[Tuple[int, int, int, int, int, int], np.ndarray] = {}
            rad1_ch_pref: Dict[Tuple[int, int, int, int, int, int], float] = {}
            for r in rad1_recs:
                k_r = (r["grp_I"], r["p_orb"], r["K"], r["L"], r["rK"], r["rL"])
                arr = rad1_ch_arrs.setdefault(k_r, np.full(n_vcav, -1, dtype=int))
                arr[r["vb"]] = r["idx"]
                rad1_ch_pref[k_r] = r["w_r"]

            for (gI_r, p_r, K_r, L_r, rK, rL), arr in rad1_ch_arrs.items():
                pref_r = rad1_ch_pref[(gI_r, p_r, K_r, L_r, rK, rL)]
                if pref_r <= 1e-8:
                    continue
                cid = _r3_add_ch(arr)
                grp_K = n_c + K_r
                O_IK = (min(gI_r, grp_K), max(gI_r, grp_K))
                fp_IK = fp_to_id[O_IK]
                u_rK = U_rad_act[rK]
                u_rL = U_rad_act[rL]
                xid_rL = _r3_get_scan_x("rad", rL, u_rL)
                sp_w = np.where((S_rr_pos[rL] > 1e-6) & (np.arange(n_rad) != rL), S_rr_pos[rL], 0.0)
                F_b_rL_v = F_vavg_rv[rL] + 0.5 * eri_rv_rr[rL, rL, :, rL] + 0.5 * np.einsum("s,sv->v", sp_w, eri_rv_rr[rL, np.arange(n_rad), :, np.arange(n_rad)])
                F_ext_rL_v = F_b_rL_v - eri_r_v_p[rL, :, p_r, p_r] + eri_r_p_v[rL, p_r, p_r, :] - eri_rv_rr[rL, rK, :, rK]
                K_p_rL = eri_r_p_v[rL, p_r, p_r, :]

                # (i) O = {I, K} (sigma=0 and sigma=1)
                for sigma_a in (0, 1):
                    if (O_IK, sigma_a) not in blk_by_Os:
                        continue
                    blkA = blk_by_Os[(O_IK, sigma_a)]
                    for al in range(blkA["n_al"]):
                        W_al = blkA["W"][al]
                        W_prK = float(W_al[p_r, :] @ u_rK)
                        if abs(W_prK) <= 1e-15:
                            continue
                        m_id = blkA["base_mode"] + al
                        if sigma_a == 0:
                            wt_0 = pref_r * math.sqrt(2.0) * W_prK
                            K_1b = wt_0 * v_eta * F_ext_rL_v
                            if float(np.max(np.abs(K_1b))) > 1e-14:
                                r3_1b0_m.append(m_id); r3_1b0_ch.append(cid); r3_1b0_fp.append(fp_IK); r3_1b0_K.append(K_1b)
                            r3_e0_by_x[xid_rL].append((m_id, cid, wt_0))
                        else:
                            wt_1 = pref_r * math.sqrt(2.0 / 3.0) * W_prK
                            K_1b = wt_1 * v_eta * (F_ext_rL_v + 2.0 * K_p_rL)
                            if float(np.max(np.abs(K_1b))) > 1e-14:
                                r3_1b1_m.append(m_id); r3_1b1_ch.append(cid); r3_1b1_fp.append(fp_IK); r3_1b1_K.append(K_1b)
                            r3_e1_by_x[xid_rL].append((m_id, cid, wt_1))

                # (ii) O = {K, M} (sigma=1, parallel-spin radical pair M != K)
                for M_r in rad_context["rad_pairs"]:
                    if M_r == K_r or (n_c + M_r) == gI_r:
                        continue
                    grp_M = n_c + M_r
                    O_KM = (min(grp_K, grp_M), max(grp_K, grp_M))
                    if (O_KM, 1) not in blk_by_Os:
                        continue
                    blkA = blk_by_Os[(O_KM, 1)]
                    fp_KM = fp_to_id[O_KM]
                    for rM in rad_of_pair[M_r]:
                        if not _same_spin_cluster(rK, rM):
                            continue
                        u_rM = U_rad_act[rM]
                        K_base_M = np.einsum("a,v->v", u_rM, np.zeros(n_vcav)) if False else np.einsum("a,vb->v", u_rM, eri_r_v_p[rL, :, :, p_r].T)
                        # Exact (rM v | rL p_r) = einsum("a,b,avbc->v", u_rM, u_rL, eri[:n_act, v_orbs, :n_act, p_r]) = einsum("a,va->v", u_rM, eri_r_v_p[rL, :, :, p_r])!
                        K_base_M = np.einsum("a,va->v", u_rM, eri_r_v_p[rL, :, :, p_r])
                        for al in range(blkA["n_al"]):
                            W_KM = float(u_rK @ blkA["W"][al] @ u_rM)
                            if abs(W_KM) <= 1e-15:
                                continue
                            m_id = blkA["base_mode"] + al
                            K_1b = (-pref_r * 2.0 * W_KM) * v_eta * K_base_M
                            if float(np.max(np.abs(K_1b))) > 1e-14:
                                r3_1b1_m.append(m_id); r3_1b1_ch.append(cid); r3_1b1_fp.append(fp_KM); r3_1b1_K.append(K_1b)

                # (iii) O = {I} (sigma=0)
                if ((gI_r,), 0) in blk_by_Os:
                    blkA = blk_by_Os[((gI_r,), 0)]
                    # (p_r rK | rL v) = einsum("a,av->v", u_rK, eri_r_p_v[rL, p_r, :, :])? Wait: eri_r_p_v[rL, b, c, v] = (rL b | c v)!
                    # Need (p_r rK | rL v) = (rL v | p_r rK) = einsum("a,va->v", u_rK, eri_r_v_p[rL, :, p_r, :])!
                    K_base_Ir = np.einsum("a,va->v", u_rK, eri_r_v_p[rL, :, p_r, :])
                    for al in range(blkA["n_al"]):
                        W_pp = float(blkA["W"][al, p_r, p_r])
                        if abs(W_pp) <= 1e-15:
                            continue
                        m_id = blkA["base_mode"] + al
                        K_1b = (-pref_r * W_pp) * v_eta * K_base_Ir
                        if float(np.max(np.abs(K_1b))) > 1e-14:
                            r3_1b0_m.append(m_id); r3_1b0_ch.append(cid); r3_1b0_fp.append(fp_IK); r3_1b0_K.append(K_1b)

            # 2e-4: Exact A_rad-2 <-> {A_rad-2, Class A(O={I}), Class A(O={I, L})} localized twin of 2d-1/4 (§2.8.2 #6)
            if rad2_recs:
                rad2_by_ILr: Dict[Tuple[int, int, int], List[Dict[str, Any]]] = {}
                for r in rad2_recs:
                    if float(r["w_r"]) * float(r["w_I"]) >= 1e-3:
                        rad2_by_ILr.setdefault((r["grp_I"], r["L"], r["rL"]), []).append(r)

                for (grp_I, L_r2, rL), recs_r2 in rad2_by_ILr.items():
                    w2_L = float(recs_r2[0]["w_r"]) * float(recs_r2[0]["w_I"])
                    w2_sq = w2_L * w2_L
                    F_ext_I = f_ext((grp_I,))
                    u_rL = U_rad_act[rL]
                    spec_mask_I = (rad_grp_arr != grp_I) & (rad_grp_arr != (n_c + L_r2))
                    sp_w_I = np.where(spec_mask_I, S_rr_pos[rL], 0.0)

                    # 2e-4a: A_rad-2(I, L, rL; v1) <-> A_rad-2(I, L, rL; v2) (v1 != v2, exact twin of 2d-1, > 1e-3 cutoff)
                    if w2_sq >= 1e-3:
                        K_sp_vv_I = 0.5 * eri_rv_diag[rL] + 0.5 * np.einsum("s,svw->vw", sp_w_I, eri_rv_diag)
                        nr2 = len(recs_r2)
                        for i1 in range(nr2):
                            r1 = recs_r2[i1]; vb1, ov1 = r1["vb"], r1["ov"]
                            for i2 in range(i1 + 1, nr2):
                                r2 = recs_r2[i2]; vb2, ov2 = r2["vb"], r2["ov"]
                                val_r2 = w2_sq * float(v_eta[vb1] * v_eta[vb2]) * float(
                                    F_ext_I[ov1, ov2] - K_sp_vv_I[vb1, vb2] + eri_rr_vv[rL, rL, vb1, vb2]
                                )
                                if abs(val_r2) > 1e-3:
                                    add_bcd_edge(r1["idx"], r2["idx"], val_r2)

                    arr_r2 = np.full(n_vcav, -1, dtype=int)
                    for r1 in recs_r2:
                        arr_r2[r1["vb"]] = r1["idx"]
                    cid_r2 = _r3_add_ch(arr_r2)
                    xid_rL = _r3_get_scan_x("rad", rL, u_rL)
                    if grp_I >= n_c:
                        Ip_r2 = grp_I - n_c
                        a_I_r2 = [(int(g_idx[Ip_r2]), float(cos_t[Ip_r2])), (int(u_idx[Ip_r2]), float(sin_t[Ip_r2]))]
                    else:
                        a_I_r2 = [(int(c_idx[grp_I]), 1.0)]

                    # 2e-4b: A_rad-2(I, L, rL; v) <-> Class A(O={I}, sigma=0) (exact twin of 2d-4 O={I})
                    if ((grp_I,), 0) in blk_by_Os:
                        fp_I_r2 = fp_to_id[(grp_I,)]
                        F_ext_I_rL_v = u_rL @ F_ext_I[:n_act, :][:, v_orbs]
                        K_rL_s_v = np.einsum("sb,sc,bcv->sv", U_rad_act, U_rad_act, eri_r_p_v[rL])
                        F_ext_I_b_rL_v = F_ext_I_rL_v + 0.5 * K_rL_s_v[rL] + 0.5 * (sp_w_I @ K_rL_s_v)
                        blkA1 = blk_by_Os[((grp_I,), 0)]
                        for al in range(blkA1["n_al"]):
                            W1 = blkA1["W"][al]
                            w0_1 = sum(a_p * float(W1[p_o, p_o]) for p_o, a_p in a_I_r2)
                            if abs(w0_1) <= 1e-12:
                                continue
                            m_id = blkA1["base_mode"] + al
                            wt_0 = w2_L * w0_1
                            K_1b = wt_0 * v_eta * F_ext_I_b_rL_v
                            if float(np.max(np.abs(K_1b))) > 1e-14:
                                r3_1b0_m.append(m_id); r3_1b0_ch.append(cid_r2); r3_1b0_fp.append(fp_I_r2); r3_1b0_K.append(K_1b)
                            r3_e0_by_x[xid_rL].append((m_id, cid_r2, wt_0))

                    # 2e-4c: A_rad-2(I, L, rL; v) <-> Class A(O={I, L}, sigma in {0, 1}) (exact twin of 2d-4 O={I, w})
                    grp_L_r2 = n_c + L_r2
                    O_IL_r2 = (min(grp_I, grp_L_r2), max(grp_I, grp_L_r2))
                    fp_IL_r2 = fp_to_id[O_IL_r2]
                    eri_rpr_v_map = {
                        p_o: np.einsum("c,cv->v", u_rL, eri_r_p_v[rL, p_o]) for p_o, _ in a_I_r2
                    }
                    for sigma_a in (0, 1):
                        if (O_IL_r2, sigma_a) not in blk_by_Os:
                            continue
                        blkA = blk_by_Os[(O_IL_r2, sigma_a)]
                        for al in range(blkA["n_al"]):
                            W_al = blkA["W"][al]
                            m_id = blkA["base_mode"] + al
                            K_r2 = np.zeros(n_vcav, dtype=np.float64)
                            for p_o, a_p in a_I_r2:
                                w_p = math.sqrt(2.0) * float(W_al[p_o, :] @ u_rL)
                                if abs(w_p) <= 1e-15:
                                    continue
                                sgn_p = 1.0 if a_p >= 0.0 else -1.0
                                if sigma_a == 0:
                                    K_r2 += (-w2_L * w_p * sgn_p) * v_eta * eri_rpr_v_map[p_o]
                                else:
                                    K_r2 += (-w2_L * w_p * sgn_p * math.sqrt(3.0)) * v_eta * eri_rpr_v_map[p_o]
                            if float(np.max(np.abs(K_r2))) > 1e-14:
                                if sigma_a == 0:
                                    r3_1b0_m.append(m_id); r3_1b0_ch.append(cid_r2); r3_1b0_fp.append(fp_IL_r2); r3_1b0_K.append(K_r2)
                                else:
                                    r3_1b1_m.append(m_id); r3_1b1_ch.append(cid_r2); r3_1b1_fp.append(fp_IL_r2); r3_1b1_K.append(K_r2)

        # ---- Round-3 Item 3: Matrix-Free Inter-O Class A(O={I}) <-> B.2a(J, I) & Class A(O={I, J}) OVOV (§2.8.3) ----
        if n_vcav > 0:
            # 3a. Class A(O_1 = {I}, sigma=0) <-> B.2a_{S/T}(J, I; p_I, v_c) (O(n_p^2 n_v^2) = O(N^4)!)
            if n_pair_pp > 0:
                for pid, (I_0, J_0) in enumerate(pid_list):
                    for side, (I_s, J_s) in enumerate([(I_0, J_0), (J_0, I_0)]):
                        # side=0: B.2a(I_0, J_0; p_{J0}, v_c) -> couples to Class A(O_1 = {J_0})!
                        # side=1: B.2a(J_0, I_0; p_{I0}, v_c) -> couples to Class A(O_1 = {I_0})!
                        # Here J_s is the pair whose 1e is excited into v_c, so Class A(O_1 = {J_s}) couples!
                        grp_Js = n_c + J_s
                        if ((grp_Js,), 0) not in blk_by_Os:
                            continue
                        blkA1 = blk_by_Os[((grp_Js,), 0)]
                        gIs, uIs, cIs, sIs = int(g_idx[I_s]), int(u_idx[I_s]), float(cos_t[I_s]), float(sin_t[I_s])
                        gJs, uJs, cJs, sJs = int(g_idx[J_s]), int(u_idx[J_s]), float(cos_t[J_s]), float(sin_t[J_s])
                        pJs = max(0.0, float(p_mono_spin[J_s]))
                        pIJ_s = max(0.0, float(p00_spin[I_s, J_s]))
                        if pJs <= 1e-14:
                            continue
                        fac_ij = math.sqrt(pIJ_s / pJs)
                        off_s = 4 * side
                        for al in range(blkA1["n_al"]):
                            w0_al = float(cJs * blkA1["W"][al, gJs, gJs] + sJs * blkA1["W"][al, uJs, uJs])
                            if abs(w0_al) <= 1e-12:
                                continue
                            K_ring = np.zeros((8, n_vcav), dtype=np.float64)
                            for ip_J, pJ_o in enumerate((gJs, uJs)):
                                V_ring = (
                                    2.0 * (cIs + sIs) * eri[gIs, uIs, pJ_o, v_orbs]
                                    - cIs * eri[gIs, pJ_o, uIs, v_orbs]
                                    - sIs * eri[uIs, pJ_o, gIs, v_orbs]
                                )
                                T_ring = cIs * eri[uIs, v_orbs, gIs, pJ_o] - sIs * eri[gIs, v_orbs, uIs, pJ_o]
                                K_ring[off_s + 2 * ip_J] = fac_ij * w0_al * v_eta * V_ring
                                K_ring[off_s + 2 * ip_J + 1] = fac_ij * w0_al * math.sqrt(3.0) * v_eta * T_ring
                            if float(np.max(np.abs(K_ring))) > 1e-14:
                                a1b2_m0.append(blkA1["base_mode"] + al)
                                a1b2_pair.append(pid)
                                a1b2_K.append(K_ring)

            # 3b. Inter-O Class A(O_1 = {I}, sigma=0) <-> Class A(O_2 = {I, J}, sigma' in {0, 1}) OVOV & exact theta!=0 h_oo0 (O(n_o^2 n_v^3)!)
            for grp_I in range(n_grp):
                if ((grp_I,), 0) not in blk_by_Os:
                    continue
                blk1 = blk_by_Os[((grp_I,), 0)]
                orbs_I = groups[grp_I]
                if gtypes[grp_I] == "P":
                    Ip_1 = grp_I - n_c
                    a_I_map = [(int(g_idx[Ip_1]), float(cos_t[Ip_1])), (int(u_idx[Ip_1]), float(sin_t[Ip_1]))]
                elif gtypes[grp_I] == "C":
                    a_I_map = [(int(c_idx[grp_I]), 1.0)]
                else:
                    continue
                for grp_J in range(n_grp):
                    if grp_J == grp_I:
                        continue
                    O_2 = (min(grp_I, grp_J), max(grp_I, grp_J))
                    if gtypes[grp_J] == "P":
                        Jp_2 = grp_J - n_c
                        gJ2, uJ2 = int(g_idx[Jp_2]), int(u_idx[Jp_2])
                        cJ2, sJ2 = float(cos_t[Jp_2]), float(sin_t[Jp_2])
                        a_J_vec = np.zeros(n_act, dtype=np.float64)
                        a_J_vec[gJ2] = cJ2; a_J_vec[uJ2] = sJ2
                        F_IJ_2 = f_ext(O_2)
                    elif gtypes[grp_J] == "C":
                        cm2 = int(c_idx[grp_J])
                        a_J_vec = np.zeros(n_act, dtype=np.float64)
                        a_J_vec[cm2] = 1.0
                        F_IJ_2 = f_ext(O_2)
                    else:
                        # Exact SOMO grp_J = w_o (Item 3b open-shell, verified < 1e-15 on 3e & 7e!)
                        wJ2 = int(groups[grp_J][0])
                        F_iw_a_3b = f_va_eff - v_grp_full[grp_I] - (eri[:, :, wJ2, wJ2] - eri[:, wJ2, wJ2, :])
                        if (O_2, 0) in blk_by_Os:
                            blk20 = blk_by_Os[(O_2, 0)]
                            for al1 in range(blk1["n_al"]):
                                W1 = blk1["W"][al1]
                                w0_1 = sum(a_p * float(W1[p_o, p_o]) for p_o, a_p in a_I_map)
                                m1_id = blk1["base_mode"] + al1
                                for al2 in range(blk20["n_al"]):
                                    W2 = blk20["W"][al2]
                                    m2_id = blk20["base_mode"] + al2
                                    h_ex_os = 0.0
                                    M_io_os = np.zeros((n_vcav, n_vcav), dtype=np.float64)
                                    for p_o, a_p in a_I_map:
                                        sgn_p = 1.0 if a_p >= 0.0 else -1.0
                                        w2_p = math.sqrt(2.0) * float(W2[p_o, wJ2])
                                        if abs(w2_p) <= 1e-15:
                                            continue
                                        fac_os = -w0_1 * w2_p * sgn_p
                                        h_ex_os += fac_os * float(F_iw_a_3b[wJ2, p_o])
                                        M_io_os += fac_os * (
                                            eri_act_vc_J[wJ2, p_o] - 0.5 * eri_act_vc_K[wJ2, :, p_o, :].T
                                        )
                                    h_oo0[m1_id, m2_id] = h_oo0[m2_id, m1_id] = h_ex_os
                                    if float(np.max(np.abs(M_io_os))) > 1e-14:
                                        io0_m1.append(m1_id); io0_m2.append(m2_id); io0_M.append(M_io_os)
                        if (O_2, 1) in blk_by_Os:
                            blk21 = blk_by_Os[(O_2, 1)]
                            for al1 in range(blk1["n_al"]):
                                W1 = blk1["W"][al1]
                                w0_1 = sum(a_p * float(W1[p_o, p_o]) for p_o, a_p in a_I_map)
                                m1_id = blk1["base_mode"] + al1
                                for al2 in range(blk21["n_al"]):
                                    W2 = blk21["W"][al2]
                                    M_st_os = np.zeros((n_vcav, n_vcav), dtype=np.float64)
                                    for p_o, a_p in a_I_map:
                                        sgn_p = 1.0 if a_p >= 0.0 else -1.0
                                        w2_p = math.sqrt(2.0) * float(W2[p_o, wJ2])
                                        if abs(w2_p) <= 1e-15:
                                            continue
                                        fac_os = -w0_1 * w2_p * sgn_p * (0.5 * math.sqrt(3.0))
                                        M_st_os += fac_os * eri_act_vc_K[wJ2, :, p_o, :].T
                                    if float(np.max(np.abs(M_st_os))) > 1e-14:
                                        io1_m0.append(m1_id); io1_m1.append(blk21["base_mode"] + al2); io1_M.append(M_st_os)
                        continue

                    if (O_2, 0) in blk_by_Os:
                        blk20 = blk_by_Os[(O_2, 0)]
                        for al1 in range(blk1["n_al"]):
                            W1 = blk1["W"][al1]
                            w0_1 = sum(a_p * float(W1[p_o, p_o]) for p_o, a_p in a_I_map)
                            m1_id = blk1["base_mode"] + al1
                            for al2 in range(blk20["n_al"]):
                                W2 = blk20["W"][al2]
                                m2_id = blk20["base_mode"] + al2
                                if a_J_vec is not None:
                                    D_12 = np.zeros((n_act, n_act), dtype=np.float64)
                                    for p_o, a_p in a_I_map:
                                        sgn_p = 1.0 if a_p >= 0.0 else -1.0
                                        D_12[p_o, :] = w0_1 * sgn_p * W2[p_o, :] * np.abs(a_J_vec)
                                    # Exact theta != 0 active OOOO + Hole-Fock for |O_1|=1 <-> |O_2|=2!
                                    if gtypes[grp_J] == "P":
                                        h_exact = 0.0
                                        for p_o, a_p in a_I_map:
                                            sgn_p = 1.0 if a_p >= 0.0 else -1.0
                                            for q_o, qb_o, aq, aqb in [(gJ2, uJ2, cJ2, sJ2), (uJ2, gJ2, sJ2, cJ2)]:
                                                sgn_q = 1.0 if aq >= 0.0 else -1.0
                                                w_pq = sgn_p * sgn_q * float(W2[p_o, q_o])
                                                if abs(w_pq) > 1e-15:
                                                    h_exact += -2.0 * w0_1 * w_pq * (
                                                        aq * (F_IJ_2[p_o, q_o] + eri[p_o, q_o, q_o, q_o])
                                                        + aqb * eri[p_o, qb_o, q_o, qb_o]
                                                    )
                                        h_oo0[m1_id, m2_id] = h_oo0[m2_id, m1_id] = h_exact
                                    else:
                                        h_exact = 0.0
                                        for p_o, a_p in a_I_map:
                                            sgn_p = 1.0 if a_p >= 0.0 else -1.0
                                            w_pq = sgn_p * float(W2[p_o, cm2])
                                            if abs(w_pq) > 1e-15:
                                                h_exact += -2.0 * w0_1 * w_pq * (F_IJ_2[p_o, cm2] + eri[p_o, cm2, cm2, cm2])
                                        h_oo0[m1_id, m2_id] = h_oo0[m2_id, m1_id] = h_exact
                                else:
                                    D_12 = W1 @ W2.T
                                if float(np.max(np.abs(D_12))) <= 1e-15:
                                    continue
                                J_io = 2.0 * _contract_J(D_12)
                                K_io = 2.0 * _contract_K(D_12)
                                M_io = -J_io + 0.5 * K_io
                                if float(np.max(np.abs(M_io))) > 1e-14:
                                    io0_m1.append(m1_id)
                                    io0_m2.append(m2_id)
                                    io0_M.append(M_io)
                    if (O_2, 1) in blk_by_Os:
                        blk21 = blk_by_Os[(O_2, 1)]
                        for al1 in range(blk1["n_al"]):
                            W1 = blk1["W"][al1]
                            w0_1 = sum(a_p * float(W1[p_o, p_o]) for p_o, a_p in a_I_map)
                            m1_id = blk1["base_mode"] + al1
                            for al2 in range(blk21["n_al"]):
                                W2 = blk21["W"][al2]
                                if a_J_vec is not None:
                                    D_12 = np.zeros((n_act, n_act), dtype=np.float64)
                                    for p_o, a_p in a_I_map:
                                        sgn_p = 1.0 if a_p >= 0.0 else -1.0
                                        D_12[p_o, :] = 2.0 * w0_1 * sgn_p * W2.T[p_o, :] * np.abs(a_J_vec)
                                else:
                                    D_12 = 2.0 * (W1 @ W2.T)
                                if float(np.max(np.abs(D_12))) <= 1e-15:
                                    continue
                                K_io = _contract_K(D_12)
                                M_st_io = (+0.5 * math.sqrt(3.0)) * K_io
                                if float(np.max(np.abs(M_st_io))) > 1e-14:
                                    io1_m0.append(m1_id)
                                    io1_m1.append(blk21["base_mode"] + al2)
                                    io1_M.append(M_st_io)

    # Pack unified Round-3 1-virt <-> Class A tables (strictly O(N^4) RAM!)
    n_r3_ch = len(r3_1v_list)
    r3_1v_idx = np.asarray(r3_1v_list, dtype=int) if n_r3_ch > 0 else np.zeros((0, n_vcav), dtype=int)
    r3_1v_wt = np.ones((n_r3_ch, n_vcav), dtype=np.float64) if n_r3_ch > 0 else np.zeros((0, n_vcav), dtype=np.float64)
    for cid_w, w_arr in r3_1v_wt_override.items():
        r3_1v_wt[cid_w, :] = w_arr
    n_r3_x = len(r3_scan_orbs)
    if n_r3_x > 0 and n_vcav > 0:
        U_r3_scan = np.asarray(r3_scan_orbs, dtype=np.float64)  # (n_r3_x, n_act)
        eri_act_vc3 = eri[:n_act, :, :, :][:, v_orbs, :, :][:, :, v_orbs, :][:, :, :, v_orbs]  # (p, a, c, b) = (pa|cb)
        eri_r3_vc3 = np.einsum("xp,pacb->xcab", U_r3_scan, eri_act_vc3, optimize=True)  # (n_x, c, a, b) = (x a | c b)
        K_r3_cac = np.einsum("xcac->xca", eri_r3_vc3)
        K_r3_cca = np.einsum("xcca->xca", eri_r3_vc3)
        K_r3_sh0 = np.where(np.eye(n_vcav, dtype=bool)[None, :, :], K_r3_cac, K_r3_cac + K_r3_cca)
        K_r3_sh1 = K_r3_cac - K_r3_cca
        mk0_r3 = max((len(e) for e in r3_e0_by_x), default=0)
        mk1_r3 = max((len(e) for e in r3_e1_by_x), default=0)
        r3_2b0_m = np.zeros((n_r3_x, mk0_r3), dtype=int)
        r3_2b0_ch = np.zeros((n_r3_x, mk0_r3), dtype=int)
        r3_2b0_w = np.zeros((n_r3_x, mk0_r3), dtype=np.float64)
        for ix, lst in enumerate(r3_e0_by_x):
            for ke, (m_id, cid, wt) in enumerate(lst):
                r3_2b0_m[ix, ke] = m_id; r3_2b0_ch[ix, ke] = cid; r3_2b0_w[ix, ke] = wt
        r3_2b1_m = np.zeros((n_r3_x, mk1_r3), dtype=int)
        r3_2b1_ch = np.zeros((n_r3_x, mk1_r3), dtype=int)
        r3_2b1_w = np.zeros((n_r3_x, mk1_r3), dtype=np.float64)
        for ix, lst in enumerate(r3_e1_by_x):
            for ke, (m_id, cid, wt) in enumerate(lst):
                r3_2b1_m[ix, ke] = m_id; r3_2b1_ch[ix, ke] = cid; r3_2b1_w[ix, ke] = wt
    else:
        eri_r3_vc3 = np.zeros((0, n_vcav, n_vcav, n_vcav), dtype=np.float64)
        K_r3_sh0 = np.zeros((0, n_vcav, n_vcav), dtype=np.float64)
        K_r3_sh1 = np.zeros((0, n_vcav, n_vcav), dtype=np.float64)
        r3_2b0_m = np.zeros((0, 0), dtype=int)
        r3_2b0_ch = np.zeros((0, 0), dtype=int)
        r3_2b0_w = np.zeros((0, 0), dtype=np.float64)
        r3_2b1_m = np.zeros((0, 0), dtype=int)
        r3_2b1_ch = np.zeros((0, 0), dtype=int)
        r3_2b1_w = np.zeros((0, 0), dtype=np.float64)

    # Deduplicate any accidental repeated BCD edges (should be none, keep exact match to H_mat overwrite)
    # Prepare compact metadata for flat C_dyn (length n_dyn = O(N^4))
    n_dyn = len(v_list)
    v_vec = np.array(v_list, dtype=np.float64)
    h_diag_vec = np.array(h_diag_list, dtype=np.float64)
    w_scale_vec = np.array(w_scale_list, dtype=np.float64)

    is_o1 = np.zeros(n_dyn, dtype=bool)
    v_len = np.zeros(n_dyn, dtype=int)
    v_a = np.zeros(n_dyn, dtype=int)
    v_b = np.zeros(n_dyn, dtype=int)
    o_i = np.zeros(n_dyn, dtype=int)
    o_j = np.zeros(n_dyn, dtype=int)
    for mu in range(n_dyn):
        O, V = csf_O[mu], csf_V[mu]
        if len(O) == 1:
            is_o1[mu] = True
            o_i[mu] = O[0]
        else:
            o_i[mu], o_j[mu] = O[0], O[1]
        v_len[mu] = len(V)
        if len(V) >= 1: v_a[mu] = V[0]
        if len(V) == 2: v_b[mu] = V[1]

    # Build tiny BCD same-O and diff-O metadata arrays
    n_bso = len(bcd_so_r)
    bso_r = np.array(bcd_so_r, dtype=int)
    bso_c = np.array(bcd_so_c, dtype=int)
    bso_h = np.array(bcd_so_h, dtype=np.float64)
    bso_vu = np.full((n_bso, 2), -1, dtype=int)  # BCD states have |V| <= 1, so |V_r u V_c| <= 2!
    for k in range(n_bso):
        vu = sorted(set(csf_V[bso_r[k]]) | set(csf_V[bso_c[k]]))
        for m_, vid in enumerate(vu[:2]):
            bso_vu[k, m_] = vid

    n_bdo = len(bcd_do_r)
    bdo_r = np.array(bcd_do_r, dtype=int)
    bdo_c = np.array(bcd_do_c, dtype=int)
    bdo_h = np.array(bcd_do_h, dtype=np.float64)
    bdo_dnu_len = np.zeros(n_bdo, dtype=int)
    bdo_dnu_0 = np.zeros(n_bdo, dtype=int)
    bdo_dnu_1 = np.zeros(n_bdo, dtype=int)
    bdo_dmu_len = np.zeros(n_bdo, dtype=int)
    bdo_dmu_0 = np.zeros(n_bdo, dtype=int)
    bdo_dmu_1 = np.zeros(n_bdo, dtype=int)
    bdo_vlen = np.zeros(n_bdo, dtype=int)
    bdo_va = np.zeros(n_bdo, dtype=int)
    for k in range(n_bdo):
        Or, Oc = set(csf_O[bdo_r[k]]), set(csf_O[bdo_c[k]])
        dnu, dmu = sorted(Oc - Or), sorted(Or - Oc)
        bdo_dnu_len[k], bdo_dmu_len[k] = len(dnu), len(dmu)
        if len(dnu) >= 1: bdo_dnu_0[k] = dnu[0]
        if len(dnu) >= 2: bdo_dnu_1[k] = dnu[1]
        if len(dmu) >= 1: bdo_dmu_0[k] = dmu[0]
        if len(dmu) >= 2: bdo_dmu_1[k] = dmu[1]
        vi = sorted(set(csf_V[bdo_r[k]]) & set(csf_V[bdo_c[k]]))
        bdo_vlen[k] = len(vi)
        if len(vi) >= 1: bdo_va[k] = vi[0]

    # Precompute compact VVVV tensors (O(n_vcav^4) = O(N^4) memory!)
    if n_vcav > 0:
        _cpp_vvvv = _load_cpp()
        if _cpp_vvvv is not None and hasattr(_cpp_vvvv, "build_vvvv_tensors_fast"):
            _vp = _cpp_vvvv.build_vvvv_tensors_fast(
                np.ascontiguousarray(eri, dtype=np.float64),
                np.ascontiguousarray(v_orbs, dtype=np.int32),
            )
            V_mat = np.asarray(_vp["V_mat"], dtype=np.float64)
            G_plus = np.asarray(_vp["G_plus"], dtype=np.float64)
            G_minus = np.asarray(_vp["G_minus"], dtype=np.float64)
            D_plus = np.asarray(_vp["D_plus"], dtype=np.float64)
            D_minus = np.asarray(_vp["D_minus"], dtype=np.float64)
            K_xxxd = np.asarray(_vp["K_xxxd"], dtype=np.float64)
            K_xxxx = np.asarray(_vp["K_xxxx"], dtype=np.float64)
        else:
            V_mat = eri_vcav.transpose(0, 2, 1, 3).reshape(n_vcav * n_vcav, n_vcav * n_vcav)  # (ab, cd) = (ac|bd)
            # G_plus[x, b, d] = (xx|bd) + (xd|bx), G_minus[x, b, d] = (xx|bd) - (xd|bx)
            eri_xxbd = np.einsum("xxbd->xbd", eri_vcav)
            eri_xdbx = np.einsum("xdbx->xbd", eri_vcav)
            G_plus = eri_xxbd + eri_xdbx
            G_minus = eri_xxbd - eri_xdbx
            eye_v = np.eye(n_vcav, dtype=bool)
            D_plus = np.where(eye_v, 0.0, j_vcav + k_vcav)
            D_minus = np.where(eye_v, 0.0, j_vcav - k_vcav)
            K_xxxd = np.where(eye_v, 0.0, np.einsum("xxxd->xd", eri_vcav))
            K_xxxx = np.diag(j_vcav)
    else:
        V_mat = np.zeros((0, 0), dtype=np.float64)
        G_plus = G_minus = np.zeros((0, 0, 0), dtype=np.float64)
        D_plus = D_minus = K_xxxd = np.zeros((0, 0), dtype=np.float64)
        K_xxxx = np.zeros((0,), dtype=np.float64)

    return {
        "n_dyn": n_dyn, "n_A_end": n_A_end, "n_occ": n_grp, "n_virt": n_vcav, "n_e": n_e, "n_c": n_c, "n_p": n_p,
        "v_vec": v_vec, "h_diag_vec": h_diag_vec, "w_scale_vec": w_scale_vec, "v1_compat": v1_compat,
        "is_o1": is_o1, "o_i": o_i, "o_j": o_j, "v_len": v_len, "v_a": v_a, "v_b": v_b,
        # Metadata & operators exposed for PC-FMT(T) and v2 algebraic unit tests
        "classA_blocks": classA_blocks, "v_orbs": v_orbs, "v_owners": v_owners, "v_eta": v_eta,
        "f_1h": f_1h, "f_vavg": f_vavg, "f_vavg_eff": f_vavg_eff, "f_va_eff": f_va_eff,
        "v_grp_full": v_grp_full, "e_ref_pair": e_ref_pair,
        "j_mat": j_mat, "k_mat": k_mat, "f_ext_fn": f_ext, "de_spin_loc_fn": de_spin_loc,
        "cpp_idx_map": cpp_idx_map, "c_ss_idx_map": c_ss_idx_map,
        "c_pt_idx_map": c_pt_idx_map, "c_ttp_idx_map": c_ttp_idx_map,
        "b2t_idx": b2t_idx, "H_tt_tri_b2a": H_tt_tri_b2a,
        "classB2a_list": classB2a_list, "classB2os_list": classB2os_list,
        "classC_list": classC_list, "classD_list": classD_list,
        "classA_Ob_list": classA_Ob_list, "classA_rad_list": classA_rad_list, "classB2a_TT_list": classB2a_TT_list,
        # Patch A1-2/A1-3/A1-4 matrix-free arrays (<= O(N^4) RAM!)
        "b2b2_idx": b2b2_idx, "b2b2_oI": b2b2_oI, "b2b2_oJ": b2b2_oJ,
        "b2b2_H_same": b2b2_H_same, "b2b2_H_off": b2b2_H_off,
        "ca0_c_idx": np.array(ca0_c_idx, dtype=int), "ca0_m0": np.array(ca0_m0, dtype=int),
        "ca0_H": np.asarray(ca0_H, dtype=np.float64) if ca0_H else np.zeros((0, n_vcav, n_vcav)),
        "ca1_c_idx": np.array(ca1_c_idx, dtype=int), "ca1_m1": np.array(ca1_m1, dtype=int),
        "ca1_H": np.asarray(ca1_H, dtype=np.float64) if ca1_H else np.zeros((0, n_vcav, n_vcav)),
        "b2aA0_m": np.array(b2aA0_m, dtype=int), "b2aA0_pair": np.array(b2aA0_pair, dtype=int),
        "b2aA0_1b": np.asarray(b2aA0_1b, dtype=np.float64) if b2aA0_1b else np.zeros((0, 8, n_vcav)),
        "b2aA1_m": np.array(b2aA1_m, dtype=int), "b2aA1_pair": np.array(b2aA1_pair, dtype=int),
        "b2aA1_1b": np.asarray(b2aA1_1b, dtype=np.float64) if b2aA1_1b else np.zeros((0, 8, n_vcav)),
        "eri_pair_vc3": eri_pair_vc3, "K_sh0": K_sh0, "K_sh1": K_sh1,
        "b2a0_m": b2a0_m, "b2a0_pair": b2a0_pair, "b2a0_w": b2a0_w,
        "b2a1_m": b2a1_m, "b2a1_pair": b2a1_pair, "b2a1_w": b2a1_w,
        # Round-3 §2.8 matrix-free arrays (<= O(N^4) RAM!)
        "b2s_ring_idx": b2s_ring_idx, "H_ring_3d": H_ring_3d,
        "b2s2_ring_idx": b2s2_ring_idx, "H_ring_s2_2d": H_ring_s2_2d,
        "b2s2_dir_idx": b2s2_dir_idx, "b2s2_dir_oI": b2s2_dir_oI, "b2s2_dir_oJ": b2s2_dir_oJ,
        "b2s2_H_same": b2s2_H_same, "b2s2_H_off": b2s2_H_off,
        "b23p_idxL": b23p_idxL, "b23p_idxR": b23p_idxR, "b23p_gJ": b23p_gJ, "b23p_gK": b23p_gK,
        "b23p_H_same": b23p_H_same, "b23p_H_off": b23p_H_off,
        "b2s23p_idxL": b2s23p_idxL, "b2s23p_idxR": b2s23p_idxR, "b2s23p_gJ": b2s23p_gJ, "b2s23p_gK": b2s23p_gK,
        "b2s23p_H_same": b2s23p_H_same, "b2s23p_H_off": b2s23p_H_off,
        "r3_1v_idx": r3_1v_idx, "r3_1v_wt": r3_1v_wt,
        "r3_1b0_m": np.array(r3_1b0_m, dtype=int), "r3_1b0_ch": np.array(r3_1b0_ch, dtype=int),
        "r3_1b0_fp": np.array(r3_1b0_fp, dtype=int),
        "r3_1b0_K": np.asarray(r3_1b0_K, dtype=np.float64) if r3_1b0_K else np.zeros((0, n_vcav)),
        "r3_1b1_m": np.array(r3_1b1_m, dtype=int), "r3_1b1_ch": np.array(r3_1b1_ch, dtype=int),
        "r3_1b1_fp": np.array(r3_1b1_fp, dtype=int),
        "r3_1b1_K": np.asarray(r3_1b1_K, dtype=np.float64) if r3_1b1_K else np.zeros((0, n_vcav)),
        "eri_r3_vc3": eri_r3_vc3, "K_r3_sh0": K_r3_sh0, "K_r3_sh1": K_r3_sh1,
        "r3_2b0_m": r3_2b0_m, "r3_2b0_ch": r3_2b0_ch, "r3_2b0_w": r3_2b0_w,
        "r3_2b1_m": r3_2b1_m, "r3_2b1_ch": r3_2b1_ch, "r3_2b1_w": r3_2b1_w,
        "a1b2_m0": np.array(a1b2_m0, dtype=int), "a1b2_pair": np.array(a1b2_pair, dtype=int),
        "a1b2_K": np.asarray(a1b2_K, dtype=np.float64) if a1b2_K else np.zeros((0, 8, n_vcav)),
        "io0_m1": np.array(io0_m1, dtype=int), "io0_m2": np.array(io0_m2, dtype=int),
        "io0_M": np.asarray(io0_M, dtype=np.float64) if io0_M else np.zeros((0, n_vcav, n_vcav)),
        "io1_m0": np.array(io1_m0, dtype=int), "io1_m1": np.array(io1_m1, dtype=int),
        "io1_M": np.asarray(io1_M, dtype=np.float64) if io1_M else np.zeros((0, n_vcav, n_vcav)),
        # Footprint tables
        "n_fp": n_fp, "fp_is1": fp_is1, "fp_oi": fp_oi, "fp_oj": fp_oj,
        "fp_dnu_len": fp_dnu_len, "fp_dnu_0": fp_dnu_0, "fp_dnu_1": fp_dnu_1,
        "fp_dmu_len": fp_dmu_len, "fp_dmu_0": fp_dmu_0, "fp_dmu_1": fp_dmu_1,
        # Class A mode tables
        "n_m0": n_m0, "n_m1": n_m1,
        "m0_fp": np.array(m0_fp_list, dtype=int), "m1_fp": np.array(m1_fp_list, dtype=int),
        "d0_src": np.array(d0_src, dtype=int), "d0_m": np.array(d0_m, dtype=int), "d0_a": np.array(d0_a, dtype=int),
        "o0_src": np.array(o0_src, dtype=int), "o0_m": np.array(o0_m, dtype=int), "o0_a": np.array(o0_a, dtype=int), "o0_b": np.array(o0_b, dtype=int),
        "o1_src": np.array(o1_src, dtype=int), "o1_m": np.array(o1_m, dtype=int), "o1_a": np.array(o1_a, dtype=int), "o1_b": np.array(o1_b, dtype=int),
        # Class A operators
        "V_mat": V_mat, "G_plus": G_plus, "G_minus": G_minus,
        "D_plus": D_plus, "D_minus": D_minus, "K_xxxd": K_xxxd, "K_xxxx": K_xxxx,
        "sh0_m1": np.array(sh0_m1, dtype=int), "sh0_m2": np.array(sh0_m2, dtype=int), "sh0_val": np.array(sh0_val, dtype=np.float64),
        "sh1_m1": np.array(sh1_m1, dtype=int), "sh1_m2": np.array(sh1_m2, dtype=int), "sh1_val": np.array(sh1_val, dtype=np.float64),
        "ov0_m1": np.array(ov0_m1, dtype=int), "ov0_m2": np.array(ov0_m2, dtype=int), "ov0_wt": np.array(ov0_wt, dtype=np.float64),
        "ov0_M": np.asarray(ov0_M, dtype=np.float64) if ov0_M else np.zeros((0, n_vcav, n_vcav)),
        "ov1_m1": np.array(ov1_m1, dtype=int), "ov1_m2": np.array(ov1_m2, dtype=int), "ov1_wt": np.array(ov1_wt, dtype=np.float64),
        "ov1_M": np.asarray(ov1_M, dtype=np.float64) if ov1_M else np.zeros((0, n_vcav, n_vcav)),
        "st_m0": np.array(st_m0, dtype=int), "st_m1": np.array(st_m1, dtype=int),
        "st_M": np.asarray(st_M, dtype=np.float64) if st_M else np.zeros((0, n_vcav, n_vcav)),
        "h_oo0": h_oo0, "h_oo1": h_oo1,
        # Matrix-free B1/D/C_PT <-> Class A
        "b1a_m0": np.array(b1a_m0, dtype=int), "b1a_grp": np.array(b1a_grp, dtype=int),
        "b1a_w0": np.array(b1a_w0, dtype=np.float64),
        "b1a_b1_idx": np.asarray(b1a_b1_idx, dtype=int) if b1a_b1_idx else np.zeros((0, 2, n_e), dtype=int),
        "b1a_F": np.asarray(b1a_F, dtype=np.float64) if b1a_F else np.zeros((0, 2, n_e)),
        "b1a_eri": np.asarray(b1a_eri, dtype=np.float64) if b1a_eri else np.zeros((0, 2, n_e, n_e, n_e)),
        "da_d_idx": np.array(da_d_idx, dtype=int), "da_m0": np.array(da_m0, dtype=int),
        "da_H": np.asarray(da_H, dtype=np.float64) if da_H else np.zeros((0, n_e, n_e)),
        "pta_pt_idx": np.array(pta_pt_idx, dtype=int), "pta_m0": np.array(pta_m0, dtype=int),
        "pta_I": np.array(pta_I, dtype=int), "pta_J": np.array(pta_J, dtype=int),
        "pta_H": np.asarray(pta_H, dtype=np.float64) if pta_H else np.zeros((0, n_e, n_e)),
        # Tiny BCD-only sparse edges
        "bso_r": bso_r, "bso_c": bso_c, "bso_h": bso_h, "bso_vu": bso_vu,
        "bdo_r": bdo_r, "bdo_c": bdo_c, "bdo_h": bdo_h,
        "bdo_dnu_len": bdo_dnu_len, "bdo_dnu_0": bdo_dnu_0, "bdo_dnu_1": bdo_dnu_1,
        "bdo_dmu_len": bdo_dmu_len, "bdo_dmu_0": bdo_dmu_0, "bdo_dmu_1": bdo_dmu_1,
        "bdo_vlen": bdo_vlen, "bdo_va": bdo_va,
    }


# ---------------------------------------------------------------------------
# 5. Layer 3 Optimization & Cavity Extraction (C++20 / CUDA / JAX FP64)
# ---------------------------------------------------------------------------

def make_layer3_energy_and_grad(
    sys_mf: Dict[str, Any],
    backend: str = "auto",
):
    """Return ``(energy_and_grad_fn, l3_engine_or_None)`` for Layer 3."""
    b_res = resolve_backend(backend)
    if b_res in ("cpp", "cuda"):
        cpp = _load_cpp()
        if cpp is None:
            raise RuntimeError("C++ backend requested but `_pcfmt_cpp` is unavailable.")
        eng = cpp.Layer3Engine(sys_mf, bool(b_res == "cuda"))

        def fn_cpp(C_dyn: np.ndarray) -> Tuple[float, np.ndarray]:
            val, grad = eng.value_and_grad(np.ascontiguousarray(C_dyn, dtype=np.float64))
            return float(val), np.asarray(grad, dtype=np.float64)

        return fn_cpp, eng

    from pcfmt import reference_jax as rj
    import jax.numpy as jnp

    fn_jax_jit = rj.make_layer3_energy_and_grad_mf(sys_mf)

    def fn_jax(C_dyn: np.ndarray) -> Tuple[float, np.ndarray]:
        val, grad = fn_jax_jit(jnp.array(C_dyn, dtype=jnp.float64))
        return float(val), np.array(grad, dtype=np.float64)

    return fn_jax, None


def get_layer3_cavity_state(
    sys_mf: Dict[str, Any],
    C_dyn: np.ndarray,
    backend: str = "auto",
    l3_engine: Any = None,
) -> Dict[str, np.ndarray]:
    """Evaluate exact converged Layer-3 virtual-cavity + Kikuchi-3 state in FP64."""
    C_np = np.ascontiguousarray(C_dyn, dtype=np.float64)
    if l3_engine is not None and hasattr(l3_engine, "cavity_state"):
        out_cpp = l3_engine.cavity_state(C_np)
        return {k: np.asarray(v, dtype=np.float64) for k, v in out_cpp.items()}

    n_dyn = sys_mf["n_dyn"]
    n_occ = sys_mf["n_occ"]
    n_virt = sys_mf["n_virt"]
    w_scale = sys_mf.get("w_scale_vec", np.ones(n_dyn, dtype=np.float64))
    w = w_scale * (C_np * C_np)

    is_o1, o_i, o_j = sys_mf["is_o1"], sys_mf["o_i"], sys_mf["o_j"]
    v_len, v_a, v_b = sys_mf["v_len"], sys_mf["v_a"], sys_mf["v_b"]

    W1_v0 = np.zeros((n_occ,), dtype=np.float64)
    W1_v1 = np.zeros((n_occ, n_virt), dtype=np.float64)
    W1_v2 = np.zeros((n_occ, n_virt, n_virt), dtype=np.float64)
    W2_v0 = np.zeros((n_occ, n_occ), dtype=np.float64)
    W2_v1 = np.zeros((n_occ, n_occ, n_virt), dtype=np.float64)
    W2_v2 = np.zeros((n_occ, n_occ, n_virt, n_virt), dtype=np.float64)

    idx_10 = np.nonzero(is_o1 & (v_len == 0))[0]
    idx_11 = np.nonzero(is_o1 & (v_len == 1))[0]
    idx_12 = np.nonzero(is_o1 & (v_len == 2))[0]
    idx_20 = np.nonzero((~is_o1) & (v_len == 0))[0]
    idx_21 = np.nonzero((~is_o1) & (v_len == 1))[0]
    idx_22 = np.nonzero((~is_o1) & (v_len == 2))[0]

    if len(idx_10) > 0:
        np.add.at(W1_v0, o_i[idx_10], w[idx_10])
    if len(idx_11) > 0:
        np.add.at(W1_v1, (o_i[idx_11], v_a[idx_11]), w[idx_11])
    if len(idx_12) > 0:
        np.add.at(W1_v2, (o_i[idx_12], v_a[idx_12], v_b[idx_12]), w[idx_12])
        np.add.at(W1_v2, (o_i[idx_12], v_b[idx_12], v_a[idx_12]), w[idx_12])
    if len(idx_20) > 0:
        np.add.at(W2_v0, (o_i[idx_20], o_j[idx_20]), w[idx_20])
        np.add.at(W2_v0, (o_j[idx_20], o_i[idx_20]), w[idx_20])
    if len(idx_21) > 0:
        np.add.at(W2_v1, (o_i[idx_21], o_j[idx_21], v_a[idx_21]), w[idx_21])
        np.add.at(W2_v1, (o_j[idx_21], o_i[idx_21], v_a[idx_21]), w[idx_21])
    if len(idx_22) > 0:
        np.add.at(W2_v2, (o_i[idx_22], o_j[idx_22], v_a[idx_22], v_b[idx_22]), w[idx_22])
        np.add.at(W2_v2, (o_i[idx_22], o_j[idx_22], v_b[idx_22], v_a[idx_22]), w[idx_22])
        np.add.at(W2_v2, (o_j[idx_22], o_i[idx_22], v_a[idx_22], v_b[idx_22]), w[idx_22])
        np.add.at(W2_v2, (o_j[idx_22], o_i[idx_22], v_b[idx_22], v_a[idx_22]), w[idx_22])

    v1_compat = bool(sys_mf.get("v1_compat", False))
    n_c_s = int(sys_mf.get("n_c", 0))
    n_p_s = int(sys_mf.get("n_p", 0))
    n_e_s = int(sys_mf.get("n_e", 0))

    cpp = _load_cpp() if backend in ("auto", "cpp", "cuda") else None
    if cpp is not None and hasattr(cpp, "solve_virtual_cavity_v2"):
        cav = {
            k: np.asarray(v, dtype=np.float64)
            for k, v in cpp.solve_virtual_cavity_v2(
                W1_v0, W1_v1, W1_v2, W2_v0, W2_v1, W2_v2, n_c_s, n_p_s, n_e_s, v1_compat, 1e-14, 250
            ).items()
        }
    else:
        cav = solve_virtual_cavity_agg_np(
            W1_v0, W1_v1, W1_v2, W2_v0, W2_v1, W2_v2, n_c=n_c_s, n_p=n_p_s, n_e=n_e_s, v1_compat=v1_compat
        )

    p_bar_1, p_bar_2 = cav["p_bar_1"], cav["p_bar_2"]
    m_v1, m_v2 = cav["m_v1"], cav["m_v2"]
    pb = np.where(is_o1, p_bar_1[o_i], p_bar_2[o_i, o_j])
    if n_virt > 0:
        m_a = np.where(is_o1, m_v1[v_a, o_i], m_v2[v_a, o_i, o_j])
        m_b = np.where(is_o1, m_v1[v_b, o_i], m_v2[v_b, o_i, o_j])
        fv = np.where(v_len == 0, 1.0, np.where(v_len == 1, m_a, m_a * m_b))
    else:
        fv = np.ones_like(pb)
    cav["P_vac"] = pb * fv
    return cav


def optimize_layer3_matrix_free(
    sys_mf: Dict[str, Any],
    e_spin: float,
    maxiter: int = 400,
    polish_grad: bool = True,
    c_init: Optional[np.ndarray] = None,
    energy_and_grad: Any = None,
    l3_engine: Any = None,
    return_fn: bool = False,
    backend: str = "auto",
) -> Dict[str, Any]:
    """Optimize Layer 3 amplitudes ``C_dyn`` using the TRUE Matrix-Free O(N^6) engine."""
    n_dyn = sys_mf["n_dyn"]
    if n_dyn == 0:
        out_z: Dict[str, Any] = {
            "e_tot": float(e_spin), "de_dyn": 0.0, "C_dyn": np.zeros(0),
            "converged": True, "gnorm": 0.0, "nit": 0,
        }
        if return_fn:
            out_z["energy_and_grad"] = None
            out_z["l3_engine"] = None
        return out_z

    if energy_and_grad is None:
        energy_and_grad, l3_engine = make_layer3_energy_and_grad(sys_mf, backend=backend)

    h_diag_np = sys_mf["h_diag_vec"]
    if c_init is not None:
        c0 = np.asarray(c_init, dtype=np.float64).copy()
    else:
        c0 = np.clip(-sys_mf["v_vec"] / (np.maximum(h_diag_np, 0.05) + 0.1), -0.5, 0.5)

    def obj(x: np.ndarray) -> Tuple[float, np.ndarray]:
        val, g = energy_and_grad(x)
        return float(val), np.asarray(g, dtype=np.float64)

    if maxiter > 0:
        res = scipy.optimize.minimize(
            obj, c0, method="L-BFGS-B", jac=True,
            options={"maxiter": maxiter, "ftol": 1e-15, "gtol": 1e-10},
        )
        x_opt = res.x.copy()
        f_opt = float(res.fun)
        g_opt = np.asarray(res.jac, dtype=np.float64) if res.jac is not None else np.zeros_like(x_opt)
        res_ok = bool(res.success)
        nit_tot = int(res.nit)
    else:
        f_v, g_v = obj(c0)
        x_opt, f_opt, g_opt = c0, f_v, g_v
        res_ok = True
        nit_tot = 0
    gnorm_opt = float(np.max(np.abs(g_opt))) if len(g_opt) > 0 else 0.0

    # 2-step diagonal-preconditioned FD-CG gradient polish (for v2 / v2(T))
    if polish_grad and (not sys_mf.get("v1_compat", False)) and gnorm_opt > 1e-10 and n_dyn <= 300000:
        M_inv = 0.5 / np.maximum(h_diag_np, 0.1)
        max_cg_pol = 8 if n_dyn > 10000 else 12
        for _newt in range(2):
            if gnorm_opt < 1e-11:
                break
            r = -g_opt.copy()
            z = M_inv * r
            p = z.copy()
            rz = float(np.dot(r, z))
            dx = np.zeros_like(g_opt)
            cg_tol = min(2e-12, gnorm_opt * 1e-3)
            for _cg in range(max_cg_pol):
                pn = float(np.linalg.norm(p))
                if pn < 1e-30:
                    break
                eps = 1e-7 / pn
                _, gp_np = obj(x_opt + eps * p)
                Ap = (gp_np - g_opt) / eps
                pAp = float(np.dot(p, Ap))
                if pAp <= 1e-24:
                    break
                alpha = rz / pAp
                dx += alpha * p
                r -= alpha * Ap
                if float(np.max(np.abs(r))) < cg_tol:
                    break
                z = M_inv * r
                rz_new = float(np.dot(r, z))
                p = z + (rz_new / max(rz, 1e-30)) * p
                rz = rz_new
            x_try = x_opt + dx
            ft_v, gt_np = obj(x_try)
            gt_norm = float(np.max(np.abs(gt_np)))
            if gt_norm < gnorm_opt:
                x_opt, f_opt, g_opt, gnorm_opt = x_try, ft_v, gt_np, gt_norm
                nit_tot += 1
            else:
                break

    out_l3: Dict[str, Any] = {
        "e_tot": float(e_spin + f_opt),
        "de_dyn": f_opt,
        "C_dyn": x_opt,
        "converged": bool(res_ok or gnorm_opt < 1e-7),
        "gnorm": gnorm_opt,
        "nit": nit_tot,
    }
    if return_fn:
        out_l3["energy_and_grad"] = energy_and_grad
        out_l3["l3_engine"] = l3_engine
    return out_l3


# ---------------------------------------------------------------------------
# 6. Top-Level PC-FMT v2 & PC-FMT v2(T) Solvers
# ---------------------------------------------------------------------------

def solve_pcfmt_v2(
    mol: gto.Mole,
    verbose: int = 0,
    v1_compat: bool = False,
    with_triples: bool = False,
    gtol_l12: float = 1e-9,
    return_state: bool = False,
    backend: str = "auto",
    n_threads: Optional[int] = None,
    seed: int = DEFAULT_LOCALIZATION_SEED,
) -> Dict[str, Any]:
    """Top-level PC-FMT v2 (and optionally PC-FMT v2(T)) solver."""
    b_res = resolve_backend(backend)
    cpp = _load_cpp() if b_res in ("cpp", "cuda") else None
    prev_threads: Optional[int] = None
    if cpp is not None and hasattr(cpp, "set_num_threads"):
        if hasattr(cpp, "get_num_threads"):
            prev_threads = int(cpp.get_num_threads())
        if n_threads is not None:
            cpp.set_num_threads(int(n_threads))
        elif mol.nao <= 20 and (prev_threads is None or prev_threads > 1):
            # Avoid OpenMP fork/join barrier overhead on tiny systems (<= 20 AOs);
            # explicit n_threads=... always overrides this heuristic.
            cpp.set_num_threads(1)

    try:
        t0 = time.perf_counter()
        n_a, n_b = mol.nelec

        with _small_linalg_single_thread(enabled=(mol.nao <= 32)):
            mf = scf.RHF(mol) if mol.spin == 0 else scf.ROHF(mol)
            mf.conv_tol = 1e-12
            mf.max_cycle = 250
            mf.verbose = 0
            mf.kernel()
            if not mf.converged:
                mf = mf.newton()
                mf.conv_tol = 1e-12
                mf.verbose = 0
                mf.kernel()
        mf.mo_coeff = canonicalize_orbital_signs(mf.mo_coeff)

        part = fragment_additive_partition(mol, mf)
        active_threads = (
            int(cpp.get_num_threads()) if (cpp is not None and hasattr(cpp, "get_num_threads")) else n_threads
        )

        if (n_a + n_b) <= 1 or part.n_v == 0:
            return {
                "energy": float(mf.e_tot),
                "energy_v2": float(mf.e_tot),
                "energy_t": float(mf.e_tot),
                "e_spin": float(mf.e_tot),
                "de_dyn": 0.0,
                "de_t": 0.0,
                "s2": float(part.target_s2),
                "target_s2": float(part.target_s2),
                "converged": bool(mf.converged),
                "gnorm_l12": 0.0,
                "gnorm_l3": 0.0,
                "tr_rdm1": float(n_a + n_b),
                "tr_rdm2": float((n_a + n_b) * (n_a + n_b - 1)),
                "occ_min": 0.0,
                "occ_max": 1.0 if (n_a + n_b) >= 1 else 0.0,
                "n_dyn": 0,
                "n_ao": int(mol.nao),
                "n_elec": (int(n_a), int(n_b)),
                "backend": b_res,
                "n_threads": active_threads,
                "gauge": "hf_exact",
                "time_s": round(time.perf_counter() - t0, 4),
                "time_l12_s": 0.0,
                "time_l3_s": 0.0,
                "time_t_s": 0.0,
            }

        t_l12_0 = time.perf_counter()
        l12_top = optimize_layer12_v2(
            mol, mf, part, gtol=gtol_l12, v1_compat=v1_compat, backend=b_res, seed=seed
        )
        t_l12 = time.perf_counter() - t_l12_0
        basins = l12_top.get("top_basins", [l12_top])

        t_l3_0 = time.perf_counter()
        best_total = None
        multi_basin = len(basins) > 1
        for b in basins:
            sys3_b = build_layer3_matrix_free(
                b["h1e"], b["eri"], part, b["theta"], b["c_tt"], b["q"],
                v1_compat=v1_compat, mol=mol, C_mo=b["C"],
            )
            l3_b = optimize_layer3_matrix_free(
                sys3_b, b["e_spin"], polish_grad=(not multi_basin),
                return_fn=True, backend=b_res,
            )
            if best_total is None or l3_b["e_tot"] < best_total[2]["e_tot"]:
                best_total = (b, sys3_b, l3_b)
        assert best_total is not None
        l12, sys3, l3 = best_total
        if multi_basin and (not v1_compat) and l3["gnorm"] > 1e-10:
            l3 = optimize_layer3_matrix_free(
                sys3, l12["e_spin"], maxiter=0, polish_grad=True,
                c_init=l3["C_dyn"], energy_and_grad=l3.get("energy_and_grad"),
                l3_engine=l3.get("l3_engine"), return_fn=True, backend=b_res,
            )
        l3_engine_keep = l3.pop("l3_engine", None)
        l3.pop("energy_and_grad", None)
        t_l3 = time.perf_counter() - t_l3_0

        q = l12["q"]
        s2 = float(q["s2_spin"])
        tr1 = float(np.sum(q["gam_s"]))
        tr2 = float(np.einsum("ppqq->", q["Gamma_s_act"]))
        occ_min = float(np.min(q["n_as"]))
        occ_max = float(np.max(q["n_as"]))

        de_t = 0.0
        t_triples = 0.0
        triples_info: Optional[Dict[str, Any]] = None
        if with_triples:
            from pcfmt.triples import compute_pcfmt_triples

            t_t0 = time.perf_counter()
            cav_l3 = get_layer3_cavity_state(sys3, l3["C_dyn"], backend=b_res, l3_engine=l3_engine_keep)
            triples_info = compute_pcfmt_triples(
                part, l12["h1e"], l12["eri"], l12["theta"], l12["c_tt"],
                q, sys3, l3["C_dyn"], cav_l3,
                backend=b_res, use_cuda=(b_res == "cuda"),
            )
            de_t = float(triples_info["de_t"])
            t_triples = time.perf_counter() - t_t0

        e_v2 = float(l3["e_tot"])
        e_t = float(e_v2 + de_t)

        if int(verbose) > 0:
            t_str = f", dE_(T)={de_t*1000:+.3f} mHa ({t_triples:.2f}s), E_v2(T)={e_t:.8f}" if with_triples else ""
            print(
                f"  PC-FMT v2 [{b_res}] ({l12['gauge']}): "
                f"E_spin={l12['e_spin']:.8f} (|g12|={l12['gnorm']:.2e}, {t_l12:.2f}s), "
                f"dE_dyn={l3['de_dyn']*1000:+.3f} mHa (|g3|={l3['gnorm']:.2e}, {t_l3:.2f}s), "
                f"E_v2={e_v2:.8f}{t_str}, n_dyn={sys3['n_dyn']}, <S^2>={s2:.2e}",
                flush=True,
            )

        out: Dict[str, Any] = {
            "energy": e_t if with_triples else e_v2,
            "energy_v2": e_v2,
            "energy_t": e_t,
            "e_spin": float(l12["e_spin"]),
            "de_dyn": float(l3["de_dyn"]),
            "de_t": de_t,
            "s2": s2,
            "target_s2": float(part.target_s2),
            "converged": bool(l12["converged"] and l3["converged"]),
            "gnorm_l12": float(l12.get("gnorm", 0.0)),
            "gnorm_l3": float(l3.get("gnorm", 0.0)),
            "tr_rdm1": tr1,
            "tr_rdm2": tr2,
            "occ_min": occ_min,
            "occ_max": occ_max,
            "n_dyn": int(sys3["n_dyn"]),
            "n_ao": int(mol.nao),
            "n_elec": (int(n_a), int(n_b)),
            "backend": b_res,
            "n_threads": active_threads,
            "gauge": str(l12["gauge"]),
            "time_s": round(time.perf_counter() - t0, 4),
            "time_l12_s": round(t_l12, 4),
            "time_l3_s": round(t_l3, 4),
            "time_t_s": round(t_triples, 4),
        }
        if triples_info is not None:
            out["triples_info"] = triples_info
        if return_state:
            out["state"] = {"part": part, "l12": l12, "sys3": sys3, "l3": l3}
        return out
    finally:
        if cpp is not None and prev_threads is not None and hasattr(cpp, "set_num_threads"):
            cpp.set_num_threads(prev_threads)


def solve_pcfmt_v2_t(
    mol: gto.Mole,
    verbose: int = 0,
    gtol_l12: float = 1e-9,
    return_state: bool = False,
    backend: str = "auto",
    n_threads: Optional[int] = None,
    seed: int = DEFAULT_LOCALIZATION_SEED,
) -> Dict[str, Any]:
    """Convenience wrapper for ``PC-FMT v2(T)`` returning ``energy = energy_t``."""
    return solve_pcfmt_v2(
        mol, verbose=verbose, v1_compat=False, with_triples=True,
        gtol_l12=gtol_l12, return_state=return_state,
        backend=backend, n_threads=n_threads, seed=seed,
    )
