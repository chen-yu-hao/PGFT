#!/usr/bin/env python3
"""
Pair-Canonical Fermionic Hypermatching Theory (PC-FMT) — Core Algebraic Engine
==============================================================================
Exact FP64 implementation of the frozen specification in:
    /root/new-DFT/theory_proposal/final_theory.md

Modules:
  1. Automatic Zero-Active-Space Orbital Partition (Section 2.1)
  2. Layer 1 + Layer 2 Exact Spin-Reference Engine (Section 3.1 - 3.3):
     - Exact Pair-Canonical E0, v^TT, H^TT_{IJ,IJ}, H^TT_{IJ,IK}
     - Bayati-Nair + Kikuchi-3 matching marginals (with JAX custom_vjp AD)
     - Exact closed-form 1-RDM gamma^(s) and 2-RDM Gamma^(s) + F^{gen,(s)} + F^{EK,(s)}
  3. Layer 3 Self-Virtual-Excluded Bipartite + Kikuchi-3 Cavity Solver (Section 4.2)
  4. Exact 1x1..4x4 Pair-Hole 2-RDM Metric Diagonalization & Driving Vectors (Section 4.1)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp


# ---------------------------------------------------------------------------
# 1. Orbital Partition (Zero Active Space, Section 2.1)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OrbitalPartition:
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
        """List of spatial MO indices in each occupied group (C, then P, then O)."""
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
    assert n_alpha >= n_beta >= 0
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


# ---------------------------------------------------------------------------
# 2. Kikuchi-3 Matching Marginals (Section 3.2) — NumPy & Differentiable JAX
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


def _bn_step_jax(u: jnp.ndarray, w: jnp.ndarray) -> jnp.ndarray:
    n = w.shape[0]
    wu = w * u.T
    s_i = jnp.sum(wu, axis=1, keepdims=True)
    denom = 1.0 + jnp.maximum(0.0, s_i - wu)
    u_new = 1.0 / denom
    return jnp.where(jnp.eye(n, dtype=bool), 1.0, u_new)


@jax.custom_vjp
def _bayati_nair_fp_jax(w: jnp.ndarray) -> jnp.ndarray:
    n = w.shape[0]
    u0 = jnp.ones((n, n), dtype=jnp.float64)

    def cond_fn(carry):
        u, diff, it = carry
        return jnp.logical_and(diff > 1e-15, it < 500)

    def body_fn(carry):
        u, _, it = carry
        u_next = _bn_step_jax(u, w)
        diff = jnp.max(jnp.abs(u_next - u))
        u_upd = 0.5 * u + 0.5 * u_next
        return (u_upd, diff, it + 1)

    u_star, _, _ = jax.lax.while_loop(cond_fn, body_fn, (u0, jnp.array(1.0), 0))
    return u_star


def _bn_fwd(w):
    u_star = _bayati_nair_fp_jax(w)
    return u_star, (u_star, w)


def _bn_bwd(res, g_u):
    u_star, w = res
    _, vjp_fun = jax.vjp(_bn_step_jax, u_star, w)

    # Solve (I - J_u^T) lam = g_u via contractive damped iteration
    def cond_fn(carry):
        lam, diff, it = carry
        return jnp.logical_and(diff > 1e-15, it < 500)

    def body_fn(carry):
        lam, _, it = carry
        v_u, _ = vjp_fun(lam)
        lam_next = g_u + v_u
        diff = jnp.max(jnp.abs(lam_next - lam))
        lam_upd = 0.5 * lam + 0.5 * lam_next
        return (lam_upd, diff, it + 1)

    lam_star, _, _ = jax.lax.while_loop(cond_fn, body_fn, (g_u, jnp.array(1.0), 0))
    _, g_w = vjp_fun(lam_star)
    return (g_w,)


_bayati_nair_fp_jax.defvjp(_bn_fwd, _bn_bwd)


def kikuchi3_marginals_jax(w: jnp.ndarray) -> Dict[str, jnp.ndarray]:
    """Differentiable FP64 JAX implementation of Kikuchi-3 matching marginals."""
    n = w.shape[0]
    if n == 0:
        z0 = jnp.zeros((0, 0), dtype=jnp.float64)
        return {
            "u_ij": z0,
            "u_k_ij": jnp.zeros((0, 0, 0), dtype=jnp.float64),
            "p00": z0,
            "p_edge": z0,
            "p_mono": jnp.zeros((0,), dtype=jnp.float64),
            "p000": jnp.zeros((0, 0, 0), dtype=jnp.float64),
        }
    if n == 1:
        o1 = jnp.ones((1, 1), dtype=jnp.float64)
        return {
            "u_ij": o1,
            "u_k_ij": jnp.ones((1, 1, 1), dtype=jnp.float64),
            "p00": o1,
            "p_edge": jnp.zeros((1, 1), dtype=jnp.float64),
            "p_mono": jnp.ones((1,), dtype=jnp.float64),
            "p000": jnp.ones((1, 1, 1), dtype=jnp.float64),
        }

    eye = jnp.eye(n, dtype=bool)
    w = 0.5 * (w + w.T)
    w = jnp.where(eye, 0.0, jnp.maximum(w, 0.0))

    u = _bayati_nair_fp_jax(w)
    wu = w * u.T
    s_k = jnp.sum(wu, axis=1)
    denom_kij = 1.0 + jnp.maximum(0.0, s_k[:, None, None] - wu[:, :, None] - wu[:, None, :])
    u_k_ij = 1.0 / denom_kij  # (K, I, J)

    # Vectorized Eq. 95 across all (I, J)
    idx = jnp.arange(n)
    # mask_kij[K, I, J] = True iff K != I and K != J
    mask_kij = (idx[:, None, None] != idx[None, :, None]) & (idx[:, None, None] != idx[None, None, :])
    u_eff = jnp.where(mask_kij, u_k_ij, 0.0)  # (K, I, J)

    # Linear sum over K != I, J: sum_K (w[I, K] + w[J, K]) * u_eff[K, I, J]
    w_ik = w.T[:, :, None]  # (K, I, 1)
    w_jk = w.T[:, None, :]  # (K, 1, J)
    term1 = jnp.sum((w_ik + w_jk) * u_eff, axis=0)  # (I, J)

    # Quadratic sum over K != L, K,L != I, J:
    # A[I, J, K] = w[I, K] * u_eff[K, I, J], B[I, J, L] = w[J, L] * u_eff[L, I, J]
    a_ijk = jnp.transpose(w_ik * u_eff, (1, 2, 0))  # (I, J, K)
    b_ijl = jnp.transpose(w_jk * u_eff, (1, 2, 0))  # (I, J, L)
    u_ijk = jnp.transpose(u_eff, (1, 2, 0))         # (I, J, K)

    # num[I, J, K, L] = A[I, J, K] * B[I, J, L]
    # den[I, J, K, L] = 1 + w[K, L] * u[I, J, K] * u[I, J, L]
    num = a_ijk[:, :, :, None] * b_ijl[:, :, None, :]
    den = 1.0 + w[None, None, :, :] * u_ijk[:, :, :, None] * u_ijk[:, :, None, :]
    kl_mask = ~eye[None, None, :, :]
    term2 = jnp.sum(jnp.where(kl_mask, num / den, 0.0), axis=(2, 3))

    inv_p00 = 1.0 + w + term1 + term2
    p00 = jnp.where(eye, 1.0, 1.0 / inv_p00)
    p_edge = jnp.where(eye, 0.0, w * p00)
    p_mono = 1.0 - jnp.sum(p_edge, axis=1)

    p000 = (
        jnp.transpose(u_k_ij, (1, 2, 0)) * p00[:, :, None]
        + jnp.transpose(u_k_ij, (1, 0, 2)) * p00[:, None, :]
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


# ---------------------------------------------------------------------------
# 3. Layer 1 + Layer 2: Exact E_spin and Exact Spin-Reference RDMs (Section 3)
# ---------------------------------------------------------------------------

def build_layer12_quantities_jax(
    h1e: jnp.ndarray,
    eri: jnp.ndarray,
    e_nuc: float,
    part: OrbitalPartition,
    theta: jnp.ndarray,
    c_tt_utri: jnp.ndarray,
) -> Dict[str, Any]:
    """
    Exact FP64 JAX evaluation of:
      - Layer 1 E_0(theta)
      - Exact TT matrix elements v_IJ^TT, H_{IJ,IJ}^TT, H_{IJ,IK}^TT (Section 3.1)
      - Kikuchi-3 marginals & Layer 2 E_spin (Section 3.2)
      - Exact 1-RDM gamma^(s), spin-free 2-RDM Gamma^(s), F^{gen,(s)}, F^{EK,(s)},
        and exact <S^2> check (Section 3.3).
    """
    n_mo = part.n_mo
    n_p = part.n_p
    c_idx = part.c_idx
    g_idx = part.g_idx
    o_idx = part.o_idx
    u_idx = part.u_idx

    cos_t = jnp.cos(theta)  # (n_p,)
    sin_t = jnp.sin(theta)  # (n_p,)
    n_g = cos_t ** 2
    n_u = sin_t ** 2

    # Spin-resolved Layer-1 natural occupations
    n_a0 = jnp.zeros(n_mo, dtype=jnp.float64)
    n_b0 = jnp.zeros(n_mo, dtype=jnp.float64)
    if part.n_c > 0:
        n_a0 = n_a0.at[c_idx].set(1.0)
        n_b0 = n_b0.at[c_idx].set(1.0)
    if n_p > 0:
        n_a0 = n_a0.at[g_idx].set(n_g).at[u_idx].set(n_u)
        n_b0 = n_b0.at[g_idx].set(n_g).at[u_idx].set(n_u)
    if part.n_s > 0:
        n_a0 = n_a0.at[o_idx].set(1.0)
    gam0 = n_a0 + n_b0  # (n_mo,)

    # Precompute J_pq = (pp|qq) and K_pq = (pq|pq)
    j_mat = jnp.einsum("ppqq->pq", eri)
    k_mat = jnp.einsum("pqpq->pq", eri)

    # Layer-1 energy E_0 (exact closed form)
    # 1e term
    e1 = jnp.sum(gam0 * jnp.diag(h1e))
    # Inter-group Coulomb + exchange: start from full sum then replace diagonal & intrapair
    e2_all = 0.5 * jnp.sum(jnp.outer(gam0, gam0) * j_mat) - 0.5 * jnp.sum(
        (jnp.outer(n_a0, n_a0) + jnp.outer(n_b0, n_b0)) * k_mat
    )
    # Subtract self-group (same orbital p==q) from e2_all:
    # in e2_all, p==q gave 0.5*(gam0^2 - n_a0^2 - n_b0^2)*J_pp = n_a0*n_b0*J_pp
    # True same-orbital 2-RDM: core -> 1*J_cc (matches 1*1); SOMO -> 0 (matches 1*0);
    # pair g_I -> c_I^2 * J_gg (whereas n_a0*n_b0 = c_I^4!), u_I -> s_I^2 * J_uu (vs s_I^4!)
    # Also subtract cross (g_I, u_I) from e2_all:
    # in e2_all, (g_I, u_I) + (u_I, g_I) gave 4*n_g*n_u*J_gu - 2*n_g*n_u*K_gu
    # True intrapair (g_I, u_I) has 0 for J_gu and +2*c_I*s_I*K_gu!
    e2_corr = 0.0
    if n_p > 0:
        j_gg = j_mat[g_idx, g_idx]
        j_uu = j_mat[u_idx, u_idx]
        j_gu = j_mat[g_idx, u_idx]
        k_gu = k_mat[g_idx, u_idx]
        e2_corr = jnp.sum(
            (n_g - n_g ** 2) * j_gg
            + (n_u - n_u ** 2) * j_uu
            - 4.0 * n_g * n_u * j_gu
            + (2.0 * cos_t * sin_t + 2.0 * n_g * n_u) * k_gu
        )
    e0 = e_nuc + e1 + e2_all + e2_corr

    # Layer-2 TT amplitudes matrix c_tt (n_p x n_p symmetric, zero diag)
    c_tt = jnp.zeros((n_p, n_p), dtype=jnp.float64)
    if n_p >= 2:
        iu, ju = np.triu_indices(n_p, k=1)
        c_tt = c_tt.at[iu, ju].set(c_tt_utri).at[ju, iu].set(c_tt_utri)
    w_tt = c_tt ** 2

    # Kikuchi-3 matching marginals
    km = kikuchi3_marginals_jax(w_tt)
    p00 = km["p00"]
    p_edge = km["p_edge"]
    p_mono = km["p_mono"]
    p000 = km["p000"]

    # Exact Layer-2 TT matrix elements (Section 3.1)
    if n_p >= 2:
        # v_IJ^TT (Eq. 75)
        # (u_I g_J | u_J g_I) and (g_I g_J | u_I u_J)
        eri_ugug = eri[u_idx[:, None], g_idx[None, :], u_idx[None, :], g_idx[:, None]]  # (I, J) = (u_I g_J | u_J g_I)
        eri_gguu = eri[g_idx[:, None], g_idx[None, :], u_idx[:, None], u_idx[None, :]]  # (I, J) = (g_I g_J | u_I u_J)
        cc_ss = jnp.outer(cos_t, cos_t) + jnp.outer(sin_t, sin_t)
        cs_sc = jnp.outer(cos_t, sin_t) + jnp.outer(sin_t, cos_t)
        v_tt = math.sqrt(3.0) * (-cc_ss * eri_ugug + cs_sc * eri_gguu)
        v_tt = jnp.where(jnp.eye(n_p, dtype=bool), 0.0, v_tt)

        # Total spin-averaged Fock matrix F^{tot}_{pp} = h_pp + sum_r gam0_r [(pp|rr) - 0.5 (pr|rp)]
        f_tot_diag = jnp.diag(h1e) + j_mat @ gam0 - 0.5 * (k_mat @ gam0)
        # Group-external Fock diagonal for pair I excluding pairs I and J:
        # F^{ext,IJ}_{pp} = f_tot_diag[p] - sum_{r in I or J} gam0_r [(pp|rr) - 0.5 (pr|rp)]
        # Let v_grp[p, K] = 2*n_g[K]*(J_{p,g_K} - 0.5 K_{p,g_K}) + 2*n_u[K]*(J_{p,u_K} - 0.5 K_{p,u_K})
        jk_half = j_mat - 0.5 * k_mat
        v_grp_g = 2.0 * n_g[None, :] * jk_half[:, g_idx] + 2.0 * n_u[None, :] * jk_half[:, u_idx]  # (n_mo, n_p)

        # For each pair I and partner J:
        # F^{ext,IJ}_{g_I, g_I} = f_tot_diag[g_I] - v_grp_g[g_I, I] - v_grp_g[g_I, J]
        f_ext_ij_g = f_tot_diag[g_idx][:, None] - v_grp_g[g_idx, np.arange(n_p)][:, None] - v_grp_g[g_idx, :]
        f_ext_ij_u = f_tot_diag[u_idx][:, None] - v_grp_g[u_idx, np.arange(n_p)][:, None] - v_grp_g[u_idx, :]

        j_gg = j_mat[g_idx, g_idx]
        j_uu = j_mat[u_idx, u_idx]
        j_gu = j_mat[g_idx, u_idx]
        k_gu = k_mat[g_idx, u_idx]

        # Eq. 79: Delta E_I^ST(IJ)
        de_st_ij = (
            (1.0 - 2.0 * n_g)[:, None] * f_ext_ij_g
            + (1.0 - 2.0 * n_u)[:, None] * f_ext_ij_u
            + (j_gu - k_gu - n_g * j_gg - n_u * j_uu - 2.0 * cos_t * sin_t * k_gu)[:, None]
        )

        # Pair-pair term in Eq. 81: sum_{p in I, q in J} [(1 - 4 n_p n_q) J_pq + (0.5 + 2 n_p n_q) K_pq]
        pair_j_gg = j_mat[np.ix_(g_idx, g_idx)]
        pair_j_gu = j_mat[np.ix_(g_idx, u_idx)]
        pair_j_ug = j_mat[np.ix_(u_idx, g_idx)]
        pair_j_uu = j_mat[np.ix_(u_idx, u_idx)]
        pair_k_gg = k_mat[np.ix_(g_idx, g_idx)]
        pair_k_gu = k_mat[np.ix_(g_idx, u_idx)]
        pair_k_ug = k_mat[np.ix_(u_idx, g_idx)]
        pair_k_uu = k_mat[np.ix_(u_idx, u_idx)]

        nn_gg = jnp.outer(n_g, n_g)
        nn_gu = jnp.outer(n_g, n_u)
        nn_ug = jnp.outer(n_u, n_g)
        nn_uu = jnp.outer(n_u, n_u)

        inter_ij = (
            (1.0 - 4.0 * nn_gg) * pair_j_gg + (0.5 + 2.0 * nn_gg) * pair_k_gg
            + (1.0 - 4.0 * nn_gu) * pair_j_gu + (0.5 + 2.0 * nn_gu) * pair_k_gu
            + (1.0 - 4.0 * nn_ug) * pair_j_ug + (0.5 + 2.0 * nn_ug) * pair_k_ug
            + (1.0 - 4.0 * nn_uu) * pair_j_uu + (0.5 + 2.0 * nn_uu) * pair_k_uu
        )

        h_tt_diag = de_st_ij + de_st_ij.T + inter_ij
        h_tt_diag = jnp.where(jnp.eye(n_p, dtype=bool), 0.0, h_tt_diag)

        # Eq. 85: H_{IJ, IK}^TT (depends ONLY on J, K for distinct I, J, K!)
        h_tt_tri_jk = -cc_ss * eri_gguu + cs_sc * eri_ugug
        h_tt_tri_jk = jnp.where(jnp.eye(n_p, dtype=bool), 0.0, h_tt_tri_jk)

        # Eq. 99: E_spin
        # Note: sum_{I < J} = 0.5 * sum_{I != J}
        e_drive_tt = jnp.sum(p00 * v_tt * c_tt)  # 2 * 0.5 = 1
        e_diag_tt = 0.5 * jnp.sum(p_edge * h_tt_diag)

        # Triangle sum: sum_{I, J, K all distinct} p000[I, J, K] * c_tt[I, J] * H_{IJ, IK}^TT * c_tt[I, K]
        if n_p >= 3:
            idx = jnp.arange(n_p)
            distinct_mask = (
                (idx[:, None, None] != idx[None, :, None])
                & (idx[:, None, None] != idx[None, None, :])
                & (idx[None, :, None] != idx[None, None, :])
            )
            e_tri_tt = jnp.sum(
                jnp.where(
                    distinct_mask,
                    p000 * c_tt[:, :, None] * c_tt[:, None, :] * h_tt_tri_jk[None, :, :],
                    0.0,
                )
            )
        else:
            e_tri_tt = jnp.array(0.0, dtype=jnp.float64)

        e_spin = e0 + e_drive_tt + e_diag_tt + e_tri_tt
    else:
        v_tt = jnp.zeros((n_p, n_p), dtype=jnp.float64)
        h_tt_diag = jnp.zeros((n_p, n_p), dtype=jnp.float64)
        h_tt_tri_jk = jnp.zeros((n_p, n_p), dtype=jnp.float64)
        e_spin = e0

    # --- Exact Closed-Form 1-RDM gamma^(s) and 2-RDM Gamma^(s) (Section 3.3) ---
    n_as = jnp.zeros(n_mo, dtype=jnp.float64)
    n_bs = jnp.zeros(n_mo, dtype=jnp.float64)
    if part.n_c > 0:
        n_as = n_as.at[c_idx].set(1.0)
        n_bs = n_bs.at[c_idx].set(1.0)
    if n_p > 0:
        ng_s = p_mono * n_g + 0.5 * (1.0 - p_mono)
        nu_s = p_mono * n_u + 0.5 * (1.0 - p_mono)
        n_as = n_as.at[g_idx].set(ng_s).at[u_idx].set(nu_s)
        n_bs = n_bs.at[g_idx].set(ng_s).at[u_idx].set(nu_s)
    if part.n_s > 0:
        n_as = n_as.at[o_idx].set(1.0)
    gam_s = n_as + n_bs  # diagonal 1-RDM (n_mo,)

    # Build full spin-free 2-RDM Gamma^(s)[p, q, r, s] in chemists' convention:
    # Gamma_{pq, rs} = sum_{sigma, tau} <a^+_{p sigma} a^+_{r tau} a_{s tau} a_{q sigma}>
    # Start from inter-group default: Gamma_{pp, qq} = gam_s[p]*gam_s[q], Gamma_{pq, qp} = -(n_as[p]*n_as[q] + n_bs[p]*n_bs[q])
    Gamma_s = jnp.zeros((n_mo, n_mo, n_mo, n_mo), dtype=jnp.float64)
    idx_m = np.arange(n_mo)
    # Set all p, q Coulomb & Exchange initially (then overwrite same-group and pair-pair blocks)
    coul_mat = jnp.outer(gam_s, gam_s)
    exch_mat = -(jnp.outer(n_as, n_as) + jnp.outer(n_bs, n_bs))

    # Overwrite pair-pair (I != J) Coulomb & Exchange (Block 2, Eqs. 118-119)
    if n_p >= 2:
        # Pair-orbital arrays of length 2*n_p: first g_idx, then u_idx
        p_orbs = np.concatenate([g_idx, u_idx])
        p_ids = np.concatenate([np.arange(n_p), np.arange(n_p)])
        n_p0 = jnp.concatenate([n_g, n_u])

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
        # Scatter into coul_mat / exch_mat for I != J
        ii_idx, jj_idx = np.meshgrid(p_orbs, p_orbs, indexing="ij")
        coul_mat = coul_mat.at[ii_idx, jj_idx].set(jnp.where(diff_pair, pp_coul, coul_mat[ii_idx, jj_idx]))
        exch_mat = exch_mat.at[ii_idx, jj_idx].set(jnp.where(diff_pair, pp_exch, exch_mat[ii_idx, jj_idx]))

    # Zero out same-orbital and same-pair entries in coul_mat / exch_mat before scattering Block 1
    same_grp = np.eye(n_mo, dtype=bool)
    for i in range(n_p):
        gi, ui = int(g_idx[i]), int(u_idx[i])
        same_grp[gi, ui] = True
        same_grp[ui, gi] = True
    coul_mat = jnp.where(same_grp, 0.0, coul_mat)
    exch_mat = jnp.where(same_grp, 0.0, exch_mat)

    # Scatter inter-group Coulomb Gamma[p, p, q, q] and Exchange Gamma[p, q, q, p]
    p_grid, q_grid = np.meshgrid(idx_m, idx_m, indexing="ij")
    Gamma_s = Gamma_s.at[p_grid, p_grid, q_grid, q_grid].add(coul_mat)
    Gamma_s = Gamma_s.at[p_grid, q_grid, q_grid, p_grid].add(exch_mat)

    # Block 1: Unpaired core (Gamma_{cc,cc} = 2) and Intrapair (Eqs. 113-114)
    if part.n_c > 0:
        Gamma_s = Gamma_s.at[c_idx, c_idx, c_idx, c_idx].set(2.0)
    if n_p > 0:
        Gamma_s = Gamma_s.at[g_idx, g_idx, g_idx, g_idx].set(2.0 * p_mono * n_g)
        Gamma_s = Gamma_s.at[u_idx, u_idx, u_idx, u_idx].set(2.0 * p_mono * n_u)
        val_gu = 2.0 * p_mono * cos_t * sin_t
        Gamma_s = Gamma_s.at[g_idx, u_idx, g_idx, u_idx].set(val_gu)
        Gamma_s = Gamma_s.at[u_idx, g_idx, u_idx, g_idx].set(val_gu)
        om_p = 1.0 - p_mono
        Gamma_s = Gamma_s.at[g_idx, g_idx, u_idx, u_idx].set(om_p)
        Gamma_s = Gamma_s.at[u_idx, u_idx, g_idx, g_idx].set(om_p)
        Gamma_s = Gamma_s.at[g_idx, u_idx, u_idx, g_idx].set(-om_p)
        Gamma_s = Gamma_s.at[u_idx, g_idx, g_idx, u_idx].set(-om_p)

    # Block 3: Inter-pair off-diagonal spin-exchange (Eqs. 121-123, patched!)
    if n_p >= 2:
        A_ij = 2.0 * math.sqrt(3.0) * p00 * c_tt  # (n_p, n_p)
        if n_p >= 3:
            idx = jnp.arange(n_p)
            # B_{IJ} = 2 * sum_{K != I, J} p000[I, J, K] * c_tt[K, I] * c_tt[K, J]
            mask_ijk = (
                (idx[:, None, None] != idx[None, :, None])
                & (idx[:, None, None] != idx[None, None, :])
                & (idx[None, :, None] != idx[None, None, :])
            )
            B_ij = 2.0 * jnp.sum(
                jnp.where(mask_ijk, p000 * c_tt.T[None, :, :] * c_tt.T[:, None, :], 0.0),
                axis=2,
            )
            # Note: p000[I, J, K] * c_tt[K, I] * c_tt[K, J] summed over K (axis=2)!
            B_ij = 2.0 * jnp.sum(
                jnp.where(
                    mask_ijk,
                    p000 * c_tt[:, None, :] * c_tt[None, :, :],  # c_tt[I, K] * c_tt[J, K]
                    0.0,
                ),
                axis=2,
            )
        else:
            B_ij = jnp.zeros((n_p, n_p), dtype=jnp.float64)

        cc_ss = jnp.outer(cos_t, cos_t) + jnp.outer(sin_t, sin_t)
        cs_sc = jnp.outer(cos_t, sin_t) + jnp.outer(sin_t, cos_t)

        # Eq. 122 & 123: for I != J
        val_ugug = -0.5 * A_ij * cc_ss + 0.5 * B_ij * cs_sc
        val_gguu = +0.5 * A_ij * cs_sc - 0.5 * B_ij * cc_ss
        eye_p = jnp.eye(n_p, dtype=bool)
        val_ugug = jnp.where(eye_p, 0.0, val_ugug)
        val_gguu = jnp.where(eye_p, 0.0, val_gguu)

        # Scatter all 8 elements per unordered pair I < J (i.e. 4 per ordered I != J):
        # For ordered (I, J) with I != J:
        #   Gamma[u_I, g_J, u_J, g_I] = val_ugug[I, J]
        #   Gamma[g_I, u_J, g_J, u_I] = val_ugug[I, J]
        #   Gamma[g_I, g_J, u_J, u_I] = val_gguu[I, J]
        #   Gamma[u_I, u_J, g_J, g_I] = val_gguu[I, J]
        # Check: summing over all ordered I != J covers ALL 8 elements per unordered I < J exactly ONCE!
        I_m, J_m = np.meshgrid(np.arange(n_p), np.arange(n_p), indexing="ij")
        gI, uI = g_idx[I_m], u_idx[I_m]
        gJ, uJ = g_idx[J_m], u_idx[J_m]
        Gamma_s = Gamma_s.at[uI, gJ, uJ, gI].add(val_ugug)
        Gamma_s = Gamma_s.at[gI, uJ, gJ, uI].add(val_ugug)
        Gamma_s = Gamma_s.at[gI, gJ, uJ, uI].add(val_gguu)
        Gamma_s = Gamma_s.at[uI, uJ, gJ, gI].add(val_gguu)

    # Verify E_spin from RDMs & Generalized Fock (Eq. 131)
    e_spin_rdm = e_nuc + jnp.sum(gam_s * jnp.diag(h1e)) + 0.5 * jnp.einsum("pqrs,pqrs->", Gamma_s, eri)
    n_tot = float(part.n_alpha + part.n_beta)
    s2_spin = -0.25 * n_tot * (n_tot - 4.0) - 0.5 * jnp.einsum("pqqp->", Gamma_s)

    # F^{gen,(s)}_{pq} = h_{pq} * gam_s[q] + sum_{r,s,t} (pr|st) * Gamma^(s)_{qr,st}
    f_gen = h1e * gam_s[None, :] + jnp.einsum("prst,qrst->pq", eri, Gamma_s)

    # Extended-Koopmans hole Fock (Eq. 241) on occupied+active space (gam_s > 1e-12)
    safe_sqrt = jnp.sqrt(jnp.maximum(gam_s, 1e-30))
    f_ek = jnp.where(
        jnp.outer(gam_s > 1e-12, gam_s > 1e-12),
        f_gen / jnp.outer(safe_sqrt, safe_sqrt),
        0.0,
    )

    # Spin-averaged & spin-resolved external virtual Fock (Eq. 239)
    f_virt_avg = h1e + jnp.einsum("r,pqrr->pq", gam_s, eri) - 0.5 * jnp.einsum("r,prrq->pq", gam_s, eri)
    f_virt_a = h1e + jnp.einsum("r,pqrr->pq", gam_s, eri) - jnp.einsum("r,prrq->pq", n_as, eri)
    f_virt_b = h1e + jnp.einsum("r,pqrr->pq", gam_s, eri) - jnp.einsum("r,prrq->pq", n_bs, eri)

    return {
        "e0": e0,
        "e_spin": e_spin,
        "e_spin_rdm": e_spin_rdm,
        "s2_spin": s2_spin,
        "v_tt": v_tt,
        "h_tt_diag": h_tt_diag,
        "h_tt_tri_jk": h_tt_tri_jk,
        "p00": p00,
        "p_edge": p_edge,
        "p_mono": p_mono,
        "p000": p000,
        "n_as": n_as,
        "n_bs": n_bs,
        "gam_s": gam_s,
        "Gamma_s": Gamma_s,
        "f_gen": f_gen,
        "f_ek": f_ek,
        "f_virt_avg": f_virt_avg,
        "f_virt_a": f_virt_a,
        "f_virt_b": f_virt_b,
    }


# ---------------------------------------------------------------------------
# 4. Layer 3 Self-Virtual-Excluded Bipartite + Kikuchi-3 Cavity (Section 4.2)
# ---------------------------------------------------------------------------

def solve_virtual_cavity_np(
    n_occ: int,
    n_virt: int,
    edges: List[Tuple[Tuple[int, ...], Tuple[int, ...], float]],
    tol: float = 1e-14,
    max_iter: int = 300,
    damping: float = 0.5,
) -> Dict[str, Any]:
    """
    Exact reference solver for Section 4.2 (Self-Edge-Free Bipartite + Kikuchi-3
    Virtual-Cavity Contraction) on an arbitrary list of dynamic hyperedges:
        edges[mu] = (O_tuple, V_tuple, w_mu)
    where O_tuple is a sorted tuple of 1 or 2 occupied-group indices in [0, n_occ),
    V_tuple is a sorted tuple of DISTINCT virtual indices in [0, n_virt) (0, 1, or 2),
    and w_mu = C_mu^2 >= 0.

    Returns exact P_vac[mu], Q[mu, nu], and all intermediate cavity messages.
    """
    # Map occupied footprints O -> integer index:
    #   0 .. n_occ-1 : singleton (I,)
    #   pairs (I, J) with I < J
    pair_list = [(i, j) for i in range(n_occ) for j in range(i + 1, n_occ)]
    pair_to_idx = {p: k for k, p in enumerate(pair_list)}
    n_pairs = len(pair_list)

    # Messages:
    #   m_v_to_1[a, I]   = m_{a -> {I}}
    #   m_v_to_2[a, k]   = m_{a -> {I, J}}
    #   m_1_to_v[I, a]   = m_{{I} -> \a}
    #   m_2_to_v[k, a]   = m_{{I, J} -> \a}
    m_v_to_1 = np.ones((n_virt, n_occ), dtype=np.float64)
    m_v_to_2 = np.ones((n_virt, n_pairs), dtype=np.float64)
    m_1_to_v = np.ones((n_occ, n_virt), dtype=np.float64)
    m_2_to_v = np.ones((n_pairs, n_virt), dtype=np.float64)

    def get_m_v_to_O(a: int, O: Tuple[int, ...]) -> float:
        if len(O) == 1:
            return float(m_v_to_1[a, O[0]])
        return float(m_v_to_2[a, pair_to_idx[O]])

    def get_m_O_to_v(O: Tuple[int, ...], a: int) -> float:
        if len(O) == 1:
            return float(m_1_to_v[O[0], a])
        return float(m_2_to_v[pair_to_idx[O], a])

    W1 = np.zeros(n_occ, dtype=np.float64)
    W1_a = np.zeros((n_occ, n_virt), dtype=np.float64)
    W2 = np.zeros((n_occ, n_occ), dtype=np.float64)
    W2_a = np.zeros((n_occ, n_occ, n_virt), dtype=np.float64)
    km = kikuchi3_marginals_np(np.zeros((n_occ, n_occ)))

    for _ in range(max_iter):
        # Step 1: Virtual cavity messages L_{O', a} -> m_{a -> O} (Eqs. 202-204)
        L1 = np.zeros((n_occ, n_virt), dtype=np.float64)
        L2 = np.zeros((n_pairs, n_virt), dtype=np.float64)

        for O, V, w_mu in edges:
            if w_mu == 0.0 or len(V) == 0:
                continue
            for a in V:
                prod_other = 1.0
                for b in V:
                    if b != a:
                        prod_other *= get_m_v_to_O(b, O)
                contrib = get_m_O_to_v(O, a) * w_mu * prod_other
                if len(O) == 1:
                    L1[O[0], a] += contrib
                else:
                    L2[pair_to_idx[O], a] += contrib

        R_tot = np.sum(L1, axis=0) + np.sum(L2, axis=0)  # (n_virt,)
        R_I = L1.copy()  # (n_occ, n_virt)
        for k, (i, j) in enumerate(pair_list):
            R_I[i] += L2[k]
            R_I[j] += L2[k]

        m_v_to_1_new = 1.0 / (1.0 + np.maximum(0.0, R_tot[:, None] - R_I.T))
        m_v_to_2_new = np.ones((n_virt, n_pairs), dtype=np.float64)
        for k, (i, j) in enumerate(pair_list):
            denom = 1.0 + np.maximum(0.0, R_tot - R_I[i] - R_I[j] + L2[k])
            m_v_to_2_new[:, k] = 1.0 / denom

        # Step 2: Pauli-screened occupied block weights & self-virtual subsums (Eqs. 209-211)
        W1.fill(0.0)
        W1_a.fill(0.0)
        W2.fill(0.0)
        W2_a.fill(0.0)

        for O, V, w_mu in edges:
            if w_mu == 0.0:
                continue
            gam = 1.0
            for a in V:
                gam *= m_v_to_1_new[a, O[0]] if len(O) == 1 else m_v_to_2_new[a, pair_to_idx[O]]
            wg = w_mu * gam
            if len(O) == 1:
                i = O[0]
                W1[i] += wg
                for a in V:
                    W1_a[i, a] += wg
            else:
                i, j = O
                W2[i, j] += wg
                W2[j, i] += wg
                for a in V:
                    W2_a[i, j, a] += wg
                    W2_a[j, i, a] += wg

        one_p_W1 = 1.0 + W1
        denom_ij = np.outer(one_p_W1, one_p_W1)
        w_tilde = W2 / denom_ij
        np.fill_diagonal(w_tilde, 0.0)
        w_tilde_a = W2_a / denom_ij[:, :, None]

        # Step 3: Kikuchi-3 occupied matching marginals (Eq. 214)
        km = kikuchi3_marginals_np(w_tilde, tol=tol)
        u_ij = km["u_ij"]
        u_k_ij = km["u_k_ij"]
        p00 = km["p00"]

        # Step 4: Exact self-virtual-excluded occupied cavity messages (Eqs. 219-220)
        W1_ex = np.maximum(0.0, W1[:, None] - W1_a)          # (n_occ, n_virt)
        W2_ex = np.maximum(0.0, W2[:, :, None] - W2_a)       # (n_occ, n_occ, n_virt)

        # Eq. 219: m_{{I} -> \a} = 1 / (1 + W_I^{\a} + sum_{J != I} (W_{IJ}^{\a} / (1 + W_J^{\a})) * u_{J -> I})
        m_1_to_v_new = np.ones((n_occ, n_virt), dtype=np.float64)
        for a in range(n_virt):
            ratio = W2_ex[:, :, a] / (1.0 + W1_ex[None, :, a])
            np.fill_diagonal(ratio, 0.0)
            s_j = np.sum(ratio * u_ij.T, axis=1)  # u_ij.T[I, J] = u_{J -> I}
            m_1_to_v_new[:, a] = 1.0 / (1.0 + W1_ex[:, a] + s_j)

        # Eq. 220: m_{{I, J} -> \a}
        m_2_to_v_new = np.ones((n_pairs, n_virt), dtype=np.float64)
        for k, (i, j) in enumerate(pair_list):
            inv_p00_ij = 1.0 / p00[i, j]
            for a in range(n_virt):
                sub_k = 0.0
                for kk in range(n_occ):
                    if kk != i and kk != j:
                        sub_k += (w_tilde_a[i, kk, a] + w_tilde_a[j, kk, a]) * u_k_ij[kk, i, j]
                bracket = max(1.0, inv_p00_ij - w_tilde_a[i, j, a] - sub_k)
                m_2_to_v_new[k, a] = 1.0 / ((1.0 + W1_ex[i, a]) * (1.0 + W1_ex[j, a]) * bracket)

        diff = max(
            float(np.max(np.abs(m_v_to_1_new - m_v_to_1))) if n_virt > 0 and n_occ > 0 else 0.0,
            float(np.max(np.abs(m_v_to_2_new - m_v_to_2))) if n_virt > 0 and n_pairs > 0 else 0.0,
            float(np.max(np.abs(m_1_to_v_new - m_1_to_v))) if n_virt > 0 and n_occ > 0 else 0.0,
            float(np.max(np.abs(m_2_to_v_new - m_2_to_v))) if n_virt > 0 and n_pairs > 0 else 0.0,
        )
        m_v_to_1 = (1.0 - damping) * m_v_to_1 + damping * m_v_to_1_new
        m_v_to_2 = (1.0 - damping) * m_v_to_2 + damping * m_v_to_2_new
        m_1_to_v = (1.0 - damping) * m_1_to_v + damping * m_1_to_v_new
        m_2_to_v = (1.0 - damping) * m_2_to_v + damping * m_2_to_v_new
        if diff < tol:
            break

    # Final converged marginals
    p_bar_1 = km["p_mono"] / (1.0 + W1)
    p_bar_2 = km["p00"] / np.outer(1.0 + W1, 1.0 + W1)

    n_edges = len(edges)
    P_vac = np.zeros(n_edges, dtype=np.float64)
    for idx_e, (O, V, _) in enumerate(edges):
        pb = p_bar_1[O[0]] if len(O) == 1 else p_bar_2[O[0], O[1]]
        prod_v = 1.0
        for a in V:
            prod_v *= m_v_to_1[a, O[0]] if len(O) == 1 else m_v_to_2[a, pair_to_idx[O]]
        P_vac[idx_e] = pb * prod_v

    # Compute exact Q_{mu, nu} matrix (Eq. 225) for unit testing & small systems
    # Precompute R_tot, R_I, L2 at fixed point for arbitrary O_union virtual messages
    L1 = np.zeros((n_occ, n_virt), dtype=np.float64)
    L2 = np.zeros((n_pairs, n_virt), dtype=np.float64)
    for O, V, w_mu in edges:
        if w_mu == 0.0 or len(V) == 0:
            continue
        for a in V:
            prod_other = 1.0
            for b in V:
                if b != a:
                    prod_other *= get_m_v_to_O(b, O)
            contrib = get_m_O_to_v(O, a) * w_mu * prod_other
            if len(O) == 1:
                L1[O[0], a] += contrib
            else:
                L2[pair_to_idx[O], a] += contrib

    def m_virt_given_Oset(a: int, O_set: set) -> float:
        # Exclude ALL O' with O' cap O_set != empty
        s = 0.0
        for i in range(n_occ):
            if i not in O_set:
                s += L1[i, a]
        for k, (i, j) in enumerate(pair_list):
            if i not in O_set and j not in O_set:
                s += L2[k, a]
        return 1.0 / (1.0 + max(0.0, s))

    def m_occ_excluding_Vset(O_y: Tuple[int, ...], V_shared: set, O_ref: Tuple[int, ...]) -> float:
        if len(V_shared) == 0:
            # Pure occupied cavity message u_{y -> O_ref}
            if len(O_y) == 1:
                y = O_y[0]
                if len(O_ref) == 1:
                    return float(km["u_ij"][y, O_ref[0]]) / (1.0 + W1[y])
                else:
                    return float(km["u_k_ij"][y, O_ref[0], O_ref[1]]) / (1.0 + W1[y])
            else:
                # 2-vertex occupied block excluding O_ref
                y1, y2 = O_y
                return float(p_bar_2[y1, y2])
        if len(V_shared) == 1:
            a = next(iter(V_shared))
            return get_m_O_to_v(O_y, a)
        # Multiple shared virtuals: exclude all edges touching any a in V_shared
        if len(O_y) == 1:
            y = O_y[0]
            w_ex = W1[y]
            for O_e, V_e, w_mu in edges:
                if O_e == (y,) and any(a in V_shared for a in V_e):
                    gam = 1.0
                    for b in V_e:
                        gam *= m_v_to_1[b, y]
                    w_ex -= w_mu * gam
            return 1.0 / (1.0 + max(0.0, w_ex))
        else:
            # Conservative product of single-virtual exclusions
            val = 1.0
            for a in V_shared:
                val = max(val, get_m_O_to_v(O_y, a))
            return val

    Q = np.zeros((n_edges, n_edges), dtype=np.float64)
    for mu in range(n_edges):
        Q[mu, mu] = P_vac[mu]
        O_mu, V_mu, _ = edges[mu]
        set_O_mu, set_V_mu = set(O_mu), set(V_mu)
        for nu in range(mu + 1, n_edges):
            O_nu, V_nu, _ = edges[nu]
            set_O_nu, set_V_nu = set(O_nu), set(V_nu)
            O_union = set_O_mu | set_O_nu
            V_inter = set_V_mu & set_V_nu

            # Factor from mu -> nu
            f_mu = P_vac[mu]
            for y in set_V_nu - set_V_mu:
                f_mu *= m_virt_given_Oset(y, O_union)
            O_diff_nu = tuple(sorted(set_O_nu - set_O_mu))
            if O_diff_nu:
                f_mu *= m_occ_excluding_Vset(O_diff_nu, V_inter, O_mu)

            # Factor from nu -> mu
            f_nu = P_vac[nu]
            for x in set_V_mu - set_V_nu:
                f_nu *= m_virt_given_Oset(x, O_union)
            O_diff_mu = tuple(sorted(set_O_mu - set_O_nu))
            if O_diff_mu:
                f_nu *= m_occ_excluding_Vset(O_diff_mu, V_inter, O_nu)

            q_val = math.sqrt(max(0.0, f_mu * f_nu))
            Q[mu, nu] = q_val
            Q[nu, mu] = q_val

    return {
        "P_vac": P_vac,
        "Q": Q,
        "m_v_to_1": m_v_to_1,
        "m_v_to_2": m_v_to_2,
        "m_1_to_v": m_1_to_v,
        "m_2_to_v": m_2_to_v,
        "p_bar_1": p_bar_1,
        "p_bar_2": p_bar_2,
        "W1": W1,
        "W2": W2,
        "km": km,
    }


# ---------------------------------------------------------------------------
# 5. Pair-Hole 2-RDM Metric Diagonalization & Class-A Driving Vectors (§4.1.A)
# ---------------------------------------------------------------------------

def build_classA_metric_and_v_np(
    Gamma_s: np.ndarray,
    eri: np.ndarray,
    part: OrbitalPartition,
    eig_tol: float = 1e-10,
) -> Dict[str, Any]:
    """
    Exact 1x1 to 4x4 pair-hole 2-RDM metric M^{(O, sigma)} diagonalization
    (Eqs. 151, 157, 158) for every occupied-group footprint O = {A} and O = {A, B}.
    Zero 3-RDMs! Handles closed-shell AND open-shell (S-S, O-S) automatically!
    """
    groups = part.occ_group_orbitals
    n_grp = len(groups)
    e_idx = part.e_idx
    n_e = part.n_e

    # Unordered virtual pairs for sigma=0 (a <= b) and sigma=1 (a < b)
    a0, b0 = np.triu_indices(n_e, k=0)
    a1, b1 = np.triu_indices(n_e, k=1)

    blocks = []

    def process_footprint(O_tuple: Tuple[int, ...], orb_pairs_0: List[Tuple[int, int]], orb_pairs_1: List[Tuple[int, int]]):
        # Singlet channel sigma=0
        if len(orb_pairs_0) > 0 and len(a0) > 0:
            n0 = len(orb_pairs_0)
            M0 = np.zeros((n0, n0), dtype=np.float64)
            for idx1, (p, q) in enumerate(orb_pairs_0):
                fpq = math.sqrt(1.0 + (1.0 if p == q else 0.0))
                for idx2, (r, s) in enumerate(orb_pairs_0):
                    frs = math.sqrt(1.0 + (1.0 if r == s else 0.0))
                    M0[idx1, idx2] = (Gamma_s[p, r, q, s] + Gamma_s[p, s, q, r]) / (2.0 * fpq * frs)
            M0 = 0.5 * (M0 + M0.T)
            evals, evecs = np.linalg.eigh(M0)
            keep = evals > eig_tol
            if np.any(keep):
                g_keep = evals[keep]
                U_keep = evecs[:, keep]  # (n0, n_alpha)
                # Build integral table I0[idx_rs, idx_ab] = [(r e_a|s e_b) + (r e_b|s e_a)] / sqrt((1+d_ab)(1+d_rs))
                ea = e_idx[a0]
                eb = e_idx[b0]
                fab = np.sqrt(1.0 + (a0 == b0).astype(np.float64))
                I0 = np.zeros((n0, len(a0)), dtype=np.float64)
                for idx2, (r, s) in enumerate(orb_pairs_0):
                    frs = math.sqrt(1.0 + (1.0 if r == s else 0.0))
                    I0[idx2, :] = (eri[r, ea, s, eb] + eri[r, eb, s, ea]) / (fab * frs)
                # Note: U_keep^T @ M0 = diag(g_keep) @ U_keep^T, so (1/sqrt(g)) U^T M0 I0 = sqrt(g) U^T I0!
                v0 = (np.sqrt(g_keep)[:, None]) * (U_keep.T @ I0)  # (n_alpha, n_ab0)
                blocks.append({
                    "O": O_tuple,
                    "sigma": 0,
                    "orb_pairs": orb_pairs_0,
                    "M": M0,
                    "evals_all": evals,
                    "g": g_keep,
                    "U": U_keep,
                    "v": v0,
                })

        # Triplet channel sigma=1
        if len(orb_pairs_1) > 0 and len(a1) > 0:
            n1 = len(orb_pairs_1)
            M1 = np.zeros((n1, n1), dtype=np.float64)
            for idx1, (p, q) in enumerate(orb_pairs_1):
                for idx2, (r, s) in enumerate(orb_pairs_1):
                    M1[idx1, idx2] = (Gamma_s[p, r, q, s] - Gamma_s[p, s, q, r]) / 6.0
            M1 = 0.5 * (M1 + M1.T)
            evals, evecs = np.linalg.eigh(M1)
            keep = evals > eig_tol
            if np.any(keep):
                g_keep = evals[keep]
                U_keep = evecs[:, keep]
                ea = e_idx[a1]
                eb = e_idx[b1]
                I1 = np.zeros((n1, len(a1)), dtype=np.float64)
                for idx2, (r, s) in enumerate(orb_pairs_1):
                    I1[idx2, :] = eri[r, ea, s, eb] - eri[r, eb, s, ea]
                v1 = (math.sqrt(3.0) * np.sqrt(g_keep)[:, None]) * (U_keep.T @ I1)
                blocks.append({
                    "O": O_tuple,
                    "sigma": 1,
                    "orb_pairs": orb_pairs_1,
                    "M": M1,
                    "evals_all": evals,
                    "g": g_keep,
                    "U": U_keep,
                    "v": v1,
                })

    # Single-group footprints O = (A,)
    for A in range(n_grp):
        orbs = groups[A]
        pairs0 = [(orbs[i], orbs[j]) for i in range(len(orbs)) for j in range(i, len(orbs))]
        pairs1 = [(orbs[i], orbs[j]) for i in range(len(orbs)) for j in range(i + 1, len(orbs))]
        process_footprint((A,), pairs0, pairs1)

    # Two-group footprints O = (A, B), A < B
    for A in range(n_grp):
        for B in range(A + 1, n_grp):
            pairs = [(p, q) for p in groups[A] for q in groups[B]]
            process_footprint((A, B), pairs, pairs)

    return {"blocks": blocks, "a0": a0, "b0": b0, "a1": a1, "b1": b1}
