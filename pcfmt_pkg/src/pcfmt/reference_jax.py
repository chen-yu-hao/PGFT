"""Bundled FP64 JAX reference backend for PC-FMT v2 (v1.4 FINAL FROZEN).

This module is imported lazily ONLY when ``backend="jax"`` is selected (or when
the compiled C++20/OpenMP/CUDA extension ``_pcfmt_cpp`` is unavailable).
It is 100% standalone with zero DFT/libxc/grid dependencies.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np

try:
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
except ImportError as exc:  # pragma: no cover - optional dependency guard
    raise ImportError(
        "The bundled JAX FP64 reference backend requires `jax` and `jaxlib`. "
        "Install them with `pip install pcfmt[jax]` or build the C++20 extension `_pcfmt_cpp`."
    ) from exc

from pcfmt.localization import OrbitalPartition

INV_SQRT2 = 1.0 / math.sqrt(2.0)


# ---------------------------------------------------------------------------
# 1. Differentiable Kikuchi-3 Marginals (custom_vjp & custom_jvp for HVP)
# ---------------------------------------------------------------------------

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



def _bn_step_v2(u: jnp.ndarray, w: jnp.ndarray) -> jnp.ndarray:
    n = w.shape[0]
    wu = w * u.T
    s_i = jnp.sum(wu, axis=1, keepdims=True)
    denom = 1.0 + jnp.maximum(0.0, s_i - wu)
    u_new = 1.0 / denom
    return jnp.where(jnp.eye(n, dtype=bool), 1.0, u_new)


@jax.custom_jvp
def _bayati_nair_fp_v2(w: jnp.ndarray) -> jnp.ndarray:
    n = w.shape[0]
    u0 = jnp.ones((n, n), dtype=jnp.float64)

    def cond_fn(carry):
        u, diff, it = carry
        return jnp.logical_and(diff > 1e-15, it < 500)

    def body_fn(carry):
        u, _, it = carry
        u_next = _bn_step_v2(u, w)
        diff = jnp.max(jnp.abs(u_next - u))
        u_upd = 0.5 * u + 0.5 * u_next
        return (u_upd, diff, it + 1)

    u_star, _, _ = jax.lax.while_loop(cond_fn, body_fn, (u0, jnp.array(1.0), 0))
    return u_star


@_bayati_nair_fp_v2.defjvp
def _bayati_nair_fp_v2_jvp(primals, tangents):
    (w,) = primals
    (dw,) = tangents
    n = w.shape[0]
    eye = jnp.eye(n, dtype=bool)
    u = _bayati_nair_fp_v2(w)
    u2 = u * u

    def ju_mv(x):
        wx = w * x.T
        sx = jnp.sum(wx, axis=1, keepdims=True)
        return jnp.where(eye, 0.0, -u2 * (sx - wx))

    def ju_tmv(y):
        z = jnp.where(eye, 0.0, y * u2)
        sz = jnp.sum(z, axis=1, keepdims=True)
        return jnp.where(eye, 0.0, -(w * (sz - z)).T)

    def matvec(x):
        return x - ju_mv(x)

    def _fixed_point_solve(mv_lin, rhs):
        def cond_fn(carry):
            x, diff, it = carry
            return jnp.logical_and(diff > 1e-15, it < 500)

        def body_fn(carry):
            x, _, it = carry
            # Solve (I - J) x = rhs via damped x <- 0.5 x + 0.5 (rhs + J x) = 0.5 x + 0.5 (rhs + x - (I-J)x)
            res = rhs - mv_lin(x)
            x_upd = x + 0.5 * res
            diff = jnp.max(jnp.abs(res))
            return (x_upd, diff, it + 1)

        x_star, _, _ = jax.lax.while_loop(cond_fn, body_fn, (rhs, jnp.array(1.0), 0))
        return x_star

    dw_u = dw * u.T
    s_dw = jnp.sum(dw_u, axis=1, keepdims=True)
    rhs = jnp.where(eye, 0.0, -u2 * (s_dw - dw_u))

    du = jax.lax.custom_linear_solve(
        matvec,
        rhs,
        solve=_fixed_point_solve,
        transpose_solve=_fixed_point_solve,
        symmetric=False,
    )
    return u, du


def kikuchi3_marginals_v2_jax(w: jnp.ndarray) -> Dict[str, jnp.ndarray]:
    """
    Arbitrary-order differentiable FP64 JAX Kikuchi-3 matching marginals
    (supports grad, jvp, and exact jvp(grad) HVP via custom_jvp + custom_linear_solve!).
    """
    n = w.shape[0]
    if n == 0:
        z0 = jnp.zeros((0, 0), dtype=jnp.float64)
        return {
            "u_ij": z0, "u_k_ij": jnp.zeros((0, 0, 0), dtype=jnp.float64),
            "p00": z0, "p_edge": z0, "p_mono": jnp.zeros((0,), dtype=jnp.float64),
            "p000": jnp.zeros((0, 0, 0), dtype=jnp.float64),
        }
    if n == 1:
        o1 = jnp.ones((1, 1), dtype=jnp.float64)
        return {
            "u_ij": o1, "u_k_ij": jnp.ones((1, 1, 1), dtype=jnp.float64),
            "p00": o1, "p_edge": jnp.zeros((1, 1), dtype=jnp.float64),
            "p_mono": jnp.ones((1,), dtype=jnp.float64),
            "p000": jnp.ones((1, 1, 1), dtype=jnp.float64),
        }

    eye = jnp.eye(n, dtype=bool)
    w = 0.5 * (w + w.T)
    w = jnp.where(eye, 0.0, jnp.maximum(w, 0.0))

    u = _bayati_nair_fp_v2(w)
    wu = w * u.T
    s_k = jnp.sum(wu, axis=1)
    denom_kij = 1.0 + jnp.maximum(0.0, s_k[:, None, None] - wu[:, :, None] - wu[:, None, :])
    u_k_ij = 1.0 / denom_kij

    idx = jnp.arange(n)
    mask_kij = (idx[:, None, None] != idx[None, :, None]) & (idx[:, None, None] != idx[None, None, :])
    u_eff = jnp.where(mask_kij, u_k_ij, 0.0)

    w_ik = w.T[:, :, None]
    w_jk = w.T[:, None, :]
    term1 = jnp.sum((w_ik + w_jk) * u_eff, axis=0)

    a_ijk = jnp.transpose(w_ik * u_eff, (1, 2, 0))
    b_ijl = jnp.transpose(w_jk * u_eff, (1, 2, 0))
    u_ijk = jnp.transpose(u_eff, (1, 2, 0))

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
        "u_ij": u, "u_k_ij": u_k_ij, "p00": p00,
        "p_edge": p_edge, "p_mono": p_mono, "p000": p000,
    }


# ---------------------------------------------------------------------------
# 2. Layer 1+2 Exact Energy, RDMs & Second-Order HVP Kernels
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



def _active_kappa_indices(part: OrbitalPartition) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return non-redundant (p < q) orbital rotation indices for Layer 1+2.
    Excludes strictly invariant blocks: E-E, C-C, and O-O (all have identically
    zero gradient and zero curvature in E_spin).
    """
    n_mo = part.n_mo
    n_c, n_p, n_s = part.n_c, part.n_p, part.n_s
    c_set = set(range(0, n_c))
    o_set = set(range(n_c + n_p, n_c + n_p + n_s))
    n_act = part.n_alpha + n_p  # E starts at n_act
    ku_list, kv_list = [], []
    for p in range(n_act):
        for q in range(p + 1, n_mo):
            if (p in c_set and q in c_set) or (p in o_set and q in o_set):
                continue
            ku_list.append(p)
            kv_list.append(q)
    return np.array(ku_list, dtype=int), np.array(kv_list, dtype=int)


def e_spin_from_cholesky_jax(
    C_act: jnp.ndarray,
    h_ao: jnp.ndarray,
    B_ao: jnp.ndarray,
    e_nuc: float,
    part: OrbitalPartition,
    theta: jnp.ndarray,
    c_tt_utri: jnp.ndarray,
) -> jnp.ndarray:
    """
    Exact O(N_chol * M^2 * n_act) = O(n_o N^3) evaluation of Layer 1+2 E_spin
    directly from AO Cholesky vectors B_ao (ZERO M^4 MO ERI or M^4 Gamma_s!).
    Mathematically identical to `build_layer12_quantities_jax(...)["e_spin"]`
    to machine precision (< 1e-14 Ha).
    """
    n_act = part.n_alpha + part.n_p
    n_p = part.n_p
    c_idx = part.c_idx
    g_idx = part.g_idx
    o_idx = part.o_idx
    u_idx = part.u_idx

    # Transform ONLY active columns C_act (M, n_act) via explicit BLAS DGEMM: O(N_chol * M^2 * n_act)
    h1e_diag = jnp.einsum("mp,mn,np->p", C_act, h_ao, C_act)
    n_chol, n_ao = B_ao.shape[0], B_ao.shape[1]
    t1 = (B_ao.reshape(n_chol * n_ao, n_ao) @ C_act).reshape(n_chol, n_ao, n_act)
    B_act = jnp.matmul(C_act.T, t1)                 # (n_chol, n_act, n_act)

    B_diag = jnp.diagonal(B_act, axis1=1, axis2=2)  # (n_chol, n_act)
    j_mat = B_diag.T @ B_diag                       # (n_act, n_act)
    k_mat = jnp.einsum("Lpq,Lpq->pq", B_act, B_act) # (n_act, n_act)

    cos_t = jnp.cos(theta)
    sin_t = jnp.sin(theta)
    n_g = cos_t ** 2
    n_u = sin_t ** 2

    n_a0 = jnp.zeros(n_act, dtype=jnp.float64)
    n_b0 = jnp.zeros(n_act, dtype=jnp.float64)
    if part.n_c > 0:
        n_a0 = n_a0.at[c_idx].set(1.0)
        n_b0 = n_b0.at[c_idx].set(1.0)
    if n_p > 0:
        n_a0 = n_a0.at[g_idx].set(n_g).at[u_idx].set(n_u)
        n_b0 = n_b0.at[g_idx].set(n_g).at[u_idx].set(n_u)
    if part.n_s > 0:
        n_a0 = n_a0.at[o_idx].set(1.0)
    gam0 = n_a0 + n_b0

    e1 = jnp.sum(gam0 * h1e_diag)
    e2_all = 0.5 * jnp.sum(jnp.outer(gam0, gam0) * j_mat) - 0.5 * jnp.sum(
        (jnp.outer(n_a0, n_a0) + jnp.outer(n_b0, n_b0)) * k_mat
    )
    e2_corr = jnp.array(0.0, dtype=jnp.float64)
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

    if n_p < 2:
        return e0

    c_tt = jnp.zeros((n_p, n_p), dtype=jnp.float64)
    iu, ju = np.triu_indices(n_p, k=1)
    c_tt = c_tt.at[iu, ju].set(c_tt_utri).at[ju, iu].set(c_tt_utri)
    w_tt = c_tt ** 2

    km = kikuchi3_marginals_v2_jax(w_tt)
    p00 = km["p00"]
    p_edge = km["p_edge"]
    p000 = km["p000"]

    # Exact (u_I g_J | u_J g_I) and (g_I g_J | u_I u_J) from B_act in O(N_chol n_p^2)
    B_ug = B_act[:, u_idx, :][:, :, g_idx]  # (n_chol, n_p, n_p)
    B_gg = B_act[:, g_idx, :][:, :, g_idx]
    B_uu = B_act[:, u_idx, :][:, :, u_idx]
    eri_ugug = jnp.einsum("Lij,Lji->ij", B_ug, B_ug)
    eri_gguu = jnp.einsum("Lij,Lij->ij", B_gg, B_uu)

    cc_ss = jnp.outer(cos_t, cos_t) + jnp.outer(sin_t, sin_t)
    cs_sc = jnp.outer(cos_t, sin_t) + jnp.outer(sin_t, cos_t)
    eye_p = jnp.eye(n_p, dtype=bool)
    v_tt = jnp.where(eye_p, 0.0, math.sqrt(3.0) * (-cc_ss * eri_ugug + cs_sc * eri_gguu))

    f_tot_diag = h1e_diag + j_mat @ gam0 - 0.5 * (k_mat @ gam0)
    jk_half = j_mat - 0.5 * k_mat
    v_grp_g = 2.0 * n_g[None, :] * jk_half[:, g_idx] + 2.0 * n_u[None, :] * jk_half[:, u_idx]

    ar_p = np.arange(n_p)
    f_ext_ij_g = f_tot_diag[g_idx][:, None] - v_grp_g[g_idx, ar_p][:, None] - v_grp_g[g_idx, :]
    f_ext_ij_u = f_tot_diag[u_idx][:, None] - v_grp_g[u_idx, ar_p][:, None] - v_grp_g[u_idx, :]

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

    h_tt_diag = jnp.where(eye_p, 0.0, de_st_ij + de_st_ij.T + inter_ij)
    h_tt_tri_jk = jnp.where(eye_p, 0.0, -cc_ss * eri_gguu + cs_sc * eri_ugug)

    e_drive_tt = jnp.sum(p00 * v_tt * c_tt)
    e_diag_tt = 0.5 * jnp.sum(p_edge * h_tt_diag)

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

    return e0 + e_drive_tt + e_diag_tt + e_tri_tt



_L12_V2_JIT_CACHE: Dict[Tuple[int, int, int, int], Any] = {}


def _get_l12_v2_kernels(part: OrbitalPartition, n_chol: int):
    key = (part.n_mo, part.n_alpha, part.n_beta, n_chol)
    if key in _L12_V2_JIT_CACHE:
        return _L12_V2_JIT_CACHE[key]

    n_mo = part.n_mo
    n_act = part.n_alpha + part.n_p
    n_p = part.n_p
    n_tt = n_p * (n_p - 1) // 2
    ku, kv = _active_kappa_indices(part)
    n_kap = len(ku)
    eye_m = jnp.eye(n_mo, dtype=jnp.float64)

    def _loss_cayley(p, C0, h_ao, B_ao, e_nuc):
        kap = p[:n_kap]
        theta = p[n_kap : n_kap + n_p]
        c_tt = p[n_kap + n_p : n_kap + n_p + n_tt]
        if n_kap > 0:
            K = jnp.zeros((n_mo, n_mo), dtype=jnp.float64).at[ku, kv].set(kap).at[kv, ku].set(-kap)
            U = jnp.linalg.solve(eye_m - 0.5 * K, eye_m + 0.5 * K)
            C_act = C0 @ U[:, :n_act]
        else:
            C_act = C0[:, :n_act]
        return e_spin_from_cholesky_jax(C_act, h_ao, B_ao, e_nuc, part, theta, c_tt)

    def _loss_quad_k0(p, C0, h_ao, B_ao, e_nuc):
        """
        Exact 2nd-order Taylor unitary U(K) = I + K + 0.5 K^2 around K = 0.
        Matches expm(K) and Cayley(K) IDENTICALLY through 0th, 1st, and 2nd
        derivatives at K = 0, eliminating `linalg.solve` inside `jvp(grad)` HVP!
        """
        kap = p[:n_kap]
        theta = p[n_kap : n_kap + n_p]
        c_tt = p[n_kap + n_p : n_kap + n_p + n_tt]
        if n_kap > 0:
            K = jnp.zeros((n_mo, n_mo), dtype=jnp.float64).at[ku, kv].set(kap).at[kv, ku].set(-kap)
            K_act = K[:, :n_act]
            U_act = eye_m[:, :n_act] + K_act + 0.5 * (K @ K_act)
            C_act = C0 @ U_act
        else:
            C_act = C0[:, :n_act]
        return e_spin_from_cholesky_jax(C_act, h_ao, B_ao, e_nuc, part, theta, c_tt)

    @jax.jit
    def val_and_grad(p, C0, h_ao, B_ao, e_nuc):
        return jax.value_and_grad(_loss_cayley)(p, C0, h_ao, B_ao, e_nuc)

    @jax.jit
    def hvp_fn(p, v, C0, h_ao, B_ao, e_nuc):
        # Evaluated at kap == 0 (re-centered C0), so _loss_quad_k0 gives the EXACT Hessian!
        grad_only = lambda x: jax.grad(_loss_quad_k0)(x, C0, h_ao, B_ao, e_nuc)
        _, hv = jax.jvp(grad_only, (p,), (v,))
        return hv

    # Analytical orbital + pair + TT Hessian diagonal preconditioner (O(N_chol M^2))
    @jax.jit
    def diag_precond(C0, h_ao, B_ao, theta, c_tt):
        C_act = C0[:, :n_act]
        cos_t = jnp.cos(theta)
        sin_t = jnp.sin(theta)
        n_g, n_u = cos_t ** 2, sin_t ** 2
        if n_p >= 2:
            c_mat = jnp.zeros((n_p, n_p), dtype=jnp.float64)
            iu, ju = np.triu_indices(n_p, k=1)
            c_mat = c_mat.at[iu, ju].set(c_tt).at[ju, iu].set(c_tt)
            p_mono = kikuchi3_marginals_v2_jax(c_mat ** 2)["p_mono"]
        elif n_p == 1:
            p_mono = jnp.ones((1,), dtype=jnp.float64)
        else:
            p_mono = jnp.zeros((0,), dtype=jnp.float64)

        gam = jnp.zeros(n_mo, dtype=jnp.float64)
        if part.n_c > 0:
            gam = gam.at[part.c_idx].set(2.0)
        if n_p > 0:
            gam = gam.at[part.g_idx].set(2.0 * (p_mono * n_g + 0.5 * (1.0 - p_mono)))
            gam = gam.at[part.u_idx].set(2.0 * (p_mono * n_u + 0.5 * (1.0 - p_mono)))
        if part.n_s > 0:
            gam = gam.at[part.o_idx].set(1.0)

        n_chol_d, n_ao_d = B_ao.shape[0], B_ao.shape[1]
        t1 = (B_ao.reshape(n_chol_d * n_ao_d, n_ao_d) @ C_act).reshape(n_chol_d, n_ao_d, n_act)
        B_act = jnp.matmul(C_act.T, t1)
        b_j_vec = jnp.einsum("Lpp,p->L", B_act, gam[:n_act])
        J_ao = jnp.einsum("L,Lmn->mn", b_j_vec, B_ao)
        h_diag_all = jnp.einsum("mp,mn,np->p", C0, h_ao + J_ao, C0)
        B_mo_act = jnp.matmul(C0.T, t1)
        k_diag_all = jnp.einsum("Lpr,Lpr,r->p", B_mo_act, B_mo_act, gam[:n_act])
        eps = h_diag_all - 0.5 * k_diag_all

        if n_kap > 0:
            dg = jnp.abs(gam[ku] - gam[kv])
            de = jnp.abs(eps[kv] - eps[ku])
            # Core-core / g-g pair rotations (dg ~ 0) still carry curvature ~ 0.5*|de|!
            h_kap = jnp.maximum(jnp.maximum(2.0 * dg * de, 0.5 * de), 0.25)
        else:
            h_kap = jnp.zeros((0,), dtype=jnp.float64)

        if n_p > 0:
            g_idx, u_idx = part.g_idx, part.u_idx
            B_diag = jnp.diagonal(B_act, axis1=1, axis2=2)
            j_act = B_diag.T @ B_diag
            de_gu = jnp.abs(2.0 * (eps[u_idx] - eps[g_idx]) + j_act[u_idx, u_idx] - j_act[g_idx, g_idx])
            h_th = jnp.maximum(2.0 * de_gu, 0.5)
        else:
            h_th = jnp.zeros((0,), dtype=jnp.float64)

        if n_tt > 0:
            iu, ju = np.triu_indices(n_p, k=1)
            de_pair = jnp.abs(eps[part.u_idx] - eps[part.g_idx])
            h_tt = jnp.maximum(2.0 * (de_pair[iu] + de_pair[ju]), 0.5)
        else:
            h_tt = jnp.zeros((0,), dtype=jnp.float64)

        return jnp.concatenate([h_kap, h_th, h_tt])

    out = (val_and_grad, hvp_fn, diag_precond, ku, kv, n_kap)
    _L12_V2_JIT_CACHE[key] = out
    return out


# ---------------------------------------------------------------------------
# 3. Self-Edge-Free Virtual-Cavity + Kikuchi-3 Solvers (v1 & v2 Pair-K/u_K)
# ---------------------------------------------------------------------------

def _vcav_step_jax(state, weights):
    """One fixed-point iteration of Section 4.2 on aggregated 6-tensor weights."""
    m_v1, m_v2, m_1v, m_2v = state
    W1_v0, W1_v1, W1_v2, W2_v0, W2_v1, W2_v2 = weights
    n_occ = W1_v0.shape[0]
    n_virt = W1_v1.shape[1]
    eye_o = jnp.eye(n_occ, dtype=bool)

    if n_virt > 0:
        l1_v2 = jnp.einsum("iab,bi->ia", W1_v2, m_v1)
        L1 = m_1v * (W1_v1 + l1_v2)

        l2_v2 = jnp.einsum("ijab,bij->ija", W2_v2, m_v2)
        L2 = m_2v * (W2_v1 + l2_v2)
        L2 = jnp.where(eye_o[:, :, None], 0.0, L2)

        R_tot = jnp.sum(L1, axis=0) + 0.5 * jnp.sum(L2, axis=(0, 1))
        R_I = L1 + jnp.sum(L2, axis=1)

        m_v1_new = 1.0 / (1.0 + jnp.maximum(0.0, R_tot[:, None] - R_I.T))
        denom_v2 = 1.0 + jnp.maximum(
            0.0,
            R_tot[:, None, None] - R_I.T[:, :, None] - R_I.T[:, None, :] + jnp.transpose(L2, (2, 0, 1)),
        )
        m_v2_new = 1.0 / denom_v2
        m_v2_new = jnp.where(eye_o[None, :, :], 1.0, m_v2_new)

        W1_a = m_v1_new.T * (W1_v1 + jnp.einsum("iab,bi->ia", W1_v2, m_v1_new))
        W1 = W1_v0 + jnp.sum(W1_v1 * m_v1_new.T, axis=1) + 0.5 * jnp.einsum("iab,ai,bi->i", W1_v2, m_v1_new, m_v1_new)

        W2_a = jnp.transpose(m_v2_new, (1, 2, 0)) * (W2_v1 + jnp.einsum("ijab,bij->ija", W2_v2, m_v2_new))
        W2_a = jnp.where(eye_o[:, :, None], 0.0, W2_a)
        W2 = (
            W2_v0
            + jnp.sum(W2_v1 * jnp.transpose(m_v2_new, (1, 2, 0)), axis=2)
            + 0.5 * jnp.einsum("ijab,aij,bij->ij", W2_v2, m_v2_new, m_v2_new)
        )
        W2 = jnp.where(eye_o, 0.0, W2)
    else:
        m_v1_new, m_v2_new = m_v1, m_v2
        W1 = W1_v0
        W2 = jnp.where(eye_o, 0.0, W2_v0)
        W1_a = jnp.zeros((n_occ, 0), dtype=jnp.float64)
        W2_a = jnp.zeros((n_occ, n_occ, 0), dtype=jnp.float64)

    one_p_W1 = 1.0 + W1
    denom_ij = jnp.outer(one_p_W1, one_p_W1)
    w_tilde = jnp.where(eye_o, 0.0, W2 / denom_ij)
    km = kikuchi3_marginals_jax(w_tilde)
    u_ij = km["u_ij"]
    u_k_ij = km["u_k_ij"]
    p00 = km["p00"]

    if n_virt > 0:
        W1_ex = jnp.maximum(0.0, W1[:, None] - W1_a)
        W2_ex = jnp.maximum(0.0, W2[:, :, None] - W2_a)
        W2_ex = jnp.where(eye_o[:, :, None], 0.0, W2_ex)
        w_tilde_a = W2_a / denom_ij[:, :, None]

        ratio = W2_ex / (1.0 + W1_ex[None, :, :])
        ratio = jnp.where(eye_o[:, :, None], 0.0, ratio)
        s_j = jnp.einsum("ija,ji->ia", ratio, u_ij)
        m_1v_new = 1.0 / (1.0 + W1_ex + s_j)

        idx = jnp.arange(n_occ)
        mask_kij = (idx[:, None, None] != idx[None, :, None]) & (idx[:, None, None] != idx[None, None, :])
        u_eff = jnp.where(mask_kij, u_k_ij, 0.0)
        sub_k = (
            jnp.einsum("ika,kij->ija", w_tilde_a, u_eff)
            + jnp.einsum("jka,kij->ija", w_tilde_a, u_eff)
        )
        inv_p00 = 1.0 / jnp.maximum(p00, 1e-30)
        bracket = jnp.maximum(1.0, inv_p00[:, :, None] - w_tilde_a - sub_k)
        m_2v_new = 1.0 / ((1.0 + W1_ex[:, None, :]) * (1.0 + W1_ex[None, :, :]) * bracket)
        m_2v_new = jnp.where(eye_o[:, :, None], 1.0, m_2v_new)
    else:
        m_1v_new, m_2v_new = m_1v, m_2v

    return (m_v1_new, m_v2_new, m_1v_new, m_2v_new)


@jax.custom_vjp
def _vcav_fp_jax(W1_v0, W1_v1, W1_v2, W2_v0, W2_v1, W2_v2):
    n_occ = W1_v0.shape[0]
    n_virt = W1_v1.shape[1]
    weights = (W1_v0, W1_v1, W1_v2, W2_v0, W2_v1, W2_v2)
    s0 = (
        jnp.ones((n_virt, n_occ), dtype=jnp.float64),
        jnp.ones((n_virt, n_occ, n_occ), dtype=jnp.float64),
        jnp.ones((n_occ, n_virt), dtype=jnp.float64),
        jnp.ones((n_occ, n_occ, n_virt), dtype=jnp.float64),
    )
    if n_virt == 0:
        return s0

    def cond_fn(carry):
        st, diff, it = carry
        return jnp.logical_and(diff > 1e-14, it < 250)

    def body_fn(carry):
        st, _, it = carry
        st_new = _vcav_step_jax(st, weights)
        diffs = [jnp.max(jnp.abs(a - b)) if a.size > 0 else jnp.array(0.0) for a, b in zip(st_new, st)]
        diff = jnp.max(jnp.stack(diffs))
        st_upd = tuple(0.5 * a + 0.5 * b for a, b in zip(st, st_new))
        return (st_upd, diff, it + 1)

    st_star, _, _ = jax.lax.while_loop(cond_fn, body_fn, (s0, jnp.array(1.0), 0))
    return st_star


def _vcav_fwd(W1_v0, W1_v1, W1_v2, W2_v0, W2_v1, W2_v2):
    st_star = _vcav_fp_jax(W1_v0, W1_v1, W1_v2, W2_v0, W2_v1, W2_v2)
    return st_star, (st_star, (W1_v0, W1_v1, W1_v2, W2_v0, W2_v1, W2_v2))


def _vcav_bwd(res, g_st):
    st_star, weights = res
    if weights[1].shape[1] == 0:
        return tuple(jnp.zeros_like(w) for w in weights)
    _, vjp_fun = jax.vjp(_vcav_step_jax, st_star, weights)

    def cond_fn(carry):
        lam, diff, it = carry
        return jnp.logical_and(diff > 1e-14, it < 250)

    def body_fn(carry):
        lam, _, it = carry
        v_st, _ = vjp_fun(lam)
        lam_new = tuple(g + v for g, v in zip(g_st, v_st))
        diffs = [jnp.max(jnp.abs(a - b)) if a.size > 0 else jnp.array(0.0) for a, b in zip(lam_new, lam)]
        diff = jnp.max(jnp.stack(diffs))
        lam_upd = tuple(0.5 * a + 0.5 * b for a, b in zip(lam, lam_new))
        return (lam_upd, diff, it + 1)

    lam_star, _, _ = jax.lax.while_loop(cond_fn, body_fn, (g_st, jnp.array(1.0), 0))
    _, g_weights = vjp_fun(lam_star)
    return g_weights


_vcav_fp_jax.defvjp(_vcav_fwd, _vcav_bwd)


def solve_virtual_cavity_agg_jax(
    W1_v0: jnp.ndarray,
    W1_v1: jnp.ndarray,
    W1_v2: jnp.ndarray,
    W2_v0: jnp.ndarray,
    W2_v1: jnp.ndarray,
    W2_v2: jnp.ndarray,
) -> Dict[str, jnp.ndarray]:
    n_occ = W1_v0.shape[0]
    n_virt = W1_v1.shape[1]
    eye_o = jnp.eye(n_occ, dtype=bool)

    m_v1, m_v2, m_1v, m_2v = _vcav_fp_jax(W1_v0, W1_v1, W1_v2, W2_v0, W2_v1, W2_v2)
    if n_virt > 0:
        W1 = W1_v0 + jnp.sum(W1_v1 * m_v1.T, axis=1) + 0.5 * jnp.einsum("iab,ai,bi->i", W1_v2, m_v1, m_v1)
        W2 = (
            W2_v0
            + jnp.sum(W2_v1 * jnp.transpose(m_v2, (1, 2, 0)), axis=2)
            + 0.5 * jnp.einsum("ijab,aij,bij->ij", W2_v2, m_v2, m_v2)
        )
        W2 = jnp.where(eye_o, 0.0, W2)
    else:
        W1 = W1_v0
        W2 = jnp.where(eye_o, 0.0, W2_v0)

    one_p_W1 = 1.0 + W1
    w_tilde = jnp.where(eye_o, 0.0, W2 / jnp.outer(one_p_W1, one_p_W1))
    km = kikuchi3_marginals_jax(w_tilde)
    p_bar_1 = km["p_mono"] / one_p_W1
    p_bar_2 = km["p00"] / jnp.outer(one_p_W1, one_p_W1)

    return {
        "m_v1": m_v1,
        "m_v2": m_v2,
        "m_1v": m_1v,
        "m_2v": m_2v,
        "p_bar_1": p_bar_1,
        "p_bar_2": p_bar_2,
        "u_ij": km["u_ij"],
        "u_k_ij": km["u_k_ij"],
        "p00": km["p00"],
        "p_mono": km["p_mono"],
        "W1": W1,
        "W2": W2,
    }



_VCAV_V2_FP_CACHE: Dict[Tuple[int, int, int], Any] = {}


def _vcav_v2_step_jax(state, weights, n_c: int, n_p: int, n_e: int):
    """
    One fixed-point iteration of Layer-3 virtual-cavity + Kikuchi-3 WITH exact
    zero-self-feedback Pair-K / u_K Pauli cross-exclusion (v2_theory.md §2.6.3, Patch A1-5).
    Carries `u_ij` in state so `kikuchi3_marginals_jax` is called ONLY ONCE per step!
    Exact Z_exact^{-1} = (1 + g1^2 + g2^2)^{-1} on both disjoint & shared-vertex graphs!
    """
    m_v1, m_v2, m_1v, m_2v, u_prev = state
    W1_v0, W1_v1, W1_v2, W2_v0, W2_v1, W2_v2 = weights
    n_occ = W1_v0.shape[0]
    n_virt = W1_v1.shape[1]
    eye_o = jnp.eye(n_occ, dtype=bool)
    pair_occ = jnp.arange(n_c, n_c + n_p, dtype=int)
    pair_vir = jnp.arange(n_e, n_e + n_p, dtype=int)

    if n_virt > 0:
        l1_v2 = jnp.einsum("iab,bi->ia", W1_v2, m_v1)
        L1 = m_1v * (W1_v1 + l1_v2)

        l2_v2 = jnp.einsum("ijab,bij->ija", W2_v2, m_v2)
        L2 = m_2v * (W2_v1 + l2_v2)
        L2 = jnp.where(eye_o[:, :, None], 0.0, L2)

        R_tot = jnp.sum(L1, axis=0) + 0.5 * jnp.sum(L2, axis=(0, 1))
        R_I = L1 + jnp.sum(L2, axis=1)

        # Outgoing W1_own and W2 evaluated at current virtual messages m_v1, m_v2
        W1_own_cur = (
            W1_v0
            + jnp.sum(W1_v1 * m_v1.T, axis=1)
            + 0.5 * jnp.einsum("iab,ai,bi->i", W1_v2, m_v1, m_v1)
        )
        W2_cur = (
            W2_v0
            + jnp.sum(W2_v1 * jnp.transpose(m_v2, (1, 2, 0)), axis=2)
            + 0.5 * jnp.einsum("ijab,aij,bij->ij", W2_v2, m_v2, m_v2)
        )
        W2_cur = jnp.where(eye_o, 0.0, W2_cur)

        # Incoming virtual-target weights R_in_1[i], R_in_2[i, j] for pair vertices g_K = n_c + K
        R_in_1 = jnp.zeros((n_occ,), dtype=jnp.float64)
        R_in_2 = jnp.zeros((n_occ, n_occ), dtype=jnp.float64)
        if n_p > 0:
            R_tot_u = R_tot[pair_vir]  # (n_p,)
            R_I_u = R_I[:, pair_vir]   # (n_occ, n_p)
            R_in_1 = R_in_1.at[pair_occ].set(jnp.maximum(0.0, R_tot_u))
            R_in_2_p = jnp.maximum(0.0, R_tot_u[:, None] - R_I_u.T)  # (n_p, n_occ)
            R_in_2 = R_in_2.at[pair_occ, :].set(R_in_2_p)
            R_in_2 = jnp.where(eye_o, 0.0, R_in_2)

        D2_cur = 1.0 + W1_own_cur[:, None] + R_in_2

        # Direction A: outgoing excitations from pair g_K mutually exclude virtual u_K (zero self-feedback!)
        occ_ex_1 = jnp.zeros((n_virt, n_occ), dtype=jnp.float64)
        occ_ex_2 = jnp.zeros((n_virt, n_occ, n_occ), dtype=jnp.float64)
        if n_p > 0:
            s_occ_mat = jnp.where(eye_o, 0.0, (W2_cur / D2_cur.T) * u_prev.T)
            s_occ_p = s_occ_mat[pair_occ, :]  # (n_p, n_occ)
            s_sum_p = jnp.sum(s_occ_p, axis=1)  # (n_p,)
            w1_p = W1_own_cur[pair_occ]  # (n_p,)
            ex1_p = jnp.maximum(0.0, w1_p[:, None] + s_sum_p[:, None] - s_occ_p)
            is_i_gK = (jnp.arange(n_occ)[None, :] == pair_occ[:, None])
            ex1_p = jnp.where(is_i_gK, 0.0, ex1_p)
            occ_ex_1 = occ_ex_1.at[pair_vir, :].set(ex1_p)
            ex2_p = jnp.maximum(
                0.0,
                w1_p[:, None, None] + s_sum_p[:, None, None] - s_occ_p[:, :, None] - s_occ_p[:, None, :],
            )
            is_ij_gK = is_i_gK[:, :, None] | is_i_gK[:, None, :] | eye_o[None, :, :]
            ex2_p = jnp.where(is_ij_gK, 0.0, ex2_p)
            occ_ex_2 = occ_ex_2.at[pair_vir, :, :].set(ex2_p)

        m_v1_new = 1.0 / (1.0 + jnp.maximum(0.0, R_tot[:, None] - R_I.T) + occ_ex_1)
        denom_v2 = (
            1.0
            + jnp.maximum(
                0.0,
                R_tot[:, None, None] - R_I.T[:, :, None] - R_I.T[:, None, :] + jnp.transpose(L2, (2, 0, 1)),
            )
            + occ_ex_2
        )
        m_v2_new = 1.0 / denom_v2
        m_v2_new = jnp.where(eye_o[None, :, :], 1.0, m_v2_new)

        # Updated W1_own, W2, W1_a, W2_a using m_v1_new, m_v2_new
        W1_a = m_v1_new.T * (W1_v1 + jnp.einsum("iab,bi->ia", W1_v2, m_v1_new))
        W1_own = (
            W1_v0
            + jnp.sum(W1_v1 * m_v1_new.T, axis=1)
            + 0.5 * jnp.einsum("iab,ai,bi->i", W1_v2, m_v1_new, m_v1_new)
        )

        W2_a = jnp.transpose(m_v2_new, (1, 2, 0)) * (W2_v1 + jnp.einsum("ijab,bij->ija", W2_v2, m_v2_new))
        W2_a = jnp.where(eye_o[:, :, None], 0.0, W2_a)
        W2 = (
            W2_v0
            + jnp.sum(W2_v1 * jnp.transpose(m_v2_new, (1, 2, 0)), axis=2)
            + 0.5 * jnp.einsum("ijab,aij,bij->ij", W2_v2, m_v2_new, m_v2_new)
        )
        W2 = jnp.where(eye_o, 0.0, W2)
    else:
        m_v1_new, m_v2_new = m_v1, m_v2
        W1_own = W1_v0
        W2 = jnp.where(eye_o, 0.0, W2_v0)
        W1_a = jnp.zeros((n_occ, 0), dtype=jnp.float64)
        W2_a = jnp.zeros((n_occ, n_occ, 0), dtype=jnp.float64)
        R_in_1 = jnp.zeros((n_occ,), dtype=jnp.float64)
        R_in_2 = jnp.zeros((n_occ, n_occ), dtype=jnp.float64)

    # Single Kikuchi-3 call per step!
    D2 = 1.0 + W1_own[:, None] + R_in_2
    denom_ij = D2 * D2.T
    w_tilde = jnp.where(eye_o, 0.0, W2 / denom_ij)
    km = kikuchi3_marginals_jax(w_tilde)
    u_ij = km["u_ij"]
    u_k_ij = km["u_k_ij"]
    p00 = km["p00"]

    if n_virt > 0:
        W1_ex = jnp.maximum(0.0, W1_own[:, None] - W1_a)
        W2_ex = jnp.maximum(0.0, W2[:, :, None] - W2_a)
        W2_ex = jnp.where(eye_o[:, :, None], 0.0, W2_ex)
        w_tilde_a = W2_a / denom_ij[:, :, None]

        D1_ex = 1.0 + W1_ex + R_in_1[:, None]  # (n_occ, n_virt)
        D2_ex_ji = 1.0 + W1_ex[None, :, :] + R_in_2.T[:, :, None]  # D2_ex[j, i, a]
        ratio = W2_ex / D2_ex_ji
        ratio = jnp.where(eye_o[:, :, None], 0.0, ratio)
        s_j = jnp.einsum("ija,ji->ia", ratio, u_ij)
        m_1v_new = 1.0 / (D1_ex + s_j)

        idx = jnp.arange(n_occ)
        mask_kij = (idx[:, None, None] != idx[None, :, None]) & (idx[:, None, None] != idx[None, None, :])
        u_eff = jnp.where(mask_kij, u_k_ij, 0.0)
        sub_k = (
            jnp.einsum("ika,kij->ija", w_tilde_a, u_eff)
            + jnp.einsum("jka,kij->ija", w_tilde_a, u_eff)
        )
        inv_p00 = 1.0 / jnp.maximum(p00, 1e-30)
        bracket = jnp.maximum(1.0, inv_p00[:, :, None] - w_tilde_a - sub_k)
        D2_ex_i = 1.0 + W1_ex[:, None, :] + R_in_2[:, :, None]
        D2_ex_j = 1.0 + W1_ex[None, :, :] + R_in_2.T[:, :, None]
        m_2v_new = 1.0 / (D2_ex_i * D2_ex_j * bracket)
        m_2v_new = jnp.where(eye_o[:, :, None], 1.0, m_2v_new)
    else:
        m_1v_new, m_2v_new = m_1v, m_2v

    return (m_v1_new, m_v2_new, m_1v_new, m_2v_new, u_ij)


def _get_vcav_v2_fp(n_c: int, n_p: int, n_e: int):
    key = (int(n_c), int(n_p), int(n_e))
    if key in _VCAV_V2_FP_CACHE:
        return _VCAV_V2_FP_CACHE[key]

    def _step(st, weights):
        return _vcav_v2_step_jax(st, weights, n_c, n_p, n_e)

    @jax.custom_vjp
    def _fp(W1_v0, W1_v1, W1_v2, W2_v0, W2_v1, W2_v2):
        n_occ = W1_v0.shape[0]
        n_virt = W1_v1.shape[1]
        weights = (W1_v0, W1_v1, W1_v2, W2_v0, W2_v1, W2_v2)
        s0 = (
            jnp.ones((n_virt, n_occ), dtype=jnp.float64),
            jnp.ones((n_virt, n_occ, n_occ), dtype=jnp.float64),
            jnp.ones((n_occ, n_virt), dtype=jnp.float64),
            jnp.ones((n_occ, n_occ, n_virt), dtype=jnp.float64),
            jnp.ones((n_occ, n_occ), dtype=jnp.float64),
        )
        if n_virt == 0:
            return s0

        def cond_fn(carry):
            st, diff, it = carry
            return jnp.logical_and(diff > 1e-14, it < 250)

        def body_fn(carry):
            st, _, it = carry
            st_new = _step(st, weights)
            diffs = [jnp.max(jnp.abs(a - b)) if a.size > 0 else jnp.array(0.0) for a, b in zip(st_new, st)]
            diff = jnp.max(jnp.stack(diffs))
            st_upd = tuple(0.5 * a + 0.5 * b for a, b in zip(st, st_new))
            return (st_upd, diff, it + 1)

        st_star, _, _ = jax.lax.while_loop(cond_fn, body_fn, (s0, jnp.array(1.0), 0))
        return st_star

    def _fwd(W1_v0, W1_v1, W1_v2, W2_v0, W2_v1, W2_v2):
        st_star = _fp(W1_v0, W1_v1, W1_v2, W2_v0, W2_v1, W2_v2)
        return st_star, (st_star, (W1_v0, W1_v1, W1_v2, W2_v0, W2_v1, W2_v2))

    def _bwd(res, g_st):
        st_star, weights = res
        if weights[1].shape[1] == 0:
            return tuple(jnp.zeros_like(w) for w in weights)
        _, vjp_fun = jax.vjp(_step, st_star, weights)

        def cond_fn(carry):
            lam, diff, it = carry
            return jnp.logical_and(diff > 1e-14, it < 250)

        def body_fn(carry):
            lam, _, it = carry
            v_st, _ = vjp_fun(lam)
            lam_new = tuple(g + v for g, v in zip(g_st, v_st))
            diffs = [jnp.max(jnp.abs(a - b)) if a.size > 0 else jnp.array(0.0) for a, b in zip(lam_new, lam)]
            diff = jnp.max(jnp.stack(diffs))
            lam_upd = tuple(0.5 * a + 0.5 * b for a, b in zip(lam, lam_new))
            return (lam_upd, diff, it + 1)

        lam_star, _, _ = jax.lax.while_loop(cond_fn, body_fn, (g_st, jnp.array(1.0), 0))
        _, g_weights = vjp_fun(lam_star)
        return g_weights

    _fp.defvjp(_fwd, _bwd)
    _VCAV_V2_FP_CACHE[key] = _fp
    return _fp


def solve_virtual_cavity_agg_v2_jax(
    W1_v0: jnp.ndarray,
    W1_v1: jnp.ndarray,
    W1_v2: jnp.ndarray,
    W2_v0: jnp.ndarray,
    W2_v1: jnp.ndarray,
    W2_v2: jnp.ndarray,
    n_c: int,
    n_p: int,
    n_e: int,
) -> Dict[str, jnp.ndarray]:
    """
    Pair-K / u_K Pauli-exclusive virtual-cavity + Kikuchi-3 solver (Patch A1-5).
    Reduces identically to `solve_virtual_cavity_agg_jax` when n_p == 0.
    """
    if n_p == 0:
        return solve_virtual_cavity_agg_jax(W1_v0, W1_v1, W1_v2, W2_v0, W2_v1, W2_v2)

    n_occ = W1_v0.shape[0]
    n_virt = W1_v1.shape[1]
    eye_o = jnp.eye(n_occ, dtype=bool)
    pair_occ = jnp.arange(n_c, n_c + n_p, dtype=int)
    pair_vir = jnp.arange(n_e, n_e + n_p, dtype=int)

    fp_fn = _get_vcav_v2_fp(n_c, n_p, n_e)
    m_v1, m_v2, m_1v, m_2v, _u_fp = fp_fn(W1_v0, W1_v1, W1_v2, W2_v0, W2_v1, W2_v2)

    if n_virt > 0:
        l1_v2 = jnp.einsum("iab,bi->ia", W1_v2, m_v1)
        L1 = m_1v * (W1_v1 + l1_v2)
        l2_v2 = jnp.einsum("ijab,bij->ija", W2_v2, m_v2)
        L2 = m_2v * (W2_v1 + l2_v2)
        L2 = jnp.where(eye_o[:, :, None], 0.0, L2)
        R_tot = jnp.sum(L1, axis=0) + 0.5 * jnp.sum(L2, axis=(0, 1))
        R_I = L1 + jnp.sum(L2, axis=1)

        W1_own = W1_v0 + jnp.sum(W1_v1 * m_v1.T, axis=1) + 0.5 * jnp.einsum("iab,ai,bi->i", W1_v2, m_v1, m_v1)
        W2 = (
            W2_v0
            + jnp.sum(W2_v1 * jnp.transpose(m_v2, (1, 2, 0)), axis=2)
            + 0.5 * jnp.einsum("ijab,aij,bij->ij", W2_v2, m_v2, m_v2)
        )
        W2 = jnp.where(eye_o, 0.0, W2)

        R_tot_u = R_tot[pair_vir]
        R_I_u = R_I[:, pair_vir]
        R_in_1 = jnp.zeros((n_occ,), dtype=jnp.float64).at[pair_occ].set(jnp.maximum(0.0, R_tot_u))
        R_in_2 = jnp.zeros((n_occ, n_occ), dtype=jnp.float64).at[pair_occ, :].set(
            jnp.maximum(0.0, R_tot_u[:, None] - R_I_u.T)
        )
        R_in_2 = jnp.where(eye_o, 0.0, R_in_2)
    else:
        W1_own = W1_v0
        W2 = jnp.where(eye_o, 0.0, W2_v0)
        R_in_1 = jnp.zeros((n_occ,), dtype=jnp.float64)
        R_in_2 = jnp.zeros((n_occ, n_occ), dtype=jnp.float64)

    D1 = 1.0 + W1_own + R_in_1
    D2 = 1.0 + W1_own[:, None] + R_in_2
    denom_ij = D2 * D2.T
    w_tilde = jnp.where(eye_o, 0.0, W2 / denom_ij)
    km = kikuchi3_marginals_jax(w_tilde)
    p_bar_1 = km["p_mono"] / D1
    p_bar_2 = km["p00"] / denom_ij

    return {
        "m_v1": m_v1,
        "m_v2": m_v2,
        "m_1v": m_1v,
        "m_2v": m_2v,
        "p_bar_1": p_bar_1,
        "p_bar_2": p_bar_2,
        "u_ij": km["u_ij"],
        "u_k_ij": km["u_k_ij"],
        "p00": km["p00"],
        "p_mono": km["p_mono"],
        "W1": W1_own,
        "W2": W2,
    }


# ---------------------------------------------------------------------------
# 4. True Matrix-Free O(N^6)/O(N^4) Layer 3 Energy & Gradient Kernel
# ---------------------------------------------------------------------------

def make_layer3_energy_and_grad_mf(sys_mf: Dict[str, Any]):
    """
    Build a JIT-compiled FP64 JAX `(energy, grad)` callable for the TRUE Matrix-Free
    O(N^6) Layer 3 functional.
    """
    n_dyn = sys_mf["n_dyn"]
    n_A_end = sys_mf["n_A_end"]
    n_occ = sys_mf["n_occ"]
    n_virt = sys_mf["n_virt"]
    n_e = sys_mf["n_e"]
    n_c_sys = int(sys_mf.get("n_c", 0))
    n_p_sys = int(sys_mf.get("n_p", 0))
    n_m0, n_m1 = sys_mf["n_m0"], sys_mf["n_m1"]
    v1_compat = bool(sys_mf["v1_compat"])
    use_vcav_v2 = (not v1_compat) and (n_p_sys > 0)

    v_j = jnp.array(sys_mf["v_vec"])
    bcd_diag_j = jnp.array(sys_mf["h_diag_vec"][n_A_end:])
    w_scale_np = sys_mf.get("w_scale_vec", np.ones(n_dyn, dtype=np.float64))
    has_w_scale = bool(np.any(np.abs(w_scale_np - 1.0) > 1e-14))
    j_w_scale = jnp.array(w_scale_np) if has_w_scale else None

    b2t_idx_np = sys_mf.get("b2t_idx", np.zeros((0, 0, 2, 0), dtype=int))
    H_tt_tri_np = sys_mf.get("H_tt_tri_b2a", np.zeros((0, 0), dtype=np.float64))
    has_b2t_off = (b2t_idx_np.size > 0) and (float(np.max(np.abs(H_tt_tri_np))) > 1e-14)
    if has_b2t_off:
        j_b2t_mask = jnp.array(b2t_idx_np >= 0, dtype=jnp.float64)
        j_b2t_safe = jnp.array(np.maximum(b2t_idx_np, 0), dtype=int)
        j_H_tt_tri = jnp.array(H_tt_tri_np)
        j_pair_grps = jnp.arange(n_c_sys, n_c_sys + n_p_sys, dtype=int)

    # Patch A1-2 / A1-3 / A1-4 arrays
    b2b2_idx_np = sys_mf.get("b2b2_idx", np.zeros((0, 8, n_virt), dtype=int))
    has_b2b2 = (not v1_compat) and (b2b2_idx_np.shape[0] > 0) and (n_virt > 0)
    if has_b2b2:
        j_b2b2_safe = jnp.array(np.maximum(b2b2_idx_np, 0), dtype=int)
        j_b2b2_mask = jnp.array(b2b2_idx_np >= 0, dtype=jnp.float64)
        j_b2b2_oI = jnp.array(sys_mf["b2b2_oI"], dtype=int)
        j_b2b2_oJ = jnp.array(sys_mf["b2b2_oJ"], dtype=int)
        j_b2b2_H_same = jnp.array(sys_mf["b2b2_H_same"])
        j_b2b2_H_off = jnp.array(sys_mf["b2b2_H_off"])
    n_ca0 = len(sys_mf.get("ca0_c_idx", []))
    n_ca1 = len(sys_mf.get("ca1_c_idx", []))
    if n_ca0 > 0:
        j_ca0_c, j_ca0_m0, j_ca0_H = (
            jnp.array(sys_mf["ca0_c_idx"]), jnp.array(sys_mf["ca0_m0"]), jnp.array(sys_mf["ca0_H"])
        )
    if n_ca1 > 0:
        j_ca1_c, j_ca1_m1, j_ca1_H = (
            jnp.array(sys_mf["ca1_c_idx"]), jnp.array(sys_mf["ca1_m1"]), jnp.array(sys_mf["ca1_H"])
        )
    n_b2aA0_1b = len(sys_mf.get("b2aA0_m", []))
    n_b2aA1_1b = len(sys_mf.get("b2aA1_m", []))
    if n_b2aA0_1b > 0:
        j_b2aA0_m, j_b2aA0_pair, j_b2aA0_1b = (
            jnp.array(sys_mf["b2aA0_m"]), jnp.array(sys_mf["b2aA0_pair"]), jnp.array(sys_mf["b2aA0_1b"])
        )
    if n_b2aA1_1b > 0:
        j_b2aA1_m, j_b2aA1_pair, j_b2aA1_1b = (
            jnp.array(sys_mf["b2aA1_m"]), jnp.array(sys_mf["b2aA1_pair"]), jnp.array(sys_mf["b2aA1_1b"])
        )
    b2a0_w_np = sys_mf.get("b2a0_w", np.zeros((0, 0, 8)))
    b2a1_w_np = sys_mf.get("b2a1_w", np.zeros((0, 0, 8)))
    has_b2a_2b0 = has_b2b2 and (b2a0_w_np.size > 0) and (n_m0 > 0)
    has_b2a_2b1 = has_b2b2 and (b2a1_w_np.size > 0) and (n_m1 > 0)
    if has_b2a_2b0 or has_b2a_2b1:
        j_v_eta = jnp.array(sys_mf["v_eta"])
        j_eri_pair_vc3 = jnp.array(sys_mf["eri_pair_vc3"])
        j_K_sh0 = jnp.array(sys_mf["K_sh0"])
        j_K_sh1 = jnp.array(sys_mf["K_sh1"])
        n_pair_orbs_scan = int(sys_mf["eri_pair_vc3"].shape[0])
        if has_b2a_2b0:
            j_b2a0_m = jnp.array(sys_mf["b2a0_m"])
            j_b2a0_pair = jnp.array(sys_mf["b2a0_pair"])
            j_b2a0_w = jnp.array(b2a0_w_np)
        if has_b2a_2b1:
            j_b2a1_m = jnp.array(sys_mf["b2a1_m"])
            j_b2a1_pair = jnp.array(sys_mf["b2a1_pair"])
            j_b2a1_w = jnp.array(b2a1_w_np)

    # Round-3 §2.8 JAX arrays
    j_pair_grps_r3 = jnp.arange(n_c_sys, n_c_sys + n_p_sys, dtype=int) if n_p_sys > 0 else jnp.zeros((0,), dtype=int)
    b2s_ring_np = sys_mf.get("b2s_ring_idx", np.zeros((0, 0, 2, 0), dtype=int))
    H_ring_3d_np = sys_mf.get("H_ring_3d", np.zeros((0, 0, 0), dtype=np.float64))
    has_b2s_ring = (not v1_compat) and (b2s_ring_np.size > 0) and (float(np.max(np.abs(H_ring_3d_np))) > 1e-14)
    if has_b2s_ring:
        j_b2s_mask = jnp.array(b2s_ring_np >= 0, dtype=jnp.float64)
        j_b2s_safe = jnp.array(np.maximum(b2s_ring_np, 0), dtype=int)
        j_H_ring_3d = jnp.array(H_ring_3d_np)

    b2s2_ring_np = sys_mf.get("b2s2_ring_idx", np.zeros((0, 0, 2, 0), dtype=int))
    H_ring_s2_np = sys_mf.get("H_ring_s2_2d", np.zeros((0, 0), dtype=np.float64))
    has_b2s2_ring = (not v1_compat) and (b2s2_ring_np.size > 0) and (float(np.max(np.abs(H_ring_s2_np))) > 1e-14)
    if has_b2s2_ring:
        j_b2s2_r_mask = jnp.array(b2s2_ring_np >= 0, dtype=jnp.float64)
        j_b2s2_r_safe = jnp.array(np.maximum(b2s2_ring_np, 0), dtype=int)
        j_H_ring_s2 = jnp.array(H_ring_s2_np)

    b2s2_dir_np = sys_mf.get("b2s2_dir_idx", np.zeros((0, 4, n_virt), dtype=int))
    has_b2s2_dir = (not v1_compat) and (b2s2_dir_np.shape[0] > 0) and (n_virt > 0)
    if has_b2s2_dir:
        j_b2s2_d_safe = jnp.array(np.maximum(b2s2_dir_np, 0), dtype=int)
        j_b2s2_d_mask = jnp.array(b2s2_dir_np >= 0, dtype=jnp.float64)
        j_b2s2_d_oI = jnp.array(sys_mf["b2s2_dir_oI"], dtype=int)
        j_b2s2_d_oJ = jnp.array(sys_mf["b2s2_dir_oJ"], dtype=int)
        j_b2s2_H_same = jnp.array(sys_mf["b2s2_H_same"])
        j_b2s2_H_off = jnp.array(sys_mf["b2s2_H_off"])

    b23p_L_np = sys_mf.get("b23p_idxL", np.zeros((0, 4, n_virt), dtype=int))
    has_b23p = (not v1_compat) and (b23p_L_np.shape[0] > 0) and (n_virt > 0)
    if has_b23p:
        b23p_R_np = sys_mf["b23p_idxR"]
        j_b23p_Ls = jnp.array(np.maximum(b23p_L_np, 0), dtype=int)
        j_b23p_Lm = jnp.array(b23p_L_np >= 0, dtype=jnp.float64)
        j_b23p_Rs = jnp.array(np.maximum(b23p_R_np, 0), dtype=int)
        j_b23p_Rm = jnp.array(b23p_R_np >= 0, dtype=jnp.float64)
        j_b23p_gJ = jnp.array(sys_mf["b23p_gJ"], dtype=int)
        j_b23p_gK = jnp.array(sys_mf["b23p_gK"], dtype=int)
        j_b23p_Hs = jnp.array(sys_mf["b23p_H_same"])
        j_b23p_Ho = jnp.array(sys_mf["b23p_H_off"])

    b2s23p_L_np = sys_mf.get("b2s23p_idxL", np.zeros((0, 2, n_virt), dtype=int))
    has_b2s23p = (not v1_compat) and (b2s23p_L_np.shape[0] > 0) and (n_virt > 0)
    if has_b2s23p:
        b2s23p_R_np = sys_mf["b2s23p_idxR"]
        j_b2s23p_Ls = jnp.array(np.maximum(b2s23p_L_np, 0), dtype=int)
        j_b2s23p_Lm = jnp.array(b2s23p_L_np >= 0, dtype=jnp.float64)
        j_b2s23p_Rs = jnp.array(np.maximum(b2s23p_R_np, 0), dtype=int)
        j_b2s23p_Rm = jnp.array(b2s23p_R_np >= 0, dtype=jnp.float64)
        j_b2s23p_gJ = jnp.array(sys_mf["b2s23p_gJ"], dtype=int)
        j_b2s23p_gK = jnp.array(sys_mf["b2s23p_gK"], dtype=int)
        j_b2s23p_Hs = jnp.array(sys_mf["b2s23p_H_same"])
        j_b2s23p_Ho = jnp.array(sys_mf["b2s23p_H_off"])

    r3_1v_np = sys_mf.get("r3_1v_idx", np.zeros((0, n_virt), dtype=int))
    has_r3_1v = (not v1_compat) and (r3_1v_np.shape[0] > 0) and (n_virt > 0)
    if has_r3_1v:
        j_r3_1v_safe = jnp.array(np.maximum(r3_1v_np, 0), dtype=int)
        j_r3_1v_mask = jnp.array(r3_1v_np >= 0, dtype=jnp.float64) * jnp.array(sys_mf["r3_1v_wt"])
    n_r3_1b0 = len(sys_mf.get("r3_1b0_m", []))
    n_r3_1b1 = len(sys_mf.get("r3_1b1_m", []))
    if n_r3_1b0 > 0:
        j_r3_1b0_m = jnp.array(sys_mf["r3_1b0_m"])
        j_r3_1b0_ch = jnp.array(sys_mf["r3_1b0_ch"])
        j_r3_1b0_fp = jnp.array(sys_mf["r3_1b0_fp"])
        j_r3_1b0_K = jnp.array(sys_mf["r3_1b0_K"])
    if n_r3_1b1 > 0:
        j_r3_1b1_m = jnp.array(sys_mf["r3_1b1_m"])
        j_r3_1b1_ch = jnp.array(sys_mf["r3_1b1_ch"])
        j_r3_1b1_fp = jnp.array(sys_mf["r3_1b1_fp"])
        j_r3_1b1_K = jnp.array(sys_mf["r3_1b1_K"])
    r3_2b0_w_np = sys_mf.get("r3_2b0_w", np.zeros((0, 0)))
    r3_2b1_w_np = sys_mf.get("r3_2b1_w", np.zeros((0, 0)))
    has_r3_2b0 = has_r3_1v and (r3_2b0_w_np.size > 0) and (n_m0 > 0)
    has_r3_2b1 = has_r3_1v and (r3_2b1_w_np.size > 0) and (n_m1 > 0)
    if has_r3_2b0 or has_r3_2b1:
        j_v_eta_r3 = jnp.array(sys_mf["v_eta"])
        j_eri_r3_vc3 = jnp.array(sys_mf["eri_r3_vc3"])
        j_K_r3_sh0 = jnp.array(sys_mf["K_r3_sh0"])
        j_K_r3_sh1 = jnp.array(sys_mf["K_r3_sh1"])
        n_r3_scan_x = int(sys_mf["eri_r3_vc3"].shape[0])
        if has_r3_2b0:
            j_r3_2b0_m = jnp.array(sys_mf["r3_2b0_m"])
            j_r3_2b0_ch = jnp.array(sys_mf["r3_2b0_ch"])
            j_r3_2b0_w = jnp.array(r3_2b0_w_np)
        if has_r3_2b1:
            j_r3_2b1_m = jnp.array(sys_mf["r3_2b1_m"])
            j_r3_2b1_ch = jnp.array(sys_mf["r3_2b1_ch"])
            j_r3_2b1_w = jnp.array(r3_2b1_w_np)

    n_a1b2 = len(sys_mf.get("a1b2_m0", []))
    if n_a1b2 > 0:
        j_a1b2_m0 = jnp.array(sys_mf["a1b2_m0"])
        j_a1b2_pair = jnp.array(sys_mf["a1b2_pair"])
        j_a1b2_K = jnp.array(sys_mf["a1b2_K"])
    n_io0 = len(sys_mf.get("io0_m1", []))
    n_io1 = len(sys_mf.get("io1_m0", []))
    if n_io0 > 0:
        j_io0_m1, j_io0_m2, j_io0_M = jnp.array(sys_mf["io0_m1"]), jnp.array(sys_mf["io0_m2"]), jnp.array(sys_mf["io0_M"])
    if n_io1 > 0:
        j_io1_m0, j_io1_m1, j_io1_M = jnp.array(sys_mf["io1_m0"]), jnp.array(sys_mf["io1_m1"]), jnp.array(sys_mf["io1_M"])

    is_o1, o_i, o_j = sys_mf["is_o1"], sys_mf["o_i"], sys_mf["o_j"]
    v_len, v_a, v_b = sys_mf["v_len"], sys_mf["v_a"], sys_mf["v_b"]

    idx_10 = np.nonzero(is_o1 & (v_len == 0))[0]
    idx_11 = np.nonzero(is_o1 & (v_len == 1))[0]
    idx_12 = np.nonzero(is_o1 & (v_len == 2))[0]
    idx_20 = np.nonzero((~is_o1) & (v_len == 0))[0]
    idx_21 = np.nonzero((~is_o1) & (v_len == 1))[0]
    idx_22 = np.nonzero((~is_o1) & (v_len == 2))[0]

    j_10_i = jnp.array(o_i[idx_10])
    j_11_i, j_11_a = jnp.array(o_i[idx_11]), jnp.array(v_a[idx_11])
    j_12_i, j_12_a, j_12_b = jnp.array(o_i[idx_12]), jnp.array(v_a[idx_12]), jnp.array(v_b[idx_12])
    j_20_i, j_20_j = jnp.array(o_i[idx_20]), jnp.array(o_j[idx_20])
    j_21_i, j_21_j, j_21_a = jnp.array(o_i[idx_21]), jnp.array(o_j[idx_21]), jnp.array(v_a[idx_21])
    j_22_i, j_22_j, j_22_a, j_22_b = (
        jnp.array(o_i[idx_22]), jnp.array(o_j[idx_22]), jnp.array(v_a[idx_22]), jnp.array(v_b[idx_22])
    )
    j_is_o1, j_o_i, j_o_j = jnp.array(is_o1), jnp.array(o_i), jnp.array(o_j)
    j_v_len, j_v_a, j_v_b = jnp.array(v_len), jnp.array(v_a), jnp.array(v_b)

    # Footprint tables
    j_fp_is1 = jnp.array(sys_mf["fp_is1"])
    j_fp_oi = jnp.array(sys_mf["fp_oi"])
    j_fp_oj = jnp.array(sys_mf["fp_oj"])
    j_fp_dnu_len = jnp.array(sys_mf["fp_dnu_len"])
    j_fp_dnu_0 = jnp.array(sys_mf["fp_dnu_0"])
    j_fp_dnu_1 = jnp.array(sys_mf["fp_dnu_1"])
    j_fp_dmu_len = jnp.array(sys_mf["fp_dmu_len"])
    j_fp_dmu_0 = jnp.array(sys_mf["fp_dmu_0"])
    j_fp_dmu_1 = jnp.array(sys_mf["fp_dmu_1"])

    # Class A tables
    j_m0_fp = jnp.array(sys_mf["m0_fp"])
    j_m1_fp = jnp.array(sys_mf["m1_fp"])
    j_d0_src, j_d0_m, j_d0_a = jnp.array(sys_mf["d0_src"]), jnp.array(sys_mf["d0_m"]), jnp.array(sys_mf["d0_a"])
    j_o0_src, j_o0_m, j_o0_a, j_o0_b = (
        jnp.array(sys_mf["o0_src"]), jnp.array(sys_mf["o0_m"]), jnp.array(sys_mf["o0_a"]), jnp.array(sys_mf["o0_b"])
    )
    j_o1_src, j_o1_m, j_o1_a, j_o1_b = (
        jnp.array(sys_mf["o1_src"]), jnp.array(sys_mf["o1_m"]), jnp.array(sys_mf["o1_a"]), jnp.array(sys_mf["o1_b"])
    )

    j_V_mat = jnp.array(sys_mf["V_mat"])
    j_G_plus = jnp.array(sys_mf["G_plus"])
    j_G_minus = jnp.array(sys_mf["G_minus"])
    j_D_plus = jnp.array(sys_mf["D_plus"])
    j_D_minus = jnp.array(sys_mf["D_minus"])
    j_K_xxxd = jnp.array(sys_mf["K_xxxd"])
    j_K_xxxx = jnp.array(sys_mf["K_xxxx"])

    j_sh0_m1, j_sh0_m2, j_sh0_val = jnp.array(sys_mf["sh0_m1"]), jnp.array(sys_mf["sh0_m2"]), jnp.array(sys_mf["sh0_val"])
    j_sh1_m1, j_sh1_m2, j_sh1_val = jnp.array(sys_mf["sh1_m1"]), jnp.array(sys_mf["sh1_m2"]), jnp.array(sys_mf["sh1_val"])
    j_ov0_m1, j_ov0_m2, j_ov0_wt, j_ov0_M = (
        jnp.array(sys_mf["ov0_m1"]), jnp.array(sys_mf["ov0_m2"]), jnp.array(sys_mf["ov0_wt"]), jnp.array(sys_mf["ov0_M"])
    )
    j_ov1_m1, j_ov1_m2, j_ov1_wt, j_ov1_M = (
        jnp.array(sys_mf["ov1_m1"]), jnp.array(sys_mf["ov1_m2"]), jnp.array(sys_mf["ov1_wt"]), jnp.array(sys_mf["ov1_M"])
    )
    j_st_m0, j_st_m1, j_st_M = jnp.array(sys_mf["st_m0"]), jnp.array(sys_mf["st_m1"]), jnp.array(sys_mf["st_M"])
    has_oo0 = n_m0 > 1 and float(np.max(np.abs(sys_mf["h_oo0"]))) > 0.0
    has_oo1 = n_m1 > 1 and float(np.max(np.abs(sys_mf["h_oo1"]))) > 0.0
    j_h_oo0 = jnp.array(sys_mf["h_oo0"])
    j_h_oo1 = jnp.array(sys_mf["h_oo1"])

    # B1/D/C_PT <-> A
    n_b1a = len(sys_mf["b1a_m0"])
    j_b1a_m0 = jnp.array(sys_mf["b1a_m0"])
    j_b1a_grp = jnp.array(sys_mf["b1a_grp"])
    j_b1a_w0 = jnp.array(sys_mf["b1a_w0"])
    j_b1a_idx = jnp.array(sys_mf["b1a_b1_idx"])
    j_b1a_F = jnp.array(sys_mf["b1a_F"])
    j_b1a_eri = jnp.array(sys_mf["b1a_eri"])
    if n_b1a > 0 and n_e > 0:
        # Precompute shared-virtual 2e matrix for a != c: (p1 e_a | e_a e_c) + (p1 e_c | e_a e_a)
        # Note: b1a_eri[k, p, a, b, c] = (p1 e_b | e_a e_c)!
        # So b=a -> (p1 e_a | e_a e_c), c=a -> (p1 e_b | e_a e_a)
        eri_aac = np.einsum("kpacc->kpac", sys_mf["b1a_eri"].transpose(0, 1, 2, 3, 4)) if False else None
        b1a_shared_off = np.zeros((n_b1a, 2, n_e, n_e), dtype=np.float64)
        b1a_shared_diag = np.zeros((n_b1a, 2, n_e), dtype=np.float64)
        for a_ in range(n_e):
            b1a_shared_off[:, :, a_, :] = sys_mf["b1a_eri"][:, :, a_, a_, :] + sys_mf["b1a_eri"][:, :, a_, :, a_]
            b1a_shared_off[:, :, a_, a_] = 0.0
            b1a_shared_diag[:, :, a_] = sys_mf["b1a_eri"][:, :, a_, a_, a_]
        j_b1a_sh_off = jnp.array(b1a_shared_off)
        j_b1a_sh_diag = jnp.array(b1a_shared_diag)
    else:
        j_b1a_sh_off = jnp.zeros((0, 2, n_e, n_e), dtype=jnp.float64)
        j_b1a_sh_diag = jnp.zeros((0, 2, n_e), dtype=jnp.float64)

    n_da = len(sys_mf["da_d_idx"])
    j_da_d_idx, j_da_m0, j_da_H = jnp.array(sys_mf["da_d_idx"]), jnp.array(sys_mf["da_m0"]), jnp.array(sys_mf["da_H"])
    n_pta = len(sys_mf["pta_pt_idx"])
    j_pta_pt_idx, j_pta_m0 = jnp.array(sys_mf["pta_pt_idx"]), jnp.array(sys_mf["pta_m0"])
    j_pta_I, j_pta_J, j_pta_H = jnp.array(sys_mf["pta_I"]), jnp.array(sys_mf["pta_J"]), jnp.array(sys_mf["pta_H"])

    # Tiny BCD sparse edges
    n_bso = len(sys_mf["bso_r"])
    j_bso_r, j_bso_c, j_bso_h, j_bso_vu = (
        jnp.array(sys_mf["bso_r"]), jnp.array(sys_mf["bso_c"]), jnp.array(sys_mf["bso_h"]), jnp.array(sys_mf["bso_vu"])
    )
    j_bso_is1 = jnp.array(is_o1[sys_mf["bso_r"]]) if n_bso > 0 else jnp.zeros((0,), dtype=bool)
    j_bso_oi = jnp.array(o_i[sys_mf["bso_r"]]) if n_bso > 0 else jnp.zeros((0,), dtype=int)
    j_bso_oj = jnp.array(o_j[sys_mf["bso_r"]]) if n_bso > 0 else jnp.zeros((0,), dtype=int)

    n_bdo = len(sys_mf["bdo_r"])
    j_bdo_r, j_bdo_c, j_bdo_h = jnp.array(sys_mf["bdo_r"]), jnp.array(sys_mf["bdo_c"]), jnp.array(sys_mf["bdo_h"])
    j_bdo_dnu_len, j_bdo_dnu_0, j_bdo_dnu_1 = (
        jnp.array(sys_mf["bdo_dnu_len"]), jnp.array(sys_mf["bdo_dnu_0"]), jnp.array(sys_mf["bdo_dnu_1"])
    )
    j_bdo_dmu_len, j_bdo_dmu_0, j_bdo_dmu_1 = (
        jnp.array(sys_mf["bdo_dmu_len"]), jnp.array(sys_mf["bdo_dmu_0"]), jnp.array(sys_mf["bdo_dmu_1"])
    )
    j_bdo_vlen, j_bdo_va = jnp.array(sys_mf["bdo_vlen"]), jnp.array(sys_mf["bdo_va"])

    eye_v = jnp.eye(n_virt, dtype=bool)
    off_v = ~eye_v
    triu_v = jnp.triu(jnp.ones((n_virt, n_virt), dtype=bool), k=0)

    @jax.jit
    def energy_and_grad(C_dyn):
        def loss(C):
            w_raw = C * C
            w = (j_w_scale * w_raw) if has_w_scale else w_raw
            # 1. Virtual-cavity + Kikuchi-3 marginals (O(n_o^2 n_v^2 + n_o^3) = O(N^4))
            W1_v0 = jnp.zeros((n_occ,), dtype=jnp.float64)
            W1_v1 = jnp.zeros((n_occ, n_virt), dtype=jnp.float64)
            W1_v2 = jnp.zeros((n_occ, n_virt, n_virt), dtype=jnp.float64)
            W2_v0 = jnp.zeros((n_occ, n_occ), dtype=jnp.float64)
            W2_v1 = jnp.zeros((n_occ, n_occ, n_virt), dtype=jnp.float64)
            W2_v2 = jnp.zeros((n_occ, n_occ, n_virt, n_virt), dtype=jnp.float64)

            if len(idx_10) > 0: W1_v0 = W1_v0.at[j_10_i].add(w[idx_10])
            if len(idx_11) > 0: W1_v1 = W1_v1.at[j_11_i, j_11_a].add(w[idx_11])
            if len(idx_12) > 0:
                w12 = w[idx_12]
                W1_v2 = W1_v2.at[j_12_i, j_12_a, j_12_b].add(w12).at[j_12_i, j_12_b, j_12_a].add(w12)
            if len(idx_20) > 0:
                w20 = w[idx_20]
                W2_v0 = W2_v0.at[j_20_i, j_20_j].add(w20).at[j_20_j, j_20_i].add(w20)
            if len(idx_21) > 0:
                w21 = w[idx_21]
                W2_v1 = W2_v1.at[j_21_i, j_21_j, j_21_a].add(w21).at[j_21_j, j_21_i, j_21_a].add(w21)
            if len(idx_22) > 0:
                w22 = w[idx_22]
                W2_v2 = (
                    W2_v2.at[j_22_i, j_22_j, j_22_a, j_22_b].add(w22)
                    .at[j_22_i, j_22_j, j_22_b, j_22_a].add(w22)
                    .at[j_22_j, j_22_i, j_22_a, j_22_b].add(w22)
                    .at[j_22_j, j_22_i, j_22_b, j_22_a].add(w22)
                )

            if use_vcav_v2:
                cav = solve_virtual_cavity_agg_v2_jax(W1_v0, W1_v1, W1_v2, W2_v0, W2_v1, W2_v2, n_c_sys, n_p_sys, n_e)
            else:
                cav = solve_virtual_cavity_agg_jax(W1_v0, W1_v1, W1_v2, W2_v0, W2_v1, W2_v2)
            p_bar_1, p_bar_2 = cav["p_bar_1"], cav["p_bar_2"]
            m_v1, m_v2, m_1v, m_2v = cav["m_v1"], cav["m_v2"], cav["m_1v"], cav["m_2v"]

            # Flat P_vac (O(N^4))
            pb = jnp.where(j_is_o1, p_bar_1[j_o_i], p_bar_2[j_o_i, j_o_j])
            if n_virt > 0:
                m_a = jnp.where(j_is_o1, m_v1[j_v_a, j_o_i], m_v2[j_v_a, j_o_i, j_o_j])
                m_b = jnp.where(j_is_o1, m_v1[j_v_b, j_o_i], m_v2[j_v_b, j_o_i, j_o_j])
                fv = jnp.where(j_v_len == 0, 1.0, jnp.where(j_v_len == 1, m_a, m_a * m_b))
            else:
                fv = jnp.ones_like(pb)
            P_vac = pb * fv

            # Driving energy (ALL classes) + BCD diagonals (uses unscaled w_raw = C^2!)
            e_tot = 2.0 * jnp.sum(P_vac * v_j * C)
            if n_dyn > n_A_end:
                e_tot = e_tot + jnp.sum(P_vac[n_A_end:] * bcd_diag_j * w_raw[n_A_end:])

            # Per-footprint cavity factors
            p_bar_fp = jnp.where(j_fp_is1, p_bar_1[j_fp_oi], p_bar_2[j_fp_oi, j_fp_oj])  # (n_fp,)
            if n_virt > 0:
                m_v_fp = jnp.where(
                    j_fp_is1[:, None],
                    m_v1[:, j_fp_oi].T,
                    m_v2[:, j_fp_oi, j_fp_oj].T,
                )  # (n_fp, n_virt)
            else:
                m_v_fp = jnp.ones((len(sys_mf["fp_is1"]), 0), dtype=jnp.float64)

            # 2. Unpack Class A tensors T0 (n_m0, n_v, n_v) and T1 (n_m1, n_v, n_v)
            if n_m0 > 0:
                T0 = jnp.zeros((n_m0, n_virt, n_virt), dtype=jnp.float64)
                if len(sys_mf["d0_src"]) > 0:
                    T0 = T0.at[j_d0_m, j_d0_a, j_d0_a].set(C[j_d0_src])
                if len(sys_mf["o0_src"]) > 0:
                    v0_off = C[j_o0_src] * INV_SQRT2
                    T0 = T0.at[j_o0_m, j_o0_a, j_o0_b].set(v0_off).at[j_o0_m, j_o0_b, j_o0_a].set(v0_off)
                pb0 = p_bar_fp[j_m0_fp]     # (n_m0,)
                m0 = m_v_fp[j_m0_fp]        # (n_m0, n_virt)
                gam0 = jnp.where(eye_v[None, :, :], m0[:, :, None], m0[:, :, None] * m0[:, None, :])
                T0_hat = T0 * gam0
                s0 = (1.0 - m0) / m0

                # 2a. Class A sigma=0 scalar_h
                if len(sys_mf["sh0_m1"]) > 0:
                    e_tot = e_tot + jnp.sum(
                        pb0[j_sh0_m1] * j_sh0_val * jnp.sum(T0[j_sh0_m1] * T0[j_sh0_m2] * gam0[j_sh0_m1], axis=(1, 2))
                    )

                # 2b. Class A sigma=0 VVVV (O(n_m0 n_v^4) GEMM) + exact O(n_m0 n_v^3) Delta^shared
                T0_flat = T0_hat.reshape(n_m0, n_virt * n_virt)
                e_vvvv0 = jnp.sum(pb0 * jnp.sum((T0_flat @ j_V_mat) * T0_flat, axis=1))
                tmp0 = jnp.einsum("mxb,xbd->mxd", T0_hat, j_G_plus)
                e_vvvv0 = e_vvvv0 + 2.0 * jnp.sum(pb0[:, None] * s0 * jnp.sum(tmp0 * T0_hat, axis=2))
                e_vvvv0 = e_vvvv0 + jnp.sum(pb0[:, None, None] * (s0[:, :, None] * s0[:, None, :]) * (T0_hat * T0_hat) * j_D_plus[None, :, :])
                diag_T0 = jnp.diagonal(T0_hat, axis1=1, axis2=2)
                e_vvvv0 = e_vvvv0 - 4.0 * jnp.sum(pb0[:, None, None] * s0[:, :, None] * diag_T0[:, :, None] * T0_hat * j_K_xxxd[None, :, :])
                e_vvvv0 = e_vvvv0 - 3.0 * jnp.sum(pb0[:, None] * s0 * (diag_T0 * diag_T0) * j_K_xxxx[None, :])
                e_tot = e_tot + e_vvvv0

                # 2c. Class A sigma=0 V1 + OVOV (O(n_ov0 n_v^3) batched GEMM + exact O(n_ov0 n_v^2) shared)
                if len(sys_mf["ov0_m1"]) > 0:
                    m_ov0 = m0[j_ov0_m1]
                    Z2_0 = T0_hat[j_ov0_m2] / m_ov0[:, None, :]
                    G_ac0 = jnp.einsum("kab,kcb->kac", T0_hat[j_ov0_m1], Z2_0)
                    e_ov0 = 2.0 * jnp.sum(j_ov0_wt * pb0[j_ov0_m1] * jnp.sum(G_ac0 * j_ov0_M, axis=(1, 2)))
                    M0_diag = jnp.diagonal(j_ov0_M, axis1=1, axis2=2)
                    TT0_off = jnp.where(off_v[None, :, :], T0[j_ov0_m1] * T0[j_ov0_m2], 0.0)
                    e_ov0 = e_ov0 + 2.0 * jnp.sum(
                        j_ov0_wt * pb0[j_ov0_m1] * jnp.einsum("kab,ka,kb->k", TT0_off, m_ov0 * (1.0 - m_ov0) * M0_diag, m_ov0)
                    )
                    e_tot = e_tot + e_ov0

            if n_m1 > 0:
                T1 = jnp.zeros((n_m1, n_virt, n_virt), dtype=jnp.float64)
                if len(sys_mf["o1_src"]) > 0:
                    v1_off = C[j_o1_src] * INV_SQRT2
                    T1 = T1.at[j_o1_m, j_o1_a, j_o1_b].set(v1_off).at[j_o1_m, j_o1_b, j_o1_a].set(-v1_off)
                pb1 = p_bar_fp[j_m1_fp]
                m1 = m_v_fp[j_m1_fp]
                gam1 = m1[:, :, None] * m1[:, None, :]
                T1_hat = T1 * gam1
                s1 = (1.0 - m1) / m1

                # 2d. Class A sigma=1 scalar_h
                if len(sys_mf["sh1_m1"]) > 0:
                    e_tot = e_tot + jnp.sum(
                        pb1[j_sh1_m1] * j_sh1_val * jnp.sum(T1[j_sh1_m1] * T1[j_sh1_m2] * gam1[j_sh1_m1], axis=(1, 2))
                    )

                # 2e. Class A sigma=1 VVVV (O(n_m1 n_v^4) GEMM) + exact O(n_m1 n_v^3) Delta^shared
                T1_flat = T1_hat.reshape(n_m1, n_virt * n_virt)
                e_vvvv1 = jnp.sum(pb1 * jnp.sum((T1_flat @ j_V_mat) * T1_flat, axis=1))
                tmp1 = jnp.einsum("mxb,xbd->mxd", T1_hat, j_G_minus)
                e_vvvv1 = e_vvvv1 + 2.0 * jnp.sum(pb1[:, None] * s1 * jnp.sum(tmp1 * T1_hat, axis=2))
                e_vvvv1 = e_vvvv1 + jnp.sum(pb1[:, None, None] * (s1[:, :, None] * s1[:, None, :]) * (T1_hat * T1_hat) * j_D_minus[None, :, :])
                e_tot = e_tot + e_vvvv1

                # 2f. Class A sigma=1 V1 + OVOV
                if len(sys_mf["ov1_m1"]) > 0:
                    m_ov1 = m1[j_ov1_m1]
                    Z2_1 = T1_hat[j_ov1_m2] / m_ov1[:, None, :]
                    G_ac1 = jnp.einsum("kab,kcb->kac", T1_hat[j_ov1_m1], Z2_1)
                    e_ov1 = 2.0 * jnp.sum(j_ov1_wt * pb1[j_ov1_m1] * jnp.sum(G_ac1 * j_ov1_M, axis=(1, 2)))
                    M1_diag = jnp.diagonal(j_ov1_M, axis1=1, axis2=2)
                    TT1_off = jnp.where(off_v[None, :, :], T1[j_ov1_m1] * T1[j_ov1_m2], 0.0)
                    e_ov1 = e_ov1 + 2.0 * jnp.sum(
                        j_ov1_wt * pb1[j_ov1_m1] * jnp.einsum("kab,ka,kb->k", TT1_off, m_ov1 * (1.0 - m_ov1) * M1_diag, m_ov1)
                    )
                    e_tot = e_tot + e_ov1

            # 3. Class A Cross sigma=0 <-> sigma=1 OVOV (within same O)
            if len(sys_mf["st_m0"]) > 0:
                m_st = m0[j_st_m0]
                if v1_compat:
                    # Exact v1_compat: A0 antisymmetric upper, S1 symmetric upper
                    A0 = jnp.zeros((n_m0, n_virt, n_virt), dtype=jnp.float64)
                    if len(sys_mf["o0_src"]) > 0:
                        v0_off = C[j_o0_src] * INV_SQRT2
                        A0 = A0.at[j_o0_m, j_o0_a, j_o0_b].set(v0_off).at[j_o0_m, j_o0_b, j_o0_a].set(-v0_off)
                    S1 = jnp.zeros((n_m1, n_virt, n_virt), dtype=jnp.float64)
                    if len(sys_mf["o1_src"]) > 0:
                        v1_off = C[j_o1_src] * INV_SQRT2
                        S1 = S1.at[j_o1_m, j_o1_a, j_o1_b].set(v1_off).at[j_o1_m, j_o1_b, j_o1_a].set(v1_off)
                    L_mat = A0[j_st_m0]
                    R_mat = S1[j_st_m1]
                    L_hat = L_mat * (m_st[:, :, None] * m_st[:, None, :])
                    R_hat = R_mat * (m_st[:, :, None] * m_st[:, None, :])
                else:
                    # True quantum-mechanical H_st (-d_bc + d_ad): true sym T0 & antisym T1!
                    L_mat = T0[j_st_m0]
                    R_mat = T1[j_st_m1]
                    L_hat = T0_hat[j_st_m0]
                    R_hat = T1_hat[j_st_m1]

                Z_st = R_hat / m_st[:, None, :]
                G_st = jnp.einsum("kab,kcb->kac", L_hat, Z_st)
                e_st = 4.0 * jnp.sum(pb0[j_st_m0] * jnp.sum(G_st * j_st_M, axis=(1, 2)))
                Mst_diag = jnp.diagonal(j_st_M, axis1=1, axis2=2)
                LR_off = jnp.where(off_v[None, :, :], L_mat * R_mat, 0.0)
                e_st = e_st + 4.0 * jnp.sum(
                    pb0[j_st_m0] * jnp.einsum("kab,ka,kb->k", LR_off, m_st * (1.0 - m_st) * Mst_diag, m_st)
                )
                e_tot = e_tot + e_st

            # 4. Class A Inter-block OOOO + Hole-Fock (lax.scan over a: O(n_o^4 n_v^2) time, O(n_o^4) RAM!)
            if has_oo0 or has_oo1:
                def _interblock_oo(Y_upper, h_oo_mat, m_fp_idx):
                    # Y_upper[m, a, b] = sqrt(P_vac(m, a, b)) * C[m, a, b] for a <= b, 0 otherwise
                    # Scan over a = 0 .. n_virt - 1 so peak RAM is strictly O(n_m^2) = O(n_o^4)!
                    def scan_body(acc, a_idx):
                        # Build (n_fp, n_fp) factor sqrt(f_dnu(a) * f_dmu(a))
                        f_dnu = jnp.where(
                            j_fp_dnu_len == 1,
                            m_1v[j_fp_dnu_0, a_idx],
                            jnp.where(j_fp_dnu_len == 2, m_2v[j_fp_dnu_0, j_fp_dnu_1, a_idx], 1.0),
                        )
                        f_dmu = jnp.where(
                            j_fp_dmu_len == 1,
                            m_1v[j_fp_dmu_0, a_idx],
                            jnp.where(j_fp_dmu_len == 2, m_2v[j_fp_dmu_0, j_fp_dmu_1, a_idx], 1.0),
                        )
                        fac_fp = jnp.sqrt(jnp.maximum(0.0, f_dnu * f_dmu))  # (n_fp, n_fp)
                        fac_m = fac_fp[m_fp_idx[:, None], m_fp_idx[None, :]]  # (n_m, n_m)
                        Ya = Y_upper[:, a_idx, :]  # (n_m, n_virt)
                        Ga = Ya @ Ya.T             # (n_m, n_m)
                        return acc + jnp.sum(h_oo_mat * fac_m * Ga), None

                    total_oo, _ = jax.lax.scan(scan_body, jnp.array(0.0, dtype=jnp.float64), jnp.arange(n_virt))
                    return total_oo

                if has_oo0:
                    # Recover true C_{m, (a,b)} on upper triangle a <= b (multiply off-diag by sqrt(2))
                    C0_up = jnp.where(eye_v[None, :, :], T0, jnp.where(triu_v[None, :, :], T0 * math.sqrt(2.0), 0.0))
                    Y0_up = jnp.sqrt(jnp.maximum(0.0, pb0[:, None, None] * gam0)) * C0_up
                    e_tot = e_tot + _interblock_oo(Y0_up, j_h_oo0, j_m0_fp)
                if has_oo1:
                    C1_up = jnp.where(triu_v[None, :, :], T1 * math.sqrt(2.0), 0.0)
                    Y1_up = jnp.sqrt(jnp.maximum(0.0, pb1[:, None, None] * gam1)) * C1_up
                    e_tot = e_tot + _interblock_oo(Y1_up, j_h_oo1, j_m1_fp)

            # 5. Matrix-free B.1(I) <-> Class A(O={I}, sigma=0) on external virtuals e_idx
            if n_b1a > 0 and n_e > 0:
                T_e = T0_hat[j_b1a_m0, :n_e, :n_e]   # (n_b1a, n_e, n_e)
                m_e = m0[j_b1a_m0, :n_e]             # (n_b1a, n_e)
                s_e = (1.0 - m_e) / m_e              # (n_b1a, n_e)
                pb_I = p_bar_1[j_b1a_grp]            # (n_b1a,)
                b1_c = C[j_b1a_idx]                  # (n_b1a, 2, n_e)
                b1_hat = b1_c * m_e[:, None, :]      # (n_b1a, 2, n_e)
                pref = 2.0 * math.sqrt(2.0) * j_b1a_w0 * pb_I

                # 1-body F_I term: 2*sqrt(2)*w0*p_bar * sum_{p,a,c} (b1_hat[p,a]/m_a) * T_e[a,c] * F[p,c]
                e_b1a_F = jnp.sum(
                    pref * jnp.einsum("kpa,kac,kpc->k", b1_c, T_e, j_b1a_F)
                )
                # Factorized 2-body ERI term: sum_{p,a,b,c} b1_hat[p,a] * eri[p,a,b,c] * T_e[b,c]
                e_b1a_E = jnp.sum(
                    pref * jnp.einsum("kpa,kpabc,kbc->k", b1_hat, j_b1a_eri, T_e)
                )
                # Exact shared-virtual corrections (a == b != c, a == c != b, and a == b == c)
                e_b1a_sh1 = jnp.sum(
                    pref * jnp.einsum("kpa,ka,kac,kpac->k", b1_hat, s_e, T_e, j_b1a_sh_off)
                )
                T_e_diag = jnp.diagonal(T_e, axis1=1, axis2=2)  # (n_b1a, n_e)
                e_b1a_sh2 = jnp.sum(
                    pref * jnp.einsum("kpa,ka,ka,kpa->k", b1_hat, s_e, T_e_diag, j_b1a_sh_diag)
                )
                e_tot = e_tot + e_b1a_F + e_b1a_E + e_b1a_sh1 + e_b1a_sh2

            # 6. Matrix-free D_OS(I)/D_PERP(I) <-> Class A(O={I}, sigma=0)
            if n_da > 0 and n_e > 0:
                e_da = 2.0 * jnp.sum(
                    pb0[j_da_m0] * C[j_da_d_idx] * jnp.einsum("kbc,kbc->k", T0_hat[j_da_m0, :n_e, :n_e], j_da_H)
                )
                e_tot = e_tot + e_da

            # 7. Matrix-free C_PT(I -> J) <-> Class A(O={I}, sigma=0)
            if n_pta > 0 and n_e > 0:
                q_pre = jnp.sqrt(jnp.maximum(0.0, p_bar_1[j_pta_I] * p_bar_1[j_pta_J] * p_bar_2[j_pta_I, j_pta_J]))
                T_sqrt = T0[j_pta_m0, :n_e, :n_e] * jnp.sqrt(jnp.maximum(0.0, gam0[j_pta_m0, :n_e, :n_e]))
                e_pta = 2.0 * jnp.sum(
                    q_pre * C[j_pta_pt_idx] * jnp.einsum("kbc,kbc->k", T_sqrt, j_pta_H)
                )
                e_tot = e_tot + e_pta

            # 8. Tiny O(N^3) BCD-only off-diagonal couplings
            if n_bso > 0:
                pb_bso = jnp.where(j_bso_is1, p_bar_1[j_bso_oi], p_bar_2[j_bso_oi, j_bso_oj])
                if n_virt > 0:
                    prod_m = jnp.ones((n_bso,), dtype=jnp.float64)
                    for col_m in range(2):
                        vid = j_bso_vu[:, col_m]
                        safe_v = jnp.maximum(vid, 0)
                        mv = jnp.where(j_bso_is1, m_v1[safe_v, j_bso_oi], m_v2[safe_v, j_bso_oi, j_bso_oj])
                        prod_m = prod_m * jnp.where(vid >= 0, mv, 1.0)
                    q_bso = pb_bso * prod_m
                else:
                    q_bso = pb_bso
                e_tot = e_tot + 2.0 * jnp.sum(q_bso * C[j_bso_r] * C[j_bso_c] * j_bso_h)

            if n_bdo > 0:
                def occ_fac_b(dlen, d0, d1):
                    if n_virt > 0:
                        f1_v, f2_v = m_1v[d0, j_bdo_va], m_2v[d0, d1, j_bdo_va]
                    else:
                        f1_v, f2_v = p_bar_1[d0], p_bar_2[d0, d1]
                    f1 = jnp.where(j_bdo_vlen > 0, f1_v, p_bar_1[d0])
                    f2 = jnp.where(j_bdo_vlen > 0, f2_v, p_bar_2[d0, d1])
                    return jnp.where(dlen == 1, f1, jnp.where(dlen == 2, f2, 1.0))

                f_dnu_b = occ_fac_b(j_bdo_dnu_len, j_bdo_dnu_0, j_bdo_dnu_1)
                f_dmu_b = occ_fac_b(j_bdo_dmu_len, j_bdo_dmu_0, j_bdo_dmu_1)
                q_bdo = jnp.sqrt(jnp.maximum(0.0, P_vac[j_bdo_r] * f_dnu_b * P_vac[j_bdo_c] * f_dmu_b))
                e_tot = e_tot + 2.0 * jnp.sum(q_bdo * C[j_bdo_r] * C[j_bdo_c] * j_bdo_h)

            # 9. Phase 2 Matrix-Free Inter-Bond B.2a_T Contraction (v2_theory.md §5.1 #2, O(n_p^3 n_v)!)
            if has_b2t_off:
                C_b2t = C[j_b2t_safe] * j_b2t_mask
                # Avoid sqrt(0.0) NaN gradient on masked-out entries by substituting 1.0 BEFORE sqrt!
                m_I_vb = m_1v[j_pair_grps, :][:, None, None, :]
                arg_b2t = jnp.where(j_b2t_mask > 0.5, jnp.maximum(1e-30, P_vac[j_b2t_safe] * m_I_vb), 1.0)
                A_b2t = jnp.sqrt(arg_b2t) * C_b2t
                e_tot = e_tot + jnp.einsum("ijpv,ik,kjpv->", A_b2t, j_H_tt_tri, A_b2t)

            # 10. Patch A1-2: Matrix-Free B.2a <-> B.2a within same O = {I, J} (O(n_p^2 n_v^2)!)
            if has_b2b2:
                B_c = C[j_b2b2_safe] * j_b2b2_mask                        # (n_pair, 8, n_virt)
                pb_pair = p_bar_2[j_b2b2_oI, j_b2b2_oJ]                   # (n_pair,)
                m_pair = m_v2[:, j_b2b2_oI, j_b2b2_oJ].T                  # (n_pair, n_virt)
                # Same virtual v_b == v_c (s != t; H_same symmetric in s <-> t)
                Q_same = pb_pair[:, None] * m_pair
                e_b2_same = jnp.einsum("psv,pstv,ptv,pv->", B_c, j_b2b2_H_same, B_c, Q_same)
                # Different virtual v_b != v_c (batched GEMV via reshape + matmul for fast XLA compile!)
                B_hat = B_c * m_pair[:, None, :]
                n_p_b2 = B_hat.shape[0]
                H_off_2d = jnp.transpose(j_b2b2_H_off, (0, 1, 3, 2, 4)).reshape(n_p_b2, 8 * n_virt, 8 * n_virt)
                B_hat_1d = B_hat.reshape(n_p_b2, 8 * n_virt, 1)
                tmp_b2 = jnp.matmul(H_off_2d, B_hat_1d).reshape(n_p_b2, 8, n_virt)
                e_b2_off = jnp.sum(pb_pair[:, None, None] * B_hat * tmp_b2)
                e_tot = e_tot + e_b2_same + e_b2_off

            # 11. Patch A1-3: Matrix-Free Class C <-> Class A(O = {I, J}) (O(n_p^2 n_v^2)!)
            if n_ca0 > 0 and n_m0 > 0:
                e_tot = e_tot + 2.0 * jnp.sum(
                    pb0[j_ca0_m0] * C[j_ca0_c] * jnp.einsum("kab,kab->k", T0_hat[j_ca0_m0], j_ca0_H)
                )
            if n_ca1 > 0 and n_m1 > 0:
                e_tot = e_tot + 2.0 * jnp.sum(
                    pb1[j_ca1_m1] * C[j_ca1_c] * jnp.einsum("kab,kab->k", T1_hat[j_ca1_m1], j_ca1_H)
                )

            # 12. Patch A1-4: Matrix-Free B.2a <-> Class A(O = {I, J}) (O(n_p^2 n_v^3) = O(N^5) compute, O(N^4) RAM!)
            if has_b2b2:
                if n_b2aA0_1b > 0 and n_m0 > 0:
                    e_tot = e_tot + 2.0 * jnp.sum(
                        pb0[j_b2aA0_m] * jnp.einsum("ksc,kca,ksa->k", B_c[j_b2aA0_pair], T0_hat[j_b2aA0_m], j_b2aA0_1b)
                    )
                if n_b2aA1_1b > 0 and n_m1 > 0:
                    e_tot = e_tot + 2.0 * jnp.sum(
                        pb1[j_b2aA1_m] * jnp.einsum("ksc,kac,ksa->k", B_c[j_b2aA1_pair], T1_hat[j_b2aA1_m], j_b2aA1_1b)
                    )
                if has_b2a_2b0 or has_b2a_2b1:
                    eta2_v = j_v_eta * j_v_eta
                    eta_ab_v = j_v_eta[:, None] * j_v_eta[None, :]

                    def _b2aA_scan_body(acc, ip):
                        W_tot = jnp.zeros((n_virt, n_virt, n_virt), dtype=jnp.float64)
                        e_sh = jnp.array(0.0, dtype=jnp.float64)
                        if has_b2a_2b0:
                            m0_ip = j_b2a0_m[ip]
                            p0_ip = j_b2a0_pair[ip]
                            w0_ip = j_b2a0_w[ip]
                            b0_raw = jnp.einsum("ks,ksv->kv", w0_ip, B_c[p0_ip])
                            pb0_ip = pb0[m0_ip]
                            mv0_ip = m0[m0_ip]
                            b0_hat = (pb0_ip[:, None] * b0_raw) * mv0_ip * j_v_eta[None, :]
                            T0_ip = T0_hat[m0_ip]
                            T0_eta = T0_ip * eta_ab_v[None, :, :]
                            W_tot = W_tot + jnp.einsum("kc,kab->cab", b0_hat, T0_eta)
                            b0_sh = (pb0_ip[:, None] * b0_raw) * (1.0 - mv0_ip * eta2_v[None, :])
                            M0_sh = jnp.einsum("kc,kca,a->ca", b0_sh, T0_ip, j_v_eta)
                            e_sh = e_sh + jnp.sum(M0_sh * j_K_sh0[ip])
                        if has_b2a_2b1:
                            m1_ip = j_b2a1_m[ip]
                            p1_ip = j_b2a1_pair[ip]
                            w1_ip = j_b2a1_w[ip]
                            b1_raw = jnp.einsum("ks,ksv->kv", w1_ip, B_c[p1_ip])
                            pb1_ip = pb1[m1_ip]
                            mv1_ip = m1[m1_ip]
                            b1_hat = (pb1_ip[:, None] * b1_raw) * mv1_ip * j_v_eta[None, :]
                            T1_ip = T1_hat[m1_ip]
                            T1_eta = T1_ip * eta_ab_v[None, :, :]
                            W_tot = W_tot + jnp.einsum("kc,kab->cab", b1_hat, T1_eta)
                            b1_sh = (pb1_ip[:, None] * b1_raw) * (1.0 - mv1_ip * eta2_v[None, :])
                            M1_sh = jnp.einsum("kc,kac,a->ca", b1_sh, T1_ip, j_v_eta)
                            e_sh = e_sh + jnp.sum(M1_sh * j_K_sh1[ip])
                        return acc + 2.0 * (jnp.sum(W_tot * j_eri_pair_vc3[ip]) + e_sh), None

                    e_b2a_2b, _ = jax.lax.scan(
                        _b2aA_scan_body, jnp.array(0.0, dtype=jnp.float64), jnp.arange(n_pair_orbs_scan)
                    )
                    e_tot = e_tot + e_b2a_2b

            # 13. Round-3 Item 1a: Factorized BLAS 3-Pair Singlet Ring on B.2a_S & B.2a_S2 (O(n_p^3 n_v)!)
            if has_b2s_ring:
                C_b2s = C[j_b2s_safe] * j_b2s_mask
                m_J_r = m_1v[j_pair_grps_r3, :][:, None, None, :]
                arg_b2s = jnp.where(j_b2s_mask > 0.5, jnp.maximum(1e-30, P_vac[j_b2s_safe] * m_J_r), 1.0)
                A_b2s = jnp.sqrt(arg_b2s) * C_b2s
                e_tot = e_tot + jnp.einsum("jipv,ijk,kipv->", A_b2s, j_H_ring_3d, A_b2s)
            if has_b2s2_ring:
                C_b2s2r = C[j_b2s2_r_safe] * j_b2s2_r_mask
                m_J_r2 = m_1v[j_pair_grps_r3, :][:, None, None, :]
                arg_b2s2r = jnp.where(j_b2s2_r_mask > 0.5, jnp.maximum(1e-30, P_vac[j_b2s2_r_safe] * m_J_r2), 1.0)
                A_b2s2r = jnp.sqrt(arg_b2s2r) * C_b2s2r
                e_tot = e_tot + jnp.einsum("jipv,jk,kipv->", A_b2s2r, j_H_ring_s2, A_b2s2r)

            # 14. Round-3 Item 1b: Intra-O B.2a Sector-2 (S2/T2) <-> S2/T2 (O(n_p^2 n_v^2)!)
            if has_b2s2_dir:
                Bs2_c = C[j_b2s2_d_safe] * j_b2s2_d_mask
                pb_s2 = p_bar_2[j_b2s2_d_oI, j_b2s2_d_oJ]
                m_s2 = m_v2[:, j_b2s2_d_oI, j_b2s2_d_oJ].T
                Q_s2_same = pb_s2[:, None] * m_s2
                e_s2_same = jnp.einsum("psv,pstv,ptv,pv->", Bs2_c, j_b2s2_H_same, Bs2_c, Q_s2_same)
                Bs2_hat = Bs2_c * m_s2[:, None, :]
                n_s2_b = Bs2_hat.shape[0]
                H_s2_2d = jnp.transpose(j_b2s2_H_off, (0, 1, 3, 2, 4)).reshape(n_s2_b, 4 * n_virt, 4 * n_virt)
                tmp_s2 = jnp.matmul(H_s2_2d, Bs2_hat.reshape(n_s2_b, 4 * n_virt, 1)).reshape(n_s2_b, 4, n_virt)
                e_s2_off = jnp.sum(pb_s2[:, None, None] * Bs2_hat * tmp_s2)
                e_tot = e_tot + e_s2_same + e_s2_off

            # 14b. Round-3 Item 1c: Factorized 3-Pair Same-I Diff-J B.2a(I, J) <-> B.2a(I, K) (Sector 1 & 2, O(n_p^3 n_v^2)!)
            if has_b23p:
                CL_3p = C[j_b23p_Ls] * j_b23p_Lm
                CR_3p = C[j_b23p_Rs] * j_b23p_Rm
                pL_3p = P_vac[j_b23p_Ls]
                pR_3p = P_vac[j_b23p_Rs]
                # same-v: sqrt(P_vac[IJ,v]*m_1v[K,v]) * sqrt(P_vac[IK,v]*m_1v[J,v])
                aL_s = jnp.sqrt(jnp.where(j_b23p_Lm > 0.5, jnp.maximum(1e-30, pL_3p * m_1v[j_b23p_gK][:, None, :]), 1.0)) * CL_3p
                aR_s = jnp.sqrt(jnp.where(j_b23p_Rm > 0.5, jnp.maximum(1e-30, pR_3p * m_1v[j_b23p_gJ][:, None, :]), 1.0)) * CR_3p
                e_3p_s = 2.0 * jnp.einsum("tsv,tsuv,tuv->", aL_s, j_b23p_Hs, aR_s)
                # diff-v: sqrt(P_vac[IJ,v1]*p_bar_1[K]) * sqrt(P_vac[IK,v2]*p_bar_1[J])
                n_t3 = CL_3p.shape[0]
                aL_o = (jnp.sqrt(jnp.where(j_b23p_Lm > 0.5, jnp.maximum(1e-30, pL_3p * p_bar_1[j_b23p_gK][:, None, None]), 1.0)) * CL_3p).reshape(n_t3, 4 * n_virt)
                aR_o = (jnp.sqrt(jnp.where(j_b23p_Rm > 0.5, jnp.maximum(1e-30, pR_3p * p_bar_1[j_b23p_gJ][:, None, None]), 1.0)) * CR_3p).reshape(n_t3, 4 * n_virt, 1)
                e_3p_o = 2.0 * jnp.sum(aL_o * jnp.matmul(j_b23p_Ho, aR_o)[:, :, 0])
                e_tot = e_tot + e_3p_s + e_3p_o

            if has_b2s23p:
                CL_2 = C[j_b2s23p_Ls] * j_b2s23p_Lm
                CR_2 = C[j_b2s23p_Rs] * j_b2s23p_Rm
                pL_2 = P_vac[j_b2s23p_Ls]
                pR_2 = P_vac[j_b2s23p_Rs]
                aL2_s = jnp.sqrt(jnp.where(j_b2s23p_Lm > 0.5, jnp.maximum(1e-30, pL_2 * m_1v[j_b2s23p_gK][:, None, :]), 1.0)) * CL_2
                aR2_s = jnp.sqrt(jnp.where(j_b2s23p_Rm > 0.5, jnp.maximum(1e-30, pR_2 * m_1v[j_b2s23p_gJ][:, None, :]), 1.0)) * CR_2
                e_2_s = 2.0 * jnp.einsum("tsv,tsuv,tuv->", aL2_s, j_b2s23p_Hs, aR2_s)
                n_t2 = CL_2.shape[0]
                aL2_o = (jnp.sqrt(jnp.where(j_b2s23p_Lm > 0.5, jnp.maximum(1e-30, pL_2 * p_bar_1[j_b2s23p_gK][:, None, None]), 1.0)) * CL_2).reshape(n_t2, 2 * n_virt)
                aR2_o = (jnp.sqrt(jnp.where(j_b2s23p_Rm > 0.5, jnp.maximum(1e-30, pR_2 * p_bar_1[j_b2s23p_gJ][:, None, None]), 1.0)) * CR_2).reshape(n_t2, 2 * n_virt, 1)
                e_2_o = 2.0 * jnp.sum(aL2_o * jnp.matmul(j_b2s23p_Ho, aR2_o)[:, :, 0])
                e_tot = e_tot + e_2_s + e_2_o

            # 15. Round-3 Item 1b & 2: Unified Matrix-Free 1-virt <-> Class A (B.2a S2, B.2os, A_Ob-1/3, A_rad-1)
            if has_r3_1v:
                C_r3_1v = C[j_r3_1v_safe] * j_r3_1v_mask  # (n_ch, n_virt)
                if n_r3_1b0 > 0 and n_m0 > 0:
                    pb_r0 = p_bar_fp[j_r3_1b0_fp]
                    mv_r0 = m_v_fp[j_r3_1b0_fp]
                    gam_r0 = jnp.where(eye_v[None, :, :], mv_r0[:, :, None], mv_r0[:, :, None] * mv_r0[:, None, :])
                    T0_r0 = T0[j_r3_1b0_m] * gam_r0
                    e_tot = e_tot + 2.0 * jnp.sum(
                        pb_r0 * jnp.einsum("kc,kca,ka->k", C_r3_1v[j_r3_1b0_ch], T0_r0, j_r3_1b0_K)
                    )
                if n_r3_1b1 > 0 and n_m1 > 0:
                    pb_r1 = p_bar_fp[j_r3_1b1_fp]
                    mv_r1 = m_v_fp[j_r3_1b1_fp]
                    gam_r1 = mv_r1[:, :, None] * mv_r1[:, None, :]
                    T1_r1 = T1[j_r3_1b1_m] * gam_r1
                    e_tot = e_tot + 2.0 * jnp.sum(
                        pb_r1 * jnp.einsum("kc,kac,ka->k", C_r3_1v[j_r3_1b1_ch], T1_r1, j_r3_1b1_K)
                    )
                if has_r3_2b0 or has_r3_2b1:
                    eta2_r3 = j_v_eta_r3 * j_v_eta_r3
                    eta_ab_r3 = j_v_eta_r3[:, None] * j_v_eta_r3[None, :]

                    def _r3_2b_scan_body(acc, ix):
                        W_tot = jnp.zeros((n_virt, n_virt, n_virt), dtype=jnp.float64)
                        e_sh = jnp.array(0.0, dtype=jnp.float64)
                        if has_r3_2b0:
                            m0_x = j_r3_2b0_m[ix]
                            ch0_x = j_r3_2b0_ch[ix]
                            w0_x = j_r3_2b0_w[ix]
                            b0_raw = w0_x[:, None] * C_r3_1v[ch0_x]
                            pb0_x = pb0[m0_x]
                            mv0_x = m0[m0_x]
                            b0_hat = (pb0_x[:, None] * b0_raw) * mv0_x * j_v_eta_r3[None, :]
                            T0_x = T0_hat[m0_x]
                            W_tot = W_tot + jnp.einsum("kc,kab->cab", b0_hat, T0_x * eta_ab_r3[None, :, :])
                            b0_sh = (pb0_x[:, None] * b0_raw) * (1.0 - mv0_x * eta2_r3[None, :])
                            M0_sh = jnp.einsum("kc,kca,a->ca", b0_sh, T0_x, j_v_eta_r3)
                            e_sh = e_sh + jnp.sum(M0_sh * j_K_r3_sh0[ix])
                        if has_r3_2b1:
                            m1_x = j_r3_2b1_m[ix]
                            ch1_x = j_r3_2b1_ch[ix]
                            w1_x = j_r3_2b1_w[ix]
                            b1_raw = w1_x[:, None] * C_r3_1v[ch1_x]
                            pb1_x = pb1[m1_x]
                            mv1_x = m1[m1_x]
                            b1_hat = (pb1_x[:, None] * b1_raw) * mv1_x * j_v_eta_r3[None, :]
                            T1_x = T1_hat[m1_x]
                            W_tot = W_tot + jnp.einsum("kc,kab->cab", b1_hat, T1_x * eta_ab_r3[None, :, :])
                            b1_sh = (pb1_x[:, None] * b1_raw) * (1.0 - mv1_x * eta2_r3[None, :])
                            M1_sh = jnp.einsum("kc,kac,a->ca", b1_sh, T1_x, j_v_eta_r3)
                            e_sh = e_sh + jnp.sum(M1_sh * j_K_r3_sh1[ix])
                        return acc + 2.0 * (jnp.sum(W_tot * j_eri_r3_vc3[ix]) + e_sh), None

                    e_r3_2b, _ = jax.lax.scan(
                        _r3_2b_scan_body, jnp.array(0.0, dtype=jnp.float64), jnp.arange(n_r3_scan_x)
                    )
                    e_tot = e_tot + e_r3_2b

            # 16. Round-3 Item 3: Matrix-Free Inter-O Class A(O={I}) <-> B.2a(J, I) & Class A(O={I, J}) OVOV!
            if n_a1b2 > 0 and has_b2b2 and n_m0 > 0:
                mv_p = m_pair[j_a1b2_pair]
                gam_p = jnp.where(eye_v[None, :, :], mv_p[:, :, None], mv_p[:, :, None] * mv_p[:, None, :])
                T0_p = T0[j_a1b2_m0] * gam_p
                e_tot = e_tot + 2.0 * jnp.sum(
                    pb_pair[j_a1b2_pair] * jnp.einsum("ksc,kca,ksa->k", B_c[j_a1b2_pair], T0_p, j_a1b2_K)
                )
            if n_io0 > 0 and n_m0 > 0:
                m_io0 = m0[j_io0_m2]
                T1_io0 = T0[j_io0_m1] * gam0[j_io0_m2]
                Z2_io0 = T0_hat[j_io0_m2] / m_io0[:, None, :]
                G_io0 = jnp.einsum("kab,kcb->kac", T1_io0, Z2_io0)
                e_io0 = 4.0 * jnp.sum(pb0[j_io0_m2] * jnp.sum(G_io0 * j_io0_M, axis=(1, 2)))
                M_io0_d = jnp.diagonal(j_io0_M, axis1=1, axis2=2)
                TT_io0_off = jnp.where(off_v[None, :, :], T0[j_io0_m1] * T0[j_io0_m2], 0.0)
                e_io0 = e_io0 + 4.0 * jnp.sum(
                    pb0[j_io0_m2] * jnp.einsum("kab,ka,kb->k", TT_io0_off, m_io0 * (1.0 - m_io0) * M_io0_d, m_io0)
                )
                e_tot = e_tot + e_io0
            if n_io1 > 0 and n_m0 > 0 and n_m1 > 0:
                m_io1 = m1[j_io1_m1]
                gam_io1_0 = jnp.where(eye_v[None, :, :], m_io1[:, :, None], m_io1[:, :, None] * m_io1[:, None, :])
                L_io1 = T0[j_io1_m0] * gam_io1_0
                R_io1 = T1_hat[j_io1_m1]
                Z_io1 = R_io1 / m_io1[:, None, :]
                G_io1 = jnp.einsum("kab,kcb->kac", L_io1, Z_io1)
                e_io1 = 4.0 * jnp.sum(pb1[j_io1_m1] * jnp.sum(G_io1 * j_io1_M, axis=(1, 2)))
                M_io1_d = jnp.diagonal(j_io1_M, axis1=1, axis2=2)
                LR_io1_off = jnp.where(off_v[None, :, :], T0[j_io1_m0] * T1[j_io1_m1], 0.0)
                e_io1 = e_io1 + 4.0 * jnp.sum(
                    pb1[j_io1_m1] * jnp.einsum("kab,ka,kb->k", LR_io1_off, m_io1 * (1.0 - m_io1) * M_io1_d, m_io1)
                )
                e_tot = e_tot + e_io1

            return e_tot

        return jax.value_and_grad(loss)(C_dyn)

    return energy_and_grad


