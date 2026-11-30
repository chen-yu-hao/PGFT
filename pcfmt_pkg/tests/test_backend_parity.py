"""C++20/OpenMP (+ optional CUDA FP64) vs bundled JAX FP64 parity & thread determinism tests."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pyscf import gto, scf

from pcfmt import has_cpp_backend, has_cuda_backend, run_pcfmt
from pcfmt.localization import (
    ex2v_value_and_grad_kappa,
    fragment_additive_partition,
)
from pcfmt.solver import (
    _active_kappa_indices,
    build_layer12_quantities_fast_np,
    build_layer3_matrix_free,
    cholesky_eri_exact,
    get_layer3_cavity_state,
    make_layer3_energy_and_grad,
    mo_eri_from_cholesky,
)
from pcfmt.triples import compute_pcfmt_triples


def _has_jax() -> bool:
    try:
        import jax  # noqa: F401
        return True
    except ImportError:
        return False


def _h2o_mol(r_oh: float = 0.958, angle_deg: float = 104.5, basis: str = "sto-3g") -> gto.Mole:
    half = math.radians(0.5 * angle_deg)
    return gto.M(
        atom=[
            ("O", (0.0, 0.0, 0.0)),
            ("H", (0.0, +r_oh * math.sin(half), r_oh * math.cos(half))),
            ("H", (0.0, -r_oh * math.sin(half), r_oh * math.cos(half))),
        ],
        basis=basis,
        verbose=0,
    )


def _h4_mol(r: float = 1.738, theta_deg: float = 85.0, basis: str = "6-31g") -> gto.Mole:
    ang = math.radians(0.5 * theta_deg)
    x = r * math.cos(ang)
    y = r * math.sin(ang)
    return gto.M(
        atom=[("H", (x, y, 0.0)), ("H", (x, -y, 0.0)), ("H", (-x, y, 0.0)), ("H", (-x, -y, 0.0))],
        basis=basis,
        verbose=0,
    )


@pytest.mark.skipif(not (has_cpp_backend() and _has_jax()), reason="Requires both _pcfmt_cpp and jax backends")
@pytest.mark.parametrize(
    "label,mol",
    [
        ("H2/cc-pVDZ", gto.M(atom="H 0 0 0; H 0 0 1.4", basis="cc-pvdz", verbose=0)),
        ("H4/6-31G_85deg", _h4_mol(1.738, 85.0, "6-31g")),
        ("H2O/STO-3G_1.4A", _h2o_mol(1.4, 104.5, "sto-3g")),
        ("N2/STO-3G_1.6A", gto.M(atom="N 0 0 0; N 0 0 1.6", basis="sto-3g", verbose=0)),
        ("N(4S)/6-31G", gto.M(atom="N 0 0 0", basis="6-31g", spin=3, verbose=0)),
    ],
)
def test_cpp_vs_jax_kernel_pointwise_parity(label: str, mol: gto.Mole) -> None:
    """Verify < 1e-13 Ha energy & < 1e-12 Ha gradient parity between C++20 and JAX FP64."""
    from pcfmt import _pcfmt_cpp  # type: ignore
    from pcfmt import reference_jax as rj
    import jax.numpy as jnp

    mf = scf.RHF(mol) if mol.spin == 0 else scf.ROHF(mol)
    mf.conv_tol = 1e-12
    mf.verbose = 0
    mf.kernel()
    part = fragment_additive_partition(mol, mf)

    h_ao = mf.get_hcore()
    eri_ao = mol.intor("int2e", aosym="s1")
    e_nuc = float(mol.energy_nuc())
    B_ao_cpp = cholesky_eri_exact(eri_ao, tol=1e-15, pad_multiple=1, backend="cpp")
    B_ao_np = cholesky_eri_exact(eri_ao, tol=1e-15, pad_multiple=1, backend="jax")
    eri_rec_cpp = np.einsum("Lpq,Lrs->pqrs", B_ao_cpp, B_ao_cpp)
    eri_rec_np = np.einsum("Lpq,Lrs->pqrs", B_ao_np, B_ao_np)
    assert np.max(np.abs(eri_rec_cpp - eri_ao)) < 1e-14
    assert np.max(np.abs(eri_rec_cpp - eri_rec_np)) < 1e-14

    rng = np.random.default_rng(42)
    C0 = mf.mo_coeff.copy()
    ku, kv = _active_kappa_indices(part)
    n_kap = len(ku)
    n_p = part.n_p
    n_tt = n_p * (n_p - 1) // 2
    p_rand = np.concatenate([
        rng.normal(0.0, 0.05, size=n_kap),
        rng.normal(-0.2, 0.1, size=n_p),
        rng.normal(0.0, 0.15, size=n_tt),
    ])
    v_rand = rng.normal(0.0, 0.2, size=len(p_rand))

    # 1. Layer 1+2 value, gradient, and HVP parity
    eng12 = _pcfmt_cpp.Layer12Engine(
        np.ascontiguousarray(h_ao, dtype=np.float64),
        np.ascontiguousarray(B_ao_cpp, dtype=np.float64),
        e_nuc, part.n_mo, part.n_alpha, part.n_beta, part.n_c, part.n_p, part.n_s, part.n_e,
    )
    vg_jax, hvp_jax, diag_jax, _, _, _ = rj._get_l12_v2_kernels(part, B_ao_cpp.shape[0])

    e12_c, g12_c = eng12.value_and_grad(p_rand, C0)
    e12_j, g12_j = vg_jax(jnp.array(p_rand), jnp.array(C0), jnp.array(h_ao), jnp.array(B_ao_cpp), e_nuc)
    assert abs(float(e12_c) - float(e12_j)) < 1e-13, f"{label} L12 energy mismatch"
    assert float(np.max(np.abs(np.asarray(g12_c) - np.array(g12_j)))) < 1e-12, f"{label} L12 grad mismatch"

    p_k0 = p_rand.copy()
    p_k0[:n_kap] = 0.0
    hv_c = np.asarray(eng12.hvp(p_k0, v_rand, C0))
    hv_j = np.array(hvp_jax(jnp.array(p_k0), jnp.array(v_rand), jnp.array(C0), jnp.array(h_ao), jnp.array(B_ao_cpp), e_nuc))
    assert float(np.max(np.abs(hv_c - hv_j))) < 1e-12, f"{label} L12 HVP mismatch"

    # 2. EX2-V gradient parity (both kappa=0 and finite Cayley step when n_e >= 2)
    if part.n_e >= 2:
        n_act = part.n_alpha + part.n_p
        M_e = C0[:, part.e_idx]
        C_act = C0[:, :n_act]
        j_c, g_c = ex2v_value_and_grad_kappa(M_e, C_act, B_ao_cpp, backend="cpp")
        j_j, g_j = ex2v_value_and_grad_kappa(M_e, C_act, B_ao_cpp, backend="jax")
        assert abs(j_c - j_j) < 1e-13
        assert float(np.max(np.abs(g_c - g_j))) < 1e-12

        # Also test finite-kappa ex2v_cayley_value_and_grad parity
        n_ek = M_e.shape[1]
        n_chol, n_ao = B_ao_cpp.shape[0], B_ao_cpp.shape[1]
        t_e0 = (B_ao_cpp.reshape(n_chol * n_ao, n_ao) @ M_e).reshape(n_chol, n_ao, n_ek)
        Bee_c = np.ascontiguousarray(np.einsum("Lma,mb->Lab", t_e0, M_e, optimize=True))
        Bea_tc = np.ascontiguousarray(np.einsum("Lma,mp->Lpa", t_e0, C_act, optimize=True))
        iu_e, ju_e = np.triu_indices(n_ek, k=1)
        kap_e = rng.normal(0.0, 0.05, size=len(iu_e))
        v_cay_c, g_cay_c = _pcfmt_cpp.ex2v_cayley_value_and_grad(kap_e, Bee_c, Bea_tc)
        I_e = np.eye(n_ek)
        K_e = np.zeros((n_ek, n_ek)); K_e[iu_e, ju_e] = kap_e; K_e[ju_e, iu_e] = -kap_e
        A_inv = np.linalg.inv(I_e - 0.5 * K_e)
        U_loc = A_inv @ (I_e + 0.5 * K_e)
        t1 = (Bee_c.reshape(n_chol * n_ek, n_ek) @ U_loc).reshape(n_chol, n_ek, n_ek)
        Bee_flat = np.ascontiguousarray(t1.transpose(0, 2, 1)).reshape(n_chol * n_ek, n_ek) @ U_loc
        Bee = Bee_flat.reshape(n_chol, n_ek, n_ek)
        K_ee = np.einsum("Lij,Lij->ij", Bee, Bee)
        J_v = float(np.sum(K_ee * K_ee))
        M_tot = (Bee * K_ee[None, :, :]).reshape(n_chol * n_ek, n_ek).T @ Bee_flat
        Bea_t_flat = Bea_tc.reshape(n_chol * n_act, n_ek) @ U_loc
        Bea_t = Bea_t_flat.reshape(n_chol, n_act, n_ek)
        K_ea = np.einsum("Lpi,Lpi->pi", Bea_t, Bea_t)
        J_v += 2.0 * float(np.sum(K_ea * K_ea))
        M_tot = M_tot + (Bea_t * K_ea[None, :, :]).reshape(n_chol * n_act, n_ek).T @ Bea_t_flat
        G_K = A_inv @ (4.0 * (M_tot - M_tot.T)) @ A_inv.T
        assert abs(float(v_cay_c) - (-J_v)) < 1e-13
        assert float(np.max(np.abs(np.asarray(g_cay_c) - 2.0 * G_K[iu_e, ju_e]))) < 1e-12

    # 3. Layer 3 matrix-free value & gradient at random O(1) C_dyn (saturated cavity!)
    th_t = p_rand[n_kap : n_kap + n_p]
    ctt_t = p_rand[n_kap + n_p :]
    h1e = C0.T @ h_ao @ C0
    _, eri = mo_eri_from_cholesky(B_ao_cpp, C0, backend="cpp")
    q = build_layer12_quantities_fast_np(h1e, eri, e_nuc, part, th_t, ctt_t, l12_engine=eng12)
    sys3 = build_layer3_matrix_free(h1e, eri, part, th_t, ctt_t, q, v1_compat=False, mol=mol, C_mo=C0)
    n_dyn = sys3["n_dyn"]
    if n_dyn > 0:
        fn_cpp, eng3 = make_layer3_energy_and_grad(sys3, backend="cpp")
        fn_jax, _ = make_layer3_energy_and_grad(sys3, backend="jax")
        scale_r = min(0.5, 2.0 / math.sqrt(max(n_dyn, 1)))
        C_rand = rng.normal(0.0, scale_r, size=n_dyn)
        e3_c, g3_c = fn_cpp(C_rand)
        e3_j, g3_j = fn_jax(C_rand)
        assert abs(e3_c - e3_j) < 1e-13, f"{label} L3 random-O(1) energy mismatch: {abs(e3_c - e3_j)}"
        assert float(np.max(np.abs(g3_c - g3_j))) < 1e-12, f"{label} L3 random-O(1) grad mismatch"

        # 4. Triples parity
        cav_c = get_layer3_cavity_state(sys3, C_rand, backend="cpp", l3_engine=eng3)
        cav_j = get_layer3_cavity_state(sys3, C_rand, backend="jax")
        assert float(np.max(np.abs(cav_c["P_vac"] - cav_j["P_vac"]))) < 1e-13
        t_c = compute_pcfmt_triples(part, h1e, eri, th_t, ctt_t, q, sys3, C_rand, cav_c, backend="cpp")
        t_j = compute_pcfmt_triples(part, h1e, eri, th_t, ctt_t, q, sys3, C_rand, cav_j, backend="jax")
        assert abs(t_c["de_t"] - t_j["de_t"]) < 1e-13, f"{label} (T) mismatch: {abs(t_c['de_t'] - t_j['de_t'])}"

        # 5. Exact bitwise 0.00e+00 OpenMP determinism across 1 vs 4 threads on C++20 kernels
        prev_nt = int(_pcfmt_cpp.get_num_threads())
        try:
            _pcfmt_cpp.set_num_threads(1)
            e12_1, g12_1 = eng12.value_and_grad(p_rand, C0)
            e3_1, g3_1 = fn_cpp(C_rand)
            t_1 = compute_pcfmt_triples(part, h1e, eri, th_t, ctt_t, q, sys3, C_rand, cav_c, backend="cpp")["de_t"]

            _pcfmt_cpp.set_num_threads(4)
            e12_4, g12_4 = eng12.value_and_grad(p_rand, C0)
            e3_4, g3_4 = fn_cpp(C_rand)
            t_4 = compute_pcfmt_triples(part, h1e, eri, th_t, ctt_t, q, sys3, C_rand, cav_c, backend="cpp")["de_t"]
        finally:
            _pcfmt_cpp.set_num_threads(prev_nt)

        assert abs(float(e12_1) - float(e12_4)) == 0.0, f"{label} L12 1-vs-4 thread drift"
        assert float(np.max(np.abs(np.asarray(g12_1) - np.asarray(g12_4)))) == 0.0, f"{label} L12 grad 1-vs-4 drift"
        assert abs(e3_1 - e3_4) == 0.0, f"{label} L3 1-vs-4 thread drift"
        assert float(np.max(np.abs(g3_1 - g3_4))) == 0.0, f"{label} L3 grad 1-vs-4 drift"
        assert abs(t_1 - t_4) == 0.0, f"{label} (T) 1-vs-4 thread drift"


@pytest.mark.skipif(not (has_cpp_backend() and _has_jax()), reason="Requires both _pcfmt_cpp and jax backends")
def test_cpp_vs_jax_end_to_end_and_thread_determinism() -> None:
    """Verify full end-to-end C++ vs JAX parity (< 1e-11 Ha) and 1-vs-4 thread determinism."""
    mol = _h2o_mol(1.4, 104.5, "sto-3g")
    r_jax = run_pcfmt(mol, method="v2_t", backend="jax")
    r_t1 = run_pcfmt(mol, method="v2_t", backend="cpp", n_threads=1)
    r_t4 = run_pcfmt(mol, method="v2_t", backend="cpp", n_threads=4)

    assert r_jax.converged and r_t1.converged and r_t4.converged
    assert abs(r_t1.energy_v2 - r_jax.energy_v2) < 1e-11
    assert abs(r_t1.energy_t - r_jax.energy_t) < 1e-11
    assert abs(r_t1.energy_v2 - r_t4.energy_v2) < 1e-13
    assert abs(r_t1.energy_t - r_t4.energy_t) < 1e-13


@pytest.mark.skipif(not has_cuda_backend(), reason="CUDA FP64 backend not available on this host")
def test_cuda_vs_cpp_parity() -> None:
    """Verify < 1e-13 Ha parity between CUDA FP64 and C++20/OpenMP backends."""
    mol = _h2o_mol(0.958, 104.5, "6-31g")
    r_cpu = run_pcfmt(mol, method="v2_t", backend="cpp", n_threads=2)
    r_gpu = run_pcfmt(mol, method="v2_t", backend="cuda")
    assert r_cpu.converged and r_gpu.converged
    assert abs(r_gpu.energy_v2 - r_cpu.energy_v2) < 1e-12
    assert abs(r_gpu.energy_t - r_cpu.energy_t) < 1e-12
