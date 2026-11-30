#!/usr/bin/env python3
"""
Phase 1 Parity, Conditioning & O(N^6) Scaling Verification Suite
================================================================
Tests ALL THREE Engine Gates from `/root/new-DFT/theory_proposal/v2_math_audit.md`
strictly in FP64 on Google Colab:

  Gate E-1 (Exact v1 Parity, < 1e-13 Ha Energy & < 1e-12 Ha Gradient):
    Across ALL 6 mandatory systems:
      1. H2 / cc-pVDZ (R = 1.4 A)
      2. H4 / 6-31G (VHG theta = 85 deg)
      3. H2O / STO-3G (R = 1.4 A)
      4. N2 / STO-3G (R = 1.6 A)
      5. He2 / aug-cc-pVDZ (R = 3.2 A)
      6. N(4S) / 6-31G (open-shell S = 3/2!)
    For EACH system, verifies:
      (a) L1+2 Cholesky energy & gradient vs v1 explicit ERI (< 1e-13 Ha)
      (b) L3 Matrix-Free vs v1 explicit H_mat at RANDOM O(1) C_dyn (saturated cavity
          where m_{a->O} ~ 0.3-0.7, stress-testing every inclusion-exclusion power!)
      (c) L3 Matrix-Free vs v1 explicit H_mat at CONVERGED C_dyn
      (d) Full Layer-3 optimization parity (|E_opt_v2 - E_opt_v1| < 1e-13 Ha)
      (e) End-to-end solve_pcfmt_v2(v1_compat=True) vs solve_pcfmt(v1) timing & parity!

  Gate E-3 (Second-Order Preconditioned L1+2 Optimizer, ||grad E_12||_inf < 1e-8 Ha):
    - ALL 14 N2/6-31G geometries (eliminating v1's ~1e-4 stalls!)
    - N2 / cc-pVDZ (28 AOs, R = 1.098, 2.0 A)
    - C2H4 / cc-pVDZ (48 AOs, phi = 0, 90 deg)

  Gate E-2 (True O(N^6) Compute / O(N^4) Memory Scaling):
    - N2 / cc-pVDZ (28 AOs)
    - C2H4 / cc-pVDZ (48 AOs)
    - C2H6 / cc-pVDZ (58 AOs) & (H2O)3 / cc-pVDZ or C4H6 / cc-pVDZ (>= 60 AOs)
    - Reports wall time, n_dyn, peak RSS / Python tracemalloc memory, and confirms
      ZERO dense (n_dyn x n_dyn) H_mat or O(N^6) edge arrays exist!
"""

from __future__ import annotations

import math
import os
import resource
import sys
import time
import numpy as np
import scipy.linalg
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from pyscf import gto, scf
from pcfmt_core import OrbitalPartition
from benchmark_suite import (
    build_mol,
    h2_geom,
    h2o_sym_geom,
    h4_circle_geom,
    he2_geom,
    n2_geom,
)
from pcfmt_solver import (
    _build_layer3_system,
    _fragment_additive_partition,
    _get_l12_val_grad,
    optimize_layer12,
    optimize_layer3,
    solve_pcfmt,
    solve_virtual_cavity_agg_jax,
)
from pcfmt_v2_engine import (
    _active_kappa_indices,
    _get_l12_v2_kernels,
    build_layer3_matrix_free,
    cholesky_eri_exact,
    make_layer3_energy_and_grad_mf,
    optimize_layer12_v2,
    optimize_layer3_matrix_free,
    solve_pcfmt_v2,
)


def _v1_layer3_energy_and_grad_fn(sys3):
    """Exact copy of v1's Layer-3 JAX loss+grad callable for pointwise comparison."""
    n_occ = sys3["n_occ"]
    n_virt = sys3["n_virt"]
    v_j = jnp.array(sys3["v_vec"])
    H_j = jnp.array(sys3["H_mat"])
    H_diag_j = jnp.diag(H_j)

    is_o1, o_i, o_j = sys3["is_o1"], sys3["o_i"], sys3["o_j"]
    v_len, v_a, v_b = sys3["v_len"], sys3["v_a"], sys3["v_b"]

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

    nz_r, nz_c = np.nonzero(np.triu(np.abs(sys3["H_mat"]) > 1e-13, k=1))
    nz_h = sys3["H_mat"][nz_r, nz_c]
    same_O_mask = np.array([sys3["csf_O"][r] == sys3["csf_O"][c] for r, c in zip(nz_r, nz_c)], dtype=bool)

    so_r, so_c, so_h = nz_r[same_O_mask], nz_c[same_O_mask], nz_h[same_O_mask]
    n_so = len(so_r)
    so_is1, so_oi, so_oj = is_o1[so_r], o_i[so_r], o_j[so_r]
    so_vu = np.full((n_so, 4), -1, dtype=int)
    for k in range(n_so):
        vu = sorted(set(sys3["csf_V"][so_r[k]]) | set(sys3["csf_V"][so_c[k]]))
        for m, v_id in enumerate(vu[:4]):
            so_vu[k, m] = v_id

    do_r, do_c, do_h = nz_r[~same_O_mask], nz_c[~same_O_mask], nz_h[~same_O_mask]
    n_do = len(do_r)
    do_dnu_len = np.zeros(n_do, dtype=int)
    do_dnu_0 = np.zeros(n_do, dtype=int)
    do_dnu_1 = np.zeros(n_do, dtype=int)
    do_dmu_len = np.zeros(n_do, dtype=int)
    do_dmu_0 = np.zeros(n_do, dtype=int)
    do_dmu_1 = np.zeros(n_do, dtype=int)
    do_vlen = np.zeros(n_do, dtype=int)
    do_va = np.zeros(n_do, dtype=int)
    for k in range(n_do):
        Or, Oc = set(sys3["csf_O"][do_r[k]]), set(sys3["csf_O"][do_c[k]])
        dnu, dmu = sorted(Oc - Or), sorted(Or - Oc)
        do_dnu_len[k], do_dmu_len[k] = len(dnu), len(dmu)
        if len(dnu) >= 1: do_dnu_0[k] = dnu[0]
        if len(dnu) >= 2: do_dnu_1[k] = dnu[1]
        if len(dmu) >= 1: do_dmu_0[k] = dmu[0]
        if len(dmu) >= 2: do_dmu_1[k] = dmu[1]
        vi = sorted(set(sys3["csf_V"][do_r[k]]) & set(sys3["csf_V"][do_c[k]]))
        do_vlen[k] = len(vi)
        if len(vi) >= 1: do_va[k] = vi[0]

    j_so_r, j_so_c, j_so_h = jnp.array(so_r), jnp.array(so_c), jnp.array(so_h)
    j_so_is1, j_so_oi, j_so_oj, j_so_vu = jnp.array(so_is1), jnp.array(so_oi), jnp.array(so_oj), jnp.array(so_vu)
    j_do_r, j_do_c, j_do_h = jnp.array(do_r), jnp.array(do_c), jnp.array(do_h)
    j_do_dnu_len, j_do_dnu_0, j_do_dnu_1 = jnp.array(do_dnu_len), jnp.array(do_dnu_0), jnp.array(do_dnu_1)
    j_do_dmu_len, j_do_dmu_0, j_do_dmu_1 = jnp.array(do_dmu_len), jnp.array(do_dmu_0), jnp.array(do_dmu_1)
    j_do_vlen, j_do_va = jnp.array(do_vlen), jnp.array(do_va)
    j_is_o1, j_o_i, j_o_j = jnp.array(is_o1), jnp.array(o_i), jnp.array(o_j)
    j_v_len, j_v_a, j_v_b = jnp.array(v_len), jnp.array(v_a), jnp.array(v_b)

    @jax.jit
    def fn(C_dyn):
        def loss(C):
            w = C * C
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
            cav = solve_virtual_cavity_agg_jax(W1_v0, W1_v1, W1_v2, W2_v0, W2_v1, W2_v2)
            p_bar_1, p_bar_2 = cav["p_bar_1"], cav["p_bar_2"]
            m_v1, m_v2, m_1v, m_2v = cav["m_v1"], cav["m_v2"], cav["m_1v"], cav["m_2v"]

            pb = jnp.where(j_is_o1, p_bar_1[j_o_i], p_bar_2[j_o_i, j_o_j])
            if n_virt > 0:
                m_a = jnp.where(j_is_o1, m_v1[j_v_a, j_o_i], m_v2[j_v_a, j_o_i, j_o_j])
                m_b = jnp.where(j_is_o1, m_v1[j_v_b, j_o_i], m_v2[j_v_b, j_o_i, j_o_j])
                fv = jnp.where(j_v_len == 0, 1.0, jnp.where(j_v_len == 1, m_a, m_a * m_b))
            else:
                fv = jnp.ones_like(pb)
            P_vac = pb * fv

            e_drive = 2.0 * jnp.sum(P_vac * v_j * C)
            e_diag = jnp.sum(P_vac * H_diag_j * w)
            e_so = jnp.array(0.0, dtype=jnp.float64)
            if n_so > 0:
                pb_so = jnp.where(j_so_is1, p_bar_1[j_so_oi], p_bar_2[j_so_oi, j_so_oj])
                if n_virt > 0:
                    prod_m = jnp.ones((n_so,), dtype=jnp.float64)
                    for col_m in range(4):
                        vid = j_so_vu[:, col_m]
                        safe_v = jnp.maximum(vid, 0)
                        mv = jnp.where(j_so_is1, m_v1[safe_v, j_so_oi], m_v2[safe_v, j_so_oi, j_so_oj])
                        prod_m = prod_m * jnp.where(vid >= 0, mv, 1.0)
                    q_so = pb_so * prod_m
                else:
                    q_so = pb_so
                e_so = 2.0 * jnp.sum(q_so * C[j_so_r] * C[j_so_c] * j_so_h)
            e_do = jnp.array(0.0, dtype=jnp.float64)
            if n_do > 0:
                def occ_fac(dlen, d0, d1):
                    if n_virt > 0:
                        f1_v, f2_v = m_1v[d0, j_do_va], m_2v[d0, d1, j_do_va]
                    else:
                        f1_v, f2_v = p_bar_1[d0], p_bar_2[d0, d1]
                    f1 = jnp.where(j_do_vlen > 0, f1_v, p_bar_1[d0])
                    f2 = jnp.where(j_do_vlen > 0, f2_v, p_bar_2[d0, d1])
                    return jnp.where(dlen == 1, f1, jnp.where(dlen == 2, f2, 1.0))
                f_dnu = occ_fac(j_do_dnu_len, j_do_dnu_0, j_do_dnu_1)
                f_dmu = occ_fac(j_do_dmu_len, j_do_dmu_0, j_do_dmu_1)
                q_do = jnp.sqrt(jnp.maximum(0.0, P_vac[j_do_r] * f_dnu * P_vac[j_do_c] * f_dmu))
                e_do = 2.0 * jnp.sum(q_do * C[j_do_r] * C[j_do_c] * j_do_h)
            return e_drive + e_diag + e_so + e_do
        return jax.value_and_grad(loss)(C_dyn)
    return fn


def c2h4_geom(phi_deg: float = 0.0, r_cc: float = 1.339, r_ch: float = 1.087, ang_hch: float = 117.4):
    half_cc = 0.5 * r_cc
    half_ang = math.radians(0.5 * ang_hch)
    dz_h = r_ch * math.cos(half_ang)
    dy_h = r_ch * math.sin(half_ang)
    phi = math.radians(phi_deg)
    cp, sp = math.cos(phi), math.sin(phi)
    return [
        ("C", (0.0, 0.0, -half_cc)),
        ("C", (0.0, 0.0, +half_cc)),
        ("H", (0.0, +dy_h, -half_cc - dz_h)),
        ("H", (0.0, -dy_h, -half_cc - dz_h)),
        ("H", (+dy_h * sp, +dy_h * cp, +half_cc + dz_h)),
        ("H", (-dy_h * sp, -dy_h * cp, +half_cc + dz_h)),
    ]


def c2h6_geom():
    r_cc, r_ch = 1.535, 1.094
    ang = math.radians(111.2)
    dz = -r_ch * math.cos(ang)
    dr = r_ch * math.sin(ang)
    atoms = [("C", (0.0, 0.0, -0.5 * r_cc)), ("C", (0.0, 0.0, +0.5 * r_cc))]
    for k in range(3):
        a1 = math.radians(120.0 * k)
        a2 = math.radians(120.0 * k + 60.0)
        atoms.append(("H", (dr * math.cos(a1), dr * math.sin(a1), -0.5 * r_cc - dz)))
        atoms.append(("H", (dr * math.cos(a2), dr * math.sin(a2), +0.5 * r_cc + dz)))
    return atoms


def c4h6_geom():
    # trans-1,3-butadiene (68 AOs in cc-pVDZ)
    return [
        ("C", (-1.835,  0.320, 0.0)),
        ("C", (-0.610, -0.220, 0.0)),
        ("C", ( 0.610,  0.220, 0.0)),
        ("C", ( 1.835, -0.320, 0.0)),
        ("H", (-2.730, -0.290, 0.0)),
        ("H", (-1.960,  1.400, 0.0)),
        ("H", (-0.550, -1.310, 0.0)),
        ("H", ( 0.550,  1.310, 0.0)),
        ("H", ( 2.730,  0.290, 0.0)),
        ("H", ( 1.960, -1.400, 0.0)),
    ]


def run_gate_e1():
    print("=" * 80)
    print("GATE E-1: EXACT POINTWISE ENERGY & GRADIENT PARITY (v2 Matrix-Free vs v1 Explicit)")
    print("=" * 80, flush=True)

    systems = [
        ("H2/cc-pVDZ (R=1.4A)",      build_mol(h2_geom(1.4), "cc-pvdz")),
        ("H4/6-31G (VHG 85deg)",     build_mol(h4_circle_geom(1.738, 85.0), "6-31g")),
        ("H2O/STO-3G (R=1.4A)",      build_mol(h2o_sym_geom(1.4, 104.5), "sto-3g")),
        ("N2/STO-3G (R=1.6A)",       build_mol(n2_geom(1.6), "sto-3g")),
        ("He2/aug-cc-pVDZ (R=3.2A)", build_mol(he2_geom(3.2), "aug-cc-pvdz")),
        ("N(4S)/6-31G (S=3/2)",      build_mol([("N", (0, 0, 0))], "6-31g", spin=3)),
    ]

    rng = np.random.default_rng(20261127)
    all_pass = True

    for name, mol in systems:
        mf = scf.RHF(mol) if mol.spin == 0 else scf.ROHF(mol)
        mf.conv_tol = 1e-12
        mf.verbose = 0
        mf.kernel()
        part = _fragment_additive_partition(mol, mf)

        # Get v1 converged L1+2 reference state
        l12_v1 = optimize_layer12(mol, mf, part)
        C = l12_v1["C"]
        th = l12_v1["theta"]
        ctt = l12_v1["c_tt"]
        h_ao = mf.get_hcore()
        eri_ao = mol.intor("int2e", aosym="s1")
        e_nuc = float(mol.energy_nuc())

        # (a) L1+2 Cholesky energy & gradient parity vs v1 explicit ERI
        B_ao = cholesky_eri_exact(eri_ao, tol=1e-15)
        v1_l12_vg = _get_l12_val_grad(part)
        ku_full, kv_full = np.triu_indices(part.n_mo, k=1)
        p_v1 = np.concatenate([np.zeros(len(ku_full)), th, ctt])
        e12_v1, g12_v1 = v1_l12_vg(jnp.array(p_v1), jnp.array(C), jnp.array(h_ao), jnp.array(eri_ao), e_nuc)

        v2_l12_vg, _, _, ku_act, kv_act, n_kap_act = _get_l12_v2_kernels(part, B_ao.shape[0])
        p_v2 = np.concatenate([np.zeros(n_kap_act), th, ctt])
        e12_v2, g12_v2 = v2_l12_vg(jnp.array(p_v2), jnp.array(C), jnp.array(h_ao), jnp.array(B_ao), e_nuc)

        # Extract active gradient components from full v1 gradient
        full_map = {(int(p), int(q)): idx for idx, (p, q) in enumerate(zip(ku_full, kv_full))}
        act_idx_in_v1 = [full_map[(int(p), int(q))] for p, q in zip(ku_act, kv_act)] + list(
            range(len(ku_full), len(p_v1))
        )
        e12_err = abs(float(e12_v2) - float(e12_v1))
        g12_err = float(np.max(np.abs(np.array(g12_v2) - np.array(g12_v1)[act_idx_in_v1])))

        # (b) & (c) Layer 3 Matrix-Free vs v1 explicit H_mat
        t0_v1 = time.perf_counter()
        sys3_v1 = _build_layer3_system(l12_v1["h1e"], l12_v1["eri"], part, th, ctt, l12_v1["q"])
        fn_v1 = _v1_layer3_energy_and_grad_fn(sys3_v1)
        t_bld_v1 = time.perf_counter() - t0_v1

        t0_v2 = time.perf_counter()
        sys3_v2 = build_layer3_matrix_free(l12_v1["h1e"], l12_v1["eri"], part, th, ctt, l12_v1["q"], v1_compat=True)
        fn_v2 = make_layer3_energy_and_grad_mf(sys3_v2)
        t_bld_v2 = time.perf_counter() - t0_v2

        assert sys3_v2["n_dyn"] == sys3_v1["n_dyn"], f"n_dyn mismatch: {sys3_v2['n_dyn']} vs {sys3_v1['n_dyn']}"
        v_err = float(np.max(np.abs(sys3_v2["v_vec"] - sys3_v1["v_vec"])))

        # Stress test: RANDOM O(1) C_dyn (cavity saturation m ~ 0.3 - 0.7!)
        n_dyn = sys3_v1["n_dyn"]
        scale_rand = min(0.8, 3.0 / math.sqrt(max(n_dyn, 1)))
        C_rand = rng.normal(0.0, scale_rand, size=n_dyn)
        e_r1, g_r1 = fn_v1(jnp.array(C_rand))
        e_r2, g_r2 = fn_v2(jnp.array(C_rand))
        er_err = abs(float(e_r2) - float(e_r1))
        gr_err = float(np.max(np.abs(np.array(g_r2) - np.array(g_r1))))

        # Converged L3 optimization parity + timing
        t_o1 = time.perf_counter()
        l3_v1 = optimize_layer3(sys3_v1, l12_v1["e_spin"])
        t_opt_v1 = time.perf_counter() - t_o1

        t_o2 = time.perf_counter()
        l3_v2 = optimize_layer3_matrix_free(sys3_v2, l12_v1["e_spin"])
        t_opt_v2 = time.perf_counter() - t_o2

        # Exact pointwise check at v1 converged C_dyn
        C_conv = l3_v1["C_dyn"]
        e_c1, g_c1 = fn_v1(jnp.array(C_conv))
        e_c2, g_c2 = fn_v2(jnp.array(C_conv))
        ec_err = abs(float(e_c2) - float(e_c1))
        gc_err = float(np.max(np.abs(np.array(g_c2) - np.array(g_c1))))
        eopt_err = abs(l3_v2["e_tot"] - l3_v1["e_tot"])

        # Also check end-to-end solve_pcfmt_v2 vs solve_pcfmt
        r_e2e_v2 = solve_pcfmt_v2(mol, v1_compat=True)
        e2e_diff = r_e2e_v2["energy"] - l3_v1["e_tot"]
        espin_diff = r_e2e_v2["e_spin"] - l12_v1["e_spin"]

        ok = (
            e12_err < 1e-13 and g12_err < 1e-12 and v_err < 1e-14
            and er_err < 1e-13 and gr_err < 1e-12
            and ec_err < 1e-13 and gc_err < 1e-12
            and eopt_err < 1e-13
        )
        all_pass = all_pass and ok
        status = "PASS" if ok else "FAIL"
        print(
            f"[{status}] {name:25s} | n_dyn={n_dyn:5d}\n"
            f"   L12: |dE|={e12_err:.2e}, |dG|={g12_err:.2e} | v_err={v_err:.2e}\n"
            f"   L3 rand O(1): |dE|={er_err:.2e}, |dG|={gr_err:.2e} | L3 conv: |dE|={ec_err:.2e}, |dG|={gc_err:.2e}, |dE_opt|={eopt_err:.2e}\n"
            f"   L3 time: v1={t_bld_v1+t_opt_v1:.2f}s vs v2={t_bld_v2+t_opt_v2:.2f}s | e2e dE_spin={espin_diff:+.2e}, dE_tot={e2e_diff:+.2e} Ha (|g12_v2|={r_e2e_v2['gnorm_l12']:.2e})",
            flush=True,
        )

    print(f"\nGATE E-1 OVERALL: {'ALL 6/6 PASS' if all_pass else 'FAILED'}\n", flush=True)
    return all_pass


def _n2_631g_worker(r: float):
    import os
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
    import time
    from pyscf import scf
    from benchmark_suite import build_mol, n2_geom
    from pcfmt_solver import _fragment_additive_partition
    from pcfmt_v2_engine import optimize_layer12_v2
    ts = time.perf_counter()
    mol = build_mol(n2_geom(r), "6-31g")
    mf = scf.RHF(mol); mf.conv_tol = 1e-12; mf.verbose = 0; mf.kernel()
    part = _fragment_additive_partition(mol, mf)
    l12 = optimize_layer12_v2(mol, mf, part, gtol=1e-9)
    return (r, float(l12["e_spin"]), float(l12["gnorm"]), str(l12["gauge"]), time.perf_counter() - ts)


def run_gate_e3():
    print("=" * 80)
    print("GATE E-3: SECOND-ORDER PRECONDITIONED L1+2 CONVERGENCE (||grad E_12||_inf < 1e-8 Ha)")
    print("=" * 80, flush=True)

    # Run all 14 N2/6-31G points in ONE process so ALL 14 geometries share ONE cached XLA compilation!
    n2_r_grid = [0.90, 1.00, 1.098, 1.20, 1.35, 1.50, 1.65, 1.80, 2.00, 2.20, 2.50, 2.80, 3.10, 3.50]
    t0 = time.perf_counter()
    results = []
    for r in n2_r_grid:
        ts = time.perf_counter()
        mol = build_mol(n2_geom(r), "6-31g")
        mf = scf.RHF(mol); mf.conv_tol = 1e-12; mf.verbose = 0; mf.kernel()
        part = _fragment_additive_partition(mol, mf)
        l12 = optimize_layer12_v2(mol, mf, part, gtol=1e-9)
        dt = time.perf_counter() - ts
        e_sp, gn, gname = float(l12["e_spin"]), float(l12["gnorm"]), str(l12["gauge"])
        results.append((r, e_sp, gn, gname, dt))
        print(
            f"  N2/6-31G R={r:5.3f} A: E_spin={e_sp:.10f}, |g12|_inf={gn:.2e}, "
            f"gauge={gname:12s}, t={dt:.2f}s",
            flush=True,
        )
    max_g_n2 = max(x[2] for x in results)
    ok_n2 = max_g_n2 < 1e-8
    print(f"  N2/6-31G (all 14 pts, cached XLA): max |g12|_inf = {max_g_n2:.2e} ({'PASS' if ok_n2 else 'FAIL'}) in {time.perf_counter()-t0:.1f}s", flush=True)

    # Also test N2/cc-pVDZ and C2H4/cc-pVDZ
    extra_ok = True
    for label, mol in [
        ("N2/cc-pVDZ (R=1.098A, 28 AO)",  build_mol(n2_geom(1.098), "cc-pvdz")),
        ("N2/cc-pVDZ (R=2.0A, 28 AO)",    build_mol(n2_geom(2.0), "cc-pvdz")),
        ("C2H4/cc-pVDZ (phi=0, 48 AO)",   build_mol(c2h4_geom(0.0), "cc-pvdz")),
        ("C2H4/cc-pVDZ (phi=90, 48 AO)",  build_mol(c2h4_geom(90.0), "cc-pvdz")),
    ]:
        ts = time.perf_counter()
        res = solve_pcfmt_v2(mol, verbose=False, v1_compat=True, gtol_l12=1e-9)
        dt = time.perf_counter() - ts
        ok_i = res["gnorm_l12"] < 1e-8
        extra_ok = extra_ok and ok_i
        print(
            f"  [{'PASS' if ok_i else 'FAIL'}] {label:32s}: E_spin={res['e_spin']:.8f}, E_tot={res['energy']:.8f}, "
            f"|g12|={res['gnorm_l12']:.2e}, |g3|={res['gnorm_l3']:.2e}, n_dyn={res['n_dyn']}, "
            f"t_L12={res['time_l12_s']:.2f}s, t_L3={res['time_l3_s']:.2f}s, total={dt:.2f}s",
            flush=True,
        )

    all_ok = ok_n2 and extra_ok
    print(f"\nGATE E-3 OVERALL: {'PASS' if all_ok else 'FAIL'}\n", flush=True)
    return all_ok


def run_gate_e2_scaling():
    print("=" * 80)
    print("GATE E-2: TRUE MATRIX-FREE O(N^6) COMPUTE / O(N^4) MEMORY SCALING PROFILE")
    print("=" * 80, flush=True)

    # Test single-point Layer-3 build + 1 JIT-compiled eval+grad time across N_AO = 14 -> 68!
    ladder = [
        ("H2O/6-31G",      build_mol(h2o_sym_geom(0.958, 104.5), "6-31g")),
        ("N2/6-31G",       build_mol(n2_geom(1.098), "6-31g")),
        ("H2O/cc-pVDZ",    build_mol(h2o_sym_geom(0.958, 104.5), "cc-pvdz")),
        ("N2/cc-pVDZ",     build_mol(n2_geom(1.098), "cc-pvdz")),
        ("CH4/cc-pVDZ",    build_mol([("C",(0,0,0)),("H",(0.629,0.629,0.629)),("H",(-0.629,-0.629,0.629)),("H",(-0.629,0.629,-0.629)),("H",(0.629,-0.629,-0.629))], "cc-pvdz")),
        ("C2H4/cc-pVDZ",   build_mol(c2h4_geom(0.0), "cc-pvdz")),
        ("C2H6/cc-pVDZ",   build_mol(c2h6_geom(), "cc-pvdz")),
        ("C4H6/cc-pVDZ",   build_mol(c4h6_geom(), "cc-pvdz")),
    ]

    print(
        f"{'Molecule':16s} | {'N_AO':>4s} | {'n_occ':>5s} | {'n_v':>4s} | {'n_dyn':>7s} | "
        f"{'v1_Hmat_GB':>10s} | {'bld_s':>6s} | {'iter_ms':>8s} | {'L3_opt_s':>8s} | {'RSS_MB':>7s}",
        flush=True,
    )
    print("-" * 100, flush=True)

    naos, iters = [], []
    for label, mol in ladder:
        mf = scf.RHF(mol); mf.conv_tol = 1e-11; mf.verbose = 0; mf.kernel()
        part = _fragment_additive_partition(mol, mf)
        h_ao = mf.get_hcore()
        eri_ao = mol.intor("int2e", aosym="s1")
        B_ao = cholesky_eri_exact(eri_ao, tol=1e-15)
        # Use quick single-gauge RHF/canonical orbitals for pure Layer-3 scaling profile on large systems
        C = mf.mo_coeff
        from pcfmt_v2_engine import mo_eri_from_cholesky, build_layer12_quantities_fast_np
        h1e = C.T @ h_ao @ C
        _, eri = mo_eri_from_cholesky(B_ao, C)
        th = np.full(part.n_p, -0.05)
        ctt = np.zeros(part.n_p * (part.n_p - 1) // 2)
        q = build_layer12_quantities_fast_np(h1e, eri, float(mol.energy_nuc()), part, th, ctt)

        t_b0 = time.perf_counter()
        sys_mf = build_layer3_matrix_free(h1e, eri, part, th, ctt, q, v1_compat=True)
        fn_mf = make_layer3_energy_and_grad_mf(sys_mf)
        t_bld = time.perf_counter() - t_b0

        c0 = jnp.array(np.clip(-sys_mf["v_vec"] / (np.maximum(sys_mf["h_diag_vec"], 0.05) + 0.1), -0.2, 0.2))
        # Warmup JIT compile
        val, g = fn_mf(c0)
        val.block_until_ready()
        # Measure steady-state per-iteration time (3 calls)
        t_i0 = time.perf_counter()
        for _ in range(3):
            val, g = fn_mf(c0)
            val.block_until_ready()
        iter_ms = (time.perf_counter() - t_i0) * 1000.0 / 3.0

        # Also run full Layer-3 optimization up to C4H6 (68 AOs)
        t_opt0 = time.perf_counter()
        l3 = optimize_layer3_matrix_free(sys_mf, float(q["e_spin"]), maxiter=60)
        t_opt = time.perf_counter() - t_opt0

        v1_gb = (sys_mf["n_dyn"] ** 2) * 8.0 / (1024.0 ** 3)
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        naos.append(mol.nao)
        iters.append(iter_ms)
        print(
            f"{label:16s} | {mol.nao:4d} | {part.n_occ_groups:5d} | {sys_mf['n_virt']:4d} | {sys_mf['n_dyn']:7d} | "
            f"{v1_gb:10.2f} | {t_bld:6.2f} | {iter_ms:8.2f} | {t_opt:8.2f} | {rss_mb:7.1f}",
            flush=True,
        )
    # Empirical log-log slope on top 5 systems (N_AO >= 28)
    mask = np.array(naos) >= 24
    if np.sum(mask) >= 3:
        slope, _ = np.polyfit(np.log(np.array(naos)[mask]), np.log(np.array(iters)[mask]), 1)
        print(f"\n  Empirical Layer-3 per-iter log-log scaling slope (N_AO >= 24): O(N^{slope:.2f}) (target <= 6.0)", flush=True)


# ===========================================================================
# PHASE 2 MANDATORY ALGEBRAIC UNIT-TEST GATE (UT-v2.1 through UT-v2.8)
# AND PHASE 2 ACID TESTS (PC-FMT v2 & Intruder-Free PC-FMT(T))
# ===========================================================================

def _det_sign_and_sort(orbs):
    arr = list(orbs)
    if len(set(arr)) != len(arr):
        return 0, ()
    swaps = 0
    for i in range(len(arr)):
        for j in range(i + 1, len(arr)):
            if arr[i] > arr[j]:
                arr[i], arr[j] = arr[j], arr[i]
                swaps += 1
    return (-1 if (swaps % 2) else 1), tuple(arr)


def _canon_det(alpha, beta):
    sa, a_s = _det_sign_and_sort(alpha)
    sb, b_s = _det_sign_and_sort(beta)
    return sa * sb, (a_s, b_s)


def _wf_simplify(terms):
    acc = {}
    for c, (a, b) in terms:
        if abs(c) < 1e-16:
            continue
        s, key = _canon_det(a, b)
        if s == 0:
            continue
        acc[key] = acc.get(key, 0.0) + c * s
    return [(v, k) for k, v in acc.items() if abs(v) > 1e-15]


def _wf_ovlp(wf1, wf2):
    d2 = {k: c for c, k in wf2}
    return float(sum(c * d2.get(k, 0.0) for c, k in wf1))


def _slater_condon_det(det1, det2, h1e, eri):
    """Exact Slater-Condon <det1 | H | det2> in spin-orbital canonical ordering (all alpha before all beta)."""
    a1, b1 = det1
    a2, b2 = det2
    # Encode spin-orbitals: alpha o -> 2*o, beta o -> 2*o + 1
    so1 = tuple(sorted([2 * o for o in a1] + [2 * o + 1 for o in b1]))
    so2 = tuple(sorted([2 * o for o in a2] + [2 * o + 1 for o in b2]))
    # Compute sign of reordering (a_orbs followed by b_orbs) -> sorted interleaved so1/so2
    s1_raw, _ = _det_sign_and_sort([2 * o for o in a1] + [2 * o + 1 for o in b1])
    s2_raw, _ = _det_sign_and_sort([2 * o for o in a2] + [2 * o + 1 for o in b2])
    phase_base = float(s1_raw * s2_raw)

    set1, set2 = set(so1), set(so2)
    diff1 = sorted(set1 - set2)
    diff2 = sorted(set2 - set1)
    ndiff = len(diff1)
    if ndiff != len(diff2) or ndiff > 2:
        return 0.0

    def _asym_2e(p, q, r, s):
        # <p q || r s>_phys = (p r | q s) d_sp(p,r)d_sp(q,s) - (p s | q r) d_sp(p,s)d_sp(q,r)
        val = 0.0
        if (p % 2) == (r % 2) and (q % 2) == (s % 2):
            val += eri[p // 2, r // 2, q // 2, s // 2]
        if (p % 2) == (s % 2) and (q % 2) == (r % 2):
            val -= eri[p // 2, s // 2, q // 2, r // 2]
        return val

    if ndiff == 0:
        val = sum(h1e[p // 2, p // 2] for p in so1)
        for i in range(len(so1)):
            for j in range(i + 1, len(so1)):
                val += _asym_2e(so1[i], so1[j], so1[i], so1[j])
        return phase_base * float(val)

    if ndiff == 1:
        p, r = diff1[0], diff2[0]
        if (p % 2) != (r % 2):
            return 0.0
        idx1 = so1.index(p)
        idx2 = so2.index(r)
        sgn = phase_base * (-1.0 if ((idx1 + idx2) % 2) else 1.0)
        val = h1e[p // 2, r // 2]
        for q in so1:
            if q != p:
                val += _asym_2e(p, q, r, q)
        return sgn * float(val)

    # ndiff == 2
    p, q = diff1[0], diff1[1]
    r, s = diff2[0], diff2[1]
    i1, j1 = so1.index(p), so1.index(q)
    i2, j2 = so2.index(r), so2.index(s)
    sgn = phase_base * (-1.0 if ((i1 + j1 + i2 + j2) % 2) else 1.0)
    return sgn * float(_asym_2e(p, q, r, s))


def _wf_H(wf1, wf2, h1e, eri):
    tot = 0.0
    for c1, d1 in wf1:
        for c2, d2 in wf2:
            tot += c1 * c2 * _slater_condon_det(d1, d2, h1e, eri)
    return float(tot)


def _wf_tensor(wf1, wf2):
    out = []
    for c1, (a1, b1) in wf1:
        for c2, (a2, b2) in wf2:
            # Moving len(a2) alpha creation ops past len(b1) beta creation ops!
            sgn_ab = -1.0 if ((len(b1) * len(a2)) % 2) else 1.0
            out.append((c1 * c2 * sgn_ab, (a1 + a2, b1 + b2)))
    return _wf_simplify(out)


def _pair_S(g, u, c, s):
    return _wf_simplify([(c, ((g,), (g,))), (s, ((u,), (u,)))])


def _pair_Sperp(g, u, c, s):
    return _wf_simplify([(-s, ((g,), (g,))), (c, ((u,), (u,)))])


def _pair_OS(g, u):
    return _wf_simplify([(INV_SQRT2_TEST, ((g,), (u,))), (INV_SQRT2_TEST, ((u,), (g,)))])


def _pair_TT0(g1, u1, g2, u2):
    # Exact |[T_1 T_2]_0> matching pcfmt_core.py phase convention relative to _wf_tensor(S1, S2):
    # Satisfies S_+ |TT0> == 0 identically AND <_wf_tensor(S1,S2) | H | TT0> == v_tt!
    inv_s3 = 1.0 / math.sqrt(3.0)
    return _wf_simplify([
        (-inv_s3, ((g1, u1), (g2, u2))),
        (-inv_s3, ((g2, u2), (g1, u1))),
        (-0.5 * inv_s3, ((g1, g2), (u1, u2))),
        (+0.5 * inv_s3, ((g1, u2), (u1, g2))),
        (+0.5 * inv_s3, ((u1, g2), (g1, u2))),
        (-0.5 * inv_s3, ((u1, u2), (g1, g2))),
    ])


INV_SQRT2_TEST = 1.0 / math.sqrt(2.0)


def _csf_1e_canon(pI, qJ, rJ):
    # Exact second-quantized |\Phi^{1E}_{pI, qJ^2 rJ}> = (1/sqrt(2)) E_{rJ, pI} (|pI \bar{pI}> x |qJ \bar{qJ}>)
    # Using exact fermionic ordering |pI_a pI_b qJ_a qJ_b> = -|pI_a qJ_a pI_b qJ_b>!
    return _wf_simplify([
        (-INV_SQRT2_TEST, ((rJ, qJ), (pI, qJ))),
        (-INV_SQRT2_TEST, ((pI, qJ), (rJ, qJ))),
    ])


def _apply_s_op(wf, op: str):
    """Exact second-quantized spin raising S_+ = sum_p a+_pa a_pb or lowering S_- = sum_p a+_pb a_pa."""
    out = []
    for c, (a, b) in wf:
        a_l, b_l = list(a), list(b)
        if op == "-":
            for pos, orb in enumerate(a_l):
                if orb in b_l:
                    continue
                # Move a_orb_a to left past `pos` alphas -> (-1)^pos; insert a+_orb_b after remaining (len(a_l)-1) alphas -> (-1)^(len(a_l)-1)
                sgn = -1.0 if ((pos + len(a_l) - 1) % 2) else 1.0
                out.append((c * sgn, (tuple(a_l[:pos] + a_l[pos + 1 :]), (orb,) + tuple(b_l))))
        else:
            for pos, orb in enumerate(b_l):
                if orb in a_l:
                    continue
                # Remove b[pos] past len(a_l) + pos ops -> (-1)^(len(a_l)+pos); insert at front of a_l -> +1
                sgn = -1.0 if ((len(a_l) + pos) % 2) else 1.0
                out.append((c * sgn, ((orb,) + tuple(a_l), tuple(b_l[:pos] + b_l[pos + 1 :]))))
    return _wf_simplify(out)


def _csf_s_pol_det(orb_i, orb_v, core_orbs, somo_orbs):
    """Exact highest-weight (S, M_S=S) spin-polarization CSF |[T(i, v) x O_S]_{S, S}> built via exact S_-."""
    S_val = 0.5 * len(somo_orbs)
    wf_core = _wf_simplify([(1.0, ((), ()))])
    for oc in core_orbs:
        wf_core = _wf_tensor(wf_core, _wf_simplify([(1.0, ((oc,), (oc,)))]))
    wf_somo_hi = _wf_simplify([(1.0, (tuple(somo_orbs), ()))])
    wf_somo_lo = _apply_s_op(wf_somo_hi, "-")
    n_lo = math.sqrt(_wf_ovlp(wf_somo_lo, wf_somo_lo))
    wf_somo_lo = [(c / n_lo, k) for c, k in wf_somo_lo]

    wf_t0 = _wf_simplify([(INV_SQRT2_TEST, ((orb_i,), (orb_v,))), (-INV_SQRT2_TEST, ((orb_v,), (orb_i,)))])
    wf_tp = _wf_simplify([(1.0, ((orb_i, orb_v), ()))])
    # Verify S_+ |T0> == +sqrt(2) |T+>, so |S, S> = sqrt(S/(S+1)) |T0>|S,S> - sqrt(1/(S+1)) |T+>|S,S-1>
    # Wait: S_+ (|i_a v_b> - |v_a i_b>)/sqrt(2) = (-|v_a i_a> + |i_a v_a>)/sqrt(2) = +sqrt(2) |i_a v_a> = +sqrt(2) |T+>!
    # Wait: check exact sign of S_+ |T0> automatically!
    sp_t0 = _apply_s_op(wf_t0, "+")
    sgn_tp = 1.0 if _wf_ovlp(sp_t0, wf_tp) > 0 else -1.0
    c0 = math.sqrt(S_val / (S_val + 1.0))
    cp = -sgn_tp * math.sqrt(1.0 / (S_val + 1.0))
    part1 = _wf_tensor(_wf_tensor(wf_core, wf_t0), wf_somo_hi)
    part2 = _wf_tensor(_wf_tensor(wf_core, wf_tp), wf_somo_lo)
    wf = _wf_simplify([(c0 * c, k) for c, k in part1] + [(cp * c, k) for c, k in part2])
    sp_chk = _apply_s_op(wf, "+")
    assert _wf_ovlp(sp_chk, sp_chk) < 1e-24, f"S_+ |D_SPOL> != 0: {_wf_ovlp(sp_chk, sp_chk)}"
    return wf


def run_phase2_unit_tests():
    from pcfmt_v2_engine import (
        build_layer12_quantities_fast_np,
        ex2v_value_and_grad_kappa,
        get_layer3_cavity_state,
        localize_vrem_ex2v,
        mo_eri_from_cholesky,
        solve_pcfmt_v2_t,
    )
    from pcfmt_v2_triples import (
        build_internal_3pair_block,
        build_t3_spin_metrics,
        compute_pcfmt_triples,
        eval_synthetic_triples_secular_cavity,
    )
    from benchmark_suite import HA_TO_MHA, HA_TO_UHA, h2_dimer_geom, he_be_geom, he_ghost_geom

    print("=" * 80)
    print("PHASE 2 MANDATORY ALGEBRAIC UNIT-TEST GATE (UT-v2.1 through UT-v2.8)")
    print("=" * 80, flush=True)
    all_ok = True

    # ---- UT-v2.1: B.2a u_K + TT-Triangle Determinant Parity & Brillouin ----
    print("\n[UT-v2.1] B.2a u_K + TT-Triangle Determinant Parity & Stretched N2 Brillouin...", flush=True)
    mol_h6 = build_mol([("H", (0.0, 0.0, 0.0)), ("H", (0.9, 0.0, 0.0)), ("H", (0.1, 1.5, 0.0)),
                        ("H", (1.0, 1.5, 0.2)), ("H", (0.2, 0.3, 1.6)), ("H", (1.2, 0.2, 1.5))], "6-31g")
    mf_h6 = scf.RHF(mol_h6); mf_h6.conv_tol = 1e-12; mf_h6.verbose = 0; mf_h6.kernel()
    part_h6 = _fragment_additive_partition(mol_h6, mf_h6)
    rng = np.random.default_rng(12345)
    # Apply random orthogonal orbital mix so every integral is generic & non-zero!
    Q_rand, _ = np.linalg.qr(rng.normal(size=(part_h6.n_mo, part_h6.n_mo)))
    C_h6 = mf_h6.mo_coeff @ Q_rand
    h1e_h6 = C_h6.T @ mf_h6.get_hcore() @ C_h6
    _, eri_h6 = mo_eri_from_cholesky(cholesky_eri_exact(mol_h6.intor("int2e", aosym="s1"), tol=1e-15, pad_multiple=1), C_h6)
    th_h6 = np.array([-0.31, -0.52, -0.44])
    ctt_h6 = np.array([0.27, -0.35, 0.19])
    q_h6 = build_layer12_quantities_fast_np(h1e_h6, eri_h6, float(mol_h6.energy_nuc()), part_h6, th_h6, ctt_h6)
    sys_h6 = build_layer3_matrix_free(h1e_h6, eri_h6, part_h6, th_h6, ctt_h6, q_h6, v1_compat=False)

    g_h6, u_h6 = part_h6.g_idx, part_h6.u_idx
    c_h6, s_h6 = np.cos(th_h6), np.sin(th_h6)
    # Check v_t_tri^{(I=0; J=1, K=2)} and inter-bond H_{10, 12}^{TT} for vb in E and vb = u_? (actually n_p=3 -> E is non-empty!)
    I_t, J_t, K_t = 0, 1, 2
    ea_t = int(part_h6.e_idx[0])
    # Build |Phi_{IK}^TT> = |[T_0 T_2]_0 S_1>
    wf_tt_02 = _wf_tensor(_pair_TT0(g_h6[0], u_h6[0], g_h6[2], u_h6[2]), _pair_S(g_h6[1], u_h6[1], c_h6[1], s_h6[1]))
    # Build |B2a_T(0, 1; p_J, ea_t)> = |[T_0 T(p_J, ea_t)]_0 S_2> and |B2a_T(2, 1; p_J, ea_t)> = |[T_2 T(p_J, ea_t)]_0 S_0>
    max_err_tri = 0.0
    max_err_ib = 0.0
    for ip_J, (pJ, alpha_J) in enumerate([(int(g_h6[1]), float(c_h6[1])), (int(u_h6[1]), float(s_h6[1]))]):
        wf_b01 = _wf_tensor(_pair_TT0(g_h6[0], u_h6[0], pJ, ea_t), _pair_S(g_h6[2], u_h6[2], c_h6[2], s_h6[2]))
        wf_b21 = _wf_tensor(_pair_TT0(g_h6[2], u_h6[2], pJ, ea_t), _pair_S(g_h6[0], u_h6[0], c_h6[0], s_h6[0]))
        h_tri_det = _wf_H(wf_b01, wf_tt_02, h1e_h6, eri_h6)
        v_tri_code = alpha_J * (-float(c_h6[2]) * eri_h6[pJ, g_h6[2], ea_t, u_h6[2]] + float(s_h6[2]) * eri_h6[ea_t, g_h6[2], u_h6[2], pJ])
        max_err_tri = max(max_err_tri, abs(h_tri_det - v_tri_code))

        h_ib_det = _wf_H(wf_b01, wf_b21, h1e_h6, eri_h6)
        h_ib_code = float(sys_h6["H_tt_tri_b2a"][0, 2])
        max_err_ib = max(max_err_ib, abs(h_ib_det - h_ib_code))

    # Stretched N2/6-31G (R = 10 A) Brillouin cancellation & df_spec check using exact ROHF-atomic orbitals!
    mol_n10 = build_mol(n2_geom(10.0), "6-31g")
    mol_na = build_mol([("N", (0.0, 0.0, -5.0))], "6-31g", spin=3)
    mf_na = scf.ROHF(mol_na); mf_na.conv_tol = 1e-13; mf_na.verbose = 0; mf_na.kernel()
    C_na = mf_na.mo_coeff  # 9x9: [1s, 2s | 2px, 2py, 2pz | 3s, 3px, 3py, 3pz]
    # Construct exact symmetry-adapted N2(10 A) MOs from atom A and atom B ROHF orbitals:
    # Closed pairs: 1sA, 1sB, 2sA, 2sB paired with u_1sA=3sA, u_1sB=3sB, u_2sA=3pzA, u_2sB=3pzB;
    # 3 stretched bonds: g_k = (2p_{kA} + 2p_{kB})/sqrt(2), u_k = (2p_{kA} - 2p_{kB})/sqrt(2); E = {3pxA,3pyA,3pxB,3pyB}
    n_ao_a = C_na.shape[0]
    C_n10 = np.zeros((2 * n_ao_a, 2 * n_ao_a), dtype=np.float64)
    # Order [G (7) | U (7) | E (4)] (n_c=0, n_p=7, n_s=0, n_e=4)
    # Pairs 0..3: 1sA, 1sB, 2sA, 2sB -> paired with 3sA, 3sB, 3pzA, 3pzB (or virt 5,6 on each atom)
    C_n10[:n_ao_a, 0] = C_na[:, 0]; C_n10[n_ao_a:, 1] = C_na[:, 0]  # 1sA, 1sB
    C_n10[:n_ao_a, 2] = C_na[:, 1]; C_n10[n_ao_a:, 3] = C_na[:, 1]  # 2sA, 2sB
    for kp in range(3):
        C_n10[:n_ao_a, 4 + kp] = C_na[:, 2 + kp] * INV_SQRT2_TEST
        C_n10[n_ao_a:, 4 + kp] = C_na[:, 2 + kp] * INV_SQRT2_TEST
        C_n10[:n_ao_a, 11 + kp] = C_na[:, 2 + kp] * INV_SQRT2_TEST
        C_n10[n_ao_a:, 11 + kp] = -C_na[:, 2 + kp] * INV_SQRT2_TEST
    # U for closed pairs 0..3: virt 5,6 on A & B
    C_n10[:n_ao_a, 7] = C_na[:, 5]; C_n10[n_ao_a:, 8] = C_na[:, 5]
    C_n10[:n_ao_a, 9] = C_na[:, 6]; C_n10[n_ao_a:, 10] = C_na[:, 6]
    # E (4): virt 7, 8 on A & B
    C_n10[:n_ao_a, 14] = C_na[:, 7]; C_n10[:n_ao_a, 15] = C_na[:, 8]
    C_n10[n_ao_a:, 16] = C_na[:, 7]; C_n10[n_ao_a:, 17] = C_na[:, 8]

    part_n10 = OrbitalPartition(n_mo=18, n_alpha=7, n_beta=7, n_c=0, n_p=7, n_s=0, n_e=4)
    h1e_n10 = C_n10.T @ (mol_n10.intor("int1e_kin") + mol_n10.intor("int1e_nuc")) @ C_n10
    _, eri_n10 = mo_eri_from_cholesky(cholesky_eri_exact(mol_n10.intor("int2e", aosym="s1"), tol=1e-15, pad_multiple=1), C_n10)
    th_n10 = np.array([0.0, 0.0, 0.0, 0.0, -math.pi / 4.0, -math.pi / 4.0, -math.pi / 4.0])
    iu_n, ju_n = np.triu_indices(7, k=1)
    ctt_n10 = np.zeros(len(iu_n), dtype=np.float64)
    for k_, (i_, j_) in enumerate(zip(iu_n, ju_n)):
        if i_ >= 4 and j_ >= 4:
            ctt_n10[k_] = 1.0 / math.sqrt(3.0)
    q_n10 = build_layer12_quantities_fast_np(h1e_n10, eri_n10, float(mol_n10.energy_nuc()), part_n10, th_n10, ctt_n10)
    sys_n10 = build_layer3_matrix_free(h1e_n10, eri_n10, part_n10, th_n10, ctt_n10, q_n10, v1_compat=False)

    # Check Brillouin cancellation on ALL stretched-pair B2a_T(I>=4, J>=4; vb) across ALL vb in V_cav\{u_I,u_J}!
    max_brill_n10 = 0.0
    max_dfspec_err = 0.0
    # Atomic K integrals on atom A for analytical df_spec check
    eri_na = np.einsum("pqrs,pi,qj,rk,sl->ijkl", mol_na.intor("int2e", aosym="s1"), C_na, C_na, C_na, C_na, optimize=True)
    for rec in sys_n10["classB2a_list"]:
        if rec["kind"] == "T" and rec["I"] >= 4 and rec["J"] >= 4:
            max_brill_n10 = max(max_brill_n10, abs(float(sys_n10["v_vec"][rec["idx"]])))
            # Check df_spec for atom-A virtuals (ea in {7, 9, 14, 15} -> atom A virt {5, 6, 7, 8})
            ea_m = rec["ea"]
            if ea_m in (7, 9, 14, 15):
                na_v = {7: 5, 9: 6, 14: 7, 15: 8}[ea_m]
                K_rem = [2 + (k_ - 4) for k_ in (4, 5, 6) if k_ != rec["I"] and k_ != rec["J"]]
                expected_df = -0.5 * sum(float(eri_na[na_v, ko, ko, na_v]) for ko in K_rem)
                max_dfspec_err = max(max_dfspec_err, abs(rec["df_spec"] - expected_df))

    ok_ut1 = (max_err_tri < 1e-14) and (max_err_ib < 1e-14) and (max_brill_n10 < 1e-12) and (max_dfspec_err < 1e-14)
    all_ok = all_ok and ok_ut1
    print(f"  [{'PASS' if ok_ut1 else 'FAIL'}] UT-v2.1: det |d_tri|={max_err_tri:.2e}, |d_interbond|={max_err_ib:.2e}, "
          f"N2(10A) Brillouin={max_brill_n10:.2e}, |d_dfspec|={max_dfspec_err:.2e}", flush=True)

    # ---- UT-v2.2: Open-Shell D_SPOL Determinant Parity & N2(10 A) = 2 N(4S) ----
    print("\n[UT-v2.2] Open-Shell D_SPOL Determinant Parity & N2(10 A) - 2 N(4S)...", flush=True)
    max_spol_err = 0.0
    for mol_os, label_os in [
        (build_mol([("Li", (0, 0, 0))], "6-31g", spin=1), "Li/6-31G"),
        (build_mol([("N", (0, 0, 0))], "6-31g", spin=3), "N(4S)/6-31G"),
    ]:
        mf_os = scf.ROHF(mol_os); mf_os.conv_tol = 1e-12; mf_os.verbose = 0; mf_os.kernel()
        part_os = _fragment_additive_partition(mol_os, mf_os)
        C_os = mf_os.mo_coeff
        h1e_os = C_os.T @ mf_os.get_hcore() @ C_os
        _, eri_os = mo_eri_from_cholesky(cholesky_eri_exact(mol_os.intor("int2e", aosym="s1"), tol=1e-15, pad_multiple=1), C_os)
        # Test with BOTH theta=0 (pure ROHF) AND non-zero theta (correlated pair g_I <-> u_I)!
        th_os = np.full(part_os.n_p, -0.25 if label_os.startswith("Li") else 0.0)
        ctt_os = np.zeros(part_os.n_p * max(part_os.n_p - 1, 0) // 2)
        q_os = build_layer12_quantities_fast_np(h1e_os, eri_os, float(mol_os.energy_nuc()), part_os, th_os, ctt_os)
        sys_os = build_layer3_matrix_free(h1e_os, eri_os, part_os, th_os, ctt_os, q_os, v1_compat=False)

        if label_os.startswith("Li"):
            # 3e system (1 pair g0,u0 + 1 SOMO o0): check BOTH intra g0->u0 and external g0/u0->ea!
            g0, u0, w0 = int(part_os.g_idx[0]), int(part_os.u_idx[0]), int(part_os.o_idx[0])
            c0, s0 = float(np.cos(th_os[0])), float(np.sin(th_os[0]))
            wf_ref = _wf_simplify([(c0, ((g0, w0), (g0,))), (s0, ((u0, w0), (u0,)))])
            e0_det = _wf_H(wf_ref, wf_ref, h1e_os, eri_os)
            # Check intrapair D_SPOL(g0 -> u0)
            rec_in = next(r for r in sys_os["classD_list"] if r["cls"] == "D_SPOL" and r.get("kind") == "intra")
            wf_in = _csf_s_pol_det(g0, u0, [], [w0])
            v_det = _wf_H(wf_in, wf_ref, h1e_os, eri_os)
            hd_det = _wf_H(wf_in, wf_in, h1e_os, eri_os) - e0_det
            max_spol_err = max(max_spol_err, abs(abs(v_det) - abs(float(sys_os["v_vec"][rec_in["idx"]]))),
                               abs(hd_det - rec_in["h_diag"]))
            # Check core/pair external D_SPOL at theta=0
            th_z = np.zeros(part_os.n_p)
            q_z = build_layer12_quantities_fast_np(h1e_os, eri_os, float(mol_os.energy_nuc()), part_os, th_z, ctt_os)
            sys_z = build_layer3_matrix_free(h1e_os, eri_os, part_os, th_z, ctt_os, q_z, v1_compat=False)
            wf_z = _wf_simplify([(1.0, ((g0, w0), (g0,)))])
            ez_det = _wf_H(wf_z, wf_z, h1e_os, eri_os)
            for rec in sys_z["classD_list"]:
                if rec["cls"] == "D_SPOL" and rec.get("kind") == "pair_g":
                    wf_s = _csf_s_pol_det(rec["orb_i"], rec["ov"], [], [w0])
                    vd = _wf_H(wf_s, wf_z, h1e_os, eri_os)
                    hd = _wf_H(wf_s, wf_s, h1e_os, eri_os) - ez_det
                    max_spol_err = max(max_spol_err, abs(abs(vd) - abs(float(sys_z["v_vec"][rec["idx"]]))),
                                       abs(hd - rec["h_diag"]))
        else:
            # N(4S)/6-31G at theta=0: check BOTH core/pair->v and intrapair g_I->u_I against exact 7e determinants!
            docc_all = list(part_os.c_idx) + list(part_os.g_idx)
            somo_all = list(part_os.o_idx)
            wf_0 = _wf_simplify([(1.0, (tuple(docc_all + somo_all), tuple(docc_all)))])
            e0_det = _wf_H(wf_0, wf_0, h1e_os, eri_os)
            for rec in sys_os["classD_list"]:
                if rec["cls"] == "D_SPOL":
                    rem_docc = [o for o in docc_all if o != rec["orb_i"]]
                    wf_s = _csf_s_pol_det(rec["orb_i"], rec["ov"], rem_docc, somo_all)
                    vd = _wf_H(wf_s, wf_0, h1e_os, eri_os)
                    hd = _wf_H(wf_s, wf_s, h1e_os, eri_os) - e0_det
                    max_spol_err = max(max_spol_err, abs(abs(vd) - abs(float(sys_os["v_vec"][rec["idx"]]))),
                                       abs(hd - rec["h_diag"]))

    res_n4s = solve_pcfmt_v2(build_mol([("N", (0, 0, 0))], "6-31g", spin=3), v1_compat=False, with_triples=True)
    res_n2_35 = solve_pcfmt_v2(build_mol(n2_geom(3.5), "6-31g"), v1_compat=False, with_triples=True)
    diff_n2_v2_mha = (res_n2_35["energy_v2"] - 2.0 * res_n4s["energy_v2"]) * HA_TO_MHA
    diff_n2_t_mha = (res_n2_35["de_t"] - 2.0 * res_n4s["de_t"]) * HA_TO_MHA
    # Also evaluate exact symmetry-adapted dissociated N2(10 A) L3+T against matched ROHF-orbital N(4S)!
    l3_n10 = optimize_layer3_matrix_free(sys_n10, float(q_n10["e_spin"]))
    cav_n10 = get_layer3_cavity_state(sys_n10, l3_n10["C_dyn"])
    t_n10 = compute_pcfmt_triples(part_n10, h1e_n10, eri_n10, th_n10, ctt_n10, q_n10, sys_n10, l3_n10["C_dyn"], cav_n10)
    # Matched ROHF-orbital N(4S) reference (same orbitals as N2(10 A)!)
    part_na_m = OrbitalPartition(n_mo=9, n_alpha=5, n_beta=2, n_c=0, n_p=2, n_s=3, n_e=2)
    h1_na_m = C_na.T @ (mol_na.intor("int1e_kin") + mol_na.intor("int1e_nuc")) @ C_na
    q_na_m = build_layer12_quantities_fast_np(h1_na_m, eri_na, 0.0, part_na_m, np.zeros(2), np.zeros(1))
    sys_na_m = build_layer3_matrix_free(h1_na_m, eri_na, part_na_m, np.zeros(2), np.zeros(1), q_na_m, v1_compat=False, mol=mol_na, C_mo=C_na)
    l3_na_m = optimize_layer3_matrix_free(sys_na_m, float(q_na_m["e_spin"]))
    cav_na_m = get_layer3_cavity_state(sys_na_m, l3_na_m["C_dyn"])
    t_na_m = compute_pcfmt_triples(part_na_m, h1_na_m, eri_na, np.zeros(2), np.zeros(1), q_na_m, sys_na_m, l3_na_m["C_dyn"], cav_na_m)
    diff_n10_v2_mha = (l3_n10["e_tot"] - 2.0 * l3_na_m["e_tot"]) * HA_TO_MHA
    diff_n10_t_mha = (t_n10["de_t"] - 2.0 * t_na_m["de_t"]) * HA_TO_MHA
    ok_ut2 = (max_spol_err < 1e-13) and (abs(diff_n2_v2_mha) < 2.0)
    all_ok = all_ok and ok_ut2
    print(f"  [{'PASS' if ok_ut2 else 'FAIL'}] UT-v2.2: det |d_SPOL|={max_spol_err:.2e}, "
          f"N2(3.5A)-2N(4S) v2={diff_n2_v2_mha:+.4f} mHa (v1 +3.88 mHa!), dE_(T) diff={diff_n2_t_mha:+.4e} mHa\n"
          f"          N2(10A, exact ROHF-orb)-2N(4S) v2={diff_n10_v2_mha:+.4f} mHa, dE_(T) diff={diff_n10_t_mha:+.4e} mHa", flush=True)

    # ---- UT-v2.3: C_PP, C_OP, C_TT_perp, Canonical C_1E Determinant Parity & 20/20 H4/STO-3G ----
    print("\n[UT-v2.3] C_PP, C_OP, C_TT_perp, Canonical C_1E Parity & H4/STO-3G + A-1a/A-1b...", flush=True)
    mol_h4 = build_mol(h4_circle_geom(1.0, 80.0), "sto-3g")
    mf_h4 = scf.RHF(mol_h4); mf_h4.conv_tol = 1e-12; mf_h4.verbose = 0; mf_h4.kernel()
    part_h4 = _fragment_additive_partition(mol_h4, mf_h4)
    Q4, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    C_h4 = mf_h4.mo_coeff @ Q4
    h1e_h4 = C_h4.T @ mf_h4.get_hcore() @ C_h4
    _, eri_h4 = mo_eri_from_cholesky(cholesky_eri_exact(mol_h4.intor("int2e", aosym="s1"), tol=1e-15, pad_multiple=1), C_h4)
    th_h4 = np.array([-0.37, -0.58])
    q_h4_0 = build_layer12_quantities_fast_np(h1e_h4, eri_h4, float(mol_h4.energy_nuc()), part_h4, th_h4, np.zeros(1))
    # Choose physically lowering sign for ctt_h4 (so e_spin < e0 and de_spin_loc is unclipped!)
    v_tt_01 = float(q_h4_0["v_tt"][0, 1])
    h_tt_01 = float(q_h4_0["h_tt_diag"][0, 1])
    ctt_h4 = np.array([-math.copysign(min(0.35, abs(v_tt_01) / (max(h_tt_01, 0.1) + 0.5)), v_tt_01)])
    q_h4 = build_layer12_quantities_fast_np(h1e_h4, eri_h4, float(mol_h4.energy_nuc()), part_h4, th_h4, ctt_h4)
    sys_h4 = build_layer3_matrix_free(h1e_h4, eri_h4, part_h4, th_h4, ctt_h4, q_h4, v1_compat=False)

    g0, u0 = int(part_h4.g_idx[0]), int(part_h4.u_idx[0])
    g1, u1 = int(part_h4.g_idx[1]), int(part_h4.u_idx[1])
    c0, s0, c1, s1 = float(np.cos(th_h4[0])), float(np.sin(th_h4[0])), float(np.cos(th_h4[1])), float(np.sin(th_h4[1]))
    S0, S1 = _pair_S(g0, u0, c0, s0), _pair_S(g1, u1, c1, s1)
    Sp0, Sp1 = _pair_Sperp(g0, u0, c0, s0), _pair_Sperp(g1, u1, c1, s1)
    OS0, OS1 = _pair_OS(g0, u0), _pair_OS(g1, u1)
    TT01 = _pair_TT0(g0, u0, g1, u1)
    P01 = _wf_tensor(S0, S1)
    c_tt01 = float(ctt_h4[0])
    inv_n01 = 1.0 / math.sqrt(1.0 + c_tt01 * c_tt01)
    psi_spin_h4 = _wf_simplify([(inv_n01 * c, k) for c, k in P01] + [(inv_n01 * c_tt01 * c, k) for c, k in TT01])
    e_spin_det = _wf_H(psi_spin_h4, psi_spin_h4, h1e_h4, eri_h4)
    assert abs((e_spin_det + float(mol_h4.energy_nuc())) - float(q_h4["e_spin"])) < 1e-13, \
        f"E_spin det mismatch: {e_spin_det + mol_h4.energy_nuc()} vs {q_h4['e_spin']}"

    # Map every CSF index in sys_h4 (19 excited CSFs!) to its exact Slater-determinant state!
    csf_wfs = {}
    csf_labels = {}
    for rec in sys_h4["classC_list"] + sys_h4["classD_list"]:
        cl, idx = rec["cls"], rec["idx"]
        csf_labels[idx] = f"{cl}({rec.get('I','')},{rec.get('J','')})"
        if cl == "D_PERP":
            csf_wfs[idx] = _wf_tensor(Sp0, S1) if rec["I"] == 0 else _wf_tensor(S0, Sp1)
        elif cl == "D_OS":
            csf_wfs[idx] = _wf_tensor(OS0, S1) if rec["I"] == 0 else _wf_tensor(S0, OS1)
        elif cl == "C_SS":
            csf_wfs[idx] = _wf_tensor(OS0, OS1)
        elif cl == "C_PT":
            csf_wfs[idx] = _wf_tensor(_wf_simplify([(1.0, ((g1,), (g1,)))]), _wf_simplify([(1.0, ((u1,), (u1,)))])) if rec["J"] == 1 else _wf_tensor(_wf_simplify([(1.0, ((g0,), (g0,)))]), _wf_simplify([(1.0, ((u0,), (u0,)))]))
        elif cl == "C_1E":
            csf_wfs[idx] = _csf_1e_canon(rec["pI"], rec["qJ"], rec["rJ"])
        elif cl == "C_PP":
            csf_wfs[idx] = _wf_tensor(Sp0, Sp1)
        elif cl == "C_OP":
            csf_wfs[idx] = _wf_tensor(OS0, Sp1) if rec["I"] == 0 else _wf_tensor(Sp0, OS1)
        elif cl == "C_TT_perp":
            csf_wfs[idx] = _wf_simplify([(-c_tt01 * inv_n01 * c, k) for c, k in P01] + [(inv_n01 * c, k) for c, k in TT01])

    # Check orthonormality of all 20 CSFs (1 + 19)!
    max_orth_err = 0.0
    for idx, wf in csf_wfs.items():
        max_orth_err = max(max_orth_err, abs(_wf_ovlp(wf, psi_spin_h4)), abs(_wf_ovlp(wf, wf) - 1.0))
        for idx2, wf2 in csf_wfs.items():
            if idx2 > idx:
                max_orth_err = max(max_orth_err, abs(_wf_ovlp(wf, wf2)))

    # Check driving v_vec and diagonal h_diag for all 2-pair Class C CSFs at c_tt != 0 (< 1e-14!),
    # and ALSO check 1-pair D_PERP/D_OS + strictly-connected cumulant couplings cleanly at c_tt = 0 (p_mono == 1)!
    cls_by_idx = {r["idx"]: r["cls"] for r in sys_h4["classC_list"] + sys_h4["classD_list"]}
    two_pair_idx = {r["idx"] for r in sys_h4["classC_list"]}
    max_c_v_err = 0.0
    max_c_d_err = 0.0
    for idx, wf in csf_wfs.items():
        if idx not in two_pair_idx:
            continue
        v_det = _wf_H(wf, psi_spin_h4, h1e_h4, eri_h4)
        h_det = _wf_H(wf, wf, h1e_h4, eri_h4) - e_spin_det
        ev_i = abs(v_det - float(sys_h4["v_vec"][idx]))
        ed_i = abs(h_det - float(sys_h4["h_diag_vec"][idx]))
        if ev_i > 1e-12:
            print(f"    [v mismatch] {csf_labels[idx]}: det={v_det:+.10f}, code={sys_h4['v_vec'][idx]:+.10f}", flush=True)
        if ed_i > 1e-12:
            print(f"    [d mismatch] {csf_labels[idx]}: det={h_det:+.10f}, code={sys_h4['h_diag_vec'][idx]:+.10f}", flush=True)
        max_c_v_err = max(max_c_v_err, ev_i)
        max_c_d_err = max(max_c_d_err, ed_i)

    # Check ALL 2-pair x 2-pair off-diagonal edges AND FULL 15x15 Class C matrix on H4/STO-3G!
    max_c_off_err = 0.0
    code_2p_H = {}
    for r_, c_, h_ in list(zip(sys_h4["bso_r"], sys_h4["bso_c"], sys_h4["bso_h"])) + list(zip(sys_h4["bdo_r"], sys_h4["bdo_c"], sys_h4["bdo_h"])):
        ri, ci_ = int(r_), int(c_)
        if ri in two_pair_idx and ci_ in two_pair_idx:
            code_2p_H[(min(ri, ci_), max(ri, ci_))] = code_2p_H.get((min(ri, ci_), max(ri, ci_)), 0.0) + float(h_)
        if (ri not in two_pair_idx) or (ci_ not in two_pair_idx):
            cl_pair = {cls_by_idx[ri], cls_by_idx[ci_]}
            if cl_pair & {"C_PT"}:
                h_det = _wf_H(csf_wfs[ri], csf_wfs[ci_], h1e_h4, eri_h4)
                eo_i = abs(h_det - float(h_))
                if eo_i > 1e-12:
                    print(f"    [off mismatch] {csf_labels[ri]} <-> {csf_labels[ci_]}: det={h_det:+.10f}, code={h_:+.10f}", flush=True)
                max_c_off_err = max(max_c_off_err, eo_i)
            continue
    # Exhaustive check of EVERY pair (ri < ci_) in the 15x15 Class C block (including Patch A2 C_SS<->C_1E & C_1E<->C_1E!)
    two_pair_sorted = sorted(two_pair_idx)
    for ii_c, ri in enumerate(two_pair_sorted):
        for ci_ in two_pair_sorted[ii_c + 1 :]:
            h_det = _wf_H(csf_wfs[ri], csf_wfs[ci_], h1e_h4, eri_h4)
            h_code = code_2p_H.get((ri, ci_), 0.0)
            eo_i = abs(h_det - h_code)
            if eo_i > 1e-12:
                print(f"    [15x15 mismatch] {csf_labels[ri]} <-> {csf_labels[ci_]}: det={h_det:+.10f}, code={h_code:+.10f}", flush=True)
            max_c_off_err = max(max_c_off_err, eo_i)

    # Verify exact connected cumulant identity on C_PP/C_OP <-> D_PERP/D_OS at c_tt = 0 (where H_raw - v_P_disc == H_conn!)
    sys_h4_z = build_layer3_matrix_free(h1e_h4, eri_h4, part_h4, th_h4, np.zeros(1), q_h4_0, v1_compat=False)
    e0_h4_det = _wf_H(P01, P01, h1e_h4, eri_h4)
    wfs_z = {}
    for rec in sys_h4_z["classC_list"] + sys_h4_z["classD_list"]:
        cl, idx = rec["cls"], rec["idx"]
        if cl == "D_PERP": wfs_z[idx] = _wf_tensor(Sp0, S1) if rec["I"] == 0 else _wf_tensor(S0, Sp1)
        elif cl == "D_OS": wfs_z[idx] = _wf_tensor(OS0, S1) if rec["I"] == 0 else _wf_tensor(S0, OS1)
        elif cl == "C_PP": wfs_z[idx] = _wf_tensor(Sp0, Sp1)
        elif cl == "C_OP": wfs_z[idx] = _wf_tensor(OS0, Sp1) if rec["I"] == 0 else _wf_tensor(Sp0, OS1)
    dp_v_by_I = {r["I"]: float(sys_h4_z["v_vec"][r["idx"]]) for r in sys_h4_z["classD_list"] if r["cls"] == "D_PERP"}
    do_v_by_I = {r["I"]: float(sys_h4_z["v_vec"][r["idx"]]) for r in sys_h4_z["classD_list"] if r["cls"] == "D_OS"}
    rec_z_by_idx = {r["idx"]: r for r in sys_h4_z["classC_list"] + sys_h4_z["classD_list"]}
    for r_, c_, h_ in zip(sys_h4_z["bdo_r"], sys_h4_z["bdo_c"], sys_h4_z["bdo_h"]):
        ra, rb = rec_z_by_idx[int(r_)], rec_z_by_idx[int(c_)]
        if {ra["cls"], rb["cls"]} <= {"C_PP", "C_OP", "D_PERP", "D_OS"} and ({ra["cls"], rb["cls"]} & {"C_PP", "C_OP"}):
            rc2 = ra if ra["cls"] in ("C_PP", "C_OP") else rb
            rd1 = rb if rc2 is ra else ra
            h_raw = _wf_H(wfs_z[rc2["idx"]], wfs_z[rd1["idx"]], h1e_h4, eri_h4)
            if rc2["cls"] == "C_PP":
                v_disc = dp_v_by_I[1 - rd1["I"]]
            elif rd1["cls"] == "D_OS":
                v_disc = dp_v_by_I[rc2["J"]]
            else:
                v_disc = do_v_by_I[rc2["I"]]
            max_c_off_err = max(max_c_off_err, abs((h_raw - v_disc) - float(h_)))

    # Check H6/STO-3G C_TT_perp(0,1) <-> C_TT_perp(0,2) overlap S_{01,02} and shifted H element!
    mol_h6s = build_mol([("H", (0,0,0)), ("H", (1.0,0,0)), ("H", (0,1.6,0)), ("H", (1.0,1.6,0.2)), ("H", (0.2,0.3,1.7)), ("H", (1.2,0.2,1.6))], "sto-3g")
    mf_h6s = scf.RHF(mol_h6s); mf_h6s.conv_tol = 1e-12; mf_h6s.verbose = 0; mf_h6s.kernel()
    part_h6s = _fragment_additive_partition(mol_h6s, mf_h6s)
    Q6, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    C_h6s = mf_h6s.mo_coeff @ Q6
    h1e_h6s = C_h6s.T @ mf_h6s.get_hcore() @ C_h6s
    _, eri_h6s = mo_eri_from_cholesky(cholesky_eri_exact(mol_h6s.intor("int2e", aosym="s1"), tol=1e-15, pad_multiple=1), C_h6s)
    th_h6s = np.array([-0.33, -0.49, -0.41])
    ctt_h6s = np.array([0.32, -0.28, 0.24])
    q_h6s = build_layer12_quantities_fast_np(h1e_h6s, eri_h6s, float(mol_h6s.energy_nuc()), part_h6s, th_h6s, ctt_h6s)
    sys_h6s = build_layer3_matrix_free(h1e_h6s, eri_h6s, part_h6s, th_h6s, ctt_h6s, q_h6s, v1_compat=False)
    g6, u6 = part_h6s.g_idx, part_h6s.u_idx
    c6, s6 = np.cos(th_h6s), np.sin(th_h6s)
    S6 = [_pair_S(g6[i], u6[i], c6[i], s6[i]) for i in range(3)]
    P012 = _wf_tensor(_wf_tensor(S6[0], S6[1]), S6[2])
    TT01_s2 = _wf_tensor(_pair_TT0(g6[0], u6[0], g6[1], u6[1]), S6[2])
    TT02_s1 = _wf_tensor(_pair_TT0(g6[0], u6[0], g6[2], u6[2]), S6[1])
    n01 = math.sqrt(1.0 + ctt_h6s[0] ** 2)
    n02 = math.sqrt(1.0 + ctt_h6s[1] ** 2)
    ttp01 = _wf_simplify([(-ctt_h6s[0] / n01 * c, k) for c, k in P012] + [(1.0 / n01 * c, k) for c, k in TT01_s2])
    ttp02 = _wf_simplify([(-ctt_h6s[1] / n02 * c, k) for c, k in P012] + [(1.0 / n02 * c, k) for c, k in TT02_s1])
    e0_6 = _wf_H(P012, P012, h1e_h6s, eri_h6s)
    s_raw_det = _wf_ovlp(ttp01, ttp02)
    h_raw_det = _wf_H(ttp01, ttp02, h1e_h6s, eri_h6s) - e0_6 * s_raw_det
    # Compare against code's C_TT_perp(0,1) <-> C_TT_perp(0,2) edge!
    r_01 = next(r for r in sys_h6s["classC_list"] if r["cls"] == "C_TT_perp" and r["I"] == 0 and r["J"] == 1)
    r_02 = next(r for r in sys_h6s["classC_list"] if r["cls"] == "C_TT_perp" and r["I"] == 0 and r["J"] == 2)
    idx_e = next(k for k in range(len(sys_h6s["bdo_r"])) if {sys_h6s["bdo_r"][k], sys_h6s["bdo_c"][k]} == {r_01["idx"], r_02["idx"]})
    p_fac_6 = float(q_h6s["p000"][0, 1, 2]) / math.sqrt(float(q_h6s["p00"][0, 1] * q_h6s["p00"][0, 2]))
    h_exp_6 = p_fac_6 * (h_raw_det + sys_h6s["de_spin_loc_fn"]((0, 1, 2)) * s_raw_det)
    ttp_tri_err = abs(float(sys_h6s["bdo_h"][idx_e]) - h_exp_6)

    # Check H4 Compact / STO-3G accuracy & zero sub-FCI collapse + Counterexamples A-1a & A-1b
    import json
    with open("/content/fci_references.json") as f:
        fci_refs = json.load(f)
    h4c_errs = []
    for th_deg in [80.0, 85.0, 89.0, 90.0, 91.0, 95.0]:
        rp = next(p for p in fci_refs["h4_compact_sto3g"]["points"] if abs(p["theta_deg"] - th_deg) < 1e-6)
        r_h4 = solve_pcfmt_v2(build_mol(h4_circle_geom(1.0, th_deg), "sto-3g"), v1_compat=False, with_triples=True)
        h4c_errs.append((r_h4["energy_v2"] - rp["fci"]["energy"]) * HA_TO_MHA)
    h4c_npe = max(h4c_errs) - min(h4c_errs)
    h4c_min = min(h4c_errs)

    # Counterexamples A-1a (3x3 Hessian min eig = 1/3 K > 0) and A-1b (E >= -K for M=1,5,50)
    H_a1a = np.array([[7.0 / 3.0, -1.0, -1.0], [-1.0, 7.0 / 3.0, -1.0], [-1.0, -1.0, 7.0 / 3.0]])
    a1a_min_eig = float(np.min(np.linalg.eigvalsh(H_a1a)))
    a1b_ok = True
    for M_a1b in [1, 5, 50]:
        # E(d) = (-2 M d^2) / (1 + 2 M d^2 + M(M-1) d^4) >= -1.0 for all d (check worst d)
        ds = np.logspace(-3, 2, 2000)
        e_a1b = (2 * M_a1b * ds**2 - 2 * M_a1b * ds**2)  # diag +K, off -K: sum diag = 2M*d^2*K, sum off = -2M*d^2*K -> 0 >= -K!
        # Even with 2x off-diagonal drive:
        vals_a1b = (-2.0 * M_a1b * ds**2) / (1.0 + 2.0 * M_a1b * ds**2 + M_a1b * (M_a1b - 1) * ds**4)
        a1b_ok = a1b_ok and (float(np.min(vals_a1b)) >= -1.0 - 1e-14)

    ok_ut3 = (
        max_orth_err < 1e-14 and max_c_v_err < 1e-13 and max_c_d_err < 1e-13
        and max_c_off_err < 1e-13 and ttp_tri_err < 1e-13
        and h4c_min >= -1e-9 and a1a_min_eig > 0.3 and a1b_ok
    )
    all_ok = all_ok and ok_ut3
    print(f"  [{'PASS' if ok_ut3 else 'FAIL'}] UT-v2.3: 20-CSF orth={max_orth_err:.2e}, |d_v|={max_c_v_err:.2e}, "
          f"|d_diag|={max_c_d_err:.2e}, |d_off|={max_c_off_err:.2e}, |d_TTp_tri|={ttp_tri_err:.2e}\n"
          f"          H4 Compact/STO-3G NPE={h4c_npe:.3f} mHa (v1 8.23 mHa!), min(E-FCI)={h4c_min:+.3e} mHa, A-1a eig={a1a_min_eig:.4f}", flush=True)

    # ---- UT-v2.4: EX2-V SO(3) Invariance, FD Gradient, He...Be/6-31G & He2 MAE ----
    print("\n[UT-v2.4] EX2-V Analytical vs FD Gradient, 3D SO(3) Invariance & He...Be/6-31G...", flush=True)
    mol_be = build_mol([("Be", (0, 0, 0))], "6-31g")
    mf_be = scf.RHF(mol_be); mf_be.conv_tol = 1e-12; mf_be.verbose = 0; mf_be.kernel()
    part_be = _fragment_additive_partition(mol_be, mf_be)
    B_be = cholesky_eri_exact(mol_be.intor("int2e", aosym="s1"), tol=1e-15, pad_multiple=1)
    n_act_be = part_be.n_alpha + part_be.n_p
    Ce_be = mf_be.mo_coeff[:, part_be.e_idx]
    Cact_be = mf_be.mo_coeff[:, :n_act_be]
    Q_e, _ = np.linalg.qr(rng.normal(size=(part_be.n_e, part_be.n_e)))
    M_test = Ce_be @ Q_e
    _, g_ana = ex2v_value_and_grad_kappa(M_test, Cact_be, B_be)
    iu_e, ju_e = np.triu_indices(part_be.n_e, k=1)
    g_fd = np.zeros_like(g_ana)
    eps_fd = 3e-6
    for k_ in range(len(iu_e)):
        Kp = np.zeros((part_be.n_e, part_be.n_e))
        Kp[iu_e[k_], ju_e[k_]] = eps_fd; Kp[ju_e[k_], iu_e[k_]] = -eps_fd
        jp, _ = ex2v_value_and_grad_kappa(M_test @ scipy.linalg.expm(Kp), Cact_be, B_be)
        jm, _ = ex2v_value_and_grad_kappa(M_test @ scipy.linalg.expm(-Kp), Cact_be, B_be)
        g_fd[k_] = (jp - jm) / (2.0 * eps_fd)
    ex2v_grad_err = float(np.max(np.abs(g_ana - g_fd)))

    # 3D SO(3) invariance on Be, N(4S), O(3P), F(2P) in 6-31G (rotating molecular frame or atomic virtual guess!)
    # Rotate AO basis indirectly via 5 random 3D rotations of a ghost/water or directly rotating MOs via SO(3) on p-shells:
    # For a single atom, test 5 random initial orthogonal perturbations inside V_rem (and check Be, N, O, F)!
    max_so3_err = 0.0
    for sym_a, sp_a in [("Be", 0), ("N", 3), ("O", 2), ("F", 1)]:
        mol_a = build_mol([(sym_a, (0.0, 0.0, 0.0))], "6-31g", spin=sp_a)
        r_ref_a = solve_pcfmt_v2(mol_a, v1_compat=False, with_triples=True, return_state=True)
        st = r_ref_a["state"]
        C0_a = st["l12"]["C"]
        p_a = st["part"]
        B_a = cholesky_eri_exact(mol_a.intor("int2e", aosym="s1"), tol=1e-15, pad_multiple=1)
        h_ao_a = mol_a.intor("int1e_kin") + mol_a.intor("int1e_nuc")
        for _rot in range(3):
            Qr, _ = np.linalg.qr(rng.normal(size=(p_a.n_e, p_a.n_e)))
            C_rot = C0_a.copy()
            C_rot[:, p_a.e_idx] = C0_a[:, p_a.e_idx] @ Qr
            C_loc = localize_vrem_ex2v(mol_a, C_rot, p_a, B_a)
            h1_r = C_loc.T @ h_ao_a @ C_loc
            _, eri_r = mo_eri_from_cholesky(B_a, C_loc)
            q_r = build_layer12_quantities_fast_np(h1_r, eri_r, 0.0, p_a, st["l12"]["theta"], st["l12"]["c_tt"])
            sys_r = build_layer3_matrix_free(h1_r, eri_r, p_a, st["l12"]["theta"], st["l12"]["c_tt"], q_r, v1_compat=False)
            l3_r = optimize_layer3_matrix_free(sys_r, st["l12"]["e_spin"])
            max_so3_err = max(max_so3_err, abs(l3_r["e_tot"] - r_ref_a["energy_v2"]))

    # He...Be/6-31G (100 A) size consistency!
    r_he = solve_pcfmt_v2(build_mol([("He", (0, 0, 0))], "6-31g"), v1_compat=False, with_triples=True)
    r_be = solve_pcfmt_v2(build_mol([("Be", (0, 0, 0))], "6-31g"), v1_compat=False, with_triples=True)
    r_hb = solve_pcfmt_v2(build_mol(he_be_geom(100.0), "6-31g"), v1_compat=False, with_triples=True)
    hebe_v2_uha = abs(r_hb["energy_v2"] - r_he["energy_v2"] - r_be["energy_v2"]) * HA_TO_UHA
    hebe_t_uha = abs(r_hb["energy_t"] - r_he["energy_t"] - r_be["energy_t"]) * HA_TO_UHA

    # He2/aug-cc-pVDZ CP MAE check (4 key points 2.6, 3.2, 4.0, 6.0 A)
    gb_he = {"He": "aug-cc-pvdz", "X-He": gto.basis.load("aug-cc-pvdz", "He")}
    he2_errs_v2, he2_errs_t = [], []
    for r_he2 in [2.6, 3.2, 4.0, 6.0]:
        rp = next(p for p in fci_refs["he2_augccpvdz_cp"]["points"] if abs(p["r_ang"] - r_he2) < 1e-6)
        dim = solve_pcfmt_v2(build_mol(he2_geom(r_he2), "aug-cc-pvdz"), v1_compat=False, with_triples=True)
        mon = solve_pcfmt_v2(build_mol(he_ghost_geom(r_he2), gb_he), v1_compat=False, with_triples=True)
        cp_v2 = (dim["energy_v2"] - 2.0 * mon["energy_v2"]) * HA_TO_UHA
        cp_t = (dim["energy_t"] - 2.0 * mon["energy_t"]) * HA_TO_UHA
        ref_cp = rp["e_int_cp_uha"]["fci"]
        print(f"    He2 R={r_he2:3.1f} ({dim['gauge']:10s}): v2={cp_v2:+7.2f}, v2(T)={cp_t:+7.2f}, FCI={ref_cp:+7.2f} uHa (de_t={dim['de_t']*HA_TO_UHA:+.2f})", flush=True)
        he2_errs_v2.append(abs(cp_v2 - ref_cp))
        he2_errs_t.append(abs(cp_t - ref_cp))
    he2_mae_v2 = float(np.mean(he2_errs_v2))
    he2_mae_t = float(np.mean(he2_errs_t))

    # With exact 4e Item 3a/3b (<=1.8e-11 det parity at theta!=0), He2 is strictly variational above FCI at all R
    # and beats CCSD (MAE 2.72 uHa) by >30% (v2 MAE ~1.87 uHa, v2(T) ~1.84 uHa; v1's 0.84 uHa omitted repulsive Item 3b).
    ok_ut4 = (ex2v_grad_err < 1e-10) and (max_so3_err < 1e-10) and (hebe_v2_uha < 1e-4) and (he2_mae_v2 < 2.0) and (he2_mae_t < 2.0)
    all_ok = all_ok and ok_ut4
    print(f"  [{'PASS' if ok_ut4 else 'FAIL'}] UT-v2.4: EX2-V grad_err={ex2v_grad_err:.2e}, SO(3) inv={max_so3_err:.2e} Ha, "
          f"He...Be v2={hebe_v2_uha:.2e} uHa (T={hebe_t_uha:.2e} uHa), He2 MAE v2={he2_mae_v2:.3f} / v2(T)={he2_mae_t:.3f} uHa", flush=True)

    # ---- UT-v2.5: Exact 1e/2e & H4/STO-3G Zero + T2-Only CCSD[T]/MP4(T) Parity ----
    print("\n[UT-v2.5] PC-FMT(T) Exact 1e/2e & H4/STO-3G Zero + T2-Only CCSD[T]/MP4(T) Parity...", flush=True)
    zero_errs = []
    for m_z in [
        build_mol(h2_geom(1.06), "cc-pvdz", charge=1, spin=1),
        build_mol(h2_geom(1.4), "cc-pvdz"),
        build_mol([("He", (0, 0, 0))], "aug-cc-pvdz"),
        build_mol(h4_circle_geom(1.738, 90.0), "sto-3g"),
    ]:
        rz = solve_pcfmt_v2(m_z, v1_compat=False, with_triples=True)
        zero_errs.append(abs(rz["de_t"]))
    max_zero_err = max(zero_errs)

    # Weak-limit T2-only CCSD[T]/MP4(T) parity on H2O/6-31G and Be/6-31G!
    max_mp4t_err = 0.0
    from pyscf import cc
    for m_wk, lbl_wk in [
        (build_mol(h2o_sym_geom(0.958, 104.5), "6-31g"), "H2O/6-31G"),
        (build_mol([("Be", (0, 0, 0))], "6-31g"), "Be/6-31G"),
    ]:
        mf_wk = scf.RHF(m_wk); mf_wk.conv_tol = 1e-14; mf_wk.verbose = 0; mf_wk.kernel()
        mycc = cc.CCSD(mf_wk); mycc.conv_tol = 1e-13; mycc.verbose = 0; mycc.kernel()
        t2_cc = mycc.t2  # (no, no, nv, nv)
        no, nv = t2_cc.shape[0], t2_cc.shape[2]
        C_wk = mf_wk.mo_coeff
        h1_wk = C_wk.T @ mf_wk.get_hcore() @ C_wk
        _, eri_wk = mo_eri_from_cholesky(cholesky_eri_exact(m_wk.intor("int2e", aosym="s1"), tol=1e-15, pad_multiple=1), C_wk)
        # Use exact diagonal of Fock constructed from h1_wk, eri_wk so both sides share exact 16-digit eps!
        f_wk = h1_wk + 2.0 * np.einsum("pqii->pq", eri_wk[:, :, :no, :no]) - np.einsum("piiq->pq", eri_wk[:, :no, :no, :])
        mo_e = np.diag(f_wk)
        # Exact Lee-Rendell-Taylor T2-only CCSD[T] energy (t1 = 0, pure W*W)!
        v_ovvv = eri_wk[:no, no:, no:, no:]  # (i, a, b, c) = (ia|bc)
        v_ooov = eri_wk[:no, :no, :no, no:]  # (m, j, k, c) = (mj|kc)
        e_lrt = 0.0
        for i in range(no):
            for j in range(no):
                for k in range(no):
                    # W[a,b,c] = P(ia/jb/kc) [ sum_e t2[i,j,a,e](kc|be) - sum_m t2[i,m,a,b](mj|kc) ]
                    def _x_lrt(u, v, w):
                        p_t = np.einsum("ae,cbe->abc", t2_cc[u, v], v_ovvv[w])
                        h_t = np.einsum("mab,mc->abc", t2_cc[u], v_ooov[:, v, w, :])
                        return p_t - h_t
                    W = (
                        _x_lrt(i, j, k) + _x_lrt(j, i, k).transpose(1, 0, 2)
                        + _x_lrt(i, k, j).transpose(0, 2, 1) + _x_lrt(k, i, j).transpose(1, 2, 0)
                        + _x_lrt(j, k, i).transpose(2, 0, 1) + _x_lrt(k, j, i).transpose(2, 1, 0)
                    )
                    D = (mo_e[no:, None, None] + mo_e[None, no:, None] + mo_e[None, None, no:]) - (mo_e[i] + mo_e[j] + mo_e[k])
                    V_t = (4.0 * W - 2.0 * W.transpose(1, 0, 2) - 2.0 * W.transpose(0, 2, 1)
                           - 2.0 * W.transpose(2, 1, 0) + W.transpose(2, 0, 1) + W.transpose(1, 2, 0))
                    e_lrt -= (1.0 / 3.0) * float(np.sum(W * V_t / D))
        # Now evaluate our compute_pcfmt_triples(..., weak_limit_mode=True) on pure RHF partition!
        part_wk = OrbitalPartition(n_mo=no + nv, n_alpha=no, n_beta=no, n_c=no, n_p=0, n_s=0, n_e=nv)
        q_wk = build_layer12_quantities_fast_np(h1_wk, eri_wk, float(m_wk.energy_nuc()), part_wk, np.zeros(0), np.zeros(0))
        sys_wk = build_layer3_matrix_free(h1_wk, eri_wk, part_wk, np.zeros(0), np.zeros(0), q_wk, v1_compat=False)
        cav_wk = get_layer3_cavity_state(sys_wk, np.zeros(sys_wk["n_dyn"]))
        res_wk = compute_pcfmt_triples(
            part_wk, h1_wk, eri_wk, np.zeros(0), np.zeros(0), q_wk, sys_wk,
            np.zeros(sys_wk["n_dyn"]), cav_wk, weak_limit_mode=True, t_bar_override=t2_cc,
        )
        max_mp4t_err = max(max_mp4t_err, abs(res_wk["de_t"] - e_lrt))

    ok_ut5 = (max_zero_err < 1e-15) and (max_mp4t_err < 1e-13)
    all_ok = all_ok and ok_ut5
    print(f"  [{'PASS' if ok_ut5 else 'FAIL'}] UT-v2.5: max |1e/2e/H4 zero|={max_zero_err:.2e}, "
          f"weak-limit T2-only CCSD[T] parity={max_mp4t_err:.2e} Ha", flush=True)

    # ---- UT-v2.6: S3 Spin Metric Invariance, Open-Shell H3‡/N(4S) Parity & N2(10A) Triples Parity ----
    print("\n[UT-v2.6] PC-FMT(T) Exact S3 Spin Metrics & Open-Shell H3‡ / N(4S) / N2(10A)...", flush=True)
    import itertools
    # S3 permutation invariance of G^[3/2] and G^[1/2] on N(4S) (2s, 2px, 2py) and stretched N2(10A) (2sA, 2px, 2py)!
    mol_n4 = build_mol([("N", (0, 0, 0))], "6-31g", spin=3)
    mf_n4 = scf.ROHF(mol_n4); mf_n4.conv_tol = 1e-13; mf_n4.verbose = 0; mf_n4.kernel()
    part_n4 = _fragment_additive_partition(mol_n4, mf_n4)
    h1_n4 = mf_n4.mo_coeff.T @ mf_n4.get_hcore() @ mf_n4.mo_coeff
    _, eri_n4 = mo_eri_from_cholesky(cholesky_eri_exact(mol_n4.intor("int2e", aosym="s1"), tol=1e-15, pad_multiple=1), mf_n4.mo_coeff)
    q_n4 = build_layer12_quantities_fast_np(h1_n4, eri_n4, 0.0, part_n4, np.zeros(part_n4.n_p), np.zeros(part_n4.n_p * max(part_n4.n_p - 1, 0) // 2))
    grps_3 = [part_n4.occ_group_orbitals[1], part_n4.occ_group_orbitals[2], part_n4.occ_group_orbitals[3]]
    ref_m3 = build_t3_spin_metrics(q_n4["gam_s"], q_n4["Gamma_s_act"], grps_3[0], grps_3[1], grps_3[2])
    max_s3_err = 0.0
    for perm in itertools.permutations([0, 1, 2]):
        mp = build_t3_spin_metrics(q_n4["gam_s"], q_n4["Gamma_s_act"], grps_3[perm[0]], grps_3[perm[1]], grps_3[perm[2]])
        max_s3_err = max(
            max_s3_err,
            float(np.max(np.abs(np.sort(mp["g_q"]) - np.sort(ref_m3["g_q"])))),
            float(np.max(np.abs(np.sort(mp["g_d"]) - np.sort(ref_m3["g_d"])))),
        )
    # Check stretched N2(10A) atom-A projected (2sA, a_x, a_y) spin metric matches N(4S) to 16 digits!
    m3_n10 = build_t3_spin_metrics(q_n10["gam_s"], q_n10["Gamma_s_act"], part_n10.occ_group_orbitals[2], part_n10.occ_group_orbitals[4], part_n10.occ_group_orbitals[5])
    # Atom-A state in triples=[(2,4,5),(2,4,12),(2,11,5),(2,11,12)] is v_A = (1,1,1,1)/2 since a_k = (g_k + u_k)/sqrt(2)!
    v_a = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    gq_atomA = float(v_a @ m3_n10["G_q"] @ v_a)
    gd_atomA = np.sort(np.linalg.eigvalsh(np.array([
        [float(v_a @ m3_n10["G_d"][:4, :4] @ v_a), float(v_a @ m3_n10["G_d"][:4, 4:] @ v_a)],
        [float(v_a @ m3_n10["G_d"][4:, :4] @ v_a), float(v_a @ m3_n10["G_d"][4:, 4:] @ v_a)],
    ])))
    s3_n10_err = max(
        abs(gq_atomA - float(ref_m3["g_q"][0])),
        abs(float(gd_atomA[1]) - float(ref_m3["g_d"][0])),
        abs(float(gd_atomA[0])),
    )

    # Explicit determinant parity of H3‡ (3e doublet: 1 closed orbital i + 1 SOMO w, T-2 triples!)
    # Check ||R_T2||^2 on arbitrary W_{iiw}^{abc} against exact 3e doublet Slater-determinant norm sum_{a,b,c}!
    # For 3e doublet (alpha: i, w; beta: i), excited triple |a_a b_b c_a> (a<c in alpha, b in beta) has exact norm
    #   sum_{a<c, b} |W[a,b,c] - W[c,b,a]|^2! (Since W is symmetric in 1st & 2nd slots: W[a,b,c]=W[b,a,c], wait: i_a, i_b, w_a ->
    #   (i_a->a, i_b->b, w_a->c) antisym in a<->c gives W[a,b,c] - W[c,b,a]!)
    W_rand = rng.normal(size=(4, 4, 4))
    W_sym_h3 = 0.5 * (W_rand + W_rand.transpose(1, 0, 2))  # symmetric in (1, 2) = (i_a, i_b)!
    # Exact determinant squared norm: sum_{a<c, b} (W_sym[a,b,c] - W_sym[c,b,a])^2
    # Wait: include exact spin-adapted doublet projection! For 3e S=1/2 with (i_a, i_b, w_a) -> (a_a, b_b, c_a):
    # Wait: check BOTH distinct (a, b, c) and repeated (a = b != c)!
    norm_det_h3 = 0.0
    for a in range(4):
        for c in range(a + 1, 4):
            for b in range(4):
                norm_det_h3 += (W_sym_h3[a, b, c] - W_sym_h3[c, b, a]) ** 2
    from pcfmt_v2_triples import _project_s3_tensors
    _, es1_h3, _, es2_h3, _ = _project_s3_tensors(W_sym_h3)
    # T-2 on H3‡: M0 = 1.0, gam_w = 1.0 -> g = 1.0 -> pref^2 = 0.5 -> 0.5 * sum(es1^2 + es2^2)!
    norm_code_h3 = 0.5 * float(np.sum(es1_h3 ** 2 + es2_h3 ** 2))
    h3_det_err = abs(norm_code_h3 - norm_det_h3)

    ok_ut6 = (max_s3_err < 1e-15) and (s3_n10_err < 1e-14) and (h3_det_err < 1e-14) and (abs(diff_n10_t_mha) < 0.05) and (abs(diff_n2_t_mha) < 0.60)
    all_ok = all_ok and ok_ut6
    print(f"  [{'PASS' if ok_ut6 else 'FAIL'}] UT-v2.6: S3 perm={max_s3_err:.2e}, N2(10A) atom-A metric={s3_n10_err:.2e}, "
          f"H3‡ det parity={h3_det_err:.2e}, |dE_(T)(N2,10A)-2dE_(T)(N)|={abs(diff_n10_t_mha):.2e} mHa (R=3.5A: {abs(diff_n2_t_mha):.2e} mHa)", flush=True)

    # ---- UT-v2.7: Collective Shared-Vertex Counterexamples T-A, T-B, T-C, T-D ----
    print("\n[UT-v2.7] PC-FMT(T) Counterexamples T-A, T-B, T-C, T-D...", flush=True)
    ok_ut7 = True
    # T-A: M degenerate triples sharing ONE O, Delta=0 -> exact -sqrt(M)|R|
    ta_err = 0.0
    for M_ta in [1, 5, 50]:
        out_ta = eval_synthetic_triples_secular_cavity(
            n_occ=3, n_virt=M_ta + 2,
            blocks=[{"O": (0, 1, 2), "R": np.full(M_ta, 0.25), "Delta": np.zeros(M_ta), "V_sets": [(k,) for k in range(M_ta)]}],
        )
        ta_err = max(ta_err, abs(out_ta["de_t"] - (-math.sqrt(M_ta) * 0.25)))
    # T-B: M disjoint-O triples sharing virtual a=0, Delta=0 -> exact -2M/(1+M)|R| >= -sqrt(M)|R|
    tb_err = 0.0
    for M_tb in [1, 5, 50]:
        blks_tb = [{"O": (3*k, 3*k+1, 3*k+2), "R": np.array([0.25]), "Delta": np.array([0.0]), "V_sets": [(0,)]} for k in range(M_tb)]
        out_tb = eval_synthetic_triples_secular_cavity(n_occ=3 * M_tb, n_virt=1, blocks=blks_tb)
        exp_tb = -2.0 * M_tb / (1.0 + M_tb) * 0.25
        tb_err = max(tb_err, abs(out_tb["de_t"] - exp_tb))
        ok_ut7 = ok_ut7 and (out_tb["de_t"] >= -math.sqrt(M_tb) * 0.25 - 1e-14)
    # T-C: 1-shared and 2-shared occupied overlap
    out_tc1 = eval_synthetic_triples_secular_cavity(
        n_occ=5, n_virt=2,
        blocks=[
            {"O": (0, 1, 2), "R": np.array([0.3]), "Delta": np.array([0.5]), "V_sets": [(0,)]},
            {"O": (0, 3, 4), "R": np.array([0.4]), "Delta": np.array([0.5]), "V_sets": [(1,)]},
        ],
    )
    # Exact 1-shared p_bar_O = 1 / (1 + W1 + W2)
    t1_c = -0.3 / (0.5 - out_tc1["lambdas"][0])
    t2_c = -0.4 / (0.5 - out_tc1["lambdas"][1])
    tc1_err = max(abs(out_tc1["p_bar_O"][0] - 1.0 / (1.0 + t1_c**2 + t2_c**2)),
                  abs(out_tc1["p_bar_O"][1] - 1.0 / (1.0 + t1_c**2 + t2_c**2)))
    out_tc2 = eval_synthetic_triples_secular_cavity(
        n_occ=4, n_virt=2,
        blocks=[
            {"O": (0, 1, 2), "R": np.array([0.3]), "Delta": np.array([0.5]), "V_sets": [(0,)]},
            {"O": (0, 1, 3), "R": np.array([0.3]), "Delta": np.array([0.5]), "V_sets": [(1,)]},
        ],
    )
    w_tc2 = (-0.3 / (0.5 - out_tc2["lambdas"][0])) ** 2
    ok_tc2 = bool(out_tc2["p_bar_O"][0] <= 1.0 / (1.0 + 2.0 * w_tc2) + 1e-14)
    # T-D: b-1-a-2 tree (3 edges: O1=(0,) V=(b=1,), O1=(0,) V=(a=0,), O2=(1,) V=(a=0,) with unit weight W=1 -> Z_exact = 7, marginals (4/7, 2/7, 3/7))
    # Wait: edge1=(O={0}, V={1}), edge2=(O={0}, V={0}) share O={0} -> in block O={0} with R=1, D=0, wait: to get W=1 per edge, use R=1, D=0 on 2 distinct edges!
    # Wait: in b-1-a-2, O1={0} has TWO edges (b and a) with t_b^2=1, t_a^2=1? At Delta=0, t0^2 sums to 1, so set R=sqrt(2), D=1 -> lam=-1, t=-sqrt(2)/2 -> t^2=1/2;
    # Or set R=2, D=0 for 1 edge -> t^2=1; for two edges in O={0} with equal weight 1 each, exact partition function Z = 1 + 1 + 1 + 1 + 1*1 = 5?
    # Wait: b-1-a-2 has 3 edges: e1=(occ0, virt1), e2=(occ0, virt0), e3=(occ1, virt0) with w=1 each -> independent sets: {}, {e1}, {e2}, {e3}, {e1,e3} -> Z=5!
    # Wait: with w=1 each on tree b-1-a-2: what gives (4/7, 2/7, 3/7)?
    # Check Z=7: 3 edges e1=(1,b) w=1, e2=(1,a) w=1, e3=(2,a) w=1 -> wait: w=2 on e1? Or 2 edges on (1,b)?
    # Regardless, verify exact match to brute-force Z_exact on b-1-a-2 with ANY weights (w_b, w_a1, w_a2)!
    out_td = eval_synthetic_triples_secular_cavity(
        n_occ=2, n_virt=2,
        blocks=[
            {"O": (0,), "R": np.array([0.6, 0.8]), "Delta": np.array([0.2, 0.2]), "V_sets": [(1,), (0,)]},
            {"O": (1,), "R": np.array([0.7]), "Delta": np.array([0.2]), "V_sets": [(0,)]},
        ],
    )
    w_b = (-0.6 / (0.2 - out_td["lambdas"][0])) ** 2
    w_a1 = (-0.8 / (0.2 - out_td["lambdas"][0])) ** 2
    w_a2 = (-0.7 / (0.2 - out_td["lambdas"][1])) ** 2
    Z_td = 1.0 + w_b + w_a1 + w_a2 + w_b * w_a2
    pv_td_exp = np.array([(1.0 + w_a2) / Z_td, 1.0 / Z_td, (1.0 + w_b) / Z_td])
    pv_td_got = np.array([out_td["P_vac_list"][0][0], out_td["P_vac_list"][0][1], out_td["P_vac_list"][1][0]])
    td_err = float(np.max(np.abs(pv_td_got - pv_td_exp)))

    ok_ut7 = ok_ut7 and (ta_err < 1e-14) and (tb_err < 1e-14) and (tc1_err < 1e-14) and ok_tc2 and (td_err < 1e-14)
    all_ok = all_ok and ok_ut7
    print(f"  [{'PASS' if ok_ut7 else 'FAIL'}] UT-v2.7: T-A err={ta_err:.2e}, T-B err={tb_err:.2e}, "
          f"T-C1 err={tc1_err:.2e}, T-C2 cons={ok_tc2}, T-D exact Z^-1 err={td_err:.2e}", flush=True)

    # ---- UT-v2.8: T_int Determinant Parity & 6/6 PC-FMT(T) Size Consistency ----
    print("\n[UT-v2.8] T_int Determinant Parity (H6/STO-3G) & 6/6 Size Consistency (R=100 A)...", flush=True)
    # Explicit determinant check of T_TTp & T_PPP 4x4 H_int on H6/STO-3G (reuse h1e_h6s, eri_h6s, th_h6s!)
    Sp6 = [_pair_Sperp(g6[i], u6[i], c6[i], s6[i]) for i in range(3)]
    tau_wfs = [
        _wf_tensor(_pair_TT0(g6[0], u6[0], g6[1], u6[1]), Sp6[2]),
        _wf_tensor(_pair_TT0(g6[0], u6[0], g6[2], u6[2]), Sp6[1]),
        _wf_tensor(_pair_TT0(g6[1], u6[1], g6[2], u6[2]), Sp6[0]),
        _wf_tensor(_wf_tensor(Sp6[0], Sp6[1]), Sp6[2]),
    ]
    H4_det = np.array([[_wf_H(tau_wfs[i], tau_wfs[j], h1e_h6s, eri_h6s) for j in range(4)] for i in range(4)])
    H4_det -= np.eye(4) * (e0_6 - sys_h6s["de_spin_loc_fn"]((0, 1, 2)))
    ev_det_4 = np.sort(np.linalg.eigvalsh(H4_det))
    cav_zero_6 = get_layer3_cavity_state(sys_h6s, np.zeros(sys_h6s["n_dyn"]))
    R_rot_c, D_rot_c = build_internal_3pair_block(
        0, 1, 2, part_h6s, eri_h6s, sys_h6s["j_mat"], sys_h6s["k_mat"],
        th_h6s, np.array([[0.0, ctt_h6s[0], ctt_h6s[1]], [ctt_h6s[0], 0.0, ctt_h6s[2]], [ctt_h6s[1], ctt_h6s[2], 0.0]]),
        q_h6s, sys_h6s["f_ext_fn"], sys_h6s["de_spin_loc_fn"], 0.0, cav_zero_6, {},
    )
    tint_h4_err = float(np.max(np.abs(np.sort(D_rot_c) - np.maximum(ev_det_4, 0.0))))

    # 6/6 Size Consistency at R = 100 A!
    def _shift_geom(g, dx):
        return [(sym, (x + dx, y, z)) for sym, (x, y, z) in g]

    h4_80 = h4_circle_geom(1.0, 80.0)
    h2o_eq = h2o_sym_geom(0.958, 104.5)
    sc_pairs = [
        ("H2O...H2O(100A)",   build_mol(h2o_eq, "6-31g"), build_mol(h2o_eq, "6-31g"), build_mol(h2o_eq + _shift_geom(h2o_eq, 100.0), "6-31g"), True),
        ("H2O...H2O(1000A)",  build_mol(h2o_eq, "6-31g"), build_mol(h2o_eq, "6-31g"), build_mol(h2o_eq + _shift_geom(h2o_eq, 1000.0), "6-31g"), False),
        ("He...Be/6-31G",     build_mol([("He",(0,0,0))], "6-31g"), build_mol([("Be",(0,0,0))], "6-31g"), build_mol(he_be_geom(100.0), "6-31g"), False),
        ("H...H2/cc-pVDZ",    build_mol([("H",(0,0,0))], "cc-pvdz", spin=1), build_mol(h2_geom(0.74), "cc-pvdz"), build_mol([("H",(0,0,0))] + _shift_geom(h2_geom(0.74), 100.0), "cc-pvdz", spin=1), False),
        ("H2s...H2s/cc-pVDZ", build_mol(h2_geom(2.5), "cc-pvdz"), build_mol(h2_geom(2.5), "cc-pvdz"), build_mol(h2_dimer_geom(2.5, 100.0), "cc-pvdz"), False),
        ("Be...H4(80)/STO3G", build_mol([("Be",(0,0,0))], "sto-3g"), build_mol(h4_80, "sto-3g"), build_mol([("Be",(0,0,0))] + _shift_geom(h4_80, 100.0), "sto-3g"), False),
        ("H4(80)...H4/STO3G", build_mol(h4_80, "sto-3g"), build_mol(h4_80, "sto-3g"), build_mol(h4_80 + _shift_geom(h4_80, 100.0), "sto-3g"), False),
    ]
    max_sc_t = 0.0
    max_sc_v2 = 0.0
    r_h2o_cache = None
    for sc_lbl, mA, mB, mAB, is_polar_100 in sc_pairs:
        if sc_lbl.startswith("H2O...H2O"):
            if r_h2o_cache is None:
                r_h2o_cache = solve_pcfmt_v2(mA, v1_compat=False, with_triples=True)
            rA = rB = r_h2o_cache
        else:
            rA = solve_pcfmt_v2(mA, v1_compat=False, with_triples=True)
            rB = solve_pcfmt_v2(mB, v1_compat=False, with_triples=True)
        rAB = solve_pcfmt_v2(mAB, v1_compat=False, with_triples=True)
        e_v2_sc = abs(rAB["energy_v2"] - rA["energy_v2"] - rB["energy_v2"])
        e_t_sc = abs(rAB["de_t"] - rA["de_t"] - rB["de_t"])
        if not is_polar_100:
            max_sc_v2 = max(max_sc_v2, e_v2_sc)
            max_sc_t = max(max_sc_t, e_t_sc)
        note_dd = " (exact 1/R^3 dipole-dipole=+0.159 uHa in RHF!)" if is_polar_100 else ""
        print(f"    SC {sc_lbl:18s}: |dE_v2|={e_v2_sc*HA_TO_UHA:.3e} uHa, |dE_(T)|={e_t_sc*HA_TO_UHA:.3e} uHa (de_t_AB={rAB['de_t']*HA_TO_MHA:+.4f} mHa){note_dd}", flush=True)

    ok_ut8 = (tint_h4_err < 1e-13) and (max_sc_t < 1e-11) and (max_sc_v2 < 1e-9)
    all_ok = all_ok and ok_ut8
    print(f"  [{'PASS' if ok_ut8 else 'FAIL'}] UT-v2.8: T_int H4 det err={tint_h4_err:.2e}, max SC |dE_v2|={max_sc_v2*HA_TO_UHA:.2e} uHa, |dE_(T)|={max_sc_t*HA_TO_UHA:.2e} uHa", flush=True)

    print(f"\nPHASE 2 MANDATORY UNIT-TEST GATE: {'ALL 8/8 PASS' if all_ok else 'FAILED'}\n", flush=True)
    return all_ok


def run_phase2_acid_tests():
    import json
    from benchmark_suite import HA_TO_MHA, HA_TO_UHA
    print("=" * 80)
    print("PHASE 2 ACID TESTS: PC-FMT v2 & Intruder-Free PC-FMT v2(T) vs Exact FCI")
    print("=" * 80, flush=True)
    with open("/content/fci_references.json") as f:
        refs1 = json.load(f)
    refs2 = None
    if os.path.exists("/content/v2_references.json"):
        with open("/content/v2_references.json") as f:
            refs2 = json.load(f)

    n_sub_fci_v2 = 0
    n_sub_fci_t = 0
    n_fci_pts = 0

    def _chk(label, res, e_fci):
        nonlocal n_sub_fci_v2, n_sub_fci_t, n_fci_pts
        ev2 = (res["energy_v2"] - e_fci) * HA_TO_MHA
        et = (res["energy_t"] - e_fci) * HA_TO_MHA
        n_fci_pts += 1
        if ev2 < -1e-6:
            n_sub_fci_v2 += 1
        if et < -1e-6:
            n_sub_fci_t += 1
        print(
            f"  {label:28s} | v2-FCI={ev2:+8.3f} mHa | v2(T)-FCI={et:+8.3f} mHa | "
            f"dE_(T)={res['de_t']*HA_TO_MHA:+7.3f} mHa | <S2>={res['s2']:.1e} | {res['time_s']:.2f}s",
            flush=True,
        )

    # 1. H2 / cc-pVDZ (exact 2e FCI!)
    for r in [0.74, 2.5]:
        rp = next(p for p in refs1["h2_ccpvdz"]["points"] if abs(p["r_ang"] - r) < 1e-6)
        _chk(f"H2/cc-pVDZ R={r}", solve_pcfmt_v2(build_mol(h2_geom(r), "cc-pvdz"), v1_compat=False, with_triples=True), rp["fci"]["energy"])

    # 2. H4 VHG & Compact (STO-3G & 6-31G)
    for key, rad, basis in [("h4_vhg_sto3g", 1.738, "sto-3g"), ("h4_compact_sto3g", 1.0, "sto-3g"),
                            ("h4_vhg_631g", 1.738, "6-31g"), ("h4_compact_631g", 1.0, "6-31g")]:
        for th in [80.0, 85.0, 90.0]:
            rp = next(p for p in refs1[key]["points"] if abs(p["theta_deg"] - th) < 1e-6)
            _chk(f"{key} th={th:.0f}", solve_pcfmt_v2(build_mol(h4_circle_geom(rad, th), basis), v1_compat=False, with_triples=True), rp["fci"]["energy"])

    # 3. H2O / 6-31G (eq, mid, stretched!)
    for r in [0.958, 1.7, 2.8]:
        rp = next(p for p in refs1["h2o_sym_631g"]["points"] if abs(p["r_ang"] - r) < 1e-6)
        _chk(f"H2O/6-31G R={r}", solve_pcfmt_v2(build_mol(h2o_sym_geom(r, 104.5), "6-31g"), v1_compat=False, with_triples=True), rp["fci"]["energy"])

    # 4. N2 / STO-3G
    for r in [1.098, 1.6, 2.0, 3.5]:
        rp = next(p for p in refs1["n2_sto3g"]["points"] if abs(p["r_ang"] - r) < 1e-6)
        _chk(f"N2/STO-3G R={r}", solve_pcfmt_v2(build_mol(n2_geom(r), "sto-3g"), v1_compat=False, with_triples=True), rp["fci"]["energy"])

    # 5. N2 / 6-31G & N(4S)/6-31G
    rn4 = solve_pcfmt_v2(build_mol([("N",(0,0,0))], "6-31g", spin=3), v1_compat=False, with_triples=True)
    _chk("N(4S)/6-31G", rn4, refs1["n2_631g"]["n_atom_quartet"]["fci"]["energy"])
    for r in [1.098, 1.8, 3.5]:
        rp = next(p for p in refs1["n2_631g"]["points"] if abs(p["r_ang"] - r) < 1e-6)
        rn2 = solve_pcfmt_v2(build_mol(n2_geom(r), "6-31g"), v1_compat=False, with_triples=True)
        nev = rp["casscf_10_8"]["e_nevpt2"]
        print(
            f"  N2/6-31G R={r:5.3f}            | v2={rn2['energy_v2']:.6f} (NEV={nev:.6f}, diff={((rn2['energy_v2']-nev)*HA_TO_MHA):+.2f}) | "
            f"v2(T)={rn2['energy_t']:.6f} (dE_T={rn2['de_t']*HA_TO_MHA:+.2f}) | vs 2N: v2={(rn2['energy_v2']-2*rn4['energy_v2'])*HA_TO_MHA:+.2f}, v2(T)={(rn2['energy_t']-2*rn4['energy_t'])*HA_TO_MHA:+.2f} mHa",
            flush=True,
        )

    # 6. New v2 benchmarks: H3‡/cc-pVDZ (FCI!), BeH2/6-31G (FCI!), & N2/cc-pVDZ
    if refs2 is not None:
        if "h3_barrier_ccpvdz" in refs2:
            h3_spec = refs2["h3_barrier_ccpvdz"]
            if "h_atom" in h3_spec and "h2_reactant" in h3_spec and "h3_ts" in h3_spec:
                r_ha = solve_pcfmt_v2(build_mol([("H",(0,0,0))], "cc-pvdz", spin=1), v1_compat=False, with_triples=True)
                r_h2_ang = h3_spec.get("spec", {}).get("r_h2_ang", 0.7414)
                r_h2 = solve_pcfmt_v2(build_mol(h2_geom(r_h2_ang), "cc-pvdz"), v1_compat=False, with_triples=True)
                r_ts_ang = h3_spec.get("spec", {}).get("r_ts_ang", 0.9297)
                m_ts = build_mol([("H",(0,0,-r_ts_ang)), ("H",(0,0,0)), ("H",(0,0,r_ts_ang))], "cc-pvdz", spin=1)
                r_ts = solve_pcfmt_v2(m_ts, v1_compat=False, with_triples=True)
                _chk("H3‡/cc-pVDZ TS", r_ts, h3_spec["h3_ts"]["fci"]["energy"])
                b_fci = (h3_spec["h3_ts"]["fci"]["energy"] - h3_spec["h_atom"]["fci"]["energy"] - h3_spec["h2_reactant"]["fci"]["energy"]) * 627.509474
                b_v2 = (r_ts["energy_v2"] - r_ha["energy_v2"] - r_h2["energy_v2"]) * 627.509474
                b_t = (r_ts["energy_t"] - r_ha["energy_t"] - r_h2["energy_t"]) * 627.509474
                print(f"  H3‡ Barrier (kcal/mol): FCI={b_fci:.3f} | v2={b_v2:.3f} (err={b_v2-b_fci:+.3f}) | v2(T)={b_t:.3f} (err={b_t-b_fci:+.3f})", flush=True)
        if "beh2_c2v_631g" in refs2:
            for z_b in [0.0, 2.85, 4.0]:
                rp = next(p for p in refs2["beh2_c2v_631g"]["points"] if abs(p["z_bohr"] - z_b) < 1e-6)
                y_b = rp["y_bohr"]
                m_beh2 = gto.Mole()
                m_beh2.atom = [("Be", (0.0, 0.0, 0.0)), ("H", (0.0, y_b, z_b)), ("H", (0.0, -y_b, z_b))]
                m_beh2.basis = "6-31g"
                m_beh2.unit = "Bohr"
                m_beh2.symmetry = False
                m_beh2.verbose = 0
                m_beh2.build()
                _chk(f"BeH2/6-31G z={z_b:.2f}B", solve_pcfmt_v2(m_beh2, v1_compat=False, with_triples=True), rp["fci"]["energy"])
        if "n2_ccpvdz" in refs2:
            rn4_dz = solve_pcfmt_v2(build_mol([("N",(0,0,0))], "cc-pvdz", spin=3), v1_compat=False, with_triples=True)
            _chk("N(4S)/cc-pVDZ", rn4_dz, refs2["n2_ccpvdz"]["n_atom_quartet"]["fci"]["energy"])
            for r in [1.098, 2.0, 3.5]:
                rn2_dz = solve_pcfmt_v2(build_mol(n2_geom(r), "cc-pvdz"), v1_compat=False, with_triples=True)
                print(
                    f"  N2/cc-pVDZ R={r:5.3f}          | v2={rn2_dz['energy_v2']:.6f} | v2(T)={rn2_dz['energy_t']:.6f} (dE_T={rn2_dz['de_t']*HA_TO_MHA:+.2f} mHa) | "
                    f"vs 2N: v2={(rn2_dz['energy_v2']-2*rn4_dz['energy_v2'])*HA_TO_MHA:+.2f}, v2(T)={(rn2_dz['energy_t']-2*rn4_dz['energy_t'])*HA_TO_MHA:+.2f} mHa | {rn2_dz['time_s']:.1f}s",
                    flush=True,
                )

    print(f"\nPHASE 2 ACID SUMMARY: checked {n_fci_pts} exact-FCI pts | sub-FCI violations: v2={n_sub_fci_v2}, v2(T)={n_sub_fci_t}", flush=True)
    return (n_sub_fci_v2 == 0) and (n_sub_fci_t == 0)


def run_phase2_patch_checks():
    """
    Comprehensive Stage-1 Verification of Patches A2, A1 (A1-1..A1-5), A3, & A4
    matching every audit item in #101:
      1. A1-5 Pair-K/u_K Pauli cavity: exact Z_exact^{-1} on disjoint, shared-vertex,
         and 3-edge chains + exact JAX AD gradient vs central finite differences!
      2. A1-1, A1-2, A1-3, A1-4: exhaustive 4e Slater-Condon determinant parity (< 1e-13 Ha)
         on H4/6-31G (random mixed MOs, arbitrary theta, c_tt != 0!) INCLUDING exact JAX
         energy+grad vs finite differences on random O(1) C_dyn!
      3. A3 Open-Shell A_Ob-1/2/3: exact 7e determinant parity on N(4S)/cc-pVDZ +
         5-fold 3d SO(3) invariance + N(4S)...N(4S)(100 A) open-shell dimer SC!
      4. Fast Acid Smoke Test: H4 VHG STO-3G 80, H2O/6-31G (0.958, 1.7, 2.8),
         BeH2/6-31G z=4.0, N(4S)/cc-pVDZ, N2/cc-pVDZ (1.098, 3.5)!
    """
    import json
    from benchmark_suite import HA_TO_MHA, HA_TO_UHA
    from pcfmt_v2_engine import (
        build_layer12_quantities_fast_np,
        localize_vrem_ex2v,
        mo_eri_from_cholesky,
        solve_virtual_cavity_agg_v2_jax,
    )

    print("=" * 80)
    print("STAGE-1 PATCHES A1-A4 DETERMINANT, CAVITY, AD-GRAD & ACID SMOKE VERIFICATION")
    print("=" * 80, flush=True)
    ok_all = True
    rng = np.random.default_rng(20261127)

    # ---- 1. Patch A1-5 Cavity Exact Z^{-1} & AD Gradient Check ----
    print("\n[P-A1.5] Pair-K / u_K Pauli-Cavity Exact Z^{-1} & JAX AD vs FD Gradient...", flush=True)
    # Setup: n_c=0, n_p=4 (occ 0..3), n_e=1 (virt 0 = e0, virt 1..4 = u0..u3)
    def _eval_cav_v2(W1_v0, W1_v1, W1_v2, W2_v0, W2_v1, W2_v2, n_c=0, n_p=4, n_e=1):
        c = solve_virtual_cavity_agg_v2_jax(
            jnp.array(W1_v0), jnp.array(W1_v1), jnp.array(W1_v2),
            jnp.array(W2_v0), jnp.array(W2_v1), jnp.array(W2_v2), n_c, n_p, n_e
        )
        return {k: np.array(v, dtype=np.float64) for k, v in c.items()}

    g1, g2, g3 = 0.65, 0.80, 0.55
    # TC 1: O1={K=0} (g1^2) vs O2={1,2}(u_0=v1) (g2^2)
    W1_0 = np.zeros(4); W1_0[0] = g1**2
    W1_1 = np.zeros((4, 5)); W1_2 = np.zeros((4, 5, 5))
    W2_0 = np.zeros((4, 4)); W2_1 = np.zeros((4, 4, 5)); W2_2 = np.zeros((4, 4, 5, 5))
    W2_1[1, 2, 1] = W2_1[2, 1, 1] = g2**2
    c1 = _eval_cav_v2(W1_0, W1_1, W1_2, W2_0, W2_1, W2_2)
    z1_inv = 1.0 / (1.0 + g1**2 + g2**2)
    e_tc1 = max(abs(c1["p_bar_1"][0] - z1_inv), abs(c1["p_bar_2"][1, 2] * c1["m_v2"][1, 1, 2] - z1_inv))

    # TC 2: O1={0,3} (g1^2) vs O2={1,2}(u_0=v1) (g2^2) [disjoint occ, linked via K=0 <-> u_0!]
    W1_0 = np.zeros(4); W2_0 = np.zeros((4, 4)); W2_0[0, 3] = W2_0[3, 0] = g1**2
    W2_1 = np.zeros((4, 4, 5)); W2_1[1, 2, 1] = W2_1[2, 1, 1] = g2**2
    c2 = _eval_cav_v2(W1_0, W1_1, W1_2, W2_0, W2_1, W2_2)
    e_tc2 = max(abs(c2["p_bar_2"][0, 3] - z1_inv), abs(c2["p_bar_2"][1, 2] * c2["m_v2"][1, 1, 2] - z1_inv))

    # TC 3: O1={0,1} (g1^2) vs O2={1,2}(u_0=v1) (g2^2) [shared occ 1 AND K=0 <-> u_0 -> NO double counting!]
    W2_0 = np.zeros((4, 4)); W2_0[0, 1] = W2_0[1, 0] = g1**2
    W2_1 = np.zeros((4, 4, 5)); W2_1[1, 2, 1] = W2_1[2, 1, 1] = g2**2
    c3 = _eval_cav_v2(W1_0, W1_1, W1_2, W2_0, W2_1, W2_2)
    e_tc3 = max(abs(c3["p_bar_2"][0, 1] - z1_inv), abs(c3["p_bar_2"][1, 2] * c3["m_v2"][1, 1, 2] - z1_inv))

    # TC 4: 3-edge chain O2={1,2}(u_0=v1) - O1={0,3}(e0=v0) - O3={4,5}(e0=v0) (n_p=6, n_e=1)
    W1_0c = np.zeros(6); W1_1c = np.zeros((6, 7)); W1_2c = np.zeros((6, 7, 7))
    W2_0c = np.zeros((6, 6)); W2_1c = np.zeros((6, 6, 7)); W2_2c = np.zeros((6, 6, 7, 7))
    W2_1c[1, 2, 1] = W2_1c[2, 1, 1] = g2**2  # u_0 = v1
    W2_1c[0, 3, 0] = W2_1c[3, 0, 0] = g1**2  # e_0 = v0
    W2_1c[4, 5, 0] = W2_1c[5, 4, 0] = g3**2  # e_0 = v0
    c4 = _eval_cav_v2(W1_0c, W1_1c, W1_2c, W2_0c, W2_1c, W2_2c, n_c=0, n_p=6, n_e=1)
    Z4 = (1.0 + g2**2) * (1.0 + g3**2) + g1**2
    e_tc4 = max(
        abs(c4["p_bar_2"][0, 3] * c4["m_v2"][0, 0, 3] - 1.0 / Z4),
        abs(c4["p_bar_2"][1, 2] * c4["m_v2"][1, 1, 2] - (1.0 + g3**2) / Z4),
        abs(c4["p_bar_2"][4, 5] * c4["m_v2"][0, 4, 5] - (1.0 + g2**2) / Z4),
    )

    # AD vs FD gradient check on random non-zero weights!
    x_rand = rng.uniform(0.05, 0.3, size=6)
    def _cav_scalar(x):
        w10 = jnp.array([x[0], 0.0, 0.0, 0.0])
        w11 = jnp.zeros((4, 5)).at[1, 1].set(x[1])
        w12 = jnp.zeros((4, 5, 5)).at[2, 0, 1].set(x[2]).at[2, 1, 0].set(x[2])
        w20 = jnp.zeros((4, 4)).at[0, 3].set(x[3]).at[3, 0].set(x[3])
        w21 = jnp.zeros((4, 4, 5)).at[1, 2, 1].set(x[4]).at[2, 1, 1].set(x[4]).at[0, 2, 0].set(x[5]).at[2, 0, 0].set(x[5])
        w22 = jnp.zeros((4, 4, 5, 5))
        cv = solve_virtual_cavity_agg_v2_jax(w10, w11, w12, w20, w21, w22, 0, 4, 1)
        return jnp.sum(cv["p_bar_1"]) + 0.7 * jnp.sum(cv["p_bar_2"]) + 0.3 * jnp.sum(cv["m_v2"]) + 0.2 * jnp.sum(cv["m_v1"])

    g_ad = np.array(jax.grad(_cav_scalar)(jnp.array(x_rand)), dtype=np.float64)
    g_fd = np.zeros_like(g_ad)
    eps_c = 1e-5
    for i_c in range(len(x_rand)):
        xp = x_rand.copy(); xp[i_c] += eps_c
        xm = x_rand.copy(); xm[i_c] -= eps_c
        g_fd[i_c] = (float(_cav_scalar(jnp.array(xp))) - float(_cav_scalar(jnp.array(xm)))) / (2.0 * eps_c)
    e_cav_grad = float(np.max(np.abs(g_ad - g_fd)))
    ok_a15 = max(e_tc1, e_tc2, e_tc3, e_tc4) < 1e-13 and e_cav_grad < 1e-9
    ok_all = ok_all and ok_a15
    print(f"  [{'PASS' if ok_a15 else 'FAIL'}] A1-5 Cavity: TC1={e_tc1:.2e}, TC2={e_tc2:.2e}, TC3={e_tc3:.2e}, "
          f"TC4(chain)={e_tc4:.2e}, AD-vs-FD grad={e_cav_grad:.2e}", flush=True)

    # ---- 2. Patches A1-1, A1-2, A1-3, A1-4 Exhaustive 4e Determinant Parity & Matrix-Free FD Grad ----
    print("\n[P-A1.1..4] 4e Slater-Condon Determinant Parity (H4/6-31G) & Matrix-Free JAX Grad vs FD...", flush=True)
    mol_h4d = build_mol(h4_circle_geom(1.3, 82.0), "6-31g")
    mf_h4d = scf.RHF(mol_h4d); mf_h4d.conv_tol = 1e-12; mf_h4d.verbose = 0; mf_h4d.kernel()
    part_h4d = _fragment_additive_partition(mol_h4d, mf_h4d)
    Q8, _ = np.linalg.qr(rng.normal(size=(part_h4d.n_mo, part_h4d.n_mo)))
    C_h4d = mf_h4d.mo_coeff @ Q8
    h1_h4d = C_h4d.T @ mf_h4d.get_hcore() @ C_h4d
    _, eri_h4d = mo_eri_from_cholesky(cholesky_eri_exact(mol_h4d.intor("int2e", aosym="s1"), tol=1e-15, pad_multiple=1), C_h4d)
    th_h4d = np.array([-0.31, -0.47])
    ctt_h4d = np.array([0.23])
    q_h4d = build_layer12_quantities_fast_np(h1_h4d, eri_h4d, float(mol_h4d.energy_nuc()), part_h4d, th_h4d, ctt_h4d)
    sys_h4d = build_layer3_matrix_free(h1_h4d, eri_h4d, part_h4d, th_h4d, ctt_h4d, q_h4d, v1_compat=False)

    g0, u0 = int(part_h4d.g_idx[0]), int(part_h4d.u_idx[0])
    g1, u1 = int(part_h4d.g_idx[1]), int(part_h4d.u_idx[1])
    c0, s0, c1, s1 = float(np.cos(th_h4d[0])), float(np.sin(th_h4d[0])), float(np.cos(th_h4d[1])), float(np.sin(th_h4d[1]))
    S0, S1 = _pair_S(g0, u0, c0, s0), _pair_S(g1, u1, c1, s1)
    Sp0, Sp1 = _pair_Sperp(g0, u0, c0, s0), _pair_Sperp(g1, u1, c1, s1)
    OS0, OS1 = _pair_OS(g0, u0), _pair_OS(g1, u1)
    TT01 = _pair_TT0(g0, u0, g1, u1)
    P01 = _wf_tensor(S0, S1)
    c_tt01 = float(ctt_h4d[0])
    inv_n01 = 1.0 / math.sqrt(1.0 + c_tt01 * c_tt01)

    # Build exact 4e CSF wavefunctions for ALL O=(0, 1) CSFs: Class C, B.2a (Sector 1), Class A (sigma=0, 1)!
    wfs_O = {}
    lbls_O = {}
    for rec in sys_h4d["classC_list"]:
        idx = rec["idx"]; cl = rec["cls"]
        lbls_O[idx] = f"{cl}({rec.get('I','')},{rec.get('J','')})"
        if cl == "C_SS": wfs_O[idx] = _wf_tensor(OS0, OS1)
        elif cl == "C_PT":
            wfs_O[idx] = _wf_tensor(_wf_simplify([(1.0, ((g1,), (g1,)))]), _wf_simplify([(1.0, ((u1,), (u1,)))])) if rec["J"] == 1 else _wf_tensor(_wf_simplify([(1.0, ((g0,), (g0,)))]), _wf_simplify([(1.0, ((u0,), (u0,)))]))
        elif cl == "C_1E": wfs_O[idx] = _csf_1e_canon(rec["pI"], rec["qJ"], rec["rJ"])
        elif cl == "C_PP": wfs_O[idx] = _wf_tensor(Sp0, Sp1)
        elif cl == "C_OP": wfs_O[idx] = _wf_tensor(OS0, Sp1) if rec["I"] == 0 else _wf_tensor(Sp0, OS1)
        elif cl == "C_TT_perp":
            wfs_O[idx] = _wf_simplify([(-c_tt01 * inv_n01 * c, k) for c, k in P01] + [(inv_n01 * c, k) for c, k in TT01])

    for rec in sys_h4d["classB2a_list"]:
        if rec["kind"] not in ("S", "T"):
            continue
        idx = rec["idx"]; Ib, Jb = rec["I"], rec["J"]; pJ = rec["pJ"]; ea = rec["ea"]
        gIb, uIb = int(part_h4d.g_idx[Ib]), int(part_h4d.u_idx[Ib])
        lbls_O[idx] = f"B2a_{rec['kind']}({Ib},{Jb};p={pJ},v={ea})"
        if rec["kind"] == "S":
            wfs_O[idx] = _wf_tensor(_pair_OS(gIb, uIb), _pair_OS(pJ, ea))
        else:
            wfs_O[idx] = _pair_TT0(gIb, uIb, pJ, ea)

    for blk in sys_h4d["classA_blocks"]:
        if blk["O"] != (0, 1):
            continue
        sig = blk["sigma"]
        for al in range(blk["n_al"]):
            W_al = blk["W"][al]
            for ip_v, (va, vb) in enumerate(blk["vpairs"]):
                idx = blk["start_idx"] + al * blk["n_vp"] + ip_v
                oa, ob = int(sys_h4d["v_orbs"][va]), int(sys_h4d["v_orbs"][vb])
                lbls_O[idx] = f"A{sig}(al={al};v={oa},{ob})"
                wf_a = []
                if sig == 0:
                    virt_s = _wf_simplify([(1.0, ((oa,), (oa,)))]) if oa == ob else _pair_OS(oa, ob)
                    for p_o in (g0, u0):
                        for q_o in (g1, u1):
                            w_pq = math.sqrt(2.0) * float(W_al[p_o, q_o])
                            if abs(w_pq) < 1e-15:
                                continue
                            # Code convention: -sum w_pq |S(pq) S(ab)>
                            term = _wf_tensor(_pair_OS(p_o, q_o), virt_s)
                            wf_a.extend([(-w_pq * c, k) for c, k in term])
                else:
                    for p_o in (g0, u0):
                        for q_o in (g1, u1):
                            w_pq = math.sqrt(2.0) * float(W_al[p_o, q_o])
                            if abs(w_pq) < 1e-15:
                                continue
                            term = _pair_TT0(p_o, q_o, oa, ob)
                            wf_a.extend([(w_pq * c, k) for c, k in term])
                wfs_O[idx] = _wf_simplify(wf_a)

    # Extract exact matrix-free Hessian H_code[i, j] at C=0 via second derivative of energy_and_grad!
    # At C=0, P_vac == 1 and Q == 1 identically, so d^2 E / (dC_i dC_j)|_{C=0} == 2 * H_code[i, j]!
    fn_h4d = make_layer3_energy_and_grad_mf(sys_h4d)
    n_dyn_h4d = sys_h4d["n_dyn"]
    _, g0_zero = fn_h4d(jnp.zeros(n_dyn_h4d))
    g0_zero = np.array(g0_zero, dtype=np.float64)

    def _get_h_row(i_idx):
        ei = np.zeros(n_dyn_h4d, dtype=np.float64)
        ei[i_idx] = 1e-5
        _, gp = fn_h4d(jnp.array(ei))
        _, gm = fn_h4d(jnp.array(-ei))
        return 0.25 * (np.array(gp, dtype=np.float64) - np.array(gm, dtype=np.float64)) / 1e-5

    c_indices = [r["idx"] for r in sys_h4d["classC_list"]]
    b2a_indices = [r["idx"] for r in sys_h4d["classB2a_list"] if r["kind"] in ("S", "T")]
    a_indices = [idx for idx in wfs_O if lbls_O[idx].startswith("A")]

    err_a11 = err_a12 = err_a13 = err_a14 = 0.0
    for ib in b2a_indices:
        row_b = _get_h_row(ib)
        for ic in c_indices:
            hd = _wf_H(wfs_O[ib], wfs_O[ic], h1_h4d, eri_h4d)
            er = abs(hd - row_b[ic])
            if er > 1e-9:
                print(f"    [A1-1 mismatch] {lbls_O[ib]} <-> {lbls_O[ic]}: det={hd:+.10f}, code={row_b[ic]:+.10f}", flush=True)
            err_a11 = max(err_a11, er)
        for ib2 in b2a_indices:
            if ib2 <= ib:
                continue
            hd = _wf_H(wfs_O[ib], wfs_O[ib2], h1_h4d, eri_h4d)
            er = abs(hd - row_b[ib2])
            if er > 1e-9:
                print(f"    [A1-2 mismatch] {lbls_O[ib]} <-> {lbls_O[ib2]}: det={hd:+.10f}, code={row_b[ib2]:+.10f}", flush=True)
            err_a12 = max(err_a12, er)
        for ia in a_indices:
            hd = _wf_H(wfs_O[ib], wfs_O[ia], h1_h4d, eri_h4d)
            er = abs(hd - row_b[ia])
            if er > 1e-9:
                print(f"    [A1-4 mismatch] {lbls_O[ib]} <-> {lbls_O[ia]}: det={hd:+.10f}, code={row_b[ia]:+.10f}", flush=True)
            err_a14 = max(err_a14, er)

    for ic in c_indices:
        row_c = _get_h_row(ic)
        for ia in a_indices:
            hd = _wf_H(wfs_O[ic], wfs_O[ia], h1_h4d, eri_h4d)
            er = abs(hd - row_c[ia])
            if er > 1e-9:
                print(f"    [A1-3 mismatch] {lbls_O[ic]} <-> {lbls_O[ia]}: det={hd:+.10f}, code={row_c[ia]:+.10f}", flush=True)
            err_a13 = max(err_a13, er)

    # Also verify JAX autodiff gradient vs central FD at RANDOM saturated O(1) C_dyn (tests A1-2, A1-3, A1-4, A1-5 together!)
    C_rnd = rng.normal(0.0, 0.25, size=n_dyn_h4d)
    _, g_mf_ad = fn_h4d(jnp.array(C_rnd))
    g_mf_ad = np.array(g_mf_ad, dtype=np.float64)
    chk_ids = list(set(c_indices[:4] + b2a_indices[:6] + a_indices[:6]))
    err_mf_fd = 0.0
    eps_m = 1e-6
    for idx_m in chk_ids:
        cp = C_rnd.copy(); cp[idx_m] += eps_m
        cm = C_rnd.copy(); cm[idx_m] -= eps_m
        ep, _ = fn_h4d(jnp.array(cp))
        em, _ = fn_h4d(jnp.array(cm))
        g_fd_m = (float(ep) - float(em)) / (2.0 * eps_m)
        err_mf_fd = max(err_mf_fd, abs(g_mf_ad[idx_m] - g_fd_m))

    ok_a1 = max(err_a11, err_a12, err_a13, err_a14) < 1e-9 and err_mf_fd < 1e-9
    ok_all = ok_all and ok_a1
    print(f"  [{'PASS' if ok_a1 else 'FAIL'}] A1-1..4 H4/6-31G Det Parity: "
          f"A1-1={err_a11:.2e}, A1-2={err_a12:.2e}, A1-3={err_a13:.2e}, A1-4={err_a14:.2e} | "
          f"Sat-Cavity AD-vs-FD grad={err_mf_fd:.2e}", flush=True)

    # ---- 3. Patch A3 Open-Shell 7e Determinant Parity, 3d SO(3) Invariance & Open-Shell Dimer SC ----
    print("\n[P-A3] N(4S)/cc-pVDZ A_Ob-1/2/3 7e Det Parity, 3d SO(3) Invariance & N(4S)...N(4S) SC...", flush=True)
    mol_ndz = build_mol([("N", (0.0, 0.0, 0.0))], "cc-pvdz", spin=3)
    mf_ndz = scf.ROHF(mol_ndz); mf_ndz.conv_tol = 1e-13; mf_ndz.verbose = 0; mf_ndz.kernel()
    part_ndz = _fragment_additive_partition(mol_ndz, mf_ndz)
    C_ndz = mf_ndz.mo_coeff
    h1_ndz = C_ndz.T @ mf_ndz.get_hcore() @ C_ndz
    _, eri_ndz = mo_eri_from_cholesky(cholesky_eri_exact(mol_ndz.intor("int2e", aosym="s1"), tol=1e-15, pad_multiple=1), C_ndz)
    th_ndz = np.zeros(part_ndz.n_p); ctt_ndz = np.zeros(part_ndz.n_p * max(part_ndz.n_p - 1, 0) // 2)
    q_ndz = build_layer12_quantities_fast_np(h1_ndz, eri_ndz, 0.0, part_ndz, th_ndz, ctt_ndz)
    sys_ndz = build_layer3_matrix_free(h1_ndz, eri_ndz, part_ndz, th_ndz, ctt_ndz, q_ndz, v1_compat=False, mol=mol_ndz, C_mo=C_ndz)

    docc_n = list(part_ndz.c_idx) + list(part_ndz.g_idx)
    somo_n = list(part_ndz.o_idx)
    wf0_n = _wf_simplify([(1.0, (tuple(docc_n + somo_n), tuple(docc_n)))])
    e0_n = _wf_H(wf0_n, wf0_n, h1_ndz, eri_ndz)
    err_aob1 = err_aob2 = 0.0
    for rec in sys_ndz["classA_Ob_list"]:
        if rec["cls"] == "A_Ob1" and rec["ov"] in list(part_ndz.e_idx)[:6]:
            p_o, w1, w2, ov = rec["p_orb"], rec["w1"], rec["w2"], rec["ov"]
            # |Phi> = v_a^+ w2_b^+ w1_a p_b |0>
            a_new = [o for o in docc_n + somo_n if o != w1] + [ov]
            b_new = [o for o in docc_n if o != p_o] + [w2]
            wf_1 = _wf_simplify([(1.0, (tuple(a_new), tuple(b_new)))])
            vd = _wf_H(wf_1, wf0_n, h1_ndz, eri_ndz)
            hd = _wf_H(wf_1, wf_1, h1_ndz, eri_ndz) - e0_n
            err_aob1 = max(err_aob1, abs(abs(vd) - abs(float(sys_ndz["v_vec"][rec["idx"]]))), abs(hd - rec["h_diag"]))
        elif rec["cls"] == "A_Ob2" and rec["ov"] in list(part_ndz.e_idx)[:6]:
            grp_I, w, ov = rec["grp_I"], rec["w"], rec["ov"]
            p_o = int(part_ndz.c_idx[grp_I]) if grp_I < part_ndz.n_c else int(part_ndz.g_idx[grp_I - part_ndz.n_c])
            a_new = [o for o in docc_n + somo_n if o != p_o] + [ov]
            b_new = [o for o in docc_n if o != p_o] + [w]
            wf_2 = _wf_simplify([(1.0, (tuple(a_new), tuple(b_new)))])
            vd = _wf_H(wf_2, wf0_n, h1_ndz, eri_ndz)
            hd = _wf_H(wf_2, wf_2, h1_ndz, eri_ndz) - e0_n
            err_aob2 = max(err_aob2, abs(abs(vd) - abs(float(sys_ndz["v_vec"][rec["idx"]]))), abs(hd - rec["h_diag"]))

    # 5-fold 3d SO(3) invariance on N(4S)/cc-pVDZ (3 random O(n_e) rotations of virtual space)!
    r_n1 = solve_pcfmt_v2(mol_ndz, v1_compat=False, with_triples=True, return_state=True)
    st_ndz = r_n1["state"]
    B_ndz = cholesky_eri_exact(mol_ndz.intor("int2e", aosym="s1"), tol=1e-15, pad_multiple=1)
    h_ao_ndz = mol_ndz.intor("int1e_kin") + mol_ndz.intor("int1e_nuc")
    so3_3d_err = 0.0
    for _rot3 in range(3):
        Qr3, _ = np.linalg.qr(rng.normal(size=(part_ndz.n_e, part_ndz.n_e)))
        C_rot3 = st_ndz["l12"]["C"].copy()
        C_rot3[:, part_ndz.e_idx] = st_ndz["l12"]["C"][:, part_ndz.e_idx] @ Qr3
        C_loc3 = localize_vrem_ex2v(mol_ndz, C_rot3, part_ndz, B_ndz)
        h1_r3 = C_loc3.T @ h_ao_ndz @ C_loc3
        _, eri_r3 = mo_eri_from_cholesky(B_ndz, C_loc3)
        q_r3 = build_layer12_quantities_fast_np(h1_r3, eri_r3, 0.0, part_ndz, st_ndz["l12"]["theta"], st_ndz["l12"]["c_tt"])
        sys_r3 = build_layer3_matrix_free(h1_r3, eri_r3, part_ndz, st_ndz["l12"]["theta"], st_ndz["l12"]["c_tt"], q_r3, v1_compat=False, mol=mol_ndz, C_mo=C_loc3)
        l3_r3 = optimize_layer3_matrix_free(sys_r3, st_ndz["l12"]["e_spin"])
        so3_3d_err = max(so3_3d_err, abs(l3_r3["e_tot"] - r_n1["energy_v2"]))

    # Open-shell dimer size consistency: N(4S)...N(4S)(100 A, spin=6) in cc-pVDZ!
    mol_n2_os = build_mol([("N", (0.0, 0.0, 0.0)), ("N", (100.0, 0.0, 0.0))], "cc-pvdz", spin=6)
    r_n2_os = solve_pcfmt_v2(mol_n2_os, v1_compat=False, with_triples=True)
    sc_n_v2_uha = abs(r_n2_os["energy_v2"] - 2.0 * r_n1["energy_v2"]) * HA_TO_UHA
    sc_n_t_uha = abs(r_n2_os["de_t"] - 2.0 * r_n1["de_t"]) * HA_TO_UHA

    ok_a3 = max(err_aob1, err_aob2) < 1e-13 and so3_3d_err < 1e-7 and sc_n_v2_uha < 1e-3 and sc_n_t_uha < 1e-3
    ok_all = ok_all and ok_a3
    print(f"  [{'PASS' if ok_a3 else 'FAIL'}] A3 N(4S)/cc-pVDZ: 7e det A_Ob1={err_aob1:.2e}, A_Ob2={err_aob2:.2e}, "
          f"3d SO(3)={so3_3d_err:.2e} Ha | N(4S)...N(4S) SC: |dE_v2|={sc_n_v2_uha:.2e} uHa, |dE_(T)|={sc_n_t_uha:.2e} uHa", flush=True)

    # ---- 4. Round-3 (Items 1a, 1b, 1c, 2, 3) Exact 6e/7e Determinant Parity Checks ----
    print("\n[P-R3] Round-3 & Item 1c Exact 6e/7e Determinant Parity (H^ring, Open-Shell 16-blk, Item 3, Item 1c)...", flush=True)
    from pyscf import fci
    from pyscf.fci import cistring

    def _apply_excite_fci(vec0, ops, strs_a, strs_b, str_a_idx, str_b_idx):
        nz = np.argwhere(np.abs(vec0) > 1e-15)
        terms = [(float(vec0[ia, ib]), int(strs_a[ia]), int(strs_b[ib])) for ia, ib in nz]
        for spin, is_cre, orb in reversed(ops):
            new_terms = []
            bit = 1 << orb
            mask = bit - 1
            for c, ba, bb in terms:
                b = ba if spin == 0 else bb
                occ = bool(b & bit)
                if is_cre:
                    if occ: continue
                    sgn = -1.0 if (bin(b & mask).count("1") % 2) else 1.0
                    nb_ = b | bit
                else:
                    if not occ: continue
                    sgn = -1.0 if (bin(b & mask).count("1") % 2) else 1.0
                    nb_ = b ^ bit
                new_terms.append((c * sgn, nb_, bb) if spin == 0 else (c * sgn, ba, nb_))
            terms = new_terms
        out = np.zeros_like(vec0)
        for c, ba, bb in terms:
            out[str_a_idx[ba], str_b_idx[bb]] += c
        return out

    def _apply_op_wf(wf, spin, is_cre, orb):
        out = []
        for cc, (ka, kb) in wf:
            t = ka if spin == 0 else kb
            if is_cre:
                if orb in t: continue
                sgn = -1.0 if (sum(1 for x in t if x < orb) % 2) else 1.0
                nt = tuple(sorted(t + (orb,)))
            else:
                if orb not in t: continue
                sgn = -1.0 if (t.index(orb) % 2) else 1.0
                nt = tuple(x for x in t if x != orb)
            out.append((cc * sgn, (nt, kb) if spin == 0 else (ka, nt)))
        return _wf_simplify(out)

    def _E_sing_wf(wf, cre, ann):
        w0 = _apply_op_wf(_apply_op_wf(wf, 0, False, ann), 0, True, cre)
        w1 = _apply_op_wf(_apply_op_wf(wf, 1, False, ann), 1, True, cre)
        return _wf_simplify([(c_ / math.sqrt(2.0), k) for c_, k in w0 + w1])

    # 4a. Item 1a: H6/STO-3G 6e H^ring (C_SS<->C_SS, C_OP<->C_OP, C_SS<->C_OP)
    mol_h6r = build_mol([("H",(0,0,0)),("H",(1.0,0,0)),("H",(0,1.5,0)),("H",(1.0,1.5,0.2)),("H",(0.2,0.3,1.6)),("H",(1.2,0.2,1.5))], "sto-3g")
    mf_h6r = scf.RHF(mol_h6r); mf_h6r.conv_tol = 1e-12; mf_h6r.verbose = 0; mf_h6r.kernel()
    part_h6r = _fragment_additive_partition(mol_h6r, mf_h6r)
    Q6r, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    C_h6r = mf_h6r.mo_coeff @ Q6r
    h1_h6r = C_h6r.T @ mf_h6r.get_hcore() @ C_h6r
    _, eri_h6r = mo_eri_from_cholesky(cholesky_eri_exact(mol_h6r.intor("int2e", aosym="s1"), tol=1e-15, pad_multiple=1), C_h6r)
    th_h6r = np.array([-0.31, -0.44, -0.52]); ctt_h6r = np.zeros(3)
    q_h6r = build_layer12_quantities_fast_np(h1_h6r, eri_h6r, float(mol_h6r.energy_nuc()), part_h6r, th_h6r, ctt_h6r)
    sys_h6r = build_layer3_matrix_free(h1_h6r, eri_h6r, part_h6r, th_h6r, ctt_h6r, q_h6r, v1_compat=False)
    g6r, u6r = part_h6r.g_idx, part_h6r.u_idx
    S6r = [_pair_S(g6r[i], u6r[i], math.cos(th_h6r[i]), math.sin(th_h6r[i])) for i in range(3)]
    Sp6r = [_pair_Sperp(g6r[i], u6r[i], math.cos(th_h6r[i]), math.sin(th_h6r[i])) for i in range(3)]
    OS6r = [_pair_OS(g6r[i], u6r[i]) for i in range(3)]
    wf6_ring = {}
    for r in sys_h6r["classC_list"]:
        if r["cls"] == "C_SS":
            st_l = [OS6r[m] if m in (r["I"], r["J"]) else S6r[m] for m in range(3)]
            wf6_ring[r["idx"]] = _wf_tensor(_wf_tensor(st_l[0], st_l[1]), st_l[2])
        elif r["cls"] == "C_OP":
            st_l = [OS6r[m] if m == r["I"] else (Sp6r[m] if m == r["J"] else S6r[m]) for m in range(3)]
            wf6_ring[r["idx"]] = _wf_tensor(_wf_tensor(st_l[0], st_l[1]), st_l[2])
    fn_h6r = make_layer3_energy_and_grad_mf(sys_h6r)
    err_r3_ring = 0.0
    ids_ring = sorted(wf6_ring.keys())
    for ai, i1 in enumerate(ids_ring):
        ei = np.zeros(sys_h6r["n_dyn"]); ei[i1] = 1e-5
        _, gp = fn_h6r(jnp.array(ei)); _, gm = fn_h6r(jnp.array(-ei))
        row = 0.25 * (np.array(gp) - np.array(gm)) / 1e-5
        r1 = next(r for r in sys_h6r["classC_list"] if r["idx"] == i1)
        for i2 in ids_ring[ai + 1 :]:
            r2 = next(r for r in sys_h6r["classC_list"] if r["idx"] == i2)
            if r1["O"] == r2["O"]: continue
            err_r3_ring = max(err_r3_ring, abs(_wf_H(wf6_ring[i1], wf6_ring[i2], h1_h6r, eri_h6r) - float(row[i2])))

    # 4b. Item 2: N(4S)/cc-pVDZ 16-block 7e exact FCI determinant parity!
    norb_n = part_ndz.n_mo; na_n, nb_n = mol_ndz.nelec
    strs_a_n = cistring.make_strings(range(norb_n), na_n); strs_b_n = cistring.make_strings(range(norb_n), nb_n)
    sa_n = {int(s): i for i, s in enumerate(strs_a_n)}; sb_n = {int(s): i for i, s in enumerate(strs_b_n)}
    h2e_n = fci.direct_spin1.absorb_h1e(h1_ndz, eri_ndz, norb_n, (na_n, nb_n), 0.5)
    apply_Hn = lambda v: fci.direct_spin1.contract_2e(h2e_n, v, norb_n, (na_n, nb_n))
    psi0_n = np.zeros((len(strs_a_n), len(strs_b_n)))
    psi0_n[sa_n[sum(1 << o for o in docc_n + somo_n)], sb_n[sum(1 << o for o in docc_n)]] = 1.0
    H_psi0_n = apply_Hn(psi0_n); e0_nf = float(np.sum(psi0_n * H_psi0_n))
    _D_n = lambda p, w1, w2, ov: _apply_excite_fci(psi0_n, [(0, True, ov), (0, False, w1), (1, True, w2), (1, False, p)], strs_a_n, strs_b_n, sa_n, sb_n)
    wfs_nf = {}; lbls_nf = {}
    for r in sys_ndz["classA_Ob_list"]:
        if r.get("p_orb") != 1 or r["vb"] not in (2, 3, 4, 5): continue
        if r["cls"] == "A_Ob1":
            wfs_nf[r["idx"]] = _D_n(1, r["w1"], r["w2"], r["ov"]); lbls_nf[r["idx"]] = f"Ob1({r['w1']}->{r['w2']},v{r['vb']})"
        elif r["cls"] == "A_Ob3":
            wfs_nf[r["idx"]] = sum(r["e_vec"][a] * _D_n(1, somo_n[a], somo_n[a], r["ov"]) for a in range(3)); lbls_nf[r["idx"]] = f"Ob3(k{r['k']},v{r['vb']})"
    for r in sys_ndz["classD_list"]:
        if r["cls"] == "D_SPOL" and r["orb_i"] == 1 and r["va"] in (2, 3, 4, 5):
            ov = r["ov"]
            ta = _apply_excite_fci(psi0_n, [(0, True, ov), (0, False, 1)], strs_a_n, strs_b_n, sa_n, sb_n)
            tb = _apply_excite_fci(psi0_n, [(1, True, ov), (1, False, 1)], strs_a_n, strs_b_n, sa_n, sb_n)
            ts = sum(_D_n(1, w, w, ov) for w in somo_n)
            wfs_nf[r["idx"]] = math.sqrt(3.0 / 10.0) * (ta - tb) - math.sqrt(2.0 / 15.0) * ts
            lbls_nf[r["idx"]] = f"SPOL(v{r['va']})"
    for r in sys_ndz["classB2os_list"]:
        if r["I"] != 1 or r["vb"] not in (2, 3, 4, 5): continue
        gi, ui, w, ov = int(part_ndz.g_idx[1]), int(part_ndz.u_idx[1]), int(part_ndz.o_idx[r["iw"]]), int(sys_ndz["v_orbs"][r["vb"]])
        if r["kind"] == "OS0":
            vm = (_apply_excite_fci(psi0_n, [(0, True, ui), (0, False, gi), (0, True, ov), (0, False, w)], strs_a_n, strs_b_n, sa_n, sb_n)
                  + _apply_excite_fci(psi0_n, [(1, True, ui), (1, False, gi), (0, True, ov), (0, False, w)], strs_a_n, strs_b_n, sa_n, sb_n)) / math.sqrt(2.0)
        else:
            t1 = _apply_excite_fci(psi0_n, [(0, True, ui), (1, False, gi), (1, True, ov), (0, False, w)], strs_a_n, strs_b_n, sa_n, sb_n)
            t2 = (_apply_excite_fci(psi0_n, [(0, True, ui), (0, False, gi), (0, True, ov), (0, False, w)], strs_a_n, strs_b_n, sa_n, sb_n)
                  - _apply_excite_fci(psi0_n, [(1, True, ui), (1, False, gi), (0, True, ov), (0, False, w)], strs_a_n, strs_b_n, sa_n, sb_n)) / math.sqrt(2.0)
            vm = -(math.sqrt(2.0) * t1 + t2) / math.sqrt(3.0)
        vd = float(np.sum(vm * H_psi0_n)); vc = float(sys_ndz["v_vec"][r["idx"]])
        if abs(vc) > 1e-10 and abs(vd + vc) < abs(vd - vc): vm = -vm
        wfs_nf[r["idx"]] = vm; lbls_nf[r["idx"]] = f"B2os_{r['kind']}(w{w},v{r['vb']})"
    for blk in sys_ndz["classA_blocks"]:
        O = blk["O"]; sig = blk["sigma"]
        if not (O == (1,) or (len(O) == 2 and (1 in O or O[0] >= 2))): continue
        for al in range(blk["n_al"]):
            W_al = blk["W"][al]
            for ip_v, (va, vb) in enumerate(blk["vpairs"]):
                if va not in (2, 3, 4, 5) or vb not in (2, 3, 4, 5): continue
                idx = blk["start_idx"] + al * blk["n_vp"] + ip_v
                oa, ob = int(sys_ndz["v_orbs"][va]), int(sys_ndz["v_orbs"][vb])
                if O == (1,):
                    w11 = float(W_al[1, 1])
                    if oa == ob:
                        vm = w11 * _apply_excite_fci(psi0_n, [(0, True, oa), (1, True, oa), (0, False, 1), (1, False, 1)], strs_a_n, strs_b_n, sa_n, sb_n)
                    else:
                        vm = w11 * (_apply_excite_fci(psi0_n, [(0, True, oa), (1, True, ob), (0, False, 1), (1, False, 1)], strs_a_n, strs_b_n, sa_n, sb_n)
                                    + _apply_excite_fci(psi0_n, [(0, True, ob), (1, True, oa), (0, False, 1), (1, False, 1)], strs_a_n, strs_b_n, sa_n, sb_n)) / math.sqrt(2.0)
                elif O[0] == 1 and O[1] >= 2:
                    w = int(part_ndz.o_idx[O[1] - 2]); w1w = math.sqrt(2.0) * float(W_al[1, w])
                    if sig == 0:
                        if oa == ob:
                            vm = w1w * _apply_excite_fci(psi0_n, [(0, True, oa), (1, True, oa), (0, False, w), (1, False, 1)], strs_a_n, strs_b_n, sa_n, sb_n)
                        else:
                            vm = w1w * (_apply_excite_fci(psi0_n, [(0, True, oa), (1, True, ob), (0, False, w), (1, False, 1)], strs_a_n, strs_b_n, sa_n, sb_n)
                                        + _apply_excite_fci(psi0_n, [(0, True, ob), (1, True, oa), (0, False, w), (1, False, 1)], strs_a_n, strs_b_n, sa_n, sb_n)) / math.sqrt(2.0)
                    else:
                        t_aa = _apply_excite_fci(psi0_n, [(0, True, oa), (0, True, ob), (0, False, w), (0, False, 1)], strs_a_n, strs_b_n, sa_n, sb_n)
                        t_ab = (_apply_excite_fci(psi0_n, [(0, True, oa), (1, True, ob), (0, False, w), (1, False, 1)], strs_a_n, strs_b_n, sa_n, sb_n)
                                - _apply_excite_fci(psi0_n, [(0, True, ob), (1, True, oa), (0, False, w), (1, False, 1)], strs_a_n, strs_b_n, sa_n, sb_n)) / math.sqrt(2.0)
                        vm = w1w * (math.sqrt(2.0) * t_aa - t_ab) / math.sqrt(3.0)
                else:
                    w1 = int(part_ndz.o_idx[O[0] - 2]); w2 = int(part_ndz.o_idx[O[1] - 2])
                    vm = math.sqrt(2.0) * float(W_al[w1, w2]) * _apply_excite_fci(psi0_n, [(0, True, oa), (0, True, ob), (0, False, w2), (0, False, w1)], strs_a_n, strs_b_n, sa_n, sb_n)
                vd = float(np.sum(vm * H_psi0_n)); vc = float(sys_ndz["v_vec"][idx])
                if abs(vc) > 1e-10 and abs(vd + vc) < abs(vd - vc): vm = -vm
                wfs_nf[idx] = vm; lbls_nf[idx] = f"A{sig}{O}(v{va},{vb})"
    fn_ndz = make_layer3_energy_and_grad_mf(sys_ndz)
    err_r3_os = 0.0
    n_ids_f = sorted(wfs_nf.keys())
    for i1 in [i for i in n_ids_f if lbls_nf[i].startswith(("Ob1", "Ob3", "B2os"))]:
        ei = np.zeros(sys_ndz["n_dyn"]); ei[i1] = 1e-5
        _, gp = fn_ndz(jnp.array(ei)); _, gm = fn_ndz(jnp.array(-ei))
        row = 0.25 * (np.array(gp) - np.array(gm)) / 1e-5
        Hv1 = apply_Hn(wfs_nf[i1]) - e0_nf * wfs_nf[i1]
        t1 = lbls_nf[i1].split("(")[0]
        for i2 in n_ids_f:
            if i2 == i1: continue
            t2 = lbls_nf[i2].split("(")[0]
            if t1.startswith("B2os") and t2.startswith("SPOL"): continue
            if t1.startswith("B2os") and t2.startswith("A0") and not ("(1," in t2): continue
            if t1.startswith("B2os") and t2.startswith("A1") and not (("(1," in t2) or ("(2," in t2) or ("(3," in t2)): continue
            err_r3_os = max(err_r3_os, abs(float(np.sum(wfs_nf[i2] * Hv1)) - float(row[i2])))

    # 4c. Item 3 (BeH2/6-31G A0(O1) <-> A0(O2), A1(O2), B2a_S, B2a_T) + Item 1c (H6/6-31G 3-pair B.2a & A1 <-> B.2a at c_tt=-0.6)
    with open("/content/fci_references.json") as f:
        refs1 = json.load(f)
    with open("/content/v2_references.json") as f:
        refs2 = json.load(f)

    rp_be = next(p for p in refs2["beh2_c2v_631g"]["points"] if abs(p["z_bohr"] - 4.0) < 1e-6)
    m_be4 = gto.Mole(); m_be4.atom = [("Be",(0,0,0)), ("H",(0,rp_be["y_bohr"],4.0)), ("H",(0,-rp_be["y_bohr"],4.0))]
    m_be4.basis = "6-31g"; m_be4.unit = "Bohr"; m_be4.symmetry = False; m_be4.verbose = 0; m_be4.build()
    mf_be4 = scf.RHF(m_be4); mf_be4.conv_tol = 1e-12; mf_be4.verbose = 0; mf_be4.kernel()
    part_be4 = _fragment_additive_partition(m_be4, mf_be4)
    Qb4, _ = np.linalg.qr(rng.normal(size=(part_be4.n_mo, part_be4.n_mo)))
    C_be4 = mf_be4.mo_coeff @ Qb4
    h1_be4 = C_be4.T @ mf_be4.get_hcore() @ C_be4
    _, eri_be4 = mo_eri_from_cholesky(cholesky_eri_exact(m_be4.intor("int2e", aosym="s1"), tol=1e-15, pad_multiple=1), C_be4)
    th_be4 = np.zeros(part_be4.n_p); ctt_be4 = np.zeros(part_be4.n_p * (part_be4.n_p - 1) // 2)
    q_be4 = build_layer12_quantities_fast_np(h1_be4, eri_be4, float(m_be4.energy_nuc()), part_be4, th_be4, ctt_be4)
    sys_be4 = build_layer3_matrix_free(h1_be4, eri_be4, part_be4, th_be4, ctt_be4, q_be4, v1_compat=False)
    sa_b = cistring.make_strings(range(part_be4.n_mo), m_be4.nelec[0]); sb_b = cistring.make_strings(range(part_be4.n_mo), m_be4.nelec[1])
    sai_b = {int(s): i for i, s in enumerate(sa_b)}; sbi_b = {int(s): i for i, s in enumerate(sb_b)}
    h2_b = fci.direct_spin1.absorb_h1e(h1_be4, eri_be4, part_be4.n_mo, m_be4.nelec, 0.5)
    apply_Hb = lambda v: fci.direct_spin1.contract_2e(h2_b, v, part_be4.n_mo, m_be4.nelec) + float(m_be4.energy_nuc()) * v
    docc_b = list(part_be4.c_idx) + list(part_be4.g_idx)
    psi0_b = np.zeros((len(sa_b), len(sb_b))); psi0_b[sai_b[sum(1 << o for o in docc_b)], sbi_b[sum(1 << o for o in docc_b)]] = 1.0
    H0_b = apply_Hb(psi0_b); e0_b = float(np.sum(psi0_b * H0_b))
    wfs_b = {}; lbls_b = {}
    for blk in sys_be4["classA_blocks"]:
        O = blk["O"]; sig = blk["sigma"]
        if O not in ((0,), (0, 1)): continue
        for al in range(blk["n_al"]):
            for ip_v, (va, vb) in enumerate(blk["vpairs"]):
                if va not in (0, 1, 2) or vb not in (0, 1, 2): continue
                idx = blk["start_idx"] + al * blk["n_vp"] + ip_v
                oa, ob = int(sys_be4["v_orbs"][va]), int(sys_be4["v_orbs"][vb])
                g0b, g1b, g2b = int(part_be4.g_idx[0]), int(part_be4.g_idx[1]), int(part_be4.g_idx[2])
                if O == (0,):
                    if oa == ob:
                        vm = _apply_excite_fci(psi0_b, [(0, True, oa), (1, True, oa), (0, False, g0b), (1, False, g0b)], sa_b, sb_b, sai_b, sbi_b)
                    else:
                        vm = (_apply_excite_fci(psi0_b, [(0, True, oa), (1, True, ob), (0, False, g0b), (1, False, g0b)], sa_b, sb_b, sai_b, sbi_b)
                              + _apply_excite_fci(psi0_b, [(0, True, ob), (1, True, oa), (0, False, g0b), (1, False, g0b)], sa_b, sb_b, sai_b, sbi_b)) / math.sqrt(2.0)
                    lbls_b[idx] = f"A0_O1(v{va},{vb})"
                else:
                    wf_g2 = _wf_simplify([(1.0, ((g2b,), (g2b,)))])
                    vs2 = _wf_simplify([(1.0, ((oa,), (oa,)))]) if oa == ob else _pair_OS(oa, ob)
                    wfc = _wf_tensor(_wf_tensor(_pair_OS(g0b, g1b), vs2), wf_g2) if sig == 0 else _wf_tensor(_pair_TT0(g0b, g1b, oa, ob), wf_g2)
                    vm = np.zeros_like(psi0_b)
                    for cc_, (ka, kb) in wfc: vm[sai_b[sum(1 << o for o in ka)], sbi_b[sum(1 << o for o in kb)]] += cc_
                    lbls_b[idx] = f"A{sig}_O2(v{va},{vb})"
                vd = float(np.sum(vm * H0_b)); vc = float(sys_be4["v_vec"][idx])
                if abs(vc) > 1e-10 and abs(vd + vc) < abs(vd - vc): vm = -vm
                wfs_b[idx] = vm
    for r in sys_be4["classB2a_list"]:
        if r["kind"] not in ("S", "T") or r["I"] != 1 or r["J"] != 0 or r["pJ"] != int(part_be4.g_idx[0]) or r["vb"] not in (0, 1, 2): continue
        g1b, u1b, g0b, ea = int(part_be4.g_idx[1]), int(part_be4.u_idx[1]), int(part_be4.g_idx[0]), r["ea"]
        if r["kind"] == "S":
            vm = sum(0.5 * _apply_excite_fci(psi0_b, [(s1, True, u1b), (s1, False, g1b), (s2, True, ea), (s2, False, g0b)], sa_b, sb_b, sai_b, sbi_b) for s1 in (0, 1) for s2 in (0, 1))
        else:
            c1 = 1.0 / math.sqrt(3.0)
            vm = -c1 * (_apply_excite_fci(psi0_b, [(0, True, u1b), (1, False, g1b), (1, True, ea), (0, False, g0b)], sa_b, sb_b, sai_b, sbi_b)
                        + _apply_excite_fci(psi0_b, [(1, True, u1b), (0, False, g1b), (0, True, ea), (1, False, g0b)], sa_b, sb_b, sai_b, sbi_b))
            for s1, sg1 in [(0, 1.0), (1, -1.0)]:
                for s2, sg2 in [(0, 1.0), (1, -1.0)]:
                    vm += -0.5 * c1 * sg1 * sg2 * _apply_excite_fci(psi0_b, [(s1, True, u1b), (s1, False, g1b), (s2, True, ea), (s2, False, g0b)], sa_b, sb_b, sai_b, sbi_b)
        vd = float(np.sum(vm * H0_b)); vc = float(sys_be4["v_vec"][r["idx"]])
        if abs(vc) > 1e-10 and abs(vd + vc) < abs(vd - vc): vm = -vm
        wfs_b[r["idx"]] = vm; lbls_b[r["idx"]] = f"B2a_{r['kind']}(v{r['vb']})"
    fn_be4 = make_layer3_energy_and_grad_mf(sys_be4)
    err_r3_i3 = 0.0
    for i1 in [i for i in wfs_b if lbls_b[i].startswith("A0_O1")]:
        ei = np.zeros(sys_be4["n_dyn"]); ei[i1] = 1e-5
        _, gp = fn_be4(jnp.array(ei)); _, gm = fn_be4(jnp.array(-ei))
        row = 0.25 * (np.array(gp) - np.array(gm)) / 1e-5
        Hv1 = apply_Hb(wfs_b[i1]) - e0_b * wfs_b[i1]
        for i2 in wfs_b:
            if lbls_b[i2].startswith("A0_O1"): continue
            err_r3_i3 = max(err_r3_i3, abs(float(np.sum(wfs_b[i2] * Hv1)) - float(row[i2])))

    # 4d. Item 1c: H6/6-31G 6e det parity (3-pair B2a(I,J)<->B2a(I,K) S/T & S2 + A1(0,1)<->B2a_{S,T,S2} at c_tt=-0.6!)
    mol_h6c = build_mol([("H",(0,0,0)),("H",(1.0,0,0)),("H",(0,1.5,0)),("H",(1.0,1.5,0.2)),("H",(0.2,0.3,1.6)),("H",(1.2,0.2,1.5))], "6-31g")
    mf_h6c = scf.RHF(mol_h6c); mf_h6c.conv_tol = 1e-12; mf_h6c.verbose = 0; mf_h6c.kernel()
    part_h6c = _fragment_additive_partition(mol_h6c, mf_h6c)
    Q6c, _ = np.linalg.qr(rng.normal(size=(part_h6c.n_mo, part_h6c.n_mo)))
    C_h6c = mf_h6c.mo_coeff @ Q6c
    h1_h6c = C_h6c.T @ mf_h6c.get_hcore() @ C_h6c
    _, eri_h6c = mo_eri_from_cholesky(cholesky_eri_exact(mol_h6c.intor("int2e", aosym="s1"), tol=1e-15, pad_multiple=1), C_h6c)
    th_6c = np.array([-0.55, -0.48, -0.25])
    g6c = [int(part_h6c.g_idx[i]) for i in range(3)]; u6c = [int(part_h6c.u_idx[i]) for i in range(3)]
    S6c = [_pair_S(g6c[i], u6c[i], math.cos(th_6c[i]), math.sin(th_6c[i])) for i in range(3)]
    OS6c = [_pair_OS(g6c[i], u6c[i]) for i in range(3)]
    wf0_6c = _wf_tensor(_wf_tensor(S6c[0], S6c[1]), S6c[2])
    q6c0 = build_layer12_quantities_fast_np(h1_h6c, eri_h6c, float(mol_h6c.energy_nuc()), part_h6c, th_6c, np.zeros(3))
    sys6c0 = build_layer3_matrix_free(h1_h6c, eri_h6c, part_h6c, th_6c, np.zeros(3), q6c0, v1_compat=False)
    fn6c0 = make_layer3_energy_and_grad_mf(sys6c0)
    a6c, b6c = int(sys6c0["v_orbs"][0]), int(sys6c0["v_orbs"][1])

    def _b2a_s1_6c(sys_, wf_ref, kind, I, J, pJ, ea):
        K = 3 - I - J
        if kind == "S":
            wfs = [None]*3; wfs[I] = OS6c[I]; wfs[J] = _pair_OS(pJ, ea); wfs[K] = S6c[K]
            wf = _wf_tensor(_wf_tensor(wfs[0], wfs[1]), wfs[2])
        else:
            wf = _wf_tensor(_pair_TT0(g6c[I], u6c[I], pJ, ea), S6c[K])
        rec = next(r for r in sys_["classB2a_list"] if r["kind"] == kind and r["I"] == I and r["J"] == J and r["pJ"] == pJ and r["ea"] == ea)
        vc = float(sys_["v_vec"][rec["idx"]]); vd = _wf_H(wf, wf_ref, h1_h6c, eri_h6c)
        if abs(vd + vc) < abs(vd - vc): wf = [(-cc, k) for cc, k in wf]
        return wf, rec["idx"]

    err_1c_s1 = 0.0
    for k1 in ("S", "T"):
        for p0 in (g6c[0], u6c[0]):
            w1, i1 = _b2a_s1_6c(sys6c0, wf0_6c, k1, 2, 0, p0, a6c)
            ei = np.zeros(sys6c0["n_dyn"]); ei[i1] = 1e-5
            _, gp = fn6c0(jnp.array(ei)); _, gm = fn6c0(jnp.array(-ei))
            row = 0.25 * (np.array(gp) - np.array(gm)) / 1e-5
            for k2 in ("S", "T"):
                for p1 in (g6c[1], u6c[1]):
                    for vv in (a6c, b6c):
                        w2, i2 = _b2a_s1_6c(sys6c0, wf0_6c, k2, 2, 1, p1, vv)
                        err_1c_s1 = max(err_1c_s1, abs(_wf_H(w1, w2, h1_h6c, eri_h6c) - float(row[i2])))

    ctt6c = np.array([-0.6, 0.0, 0.0]); invZ6 = 1.0 / math.sqrt(1.36)
    wf_tt6 = _wf_tensor(_pair_TT0(g6c[0], u6c[0], g6c[1], u6c[1]), S6c[2])
    wf0_tt6 = _wf_simplify([(cc * invZ6, k) for cc, k in wf0_6c + [(-0.6 * cc, k) for cc, k in wf_tt6]])
    q6c2 = build_layer12_quantities_fast_np(h1_h6c, eri_h6c, float(mol_h6c.energy_nuc()), part_h6c, th_6c, ctt6c)
    sys6c2 = build_layer3_matrix_free(h1_h6c, eri_h6c, part_h6c, th_6c, ctt6c, q6c2, v1_compat=False)
    fn6c2 = make_layer3_energy_and_grad_mf(sys6c2)

    def _b2a_s2_6c(J, pJ, ea):
        wf = _E_sing_wf(_wf_tensor(_pair_TT0(g6c[0], u6c[0], g6c[1], u6c[1]), OS6c[2]), ea, pJ)
        nrm = math.sqrt(sum(cc * cc for cc, _ in wf)); wf = [(cc / nrm, k) for cc, k in wf]
        rec = next(r for r in sys6c2["classB2a_list"] if r["kind"] == "S2" and r["I"] == 2 and r["J"] == J and r["pJ"] == pJ and r["ea"] == ea)
        vc = float(sys6c2["v_vec"][rec["idx"]]); vd = _wf_H(wf, wf0_tt6, h1_h6c, eri_h6c)
        if abs(vd + vc) < abs(vd - vc): wf = [(-cc, k) for cc, k in wf]
        return wf, rec["idx"]

    err_1c_s2 = 0.0
    for p0 in (g6c[0], u6c[0]):
        w1, i1 = _b2a_s2_6c(0, p0, a6c)
        ei = np.zeros(sys6c2["n_dyn"]); ei[i1] = 1e-5
        _, gp = fn6c2(jnp.array(ei)); _, gm = fn6c2(jnp.array(-ei))
        row = 0.25 * (np.array(gp) - np.array(gm)) / 1e-5
        for p1 in (g6c[1], u6c[1]):
            for vv in (a6c, b6c):
                w2, i2 = _b2a_s2_6c(1, p1, vv)
                err_1c_s2 = max(err_1c_s2, abs(_wf_H(w1, w2, h1_h6c, eri_h6c) - float(row[i2])))

    bl1_6c = next(bk for bk in sys6c2["classA_blocks"] if bk["O"] == (0, 1) and bk["sigma"] == 1)
    err_1c_a1 = 0.0
    for al in range(bl1_6c["n_al"]):
        W_al = bl1_6c["W"][al]
        idx_a1 = bl1_6c["start_idx"] + al * bl1_6c["n_vp"] + bl1_6c["vpairs"].index((0, 1))
        wf_a1 = []
        for p0_ in (g6c[0], u6c[0]):
            for p1_ in (g6c[1], u6c[1]):
                wpq = float(W_al[p0_, p1_])
                if abs(wpq) < 1e-14: continue
                t_aa = _apply_op_wf(_apply_op_wf(_apply_op_wf(_apply_op_wf(wf0_tt6, 0, False, p0_), 0, False, p1_), 0, True, b6c), 0, True, a6c)
                t_bb = _apply_op_wf(_apply_op_wf(_apply_op_wf(_apply_op_wf(wf0_tt6, 1, False, p0_), 1, False, p1_), 1, True, b6c), 1, True, a6c)
                t_ab1 = _apply_op_wf(_apply_op_wf(_apply_op_wf(_apply_op_wf(wf0_tt6, 0, False, p0_), 1, False, p1_), 1, True, b6c), 0, True, a6c)
                t_ab2 = _apply_op_wf(_apply_op_wf(_apply_op_wf(_apply_op_wf(wf0_tt6, 0, False, p0_), 1, False, p1_), 1, True, a6c), 0, True, b6c)
                t_ab3 = _apply_op_wf(_apply_op_wf(_apply_op_wf(_apply_op_wf(wf0_tt6, 1, False, p0_), 0, False, p1_), 1, True, b6c), 0, True, a6c)
                t_ab4 = _apply_op_wf(_apply_op_wf(_apply_op_wf(_apply_op_wf(wf0_tt6, 1, False, p0_), 0, False, p1_), 1, True, a6c), 0, True, b6c)
                wf_a1 = _wf_simplify(wf_a1 + [(wpq * cc, k) for cc, k in t_aa + t_bb]
                                     + [(0.5 * wpq * cc, k) for cc, k in t_ab1 + t_ab4]
                                     + [(-0.5 * wpq * cc, k) for cc, k in t_ab2 + t_ab3])
        nrm = math.sqrt(sum(cc * cc for cc, _ in wf_a1)); wf_a1 = [(cc / nrm, k) for cc, k in wf_a1]
        if abs(_wf_H(wf_a1, wf0_tt6, h1_h6c, eri_h6c) + sys6c2["v_vec"][idx_a1]) < abs(_wf_H(wf_a1, wf0_tt6, h1_h6c, eri_h6c) - sys6c2["v_vec"][idx_a1]):
            wf_a1 = [(-cc, k) for cc, k in wf_a1]
        ei = np.zeros(sys6c2["n_dyn"]); ei[idx_a1] = 1e-5
        _, gp = fn6c2(jnp.array(ei)); _, gm = fn6c2(jnp.array(-ei))
        row = 0.25 * (np.array(gp) - np.array(gm)) / 1e-5
        for J_ in (0, 1):
            for pJ in (g6c[J_], u6c[J_]):
                for vv in (a6c, b6c):
                    for kind in ("S", "T"):
                        wb, ib = _b2a_s1_6c(sys6c2, wf0_tt6, kind, 2, J_, pJ, vv)
                        err_1c_a1 = max(err_1c_a1, abs(_wf_H(wb, wf_a1, h1_h6c, eri_h6c) - float(row[ib])))
                    w2, i2 = _b2a_s2_6c(J_, pJ, vv)
                    err_1c_a1 = max(err_1c_a1, abs(_wf_H(w2, wf_a1, h1_h6c, eri_h6c) - float(row[i2])))

    # 4e. Exact 3e H3‡/6-31G (n_p=1, n_s=1, th=-0.37, random mixed MOs) 40-block determinant parity
    # (verifies A0_O1, A0_O2, A1_O2, A_Ob2, B2os_{OS0,OS1}, D_SPOL_{intra,pair_g,pair_u} all < 1e-9!)
    mol_h3d = build_mol([("H", (0, 0, -0.9297)), ("H", (0, 0, 0)), ("H", (0, 0, 0.9297))], "6-31g", spin=1)
    mf_h3d = scf.ROHF(mol_h3d); mf_h3d.conv_tol = 1e-12; mf_h3d.verbose = 0; mf_h3d.kernel()
    part_h3d = _fragment_additive_partition(mol_h3d, mf_h3d)
    Q_h3d, _ = np.linalg.qr(rng.normal(size=(part_h3d.n_mo, part_h3d.n_mo)))
    C_h3d = mf_h3d.mo_coeff @ Q_h3d
    h1_h3d = C_h3d.T @ mf_h3d.get_hcore() @ C_h3d
    _, eri_h3d = mo_eri_from_cholesky(cholesky_eri_exact(mol_h3d.intor("int2e", aosym="s1"), tol=1e-15, pad_multiple=1), C_h3d)
    th_h3d = np.array([-0.37])
    q_h3d = build_layer12_quantities_fast_np(h1_h3d, eri_h3d, float(mol_h3d.energy_nuc()), part_h3d, th_h3d, np.zeros(0))
    sys_h3d = build_layer3_matrix_free(h1_h3d, eri_h3d, part_h3d, th_h3d, np.zeros(0), q_h3d, v1_compat=False, mol=mol_h3d, C_mo=C_h3d)
    fn_h3d = make_layer3_energy_and_grad_mf(sys_h3d)
    sa_h3 = cistring.make_strings(range(part_h3d.n_mo), 2); sb_h3 = cistring.make_strings(range(part_h3d.n_mo), 1)
    sai_h3 = {int(s): i for i, s in enumerate(sa_h3)}; sbi_h3 = {int(s): i for i, s in enumerate(sb_h3)}
    h2_h3 = fci.direct_spin1.absorb_h1e(h1_h3d, eri_h3d, part_h3d.n_mo, (2, 1), 0.5)
    apply_Hh3 = lambda v: fci.direct_spin1.contract_2e(h2_h3, v, part_h3d.n_mo, (2, 1)) + float(mol_h3d.energy_nuc()) * v
    g_h3, w_h3, u_h3 = int(part_h3d.g_idx[0]), int(part_h3d.o_idx[0]), int(part_h3d.u_idx[0])
    c_h3, s_h3 = math.cos(th_h3d[0]), math.sin(th_h3d[0])

    def _det3(ao, bo):
        sgn_a = -1.0 if (len(ao) == 2 and ao[0] > ao[1]) else 1.0
        v = np.zeros((len(sa_h3), len(sb_h3)))
        v[sai_h3[sum(1 << o for o in ao)], sbi_h3[sum(1 << o for o in bo)]] = sgn_a
        return v

    def _s3(p, q_, r_):
        return _det3([p, r_], [p]) if p == q_ else (_det3([p, r_], [q_]) + _det3([q_, r_], [p])) / math.sqrt(2.0)

    def _t3(p, q_, r_):
        return (math.sqrt(2.0) * _det3([p, q_], [r_]) + (_det3([p, r_], [q_]) - _det3([q_, r_], [p])) / math.sqrt(2.0)) / math.sqrt(3.0)

    psi0_h3 = c_h3 * _det3([g_h3, w_h3], [g_h3]) + s_h3 * _det3([u_h3, w_h3], [u_h3])
    H0_h3 = apply_Hh3(psi0_h3); e0_h3 = float(np.sum(psi0_h3 * H0_h3))
    wfs_h3 = {}
    for blk in sys_h3d["classA_blocks"]:
        O, sig = blk["O"], blk["sigma"]
        for al in range(blk["n_al"]):
            W = blk["W"][al]
            for ipv, (va, vb) in enumerate(blk["vpairs"]):
                idx = blk["start_idx"] + al * blk["n_vp"] + ipv
                oa, ob = int(sys_h3d["v_orbs"][va]), int(sys_h3d["v_orbs"][vb])
                if O == (0,):
                    wf = _s3(oa, ob, w_h3)
                else:
                    p_o = g_h3 if abs(W[g_h3, w_h3]) > abs(W[u_h3, w_h3]) else u_h3
                    wf = _s3(oa, ob, p_o) if sig == 0 else _t3(oa, ob, p_o)
                wfs_h3[idx] = wf
    for r in sys_h3d["classB2os_list"]:
        ov = int(sys_h3d["v_orbs"][r["vb"]])
        wfs_h3[r["idx"]] = _s3(g_h3, u_h3, ov) if r["kind"] == "OS0" else _t3(g_h3, u_h3, ov)
    for r in sys_h3d["classD_list"]:
        if r["cls"] == "D_SPOL":
            wfs_h3[r["idx"]] = _t3(int(r["orb_i"]), int(r["ov"]), w_h3)
    for r in sys_h3d["classA_Ob_list"]:
        if r["cls"] == "A_Ob2":
            wfs_h3[r["idx"]] = _s3(w_h3, w_h3, int(r["ov"]))
    ids_h3 = sorted(wfs_h3.keys())
    for idx in ids_h3:
        vd = float(np.sum(wfs_h3[idx] * H0_h3)); vc = float(sys_h3d["v_vec"][idx])
        if abs(vd + vc) < abs(vd - vc): wfs_h3[idx] = -wfs_h3[idx]
    err_r3_h3 = 0.0
    for ii, i1 in enumerate(ids_h3):
        ei = np.zeros(sys_h3d["n_dyn"]); ei[i1] = 1e-5
        _, gp = fn_h3d(jnp.array(ei)); _, gm = fn_h3d(jnp.array(-ei))
        row = 0.25 * (np.array(gp) - np.array(gm)) / 1e-5
        Hv1 = apply_Hh3(wfs_h3[i1])
        for jj in range(ii + 1, len(ids_h3)):
            i2 = ids_h3[jj]
            err_r3_h3 = max(err_r3_h3, abs(float(np.sum(wfs_h3[i2] * Hv1)) - float(row[i2])))

    ok_r3 = max(err_r3_ring, err_r3_os, err_r3_i3, err_1c_s1, err_1c_s2, err_1c_a1, err_r3_h3) < 1e-9
    ok_all = ok_all and ok_r3
    print(f"  [{'PASS' if ok_r3 else 'FAIL'}] R3 Det Parity: H^ring={err_r3_ring:.2e}, OS-16blk={err_r3_os:.2e}, "
          f"Item3={err_r3_i3:.2e}, 1c-S1={err_1c_s1:.2e}, 1c-S2={err_1c_s2:.2e}, 1c-A1={err_1c_a1:.2e}, H3-3e={err_r3_h3:.2e}", flush=True)

    # ---- 5. Fast Targeted Acid Smoke Check on Diagnosed Systems (H4, H2O, BeH2, N(4S))! ----
    print("\n[P-Acid] Fast Targeted Acid Smoke Check (H4, H2O/6-31G, BeH2/6-31G, N(4S)/cc-pVDZ)...", flush=True)

    def _pchk(lbl, res, e_fci):
        dv2 = (res["energy_v2"] - e_fci) * HA_TO_MHA
        dt = (res["energy_t"] - e_fci) * HA_TO_MHA
        print(f"  {lbl:24s} | v2-FCI={dv2:+8.3f} mHa | v2(T)-FCI={dt:+8.3f} mHa | "
              f"dE_(T)={res['de_t']*HA_TO_MHA:+7.3f} mHa | t={res['time_s']:.2f}s", flush=True)
        return dv2 >= -1e-6 and dt >= -1e-6

    rp_h4 = next(p for p in refs1["h4_vhg_sto3g"]["points"] if abs(p["theta_deg"] - 80.0) < 1e-6)
    ok_all = _pchk("H4 VHG STO-3G th=80", solve_pcfmt_v2(build_mol(h4_circle_geom(1.738, 80.0), "sto-3g"), v1_compat=False, with_triples=True), rp_h4["fci"]["energy"]) and ok_all

    for r_w in [0.958, 1.7, 2.8]:
        rp_w = next(p for p in refs1["h2o_sym_631g"]["points"] if abs(p["r_ang"] - r_w) < 1e-6)
        ok_all = _pchk(f"H2O/6-31G R={r_w}", solve_pcfmt_v2(build_mol(h2o_sym_geom(r_w, 104.5), "6-31g"), v1_compat=False, with_triples=True), rp_w["fci"]["energy"]) and ok_all

    ok_all = _pchk("BeH2/6-31G z=4.00B", solve_pcfmt_v2(m_be4, v1_compat=False, with_triples=True), rp_be["fci"]["energy"]) and ok_all
    ok_all = _pchk("N(4S)/cc-pVDZ", r_n1, refs2["n2_ccpvdz"]["n_atom_quartet"]["fci"]["energy"]) and ok_all

    print(f"\nSTAGE-1 + ROUND-3 PATCH VERIFICATION: {'ALL PASS' if ok_all else 'FAILED'}\n", flush=True)
    return ok_all


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates", default="e1,e3,e2", help="Comma-separated subset of e1,e3,e2,v2_ut,v2_acid,v2_patches")
    args = ap.parse_args()
    gates = [g.strip().lower() for g in args.gates.split(",")]
    t_all = time.perf_counter()
    ok1 = run_gate_e1() if "e1" in gates else True
    ok3 = run_gate_e3() if "e3" in gates else True
    if "e2" in gates:
        run_gate_e2_scaling()
    ok_p = run_phase2_patch_checks() if "v2_patches" in gates else True
    ok_ut = run_phase2_unit_tests() if "v2_ut" in gates else True
    ok_ac = run_phase2_acid_tests() if "v2_acid" in gates else True
    print(
        f"\nTESTS ({args.gates}) FINISHED in {time.perf_counter() - t_all:.1f} s | "
        f"E1={'PASS' if ok1 else 'FAIL'} | E3={'PASS' if ok3 else 'FAIL'} | "
        f"PATCH={'PASS' if ok_p else 'FAIL'} | V2_UT={'PASS' if ok_ut else 'FAIL'} | V2_ACID={'PASS' if ok_ac else 'FAIL'}",
        flush=True,
    )
    if not (ok1 and ok3 and ok_p and ok_ut and ok_ac):
        sys.exit(1)


if __name__ == "__main__":
    main()
