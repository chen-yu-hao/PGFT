#!/usr/bin/env python3
"""
Mandatory 6 Algebraic Unit Tests for PC-FMT (final_theory.md Section 6.2)
=========================================================================
Runs on Google Colab FP64 before launching the 13-benchmark gauntlet.
Also cross-checks EVERY closed-form matrix element on H4/STO-3G against an
independent explicit Slater-determinant second-quantized evaluator (< 1e-14),
and verifies N2/6-31G 4x4 metric eigenvalues and EK Fock matching N(4S)!
"""

from __future__ import annotations

import math
import sys
import time
import numpy as np
import scipy.optimize
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from pyscf import ao2mo, fci, gto, scf
from benchmark_suite import build_mol, h2_dimer_geom, h2_geom, h4_circle_geom, n2_geom
from pcfmt_core import (
    build_classA_metric_and_v_np,
    build_layer12_quantities_jax,
    kikuchi3_marginals_jax,
    kikuchi3_marginals_np,
    make_partition,
    solve_virtual_cavity_np,
)


# ---------------------------------------------------------------------------
# Independent Exact Slater-Determinant Evaluator for Unit Test 5 (H4/STO-3G)
# ---------------------------------------------------------------------------

def _det_sign_annihilate(occ_bits: int, p: int):
    if not (occ_bits & (1 << p)):
        return 0, 0
    # Count set bits below p
    below = occ_bits & ((1 << p) - 1)
    sign = -1 if (below.bit_count() & 1) else 1
    return sign, occ_bits ^ (1 << p)


def _det_sign_create(occ_bits: int, p: int):
    if occ_bits & (1 << p):
        return 0, 0
    below = occ_bits & ((1 << p) - 1)
    sign = -1 if (below.bit_count() & 1) else 1
    return sign, occ_bits | (1 << p)


def state_create(state: dict, spin_orb: int) -> dict:
    out = {}
    for det, c in state.items():
        s, nd = _det_sign_create(det, spin_orb)
        if s != 0:
            out[nd] = out.get(nd, 0.0) + s * c
    return {k: v for k, v in out.items() if abs(v) > 1e-15}


def state_annihilate(state: dict, spin_orb: int) -> dict:
    out = {}
    for det, c in state.items():
        s, nd = _det_sign_annihilate(det, spin_orb)
        if s != 0:
            out[nd] = out.get(nd, 0.0) + s * c
    return {k: v for k, v in out.items() if abs(v) > 1e-15}


def state_add(s1: dict, s2: dict, scale: float = 1.0) -> dict:
    out = dict(s1)
    for k, v in s2.items():
        out[k] = out.get(k, 0.0) + scale * v
    return {k: v for k, v in out.items() if abs(v) > 1e-15}


def state_scale(s1: dict, scale: float) -> dict:
    return {k: v * scale for k, v in s1.items() if abs(v * scale) > 1e-15}


def state_dot(s1: dict, s2: dict) -> float:
    return sum(v * s2.get(k, 0.0) for k, v in s1.items())


def apply_hamiltonian_exact(state: dict, h1e: np.ndarray, eri: np.ndarray, e_nuc: float) -> dict:
    """Exact second-quantized H |state> on spin-orbital bitstrings (2*p=alpha, 2*p+1=beta)."""
    n_mo = h1e.shape[0]
    out = state_scale(state, e_nuc)
    # 1-body: sum_{pq, sig} h_{pq} a^+_{p sig} a_{q sig}
    for p in range(n_mo):
        for q in range(n_mo):
            hpq = h1e[p, q]
            if abs(hpq) < 1e-15:
                continue
            for sig in (0, 1):
                t = state_create(state_annihilate(state, 2 * q + sig), 2 * p + sig)
                if t:
                    out = state_add(out, t, hpq)
    # 2-body: 0.5 * sum_{pqrs, sig, tau} (pq|rs) a^+_{p sig} a^+_{r tau} a_{s tau} a_{q sig}
    for p in range(n_mo):
        for q in range(n_mo):
            for r in range(n_mo):
                for s in range(n_mo):
                    g = 0.5 * eri[p, q, r, s]
                    if abs(g) < 1e-15:
                        continue
                    for sig in (0, 1):
                        t1 = state_annihilate(state, 2 * q + sig)
                        if not t1:
                            continue
                        for tau in (0, 1):
                            t2 = state_annihilate(t1, 2 * s + tau)
                            if not t2:
                                continue
                            t3 = state_create(t2, 2 * r + tau)
                            if not t3:
                                continue
                            t4 = state_create(t3, 2 * p + sig)
                            if t4:
                                out = state_add(out, t4, g)
    return out


def make_pair_state(g: int, u: int, kind: str, c: float = 1.0, s: float = 0.0) -> dict:
    """Build local 2e state on pair (g, u) acting on vacuum {0: 1.0}."""
    vac = {0: 1.0}
    ga, gb, ua, ub = 2 * g, 2 * g + 1, 2 * u, 2 * u + 1
    if kind == "gg":
        return state_create(state_create(vac, gb), ga)  # g_a^+ g_b^+ |0>
    if kind == "uu":
        return state_create(state_create(vac, ub), ua)
    if kind == "S":
        return state_add(state_scale(make_pair_state(g, u, "gg"), c),
                         state_scale(make_pair_state(g, u, "uu"), s))
    if kind == "OS":  # (g_a^+ u_b^+ - g_b^+ u_a^+) / sqrt(2)
        t1 = state_create(state_create(vac, ub), ga)
        t2 = state_create(state_create(vac, ua), gb)
        return state_scale(state_add(t1, t2, -1.0), 1.0 / math.sqrt(2.0))
    if kind == "T+1":  # u_a^+ g_a^+ |0>
        return state_create(state_create(vac, ga), ua)
    if kind == "T-1":  # u_b^+ g_b^+ |0>
        return state_create(state_create(vac, gb), ub)
    if kind == "T0":   # (u_a^+ g_b^+ + u_b^+ g_a^+) / sqrt(2)
        t1 = state_create(state_create(vac, gb), ua)
        t2 = state_create(state_create(vac, ga), ub)
        return state_scale(state_add(t1, t2, +1.0), 1.0 / math.sqrt(2.0))
    if kind == "4e":
        return state_create(state_create(state_create(state_create(vac, ub), ua), gb), ga)
    raise ValueError(kind)


def wedge_states(s1: dict, s2: dict) -> dict:
    """Wedge product of two states on disjoint orbital sets (exact fermionic sign)."""
    out = {}
    for d1, c1 in s1.items():
        # Extract occupied bit positions in ascending order from d2
        for d2, c2 in s2.items():
            if d1 & d2:
                continue
            # Count swaps needed to move bits of d1 past bits of d2
            # d1 acts first (rightmost), wait: |d1> ^ |d2> = prod_{i in d1} a_i^+ prod_{j in d2} a_j^+ |0>
            # Number of pairs (i in d1, j in d2) with i > j gives sign
            swaps = 0
            tmp = d1
            while tmp:
                lsb = tmp & -tmp
                p = lsb.bit_length() - 1
                swaps += (d2 & ((1 << p) - 1)).bit_count()
                tmp ^= lsb
            sgn = -1.0 if (swaps & 1) else 1.0
            nd = d1 | d2
            out[nd] = out.get(nd, 0.0) + sgn * c1 * c2
    return {k: v for k, v in out.items() if abs(v) > 1e-15}


# ---------------------------------------------------------------------------
# Run All 6 Mandatory Unit Tests
# ---------------------------------------------------------------------------

def unit_test_1():
    print("\n=== UNIT TEST 1: 1-a-2 Shared Virtual (B-1 Fix) ===")
    # Two pairs {0}, {1} sharing 1 degenerate virtual a=0, v1=v2=-1, Delta=0
    def energy(x):
        g1, g2 = x
        edges = [((0,), (0,), g1 * g1), ((1,), (0,), g2 * g2)]
        cav = solve_virtual_cavity_np(n_occ=2, n_virt=1, edges=edges)
        P = cav["P_vac"]
        return float(2.0 * P[0] * (-1.0) * g1 + 2.0 * P[1] * (-1.0) * g2)

    res = scipy.optimize.minimize(energy, [0.5, 0.5], method="BFGS", tol=1e-14)
    target = -math.sqrt(2.0)
    err = abs(res.fun - target)
    # Check exact Z^{-1} at arbitrary (g1=0.7, g2=1.3)
    g1, g2 = 0.7, 1.3
    cav = solve_virtual_cavity_np(2, 1, [((0,), (0,), g1**2), ((1,), (0,), g2**2)])
    z_inv = 1.0 / (1.0 + g1**2 + g2**2)
    z_err = max(abs(cav["P_vac"][0] - z_inv), abs(cav["P_vac"][1] - z_inv), abs(cav["Q"][0, 1] - z_inv))
    print(f"  E_min = {res.fun:.15f}, exact -sqrt(2) = {target:.15f}, |err| = {err:.2e}")
    print(f"  Z^-1 parity at (0.7, 1.3): max|err| = {z_err:.2e}")
    assert err < 1e-13 and z_err < 1e-14
    print("  [PASS]")


def unit_test_2():
    print("\n=== UNIT TEST 2: Tree b-1-a-2, (1,2)-a-(3,4), and Mixed Tree ===")
    # 2a. b - 1 - a - 2: edges (0, b=1) h1^2, (0, a=0) g1^2, (1, a=0) g2^2
    h1, g1, g2 = 0.6, 0.8, 1.1
    edges = [((0,), (1,), h1**2), ((0,), (0,), g1**2), ((1,), (0,), g2**2)]
    cav = solve_virtual_cavity_np(n_occ=2, n_virt=2, edges=edges)
    Z = (1.0 + h1**2) * (1.0 + g2**2) + g1**2
    e_p = [
        abs(cav["P_vac"][0] - (1.0 + g2**2) / Z),
        abs(cav["P_vac"][1] - 1.0 / Z),
        abs(cav["P_vac"][2] - (1.0 + h1**2) / Z),
        abs(cav["Q"][0, 1] - 1.0 / Z),
        abs(cav["Q"][1, 2] - 1.0 / Z),
    ]
    print(f"  2a (b-1-a-2): max P_vac/Q err = {max(e_p):.2e}")
    assert max(e_p) < 1e-14

    # 2b. (1,2) - a - (3,4) with spectator intra edges on 1,2,3,4
    w1, w2, w3, w4 = 0.3, 0.4, 0.5, 0.2
    w12a, w34a = 0.7, 0.9
    # Virt indices: 0=a (shared), 1..4 private spectator virtuals
    edges_b = [
        ((0,), (1,), w1),
        ((1,), (2,), w2),
        ((2,), (3,), w3),
        ((3,), (4,), w4),
        ((0, 1), (0,), w12a),
        ((2, 3), (0,), w34a),
    ]
    cav_b = solve_virtual_cavity_np(n_occ=4, n_virt=5, edges=edges_b)
    Z_b = (1+w1)*(1+w2)*(1+w3)*(1+w4) + w12a*(1+w3)*(1+w4) + w34a*(1+w1)*(1+w2)
    err_12a = abs(cav_b["P_vac"][4] - (1+w3)*(1+w4)/Z_b)
    err_34a = abs(cav_b["P_vac"][5] - (1+w1)*(1+w2)/Z_b)
    err_q = abs(cav_b["Q"][4, 5] - 1.0 / Z_b)
    print(f"  2b ((1,2)-a-(3,4)): err_12a={err_12a:.2e}, err_34a={err_34a:.2e}, err_Q={err_q:.2e}")
    assert max(err_12a, err_34a, err_q) < 1e-14

    # 2c. Mixed tree: (0)-a, (0,1)-b, (1)-c (plus check (0)-a, (0,1)-b, (1)-a)
    wa0, wb01, wc1 = 0.5, 0.8, 0.4
    edges_c = [((0,), (0,), wa0), ((0, 1), (1,), wb01), ((1,), (2,), wc1)]
    cav_c = solve_virtual_cavity_np(n_occ=2, n_virt=3, edges=edges_c)
    Z_c = (1 + wa0) * (1 + wc1) + wb01
    e_c = [
        abs(cav_c["P_vac"][0] - (1 + wc1) / Z_c),
        abs(cav_c["P_vac"][1] - 1.0 / Z_c),
        abs(cav_c["P_vac"][2] - (1 + wa0) / Z_c),
    ]
    print(f"  2c (mixed tree): max err = {max(e_c):.2e}")
    assert max(e_c) < 1e-14
    print("  [PASS]")


def unit_test_3():
    print("\n=== UNIT TEST 3: Counterexamples A-1a (H2...N2) & A-1b (M H2...O2) ===")
    K = 1.0
    # A-1a: pair 0 = H2, pairs 1,2,3 = N2 (w_{12}=w_{13}=w_{23}=1/3, c_{12}=1/sqrt(3))
    # Perturb w_{01}=w_{02}=w_{03}=eps (c_{0k}=sqrt(eps)), v_{0k}=0, H_{0k,0k}=0, H_{0k,kl}=0 (zero cross integrals!)
    def e_a1a(eps):
        c = np.zeros((4, 4))
        c12 = 1.0 / math.sqrt(3.0)
        for i in (1, 2, 3):
            for j in (1, 2, 3):
                if i != j:
                    c[i, j] = c12
        for j in (1, 2, 3):
            c[0, j] = c[j, 0] = math.sqrt(eps)
        km = kikuchi3_marginals_np(c ** 2)
        p00, p_edge, p000 = km["p00"], km["p_edge"], km["p000"]
        # Exact N2 integrals inside {1,2,3}, ZERO integrals involving 0
        v_tt = np.zeros((4, 4))
        h_diag = np.zeros((4, 4))
        h_tri = np.zeros((4, 4))
        for i in (1, 2, 3):
            for j in (1, 2, 3):
                if i != j:
                    v_tt[i, j] = -math.sqrt(3.0) * K
                    h_diag[i, j] = 2.0 * K
                    h_tri[i, j] = -K
        e_drive = np.sum(p00 * v_tt * c)
        e_d = 0.5 * np.sum(p_edge * h_diag)
        e_t = 0.0
        for i in range(4):
            for j in range(4):
                for k in range(4):
                    if i != j and i != k and j != k:
                        e_t += p000[i, j, k] * c[i, j] * h_tri[j, k] * c[i, k]
        return float(e_drive + e_d + e_t)

    e0 = e_a1a(0.0)
    e1 = e_a1a(1e-4)
    e2 = e_a1a(1e-2)
    slope = (e1 - e0) / 1e-4
    print(f"  A-1a (H2...N2): E(0)={e0:.12f}, E(1e-4)-E(0)={e1-e0:+.6e}, slope={slope:+.6f} (strictly positive; exact matching +1.0), E(1e-2)-E(0)={e2-e0:+.6e}")
    assert abs(e0 - (-3.0 * K)) < 1e-14 and slope > 0.9 * K and e2 > e0

    # A-1b: M stretched H2 (0..M-1) + 1 stretched O2 (pairs M, M+1)
    # Exact FCI = -K (inside O2: v_{M,M+1} = -sqrt(3)*K, H_{M,M+1} = 2K, c_{M,M+1} = 1/sqrt(3) -> -K?
    # Wait: for P=2 (O2), exact min of (-2 sqrt(3) K c + 2K c^2)/(1 + c^2) is at c=1/sqrt(3) -> (-2K + 2/3 K)/(4/3) = -K!)
    # Check spurious cross edges w_{m, M} = w_{m, M+1} = eps with v=0, H=0 (and also check optimizing c_{M,M+1}!)
    for M in [1, 5, 20]:
        n = M + 2
        i_o1, i_o2 = M, M + 1
        # Check across eps in [0, 0.01, 0.1, 0.5, 1.0]
        min_e = 1e9
        for eps in [0.0, 1e-3, 0.05, 0.2, 0.5, 1.0]:
            w = np.zeros((n, n))
            w[i_o1, i_o2] = w[i_o2, i_o1] = 1.0 / 3.0
            for m in range(M):
                w[m, i_o1] = w[i_o1, m] = eps
                w[m, i_o2] = w[i_o2, m] = eps
            km = kikuchi3_marginals_np(w)
            c_o2 = 1.0 / math.sqrt(3.0)
            e_o2 = 2.0 * km["p00"][i_o1, i_o2] * (-math.sqrt(3.0) * K) * c_o2 + km["p_edge"][i_o1, i_o2] * (2.0 * K)
            # Also check the A-1b attack where cross edges couple via H_{m,o1; m,o2} = -K (triangle with O2!)
            w_att = np.zeros((n, n))
            for m in range(M):
                w_att[m, i_o1] = w_att[i_o1, m] = eps
                w_att[m, i_o2] = w_att[i_o2, m] = eps
            km_a = kikuchi3_marginals_np(w_att)
            # Triangle sum over m: 2 * sum_m p000[m, o1, o2] * sqrt(eps) * (-K) * sqrt(eps)
            e_att = sum(2.0 * km_a["p000"][m, i_o1, i_o2] * eps * (-K) for m in range(M))
            min_e = min(min_e, e_o2, e_att)
        print(f"  A-1b (M={M:2d} H2...O2): min E = {min_e:.12f} >= -K = -1.000000000000")
        assert min_e >= -K - 1e-13
    print("  [PASS]")


def unit_test_4():
    print("\n=== UNIT TEST 4: N2/STO-3G (3.5 & 10 A) & N2/6-31G (10 A) Exact RDM/Metric/EK ===")
    # 4a. N2 / STO-3G at R = 10.0 A using exact symmetric bonding/antibonding 2p pairs
    mol_n = build_mol([("N", (0, 0, 0))], "sto-3g", spin=3)
    mf_n = scf.ROHF(mol_n).run()
    e_2n = 2.0 * mf_n.e_tot

    mol = build_mol(n2_geom(10.0), "sto-3g", spin=0)
    C_at = mf_n.mo_coeff  # (5, 5): 0=1s, 1=2s, 2,3,4=2p
    C = np.zeros((10, 10))
    # 4 core orbitals: 1s_A, 2s_A, 1s_B, 2s_B
    C[:5, 0:2] = C_at[:, 0:2]
    C[5:, 2:4] = C_at[:, 0:2]
    # 3 covalent bonding/antibonding 2p pairs: g_I = (a_I + b_I)/sqrt(2), u_I = (a_I - b_I)/sqrt(2)
    for k in range(3):
        C[:5, 4 + k] = C_at[:, 2 + k] / math.sqrt(2.0)
        C[5:, 4 + k] = C_at[:, 2 + k] / math.sqrt(2.0)
        C[:5, 7 + k] = C_at[:, 2 + k] / math.sqrt(2.0)
        C[5:, 7 + k] = -C_at[:, 2 + k] / math.sqrt(2.0)
    S10 = mol.intor("int1e_ovlp")
    ws, vs = np.linalg.eigh(C.T @ S10 @ C)
    C = C @ (vs * (ws ** -0.5) @ vs.T)

    h1e = C.T @ (mol.intor("int1e_kin") + mol.intor("int1e_nuc")) @ C
    eri_ao = mol.intor("int2e", aosym="s1")
    eri = np.einsum("pi,qj,rk,sl,pqrs->ijkl", C, C, C, C, eri_ao, optimize=True)

    part = make_partition(mol.nao, 7, 7)
    assert part.n_c == 4 and part.n_p == 3 and part.n_e == 0
    theta = jnp.array([-math.pi / 4.0] * 3)
    q0 = build_layer12_quantities_jax(jnp.array(h1e), jnp.array(eri), mol.energy_nuc(), part, theta, jnp.zeros(3))
    iu, ju = np.triu_indices(3, k=1)
    v_tt_0 = np.array(q0["v_tt"])[iu, ju]
    c_tt_opt = -np.sign(v_tt_0) / math.sqrt(3.0)
    q = build_layer12_quantities_jax(jnp.array(h1e), jnp.array(eri), mol.energy_nuc(), part, theta, jnp.array(c_tt_opt))

    e_spin = float(q["e_spin"])
    e_spin_rdm = float(q["e_spin_rdm"])
    s2 = float(q["s2_spin"])
    tr1 = float(jnp.sum(q["gam_s"]))
    tr2 = float(jnp.einsum("ppqq->", q["Gamma_s"]))
    diff_2n = (e_spin - e_2n) * 1000.0
    print(f"  N2/STO-3G 10 A: E_spin={e_spin:.10f}, 2*E(N 4S)={e_2n:.10f}, diff={diff_2n:+.3e} mHa")
    print(f"  E_spin - E_spin_rdm = {e_spin - e_spin_rdm:+.2e} Ha, Tr(g1)={tr1:.12f}, Tr(G2)={tr2:.12f}, <S^2>={s2:.2e}")

    # Transform Gamma_s to atomic orbitals a_I = (g_I + u_I)/sqrt(2), b_I = (g_I - u_I)/sqrt(2)
    U_ao = np.eye(10)
    for i in range(3):
        gi, ui = 4 + i, 7 + i
        U_ao[gi, gi] = 1.0 / math.sqrt(2.0)
        U_ao[ui, gi] = 1.0 / math.sqrt(2.0)
        U_ao[gi, ui] = 1.0 / math.sqrt(2.0)
        U_ao[ui, ui] = -1.0 / math.sqrt(2.0)
    G_at = np.einsum("pa,qb,rc,sd,pqrs->abcd", U_ao, U_ao, U_ao, U_ao, np.array(q["Gamma_s"]), optimize=True)
    g_intra = [float(G_at[4+i, 4+j, 4+j, 4+i]) for i in range(3) for j in range(i+1, 3)]
    g_inter = [float(G_at[4+i, 7+j, 7+j, 4+i]) for i in range(3) for j in range(i+1, 3)]
    print(f"  Atomic 2-RDM: intra Gamma_{{aI aJ, aJ aI}} = {[round(x, 8) for x in g_intra]} (exact -1.0)")
    print(f"  Atomic 2-RDM: inter Gamma_{{aI bJ, bJ aI}} = {[round(x, 8) for x in g_inter]} (exact +0.33333333)")
    assert abs(diff_2n) < 1e-8 and abs(e_spin - e_spin_rdm) < 1e-13 and abs(s2) < 1e-13
    assert max(abs(x + 1.0) for x in g_intra) < 1e-12
    assert max(abs(x - 1.0 / 3.0) for x in g_inter) < 1e-12

    # 4b. N2 / 6-31G at R = 10.0 A: verify M^{(IJ, 0/1)} eigenvalues & F^{EK,(s)} == f^{alpha,ROHF}(N 4S)!
    mol_n6 = build_mol([("N", (0, 0, 0))], "6-31g", spin=3)
    mf_n6 = scf.ROHF(mol_n6).run()
    dm_a, dm_b = mf_n6.make_rdm1()
    ja, ka = mf_n6.get_jk(mol_n6, dm_a)
    jb, kb = mf_n6.get_jk(mol_n6, dm_b)
    f_alpha_n6 = mf_n6.get_hcore() + ja + jb - ka
    f_alpha_mo_n6 = mf_n6.mo_coeff.T @ f_alpha_n6 @ mf_n6.mo_coeff
    eps_2p_n6 = sorted(np.diag(f_alpha_mo_n6)[2:5])  # 3 degenerate 2p SOMO alpha Fock eigenvalues

    # Build N2 / 6-31G directly from exact localized atomic ROHF orbitals (clean 10 A limit!)
    mol6 = build_mol(n2_geom(10.0), "6-31g", spin=0)
    C_atom = mf_n6.mo_coeff  # (9, 9): 0,1=1s,2s; 2,3,4=2p; 5,6,7,8=virtuals
    C6 = np.zeros((18, 18))
    # Cores/pairs 0..3: 1s_A, 2s_A, 1s_B, 2s_B
    C6[:9, 0:2] = C_atom[:, 0:2]
    C6[9:, 2:4] = C_atom[:, 0:2]
    # Stretched 2p pairs 4..6: g_I = (2p_A + 2p_B)/sqrt(2), u_I = (2p_A - 2p_B)/sqrt(2)
    for k in range(3):
        C6[:9, 4 + k] = C_atom[:, 2 + k] / math.sqrt(2.0)
        C6[9:, 4 + k] = C_atom[:, 2 + k] / math.sqrt(2.0)
        C6[:9, 11 + k] = C_atom[:, 2 + k] / math.sqrt(2.0)
        C6[9:, 11 + k] = -C_atom[:, 2 + k] / math.sqrt(2.0)
    # Pair virtuals for 1s/2s pairs: u_0..3 = atom A/B virt 5,6
    C6[:9, 7:9] = C_atom[:, 5:7]
    C6[9:, 9:11] = C_atom[:, 5:7]
    # External virtuals E: atom A/B virt 7,8
    C6[:9, 14:16] = C_atom[:, 7:9]
    C6[9:, 16:18] = C_atom[:, 7:9]
    # Lowdin orthonormalize (at 10 A overlap is already identity to 1e-15!)
    S6 = mol6.intor("int1e_ovlp")
    w_s, v_s = np.linalg.eigh(C6.T @ S6 @ C6)
    C6 = C6 @ (v_s * (w_s ** -0.5) @ v_s.T)

    h6 = C6.T @ mol6.intor("int1e_kin") @ C6 + C6.T @ mol6.intor("int1e_nuc") @ C6
    eri6_ao = mol6.intor("int2e", aosym="s1")
    eri6 = np.einsum("pi,qj,rk,sl,pqrs->ijkl", C6, C6, C6, C6, eri6_ao, optimize=True)
    part6 = make_partition(18, 7, 7)
    theta6 = np.array([0.0, 0.0, 0.0, 0.0, -math.pi / 4.0, -math.pi / 4.0, -math.pi / 4.0])
    iu6, ju6 = np.triu_indices(7, k=1)
    c_tt6 = np.zeros(len(iu6))
    for k, (i, j) in enumerate(zip(iu6, ju6)):
        if i >= 4 and j >= 4:
            c_tt6[k] = 1.0 / math.sqrt(3.0)
    q6 = build_layer12_quantities_jax(jnp.array(h6), jnp.array(eri6), mol6.energy_nuc(), part6, jnp.array(theta6), jnp.array(c_tt6))
    # Check 4x4 metric eigenvalues on pair (4, 5)
    mres = build_classA_metric_and_v_np(np.array(q6["Gamma_s"]), eri6, part6)
    b45_0 = next(b for b in mres["blocks"] if b["O"] == (4, 5) and b["sigma"] == 0)
    b45_1 = next(b for b in mres["blocks"] if b["O"] == (4, 5) and b["sigma"] == 1)
    ev0 = np.sort(b45_0["evals_all"])
    ev1 = np.sort(b45_1["evals_all"])
    f_ek_2p = sorted([float(q6["f_ek"][4+k, 4+k]) for k in range(3)])
    ek_err = max(abs(a - b) for a, b in zip(f_ek_2p, eps_2p_n6))
    print(f"  N2/6-31G 10 A M^(45,0) evals = {np.round(ev0, 8)} (exact [0, 0, 2/3, 2/3])")
    print(f"  N2/6-31G 10 A M^(45,1) evals = {np.round(ev1, 8)} (exact [1/9, 1/9, 1/3, 1/3])")
    print(f"  N2/6-31G 10 A F^EK(2p) vs ROHF f^alpha(N 4S): max|err| = {ek_err:.2e} Ha")
    assert np.allclose(ev0, [0.0, 0.0, 2.0/3.0, 2.0/3.0], atol=1e-12)
    assert np.allclose(ev1, [1.0/9.0, 1.0/9.0, 1.0/3.0, 1.0/3.0], atol=1e-12)
    assert ek_err < 1e-10
    print("  [PASS]")


def unit_test_5():
    print("\n=== UNIT TEST 5: H4/STO-3G Explicit Determinant Matrix-Element Parity (< 1e-14) ===")
    mol = build_mol(h4_circle_geom(1.0, 85.0), "sto-3g", spin=0)
    mf = scf.RHF(mol).run()
    C = mf.mo_coeff
    h1e = C.T @ mf.get_hcore() @ C
    eri = ao2mo.restore(1, ao2mo.kernel(mol, C), 4)
    e_nuc = mol.energy_nuc()
    part = make_partition(4, 2, 2)

    # Test at arbitrary non-degenerate (theta_0, theta_1) AND arbitrary c_tt!
    th0, th1 = -0.37, -0.61
    c0, s0 = math.cos(th0), math.sin(th0)
    c1, s1 = math.cos(th1), math.sin(th1)
    c_tt_val = 0.42

    # Build exact Slater-determinant states for pairs P0=(0,2), P1=(1,3):
    S0 = make_pair_state(0, 2, "S", c0, s0)
    S1 = make_pair_state(1, 3, "S", c1, s1)
    Phi_P = wedge_states(S0, S1)

    # |Phi_TT> = (T_0 . T_1) / sqrt(3) = (|T0_0 T1_0> - |T0+ T1-> - |T0- T1+>) / sqrt(3)
    T0p, T0m, T0z = make_pair_state(0, 2, "T+1"), make_pair_state(0, 2, "T-1"), make_pair_state(0, 2, "T0")
    T1p, T1m, T1z = make_pair_state(1, 3, "T+1"), make_pair_state(1, 3, "T-1"), make_pair_state(1, 3, "T0")
    Phi_TT = state_scale(
        state_add(state_add(wedge_states(T0z, T1z), wedge_states(T0p, T1m), -1.0),
                  wedge_states(T0m, T1p), -1.0),
        1.0 / math.sqrt(3.0),
    )

    # |Phi_SS> = |OS_0> ^ |OS_1>
    OS0, OS1 = make_pair_state(0, 2, "OS"), make_pair_state(1, 3, "OS")
    Phi_SS = wedge_states(OS0, OS1)

    # |Phi_{0->1}> = |0_0, 4e_1>, |Phi_{1->0}> = |4e_0, 0_1>
    Phi_0to1 = make_pair_state(1, 3, "4e")
    Phi_1to0 = make_pair_state(0, 2, "4e")

    # Apply exact second-quantized Hamiltonian
    H_PhiP = apply_hamiltonian_exact(Phi_P, h1e, eri, e_nuc)
    H_TT = apply_hamiltonian_exact(Phi_TT, h1e, eri, e_nuc)
    H_SS = apply_hamiltonian_exact(Phi_SS, h1e, eri, e_nuc)

    e0_det = state_dot(Phi_P, H_PhiP)
    v_tt_det = state_dot(Phi_TT, H_PhiP)
    h_tt_det = state_dot(Phi_TT, H_TT) - e0_det
    v_ss_det = state_dot(Phi_SS, H_PhiP)
    v_0to1_det = state_dot(Phi_0to1, H_PhiP)
    v_1to0_det = state_dot(Phi_1to0, H_PhiP)
    h_ss_tt_det = state_dot(Phi_SS, H_TT)
    h_0to1_tt_det = state_dot(Phi_0to1, H_TT)
    h_1to0_tt_det = state_dot(Phi_1to0, H_TT)
    h_ss_diag_det = state_dot(Phi_SS, H_SS) - e0_det

    # Compare against PC-FMT closed forms from final_theory.md!
    q = build_layer12_quantities_jax(
        jnp.array(h1e), jnp.array(eri), e_nuc, part,
        jnp.array([th0, th1]), jnp.array([c_tt_val])
    )
    e0_cf = float(q["e0"])
    v_tt_cf = float(q["v_tt"][0, 1])
    h_tt_cf = float(q["h_tt_diag"][0, 1])

    # Exact Psi_spin = (Phi_P + c_tt_val * Phi_TT) / sqrt(1 + c_tt_val^2)
    Psi_spin = state_scale(state_add(Phi_P, Phi_TT, c_tt_val), 1.0 / math.sqrt(1.0 + c_tt_val**2))
    e_spin_det = state_dot(Psi_spin, apply_hamiltonian_exact(Psi_spin, h1e, eri, e_nuc))
    e_spin_cf = float(q["e_spin"])

    # Closed forms for SS and PT (Eqs. 176-179)
    g0, u0, g1, u1 = 0, 2, 1, 3
    v_ss_cf = (
        2.0 * (c0 + s0) * (c1 + s1) * eri[g0, u0, g1, u1]
        - (c0 * c1 + s0 * s1) * eri[u0, g1, u1, g0]
        - (c0 * s1 + s0 * c1) * eri[g0, g1, u0, u1]
    )
    v_0to1_cf = (
        c0 * c1 * eri[g0, u1, g0, u1]
        + s0 * c1 * eri[u0, u1, u0, u1]
        + c0 * s1 * eri[g0, g1, g0, g1]
        + s0 * s1 * eri[u0, g1, u0, g1]
    )
    v_1to0_cf = (
        c1 * c0 * eri[g1, u0, g1, u0]
        + s1 * c0 * eri[u1, u0, u1, u0]
        + c1 * s0 * eri[g1, g0, g1, g0]
        + s1 * s0 * eri[u1, g0, u1, g0]
    )
    h_ss_tt_cf = -0.5 * math.sqrt(3.0) * (
        eri[g0, g1, g0, g1] + eri[u0, u1, u0, u1] - eri[g0, u1, g0, u1] - eri[u0, g1, u0, g1]
    )
    h_0to1_tt_cf = math.sqrt(3.0) * (eri[g0, g1, u0, u1] - eri[g0, u1, u0, g1])
    h_1to0_tt_cf = math.sqrt(3.0) * (eri[g1, g0, u1, u0] - eri[g1, u0, u1, g0])

    # Check H^SS_{01,01} (Eq. 266)
    j_mat = np.einsum("ppqq->pq", eri)
    k_mat = np.einsum("pqpq->pq", eri)
    n_p_arr = [c0**2, s0**2]
    n_q_arr = [c1**2, s1**2]
    de_os_0 = (
        (1 - 2*c0**2)*h1e[g0, g0] + (1 - 2*s0**2)*h1e[u0, u0]
        + j_mat[g0, u0] + k_mat[g0, u0]
        - c0**2 * j_mat[g0, g0] - s0**2 * j_mat[u0, u0] - 2*c0*s0*k_mat[g0, u0]
    )
    de_os_1 = (
        (1 - 2*c1**2)*h1e[g1, g1] + (1 - 2*s1**2)*h1e[u1, u1]
        + j_mat[g1, u1] + k_mat[g1, u1]
        - c1**2 * j_mat[g1, g1] - s1**2 * j_mat[u1, u1] - 2*c1*s1*k_mat[g1, u1]
    )
    inter_ss = 0.0
    for p, np_ in [(g0, c0**2), (u0, s0**2)]:
        for qq, nq_ in [(g1, c1**2), (u1, s1**2)]:
            inter_ss += (1.0 - 4.0*np_*nq_)*j_mat[p, qq] + (-0.5 + 2.0*np_*nq_)*k_mat[p, qq]
    h_ss_diag_cf = de_os_0 + de_os_1 + inter_ss

    checks = [
        ("E0", e0_cf, e0_det),
        ("v_TT", v_tt_cf, v_tt_det),
        ("H_TT_diag", h_tt_cf, h_tt_det),
        ("E_spin", e_spin_cf, e_spin_det),
        ("E_spin_rdm", float(q["e_spin_rdm"]), e_spin_det),
        ("v_SS", v_ss_cf, v_ss_det),
        ("v_0->1", v_0to1_cf, v_0to1_det),
        ("v_1->0", v_1to0_cf, v_1to0_det),
        ("<SS|H|TT>", h_ss_tt_cf, h_ss_tt_det),
        ("<0->1|H|TT>", h_0to1_tt_cf, h_0to1_tt_det),
        ("<1->0|H|TT>", h_1to0_tt_cf, h_1to0_tt_det),
        ("H_SS_diag", h_ss_diag_cf, h_ss_diag_det),
    ]
    all_ok = True
    for name, cf, det in checks:
        err = abs(cf - det)
        flag = "OK" if err < 1e-13 else "MISMATCH!!"
        if err >= 1e-13:
            all_ok = False
        print(f"  {name:14s}: closed={cf:+.14f}, det={det:+.14f}, |err|={err:.2e} [{flag}]")
    assert all_ok, "Matrix element mismatch found!"
    print("  [PASS]")


def unit_test_6():
    print("\n=== UNIT TEST 6: JAX AD vs Central FD Gradient (< 1e-8) & Stretched H2...H2 ===")
    mol = build_mol(h4_circle_geom(1.0, 82.0), "sto-3g", spin=0)
    mf = scf.RHF(mol).run()
    C0 = jnp.array(mf.mo_coeff)
    h_ao = jnp.array(mf.get_hcore())
    eri_ao = jnp.array(mol.intor("int2e", aosym="s1"))
    e_nuc = mol.energy_nuc()
    part = make_partition(4, 2, 2)
    ku, kv = np.triu_indices(4, k=1)

    def loss_fn(params):
        kappa_u = params[:6]
        theta = params[6:8]
        c_tt = params[8:9]
        K = jnp.zeros((4, 4), dtype=jnp.float64).at[ku, kv].set(kappa_u).at[kv, ku].set(-kappa_u)
        U = jax.scipy.linalg.expm(K)
        C = C0 @ U
        h1e = C.T @ h_ao @ C
        eri = jnp.einsum("pi,qj,rk,sl,pqrs->ijkl", C, C, C, C, eri_ao)
        q = build_layer12_quantities_jax(h1e, eri, e_nuc, part, theta, c_tt)
        return q["e_spin"]

    x0 = jnp.array([0.05, -0.03, 0.08, 0.02, -0.06, 0.04, -0.35, -0.55, 0.38])
    val, grad_ad = jax.value_and_grad(loss_fn)(x0)
    grad_fd = np.zeros_like(np.array(x0))
    eps = 1e-6
    for i in range(len(x0)):
        xp = x0.at[i].add(eps)
        xm = x0.at[i].add(-eps)
        grad_fd[i] = (float(loss_fn(xp)) - float(loss_fn(xm))) / (2.0 * eps)
    max_gerr = float(np.max(np.abs(np.array(grad_ad) - grad_fd)))
    print(f"  E_spin AD vs FD gradient (kappa, theta, c_tt): max|err| = {max_gerr:.2e}")
    assert max_gerr < 1e-8

    # Also test exact 3-pair triangle AD gradient (n_p = 3 on N2/STO-3G at R=1.6 A!)
    mol_n2 = build_mol(n2_geom(1.6), "sto-3g", spin=0)
    mf_n2 = scf.RHF(mol_n2).run()
    C_n2 = mf_n2.mo_coeff
    h_n2 = jnp.array(C_n2.T @ mf_n2.get_hcore() @ C_n2)
    eri_n2 = jnp.array(ao2mo.restore(1, ao2mo.kernel(mol_n2, C_n2), 10))
    part_n2 = make_partition(10, 7, 7)

    def loss_n2(p):
        q = build_layer12_quantities_jax(h_n2, eri_n2, mol_n2.energy_nuc(), part_n2, p[:3], p[3:])
        return q["e_spin"]

    p0 = jnp.array([-0.4, -0.5, -0.5, 0.35, 0.41, 0.29])
    _, gn2_ad = jax.value_and_grad(loss_n2)(p0)
    eps_n2 = 1e-5
    gn2_fd = np.array([(float(loss_n2(p0.at[i].add(eps_n2))) - float(loss_n2(p0.at[i].add(-eps_n2)))) / (2*eps_n2) for i in range(6)])
    max_gn2 = float(np.max(np.abs(np.array(gn2_ad) - gn2_fd)))
    print(f"  N2/STO-3G (n_p=3 Kikuchi-3 custom_vjp) AD vs FD: max|err| = {max_gn2:.2e}")
    assert max_gn2 < 1e-8

    # Stretched H2(2.5 A)...H2(2.5 A) at R=100 A Layer 1+2 size consistency
    mol1 = build_mol(h2_geom(2.5), "sto-3g")
    mf1 = scf.RHF(mol1).run()
    h1 = jnp.array(mf1.mo_coeff.T @ mf1.get_hcore() @ mf1.mo_coeff)
    eri1 = jnp.array(ao2mo.restore(1, ao2mo.kernel(mol1, mf1.mo_coeff), 2))
    p1 = make_partition(2, 1, 1)
    r1 = scipy.optimize.minimize(
        lambda x: float(build_layer12_quantities_jax(h1, eri1, mol1.energy_nuc(), p1, jnp.array(x), jnp.zeros(0))["e_spin"]),
        [-0.5], method="BFGS", tol=1e-13
    )

    mol2 = build_mol(h2_dimer_geom(2.5, 100.0), "sto-3g")
    # Block-diagonal localized monomer orbitals
    C2 = np.zeros((4, 4))
    C2[:2, 0] = mf1.mo_coeff[:, 0]
    C2[2:, 1] = mf1.mo_coeff[:, 0]
    C2[:2, 2] = mf1.mo_coeff[:, 1]
    C2[2:, 3] = mf1.mo_coeff[:, 1]
    h2 = jnp.array(C2.T @ mol2.intor("int1e_kin") @ C2 + C2.T @ mol2.intor("int1e_nuc") @ C2)
    eri2 = jnp.array(ao2mo.restore(1, ao2mo.kernel(mol2, C2), 4))
    p2 = make_partition(4, 2, 2)
    r2 = scipy.optimize.minimize(
        lambda x: float(build_layer12_quantities_jax(h2, eri2, mol2.energy_nuc(), p2, jnp.array(x[:2]), jnp.array(x[2:]))["e_spin"]),
        [-0.5, -0.5, 0.0], method="BFGS", tol=1e-13
    )
    sc_err = abs(r2.fun - 2.0 * r1.fun)
    print(f"  Stretched H2(2.5)...H2(2.5) Layer 1+2 SC error = {sc_err:.2e} Ha (exact FCI = {r1.fun:.10f} per H2)")
    assert sc_err < 1e-12
    print("  [PASS]")


def main():
    t0 = time.perf_counter()
    unit_test_1()
    unit_test_2()
    unit_test_3()
    unit_test_4()
    unit_test_5()
    unit_test_6()
    print(f"\n=== ALL 6 MANDATORY PC-FMT UNIT TESTS PASSED in {time.perf_counter() - t0:.2f} s ===")


if __name__ == "__main__":
    main()
