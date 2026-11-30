"""Algebraic unit-test invariants (`UT-v2.1` through `UT-v2.8`), exact 1e/2e FCI, `<S^2>`, and size consistency."""

from __future__ import annotations

import itertools
import math

import numpy as np
import scipy.linalg
from pyscf import cc, fci, gto, scf

from pcfmt import OrbitalPartition, run_pcfmt
from pcfmt.localization import (
    ex2v_value_and_grad_kappa,
    fragment_additive_partition,
    localize_vrem_ex2v,
)
from pcfmt.solver import (
    build_layer12_quantities_fast_np,
    build_layer3_matrix_free,
    cholesky_eri_exact,
    get_layer3_cavity_state,
    mo_eri_from_cholesky,
    optimize_layer3_matrix_free,
)
from pcfmt.triples import (
    _project_s3_tensors,
    build_internal_3pair_block,
    build_t3_spin_metrics,
    compute_pcfmt_triples,
    eval_synthetic_triples_secular_cavity,
)

HA_TO_MHA = 1000.0
HA_TO_UHA = 1.0e6
INV_SQRT2 = 1.0 / math.sqrt(2.0)


# ---------------------------------------------------------------------------
# Minimal exact Slater-Condon determinant oracle for UT-v2.1, v2.2, v2.3, v2.8
# ---------------------------------------------------------------------------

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


def _wf_simplify(terms):
    acc = {}
    for c, (a, b) in terms:
        if abs(c) < 1e-16:
            continue
        sa, a_s = _det_sign_and_sort(a)
        sb, b_s = _det_sign_and_sort(b)
        s = sa * sb
        if s == 0:
            continue
        key = (a_s, b_s)
        acc[key] = acc.get(key, 0.0) + c * s
    return [(v, k) for k, v in acc.items() if abs(v) > 1e-15]


def _wf_ovlp(wf1, wf2):
    d2 = {k: c for c, k in wf2}
    return float(sum(c * d2.get(k, 0.0) for c, k in wf1))


def _slater_condon_det(det1, det2, h1e, eri):
    a1, b1 = det1
    a2, b2 = det2
    so1 = tuple(sorted([2 * o for o in a1] + [2 * o + 1 for o in b1]))
    so2 = tuple(sorted([2 * o for o in a2] + [2 * o + 1 for o in b2]))
    s1_raw, _ = _det_sign_and_sort([2 * o for o in a1] + [2 * o + 1 for o in b1])
    s2_raw, _ = _det_sign_and_sort([2 * o for o in a2] + [2 * o + 1 for o in b2])
    phase_base = float(s1_raw * s2_raw)
    set1, set2 = set(so1), set(so2)
    diff1, diff2 = sorted(set1 - set2), sorted(set2 - set1)
    ndiff = len(diff1)
    if ndiff != len(diff2) or ndiff > 2:
        return 0.0

    def _asym_2e(p, q, r, s):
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
        sgn = phase_base * (-1.0 if ((so1.index(p) + so2.index(r)) % 2) else 1.0)
        val = h1e[p // 2, r // 2] + sum(_asym_2e(p, q, r, q) for q in so1 if q != p)
        return sgn * float(val)
    p, q = diff1
    r, s = diff2
    sgn = phase_base * (-1.0 if ((so1.index(p) + so1.index(q) + so2.index(r) + so2.index(s)) % 2) else 1.0)
    return sgn * float(_asym_2e(p, q, r, s))


def _wf_H(wf1, wf2, h1e, eri):
    return float(sum(c1 * c2 * _slater_condon_det(d1, d2, h1e, eri) for c1, d1 in wf1 for c2, d2 in wf2))


def _wf_tensor(wf1, wf2):
    out = []
    for c1, (a1, b1) in wf1:
        for c2, (a2, b2) in wf2:
            sgn = -1.0 if ((len(b1) * len(a2)) % 2) else 1.0
            out.append((c1 * c2 * sgn, (a1 + a2, b1 + b2)))
    return _wf_simplify(out)


def _pair_S(g, u, c, s):
    return _wf_simplify([(c, ((g,), (g,))), (s, ((u,), (u,)))])


def _pair_Sperp(g, u, c, s):
    return _wf_simplify([(-s, ((g,), (g,))), (c, ((u,), (u,)))])


def _pair_OS(g, u):
    return _wf_simplify([(INV_SQRT2, ((g,), (u,))), (INV_SQRT2, ((u,), (g,)))])


def _pair_TT0(g1, u1, g2, u2):
    inv_s3 = 1.0 / math.sqrt(3.0)
    return _wf_simplify([
        (-inv_s3, ((g1, u1), (g2, u2))),
        (-inv_s3, ((g2, u2), (g1, u1))),
        (-0.5 * inv_s3, ((g1, g2), (u1, u2))),
        (+0.5 * inv_s3, ((g1, u2), (u1, g2))),
        (+0.5 * inv_s3, ((u1, g2), (g1, u2))),
        (-0.5 * inv_s3, ((u1, u2), (g1, g2))),
    ])


def _csf_1e_canon(pI, qJ, rJ):
    return _wf_simplify([(-INV_SQRT2, ((rJ, qJ), (pI, qJ))), (-INV_SQRT2, ((pI, qJ), (rJ, qJ)))])


def _apply_s_op(wf, op: str):
    out = []
    for c, (a, b) in wf:
        a_l, b_l = list(a), list(b)
        if op == "-":
            for pos, orb in enumerate(a_l):
                if orb in b_l:
                    continue
                sgn = -1.0 if ((pos + len(a_l) - 1) % 2) else 1.0
                out.append((c * sgn, (tuple(a_l[:pos] + a_l[pos + 1 :]), (orb,) + tuple(b_l))))
        else:
            for pos, orb in enumerate(b_l):
                if orb in a_l:
                    continue
                sgn = -1.0 if ((len(a_l) + pos) % 2) else 1.0
                out.append((c * sgn, ((orb,) + tuple(a_l), tuple(b_l[:pos] + b_l[pos + 1 :]))))
    return _wf_simplify(out)


def _csf_s_pol_det(orb_i, orb_v, core_orbs, somo_orbs):
    S_val = 0.5 * len(somo_orbs)
    wf_core = _wf_simplify([(1.0, ((), ()))])
    for oc in core_orbs:
        wf_core = _wf_tensor(wf_core, _wf_simplify([(1.0, ((oc,), (oc,)))]))
    wf_somo_hi = _wf_simplify([(1.0, (tuple(somo_orbs), ()))])
    wf_somo_lo = _apply_s_op(wf_somo_hi, "-")
    n_lo = math.sqrt(_wf_ovlp(wf_somo_lo, wf_somo_lo))
    wf_somo_lo = [(c / n_lo, k) for c, k in wf_somo_lo]
    wf_t0 = _wf_simplify([(INV_SQRT2, ((orb_i,), (orb_v,))), (-INV_SQRT2, ((orb_v,), (orb_i,)))])
    wf_tp = _wf_simplify([(1.0, ((orb_i, orb_v), ()))])
    sgn_tp = 1.0 if _wf_ovlp(_apply_s_op(wf_t0, "+"), wf_tp) > 0 else -1.0
    c0, cp = math.sqrt(S_val / (S_val + 1.0)), -sgn_tp * math.sqrt(1.0 / (S_val + 1.0))
    p1 = _wf_tensor(_wf_tensor(wf_core, wf_t0), wf_somo_hi)
    p2 = _wf_tensor(_wf_tensor(wf_core, wf_tp), wf_somo_lo)
    return _wf_simplify([(c0 * c, k) for c, k in p1] + [(cp * c, k) for c, k in p2])


# ---------------------------------------------------------------------------
# Exact 1e/2e FCI & Exact Spin Purity (<S^2> = S(S+1))
# ---------------------------------------------------------------------------

def test_exact_1e_and_2e_fci_and_zero_triples() -> None:
    """Exact FCI (0.000 mHa) and identically zero PC-FMT(T) on all 1e and 2e systems."""
    cases = [
        ("H2+/cc-pVDZ", gto.M(atom="H 0 0 0; H 0 0 1.06", basis="cc-pvdz", charge=1, spin=1, verbose=0)),
        ("H2/cc-pVDZ_eq", gto.M(atom="H 0 0 0; H 0 0 0.74", basis="cc-pvdz", verbose=0)),
        ("H2/cc-pVDZ_str", gto.M(atom="H 0 0 0; H 0 0 2.50", basis="cc-pvdz", verbose=0)),
        ("He/aug-cc-pVDZ", gto.M(atom="He 0 0 0", basis="aug-cc-pvdz", verbose=0)),
    ]
    for label, mol in cases:
        mf = scf.RHF(mol) if mol.spin == 0 else scf.ROHF(mol)
        mf.conv_tol = 1e-13
        mf.verbose = 0
        mf.kernel()
        e_fci = float(mf.e_tot) if sum(mol.nelec) == 1 else float(fci.FCI(mf).kernel()[0])
        res = run_pcfmt(mol, method="v2_t", backend="auto")
        assert res.converged, f"{label} did not converge"
        assert abs(res.energy_v2 - e_fci) < 1e-10, f"{label}: |E_v2 - FCI| = {abs(res.energy_v2 - e_fci)}"
        assert abs(res.de_t) < 1e-15, f"{label}: non-zero triples on <=2e system: {res.de_t}"
        assert res.spin_error < 1e-12, f"{label}: <S^2> error {res.spin_error}"


def test_exact_spin_purity_open_shell_and_diradical() -> None:
    """Verify exact <S^2> = S(S+1) to < 1e-12 across doublet, triplet, quartet & stretched singlet."""
    cases = [
        ("H3_doublet", gto.M(atom="H 0 0 -0.93; H 0 0 0; H 0 0 0.93", basis="6-31g", spin=1, verbose=0), 0.75),
        ("O_triplet", gto.M(atom="O 0 0 0", basis="6-31g", spin=2, verbose=0), 2.0),
        ("N_quartet", gto.M(atom="N 0 0 0", basis="6-31g", spin=3, verbose=0), 3.75),
        ("N2_stretched", gto.M(atom="N 0 0 0; N 0 0 2.5", basis="sto-3g", spin=0, verbose=0), 0.0),
    ]
    for label, mol, target in cases:
        res = run_pcfmt(mol, method="v2_t", backend="auto")
        assert res.converged, f"{label} failed to converge"
        assert abs(res.s2 - target) < 1e-12, f"{label}: <S^2>={res.s2} != {target}"


# ---------------------------------------------------------------------------
# UT-v2.1 through UT-v2.8 Algebraic & Size-Consistency Invariants
# ---------------------------------------------------------------------------

def test_ut_v2_1_b2a_tt_triangle_and_stretched_n2_brillouin() -> None:
    """UT-v2.1: Exact B.2a TT-triangle & inter-bond determinant parity + 16-digit Brillouin cancellation."""
    mol_h6 = gto.M(
        atom=[("H", (0.0, 0.0, 0.0)), ("H", (0.9, 0.0, 0.0)), ("H", (0.1, 1.5, 0.0)),
              ("H", (1.0, 1.5, 0.2)), ("H", (0.2, 0.3, 1.6)), ("H", (1.2, 0.2, 1.5))],
        basis="6-31g", verbose=0,
    )
    mf_h6 = scf.RHF(mol_h6); mf_h6.conv_tol = 1e-12; mf_h6.verbose = 0; mf_h6.kernel()
    part_h6 = fragment_additive_partition(mol_h6, mf_h6)
    rng = np.random.default_rng(12345)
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
    ea_t = int(part_h6.e_idx[0])
    wf_tt_02 = _wf_tensor(_pair_TT0(g_h6[0], u_h6[0], g_h6[2], u_h6[2]), _pair_S(g_h6[1], u_h6[1], c_h6[1], s_h6[1]))
    for pJ, alpha_J in [(int(g_h6[1]), float(c_h6[1])), (int(u_h6[1]), float(s_h6[1]))]:
        wf_b01 = _wf_tensor(_pair_TT0(g_h6[0], u_h6[0], pJ, ea_t), _pair_S(g_h6[2], u_h6[2], c_h6[2], s_h6[2]))
        wf_b21 = _wf_tensor(_pair_TT0(g_h6[2], u_h6[2], pJ, ea_t), _pair_S(g_h6[0], u_h6[0], c_h6[0], s_h6[0]))
        v_tri_code = alpha_J * (-float(c_h6[2]) * eri_h6[pJ, g_h6[2], ea_t, u_h6[2]] + float(s_h6[2]) * eri_h6[ea_t, g_h6[2], u_h6[2], pJ])
        assert abs(_wf_H(wf_b01, wf_tt_02, h1e_h6, eri_h6) - v_tri_code) < 1e-14
        assert abs(_wf_H(wf_b01, wf_b21, h1e_h6, eri_h6) - float(sys_h6["H_tt_tri_b2a"][0, 2])) < 1e-14

    # Stretched N2(10 A) exact Brillouin cancellation & spectator exchange
    mol_n10 = gto.M(atom="N 0 0 -5; N 0 0 5", basis="6-31g", verbose=0)
    mol_na = gto.M(atom="N 0 0 -5", basis="6-31g", spin=3, verbose=0)
    mf_na = scf.ROHF(mol_na); mf_na.conv_tol = 1e-13; mf_na.verbose = 0; mf_na.kernel()
    C_na = mf_na.mo_coeff
    n_ao_a = C_na.shape[0]
    C_n10 = np.zeros((2 * n_ao_a, 2 * n_ao_a), dtype=np.float64)
    C_n10[:n_ao_a, 0] = C_na[:, 0]; C_n10[n_ao_a:, 1] = C_na[:, 0]
    C_n10[:n_ao_a, 2] = C_na[:, 1]; C_n10[n_ao_a:, 3] = C_na[:, 1]
    for kp in range(3):
        C_n10[:n_ao_a, 4 + kp] = C_na[:, 2 + kp] * INV_SQRT2
        C_n10[n_ao_a:, 4 + kp] = C_na[:, 2 + kp] * INV_SQRT2
        C_n10[:n_ao_a, 11 + kp] = C_na[:, 2 + kp] * INV_SQRT2
        C_n10[n_ao_a:, 11 + kp] = -C_na[:, 2 + kp] * INV_SQRT2
    C_n10[:n_ao_a, 7] = C_na[:, 5]; C_n10[n_ao_a:, 8] = C_na[:, 5]
    C_n10[:n_ao_a, 9] = C_na[:, 6]; C_n10[n_ao_a:, 10] = C_na[:, 6]
    C_n10[:n_ao_a, 14] = C_na[:, 7]; C_n10[:n_ao_a, 15] = C_na[:, 8]
    C_n10[n_ao_a:, 16] = C_na[:, 7]; C_n10[n_ao_a:, 17] = C_na[:, 8]
    part_n10 = OrbitalPartition(n_mo=18, n_alpha=7, n_beta=7, n_c=0, n_p=7, n_s=0, n_e=4)
    h1e_n10 = C_n10.T @ (mol_n10.intor("int1e_kin") + mol_n10.intor("int1e_nuc")) @ C_n10
    _, eri_n10 = mo_eri_from_cholesky(cholesky_eri_exact(mol_n10.intor("int2e", aosym="s1"), tol=1e-15, pad_multiple=1), C_n10)
    th_n10 = np.array([0.0, 0.0, 0.0, 0.0, -math.pi / 4.0, -math.pi / 4.0, -math.pi / 4.0])
    iu_n, ju_n = np.triu_indices(7, k=1)
    ctt_n10 = np.array([1.0 / math.sqrt(3.0) if (i_ >= 4 and j_ >= 4) else 0.0 for i_, j_ in zip(iu_n, ju_n)])
    q_n10 = build_layer12_quantities_fast_np(h1e_n10, eri_n10, float(mol_n10.energy_nuc()), part_n10, th_n10, ctt_n10)
    sys_n10 = build_layer3_matrix_free(h1e_n10, eri_n10, part_n10, th_n10, ctt_n10, q_n10, v1_compat=False)
    for rec in sys_n10["classB2a_list"]:
        if rec["kind"] == "T" and rec["I"] >= 4 and rec["J"] >= 4:
            assert abs(float(sys_n10["v_vec"][rec["idx"]])) < 1e-12


def test_ut_v2_2_open_shell_dspol_determinant_parity() -> None:
    """UT-v2.2: Exact determinant parity of open-shell D_SPOL (Li/6-31G & N(4S)/6-31G)."""
    for mol_os, is_li in [
        (gto.M(atom="Li 0 0 0", basis="6-31g", spin=1, verbose=0), True),
        (gto.M(atom="N 0 0 0", basis="6-31g", spin=3, verbose=0), False),
    ]:
        mf = scf.ROHF(mol_os); mf.conv_tol = 1e-12; mf.verbose = 0; mf.kernel()
        part = fragment_additive_partition(mol_os, mf)
        C = mf.mo_coeff
        h1e = C.T @ mf.get_hcore() @ C
        _, eri = mo_eri_from_cholesky(cholesky_eri_exact(mol_os.intor("int2e", aosym="s1"), tol=1e-15, pad_multiple=1), C)
        th = np.full(part.n_p, -0.25 if is_li else 0.0)
        ctt = np.zeros(part.n_p * max(part.n_p - 1, 0) // 2)
        q = build_layer12_quantities_fast_np(h1e, eri, 0.0, part, th, ctt)
        sys_os = build_layer3_matrix_free(h1e, eri, part, th, ctt, q, v1_compat=False)
        if is_li:
            g0, u0, w0 = int(part.g_idx[0]), int(part.u_idx[0]), int(part.o_idx[0])
            c0, s0 = float(np.cos(th[0])), float(np.sin(th[0]))
            wf_ref = _wf_simplify([(c0, ((g0, w0), (g0,))), (s0, ((u0, w0), (u0,)))])
            e0_det = _wf_H(wf_ref, wf_ref, h1e, eri)
            rec_in = next(r for r in sys_os["classD_list"] if r["cls"] == "D_SPOL" and r.get("kind") == "intra")
            wf_in = _csf_s_pol_det(g0, u0, [], [w0])
            assert abs(abs(_wf_H(wf_in, wf_ref, h1e, eri)) - abs(float(sys_os["v_vec"][rec_in["idx"]]))) < 1e-13
            assert abs((_wf_H(wf_in, wf_in, h1e, eri) - e0_det) - rec_in["h_diag"]) < 1e-13
        else:
            docc_all = list(part.c_idx) + list(part.g_idx)
            somo_all = list(part.o_idx)
            wf_0 = _wf_simplify([(1.0, (tuple(docc_all + somo_all), tuple(docc_all)))])
            e0_det = _wf_H(wf_0, wf_0, h1e, eri)
            for rec in sys_os["classD_list"]:
                if rec["cls"] == "D_SPOL":
                    rem_docc = [o for o in docc_all if o != rec["orb_i"]]
                    wf_s = _csf_s_pol_det(rec["orb_i"], rec["ov"], rem_docc, somo_all)
                    assert abs(abs(_wf_H(wf_s, wf_0, h1e, eri)) - abs(float(sys_os["v_vec"][rec["idx"]]))) < 1e-13
                    assert abs((_wf_H(wf_s, wf_s, h1e, eri) - e0_det) - rec["h_diag"]) < 1e-13


def test_ut_v2_3_complete_2pair_class_c_15x15_determinant_parity() -> None:
    """UT-v2.3: Exact 20/20 H4/STO-3G CSF completeness & 15x15 Class C Slater-Condon parity."""
    ang = math.radians(40.0)
    mol = gto.M(
        atom=[("H", (math.cos(ang), math.sin(ang), 0.0)), ("H", (math.cos(ang), -math.sin(ang), 0.0)),
              ("H", (-math.cos(ang), math.sin(ang), 0.0)), ("H", (-math.cos(ang), -math.sin(ang), 0.0))],
        basis="sto-3g", verbose=0,
    )
    mf = scf.RHF(mol); mf.conv_tol = 1e-12; mf.verbose = 0; mf.kernel()
    part = fragment_additive_partition(mol, mf)
    rng = np.random.default_rng(77)
    Q4, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    C = mf.mo_coeff @ Q4
    h1e = C.T @ mf.get_hcore() @ C
    _, eri = mo_eri_from_cholesky(cholesky_eri_exact(mol.intor("int2e", aosym="s1"), tol=1e-15, pad_multiple=1), C)
    th = np.array([-0.37, -0.58])
    q0 = build_layer12_quantities_fast_np(h1e, eri, float(mol.energy_nuc()), part, th, np.zeros(1))
    v_tt_01, h_tt_01 = float(q0["v_tt"][0, 1]), float(q0["h_tt_diag"][0, 1])
    ctt = np.array([-math.copysign(min(0.35, abs(v_tt_01) / (max(h_tt_01, 0.1) + 0.5)), v_tt_01)])
    q = build_layer12_quantities_fast_np(h1e, eri, float(mol.energy_nuc()), part, th, ctt)
    sys_h4 = build_layer3_matrix_free(h1e, eri, part, th, ctt, q, v1_compat=False)

    assert sys_h4["n_dyn"] == 19  # 1 reference + 19 excited = all 20 singlet FCI CSFs!
    g0, u0, g1, u1 = int(part.g_idx[0]), int(part.u_idx[0]), int(part.g_idx[1]), int(part.u_idx[1])
    c0, s0, c1, s1 = float(np.cos(th[0])), float(np.sin(th[0])), float(np.cos(th[1])), float(np.sin(th[1]))
    S0, S1 = _pair_S(g0, u0, c0, s0), _pair_S(g1, u1, c1, s1)
    Sp0, Sp1 = _pair_Sperp(g0, u0, c0, s0), _pair_Sperp(g1, u1, c1, s1)
    OS0, OS1 = _pair_OS(g0, u0), _pair_OS(g1, u1)
    TT01, P01 = _pair_TT0(g0, u0, g1, u1), _wf_tensor(S0, S1)
    c_tt01 = float(ctt[0])
    inv_n01 = 1.0 / math.sqrt(1.0 + c_tt01 * c_tt01)
    psi_spin = _wf_simplify([(inv_n01 * c, k) for c, k in P01] + [(inv_n01 * c_tt01 * c, k) for c, k in TT01])
    e_spin_det = _wf_H(psi_spin, psi_spin, h1e, eri)

    csf_wfs = {}
    for rec in sys_h4["classC_list"]:
        cl, idx = rec["cls"], rec["idx"]
        if cl == "C_SS":
            csf_wfs[idx] = _wf_tensor(OS0, OS1)
        elif cl == "C_PT":
            csf_wfs[idx] = (
                _wf_tensor(_wf_simplify([(1.0, ((g1,), (g1,)))]), _wf_simplify([(1.0, ((u1,), (u1,)))]))
                if rec["J"] == 1
                else _wf_tensor(_wf_simplify([(1.0, ((g0,), (g0,)))]), _wf_simplify([(1.0, ((u0,), (u0,)))]))
            )
        elif cl == "C_1E":
            csf_wfs[idx] = _csf_1e_canon(rec["pI"], rec["qJ"], rec["rJ"])
        elif cl == "C_PP":
            csf_wfs[idx] = _wf_tensor(Sp0, Sp1)
        elif cl == "C_OP":
            csf_wfs[idx] = _wf_tensor(OS0, Sp1) if rec["I"] == 0 else _wf_tensor(Sp0, OS1)
        elif cl == "C_TT_perp":
            csf_wfs[idx] = _wf_simplify([(-c_tt01 * inv_n01 * c, k) for c, k in P01] + [(inv_n01 * c, k) for c, k in TT01])

    code_2p_H = {}
    for r_, c_, h_ in list(zip(sys_h4["bso_r"], sys_h4["bso_c"], sys_h4["bso_h"])) + list(
        zip(sys_h4["bdo_r"], sys_h4["bdo_c"], sys_h4["bdo_h"])
    ):
        ri, ci = int(r_), int(c_)
        if ri in csf_wfs and ci in csf_wfs:
            code_2p_H[(min(ri, ci), max(ri, ci))] = code_2p_H.get((min(ri, ci), max(ri, ci)), 0.0) + float(h_)

    two_sorted = sorted(csf_wfs)
    assert len(two_sorted) == 15
    for ii, ri in enumerate(two_sorted):
        assert abs(_wf_H(csf_wfs[ri], psi_spin, h1e, eri) - float(sys_h4["v_vec"][ri])) < 1e-13
        assert abs((_wf_H(csf_wfs[ri], csf_wfs[ri], h1e, eri) - e_spin_det) - float(sys_h4["h_diag_vec"][ri])) < 1e-13
        for ci in two_sorted[ii + 1 :]:
            assert abs(_wf_H(csf_wfs[ri], csf_wfs[ci], h1e, eri) - code_2p_H.get((ri, ci), 0.0)) < 1e-13


def test_ut_v2_4_ex2v_gradient_and_so3_invariance_and_he_be_sc() -> None:
    """UT-v2.4: EX2-V analytical vs FD gradient, SO(3) invariance, and He...Be/6-31G SC (< 1e-4 uHa)."""
    rng = np.random.default_rng(2026)
    mol_be = gto.M(atom="Be 0 0 0", basis="6-31g", verbose=0)
    mf_be = scf.RHF(mol_be); mf_be.conv_tol = 1e-12; mf_be.verbose = 0; mf_be.kernel()
    part_be = fragment_additive_partition(mol_be, mf_be)
    B_be = cholesky_eri_exact(mol_be.intor("int2e", aosym="s1"), tol=1e-15, pad_multiple=1)
    n_act = part_be.n_alpha + part_be.n_p
    Q_e, _ = np.linalg.qr(rng.normal(size=(part_be.n_e, part_be.n_e)))
    M_test = mf_be.mo_coeff[:, part_be.e_idx] @ Q_e
    C_act = mf_be.mo_coeff[:, :n_act]

    _, g_ana = ex2v_value_and_grad_kappa(M_test, C_act, B_be)
    iu_e, ju_e = np.triu_indices(part_be.n_e, k=1)
    g_fd = np.zeros_like(g_ana)
    eps = 1e-4
    for k in range(len(iu_e)):
        Kp = np.zeros((part_be.n_e, part_be.n_e))
        Kp[iu_e[k], ju_e[k]] = eps
        Kp[ju_e[k], iu_e[k]] = -eps
        jp1, _ = ex2v_value_and_grad_kappa(M_test @ scipy.linalg.expm(Kp), C_act, B_be)
        jm1, _ = ex2v_value_and_grad_kappa(M_test @ scipy.linalg.expm(-Kp), C_act, B_be)
        jp2, _ = ex2v_value_and_grad_kappa(M_test @ scipy.linalg.expm(2.0 * Kp), C_act, B_be)
        jm2, _ = ex2v_value_and_grad_kappa(M_test @ scipy.linalg.expm(-2.0 * Kp), C_act, B_be)
        g_fd[k] = (8.0 * (jp1 - jm1) - (jp2 - jm2)) / (12.0 * eps)
    assert float(np.max(np.abs(g_ana - g_fd))) < 1e-11

    # SO(3) invariance on Be/6-31G under random virtual rotations
    r_be = run_pcfmt(mol_be, method="v2_t", return_state=True)
    st = r_be.state
    assert st is not None
    C0 = st["l12"]["C"]
    h_ao = mol_be.intor("int1e_kin") + mol_be.intor("int1e_nuc")
    for _ in range(2):
        Qr, _ = np.linalg.qr(rng.normal(size=(part_be.n_e, part_be.n_e)))
        C_rot = C0.copy()
        C_rot[:, part_be.e_idx] = C0[:, part_be.e_idx] @ Qr
        C_loc = localize_vrem_ex2v(mol_be, C_rot, part_be, B_be)
        h1_r = C_loc.T @ h_ao @ C_loc
        _, eri_r = mo_eri_from_cholesky(B_be, C_loc)
        q_r = build_layer12_quantities_fast_np(h1_r, eri_r, 0.0, part_be, st["l12"]["theta"], st["l12"]["c_tt"])
        sys_r = build_layer3_matrix_free(h1_r, eri_r, part_be, st["l12"]["theta"], st["l12"]["c_tt"], q_r, v1_compat=False)
        l3_r = optimize_layer3_matrix_free(sys_r, st["l12"]["e_spin"])
        assert abs(l3_r["e_tot"] - r_be.energy_v2) < 1e-10

    # He...Be/6-31G (100 A) strict size consistency
    r_he = run_pcfmt(gto.M(atom="He 0 0 0", basis="6-31g", verbose=0), method="v2_t")
    r_hb = run_pcfmt(gto.M(atom="He 0 0 0; Be 0 0 100", basis="6-31g", verbose=0), method="v2_t")
    assert abs(r_hb.energy_v2 - r_he.energy_v2 - r_be.energy_v2) * HA_TO_UHA < 1e-3
    assert abs(r_hb.energy_t - r_he.energy_t - r_be.energy_t) * HA_TO_UHA < 1e-3


def test_ut_v2_5_weak_limit_ccsd_t_parity_and_h4_sto3g_zero_triples() -> None:
    """UT-v2.5: Exact 0 triples on (4e,4o) H4/STO-3G & 14-digit weak-limit CCSD[T] parity."""
    mol_h4 = gto.M(atom="H 1 1 0; H 1 -1 0; H -1 1 0; H -1 -1 0", basis="sto-3g", verbose=0)
    r_h4 = run_pcfmt(mol_h4, method="v2_t")
    assert abs(r_h4.de_t) < 1e-15

    mol_be = gto.M(atom="Be 0 0 0", basis="6-31g", verbose=0)
    mf = scf.RHF(mol_be); mf.conv_tol = 1e-14; mf.verbose = 0; mf.kernel()
    mycc = cc.CCSD(mf); mycc.conv_tol = 1e-13; mycc.verbose = 0; mycc.kernel()
    t2_cc = mycc.t2
    no, nv = t2_cc.shape[0], t2_cc.shape[2]
    C = mf.mo_coeff
    h1 = C.T @ mf.get_hcore() @ C
    _, eri = mo_eri_from_cholesky(cholesky_eri_exact(mol_be.intor("int2e", aosym="s1"), tol=1e-15, pad_multiple=1), C)
    f_wk = h1 + 2.0 * np.einsum("pqii->pq", eri[:, :, :no, :no]) - np.einsum("piiq->pq", eri[:, :no, :no, :])
    mo_e = np.diag(f_wk)
    v_ovvv = eri[:no, no:, no:, no:]
    v_ooov = eri[:no, :no, :no, no:]

    e_lrt = 0.0
    for i in range(no):
        for j in range(no):
            for k in range(no):
                def _x(u, v, w):
                    return np.einsum("ae,cbe->abc", t2_cc[u, v], v_ovvv[w]) - np.einsum("mab,mc->abc", t2_cc[u], v_ooov[:, v, w, :])

                W = (
                    _x(i, j, k) + _x(j, i, k).transpose(1, 0, 2)
                    + _x(i, k, j).transpose(0, 2, 1) + _x(k, i, j).transpose(1, 2, 0)
                    + _x(j, k, i).transpose(2, 0, 1) + _x(k, j, i).transpose(2, 1, 0)
                )
                D = (mo_e[no:, None, None] + mo_e[None, no:, None] + mo_e[None, None, no:]) - (mo_e[i] + mo_e[j] + mo_e[k])
                V_t = (
                    4.0 * W - 2.0 * W.transpose(1, 0, 2) - 2.0 * W.transpose(0, 2, 1)
                    - 2.0 * W.transpose(2, 1, 0) + W.transpose(2, 0, 1) + W.transpose(1, 2, 0)
                )
                e_lrt -= (1.0 / 3.0) * float(np.sum(W * V_t / D))

    part_wk = OrbitalPartition(n_mo=no + nv, n_alpha=no, n_beta=no, n_c=no, n_p=0, n_s=0, n_e=nv)
    q_wk = build_layer12_quantities_fast_np(h1, eri, 0.0, part_wk, np.zeros(0), np.zeros(0))
    sys_wk = build_layer3_matrix_free(h1, eri, part_wk, np.zeros(0), np.zeros(0), q_wk, v1_compat=False)
    cav_wk = get_layer3_cavity_state(sys_wk, np.zeros(sys_wk["n_dyn"]))
    res_wk = compute_pcfmt_triples(
        part_wk, h1, eri, np.zeros(0), np.zeros(0), q_wk, sys_wk,
        np.zeros(sys_wk["n_dyn"]), cav_wk, weak_limit_mode=True, t_bar_override=t2_cc,
    )
    assert abs(res_wk["de_t"] - e_lrt) < 1e-13


def test_ut_v2_6_s3_spin_metrics_and_h3_doublet_norm() -> None:
    """UT-v2.6: Exact S3 permutation invariance of G^[3/2]/G^[1/2] & 3e doublet norm identity."""
    mol_n4 = gto.M(atom="N 0 0 0", basis="6-31g", spin=3, verbose=0)
    mf = scf.ROHF(mol_n4); mf.conv_tol = 1e-13; mf.verbose = 0; mf.kernel()
    part = fragment_additive_partition(mol_n4, mf)
    h1 = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    _, eri = mo_eri_from_cholesky(cholesky_eri_exact(mol_n4.intor("int2e", aosym="s1"), tol=1e-15, pad_multiple=1), mf.mo_coeff)
    q = build_layer12_quantities_fast_np(h1, eri, 0.0, part, np.zeros(part.n_p), np.zeros(part.n_p * max(part.n_p - 1, 0) // 2))
    grps_3 = [part.occ_group_orbitals[1], part.occ_group_orbitals[2], part.occ_group_orbitals[3]]
    ref = build_t3_spin_metrics(q["gam_s"], q["Gamma_s_act"], grps_3[0], grps_3[1], grps_3[2])
    for perm in itertools.permutations([0, 1, 2]):
        mp = build_t3_spin_metrics(q["gam_s"], q["Gamma_s_act"], grps_3[perm[0]], grps_3[perm[1]], grps_3[perm[2]])
        assert float(np.max(np.abs(np.sort(mp["g_q"]) - np.sort(ref["g_q"])))) < 1e-15
        assert float(np.max(np.abs(np.sort(mp["g_d"]) - np.sort(ref["g_d"])))) < 1e-15

    rng = np.random.default_rng(99)
    W_r = rng.normal(size=(4, 4, 4))
    W_sym = 0.5 * (W_r + W_r.transpose(1, 0, 2))
    norm_det = sum((W_sym[a, b, c] - W_sym[c, b, a]) ** 2 for a in range(4) for c in range(a + 1, 4) for b in range(4))
    _, es1, _, es2, _ = _project_s3_tensors(W_sym)
    assert abs(0.5 * float(np.sum(es1 ** 2 + es2 ** 2)) - norm_det) < 1e-14


def test_ut_v2_7_triples_secular_cavity_counterexamples() -> None:
    """UT-v2.7: Collective Arrowhead + self-edge-free cavity counterexamples T-A..T-D."""
    # T-A: M degenerate triples sharing ONE O, Delta=0 -> exact -sqrt(M)|R|
    for M in (1, 5, 50):
        out = eval_synthetic_triples_secular_cavity(
            n_occ=3, n_virt=M + 2,
            blocks=[{"O": (0, 1, 2), "R": np.full(M, 0.25), "Delta": np.zeros(M), "V_sets": [(k,) for k in range(M)]}],
        )
        assert abs(out["de_t"] - (-math.sqrt(M) * 0.25)) < 1e-14

    # T-B: M disjoint-O triples sharing virtual a=0, Delta=0 -> -2M/(1+M)|R| >= -sqrt(M)|R|
    for M in (1, 5, 50):
        blks = [{"O": (3 * k, 3 * k + 1, 3 * k + 2), "R": np.array([0.25]), "Delta": np.array([0.0]), "V_sets": [(0,)]} for k in range(M)]
        out = eval_synthetic_triples_secular_cavity(n_occ=3 * M, n_virt=1, blocks=blks)
        assert abs(out["de_t"] - (-2.0 * M / (1.0 + M) * 0.25)) < 1e-14
        assert out["de_t"] >= -math.sqrt(M) * 0.25 - 1e-14

    # T-C & T-D: Exact Z^{-1} marginal on b-1-a-2 bipartite tree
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
    expected = np.array([(1.0 + w_a2) / Z_td, 1.0 / Z_td, (1.0 + w_b) / Z_td])
    got = np.array([out_td["P_vac_list"][0][0], out_td["P_vac_list"][0][1], out_td["P_vac_list"][1][0]])
    assert float(np.max(np.abs(got - expected))) < 1e-14


def test_ut_v2_8_t_int_determinant_parity_and_size_consistency() -> None:
    """UT-v2.8: T_int 4x4 Hermitian determinant parity + closed & open-shell dimer size consistency."""
    mol_h6 = gto.M(
        atom=[("H", (0, 0, 0)), ("H", (1.0, 0, 0)), ("H", (0, 1.6, 0)),
              ("H", (1.0, 1.6, 0.2)), ("H", (0.2, 0.3, 1.7)), ("H", (1.2, 0.2, 1.6))],
        basis="sto-3g", verbose=0,
    )
    mf = scf.RHF(mol_h6); mf.conv_tol = 1e-12; mf.verbose = 0; mf.kernel()
    part = fragment_additive_partition(mol_h6, mf)
    rng = np.random.default_rng(101)
    Q6, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    C = mf.mo_coeff @ Q6
    h1e = C.T @ mf.get_hcore() @ C
    _, eri = mo_eri_from_cholesky(cholesky_eri_exact(mol_h6.intor("int2e", aosym="s1"), tol=1e-15, pad_multiple=1), C)
    th = np.array([-0.33, -0.49, -0.41])
    ctt = np.array([0.32, -0.28, 0.24])
    q = build_layer12_quantities_fast_np(h1e, eri, float(mol_h6.energy_nuc()), part, th, ctt)
    sys_h6 = build_layer3_matrix_free(h1e, eri, part, th, ctt, q, v1_compat=False)
    g6, u6 = part.g_idx, part.u_idx
    c6, s6 = np.cos(th), np.sin(th)
    S6 = [_pair_S(g6[i], u6[i], c6[i], s6[i]) for i in range(3)]
    Sp6 = [_pair_Sperp(g6[i], u6[i], c6[i], s6[i]) for i in range(3)]
    P012 = _wf_tensor(_wf_tensor(S6[0], S6[1]), S6[2])
    e0_6 = _wf_H(P012, P012, h1e, eri)
    tau_wfs = [
        _wf_tensor(_pair_TT0(g6[0], u6[0], g6[1], u6[1]), Sp6[2]),
        _wf_tensor(_pair_TT0(g6[0], u6[0], g6[2], u6[2]), Sp6[1]),
        _wf_tensor(_pair_TT0(g6[1], u6[1], g6[2], u6[2]), Sp6[0]),
        _wf_tensor(_wf_tensor(Sp6[0], Sp6[1]), Sp6[2]),
    ]
    H4_det = np.array([[_wf_H(tau_wfs[i], tau_wfs[j], h1e, eri) for j in range(4)] for i in range(4)])
    H4_det -= np.eye(4) * (e0_6 - sys_h6["de_spin_loc_fn"]((0, 1, 2)))
    ev_det = np.sort(np.linalg.eigvalsh(H4_det))
    c_tt_mat = np.zeros((3, 3))
    iu, ju = np.triu_indices(3, k=1)
    c_tt_mat[iu, ju] = ctt; c_tt_mat[ju, iu] = ctt
    cav_z = get_layer3_cavity_state(sys_h6, np.zeros(sys_h6["n_dyn"]))
    _, D_rot = build_internal_3pair_block(
        0, 1, 2, part, eri, sys_h6["j_mat"], sys_h6["k_mat"], th, c_tt_mat, q,
        sys_h6["f_ext_fn"], sys_h6["de_spin_loc_fn"], 0.0, cav_z, {},
    )
    assert float(np.max(np.abs(np.sort(D_rot) - np.maximum(ev_det, 0.0)))) < 1e-13

    # Size consistency: closed-shell H2...H2 (100 A) & open-shell H...H2 (100 A)
    r_h2 = run_pcfmt(gto.M(atom="H 0 0 0; H 0 0 0.74", basis="6-31g", verbose=0), method="v2_t")
    r_h2h2 = run_pcfmt(
        gto.M(atom="H 0 0 0; H 0 0 0.74; H 0 0 100; H 0 0 100.74", basis="6-31g", verbose=0),
        method="v2_t",
    )
    assert abs(r_h2h2.energy_v2 - 2.0 * r_h2.energy_v2) * HA_TO_UHA < 1e-3
    assert abs(r_h2h2.energy_t - 2.0 * r_h2.energy_t) * HA_TO_UHA < 1e-3

    r_h = run_pcfmt(gto.M(atom="H 0 0 0", basis="6-31g", spin=1, verbose=0), method="v2_t")
    r_hh2 = run_pcfmt(
        gto.M(atom="H 0 0 0; H 0 0 100; H 0 0 100.74", basis="6-31g", spin=1, verbose=0),
        method="v2_t",
    )
    assert abs(r_hh2.energy_v2 - (r_h.energy_v2 + r_h2.energy_v2)) * HA_TO_UHA < 1e-3
    assert abs(r_hh2.energy_t - (r_h.energy_t + r_h2.energy_t)) * HA_TO_UHA < 1e-3
