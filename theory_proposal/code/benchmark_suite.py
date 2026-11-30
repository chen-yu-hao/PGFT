#!/usr/bin/env python3
"""
Ground-Truth Quantum Chemistry Benchmark Suite (Phase 1)
========================================================
Computes reproducible exact FCI (and RHF / broken-symmetry UHF / RMP2 /
RCCSD / RCCSD(T) / UCCSD / UCCSD(T) / CASSCF + SC-NEVPT2 baselines) in
standard finite Gaussian basis sets using PySCF.

This module ALSO exposes `get_benchmark_geometries()` and `build_mol()` so
Phase 2 prototype implementations evaluate on the EXACT same molecular
geometries, basis sets, ghost-atom CP setups, and reference conventions.

Usage (on Google Colab):
    python3 benchmark_suite.py --out fci_references.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pyscf import ao2mo, cc, fci, gto, mcscf, mp, mrpt, scf
from pyscf.mcscf import avas

HA_TO_KCAL = 627.5094740631
HA_TO_MHA = 1000.0
HA_TO_UHA = 1.0e6
BOHR_TO_ANG = 0.529177210903


# ---------------------------------------------------------------------------
# Geometry & Molecule Builders (Reusable by Phase 2 Prototype Codes)
# ---------------------------------------------------------------------------

def h2_geom(r: float) -> List[Tuple[str, Tuple[float, float, float]]]:
    return [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, float(r)))]


def he2_geom(r: float) -> List[Tuple[str, Tuple[float, float, float]]]:
    return [("He", (0.0, 0.0, 0.0)), ("He", (0.0, 0.0, float(r)))]


def he_ghost_geom(r: float) -> List[Tuple[str, Tuple[float, float, float]]]:
    return [("He", (0.0, 0.0, 0.0)), ("X-He", (0.0, 0.0, float(r)))]


def h4_circle_geom(radius: float, theta_deg: float) -> List[Tuple[str, Tuple[float, float, float]]]:
    """
    4 H atoms on a circle of given radius (Angstrom), opposite pairs along
    diameters subtending angle theta_deg (90 deg = exact D4h square).
    Canonical Van Voorhis & Head-Gordon (JCP 113, 8873, 2000) uses R = 1.738 A.
    """
    half = math.radians(theta_deg / 2.0)
    x = radius * math.cos(half)
    y = radius * math.sin(half)
    return [
        ("H", (+x, +y, 0.0)),
        ("H", (+x, -y, 0.0)),
        ("H", (-x, +y, 0.0)),
        ("H", (-x, -y, 0.0)),
    ]


def h2o_sym_geom(r_oh: float, angle_deg: float = 104.5) -> List[Tuple[str, Tuple[float, float, float]]]:
    half = math.radians(angle_deg / 2.0)
    x = r_oh * math.sin(half)
    z = r_oh * math.cos(half)
    return [
        ("O", (0.0, 0.0, 0.0)),
        ("H", (+x, 0.0, z)),
        ("H", (-x, 0.0, z)),
    ]


def n2_geom(r: float) -> List[Tuple[str, Tuple[float, float, float]]]:
    return [("N", (0.0, 0.0, 0.0)), ("N", (0.0, 0.0, float(r)))]


def h2_dimer_geom(r_hh: float, r_sep: float = 100.0) -> List[Tuple[str, Tuple[float, float, float]]]:
    return [
        ("H", (0.0, 0.0, 0.0)),
        ("H", (0.0, 0.0, float(r_hh))),
        ("H", (float(r_sep), 0.0, 0.0)),
        ("H", (float(r_sep), 0.0, float(r_hh))),
    ]


def he_be_geom(r_sep: float = 100.0) -> List[Tuple[str, Tuple[float, float, float]]]:
    return [("He", (0.0, 0.0, 0.0)), ("Be", (0.0, 0.0, float(r_sep)))]


def build_mol(
    atom: List[Tuple[str, Tuple[float, float, float]]],
    basis: Any,
    charge: int = 0,
    spin: int = 0,
    unit: str = "Angstrom",
    max_memory: int = 40000,
) -> gto.Mole:
    mol = gto.Mole()
    mol.atom = atom
    mol.basis = basis
    mol.charge = charge
    mol.spin = spin
    mol.unit = unit
    mol.symmetry = False
    mol.verbose = 0
    mol.max_memory = max_memory
    mol.build()
    return mol


def get_benchmark_spec() -> Dict[str, Any]:
    """Canonical benchmark specifications shared across Phase 1 and Phase 2."""
    return {
        "h2_plus_ccpvdz": {
            "basis": "cc-pvdz",
            "charge": 1,
            "spin": 1,
            "r_grid_ang": [0.5, 0.7, 0.9, 1.0, 1.06, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 8.0, 10.0],
        },
        "h2_sto3g": {
            "basis": "sto-3g",
            "charge": 0,
            "spin": 0,
            "r_grid_ang": [0.5, 0.6, 0.7, 0.74, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0],
        },
        "h2_ccpvdz": {
            "basis": "cc-pvdz",
            "charge": 0,
            "spin": 0,
            "r_grid_ang": [0.5, 0.6, 0.7, 0.74, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0],
        },
        "he2_augccpvdz_cp": {
            "basis": "aug-cc-pvdz",
            "charge": 0,
            "spin": 0,
            "r_grid_ang": [2.4, 2.6, 2.8, 2.9, 2.97, 3.0, 3.1, 3.2, 3.5, 4.0, 4.5, 5.0, 6.0],
        },
        "h4_vhg_sto3g": {
            "basis": "sto-3g",
            "radius_ang": 1.738,
            "theta_grid_deg": [60.0, 70.0, 75.0, 80.0, 82.0, 85.0, 87.0, 88.0, 89.0, 90.0, 91.0, 92.0, 93.0, 95.0, 98.0, 100.0, 105.0, 110.0, 120.0],
        },
        "h4_vhg_631g": {
            "basis": "6-31g",
            "radius_ang": 1.738,
            "theta_grid_deg": [60.0, 70.0, 75.0, 80.0, 82.0, 85.0, 87.0, 88.0, 89.0, 90.0, 91.0, 92.0, 93.0, 95.0, 98.0, 100.0, 105.0, 110.0, 120.0],
        },
        "h4_compact_sto3g": {
            "basis": "sto-3g",
            "radius_ang": 1.0,
            "theta_grid_deg": [60.0, 70.0, 75.0, 80.0, 85.0, 87.0, 89.0, 90.0, 91.0, 93.0, 95.0, 100.0, 110.0, 120.0],
        },
        "h4_compact_631g": {
            "basis": "6-31g",
            "radius_ang": 1.0,
            "theta_grid_deg": [60.0, 70.0, 75.0, 80.0, 85.0, 87.0, 89.0, 90.0, 91.0, 93.0, 95.0, 100.0, 110.0, 120.0],
        },
        "h2o_sym_sto3g": {
            "basis": "sto-3g",
            "angle_deg": 104.5,
            "r_grid_ang": [0.8, 0.958, 1.1, 1.3, 1.5, 1.7, 1.9, 2.1, 2.3, 2.5, 2.8],
        },
        "h2o_sym_631g": {
            "basis": "6-31g",
            "angle_deg": 104.5,
            "r_grid_ang": [0.8, 0.958, 1.1, 1.3, 1.5, 1.7, 1.9, 2.1, 2.3, 2.5, 2.8],
        },
        "n2_sto3g": {
            "basis": "sto-3g",
            "r_grid_ang": [0.9, 1.0, 1.098, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0, 2.2, 2.5, 3.0, 3.5],
        },
        "n2_631g": {
            "basis": "6-31g",
            "r_grid_ang": [0.9, 1.0, 1.098, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0, 2.2, 2.5, 3.0, 3.5],
        },
        "size_consistency": {
            "r_sep_ang": 100.0,
            "h2_eq_r": 0.74,
            "h2_stretched_r": 2.5,
        },
    }


# ---------------------------------------------------------------------------
# Electronic Structure Solvers
# ---------------------------------------------------------------------------

def run_rhf(mol: gto.Mole, conv_tol: float = 1e-12) -> scf.hf.SCF:
    if mol.spin == 0:
        mf = scf.RHF(mol)
    else:
        mf = scf.ROHF(mol)
    mf.conv_tol = conv_tol
    mf.max_cycle = 250
    mf.kernel()
    if not mf.converged:
        mf = mf.newton()
        mf.conv_tol = conv_tol
        mf.max_cycle = 100
        mf.kernel()
    return mf


def _mix_homo_lumo_dm(mol: gto.Mole, mf_rhf: scf.hf.SCF, n_pairs: int = 1, angle: float = math.pi / 4.0):
    """Create a broken-symmetry UHF initial density by mixing top n_pairs occupied & virtual MOs."""
    mo_c = mf_rhf.mo_coeff
    nocc = mol.nelec[0]
    nmo = mo_c.shape[1]
    nvirt = nmo - nocc
    k = min(n_pairs, nocc, nvirt)
    ca = mo_c.copy()
    cb = mo_c.copy()
    c, s = math.cos(angle), math.sin(angle)
    for m in range(k):
        i = nocc - 1 - m
        a = nocc + m
        ca[:, i] = c * mo_c[:, i] + s * mo_c[:, a]
        ca[:, a] = -s * mo_c[:, i] + c * mo_c[:, a]
        cb[:, i] = c * mo_c[:, i] - s * mo_c[:, a]
        cb[:, a] = s * mo_c[:, i] + c * mo_c[:, a]
    occ_a = np.zeros(nmo)
    occ_b = np.zeros(nmo)
    occ_a[: mol.nelec[0]] = 1.0
    occ_b[: mol.nelec[1]] = 1.0
    dma = (ca * occ_a) @ ca.T
    dmb = (cb * occ_b) @ cb.T
    return np.array([dma, dmb])


def _atomic_afm_dm(mol: gto.Mole) -> Optional[np.ndarray]:
    """
    Build an antiferromagnetic (broken-symmetry) initial density guess for
    homonuclear diatomics (H2, N2) or symmetric bond-breaking systems (H2O, H4)
    by putting opposite spin polarization on fragment AOs.
    """
    if mol.spin != 0 or mol.natm < 2:
        return None
    nao = mol.nao
    # Use core/minao density split by atom parity / fragment
    dm_rhf = scf.hf.init_guess_by_atom(mol)
    dma = 0.5 * dm_rhf.copy()
    dmb = 0.5 * dm_rhf.copy()
    # Assign spin bias (+1 / -1) to atoms
    signs = []
    if mol.natm == 2:
        signs = [+1.0, -1.0]
    elif mol.natm == 3 and mol.atom_symbol(0) == "O":
        # H2O: O gets +2 bias, each H gets -1 bias
        signs = [+1.0, -1.0, -1.0]
    elif mol.natm == 4:
        # H4: alternating corners (+ - - +)
        signs = [+1.0, -1.0, -1.0, +1.0]
    else:
        return None
    aoslices = mol.aoslice_by_atom()
    for ia, sgn in enumerate(signs):
        p0, p1 = aoslices[ia, 2], aoslices[ia, 3]
        block = 0.5 * dm_rhf[p0:p1, p0:p1]
        dma[p0:p1, p0:p1] = (1.0 + 0.6 * sgn) * block
        dmb[p0:p1, p0:p1] = (1.0 - 0.6 * sgn) * block
    return np.array([dma, dmb])


def run_broken_sym_uhf(mol: gto.Mole, mf_rhf: scf.hf.SCF, conv_tol: float = 1e-12) -> scf.uhf.UHF:
    """
    Find the lowest-energy (possibly spin-symmetry-broken) UHF solution by trying:
      1. Default UHF + internal stability follow
      2. Antiferromagnetic atomic guess + internal stability follow
      3. HOMO-LUMO mixed guesses (n_pairs = 1..3) + internal stability follow
    """
    guesses = [None]
    afm = _atomic_afm_dm(mol)
    if afm is not None:
        guesses.append(afm)
    if mol.spin == 0:
        max_p = min(3, mol.nelec[0], mf_rhf.mo_coeff.shape[1] - mol.nelec[0])
        for npair in range(1, max_p + 1):
            guesses.append(_mix_homo_lumo_dm(mol, mf_rhf, n_pairs=npair))

    best_mf = None
    best_e = 1e99
    for dm0 in guesses:
        mf = scf.UHF(mol)
        mf.conv_tol = conv_tol
        mf.max_cycle = 250
        if dm0 is None:
            mf.kernel()
        else:
            mf.kernel(dm0=dm0)
        if not mf.converged:
            mf = mf.newton()
            mf.conv_tol = conv_tol
            mf.max_cycle = 100
            mf.kernel()
        # Follow internal UHF instability if present
        for _ in range(4):
            if not mf.converged:
                break
            try:
                mo1, _, stable, _ = mf.stability(internal=True, return_status=True)
            except Exception:
                break
            if stable:
                break
            dm1 = mf.make_rdm1(mo1, mf.mo_occ)
            mf_new = scf.UHF(mol)
            mf_new.conv_tol = conv_tol
            mf_new.max_cycle = 250
            mf_new.kernel(dm0=dm1)
            if not mf_new.converged:
                mf_new = mf_new.newton()
                mf_new.conv_tol = conv_tol
                mf_new.kernel(dm0=dm1)
            if mf_new.converged and mf_new.e_tot < mf.e_tot - 1e-10:
                mf = mf_new
            else:
                break
        if mf.converged and mf.e_tot < best_e:
            best_e = mf.e_tot
            best_mf = mf
    if best_mf is None:
        best_mf = scf.UHF(mol)
        best_mf.kernel()
    return best_mf


def run_fci_exact(
    mol: gto.Mole,
    mf_rhf: scf.hf.SCF,
    target_ss: float = 0.0,
    conv_tol: float = 1e-10,
    max_cycle: int = 300,
    shift: float = 0.5,
) -> Dict[str, Any]:
    """
    Compute exact FCI energy in the MO basis of `mf_rhf`, targeting spin state
    with <S^2> = target_ss (e.g., 0.0 for singlet, 0.75 for doublet, 3.75 for quartet).
    Always evaluates the UNSHIFTED Hamiltonian expectation value <psi|H|psi>
    and verifies exact <S^2>.
    """
    t0 = time.perf_counter()
    mo_c = mf_rhf.mo_coeff
    norb = mo_c.shape[1]
    nelec = mol.nelec
    h1e = mo_c.T @ mf_rhf.get_hcore() @ mo_c

    # Exact 1-electron case
    if sum(nelec) == 1:
        evals = np.linalg.eigvalsh(h1e)
        e_fci = float(evals[0] + mol.energy_nuc())
        return {
            "energy": e_fci,
            "s2": 0.75,
            "multiplicity": 2.0,
            "converged": True,
            "n_det": int(norb),
            "time_s": round(time.perf_counter() - t0, 4),
        }

    eri = ao2mo.restore(4, ao2mo.kernel(mol, mo_c), norb)
    na = math.comb(norb, nelec[0])
    nb = math.comb(norb, nelec[1])
    n_det = na * nb

    # Exact dense diagonalization for small Hilbert spaces (n_det <= 1000):
    # mathematically guaranteed global ground state in target S^2 sector,
    # immune to Davidson symmetry-trapping or excited-singlet convergence.
    if n_det <= 1000:
        h1e_abs = fci.direct_spin1.absorb_h1e(h1e, eri, norb, nelec, 0.5)
        h_mat = np.zeros((n_det, n_det), dtype=np.float64)
        s2_mat = np.zeros((n_det, n_det), dtype=np.float64)
        eye = np.eye(n_det, dtype=np.float64)
        for k in range(n_det):
            vec = eye[k].reshape(na, nb)
            h_mat[:, k] = fci.direct_spin1.contract_2e(h1e_abs, vec, norb, nelec).ravel()
            s2_mat[:, k] = fci.spin_op.contract_ss(vec, norb, nelec).ravel()
        h_mat = 0.5 * (h_mat + h_mat.T)
        s2_mat = 0.5 * (s2_mat + s2_mat.T)
        ds2 = s2_mat - target_ss * eye
        h_pen = h_mat + 5.0 * (ds2 @ ds2)
        _, evecs = np.linalg.eigh(h_pen)
        v0 = evecs[:, 0]
        e_elec = float(v0 @ h_mat @ v0)
        ss = float(v0 @ s2_mat @ v0)
        mult = float(math.sqrt(max(0.0, 4.0 * ss + 1.0)))
        return {
            "energy": float(e_elec + mol.energy_nuc()),
            "s2": ss,
            "multiplicity": mult,
            "converged": bool(abs(ss - target_ss) < 1e-6),
            "n_det": int(n_det),
            "solver": "exact_dense_eigh",
            "time_s": round(time.perf_counter() - t0, 4),
        }

    cisolver = fci.direct_spin1.FCI(mol)
    cisolver.conv_tol = conv_tol
    cisolver.max_cycle = max_cycle
    cisolver.lindep = 1e-11
    cisolver.max_space = 32
    nroots = 4 if n_det <= 100000 else 1
    cisolver.nroots = nroots
    if shift > 0.0:
        cisolver = fci.addons.fix_spin_(cisolver, shift=shift, ss=target_ss)

    e_raw, vecs_raw = cisolver.kernel(h1e, eri, norb, nelec)
    if nroots == 1:
        vec_list = [vecs_raw]
    else:
        vec_list = list(vecs_raw)

    best = None
    for v in vec_list:
        ss_v, mult_v = fci.spin_op.spin_square0(v, norb, nelec)
        e_v = float(fci.direct_spin1.energy(h1e, eri, v, norb, nelec) + mol.energy_nuc())
        if abs(ss_v - target_ss) < 1e-4:
            if best is None or e_v < best[0]:
                best = (e_v, ss_v, mult_v, v)
    if best is None:
        v0 = vec_list[0]
        ss0, mult0 = fci.spin_op.spin_square0(v0, norb, nelec)
        e0 = float(fci.direct_spin1.energy(h1e, eri, v0, norb, nelec) + mol.energy_nuc())
        best = (e0, ss0, mult0, v0)
    e_fci, ss, mult, fcivec = best

    # Retry with larger shift or nroots if spin purity drifted
    if abs(ss - target_ss) > 1e-4:
        cisolver2 = fci.direct_spin1.FCI(mol)
        cisolver2.conv_tol = conv_tol
        cisolver2.max_cycle = max_cycle + 150
        cisolver2.lindep = 1e-12
        cisolver2.max_space = 32
        cisolver2 = fci.addons.fix_spin_(cisolver2, shift=2.0, ss=target_ss)
        _, fcivec2 = cisolver2.kernel(h1e, eri, norb, nelec)
        ss2, mult2 = fci.spin_op.spin_square0(fcivec2, norb, nelec)
        if abs(ss2 - target_ss) < abs(ss - target_ss):
            fcivec, ss, mult = fcivec2, ss2, mult2
            e_fci = float(fci.direct_spin1.energy(h1e, eri, fcivec, norb, nelec) + mol.energy_nuc())

    return {
        "energy": e_fci,
        "s2": float(ss),
        "multiplicity": float(mult),
        "converged": bool(abs(ss - target_ss) < 1e-4),
        "n_det": int(n_det),
        "time_s": round(time.perf_counter() - t0, 4),
    }


def run_standard_methods(
    mol: gto.Mole,
    do_fci: bool = True,
    do_ucc: bool = True,
    target_ss: Optional[float] = None,
    conv_tol: float = 1e-12,
) -> Dict[str, Any]:
    """Run RHF/ROHF, broken-sym UHF, RMP2, RCCSD, RCCSD(T), UCCSD, UCCSD(T), and optional FCI."""
    if target_ss is None:
        s = mol.spin / 2.0
        target_ss = s * (s + 1.0)

    res: Dict[str, Any] = {
        "nao": int(mol.nao),
        "nelec": list(mol.nelec),
        "e_nuc": float(mol.energy_nuc()),
    }

    # 1. RHF / ROHF
    mf_rhf = run_rhf(mol, conv_tol=conv_tol)
    res["rhf"] = {
        "energy": float(mf_rhf.e_tot),
        "converged": bool(mf_rhf.converged),
        "s2": float(target_ss),
    }

    # 2. UHF (broken-symmetry)
    mf_uhf = run_broken_sym_uhf(mol, mf_rhf, conv_tol=conv_tol)
    ss_uhf, mult_uhf = mf_uhf.spin_square()
    res["uhf"] = {
        "energy": float(mf_uhf.e_tot),
        "converged": bool(mf_uhf.converged),
        "s2": float(ss_uhf),
        "multiplicity": float(mult_uhf),
    }

    # 1-electron shortcut: MP2/CCSD/FCI are exact = RHF/UHF
    if sum(mol.nelec) == 1:
        e1 = float(mf_rhf.e_tot)
        res["rmp2"] = {"energy": e1, "converged": True}
        res["rccsd"] = {"energy": e1, "converged": True}
        res["rccsd_t"] = {"energy": e1, "converged": True}
        if do_fci:
            res["fci"] = run_fci_exact(mol, mf_rhf, target_ss=target_ss)
        return res

    # 3. RMP2 (for closed-shell singlets)
    if mol.spin == 0:
        try:
            my_mp2 = mp.MP2(mf_rhf)
            e_corr, _ = my_mp2.kernel()
            res["rmp2"] = {"energy": float(mf_rhf.e_tot + e_corr), "converged": True}
        except Exception as exc:
            res["rmp2"] = {"energy": None, "converged": False, "error": str(exc)}

        # 4. RCCSD and RCCSD(T)
        try:
            my_cc = cc.CCSD(mf_rhf)
            my_cc.conv_tol = 1e-10
            my_cc.conv_tol_normt = 1e-8
            my_cc.max_cycle = 250
            my_cc.diis_space = 12
            my_cc.kernel()
            e_ccsd = float(my_cc.e_tot) if np.isfinite(my_cc.e_tot) else None
            res["rccsd"] = {
                "energy": e_ccsd,
                "converged": bool(my_cc.converged),
                "t1_norm": float(np.linalg.norm(my_cc.t1)) if my_cc.t1 is not None else None,
            }
            if my_cc.converged and e_ccsd is not None:
                et = float(my_cc.ccsd_t())
                e_ccsdt = float(e_ccsd + et) if np.isfinite(et) else None
                res["rccsd_t"] = {"energy": e_ccsdt, "et": et, "converged": True}
            else:
                res["rccsd_t"] = {"energy": None, "converged": False}
        except Exception as exc:
            res["rccsd"] = {"energy": None, "converged": False, "error": str(exc)}
            res["rccsd_t"] = {"energy": None, "converged": False}

    # 5. UCCSD and UCCSD(T)
    if do_ucc:
        try:
            my_ucc = cc.UCCSD(mf_uhf)
            my_ucc.conv_tol = 1e-10
            my_ucc.conv_tol_normt = 1e-8
            my_ucc.max_cycle = 250
            my_ucc.diis_space = 12
            my_ucc.kernel()
            e_uccsd = float(my_ucc.e_tot) if np.isfinite(my_ucc.e_tot) else None
            res["uccsd"] = {"energy": e_uccsd, "converged": bool(my_ucc.converged)}
            if my_ucc.converged and e_uccsd is not None:
                et_u = float(my_ucc.ccsd_t())
                e_uccsdt = float(e_uccsd + et_u) if np.isfinite(et_u) else None
                res["uccsd_t"] = {"energy": e_uccsdt, "et": et_u, "converged": True}
            else:
                res["uccsd_t"] = {"energy": None, "converged": False}
        except Exception as exc:
            res["uccsd"] = {"energy": None, "converged": False, "error": str(exc)}
            res["uccsd_t"] = {"energy": None, "converged": False}

    # 6. Exact FCI
    if do_fci:
        res["fci"] = run_fci_exact(mol, mf_rhf, target_ss=target_ss, conv_tol=1e-10)

    return res


# ---------------------------------------------------------------------------
# Benchmark Runners
# ---------------------------------------------------------------------------

def run_h2_plus(spec: Dict[str, Any]) -> Dict[str, Any]:
    print("[1/7] Running H2+ / cc-pVDZ (1e exactness / SIE)...", flush=True)
    basis = spec["basis"]
    mol_h = build_mol([("H", (0.0, 0.0, 0.0))], basis, charge=0, spin=1)
    h_atom = run_standard_methods(mol_h, do_fci=True, do_ucc=False, target_ss=0.75)

    points = []
    for r in spec["r_grid_ang"]:
        mol = build_mol(h2_geom(r), basis, charge=1, spin=1)
        data = run_standard_methods(mol, do_fci=True, do_ucc=False, target_ss=0.75)
        data["r_ang"] = r
        data["de_vs_h_mha"] = float((data["fci"]["energy"] - h_atom["fci"]["energy"]) * HA_TO_MHA)
        points.append(data)

    return {"spec": spec, "h_atom": h_atom, "points": points}


def run_h2_curve(name: str, spec: Dict[str, Any]) -> Dict[str, Any]:
    print(f"[2/7] Running {name} ({spec['basis']})...", flush=True)
    basis = spec["basis"]
    mol_h = build_mol([("H", (0.0, 0.0, 0.0))], basis, charge=0, spin=1)
    h_atom = run_standard_methods(mol_h, do_fci=True, do_ucc=False, target_ss=0.75)

    points = []
    for r in spec["r_grid_ang"]:
        mol = build_mol(h2_geom(r), basis, charge=0, spin=0)
        data = run_standard_methods(mol, do_fci=True, do_ucc=True, target_ss=0.0)
        data["r_ang"] = r
        points.append(data)

    return {
        "spec": spec,
        "h_atom": h_atom,
        "dissociation_limit_2h": float(2.0 * h_atom["fci"]["energy"]),
        "points": points,
    }


def run_he2_cp(spec: Dict[str, Any]) -> Dict[str, Any]:
    print("[3/7] Running He2 / aug-cc-pVDZ (CP-corrected dispersion)...", flush=True)
    basis_str = spec["basis"]
    ghost_basis = {"He": basis_str, "X-He": gto.basis.load(basis_str, "He")}

    mol_free = build_mol([("He", (0.0, 0.0, 0.0))], basis_str, charge=0, spin=0)
    free_monomer = run_standard_methods(mol_free, do_fci=True, do_ucc=False, target_ss=0.0, conv_tol=1e-13)

    points = []
    for r in spec["r_grid_ang"]:
        mol_dim = build_mol(he2_geom(r), basis_str, charge=0, spin=0)
        dim = run_standard_methods(mol_dim, do_fci=True, do_ucc=False, target_ss=0.0, conv_tol=1e-13)

        mol_mon = build_mol(he_ghost_geom(r), ghost_basis, charge=0, spin=0)
        mon = run_standard_methods(mol_mon, do_fci=True, do_ucc=False, target_ss=0.0, conv_tol=1e-13)

        cp_int_uha = {}
        raw_int_uha = {}
        bsse_uha = {}
        for meth in ["rhf", "rmp2", "rccsd", "rccsd_t", "fci"]:
            ed = dim.get(meth, {}).get("energy")
            em = mon.get(meth, {}).get("energy")
            ef = free_monomer.get(meth, {}).get("energy")
            if ed is not None and em is not None:
                cp_int_uha[meth] = float((ed - 2.0 * em) * HA_TO_UHA)
            if ed is not None and ef is not None:
                raw_int_uha[meth] = float((ed - 2.0 * ef) * HA_TO_UHA)
            if em is not None and ef is not None:
                bsse_uha[meth] = float(2.0 * (em - ef) * HA_TO_UHA)

        points.append({
            "r_ang": r,
            "dimer": dim,
            "monomer_ghost": mon,
            "e_int_cp_uha": cp_int_uha,
            "e_int_raw_uha": raw_int_uha,
            "bsse_uha": bsse_uha,
        })
        print(
            f"   R={r:4.2f} A | CP E_int (uHa): RHF={cp_int_uha['rhf']:8.2f}, "
            f"MP2={cp_int_uha['rmp2']:8.2f}, CCSD={cp_int_uha['rccsd']:8.2f}, "
            f"CCSD(T)={cp_int_uha['rccsd_t']:8.2f}, FCI={cp_int_uha['fci']:8.2f}",
            flush=True,
        )

    return {"spec": spec, "free_monomer": free_monomer, "points": points}


def run_h4_circle(name: str, spec: Dict[str, Any]) -> Dict[str, Any]:
    print(f"[4/7] Running {name} (R={spec['radius_ang']} A, {spec['basis']})...", flush=True)
    basis = spec["basis"]
    rad = spec["radius_ang"]
    points = []
    for theta in spec["theta_grid_deg"]:
        mol = build_mol(h4_circle_geom(rad, theta), basis, charge=0, spin=0)
        data = run_standard_methods(mol, do_fci=True, do_ucc=True, target_ss=0.0)
        data["theta_deg"] = theta
        points.append(data)
    return {"spec": spec, "points": points}


def run_h2o_sym(name: str, spec: Dict[str, Any]) -> Dict[str, Any]:
    print(f"[5/7] Running {name} ({spec['basis']})...", flush=True)
    basis = spec["basis"]
    angle = spec["angle_deg"]
    points = []
    for r in spec["r_grid_ang"]:
        t0 = time.perf_counter()
        mol = build_mol(h2o_sym_geom(r, angle), basis, charge=0, spin=0)
        data = run_standard_methods(mol, do_fci=True, do_ucc=True, target_ss=0.0)
        data["r_ang"] = r
        points.append(data)
        print(
            f"   {name} R={r:5.3f} A | RHF={data['rhf']['energy']:.6f}, "
            f"RCCSD(T)={data['rccsd_t']['energy']}, FCI={data['fci']['energy']:.6f} "
            f"(<S^2>={data['fci']['s2']:.1e}, {time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
    return {"spec": spec, "points": points}


def run_n2_sto3g(spec: Dict[str, Any]) -> Dict[str, Any]:
    print("[6/7] Running N2 / STO-3G (exact all-electron FCI)...", flush=True)
    basis = spec["basis"]
    mol_n = build_mol([("N", (0.0, 0.0, 0.0))], basis, charge=0, spin=3)
    n_atom = run_standard_methods(mol_n, do_fci=True, do_ucc=True, target_ss=3.75)

    points = []
    for r in spec["r_grid_ang"]:
        mol = build_mol(n2_geom(r), basis, charge=0, spin=0)
        data = run_standard_methods(mol, do_fci=True, do_ucc=True, target_ss=0.0)
        data["r_ang"] = r
        points.append(data)
        print(
            f"   N2/STO-3G R={r:5.3f} A | RHF={data['rhf']['energy']:.6f}, "
            f"RCCSD(T)={data['rccsd_t']['energy']}, FCI={data['fci']['energy']:.6f} "
            f"(<S^2>={data['fci']['s2']:.1e})",
            flush=True,
        )
    return {
        "spec": spec,
        "n_atom_quartet": n_atom,
        "dissociation_limit_2n": float(2.0 * n_atom["fci"]["energy"]),
        "points": points,
    }


def _solve_n2_631g_casscf_sweep(
    r_grid: List[float], ncas: int, nelecas: int, avas_ao_labels: List[str]
) -> Dict[float, Dict[str, Any]]:
    """
    Adiabatic CASSCF + SC-NEVPT2 sweep anchored at R_eq = 1.098 A using AVAS
    to pick the exact valence active space, then projecting converged MOs
    outward and inward so the valence active space remains continuous across
    triple-bond breaking.
    """
    idx_eq = min(range(len(r_grid)), key=lambda i: abs(r_grid[i] - 1.098))
    results: Dict[float, Dict[str, Any]] = {}

    def solve_one(r: float, prev_mol=None, prev_mo=None):
        mol = build_mol(n2_geom(r), "6-31g", charge=0, spin=0)
        mf = run_rhf(mol)
        mc = mcscf.CASSCF(mf, ncas, nelecas)
        mc.conv_tol = 1e-9
        mc.max_cycle_macro = 150
        mc.fcisolver.conv_tol = 1e-10
        mc.fcisolver.max_cycle = 250
        mc.fix_spin_(shift=0.5, ss=0.0)
        if prev_mo is not None and prev_mol is not None:
            mo0 = mcscf.project_init_guess(mc, prev_mo, prev_mol=prev_mol)
        else:
            ncas_av, nelecas_av, mo_av = avas.avas(mf, avas_ao_labels, threshold=0.1)
            if ncas_av == ncas and nelecas_av == nelecas:
                mo0 = mo_av
            else:
                print(
                    f"   [warn] AVAS gave ({nelecas_av},{ncas_av}) vs target ({nelecas},{ncas}); "
                    f"falling back to mo_av ordering",
                    flush=True,
                )
                mo0 = mo_av
        mc.kernel(mo0)
        e_cas = float(mc.e_tot)
        try:
            e_corr_nev = float(mrpt.NEVPT(mc).kernel())
            e_nevpt2 = float(e_cas + e_corr_nev)
        except Exception as exc:
            e_nevpt2 = None
            print(f"   [warn] NEVPT2({nelecas},{ncas}) failed at R={r}: {exc}", flush=True)
        # Verify singlet spin purity in active space
        ss_cas, _ = fci.spin_op.spin_square0(mc.ci, ncas, (nelecas // 2, nelecas // 2))
        return mol, mc.mo_coeff, {
            "e_casscf": e_cas,
            "e_nevpt2": e_nevpt2,
            "converged": bool(mc.converged),
            "s2": float(ss_cas),
        }

    # Anchor at equilibrium
    mol_eq, mo_eq, res_eq = solve_one(r_grid[idx_eq])
    results[r_grid[idx_eq]] = res_eq

    # Sweep outward (stretching)
    pmol, pmo = mol_eq, mo_eq
    for i in range(idx_eq + 1, len(r_grid)):
        pmol, pmo, res = solve_one(r_grid[i], pmol, pmo)
        results[r_grid[i]] = res

    # Sweep inward (compression)
    pmol, pmo = mol_eq, mo_eq
    for i in range(idx_eq - 1, -1, -1):
        pmol, pmo, res = solve_one(r_grid[i], pmol, pmo)
        results[r_grid[i]] = res

    return results


def run_n2_631g(spec: Dict[str, Any]) -> Dict[str, Any]:
    print("[6b/7] Running N2 / 6-31G (RHF/UHF/CCSD(T)/CASSCF(6,6)+NEVPT2/CASSCF(10,8)+NEVPT2)...", flush=True)
    basis = spec["basis"]
    mol_n = build_mol([("N", (0.0, 0.0, 0.0))], basis, charge=0, spin=3)
    n_atom = run_standard_methods(mol_n, do_fci=True, do_ucc=True, target_ss=3.75)

    cas66 = _solve_n2_631g_casscf_sweep(spec["r_grid_ang"], ncas=6, nelecas=6, avas_ao_labels=["N 2p"])
    cas108 = _solve_n2_631g_casscf_sweep(spec["r_grid_ang"], ncas=8, nelecas=10, avas_ao_labels=["N 2s", "N 2p"])

    points = []
    for r in spec["r_grid_ang"]:
        mol = build_mol(n2_geom(r), basis, charge=0, spin=0)
        data = run_standard_methods(mol, do_fci=False, do_ucc=True, target_ss=0.0)
        data["r_ang"] = r
        data["casscf_6_6"] = cas66[r]
        data["casscf_10_8"] = cas108[r]
        points.append(data)
        print(
            f"   N2/6-31G R={r:5.3f} A | RCCSD(T)={data['rccsd_t']['energy']}, "
            f"CAS(6,6)={cas66[r]['e_casscf']:.6f}, NEVPT2(6,6)={cas66[r]['e_nevpt2']}, "
            f"NEVPT2(10,8)={cas108[r]['e_nevpt2']}",
            flush=True,
        )

    return {
        "spec": spec,
        "n_atom_quartet": n_atom,
        "dissociation_limit_2n_fci": float(2.0 * n_atom["fci"]["energy"]),
        "points": points,
    }


def run_size_consistency(spec: Dict[str, Any]) -> Dict[str, Any]:
    print("[7/7] Running size-consistency benchmarks (H2...H2 eq/stretched, He...Be at R=100 A)...", flush=True)
    r_sep = spec["r_sep_ang"]
    out: Dict[str, Any] = {"spec": spec}

    # 1. H2...H2 equilibrium & stretched in STO-3G and cc-pVDZ
    for label, r_hh in [("h2_eq", spec["h2_eq_r"]), ("h2_stretched", spec["h2_stretched_r"])]:
        for basis, btag in [("sto-3g", "sto3g"), ("cc-pvdz", "ccpvdz")]:
            key = f"{label}_{btag}"
            mol_mono = build_mol(h2_geom(r_hh), basis, charge=0, spin=0)
            mol_dim = build_mol(h2_dimer_geom(r_hh, r_sep), basis, charge=0, spin=0)
            mono = run_standard_methods(mol_mono, do_fci=True, do_ucc=True, target_ss=0.0)
            dim = run_standard_methods(mol_dim, do_fci=True, do_ucc=True, target_ss=0.0)
            sc_err_uha = {}
            for meth in ["rhf", "uhf", "rmp2", "rccsd", "rccsd_t", "fci"]:
                ed = dim.get(meth, {}).get("energy")
                em = mono.get(meth, {}).get("energy")
                if ed is not None and em is not None:
                    sc_err_uha[meth] = float((ed - 2.0 * em) * HA_TO_UHA)
            out[key] = {
                "basis": basis,
                "r_hh_ang": r_hh,
                "r_sep_ang": r_sep,
                "monomer": mono,
                "dimer": dim,
                "sc_error_uha": sc_err_uha,
            }
            print(f"   {key}: FCI SC err = {sc_err_uha.get('fci'):.3e} uHa", flush=True)

    # 2. He...Be at 100 A in STO-3G and 6-31G
    for basis, btag in [("sto-3g", "sto3g"), ("6-31g", "631g")]:
        key = f"he_be_{btag}"
        mol_he = build_mol([("He", (0.0, 0.0, 0.0))], basis, charge=0, spin=0)
        mol_be = build_mol([("Be", (0.0, 0.0, 0.0))], basis, charge=0, spin=0)
        mol_dim = build_mol(he_be_geom(r_sep), basis, charge=0, spin=0)
        res_he = run_standard_methods(mol_he, do_fci=True, do_ucc=True, target_ss=0.0)
        res_be = run_standard_methods(mol_be, do_fci=True, do_ucc=True, target_ss=0.0)
        res_dim = run_standard_methods(mol_dim, do_fci=True, do_ucc=True, target_ss=0.0)
        sc_err_uha = {}
        for meth in ["rhf", "uhf", "rmp2", "rccsd", "rccsd_t", "fci"]:
            ed = res_dim.get(meth, {}).get("energy")
            e1 = res_he.get(meth, {}).get("energy")
            e2 = res_be.get(meth, {}).get("energy")
            if ed is not None and e1 is not None and e2 is not None:
                sc_err_uha[meth] = float((ed - (e1 + e2)) * HA_TO_UHA)
        out[key] = {
            "basis": basis,
            "r_sep_ang": r_sep,
            "he": res_he,
            "be": res_be,
            "dimer": res_dim,
            "sc_error_uha": sc_err_uha,
        }
        print(f"   {key}: FCI SC err = {sc_err_uha.get('fci'):.3e} uHa", flush=True)

    return out


# ---------------------------------------------------------------------------
# Summary Diagnostics
# ---------------------------------------------------------------------------

def compute_npe(points: List[Dict[str, Any]], method: str, ref_method: str = "fci") -> Optional[Dict[str, float]]:
    errs = []
    for p in points:
        em = p.get(method, {}).get("energy")
        er = p.get(ref_method, {}).get("energy")
        if em is not None and er is not None:
            errs.append(em - er)
    if len(errs) < 2:
        return None
    npe_ha = float(max(errs) - min(errs))
    max_abs_ha = float(max(abs(x) for x in errs))
    return {
        "n_pts": len(errs),
        "npe_mha": npe_ha * HA_TO_MHA,
        "npe_kcal": npe_ha * HA_TO_KCAL,
        "max_abs_err_mha": max_abs_ha * HA_TO_MHA,
        "min_err_mha": float(min(errs)) * HA_TO_MHA,
        "max_err_mha": float(max(errs)) * HA_TO_MHA,
    }


def build_summary(results: Dict[str, Any]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}

    for curve in [
        "h2_sto3g",
        "h2_ccpvdz",
        "h4_vhg_sto3g",
        "h4_vhg_631g",
        "h4_compact_sto3g",
        "h4_compact_631g",
        "h2o_sym_sto3g",
        "h2o_sym_631g",
        "n2_sto3g",
    ]:
        pts = results[curve]["points"]
        summary[curve] = {
            m: compute_npe(pts, m, "fci")
            for m in ["rhf", "uhf", "rmp2", "rccsd", "rccsd_t", "uccsd", "uccsd_t"]
        }

    # H4 barrier summary: E(90 deg) - E(85 deg) and E(90 deg) - E(80 deg)
    barriers = {}
    for h4_key in ["h4_vhg_sto3g", "h4_vhg_631g", "h4_compact_sto3g", "h4_compact_631g"]:
        by_th = {p["theta_deg"]: p for p in results[h4_key]["points"]}
        b = {}
        for m in ["rhf", "uhf", "rccsd", "rccsd_t", "fci"]:
            e90 = by_th[90.0].get(m, {}).get("energy")
            e85 = by_th[85.0].get(m, {}).get("energy")
            e80 = by_th[80.0].get(m, {}).get("energy")
            if e90 is not None and e85 is not None and e80 is not None:
                b[m] = {
                    "barrier_90_85_mha": float((e90 - e85) * HA_TO_MHA),
                    "barrier_90_80_mha": float((e90 - e80) * HA_TO_MHA),
                }
        barriers[h4_key] = b
    summary["h4_barriers"] = barriers

    # He2 CP dispersion minimum
    he2_min = {}
    for m in ["rhf", "rmp2", "rccsd", "rccsd_t", "fci"]:
        vals = [(p["r_ang"], p["e_int_cp_uha"][m]) for p in results["he2_augccpvdz_cp"]["points"] if m in p["e_int_cp_uha"]]
        r_min, e_min = min(vals, key=lambda kv: kv[1])
        e_297 = next(p["e_int_cp_uha"][m] for p in results["he2_augccpvdz_cp"]["points"] if abs(p["r_ang"] - 2.97) < 1e-6)
        he2_min[m] = {"r_min_ang": r_min, "e_min_uha": e_min, "e_at_2.97A_uha": e_297}
    summary["he2_cp_summary"] = he2_min

    # Size-consistency check
    summary["size_consistency_fci_uha"] = {
        k: v["sc_error_uha"]
        for k, v in results["size_consistency"].items()
        if isinstance(v, dict) and "sc_error_uha" in v
    }

    return summary


def main():
    parser = argparse.ArgumentParser(description="Compute exact FCI & baseline reference suite.")
    parser.add_argument("--out", type=str, default="/content/fci_references.json")
    args, _ = parser.parse_known_args()

    t_start = time.perf_counter()
    spec = get_benchmark_spec()

    import pyscf
    results: Dict[str, Any] = {
        "metadata": {
            "pyscf_version": pyscf.__version__,
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    }

    results["h2_plus_ccpvdz"] = run_h2_plus(spec["h2_plus_ccpvdz"])
    results["h2_sto3g"] = run_h2_curve("h2_sto3g", spec["h2_sto3g"])
    results["h2_ccpvdz"] = run_h2_curve("h2_ccpvdz", spec["h2_ccpvdz"])
    results["he2_augccpvdz_cp"] = run_he2_cp(spec["he2_augccpvdz_cp"])
    results["h4_vhg_sto3g"] = run_h4_circle("h4_vhg_sto3g", spec["h4_vhg_sto3g"])
    results["h4_vhg_631g"] = run_h4_circle("h4_vhg_631g", spec["h4_vhg_631g"])
    results["h4_compact_sto3g"] = run_h4_circle("h4_compact_sto3g", spec["h4_compact_sto3g"])
    results["h4_compact_631g"] = run_h4_circle("h4_compact_631g", spec["h4_compact_631g"])
    results["h2o_sym_sto3g"] = run_h2o_sym("h2o_sym_sto3g", spec["h2o_sym_sto3g"])
    results["h2o_sym_631g"] = run_h2o_sym("h2o_sym_631g", spec["h2o_sym_631g"])
    results["n2_sto3g"] = run_n2_sto3g(spec["n2_sto3g"])
    results["n2_631g"] = run_n2_631g(spec["n2_631g"])
    results["size_consistency"] = run_size_consistency(spec["size_consistency"])
    results["summary"] = build_summary(results)
    results["metadata"]["total_runtime_s"] = round(time.perf_counter() - t_start, 2)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n=== DONE in {results['metadata']['total_runtime_s']} s -> {args.out} ===", flush=True)
    print(json.dumps(results["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
