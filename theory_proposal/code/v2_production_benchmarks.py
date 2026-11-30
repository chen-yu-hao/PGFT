#!/usr/bin/env python3
"""
Phase 2 Production-Scale Quantum Chemistry Benchmark Suite (`PC-FMT v2` & `v2(T)`)
===================================================================================
Generates and audits the Extended Production Reference Dataset (`v2_references.json`)
using PySCF (`FCI`, `RHF`/`ROHF`, broken-symmetry `UHF`, `RMP2`, `RCCSD`, `RCCSD(T)`,
`ROHF-UCCSD(T)`, `UCCSD(T)`, and adiabatic `CASSCF + SC-NEVPT2`), AND exposes all
canonical geometries, molecule builders, and Phase 2 evaluation/scaling harnesses.

Production Suites:
  1. `n2_ccpvdz`           : N2 / cc-pVDZ triple-bond dissociation (28 AOs, 14 pts + N 4S)
  2. `h2o_ccpvdz`          : H2O / cc-pVDZ symmetric double-bond stretch (24 AOs, 11 pts + O 3P + H)
  3. `beh2_c2v_631g`       : BeH2 C2v insertion (Purvis-Shepard-Brown-Bartlett, 6-31G exact FCI, 11 pts)
  4. `beh2_c2v_ccpvdz`     : BeH2 C2v insertion (cc-pVDZ, CAS(4,4)/CAS(4,6)+NEVPT2 & RCCSD(T), 11 pts)
  5. `c2h4_torsion_ccpvdz` : C2H4 90 deg double-bond torsion (cc-pVDZ, 48 AOs, 6 pts, CAS(2,2)/(4,4)+NEVPT2)
  6. `f2_ccpvdz`           : F2 / cc-pVDZ bond dissociation (28 AOs, 11 pts + F 2P)
  7. `h3_barrier_ccpvdz`   : H + H2 -> H3‡ open-shell doublet reaction barrier (cc-pVDZ, exact FCI + ROHF-UCCSD(T))
  8. `thermochemistry_ccpvdz` : 4 closed-shell reaction energies in cc-pVDZ vs all-electron RCCSD(T)
  9. `scaling_ladder`      : Molecular AO scaling ladder (N_AO = 7 -> 86)

All computations execute on Google Colab FP64.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np
    from pyscf import ao2mo, cc, fci, gto, mcscf, mp, mrpt, scf
    from pyscf.mcscf import avas
except ImportError:
    np = None  # type: ignore
    ao2mo = cc = fci = gto = mcscf = mp = mrpt = scf = avas = None  # type: ignore

HA_TO_KCAL = 627.5094740631
HA_TO_MHA = 1000.0
HA_TO_UHA = 1.0e6
BOHR_TO_ANG = 0.529177210903


# ---------------------------------------------------------------------------
# Reusable Geometry & Molecule Builders
# ---------------------------------------------------------------------------

def build_mol(
    atom: List[Tuple[str, Tuple[float, float, float]]],
    basis: Any,
    charge: int = 0,
    spin: int = 0,
    unit: str = "Angstrom",
    max_memory: int = 44000,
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


def n2_geom(r: float) -> List[Tuple[str, Tuple[float, float, float]]]:
    return [("N", (0.0, 0.0, 0.0)), ("N", (0.0, 0.0, float(r)))]


def f2_geom(r: float) -> List[Tuple[str, Tuple[float, float, float]]]:
    return [("F", (0.0, 0.0, 0.0)), ("F", (0.0, 0.0, float(r)))]


def h2_geom(r: float) -> List[Tuple[str, Tuple[float, float, float]]]:
    return [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, float(r)))]


def h2o_sym_geom(r_oh: float, angle_deg: float = 104.5) -> List[Tuple[str, Tuple[float, float, float]]]:
    half = math.radians(angle_deg / 2.0)
    x = r_oh * math.sin(half)
    z = r_oh * math.cos(half)
    return [
        ("O", (0.0, 0.0, 0.0)),
        ("H", (+x, 0.0, z)),
        ("H", (-x, 0.0, z)),
    ]


def beh2_c2v_geom_bohr(z_bohr: float) -> List[Tuple[str, Tuple[float, float, float]]]:
    """
    Canonical Purvis-Shepard-Brown-Bartlett (IJQC 23, 835, 1983) C2v insertion
    pathway for Be + H2 -> BeH2, in Bohr:
      Be at (0, 0, 0), H at (0, +/- y, z) with y(z) = 2.54 - 0.46 * z.
    At z = 0.0 bohr: linear BeH2 with R(Be-H) = 2.54 bohr (1.3441 A).
    At z = 4.0 bohr: Be + H2 with R(H-H) = 1.40 bohr (0.7408 A).
    Avoided crossing region: z ~ 2.75 - 3.00 bohr.
    """
    y = 2.54 - 0.46 * float(z_bohr)
    z = float(z_bohr)
    return [
        ("Be", (0.0, 0.0, 0.0)),
        ("H", (0.0, +y, z)),
        ("H", (0.0, -y, z)),
    ]


def c2h4_torsion_geom(
    phi_deg: float,
    r_cc: float = 1.339,
    r_ch: float = 1.087,
    hch_deg: float = 117.4,
) -> List[Tuple[str, Tuple[float, float, float]]]:
    """
    Ethylene double-bond torsion around the C=C z-axis.
    At phi = 0 deg: planar D2h in xz-plane (pi/pi* orbitals along y).
    At phi = 90 deg: D2d diradical (C1H2 in xz-plane, C2H2 in yz-plane).
    """
    half_cc = 0.5 * r_cc
    alpha = math.radians(hch_deg / 2.0)
    rho = r_ch * math.sin(alpha)
    dz = r_ch * math.cos(alpha)
    phi = math.radians(float(phi_deg))
    cp, sp = math.cos(phi), math.sin(phi)
    return [
        ("C", (0.0, 0.0, -half_cc)),
        ("C", (0.0, 0.0, +half_cc)),
        ("H", (+rho, 0.0, -half_cc - dz)),
        ("H", (-rho, 0.0, -half_cc - dz)),
        ("H", (+rho * cp, +rho * sp, +half_cc + dz)),
        ("H", (-rho * cp, -rho * sp, +half_cc + dz)),
    ]


def h3_collinear_geom(r1: float, r2: float) -> List[Tuple[str, Tuple[float, float, float]]]:
    """Collinear H(1)--H(2)--H(3) along z-axis with adjacent distances r1, r2 (Angstrom)."""
    return [
        ("H", (0.0, 0.0, -float(r1))),
        ("H", (0.0, 0.0, 0.0)),
        ("H", (0.0, 0.0, +float(r2))),
    ]


def thermo_geometries() -> Dict[str, List[Tuple[str, Tuple[float, float, float]]]]:
    """Standard experimental equilibrium geometries (Angstrom) for thermochemical species."""
    # NH3: C3v, R_NH = 1.012 A, angle HNH = 106.67 deg
    r_nh = 1.012
    hnh = math.radians(106.67)
    # sin(theta_z) = 2/sqrt(3) * sin(hnh/2)
    sin_tz = (2.0 / math.sqrt(3.0)) * math.sin(hnh / 2.0)
    cos_tz = math.sqrt(max(0.0, 1.0 - sin_tz * sin_tz))
    nh3 = [("N", (0.0, 0.0, 0.0))]
    for k in range(3):
        ang = 2.0 * math.pi * k / 3.0
        nh3.append(("H", (r_nh * sin_tz * math.cos(ang), r_nh * sin_tz * math.sin(ang), -r_nh * cos_tz)))

    # H2CO: C2v in xz-plane, R_CO = 1.203 A, R_CH = 1.101 A, angle HCH = 116.5 deg
    r_co_f = 1.203
    r_ch_f = 1.101
    half_hch = math.radians(116.5 / 2.0)
    h2co = [
        ("C", (0.0, 0.0, 0.0)),
        ("O", (0.0, 0.0, r_co_f)),
        ("H", (+r_ch_f * math.sin(half_hch), 0.0, -r_ch_f * math.cos(half_hch))),
        ("H", (-r_ch_f * math.sin(half_hch), 0.0, -r_ch_f * math.cos(half_hch))),
    ]

    # C2H6: D3d staggered, R_CC = 1.536 A, R_CH = 1.094 A, angle HCC = 111.17 deg
    r_cc_e = 1.536
    r_ch_e = 1.094
    hcc = math.radians(111.17)
    rho_e = r_ch_e * math.sin(hcc)
    dz_e = -r_ch_e * math.cos(hcc)  # outward from C-C midpoint since hcc > 90 deg
    c2h6 = [
        ("C", (0.0, 0.0, -0.5 * r_cc_e)),
        ("C", (0.0, 0.0, +0.5 * r_cc_e)),
    ]
    for k in range(3):
        a1 = 2.0 * math.pi * k / 3.0
        c2h6.append(("H", (rho_e * math.cos(a1), rho_e * math.sin(a1), -0.5 * r_cc_e - dz_e)))
        a2 = a1 + math.pi / 3.0
        c2h6.append(("H", (rho_e * math.cos(a2), rho_e * math.sin(a2), +0.5 * r_cc_e + dz_e)))

    return {
        "H2": h2_geom(0.7414),
        "F2": f2_geom(1.4119),
        "HF": [("H", (0.0, 0.0, 0.0)), ("F", (0.0, 0.0, 0.9168))],
        "N2": n2_geom(1.0977),
        "NH3": nh3,
        "CO": [("C", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, 1.1283))],
        "H2CO": h2co,
        "C2H4": c2h4_torsion_geom(0.0),
        "C2H6": c2h6,
    }


def scaling_ladder_specs() -> List[Dict[str, Any]]:
    """
    Smooth closed-shell molecular scaling ladder from N_AO = 7 to 86.
    """
    tg = thermo_geometries()
    # CH4: Td, R_CH = 1.087 A
    d_ch4 = 1.087 / math.sqrt(3.0)
    ch4 = [
        ("C", (0.0, 0.0, 0.0)),
        ("H", (+d_ch4, +d_ch4, +d_ch4)),
        ("H", (+d_ch4, -d_ch4, -d_ch4)),
        ("H", (-d_ch4, +d_ch4, -d_ch4)),
        ("H", (-d_ch4, -d_ch4, +d_ch4)),
    ]
    # (H2O)2: Cs hydrogen-bonded water dimer (standard equilibrium geometry, Angstrom)
    h2o_dimer = [
        ("O", (-1.4550, 0.0000, 0.0000)),
        ("H", (-0.4950, 0.0000, 0.0000)),
        ("H", (-1.7750, 0.9050, 0.0000)),
        ("O", (+1.4550, 0.0000, 0.0000)),
        ("H", (+1.9500, -0.4500, +0.6750)),
        ("H", (+1.9500, -0.4500, -0.6750)),
    ]
    # C3H4 (allene, D2d): C=C = 1.308 A, C-H = 1.087 A, HCH = 118.2 deg -> 62 AOs in cc-pVDZ
    r_cc_a = 1.308
    r_ch_a = 1.087
    half_a = math.radians(118.2 / 2.0)
    rho_a = r_ch_a * math.sin(half_a)
    dz_a = r_ch_a * math.cos(half_a)
    c3h4 = [
        ("C", (0.0, 0.0, 0.0)),
        ("C", (0.0, 0.0, -r_cc_a)),
        ("C", (0.0, 0.0, +r_cc_a)),
        ("H", (+rho_a, 0.0, -r_cc_a - dz_a)),
        ("H", (-rho_a, 0.0, -r_cc_a - dz_a)),
        ("H", (0.0, +rho_a, +r_cc_a + dz_a)),
        ("H", (0.0, -rho_a, +r_cc_a + dz_a)),
    ]
    # (H2O)3: cyclic water trimer (O-O ~ 2.85 A) -> 72 AOs in cc-pVDZ
    r_ring = 2.85 / math.sqrt(3.0)
    h2o_trimer = []
    for k in range(3):
        th = 2.0 * math.pi * k / 3.0
        th_next = 2.0 * math.pi * ((k + 1) % 3) / 3.0
        ox, oy = r_ring * math.cos(th), r_ring * math.sin(th)
        nx, ny = r_ring * math.cos(th_next), r_ring * math.sin(th_next)
        vx, vy = nx - ox, ny - oy
        vn = math.hypot(vx, vy)
        ux, uy = vx / vn, vy / vn
        # H_donor along O->O_next
        hx1, hy1, hz1 = ox + 0.96 * ux, oy + 0.96 * uy, 0.0
        # H_free tilted outward at ~104.5 deg and alternating out-of-plane z
        sgn_z = 1.0 if k % 2 == 0 else -1.0
        rx, ry = ox / r_ring, oy / r_ring
        hx2, hy2, hz2 = ox + 0.72 * rx, oy + 0.72 * ry, sgn_z * 0.63
        h2o_trimer.extend([("O", (ox, oy, 0.0)), ("H", (hx1, hy1, hz1)), ("H", (hx2, hy2, hz2))])

    # trans-1,3-butadiene (C4H6, C2h planar in xy-plane): 86 AOs in cc-pVDZ
    # C2-C3 = 1.454 A, C1=C2 = C3=C4 = 1.338 A, CCC = 123.6 deg, C-H = 1.087 A
    c2x, c2y = -0.727, 0.0
    c3x, c3y = +0.727, 0.0
    ang_ccc = math.radians(180.0 - 123.6)
    c1x = c2x - 1.338 * math.cos(ang_ccc)
    c1y = c2y + 1.338 * math.sin(ang_ccc)
    c4x = c3x + 1.338 * math.cos(ang_ccc)
    c4y = c3y - 1.338 * math.sin(ang_ccc)
    # Unit vectors along C2->C1 and C3->C4
    u1x, u1y = (c1x - c2x) / 1.338, (c1y - c2y) / 1.338
    # Outward H vectors on C2, C3 (bisector) and terminal C1, C4 (+/- 120 deg from C=C)
    h2_ang = math.radians(-118.2)
    h3_ang = math.radians(+61.8)
    c1_ang = math.atan2(u1y, u1x)
    c4h6 = [
        ("C", (c1x, c1y, 0.0)),
        ("C", (c2x, c2y, 0.0)),
        ("C", (c3x, c3y, 0.0)),
        ("C", (c4x, c4y, 0.0)),
        ("H", (c2x + 1.087 * math.cos(h2_ang), c2y + 1.087 * math.sin(h2_ang), 0.0)),
        ("H", (c3x + 1.087 * math.cos(h3_ang), c3y + 1.087 * math.sin(h3_ang), 0.0)),
        ("H", (c1x + 1.087 * math.cos(c1_ang + math.radians(60.0)), c1y + 1.087 * math.sin(c1_ang + math.radians(60.0)), 0.0)),
        ("H", (c1x + 1.087 * math.cos(c1_ang - math.radians(60.0)), c1y + 1.087 * math.sin(c1_ang - math.radians(60.0)), 0.0)),
        ("H", (c4x - 1.087 * math.cos(c1_ang + math.radians(60.0)), c4y - 1.087 * math.sin(c1_ang + math.radians(60.0)), 0.0)),
        ("H", (c4x - 1.087 * math.cos(c1_ang - math.radians(60.0)), c4y - 1.087 * math.sin(c1_ang - math.radians(60.0)), 0.0)),
    ]

    return [
        {"name": "h2o_sto3g", "basis": "sto-3g", "atom": h2o_sym_geom(0.958)},
        {"name": "h2o_631g", "basis": "6-31g", "atom": h2o_sym_geom(0.958)},
        {"name": "h2o_ccpvdz", "basis": "cc-pvdz", "atom": h2o_sym_geom(0.958)},
        {"name": "n2_ccpvdz", "basis": "cc-pvdz", "atom": tg["N2"]},
        {"name": "ch4_ccpvdz", "basis": "cc-pvdz", "atom": ch4},
        {"name": "c2h4_ccpvdz", "basis": "cc-pvdz", "atom": tg["C2H4"]},
        {"name": "h2o_dimer_ccpvdz", "basis": "cc-pvdz", "atom": h2o_dimer},
        {"name": "h2o_ccpvtz", "basis": "cc-pvtz", "atom": h2o_sym_geom(0.958)},
        {"name": "c2h6_ccpvdz", "basis": "cc-pvdz", "atom": tg["C2H6"]},
        {"name": "c3h4_allene_ccpvdz", "basis": "cc-pvdz", "atom": c3h4},
        {"name": "h2o_trimer_ccpvdz", "basis": "cc-pvdz", "atom": h2o_trimer},
        {"name": "c4h6_butadiene_ccpvdz", "basis": "cc-pvdz", "atom": c4h6},
    ]


def get_v2_benchmark_spec() -> Dict[str, Any]:
    return {
        "n2_ccpvdz": {
            "basis": "cc-pvdz",
            "r_grid_ang": [0.9, 1.0, 1.098, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0, 2.2, 2.5, 3.0, 3.5],
        },
        "h2o_ccpvdz": {
            "basis": "cc-pvdz",
            "angle_deg": 104.5,
            "r_grid_ang": [0.8, 0.958, 1.1, 1.3, 1.5, 1.7, 1.9, 2.1, 2.3, 2.5, 2.8],
        },
        "beh2_c2v_631g": {
            "basis": "6-31g",
            "unit": "Bohr",
            "z_grid_bohr": [0.0, 1.0, 2.0, 2.5, 2.75, 2.85, 2.95, 3.0, 3.25, 3.5, 4.0],
        },
        "beh2_c2v_ccpvdz": {
            "basis": "cc-pvdz",
            "unit": "Bohr",
            "z_grid_bohr": [0.0, 1.0, 2.0, 2.5, 2.75, 2.85, 2.95, 3.0, 3.25, 3.5, 4.0],
        },
        "c2h4_torsion_ccpvdz": {
            "basis": "cc-pvdz",
            "r_cc_ang": 1.339,
            "r_ch_ang": 1.087,
            "hch_deg": 117.4,
            "phi_grid_deg": [0.0, 30.0, 60.0, 75.0, 85.0, 90.0],
        },
        "f2_ccpvdz": {
            "basis": "cc-pvdz",
            "r_grid_ang": [1.1, 1.2, 1.3, 1.412, 1.5, 1.65, 1.8, 2.0, 2.4, 2.8, 3.5],
        },
        "h3_barrier_ccpvdz": {
            "basis": "cc-pvdz",
            "r_h2_ang": 0.7414,
            "r_ts_ang": 0.9297,
            "profile_r1_r2_ang": [
                [0.7414, 100.0],
                [0.7414, 3.0],
                [0.75, 2.0],
                [0.78, 1.4],
                [0.83, 1.1],
                [0.9297, 0.9297],
                [0.95, 0.95],
            ],
        },
        "thermochemistry_ccpvdz": {
            "basis": "cc-pvdz",
            "reactions": {
                "h2_f2_to_2hf": {"reactants": {"H2": 1, "F2": 1}, "products": {"HF": 2}},
                "n2_3h2_to_2nh3": {"reactants": {"N2": 1, "H2": 3}, "products": {"NH3": 2}},
                "co_h2_to_h2co": {"reactants": {"CO": 1, "H2": 1}, "products": {"H2CO": 1}},
                "c2h4_h2_to_c2h6": {"reactants": {"C2H4": 1, "H2": 1}, "products": {"C2H6": 1}},
            },
        },
        "scaling_ladder": {
            "systems": [s["name"] for s in scaling_ladder_specs()],
        },
    }


# ---------------------------------------------------------------------------
# Electronic Structure Reference Solvers
# ---------------------------------------------------------------------------

def run_rhf(mol: gto.Mole, conv_tol: float = 1e-12, dm0: Optional[np.ndarray] = None) -> scf.hf.SCF:
    mf = scf.RHF(mol) if mol.spin == 0 else scf.ROHF(mol)
    mf.conv_tol = conv_tol
    mf.max_cycle = 300
    if dm0 is not None:
        mf.kernel(dm0=dm0)
    else:
        mf.kernel()
    if not mf.converged:
        mf = mf.newton()
        mf.conv_tol = conv_tol
        mf.max_cycle = 120
        mf.kernel()
    return mf


def _mix_homo_lumo_dm(mol: gto.Mole, mf_rhf: scf.hf.SCF, n_pairs: int = 1, angle: float = math.pi / 4.0):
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
    return np.array([(ca * occ_a) @ ca.T, (cb * occ_b) @ cb.T])


def _atomic_afm_dm(mol: gto.Mole) -> Optional[np.ndarray]:
    if mol.spin != 0 or mol.natm < 2:
        return None
    dm_rhf = scf.hf.init_guess_by_atom(mol)
    dma = 0.5 * dm_rhf.copy()
    dmb = 0.5 * dm_rhf.copy()
    if mol.natm == 2:
        signs = [+1.0, -1.0]
    elif mol.natm == 3 and mol.atom_symbol(0) in ("O", "Be"):
        signs = [+1.0, -1.0, -1.0]
    elif mol.natm == 6 and mol.atom_symbol(0) == "C" and mol.atom_symbol(1) == "C":
        signs = [+1.0, -1.0, +0.3, +0.3, -0.3, -0.3]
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
        mf.max_cycle = 300
        mf.kernel() if dm0 is None else mf.kernel(dm0=dm0)
        if not mf.converged:
            mf = mf.newton()
            mf.conv_tol = conv_tol
            mf.max_cycle = 120
            mf.kernel()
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
            mf_new.max_cycle = 300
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
    max_cycle: int = 350,
    shift: float = 0.5,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    mo_c = mf_rhf.mo_coeff
    norb = mo_c.shape[1]
    nelec = mol.nelec
    h1e = mo_c.T @ mf_rhf.get_hcore() @ mo_c

    if sum(nelec) == 1:
        evals = np.linalg.eigvalsh(h1e)
        return {
            "energy": float(evals[0] + mol.energy_nuc()),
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

    cisolver = fci.direct_spin1.FCI(mol)
    cisolver.conv_tol = conv_tol
    cisolver.max_cycle = max_cycle
    cisolver.lindep = 1e-11
    cisolver.max_space = 32
    nroots = 3 if n_det <= 100000 else 1
    cisolver.nroots = nroots
    if shift > 0.0:
        cisolver = fci.addons.fix_spin_(cisolver, shift=shift, ss=target_ss)

    _, vecs_raw = cisolver.kernel(h1e, eri, norb, nelec)
    vec_list = [vecs_raw] if nroots == 1 else list(vecs_raw)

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
    do_fci: bool = False,
    do_uhf: bool = True,
    do_ucc: bool = True,
    do_rohf_ucc: bool = False,
    target_ss: Optional[float] = None,
    conv_tol: float = 1e-12,
    mf_rhf_override: Optional[scf.hf.SCF] = None,
    record_times: bool = False,
) -> Dict[str, Any]:
    if target_ss is None:
        s = mol.spin / 2.0
        target_ss = s * (s + 1.0)

    res: Dict[str, Any] = {
        "nao": int(mol.nao),
        "nelec": list(mol.nelec),
        "e_nuc": float(mol.energy_nuc()),
    }

    t0 = time.perf_counter()
    mf_rhf = mf_rhf_override if mf_rhf_override is not None else run_rhf(mol, conv_tol=conv_tol)
    t_rhf = time.perf_counter() - t0
    res["rhf"] = {
        "energy": float(mf_rhf.e_tot),
        "converged": bool(mf_rhf.converged),
        "s2": float(target_ss),
    }
    if record_times:
        res["rhf"]["time_s"] = round(t_rhf, 4)

    mf_uhf = None
    if do_uhf:
        mf_uhf = run_broken_sym_uhf(mol, mf_rhf, conv_tol=conv_tol)
        ss_uhf, mult_uhf = mf_uhf.spin_square()
        res["uhf"] = {
            "energy": float(mf_uhf.e_tot),
            "converged": bool(mf_uhf.converged),
            "s2": float(ss_uhf),
            "multiplicity": float(mult_uhf),
        }

    if sum(mol.nelec) == 1:
        e1 = float(mf_rhf.e_tot)
        res["rmp2"] = {"energy": e1, "converged": True}
        res["rccsd"] = {"energy": e1, "converged": True}
        res["rccsd_t"] = {"energy": e1, "converged": True}
        if do_rohf_ucc:
            res["rohf_uccsd"] = {"energy": e1, "converged": True}
            res["rohf_uccsd_t"] = {"energy": e1, "converged": True}
        if do_fci:
            res["fci"] = run_fci_exact(mol, mf_rhf, target_ss=target_ss)
        return res

    if mol.spin == 0:
        try:
            t0 = time.perf_counter()
            my_mp2 = mp.MP2(mf_rhf)
            e_corr, _ = my_mp2.kernel()
            res["rmp2"] = {"energy": float(mf_rhf.e_tot + e_corr), "converged": True}
            if record_times:
                res["rmp2"]["time_s"] = round(time.perf_counter() - t0, 4)
        except Exception as exc:
            res["rmp2"] = {"energy": None, "converged": False, "error": str(exc)}

        try:
            t0 = time.perf_counter()
            my_cc = cc.CCSD(mf_rhf)
            my_cc.conv_tol = 1e-10
            my_cc.conv_tol_normt = 1e-8
            my_cc.max_cycle = 250
            my_cc.diis_space = 12
            my_cc.kernel()
            t_ccsd = time.perf_counter() - t0
            e_ccsd = float(my_cc.e_tot) if np.isfinite(my_cc.e_tot) else None
            res["rccsd"] = {
                "energy": e_ccsd,
                "converged": bool(my_cc.converged),
                "t1_norm": float(np.linalg.norm(my_cc.t1)) if my_cc.t1 is not None else None,
            }
            if record_times:
                res["rccsd"]["time_s"] = round(t_ccsd, 4)
            if my_cc.converged and e_ccsd is not None:
                t1 = time.perf_counter()
                et = float(my_cc.ccsd_t())
                t_t = time.perf_counter() - t1
                e_ccsdt = float(e_ccsd + et) if np.isfinite(et) else None
                res["rccsd_t"] = {"energy": e_ccsdt, "et": et, "converged": True}
                if record_times:
                    res["rccsd_t"]["time_t_s"] = round(t_t, 4)
                    res["rccsd_t"]["time_total_s"] = round(t_ccsd + t_t, 4)
            else:
                res["rccsd_t"] = {"energy": None, "converged": False}
        except Exception as exc:
            res["rccsd"] = {"energy": None, "converged": False, "error": str(exc)}
            res["rccsd_t"] = {"energy": None, "converged": False}

    if do_rohf_ucc and mol.spin > 0:
        try:
            mf_ro_u = scf.addons.convert_to_uhf(mf_rhf)
            my_rucc = cc.UCCSD(mf_ro_u)
            my_rucc.conv_tol = 1e-10
            my_rucc.conv_tol_normt = 1e-8
            my_rucc.max_cycle = 250
            my_rucc.diis_space = 12
            my_rucc.kernel()
            e_rucc = float(my_rucc.e_tot) if np.isfinite(my_rucc.e_tot) else None
            res["rohf_uccsd"] = {"energy": e_rucc, "converged": bool(my_rucc.converged)}
            if my_rucc.converged and e_rucc is not None:
                et_ru = float(my_rucc.ccsd_t())
                res["rohf_uccsd_t"] = {
                    "energy": float(e_rucc + et_ru) if np.isfinite(et_ru) else None,
                    "et": et_ru,
                    "converged": True,
                }
            else:
                res["rohf_uccsd_t"] = {"energy": None, "converged": False}
        except Exception as exc:
            res["rohf_uccsd"] = {"energy": None, "converged": False, "error": str(exc)}
            res["rohf_uccsd_t"] = {"energy": None, "converged": False}

    if do_ucc and mf_uhf is not None:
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

    if do_fci:
        res["fci"] = run_fci_exact(mol, mf_rhf, target_ss=target_ss, conv_tol=1e-10)

    return res


def run_casscf_nevpt2_single(
    mol: gto.Mole,
    mf: scf.hf.SCF,
    ncas: int,
    nelecas: Any,
    mo0: np.ndarray,
    target_ss: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    mc = mcscf.CASSCF(mf, ncas, nelecas)
    mc.conv_tol = 1e-9
    mc.max_cycle_macro = 200
    mc.fcisolver.conv_tol = 1e-10
    mc.fcisolver.max_cycle = 300
    mc.fix_spin_(shift=0.5, ss=target_ss)
    mc.kernel(mo0)
    if not mc.converged:
        mc.max_cycle_macro = 200
        mc.kernel(mc.mo_coeff)
    e_cas = float(mc.e_tot)
    try:
        e_corr_nev = float(mrpt.NEVPT(mc).kernel())
        e_nevpt2 = float(e_cas + e_corr_nev) if np.isfinite(e_corr_nev) else None
    except Exception as exc:
        e_nevpt2 = None
        print(f"   [warn] NEVPT2({nelecas},{ncas}) failed: {exc}", flush=True)

    ne_tuple = (
        (nelecas // 2, nelecas // 2)
        if isinstance(nelecas, int)
        else tuple(nelecas)
    )
    ss_cas, _ = fci.spin_op.spin_square0(mc.ci, ncas, ne_tuple)
    # Active-space natural orbital occupation numbers (diagnostic for smoothness/diradicality)
    rdm1_cas = mc.fcisolver.make_rdm1(mc.ci, ncas, ne_tuple)
    nat_occ = sorted([float(x) for x in np.linalg.eigvalsh(rdm1_cas)], reverse=True)
    return mc.mo_coeff, {
        "e_casscf": e_cas,
        "e_nevpt2": e_nevpt2,
        "converged": bool(mc.converged),
        "s2": float(ss_cas),
        "nat_occ": [round(x, 6) for x in nat_occ],
    }


def _exact_avas_mo(
    mf: scf.hf.SCF,
    ncas: int,
    nelecas: int,
    avas_labels: List[str],
    minao: str = "minao",
    extra_lowest_virt: int = 0,
) -> np.ndarray:
    """
    Construct an exact (nelecas, ncas) active-space initial MO matrix using AVAS
    projector eigenstates (separately in occupied and virtual subspaces), always
    selecting the exact requested number of occupied (nelecas//2) and virtual
    (ncas - nelecas//2) active orbitals by largest projector overlap.
    When `extra_lowest_virt > 0`, takes `n_act_virt - extra_lowest_virt` virtuals
    from AVAS and appends the `extra_lowest_virt` lowest-energy remaining virtuals
    (useful e.g. for F2 CAS(10,8): 6 F-2p orbitals + 2 lowest correlating virtuals).
    """
    mol = mf.mol
    mo_c = mf.mo_coeff
    mo_e = mf.mo_energy
    nocc = mol.nelec[0]
    nmo = mo_c.shape[1]
    n_act_occ = nelecas // 2
    n_act_virt = ncas - n_act_occ

    # Build AO projector onto target atomic orbitals in minao/ano basis
    from pyscf.lo import iao
    pmol = iao.reference_mol(mol, minao=minao)
    ao_idx = pmol.search_ao_label(avas_labels)
    if len(ao_idx) == 0:
        raise ValueError(f"No AOs matched {avas_labels} in {minao}")
    s22 = pmol.intor_symmetric("int1e_ovlp")
    s21 = gto.intor_cross("int1e_ovlp", pmol, mol)
    s22_sub = s22[np.ix_(ao_idx, ao_idx)]
    s21_sub = s21[ao_idx, :]
    # Lowdin-orthogonalized target AO projector in mol AO space
    e_s, u_s = np.linalg.eigh(s22_sub)
    inv_sqrt = (u_s * (e_s ** -0.5)) @ u_s.T
    proj_ao = inv_sqrt @ s21_sub  # (n_target, nao)

    # Occupied block
    c_occ = mo_c[:, :nocc]
    p_occ = proj_ao @ c_occ
    s_occ = p_occ.T @ p_occ
    w_occ, v_occ = np.linalg.eigh(s_occ)
    # Largest eigenvalues = active occupied; smallest = core/inactive occupied
    idx_occ_desc = np.argsort(w_occ)[::-1]
    act_occ_idx = idx_occ_desc[:n_act_occ]
    core_occ_idx = idx_occ_desc[n_act_occ:]
    c_core = c_occ @ v_occ[:, core_occ_idx]
    c_act_o = c_occ @ v_occ[:, act_occ_idx]

    # Virtual block
    c_vir = mo_c[:, nocc:]
    p_vir = proj_ao @ c_vir
    s_vir = p_vir.T @ p_vir
    w_vir, v_vir = np.linalg.eigh(s_vir)
    idx_vir_desc = np.argsort(w_vir)[::-1]
    n_av_vir = n_act_virt - extra_lowest_virt
    act_vir_idx = idx_vir_desc[:n_av_vir]
    rem_vir_idx = idx_vir_desc[n_av_vir:]
    c_act_v1 = c_vir @ v_vir[:, act_vir_idx]
    c_rem_v = c_vir @ v_vir[:, rem_vir_idx]

    # Canonicalize remaining virtuals by Fock energy so extra_lowest_virt are well-defined
    fock_ao = mf.get_fock()
    f_rem = c_rem_v.T @ fock_ao @ c_rem_v
    _, u_rem = np.linalg.eigh(f_rem)
    c_rem_v = c_rem_v @ u_rem
    if extra_lowest_virt > 0:
        c_act_v = np.hstack([c_act_v1, c_rem_v[:, :extra_lowest_virt]])
        c_ext_v = c_rem_v[:, extra_lowest_virt:]
    else:
        c_act_v = c_act_v1
        c_ext_v = c_rem_v

    mo_new = np.hstack([c_core, c_act_o, c_act_v, c_ext_v])
    assert mo_new.shape == mo_c.shape, f"Shape mismatch {mo_new.shape} vs {mo_c.shape}"
    return mo_new


def _adiabatic_casscf_sweep(
    grid: List[float],
    anchor_val: float,
    mol_builder,
    ncas: int,
    nelecas: int,
    avas_labels: Optional[List[str]] = None,
    minao: str = "minao",
    extra_lowest_virt: int = 0,
    mo_sort_1based: Optional[List[int]] = None,
    tag: str = "",
) -> Dict[float, Dict[str, Any]]:
    idx_anchor = min(range(len(grid)), key=lambda i: abs(grid[i] - anchor_val))
    results: Dict[float, Dict[str, Any]] = {}

    def solve_one(val: float, prev_mol=None, prev_mo=None):
        mol = mol_builder(val)
        mf = run_rhf(mol)
        mc_tmp = mcscf.CASSCF(mf, ncas, nelecas)
        if prev_mo is not None and prev_mol is not None:
            mo0 = mcscf.project_init_guess(mc_tmp, prev_mo, prev_mol=prev_mol)
        elif avas_labels is not None:
            mo0 = _exact_avas_mo(
                mf, ncas, nelecas, avas_labels, minao=minao, extra_lowest_virt=extra_lowest_virt
            )
        elif mo_sort_1based is not None:
            mo0 = mc_tmp.sort_mo(mo_sort_1based, base=1)
        else:
            mo0 = mf.mo_coeff
        mo_out, info = run_casscf_nevpt2_single(mol, mf, ncas, nelecas, mo0, target_ss=0.0)
        print(
            f"   [{tag}] x={val} | CAS={info['e_casscf']:.6f}, NEVPT2={info['e_nevpt2']}, "
            f"conv={info['converged']}, s2={info['s2']:.1e}",
            flush=True,
        )
        return mol, mo_out, info

    mol_a, mo_a, res_a = solve_one(grid[idx_anchor])
    results[grid[idx_anchor]] = res_a

    pmol, pmo = mol_a, mo_a
    for i in range(idx_anchor + 1, len(grid)):
        pmol, pmo, res = solve_one(grid[i], pmol, pmo)
        results[grid[i]] = res

    pmol, pmo = mol_a, mo_a
    for i in range(idx_anchor - 1, -1, -1):
        pmol, pmo, res = solve_one(grid[i], pmol, pmo)
        results[grid[i]] = res

    return results


# ---------------------------------------------------------------------------
# Production Reference Runners (Phase 1)
# ---------------------------------------------------------------------------

def run_n2_ccpvdz(spec: Dict[str, Any]) -> Dict[str, Any]:
    print("[P1-1] Running N2 / cc-pVDZ (28 AOs, 14 pts + N 4S)...", flush=True)
    basis = spec["basis"]
    mol_n = build_mol([("N", (0.0, 0.0, 0.0))], basis, charge=0, spin=3)
    n_atom = run_standard_methods(mol_n, do_fci=True, do_uhf=True, do_ucc=True, do_rohf_ucc=True, target_ss=3.75)
    # Atomic NEVPT2 limits for CAS(6,6) -> 2*CAS(3,3) and CAS(10,8) -> 2*CAS(5,4)
    # Canonical ROHF MOs of N(4S) are ordered [1s, 2s, 2p(x,y,z), ...], so mo_coeff directly defines CAS(3,3) & CAS(5,4)
    mf_n = run_rhf(mol_n)
    _, n_cas33 = run_casscf_nevpt2_single(mol_n, mf_n, 3, (3, 0), mf_n.mo_coeff, target_ss=3.75)
    _, n_cas54 = run_casscf_nevpt2_single(mol_n, mf_n, 4, (4, 1), mf_n.mo_coeff, target_ss=3.75)
    n_atom["casscf_3_3"] = n_cas33
    n_atom["casscf_5_4"] = n_cas54
    print(
        f"   N(4S)/cc-pVDZ: ROHF={n_atom['rhf']['energy']:.6f}, "
        f"ROHF-UCCSD(T)={n_atom['rohf_uccsd_t']['energy']:.6f}, "
        f"FCI={n_atom['fci']['energy']:.6f} (<S^2>={n_atom['fci']['s2']:.4f}), "
        f"NEVPT2(5,4)={n_cas54['e_nevpt2']:.6f}",
        flush=True,
    )

    mol_fn = lambda r: build_mol(n2_geom(r), basis, charge=0, spin=0)
    cas66 = _adiabatic_casscf_sweep(spec["r_grid_ang"], 1.098, mol_fn, 6, 6, avas_labels=["N 2p"], tag="N2-CAS66")
    cas108 = _adiabatic_casscf_sweep(spec["r_grid_ang"], 1.098, mol_fn, 8, 10, avas_labels=["N 2s", "N 2p"], tag="N2-CAS108")

    points = []
    for r in spec["r_grid_ang"]:
        mol = mol_fn(r)
        data = run_standard_methods(mol, do_fci=False, do_uhf=True, do_ucc=True, target_ss=0.0)
        data["r_ang"] = r
        data["casscf_6_6"] = cas66[r]
        data["casscf_10_8"] = cas108[r]
        points.append(data)
        print(
            f"   N2/cc-pVDZ R={r:5.3f} A | RCCSD(T)={data['rccsd_t']['energy']}, "
            f"NEVPT2(6,6)={cas66[r]['e_nevpt2']}, NEVPT2(10,8)={cas108[r]['e_nevpt2']}",
            flush=True,
        )

    return {
        "spec": spec,
        "n_atom_quartet": n_atom,
        "dissociation_limit_2n_fci": float(2.0 * n_atom["fci"]["energy"]),
        "dissociation_limit_2n_nevpt2_5_4": float(2.0 * n_cas54["e_nevpt2"]) if n_cas54["e_nevpt2"] else None,
        "points": points,
    }


def run_h2o_ccpvdz(spec: Dict[str, Any]) -> Dict[str, Any]:
    print("[P1-2] Running H2O / cc-pVDZ (24 AOs, 11 pts + O 3P + H 2S)...", flush=True)
    basis = spec["basis"]
    angle = spec["angle_deg"]

    mol_o = build_mol([("O", (0.0, 0.0, 0.0))], basis, charge=0, spin=2)
    o_atom = run_standard_methods(mol_o, do_fci=False, do_uhf=True, do_ucc=True, do_rohf_ucc=True, target_ss=2.0)
    mf_o = run_rhf(mol_o)
    _, o_cas64 = run_casscf_nevpt2_single(mol_o, mf_o, 4, (4, 2), mf_o.mo_coeff, target_ss=2.0)
    o_atom["casscf_6_4"] = o_cas64

    mol_h = build_mol([("H", (0.0, 0.0, 0.0))], basis, charge=0, spin=1)
    h_atom = run_standard_methods(mol_h, do_fci=True, do_uhf=False, do_ucc=False, do_rohf_ucc=True, target_ss=0.75)

    print(
        f"   O(3P)/cc-pVDZ: ROHF-UCCSD(T)={o_atom['rohf_uccsd_t']['energy']:.6f}, "
        f"NEVPT2(6,4)={o_cas64['e_nevpt2']:.6f}; H(2S)={h_atom['fci']['energy']:.6f}",
        flush=True,
    )

    mol_fn = lambda r: build_mol(h2o_sym_geom(r, angle), basis, charge=0, spin=0)
    cas86 = _adiabatic_casscf_sweep(
        spec["r_grid_ang"], 0.958, mol_fn, 6, 8, avas_labels=["O 2s", "O 2p", "H 1s"], tag="H2O-CAS86"
    )

    points = []
    for r in spec["r_grid_ang"]:
        mol = mol_fn(r)
        data = run_standard_methods(mol, do_fci=False, do_uhf=True, do_ucc=True, target_ss=0.0)
        data["r_ang"] = r
        data["casscf_8_6"] = cas86[r]
        points.append(data)
        print(
            f"   H2O/cc-pVDZ R={r:5.3f} A | RCCSD(T)={data['rccsd_t']['energy']}, "
            f"CAS(8,6)={cas86[r]['e_casscf']:.6f}, NEVPT2(8,6)={cas86[r]['e_nevpt2']}",
            flush=True,
        )

    return {
        "spec": spec,
        "o_atom_triplet": o_atom,
        "h_atom_doublet": h_atom,
        "dissociation_limit_nevpt2_8_6": (
            float(o_cas64["e_nevpt2"] + 2.0 * h_atom["fci"]["energy"]) if o_cas64["e_nevpt2"] else None
        ),
        "points": points,
    }


def _lowest_rhf_beh2(mol: gto.Mole, prev_dm_a: Optional[np.ndarray], prev_dm_b: Optional[np.ndarray]) -> scf.hf.SCF:
    """Find lowest-energy closed-shell RHF across default & both insertion branches."""
    best = run_rhf(mol)
    for dm0 in (prev_dm_a, prev_dm_b):
        if dm0 is None:
            continue
        mf_try = run_rhf(mol, dm0=dm0)
        if mf_try.converged and mf_try.e_tot < best.e_tot - 1e-10:
            best = mf_try
    return best


def _adiabatic_beh2_casscf_sweep(
    z_grid: List[float],
    mol_builder,
    ncas: int,
    nelecas: int,
    avas_labels: List[str],
    minao: str = "ano",
    tag: str = "",
) -> Dict[float, Dict[str, Any]]:
    """
    Bidirectional adiabatic ground-state CASSCF+NEVPT2 sweep (forward from z=0
    and backward from z=4, selecting strictly lowest converged ground-state
    CASSCF energy at each z) to eliminate diabatic branch-trapping across the
    BeH2 C2v avoided crossing at z ~ 2.75 - 3.00 bohr.
    """
    def run_dir(order: List[float], dlabel: str) -> Dict[float, Tuple[gto.Mole, np.ndarray, Dict[str, Any]]]:
        out: Dict[float, Tuple[gto.Mole, np.ndarray, Dict[str, Any]]] = {}
        pmol, pmo = None, None
        for val in order:
            mol = mol_builder(val)
            mf = run_rhf(mol)
            mc_tmp = mcscf.CASSCF(mf, ncas, nelecas)
            if pmo is not None and pmol is not None:
                mo0 = mcscf.project_init_guess(mc_tmp, pmo, prev_mol=pmol)
            else:
                mo0 = _exact_avas_mo(mf, ncas, nelecas, avas_labels, minao=minao)
            mo_out, info = run_casscf_nevpt2_single(mol, mf, ncas, nelecas, mo0, target_ss=0.0)
            out[val] = (mol, mo_out, info)
            print(
                f"   [{tag}-{dlabel}] z={val:4.2f} | CAS={info['e_casscf']:.6f}, NEV={info['e_nevpt2']}",
                flush=True,
            )
            pmol, pmo = mol, mo_out
        return out

    fwd = run_dir(list(z_grid), "fwd")
    bwd = run_dir(list(reversed(z_grid)), "bwd")

    results: Dict[float, Dict[str, Any]] = {}
    for val in z_grid:
        cands = [fwd[val][2], bwd[val][2]]
        conv_cands = [c for c in cands if c.get("converged") and c.get("s2", 1.0) < 1e-4]
        best = min(conv_cands if conv_cands else cands, key=lambda c: c["e_casscf"])
        results[val] = best
        print(
            f"   [{tag}-BEST] z={val:4.2f} | CAS={best['e_casscf']:.6f}, NEVPT2={best['e_nevpt2']}, "
            f"conv={best['converged']}, s2={best['s2']:.1e}",
            flush=True,
        )
    return results


def run_beh2_c2v(name: str, spec: Dict[str, Any], do_fci: bool) -> Dict[str, Any]:
    print(f"[P1-3] Running {name} (Purvis-Shepard-Brown-Bartlett C2v insertion, do_fci={do_fci})...", flush=True)
    basis = spec["basis"]
    z_grid = spec["z_grid_bohr"]
    mol_fn = lambda z: build_mol(beh2_c2v_geom_bohr(z), basis, charge=0, spin=0, unit="Bohr")

    # Precompute branch-projected RHF densities from z=0 (linear BeH2) and z=4.0 (Be + H2)
    mol_left = mol_fn(z_grid[0])
    mf_left = run_rhf(mol_left)
    mol_right = mol_fn(z_grid[-1])
    mf_right = run_rhf(mol_right)

    # Bidirectional + SA2-seeded adiabatic CAS(4,6)+NEVPT2 (full valence) and CAS(4,4)+NEVPT2
    cas46 = _adiabatic_beh2_casscf_sweep(
        z_grid, mol_fn, 6, 4, avas_labels=["Be 2s", "Be 2p", "H 1s"], minao="ano", tag=f"{name}-CAS46"
    )
    cas44 = _adiabatic_beh2_casscf_sweep(
        z_grid, mol_fn, 4, 4, avas_labels=["Be 2s", "Be 2py", "Be 2pz", "H 1s"], minao="ano", tag=f"{name}-CAS44"
    )

    # Also compute Be + H2(1.40 bohr) isolated fragments
    mol_be = build_mol([("Be", (0.0, 0.0, 0.0))], basis, charge=0, spin=0, unit="Bohr")
    mol_h2 = build_mol([("H", (0.0, -0.70, 0.0)), ("H", (0.0, +0.70, 0.0))], basis, charge=0, spin=0, unit="Bohr")
    be_atom = run_standard_methods(mol_be, do_fci=do_fci, do_uhf=False, do_ucc=False, target_ss=0.0)
    h2_frag = run_standard_methods(mol_h2, do_fci=True, do_uhf=False, do_ucc=False, target_ss=0.0)

    points = []
    for z in z_grid:
        mol = mol_fn(z)
        dm_l = scf.addons.project_dm_nr2nr(mol_left, mf_left.make_rdm1(), mol)
        dm_r = scf.addons.project_dm_nr2nr(mol_right, mf_right.make_rdm1(), mol)
        mf_best = _lowest_rhf_beh2(mol, dm_l, dm_r)
        data = run_standard_methods(mol, do_fci=do_fci, do_uhf=True, do_ucc=True, target_ss=0.0, mf_rhf_override=mf_best)
        data["z_bohr"] = z
        data["y_bohr"] = round(2.54 - 0.46 * z, 6)
        data["casscf_4_4"] = cas44[z]
        data["casscf_4_6"] = cas46[z]
        points.append(data)
        fci_s = f"{data['fci']['energy']:.6f}" if do_fci else "N/A"
        print(
            f"   {name} z={z:4.2f} a0 | RHF={data['rhf']['energy']:.6f}, "
            f"RCCSD(T)={data['rccsd_t']['energy']}, NEVPT2(4,4)={cas44[z]['e_nevpt2']}, "
            f"NEVPT2(4,6)={cas46[z]['e_nevpt2']}, FCI={fci_s}",
            flush=True,
        )

    return {
        "spec": spec,
        "be_atom": be_atom,
        "h2_fragment_1p40_bohr": h2_frag,
        "points": points,
    }


def run_c2h4_torsion_ccpvdz(spec: Dict[str, Any]) -> Dict[str, Any]:
    print("[P1-4] Running C2H4 90-deg double-bond torsion / cc-pVDZ (48 AOs, 6 pts)...", flush=True)
    basis = spec["basis"]
    mol_fn = lambda phi: build_mol(
        c2h4_torsion_geom(phi, spec["r_cc_ang"], spec["r_ch_ang"], spec["hch_deg"]),
        basis,
        charge=0,
        spin=0,
    )
    # Planar C2H4 lies in xz-plane -> pi/pi* are C 2py; sigma_CC/sigma*_CC are along C 2pz
    cas22 = _adiabatic_casscf_sweep(
        spec["phi_grid_deg"], 0.0, mol_fn, 2, 2, avas_labels=["C 2py"], tag="C2H4-CAS22"
    )
    cas44 = _adiabatic_casscf_sweep(
        spec["phi_grid_deg"], 0.0, mol_fn, 4, 4, avas_labels=["C 2py", "C 2pz"], tag="C2H4-CAS44"
    )

    points = []
    prev_mol, prev_mf = None, None
    for phi in spec["phi_grid_deg"]:
        mol = mol_fn(phi)
        mf_best = run_rhf(mol)
        if prev_mol is not None and prev_mf is not None:
            dm_proj = scf.addons.project_dm_nr2nr(prev_mol, prev_mf.make_rdm1(), mol)
            mf_proj = run_rhf(mol, dm0=dm_proj)
            if mf_proj.converged and mf_proj.e_tot < mf_best.e_tot - 1e-10:
                mf_best = mf_proj
        data = run_standard_methods(mol, do_fci=False, do_uhf=True, do_ucc=True, target_ss=0.0, mf_rhf_override=mf_best)
        prev_mol, prev_mf = mol, mf_best
        data["phi_deg"] = phi
        data["casscf_2_2"] = cas22[phi]
        data["casscf_4_4"] = cas44[phi]
        points.append(data)
        print(
            f"   C2H4 phi={phi:4.1f} deg | RHF={data['rhf']['energy']:.6f}, "
            f"RCCSD(T)={data['rccsd_t']['energy']}, "
            f"NEVPT2(2,2)={cas22[phi]['e_nevpt2']} (occ={cas22[phi]['nat_occ']}), "
            f"NEVPT2(4,4)={cas44[phi]['e_nevpt2']}",
            flush=True,
        )

    return {"spec": spec, "points": points}


def run_f2_ccpvdz(spec: Dict[str, Any]) -> Dict[str, Any]:
    print("[P1-5] Running F2 / cc-pVDZ (28 AOs, 11 pts + F 2P)...", flush=True)
    basis = spec["basis"]
    mol_f = build_mol([("F", (0.0, 0.0, 0.0))], basis, charge=0, spin=1)
    f_atom = run_standard_methods(mol_f, do_fci=False, do_uhf=True, do_ucc=True, do_rohf_ucc=True, target_ss=0.75)
    mf_f = run_rhf(mol_f)
    _, f_cas74 = run_casscf_nevpt2_single(mol_f, mf_f, 4, (4, 3), mf_f.mo_coeff, target_ss=0.75)
    _, f_cas53 = run_casscf_nevpt2_single(mol_f, mf_f, 3, (3, 2), mf_f.mo_coeff, target_ss=0.75)
    f_atom["casscf_7_4"] = f_cas74
    f_atom["casscf_5_3"] = f_cas53
    print(
        f"   F(2P)/cc-pVDZ: ROHF={f_atom['rhf']['energy']:.6f}, "
        f"ROHF-UCCSD(T)={f_atom['rohf_uccsd_t']['energy']:.6f}, "
        f"NEVPT2(7,4)={f_cas74['e_nevpt2']:.6f}",
        flush=True,
    )

    mol_fn = lambda r: build_mol(f2_geom(r), basis, charge=0, spin=0)
    # CAS(2,2): F-F sigma_g / sigma_u (HOMO-LUMO or AVAS F 2pz — verify 2pz sigma at R=1.412 A)
    # Note: at R=1.412 A, in F2 the highest occupied orbital is pi_g (doubly degenerate) and LUMO is sigma_u,
    # while sigma_g (bonding) is HOMO-2! AVAS(["F 2pz"]) cleanly isolates sigma_g and sigma_u!
    cas22 = _adiabatic_casscf_sweep(
        spec["r_grid_ang"], 1.412, mol_fn, 2, 2, avas_labels=["F 2pz"], tag="F2-CAS22"
    )
    # Full valence CAS(14,8): all F 2s + 2p orbitals (14e in 8o, exact limit = 2 * F CAS(7,4))
    cas148 = _adiabatic_casscf_sweep(
        spec["r_grid_ang"], 1.412, mol_fn, 8, 14, avas_labels=["F 2s", "F 2p"], tag="F2-CAS148"
    )
    # All-2p CAS(10,6): all 10 F 2p electrons in 6 2p orbitals (exact limit = 2 * F CAS(5,3))
    cas106 = _adiabatic_casscf_sweep(
        spec["r_grid_ang"], 1.412, mol_fn, 6, 10, avas_labels=["F 2p"], tag="F2-CAS106"
    )

    points = []
    for r in spec["r_grid_ang"]:
        mol = mol_fn(r)
        data = run_standard_methods(mol, do_fci=False, do_uhf=True, do_ucc=True, target_ss=0.0)
        data["r_ang"] = r
        data["casscf_2_2"] = cas22[r]
        data["casscf_14_8"] = cas148[r]
        data["casscf_10_6"] = cas106[r]
        points.append(data)
        print(
            f"   F2/cc-pVDZ R={r:5.3f} A | RCCSD(T)={data['rccsd_t']['energy']}, "
            f"NEVPT2(2,2)={cas22[r]['e_nevpt2']}, NEVPT2(14,8)={cas148[r]['e_nevpt2']}, "
            f"NEVPT2(10,6)={cas106[r]['e_nevpt2']}",
            flush=True,
        )

    return {
        "spec": spec,
        "f_atom_doublet": f_atom,
        "dissociation_limit_2f_rohf_uccsdt": (
            float(2.0 * f_atom["rohf_uccsd_t"]["energy"]) if f_atom["rohf_uccsd_t"]["energy"] else None
        ),
        "dissociation_limit_2f_nevpt2_7_4": (
            float(2.0 * f_cas74["e_nevpt2"]) if f_cas74["e_nevpt2"] else None
        ),
        "points": points,
    }


def run_h3_barrier_ccpvdz(spec: Dict[str, Any]) -> Dict[str, Any]:
    print("[P1-6] Running H + H2 -> H3‡ open-shell doublet barrier / cc-pVDZ (exact FCI + ROHF-UCCSD(T))...", flush=True)
    basis = spec["basis"]

    mol_h = build_mol([("H", (0.0, 0.0, 0.0))], basis, charge=0, spin=1)
    h_atom = run_standard_methods(mol_h, do_fci=True, do_uhf=True, do_ucc=False, do_rohf_ucc=True, target_ss=0.75)

    mol_h2 = build_mol(h2_geom(spec["r_h2_ang"]), basis, charge=0, spin=0)
    h2_eq = run_standard_methods(mol_h2, do_fci=True, do_uhf=True, do_ucc=True, do_rohf_ucc=False, target_ss=0.0)

    mol_ts = build_mol(h3_collinear_geom(spec["r_ts_ang"], spec["r_ts_ang"]), basis, charge=0, spin=1)
    h3_ts = run_standard_methods(mol_ts, do_fci=True, do_uhf=True, do_ucc=True, do_rohf_ucc=True, target_ss=0.75)

    profile = []
    for r1, r2 in spec["profile_r1_r2_ang"]:
        mol = build_mol(h3_collinear_geom(r1, r2), basis, charge=0, spin=1)
        d = run_standard_methods(mol, do_fci=True, do_uhf=True, do_ucc=True, do_rohf_ucc=True, target_ss=0.75)
        d["r1_ang"] = r1
        d["r2_ang"] = r2
        profile.append(d)

    barriers_kcal: Dict[str, Optional[float]] = {}
    barriers_mha: Dict[str, Optional[float]] = {}
    method_map = [
        ("rhf", "rhf", "rhf"),
        ("uhf", "uhf", "uhf"),
        ("rohf_uccsd", "rccsd", "rohf_uccsd"),
        ("rohf_uccsd_t", "rccsd_t", "rohf_uccsd_t"),
        ("uccsd", "uccsd", "rhf"),
        ("uccsd_t", "uccsd_t", "rhf"),
        ("fci", "fci", "fci"),
    ]
    for label, m_h2, m_h in method_map:
        e_ts = h3_ts.get(label, {}).get("energy")
        e_h2 = h2_eq.get(m_h2, {}).get("energy")
        e_h = h_atom.get(m_h, {}).get("energy")
        if e_ts is not None and e_h2 is not None and e_h is not None:
            de = e_ts - (e_h2 + e_h)
            barriers_kcal[label] = float(de * HA_TO_KCAL)
            barriers_mha[label] = float(de * HA_TO_MHA)

    # Open-shell size consistency at (0.7414, 100.0) A
    sc_fci_uha = float((profile[0]["fci"]["energy"] - (h2_eq["fci"]["energy"] + h_atom["fci"]["energy"])) * HA_TO_UHA)
    print(
        f"   H3‡/cc-pVDZ barriers (kcal/mol): FCI={barriers_kcal.get('fci'):.4f}, "
        f"ROHF-UCCSD(T)={barriers_kcal.get('rohf_uccsd_t'):.4f}, "
        f"UHF-UCCSD(T)={barriers_kcal.get('uccsd_t'):.4f}, ROHF={barriers_kcal.get('rhf'):.4f} "
        f"| FCI SC(100A)={sc_fci_uha:+.2e} uHa",
        flush=True,
    )

    return {
        "spec": spec,
        "h_atom": h_atom,
        "h2_reactant": h2_eq,
        "h3_ts": h3_ts,
        "profile": profile,
        "barriers_kcal": barriers_kcal,
        "barriers_mha": barriers_mha,
        "fci_sc_100a_uha": sc_fci_uha,
    }


def run_thermochemistry_ccpvdz(spec: Dict[str, Any]) -> Dict[str, Any]:
    print("[P1-7] Running 4 Closed-Shell Thermochemical Reactions / cc-pVDZ (all-electron RCCSD(T))...", flush=True)
    basis = spec["basis"]
    geoms = thermo_geometries()
    species: Dict[str, Any] = {}
    for name, atom in geoms.items():
        mol = build_mol(atom, basis, charge=0, spin=0)
        d = run_standard_methods(mol, do_fci=False, do_uhf=False, do_ucc=False, record_times=True)
        species[name] = d
        print(
            f"   {name:4s} ({d['nao']:2d} AOs) | RHF={d['rhf']['energy']:.6f}, "
            f"RMP2={d['rmp2']['energy']:.6f}, RCCSD={d['rccsd']['energy']:.6f}, "
            f"RCCSD(T)={d['rccsd_t']['energy']:.6f}",
            flush=True,
        )

    rxn_results: Dict[str, Any] = {}
    for rxn_name, rxn_def in spec["reactions"].items():
        de_kcal = {}
        de_mha = {}
        for m in ["rhf", "rmp2", "rccsd", "rccsd_t"]:
            e_prod = sum(coeff * species[sp][m]["energy"] for sp, coeff in rxn_def["products"].items())
            e_reac = sum(coeff * species[sp][m]["energy"] for sp, coeff in rxn_def["reactants"].items())
            de_ha = e_prod - e_reac
            de_kcal[m] = float(de_ha * HA_TO_KCAL)
            de_mha[m] = float(de_ha * HA_TO_MHA)
        rxn_results[rxn_name] = {
            "definition": rxn_def,
            "delta_e_kcal": de_kcal,
            "delta_e_mha": de_mha,
        }
        print(
            f"   RXN {rxn_name:16s} (kcal/mol): RHF={de_kcal['rhf']:+7.2f}, "
            f"MP2={de_kcal['rmp2']:+7.2f}, CCSD={de_kcal['rccsd']:+7.2f}, "
            f"CCSD(T)={de_kcal['rccsd_t']:+7.2f}",
            flush=True,
        )

    return {"spec": spec, "species": species, "reactions": rxn_results}


def run_scaling_ladder_refs() -> Dict[str, Any]:
    print("[P1-8] Running Scaling Benchmark Ladder Reference Baselines (N_AO = 7 -> 86)...", flush=True)
    items = []
    for entry in scaling_ladder_specs():
        mol = build_mol(entry["atom"], entry["basis"], charge=0, spin=0)
        t0 = time.perf_counter()
        d = run_standard_methods(mol, do_fci=False, do_uhf=False, do_ucc=False, record_times=True)
        d["name"] = entry["name"]
        d["basis"] = entry["basis"]
        d["total_ref_time_s"] = round(time.perf_counter() - t0, 3)
        items.append(d)
        print(
            f"   {entry['name']:22s} | N_AO={d['nao']:2d}, Ne={sum(d['nelec']):2d} | "
            f"RCCSD={d['rccsd']['time_s']:6.2f}s, RCCSD(T)={d['rccsd_t']['time_total_s']:6.2f}s | "
            f"E(CCSD(T))={d['rccsd_t']['energy']:.6f}",
            flush=True,
        )
    return {"systems": items}


# ---------------------------------------------------------------------------
# Reference Summary & Audit Diagnostics
# ---------------------------------------------------------------------------

def _curve_smoothness_check(vals: List[Optional[float]]) -> Dict[str, Any]:
    clean = [v for v in vals if v is not None and math.isfinite(v)]
    if len(clean) < 3:
        return {"n_valid": len(clean)}
    d1 = [clean[i + 1] - clean[i] for i in range(len(clean) - 1)]
    d2 = [abs(d1[i + 1] - d1[i]) for i in range(len(d1) - 1)]
    return {
        "n_valid": len(clean),
        "e_min": float(min(clean)),
        "e_max": float(max(clean)),
        "max_second_diff_mha": round(max(d2) * HA_TO_MHA, 3),
    }


def build_v2_ref_summary(refs: Dict[str, Any]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}

    if "n2_ccpvdz" in refs:
        pts = refs["n2_ccpvdz"]["points"]
        by_r = {p["r_ang"]: p for p in pts}
        e_eq_n108 = by_r[1.098]["casscf_10_8"]["e_nevpt2"]
        e_far_n108 = by_r[3.5]["casscf_10_8"]["e_nevpt2"]
        e_2n_n54 = refs["n2_ccpvdz"].get("dissociation_limit_2n_nevpt2_5_4")
        e_eq_cc = by_r[1.098]["rccsd_t"]["energy"]
        e_2n_fci = refs["n2_ccpvdz"].get("dissociation_limit_2n_fci")
        summary["n2_ccpvdz"] = {
            "nao": pts[0]["nao"],
            "n_pts": len(pts),
            "nevpt2_10_8_de_kcal": round((e_far_n108 - e_eq_n108) * HA_TO_KCAL, 3) if e_eq_n108 and e_far_n108 else None,
            "nevpt2_10_8_dissoc_vs_2n_mha": round((e_far_n108 - e_2n_n54) * HA_TO_MHA, 3) if e_far_n108 and e_2n_n54 else None,
            "rccsd_t_eq_energy": e_eq_cc,
            "rccsd_t_n_conv": sum(1 for p in pts if p["rccsd_t"]["converged"]),
            "rccsd_t_2p5_vs_3p5_collapse_mha": (
                round((by_r[2.5]["rccsd_t"]["energy"] - by_r[1.098]["rccsd_t"]["energy"]) * HA_TO_MHA, 3)
                if by_r[2.5]["rccsd_t"]["energy"] and e_eq_cc else None
            ),
            "dissociation_limit_2n_fci": e_2n_fci,
            "nevpt2_10_8_smoothness": _curve_smoothness_check([p["casscf_10_8"]["e_nevpt2"] for p in pts]),
            "nevpt2_6_6_smoothness": _curve_smoothness_check([p["casscf_6_6"]["e_nevpt2"] for p in pts]),
        }

    if "h2o_ccpvdz" in refs:
        pts = refs["h2o_ccpvdz"]["points"]
        by_r = {p["r_ang"]: p for p in pts}
        e_eq = by_r[0.958]["casscf_8_6"]["e_nevpt2"]
        e_far = by_r[2.8]["casscf_8_6"]["e_nevpt2"]
        e_lim = refs["h2o_ccpvdz"].get("dissociation_limit_nevpt2_8_6")
        summary["h2o_ccpvdz"] = {
            "nao": pts[0]["nao"],
            "n_pts": len(pts),
            "nevpt2_8_6_de_kcal": round((e_far - e_eq) * HA_TO_KCAL, 3) if e_eq and e_far else None,
            "nevpt2_8_6_2p8_vs_limit_mha": round((e_far - e_lim) * HA_TO_MHA, 3) if e_far and e_lim else None,
            "rccsd_t_eq_energy": by_r[0.958]["rccsd_t"]["energy"],
            "nevpt2_8_6_smoothness": _curve_smoothness_check([p["casscf_8_6"]["e_nevpt2"] for p in pts]),
        }

    for key in ["beh2_c2v_631g", "beh2_c2v_ccpvdz"]:
        if key not in refs:
            continue
        pts = refs[key]["points"]
        by_z = {p["z_bohr"]: p for p in pts}
        entry: Dict[str, Any] = {
            "nao": pts[0]["nao"],
            "n_pts": len(pts),
            "nevpt2_4_4_smoothness": _curve_smoothness_check([p["casscf_4_4"]["e_nevpt2"] for p in pts]),
            "nevpt2_4_6_smoothness": _curve_smoothness_check([p["casscf_4_6"]["e_nevpt2"] for p in pts]),
        }
        if "fci" in pts[0]:
            fci_e = [p["fci"]["energy"] for p in pts]
            entry["fci_barrier_vs_z0_kcal"] = round((max(fci_e) - by_z[0.0]["fci"]["energy"]) * HA_TO_KCAL, 3)
            entry["fci_z_max_bohr"] = pts[int(np.argmax(fci_e))]["z_bohr"]
            # Compute baseline NPEs vs FCI
            for m in ["rhf", "rmp2", "rccsd", "rccsd_t"]:
                errs = [p[m]["energy"] - p["fci"]["energy"] for p in pts if p.get(m, {}).get("energy") is not None]
                if len(errs) >= 2:
                    entry[f"{m}_npe_mha"] = round((max(errs) - min(errs)) * HA_TO_MHA, 3)
                    entry[f"{m}_min_err_mha"] = round(min(errs) * HA_TO_MHA, 3)
            for ck in ["casscf_4_4", "casscf_4_6"]:
                errs = [p[ck]["e_nevpt2"] - p["fci"]["energy"] for p in pts if p[ck]["e_nevpt2"] is not None]
                if len(errs) >= 2:
                    entry[f"{ck}_nevpt2_npe_mha"] = round((max(errs) - min(errs)) * HA_TO_MHA, 3)
        else:
            nev_e = [p["casscf_4_6"]["e_nevpt2"] for p in pts]
            entry["nevpt2_4_6_barrier_vs_z0_kcal"] = round((max(nev_e) - by_z[0.0]["casscf_4_6"]["e_nevpt2"]) * HA_TO_KCAL, 3)
            entry["nevpt2_4_6_z_max_bohr"] = pts[int(np.argmax(nev_e))]["z_bohr"]
        summary[key] = entry

    if "c2h4_torsion_ccpvdz" in refs:
        pts = refs["c2h4_torsion_ccpvdz"]["points"]
        by_p = {p["phi_deg"]: p for p in pts}
        barriers = {}
        for m in ["rhf", "uhf", "rmp2", "rccsd", "rccsd_t", "uccsd_t"]:
            e0 = by_p[0.0].get(m, {}).get("energy")
            e90 = by_p[90.0].get(m, {}).get("energy")
            if e0 is not None and e90 is not None:
                barriers[m] = round((e90 - e0) * HA_TO_KCAL, 3)
        for ck in ["casscf_2_2", "casscf_4_4"]:
            barriers[f"{ck}_cas"] = round((by_p[90.0][ck]["e_casscf"] - by_p[0.0][ck]["e_casscf"]) * HA_TO_KCAL, 3)
            if by_p[90.0][ck]["e_nevpt2"] and by_p[0.0][ck]["e_nevpt2"]:
                barriers[f"{ck}_nevpt2"] = round((by_p[90.0][ck]["e_nevpt2"] - by_p[0.0][ck]["e_nevpt2"]) * HA_TO_KCAL, 3)
        summary["c2h4_torsion_ccpvdz"] = {
            "nao": pts[0]["nao"],
            "n_pts": len(pts),
            "torsion_barrier_90_0_kcal": barriers,
            "phi90_cas22_nat_occ": by_p[90.0]["casscf_2_2"]["nat_occ"],
            "phi90_cas44_nat_occ": by_p[90.0]["casscf_4_4"]["nat_occ"],
        }

    if "f2_ccpvdz" in refs:
        pts = refs["f2_ccpvdz"]["points"]
        by_r = {p["r_ang"]: p for p in pts}
        de_kcal = {}
        for m in ["rhf", "uhf", "rccsd", "rccsd_t", "uccsd_t"]:
            e_eq = by_r[1.412].get(m, {}).get("energy")
            e_far = by_r[3.5].get(m, {}).get("energy")
            if e_eq is not None and e_far is not None:
                de_kcal[m] = round((e_far - e_eq) * HA_TO_KCAL, 3)
        for ck in ["casscf_2_2", "casscf_14_8", "casscf_10_6"]:
            e_eq = by_r[1.412][ck]["e_nevpt2"]
            e_far = by_r[3.5][ck]["e_nevpt2"]
            if e_eq is not None and e_far is not None:
                de_kcal[f"{ck}_nevpt2"] = round((e_far - e_eq) * HA_TO_KCAL, 3)
        summary["f2_ccpvdz"] = {
            "nao": pts[0]["nao"],
            "n_pts": len(pts),
            "de_3p5_minus_1p412_kcal": de_kcal,
            "nevpt2_14_8_smoothness": _curve_smoothness_check([p["casscf_14_8"]["e_nevpt2"] for p in pts]),
            "nevpt2_10_6_smoothness": _curve_smoothness_check([p["casscf_10_6"]["e_nevpt2"] for p in pts]),
        }

    if "h3_barrier_ccpvdz" in refs:
        summary["h3_barrier_ccpvdz"] = {
            "barriers_kcal": {k: round(v, 4) for k, v in refs["h3_barrier_ccpvdz"]["barriers_kcal"].items() if v is not None},
            "fci_sc_100a_uha": refs["h3_barrier_ccpvdz"]["fci_sc_100a_uha"],
        }

    if "thermochemistry_ccpvdz" in refs:
        summary["thermochemistry_ccpvdz"] = {
            k: {m: round(v, 3) for m, v in r["delta_e_kcal"].items()}
            for k, r in refs["thermochemistry_ccpvdz"]["reactions"].items()
        }

    if "scaling_ladder" in refs:
        summary["scaling_ladder"] = [
            {
                "name": s["name"],
                "nao": s["nao"],
                "nelec": sum(s["nelec"]),
                "rccsd_s": s["rccsd"].get("time_s"),
                "rccsd_t_total_s": s["rccsd_t"].get("time_total_s"),
                "e_rccsd_t": s["rccsd_t"].get("energy"),
            }
            for s in refs["scaling_ladder"]["systems"]
        ]

    return summary


def merge_reference_shards(paths: List[str], out_path: str) -> Dict[str, Any]:
    merged: Dict[str, Any] = {
        "metadata": {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "shards": paths,
        }
    }
    shard_meta = {}
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        if "metadata" in d:
            shard_meta[os.path.basename(p)] = d["metadata"]
        for k, v in d.items():
            if k not in ("metadata", "summary"):
                merged[k] = v
    merged["metadata"]["shard_metadata"] = shard_meta
    merged["summary"] = build_v2_ref_summary(merged)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)
    print(f"\n=== MERGED v2 REFERENCES -> {out_path} ===", flush=True)
    print(json.dumps(merged["summary"], indent=2), flush=True)
    return merged


# ---------------------------------------------------------------------------
# Phase 2 Unified Evaluation Harness (`PC-FMT v2` & `PC-FMT v2(T)`)
# ---------------------------------------------------------------------------

ORIG_13_SUITES = [
    "h2_plus_ccpvdz",
    "h2_sto3g",
    "h2_ccpvdz",
    "he2_augccpvdz_cp",
    "h4_vhg_sto3g",
    "h4_vhg_631g",
    "h4_compact_sto3g",
    "h4_compact_631g",
    "h2o_sym_sto3g",
    "h2o_sym_631g",
    "n2_sto3g",
    "n2_631g",
    "size_consistency",
]

PROD_8_SUITES = [
    "n2_ccpvdz",
    "h2o_ccpvdz",
    "beh2_c2v_631g",
    "beh2_c2v_ccpvdz",
    "c2h4_torsion_ccpvdz",
    "f2_ccpvdz",
    "h3_barrier_ccpvdz",
    "thermochemistry_ccpvdz",
]

ALL_EVAL_SUITES = ORIG_13_SUITES + PROD_8_SUITES


def _fmtf(x: Any, fmt: str = ".6f") -> str:
    if x is None:
        return "None"
    try:
        fv = float(x)
        if not math.isfinite(fv):
            return "NaN"
        return format(fv, fmt)
    except Exception:
        return str(x)


def _checkpoint_json(obj: Dict[str, Any], path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _run_v2_point(mol: Any, with_triples: bool = True, gtol_l12: float = 1e-9) -> Dict[str, Any]:
    from pcfmt_v2_engine import solve_pcfmt_v2
    t0 = time.perf_counter()
    try:
        out = solve_pcfmt_v2(
            mol, verbose=False, v1_compat=False, with_triples=with_triples, gtol_l12=gtol_l12
        )
        # Ensure JSON-clean floats & finite checks
        clean: Dict[str, Any] = {}
        for k, v in out.items():
            if k == "state":
                continue
            if isinstance(v, (bool, str, type(None))):
                clean[k] = v
            elif isinstance(v, (int, float)):
                fv = float(v)
                clean[k] = fv if math.isfinite(fv) else None
            elif isinstance(v, dict):
                clean[k] = {
                    dk: (float(dv) if isinstance(dv, (int, float)) and not isinstance(dv, bool) else dv)
                    for dk, dv in v.items()
                }
            else:
                clean[k] = float(v)
        if clean.get("energy_v2") is None or clean.get("energy_t") is None:
            clean["converged"] = False
        clean["wall_s"] = round(time.perf_counter() - t0, 4)
        return clean
    except Exception as exc:
        return {
            "energy": None,
            "energy_v2": None,
            "energy_t": None,
            "de_t": None,
            "s2": None,
            "converged": False,
            "error": f"{type(exc).__name__}: {exc}",
            "wall_s": round(time.perf_counter() - t0, 4),
        }


def _curve_metrics_dual(
    pts: List[Dict[str, Any]],
    ref_pts: List[Dict[str, Any]],
    ref_extractor,
    energy_key: str,
    target_ss: float = 0.0,
) -> Dict[str, Any]:
    errs = []
    s2_errs = []
    gnorms_12 = []
    gnorms_3 = []
    n_conv = 0
    for mp, rp in zip(pts, ref_pts):
        em = mp.get(energy_key)
        er = ref_extractor(rp)
        if mp.get("converged"):
            n_conv += 1
        if em is not None and er is not None:
            errs.append(em - er)
        if mp.get("s2") is not None:
            s2_errs.append(abs(mp["s2"] - target_ss))
        if mp.get("gnorm_l12") is not None:
            gnorms_12.append(abs(mp["gnorm_l12"]))
        if mp.get("gnorm_l3") is not None:
            gnorms_3.append(abs(mp["gnorm_l3"]))
    if not errs:
        return {"n_pts": 0, "n_conv": n_conv}
    npe_ha = float(max(errs) - min(errs)) if len(errs) >= 2 else 0.0
    min_err = float(min(errs))
    max_err = float(max(errs))
    mae_ha = float(sum(abs(x) for x in errs) / len(errs))
    return {
        "n_pts": len(errs),
        "n_conv": n_conv,
        "npe_mha": npe_ha * HA_TO_MHA,
        "npe_kcal": npe_ha * HA_TO_KCAL,
        "mae_mha": mae_ha * HA_TO_MHA,
        "max_abs_err_mha": float(max(abs(x) for x in errs)) * HA_TO_MHA,
        "min_signed_err_mha": min_err * HA_TO_MHA,
        "max_signed_err_mha": max_err * HA_TO_MHA,
        "variational_violation_mha": float(min(0.0, min_err)) * HA_TO_MHA,
        "max_s2_err": float(max(s2_errs)) if s2_errs else None,
        "max_gnorm_l12": float(max(gnorms_12)) if gnorms_12 else None,
        "max_gnorm_l3": float(max(gnorms_3)) if gnorms_3 else None,
        "total_time_s": round(sum(p.get("wall_s", 0.0) for p in pts), 3),
    }


def _score_dual_curve(
    pts: List[Dict[str, Any]],
    ref_pts: List[Dict[str, Any]],
    ref_extractor,
    target_ss: float = 0.0,
) -> Dict[str, Any]:
    return {
        "v2": _curve_metrics_dual(pts, ref_pts, ref_extractor, "energy_v2", target_ss=target_ss),
        "v2_t": _curve_metrics_dual(pts, ref_pts, ref_extractor, "energy_t", target_ss=target_ss),
    }


def evaluate_v2_suites(
    fci_ref_path: str,
    v2_ref_path: str,
    suites: List[str],
    out_path: str,
    gtol_l12: float = 1e-9,
) -> Dict[str, Any]:
    from benchmark_suite import (
        h2_dimer_geom,
        h4_circle_geom,
        he2_geom,
        he_be_geom,
        he_ghost_geom,
    )

    with open(fci_ref_path, "r", encoding="utf-8") as f:
        fci_refs = json.load(f)
    with open(v2_ref_path, "r", encoding="utf-8") as f:
        v2_refs = json.load(f)

    t_start = time.perf_counter()
    report: Dict[str, Any] = {
        "method": "PC-FMT v2 & PC-FMT v2(T)",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "suites": suites,
        "results": {},
        "scorecard": {},
    }

    # --- Original 13 Suites ---
    if "h2_plus_ccpvdz" in suites:
        print("[v2] h2_plus_ccpvdz...", flush=True)
        spec = fci_refs["h2_plus_ccpvdz"]["spec"]
        h_res = _run_v2_point(build_mol([("H", (0.0, 0.0, 0.0))], spec["basis"], charge=0, spin=1), gtol_l12=gtol_l12)
        pts = []
        for r in spec["r_grid_ang"]:
            d = _run_v2_point(build_mol(h2_geom(r), spec["basis"], charge=1, spin=1), gtol_l12=gtol_l12)
            d["r_ang"] = r
            pts.append(d)
        report["results"]["h2_plus_ccpvdz"] = {"h_atom": h_res, "points": pts}
        report["scorecard"]["h2_plus_ccpvdz"] = _score_dual_curve(
            pts, fci_refs["h2_plus_ccpvdz"]["points"], lambda p: p["fci"]["energy"], target_ss=0.75
        )

    for key in ["h2_sto3g", "h2_ccpvdz"]:
        if key not in suites:
            continue
        print(f"[v2] {key}...", flush=True)
        spec = fci_refs[key]["spec"]
        h_res = _run_v2_point(build_mol([("H", (0.0, 0.0, 0.0))], spec["basis"], charge=0, spin=1), gtol_l12=gtol_l12)
        pts = []
        for r in spec["r_grid_ang"]:
            d = _run_v2_point(build_mol(h2_geom(r), spec["basis"], charge=0, spin=0), gtol_l12=gtol_l12)
            d["r_ang"] = r
            pts.append(d)
        sc = _score_dual_curve(pts, fci_refs[key]["points"], lambda p: p["fci"]["energy"], target_ss=0.0)
        for tag, ek in (("v2", "energy_v2"), ("v2_t", "energy_t")):
            if pts[-1].get(ek) is not None and h_res.get(ek) is not None:
                sc[tag]["dissoc_limit_err_mha"] = float((pts[-1][ek] - 2.0 * h_res[ek]) * HA_TO_MHA)
        sc["max_abs_de_t_mha"] = float(max(abs(p.get("de_t", 0.0) or 0.0) for p in pts) * HA_TO_MHA)
        report["results"][key] = {"h_atom": h_res, "points": pts}
        report["scorecard"][key] = sc

    if "he2_augccpvdz_cp" in suites:
        print("[v2] he2_augccpvdz_cp...", flush=True)
        spec = fci_refs["he2_augccpvdz_cp"]["spec"]
        bstr = spec["basis"]
        ghost_basis = {"He": bstr, "X-He": gto.basis.load(bstr, "He")}
        pts = []
        for r, rp in zip(spec["r_grid_ang"], fci_refs["he2_augccpvdz_cp"]["points"]):
            dim = _run_v2_point(build_mol(he2_geom(r), bstr, charge=0, spin=0), gtol_l12=gtol_l12)
            mon = _run_v2_point(build_mol(he_ghost_geom(r), ghost_basis, charge=0, spin=0), gtol_l12=gtol_l12)
            e_cp = {}
            for tag, ek in (("v2", "energy_v2"), ("v2_t", "energy_t")):
                if dim.get(ek) is not None and mon.get(ek) is not None:
                    e_cp[tag] = float((dim[ek] - 2.0 * mon[ek]) * HA_TO_UHA)
            pts.append({
                "r_ang": r,
                "dimer": dim,
                "monomer_ghost": mon,
                "e_int_cp_uha": e_cp,
                "fci_cp_uha": rp["e_int_cp_uha"]["fci"],
            })
            print(
                f"   He2 R={r:4.2f} A | CP(uHa): v2={_fmtf(e_cp.get('v2'), '+8.2f')}, "
                f"v2(T)={_fmtf(e_cp.get('v2_t'), '+8.2f')}, FCI={rp['e_int_cp_uha']['fci']:+8.2f}",
                flush=True,
            )
        sc_he2: Dict[str, Any] = {}
        for tag in ("v2", "v2_t"):
            errs = [p["e_int_cp_uha"][tag] - p["fci_cp_uha"] for p in pts if tag in p["e_int_cp_uha"]]
            valid = [(p["r_ang"], p["e_int_cp_uha"][tag]) for p in pts if tag in p["e_int_cp_uha"]]
            entry: Dict[str, Any] = {
                "n_pts": len(valid),
                "mae_cp_uha": float(sum(abs(x) for x in errs) / len(errs)) if errs else None,
                "max_abs_cp_err_uha": float(max(abs(x) for x in errs)) if errs else None,
            }
            if valid:
                r_min, e_min = min(valid, key=lambda kv: kv[1])
                entry["r_min_ang"] = r_min
                entry["e_min_uha"] = e_min
                entry["fci_e_min_uha"] = fci_refs["summary"]["he2_cp_summary"]["fci"]["e_min_uha"]
                entry["effective_c6_uha_ang6"] = {
                    str(p["r_ang"]): float(-p["e_int_cp_uha"][tag] * (p["r_ang"] ** 6))
                    for p in pts if tag in p["e_int_cp_uha"] and p["r_ang"] >= 4.0
                }
            sc_he2[tag] = entry
        report["results"]["he2_augccpvdz_cp"] = {"points": pts}
        report["scorecard"]["he2_augccpvdz_cp"] = sc_he2
        _checkpoint_json(report, out_path)

    for key in ["h4_vhg_sto3g", "h4_vhg_631g", "h4_compact_sto3g", "h4_compact_631g"]:
        if key not in suites:
            continue
        print(f"[v2] {key}...", flush=True)
        spec = fci_refs[key]["spec"]
        pts = []
        for theta in spec["theta_grid_deg"]:
            d = _run_v2_point(
                build_mol(h4_circle_geom(spec["radius_ang"], theta), spec["basis"], charge=0, spin=0),
                gtol_l12=gtol_l12,
            )
            d["theta_deg"] = theta
            pts.append(d)
        sc = _score_dual_curve(pts, fci_refs[key]["points"], lambda p: p["fci"]["energy"], target_ss=0.0)
        by_th = {p["theta_deg"]: p for p in pts}
        ref_bar = fci_refs["summary"]["h4_barriers"][key]["fci"]
        for tag, ek in (("v2", "energy_v2"), ("v2_t", "energy_t")):
            if all(by_th[t].get(ek) is not None for t in (80.0, 85.0, 90.0)):
                b85 = float((by_th[90.0][ek] - by_th[85.0][ek]) * HA_TO_MHA)
                b80 = float((by_th[90.0][ek] - by_th[80.0][ek]) * HA_TO_MHA)
                sc[tag]["barrier_90_85_mha"] = b85
                sc[tag]["barrier_90_85_err_mha"] = b85 - ref_bar["barrier_90_85_mha"]
                sc[tag]["barrier_90_80_mha"] = b80
                sc[tag]["barrier_90_80_err_mha"] = b80 - ref_bar["barrier_90_80_mha"]
            sym_errs = []
            for t in spec["theta_grid_deg"]:
                t2 = 180.0 - t
                if t < 90.0 and t2 in by_th:
                    e1, e2 = by_th[t].get(ek), by_th[t2].get(ek)
                    if e1 is not None and e2 is not None:
                        sym_errs.append(abs(e1 - e2) * HA_TO_MHA)
            sc[tag]["max_reflection_asym_mha"] = float(max(sym_errs)) if sym_errs else None
        print(
            f"   {key}: v2 NPE={sc['v2']['npe_mha']:.3f} (min={sc['v2']['min_signed_err_mha']:+.3f}), "
            f"v2(T) NPE={sc['v2_t']['npe_mha']:.3f} (min={sc['v2_t']['min_signed_err_mha']:+.3f}) mHa",
            flush=True,
        )
        report["results"][key] = {"points": pts}
        report["scorecard"][key] = sc
        _checkpoint_json(report, out_path)

    for key in ["h2o_sym_sto3g", "h2o_sym_631g"]:
        if key not in suites:
            continue
        print(f"[v2] {key}...", flush=True)
        spec = fci_refs[key]["spec"]
        pts = []
        for r in spec["r_grid_ang"]:
            d = _run_v2_point(
                build_mol(h2o_sym_geom(r, spec["angle_deg"]), spec["basis"], charge=0, spin=0),
                gtol_l12=gtol_l12,
            )
            d["r_ang"] = r
            pts.append(d)
        sc = _score_dual_curve(pts, fci_refs[key]["points"], lambda p: p["fci"]["energy"], target_ss=0.0)
        print(
            f"   {key}: v2 NPE={sc['v2']['npe_mha']:.3f} (min={sc['v2']['min_signed_err_mha']:+.3f}), "
            f"v2(T) NPE={sc['v2_t']['npe_mha']:.3f} (min={sc['v2_t']['min_signed_err_mha']:+.3f}) mHa",
            flush=True,
        )
        report["results"][key] = {"points": pts}
        report["scorecard"][key] = sc
        _checkpoint_json(report, out_path)

    if "n2_sto3g" in suites:
        print("[v2] n2_sto3g...", flush=True)
        spec = fci_refs["n2_sto3g"]["spec"]
        n_atom = _run_v2_point(build_mol([("N", (0.0, 0.0, 0.0))], spec["basis"], charge=0, spin=3), gtol_l12=gtol_l12)
        pts = []
        for r in spec["r_grid_ang"]:
            d = _run_v2_point(build_mol(n2_geom(r), spec["basis"], charge=0, spin=0), gtol_l12=gtol_l12)
            d["r_ang"] = r
            pts.append(d)
        sc = _score_dual_curve(pts, fci_refs["n2_sto3g"]["points"], lambda p: p["fci"]["energy"], target_ss=0.0)
        e_n_fci = fci_refs["n2_sto3g"]["n_atom_quartet"]["fci"]["energy"]
        for tag, ek in (("v2", "energy_v2"), ("v2_t", "energy_t")):
            if pts[-1].get(ek) is not None and n_atom.get(ek) is not None:
                sc[tag]["dissoc_limit_err_mha"] = float((pts[-1][ek] - 2.0 * n_atom[ek]) * HA_TO_MHA)
            if n_atom.get(ek) is not None:
                sc[tag]["n_atom_err_mha"] = float((n_atom[ek] - e_n_fci) * HA_TO_MHA)
        print(
            f"   n2_sto3g: v2 NPE={sc['v2']['npe_mha']:.3f} (min={sc['v2']['min_signed_err_mha']:+.3f}), "
            f"v2(T) NPE={sc['v2_t']['npe_mha']:.3f} (min={sc['v2_t']['min_signed_err_mha']:+.3f}) mHa",
            flush=True,
        )
        report["results"]["n2_sto3g"] = {"n_atom_quartet": n_atom, "points": pts}
        report["scorecard"]["n2_sto3g"] = sc

    if "n2_631g" in suites:
        print("[v2] n2_631g...", flush=True)
        spec = fci_refs["n2_631g"]["spec"]
        n_atom = _run_v2_point(build_mol([("N", (0.0, 0.0, 0.0))], spec["basis"], charge=0, spin=3), gtol_l12=gtol_l12)
        pts = []
        for r in spec["r_grid_ang"]:
            d = _run_v2_point(build_mol(n2_geom(r), spec["basis"], charge=0, spin=0), gtol_l12=gtol_l12)
            d["r_ang"] = r
            pts.append(d)
            print(
                f"   N2/6-31G R={r:5.3f} | v2={_fmtf(d.get('energy_v2'))}, v2(T)={_fmtf(d.get('energy_t'))}, "
                f"dE_T={(d.get('de_t') or 0)*1000:+.2f} mHa, |g12|={_fmtf(d.get('gnorm_l12'), '.1e')}, {d.get('wall_s')}s",
                flush=True,
            )
        sc_nev = _score_dual_curve(pts, fci_refs["n2_631g"]["points"], lambda p: p["casscf_10_8"]["e_nevpt2"], target_ss=0.0)
        sc_cas = _score_dual_curve(pts, fci_refs["n2_631g"]["points"], lambda p: p["casscf_6_6"]["e_casscf"], target_ss=0.0)
        e_n_fci = fci_refs["n2_631g"]["n_atom_quartet"]["fci"]["energy"]
        for tag, ek in (("v2", "energy_v2"), ("v2_t", "energy_t")):
            if pts[-1].get(ek) is not None and n_atom.get(ek) is not None:
                sc_nev[tag]["dissoc_limit_err_mha"] = float((pts[-1][ek] - 2.0 * n_atom[ek]) * HA_TO_MHA)
            if n_atom.get(ek) is not None:
                sc_nev[tag]["n_atom_vs_fci_mha"] = float((n_atom[ek] - e_n_fci) * HA_TO_MHA)
        report["results"]["n2_631g"] = {"n_atom_quartet": n_atom, "points": pts}
        report["scorecard"]["n2_631g_vs_nevpt2_10_8"] = sc_nev
        report["scorecard"]["n2_631g_vs_cas66"] = sc_cas
        _checkpoint_json(report, out_path)

    if "size_consistency" in suites:
        print("[v2] size_consistency (R=100 A)...", flush=True)
        sc_spec = fci_refs["size_consistency"]["spec"]
        r_sep = sc_spec["r_sep_ang"]
        sc_res: Dict[str, Any] = {}
        sc_errs: Dict[str, Dict[str, Optional[float]]] = {"v2": {}, "v2_t": {}}
        for label, r_hh in [("h2_eq", sc_spec["h2_eq_r"]), ("h2_stretched", sc_spec["h2_stretched_r"])]:
            for basis, btag in [("sto-3g", "sto3g"), ("cc-pvdz", "ccpvdz")]:
                key = f"{label}_{btag}"
                mono = _run_v2_point(build_mol(h2_geom(r_hh), basis, charge=0, spin=0), gtol_l12=gtol_l12)
                dim = _run_v2_point(build_mol(h2_dimer_geom(r_hh, r_sep), basis, charge=0, spin=0), gtol_l12=gtol_l12)
                errs = {}
                for tag, ek in (("v2", "energy_v2"), ("v2_t", "energy_t")):
                    if mono.get(ek) is not None and dim.get(ek) is not None:
                        errs[tag] = float((dim[ek] - 2.0 * mono[ek]) * HA_TO_UHA)
                        sc_errs[tag][key] = errs[tag]
                sc_res[key] = {"monomer": mono, "dimer": dim, "sc_error_uha": errs}
                print(f"   SC {key:20s}: v2={errs.get('v2'):+.3e}, v2(T)={errs.get('v2_t'):+.3e} uHa", flush=True)
        for basis, btag in [("sto-3g", "sto3g"), ("6-31g", "631g")]:
            key = f"he_be_{btag}"
            r_he = _run_v2_point(build_mol([("He", (0.0, 0.0, 0.0))], basis, charge=0, spin=0), gtol_l12=gtol_l12)
            r_be = _run_v2_point(build_mol([("Be", (0.0, 0.0, 0.0))], basis, charge=0, spin=0), gtol_l12=gtol_l12)
            r_dim = _run_v2_point(build_mol(he_be_geom(r_sep), basis, charge=0, spin=0), gtol_l12=gtol_l12)
            errs = {}
            for tag, ek in (("v2", "energy_v2"), ("v2_t", "energy_t")):
                if all(x.get(ek) is not None for x in (r_he, r_be, r_dim)):
                    errs[tag] = float((r_dim[ek] - (r_he[ek] + r_be[ek])) * HA_TO_UHA)
                    sc_errs[tag][key] = errs[tag]
            sc_res[key] = {"he": r_he, "be": r_be, "dimer": r_dim, "sc_error_uha": errs}
            print(f"   SC {key:20s}: v2={errs.get('v2'):+.3e}, v2(T)={errs.get('v2_t'):+.3e} uHa", flush=True)
        report["results"]["size_consistency"] = sc_res
        report["scorecard"]["size_consistency_uha"] = sc_errs
        _checkpoint_json(report, out_path)

    # --- New Production Suites (v2_references.json) ---
    if "n2_ccpvdz" in suites:
        print("[v2] n2_ccpvdz (28 AOs, 14 pts + N 4S)...", flush=True)
        spec = v2_refs["n2_ccpvdz"]["spec"]
        n_atom = _run_v2_point(build_mol([("N", (0.0, 0.0, 0.0))], spec["basis"], charge=0, spin=3), gtol_l12=gtol_l12)
        pts = []
        for r in spec["r_grid_ang"]:
            d = _run_v2_point(build_mol(n2_geom(r), spec["basis"], charge=0, spin=0), gtol_l12=gtol_l12)
            d["r_ang"] = r
            pts.append(d)
            print(
                f"   N2/cc-pVDZ R={r:5.3f} | v2={_fmtf(d.get('energy_v2'))}, v2(T)={_fmtf(d.get('energy_t'))}, "
                f"dE_T={(d.get('de_t') or 0)*1000:+.2f} mHa, |g12|={_fmtf(d.get('gnorm_l12'), '.1e')}, {d.get('wall_s')}s",
                flush=True,
            )
        sc_108 = _score_dual_curve(pts, v2_refs["n2_ccpvdz"]["points"], lambda p: p["casscf_10_8"]["e_nevpt2"], target_ss=0.0)
        sc_66 = _score_dual_curve(pts, v2_refs["n2_ccpvdz"]["points"], lambda p: p["casscf_6_6"]["e_nevpt2"], target_ss=0.0)
        by_r = {p["r_ang"]: p for p in pts}
        e_n_fci = v2_refs["n2_ccpvdz"]["n_atom_quartet"]["fci"]["energy"]
        for tag, ek in (("v2", "energy_v2"), ("v2_t", "energy_t")):
            if by_r[3.5].get(ek) is not None and by_r[1.098].get(ek) is not None:
                sc_108[tag]["de_kcal"] = float((by_r[3.5][ek] - by_r[1.098][ek]) * HA_TO_KCAL)
            if by_r[3.5].get(ek) is not None and n_atom.get(ek) is not None:
                sc_108[tag]["dissoc_limit_err_mha"] = float((by_r[3.5][ek] - 2.0 * n_atom[ek]) * HA_TO_MHA)
            if n_atom.get(ek) is not None:
                sc_108[tag]["n_atom_vs_fci_mha"] = float((n_atom[ek] - e_n_fci) * HA_TO_MHA)
            sc_108[tag]["n_atom_s2_err"] = float(abs(n_atom["s2"] - 3.75)) if n_atom.get("s2") is not None else None
        report["results"]["n2_ccpvdz"] = {"n_atom_quartet": n_atom, "points": pts}
        report["scorecard"]["n2_ccpvdz_vs_nevpt2_10_8"] = sc_108
        report["scorecard"]["n2_ccpvdz_vs_nevpt2_6_6"] = sc_66
        _checkpoint_json(report, out_path)

    if "h2o_ccpvdz" in suites:
        print("[v2] h2o_ccpvdz (24 AOs, 11 pts + O 3P + H 2S)...", flush=True)
        spec = v2_refs["h2o_ccpvdz"]["spec"]
        o_atom = _run_v2_point(build_mol([("O", (0.0, 0.0, 0.0))], spec["basis"], charge=0, spin=2), gtol_l12=gtol_l12)
        h_atom = _run_v2_point(build_mol([("H", (0.0, 0.0, 0.0))], spec["basis"], charge=0, spin=1), gtol_l12=gtol_l12)
        pts = []
        for r in spec["r_grid_ang"]:
            d = _run_v2_point(build_mol(h2o_sym_geom(r, spec["angle_deg"]), spec["basis"], charge=0, spin=0), gtol_l12=gtol_l12)
            d["r_ang"] = r
            pts.append(d)
            print(
                f"   H2O/cc-pVDZ R={r:5.3f} | v2={_fmtf(d.get('energy_v2'))}, v2(T)={_fmtf(d.get('energy_t'))}, "
                f"dE_T={(d.get('de_t') or 0)*1000:+.2f} mHa, {d.get('wall_s')}s",
                flush=True,
            )
        sc = _score_dual_curve(pts, v2_refs["h2o_ccpvdz"]["points"], lambda p: p["casscf_8_6"]["e_nevpt2"], target_ss=0.0)
        by_r = {p["r_ang"]: p for p in pts}
        for tag, ek in (("v2", "energy_v2"), ("v2_t", "energy_t")):
            if by_r[2.8].get(ek) is not None and by_r[0.958].get(ek) is not None:
                sc[tag]["de_kcal"] = float((by_r[2.8][ek] - by_r[0.958][ek]) * HA_TO_KCAL)
            if all(x.get(ek) is not None for x in (by_r[2.8], o_atom, h_atom)):
                sc[tag]["dissoc_2p8_vs_o_2h_mha"] = float((by_r[2.8][ek] - (o_atom[ek] + 2.0 * h_atom[ek])) * HA_TO_MHA)
        report["results"]["h2o_ccpvdz"] = {"o_atom_triplet": o_atom, "h_atom_doublet": h_atom, "points": pts}
        report["scorecard"]["h2o_ccpvdz_vs_nevpt2_8_6"] = sc
        _checkpoint_json(report, out_path)

    for key, ref_fn in [
        ("beh2_c2v_631g", lambda p: p["fci"]["energy"]),
        ("beh2_c2v_ccpvdz", lambda p: p["casscf_4_6"]["e_nevpt2"]),
    ]:
        if key not in suites:
            continue
        print(f"[v2] {key} (11 pts)...", flush=True)
        spec = v2_refs[key]["spec"]
        pts = []
        for z in spec["z_grid_bohr"]:
            d = _run_v2_point(
                build_mol(beh2_c2v_geom_bohr(z), spec["basis"], charge=0, spin=0, unit="Bohr"),
                gtol_l12=gtol_l12,
            )
            d["z_bohr"] = z
            pts.append(d)
            print(
                f"   {key} z={z:4.2f} | v2={_fmtf(d.get('energy_v2'))}, v2(T)={_fmtf(d.get('energy_t'))}, "
                f"dE_T={(d.get('de_t') or 0)*1000:+.2f} mHa, {d.get('wall_s')}s",
                flush=True,
            )
        sc = _score_dual_curve(pts, v2_refs[key]["points"], ref_fn, target_ss=0.0)
        by_z = {p["z_bohr"]: p for p in pts}
        for tag, ek in (("v2", "energy_v2"), ("v2_t", "energy_t")):
            vals = [(p["z_bohr"], p[ek]) for p in pts if p.get(ek) is not None]
            if vals and by_z[0.0].get(ek) is not None:
                z_pk, e_pk = max(vals, key=lambda kv: kv[1])
                sc[tag]["barrier_vs_z0_kcal"] = float((e_pk - by_z[0.0][ek]) * HA_TO_KCAL)
                sc[tag]["z_max_bohr"] = z_pk
        report["results"][key] = {"points": pts}
        report["scorecard"][key] = sc
        _checkpoint_json(report, out_path)

    if "c2h4_torsion_ccpvdz" in suites:
        print("[v2] c2h4_torsion_ccpvdz (48 AOs, 6 pts)...", flush=True)
        spec = v2_refs["c2h4_torsion_ccpvdz"]["spec"]
        pts = []
        for phi in spec["phi_grid_deg"]:
            mol = build_mol(
                c2h4_torsion_geom(phi, spec["r_cc_ang"], spec["r_ch_ang"], spec["hch_deg"]),
                spec["basis"],
                charge=0,
                spin=0,
            )
            d = _run_v2_point(mol, gtol_l12=gtol_l12)
            d["phi_deg"] = phi
            pts.append(d)
            print(
                f"   C2H4 phi={phi:4.1f} | v2={_fmtf(d.get('energy_v2'))}, v2(T)={_fmtf(d.get('energy_t'))}, "
                f"dE_T={(d.get('de_t') or 0)*1000:+.2f} mHa, {d.get('wall_s')}s",
                flush=True,
            )
        sc_22 = _score_dual_curve(pts, v2_refs["c2h4_torsion_ccpvdz"]["points"], lambda p: p["casscf_2_2"]["e_nevpt2"], target_ss=0.0)
        sc_44 = _score_dual_curve(pts, v2_refs["c2h4_torsion_ccpvdz"]["points"], lambda p: p["casscf_4_4"]["e_nevpt2"], target_ss=0.0)
        by_p = {p["phi_deg"]: p for p in pts}
        for tag, ek in (("v2", "energy_v2"), ("v2_t", "energy_t")):
            if by_p[90.0].get(ek) is not None and by_p[0.0].get(ek) is not None:
                sc_44[tag]["barrier_90_0_kcal"] = float((by_p[90.0][ek] - by_p[0.0][ek]) * HA_TO_KCAL)
                sc_22[tag]["barrier_90_0_kcal"] = sc_44[tag]["barrier_90_0_kcal"]
            if all(by_p[a].get(ek) is not None for a in (75.0, 85.0, 90.0)):
                s_far = (by_p[85.0][ek] - by_p[75.0][ek]) / 10.0
                s_top = (by_p[90.0][ek] - by_p[85.0][ek]) / 5.0
                sc_44[tag]["cusp_slope_ratio_85_90_vs_75_85"] = float(s_top / s_far) if abs(s_far) > 1e-12 else None
        report["results"]["c2h4_torsion_ccpvdz"] = {"points": pts}
        report["scorecard"]["c2h4_torsion_vs_nevpt2_4_4"] = sc_44
        report["scorecard"]["c2h4_torsion_vs_nevpt2_2_2"] = sc_22
        _checkpoint_json(report, out_path)

    if "f2_ccpvdz" in suites:
        print("[v2] f2_ccpvdz (28 AOs, 11 pts + F 2P)...", flush=True)
        spec = v2_refs["f2_ccpvdz"]["spec"]
        f_atom = _run_v2_point(build_mol([("F", (0.0, 0.0, 0.0))], spec["basis"], charge=0, spin=1), gtol_l12=gtol_l12)
        pts = []
        for r in spec["r_grid_ang"]:
            d = _run_v2_point(build_mol(f2_geom(r), spec["basis"], charge=0, spin=0), gtol_l12=gtol_l12)
            d["r_ang"] = r
            pts.append(d)
            print(
                f"   F2/cc-pVDZ R={r:5.3f} | v2={_fmtf(d.get('energy_v2'))}, v2(T)={_fmtf(d.get('energy_t'))}, "
                f"dE_T={(d.get('de_t') or 0)*1000:+.2f} mHa, {d.get('wall_s')}s",
                flush=True,
            )
        sc_148 = _score_dual_curve(pts, v2_refs["f2_ccpvdz"]["points"], lambda p: p["casscf_14_8"]["e_nevpt2"], target_ss=0.0)
        sc_22 = _score_dual_curve(pts, v2_refs["f2_ccpvdz"]["points"], lambda p: p["casscf_2_2"]["e_nevpt2"], target_ss=0.0)
        by_r = {p["r_ang"]: p for p in pts}
        for tag, ek in (("v2", "energy_v2"), ("v2_t", "energy_t")):
            if by_r[3.5].get(ek) is not None and by_r[1.412].get(ek) is not None:
                sc_148[tag]["de_kcal"] = float((by_r[3.5][ek] - by_r[1.412][ek]) * HA_TO_KCAL)
            if by_r[3.5].get(ek) is not None and f_atom.get(ek) is not None:
                sc_148[tag]["dissoc_limit_err_mha"] = float((by_r[3.5][ek] - 2.0 * f_atom[ek]) * HA_TO_MHA)
            sc_148[tag]["f_atom_s2_err"] = float(abs(f_atom["s2"] - 0.75)) if f_atom.get("s2") is not None else None
        report["results"]["f2_ccpvdz"] = {"f_atom_doublet": f_atom, "points": pts}
        report["scorecard"]["f2_ccpvdz_vs_nevpt2_14_8"] = sc_148
        report["scorecard"]["f2_ccpvdz_vs_nevpt2_2_2"] = sc_22
        _checkpoint_json(report, out_path)

    if "h3_barrier_ccpvdz" in suites:
        print("[v2] h3_barrier_ccpvdz (exact FCI + 7-pt collinear profile)...", flush=True)
        spec = v2_refs["h3_barrier_ccpvdz"]["spec"]
        h_atom = _run_v2_point(build_mol([("H", (0.0, 0.0, 0.0))], spec["basis"], charge=0, spin=1), gtol_l12=gtol_l12)
        h2_eq = _run_v2_point(build_mol(h2_geom(spec["r_h2_ang"]), spec["basis"], charge=0, spin=0), gtol_l12=gtol_l12)
        h3_ts = _run_v2_point(build_mol(h3_collinear_geom(spec["r_ts_ang"], spec["r_ts_ang"]), spec["basis"], charge=0, spin=1), gtol_l12=gtol_l12)
        prof = []
        for r1, r2 in spec["profile_r1_r2_ang"]:
            d = _run_v2_point(build_mol(h3_collinear_geom(r1, r2), spec["basis"], charge=0, spin=1), gtol_l12=gtol_l12)
            d["r1_ang"] = r1
            d["r2_ang"] = r2
            prof.append(d)
        sc = _score_dual_curve(prof, v2_refs["h3_barrier_ccpvdz"]["profile"], lambda p: p["fci"]["energy"], target_ss=0.75)
        fci_bar = v2_refs["h3_barrier_ccpvdz"]["barriers_kcal"]["fci"]
        for tag, ek in (("v2", "energy_v2"), ("v2_t", "energy_t")):
            if all(x.get(ek) is not None for x in (h3_ts, h2_eq, h_atom)):
                bar = float((h3_ts[ek] - (h2_eq[ek] + h_atom[ek])) * HA_TO_KCAL)
                sc[tag]["barrier_kcal"] = bar
                sc[tag]["barrier_err_kcal"] = bar - fci_bar
                sc[tag]["fci_barrier_kcal"] = fci_bar
            if all(x.get(ek) is not None for x in (prof[0], h2_eq, h_atom)):
                sc[tag]["sc_100a_uha"] = float((prof[0][ek] - (h2_eq[ek] + h_atom[ek])) * HA_TO_UHA)
        print(
            f"   H3‡/cc-pVDZ: v2 bar={_fmtf(sc['v2'].get('barrier_kcal'), '.3f')} (err {_fmtf(sc['v2'].get('barrier_err_kcal'), '+.3f')}), "
            f"v2(T) bar={_fmtf(sc['v2_t'].get('barrier_kcal'), '.3f')} (err {_fmtf(sc['v2_t'].get('barrier_err_kcal'), '+.3f')}) vs FCI {fci_bar:.3f} kcal/mol",
            flush=True,
        )
        report["results"]["h3_barrier_ccpvdz"] = {
            "h_atom": h_atom,
            "h2_reactant": h2_eq,
            "h3_ts": h3_ts,
            "profile": prof,
        }
        report["scorecard"]["h3_barrier_ccpvdz"] = sc
        _checkpoint_json(report, out_path)

    if "thermochemistry_ccpvdz" in suites:
        print("[v2] thermochemistry_ccpvdz (9 species, 4 reactions)...", flush=True)
        spec = v2_refs["thermochemistry_ccpvdz"]["spec"]
        geoms = thermo_geometries()
        species: Dict[str, Any] = {}
        for sp_name, atom in geoms.items():
            mol = build_mol(atom, spec["basis"], charge=0, spin=0)
            d = _run_v2_point(mol, gtol_l12=gtol_l12)
            species[sp_name] = d
            print(
                f"   THERMO {sp_name:4s} ({mol.nao:2d} AO) | v2={_fmtf(d.get('energy_v2'))}, "
                f"v2(T)={_fmtf(d.get('energy_t'))}, dE_T={(d.get('de_t') or 0)*1000:+.2f} mHa, {d.get('wall_s')}s",
                flush=True,
            )
        rxns: Dict[str, Any] = {}
        errs_v2, errs_v2t = [], []
        for rname, rdef in spec["reactions"].items():
            ref_cc = v2_refs["thermochemistry_ccpvdz"]["reactions"][rname]["delta_e_kcal"]["rccsd_t"]
            r_entry: Dict[str, Any] = {"rccsd_t_kcal": ref_cc}
            for tag, ek in (("v2", "energy_v2"), ("v2_t", "energy_t")):
                if all(species[s].get(ek) is not None for s in list(rdef["products"]) + list(rdef["reactants"])):
                    ep = sum(c * species[s][ek] for s, c in rdef["products"].items())
                    er = sum(c * species[s][ek] for s, c in rdef["reactants"].items())
                    de_k = float((ep - er) * HA_TO_KCAL)
                    r_entry[f"{tag}_kcal"] = de_k
                    r_entry[f"{tag}_err_kcal"] = de_k - ref_cc
                    (errs_v2 if tag == "v2" else errs_v2t).append(abs(de_k - ref_cc))
            rxns[rname] = r_entry
        report["results"]["thermochemistry_ccpvdz"] = {"species": species, "reactions": rxns}
        report["scorecard"]["thermochemistry_ccpvdz"] = {
            "reactions": rxns,
            "v2_mae_kcal": float(sum(errs_v2) / len(errs_v2)) if errs_v2 else None,
            "v2_t_mae_kcal": float(sum(errs_v2t) / len(errs_v2t)) if errs_v2t else None,
        }
        _checkpoint_json(report, out_path)

    report["total_runtime_s"] = round(time.perf_counter() - t_start, 2)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n=== EVAL SHARD COMPLETE in {report['total_runtime_s']} s -> {out_path} ===", flush=True)
    return report


def merge_v2_results(
    shard_paths: List[str],
    fci_ref_path: str,
    v1_res_path: str,
    v2_ref_path: str,
    out_path: str,
) -> Dict[str, Any]:
    merged: Dict[str, Any] = {
        "method": "PC-FMT v2 & PC-FMT v2(T)",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": {},
        "scorecard": {},
        "shard_runtimes_s": {},
    }
    for p in shard_paths:
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        merged["results"].update(d.get("results", {}))
        merged["scorecard"].update(d.get("scorecard", {}))
        merged["shard_runtimes_s"][os.path.basename(p)] = d.get("total_runtime_s", 0.0)
    merged["total_compute_s"] = round(sum(merged["shard_runtimes_s"].values()), 2)

    # Global variational & spin-purity audit across ALL exact-FCI suites (146 orig + 11 BeH2 + 7 H3 = 164+ pts!)
    orig_fci_suites = [
        "h2_plus_ccpvdz", "h2_sto3g", "h2_ccpvdz",
        "h4_vhg_sto3g", "h4_vhg_631g", "h4_compact_sto3g", "h4_compact_631g",
        "h2o_sym_sto3g", "h2o_sym_631g", "n2_sto3g",
    ]
    new_fci_suites = ["beh2_c2v_631g", "h3_barrier_ccpvdz"]

    global_audit: Dict[str, Any] = {}
    for tag in ("v2", "v2_t"):
        worst_orig = 0.0
        worst_all = 0.0
        n_orig = 0
        n_all = 0
        sub_fci_orig = []
        sub_fci_new = []
        max_s2 = 0.0
        for s in orig_fci_suites + new_fci_suites:
            sc_s = merged["scorecard"].get(s, {}).get(tag)
            if not sc_s:
                continue
            v_mha = sc_s.get("variational_violation_mha", 0.0)
            n_p = sc_s.get("n_pts", 0)
            n_all += n_p
            worst_all = min(worst_all, v_mha)
            if s in orig_fci_suites:
                n_orig += n_p
                worst_orig = min(worst_orig, v_mha)
                if v_mha < -1e-6:
                    sub_fci_orig.append((s, v_mha))
            else:
                if v_mha < -1e-6:
                    sub_fci_new.append((s, v_mha))
            if sc_s.get("max_s2_err") is not None:
                max_s2 = max(max_s2, sc_s["max_s2_err"])
        # Also include s2 from non-FCI suites
        for sk, sv in merged["scorecard"].items():
            if isinstance(sv, dict) and tag in sv and isinstance(sv[tag], dict):
                if sv[tag].get("max_s2_err") is not None:
                    max_s2 = max(max_s2, sv[tag]["max_s2_err"])
        global_audit[tag] = {
            "n_orig_fci_pts": n_orig,
            "n_total_fci_pts": n_all,
            "worst_orig_fci_violation_mha": worst_orig,
            "worst_all_fci_violation_mha": worst_all,
            "sub_fci_orig_suites": sub_fci_orig,
            "sub_fci_new_suites": sub_fci_new,
            "max_s2_err": max_s2,
        }
    merged["global_audit"] = global_audit

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)

    print_v2_scorecards(merged, fci_ref_path, v1_res_path, v2_ref_path)
    return merged


def print_v2_scorecards(
    merged: Dict[str, Any],
    fci_ref_path: str,
    v1_res_path: str,
    v2_ref_path: str,
) -> None:
    with open(fci_ref_path, "r", encoding="utf-8") as f:
        fci_refs = json.load(f)
    with open(v1_res_path, "r", encoding="utf-8") as f:
        v1_res = json.load(f)
    with open(v2_ref_path, "r", encoding="utf-8") as f:
        v2_refs = json.load(f)

    sc = merged["scorecard"]
    v1_sc = v1_res["scorecard"]

    print("\n" + "=" * 112)
    print("PART A: ORIGINAL 13 BENCHMARK SUITES — DIRECT APPLES-TO-APPLES v1 vs PC-FMT v2 vs PC-FMT v2(T) (COLAB FP64)")
    print("=" * 112)
    print("| Suite | v1 NPE (mHa) | **v2 NPE (mHa)** | **v2(T) NPE (mHa)** | v1 MinErr | v2 MinErr | v2(T) MinErr | v2 MAE | v2(T) MAE | Max|<S^2>| |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key in [
        "h2_plus_ccpvdz", "h2_sto3g", "h2_ccpvdz",
        "h4_vhg_sto3g", "h4_vhg_631g", "h4_compact_sto3g", "h4_compact_631g",
        "h2o_sym_sto3g", "h2o_sym_631g", "n2_sto3g",
    ]:
        if key not in sc:
            continue
        p1 = v1_sc.get(key, {})
        p2 = sc[key]["v2"]
        pt = sc[key]["v2_t"]
        print(
            f"| `{key}` | {p1.get('npe_mha', float('nan')):8.3f} | **{p2['npe_mha']:8.3f}** | **{pt['npe_mha']:8.3f}** | "
            f"{p1.get('min_signed_err_mha', float('nan')):+7.3f} | {p2['min_signed_err_mha']:+7.3f} | {pt['min_signed_err_mha']:+7.3f} | "
            f"{p2['mae_mha']:7.3f} | {pt['mae_mha']:7.3f} | {max(p2.get('max_s2_err') or 0, pt.get('max_s2_err') or 0):.1e} |"
        )

    if "n2_631g_vs_nevpt2_10_8" in sc:
        p1 = v1_sc.get("n2_631g_vs_nevpt2_10_8", {})
        p2 = sc["n2_631g_vs_nevpt2_10_8"]["v2"]
        pt = sc["n2_631g_vs_nevpt2_10_8"]["v2_t"]
        print(
            f"\n**N2 / 6-31G (vs NEVPT2(10,8))**:\n"
            f"  - v1    : NPE={p1.get('npe_mha', float('nan')):.3f} mHa, E(3.5)-2E(N 4S)={p1.get('dissoc_limit_err_mha', float('nan')):+.3f} mHa\n"
            f"  - v2    : NPE={p2['npe_mha']:.3f} mHa, E(3.5)-2E(N 4S)={p2.get('dissoc_limit_err_mha', float('nan')):+.3f} mHa, max|g12|={p2.get('max_gnorm_l12'):.1e}\n"
            f"  - v2(T) : NPE={pt['npe_mha']:.3f} mHa, E(3.5)-2E(N 4S)={pt.get('dissoc_limit_err_mha', float('nan')):+.3f} mHa"
        )

    if "he2_augccpvdz_cp" in sc:
        h1 = v1_sc.get("he2_augccpvdz_cp", {})
        h2 = sc["he2_augccpvdz_cp"]["v2"]
        ht = sc["he2_augccpvdz_cp"]["v2_t"]
        print(
            f"\n**He2 / aug-cc-pVDZ (CP Dispersion, FCI E_min={h2.get('fci_e_min_uha'):+.2f} uHa)**:\n"
            f"  - v1    : MAE={h1.get('mae_cp_uha', float('nan')):.3f} uHa, E_min={h1.get('e_min_uha', float('nan')):+.2f} @ {h1.get('r_min_ang')} A\n"
            f"  - v2    : MAE={h2.get('mae_cp_uha', float('nan')):.3f} uHa, E_min={h2.get('e_min_uha', float('nan')):+.2f} @ {h2.get('r_min_ang')} A, C6={h2.get('effective_c6_uha_ang6')}\n"
            f"  - v2(T) : MAE={ht.get('mae_cp_uha', float('nan')):.3f} uHa, E_min={ht.get('e_min_uha', float('nan')):+.2f} @ {ht.get('r_min_ang')} A, C6={ht.get('effective_c6_uha_ang6')}"
        )

    if "size_consistency_uha" in sc:
        print("\n**Size Consistency (R = 100 A, uHa) — v1 vs v2 vs v2(T)**:")
        s1 = v1_sc.get("size_consistency_uha", {})
        s2 = sc["size_consistency_uha"]["v2"]
        st = sc["size_consistency_uha"]["v2_t"]
        for k in s2:
            print(f"  - `{k:20s}`: v1={s1.get(k, float('nan')):+.3e} | v2={s2[k]:+.3e} | v2(T)={st[k]:+.3e} uHa")

    print("\n" + "=" * 112)
    print("PART B: NEW PRODUCTION BENCHMARKS (`cc-pVDZ` & `BeH2/6-31G` FCI) — PC-FMT v2 & PC-FMT v2(T)")
    print("=" * 112)
    for sk, label in [
        ("n2_ccpvdz_vs_nevpt2_10_8", "N2 / cc-pVDZ vs NEVPT2(10,8)"),
        ("h2o_ccpvdz_vs_nevpt2_8_6", "H2O / cc-pVDZ vs NEVPT2(8,6)"),
        ("beh2_c2v_631g", "BeH2 C2v / 6-31G vs EXACT FCI"),
        ("beh2_c2v_ccpvdz", "BeH2 C2v / cc-pVDZ vs NEVPT2(4,6)"),
        ("c2h4_torsion_vs_nevpt2_4_4", "C2H4 90° Torsion / cc-pVDZ vs NEVPT2(4,4)"),
        ("f2_ccpvdz_vs_nevpt2_14_8", "F2 / cc-pVDZ vs NEVPT2(14,8)"),
        ("h3_barrier_ccpvdz", "H + H2 -> H3‡ / cc-pVDZ vs EXACT FCI"),
    ]:
        if sk not in sc:
            continue
        p2, pt = sc[sk]["v2"], sc[sk]["v2_t"]
        print(f"  * {label}:")
        print(f"      v2    : NPE={p2['npe_mha']:.3f} mHa ({p2['npe_kcal']:.2f} kcal), MAE={p2['mae_mha']:.3f} mHa, min={p2['min_signed_err_mha']:+.3f} mHa, extra={ {k: round(v, 4) if isinstance(v, float) else v for k, v in p2.items() if k not in ('n_pts','n_conv','npe_mha','npe_kcal','mae_mha','max_abs_err_mha','min_signed_err_mha','max_signed_err_mha','variational_violation_mha','total_time_s')} }")
        print(f"      v2(T) : NPE={pt['npe_mha']:.3f} mHa ({pt['npe_kcal']:.2f} kcal), MAE={pt['mae_mha']:.3f} mHa, min={pt['min_signed_err_mha']:+.3f} mHa, extra={ {k: round(v, 4) if isinstance(v, float) else v for k, v in pt.items() if k not in ('n_pts','n_conv','npe_mha','npe_kcal','mae_mha','max_abs_err_mha','min_signed_err_mha','max_signed_err_mha','variational_violation_mha','total_time_s')} }")

    if "thermochemistry_ccpvdz" in sc:
        tc = sc["thermochemistry_ccpvdz"]
        print(f"\n**4 Closed-Shell Thermochemical Reactions (`cc-pVDZ`, kcal/mol vs all-electron RCCSD(T))**:")
        print(f"  MAE: v2 = {tc['v2_mae_kcal']:.3f} kcal/mol | v2(T) = {tc['v2_t_mae_kcal']:.3f} kcal/mol")
        for rname, rv in tc["reactions"].items():
            print(
                f"  - `{rname:16s}`: CCSD(T)={rv['rccsd_t_kcal']:+7.2f} | "
                f"v2={rv['v2_kcal']:+7.2f} (err {rv['v2_err_kcal']:+6.2f}) | "
                f"v2(T)={rv['v2_t_kcal']:+7.2f} (err {rv['v2_t_err_kcal']:+6.2f})"
            )

    print("\n**GLOBAL AUDIT SUMMARY**:", json.dumps(merged["global_audit"], indent=2))


# ---------------------------------------------------------------------------
# Phase 2 Empirical Scaling & Peak-Memory Benchmark (`v2_scaling_results.json`)
# ---------------------------------------------------------------------------

def _get_peak_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    import resource
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def run_scaling_benchmark(
    v2_ref_path: str,
    out_path: str,
    max_v1_nao: int = 24,
    max_triples_nao: int = 58,
) -> Dict[str, Any]:
    """
    Measure empirical runtime & peak memory across the 12-molecule AO scaling ladder
    (N_AO = 7 -> 86) comparing:
      - v1 explicit dense assembly (`pcfmt_solver.solve_pcfmt`, up to max_v1_nao)
      - v2 matrix-free O(N^6) engine (`pcfmt_v2_engine.solve_pcfmt_v2`, ALL 12 systems)
      - v2(T) intruder-free triples (`with_triples=True`, up to max_triples_nao)
      - PySCF all-electron `RCCSD` / `RCCSD(T)` reference timings from `v2_references.json`
    """
    import gc
    import subprocess
    import sys

    with open(v2_ref_path, "r", encoding="utf-8") as f:
        v2_refs = json.load(f)
    ref_by_name = {s["name"]: s for s in v2_refs["scaling_ladder"]["systems"]}

    # Run each molecule in a clean isolated subprocess so VmHWM (peak RSS) is exact per system!
    worker_code = r"""
import json, sys, time, resource, math, jax
sys.path.insert(0, '/content')
import v2_production_benchmarks as v2b
from pcfmt_v2_engine import solve_pcfmt_v2, build_layer3_matrix_free, make_layer3_energy_and_grad_mf
import numpy as np

cfg = json.loads(sys.argv[1])
entry = [s for s in v2b.scaling_ladder_specs() if s['name'] == cfg['name']][0]
mol = v2b.build_mol(entry['atom'], entry['basis'], charge=0, spin=0)

def peak_rss_mb():
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith('VmHWM:'):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0

mode = cfg['mode']
if mode == 'v1':
    from pcfmt_solver import solve_pcfmt
    t0 = time.perf_counter()
    res = solve_pcfmt(mol, verbose=False)
    dt = time.perf_counter() - t0
    out = {
        'energy': float(res['energy']),
        'n_dyn': int(res.get('n_dyn', 0)),
        'time_s': round(dt, 4),
        'peak_rss_mb': round(peak_rss_mb(), 2),
        'converged': bool(res.get('converged', False)),
    }
elif mode == 'v2':
    t0 = time.perf_counter()
    res = solve_pcfmt_v2(
        mol, verbose=False, v1_compat=False, with_triples=bool(cfg['with_triples']),
        gtol_l12=1e-9, return_state=True,
    )
    dt = time.perf_counter() - t0
    # Also benchmark pure per-iteration L3 energy+grad time (compiled JAX steady-state)
    st = res.get('state')
    iter_ms = None
    if st is not None:
        fn = make_layer3_energy_and_grad_mf(st['sys3'])
        C = st['l3']['C_dyn']
        e_w, g_w = fn(C)  # warmup
        jax.block_until_ready((e_w, g_w))
        n_rep = 5 if mol.nao <= 58 else 3
        t_it0 = time.perf_counter()
        for _ in range(n_rep):
            e_w, g_w = fn(C)
            jax.block_until_ready((e_w, g_w))
        iter_ms = round((time.perf_counter() - t_it0) * 1000.0 / n_rep, 3)
    n_dyn = int(res.get('n_dyn', 0))
    v1_dense_gb = round((8.0 * n_dyn * n_dyn) / (1024.0 ** 3), 4)
    out = {
        'energy_v2': float(res['energy_v2']),
        'energy_t': float(res['energy_t']),
        'de_t': float(res.get('de_t', 0.0)),
        'n_dyn': n_dyn,
        'v1_dense_H_gb': v1_dense_gb,
        'time_total_s': round(dt, 4),
        'time_l12_s': float(res.get('time_l12_s', 0.0)),
        'time_l3_s': float(res.get('time_l3_s', 0.0)),
        'time_t_s': float(res.get('time_t_s', 0.0)),
        'l3_iter_ms': iter_ms,
        'gnorm_l12': float(res.get('gnorm_l12', 0.0)),
        'gnorm_l3': float(res.get('gnorm_l3', 0.0)),
        'peak_rss_mb': round(peak_rss_mb(), 2),
        'converged': bool(res.get('converged', False)),
    }
print('SCALING_JSON:' + json.dumps(out))
"""

    rows = []
    for entry in scaling_ladder_specs():
        name = entry["name"]
        ref_d = ref_by_name[name]
        nao = ref_d["nao"]
        nelec = sum(ref_d["nelec"])
        row: Dict[str, Any] = {
            "name": name,
            "basis": entry["basis"],
            "nao": nao,
            "nelec": nelec,
            "rccsd_s": ref_d["rccsd"].get("time_s"),
            "rccsd_t_total_s": ref_d["rccsd_t"].get("time_total_s"),
            "e_rccsd_t": ref_d["rccsd_t"].get("energy"),
        }

        # v1 (explicit dense) where feasible
        if nao <= max_v1_nao:
            cp = subprocess.run(
                [sys.executable, "-c", worker_code, json.dumps({"name": name, "mode": "v1"})],
                capture_output=True, text=True, timeout=600,
            )
            v1_out = None
            for line in cp.stdout.splitlines():
                if line.startswith("SCALING_JSON:"):
                    v1_out = json.loads(line[len("SCALING_JSON:"):])
            row["v1"] = v1_out if v1_out else {"error": cp.stderr[-400:]}
        else:
            row["v1"] = {"skipped": f"N_AO={nao} > {max_v1_nao} (O(N^8) dense H_munu prohibitive)"}

        # v2 + optional v2(T)
        do_t = (nao <= max_triples_nao)
        cp2 = subprocess.run(
            [sys.executable, "-c", worker_code, json.dumps({"name": name, "mode": "v2", "with_triples": do_t})],
            capture_output=True, text=True, timeout=3600,
        )
        v2_out = None
        for line in cp2.stdout.splitlines():
            if line.startswith("SCALING_JSON:"):
                v2_out = json.loads(line[len("SCALING_JSON:"):])
        row["v2"] = v2_out if v2_out else {"error": cp2.stderr[-400:]}
        rows.append(row)
        _checkpoint_json(
            {
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "platform": platform.platform(),
                "cpu_count": os.cpu_count(),
                "max_v1_nao": max_v1_nao,
                "max_triples_nao": max_triples_nao,
                "systems": rows,
            },
            out_path,
        )

        v2s = row["v2"]
        v1_str = f"{row['v1']['time_s']:.2f}s ({row['v1']['peak_rss_mb']:.0f}MB)" if "time_s" in row["v1"] else "OOM/skip"
        print(
            f"  SCALE {name:22s} | N_AO={nao:2d} Ne={nelec:2d} | n_dyn={v2s.get('n_dyn', 0):9d} | "
            f"v1={v1_str:16s} | v2 L3={v2s.get('time_l3_s', -1):6.2f}s ({v2s.get('l3_iter_ms', -1):7.2f} ms/it), "
            f"T={v2s.get('time_t_s', 0):6.2f}s | RSS={v2s.get('peak_rss_mb', 0)/1024:.2f} GB "
            f"(vs v1 dense {v2s.get('v1_dense_H_gb', 0):.2f} GB)",
            flush=True,
        )

    # Fit log-log scaling exponents over N_AO >= 24
    fit_pts = [r for r in rows if r["nao"] >= 24 and isinstance(r["v2"], dict) and r["v2"].get("l3_iter_ms")]
    fits: Dict[str, Any] = {}
    if len(fit_pts) >= 3:
        xs = np.log([r["nao"] for r in fit_pts])
        ys_it = np.log([r["v2"]["l3_iter_ms"] for r in fit_pts])
        ys_l3 = np.log([max(r["v2"]["time_l3_s"], 1e-4) for r in fit_pts])
        ys_rss = np.log([r["v2"]["peak_rss_mb"] for r in fit_pts])
        fits["l3_iter_ms_vs_nao_exponent"] = round(float(np.polyfit(xs, ys_it, 1)[0]), 3)
        fits["l3_total_s_vs_nao_exponent"] = round(float(np.polyfit(xs, ys_l3, 1)[0]), 3)
        fits["peak_rss_vs_nao_exponent"] = round(float(np.polyfit(xs, ys_rss, 1)[0]), 3)
        fits["fit_nao_range"] = [int(fit_pts[0]["nao"]), int(fit_pts[-1]["nao"])]

    result = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "max_v1_nao": max_v1_nao,
        "max_triples_nao": max_triples_nao,
        "systems": rows,
        "empirical_scaling_fits": fits,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"\n=== SCALING BENCHMARK DONE -> {out_path} ===", flush=True)
    print("Empirical log-log fits:", json.dumps(fits, indent=2), flush=True)
    return result


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

ALL_REF_SUITES = [
    "n2_ccpvdz",
    "h2o_ccpvdz",
    "beh2_c2v_631g",
    "beh2_c2v_ccpvdz",
    "c2h4_torsion_ccpvdz",
    "f2_ccpvdz",
    "h3_barrier_ccpvdz",
    "thermochemistry_ccpvdz",
    "scaling_ladder",
]


def main():
    parser = argparse.ArgumentParser(description="PC-FMT v2 Production Reference, Evaluation & Scaling Suite")
    parser.add_argument(
        "--mode",
        choices=["references", "merge-refs", "eval-v2", "merge-v2", "scaling"],
        default="references",
    )
    parser.add_argument("--suites", type=str, default="")
    parser.add_argument("--out", type=str, default="/content/v2_references.json")
    parser.add_argument("--shards", nargs="*", default=None)
    parser.add_argument("--fci-ref", type=str, default="/content/fci_references.json")
    parser.add_argument("--v1-res", type=str, default="/content/pcfmt_benchmark_results.json")
    parser.add_argument("--v2-ref", type=str, default="/content/v2_references.json")
    parser.add_argument("--gtol-l12", type=float, default=1e-9)
    parser.add_argument("--max-v1-nao", type=int, default=24)
    parser.add_argument("--max-triples-nao", type=int, default=58)
    args, _ = parser.parse_known_args()

    if args.mode == "merge-refs":
        if not args.shards:
            raise ValueError("--shards required for --mode merge-refs")
        merge_reference_shards(args.shards, args.out)
        return

    if args.mode == "eval-v2":
        suites = [s.strip() for s in args.suites.split(",") if s.strip()] if args.suites else ALL_EVAL_SUITES
        evaluate_v2_suites(args.fci_ref, args.v2_ref, suites, args.out, gtol_l12=args.gtol_l12)
        return

    if args.mode == "merge-v2":
        if not args.shards:
            raise ValueError("--shards required for --mode merge-v2")
        merge_v2_results(args.shards, args.fci_ref, args.v1_res, args.v2_ref, args.out)
        return

    if args.mode == "scaling":
        run_scaling_benchmark(
            args.v2_ref, args.out, max_v1_nao=args.max_v1_nao, max_triples_nao=args.max_triples_nao
        )
        return

    import pyscf
    t_start = time.perf_counter()
    spec = get_v2_benchmark_spec()
    suites = [s.strip() for s in args.suites.split(",") if s.strip()] if args.suites else ALL_REF_SUITES

    results: Dict[str, Any] = {
        "metadata": {
            "pyscf_version": pyscf.__version__,
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "suites": suites,
        }
    }

    if "n2_ccpvdz" in suites:
        results["n2_ccpvdz"] = run_n2_ccpvdz(spec["n2_ccpvdz"])
    if "h2o_ccpvdz" in suites:
        results["h2o_ccpvdz"] = run_h2o_ccpvdz(spec["h2o_ccpvdz"])
    if "beh2_c2v_631g" in suites:
        results["beh2_c2v_631g"] = run_beh2_c2v("beh2_c2v_631g", spec["beh2_c2v_631g"], do_fci=True)
    if "beh2_c2v_ccpvdz" in suites:
        results["beh2_c2v_ccpvdz"] = run_beh2_c2v("beh2_c2v_ccpvdz", spec["beh2_c2v_ccpvdz"], do_fci=False)
    if "c2h4_torsion_ccpvdz" in suites:
        results["c2h4_torsion_ccpvdz"] = run_c2h4_torsion_ccpvdz(spec["c2h4_torsion_ccpvdz"])
    if "f2_ccpvdz" in suites:
        results["f2_ccpvdz"] = run_f2_ccpvdz(spec["f2_ccpvdz"])
    if "h3_barrier_ccpvdz" in suites:
        results["h3_barrier_ccpvdz"] = run_h3_barrier_ccpvdz(spec["h3_barrier_ccpvdz"])
    if "thermochemistry_ccpvdz" in suites:
        results["thermochemistry_ccpvdz"] = run_thermochemistry_ccpvdz(spec["thermochemistry_ccpvdz"])
    if "scaling_ladder" in suites:
        results["scaling_ladder"] = run_scaling_ladder_refs()

    results["summary"] = build_v2_ref_summary(results)
    results["metadata"]["total_runtime_s"] = round(time.perf_counter() - t_start, 2)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n=== SHARD DONE in {results['metadata']['total_runtime_s']} s -> {args.out} ===", flush=True)
    print(json.dumps(results["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
