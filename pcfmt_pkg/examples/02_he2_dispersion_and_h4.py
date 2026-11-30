#!/usr/bin/env python3
"""Example 02: Non-covalent He2/aug-cc-pVDZ dispersion and strong-correlation H4 square-planar scan.

Showcases two opposite regimes handled seamlessly by the same parameter-free, zero-DFT
PC-FMT v2(T) theory:
  1. Ultra-weak van der Waals dispersion on He2 / aug-cc-pVDZ (counterpoise-corrected,
     strictly variational above exact FCI with EX2-V virtual localization).
  2. Strong multireference degeneracy across the D4h square H4 / 6-31G transition state.
"""

from __future__ import annotations

import math

from pyscf import gto

from pcfmt import run_pcfmt

HA_TO_MHA = 1000.0
HA_TO_UHA = 1.0e6


def main() -> None:
    print("=== 1. Counterpoise-Corrected He2 / aug-cc-pVDZ Dispersion ===")
    gb_he = {"He": "aug-cc-pvdz", "X-He": gto.basis.load("aug-cc-pvdz", "He")}
    print(f"{'R (A)':>6s} | {'E_int v2 (uHa)':>15s} | {'E_int v2(T) (uHa)':>17s} | {'Time (s)':>8s}")
    print("-" * 56)
    for r_he2 in (2.8, 3.2, 4.0, 5.0):
        mol_dim = gto.M(atom=f"He 0 0 0; He 0 0 {r_he2}", basis="aug-cc-pvdz", verbose=0)
        mol_mon = gto.M(atom=f"He 0 0 0; X-He 0 0 {r_he2}", basis=gb_he, verbose=0)
        dim = run_pcfmt(mol_dim, method="v2_t")
        mon = run_pcfmt(mol_mon, method="v2_t")
        cp_v2 = (dim.energy_v2 - 2.0 * mon.energy_v2) * HA_TO_UHA
        cp_t = (dim.energy_t - 2.0 * mon.energy_t) * HA_TO_UHA
        print(f"{r_he2:6.2f} | {cp_v2:+15.3f} | {cp_t:+17.3f} | {dim.time_s + mon.time_s:8.2f}")

    print("\n=== 2. Strong-Correlation H4 / 6-31G (R = 1.738 A, Rectangular -> Square D4h) ===")
    r_h4 = 1.738
    print(f"{'theta (deg)':>11s} | {'E_v2 (Ha)':>14s} | {'E_v2(T) (Ha)':>14s} | {'dE_(T) (mHa)':>12s} | {'<S^2>':>9s}")
    print("-" * 72)
    for theta_deg in (80.0, 85.0, 89.0, 90.0):
        ang = math.radians(0.5 * theta_deg)
        x, y = r_h4 * math.cos(ang), r_h4 * math.sin(ang)
        mol = gto.M(
            atom=[("H", (x, y, 0.0)), ("H", (x, -y, 0.0)), ("H", (-x, y, 0.0)), ("H", (-x, -y, 0.0))],
            basis="6-31g",
            verbose=0,
        )
        res = run_pcfmt(mol, method="v2_t")
        print(
            f"{theta_deg:11.1f} | {res.energy_v2:14.8f} | {res.energy_t:14.8f} | "
            f"{res.de_t * HA_TO_MHA:+12.4f} | {res.s2:9.2e}"
        )


if __name__ == "__main__":
    main()
