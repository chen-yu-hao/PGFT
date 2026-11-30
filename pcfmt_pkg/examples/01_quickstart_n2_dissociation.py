#!/usr/bin/env python3
"""Example 01: Quickstart — Spin-pure N2 triple-bond dissociation with PC-FMT v2 & PC-FMT v2(T).

Demonstrates the zero-active-space, zero-DFT PySCF-native API ``run_pcfmt`` along the
N2/6-31G dissociation curve from equilibrium (1.098 A) to dissociation (3.50 A) plus
exact size-consistent comparison against two spin-pure N(^4S) atoms.
"""

from __future__ import annotations

from pyscf import gto

from pcfmt import backend_info, run_pcfmt

HA_TO_KCAL = 627.509474
HA_TO_MHA = 1000.0


def main() -> None:
    print("Backend info:", backend_info())
    print("\n=== N2 / 6-31G Triple-Bond Dissociation (PC-FMT v2 & PC-FMT v2(T)) ===")

    mol_n = gto.M(atom="N 0 0 0", basis="6-31g", spin=3, verbose=0)
    res_n = run_pcfmt(mol_n, method="v2_t", backend="auto")
    print(
        f"N(^4S) atom : E_v2 = {res_n.energy_v2:.8f} Ha, E_v2(T) = {res_n.energy_t:.8f} Ha, "
        f"<S^2> = {res_n.s2:.12f} (exact 3.75), t = {res_n.time_s:.2f}s"
    )

    print(
        f"\n{'R (A)':>6s} | {'E_v2 (Ha)':>14s} | {'E_v2(T) (Ha)':>14s} | "
        f"{'dE_(T) (mHa)':>12s} | {'E(R)-2N (mHa)':>13s} | {'<S^2>':>9s} | {'Time (s)':>8s}"
    )
    print("-" * 92)

    energies_t = {}
    for r_nn in (1.098, 1.40, 1.80, 2.20, 3.50):
        mol = gto.M(atom=f"N 0 0 0; N 0 0 {r_nn}", basis="6-31g", verbose=0)
        res = run_pcfmt(mol, method="v2_t", backend="auto")
        rel_mha = (res.energy_t - 2.0 * res_n.energy_t) * HA_TO_MHA
        energies_t[r_nn] = res.energy_t
        print(
            f"{r_nn:6.3f} | {res.energy_v2:14.8f} | {res.energy_t:14.8f} | "
            f"{res.de_t * HA_TO_MHA:+12.4f} | {rel_mha:+13.4f} | {res.s2:9.2e} | {res.time_s:8.2f}"
        )

    de_kcal = (2.0 * res_n.energy_t - energies_t[1.098]) * HA_TO_KCAL
    print(f"\nDissociation energy D_e (PC-FMT v2(T) / 6-31G): {de_kcal:.2f} kcal/mol")


if __name__ == "__main__":
    main()
