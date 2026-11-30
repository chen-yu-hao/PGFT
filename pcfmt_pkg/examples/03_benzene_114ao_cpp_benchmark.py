#!/usr/bin/env python3
"""Example 03: Large-scale Benzene (C6H6 / cc-pVDZ, 114 AOs) matrix-free C++20/CUDA benchmark.

Demonstrates the production C++20/OpenMP/CUDA matrix-free O(N^6)-compute / O(N^4)-memory
PC-FMT v2 engine breaking the 100+ AO barrier on benzene (114 AOs, 42 electrons) where a
naive dense CI/hypermatching Hamiltonian would require >100 TB of RAM.
"""

from __future__ import annotations

import argparse
import math
import resource

from pyscf import gto

from pcfmt import backend_info, run_pcfmt


def benzene_geom(r_cc: float = 1.397, r_ch: float = 1.084):
    """Standard planar D6h benzene geometry in Angstroms."""
    atoms = []
    for k in range(6):
        ang = math.radians(60.0 * k)
        ca, sa = math.cos(ang), math.sin(ang)
        atoms.append(("C", (r_cc * ca, r_cc * sa, 0.0)))
        atoms.append(("H", ((r_cc + r_ch) * ca, (r_cc + r_ch) * sa, 0.0)))
    return atoms


def main() -> None:
    parser = argparse.ArgumentParser(description="Benzene (114 AO) PC-FMT v2 C++20/CUDA benchmark.")
    parser.add_argument("--basis", type=str, default="cc-pvdz", help="Basis set (default: cc-pvdz = 114 AOs).")
    parser.add_argument("--method", type=str, default="v2", choices=("v2", "v2_t"), help="Method variant (default: v2).")
    parser.add_argument("--backend", type=str, default="auto", choices=("auto", "cpp", "cuda", "jax"))
    parser.add_argument("--threads", type=int, default=None, help="Optional OpenMP thread count.")
    args = parser.parse_args()

    info = backend_info()
    print("PC-FMT Backend Info:", info)
    if args.backend == "auto" and not info["cpp_available"]:
        print("WARNING: _pcfmt_cpp C++20 extension not built; 114 AO requires the C++20/CUDA backend.")

    mol = gto.M(atom=benzene_geom(), basis=args.basis, verbose=0)
    print(f"\nRunning Benzene (C6H6 / {args.basis}): N_AO = {mol.nao}, N_elec = {sum(mol.nelec)}")

    res = run_pcfmt(
        mol,
        method=args.method,
        backend=args.backend,
        n_threads=args.threads,
        verbose=1,
    )
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    print("\n" + res.summary())
    print(f"  Peak RSS      : {rss_gb:.2f} GB (O(N^4) matrix-free RAM)")


if __name__ == "__main__":
    main()
