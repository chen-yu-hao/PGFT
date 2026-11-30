"""Command-line interface (`pcfmt-run`) for PC-FMT v2 and PC-FMT v2(T)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from pyscf import gto

from pcfmt.api import backend_info, run_pcfmt


def _load_xyz(path: Path) -> str:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"XYZ file {path} is empty.")
    # Standard XYZ format starts with atom count + comment line
    try:
        n_atm = int(lines[0])
        coord_lines = lines[2 : 2 + n_atm]
        if len(coord_lines) != n_atm:
            raise ValueError(f"Expected {n_atm} atom lines in {path}, found {len(coord_lines)}.")
        return "\n".join(coord_lines)
    except ValueError:
        return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pcfmt-run",
        description=(
            "Run Pair-Canonical Fermionic Hypermatching Theory (PC-FMT v2 & Intruder-Free PC-FMT(T)) "
            "— zero DFT, zero active-space picking, matrix-free O(N^6)/O(N^4) wavefunction engine."
        ),
    )
    geom_grp = parser.add_mutually_exclusive_group()
    geom_grp.add_argument(
        "--atom",
        type=str,
        help='Inline PySCF geometry specification, e.g. "H 0 0 0; H 0 0 0.74".',
    )
    geom_grp.add_argument(
        "--xyz",
        type=Path,
        help="Path to an XYZ coordinate file.",
    )
    parser.add_argument("--basis", type=str, default="cc-pvdz", help="Gaussian AO basis set (default: cc-pvdz).")
    parser.add_argument("--charge", type=int, default=0, help="Total molecular charge (default: 0).")
    parser.add_argument("--spin", type=int, default=0, help="Number of unpaired electrons 2S = n_a - n_b (default: 0).")
    parser.add_argument(
        "--unit",
        type=str,
        default="Angstrom",
        choices=("Angstrom", "Bohr", "angstrom", "bohr", "A", "B"),
        help="Geometry length unit (default: Angstrom).",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="v2_t",
        choices=("v2", "v2_t"),
        help="Method variant: 'v2_t' (PC-FMT v2(T), default) or 'v2' (base variational PC-FMT v2).",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=("auto", "cpp", "cuda", "jax"),
        help="Compute backend (default: auto).",
    )
    parser.add_argument("--threads", type=int, default=None, help="Number of OpenMP threads for C++ backend.")
    parser.add_argument("--gtol", type=float, default=1e-9, help="Layer 1+2 gradient tolerance (default: 1e-9).")
    parser.add_argument("--verbose", "-v", type=int, default=0, help="Verbosity level (default: 0).")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print structured JSON output to stdout.")
    parser.add_argument("--output", "-o", type=Path, default=None, help="Optional file path to save JSON result.")
    parser.add_argument("--info", action="store_true", help="Display available backends and build info, then exit.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.info:
        info = backend_info()
        print(json.dumps(info, indent=2))
        return 0

    if not args.atom and not args.xyz:
        parser.error("Provide either --atom, --xyz, or --info.")

    atom_spec = args.atom if args.atom else _load_xyz(args.xyz)
    mol = gto.Mole()
    mol.atom = atom_spec
    mol.basis = args.basis
    mol.charge = int(args.charge)
    mol.spin = int(args.spin)
    mol.unit = args.unit
    mol.verbose = 0
    mol.build()

    res = run_pcfmt(
        mol,
        method=args.method,
        backend=args.backend,
        n_threads=args.threads,
        verbose=args.verbose,
        gtol_l12=args.gtol,
    )

    payload = res.to_dict(include_state=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(res.summary())

    return 0 if res.converged else 1


if __name__ == "__main__":
    sys.exit(main())
