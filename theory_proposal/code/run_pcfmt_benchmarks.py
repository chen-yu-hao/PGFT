#!/usr/bin/env python3
"""
Full 13-Suite PC-FMT Benchmark Runner & Scorecard Generator
===========================================================
Runs `solve_pcfmt` through `eval_harness.py` against `fci_references.json`
on Google Colab FP64. Supports sharding across multiple Colab sessions via
`--suites` and merging all shards into a single complete report via `--merge`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any, Dict, List


def merge_reports(paths: List[str], ref_path: str, out_path: str) -> Dict[str, Any]:
    merged: Dict[str, Any] = {
        "method": "PC-FMT",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": {},
        "scorecard": {},
        "shard_runtimes_s": {},
    }
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        merged["results"].update(d.get("results", {}))
        merged["scorecard"].update(d.get("scorecard", {}))
        merged["shard_runtimes_s"][p] = d.get("total_runtime_s", 0.0)

    merged["total_compute_s"] = round(sum(merged["shard_runtimes_s"].values()), 2)

    # Compute global variational & spin-purity summaries across ALL exact-FCI suites
    fci_suites = [
        "h2_plus_ccpvdz", "h2_sto3g", "h2_ccpvdz",
        "h4_vhg_sto3g", "h4_vhg_631g", "h4_compact_sto3g", "h4_compact_631g",
        "h2o_sym_sto3g", "h2o_sym_631g", "n2_sto3g",
    ]
    worst_var_mha = 0.0
    max_s2_err = 0.0
    for s in fci_suites:
        sc = merged["scorecard"].get(s, {})
        if "variational_violation_mha" in sc:
            worst_var_mha = min(worst_var_mha, sc["variational_violation_mha"])
        if sc.get("max_s2_err") is not None:
            max_s2_err = max(max_s2_err, sc["max_s2_err"])
    merged["global_audit"] = {
        "worst_variational_violation_mha": worst_var_mha,
        "max_s2_err": max_s2_err,
        "n_suites_completed": len(merged["results"]),
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)

    print_markdown_scorecard(merged, ref_path)
    return merged


def print_markdown_scorecard(merged: Dict[str, Any], ref_path: str) -> None:
    with open(ref_path, "r", encoding="utf-8") as f:
        refs = json.load(f)
    sc = merged["scorecard"]
    rsum = refs["summary"]

    print("\n" + "=" * 92)
    print("PC-FMT vs STANDARD QUANTUM CHEMISTRY BASELINES — FULL 13-SUITE SCORECARD (COLAB FP64)")
    print("=" * 92)
    print("\n| Benchmark Suite | RHF NPE | UHF NPE | RMP2 NPE | RCCSD NPE | RCCSD(T) NPE | **PC-FMT NPE (mHa / kcal)** | PC-FMT Max|Err| | Min(E-FCI) | Max|<S^2>-S(S+1)| |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key in [
        "h2_plus_ccpvdz", "h2_sto3g", "h2_ccpvdz",
        "h4_vhg_sto3g", "h4_vhg_631g", "h4_compact_sto3g", "h4_compact_631g",
        "h2o_sym_sto3g", "h2o_sym_631g", "n2_sto3g",
    ]:
        if key not in sc:
            continue
        p = sc[key]
        if key in rsum:
            def fmt_b(m):
                d = rsum[key].get(m)
                return f"{d['npe_mha']:.2f}" if d else "FAIL"
            b_cols = f"{fmt_b('rhf')} | {fmt_b('uhf')} | {fmt_b('rmp2')} | {fmt_b('rccsd')} | {fmt_b('rccsd_t')}"
        else:
            b_cols = "0.00 | 0.00 | 0.00 | 0.00 | 0.00"
        s2_str = f"{p['max_s2_err']:.1e}" if p.get("max_s2_err") is not None else "N/A"
        print(
            f"| `{key}` | {b_cols} | **{p['npe_mha']:.3f} / {p['npe_kcal']:.2f}** | "
            f"{p['max_abs_err_mha']:.3f} | {p['min_signed_err_mha']:+.3f} | {s2_str} |"
        )

    if "n2_631g_vs_nevpt2_10_8" in sc:
        p = sc["n2_631g_vs_nevpt2_10_8"]
        print(
            f"\n**N2 / 6-31G (vs NEVPT2(10,8))**: NPE = {p['npe_mha']:.3f} mHa ({p['npe_kcal']:.2f} kcal/mol), "
            f"MAE = {p['mae_mha']:.3f} mHa, E(3.5A) - 2*E(N 4S) = {p.get('dissoc_limit_err_mha', float('nan')):+.3f} mHa"
        )

    if "he2_augccpvdz_cp" in sc:
        h = sc["he2_augccpvdz_cp"]
        print(
            f"\n**He2 / aug-cc-pVDZ (CP Dispersion)**: R_min = {h.get('r_min_ang')} A, "
            f"E_min = {h.get('e_min_uha', float('nan')):+.2f} uHa (FCI {h.get('fci_e_min_uha', float('nan')):+.2f} uHa), "
            f"MAE = {h.get('mae_cp_uha', float('nan')):.2f} uHa, C6_eff(4..6 A) = {h.get('effective_c6_uha_ang6')}"
        )

    print("\n**H4 D4h Barriers (90-85 / 90-80 mHa & Reflection Asymmetry)**:")
    for hk in ["h4_vhg_sto3g", "h4_vhg_631g", "h4_compact_sto3g", "h4_compact_631g"]:
        if hk in sc:
            p = sc[hk]
            rb = rsum["h4_barriers"][hk]["fci"]
            print(
                f"  - `{hk}`: 90-85 = {p.get('barrier_90_85_mha', float('nan')):+.3f} (FCI {rb['barrier_90_85_mha']:+.3f}), "
                f"90-80 = {p.get('barrier_90_80_mha', float('nan')):+.3f} (FCI {rb['barrier_90_80_mha']:+.3f}), "
                f"asym = {p.get('max_reflection_asym_mha', float('nan')):.2e} mHa"
            )

    if "size_consistency_uha" in sc:
        print("\n**Size Consistency (R = 100 A, uHa)**:")
        for k, val in sc["size_consistency_uha"].items():
            print(f"  - `{k}`: {val:+.3e} uHa")

    print("\n**Global Audit**:", json.dumps(merged["global_audit"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", type=str, default="/content/fci_references.json")
    parser.add_argument("--suites", type=str, default="")
    parser.add_argument("--out", type=str, default="/content/pcfmt_benchmark_results.json")
    parser.add_argument("--merge", nargs="*", default=None)
    args, _ = parser.parse_known_args()

    if args.merge:
        merge_reports(args.merge, args.ref, args.out)
        return

    from eval_harness import evaluate_solver
    from pcfmt_solver import solve_pcfmt

    suites = [s.strip() for s in args.suites.split(",") if s.strip()] if args.suites else None
    rep = evaluate_solver("PC-FMT", solve_pcfmt, args.ref, out_json_path=args.out, include_suites=suites)
    print(f"\n=== SHARD COMPLETE in {rep['total_runtime_s']} s -> {args.out} ===", flush=True)
    print(json.dumps(rep["scorecard"], indent=2), flush=True)


if __name__ == "__main__":
    main()
