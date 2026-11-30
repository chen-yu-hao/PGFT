#!/usr/bin/env python3
"""
Phase 2 Unified Evaluation & Gate-Scoring Harness
=================================================
Evaluates any novel quantum-chemistry solver function against the exact FCI
ground-truth benchmark JSON (`fci_references.json`) produced by
`benchmark_suite.py`, automatically scoring every mathematical & numerical
gate in `/root/new-DFT/theory_proposal/math_audit.md`.

Expected solver interface:
    def solver_fn(mol: pyscf.gto.Mole) -> dict:
        return {
            "energy": float,          # Total electronic + nuclear energy (Ha)
            "s2": float,              # Expectation value <S^2>
            "converged": bool,        # Convergence flag
            # Optional diagnostics:
            "tr_rdm1": float,         # Tr(Gamma^(1)) == N
            "tr_rdm2": float,         # Tr(Gamma^(2)) == N(N-1)
            "occ_min": float,         # min natural orbital occupation (>= 0)
            "occ_max": float,         # max natural orbital occupation (<= 1 per spin / <= 2 spatial)
            "extra": dict,            # Any method-specific diagnostics
        }
"""

from __future__ import annotations

import json
import math
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from pyscf import gto

from benchmark_suite import (
    HA_TO_KCAL,
    HA_TO_MHA,
    HA_TO_UHA,
    build_mol,
    h2_dimer_geom,
    h2_geom,
    h2o_sym_geom,
    h4_circle_geom,
    he2_geom,
    he_be_geom,
    he_ghost_geom,
    n2_geom,
)

SolverFn = Callable[[gto.Mole], Dict[str, Any]]


def _run_timed(solver_fn: SolverFn, mol: gto.Mole) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        out = dict(solver_fn(mol))
        out["time_s"] = round(time.perf_counter() - t0, 4)
        if "energy" in out and out["energy"] is not None:
            e_val = out["energy"]
            if isinstance(e_val, complex):
                out["is_complex"] = abs(e_val.imag) > 1e-12
                out["imag_part"] = float(e_val.imag)
                out["energy"] = float(e_val.real)
            else:
                out["is_complex"] = False
                out["energy"] = float(e_val)
                if not math.isfinite(out["energy"]):
                    out["energy"] = None
                    out["converged"] = False
        return out
    except Exception as exc:
        return {
            "energy": None,
            "s2": None,
            "converged": False,
            "error": f"{type(exc).__name__}: {exc}",
            "time_s": round(time.perf_counter() - t0, 4),
        }


def _curve_metrics(
    method_pts: List[Dict[str, Any]],
    ref_pts: List[Dict[str, Any]],
    ref_extractor: Callable[[Dict[str, Any]], Optional[float]],
    target_ss: float = 0.0,
) -> Dict[str, Any]:
    errs = []
    s2_errs = []
    n_conv = 0
    for mp, rp in zip(method_pts, ref_pts):
        em = mp.get("energy")
        er = ref_extractor(rp)
        if mp.get("converged"):
            n_conv += 1
        if em is not None and er is not None:
            errs.append(em - er)
        if mp.get("s2") is not None:
            s2_errs.append(abs(mp["s2"] - target_ss))
    if not errs:
        return {"n_pts": 0, "n_conv": n_conv}
    npe_ha = float(max(errs) - min(errs)) if len(errs) >= 2 else 0.0
    min_err = float(min(errs))
    max_err = float(max(errs))
    return {
        "n_pts": len(errs),
        "n_conv": n_conv,
        "npe_mha": npe_ha * HA_TO_MHA,
        "npe_kcal": npe_ha * HA_TO_KCAL,
        "mae_mha": float(np.mean(np.abs(errs))) * HA_TO_MHA,
        "max_abs_err_mha": float(max(abs(x) for x in errs)) * HA_TO_MHA,
        "min_signed_err_mha": min_err * HA_TO_MHA,
        "max_signed_err_mha": max_err * HA_TO_MHA,
        "variational_violation_mha": float(min(0.0, min_err)) * HA_TO_MHA,
        "max_s2_err": float(max(s2_errs)) if s2_errs else None,
        "total_time_s": round(sum(p.get("time_s", 0.0) for p in method_pts), 3),
    }


def evaluate_solver(
    method_name: str,
    solver_fn: SolverFn,
    ref_json_path: str,
    out_json_path: Optional[str] = None,
    include_suites: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Run `solver_fn` across the benchmark suite in `ref_json_path` and compare
    every single point against exact FCI / CASSCF+NEVPT2 references.
    """
    with open(ref_json_path, "r", encoding="utf-8") as f:
        refs = json.load(f)

    all_suites = [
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
    suites = include_suites if include_suites is not None else all_suites

    t_start = time.perf_counter()
    report: Dict[str, Any] = {
        "method": method_name,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": {},
        "scorecard": {},
    }

    # 1. H2+ / cc-pVDZ
    if "h2_plus_ccpvdz" in suites:
        print(f"[{method_name}] H2+ / cc-pVDZ...", flush=True)
        spec = refs["h2_plus_ccpvdz"]["spec"]
        mol_h = build_mol([("H", (0.0, 0.0, 0.0))], spec["basis"], charge=0, spin=1)
        h_res = _run_timed(solver_fn, mol_h)
        pts = []
        for r in spec["r_grid_ang"]:
            mol = build_mol(h2_geom(r), spec["basis"], charge=1, spin=1)
            d = _run_timed(solver_fn, mol)
            d["r_ang"] = r
            pts.append(d)
        report["results"]["h2_plus_ccpvdz"] = {"h_atom": h_res, "points": pts}
        report["scorecard"]["h2_plus_ccpvdz"] = _curve_metrics(
            pts, refs["h2_plus_ccpvdz"]["points"], lambda p: p["fci"]["energy"], target_ss=0.75
        )

    # 2. H2 / STO-3G & cc-pVDZ
    for key in ["h2_sto3g", "h2_ccpvdz"]:
        if key not in suites:
            continue
        print(f"[{method_name}] {key}...", flush=True)
        spec = refs[key]["spec"]
        mol_h = build_mol([("H", (0.0, 0.0, 0.0))], spec["basis"], charge=0, spin=1)
        h_res = _run_timed(solver_fn, mol_h)
        pts = []
        for r in spec["r_grid_ang"]:
            mol = build_mol(h2_geom(r), spec["basis"], charge=0, spin=0)
            d = _run_timed(solver_fn, mol)
            d["r_ang"] = r
            pts.append(d)
        sc = _curve_metrics(pts, refs[key]["points"], lambda p: p["fci"]["energy"], target_ss=0.0)
        if pts[-1].get("energy") is not None and h_res.get("energy") is not None:
            sc["dissoc_limit_err_mha"] = float((pts[-1]["energy"] - 2.0 * h_res["energy"]) * HA_TO_MHA)
        report["results"][key] = {"h_atom": h_res, "points": pts}
        report["scorecard"][key] = sc

    # 3. He2 / aug-cc-pVDZ (CP-corrected)
    if "he2_augccpvdz_cp" in suites:
        print(f"[{method_name}] He2 / aug-cc-pVDZ (CP)...", flush=True)
        spec = refs["he2_augccpvdz_cp"]["spec"]
        bstr = spec["basis"]
        ghost_basis = {"He": bstr, "X-He": gto.basis.load(bstr, "He")}
        pts = []
        cp_errs_uha = []
        for r, rp in zip(spec["r_grid_ang"], refs["he2_augccpvdz_cp"]["points"]):
            dim = _run_timed(solver_fn, build_mol(he2_geom(r), bstr, charge=0, spin=0))
            mon = _run_timed(solver_fn, build_mol(he_ghost_geom(r), ghost_basis, charge=0, spin=0))
            e_cp_uha = None
            if dim.get("energy") is not None and mon.get("energy") is not None:
                e_cp_uha = float((dim["energy"] - 2.0 * mon["energy"]) * HA_TO_UHA)
                ref_uha = rp["e_int_cp_uha"]["fci"]
                cp_errs_uha.append(e_cp_uha - ref_uha)
            pts.append({
                "r_ang": r,
                "dimer": dim,
                "monomer_ghost": mon,
                "e_int_cp_uha": e_cp_uha,
                "fci_cp_uha": rp["e_int_cp_uha"]["fci"],
            })
        valid = [(p["r_ang"], p["e_int_cp_uha"]) for p in pts if p["e_int_cp_uha"] is not None]
        sc_he2: Dict[str, Any] = {
            "n_pts": len(valid),
            "mae_cp_uha": float(np.mean(np.abs(cp_errs_uha))) if cp_errs_uha else None,
            "max_abs_cp_err_uha": float(max(abs(x) for x in cp_errs_uha)) if cp_errs_uha else None,
        }
        if valid:
            r_min, e_min = min(valid, key=lambda kv: kv[1])
            sc_he2["r_min_ang"] = r_min
            sc_he2["e_min_uha"] = e_min
            sc_he2["fci_e_min_uha"] = refs["summary"]["he2_cp_summary"]["fci"]["e_min_uha"]
            # Check -C6/R^6 scaling at R = 4.0..6.0 A
            c6_eff = {
                str(p["r_ang"]): float(-p["e_int_cp_uha"] * (p["r_ang"] ** 6))
                for p in pts
                if p["e_int_cp_uha"] is not None and p["r_ang"] >= 4.0
            }
            sc_he2["effective_c6_uha_ang6"] = c6_eff
        report["results"]["he2_augccpvdz_cp"] = {"points": pts}
        report["scorecard"]["he2_augccpvdz_cp"] = sc_he2

    # 4. H4 square-to-rectangle (VHG + compact, STO-3G & 6-31G)
    for key in ["h4_vhg_sto3g", "h4_vhg_631g", "h4_compact_sto3g", "h4_compact_631g"]:
        if key not in suites:
            continue
        print(f"[{method_name}] {key}...", flush=True)
        spec = refs[key]["spec"]
        pts = []
        for theta in spec["theta_grid_deg"]:
            mol = build_mol(h4_circle_geom(spec["radius_ang"], theta), spec["basis"], charge=0, spin=0)
            d = _run_timed(solver_fn, mol)
            d["theta_deg"] = theta
            pts.append(d)
        sc = _curve_metrics(pts, refs[key]["points"], lambda p: p["fci"]["energy"], target_ss=0.0)
        by_th = {p["theta_deg"]: p for p in pts}
        ref_bar = refs["summary"]["h4_barriers"][key]["fci"]
        if all(by_th[t].get("energy") is not None for t in (80.0, 85.0, 90.0)):
            b85 = float((by_th[90.0]["energy"] - by_th[85.0]["energy"]) * HA_TO_MHA)
            b80 = float((by_th[90.0]["energy"] - by_th[80.0]["energy"]) * HA_TO_MHA)
            sc["barrier_90_85_mha"] = b85
            sc["barrier_90_85_err_mha"] = b85 - ref_bar["barrier_90_85_mha"]
            sc["barrier_90_80_mha"] = b80
            sc["barrier_90_80_err_mha"] = b80 - ref_bar["barrier_90_80_mha"]
        # Reflection symmetry check |E(90-d) - E(90+d)|
        sym_errs = []
        for t in spec["theta_grid_deg"]:
            t2 = 180.0 - t
            if t < 90.0 and t2 in by_th:
                e1, e2 = by_th[t].get("energy"), by_th[t2].get("energy")
                if e1 is not None and e2 is not None:
                    sym_errs.append(abs(e1 - e2) * HA_TO_MHA)
        sc["max_reflection_asym_mha"] = float(max(sym_errs)) if sym_errs else None
        report["results"][key] = {"points": pts}
        report["scorecard"][key] = sc

    # 5. H2O symmetric stretch (STO-3G & 6-31G)
    for key in ["h2o_sym_sto3g", "h2o_sym_631g"]:
        if key not in suites:
            continue
        print(f"[{method_name}] {key}...", flush=True)
        spec = refs[key]["spec"]
        pts = []
        for r in spec["r_grid_ang"]:
            mol = build_mol(h2o_sym_geom(r, spec["angle_deg"]), spec["basis"], charge=0, spin=0)
            d = _run_timed(solver_fn, mol)
            d["r_ang"] = r
            pts.append(d)
        report["results"][key] = {"points": pts}
        report["scorecard"][key] = _curve_metrics(
            pts, refs[key]["points"], lambda p: p["fci"]["energy"], target_ss=0.0
        )

    # 6a. N2 / STO-3G
    if "n2_sto3g" in suites:
        print(f"[{method_name}] N2 / STO-3G...", flush=True)
        spec = refs["n2_sto3g"]["spec"]
        n_atom = _run_timed(solver_fn, build_mol([("N", (0.0, 0.0, 0.0))], spec["basis"], charge=0, spin=3))
        pts = []
        for r in spec["r_grid_ang"]:
            mol = build_mol(n2_geom(r), spec["basis"], charge=0, spin=0)
            d = _run_timed(solver_fn, mol)
            d["r_ang"] = r
            pts.append(d)
        sc = _curve_metrics(pts, refs["n2_sto3g"]["points"], lambda p: p["fci"]["energy"], target_ss=0.0)
        if pts[-1].get("energy") is not None and n_atom.get("energy") is not None:
            sc["dissoc_limit_err_mha"] = float((pts[-1]["energy"] - 2.0 * n_atom["energy"]) * HA_TO_MHA)
        if n_atom.get("energy") is not None:
            sc["n_atom_err_mha"] = float((n_atom["energy"] - refs["n2_sto3g"]["n_atom_quartet"]["fci"]["energy"]) * HA_TO_MHA)
        report["results"]["n2_sto3g"] = {"n_atom_quartet": n_atom, "points": pts}
        report["scorecard"]["n2_sto3g"] = sc

    # 6b. N2 / 6-31G
    if "n2_631g" in suites:
        print(f"[{method_name}] N2 / 6-31G...", flush=True)
        spec = refs["n2_631g"]["spec"]
        n_atom = _run_timed(solver_fn, build_mol([("N", (0.0, 0.0, 0.0))], spec["basis"], charge=0, spin=3))
        pts = []
        for r in spec["r_grid_ang"]:
            mol = build_mol(n2_geom(r), spec["basis"], charge=0, spin=0)
            d = _run_timed(solver_fn, mol)
            d["r_ang"] = r
            pts.append(d)
        sc_nev = _curve_metrics(
            pts, refs["n2_631g"]["points"], lambda p: p["casscf_10_8"]["e_nevpt2"], target_ss=0.0
        )
        sc_cas = _curve_metrics(
            pts, refs["n2_631g"]["points"], lambda p: p["casscf_6_6"]["e_casscf"], target_ss=0.0
        )
        if pts[-1].get("energy") is not None and n_atom.get("energy") is not None:
            sc_nev["dissoc_limit_err_mha"] = float((pts[-1]["energy"] - 2.0 * n_atom["energy"]) * HA_TO_MHA)
        report["results"]["n2_631g"] = {"n_atom_quartet": n_atom, "points": pts}
        report["scorecard"]["n2_631g_vs_nevpt2_10_8"] = sc_nev
        report["scorecard"]["n2_631g_vs_cas66"] = sc_cas

    # 7. Size consistency
    if "size_consistency" in suites:
        print(f"[{method_name}] Size consistency (R=100 A)...", flush=True)
        sc_spec = refs["size_consistency"]["spec"]
        r_sep = sc_spec["r_sep_ang"]
        sc_res: Dict[str, Any] = {}
        sc_errs_uha: Dict[str, Optional[float]] = {}
        for label, r_hh in [("h2_eq", sc_spec["h2_eq_r"]), ("h2_stretched", sc_spec["h2_stretched_r"])]:
            for basis, btag in [("sto-3g", "sto3g"), ("cc-pvdz", "ccpvdz")]:
                key = f"{label}_{btag}"
                mono = _run_timed(solver_fn, build_mol(h2_geom(r_hh), basis, charge=0, spin=0))
                dim = _run_timed(solver_fn, build_mol(h2_dimer_geom(r_hh, r_sep), basis, charge=0, spin=0))
                err = None
                if mono.get("energy") is not None and dim.get("energy") is not None:
                    err = float((dim["energy"] - 2.0 * mono["energy"]) * HA_TO_UHA)
                sc_res[key] = {"monomer": mono, "dimer": dim, "sc_error_uha": err}
                sc_errs_uha[key] = err
        for basis, btag in [("sto-3g", "sto3g"), ("6-31g", "631g")]:
            key = f"he_be_{btag}"
            r_he = _run_timed(solver_fn, build_mol([("He", (0.0, 0.0, 0.0))], basis, charge=0, spin=0))
            r_be = _run_timed(solver_fn, build_mol([("Be", (0.0, 0.0, 0.0))], basis, charge=0, spin=0))
            r_dim = _run_timed(solver_fn, build_mol(he_be_geom(r_sep), basis, charge=0, spin=0))
            err = None
            if all(x.get("energy") is not None for x in (r_he, r_be, r_dim)):
                err = float((r_dim["energy"] - (r_he["energy"] + r_be["energy"])) * HA_TO_UHA)
            sc_res[key] = {"he": r_he, "be": r_be, "dimer": r_dim, "sc_error_uha": err}
            sc_errs_uha[key] = err
        report["results"]["size_consistency"] = sc_res
        report["scorecard"]["size_consistency_uha"] = sc_errs_uha

    report["total_runtime_s"] = round(time.perf_counter() - t_start, 2)
    if out_json_path:
        with open(out_json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return report
