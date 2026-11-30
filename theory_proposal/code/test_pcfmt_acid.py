#!/usr/bin/env python3
"""
Fast Acid-Test Diagnostic Suite for PC-FMT Solver (Before Full 13-Suite Run)
============================================================================
Tests key points from EVERY benchmark family on Google Colab FP64:
  1. H2+ / cc-pVDZ (1.06, 5.0 A) -> exact 1e (< 1e-13 Ha)
  2. H2 / STO-3G & cc-pVDZ (0.74, 2.5, 5.0 A) -> exact 2e FCI (< 1e-11 Ha!)
  3. H4 VHG & Compact (STO-3G & 6-31G, theta=80, 85, 89, 90, 91, 95) -> barrier & symmetry!
  4. He2 / aug-cc-pVDZ CP (2.6, 3.2, 4.0, 6.0 A) -> exact -C6/R^6 dispersion (uHa)!
  5. H2O / STO-3G & 6-31G (0.958, 2.8 A) -> double-bond breaking!
  6. N2 / STO-3G (1.098, 1.8, 3.5 A) & N2 / 6-31G (1.098, 2.0, 3.5 A) & N(4S) -> triple-bond!
  7. Size consistency: H2(2.5)...H2(2.5) (STO-3G & cc-pVDZ), He...Be (6-31G)!
"""

from __future__ import annotations

import json
import time
import numpy as np
from pyscf import gto

from benchmark_suite import (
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
from pcfmt_solver import solve_pcfmt


def main():
    t0 = time.perf_counter()
    with open("/content/fci_references.json") as f:
        refs = json.load(f)

    print("=== ACID TEST 1: H2+ / cc-pVDZ ===", flush=True)
    for r in [1.06, 5.0]:
        rp = next(p for p in refs["h2_plus_ccpvdz"]["points"] if abs(p["r_ang"] - r) < 1e-6)
        res = solve_pcfmt(build_mol(h2_geom(r), "cc-pvdz", charge=1, spin=1))
        err = (res["energy"] - rp["fci"]["energy"]) * HA_TO_MHA
        print(f"  R={r:4.2f}: PC-FMT={res['energy']:.10f}, FCI={rp['fci']['energy']:.10f}, err={err:+.3e} mHa", flush=True)

    print("\n=== ACID TEST 2: H2 / STO-3G & cc-pVDZ ===", flush=True)
    for key, basis in [("h2_sto3g", "sto-3g"), ("h2_ccpvdz", "cc-pvdz")]:
        for r in [0.74, 2.5, 5.0]:
            rp = next(p for p in refs[key]["points"] if abs(p["r_ang"] - r) < 1e-6)
            res = solve_pcfmt(build_mol(h2_geom(r), basis, charge=0, spin=0))
            err = (res["energy"] - rp["fci"]["energy"]) * HA_TO_MHA
            print(f"  {key:10s} R={r:4.2f}: PC-FMT={res['energy']:.10f}, FCI={rp['fci']['energy']:.10f}, err={err:+.3e} mHa (n_dyn={res['n_dyn']}, {res['time_s']}s)", flush=True)

    print("\n=== ACID TEST 3: H4 D4h (STO-3G & 6-31G) ===", flush=True)
    for key, rad, basis in [
        ("h4_vhg_sto3g", 1.738, "sto-3g"),
        ("h4_compact_sto3g", 1.0, "sto-3g"),
        ("h4_vhg_631g", 1.738, "6-31g"),
        ("h4_compact_631g", 1.0, "6-31g"),
    ]:
        print(f"  --- {key} ---", flush=True)
        e_map = {}
        for th in [80.0, 85.0, 89.0, 90.0, 91.0, 95.0]:
            rp = next(p for p in refs[key]["points"] if abs(p["theta_deg"] - th) < 1e-6)
            res = solve_pcfmt(build_mol(h4_circle_geom(rad, th), basis))
            e_map[th] = res["energy"]
            err = (res["energy"] - rp["fci"]["energy"]) * HA_TO_MHA
            print(f"    th={th:4.1f}: E_spin={res['e_spin']:.6f}, PC-FMT={res['energy']:.6f}, FCI={rp['fci']['energy']:.6f}, err={err:+.3f} mHa ({res['gauge']})", flush=True)
        ref_b = refs["summary"]["h4_barriers"][key]["fci"]
        b85 = (e_map[90.0] - e_map[85.0]) * HA_TO_MHA
        b80 = (e_map[90.0] - e_map[80.0]) * HA_TO_MHA
        asym = max(abs(e_map[89.0] - e_map[91.0]), abs(e_map[85.0] - e_map[95.0])) * HA_TO_MHA
        print(f"    Barriers (mHa): 90-85={b85:+.3f} (FCI {ref_b['barrier_90_85_mha']:+.3f}), 90-80={b80:+.3f} (FCI {ref_b['barrier_90_80_mha']:+.3f}), asym={asym:.2e} mHa", flush=True)

    print("\n=== ACID TEST 4: He2 / aug-cc-pVDZ (CP-Corrected Dispersion) ===", flush=True)
    gb = {"He": "aug-cc-pvdz", "X-He": gto.basis.load("aug-cc-pvdz", "He")}
    for r in [2.6, 3.2, 4.0, 6.0]:
        rp = next(p for p in refs["he2_augccpvdz_cp"]["points"] if abs(p["r_ang"] - r) < 1e-6)
        dim = solve_pcfmt(build_mol(he2_geom(r), "aug-cc-pvdz"))
        mon = solve_pcfmt(build_mol(he_ghost_geom(r), gb))
        e_cp = (dim["energy"] - 2.0 * mon["energy"]) * HA_TO_UHA
        ref_cp = rp["e_int_cp_uha"]["fci"]
        dim_err = (dim["energy"] - rp["dimer"]["fci"]["energy"]) * HA_TO_MHA
        mon_err = (mon["energy"] - rp["monomer_ghost"]["fci"]["energy"]) * HA_TO_MHA
        print(f"  R={r:4.2f}: CP E_int = {e_cp:+8.2f} uHa (FCI {ref_cp:+8.2f}, err={e_cp-ref_cp:+.2f} uHa) | dim_err={dim_err:+.3f} mHa, mon_err={mon_err:+.2e} mHa ({dim['time_s']}s)", flush=True)

    print("\n=== ACID TEST 5: H2O Symmetric Stretch (STO-3G & 6-31G) ===", flush=True)
    for key, basis in [("h2o_sym_sto3g", "sto-3g"), ("h2o_sym_631g", "6-31g")]:
        for r in [0.958, 1.7, 2.8]:
            rp = next(p for p in refs[key]["points"] if abs(p["r_ang"] - r) < 1e-6)
            res = solve_pcfmt(build_mol(h2o_sym_geom(r, 104.5), basis))
            err = (res["energy"] - rp["fci"]["energy"]) * HA_TO_MHA
            print(f"  {key:14s} R={r:5.3f}: E_spin={res['e_spin']:.6f}, PC-FMT={res['energy']:.6f}, FCI={rp['fci']['energy']:.6f}, err={err:+.3f} mHa (n_dyn={res['n_dyn']}, {res['time_s']}s)", flush=True)

    print("\n=== ACID TEST 6: N2 Triple Bond (STO-3G & 6-31G) & N(4S) ===", flush=True)
    n_sto = solve_pcfmt(build_mol([("N", (0, 0, 0))], "sto-3g", spin=3))
    print(f"  N(4S)/STO-3G: PC-FMT={n_sto['energy']:.8f}, FCI={refs['n2_sto3g']['n_atom_quartet']['fci']['energy']:.8f}", flush=True)
    for r in [1.098, 1.6, 2.0, 3.5]:
        rp = next(p for p in refs["n2_sto3g"]["points"] if abs(p["r_ang"] - r) < 1e-6)
        res = solve_pcfmt(build_mol(n2_geom(r), "sto-3g"))
        err = (res["energy"] - rp["fci"]["energy"]) * HA_TO_MHA
        print(f"  N2/STO-3G R={r:5.3f}: E_spin={res['e_spin']:.6f}, PC-FMT={res['energy']:.6f}, FCI={rp['fci']['energy']:.6f}, err={err:+.3f} mHa (n_dyn={res['n_dyn']}, {res['time_s']}s)", flush=True)

    n_631 = solve_pcfmt(build_mol([("N", (0, 0, 0))], "6-31g", spin=3))
    n_631_fci = refs["n2_631g"]["n_atom_quartet"]["fci"]["energy"]
    print(f"  N(4S)/6-31G:  PC-FMT={n_631['energy']:.8f}, FCI={n_631_fci:.8f}, err={(n_631['energy']-n_631_fci)*HA_TO_MHA:+.3f} mHa (n_dyn={n_631['n_dyn']})", flush=True)
    for r in [1.098, 1.8, 3.5]:
        rp = next(p for p in refs["n2_631g"]["points"] if abs(p["r_ang"] - r) < 1e-6)
        res = solve_pcfmt(build_mol(n2_geom(r), "6-31g"))
        nev = rp["casscf_10_8"]["e_nevpt2"]
        cas = rp["casscf_6_6"]["e_casscf"]
        print(f"  N2/6-31G  R={r:5.3f}: E_spin={res['e_spin']:.6f}, PC-FMT={res['energy']:.6f}, CAS66={cas:.6f}, NEV108={nev:.6f}, diff_2N={(res['energy']-2*n_631['energy'])*HA_TO_MHA:+.3f} mHa ({res['time_s']}s)", flush=True)

    print("\n=== ACID TEST 7: Size Consistency (R = 100 A) ===", flush=True)
    for label, r_hh, basis in [("H2_str_sto3g", 2.5, "sto-3g"), ("H2_str_ccpvdz", 2.5, "cc-pvdz")]:
        m1 = solve_pcfmt(build_mol(h2_geom(r_hh), basis))
        m2 = solve_pcfmt(build_mol(h2_dimer_geom(r_hh, 100.0), basis))
        err_uha = (m2["energy"] - 2.0 * m1["energy"]) * HA_TO_UHA
        print(f"  {label:14s}: E_dim - 2*E_mon = {err_uha:+.3e} uHa", flush=True)
    r_he = solve_pcfmt(build_mol([("He", (0, 0, 0))], "6-31g"))
    r_be = solve_pcfmt(build_mol([("Be", (0, 0, 0))], "6-31g"))
    r_hb = solve_pcfmt(build_mol(he_be_geom(100.0), "6-31g"))
    print(f"  He...Be/6-31G : E_dim - (E_He+E_Be) = {(r_hb['energy'] - r_he['energy'] - r_be['energy'])*HA_TO_UHA:+.3e} uHa", flush=True)

    print(f"\n=== ACID TESTS COMPLETE in {time.perf_counter() - t0:.1f} s ===", flush=True)


if __name__ == "__main__":
    main()
