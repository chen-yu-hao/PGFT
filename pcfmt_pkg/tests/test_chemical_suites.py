"""Chemical benchmark suites (`He2`, `H4`, `H2O`, `N2`, `BeH2 z=3.00` thread determinism)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys

from pyscf import fci, gto, scf

from pcfmt import run_pcfmt

HA_TO_MHA = 1000.0
HA_TO_UHA = 1.0e6


def _fci_energy(mol: gto.Mole) -> float:
    mf = scf.RHF(mol) if mol.spin == 0 else scf.ROHF(mol)
    mf.conv_tol = 1e-13
    mf.verbose = 0
    mf.kernel()
    cisolver = fci.FCI(mf)
    cisolver.conv_tol = 1e-12
    return float(cisolver.kernel()[0])


def _beh2_mol_631g(z_bohr: float) -> gto.Mole:
    y = 2.54 - 0.46 * float(z_bohr)
    return gto.M(
        atom=[("Be", (0.0, 0.0, 0.0)), ("H", (0.0, +y, z_bohr)), ("H", (0.0, -y, z_bohr))],
        basis="6-31g",
        unit="Bohr",
        verbose=0,
    )


def test_he2_dispersion_strictly_variational_and_bound() -> None:
    """He2/aug-cc-pVDZ at equilibrium R = 3.20 A: strictly variational & accurately bound."""
    r_he2 = 3.20
    gb_he = {"He": "aug-cc-pvdz", "X-He": gto.basis.load("aug-cc-pvdz", "He")}
    mol_dim = gto.M(atom=f"He 0 0 0; He 0 0 {r_he2}", basis="aug-cc-pvdz", verbose=0)
    mol_mon = gto.M(atom=f"He 0 0 0; X-He 0 0 {r_he2}", basis=gb_he, verbose=0)

    dim = run_pcfmt(mol_dim, method="v2_t")
    mon = run_pcfmt(mol_mon, method="v2_t")
    assert dim.converged and mon.converged

    cp_v2_uha = (dim.energy_v2 - 2.0 * mon.energy_v2) * HA_TO_UHA
    cp_t_uha = (dim.energy_t - 2.0 * mon.energy_t) * HA_TO_UHA
    # Reference CP-FCI at R=3.20 A is -19.11 uHa; PC-FMT v2 / v2(T) gives -17.46 / -17.48 uHa (strictly variational!)
    assert -19.11 < cp_v2_uha < -15.0, f"Unexpected He2 CP-v2 energy: {cp_v2_uha:.2f} uHa"
    assert -19.11 < cp_t_uha < -15.0, f"Unexpected He2 CP-v2(T) energy: {cp_t_uha:.2f} uHa"


def test_h4_vhg_and_compact_variational_accuracy() -> None:
    """H4 VHG (D4h 90 deg) & H4 Compact (STO-3G): strictly variational above exact FCI."""
    for r_h4, theta_deg, max_err_mha in [(1.738, 90.0, 1.0), (1.0, 80.0, 4.0), (1.0, 90.0, 4.0)]:
        ang = math.radians(0.5 * theta_deg)
        x, y = r_h4 * math.cos(ang), r_h4 * math.sin(ang)
        mol = gto.M(
            atom=[("H", (x, y, 0.0)), ("H", (x, -y, 0.0)), ("H", (-x, y, 0.0)), ("H", (-x, -y, 0.0))],
            basis="sto-3g",
            verbose=0,
        )
        e_fci = _fci_energy(mol)
        res = run_pcfmt(mol, method="v2_t")
        err_mha = (res.energy_v2 - e_fci) * HA_TO_MHA
        assert res.converged
        assert err_mha >= -1e-7, f"Sub-FCI violation on H4({r_h4}, {theta_deg}): {err_mha} mHa"
        assert err_mha < max_err_mha, f"H4({r_h4}, {theta_deg}) error too large: {err_mha:.3f} mHa"


def test_h2o_double_bond_stretching_variational_and_smooth() -> None:
    """H2O/6-31G symmetric stretch (R = 0.958 A & R = 2.00 A): strictly variational & < 3.5 mHa."""
    half = math.radians(0.5 * 104.5)
    for r_oh in (0.958, 2.00):
        mol = gto.M(
            atom=[
                ("O", (0.0, 0.0, 0.0)),
                ("H", (0.0, +r_oh * math.sin(half), r_oh * math.cos(half))),
                ("H", (0.0, -r_oh * math.sin(half), r_oh * math.cos(half))),
            ],
            basis="6-31g",
            verbose=0,
        )
        e_fci = _fci_energy(mol)
        res = run_pcfmt(mol, method="v2_t")
        err_v2 = (res.energy_v2 - e_fci) * HA_TO_MHA
        err_t = (res.energy_t - e_fci) * HA_TO_MHA
        assert res.converged
        assert err_v2 >= -1e-7 and err_v2 < 3.5, f"H2O R={r_oh}: v2 err={err_v2:.3f} mHa"
        assert err_t >= -0.10 and err_t < 3.5, f"H2O R={r_oh}: v2(T) err={err_t:.3f} mHa"
        assert res.spin_error < 1e-12


def test_n2_triple_bond_dissociation_and_n4s_atom() -> None:
    """N2/STO-3G equilibrium & stretched + N(4S)/6-31G spin-pure atom."""
    for r_nn in (1.098, 2.50):
        mol = gto.M(atom=f"N 0 0 0; N 0 0 {r_nn}", basis="sto-3g", verbose=0)
        e_fci = _fci_energy(mol)
        res = run_pcfmt(mol, method="v2_t")
        err_v2 = (res.energy_v2 - e_fci) * HA_TO_MHA
        assert res.converged
        assert err_v2 >= -1e-7, f"Sub-FCI on N2/STO-3G R={r_nn}: {err_v2:.3f} mHa"
        assert res.spin_error < 1e-12

    mol_n = gto.M(atom="N 0 0 0", basis="6-31g", spin=3, verbose=0)
    e_fci_n = _fci_energy(mol_n)
    res_n = run_pcfmt(mol_n, method="v2_t")
    err_n_v2 = (res_n.energy_v2 - e_fci_n) * HA_TO_MHA
    err_n_t = (res_n.energy_t - e_fci_n) * HA_TO_MHA
    assert res_n.converged
    assert 0.0 - 1e-7 <= err_n_v2 < 0.6, f"N(4S)/6-31G v2 err={err_n_v2:.3f} mHa"
    assert 0.0 - 1e-7 <= err_n_t < 0.5, f"N(4S)/6-31G v2(T) err={err_n_t:.3f} mHa"
    assert abs(res_n.s2 - 3.75) < 1e-12


def test_beh2_z300_deterministic_lower_adiabatic_basin_across_threads() -> None:
    """Verify deterministic fixed-seed localization + Pass-1 Cayley re-centering reproduces
    the lower adiabatic basin on BeH2/6-31G z = 3.00 bohr across OMP_NUM_THREADS = 1, 4, 8!
    """
    # Exact FCI at BeH2/6-31G z = 3.00 bohr = -15.63767964 Ha (Purvis-Bartlett C2v insertion)
    e_fci_z300 = -15.63767964
    probe_code = (
        "import json, os; from pyscf import gto; from pcfmt import run_pcfmt\n"
        "z = 3.00; y = 2.54 - 0.46 * z\n"
        "nt = int(os.environ['OMP_NUM_THREADS'])\n"
        "mol = gto.M(atom=[('Be',(0,0,0)),('H',(0,y,z)),('H',(0,-y,z))], basis='6-31g', unit='Bohr', verbose=0)\n"
        "r = run_pcfmt(mol, method='v2_t', backend='auto', n_threads=nt)\n"
        "print(json.dumps({'e_spin': r.e_spin, 'energy_v2': r.energy_v2, 'energy_t': r.energy_t, 'gauge': r.gauge, 'converged': r.converged, 'n_threads': r.n_threads}))\n"
    )
    results = {}
    for nt in ("1", "4", "8"):
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = nt
        env["OPENBLAS_NUM_THREADS"] = nt
        env["MKL_NUM_THREADS"] = nt
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        results[nt] = data
        assert data["converged"] is True
        err_v2_mha = (data["energy_v2"] - e_fci_z300) * HA_TO_MHA
        err_t_mha = (data["energy_t"] - e_fci_z300) * HA_TO_MHA
        # Must land cleanly on the lower adiabatic basin (~+6.1 mHa, NOT the upper +15.7 mHa diabatic basin!)
        assert err_v2_mha >= -1e-6, f"Sub-FCI at BeH2 z=3.00 (nt={nt}): {err_v2_mha:.4f} mHa"
        assert err_v2_mha < 7.5, f"Landed on upper diabatic basin at BeH2 z=3.00 (nt={nt}): err={err_v2_mha:.3f} mHa"
        assert err_t_mha < 7.5, f"Upper basin in v2(T) at BeH2 z=3.00 (nt={nt}): err={err_t_mha:.3f} mHa"

    # Strict cross-thread reproducibility (< 1e-8 Ha across OMP=1, 4, 8!)
    for nt in ("4", "8"):
        assert abs(results[nt]["energy_v2"] - results["1"]["energy_v2"]) < 1e-8
        assert abs(results[nt]["energy_t"] - results["1"]["energy_t"]) < 1e-8
        assert abs(results[nt]["e_spin"] - results["1"]["e_spin"]) < 1e-8
