"""Public API (`run_pcfmt`, `PCFMTResult`, `backend_info`) and `pcfmt-run` CLI smoke tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from pyscf import gto

import pcfmt
from pcfmt import PCFMTResult, backend_info, run_pcfmt
from pcfmt.cli import main as cli_main


def test_public_exports_and_backend_info() -> None:
    assert hasattr(pcfmt, "__version__")
    info = backend_info()
    assert isinstance(info, dict)
    for key in ("cpp_available", "cuda_available", "jax_available", "default_backend"):
        assert key in info
    assert info["default_backend"] in ("cpp", "cuda", "jax")


def test_run_pcfmt_api_validation_and_result_contract() -> None:
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    res_v2 = run_pcfmt(mol, method="v2", backend="auto", verbose=0)
    res_t = run_pcfmt(mol, method="v2_t", backend="auto", verbose=0)

    assert isinstance(res_v2, PCFMTResult)
    assert isinstance(res_t, PCFMTResult)
    assert res_v2.converged
    assert res_t.converged
    assert abs(res_v2.energy - res_v2.energy_v2) < 1e-15
    assert abs(res_t.energy - res_t.energy_t) < 1e-15
    assert abs(res_t.de_t) < 1e-15  # exact 0 on 2e H2
    assert res_t.spin_error < 1e-12
    assert res_t.n_ao == mol.nao
    assert res_t.n_elec == (1, 1)

    d = res_t.to_dict()
    assert isinstance(d, dict)
    assert "energy" in d and "state" not in d
    summary = res_t.summary()
    assert "PC-FMT v2_t" in summary
    assert "CONVERGED" in summary

    with pytest.raises(ValueError):
        run_pcfmt(mol, method="invalid_method")
    with pytest.raises(ValueError):
        run_pcfmt(mol, backend="invalid_backend")
    with pytest.raises(TypeError):
        run_pcfmt("not_a_mole")  # type: ignore[arg-type]


def test_cli_info_and_inline_atom_and_xyz(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 1. --info
    rc_info = cli_main(["--info"])
    assert rc_info == 0
    info_out = json.loads(capsys.readouterr().out)
    assert "default_backend" in info_out

    # 2. Inline --atom with --json & --output
    out_json = tmp_path / "h2_out.json"
    rc_atom = cli_main([
        "--atom", "H 0 0 0; H 0 0 0.74",
        "--basis", "sto-3g",
        "--method", "v2_t",
        "--backend", "auto",
        "--json",
        "--output", str(out_json),
    ])
    assert rc_atom == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    file_payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert stdout_payload["converged"] is True
    assert abs(stdout_payload["energy"] - file_payload["energy"]) < 1e-15
    assert abs(stdout_payload["s2"]) < 1e-12

    # 3. XYZ file input
    xyz_path = tmp_path / "h2.xyz"
    xyz_path.write_text("2\nH2 equilibrium\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n", encoding="utf-8")
    rc_xyz = cli_main(["--xyz", str(xyz_path), "--basis", "sto-3g", "--method", "v2", "--json"])
    assert rc_xyz == 0
    xyz_payload = json.loads(capsys.readouterr().out)
    assert abs(xyz_payload["energy_v2"] - stdout_payload["energy_v2"]) < 1e-12


def test_cli_entry_point_subprocess() -> None:
    """Verify `python -m pcfmt.cli --info` executes cleanly in a fresh process."""
    proc = subprocess.run(
        [sys.executable, "-m", "pcfmt.cli", "--info"],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(proc.stdout)
    assert data["default_backend"] in ("cpp", "cuda", "jax")
