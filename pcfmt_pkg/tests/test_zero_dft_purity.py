"""Permanent AST-based zero-DFT / zero-libxc / zero-grid / standalone purity guard.

Verifies across every Python source file in ``src/pcfmt/`` and ``examples/`` (and
any C++/CUDA sources in ``cpp/`` if present) that:
  1. Zero DFT, libxc, xcfun, real-space quadrature grid, or KS-DFT modules are imported.
  2. Zero external-repository modules (``pgft``, ``theory_proposal``, legacy
     ``pcfmt_core`` / ``pcfmt_solver`` / ``pcfmt_v2_engine`` / ``pcfmt_v2_triples``)
     are imported — guaranteeing ``pcfmt_pkg`` is 100% standalone.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Iterable, List, Tuple


PKG_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PKG_ROOT / "src" / "pcfmt"
EXAMPLES_DIR = PKG_ROOT / "examples"
CPP_DIR = PKG_ROOT / "cpp"

FORBIDDEN_DFT_MODULES = {
    "dft",
    "libxc",
    "xcfun",
    "numint",
    "gen_grid",
    "grids",
    "rks",
    "uks",
    "roks",
    "gks",
    "pyscf.dft",
    "pyscf.dft.libxc",
    "pyscf.dft.xcfun",
    "pyscf.dft.numint",
    "pyscf.dft.gen_grid",
    "pyscf.dft.rks",
    "pyscf.dft.uks",
    "pyscf.dft.roks",
}

FORBIDDEN_DFT_SUBMODULES = {
    "dft",
    "libxc",
    "xcfun",
    "numint",
    "gen_grid",
    "grids",
    "rks",
    "uks",
    "roks",
    "gks",
}

FORBIDDEN_EXTERNAL_REPO_MODULES = {
    "pgft",
    "theory_proposal",
    "pcfmt_core",
    "pcfmt_solver",
    "pcfmt_v2_engine",
    "pcfmt_v2_triples",
    "benchmark_suite",
    "eval_harness",
}


def _iter_python_files(directories: Iterable[Path]) -> List[Path]:
    files: List[Path] = []
    for d in directories:
        if d.is_dir():
            files.extend(sorted(p for p in d.rglob("*.py") if "__pycache__" not in p.parts))
    return files


def _collect_ast_imports(py_file: Path) -> List[Tuple[int, str]]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    found: List[Tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            found.append((node.lineno, mod))
            for alias in node.names:
                if mod:
                    found.append((node.lineno, f"{mod}.{alias.name}"))
                else:
                    found.append((node.lineno, alias.name))
        elif isinstance(node, ast.Call):
            # Also catch dynamic importlib.import_module("pyscf.dft") / __import__("libxc")
            fn_name = ""
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            if fn_name in ("__import__", "import_module") and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    found.append((node.lineno, arg0.value))
    return found


def test_zero_dft_libxc_grid_imports_in_package() -> None:
    """AST guard: zero DFT / libxc / xcfun / real-space grid imports in src/pcfmt & examples."""
    py_files = _iter_python_files([SRC_DIR, EXAMPLES_DIR])
    assert len(py_files) >= 7, f"Expected full pcfmt package files under {SRC_DIR}, found {len(py_files)}."

    violations: List[str] = []
    for py_file in py_files:
        for lineno, mod in _collect_ast_imports(py_file):
            if not mod:
                continue
            parts = mod.split(".")
            if mod in FORBIDDEN_DFT_MODULES or any(part in FORBIDDEN_DFT_SUBMODULES for part in parts):
                violations.append(f"{py_file.relative_to(PKG_ROOT)}:{lineno}: forbidden DFT/grid import '{mod}'")

    assert not violations, "Zero-DFT purity violation(s) detected:\n" + "\n".join(violations)


def test_standalone_no_external_repo_imports() -> None:
    """AST guard: pcfmt_pkg must be 100% standalone (zero pgft / theory_proposal imports)."""
    py_files = _iter_python_files([SRC_DIR, EXAMPLES_DIR])
    violations: List[str] = []
    for py_file in py_files:
        for lineno, mod in _collect_ast_imports(py_file):
            if not mod:
                continue
            top = mod.split(".")[0]
            if top in FORBIDDEN_EXTERNAL_REPO_MODULES or mod in FORBIDDEN_EXTERNAL_REPO_MODULES:
                violations.append(f"{py_file.relative_to(PKG_ROOT)}:{lineno}: forbidden external import '{mod}'")

    assert not violations, "Standalone package boundary violation(s) detected:\n" + "\n".join(violations)


def test_cpp_sources_zero_dft_includes() -> None:
    """Scan C++20/CUDA headers & sources (when present) for forbidden libxc/xcfun/dft includes."""
    if not CPP_DIR.is_dir():
        return
    inc_re = re.compile(r'^\s*#\s*include\s*[<"]([^">]+)[">]', re.MULTILINE)
    forbidden_tokens = ("xc.h", "libxc", "xcfun", "dft", "numint")
    violations: List[str] = []
    for ext in ("*.hpp", "*.h", "*.cpp", "*.cu", "*.cuh"):
        for path in sorted(CPP_DIR.rglob(ext)):
            if "build" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for match in inc_re.finditer(text):
                header = match.group(1).lower()
                if any(tok in header for tok in forbidden_tokens):
                    violations.append(f"{path.relative_to(PKG_ROOT)}: forbidden include <{match.group(1)}>")

    assert not violations, "C++ zero-DFT purity violation(s):\n" + "\n".join(violations)
