"""Custom CMake-backed setuptools build for PC-FMT v2 (_pcfmt_cpp).

Supports:
  - `pip install .` (isolated build, automatically builds cpp/ via CMake + pybind11)
  - `pip install -e . --no-build-isolation` (editable developer build)
  - `PCFMT_ENABLE_CUDA=AUTO|ON|OFF` (default: AUTO)
  - `PCFMT_BUILD_TESTS=ON|OFF` (default: OFF during pip install)
  - `PCFMT_SKIP_CPP=1` (force pure-Python/JAX reference install)
  - `PCFMT_REQUIRE_CPP=1` (fail install if C++ extension cannot be built)
  - Graceful fallback to the bundled JAX FP64 reference backend if CMake, a C++20
    compiler, or pybind11 is unavailable on the target machine.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


ROOT_DIR = Path(__file__).resolve().parent
CPP_DIR = ROOT_DIR / "cpp"


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _find_cmake() -> str | None:
    try:
        import cmake  # type: ignore

        cand = Path(cmake.CMAKE_BIN_DIR) / "cmake"
        if cand.is_file():
            return str(cand)
    except Exception:
        pass
    return shutil.which("cmake")


class CMakeExtension(Extension):
    def __init__(self, name: str, sourcedir: str = "cpp") -> None:
        super().__init__(name, sources=[])
        self.sourcedir = str((ROOT_DIR / sourcedir).resolve())


class CMakeBuild(build_ext):
    def run(self) -> None:
        if _env_truthy("PCFMT_SKIP_CPP"):
            warnings.warn(
                "PCFMT_SKIP_CPP is set; skipping _pcfmt_cpp native extension build. "
                "Using bundled JAX FP64 reference backend.",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        if not (CPP_DIR / "CMakeLists.txt").is_file():
            msg = f"C++ backend source not found at {CPP_DIR / 'CMakeLists.txt'}."
            if _env_truthy("PCFMT_REQUIRE_CPP"):
                raise RuntimeError(msg)
            warnings.warn(
                f"{msg} Installing pure-Python package with bundled JAX FP64 reference backend.",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        cmake_exe = _find_cmake()
        if cmake_exe is None:
            msg = "CMake executable not found in PATH."
            if _env_truthy("PCFMT_REQUIRE_CPP"):
                raise RuntimeError(msg)
            warnings.warn(
                f"{msg} Skipping _pcfmt_cpp native build; falling back to bundled JAX FP64 backend.",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        try:
            import pybind11  # noqa: F401
        except ImportError as exc:
            msg = f"pybind11 is required to compile _pcfmt_cpp ({exc})."
            if _env_truthy("PCFMT_REQUIRE_CPP"):
                raise RuntimeError(msg) from exc
            warnings.warn(
                f"{msg} Skipping _pcfmt_cpp native build; falling back to bundled JAX FP64 backend.",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        try:
            super().run()
        except Exception as exc:
            if _env_truthy("PCFMT_REQUIRE_CPP"):
                raise
            warnings.warn(
                f"Failed to compile optional C++20 extension _pcfmt_cpp ({exc}). "
                "Falling back to bundled JAX FP64 reference backend. "
                "Set PCFMT_REQUIRE_CPP=1 to treat C++ build errors as fatal.",
                RuntimeWarning,
                stacklevel=2,
            )

    def build_extension(self, ext: CMakeExtension) -> None:
        import pybind11

        ext_fullpath = Path(self.get_ext_fullpath(ext.name)).resolve()
        extdir = ext_fullpath.parent
        extdir.mkdir(parents=True, exist_ok=True)

        build_temp = Path(self.build_temp).resolve() / ext.name.replace(".", "_")
        build_temp.mkdir(parents=True, exist_ok=True)

        cfg = "Debug" if self.debug else os.environ.get("PCFMT_BUILD_TYPE", "Release")
        enable_cuda = os.environ.get("PCFMT_ENABLE_CUDA", "AUTO").strip().upper()
        if enable_cuda not in ("AUTO", "ON", "OFF"):
            raise ValueError(
                f"Invalid PCFMT_ENABLE_CUDA={enable_cuda!r}; expected AUTO, ON, or OFF."
            )
        build_tests = os.environ.get("PCFMT_BUILD_TESTS", "OFF").strip().upper()

        cmake_args = [
            f"-DCMAKE_BUILD_TYPE={cfg}",
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extdir}",
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY_{cfg.upper()}={extdir}",
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-DPYTHON_EXECUTABLE={sys.executable}",
            f"-Dpybind11_DIR={pybind11.get_cmake_dir()}",
            f"-DPCFMT_ENABLE_CUDA={enable_cuda}",
            f"-DPCFMT_BUILD_TESTS={build_tests}",
            f"-DPCFMT_BUILD_PYTHON=ON",
        ]

        extra_cmake_args = os.environ.get("PCFMT_CMAKE_ARGS", "").strip()
        if extra_cmake_args:
            cmake_args.extend(extra_cmake_args.split())

        n_jobs = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") or str(max(1, os.cpu_count() or 2))
        build_args = ["--config", cfg, "--parallel", n_jobs]

        cmake_exe = _find_cmake() or "cmake"
        subprocess.run(
            [cmake_exe, "-S", ext.sourcedir, "-B", str(build_temp), *cmake_args],
            check=True,
        )
        subprocess.run(
            [cmake_exe, "--build", str(build_temp), *build_args],
            check=True,
        )

        # Ensure the compiled shared module is present inside extdir (and in-place src/pcfmt for editable installs)
        built_candidates = list(extdir.glob("_pcfmt_cpp*.so")) + list(extdir.glob("_pcfmt_cpp*.pyd"))
        if not built_candidates:
            for cand in list(build_temp.rglob("_pcfmt_cpp*.so")) + list(build_temp.rglob("_pcfmt_cpp*.pyd")):
                shutil.copy2(cand, extdir / cand.name)
                built_candidates.append(extdir / cand.name)

        if not built_candidates:
            raise RuntimeError(
                f"CMake build succeeded but no _pcfmt_cpp shared library was produced in {extdir} or {build_temp}."
            )

        if self.inplace:
            src_pkg = ROOT_DIR / "src" / "pcfmt"
            src_pkg.mkdir(parents=True, exist_ok=True)
            for lib in built_candidates:
                dst = src_pkg / lib.name
                if lib.resolve() != dst.resolve():
                    shutil.copy2(lib, dst)


ext_modules = []
if not _env_truthy("PCFMT_SKIP_CPP") and (CPP_DIR / "CMakeLists.txt").is_file():
    ext_modules.append(CMakeExtension("pcfmt._pcfmt_cpp", sourcedir="cpp"))

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": CMakeBuild},
    exclude_package_data={"pcfmt": ["*.so", "*.pyd", "*.dylib"]},
)
