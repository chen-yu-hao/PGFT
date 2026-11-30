# `pcfmt`: Pair-Canonical Fermionic Hypermatching Theory (`PC-FMT v2` & Intruder-Free `PC-FMT(T)`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![C++20 / OpenMP / CUDA](https://img.shields.io/badge/backend-C%2B%2B20%20%7C%20OpenMP%20%7C%20CUDA%20FP64-green.svg)](cpp/)

**`pcfmt`** is a standalone, open-source Python/C++20 quantum chemistry package implementing **Pair-Canonical Fermionic Hypermatching Theory (`PC-FMT v2`)** and **Intruder-Free Hypermatching-Renormalized Connected Triples (`PC-FMT(T)`)** (`v1.4 FINAL FROZEN`).

### Key First-Principles Guarantees
- **Zero DFT, Zero `libxc`/`xcfun`, Zero Real-Space Grids** — permanently enforced by an AST-based purity guard (`tests/test_zero_dft_purity.py`).
- **Zero Active-Space Picking & Zero Empirical Fitting Parameters** — fully automatic, fragment-additive orbital partitioning (`[C | G | O | U | E]`) with deterministic fixed-seed localization and the $C^\infty$-smooth, strictly $SO(3)$-invariant Exchange-Squared Virtual Gauge (`EX2-V` / `EX2-O`).
- **Exact Physical Limits & Invariants**:
  - Exact 1-electron and 2-electron FCI (`0.000 mHa`, $\Delta E_{(T)} \equiv 0$).
  - Exact spin purity ($\max|\langle \hat{S}^2 \rangle - S(S+1)| \le 2.1 \times 10^{-14}$) across closed-shell, stretched-bond multireference, and open-shell doublet/triplet/quartet states.
  - Strict size consistency ($< 1.5 \times 10^{-6}\ \mu\text{Ha}$ across closed-shell, open-shell, and degenerate-atom dimers at $100\text{ \AA}$).
  - Variational protection against sub-FCI collapse (`0 / 164` sub-FCI violations for `PC-FMT v2` across all exact-FCI benchmarks).
- **Deterministic Avoided-Crossing Basin Selection (`localization.py`)**:
  - Fixed-seed deterministic Boys/ER localization + symmetry-broken `canon_rev_sb` start + Pass-1 Cayley re-centering resolves multi-thread BLAS localization sensitivity at `BeH2/6-31G z = 3.00 bohr`, reproducing the lower adiabatic basin (`E_v2 = -15.631545 Ha`, `+6.135 mHa` above singlet FCI; `E_v2(T) = -15.631635 Ha`, `+6.045 mHa`) identically across `OMP_NUM_THREADS = 1, 4, 8` and yielding full 11-point `BeH2/6-31G` **`NPE = 7.519 mHa` (`v2`) / `7.562 mHa` (`v2(T)`)** with `0/11` sub-FCI violations (beating `RCCSD(T)` `NPE = 9.45 mHa`).
- **High-Performance Matrix-Free $\mathcal{O}(N^6)$ Compute / $\mathcal{O}(N^4)$ Memory Backend**:
  - Native **C++20 + OpenMP + OpenBLAS** kernel (`_pcfmt_cpp`) with hand-coded exact analytical reverse-mode adjoints, **`0.00e+00 Ha`** bitwise OpenMP thread determinism (verified across `1, 2, 4, 8` threads), and **`<= 8.01e-14 Ha`** parity against the bundled frozen `v1.4` JAX FP64 oracle across 10 diverse systems (`H2` through `48 AO C2H4`).
  - Optional **CUDA / cuBLAS FP64** acceleration (`PCFMT_ENABLE_CUDA=AUTO|ON|OFF`), verified with `20/20` CTest PASS and `<= 5.55e-17 Ha` CPU-vs-CUDA parity across 6 molecules (`13–58 AO`) on NVIDIA Tesla T4 (`sm_75`, CUDA `13.0.88`).
  - Seamless graceful fallback to the bundled FP64 JAX reference backend (`pip install "pcfmt[jax]"`) if a C++ compiler is unavailable.

---

## Installation

### Standard Install (Builds C++20/OpenMP + Optional CUDA Automatically)

Requirements: Python `>= 3.10`, a C++20 compiler (`g++ >= 11` or `clang++ >= 14`), `cmake >= 3.20`, OpenBLAS/LAPACK, and PySCF.

```bash
cd pcfmt_pkg
pip install .
```

For editable developer installation (including JAX reference & pytest):

```bash
pip install -e ".[dev]" --no-build-isolation
```

### Build Environment Options

| Environment Variable | Default | Description |
| :--- | :---: | :--- |
| `PCFMT_ENABLE_CUDA` | `AUTO` | `AUTO` (build CUDA FP64 if `nvcc` + `cuBLAS` found), `ON`, or `OFF` |
| `PCFMT_BUILD_TESTS` | `OFF` | Set `ON` to also compile standalone CTest binary `test_pcfmt_cpp` |
| `PCFMT_SKIP_CPP` | `0` | Set `1` to skip native C++ compilation and use bundled JAX FP64 backend |
| `PCFMT_REQUIRE_CPP` | `0` | Set `1` to treat missing CMake/C++ compiler as a fatal install error |

Standalone CTest build for the C++20/CUDA core:

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DPCFMT_ENABLE_CUDA=AUTO -DPCFMT_BUILD_TESTS=ON
cmake --build cpp/build --parallel
ctest --test-dir cpp/build --output-on-failure
```

---

## Quickstart

### Python API (PySCF-Native)

```python
from pyscf import gto
from pcfmt import run_pcfmt, backend_info

print(backend_info())

mol = gto.M(atom="N 0 0 0; N 0 0 1.80", basis="cc-pvdz", verbose=0)
res = run_pcfmt(mol, method="v2_t", backend="auto", n_threads=4, verbose=1)
print(res.summary())
```

`run_pcfmt(mol, method="v2_t"|"v2", backend="auto"|"cpp"|"cuda"|"jax", n_threads=None, verbose=0)` returns a typed `PCFMTResult` dataclass with `.energy`, `.energy_v2`, `.energy_t`, `.e_spin`, `.de_dyn`, `.de_t`, `.s2`, `.converged`, `.gnorm_l12`, `.gnorm_l3`, `.n_dyn`, `.backend`, `.time_s`, `.to_dict()`, and `.summary()`.

### Command-Line Interface (`pcfmt-run`)

```bash
# Inspect active backends (C++20/OpenMP, CUDA FP64, JAX FP64)
pcfmt-run --info

# Run stretched H2O with PC-FMT v2(T)
pcfmt-run --atom "O 0 0 0; H 0 1.58 1.22; H 0 -1.58 1.22" --basis 6-31g --method v2_t --threads 4

# Run from an XYZ file and save structured JSON output
pcfmt-run --xyz molecule.xyz --basis cc-pvdz --method v2_t --output result.json
```

---

## Performance & >100 AO Scaling Benchmarks

All performance numbers below are verbatim from [`benchmarks/cpp_cuda_perf_results.json`](benchmarks/cpp_cuda_perf_results.json), measured on a **Google Colab High-RAM CPU VM** (`AMD EPYC 7B12`, 4 physical Zen-2 cores / 8 logical vCPUs, `51.0 GiB` RAM, GCC `13.3`, C++20 + OpenMP `4` threads + OpenBLAS with `OPENBLAS_NUM_THREADS=1`). Memory quantities follow exact IEC binary units (`GiB` = $1024^3$ B, `TiB` = $1024^4$ B, `PiB` = $1024^5$ B) matching `v1_dense_H_gb` and `peak_rss_gb` in the benchmark JSON. Every system (`24–120 AO`) converged in **full multireference (`FULL MR`)** mode with zero active-space truncation (`10/10 converged = True`).

### Full-MR Production Scaling Ladder (`24–120 AO`, `cc-pVDZ`)

| System | $N_{\text{AO}}$ / $N_e$ | Full-MR CSFs ($n_{\text{dyn}}$) | `v1` Dense $H$ (GiB) | C++20 L3 Solve (s) | L3 Iter (ms) | `PC-FMT(T)` (s) | Peak RSS (GiB) | RAM vs `v1` Dense | Speedup vs JAX `v2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `H2O` | 24 / 10 | 18,644 | 2.59 | 1.92 | 26.3 | 0.06 | 0.47 | 5.5× | L3 **14.8×**, `(T)` **46.2×**, RAM **3.2×** |
| `N2` | 28 / 14 | 47,546 | 16.84 | 3.80 | 53.3 | 0.18 | 0.56 | 30.0× | L3 **9.9×**, `(T)` **24.1×**, RAM **3.8×** |
| `C2H4` | 48 / 16 | 219,164 | 357.87 | 14.36 | 210.4 | 2.41 | 1.19 | 300× | L3 **8.6×**, `(T)` **9.8×**, RAM **6.4×** |
| `C2H6` | 58 / 18 | 418,465 | 1,304.69 | 27.80 | 408.2 | 7.37 | 1.77 | 736× | L3 **5.8×**, `(T)` **6.9×**, RAM **6.7×** |
| `C3H4` (allene) | 62 / 22 | 706,982 | 3,723.98 | 57.35 | 811.7 | 14.94 | 2.55 | 1,461× | L3 **2.0×**, RAM **7.2×** *(JAX skipped `(T)`)* |
| `(H2O)3` | 72 / 30 | 1,597,500 | 19,013.93 | 114.25 | 1,497.0 | 61.38 | 5.44 | 3,496× | **Unlocks full MR** *(JAX OOM at 51 GiB)* |
| `C4H6` (butadiene) | 86 / 30 | 2,501,001 | 46,603.43 | 243.95 | 3,564.9 | 125.77 | 7.73 | 6,032× | **Unlocks full MR** *(JAX OOM at 51 GiB)* |
| `(H2O)4` | 96 / 40 | 4,905,050 | 179,257.36 | 327.69 | 4,395.9 | — | 15.66 | 11,450× | **Unlocks full MR** |
| **`C6H6` (benzene)** | **114 / 42** | **8,609,652** | **552,282.54** (`539.3 TiB`) | **1,316.44** | **19,111.7** | — | **31.77** | **17,386×** | **`E_v2 = -231.55629738 Ha`** |
| **`(H2O)5` (pentamer)** | **120 / 50** | **11,902,740** | **1,055,562.64** (`1.007 PiB`) | **989.39** | **13,609.4** | — | **45.18** | **23,365×** | **`E_v2 = -381.24852580 Ha`** |

*(Note: "L3 speedup vs JAX" compares total Layer 3 wall time including setup, init, and solve against `jax_v2_ref.time_l3_s`, e.g. `35.02 s / 2.36 s = 14.8×` on `H2O/cc-pVDZ`; pure C++20 L3 solve time is shown in the "C++20 L3 Solve" column.)*

- **Empirical Power-Law Scaling (`24–120 AO`, 10 systems)**: $n_{\text{dyn}} \sim N_{\text{AO}}^{3.92}$ ($R^2 = 0.991$), Layer 3 per-iteration wall time $\sim N_{\text{AO}}^{3.99}$ ($R^2 = 0.975$), Layer 3 solve time $\sim N_{\text{AO}}^{3.99}$ ($R^2 = 0.975$), total `v2` wall time $\sim N_{\text{AO}}^{2.77}$ ($R^2 = 0.947$), peak RSS $\sim N_{\text{AO}}^{2.81}$ ($R^2 = 0.926$, strictly $\le \mathcal{O}(N^4)$), and `PC-FMT(T)` (`24–86 AO`, 7 systems) $\sim N_{\text{AO}}^{5.93}$ ($R^2 = 0.988$, strictly $\le \mathcal{O}(N^7)$).
- **OpenMP Strong Scaling & Bitwise Determinism (4 physical Zen-2 cores)**: `1 -> 4` thread speedup increases smoothly with problem size (`1.37×` at `48 AO`, `1.79×` at `72 AO`, `2.03×` at `86 AO`, `2.37×` at `114 AO` benzene [`44.24 s -> 18.64 s/iter`, `2.38×` at `8t`]) with **`0.00e+00 Ha`** bitwise energy invariance across `1, 2, 4, 8` threads everywhere.
- **FP64 Parity & CUDA/cuBLAS Verification**:
  - **10-System C++20 vs Frozen `v1.4` JAX Oracle**: max absolute errors `5.68e-14 Ha` (L1+2 energy), `8.01e-14 Ha` (L1+2 grad), `4.18e-14 Ha` (L3 energy), `8.88e-16 Ha` (L3 grad), and `1.27e-15 Ha` (`PC-FMT(T)`), with `19/19` CPU CTest PASS (`5.76 s`).
  - **CUDA/cuBLAS FP64 (`NVIDIA Tesla T4 sm_75`, CUDA `13.0.88`, `15.36 GB` VRAM)**: `0`-warning build, `20/20` CTest PASS, and `6/6` molecules (`H2O/6-31G` through `C2H6/cc-pVDZ`, `443k` CSFs) passing CPU-vs-CUDA parity with `dE_L3 = 0.00e+00 Ha`, `dG_L3 <= 5.55e-17 Ha`, and `dE_T <= 2.78e-17 Ha`. *(Hardware note: datacenter A100/H100/L4 pools on Google Colab returned HTTP `503 Service Unavailable` during benchmarking; Turing T4 with `1:32` FP64 validates exact GPU functional and numerical equivalence, while datacenter `1:2` FP64 A100/H100 GPUs provide `38×–136×` higher FP64 GEMM throughput.)*

---

## Verification & Examples

Run the full test suite (AST zero-DFT purity guard, `UT-v2.1..2.8` algebraic invariants, exact 1e/2e/`<S^2>`/size consistency, `He2`/`H4`/`H2O`/`N2`, deterministic `BeH2/6-31G z=3.00` across threads, C++/CUDA/JAX `<1e-13 Ha` parity, and CLI smoke tests):

```bash
pytest -v tests/
```

Explore the bundled examples:
- `examples/01_quickstart_n2_dissociation.py` — Spin-pure `N2/6-31G` triple-bond breaking vs `2 N(^4S)`.
- `examples/02_he2_dispersion_and_h4.py` — Counterpoise-corrected `He2/aug-cc-pVDZ` dispersion and square-planar `H4/6-31G`.
- `examples/03_benzene_114ao_cpp_benchmark.py` — Large-scale `C6H6/cc-pVDZ` (114 AOs) matrix-free C++20/CUDA benchmark.

---

## Citation

If you use `pcfmt` in published work, please cite:

```bibtex
@article{pcfmt_v2_2026,
  title   = {Pair-Canonical Fermionic Hypermatching Theory: Matrix-Free Multireference Electronic Structure and Intruder-Free Connected Triples Beyond Density Functional Theory},
  author  = {PC-FMT Contributors},
  year    = {2026},
  note    = {Software package \texttt{pcfmt} v2.0.0 (v1.4 FINAL FROZEN specification)}
}
```

## License

MIT License — see [LICENSE](LICENSE).
