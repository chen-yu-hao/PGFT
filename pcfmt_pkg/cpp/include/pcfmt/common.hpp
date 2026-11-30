#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <cblas.h>
#include <omp.h>

namespace pcfmt {

constexpr double INV_SQRT2 = 0.70710678118654752440084436210485;
constexpr double SQRT2     = 1.41421356237309504880168872420970;
constexpr double SQRT3     = 1.73205080756887729352744634150587;
constexpr double INV_SQRT3 = 0.57735026918962576450914878050196;
constexpr double SQRT6     = 2.44948974278317809819728407470589;
constexpr double INV_SQRT6 = 0.40824829046386301636621401245098;
constexpr double INV_SQRT12 = 0.28867513459481288225457439025098;
constexpr double SQRT1_5   = 1.22474487139158904909864203735295;
constexpr double SQRT3_2   = 0.86602540378443864676372317075294;

// --- Threading Control (Guarantees 0.00e+00 bitwise determinism across 1..N OpenMP threads) ---
void set_num_threads(int n);
int get_num_threads();
int get_max_threads();
void force_single_thread_blas();

// --- Deterministic Fixed-Tile Row-Major CBLAS Wrappers ---
// Splits output along fixed deterministic tiles (independent of thread count)
// and executes single-threaded cblas_dgemm/dgemv inside each tile so 1-thread
// and 8-thread outputs match to 0.00e+00 Ha!
void det_dgemm(
    CBLAS_TRANSPOSE transA,
    CBLAS_TRANSPOSE transB,
    int M, int N, int K,
    double alpha,
    const double* A, int lda,
    const double* B, int ldb,
    double beta,
    double* C, int ldc
);

void det_dgemv(
    CBLAS_TRANSPOSE transA,
    int M, int N,
    double alpha,
    const double* A, int lda,
    const double* x, int incx,
    double beta,
    double* y, int incy
);

// --- LAPACK Row-Major Wrappers (exact FP64) ---
// Solves A * X = B in-place (overwrites B_inout with X); A is n x n row-major, B is n x nrhs row-major.
void lapack_dgesv(int n, int nrhs, const double* A_in, double* B_inout);

// Computes A^{-1} for n x n row-major matrix A_in -> A_inv_out.
void lapack_dinv(int n, const double* A_in, double* A_inv_out);

// Symmetric eigendecomposition of n x n row-major A_in (symmetrized).
// evals_out (n) ascending; evecs_out (n x n row-major, column j is eigenvector j!).
void lapack_dsyevd(int n, const double* A_in, double* evals_out, double* evecs_out);

// --- Exact Forward-Mode Dual Number for Exact Analytical HVP (ZERO finite differences!) ---
struct Dual {
    double v;
    double d;

    constexpr Dual() noexcept : v(0.0), d(0.0) {}
    constexpr Dual(double val) noexcept : v(val), d(0.0) {}
    constexpr Dual(double val, double dot) noexcept : v(val), d(dot) {}

    constexpr Dual operator+() const noexcept { return *this; }
    constexpr Dual operator-() const noexcept { return {-v, -d}; }

    constexpr Dual& operator+=(const Dual& o) noexcept { v += o.v; d += o.d; return *this; }
    constexpr Dual& operator-=(const Dual& o) noexcept { v -= o.v; d -= o.d; return *this; }
    constexpr Dual& operator*=(const Dual& o) noexcept {
        double nv = v * o.v;
        d = d * o.v + v * o.d;
        v = nv;
        return *this;
    }
    constexpr Dual& operator/=(const Dual& o) noexcept {
        double inv = 1.0 / o.v;
        double nv = v * inv;
        d = (d - nv * o.d) * inv;
        v = nv;
        return *this;
    }
};

inline constexpr Dual operator+(const Dual& a, const Dual& b) noexcept { return {a.v + b.v, a.d + b.d}; }
inline constexpr Dual operator+(double a, const Dual& b) noexcept { return {a + b.v, b.d}; }
inline constexpr Dual operator+(const Dual& a, double b) noexcept { return {a.v + b, a.d}; }

inline constexpr Dual operator-(const Dual& a, const Dual& b) noexcept { return {a.v - b.v, a.d - b.d}; }
inline constexpr Dual operator-(double a, const Dual& b) noexcept { return {a - b.v, -b.d}; }
inline constexpr Dual operator-(const Dual& a, double b) noexcept { return {a.v - b, a.d}; }

inline constexpr Dual operator*(const Dual& a, const Dual& b) noexcept { return {a.v * b.v, a.d * b.v + a.v * b.d}; }
inline constexpr Dual operator*(double a, const Dual& b) noexcept { return {a * b.v, a * b.d}; }
inline constexpr Dual operator*(const Dual& a, double b) noexcept { return {a.v * b, a.d * b}; }

inline constexpr Dual operator/(const Dual& a, const Dual& b) noexcept {
    double inv = 1.0 / b.v;
    double q = a.v * inv;
    return {q, (a.d - q * b.d) * inv};
}
inline constexpr Dual operator/(double a, const Dual& b) noexcept {
    double inv = 1.0 / b.v;
    double q = a * inv;
    return {q, -q * b.d * inv};
}
inline constexpr Dual operator/(const Dual& a, double b) noexcept {
    double inv = 1.0 / b;
    return {a.v * inv, a.d * inv};
}

inline double val_of(double x) noexcept { return x; }
inline double val_of(const Dual& x) noexcept { return x.v; }

inline double dual_sin(double x) noexcept { return std::sin(x); }
inline Dual dual_sin(const Dual& x) noexcept { return {std::sin(x.v), std::cos(x.v) * x.d}; }

inline double dual_cos(double x) noexcept { return std::cos(x); }
inline Dual dual_cos(const Dual& x) noexcept { return {std::cos(x.v), -std::sin(x.v) * x.d}; }

inline double dual_max0(double x) noexcept { return x > 0.0 ? x : 0.0; }
inline Dual dual_max0(const Dual& x) noexcept { return x.v > 0.0 ? x : Dual(0.0, 0.0); }

inline double dual_abs_diff(double a, double b) noexcept { return std::abs(a - b); }
inline double dual_abs_diff(const Dual& a, const Dual& b) noexcept {
    return std::max(std::abs(a.v - b.v), std::abs(a.d - b.d));
}

}  // namespace pcfmt
