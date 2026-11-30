#include "pcfmt/common.hpp"
#include "pcfmt/cuda_backend.hpp"

#include <cstring>

#ifdef PCFMT_HAS_OPENBLAS_SET_THREADS
extern "C" void openblas_set_num_threads(int num_threads);
#endif

extern "C" {
void dgesv_(const int* n, const int* nrhs, double* a, const int* lda,
            int* ipiv, double* b, const int* ldb, int* info);
void dgetrf_(const int* m, const int* n, double* a, const int* lda,
             int* ipiv, int* info);
void dgetri_(const int* n, double* a, const int* lda, const int* ipiv,
             double* work, const int* lwork, int* info);
void dsyevd_(const char* jobz, const char* uplo, const int* n, double* a,
             const int* lda, double* w, double* work, const int* lwork,
             int* iwork, const int* liwork, int* info);
}

namespace pcfmt {

namespace {
std::atomic<int> g_num_threads{0};
}

void force_single_thread_blas() {
#ifdef PCFMT_HAS_OPENBLAS_SET_THREADS
    openblas_set_num_threads(1);
#endif
}

int get_max_threads() {
    int m = omp_get_max_threads();
    return m > 0 ? m : 1;
}

int get_num_threads() {
    int n = g_num_threads.load(std::memory_order_relaxed);
    if (n <= 0) {
        n = get_max_threads();
        g_num_threads.store(n, std::memory_order_relaxed);
    }
    return n;
}

void set_num_threads(int n) {
    if (n <= 0) {
        n = get_max_threads();
    }
    g_num_threads.store(n, std::memory_order_relaxed);
    omp_set_num_threads(n);
    force_single_thread_blas();
}

void det_dgemm(
    CBLAS_TRANSPOSE transA,
    CBLAS_TRANSPOSE transB,
    int M, int N, int K,
    double alpha,
    const double* A, int lda,
    const double* B, int ldb,
    double beta,
    double* C, int ldc
) {
    if (M <= 0 || N <= 0) return;
    force_single_thread_blas();

    if (K == 0 || alpha == 0.0) {
        if (beta == 0.0) {
            for (int i = 0; i < M; ++i) {
                std::memset(C + static_cast<size_t>(i) * ldc, 0, sizeof(double) * N);
            }
        } else if (beta != 1.0) {
            for (int i = 0; i < M; ++i) {
                double* row = C + static_cast<size_t>(i) * ldc;
                for (int j = 0; j < N; ++j) row[j] *= beta;
            }
        }
        return;
    }

    const int nthreads = get_num_threads();
    const bool in_parallel = omp_in_parallel() != 0;

    // Small problem or already inside an OpenMP parallel region: execute directly
    // with fixed single-threaded CBLAS call.
    if (in_parallel || (static_cast<int64_t>(M) * N * K < 32768)) {
        cblas_dgemm(CblasRowMajor, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }

    // Tile deterministically along M (or N if M is tiny) using FIXED tile size
    // completely independent of nthreads -> guarantees 0.00e+00 bitwise determinism!
    if (M >= N || M >= 32) {
        constexpr int TILE_M = 16;
        const int n_tiles = (M + TILE_M - 1) / TILE_M;
        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int t = 0; t < n_tiles; ++t) {
            const int i0 = t * TILE_M;
            const int bm = std::min(TILE_M, M - i0);
            const double* A_sub = (transA == CblasNoTrans)
                ? (A + static_cast<size_t>(i0) * lda)
                : (A + i0);
            double* C_sub = C + static_cast<size_t>(i0) * ldc;
            cblas_dgemm(CblasRowMajor, transA, transB, bm, N, K,
                        alpha, A_sub, lda, B, ldb, beta, C_sub, ldc);
        }
    } else {
        constexpr int TILE_N = 16;
        const int n_tiles = (N + TILE_N - 1) / TILE_N;
        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int t = 0; t < n_tiles; ++t) {
            const int j0 = t * TILE_N;
            const int bn = std::min(TILE_N, N - j0);
            const double* B_sub = (transB == CblasNoTrans)
                ? (B + j0)
                : (B + static_cast<size_t>(j0) * ldb);
            double* C_sub = C + j0;
            cblas_dgemm(CblasRowMajor, transA, transB, M, bn, K,
                        alpha, A, lda, B_sub, ldb, beta, C_sub, ldc);
        }
    }
}

void det_dgemv(
    CBLAS_TRANSPOSE transA,
    int M, int N,
    double alpha,
    const double* A, int lda,
    const double* x, int incx,
    double beta,
    double* y, int incy
) {
    if (M <= 0 || N <= 0) return;
    force_single_thread_blas();
    const int out_len = (transA == CblasNoTrans) ? M : N;
    const int nthreads = get_num_threads();
    if (omp_in_parallel() || static_cast<int64_t>(M) * N < 32768 || out_len < 32) {
        cblas_dgemv(CblasRowMajor, transA, M, N, alpha, A, lda, x, incx, beta, y, incy);
        return;
    }
    constexpr int TILE = 16;
    const int n_tiles = (out_len + TILE - 1) / TILE;
    if (transA == CblasNoTrans) {
        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int t = 0; t < n_tiles; ++t) {
            const int i0 = t * TILE;
            const int bm = std::min(TILE, M - i0);
            cblas_dgemv(CblasRowMajor, CblasNoTrans, bm, N, alpha,
                        A + static_cast<size_t>(i0) * lda, lda,
                        x, incx, beta, y + static_cast<size_t>(i0) * incy, incy);
        }
    } else {
        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int t = 0; t < n_tiles; ++t) {
            const int j0 = t * TILE;
            const int bn = std::min(TILE, N - j0);
            cblas_dgemv(CblasRowMajor, CblasTrans, M, bn, alpha,
                        A + j0, lda, x, incx, beta,
                        y + static_cast<size_t>(j0) * incy, incy);
        }
    }
}

void lapack_dgesv(int n, int nrhs, const double* A_in, double* B_inout) {
    if (n <= 0 || nrhs <= 0) return;
    force_single_thread_blas();
    // Convert row-major A (n x n) and B (n x nrhs) to column-major for Fortran dgesv_
    std::vector<double> Ac(static_cast<size_t>(n) * n);
    std::vector<double> Bc(static_cast<size_t>(n) * nrhs);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) Ac[static_cast<size_t>(j) * n + i] = A_in[static_cast<size_t>(i) * n + j];
        for (int j = 0; j < nrhs; ++j) Bc[static_cast<size_t>(j) * n + i] = B_inout[static_cast<size_t>(i) * nrhs + j];
    }
    std::vector<int> ipiv(n);
    int info = 0;
    dgesv_(&n, &nrhs, Ac.data(), &n, ipiv.data(), Bc.data(), &n, &info);
    if (info != 0) {
        throw std::runtime_error("lapack_dgesv failed with info=" + std::to_string(info));
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < nrhs; ++j) {
            B_inout[static_cast<size_t>(i) * nrhs + j] = Bc[static_cast<size_t>(j) * n + i];
        }
    }
}

void lapack_dinv(int n, const double* A_in, double* A_inv_out) {
    if (n <= 0) return;
    force_single_thread_blas();
    std::vector<double> Ac(static_cast<size_t>(n) * n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            Ac[static_cast<size_t>(j) * n + i] = A_in[static_cast<size_t>(i) * n + j];
        }
    }
    std::vector<int> ipiv(n);
    int info = 0;
    dgetrf_(&n, &n, Ac.data(), &n, ipiv.data(), &info);
    if (info != 0) {
        throw std::runtime_error("lapack_dgetrf failed with info=" + std::to_string(info));
    }
    int lwork = -1;
    double wkopt = 0.0;
    dgetri_(&n, Ac.data(), &n, ipiv.data(), &wkopt, &lwork, &info);
    lwork = std::max(1, static_cast<int>(wkopt));
    std::vector<double> work(lwork);
    dgetri_(&n, Ac.data(), &n, ipiv.data(), work.data(), &lwork, &info);
    if (info != 0) {
        throw std::runtime_error("lapack_dgetri failed with info=" + std::to_string(info));
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            A_inv_out[static_cast<size_t>(i) * n + j] = Ac[static_cast<size_t>(j) * n + i];
        }
    }
}

void lapack_dsyevd(int n, const double* A_in, double* evals_out, double* evecs_out) {
    if (n <= 0) return;
    if (n == 1) {
        evals_out[0] = A_in[0];
        evecs_out[0] = 1.0;
        return;
    }
    force_single_thread_blas();
    std::vector<double> Ac(static_cast<size_t>(n) * n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double sym = 0.5 * (A_in[static_cast<size_t>(i) * n + j] + A_in[static_cast<size_t>(j) * n + i]);
            Ac[static_cast<size_t>(j) * n + i] = sym;
        }
    }
    char jobz = 'V';
    char uplo = 'U';
    int info = 0;
    int lwork = -1, liwork = -1;
    double wkopt = 0.0;
    int iwkopt = 0;
    dsyevd_(&jobz, &uplo, &n, Ac.data(), &n, evals_out, &wkopt, &lwork, &iwkopt, &liwork, &info);
    lwork = std::max(1, static_cast<int>(wkopt));
    liwork = std::max(1, iwkopt);
    std::vector<double> work(lwork);
    std::vector<int> iwork(liwork);
    dsyevd_(&jobz, &uplo, &n, Ac.data(), &n, evals_out, work.data(), &lwork, iwork.data(), &liwork, &info);
    if (info != 0) {
        throw std::runtime_error("lapack_dsyevd failed with info=" + std::to_string(info));
    }
    // Convert column-major eigenvectors (column j is Ac[j*n + i]) to row-major (row i, col j)
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            evecs_out[static_cast<size_t>(i) * n + j] = Ac[static_cast<size_t>(j) * n + i];
        }
    }
}

#ifndef PCFMT_HAS_CUDA
bool cuda_is_available() { return false; }
std::string cuda_device_name() { return ""; }
CudaDeviceInfo get_cuda_device_info() { return CudaDeviceInfo{}; }

Layer3CudaContext::Layer3CudaContext(int, int, const double*, int, int, const double*, int) {}
Layer3CudaContext::~Layer3CudaContext() = default;
void Layer3CudaContext::gemm_vvvv_plus(const double*, double*) {
    throw std::runtime_error("CUDA backend not compiled");
}
void Layer3CudaContext::gemm_vvvv_minus(const double*, double*) {
    throw std::runtime_error("CUDA backend not compiled");
}
void Layer3CudaContext::gemm_fp64(bool, bool, int, int, int, double, const double*, const double*, double, double*) {
    throw std::runtime_error("CUDA backend not compiled");
}

TriplesCudaContext::TriplesCudaContext(int, int, int, const double*, const double*) {}
TriplesCudaContext::~TriplesCudaContext() = default;
void TriplesCudaContext::compute_PH_diff(int, int, const double*, const double*, double*) {
    throw std::runtime_error("CUDA backend not compiled");
}
#endif

}  // namespace pcfmt
