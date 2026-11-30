#include "pcfmt/cuda_backend.hpp"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <stdexcept>
#include <string>

namespace pcfmt {

namespace {
inline void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}
inline void check_cublas(cublasStatus_t st, const char* msg) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(msg) + " (cuBLAS status=" + std::to_string(static_cast<int>(st)) + ")");
    }
}
}  // namespace

bool cuda_is_available() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return false;
    return count > 0;
}

std::string cuda_device_name() {
    auto info = get_cuda_device_info();
    return info.device_name;
}

CudaDeviceInfo get_cuda_device_info() {
    CudaDeviceInfo info;
    info.compiled = true;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        info.available = false;
        return info;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        info.available = false;
        return info;
    }
    info.available = true;
    info.device_name = prop.name;
    info.sm_count = prop.multiProcessorCount;
    info.cc_major = prop.major;
    info.cc_minor = prop.minor;
    info.total_mem_mb = prop.totalGlobalMem / (1024ULL * 1024ULL);
    return info;
}

Layer3CudaContext::Layer3CudaContext(
    int n_m0, int n_p0, const double* h_V_plus,
    int n_m1, int n_p1, const double* h_V_minus,
    int n_virt
) : n_m0_(n_m0), n_p0_(n_p0), n_m1_(n_m1), n_p1_(n_p1), n_virt_(n_virt) {
    if (!cuda_is_available()) return;
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) return;
    // Enforce strict IEEE FP64 (zero TF32 / reduced precision)
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    handle_ = reinterpret_cast<void*>(h);

    try {
        if (n_m0_ > 0 && n_p0_ > 0 && h_V_plus != nullptr) {
            size_t szV0 = static_cast<size_t>(n_p0_) * n_p0_ * sizeof(double);
            size_t szX0 = static_cast<size_t>(n_m0_) * n_p0_ * sizeof(double);
            check_cuda(cudaMalloc(&d_V_plus_, szV0), "cudaMalloc d_V_plus");
            check_cuda(cudaMalloc(&d_X0_, szX0), "cudaMalloc d_X0");
            check_cuda(cudaMalloc(&d_Y0_, szX0), "cudaMalloc d_Y0");
            check_cuda(cudaMemcpy(d_V_plus_, h_V_plus, szV0, cudaMemcpyHostToDevice), "cudaMemcpy V_plus");
        }
        if (n_m1_ > 0 && n_p1_ > 0 && h_V_minus != nullptr) {
            size_t szV1 = static_cast<size_t>(n_p1_) * n_p1_ * sizeof(double);
            size_t szX1 = static_cast<size_t>(n_m1_) * n_p1_ * sizeof(double);
            check_cuda(cudaMalloc(&d_V_minus_, szV1), "cudaMalloc d_V_minus");
            check_cuda(cudaMalloc(&d_X1_, szX1), "cudaMalloc d_X1");
            check_cuda(cudaMalloc(&d_Y1_, szX1), "cudaMalloc d_Y1");
            check_cuda(cudaMemcpy(d_V_minus_, h_V_minus, szV1, cudaMemcpyHostToDevice), "cudaMemcpy V_minus");
        }
        ok_ = true;
    } catch (...) {
        ok_ = false;
        if (d_V_plus_) { cudaFree(d_V_plus_); d_V_plus_ = nullptr; }
        if (d_X0_) { cudaFree(d_X0_); d_X0_ = nullptr; }
        if (d_Y0_) { cudaFree(d_Y0_); d_Y0_ = nullptr; }
        if (d_V_minus_) { cudaFree(d_V_minus_); d_V_minus_ = nullptr; }
        if (d_X1_) { cudaFree(d_X1_); d_X1_ = nullptr; }
        if (d_Y1_) { cudaFree(d_Y1_); d_Y1_ = nullptr; }
        cublasDestroy(h);
        handle_ = nullptr;
    }
}

Layer3CudaContext::~Layer3CudaContext() {
    if (d_V_plus_) cudaFree(d_V_plus_);
    if (d_X0_) cudaFree(d_X0_);
    if (d_Y0_) cudaFree(d_Y0_);
    if (d_V_minus_) cudaFree(d_V_minus_);
    if (d_X1_) cudaFree(d_X1_);
    if (d_Y1_) cudaFree(d_Y1_);
    if (handle_) cublasDestroy(reinterpret_cast<cublasHandle_t>(handle_));
}

void Layer3CudaContext::gemm_vvvv_plus(const double* h_X0, double* h_Y0) {
    if (!ok_ || n_m0_ <= 0 || n_p0_ <= 0) return;
    size_t sz = static_cast<size_t>(n_m0_) * n_p0_ * sizeof(double);
    check_cuda(cudaMemcpy(d_X0_, h_X0, sz, cudaMemcpyHostToDevice), "H2D X0");
    // Row-major Y0(m0 x p0) = X0(m0 x p0) * V_plus(p0 x p0)
    // <=> Col-major Y0^T(p0 x m0) = V_plus^T(p0 x p0) * X0^T(p0 x m0)
    // Since V_plus is symmetric, V_plus^T == V_plus!
    double alpha = 1.0, beta = 0.0;
    check_cublas(
        cublasDgemm(
            reinterpret_cast<cublasHandle_t>(handle_),
            CUBLAS_OP_N, CUBLAS_OP_N,
            n_p0_, n_m0_, n_p0_,
            &alpha,
            d_V_plus_, n_p0_,
            d_X0_, n_p0_,
            &beta,
            d_Y0_, n_p0_
        ),
        "cublasDgemm V_plus"
    );
    check_cuda(cudaMemcpy(h_Y0, d_Y0_, sz, cudaMemcpyDeviceToHost), "D2H Y0");
}

void Layer3CudaContext::gemm_vvvv_minus(const double* h_X1, double* h_Y1) {
    if (!ok_ || n_m1_ <= 0 || n_p1_ <= 0) return;
    size_t sz = static_cast<size_t>(n_m1_) * n_p1_ * sizeof(double);
    check_cuda(cudaMemcpy(d_X1_, h_X1, sz, cudaMemcpyHostToDevice), "H2D X1");
    double alpha = 1.0, beta = 0.0;
    check_cublas(
        cublasDgemm(
            reinterpret_cast<cublasHandle_t>(handle_),
            CUBLAS_OP_N, CUBLAS_OP_N,
            n_p1_, n_m1_, n_p1_,
            &alpha,
            d_V_minus_, n_p1_,
            d_X1_, n_p1_,
            &beta,
            d_Y1_, n_p1_
        ),
        "cublasDgemm V_minus"
    );
    check_cuda(cudaMemcpy(h_Y1, d_Y1_, sz, cudaMemcpyDeviceToHost), "D2H Y1");
}

void Layer3CudaContext::gemm_fp64(
    bool transA, bool transB, int M, int N, int K,
    double alpha, const double* h_A, const double* h_B,
    double beta, double* h_C
) {
    if (!ok_ || M <= 0 || N <= 0 || K <= 0) return;
    size_t szA = static_cast<size_t>(M) * K * sizeof(double);
    size_t szB = static_cast<size_t>(K) * N * sizeof(double);
    size_t szC = static_cast<size_t>(M) * N * sizeof(double);
    double *dA = nullptr, *dB = nullptr, *dC = nullptr;
    check_cuda(cudaMalloc(&dA, szA), "cudaMalloc dA");
    check_cuda(cudaMalloc(&dB, szB), "cudaMalloc dB");
    check_cuda(cudaMalloc(&dC, szC), "cudaMalloc dC");
    check_cuda(cudaMemcpy(dA, h_A, szA, cudaMemcpyHostToDevice), "H2D dA");
    check_cuda(cudaMemcpy(dB, h_B, szB, cudaMemcpyHostToDevice), "H2D dB");
    if (beta != 0.0) check_cuda(cudaMemcpy(dC, h_C, szC, cudaMemcpyHostToDevice), "H2D dC");
    // Row-major C(M,N) = op(A)*op(B) <=> Col-major C^T(N,M) = op(B)^T * op(A)^T
    cublasOperation_t opA_cm = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t opB_cm = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
    int lda_cm = transB ? K : N;
    int ldb_cm = transA ? M : K;
    check_cublas(
        cublasDgemm(
            reinterpret_cast<cublasHandle_t>(handle_),
            opA_cm, opB_cm,
            N, M, K,
            &alpha, dB, lda_cm, dA, ldb_cm,
            &beta, dC, N
        ),
        "cublasDgemm general"
    );
    check_cuda(cudaMemcpy(h_C, dC, szC, cudaMemcpyDeviceToHost), "D2H dC");
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
}

TriplesCudaContext::TriplesCudaContext(
    int n_act, int n_vcav, int nv,
    const double* h_V_ovvv_t,
    const double* h_t_bar_u_t
) : n_act_(n_act), n_vcav_(n_vcav), nv_(nv) {
    if (!cuda_is_available() || n_act <= 0 || n_vcav <= 0 || nv <= 0) return;
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) return;
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    handle_ = reinterpret_cast<void*>(h);
    try {
        size_t nv2 = static_cast<size_t>(nv_) * nv_;
        size_t szV = static_cast<size_t>(n_act_) * n_vcav_ * nv2 * sizeof(double);
        size_t szT = static_cast<size_t>(n_act_) * nv2 * n_act_ * sizeof(double);
        size_t sz_tuv = static_cast<size_t>(nv_) * n_vcav_ * sizeof(double);
        size_t sz_vvw = static_cast<size_t>(n_act_) * nv_ * sizeof(double);
        size_t sz_out = static_cast<size_t>(nv_) * nv2 * sizeof(double);
        check_cuda(cudaMalloc(&d_V_ovvv_t_, szV), "cudaMalloc d_V_ovvv_t");
        check_cuda(cudaMalloc(&d_t_bar_u_t_, szT), "cudaMalloc d_t_bar_u_t");
        check_cuda(cudaMalloc(&d_t_uv_, sz_tuv), "cudaMalloc d_t_uv");
        check_cuda(cudaMalloc(&d_v_vw_, sz_vvw), "cudaMalloc d_v_vw");
        check_cuda(cudaMalloc(&d_out_, sz_out), "cudaMalloc d_out");
        check_cuda(cudaMemcpy(d_V_ovvv_t_, h_V_ovvv_t, szV, cudaMemcpyHostToDevice), "H2D V_ovvv_t");
        check_cuda(cudaMemcpy(d_t_bar_u_t_, h_t_bar_u_t, szT, cudaMemcpyHostToDevice), "H2D t_bar_u_t");
        ok_ = true;
    } catch (...) {
        ok_ = false;
        if (d_V_ovvv_t_) { cudaFree(d_V_ovvv_t_); d_V_ovvv_t_ = nullptr; }
        if (d_t_bar_u_t_) { cudaFree(d_t_bar_u_t_); d_t_bar_u_t_ = nullptr; }
        if (d_t_uv_) { cudaFree(d_t_uv_); d_t_uv_ = nullptr; }
        if (d_v_vw_) { cudaFree(d_v_vw_); d_v_vw_ = nullptr; }
        if (d_out_) { cudaFree(d_out_); d_out_ = nullptr; }
        cublasDestroy(h);
        handle_ = nullptr;
    }
}

TriplesCudaContext::~TriplesCudaContext() {
    if (d_V_ovvv_t_) cudaFree(d_V_ovvv_t_);
    if (d_t_bar_u_t_) cudaFree(d_t_bar_u_t_);
    if (d_t_uv_) cudaFree(d_t_uv_);
    if (d_v_vw_) cudaFree(d_v_vw_);
    if (d_out_) cudaFree(d_out_);
    if (handle_) cublasDestroy(reinterpret_cast<cublasHandle_t>(handle_));
}

void TriplesCudaContext::compute_PH_diff(
    int u, int w, const double* h_t_uv, const double* h_v_vw, double* h_out_abc
) {
    if (!ok_) return;
    const int nv2 = nv_ * nv_;
    const int nv3 = nv_ * nv2;
    check_cuda(cudaMemcpy(d_t_uv_, h_t_uv, static_cast<size_t>(nv_) * n_vcav_ * sizeof(double), cudaMemcpyHostToDevice), "H2D t_uv");
    check_cuda(cudaMemcpy(d_v_vw_, h_v_vw, static_cast<size_t>(n_act_) * nv_ * sizeof(double), cudaMemcpyHostToDevice), "H2D v_vw");

    auto h = reinterpret_cast<cublasHandle_t>(handle_);
    const double* d_Vw = d_V_ovvv_t_ + static_cast<size_t>(w) * n_vcav_ * nv2;
    const double* d_Tu = d_t_bar_u_t_ + static_cast<size_t>(u) * nv2 * n_act_;

    // 1. P_abc (nv x nv2) = t_uv (nv x n_vcav) @ V_ovvv_t[w] (n_vcav x nv2)
    // Col-major: out^T (nv2 x nv) = Vw^T (nv2 x n_vcav) @ t_uv^T (n_vcav x nv)
    double alpha1 = 1.0, beta0 = 0.0;
    check_cublas(
        cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N,
                    nv2, nv_, n_vcav_,
                    &alpha1, d_Vw, nv2, d_t_uv_, n_vcav_,
                    &beta0, d_out_, nv2),
        "cublasDgemm Triples P_abc"
    );

    // 2. out (nv2 x nv) -= t_bar_u_t[u] (nv2 x n_act) @ v_vw (n_act x nv)
    // Col-major: out^T (nv x nv2) -= v_vw^T (nv x n_act) @ Tu^T (n_act x nv2)
    double alpha_m1 = -1.0, beta1 = 1.0;
    check_cublas(
        cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N,
                    nv_, nv2, n_act_,
                    &alpha_m1, d_v_vw_, nv_, d_Tu, n_act_,
                    &beta1, d_out_, nv_),
        "cublasDgemm Triples H_abc"
    );

    check_cuda(cudaMemcpy(h_out_abc, d_out_, static_cast<size_t>(nv3) * sizeof(double), cudaMemcpyDeviceToHost), "D2H out_abc");
}

}  // namespace pcfmt
