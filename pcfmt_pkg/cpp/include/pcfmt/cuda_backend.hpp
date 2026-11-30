#pragma once

#include <cstddef>
#include <string>

namespace pcfmt {

struct CudaDeviceInfo {
    bool compiled = false;
    bool available = false;
    std::string device_name;
    int sm_count = 0;
    int cc_major = 0;
    int cc_minor = 0;
    size_t total_mem_mb = 0;
};

bool cuda_is_available();
std::string cuda_device_name();
CudaDeviceInfo get_cuda_device_info();

// Persistent GPU context for Layer 3 FP64 cuBLAS acceleration
// Keeps V_plus (n_p0 x n_p0), V_minus (n_p1 x n_p1), and scratch buffers resident in VRAM.
class Layer3CudaContext {
public:
    Layer3CudaContext(
        int n_m0, int n_p0, const double* h_V_plus,
        int n_m1, int n_p1, const double* h_V_minus,
        int n_virt
    );
    ~Layer3CudaContext();

    Layer3CudaContext(const Layer3CudaContext&) = delete;
    Layer3CudaContext& operator=(const Layer3CudaContext&) = delete;

    // Y0 (n_m0 x n_p0) = X0 (n_m0 x n_p0) @ V_plus (n_p0 x n_p0) in strict FP64 cuBLAS
    void gemm_vvvv_plus(const double* h_X0, double* h_Y0);
    // Y1 (n_m1 x n_p1) = X1 (n_m1 x n_p1) @ V_minus (n_p1 x n_p1) in strict FP64 cuBLAS
    void gemm_vvvv_minus(const double* h_X1, double* h_Y1);

    // General FP64 row-major GEMM C = alpha * op(A) * op(B) + beta * C on GPU (for large OOOO / OVOV / Triples)
    void gemm_fp64(bool transA, bool transB, int M, int N, int K,
                   double alpha, const double* h_A, const double* h_B,
                   double beta, double* h_C);

    bool ok() const noexcept { return ok_; }

private:
    bool ok_ = false;
    int n_m0_ = 0, n_p0_ = 0;
    int n_m1_ = 0, n_p1_ = 0;
    int n_virt_ = 0;
    void* handle_ = nullptr;
    double* d_V_plus_ = nullptr;
    double* d_V_minus_ = nullptr;
    double* d_X0_ = nullptr;
    double* d_Y0_ = nullptr;
    double* d_X1_ = nullptr;
    double* d_Y1_ = nullptr;
};

// Persistent GPU context for PC-FMT(T) FP64 cuBLAS particle/hole contractions
class TriplesCudaContext {
public:
    TriplesCudaContext(int n_act, int n_vcav, int nv,
                       const double* h_V_ovvv_t,    // (n_act, n_vcav, nv*nv)
                       const double* h_t_bar_u_t);  // (n_act, nv*nv, n_act)
    ~TriplesCudaContext();

    TriplesCudaContext(const TriplesCudaContext&) = delete;
    TriplesCudaContext& operator=(const TriplesCudaContext&) = delete;

    // Computes P_abc = t_uv (nv x n_vcav) @ V_ovvv_t[w] (n_vcav x nv^2)
    //        - H_abc = t_bar_u_t[u] (nv^2 x n_act) @ v_vw (n_act x nv)
    // in strict FP64 cuBLAS on resident GPU V_ovvv_t & t_bar_u_t!
    void compute_PH_diff(int u, int w, const double* h_t_uv, const double* h_v_vw, double* h_out_abc);

    bool ok() const noexcept { return ok_; }

private:
    bool ok_ = false;
    int n_act_ = 0, n_vcav_ = 0, nv_ = 0;
    void* handle_ = nullptr;
    double* d_V_ovvv_t_ = nullptr;
    double* d_t_bar_u_t_ = nullptr;
    double* d_t_uv_ = nullptr;
    double* d_v_vw_ = nullptr;
    double* d_out_ = nullptr;
};

}  // namespace pcfmt
