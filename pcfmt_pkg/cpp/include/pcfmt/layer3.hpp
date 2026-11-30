#pragma once

#include "pcfmt/common.hpp"
#include "pcfmt/cuda_backend.hpp"
#include "pcfmt/vcav.hpp"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace pcfmt {

// Plain C++ POD container matching `sys_mf` dictionary from `build_layer3_matrix_free`
struct Layer3System {
    int n_dyn = 0;
    int n_A_end = 0;
    int n_occ = 0;
    int n_virt = 0;
    int n_e = 0;
    int n_c = 0;
    int n_p = 0;
    int n_fp = 0;
    int n_m0 = 0;
    int n_m1 = 0;
    bool v1_compat = false;

    std::vector<double> v_vec;       // (n_dyn,)
    std::vector<double> h_diag_vec;  // (n_dyn,)
    std::vector<double> w_scale_vec; // (n_dyn,)
    std::vector<double> v_eta;       // (n_virt,)

    // Flat CSF footprint descriptors
    std::vector<uint8_t> is_o1;      // (n_dyn,)
    std::vector<int32_t> o_i;        // (n_dyn,)
    std::vector<int32_t> o_j;        // (n_dyn,)
    std::vector<int32_t> v_len;      // (n_dyn,)
    std::vector<int32_t> v_a;        // (n_dyn,)
    std::vector<int32_t> v_b;        // (n_dyn,)

    // Footprint tables
    std::vector<uint8_t> fp_is1;     // (n_fp,)
    std::vector<int32_t> fp_oi;      // (n_fp,)
    std::vector<int32_t> fp_oj;      // (n_fp,)
    std::vector<int32_t> fp_dnu_len; // (n_fp, n_fp)
    std::vector<int32_t> fp_dnu_0;   // (n_fp, n_fp)
    std::vector<int32_t> fp_dnu_1;   // (n_fp, n_fp)
    std::vector<int32_t> fp_dmu_len; // (n_fp, n_fp)
    std::vector<int32_t> fp_dmu_0;   // (n_fp, n_fp)
    std::vector<int32_t> fp_dmu_1;   // (n_fp, n_fp)

    // Class A mode scatter tables
    std::vector<int32_t> m0_fp, m1_fp;
    std::vector<int32_t> d0_src, d0_m, d0_a;
    std::vector<int32_t> o0_src, o0_m, o0_a, o0_b;
    std::vector<int32_t> o1_src, o1_m, o1_a, o1_b;

    // Class A operators
    std::vector<double> V_mat;       // (nv*nv, nv*nv) -> packed into V_plus / V_minus in engine!
    std::vector<double> G_plus;      // (nv, nv, nv)
    std::vector<double> G_minus;     // (nv, nv, nv)
    std::vector<double> D_plus;      // (nv, nv)
    std::vector<double> D_minus;     // (nv, nv)
    std::vector<double> K_xxxd;      // (nv, nv)
    std::vector<double> K_xxxx;      // (nv,)

    std::vector<int32_t> sh0_m1, sh0_m2;
    std::vector<double>  sh0_val;
    std::vector<int32_t> sh1_m1, sh1_m2;
    std::vector<double>  sh1_val;

    std::vector<int32_t> ov0_m1, ov0_m2;
    std::vector<double>  ov0_wt, ov0_M;  // ov0_M: (n_ov0, nv, nv)
    std::vector<int32_t> ov1_m1, ov1_m2;
    std::vector<double>  ov1_wt, ov1_M;  // ov1_M: (n_ov1, nv, nv)

    std::vector<int32_t> st_m0, st_m1;
    std::vector<double>  st_M;           // (n_st, nv, nv)

    std::vector<double>  h_oo0;          // (n_m0, n_m0)
    std::vector<double>  h_oo1;          // (n_m1, n_m1)

    // B.1 / D / C_PT <-> A
    std::vector<int32_t> b1a_m0, b1a_grp;
    std::vector<double>  b1a_w0;
    std::vector<int32_t> b1a_b1_idx;     // (n_b1a, 2, n_e)
    std::vector<double>  b1a_F;          // (n_b1a, 2, n_e)
    std::vector<double>  b1a_eri;        // (n_b1a, 2, n_e, n_e, n_e)

    std::vector<int32_t> da_d_idx, da_m0;
    std::vector<double>  da_H;           // (n_da, n_e, n_e)

    std::vector<int32_t> pta_pt_idx, pta_m0, pta_I, pta_J;
    std::vector<double>  pta_H;          // (n_pta, n_e, n_e)

    // Tiny BCD sparse edges
    std::vector<int32_t> bso_r, bso_c, bso_vu;  // bso_vu: (n_bso, 2)
    std::vector<double>  bso_h;
    std::vector<int32_t> bdo_r, bdo_c;
    std::vector<double>  bdo_h;
    std::vector<int32_t> bdo_dnu_len, bdo_dnu_0, bdo_dnu_1;
    std::vector<int32_t> bdo_dmu_len, bdo_dmu_0, bdo_dmu_1;
    std::vector<int32_t> bdo_vlen, bdo_va;

    // Inter-bond B.2a_T
    int b2t_np = 0;
    std::vector<int32_t> b2t_idx;        // (np, np, 2, nv)
    std::vector<double>  H_tt_tri_b2a;   // (np, np)

    // Patch A1-2 / A1-3 / A1-4
    int n_pair_pp = 0;
    std::vector<int32_t> b2b2_idx;       // (n_pair_pp, 8, nv)
    std::vector<int32_t> b2b2_oI, b2b2_oJ;
    std::vector<double>  b2b2_H_same;    // (n_pair_pp, 8, 8, nv)
    std::vector<double>  b2b2_H_off;     // (n_pair_pp, 8, 8, nv, nv)

    std::vector<int32_t> ca0_c_idx, ca0_m0;
    std::vector<double>  ca0_H;          // (n_ca0, nv, nv)
    std::vector<int32_t> ca1_c_idx, ca1_m1;
    std::vector<double>  ca1_H;          // (n_ca1, nv, nv)

    std::vector<int32_t> b2aA0_m, b2aA0_pair;
    std::vector<double>  b2aA0_1b;       // (n_b2aA0, 8, nv)
    std::vector<int32_t> b2aA1_m, b2aA1_pair;
    std::vector<double>  b2aA1_1b;       // (n_b2aA1, 8, nv)

    int n_pair_orbs_scan = 0;
    int b2a0_mk = 0, b2a1_mk = 0;
    std::vector<double>  eri_pair_vc3;   // (n_pair_orbs_scan, nv, nv, nv)
    std::vector<double>  K_sh0, K_sh1;   // (n_pair_orbs_scan, nv, nv)
    std::vector<int32_t> b2a0_m, b2a0_pair; // (n_pair_orbs_scan, b2a0_mk)
    std::vector<double>  b2a0_w;         // (n_pair_orbs_scan, b2a0_mk, 8)
    std::vector<int32_t> b2a1_m, b2a1_pair; // (n_pair_orbs_scan, b2a1_mk)
    std::vector<double>  b2a1_w;         // (n_pair_orbs_scan, b2a1_mk, 8)

    // Round-3 §2.8
    int b2s_ring_np = 0;
    std::vector<int32_t> b2s_ring_idx;   // (np, np, 2, nv)
    std::vector<double>  H_ring_3d;      // (np, np, np)
    int b2s2_ring_np = 0;
    std::vector<int32_t> b2s2_ring_idx;  // (np, np, 2, nv)
    std::vector<double>  H_ring_s2_2d;   // (np, np)

    int n_b2s2_dir = 0;
    std::vector<int32_t> b2s2_dir_idx;   // (n_s2, 4, nv)
    std::vector<int32_t> b2s2_dir_oI, b2s2_dir_oJ;
    std::vector<double>  b2s2_H_same;    // (n_s2, 4, 4, nv)
    std::vector<double>  b2s2_H_off;     // (n_s2, 4, 4, nv, nv)

    int n_b23p = 0;
    std::vector<int32_t> b23p_idxL, b23p_idxR; // (n_b23p, 4, nv)
    std::vector<int32_t> b23p_gJ, b23p_gK;
    std::vector<double>  b23p_H_same;    // (n_b23p, 4, 4, nv)
    std::vector<double>  b23p_H_off;     // (n_b23p, 4*nv, 4*nv)

    int n_b2s23p = 0;
    std::vector<int32_t> b2s23p_idxL, b2s23p_idxR; // (n_b2s23p, 2, nv)
    std::vector<int32_t> b2s23p_gJ, b2s23p_gK;
    std::vector<double>  b2s23p_H_same;  // (n_b2s23p, 2, 2, nv)
    std::vector<double>  b2s23p_H_off;   // (n_b2s23p, 2*nv, 2*nv)

    int n_r3_ch = 0;
    std::vector<int32_t> r3_1v_idx;      // (n_r3_ch, nv)
    std::vector<double>  r3_1v_wt;       // (n_r3_ch, nv)
    std::vector<int32_t> r3_1b0_m, r3_1b0_ch, r3_1b0_fp;
    std::vector<double>  r3_1b0_K;       // (n_r3_1b0, nv)
    std::vector<int32_t> r3_1b1_m, r3_1b1_ch, r3_1b1_fp;
    std::vector<double>  r3_1b1_K;       // (n_r3_1b1, nv)

    int n_r3_scan_x = 0;
    int r3_2b0_mk = 0, r3_2b1_mk = 0;
    std::vector<double>  eri_r3_vc3;     // (n_r3_scan_x, nv, nv, nv)
    std::vector<double>  K_r3_sh0, K_r3_sh1; // (n_r3_scan_x, nv, nv)
    std::vector<int32_t> r3_2b0_m, r3_2b0_ch;
    std::vector<double>  r3_2b0_w;
    std::vector<int32_t> r3_2b1_m, r3_2b1_ch;
    std::vector<double>  r3_2b1_w;

    std::vector<int32_t> a1b2_m0, a1b2_pair;
    std::vector<double>  a1b2_K;         // (n_a1b2, 8, nv)
    std::vector<int32_t> io0_m1, io0_m2;
    std::vector<double>  io0_M;          // (n_io0, nv, nv)
    std::vector<int32_t> io1_m0, io1_m1;
    std::vector<double>  io1_M;          // (n_io1, nv, nv)
};

struct Layer3CavityState {
    VcavResult vcav;
    std::vector<double> P_vac;  // (n_dyn,)
};

class Layer3Engine {
public:
    explicit Layer3Engine(Layer3System sys, bool use_cuda = false);

    int n_dyn() const noexcept { return sys_.n_dyn; }
    bool using_cuda() const noexcept { return using_cuda_; }

    // Exact matrix-free O(N^6) energy + exact hand-coded analytical reverse-mode gradient!
    std::pair<double, std::vector<double>> value_and_grad(const double* C_dyn) const;

    // Exact converged Layer-3 cavity state for downstream PC-FMT(T)
    Layer3CavityState cavity_state(const double* C_dyn) const;

private:
    Layer3System sys_;
    bool has_w_scale_ = false;
    bool has_oo0_ = false;
    bool has_oo1_ = false;
    bool has_b2t_off_ = false;
    bool has_b2b2_ = false;
    bool has_b2a_2b0_ = false;
    bool has_b2a_2b1_ = false;
    bool has_b2s_ring_ = false;
    bool has_b2s2_ring_ = false;
    bool has_b2s2_dir_ = false;
    bool has_b23p_ = false;
    bool has_b2s23p_ = false;
    bool has_r3_1v_ = false;
    bool has_r3_2b0_ = false;
    bool has_r3_2b1_ = false;
    bool using_cuda_ = false;

    // Precomputed packed VVVV symmetric/antisymmetric operators (4x fewer FLOPs, 2x less RAM!)
    int n_p0_ = 0;
    int n_p1_ = 0;
    std::vector<double> V_plus_;   // (n_p0_, n_p0_)
    std::vector<double> V_minus_;  // (n_p1_, n_p1_)

    // Precomputed B.1 <-> A shared-virtual tensors
    std::vector<double> b1a_sh_off_;   // (n_b1a, 2, n_e, n_e)
    std::vector<double> b1a_sh_diag_;  // (n_b1a, 2, n_e)

    // Pre-transposed batched GEMV matrices for b2b2_H_off and b2s2_H_off
    std::vector<double> b2b2_H_off_2d_;  // (n_pair_pp, 8*nv, 8*nv)
    std::vector<double> b2s2_H_off_2d_;  // (n_b2s2_dir, 4*nv, 4*nv)

    // Flat index buckets for O(N^4) cavity weight accumulation
    std::vector<int32_t> idx_10_, idx_11_, idx_12_, idx_20_, idx_21_, idx_22_;

    // Precomputed deterministic CSR buckets for parallel BLAS contractions (ca0/1 & r3_1b0/1)
    struct R3ModeGroup {
        int m = 0;
        int fp = 0;
        std::vector<int32_t> k_list;
    };
    std::vector<std::vector<int32_t>> ca0_by_m0_, ca1_by_m1_;
    std::vector<R3ModeGroup> r3_1b0_groups_, r3_1b1_groups_;

    // Optional persistent CUDA/cuBLAS FP64 context
    std::unique_ptr<Layer3CudaContext> cuda_ctx_;

    VcavWeights accumulate_cavity_weights(const double* C_dyn) const;
};

// Fast C++20 Class A flat CSF & VVVV operator builder (eliminates >10M Python loops at >100 AO!)
struct ClassAFastPack {
    int n_A = 0;
    std::vector<double>  v_vec;
    std::vector<double>  h_diag_vec;
    std::vector<uint8_t> is_o1;
    std::vector<int32_t> o_i, o_j, v_len, v_a, v_b;
    std::vector<int32_t> d0_src, d0_m, d0_a;
    std::vector<int32_t> o0_src, o0_m, o0_a, o0_b;
    std::vector<int32_t> o1_src, o1_m, o1_a, o1_b;
};

ClassAFastPack pack_classA_csfs_fast(
    int n_blocks,
    const int32_t* blk_sigma,       // (n_blocks,)
    const int32_t* blk_o_len,       // (n_blocks,)
    const int32_t* blk_o0,          // (n_blocks,)
    const int32_t* blk_o1,          // (n_blocks,)
    const int32_t* blk_base_mode,   // (n_blocks,)
    const int32_t* blk_n_al,        // (n_blocks,)
    const int32_t* blk_n_vp,        // (n_blocks,)
    const int32_t* blk_vp_offset,   // (n_blocks,) into va_all/vb_all
    const int32_t* blk_v_offset,    // (n_blocks,) into v_blk_all/diag_all
    const int32_t* va_all,
    const int32_t* vb_all,
    const double*  v_blk_all,
    const double*  diag_all
);

struct VVVVPack {
    std::vector<double> V_mat;   // (nv^2, nv^2)
    std::vector<double> G_plus;  // (nv, nv, nv)
    std::vector<double> G_minus; // (nv, nv, nv)
    std::vector<double> D_plus;  // (nv, nv)
    std::vector<double> D_minus; // (nv, nv)
    std::vector<double> K_xxxd;  // (nv, nv)
    std::vector<double> K_xxxx;  // (nv,)
};

VVVVPack build_vvvv_tensors_fast(
    const double* eri,       // (n_mo, n_mo, n_mo, n_mo)
    int n_mo,
    const int32_t* v_orbs,   // (n_vcav,)
    int n_vcav
);

}  // namespace pcfmt
