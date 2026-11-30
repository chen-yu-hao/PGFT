#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace pcfmt {

struct TriplesParams {
    int n_c = 0;
    int n_p = 0;
    int n_s = 0;
    int n_e = 0;
    int n_vcav = 0;
    bool weak_limit_mode = false;
    double eig_tol = 1e-10;

    // Sizes derived:
    // n_alpha = n_c + n_p + n_s
    // n_act   = n_alpha + n_p
    // n_mo    = n_act + n_e
    // n_grp   = n_c + n_p + n_s

    std::vector<double> eri;            // (n_mo, n_mo, n_mo, n_mo)
    std::vector<double> j_mat;          // (n_mo, n_mo)
    std::vector<double> k_mat;          // (n_mo, n_mo)
    std::vector<double> theta;          // (n_p,)
    std::vector<double> c_tt;           // (n_p, n_p) symmetric
    std::vector<double> gam_s;          // (n_mo,) or (>= n_act,)
    std::vector<double> Gamma_act;      // (n_act, n_act, n_act, n_act)
    std::vector<double> p00_spin;       // (n_p, n_p)
    std::vector<double> p_edge_spin;    // (n_p, n_p)
    std::vector<double> p000_spin;      // (n_p, n_p, n_p) if n_p >= 3 else empty
    std::vector<double> v_tt_mat;       // (n_p, n_p)
    std::vector<double> h_tt_mat;       // (n_p, n_p)
    std::vector<double> h_tt_tri_mat;   // (n_p, n_p)
    std::vector<double> f_1h;           // (n_mo, n_mo)
    std::vector<double> f_vavg;         // (n_mo, n_mo)
    std::vector<double> f_vavg_eff;     // (n_mo, n_mo)
    std::vector<double> f_va_eff;       // (n_mo, n_mo)
    std::vector<double> v_grp_full;     // (n_grp, n_mo, n_mo)
    std::vector<double> e_ref_pair;     // (n_p,)

    std::vector<int32_t> v_orbs;        // (n_vcav,)
    std::vector<int32_t> v_owners;      // (n_vcav,)
    std::vector<double>  v_eta;         // (n_vcav,)
    std::vector<double>  t_bar;         // (n_act, n_act, n_vcav, n_vcav)
    std::vector<double>  e_dyn_grp;     // (n_grp,)

    std::vector<int32_t> c_bar_cpp_pairs; // (n_cpp, 2)
    std::vector<double>  c_bar_cpp_vals;  // (n_cpp,)

    std::vector<double> p_bar_1;        // (n_grp,)
    std::vector<double> m_v2;           // (n_vcav, n_grp, n_grp)
    std::vector<double> R_tot_L3;       // (n_vcav,)
    std::vector<double> R_I_L3;         // (n_grp, n_vcav)
    std::vector<double> L2_L3;          // (n_grp, n_grp, n_vcav)
};

struct TriplesResult {
    double de_t = 0.0;
    int n_blocks = 0;
    bool pass2_triggered = false;
    double max_virt_sat = 0.0;
    double max_W_O = 0.0;
    double min_p_bar_O = 1.0;
    double time_s = 0.0;
};

struct TriplesCavityResult {
    std::vector<double> m_a_to_O;     // (n_blk, n_virt)
    std::vector<double> p_bar_O;      // (n_blk,)
    std::vector<double> m_O_to_ex_a;  // (n_blk, n_virt)
    std::vector<double> W_tilde;      // (n_blk,)
    double max_virt_sat = 0.0;
};

// Exact Hermitian Arrowhead Rayleigh-Ritz secular root:
//   f(lam) = lam + sum_k r2[k] / (d[k] - lam) = 0,  lam <= 0
double solve_arrowhead_secular(
    const std::vector<const double*>& r2_ptrs,
    const std::vector<const double*>& d_ptrs,
    const std::vector<size_t>& sizes,
    double tol = 1e-15,
    int max_iter = 50
);

// Self-edge-free bipartite hypermatching cavity fixed point for triples blocks
TriplesCavityResult solve_triples_cavity_fixed_point(
    int n_occ,
    int n_virt,
    const std::vector<std::vector<int>>& block_O_list,
    const std::vector<double>& W_tot,
    const std::vector<double>& W_int,
    const std::vector<double>& W_va,  // (n_blk, n_virt)
    double tol = 1e-13,
    int max_iter = 300,
    double damping = 0.5
);

// Complete streaming 2-pass PC-FMT(T) kernel (OpenMP + deterministic CBLAS + optional CUDA FP64)
TriplesResult compute_triples(const TriplesParams& params, bool use_cuda = false);

}  // namespace pcfmt
