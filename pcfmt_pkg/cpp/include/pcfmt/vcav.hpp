#pragma once

#include "pcfmt/kikuchi.hpp"
#include <vector>

namespace pcfmt {

struct VcavWeights {
    int n_occ = 0;
    int n_virt = 0;
    std::vector<double> W1_v0;  // (n_occ,)
    std::vector<double> W1_v1;  // (n_occ, n_virt)
    std::vector<double> W1_v2;  // (n_occ, n_virt, n_virt)
    std::vector<double> W2_v0;  // (n_occ, n_occ)
    std::vector<double> W2_v1;  // (n_occ, n_occ, n_virt)
    std::vector<double> W2_v2;  // (n_occ, n_occ, n_virt, n_virt)
};

struct VcavState {
    std::vector<double> m_v1;   // (n_virt, n_occ)
    std::vector<double> m_v2;   // (n_virt, n_occ, n_occ)
    std::vector<double> m_1v;   // (n_occ, n_virt)
    std::vector<double> m_2v;   // (n_occ, n_occ, n_virt)
    std::vector<double> u_ij;   // (n_occ, n_occ)
};

struct VcavResult {
    int n_occ = 0;
    int n_virt = 0;
    int n_c = 0;
    int n_p = 0;
    int n_e = 0;
    bool use_v2_pauli = false;

    // Converged fixed-point state
    VcavState st_star;

    // Post-fixed-point outputs
    std::vector<double> p_bar_1;  // (n_occ,)
    std::vector<double> p_bar_2;  // (n_occ, n_occ)
    std::vector<double> u_ij;     // (n_occ, n_occ)
    std::vector<double> u_k_ij;   // (n_occ, n_occ, n_occ)
    std::vector<double> p00;      // (n_occ, n_occ)
    std::vector<double> p_mono;   // (n_occ,)
    std::vector<double> W1;       // (n_occ,)
    std::vector<double> W2;       // (n_occ, n_occ)
    std::vector<double> R_tot;    // (n_virt,)
    std::vector<double> R_I;      // (n_occ, n_virt)
    std::vector<double> L2;       // (n_occ, n_occ, n_virt)

    // Saved post-step Kikuchi cache for backward
    Kikuchi3Result<double> km_post;
    std::vector<double> D1_post;       // (n_occ,)
    std::vector<double> D2_post;       // (n_occ, n_occ)
    std::vector<double> denom_ij_post; // (n_occ, n_occ)
    std::vector<double> R_in_1_post;   // (n_occ,)
    std::vector<double> R_in_2_post;   // (n_occ, n_occ)
    std::vector<double> l1_v2_post;    // (n_occ, n_virt)
    std::vector<double> l2_v2_post;    // (n_occ, n_occ, n_virt)
};

VcavResult vcav_forward(
    const VcavWeights& w,
    int n_c, int n_p, int n_e,
    bool v1_compat = false,
    double tol = 1e-14,
    int max_iter = 250
);

// Exact analytical implicit-differentiation reverse-mode adjoint of vcav_forward!
// Given cotangents wrt (p_bar_1, p_bar_2, m_v1, m_v2, m_1v, m_2v),
// returns exact cotangents wrt (W1_v0, W1_v1, W1_v2, W2_v0, W2_v1, W2_v2).
VcavWeights vcav_backward(
    const VcavWeights& w,
    const VcavResult& fwd,
    const double* g_p_bar_1,  // (n_occ,)
    const double* g_p_bar_2,  // (n_occ, n_occ)
    const double* g_m_v1,     // (n_virt, n_occ)
    const double* g_m_v2,     // (n_virt, n_occ, n_occ)
    const double* g_m_1v,     // (n_occ, n_virt)
    const double* g_m_2v,     // (n_occ, n_occ, n_virt)
    double tol = 1e-14,
    int max_iter = 250
);

}  // namespace pcfmt
