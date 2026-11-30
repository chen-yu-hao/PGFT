#pragma once

#include <utility>
#include <vector>

namespace pcfmt {

// Exact EX2-V objective J_EX2(M) and Riemannian gradient dJ_EX2/d(kappa_{a<b})|_{kappa=0}
std::pair<double, std::vector<double>> ex2v_value_and_grad_kappa(
    const double* M,      // (n_ao, n_e)
    int n_ao, int n_e,
    const double* C_act,  // (n_ao, n_act)
    int n_act,
    const double* B_ao,   // (n_chol, n_ao, n_ao)
    int n_chol
);

// Exact Cayley pullback (-J_EX2(U(kap)), grad_kap) for L-BFGS-B optimization inside _optimize_ex2v_block
// Bee_c: (n_c_ee, n_ek, n_ek); Bea_tc: (n_c_ea, n_act, n_ek)
std::pair<double, std::vector<double>> ex2v_cayley_value_and_grad(
    const double* kap,
    int n_ek,
    const double* Bee_c,
    int n_c_ee,
    const double* Bea_tc,
    int n_c_ea,
    int n_act
);

}  // namespace pcfmt
