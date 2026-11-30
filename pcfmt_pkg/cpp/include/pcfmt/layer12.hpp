#pragma once

#include "pcfmt/common.hpp"
#include <utility>
#include <vector>

namespace pcfmt {

struct Layer12RdmResult {
    double e0 = 0.0;
    double e_spin = 0.0;
    double e_spin_rdm = 0.0;
    double s2_spin = 0.0;
    int n_mo = 0;
    int n_act = 0;
    int n_p = 0;
    std::vector<double> v_tt;        // (n_p, n_p)
    std::vector<double> h_tt_diag;   // (n_p, n_p)
    std::vector<double> h_tt_tri_jk; // (n_p, n_p)
    std::vector<double> p00;         // (n_p, n_p)
    std::vector<double> p_edge;      // (n_p, n_p)
    std::vector<double> p_mono;      // (n_p,)
    std::vector<double> p000;        // (n_p, n_p, n_p)
    std::vector<double> n_as;        // (n_mo,)
    std::vector<double> n_bs;        // (n_mo,)
    std::vector<double> gam_s;       // (n_mo,)
    std::vector<double> Gamma_s_act; // (n_act, n_act, n_act, n_act)
    std::vector<double> f_gen;       // (n_mo, n_mo)
    std::vector<double> f_virt_avg;  // (n_mo, n_mo)
    std::vector<double> f_virt_a;    // (n_mo, n_mo)
    std::vector<double> f_virt_b;    // (n_mo, n_mo)
};

class Layer12Engine {
public:
    Layer12Engine(
        const double* h_ao,  // (n_mo, n_mo)
        const double* B_ao,  // (n_chol, n_mo, n_mo)
        int n_chol,
        double e_nuc,
        int n_mo, int n_alpha, int n_beta,
        int n_c, int n_p, int n_s, int n_e
    );

    int n_mo() const noexcept { return n_mo_; }
    int n_act() const noexcept { return n_act_; }
    int n_p() const noexcept { return n_p_; }
    int n_tt() const noexcept { return n_tt_; }
    int n_kap() const noexcept { return static_cast<int>(ku_.size()); }
    int n_tot() const noexcept { return n_kap() + n_p_ + n_tt_; }

    const std::vector<int>& ku() const noexcept { return ku_; }
    const std::vector<int>& kv() const noexcept { return kv_; }

    // Exact Cayley active-Cholesky E_spin + exact hand-coded analytical reverse-mode gradient
    std::pair<double, std::vector<double>> value_and_grad(
        const double* p,   // (n_tot,)
        const double* C0   // (n_mo, n_mo)
    ) const;

    // Exact analytical forward-over-reverse Hessian-Vector Product at kap == 0
    // (exact Dual-number tangent of analytical gradient; ZERO finite differences!)
    std::vector<double> hvp(
        const double* p,   // (n_tot,) with p[:n_kap] == 0
        const double* v,   // (n_tot,)
        const double* C0   // (n_mo, n_mo)
    ) const;

    // Exact O(N_chol M^2) diagonal Hessian preconditioner
    std::vector<double> diag_precond(
        const double* C0,     // (n_mo, n_mo)
        const double* theta,  // (n_p,)
        const double* c_tt    // (n_tt,)
    ) const;

    // Fast exact O(N^4)-RAM Layer 1+2 RDMs & Fock builder
    Layer12RdmResult build_rdms(
        const double* h1e,    // (n_mo, n_mo)
        const double* eri,    // (n_mo, n_mo, n_mo, n_mo)
        const double* theta,  // (n_p,)
        const double* c_tt    // (n_tt,)
    ) const;

private:
    int n_mo_, n_alpha_, n_beta_, n_c_, n_p_, n_s_, n_e_, n_act_, n_tt_, n_chol_;
    double e_nuc_;
    std::vector<double> h_ao_;
    std::vector<double> B_ao_;
    std::vector<int> ku_, kv_;
    std::vector<int> c_idx_, g_idx_, o_idx_, u_idx_;

    template <typename T>
    T e_spin_core_val_and_grad(
        const T* C_act,      // (n_mo, n_act)
        const T* theta,      // (n_p,)
        const T* c_tt_utri,  // (n_tt,)
        T* G_C_act,          // (n_mo, n_act) out
        T* g_theta,          // (n_p,) out
        T* g_c_tt_utri       // (n_tt,) out
    ) const;
};

}  // namespace pcfmt
