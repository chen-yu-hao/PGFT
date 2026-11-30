#pragma once

#include "pcfmt/common.hpp"
#include <vector>

namespace pcfmt {

template <typename T>
struct Kikuchi3Result {
    int n = 0;
    std::vector<T> w_raw;   // (n, n)
    std::vector<T> w_s;     // (n, n) symmetrized, zero diag, >= 0
    std::vector<T> u_ij;    // (n, n)
    std::vector<T> u_k_ij;  // (n, n, n) indexed [k, i, j]
    std::vector<T> p00;     // (n, n)
    std::vector<T> p_edge;  // (n, n)
    std::vector<T> p_mono;  // (n,)
    std::vector<T> p000;    // (n, n, n) indexed [i, j, k]
};

template <typename T>
Kikuchi3Result<T> kikuchi3_forward(
    const T* w_in,
    int n,
    double tol = 1e-15,
    int max_iter = 500
);

// Exact analytical reverse-mode VJP (using implicit Bayati-Nair adjoint).
// Any input cotangent pointer may be nullptr (treated as zero).
// Output g_w (n x n) is accumulated (added) into g_w_out!
template <typename T>
void kikuchi3_vjp_add(
    const Kikuchi3Result<T>& fwd,
    const T* g_u_ij,    // (n, n) or nullptr
    const T* g_u_k_ij,  // (n, n, n) or nullptr
    const T* g_p00,     // (n, n) or nullptr
    const T* g_p_edge,  // (n, n) or nullptr
    const T* g_p_mono,  // (n,) or nullptr
    const T* g_p000,    // (n, n, n) or nullptr
    T* g_w_out,         // (n, n) accumulated
    double tol = 1e-15,
    int max_iter = 500
);

}  // namespace pcfmt
