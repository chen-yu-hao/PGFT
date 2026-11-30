#include "pcfmt/kikuchi.hpp"

#include <algorithm>
#include <cmath>

namespace pcfmt {

template <typename T>
Kikuchi3Result<T> kikuchi3_forward(
    const T* w_in,
    int n,
    double tol,
    int max_iter
) {
    Kikuchi3Result<T> res;
    res.n = n;
    if (n <= 0) return res;
    const size_t n2 = static_cast<size_t>(n) * n;
    const size_t n3 = n2 * n;

    res.w_raw.assign(w_in, w_in + n2);
    if (n == 1) {
        res.w_s.assign(1, T(0.0));
        res.u_ij.assign(1, T(1.0));
        res.u_k_ij.assign(1, T(1.0));
        res.p00.assign(1, T(1.0));
        res.p_edge.assign(1, T(0.0));
        res.p_mono.assign(1, T(1.0));
        res.p000.assign(1, T(1.0));
        return res;
    }

    res.w_s.assign(n2, T(0.0));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i != j) {
                T sym = T(0.5) * (w_in[i * n + j] + w_in[j * n + i]);
                res.w_s[i * n + j] = dual_max0(sym);
            }
        }
    }

    // 1. Bayati-Nair cavity fixed point: u[i, j] = 1 / (1 + sum_{k != j} w[i, k] * u[k, i])
    std::vector<T> u(n2, T(1.0));
    std::vector<T> u_next(n2, T(1.0));
    std::vector<T> wu(n2, T(0.0));
    std::vector<T> s_i(n, T(0.0));

    for (int it = 0; it < max_iter; ++it) {
        for (int i = 0; i < n; ++i) {
            T acc = T(0.0);
            for (int k = 0; k < n; ++k) {
                T val = res.w_s[i * n + k] * u[k * n + i];
                wu[i * n + k] = val;
                acc += val;
            }
            s_i[i] = acc;
        }
        double diff = 0.0;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                if (i == j) {
                    u_next[i * n + j] = T(1.0);
                } else {
                    T denom = T(1.0) + dual_max0(s_i[i] - wu[i * n + j]);
                    u_next[i * n + j] = T(1.0) / denom;
                }
                double d = dual_abs_diff(u_next[i * n + j], u[i * n + j]);
                if (d > diff) diff = d;
            }
        }
        for (size_t idx = 0; idx < n2; ++idx) {
            u[idx] = T(0.5) * u[idx] + T(0.5) * u_next[idx];
        }
        if (diff <= tol) break;
    }
    res.u_ij = u;

    // 2. u_k_ij[k, i, j] = 1 / (1 + max(0, s_k[k] - wu[k, i] - wu[k, j]))
    for (int k = 0; k < n; ++k) {
        T acc = T(0.0);
        for (int m = 0; m < n; ++m) {
            T val = res.w_s[k * n + m] * u[m * n + k];
            wu[k * n + m] = val;
            acc += val;
        }
        s_i[k] = acc;
    }

    res.u_k_ij.assign(n3, T(0.0));
    for (int k = 0; k < n; ++k) {
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                T arg = s_i[k] - wu[k * n + i] - wu[k * n + j];
                res.u_k_ij[(k * n + i) * n + j] = T(1.0) / (T(1.0) + dual_max0(arg));
            }
        }
    }

    // 3. p00, p_edge, p_mono (exact Kikuchi-3 Eq. 95)
    res.p00.assign(n2, T(1.0));
    res.p_edge.assign(n2, T(0.0));
    res.p_mono.assign(n, T(1.0));

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            T term1 = T(0.0);
            T term2 = T(0.0);
            for (int k = 0; k < n; ++k) {
                if (k == i || k == j) continue;
                T uk = res.u_k_ij[(k * n + i) * n + j];
                T wik = res.w_s[i * n + k];
                T wjk = res.w_s[j * n + k];
                term1 += (wik + wjk) * uk;
                T ak = wik * uk;
                for (int l = 0; l < n; ++l) {
                    if (l == i || l == j || l == k) continue;
                    T ul = res.u_k_ij[(l * n + i) * n + j];
                    T bl = res.w_s[j * n + l] * ul;
                    T den = T(1.0) + res.w_s[k * n + l] * uk * ul;
                    term2 += (ak * bl) / den;
                }
            }
            T inv_p = T(1.0) + res.w_s[i * n + j] + term1 + term2;
            T p = T(1.0) / inv_p;
            res.p00[i * n + j] = p;
            res.p_edge[i * n + j] = res.w_s[i * n + j] * p;
        }
    }
    for (int i = 0; i < n; ++i) {
        T s = T(0.0);
        for (int j = 0; j < n; ++j) s += res.p_edge[i * n + j];
        res.p_mono[i] = T(1.0) - s;
    }

    // 4. p000[i, j, k] = (u_k_ij[k,i,j]*p00[i,j] + u_k_ij[j,i,k]*p00[i,k] + u_k_ij[i,j,k]*p00[j,k]) / 3
    res.p000.assign(n3, T(0.0));
    const T inv3 = T(1.0 / 3.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            for (int k = 0; k < n; ++k) {
                T v1 = res.u_k_ij[(k * n + i) * n + j] * res.p00[i * n + j];
                T v2 = res.u_k_ij[(j * n + i) * n + k] * res.p00[i * n + k];
                T v3 = res.u_k_ij[(i * n + j) * n + k] * res.p00[j * n + k];
                res.p000[(i * n + j) * n + k] = (v1 + v2 + v3) * inv3;
            }
        }
    }
    return res;
}

template <typename T>
void kikuchi3_vjp_add(
    const Kikuchi3Result<T>& fwd,
    const T* g_u_ij_in,
    const T* g_u_k_ij_in,
    const T* g_p00_in,
    const T* g_p_edge_in,
    const T* g_p_mono_in,
    const T* g_p000_in,
    T* g_w_out,
    double tol,
    int max_iter
) {
    const int n = fwd.n;
    if (n < 2) return;
    const size_t n2 = static_cast<size_t>(n) * n;
    const size_t n3 = n2 * n;

    std::vector<T> g_u_ij(n2, T(0.0));
    std::vector<T> g_u_k_ij(n3, T(0.0));
    std::vector<T> g_p00(n2, T(0.0));
    std::vector<T> g_p_edge(n2, T(0.0));
    std::vector<T> g_w_s(n2, T(0.0));

    if (g_u_ij_in)   for (size_t i = 0; i < n2; ++i) g_u_ij[i]   += g_u_ij_in[i];
    if (g_u_k_ij_in) for (size_t i = 0; i < n3; ++i) g_u_k_ij[i] += g_u_k_ij_in[i];
    if (g_p00_in)    for (size_t i = 0; i < n2; ++i) g_p00[i]    += g_p00_in[i];
    if (g_p_edge_in) for (size_t i = 0; i < n2; ++i) g_p_edge[i] += g_p_edge_in[i];

    // 4. Backprop p000
    if (g_p000_in) {
        const T inv3 = T(1.0 / 3.0);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                for (int k = 0; k < n; ++k) {
                    T g = g_p000_in[(i * n + j) * n + k] * inv3;
                    g_u_k_ij[(k * n + i) * n + j] += g * fwd.p00[i * n + j];
                    g_p00[i * n + j]              += g * fwd.u_k_ij[(k * n + i) * n + j];
                    g_u_k_ij[(j * n + i) * n + k] += g * fwd.p00[i * n + k];
                    g_p00[i * n + k]              += g * fwd.u_k_ij[(j * n + i) * n + k];
                    g_u_k_ij[(i * n + j) * n + k] += g * fwd.p00[j * n + k];
                    g_p00[j * n + k]              += g * fwd.u_k_ij[(i * n + j) * n + k];
                }
            }
        }
    }

    // 3a. Backprop p_mono = 1 - sum_j p_edge[i, j]
    if (g_p_mono_in) {
        for (int i = 0; i < n; ++i) {
            T gm = g_p_mono_in[i];
            for (int j = 0; j < n; ++j) {
                g_p_edge[i * n + j] -= gm;
            }
        }
    }

    // 3b. Backprop p_edge[i, j] = (i != j) ? w_s[i, j] * p00[i, j] : 0
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            T ge = g_p_edge[i * n + j];
            g_w_s[i * n + j] += ge * fwd.p00[i * n + j];
            g_p00[i * n + j] += ge * fwd.w_s[i * n + j];
        }
    }

    // 3c. Backprop p00[i, j] = 1 / inv_p00[i, j]
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            T p = fwd.p00[i * n + j];
            T g_inv = -g_p00[i * n + j] * p * p;
            g_w_s[i * n + j] += g_inv;

            for (int k = 0; k < n; ++k) {
                if (k == i || k == j) continue;
                T uk = fwd.u_k_ij[(k * n + i) * n + j];
                T wik = fwd.w_s[i * n + k];
                T wjk = fwd.w_s[j * n + k];
                // term1
                g_w_s[i * n + k] += g_inv * uk;
                g_w_s[j * n + k] += g_inv * uk;
                g_u_k_ij[(k * n + i) * n + j] += g_inv * (wik + wjk);

                // term2
                T ak = wik * uk;
                for (int l = 0; l < n; ++l) {
                    if (l == i || l == j || l == k) continue;
                    T ul = fwd.u_k_ij[(l * n + i) * n + j];
                    T wjl = fwd.w_s[j * n + l];
                    T wkl = fwd.w_s[k * n + l];
                    T bl = wjl * ul;
                    T den = T(1.0) + wkl * uk * ul;
                    T inv_den = T(1.0) / den;
                    T q = (ak * bl) * inv_den;
                    T g_num = g_inv * inv_den;
                    T g_den = -g_inv * q * inv_den;

                    T g_ak = g_num * bl;
                    T g_bl = g_num * ak;

                    g_w_s[i * n + k] += g_ak * uk;
                    g_u_k_ij[(k * n + i) * n + j] += g_ak * wik + g_den * wkl * ul;

                    g_w_s[j * n + l] += g_bl * ul;
                    g_u_k_ij[(l * n + i) * n + j] += g_bl * wjl + g_den * wkl * uk;

                    g_w_s[k * n + l] += g_den * uk * ul;
                }
            }
        }
    }

    // 2. Backprop u_k_ij[k, i, j] = 1 / (1 + max(0, s_k[k] - wu[k, i] - wu[k, j]))
    std::vector<T> wu(n2, T(0.0));
    std::vector<T> s_k(n, T(0.0));
    for (int k = 0; k < n; ++k) {
        T acc = T(0.0);
        for (int m = 0; m < n; ++m) {
            T val = fwd.w_s[k * n + m] * fwd.u_ij[m * n + k];
            wu[k * n + m] = val;
            acc += val;
        }
        s_k[k] = acc;
    }

    std::vector<T> g_wu(n2, T(0.0));
    std::vector<T> g_s_k(n, T(0.0));
    for (int k = 0; k < n; ++k) {
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                T arg = s_k[k] - wu[k * n + i] - wu[k * n + j];
                if (val_of(arg) > 0.0) {
                    T uk = fwd.u_k_ij[(k * n + i) * n + j];
                    T g_arg = -g_u_k_ij[(k * n + i) * n + j] * uk * uk;
                    g_s_k[k] += g_arg;
                    g_wu[k * n + i] -= g_arg;
                    g_wu[k * n + j] -= g_arg;
                }
            }
        }
    }
    for (int k = 0; k < n; ++k) {
        for (int m = 0; m < n; ++m) {
            T g = g_wu[k * n + m] + g_s_k[k];
            g_w_s[k * n + m] += g * fwd.u_ij[m * n + k];
            g_u_ij[m * n + k] += g * fwd.w_s[k * n + m];
        }
    }

    // 1. Bayati-Nair Implicit Adjoint Solve: (I - J_u^T) lam = g_u_ij
    //    Matches _bayati_nair_fp_v2_jvp smooth linear operator unconditionally:
    //    J_u^T(lam)[k, i] = -(w_s[i, k] * (sum_{j!=i} lam[i, j]*u[i, j]^2 - lam[i, k]*u[i, k]^2))  (k != i)
    std::vector<T> u2(n2, T(0.0));
    for (size_t idx = 0; idx < n2; ++idx) u2[idx] = fwd.u_ij[idx] * fwd.u_ij[idx];

    // Zero diagonal of g_u_ij since u[i,i] == 1 is constant
    for (int i = 0; i < n; ++i) g_u_ij[i * n + i] = T(0.0);

    std::vector<T> lam = g_u_ij;
    std::vector<T> lam_next(n2, T(0.0));
    std::vector<T> z(n2, T(0.0));
    std::vector<T> sz(n, T(0.0));

    for (int it = 0; it < max_iter; ++it) {
        for (int i = 0; i < n; ++i) {
            T acc = T(0.0);
            for (int j = 0; j < n; ++j) {
                T val = (i == j) ? T(0.0) : (lam[i * n + j] * u2[i * n + j]);
                z[i * n + j] = val;
                acc += val;
            }
            sz[i] = acc;
        }
        double diff = 0.0;
        for (int k = 0; k < n; ++k) {
            for (int i = 0; i < n; ++i) {
                if (k == i) {
                    lam_next[k * n + i] = T(0.0);
                } else {
                    T v_u = -(fwd.w_s[i * n + k] * (sz[i] - z[i * n + k]));
                    lam_next[k * n + i] = g_u_ij[k * n + i] + v_u;
                }
                double d = dual_abs_diff(lam_next[k * n + i], lam[k * n + i]);
                if (d > diff) diff = d;
            }
        }
        for (size_t idx = 0; idx < n2; ++idx) {
            lam[idx] = T(0.5) * lam[idx] + T(0.5) * lam_next[idx];
        }
        if (diff <= tol) break;
    }

    // Backprop from lam* to w_s: v_w[i, k] = -u[k, i] * (sz[i] - z[i, k])
    for (int i = 0; i < n; ++i) {
        T acc = T(0.0);
        for (int j = 0; j < n; ++j) {
            T val = (i == j) ? T(0.0) : (lam[i * n + j] * u2[i * n + j]);
            z[i * n + j] = val;
            acc += val;
        }
        sz[i] = acc;
    }
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            if (i == k) continue;
            g_w_s[i * n + k] += -(sz[i] - z[i * n + k]) * fwd.u_ij[k * n + i];
        }
    }

    // Symmetrize back through w_s[i,j] = (i != j) ? max(0, 0.5*(w[i,j] + w[j,i])) : 0
    // Note: when w_in >= 0 (always true for c_tt^2 or W2/denom), smooth derivative is 0.5*(g_w_s + g_w_s^T) off-diag
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            double sym_v = 0.5 * (val_of(fwd.w_raw[i * n + j]) + val_of(fwd.w_raw[j * n + i]));
            if (sym_v >= 0.0) {
                g_w_out[i * n + j] += T(0.5) * (g_w_s[i * n + j] + g_w_s[j * n + i]);
            }
        }
    }
}

// Explicit template instantiations for double and Dual
template Kikuchi3Result<double> kikuchi3_forward<double>(const double*, int, double, int);
template Kikuchi3Result<Dual>   kikuchi3_forward<Dual>(const Dual*, int, double, int);
template void kikuchi3_vjp_add<double>(const Kikuchi3Result<double>&, const double*, const double*, const double*, const double*, const double*, const double*, double*, double, int);
template void kikuchi3_vjp_add<Dual>(const Kikuchi3Result<Dual>&, const Dual*, const Dual*, const Dual*, const Dual*, const Dual*, const Dual*, Dual*, double, int);

}  // namespace pcfmt
