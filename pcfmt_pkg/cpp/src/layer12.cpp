#include "pcfmt/layer12.hpp"
#include "pcfmt/kikuchi.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace pcfmt {

namespace {

inline void matmul_ao_to_act(
    const double* A, int rows, int M,
    const double* C, int n_act,
    double* out
) {
    if (rows <= 0 || M <= 0 || n_act <= 0) return;
    force_single_thread_blas();
    constexpr int BLOCK_ROWS = 256;
    const int n_blocks = (rows + BLOCK_ROWS - 1) / BLOCK_ROWS;
    const int nthreads = get_num_threads();
    #pragma omp parallel for schedule(static) num_threads(nthreads) if(n_blocks >= 2 && static_cast<size_t>(rows) * M * n_act >= 200000)
    for (int b = 0; b < n_blocks; ++b) {
        const int r0 = b * BLOCK_ROWS;
        const int nr = std::min(BLOCK_ROWS, rows - r0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    nr, n_act, M,
                    1.0, A + static_cast<size_t>(r0) * M, M,
                    C, n_act,
                    0.0, out + static_cast<size_t>(r0) * n_act, n_act);
    }
}

inline void matmul_ao_to_act(
    const double* A, int rows, int M,
    const Dual* C, int n_act,
    Dual* out
) {
    if (rows <= 0 || M <= 0 || n_act <= 0) return;
    const size_t szC = static_cast<size_t>(M) * n_act;
    const size_t szO = static_cast<size_t>(rows) * n_act;
    std::vector<double> Cv(szC), Cd(szC), Ov(szO), Od(szO);
    for (size_t i = 0; i < szC; ++i) { Cv[i] = C[i].v; Cd[i] = C[i].d; }
    matmul_ao_to_act(A, rows, M, Cv.data(), n_act, Ov.data());
    matmul_ao_to_act(A, rows, M, Cd.data(), n_act, Od.data());
    for (size_t i = 0; i < szO; ++i) { out[i] = Dual(Ov[i], Od[i]); }
}

inline void build_B_act_batch(
    const double* C_act, const double* T1,
    int n_chol, int n_mo, int n_act,
    double* B_act
) {
    force_single_thread_blas();
    const int nthreads = get_num_threads();
    const size_t stride_T1 = static_cast<size_t>(n_mo) * n_act;
    const size_t stride_B = static_cast<size_t>(n_act) * n_act;
    #pragma omp parallel for schedule(static) num_threads(nthreads) if(static_cast<size_t>(n_chol) * stride_T1 * n_act >= 200000)
    for (int L = 0; L < n_chol; ++L) {
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                    n_act, n_act, n_mo,
                    1.0, C_act, n_act,
                    T1 + static_cast<size_t>(L) * stride_T1, n_act,
                    0.0, B_act + static_cast<size_t>(L) * stride_B, n_act);
    }
}

inline void build_B_act_batch(
    const Dual* C_act, const Dual* T1,
    int n_chol, int n_mo, int n_act,
    Dual* B_act
) {
    const size_t szC = static_cast<size_t>(n_mo) * n_act;
    const size_t stride_T1 = szC;
    const size_t stride_B = static_cast<size_t>(n_act) * n_act;
    std::vector<double> Cv(szC), Cd(szC);
    for (size_t i = 0; i < szC; ++i) { Cv[i] = C_act[i].v; Cd[i] = C_act[i].d; }

    force_single_thread_blas();
    const int nthreads = get_num_threads();
    #pragma omp parallel for schedule(static) num_threads(nthreads) if(static_cast<size_t>(n_chol) * stride_T1 * n_act >= 200000)
    for (int L = 0; L < n_chol; ++L) {
        std::vector<double> T1v(stride_T1), T1d(stride_T1), Bv(stride_B), Bd(stride_B);
        const Dual* tL = T1 + static_cast<size_t>(L) * stride_T1;
        for (size_t i = 0; i < stride_T1; ++i) { T1v[i] = tL[i].v; T1d[i] = tL[i].d; }
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                    n_act, n_act, n_mo, 1.0, Cv.data(), n_act, T1v.data(), n_act, 0.0, Bv.data(), n_act);
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                    n_act, n_act, n_mo, 1.0, Cd.data(), n_act, T1v.data(), n_act, 0.0, Bd.data(), n_act);
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                    n_act, n_act, n_mo, 1.0, Cv.data(), n_act, T1d.data(), n_act, 1.0, Bd.data(), n_act);
        Dual* bL = B_act + static_cast<size_t>(L) * stride_B;
        for (size_t i = 0; i < stride_B; ++i) bL[i] = Dual(Bv[i], Bd[i]);
    }
}

inline void backprop_T1_GB(
    const double* T1, const double* G_B_sym,
    int n_chol, int n_mo, int n_act,
    double* G_C_act
) {
    // Accumulate sum_L T1[L] (n_mo, n_act) @ G_B_sym[L] (n_act, n_act) deterministically!
    const size_t stride_T1 = static_cast<size_t>(n_mo) * n_act;
    const size_t stride_B = static_cast<size_t>(n_act) * n_act;
    constexpr int TILE_L = 16;
    const int n_tiles = (n_chol + TILE_L - 1) / TILE_L;
    std::vector<double> tile_acc(static_cast<size_t>(n_tiles) * stride_T1, 0.0);

    force_single_thread_blas();
    const int nthreads = get_num_threads();
    #pragma omp parallel for schedule(static) num_threads(nthreads) if(static_cast<size_t>(n_chol) * n_mo * n_act * n_act >= 200000)
    for (int t = 0; t < n_tiles; ++t) {
        int L0 = t * TILE_L;
        int L1 = std::min(n_chol, L0 + TILE_L);
        double* acc = tile_acc.data() + static_cast<size_t>(t) * stride_T1;
        for (int L = L0; L < L1; ++L) {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        n_mo, n_act, n_act,
                        1.0, T1 + static_cast<size_t>(L) * stride_T1, n_act,
                        G_B_sym + static_cast<size_t>(L) * stride_B, n_act,
                        1.0, acc, n_act);
        }
    }
    for (int t = 0; t < n_tiles; ++t) {
        const double* acc = tile_acc.data() + static_cast<size_t>(t) * stride_T1;
        for (size_t i = 0; i < stride_T1; ++i) G_C_act[i] += acc[i];
    }
}

inline void backprop_T1_GB(
    const Dual* T1, const Dual* G_B_sym,
    int n_chol, int n_mo, int n_act,
    Dual* G_C_act
) {
    const size_t stride_T1 = static_cast<size_t>(n_mo) * n_act;
    const size_t stride_B = static_cast<size_t>(n_act) * n_act;
    constexpr int TILE_L = 16;
    const int n_tiles = (n_chol + TILE_L - 1) / TILE_L;
    std::vector<double> acc_v(static_cast<size_t>(n_tiles) * stride_T1, 0.0);
    std::vector<double> acc_d(static_cast<size_t>(n_tiles) * stride_T1, 0.0);

    force_single_thread_blas();
    const int nthreads = get_num_threads();
    #pragma omp parallel for schedule(static) num_threads(nthreads) if(static_cast<size_t>(n_chol) * n_mo * n_act * n_act >= 200000)
    for (int t = 0; t < n_tiles; ++t) {
        int L0 = t * TILE_L;
        int L1 = std::min(n_chol, L0 + TILE_L);
        double* av = acc_v.data() + static_cast<size_t>(t) * stride_T1;
        double* ad = acc_d.data() + static_cast<size_t>(t) * stride_T1;
        std::vector<double> T1v(stride_T1), T1d(stride_T1), GBv(stride_B), GBd(stride_B);
        for (int L = L0; L < L1; ++L) {
            const Dual* tL = T1 + static_cast<size_t>(L) * stride_T1;
            const Dual* gL = G_B_sym + static_cast<size_t>(L) * stride_B;
            for (size_t i = 0; i < stride_T1; ++i) { T1v[i] = tL[i].v; T1d[i] = tL[i].d; }
            for (size_t i = 0; i < stride_B; ++i) { GBv[i] = gL[i].v; GBd[i] = gL[i].d; }
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        n_mo, n_act, n_act, 1.0, T1v.data(), n_act, GBv.data(), n_act, 1.0, av, n_act);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        n_mo, n_act, n_act, 1.0, T1d.data(), n_act, GBv.data(), n_act, 1.0, ad, n_act);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        n_mo, n_act, n_act, 1.0, T1v.data(), n_act, GBd.data(), n_act, 1.0, ad, n_act);
        }
    }
    for (int t = 0; t < n_tiles; ++t) {
        const double* av = acc_v.data() + static_cast<size_t>(t) * stride_T1;
        const double* ad = acc_d.data() + static_cast<size_t>(t) * stride_T1;
        for (size_t i = 0; i < stride_T1; ++i) {
            G_C_act[i].v += av[i];
            G_C_act[i].d += ad[i];
        }
    }
}

}  // namespace

Layer12Engine::Layer12Engine(
    const double* h_ao,
    const double* B_ao,
    int n_chol,
    double e_nuc,
    int n_mo, int n_alpha, int n_beta,
    int n_c, int n_p, int n_s, int n_e
) : n_mo_(n_mo), n_alpha_(n_alpha), n_beta_(n_beta),
    n_c_(n_c), n_p_(n_p), n_s_(n_s), n_e_(n_e),
    n_act_(n_alpha + n_p),
    n_tt_(n_p * (n_p - 1) / 2),
    n_chol_(n_chol),
    e_nuc_(e_nuc),
    h_ao_(h_ao, h_ao + static_cast<size_t>(n_mo) * n_mo),
    B_ao_(B_ao, B_ao + static_cast<size_t>(n_chol) * n_mo * n_mo)
{
    for (int i = 0; i < n_c_; ++i) c_idx_.push_back(i);
    for (int i = 0; i < n_p_; ++i) g_idx_.push_back(n_c_ + i);
    for (int i = 0; i < n_s_; ++i) o_idx_.push_back(n_c_ + n_p_ + i);
    for (int i = 0; i < n_p_; ++i) u_idx_.push_back(n_alpha_ + i);

    // Non-redundant orbital rotations (excluding C-C, O-O, E-E)
    for (int p = 0; p < n_act_; ++p) {
        bool p_in_c = (p < n_c_);
        bool p_in_o = (p >= n_c_ + n_p_ && p < n_c_ + n_p_ + n_s_);
        for (int q = p + 1; q < n_mo_; ++q) {
            bool q_in_c = (q < n_c_);
            bool q_in_o = (q >= n_c_ + n_p_ && q < n_c_ + n_p_ + n_s_);
            if ((p_in_c && q_in_c) || (p_in_o && q_in_o)) continue;
            ku_.push_back(p);
            kv_.push_back(q);
        }
    }
}

template <typename T>
T Layer12Engine::e_spin_core_val_and_grad(
    const T* C_act,
    const T* theta,
    const T* c_tt_utri,
    T* G_C_act,
    T* g_theta,
    T* g_c_tt_utri
) const {
    const int M = n_mo_;
    const int na = n_act_;
    const int np = n_p_;
    const int Lc = n_chol_;
    const size_t na2 = static_cast<size_t>(na) * na;
    const size_t np2 = static_cast<size_t>(np) * np;

    std::fill(G_C_act, G_C_act + static_cast<size_t>(M) * na, T(0.0));
    std::fill(g_theta, g_theta + np, T(0.0));
    std::fill(g_c_tt_utri, g_c_tt_utri + n_tt_, T(0.0));

    // 1. h_C = h_ao @ C_act -> h1e_diag[p] = sum_m C_act[m, p] * h_C[m, p]
    std::vector<T> h_C(static_cast<size_t>(M) * na, T(0.0));
    matmul_ao_to_act(h_ao_.data(), M, M, C_act, na, h_C.data());
    std::vector<T> h1e_diag(na, T(0.0));
    for (int m = 0; m < M; ++m) {
        for (int p = 0; p < na; ++p) {
            h1e_diag[p] += C_act[static_cast<size_t>(m) * na + p] * h_C[static_cast<size_t>(m) * na + p];
        }
    }

    // 2. Active Cholesky vectors B_act (Lc, na, na)
    std::vector<T> T1(static_cast<size_t>(Lc) * M * na, T(0.0));
    matmul_ao_to_act(B_ao_.data(), Lc * M, M, C_act, na, T1.data());
    std::vector<T> B_act(static_cast<size_t>(Lc) * na2, T(0.0));
    build_B_act_batch(C_act, T1.data(), Lc, M, na, B_act.data());

    // 3. J_mat and K_mat on active space
    std::vector<T> j_mat(na2, T(0.0));
    std::vector<T> k_mat(na2, T(0.0));
    for (int L = 0; L < Lc; ++L) {
        const T* BL = B_act.data() + static_cast<size_t>(L) * na2;
        for (int p = 0; p < na; ++p) {
            T bpp = BL[p * na + p];
            for (int q = 0; q < na; ++q) {
                j_mat[p * na + q] += bpp * BL[q * na + q];
                T bpq = BL[p * na + q];
                k_mat[p * na + q] += bpq * bpq;
            }
        }
    }

    // 4. Layer-1 occupations and E0
    std::vector<T> cos_t(np), sin_t(np), n_g(np), n_u(np);
    for (int i = 0; i < np; ++i) {
        cos_t[i] = dual_cos(theta[i]);
        sin_t[i] = dual_sin(theta[i]);
        n_g[i] = cos_t[i] * cos_t[i];
        n_u[i] = sin_t[i] * sin_t[i];
    }

    std::vector<T> n_a0(na, T(0.0)), n_b0(na, T(0.0)), gam0(na, T(0.0));
    for (int c : c_idx_) { n_a0[c] = T(1.0); n_b0[c] = T(1.0); }
    for (int i = 0; i < np; ++i) {
        n_a0[g_idx_[i]] = n_g[i]; n_b0[g_idx_[i]] = n_g[i];
        n_a0[u_idx_[i]] = n_u[i]; n_b0[u_idx_[i]] = n_u[i];
    }
    for (int o : o_idx_) { n_a0[o] = T(1.0); }
    for (int p = 0; p < na; ++p) gam0[p] = n_a0[p] + n_b0[p];

    T e1 = T(0.0);
    for (int p = 0; p < na; ++p) e1 += gam0[p] * h1e_diag[p];

    T e2_all = T(0.0);
    for (int p = 0; p < na; ++p) {
        for (int q = 0; q < na; ++q) {
            e2_all += T(0.5) * gam0[p] * gam0[q] * j_mat[p * na + q]
                    - T(0.5) * (n_a0[p] * n_a0[q] + n_b0[p] * n_b0[q]) * k_mat[p * na + q];
        }
    }

    T e2_corr = T(0.0);
    for (int i = 0; i < np; ++i) {
        int gi = g_idx_[i], ui = u_idx_[i];
        T jgg = j_mat[gi * na + gi];
        T juu = j_mat[ui * na + ui];
        T jgu = j_mat[gi * na + ui];
        T kgu = k_mat[gi * na + ui];
        e2_corr += (n_g[i] - n_g[i] * n_g[i]) * jgg
                 + (n_u[i] - n_u[i] * n_u[i]) * juu
                 - T(4.0) * n_g[i] * n_u[i] * jgu
                 + (T(2.0) * cos_t[i] * sin_t[i] + T(2.0) * n_g[i] * n_u[i]) * kgu;
    }
    T e_spin = T(e_nuc_) + e1 + e2_all + e2_corr;

    // Cotangents
    std::vector<T> g_h1e_diag(na, T(0.0));
    std::vector<T> g_j_mat(na2, T(0.0));
    std::vector<T> g_k_mat(na2, T(0.0));
    std::vector<T> g_gam0(na, T(0.0));
    std::vector<T> g_n_a0(na, T(0.0)), g_n_b0(na, T(0.0));
    std::vector<T> g_cos_t(np, T(0.0)), g_sin_t(np, T(0.0));
    std::vector<T> g_n_g(np, T(0.0)), g_n_u(np, T(0.0));

    // Backprop e1, e2_all, e2_corr
    for (int p = 0; p < na; ++p) {
        g_gam0[p] += h1e_diag[p];
        g_h1e_diag[p] += gam0[p];
    }
    for (int p = 0; p < na; ++p) {
        for (int q = 0; q < na; ++q) {
            T jpq = j_mat[p * na + q];
            T kpq = k_mat[p * na + q];
            g_j_mat[p * na + q] += T(0.5) * gam0[p] * gam0[q];
            g_gam0[p] += T(0.5) * gam0[q] * jpq;
            g_gam0[q] += T(0.5) * gam0[p] * jpq;

            g_k_mat[p * na + q] -= T(0.5) * (n_a0[p] * n_a0[q] + n_b0[p] * n_b0[q]);
            g_n_a0[p] -= T(0.5) * n_a0[q] * kpq;
            g_n_a0[q] -= T(0.5) * n_a0[p] * kpq;
            g_n_b0[p] -= T(0.5) * n_b0[q] * kpq;
            g_n_b0[q] -= T(0.5) * n_b0[p] * kpq;
        }
    }
    for (int i = 0; i < np; ++i) {
        int gi = g_idx_[i], ui = u_idx_[i];
        T jgg = j_mat[gi * na + gi];
        T juu = j_mat[ui * na + ui];
        T jgu = j_mat[gi * na + ui];
        T kgu = k_mat[gi * na + ui];
        g_j_mat[gi * na + gi] += (n_g[i] - n_g[i] * n_g[i]);
        g_j_mat[ui * na + ui] += (n_u[i] - n_u[i] * n_u[i]);
        g_j_mat[gi * na + ui] += -T(4.0) * n_g[i] * n_u[i];
        g_k_mat[gi * na + ui] += (T(2.0) * cos_t[i] * sin_t[i] + T(2.0) * n_g[i] * n_u[i]);

        g_n_g[i] += (T(1.0) - T(2.0) * n_g[i]) * jgg - T(4.0) * n_u[i] * jgu + T(2.0) * n_u[i] * kgu;
        g_n_u[i] += (T(1.0) - T(2.0) * n_u[i]) * juu - T(4.0) * n_g[i] * jgu + T(2.0) * n_g[i] * kgu;
        g_cos_t[i] += T(2.0) * sin_t[i] * kgu;
        g_sin_t[i] += T(2.0) * cos_t[i] * kgu;
    }

    // 5. Layer-2 TT terms (n_p >= 2)
    std::vector<T> g_eri_ugug(np2, T(0.0));
    std::vector<T> g_eri_gguu(np2, T(0.0));

    if (np >= 2) {
        std::vector<T> c_tt(np2, T(0.0)), w_tt(np2, T(0.0));
        int k_idx = 0;
        for (int i = 0; i < np; ++i) {
            for (int j = i + 1; j < np; ++j) {
                T c = c_tt_utri[k_idx++];
                c_tt[i * np + j] = c;
                c_tt[j * np + i] = c;
                w_tt[i * np + j] = c * c;
                w_tt[j * np + i] = c * c;
            }
        }

        auto km = kikuchi3_forward<T>(w_tt.data(), np, 1e-15, 500);

        std::vector<T> eri_ugug(np2, T(0.0)), eri_gguu(np2, T(0.0));
        for (int L = 0; L < Lc; ++L) {
            const T* BL = B_act.data() + static_cast<size_t>(L) * na2;
            for (int i = 0; i < np; ++i) {
                int gi = g_idx_[i], ui = u_idx_[i];
                for (int j = 0; j < np; ++j) {
                    int gj = g_idx_[j], uj = u_idx_[j];
                    eri_ugug[i * np + j] += BL[ui * na + gj] * BL[uj * na + gi];
                    eri_gguu[i * np + j] += BL[gi * na + gj] * BL[ui * na + uj];
                }
            }
        }

        std::vector<T> cc_ss(np2, T(0.0)), cs_sc(np2, T(0.0));
        std::vector<T> v_tt(np2, T(0.0)), h_tt_tri_jk(np2, T(0.0));
        for (int i = 0; i < np; ++i) {
            for (int j = 0; j < np; ++j) {
                cc_ss[i * np + j] = cos_t[i] * cos_t[j] + sin_t[i] * sin_t[j];
                cs_sc[i * np + j] = cos_t[i] * sin_t[j] + sin_t[i] * cos_t[j];
                if (i != j) {
                    v_tt[i * np + j] = T(SQRT3) * (-cc_ss[i * np + j] * eri_ugug[i * np + j]
                                                   + cs_sc[i * np + j] * eri_gguu[i * np + j]);
                    h_tt_tri_jk[i * np + j] = -cc_ss[i * np + j] * eri_gguu[i * np + j]
                                              + cs_sc[i * np + j] * eri_ugug[i * np + j];
                }
            }
        }

        std::vector<T> jk_half(na2, T(0.0));
        for (size_t idx = 0; idx < na2; ++idx) jk_half[idx] = j_mat[idx] - T(0.5) * k_mat[idx];

        std::vector<T> f_tot_diag(na, T(0.0));
        for (int p = 0; p < na; ++p) {
            T s = h1e_diag[p];
            for (int q = 0; q < na; ++q) s += jk_half[p * na + q] * gam0[q];
            f_tot_diag[p] = s;
        }

        std::vector<T> v_grp_g(static_cast<size_t>(na) * np, T(0.0));
        for (int p = 0; p < na; ++p) {
            for (int K = 0; K < np; ++K) {
                v_grp_g[p * np + K] = T(2.0) * n_g[K] * jk_half[p * na + g_idx_[K]]
                                    + T(2.0) * n_u[K] * jk_half[p * na + u_idx_[K]];
            }
        }

        std::vector<T> f_ext_ij_g(np2, T(0.0)), f_ext_ij_u(np2, T(0.0)), de_st_ij(np2, T(0.0));
        std::vector<T> inter_ij(np2, T(0.0)), h_tt_diag(np2, T(0.0));
        for (int i = 0; i < np; ++i) {
            int gi = g_idx_[i], ui = u_idx_[i];
            T intra_i = j_mat[gi * na + ui] - k_mat[gi * na + ui]
                      - n_g[i] * j_mat[gi * na + gi] - n_u[i] * j_mat[ui * na + ui]
                      - T(2.0) * cos_t[i] * sin_t[i] * k_mat[gi * na + ui];
            for (int j = 0; j < np; ++j) {
                f_ext_ij_g[i * np + j] = f_tot_diag[gi] - v_grp_g[gi * np + i] - v_grp_g[gi * np + j];
                f_ext_ij_u[i * np + j] = f_tot_diag[ui] - v_grp_g[ui * np + i] - v_grp_g[ui * np + j];
                de_st_ij[i * np + j] = (T(1.0) - T(2.0) * n_g[i]) * f_ext_ij_g[i * np + j]
                                     + (T(1.0) - T(2.0) * n_u[i]) * f_ext_ij_u[i * np + j]
                                     + intra_i;
                int gj = g_idx_[j], uj = u_idx_[j];
                T nngg = n_g[i] * n_g[j], nngu = n_g[i] * n_u[j];
                T nnug = n_u[i] * n_g[j], nnuu = n_u[i] * n_u[j];
                inter_ij[i * np + j] =
                    (T(1.0) - T(4.0) * nngg) * j_mat[gi * na + gj] + (T(0.5) + T(2.0) * nngg) * k_mat[gi * na + gj]
                  + (T(1.0) - T(4.0) * nngu) * j_mat[gi * na + uj] + (T(0.5) + T(2.0) * nngu) * k_mat[gi * na + uj]
                  + (T(1.0) - T(4.0) * nnug) * j_mat[ui * na + gj] + (T(0.5) + T(2.0) * nnug) * k_mat[ui * na + gj]
                  + (T(1.0) - T(4.0) * nnuu) * j_mat[ui * na + uj] + (T(0.5) + T(2.0) * nnuu) * k_mat[ui * na + uj];
            }
        }
        for (int i = 0; i < np; ++i) {
            for (int j = 0; j < np; ++j) {
                if (i != j) {
                    h_tt_diag[i * np + j] = de_st_ij[i * np + j] + de_st_ij[j * np + i] + inter_ij[i * np + j];
                }
            }
        }

        // Layer-2 energies
        T e_drive_tt = T(0.0), e_diag_tt = T(0.0), e_tri_tt = T(0.0);
        for (size_t idx = 0; idx < np2; ++idx) {
            e_drive_tt += km.p00[idx] * v_tt[idx] * c_tt[idx];
            e_diag_tt += T(0.5) * km.p_edge[idx] * h_tt_diag[idx];
        }
        if (np >= 3) {
            for (int i = 0; i < np; ++i) {
                for (int j = 0; j < np; ++j) {
                    if (j == i) continue;
                    for (int k = 0; k < np; ++k) {
                        if (k == i || k == j) continue;
                        e_tri_tt += km.p000[(i * np + j) * np + k]
                                  * c_tt[i * np + j] * c_tt[i * np + k] * h_tt_tri_jk[j * np + k];
                    }
                }
            }
        }
        e_spin += e_drive_tt + e_diag_tt + e_tri_tt;

        // --- Backward through Layer-2 ---
        std::vector<T> g_p00(np2, T(0.0)), g_p_edge(np2, T(0.0));
        std::vector<T> g_p000(static_cast<size_t>(np) * np2, T(0.0));
        std::vector<T> g_v_tt(np2, T(0.0)), g_h_tt_diag(np2, T(0.0)), g_h_tt_tri(np2, T(0.0));
        std::vector<T> g_c_tt(np2, T(0.0));

        for (size_t idx = 0; idx < np2; ++idx) {
            g_p00[idx]      += v_tt[idx] * c_tt[idx];
            g_v_tt[idx]     += km.p00[idx] * c_tt[idx];
            g_c_tt[idx]     += km.p00[idx] * v_tt[idx];
            g_p_edge[idx]   += T(0.5) * h_tt_diag[idx];
            g_h_tt_diag[idx] += T(0.5) * km.p_edge[idx];
        }
        if (np >= 3) {
            for (int i = 0; i < np; ++i) {
                for (int j = 0; j < np; ++j) {
                    if (j == i) continue;
                    for (int k = 0; k < np; ++k) {
                        if (k == i || k == j) continue;
                        T p3 = km.p000[(i * np + j) * np + k];
                        T cij = c_tt[i * np + j];
                        T cik = c_tt[i * np + k];
                        T hjk = h_tt_tri_jk[j * np + k];
                        g_p000[(i * np + j) * np + k] += cij * cik * hjk;
                        g_c_tt[i * np + j] += p3 * cik * hjk;
                        g_c_tt[i * np + k] += p3 * cij * hjk;
                        g_h_tt_tri[j * np + k] += p3 * cij * cik;
                    }
                }
            }
        }

        // Kikuchi-3 VJP -> g_w_tt -> g_c_tt
        std::vector<T> g_w_tt(np2, T(0.0));
        kikuchi3_vjp_add<T>(km, nullptr, nullptr, g_p00.data(), g_p_edge.data(), nullptr,
                            np >= 3 ? g_p000.data() : nullptr, g_w_tt.data(), 1e-15, 500);
        for (size_t idx = 0; idx < np2; ++idx) {
            g_c_tt[idx] += T(2.0) * c_tt[idx] * g_w_tt[idx];
        }
        k_idx = 0;
        for (int i = 0; i < np; ++i) {
            for (int j = i + 1; j < np; ++j) {
                g_c_tt_utri[k_idx++] = g_c_tt[i * np + j] + g_c_tt[j * np + i];
            }
        }

        // Backprop v_tt & h_tt_tri_jk -> cc_ss, cs_sc, eri_ugug, eri_gguu
        std::vector<T> g_cc_ss(np2, T(0.0)), g_cs_sc(np2, T(0.0));
        for (int i = 0; i < np; ++i) {
            for (int j = 0; j < np; ++j) {
                if (i == j) continue;
                T gv = T(SQRT3) * g_v_tt[i * np + j];
                g_cc_ss[i * np + j]    += -gv * eri_ugug[i * np + j];
                g_eri_ugug[i * np + j] += -gv * cc_ss[i * np + j];
                g_cs_sc[i * np + j]    +=  gv * eri_gguu[i * np + j];
                g_eri_gguu[i * np + j] +=  gv * cs_sc[i * np + j];

                T gh = g_h_tt_tri[i * np + j];
                g_cc_ss[i * np + j]    += -gh * eri_gguu[i * np + j];
                g_eri_gguu[i * np + j] += -gh * cc_ss[i * np + j];
                g_cs_sc[i * np + j]    +=  gh * eri_ugug[i * np + j];
                g_eri_ugug[i * np + j] +=  gh * cs_sc[i * np + j];
            }
        }
        for (int i = 0; i < np; ++i) {
            for (int j = 0; j < np; ++j) {
                T gcc = g_cc_ss[i * np + j];
                T gcs = g_cs_sc[i * np + j];
                g_cos_t[i] += gcc * cos_t[j] + gcs * sin_t[j];
                g_cos_t[j] += gcc * cos_t[i] + gcs * sin_t[i];
                g_sin_t[i] += gcc * sin_t[j] + gcs * cos_t[j];
                g_sin_t[j] += gcc * sin_t[i] + gcs * cos_t[i];
            }
        }

        // Backprop h_tt_diag -> de_st_ij & inter_ij
        std::vector<T> g_de_st(np2, T(0.0)), g_inter(np2, T(0.0));
        for (int i = 0; i < np; ++i) {
            for (int j = 0; j < np; ++j) {
                if (i == j) continue;
                T g = g_h_tt_diag[i * np + j];
                g_de_st[i * np + j] += g;
                g_de_st[j * np + i] += g;
                g_inter[i * np + j] += g;
            }
        }

        // Backprop inter_ij
        for (int i = 0; i < np; ++i) {
            int gi = g_idx_[i], ui = u_idx_[i];
            for (int j = 0; j < np; ++j) {
                T g = g_inter[i * np + j];
                int gj = g_idx_[j], uj = u_idx_[j];
                auto bp_pair = [&](int a, int b, T na_v, T nb_v, T& g_na, T& g_nb) {
                    T ab = na_v * nb_v;
                    g_j_mat[a * na + b] += g * (T(1.0) - T(4.0) * ab);
                    g_k_mat[a * na + b] += g * (T(0.5) + T(2.0) * ab);
                    T g_ab = g * (-T(4.0) * j_mat[a * na + b] + T(2.0) * k_mat[a * na + b]);
                    g_na += g_ab * nb_v;
                    g_nb += g_ab * na_v;
                };
                bp_pair(gi, gj, n_g[i], n_g[j], g_n_g[i], g_n_g[j]);
                bp_pair(gi, uj, n_g[i], n_u[j], g_n_g[i], g_n_u[j]);
                bp_pair(ui, gj, n_u[i], n_g[j], g_n_u[i], g_n_g[j]);
                bp_pair(ui, uj, n_u[i], n_u[j], g_n_u[i], g_n_u[j]);
            }
        }

        // Backprop de_st_ij -> f_ext_ij_g/u, intra_i, f_tot_diag, v_grp_g, jk_half
        std::vector<T> g_f_tot(na, T(0.0));
        std::vector<T> g_v_grp(static_cast<size_t>(na) * np, T(0.0));
        for (int i = 0; i < np; ++i) {
            int gi = g_idx_[i], ui = u_idx_[i];
            T g_intra = T(0.0);
            for (int j = 0; j < np; ++j) {
                T g = g_de_st[i * np + j];
                T gf_g = g * (T(1.0) - T(2.0) * n_g[i]);
                T gf_u = g * (T(1.0) - T(2.0) * n_u[i]);
                g_n_g[i] += -T(2.0) * g * f_ext_ij_g[i * np + j];
                g_n_u[i] += -T(2.0) * g * f_ext_ij_u[i * np + j];

                g_f_tot[gi] += gf_g;
                g_v_grp[gi * np + i] -= gf_g;
                g_v_grp[gi * np + j] -= gf_g;

                g_f_tot[ui] += gf_u;
                g_v_grp[ui * np + i] -= gf_u;
                g_v_grp[ui * np + j] -= gf_u;

                g_intra += g;
            }
            g_j_mat[gi * na + ui] += g_intra;
            g_k_mat[gi * na + ui] += -g_intra - g_intra * T(2.0) * cos_t[i] * sin_t[i];
            g_j_mat[gi * na + gi] += -g_intra * n_g[i];
            g_j_mat[ui * na + ui] += -g_intra * n_u[i];
            g_n_g[i] += -g_intra * j_mat[gi * na + gi];
            g_n_u[i] += -g_intra * j_mat[ui * na + ui];
            g_cos_t[i] += -g_intra * T(2.0) * sin_t[i] * k_mat[gi * na + ui];
            g_sin_t[i] += -g_intra * T(2.0) * cos_t[i] * k_mat[gi * na + ui];
        }

        std::vector<T> g_jk_half(na2, T(0.0));
        for (int p = 0; p < na; ++p) {
            for (int K = 0; K < np; ++K) {
                T gv = g_v_grp[p * np + K];
                int gK = g_idx_[K], uK = u_idx_[K];
                g_n_g[K] += T(2.0) * gv * jk_half[p * na + gK];
                g_jk_half[p * na + gK] += T(2.0) * gv * n_g[K];
                g_n_u[K] += T(2.0) * gv * jk_half[p * na + uK];
                g_jk_half[p * na + uK] += T(2.0) * gv * n_u[K];
            }
        }
        for (int p = 0; p < na; ++p) {
            T gf = g_f_tot[p];
            g_h1e_diag[p] += gf;
            for (int q = 0; q < na; ++q) {
                g_jk_half[p * na + q] += gf * gam0[q];
                g_gam0[q] += gf * jk_half[p * na + q];
            }
        }
        for (size_t idx = 0; idx < na2; ++idx) {
            g_j_mat[idx] += g_jk_half[idx];
            g_k_mat[idx] += -T(0.5) * g_jk_half[idx];
        }
    }

    // Finish g_theta from g_gam0, g_n_a0, g_n_b0, g_n_g, g_n_u, g_cos_t, g_sin_t
    for (int p = 0; p < na; ++p) {
        g_n_a0[p] += g_gam0[p];
        g_n_b0[p] += g_gam0[p];
    }
    for (int i = 0; i < np; ++i) {
        g_n_g[i] += g_n_a0[g_idx_[i]] + g_n_b0[g_idx_[i]];
        g_n_u[i] += g_n_a0[u_idx_[i]] + g_n_b0[u_idx_[i]];
        g_cos_t[i] += T(2.0) * cos_t[i] * g_n_g[i];
        g_sin_t[i] += T(2.0) * sin_t[i] * g_n_u[i];
        g_theta[i] = -g_cos_t[i] * sin_t[i] + g_sin_t[i] * cos_t[i];
    }

    // Symmetrize g_j_mat and g_k_mat for B_act backprop
    std::vector<T> g_j_sym(na2, T(0.0));
    for (int p = 0; p < na; ++p) {
        for (int q = 0; q < na; ++q) {
            g_j_sym[p * na + q] = g_j_mat[p * na + q] + g_j_mat[q * na + p];
        }
    }

    // Assemble G_B_sym[L] = G_B_act[L] + G_B_act[L]^T
    std::vector<T> G_B_sym(static_cast<size_t>(Lc) * na2, T(0.0));
    const int nthreads = get_num_threads();
    #pragma omp parallel for schedule(static) num_threads(nthreads) if(static_cast<size_t>(Lc) * na2 >= 100000)
    for (int L = 0; L < Lc; ++L) {
        const T* BL = B_act.data() + static_cast<size_t>(L) * na2;
        T* GB = G_B_sym.data() + static_cast<size_t>(L) * na2;
        std::vector<T> G_raw(na2, T(0.0));

        for (int p = 0; p < na; ++p) {
            T s_j = T(0.0);
            for (int q = 0; q < na; ++q) {
                s_j += g_j_sym[p * na + q] * BL[q * na + q];
                G_raw[p * na + q] += T(2.0) * g_k_mat[p * na + q] * BL[p * na + q];
            }
            G_raw[p * na + p] += s_j;
        }
        if (np >= 2) {
            for (int i = 0; i < np; ++i) {
                int gi = g_idx_[i], ui = u_idx_[i];
                for (int j = 0; j < np; ++j) {
                    int gj = g_idx_[j], uj = u_idx_[j];
                    T gug = g_eri_ugug[i * np + j];
                    G_raw[ui * na + gj] += gug * BL[uj * na + gi];
                    G_raw[uj * na + gi] += gug * BL[ui * na + gj];
                    T ggg = g_eri_gguu[i * np + j];
                    G_raw[gi * na + gj] += ggg * BL[ui * na + uj];
                    G_raw[ui * na + uj] += ggg * BL[gi * na + gj];
                }
            }
        }
        for (int p = 0; p < na; ++p) {
            for (int q = 0; q < na; ++q) {
                GB[p * na + q] = G_raw[p * na + q] + G_raw[q * na + p];
            }
        }
    }

    // G_C_act = 2 * h_C * diag(g_h1e_diag) + sum_L T1[L] @ G_B_sym[L]
    for (int m = 0; m < M; ++m) {
        for (int p = 0; p < na; ++p) {
            G_C_act[static_cast<size_t>(m) * na + p] = T(2.0) * h_C[static_cast<size_t>(m) * na + p] * g_h1e_diag[p];
        }
    }
    backprop_T1_GB(T1.data(), G_B_sym.data(), Lc, M, na, G_C_act);

    return e_spin;
}

std::pair<double, std::vector<double>> Layer12Engine::value_and_grad(
    const double* p,
    const double* C0
) const {
    const int M = n_mo_;
    const int na = n_act_;
    const int nk = n_kap();
    const double* kap = p;
    const double* theta = p + nk;
    const double* c_tt_utri = p + nk + n_p_;

    bool kap_zero = true;
    for (int k = 0; k < nk; ++k) {
        if (kap[k] != 0.0) { kap_zero = false; break; }
    }

    std::vector<double> C_act(static_cast<size_t>(M) * na, 0.0);
    std::vector<double> A_inv;

    if (kap_zero || nk == 0) {
        for (int m = 0; m < M; ++m) {
            for (int q = 0; q < na; ++q) {
                C_act[static_cast<size_t>(m) * na + q] = C0[static_cast<size_t>(m) * M + q];
            }
        }
    } else {
        std::vector<double> A(static_cast<size_t>(M) * M, 0.0);
        std::vector<double> B_act(static_cast<size_t>(M) * na, 0.0);
        for (int i = 0; i < M; ++i) A[static_cast<size_t>(i) * M + i] = 1.0;
        for (int i = 0; i < na; ++i) B_act[static_cast<size_t>(i) * na + i] = 1.0;
        for (int k = 0; k < nk; ++k) {
            int u = ku_[k], v = kv_[k];
            double val = kap[k];
            A[static_cast<size_t>(u) * M + v] = -0.5 * val;
            A[static_cast<size_t>(v) * M + u] = +0.5 * val;
            if (v < na) B_act[static_cast<size_t>(u) * na + v] = +0.5 * val;
            if (u < na) B_act[static_cast<size_t>(v) * na + u] = -0.5 * val;
        }
        A_inv.assign(static_cast<size_t>(M) * M, 0.0);
        lapack_dinv(M, A.data(), A_inv.data());
        // U_act (M, na) = A_inv (M, M) @ B_act (M, na)
        std::vector<double> U_act(static_cast<size_t>(M) * na, 0.0);
        det_dgemm(CblasNoTrans, CblasNoTrans, M, na, M, 1.0, A_inv.data(), M, B_act.data(), na, 0.0, U_act.data(), na);
        det_dgemm(CblasNoTrans, CblasNoTrans, M, na, M, 1.0, C0, M, U_act.data(), na, 0.0, C_act.data(), na);
    }

    std::vector<double> G_C_act(static_cast<size_t>(M) * na, 0.0);
    std::vector<double> g_theta(n_p_, 0.0), g_c_tt(n_tt_, 0.0);
    double e_val = e_spin_core_val_and_grad<double>(
        C_act.data(), theta, c_tt_utri, G_C_act.data(), g_theta.data(), g_c_tt.data()
    );

    std::vector<double> grad(n_tot(), 0.0);
    if (nk > 0) {
        // G_U_act (M, na) = C0^T (M, M) @ G_C_act (M, na)
        std::vector<double> G_U_act(static_cast<size_t>(M) * na, 0.0);
        det_dgemm(CblasTrans, CblasNoTrans, M, na, M, 1.0, C0, M, G_C_act.data(), na, 0.0, G_U_act.data(), na);

        if (kap_zero) {
            for (int k = 0; k < nk; ++k) {
                int u = ku_[k], v = kv_[k];
                double guv = (v < na) ? G_U_act[static_cast<size_t>(u) * na + v] : 0.0;
                double gvu = (u < na) ? G_U_act[static_cast<size_t>(v) * na + u] : 0.0;
                grad[k] = guv - gvu;
            }
        } else {
            // dU[:, :na] = A^{-1} dK A^{-1}[:, :na]
            // => G_K_raw = (A^{-T} @ G_U_act) @ (A^{-1}[:, :na])^T
            std::vector<double> L_mat(static_cast<size_t>(M) * na, 0.0);
            det_dgemm(CblasTrans, CblasNoTrans, M, na, M, 1.0, A_inv.data(), M, G_U_act.data(), na, 0.0, L_mat.data(), na);
            std::vector<double> R_mat(static_cast<size_t>(M) * na, 0.0);
            for (int i = 0; i < M; ++i) {
                for (int j = 0; j < na; ++j) {
                    R_mat[static_cast<size_t>(i) * na + j] = A_inv[static_cast<size_t>(i) * M + j];
                }
            }
            for (int k = 0; k < nk; ++k) {
                int u = ku_[k], v = kv_[k];
                double guv = 0.0, gvu = 0.0;
                const double* Lu = L_mat.data() + static_cast<size_t>(u) * na;
                const double* Lv = L_mat.data() + static_cast<size_t>(v) * na;
                const double* Ru = R_mat.data() + static_cast<size_t>(u) * na;
                const double* Rv = R_mat.data() + static_cast<size_t>(v) * na;
                for (int j = 0; j < na; ++j) {
                    guv += Lu[j] * Rv[j];
                    gvu += Lv[j] * Ru[j];
                }
                grad[k] = guv - gvu;
            }
        }
    }
    for (int i = 0; i < n_p_; ++i) grad[nk + i] = g_theta[i];
    for (int i = 0; i < n_tt_; ++i) grad[nk + n_p_ + i] = g_c_tt[i];
    return {e_val, grad};
}

std::vector<double> Layer12Engine::hvp(
    const double* p,
    const double* v,
    const double* C0
) const {
    const int M = n_mo_;
    const int na = n_act_;
    const int nk = n_kap();

    // Build skew-symmetric V_K (M x M) from v[:nk]
    std::vector<double> VK(static_cast<size_t>(M) * M, 0.0);
    std::vector<double> VK_act(static_cast<size_t>(M) * na, 0.0);
    for (int k = 0; k < nk; ++k) {
        int u = ku_[k], w = kv_[k];
        double val = v[k];
        VK[static_cast<size_t>(u) * M + w] = val;
        VK[static_cast<size_t>(w) * M + u] = -val;
        if (w < na) VK_act[static_cast<size_t>(u) * na + w] = val;
        if (u < na) VK_act[static_cast<size_t>(w) * na + u] = -val;
    }

    // dC_act = C0 @ VK_act
    std::vector<double> dC_act(static_cast<size_t>(M) * na, 0.0);
    if (nk > 0) {
        det_dgemm(CblasNoTrans, CblasNoTrans, M, na, M, 1.0, C0, M, VK_act.data(), na, 0.0, dC_act.data(), na);
    }

    std::vector<Dual> C_act_d(static_cast<size_t>(M) * na);
    for (int m = 0; m < M; ++m) {
        for (int q = 0; q < na; ++q) {
            C_act_d[static_cast<size_t>(m) * na + q] = Dual(
                C0[static_cast<size_t>(m) * M + q],
                dC_act[static_cast<size_t>(m) * na + q]
            );
        }
    }
    std::vector<Dual> theta_d(n_p_), c_tt_d(n_tt_);
    for (int i = 0; i < n_p_; ++i) theta_d[i] = Dual(p[nk + i], v[nk + i]);
    for (int i = 0; i < n_tt_; ++i) c_tt_d[i] = Dual(p[nk + n_p_ + i], v[nk + n_p_ + i]);

    std::vector<Dual> G_C_act_d(static_cast<size_t>(M) * na);
    std::vector<Dual> g_theta_d(n_p_), g_c_tt_d(n_tt_);
    (void)e_spin_core_val_and_grad<Dual>(
        C_act_d.data(), theta_d.data(), c_tt_d.data(),
        G_C_act_d.data(), g_theta_d.data(), g_c_tt_d.data()
    );

    std::vector<double> hv(n_tot(), 0.0);
    if (nk > 0) {
        std::vector<double> GCv(static_cast<size_t>(M) * na), GCd(static_cast<size_t>(M) * na);
        for (size_t i = 0; i < GCv.size(); ++i) { GCv[i] = G_C_act_d[i].v; GCd[i] = G_C_act_d[i].d; }
        std::vector<double> GUv(static_cast<size_t>(M) * na, 0.0), GUd(static_cast<size_t>(M) * na, 0.0);
        det_dgemm(CblasTrans, CblasNoTrans, M, na, M, 1.0, C0, M, GCv.data(), na, 0.0, GUv.data(), na);
        det_dgemm(CblasTrans, CblasNoTrans, M, na, M, 1.0, C0, M, GCd.data(), na, 0.0, GUd.data(), na);

        // VK_GU = VK @ GUv (M x na)
        std::vector<double> VK_GU(static_cast<size_t>(M) * na, 0.0);
        det_dgemm(CblasNoTrans, CblasNoTrans, M, na, M, 1.0, VK.data(), M, GUv.data(), na, 0.0, VK_GU.data(), na);

        // G_{K, dot}[u, w] = GUd[u, w] (if w<na) + 0.5 * sum_{j<na} GUv[u, j] * VK_act[w, j] - 0.5 * VK_GU[u, w] (if w<na)
        for (int k = 0; k < nk; ++k) {
            int u = ku_[k], w = kv_[k];
            double dot_uw = 0.0, dot_wu = 0.0;
            const double* gu_u = GUv.data() + static_cast<size_t>(u) * na;
            const double* gu_w = GUv.data() + static_cast<size_t>(w) * na;
            const double* vk_u = VK_act.data() + static_cast<size_t>(u) * na;
            const double* vk_w = VK_act.data() + static_cast<size_t>(w) * na;
            for (int j = 0; j < na; ++j) {
                dot_uw += gu_u[j] * vk_w[j];
                dot_wu += gu_w[j] * vk_u[j];
            }
            double g_uw = 0.5 * dot_uw;
            double g_wu = 0.5 * dot_wu;
            if (w < na) g_uw += GUd[static_cast<size_t>(u) * na + w] - 0.5 * VK_GU[static_cast<size_t>(u) * na + w];
            if (u < na) g_wu += GUd[static_cast<size_t>(w) * na + u] - 0.5 * VK_GU[static_cast<size_t>(w) * na + u];
            hv[k] = g_uw - g_wu;
        }
    }
    for (int i = 0; i < n_p_; ++i) hv[nk + i] = g_theta_d[i].d;
    for (int i = 0; i < n_tt_; ++i) hv[nk + n_p_ + i] = g_c_tt_d[i].d;
    return hv;
}

std::vector<double> Layer12Engine::diag_precond(
    const double* C0,
    const double* theta,
    const double* c_tt_utri
) const {
    const int M = n_mo_;
    const int na = n_act_;
    const int np = n_p_;
    const int nk = n_kap();
    const int Lc = n_chol_;

    std::vector<double> p_mono(np, 1.0);
    if (np >= 2) {
        std::vector<double> w_tt(static_cast<size_t>(np) * np, 0.0);
        int k_idx = 0;
        for (int i = 0; i < np; ++i) {
            for (int j = i + 1; j < np; ++j) {
                double w = c_tt_utri[k_idx] * c_tt_utri[k_idx];
                ++k_idx;
                w_tt[i * np + j] = w;
                w_tt[j * np + i] = w;
            }
        }
        p_mono = kikuchi3_forward<double>(w_tt.data(), np, 1e-15, 500).p_mono;
    }

    std::vector<double> gam(M, 0.0);
    for (int c : c_idx_) gam[c] = 2.0;
    for (int i = 0; i < np; ++i) {
        double ng = std::cos(theta[i]); ng *= ng;
        double nu = std::sin(theta[i]); nu *= nu;
        gam[g_idx_[i]] = 2.0 * (p_mono[i] * ng + 0.5 * (1.0 - p_mono[i]));
        gam[u_idx_[i]] = 2.0 * (p_mono[i] * nu + 0.5 * (1.0 - p_mono[i]));
    }
    for (int o : o_idx_) gam[o] = 1.0;

    std::vector<double> C_act(static_cast<size_t>(M) * na, 0.0);
    for (int m = 0; m < M; ++m)
        for (int q = 0; q < na; ++q)
            C_act[static_cast<size_t>(m) * na + q] = C0[static_cast<size_t>(m) * M + q];

    std::vector<double> T1(static_cast<size_t>(Lc) * M * na, 0.0);
    matmul_ao_to_act(B_ao_.data(), Lc * M, M, C_act.data(), na, T1.data());
    std::vector<double> B_act(static_cast<size_t>(Lc) * na * na, 0.0);
    build_B_act_batch(C_act.data(), T1.data(), Lc, M, na, B_act.data());

    std::vector<double> b_j_vec(Lc, 0.0);
    for (int L = 0; L < Lc; ++L) {
        const double* BL = B_act.data() + static_cast<size_t>(L) * na * na;
        double s = 0.0;
        for (int p = 0; p < na; ++p) s += BL[p * na + p] * gam[p];
        b_j_vec[L] = s;
    }
    // J_ao (M x M) = sum_L b_j_vec[L] * B_ao[L]
    std::vector<double> hJ_ao = h_ao_;
    det_dgemv(CblasTrans, Lc, M * M, 1.0, B_ao_.data(), M * M, b_j_vec.data(), 1, 1.0, hJ_ao.data(), 1);

    // h_diag_all[p] = (C0^T @ hJ_ao @ C0)[p, p]
    std::vector<double> tmp_h(static_cast<size_t>(M) * M, 0.0);
    det_dgemm(CblasNoTrans, CblasNoTrans, M, M, M, 1.0, hJ_ao.data(), M, C0, M, 0.0, tmp_h.data(), M);
    std::vector<double> h_diag_all(M, 0.0);
    for (int m = 0; m < M; ++m)
        for (int p = 0; p < M; ++p)
            h_diag_all[p] += C0[static_cast<size_t>(m) * M + p] * tmp_h[static_cast<size_t>(m) * M + p];

    // k_diag_all[p] = sum_{L, r<na} (C0^T @ T1[L])[p, r]^2 * gam[r]
    std::vector<double> k_diag_L(static_cast<size_t>(Lc) * M, 0.0);
    force_single_thread_blas();
    const int nthreads = get_num_threads();
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int L = 0; L < Lc; ++L) {
        std::vector<double> Bma(static_cast<size_t>(M) * na, 0.0);
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                    M, na, M, 1.0, C0, M,
                    T1.data() + static_cast<size_t>(L) * M * na, na,
                    0.0, Bma.data(), na);
        double* kL = k_diag_L.data() + static_cast<size_t>(L) * M;
        for (int p = 0; p < M; ++p) {
            double s = 0.0;
            for (int r = 0; r < na; ++r) {
                double v = Bma[static_cast<size_t>(p) * na + r];
                s += v * v * gam[r];
            }
            kL[p] = s;
        }
    }
    std::vector<double> eps(M, 0.0);
    for (int p = 0; p < M; ++p) {
        double ksum = 0.0;
        for (int L = 0; L < Lc; ++L) ksum += k_diag_L[static_cast<size_t>(L) * M + p];
        eps[p] = h_diag_all[p] - 0.5 * ksum;
    }

    std::vector<double> h_diag(n_tot(), 0.0);
    for (int k = 0; k < nk; ++k) {
        double dg = std::abs(gam[ku_[k]] - gam[kv_[k]]);
        double de = std::abs(eps[kv_[k]] - eps[ku_[k]]);
        h_diag[k] = std::max(std::max(2.0 * dg * de, 0.5 * de), 0.25);
    }
    if (np > 0) {
        // j_act diagonals only needed on g_idx and u_idx
        for (int i = 0; i < np; ++i) {
            int gi = g_idx_[i], ui = u_idx_[i];
            double jgg = 0.0, juu = 0.0;
            for (int L = 0; L < Lc; ++L) {
                const double* BL = B_act.data() + static_cast<size_t>(L) * na * na;
                double bg = BL[gi * na + gi], bu = BL[ui * na + ui];
                jgg += bg * bg;
                juu += bu * bu;
            }
            double de_gu = std::abs(2.0 * (eps[ui] - eps[gi]) + juu - jgg);
            h_diag[nk + i] = std::max(2.0 * de_gu, 0.5);
        }
    }
    if (n_tt_ > 0) {
        int k_idx = 0;
        for (int i = 0; i < np; ++i) {
            double di = std::abs(eps[u_idx_[i]] - eps[g_idx_[i]]);
            for (int j = i + 1; j < np; ++j) {
                double dj = std::abs(eps[u_idx_[j]] - eps[g_idx_[j]]);
                h_diag[nk + np + k_idx] = std::max(2.0 * (di + dj), 0.5);
                ++k_idx;
            }
        }
    }
    return h_diag;
}

Layer12RdmResult Layer12Engine::build_rdms(
    const double* h1e,
    const double* eri,
    const double* theta,
    const double* c_tt_utri
) const {
    Layer12RdmResult out;
    const int M = n_mo_;
    const int na = n_act_;
    const int np = n_p_;
    const size_t M_sz = static_cast<size_t>(M);
    const size_t M2 = M_sz * M_sz;
    const size_t M3 = M2 * M_sz;
    const size_t na_sz = static_cast<size_t>(na);
    const size_t na2 = na_sz * na_sz;
    const size_t na3 = na2 * na_sz;
    const size_t np2 = static_cast<size_t>(np) * np;

    out.n_mo = M;
    out.n_act = na;
    out.n_p = np;

    auto eri_at = [&](int p, int q, int r, int s) -> double {
        return eri[p * M3 + q * M2 + r * M_sz + s];
    };

    std::vector<double> cos_t(np), sin_t(np), n_g(np), n_u(np);
    for (int i = 0; i < np; ++i) {
        cos_t[i] = std::cos(theta[i]);
        sin_t[i] = std::sin(theta[i]);
        n_g[i] = cos_t[i] * cos_t[i];
        n_u[i] = sin_t[i] * sin_t[i];
    }

    std::vector<double> n_a0(na, 0.0), n_b0(na, 0.0), gam0(na, 0.0);
    for (int c : c_idx_) { n_a0[c] = 1.0; n_b0[c] = 1.0; }
    for (int i = 0; i < np; ++i) {
        n_a0[g_idx_[i]] = n_g[i]; n_b0[g_idx_[i]] = n_g[i];
        n_a0[u_idx_[i]] = n_u[i]; n_b0[u_idx_[i]] = n_u[i];
    }
    for (int o : o_idx_) n_a0[o] = 1.0;
    for (int p = 0; p < na; ++p) gam0[p] = n_a0[p] + n_b0[p];

    std::vector<double> j_act(na2, 0.0), k_act(na2, 0.0);
    for (int p = 0; p < na; ++p) {
        for (int q = 0; q < na; ++q) {
            j_act[p * na + q] = eri_at(p, p, q, q);
            k_act[p * na + q] = eri_at(p, q, p, q);
        }
    }

    double e1 = 0.0, e2_all = 0.0, e2_corr = 0.0;
    for (int p = 0; p < na; ++p) e1 += gam0[p] * h1e[p * M_sz + p];
    for (int p = 0; p < na; ++p) {
        for (int q = 0; q < na; ++q) {
            e2_all += 0.5 * gam0[p] * gam0[q] * j_act[p * na + q]
                    - 0.5 * (n_a0[p] * n_a0[q] + n_b0[p] * n_b0[q]) * k_act[p * na + q];
        }
    }
    for (int i = 0; i < np; ++i) {
        int gi = g_idx_[i], ui = u_idx_[i];
        e2_corr += (n_g[i] - n_g[i] * n_g[i]) * j_act[gi * na + gi]
                 + (n_u[i] - n_u[i] * n_u[i]) * j_act[ui * na + ui]
                 - 4.0 * n_g[i] * n_u[i] * j_act[gi * na + ui]
                 + (2.0 * cos_t[i] * sin_t[i] + 2.0 * n_g[i] * n_u[i]) * k_act[gi * na + ui];
    }
    out.e0 = e_nuc_ + e1 + e2_all + e2_corr;

    std::vector<double> c_tt(np2, 0.0), w_tt(np2, 0.0);
    if (np >= 2) {
        int k_idx = 0;
        for (int i = 0; i < np; ++i) {
            for (int j = i + 1; j < np; ++j) {
                double c = c_tt_utri[k_idx++];
                c_tt[i * np + j] = c; c_tt[j * np + i] = c;
                w_tt[i * np + j] = c * c; w_tt[j * np + i] = c * c;
            }
        }
    }
    auto km = kikuchi3_forward<double>(w_tt.data(), np, 1e-15, 500);
    out.p00 = km.p00;
    out.p_edge = km.p_edge;
    out.p_mono = km.p_mono;
    out.p000 = km.p000;

    out.v_tt.assign(np2, 0.0);
    out.h_tt_diag.assign(np2, 0.0);
    out.h_tt_tri_jk.assign(np2, 0.0);

    if (np >= 2) {
        std::vector<double> f_tot_diag(na, 0.0);
        for (int p = 0; p < na; ++p) {
            double s = h1e[p * M_sz + p];
            for (int q = 0; q < na; ++q) s += (j_act[p * na + q] - 0.5 * k_act[p * na + q]) * gam0[q];
            f_tot_diag[p] = s;
        }
        std::vector<double> v_grp_g(static_cast<size_t>(na) * np, 0.0);
        for (int p = 0; p < na; ++p) {
            for (int K = 0; K < np; ++K) {
                int gK = g_idx_[K], uK = u_idx_[K];
                v_grp_g[p * np + K] = 2.0 * n_g[K] * (j_act[p * na + gK] - 0.5 * k_act[p * na + gK])
                                    + 2.0 * n_u[K] * (j_act[p * na + uK] - 0.5 * k_act[p * na + uK]);
            }
        }
        std::vector<double> de_st_ij(np2, 0.0), inter_ij(np2, 0.0);
        for (int i = 0; i < np; ++i) {
            int gi = g_idx_[i], ui = u_idx_[i];
            double intra_i = j_act[gi * na + ui] - k_act[gi * na + ui]
                           - n_g[i] * j_act[gi * na + gi] - n_u[i] * j_act[ui * na + ui]
                           - 2.0 * cos_t[i] * sin_t[i] * k_act[gi * na + ui];
            for (int j = 0; j < np; ++j) {
                int gj = g_idx_[j], uj = u_idx_[j];
                double cc_ss = cos_t[i] * cos_t[j] + sin_t[i] * sin_t[j];
                double cs_sc = cos_t[i] * sin_t[j] + sin_t[i] * cos_t[j];
                if (i != j) {
                    double e_ug = eri_at(ui, gj, uj, gi);
                    double e_gg = eri_at(gi, gj, ui, uj);
                    out.v_tt[i * np + j] = SQRT3 * (-cc_ss * e_ug + cs_sc * e_gg);
                    out.h_tt_tri_jk[i * np + j] = -cc_ss * e_gg + cs_sc * e_ug;
                }
                double fg = f_tot_diag[gi] - v_grp_g[gi * np + i] - v_grp_g[gi * np + j];
                double fu = f_tot_diag[ui] - v_grp_g[ui * np + i] - v_grp_g[ui * np + j];
                de_st_ij[i * np + j] = (1.0 - 2.0 * n_g[i]) * fg + (1.0 - 2.0 * n_u[i]) * fu + intra_i;
                double nngg = n_g[i] * n_g[j], nngu = n_g[i] * n_u[j];
                double nnug = n_u[i] * n_g[j], nnuu = n_u[i] * n_u[j];
                inter_ij[i * np + j] =
                    (1.0 - 4.0 * nngg) * j_act[gi * na + gj] + (0.5 + 2.0 * nngg) * k_act[gi * na + gj]
                  + (1.0 - 4.0 * nngu) * j_act[gi * na + uj] + (0.5 + 2.0 * nngu) * k_act[gi * na + uj]
                  + (1.0 - 4.0 * nnug) * j_act[ui * na + gj] + (0.5 + 2.0 * nnug) * k_act[ui * na + gj]
                  + (1.0 - 4.0 * nnuu) * j_act[ui * na + uj] + (0.5 + 2.0 * nnuu) * k_act[ui * na + uj];
            }
        }
        double e_drive = 0.0, e_diag = 0.0, e_tri = 0.0;
        for (int i = 0; i < np; ++i) {
            for (int j = 0; j < np; ++j) {
                if (i != j) {
                    out.h_tt_diag[i * np + j] = de_st_ij[i * np + j] + de_st_ij[j * np + i] + inter_ij[i * np + j];
                    e_drive += out.p00[i * np + j] * out.v_tt[i * np + j] * c_tt[i * np + j];
                    e_diag += 0.5 * out.p_edge[i * np + j] * out.h_tt_diag[i * np + j];
                }
            }
        }
        if (np >= 3) {
            for (int i = 0; i < np; ++i)
                for (int j = 0; j < np; ++j) if (j != i)
                    for (int k = 0; k < np; ++k) if (k != i && k != j)
                        e_tri += out.p000[(i * np + j) * np + k] * c_tt[i * np + j] * c_tt[i * np + k] * out.h_tt_tri_jk[j * np + k];
        }
        out.e_spin = out.e0 + e_drive + e_diag + e_tri;
    } else {
        out.e_spin = out.e0;
    }

    // 1-RDM (full M)
    out.n_as.assign(M, 0.0);
    out.n_bs.assign(M, 0.0);
    out.gam_s.assign(M, 0.0);
    for (int c : c_idx_) { out.n_as[c] = 1.0; out.n_bs[c] = 1.0; }
    for (int i = 0; i < np; ++i) {
        double pm = out.p_mono[i];
        double ngs = pm * n_g[i] + 0.5 * (1.0 - pm);
        double nus = pm * n_u[i] + 0.5 * (1.0 - pm);
        out.n_as[g_idx_[i]] = ngs; out.n_bs[g_idx_[i]] = ngs;
        out.n_as[u_idx_[i]] = nus; out.n_bs[u_idx_[i]] = nus;
    }
    for (int o : o_idx_) out.n_as[o] = 1.0;
    for (int p = 0; p < M; ++p) out.gam_s[p] = out.n_as[p] + out.n_bs[p];

    // Active 2-RDM Gamma_s_act (na, na, na, na)
    out.Gamma_s_act.assign(na2 * na2, 0.0);
    auto G_at = [&](int p, int q, int r, int s) -> double& {
        return out.Gamma_s_act[p * na3 + q * na2 + r * na_sz + s];
    };

    std::vector<double> coul(na2, 0.0), exch(na2, 0.0);
    for (int p = 0; p < na; ++p) {
        for (int q = 0; q < na; ++q) {
            coul[p * na + q] = out.gam_s[p] * out.gam_s[q];
            exch[p * na + q] = -(out.n_as[p] * out.n_as[q] + out.n_bs[p] * out.n_bs[q]);
        }
    }

    if (np >= 2) {
        std::vector<int> p_orbs(2 * np), p_ids(2 * np);
        std::vector<double> n_p0(2 * np);
        for (int i = 0; i < np; ++i) {
            p_orbs[i] = g_idx_[i];      p_ids[i] = i;      n_p0[i] = n_g[i];
            p_orbs[np + i] = u_idx_[i]; p_ids[np + i] = i; n_p0[np + i] = n_u[i];
        }
        for (int a = 0; a < 2 * np; ++a) {
            int I = p_ids[a], oa = p_orbs[a];
            double pI = out.p_mono[I], npa = n_p0[a];
            for (int b = 0; b < 2 * np; ++b) {
                int J = p_ids[b], ob = p_orbs[b];
                if (I == J) continue;
                double pJ = out.p_mono[J], npb = n_p0[b];
                double pIJ00 = out.p00[I * np + J], pIJe = out.p_edge[I * np + J];
                double cc = 4.0 * pIJ00 * npa * npb + 2.0 * (pI - pIJ00) * npa
                          + 2.0 * (pJ - pIJ00) * npb + (1.0 - pI - pJ + pIJ00);
                coul[oa * na + ob] = cc;
                exch[oa * na + ob] = -0.5 * cc + pIJe;
            }
        }
    }

    // Zero same-group entries
    for (int p = 0; p < na; ++p) { coul[p * na + p] = 0.0; exch[p * na + p] = 0.0; }
    for (int i = 0; i < np; ++i) {
        int gi = g_idx_[i], ui = u_idx_[i];
        coul[gi * na + ui] = 0.0; coul[ui * na + gi] = 0.0;
        exch[gi * na + ui] = 0.0; exch[ui * na + gi] = 0.0;
    }

    for (int p = 0; p < na; ++p) {
        for (int q = 0; q < na; ++q) {
            G_at(p, p, q, q) += coul[p * na + q];
            G_at(p, q, q, p) += exch[p * na + q];
        }
    }

    for (int c : c_idx_) G_at(c, c, c, c) = 2.0;
    for (int i = 0; i < np; ++i) {
        int gi = g_idx_[i], ui = u_idx_[i];
        double pm = out.p_mono[i], omp = 1.0 - pm;
        G_at(gi, gi, gi, gi) = 2.0 * pm * n_g[i];
        G_at(ui, ui, ui, ui) = 2.0 * pm * n_u[i];
        double vgu = 2.0 * pm * cos_t[i] * sin_t[i];
        G_at(gi, ui, gi, ui) = vgu;
        G_at(ui, gi, ui, gi) = vgu;
        G_at(gi, gi, ui, ui) = omp;
        G_at(ui, ui, gi, gi) = omp;
        G_at(gi, ui, ui, gi) = -omp;
        G_at(ui, gi, gi, ui) = -omp;
    }

    if (np >= 2) {
        std::vector<double> B_ij(np2, 0.0);
        if (np >= 3) {
            for (int i = 0; i < np; ++i) {
                for (int j = 0; j < np; ++j) {
                    if (i == j) continue;
                    double s = 0.0;
                    for (int k = 0; k < np; ++k) {
                        if (k == i || k == j) continue;
                        s += out.p000[(i * np + j) * np + k] * c_tt[i * np + k] * c_tt[j * np + k];
                    }
                    B_ij[i * np + j] = 2.0 * s;
                }
            }
        }
        for (int i = 0; i < np; ++i) {
            int gi = g_idx_[i], ui = u_idx_[i];
            for (int j = 0; j < np; ++j) {
                if (i == j) continue;
                int gj = g_idx_[j], uj = u_idx_[j];
                double Aij = 2.0 * SQRT3 * out.p00[i * np + j] * c_tt[i * np + j];
                double Bij = B_ij[i * np + j];
                double cc_ss = cos_t[i] * cos_t[j] + sin_t[i] * sin_t[j];
                double cs_sc = cos_t[i] * sin_t[j] + sin_t[i] * cos_t[j];
                double v_ug = -0.5 * Aij * cc_ss + 0.5 * Bij * cs_sc;
                double v_gg = +0.5 * Aij * cs_sc - 0.5 * Bij * cc_ss;
                G_at(ui, gj, uj, gi) += v_ug;
                G_at(gi, uj, gj, ui) += v_ug;
                G_at(gi, gj, uj, ui) += v_gg;
                G_at(ui, uj, gj, gi) += v_gg;
            }
        }
    }

    // e_spin_rdm and s2_spin
    double e_rdm = e_nuc_;
    for (int p = 0; p < na; ++p) e_rdm += out.gam_s[p] * h1e[p * M_sz + p];
    double e2_rdm = 0.0, tr_ex = 0.0;
    for (int p = 0; p < na; ++p) {
        for (int q = 0; q < na; ++q) {
            tr_ex += G_at(p, q, q, p);
            for (int r = 0; r < na; ++r) {
                for (int s = 0; s < na; ++s) {
                    e2_rdm += G_at(p, q, r, s) * eri_at(p, q, r, s);
                }
            }
        }
    }
    out.e_spin_rdm = e_rdm + 0.5 * e2_rdm;
    double n_tot_e = static_cast<double>(n_alpha_ + n_beta_);
    out.s2_spin = -0.25 * n_tot_e * (n_tot_e - 4.0) - 0.5 * tr_ex;

    // f_gen (M, M) = h1e[:, :na]*gam_s[:na] + sum_{r,s,t<na} eri[p,r,s,t]*Gamma_act[q,r,s,t]
    out.f_gen.assign(M2, 0.0);
    if (na > 0) {
        // Pack eri_sub (M, na^3) and multiply with Gamma_act^T (na^3, na) -> ONE det_dgemm!
        std::vector<double> eri_sub(M_sz * na3, 0.0);
        const int nthreads = get_num_threads();
        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int p = 0; p < M; ++p) {
            double* row = eri_sub.data() + static_cast<size_t>(p) * na3;
            for (int r = 0; r < na; ++r) {
                for (int s = 0; s < na; ++s) {
                    const double* src = eri + (p * M3 + r * M2 + s * M_sz);
                    std::memcpy(row + (r * na2 + s * na_sz), src, sizeof(double) * na);
                }
            }
        }
        std::vector<double> fg_act(M_sz * na_sz, 0.0);
        det_dgemm(CblasNoTrans, CblasTrans,
                  M, na, static_cast<int>(na3),
                  1.0, eri_sub.data(), static_cast<int>(na3),
                  out.Gamma_s_act.data(), static_cast<int>(na3),
                  0.0, fg_act.data(), na);
        for (int p = 0; p < M; ++p) {
            for (int q = 0; q < na; ++q) {
                out.f_gen[p * M_sz + q] = h1e[p * M_sz + q] * out.gam_s[q] + fg_act[p * na_sz + q];
            }
        }
    }

    // f_virt_avg, f_virt_a, f_virt_b across all M orbitals
    out.f_virt_avg.assign(M2, 0.0);
    out.f_virt_a.assign(M2, 0.0);
    out.f_virt_b.assign(M2, 0.0);
    const int nthreads = get_num_threads();
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int p = 0; p < M; ++p) {
        for (int q = 0; q < M; ++q) {
            double j_val = 0.0, ka_val = 0.0, kb_val = 0.0;
            for (int r = 0; r < na; ++r) {
                j_val += out.gam_s[r] * eri_at(p, q, r, r);
                double k_prrq = eri_at(p, r, r, q);
                ka_val += out.n_as[r] * k_prrq;
                kb_val += out.n_bs[r] * k_prrq;
            }
            double hpq = h1e[p * M_sz + q];
            out.f_virt_avg[p * M_sz + q] = hpq + j_val - 0.5 * (ka_val + kb_val);
            out.f_virt_a[p * M_sz + q] = hpq + j_val - ka_val;
            out.f_virt_b[p * M_sz + q] = hpq + j_val - kb_val;
        }
    }

    return out;
}

template double Layer12Engine::e_spin_core_val_and_grad<double>(const double*, const double*, const double*, double*, double*, double*) const;
template Dual   Layer12Engine::e_spin_core_val_and_grad<Dual>(const Dual*, const Dual*, const Dual*, Dual*, Dual*, Dual*) const;

}  // namespace pcfmt
