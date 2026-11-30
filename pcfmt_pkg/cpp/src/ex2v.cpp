#include "pcfmt/ex2v.hpp"
#include "pcfmt/common.hpp"

#include <cstring>

namespace pcfmt {

std::pair<double, std::vector<double>> ex2v_value_and_grad_kappa(
    const double* M,
    int n_ao, int n_e,
    const double* C_act,
    int n_act,
    const double* B_ao,
    int n_chol
) {
    if (n_e < 2) {
        return {0.0, {}};
    }
    const int n_kap = n_e * (n_e - 1) / 2;
    const size_t n_ao_sz = static_cast<size_t>(n_ao);
    const size_t n_e_sz = static_cast<size_t>(n_e);
    const size_t n_act_sz = static_cast<size_t>(n_act);

    // t_e (n_chol * n_ao, n_e) = B_ao (n_chol * n_ao, n_ao) @ M (n_ao, n_e)
    std::vector<double> t_e(static_cast<size_t>(n_chol) * n_ao_sz * n_e_sz, 0.0);
    det_dgemm(CblasNoTrans, CblasNoTrans,
              n_chol * n_ao, n_e, n_ao,
              1.0, B_ao, n_ao, M, n_e, 0.0, t_e.data(), n_e);

    // B_ee[L] (n_e, n_e) = t_e[L]^T @ M
    // B_ea[L] (n_e, n_act) = t_e[L]^T @ C_act
    std::vector<double> B_ee(static_cast<size_t>(n_chol) * n_e_sz * n_e_sz, 0.0);
    std::vector<double> B_ea(static_cast<size_t>(n_chol) * n_e_sz * n_act_sz, 0.0);

    force_single_thread_blas();
    const int nthreads = get_num_threads();
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int L = 0; L < n_chol; ++L) {
        const double* teL = t_e.data() + static_cast<size_t>(L) * n_ao_sz * n_e_sz;
        double* BeeL = B_ee.data() + static_cast<size_t>(L) * n_e_sz * n_e_sz;
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                    n_e, n_e, n_ao, 1.0, teL, n_e, M, n_e, 0.0, BeeL, n_e);
        if (n_act > 0) {
            double* BeaL = B_ea.data() + static_cast<size_t>(L) * n_e_sz * n_act_sz;
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                        n_e, n_act, n_ao, 1.0, teL, n_e, C_act, n_act, 0.0, BeaL, n_act);
        }
    }

    // K_ee[a, b] = sum_L B_ee[L, a, b]^2; K_ea[a, p] = sum_L B_ea[L, a, p]^2
    std::vector<double> K_ee(n_e_sz * n_e_sz, 0.0);
    std::vector<double> K_ea(n_e_sz * n_act_sz, 0.0);
    for (int L = 0; L < n_chol; ++L) {
        const double* BeeL = B_ee.data() + static_cast<size_t>(L) * n_e_sz * n_e_sz;
        for (size_t i = 0; i < n_e_sz * n_e_sz; ++i) K_ee[i] += BeeL[i] * BeeL[i];
        if (n_act > 0) {
            const double* BeaL = B_ea.data() + static_cast<size_t>(L) * n_e_sz * n_act_sz;
            for (size_t i = 0; i < n_e_sz * n_act_sz; ++i) K_ea[i] += BeaL[i] * BeaL[i];
        }
    }

    double J_val = 0.0;
    for (double v : K_ee) J_val += v * v;
    double J_ea = 0.0;
    for (double v : K_ea) J_ea += v * v;
    J_val += 2.0 * J_ea;

    // M_tot[a, b] = sum_{L, c} (B_ee[L, a, c] * K_ee[a, c]) * B_ee[L, b, c]
    //             + sum_{L, p} (B_ea[L, a, p] * K_ea[a, p]) * B_ea[L, b, p]
    // Transpose (L, a, c) -> (a, L*c) or accumulate per-L deterministically!
    std::vector<double> W_ee(static_cast<size_t>(n_chol) * n_e_sz * n_e_sz, 0.0);
    for (int L = 0; L < n_chol; ++L) {
        const double* BeeL = B_ee.data() + static_cast<size_t>(L) * n_e_sz * n_e_sz;
        double* WeeL = W_ee.data() + static_cast<size_t>(L) * n_e_sz * n_e_sz;
        for (size_t i = 0; i < n_e_sz * n_e_sz; ++i) WeeL[i] = BeeL[i] * K_ee[i];
    }

    // Notice B_ee[L] is symmetric: M_tot = sum_L W_ee[L] @ B_ee[L]^T
    // Better: reshape (n_chol, n_e, n_e) with transposed axes? Or accumulate per-L in fixed order!
    std::vector<double> M_tot(n_e_sz * n_e_sz, 0.0);
    std::vector<double> M_L(static_cast<size_t>(n_chol) * n_e_sz * n_e_sz, 0.0);
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int L = 0; L < n_chol; ++L) {
        const double* WeeL = W_ee.data() + static_cast<size_t>(L) * n_e_sz * n_e_sz;
        const double* BeeL = B_ee.data() + static_cast<size_t>(L) * n_e_sz * n_e_sz;
        double* ML = M_L.data() + static_cast<size_t>(L) * n_e_sz * n_e_sz;
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    n_e, n_e, n_e, 1.0, WeeL, n_e, BeeL, n_e, 0.0, ML, n_e);
        if (n_act > 0) {
            const double* BeaL = B_ea.data() + static_cast<size_t>(L) * n_e_sz * n_act_sz;
            std::vector<double> WeaL(n_e_sz * n_act_sz);
            for (size_t i = 0; i < n_e_sz * n_act_sz; ++i) WeaL[i] = BeaL[i] * K_ea[i];
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        n_e, n_e, n_act, 1.0, WeaL.data(), n_act, BeaL, n_act, 1.0, ML, n_e);
        }
    }
    for (int L = 0; L < n_chol; ++L) {
        const double* ML = M_L.data() + static_cast<size_t>(L) * n_e_sz * n_e_sz;
        for (size_t i = 0; i < n_e_sz * n_e_sz; ++i) M_tot[i] += ML[i];
    }

    std::vector<double> grad_kap(n_kap);
    int idx = 0;
    for (int a = 0; a < n_e; ++a) {
        for (int b = a + 1; b < n_e; ++b) {
            grad_kap[idx++] = -8.0 * (M_tot[a * n_e_sz + b] - M_tot[b * n_e_sz + a]);
        }
    }
    return {J_val, grad_kap};
}

std::pair<double, std::vector<double>> ex2v_cayley_value_and_grad(
    const double* kap,
    int n_ek,
    const double* Bee_c,
    int n_c_ee,
    const double* Bea_tc,
    int n_c_ea,
    int n_act
) {
    const int n_kap = n_ek * (n_ek - 1) / 2;
    if (n_ek < 2) {
        return {0.0, {}};
    }
    const size_t ne = static_cast<size_t>(n_ek);
    const size_t ne2 = ne * ne;

    // Build A = I - 0.5 K, B = I + 0.5 K, A_inv = inv(A), U_loc = A_inv @ B
    std::vector<double> A(ne2, 0.0), B(ne2, 0.0);
    for (int i = 0; i < n_ek; ++i) {
        A[i * ne + i] = 1.0;
        B[i * ne + i] = 1.0;
    }
    int idx = 0;
    for (int i = 0; i < n_ek; ++i) {
        for (int j = i + 1; j < n_ek; ++j) {
            double k = kap[idx++];
            A[i * ne + j] = -0.5 * k;
            A[j * ne + i] = +0.5 * k;
            B[i * ne + j] = +0.5 * k;
            B[j * ne + i] = -0.5 * k;
        }
    }

    std::vector<double> A_inv(ne2, 0.0), U_loc(ne2, 0.0);
    lapack_dinv(n_ek, A.data(), A_inv.data());
    det_dgemm(CblasNoTrans, CblasNoTrans, n_ek, n_ek, n_ek,
              1.0, A_inv.data(), n_ek, B.data(), n_ek, 0.0, U_loc.data(), n_ek);

    // Transform Bee_c (n_c_ee, n_ek, n_ek) -> Bee[L] = U_loc^T @ Bee_c[L] @ U_loc (fused L1-cached OpenMP!)
    std::vector<double> Bee(static_cast<size_t>(n_c_ee) * ne2, 0.0);
    force_single_thread_blas();
    const int nthreads = get_num_threads();
    #pragma omp parallel num_threads(nthreads) if(static_cast<size_t>(n_c_ee) * ne2 * ne >= 500000)
    {
        std::vector<double> t1L(ne2, 0.0);
        #pragma omp for schedule(static)
        for (int L = 0; L < n_c_ee; ++L) {
            const double* BcL = Bee_c + static_cast<size_t>(L) * ne2;
            double* BeeL = Bee.data() + static_cast<size_t>(L) * ne2;
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        n_ek, n_ek, n_ek, 1.0, BcL, n_ek, U_loc.data(), n_ek, 0.0, t1L.data(), n_ek);
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                        n_ek, n_ek, n_ek, 1.0, U_loc.data(), n_ek, t1L.data(), n_ek, 0.0, BeeL, n_ek);
        }
    }

    // K_ee[i, j] = sum_L Bee[L, i, j]^2
    std::vector<double> K_ee(ne2, 0.0);
    for (int L = 0; L < n_c_ee; ++L) {
        const double* BeeL = Bee.data() + static_cast<size_t>(L) * ne2;
        for (size_t p = 0; p < ne2; ++p) K_ee[p] += BeeL[p] * BeeL[p];
    }
    double J_v = 0.0;
    for (double v : K_ee) J_v += v * v;

    // Deterministic fixed-tile OpenMP accumulation of M_tot = sum_L (Bee[L]*K_ee)^T @ Bee[L]
    std::vector<double> M_tot(ne2, 0.0);
    constexpr int TILE_L = 16;
    const int n_tiles_ee = (n_c_ee + TILE_L - 1) / TILE_L;
    std::vector<double> M_tiles_ee(static_cast<size_t>(n_tiles_ee) * ne2, 0.0);
    #pragma omp parallel num_threads(nthreads) if(static_cast<size_t>(n_c_ee) * ne2 * ne >= 500000)
    {
        std::vector<double> WeeL(ne2, 0.0);
        #pragma omp for schedule(static)
        for (int t = 0; t < n_tiles_ee; ++t) {
            const int L0 = t * TILE_L;
            const int L1 = std::min(n_c_ee, L0 + TILE_L);
            double* Mt = M_tiles_ee.data() + static_cast<size_t>(t) * ne2;
            for (int L = L0; L < L1; ++L) {
                const double* BeeL = Bee.data() + static_cast<size_t>(L) * ne2;
                for (size_t p = 0; p < ne2; ++p) WeeL[p] = BeeL[p] * K_ee[p];
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                            n_ek, n_ek, n_ek, 1.0, WeeL.data(), n_ek, BeeL, n_ek, 1.0, Mt, n_ek);
            }
        }
    }
    for (int t = 0; t < n_tiles_ee; ++t) {
        const double* Mt = M_tiles_ee.data() + static_cast<size_t>(t) * ne2;
        for (size_t p = 0; p < ne2; ++p) M_tot[p] += Mt[p];
    }

    if (n_act > 0 && n_c_ea > 0) {
        const size_t n_ae = static_cast<size_t>(n_act) * ne;
        const size_t rows_ea = static_cast<size_t>(n_c_ea) * n_act;
        std::vector<double> Bea_t(rows_ea * ne, 0.0);
        #pragma omp parallel for schedule(static) num_threads(nthreads) if(rows_ea * ne * ne >= 500000)
        for (int L = 0; L < n_c_ea; ++L) {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        n_act, n_ek, n_ek,
                        1.0, Bea_tc + static_cast<size_t>(L) * n_ae, n_ek,
                        U_loc.data(), n_ek,
                        0.0, Bea_t.data() + static_cast<size_t>(L) * n_ae, n_ek);
        }

        std::vector<double> K_ea(n_ae, 0.0);
        for (int L = 0; L < n_c_ea; ++L) {
            const double* BL = Bea_t.data() + static_cast<size_t>(L) * n_ae;
            for (size_t p = 0; p < n_ae; ++p) K_ea[p] += BL[p] * BL[p];
        }
        double J_ea = 0.0;
        for (double v : K_ea) J_ea += v * v;
        J_v += 2.0 * J_ea;

        const int n_tiles_ea = (n_c_ea + TILE_L - 1) / TILE_L;
        std::vector<double> M_tiles_ea(static_cast<size_t>(n_tiles_ea) * ne2, 0.0);
        #pragma omp parallel num_threads(nthreads) if(rows_ea * ne * ne >= 500000)
        {
            std::vector<double> WeaL(n_ae, 0.0);
            #pragma omp for schedule(static)
            for (int t = 0; t < n_tiles_ea; ++t) {
                const int L0 = t * TILE_L;
                const int L1 = std::min(n_c_ea, L0 + TILE_L);
                double* Mt = M_tiles_ea.data() + static_cast<size_t>(t) * ne2;
                for (int L = L0; L < L1; ++L) {
                    const double* BL = Bea_t.data() + static_cast<size_t>(L) * n_ae;
                    for (size_t p = 0; p < n_ae; ++p) WeaL[p] = BL[p] * K_ea[p];
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                                n_ek, n_ek, n_act, 1.0, WeaL.data(), n_ek, BL, n_ek, 1.0, Mt, n_ek);
                }
            }
        }
        for (int t = 0; t < n_tiles_ea; ++t) {
            const double* Mt = M_tiles_ea.data() + static_cast<size_t>(t) * ne2;
            for (size_t p = 0; p < ne2; ++p) M_tot[p] += Mt[p];
        }
    }

    // H_skew = 4 * (M_tot - M_tot^T), G_K = A_inv @ H_skew @ A_inv^T, grad = 2 * G_K[iu, ju]
    std::vector<double> H_skew(ne2, 0.0), tmp(ne2, 0.0), G_K(ne2, 0.0);
    for (int i = 0; i < n_ek; ++i) {
        for (int j = 0; j < n_ek; ++j) {
            H_skew[i * ne + j] = 4.0 * (M_tot[i * ne + j] - M_tot[j * ne + i]);
        }
    }
    det_dgemm(CblasNoTrans, CblasNoTrans, n_ek, n_ek, n_ek,
              1.0, A_inv.data(), n_ek, H_skew.data(), n_ek, 0.0, tmp.data(), n_ek);
    det_dgemm(CblasNoTrans, CblasTrans, n_ek, n_ek, n_ek,
              1.0, tmp.data(), n_ek, A_inv.data(), n_ek, 0.0, G_K.data(), n_ek);

    std::vector<double> grad(n_kap);
    idx = 0;
    for (int i = 0; i < n_ek; ++i) {
        for (int j = i + 1; j < n_ek; ++j) {
            grad[idx++] = 2.0 * G_K[i * ne + j];
        }
    }
    return {-J_v, grad};
}

}  // namespace pcfmt
