#include "pcfmt/cholesky.hpp"
#include "pcfmt/common.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace pcfmt {

CholeskyResult cholesky_eri_exact(
    const double* eri_ao,
    int n_ao,
    double tol,
    int pad_multiple
) {
    CholeskyResult res;
    res.n_ao = n_ao;
    if (n_ao <= 0) return res;

    const int n_pair = n_ao * (n_ao + 1) / 2;
    std::vector<int> pi(n_pair), pj(n_pair);
    int idx = 0;
    for (int i = 0; i < n_ao; ++i) {
        for (int j = 0; j <= i; ++j) {
            pi[idx] = i;
            pj[idx] = j;
            ++idx;
        }
    }

    const size_t M = static_cast<size_t>(n_ao);
    const size_t M2 = M * M;
    const size_t M3 = M2 * M;

    std::vector<double> diag(n_pair);
    for (int k = 0; k < n_pair; ++k) {
        size_t a = static_cast<size_t>(pi[k]);
        size_t b = static_cast<size_t>(pj[k]);
        diag[k] = eri_ao[a * M3 + b * M2 + a * M + b];
    }

    // Grow contiguous row-major L_mat (n_chol x n_pair) dynamically
    int cap = std::min(n_pair, std::max(64, 8 * n_ao));
    std::vector<double> L_mat(static_cast<size_t>(cap) * n_pair, 0.0);
    std::vector<double> col(n_pair);
    std::vector<double> piv_vec;
    piv_vec.reserve(n_pair);

    int n_chol = 0;
    for (int iter = 0; iter < n_pair; ++iter) {
        // Exact np.argmax tie-breaking (first occurrence of maximum)
        int piv = 0;
        double d_max = diag[0];
        for (int k = 1; k < n_pair; ++k) {
            if (diag[k] > d_max) {
                d_max = diag[k];
                piv = k;
            }
        }
        if (d_max <= tol) break;

        if (n_chol >= cap) {
            cap = std::min(n_pair, cap * 2);
            L_mat.resize(static_cast<size_t>(cap) * n_pair, 0.0);
        }

        const size_t ap = static_cast<size_t>(pi[piv]);
        const size_t bp = static_cast<size_t>(pj[piv]);
        const double* slice = eri_ao + (ap * M3 + bp * M2);
        for (int k = 0; k < n_pair; ++k) {
            col[k] = slice[static_cast<size_t>(pi[k]) * M + pj[k]];
        }

        if (n_chol > 0) {
            piv_vec.resize(n_chol);
            for (int r = 0; r < n_chol; ++r) {
                piv_vec[r] = L_mat[static_cast<size_t>(r) * n_pair + piv];
            }
            det_dgemv(CblasTrans, n_chol, n_pair, -1.0,
                      L_mat.data(), n_pair, piv_vec.data(), 1, 1.0, col.data(), 1);
        }

        const double inv_s = 1.0 / std::sqrt(d_max);
        double* row = L_mat.data() + static_cast<size_t>(n_chol) * n_pair;
        for (int k = 0; k < n_pair; ++k) {
            double v = col[k] * inv_s;
            row[k] = v;
            diag[k] -= v * v;
        }
        diag[piv] = 0.0;
        ++n_chol;
    }

    if (n_chol == 0) {
        res.n_chol = 1;
        res.B_ao.assign(M2, 0.0);
        return res;
    }

    int n_pad = n_chol;
    if (pad_multiple > 1) {
        n_pad = std::min(n_pair, ((n_chol + pad_multiple - 1) / pad_multiple) * pad_multiple);
    }
    res.n_chol = n_pad;
    res.B_ao.assign(static_cast<size_t>(n_pad) * M2, 0.0);

    const int nthreads = get_num_threads();
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int L = 0; L < n_chol; ++L) {
        const double* lrow = L_mat.data() + static_cast<size_t>(L) * n_pair;
        double* bmat = res.B_ao.data() + static_cast<size_t>(L) * M2;
        for (int k = 0; k < n_pair; ++k) {
            double v = lrow[k];
            bmat[static_cast<size_t>(pi[k]) * M + pj[k]] = v;
            bmat[static_cast<size_t>(pj[k]) * M + pi[k]] = v;
        }
    }
    return res;
}

MoEriResult mo_eri_from_cholesky(
    const double* B_ao,
    int n_chol,
    int n_ao,
    const double* C,
    int n_mo
) {
    MoEriResult res;
    res.n_chol = n_chol;
    res.n_mo = n_mo;
    const size_t M_ao = static_cast<size_t>(n_ao);
    const size_t M_mo = static_cast<size_t>(n_mo);
    const size_t M_mo2 = M_mo * M_mo;

    res.B_mo.assign(static_cast<size_t>(n_chol) * M_mo2, 0.0);
    res.eri_mo.assign(M_mo2 * M_mo2, 0.0);
    if (n_chol <= 0 || n_ao <= 0 || n_mo <= 0) return res;

    // Step 1: t1 (n_chol * n_ao, n_mo) = B_ao (n_chol * n_ao, n_ao) @ C (n_ao, n_mo)
    std::vector<double> t1(static_cast<size_t>(n_chol) * M_ao * M_mo, 0.0);
    det_dgemm(CblasNoTrans, CblasNoTrans,
              n_chol * n_ao, n_mo, n_ao,
              1.0, B_ao, n_ao, C, n_mo, 0.0, t1.data(), n_mo);

    // Step 2: B_mo[L] (n_mo, n_mo) = C^T (n_mo, n_ao) @ t1[L] (n_ao, n_mo), symmetrized
    force_single_thread_blas();
    const int nthreads = get_num_threads();
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int L = 0; L < n_chol; ++L) {
        const double* t1L = t1.data() + static_cast<size_t>(L) * M_ao * M_mo;
        double* BmoL = res.B_mo.data() + static_cast<size_t>(L) * M_mo2;
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                    n_mo, n_mo, n_ao,
                    1.0, C, n_mo, t1L, n_mo, 0.0, BmoL, n_mo);
        for (int p = 0; p < n_mo; ++p) {
            for (int q = p + 1; q < n_mo; ++q) {
                double s = 0.5 * (BmoL[static_cast<size_t>(p) * M_mo + q] + BmoL[static_cast<size_t>(q) * M_mo + p]);
                BmoL[static_cast<size_t>(p) * M_mo + q] = s;
                BmoL[static_cast<size_t>(q) * M_mo + p] = s;
            }
        }
    }

    // Step 3: eri_mo (n_mo^2, n_mo^2) = B_mo^T (n_mo^2, n_chol) @ B_mo (n_chol, n_mo^2)
    det_dgemm(CblasTrans, CblasNoTrans,
              static_cast<int>(M_mo2), static_cast<int>(M_mo2), n_chol,
              1.0, res.B_mo.data(), static_cast<int>(M_mo2),
              res.B_mo.data(), static_cast<int>(M_mo2),
              0.0, res.eri_mo.data(), static_cast<int>(M_mo2));
    return res;
}

}  // namespace pcfmt
