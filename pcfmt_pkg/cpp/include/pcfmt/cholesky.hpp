#pragma once

#include <vector>

namespace pcfmt {

struct CholeskyResult {
    int n_chol = 0;
    int n_ao = 0;
    std::vector<double> B_ao;  // (n_chol, n_ao, n_ao) row-major
};

struct MoEriResult {
    int n_chol = 0;
    int n_mo = 0;
    std::vector<double> B_mo;    // (n_chol, n_mo, n_mo)
    std::vector<double> eri_mo;  // (n_mo, n_mo, n_mo, n_mo)
};

CholeskyResult cholesky_eri_exact(
    const double* eri_ao,
    int n_ao,
    double tol = 1e-15,
    int pad_multiple = 1
);

MoEriResult mo_eri_from_cholesky(
    const double* B_ao,
    int n_chol,
    int n_ao,
    const double* C,
    int n_mo
);

}  // namespace pcfmt
