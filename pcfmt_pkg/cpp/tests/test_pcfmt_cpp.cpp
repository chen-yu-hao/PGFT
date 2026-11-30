#include "pcfmt/cholesky.hpp"
#include "pcfmt/common.hpp"
#include "pcfmt/cuda_backend.hpp"
#include "pcfmt/ex2v.hpp"
#include "pcfmt/kikuchi.hpp"
#include "pcfmt/layer12.hpp"
#include "pcfmt/layer3.hpp"
#include "pcfmt/triples.hpp"
#include "pcfmt/vcav.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace pcfmt;

namespace {

int g_pass = 0;
int g_fail = 0;

void check_tol(const std::string& name, double err, double tol) {
    if (std::isfinite(err) && err <= tol) {
        ++g_pass;
        std::cout << "[PASS] " << name << " (err=" << std::scientific << std::setprecision(3) << err
                  << " <= " << tol << ")\n";
    } else {
        ++g_fail;
        std::cerr << "[FAIL] " << name << " (err=" << std::scientific << std::setprecision(3) << err
                  << " > " << tol << ")\n";
    }
}

void check_exact_zero(const std::string& name, double diff) {
    if (diff == 0.0) {
        ++g_pass;
        std::cout << "[PASS] " << name << " (diff=0.00e+00 exact bitwise determinism!)\n";
    } else {
        ++g_fail;
        std::cerr << "[FAIL] " << name << " (diff=" << std::scientific << std::setprecision(3) << diff
                  << " != 0.0)\n";
    }
}

// Generate a strictly positive-semidefinite symmetric 4-index ERI tensor (M,M,M,M) via random Cholesky factors
std::vector<double> make_synthetic_eri(int M, int rank, std::mt19937_64& rng) {
    std::normal_distribution<double> nd(0.0, 0.35);
    std::vector<double> L(static_cast<size_t>(rank) * M * M, 0.0);
    for (int g = 0; g < rank; ++g) {
        for (int i = 0; i < M; ++i) {
            for (int j = i; j < M; ++j) {
                double v = nd(rng);
                L[(static_cast<size_t>(g) * M + i) * M + j] = v;
                L[(static_cast<size_t>(g) * M + j) * M + i] = v;
            }
        }
    }
    const size_t mm = static_cast<size_t>(M) * M;
    std::vector<double> eri(mm * mm, 0.0);
    for (int g = 0; g < rank; ++g) {
        const double* Lg = L.data() + static_cast<size_t>(g) * mm;
        for (size_t pq = 0; pq < mm; ++pq) {
            for (size_t rs = 0; rs < mm; ++rs) {
                eri[pq * mm + rs] += Lg[pq] * Lg[rs];
            }
        }
    }
    return eri;
}

// Generate a random orthogonal M x M matrix via Gram-Schmidt
std::vector<double> make_random_ortho(int M, std::mt19937_64& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> Q(static_cast<size_t>(M) * M, 0.0);
    for (int j = 0; j < M; ++j) {
        for (int i = 0; i < M; ++i) Q[static_cast<size_t>(i) * M + j] = nd(rng);
        for (int k = 0; k < j; ++k) {
            double dot = 0.0;
            for (int i = 0; i < M; ++i) dot += Q[static_cast<size_t>(i) * M + j] * Q[static_cast<size_t>(i) * M + k];
            for (int i = 0; i < M; ++i) Q[static_cast<size_t>(i) * M + j] -= dot * Q[static_cast<size_t>(i) * M + k];
        }
        double nrm = 0.0;
        for (int i = 0; i < M; ++i) nrm += Q[static_cast<size_t>(i) * M + j] * Q[static_cast<size_t>(i) * M + j];
        nrm = std::sqrt(nrm);
        for (int i = 0; i < M; ++i) Q[static_cast<size_t>(i) * M + j] /= nrm;
    }
    return Q;
}

void test_cholesky_and_mo_eri() {
    std::mt19937_64 rng(42);
    const int M = 6;
    auto eri_ao = make_synthetic_eri(M, 10, rng);
    auto chol = cholesky_eri_exact(eri_ao.data(), M, 1e-15, 1);

    // Check AO reconstruction
    const size_t mm = static_cast<size_t>(M) * M;
    double max_err = 0.0;
    for (size_t pq = 0; pq < mm; ++pq) {
        for (size_t rs = 0; rs < mm; ++rs) {
            double rec = 0.0;
            for (int g = 0; g < chol.n_chol; ++g) {
                rec += chol.B_ao[static_cast<size_t>(g) * mm + pq] * chol.B_ao[static_cast<size_t>(g) * mm + rs];
            }
            max_err = std::max(max_err, std::abs(rec - eri_ao[pq * mm + rs]));
        }
    }
    check_tol("cholesky_eri_exact AO reconstruction", max_err, 1e-13);

    // Check MO transform vs direct contraction
    auto C = make_random_ortho(M, rng);
    auto mo = mo_eri_from_cholesky(chol.B_ao.data(), chol.n_chol, M, C.data(), M);
    double max_mo_err = 0.0;
    for (int p = 0; p < M; ++p) {
        for (int q = 0; q < M; ++q) {
            for (int r = 0; r < M; ++r) {
                for (int s = 0; s < M; ++s) {
                    double ref = 0.0;
                    for (int a = 0; a < M; ++a) {
                        for (int b = 0; b < M; ++b) {
                            for (int c = 0; c < M; ++c) {
                                for (int d = 0; d < M; ++d) {
                                    ref += C[a * M + p] * C[b * M + q] * C[c * M + r] * C[d * M + s]
                                         * eri_ao[((a * M + b) * M + c) * M + d];
                                }
                            }
                        }
                    }
                    double got = mo.eri_mo[((p * M + q) * M + r) * M + s];
                    max_mo_err = std::max(max_mo_err, std::abs(got - ref));
                }
            }
        }
    }
    check_tol("mo_eri_from_cholesky exact 4-index transform", max_mo_err, 1e-12);
}

void test_1a2_and_kikuchi3() {
    // 1. Exact 1-a-2 tree check on a 3-node chain 0 --(w01)-- 1 --(w12)-- 2 (zero cycle!)
    // Exact matching partition function Z = 1 + w01 + w12
    const double w01 = 0.7, w12 = 1.3;
    const double Z = 1.0 + w01 + w12;
    std::vector<double> w3(9, 0.0);
    w3[0 * 3 + 1] = w3[1 * 3 + 0] = w01;
    w3[1 * 3 + 2] = w3[2 * 3 + 1] = w12;
    auto km3 = kikuchi3_forward<double>(w3.data(), 3, 1e-15, 500);
    double err_tree = 0.0;
    err_tree = std::max(err_tree, std::abs(km3.p_edge[0 * 3 + 1] - w01 / Z));
    err_tree = std::max(err_tree, std::abs(km3.p_edge[1 * 3 + 2] - w12 / Z));
    err_tree = std::max(err_tree, std::abs(km3.p_mono[0] - (1.0 + w12) / Z));
    err_tree = std::max(err_tree, std::abs(km3.p_mono[1] - 1.0 / Z));
    err_tree = std::max(err_tree, std::abs(km3.p_mono[2] - (1.0 + w01) / Z));
    err_tree = std::max(err_tree, std::abs(km3.p00[0 * 3 + 1] - 1.0 / Z));
    err_tree = std::max(err_tree, std::abs(km3.p000[0 * 9 + 1 * 3 + 2] - 1.0 / Z));
    check_tol("kikuchi3 exact 1-a-2 tree marginals", err_tree, 1e-14);

    // 2. Exact VJP vs central finite difference on dense n=5 symmetric graph
    std::mt19937_64 rng(123);
    std::uniform_real_distribution<double> ud(0.05, 0.8);
    const int n = 5;
    std::vector<double> w(n * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            w[i * n + j] = w[j * n + i] = ud(rng);
        }
    }
    std::vector<double> cu_ij(n * n), cu_k(n * n * n), cp00(n * n), cpe(n * n), cpm(n), cp000(n * n * n);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (auto& x : cu_ij) x = nd(rng);
    for (auto& x : cu_k) x = nd(rng);
    for (auto& x : cp00) x = nd(rng);
    for (auto& x : cpe) x = nd(rng);
    for (auto& x : cpm) x = nd(rng);
    for (auto& x : cp000) x = nd(rng);

    auto eval_loss = [&](const std::vector<double>& ww) -> double {
        auto r = kikuchi3_forward<double>(ww.data(), n, 1e-15, 500);
        double s = 0.0;
        for (int i = 0; i < n * n; ++i) s += cu_ij[i] * r.u_ij[i] + cp00[i] * r.p00[i] + cpe[i] * r.p_edge[i];
        for (int i = 0; i < n; ++i) s += cpm[i] * r.p_mono[i];
        for (int i = 0; i < n * n * n; ++i) s += cu_k[i] * r.u_k_ij[i] + cp000[i] * r.p000[i];
        return s;
    };

    auto fwd = kikuchi3_forward<double>(w.data(), n, 1e-15, 500);
    std::vector<double> gw(n * n, 0.0);
    kikuchi3_vjp_add<double>(fwd, cu_ij.data(), cu_k.data(), cp00.data(), cpe.data(), cpm.data(), cp000.data(), gw.data(), 1e-15, 500);

    const double h = 1e-4;
    double max_grad_err = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            auto eval_at = [&](double delta) {
                auto wt = w;
                wt[i * n + j] += delta;
                return eval_loss(wt);
            };
            double fd = (-eval_at(2.0 * h) + 8.0 * eval_at(h) - 8.0 * eval_at(-h) + eval_at(-2.0 * h)) / (12.0 * h);
            max_grad_err = std::max(max_grad_err, std::abs(gw[i * n + j] - fd));
        }
    }
    check_tol("kikuchi3_vjp_add exact implicit adjoint vs FD", max_grad_err, 1e-10);
}

void test_vcav_v1_and_v2_vjp() {
    std::mt19937_64 rng(777);
    std::uniform_real_distribution<double> ud(0.01, 0.15);
    std::normal_distribution<double> nd(0.0, 1.0);

    for (bool v1_compat : {true, false}) {
        const int n_c = 1, n_p = 3, n_s = 1, n_e = 2;
        const int n_occ = n_c + n_p + n_s;
        const int n_virt = v1_compat ? n_e : (n_e + n_p);

        VcavWeights w;
        w.n_occ = n_occ;
        w.n_virt = n_virt;
        w.W1_v0.resize(n_occ);
        w.W1_v1.resize(n_occ * n_virt);
        w.W1_v2.resize(n_occ * n_virt * n_virt, 0.0);
        w.W2_v0.resize(n_occ * n_occ, 0.0);
        w.W2_v1.resize(n_occ * n_occ * n_virt, 0.0);
        w.W2_v2.resize(n_occ * n_occ * n_virt * n_virt, 0.0);

        for (auto& x : w.W1_v0) x = ud(rng);
        for (auto& x : w.W1_v1) x = ud(rng);
        for (int i = 0; i < n_occ; ++i) {
            for (int a = 0; a < n_virt; ++a) {
                for (int b = a + 1; b < n_virt; ++b) {
                    double v = ud(rng);
                    w.W1_v2[(i * n_virt + a) * n_virt + b] = v;
                    w.W1_v2[(i * n_virt + b) * n_virt + a] = v;
                }
            }
        }
        for (int i = 0; i < n_occ; ++i) {
            for (int j = i + 1; j < n_occ; ++j) {
                double v0 = ud(rng);
                w.W2_v0[i * n_occ + j] = w.W2_v0[j * n_occ + i] = v0;
                for (int a = 0; a < n_virt; ++a) {
                    double v1 = ud(rng);
                    w.W2_v1[(i * n_occ + j) * n_virt + a] = v1;
                    w.W2_v1[(j * n_occ + i) * n_virt + a] = v1;
                    for (int b = a + 1; b < n_virt; ++b) {
                        double v2 = ud(rng);
                        w.W2_v2[((i * n_occ + j) * n_virt + a) * n_virt + b] = v2;
                        w.W2_v2[((i * n_occ + j) * n_virt + b) * n_virt + a] = v2;
                        w.W2_v2[((j * n_occ + i) * n_virt + a) * n_virt + b] = v2;
                        w.W2_v2[((j * n_occ + i) * n_virt + b) * n_virt + a] = v2;
                    }
                }
            }
        }

        std::vector<double> gp1(n_occ), gp2(n_occ * n_occ), gmv1(n_virt * n_occ),
            gmv2(n_virt * n_occ * n_occ), gm1v(n_occ * n_virt), gm2v(n_occ * n_occ * n_virt);
        for (auto& x : gp1) x = nd(rng);
        for (auto& x : gp2) x = nd(rng);
        for (auto& x : gmv1) x = nd(rng);
        for (auto& x : gmv2) x = nd(rng);
        for (auto& x : gm1v) x = nd(rng);
        for (auto& x : gm2v) x = nd(rng);

        auto eval_loss = [&](const VcavWeights& ww) -> double {
            auto r = vcav_forward(ww, n_c, n_p, n_e, v1_compat, 1e-14, 300);
            double s = 0.0;
            for (size_t i = 0; i < gp1.size(); ++i) s += gp1[i] * r.p_bar_1[i];
            for (size_t i = 0; i < gp2.size(); ++i) s += gp2[i] * r.p_bar_2[i];
            for (size_t i = 0; i < gmv1.size(); ++i) s += gmv1[i] * r.st_star.m_v1[i];
            for (size_t i = 0; i < gmv2.size(); ++i) s += gmv2[i] * r.st_star.m_v2[i];
            for (size_t i = 0; i < gm1v.size(); ++i) s += gm1v[i] * r.st_star.m_1v[i];
            for (size_t i = 0; i < gm2v.size(); ++i) s += gm2v[i] * r.st_star.m_2v[i];
            return s;
        };

        auto fwd = vcav_forward(w, n_c, n_p, n_e, v1_compat, 1e-14, 300);
        auto g = vcav_backward(w, fwd, gp1.data(), gp2.data(), gmv1.data(), gmv2.data(), gm1v.data(), gm2v.data(), 1e-14, 300);

        const double h = 1e-4;
        double max_err = 0.0;
        auto check_vec = [&](std::vector<double> VcavWeights::* mem, const std::vector<double>& gvec) {
            for (size_t k = 0; k < gvec.size(); ++k) {
                if ((w.*mem)[k] == 0.0) continue;
                auto eval_at = [&](double delta) {
                    auto wt = w;
                    (wt.*mem)[k] += delta;
                    return eval_loss(wt);
                };
                double fd = (-eval_at(2.0 * h) + 8.0 * eval_at(h) - 8.0 * eval_at(-h) + eval_at(-2.0 * h)) / (12.0 * h);
                max_err = std::max(max_err, std::abs(gvec[k] - fd));
            }
        };
        check_vec(&VcavWeights::W1_v0, g.W1_v0);
        check_vec(&VcavWeights::W1_v1, g.W1_v1);
        check_vec(&VcavWeights::W1_v2, g.W1_v2);
        check_vec(&VcavWeights::W2_v0, g.W2_v0);
        check_vec(&VcavWeights::W2_v1, g.W2_v1);
        check_vec(&VcavWeights::W2_v2, g.W2_v2);

        check_tol(std::string("vcav_backward implicit adjoint (v1_compat=") + (v1_compat ? "true)" : "false)"),
                  max_err, 1e-9);
    }
}

void test_ex2v_gradients() {
    std::mt19937_64 rng(999);
    const int n_ao = 8, n_act = 4, n_e = 4, n_chol = 12;
    auto eri = make_synthetic_eri(n_ao, n_chol, rng);
    auto chol = cholesky_eri_exact(eri.data(), n_ao, 1e-15, 1);
    auto Q = make_random_ortho(n_ao, rng);

    std::vector<double> C_act(n_ao * n_act), M(n_ao * n_e);
    for (int i = 0; i < n_ao; ++i) {
        for (int a = 0; a < n_act; ++a) C_act[i * n_act + a] = Q[i * n_ao + a];
        for (int e = 0; e < n_e; ++e) M[i * n_e + e] = Q[i * n_ao + n_act + e];
    }

    // 1. Test ex2v_cayley_value_and_grad vs FD
    const int n_ek = n_e;
    const int n_kap = n_ek * (n_ek - 1) / 2;
    std::normal_distribution<double> nd(0.0, 0.3);
    std::vector<double> kap(n_kap);
    for (auto& x : kap) x = nd(rng);

    // Build Bee_c (n_chol, n_ek, n_ek) and Bea_tc (n_chol, n_act, n_ek)
    std::vector<double> Bee(chol.n_chol * n_ek * n_ek, 0.0);
    std::vector<double> Bea(chol.n_chol * n_act * n_ek, 0.0);
    for (int g = 0; g < chol.n_chol; ++g) {
        const double* Bg = chol.B_ao.data() + static_cast<size_t>(g) * n_ao * n_ao;
        for (int a = 0; a < n_ek; ++a) {
            for (int b = 0; b < n_ek; ++b) {
                double s = 0.0;
                for (int u = 0; u < n_ao; ++u)
                    for (int v = 0; v < n_ao; ++v)
                        s += M[u * n_ek + a] * Bg[u * n_ao + v] * M[v * n_ek + b];
                Bee[(g * n_ek + a) * n_ek + b] = s;
            }
            for (int p = 0; p < n_act; ++p) {
                double s = 0.0;
                for (int u = 0; u < n_ao; ++u)
                    for (int v = 0; v < n_ao; ++v)
                        s += C_act[u * n_act + p] * Bg[u * n_ao + v] * M[v * n_ek + a];
                Bea[(g * n_act + p) * n_ek + a] = s;
            }
        }
    }

    auto [f0, g0] = ex2v_cayley_value_and_grad(kap.data(), n_ek, Bee.data(), chol.n_chol, Bea.data(), chol.n_chol, n_act);
    double max_err = 0.0;
    const double h = 1e-4;
    for (int k = 0; k < n_kap; ++k) {
        auto eval_at = [&](double delta) {
            auto kt = kap;
            kt[k] += delta;
            return ex2v_cayley_value_and_grad(kt.data(), n_ek, Bee.data(), chol.n_chol, Bea.data(), chol.n_chol, n_act).first;
        };
        double fd = (-eval_at(2.0 * h) + 8.0 * eval_at(h) - 8.0 * eval_at(-h) + eval_at(-2.0 * h)) / (12.0 * h);
        max_err = std::max(max_err, std::abs(g0[k] - fd) / std::max(1.0, std::abs(g0[k])));
    }
    check_tol("ex2v_cayley_value_and_grad exact analytic gradient vs FD (rel)", max_err, 1e-9);

    // 2. Check ex2v_value_and_grad_kappa at kap=0 matches -ex2v_cayley_value_and_grad(0)
    std::vector<double> kzero(n_kap, 0.0);
    auto [fc0, gc0] = ex2v_cayley_value_and_grad(kzero.data(), n_ek, Bee.data(), chol.n_chol, Bea.data(), chol.n_chol, n_act);
    auto [j0, gj0] = ex2v_value_and_grad_kappa(M.data(), n_ao, n_e, C_act.data(), n_act, chol.B_ao.data(), chol.n_chol);
    double err_k0 = std::abs(j0 + fc0);
    for (int k = 0; k < n_kap; ++k) err_k0 = std::max(err_k0, std::abs(gj0[k] + gc0[k]));
    check_tol("ex2v_value_and_grad_kappa parity with Cayley at kap=0", err_k0, 1e-12);
}

void test_layer12_grad_hvp_rdms() {
    std::mt19937_64 rng(2025);
    std::normal_distribution<double> nd(0.0, 0.4);
    const int n_c = 1, n_p = 3, n_s = 1, n_e = 2;
    const int n_alpha = n_c + n_p + n_s;  // 5
    const int n_beta  = n_c + n_p;        // 4
    const int n_act   = n_alpha + n_p;    // 8
    const int n_mo    = n_act + n_e;      // 10

    std::vector<double> h_ao(n_mo * n_mo, 0.0);
    for (int i = 0; i < n_mo; ++i) {
        h_ao[i * n_mo + i] = -1.5 + 0.3 * i;
        for (int j = i + 1; j < n_mo; ++j) {
            double v = 0.2 * nd(rng);
            h_ao[i * n_mo + j] = h_ao[j * n_mo + i] = v;
        }
    }
    auto eri_ao = make_synthetic_eri(n_mo, 14, rng);
    auto chol = cholesky_eri_exact(eri_ao.data(), n_mo, 1e-15, 1);
    auto C0 = make_random_ortho(n_mo, rng);

    Layer12Engine eng(h_ao.data(), chol.B_ao.data(), chol.n_chol, 1.2345,
                      n_mo, n_alpha, n_beta, n_c, n_p, n_s, n_e);

    const int n_tot = eng.n_tot();
    const int n_kap = eng.n_kap();
    std::vector<double> p(n_tot, 0.0);
    for (int k = 0; k < n_kap; ++k) p[k] = 0.1 * nd(rng);
    for (int i = 0; i < n_p; ++i) p[n_kap + i] = 0.25 + 0.15 * i;
    for (int k = 0; k < eng.n_tt(); ++k) p[n_kap + n_p + k] = 0.3 * nd(rng);

    auto [e0, g0] = eng.value_and_grad(p.data(), C0.data());
    const double h = 1e-4;
    double max_g_err = 0.0;
    for (int k = 0; k < n_tot; ++k) {
        auto eval_at = [&](double delta) {
            auto pt = p;
            pt[k] += delta;
            return eng.value_and_grad(pt.data(), C0.data()).first;
        };
        double fd = (-eval_at(2.0 * h) + 8.0 * eval_at(h) - 8.0 * eval_at(-h) + eval_at(-2.0 * h)) / (12.0 * h);
        max_g_err = std::max(max_g_err, std::abs(g0[k] - fd));
    }
    check_tol("Layer12Engine::value_and_grad exact analytic gradient vs FD", max_g_err, 1e-9);

    // Exact Dual HVP at kap == 0 vs 4-point Richardson FD of gradient!
    std::vector<double> p_zero_kap = p;
    for (int k = 0; k < n_kap; ++k) p_zero_kap[k] = 0.0;
    std::vector<double> v(n_tot);
    for (auto& x : v) x = nd(rng);

    auto hv = eng.hvp(p_zero_kap.data(), v.data(), C0.data());
    auto grad_at = [&](double delta) {
        std::vector<double> pt = p_zero_kap;
        for (int k = 0; k < n_tot; ++k) pt[k] += delta * v[k];
        return eng.value_and_grad(pt.data(), C0.data()).second;
    };
    auto gp2 = grad_at(2.0 * h), gp1 = grad_at(h), gm1 = grad_at(-h), gm2 = grad_at(-2.0 * h);
    double max_hvp_err = 0.0;
    for (int k = 0; k < n_tot; ++k) {
        double fd = (-gp2[k] + 8.0 * gp1[k] - 8.0 * gm1[k] + gm2[k]) / (12.0 * h);
        max_hvp_err = std::max(max_hvp_err, std::abs(hv[k] - fd));
    }
    check_tol("Layer12Engine::hvp exact Dual forward-over-reverse HVP vs FD", max_hvp_err, 1e-9);

    // Check build_rdms: exact E_spin == E_spin_rdm and exact <S^2> == S(S+1) = 0.75!
    auto mo = mo_eri_from_cholesky(chol.B_ao.data(), chol.n_chol, n_mo, C0.data(), n_mo);
    std::vector<double> h1e(n_mo * n_mo, 0.0);
    for (int p_i = 0; p_i < n_mo; ++p_i) {
        for (int q_i = 0; q_i < n_mo; ++q_i) {
            double s = 0.0;
            for (int u = 0; u < n_mo; ++u)
                for (int v_i = 0; v_i < n_mo; ++v_i)
                    s += C0[u * n_mo + p_i] * h_ao[u * n_mo + v_i] * C0[v_i * n_mo + q_i];
            h1e[p_i * n_mo + q_i] = s;
        }
    }
    auto rdms = eng.build_rdms(h1e.data(), mo.eri_mo.data(), p_zero_kap.data() + n_kap, p_zero_kap.data() + n_kap + n_p);
    auto e_check = eng.value_and_grad(p_zero_kap.data(), C0.data()).first;
    check_tol("Layer12Engine::build_rdms E_spin == E_spin_rdm", std::abs(rdms.e_spin - rdms.e_spin_rdm), 1e-12);
    check_tol("Layer12Engine::build_rdms E_spin == value_and_grad", std::abs(rdms.e_spin - e_check), 1e-12);
    const double target_s2 = 0.5 * n_s * (0.5 * n_s + 1.0);
    check_tol("Layer12Engine::build_rdms exact <S^2> == S(S+1)", std::abs(rdms.s2_spin - target_s2), 1e-13);
}

void test_layer3_grad_and_determinism() {
    std::mt19937_64 rng(31415);
    std::normal_distribution<double> nd(0.0, 0.12);

    // Build a synthetic mini Layer3System exercising Class A (sigma=0,1; VVVV+sh+ov+st+oo+io),
    // B.1, D, C_PT, B.2a (b2t + b2b2 + b2aA0/1 + b2a0/1), C_A (ca0/1), and tiny BCD edges!
    const int n_c = 0, n_p = 2, n_e = 2;
    const int n_occ = 2;
    const int n_virt = n_e + n_p;  // 4
    const int n_m0 = 2, n_m1 = 1;
    const int n_fp = 3;  // {0}, {1}, {0,1}

    Layer3System s;
    s.n_occ = n_occ;
    s.n_virt = n_virt;
    s.n_e = n_e;
    s.n_c = n_c;
    s.n_p = n_p;
    s.n_fp = n_fp;
    s.n_m0 = n_m0;
    s.n_m1 = n_m1;
    s.v1_compat = false;
    s.v_eta = {1.0, 1.0, 0.9, 0.85};

    // Footprints: 0->{0}, 1->{1}, 2->{0,1}
    s.fp_is1 = {1, 1, 0};
    s.fp_oi  = {0, 1, 0};
    s.fp_oj  = {-1, -1, 1};
    s.fp_dnu_len.assign(n_fp * n_fp, 0);
    s.fp_dnu_0.assign(n_fp * n_fp, 0);
    s.fp_dnu_1.assign(n_fp * n_fp, 0);
    s.fp_dmu_len.assign(n_fp * n_fp, 0);
    s.fp_dmu_0.assign(n_fp * n_fp, 0);
    s.fp_dmu_1.assign(n_fp * n_fp, 0);
    auto set_fp_diff = [&](int f1, int f2) {
        std::vector<int> s1 = s.fp_is1[f1] ? std::vector<int>{s.fp_oi[f1]} : std::vector<int>{s.fp_oi[f1], s.fp_oj[f1]};
        std::vector<int> s2 = s.fp_is1[f2] ? std::vector<int>{s.fp_oi[f2]} : std::vector<int>{s.fp_oi[f2], s.fp_oj[f2]};
        std::vector<int> dnu, dmu;
        for (int x : s2) if (std::find(s1.begin(), s1.end(), x) == s1.end()) dnu.push_back(x);
        for (int x : s1) if (std::find(s2.begin(), s2.end(), x) == s2.end()) dmu.push_back(x);
        s.fp_dnu_len[f1 * n_fp + f2] = static_cast<int>(dnu.size());
        if (dnu.size() >= 1) s.fp_dnu_0[f1 * n_fp + f2] = dnu[0];
        if (dnu.size() >= 2) s.fp_dnu_1[f1 * n_fp + f2] = dnu[1];
        s.fp_dmu_len[f1 * n_fp + f2] = static_cast<int>(dmu.size());
        if (dmu.size() >= 1) s.fp_dmu_0[f1 * n_fp + f2] = dmu[0];
        if (dmu.size() >= 2) s.fp_dmu_1[f1 * n_fp + f2] = dmu[1];
    };
    for (int f1 = 0; f1 < n_fp; ++f1)
        for (int f2 = 0; f2 < n_fp; ++f2) set_fp_diff(f1, f2);

    s.m0_fp = {0, 2};  // m0=0 has fp 0 ({0}), m0=1 has fp 2 ({0,1})
    s.m1_fp = {2};     // m1=0 has fp 2 ({0,1})

    // Populate Class A CSFs
    int idx = 0;
    auto push_csf = [&](double v, double hd, uint8_t is1, int oi, int oj, int vl, int va, int vb) {
        s.v_vec.push_back(v);
        s.h_diag_vec.push_back(hd);
        s.is_o1.push_back(is1);
        s.o_i.push_back(oi);
        s.o_j.push_back(oj);
        s.v_len.push_back(vl);
        s.v_a.push_back(va);
        s.v_b.push_back(vb);
        return idx++;
    };

    for (int m = 0; m < n_m0; ++m) {
        int fp = s.m0_fp[m];
        for (int a = 0; a < n_virt; ++a) {
            int c = push_csf(nd(rng), 0.8 + 0.1 * a, s.fp_is1[fp], s.fp_oi[fp], s.fp_oj[fp], 1, a, 0);
            s.d0_src.push_back(c); s.d0_m.push_back(m); s.d0_a.push_back(a);
            for (int b = a + 1; b < n_virt; ++b) {
                int c2 = push_csf(nd(rng), 0.9 + 0.1 * (a + b), s.fp_is1[fp], s.fp_oi[fp], s.fp_oj[fp], 2, a, b);
                s.o0_src.push_back(c2); s.o0_m.push_back(m); s.o0_a.push_back(a); s.o0_b.push_back(b);
            }
        }
    }
    for (int m = 0; m < n_m1; ++m) {
        int fp = s.m1_fp[m];
        for (int a = 0; a < n_virt; ++a) {
            for (int b = a + 1; b < n_virt; ++b) {
                int c2 = push_csf(nd(rng), 1.1 + 0.1 * (a + b), s.fp_is1[fp], s.fp_oi[fp], s.fp_oj[fp], 2, a, b);
                s.o1_src.push_back(c2); s.o1_m.push_back(m); s.o1_a.push_back(a); s.o1_b.push_back(b);
            }
        }
    }
    s.n_A_end = idx;

    // Add 4 extra non-A CSFs (2 singles for B1/B2a, 1 double for D, 1 for C_SS)
    int idx_b1_0 = push_csf(nd(rng), 0.7, 1, 0, -1, 1, 0, 0);
    int idx_b1_1 = push_csf(nd(rng), 0.75, 1, 0, -1, 1, 1, 0);
    int idx_d    = push_csf(nd(rng), 1.2, 1, 0, -1, 0, 0, 0);
    int idx_c    = push_csf(nd(rng), 1.0, 0, 0, 1, 2, 2, 3);
    s.n_dyn = idx;

    // Build genuine ERI-derived VVVV tensors
    auto eri_v = make_synthetic_eri(n_virt, 6, rng);
    std::vector<int32_t> vorbs = {0, 1, 2, 3};
    auto vp = build_vvvv_tensors_fast(eri_v.data(), n_virt, vorbs.data(), n_virt);
    s.V_mat   = vp.V_mat;
    s.G_plus  = vp.G_plus;
    s.G_minus = vp.G_minus;
    s.D_plus  = vp.D_plus;
    s.D_minus = vp.D_minus;
    s.K_xxxd  = vp.K_xxxd;
    s.K_xxxx  = vp.K_xxxx;

    // Add non-zero OOOO, OVOV, H_st, sh0, io0, io1, da, ca0, bso, bdo
    s.h_oo0 = {0.0, 0.05, 0.05, 0.0};
    s.h_oo1 = {0.0};
    s.sh0_m1 = {0}; s.sh0_m2 = {1}; s.sh0_val = {0.07};
    s.ov0_m1 = {0}; s.ov0_m2 = {1}; s.ov0_wt = {0.04};
    s.ov0_M.resize(n_virt * n_virt);
    for (auto& x : s.ov0_M) x = nd(rng);
    s.st_m0 = {1}; s.st_m1 = {0};
    s.st_M.resize(n_virt * n_virt);
    for (auto& x : s.st_M) x = nd(rng);
    s.io0_m1 = {0}; s.io0_m2 = {1};
    s.io0_M.resize(n_virt * n_virt);
    for (auto& x : s.io0_M) x = nd(rng);
    s.io1_m0 = {0}; s.io1_m1 = {0};
    s.io1_M.resize(n_virt * n_virt);
    for (auto& x : s.io1_M) x = nd(rng);

    s.da_d_idx = {idx_d}; s.da_m0 = {0};
    s.da_H.resize(n_e * n_e);
    for (int a = 0; a < n_e; ++a)
        for (int b = a; b < n_e; ++b)
            s.da_H[a * n_e + b] = s.da_H[b * n_e + a] = nd(rng);

    s.ca0_c_idx = {idx_c}; s.ca0_m0 = {1};
    s.ca0_H.resize(n_virt * n_virt);
    for (int a = 0; a < n_virt; ++a)
        for (int b = a; b < n_virt; ++b)
            s.ca0_H[a * n_virt + b] = s.ca0_H[b * n_virt + a] = nd(rng);

    s.bso_r = {idx_b1_0}; s.bso_c = {idx_b1_1}; s.bso_h = {0.06}; s.bso_vu = {0, 1};
    s.bdo_r = {idx_b1_0}; s.bdo_c = {idx_c}; s.bdo_h = {-0.05};
    s.bdo_dnu_len = {1}; s.bdo_dnu_0 = {1}; s.bdo_dnu_1 = {0};
    s.bdo_dmu_len = {0}; s.bdo_dmu_0 = {0}; s.bdo_dmu_1 = {0};
    s.bdo_vlen = {0}; s.bdo_va = {0};

    Layer3Engine eng(s, false);

    std::vector<double> C_dyn(s.n_dyn);
    for (auto& x : C_dyn) x = nd(rng);

    set_num_threads(1);
    auto [e1, g1] = eng.value_and_grad(C_dyn.data());

    // Finite-difference gradient check across EVERY single component of C_dyn!
    const double eps = 1e-6;
    double max_g_err = 0.0;
    for (int k = 0; k < s.n_dyn; ++k) {
        auto cp = C_dyn, cm = C_dyn;
        cp[k] += eps;
        cm[k] -= eps;
        double ep = eng.value_and_grad(cp.data()).first;
        double em = eng.value_and_grad(cm.data()).first;
        double fd = (ep - em) / (2.0 * eps);
        max_g_err = std::max(max_g_err, std::abs(g1[k] - fd));
    }
    check_tol("Layer3Engine::value_and_grad exact analytical adjoint vs FD", max_g_err, 1e-9);

    // Exact 1-vs-4 OpenMP thread determinism check!
    set_num_threads(4);
    auto [e4, g4] = eng.value_and_grad(C_dyn.data());
    double max_tdiff = std::abs(e1 - e4);
    for (int k = 0; k < s.n_dyn; ++k) max_tdiff = std::max(max_tdiff, std::abs(g1[k] - g4[k]));
    check_exact_zero("Layer3Engine 1-vs-4 OpenMP thread determinism", max_tdiff);
    set_num_threads(1);

    // Optional CUDA/cuBLAS FP64 vs CPU exact parity check
    if (cuda_is_available()) {
        Layer3Engine eng_gpu(s, true);
        auto [eg, gg] = eng_gpu.value_and_grad(C_dyn.data());
        double max_gdiff = std::abs(e1 - eg);
        for (int k = 0; k < s.n_dyn; ++k) max_gdiff = std::max(max_gdiff, std::abs(g1[k] - gg[k]));
        check_tol("Layer3Engine CUDA/cuBLAS FP64 vs CPU exact parity", max_gdiff, 1e-13);
    }
}

void test_triples_secular_and_cavity() {
    // 1. Counterexample T-A: M=100 degenerate intruder states (Delta=0, R_k = 0.05) -> exact -sqrt(M)*|R| = -0.5!
    const int M = 100;
    std::vector<double> r2(M, 0.05 * 0.05);
    std::vector<double> d0(M, 0.0);
    double lam = solve_arrowhead_secular({r2.data()}, {d0.data()}, {static_cast<size_t>(M)});
    check_tol("Arrowhead secular Counterexample T-A exact -sqrt(M)*|R|", std::abs(lam - (-0.5)), 1e-14);

    // 2. Non-degenerate Arrowhead secular residual check
    std::vector<double> r2b = {0.04, 0.09, 0.01, 0.16};
    std::vector<double> db  = {0.2, 0.5, 0.05, 1.1};
    double lamb = solve_arrowhead_secular({r2b.data()}, {db.data()}, {r2b.size()});
    double f_res = lamb;
    for (size_t i = 0; i < r2b.size(); ++i) f_res += r2b[i] / (db[i] - lamb);
    check_tol("Arrowhead secular root residual |f(lam)|", std::abs(f_res), 1e-14);

    // 3. Triples cavity fixed point on shared-occupied star (Counterexample T-B):
    // 4 blocks sharing occ vertex 0: {0,1}, {0,2}, {0,3}, {0,4}, each with W_tot = W_int = 1.0, n_virt = 0.
    // Exact fixed point: m_{0->O} = 1 / (1 + 3 * 1.0) = 0.25, p_bar_O = 0.25 / (1 + 0.25) = 0.2!
    std::vector<std::vector<int>> blocks = {{0, 1}, {0, 2}, {0, 3}, {0, 4}};
    std::vector<double> Wt(4, 1.0), Wi(4, 1.0), Wva;
    auto cav = solve_triples_cavity_fixed_point(5, 0, blocks, Wt, Wi, Wva, 1e-15, 500);
    double err_tb = 0.0;
    for (int b = 0; b < 4; ++b) err_tb = std::max(err_tb, std::abs(cav.p_bar_O[b] - 0.2));
    check_tol("Triples cavity Counterexample T-B exact star fixed point", err_tb, 1e-13);

    // 4. Theorem 4.1: exact 0.0 on N=2 system (n_c=0, n_p=1, n_s=0, n_e=3)
    TriplesParams p2;
    p2.n_c = 0; p2.n_p = 1; p2.n_s = 0; p2.n_e = 3;
    auto r2_res = compute_triples(p2, false);
    check_exact_zero("compute_triples Theorem 4.1 exact 0.0 on N=2", r2_res.de_t);
}

}  // namespace

int main() {
    std::cout << "=== PC-FMT v2 C++20/OpenMP/BLAS Production Kernel CTest ===\n";
    std::cout << "BLAS=" << PCFMT_BLAS_NAME
              << ", CUDA=" << (cuda_is_available() ? cuda_device_name() : "OFF") << "\n";

    try {
        test_cholesky_and_mo_eri();
        test_1a2_and_kikuchi3();
        test_vcav_v1_and_v2_vjp();
        test_ex2v_gradients();
        test_layer12_grad_hvp_rdms();
        test_layer3_grad_and_determinism();
        test_triples_secular_and_cavity();
    } catch (const std::exception& e) {
        std::cerr << "[FATAL] Uncaught exception: " << e.what() << "\n";
        return 1;
    }

    std::cout << "=== Summary: " << g_pass << " passed, " << g_fail << " failed ===\n";
    return (g_fail == 0) ? 0 : 1;
}
