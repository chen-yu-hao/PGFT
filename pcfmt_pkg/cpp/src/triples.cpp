#include "pcfmt/triples.hpp"
#include "pcfmt/common.hpp"
#include "pcfmt/cuda_backend.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include <cblas.h>
#include <omp.h>

namespace pcfmt {

namespace {

constexpr double kInvSqrt2  = 0.70710678118654752440084436210485;
constexpr double kInvSqrt3  = 0.57735026918962576450914878050196;
constexpr double kInvSqrt6  = 0.40824829046386301636621401245098;
constexpr double kInvSqrt12 = 0.28867513459481288225457439025098;
constexpr double kSqrt3     = 1.73205080756887729352744634150587;

struct ExtMode {
    std::vector<double> R;  // (nv * nv * nv,)
    double eps_h = 0.0;
    double de_dyn = 0.0;
};

struct BlockResiduals {
    std::vector<ExtMode> ext_modes;
    std::vector<double> int_R;  // (0 or 4)
    std::vector<double> int_D;  // (0 or 4)
};

// Solve Arrowhead secular equation directly over compact ExtMode list (without materializing D(nv^3)!)
double solve_arrowhead_compact(
    const BlockResiduals& blk,
    int nv,
    const double* fv_diag,
    double tol = 1e-15,
    int max_iter = 50
) {
    const int nv2 = nv * nv;
    const size_t nv3 = static_cast<size_t>(nv) * nv2;

    double r2_sum = 0.0;
    double pt2 = 0.0;

    for (const auto& em : blk.ext_modes) {
        const double* R = em.R.data();
        const double eps_h = em.eps_h;
        const double de_dyn = em.de_dyn;
        for (int a = 0; a < nv; ++a) {
            const double fa = fv_diag[a];
            for (int b = 0; b < nv; ++b) {
                const double fab = fa + fv_diag[b] - eps_h;
                const double* R_ab = R + (static_cast<size_t>(a) * nv + b) * nv;
                for (int c = 0; c < nv; ++c) {
                    const double r = R_ab[c];
                    const double r2 = r * r;
                    r2_sum += r2;
                    if (r2 > 0.0) {
                        const double d = std::max(0.0, fab + fv_diag[c]) + de_dyn;
                        pt2 += r2 / std::max(d, 1e-12);
                    }
                }
            }
        }
    }
    for (size_t k = 0; k < blk.int_R.size(); ++k) {
        const double r2 = blk.int_R[k] * blk.int_R[k];
        r2_sum += r2;
        pt2 += r2 / std::max(blk.int_D[k], 1e-12);
    }

    if (r2_sum <= 1e-32) return 0.0;

    const double r_norm = std::sqrt(r2_sum);
    double lam = -std::min(r_norm, pt2);
    double lo_b = -r_norm * (1.0 + 1e-12);
    double hi_b = 0.0;

    for (int it = 0; it < max_iter; ++it) {
        double f_val = lam;
        double df_val = 1.0;

        for (const auto& em : blk.ext_modes) {
            const double* R = em.R.data();
            const double eps_h = em.eps_h;
            const double de_dyn = em.de_dyn;
            for (int a = 0; a < nv; ++a) {
                const double fa = fv_diag[a];
                for (int b = 0; b < nv; ++b) {
                    const double fab = fa + fv_diag[b] - eps_h;
                    const double* R_ab = R + (static_cast<size_t>(a) * nv + b) * nv;
                    for (int c = 0; c < nv; ++c) {
                        const double r = R_ab[c];
                        const double r2 = r * r;
                        if (r2 == 0.0) continue;
                        const double d = std::max(0.0, fab + fv_diag[c]) + de_dyn;
                        const double inv_d = 1.0 / std::max(d - lam, 1e-30);
                        f_val += r2 * inv_d;
                        df_val += r2 * inv_d * inv_d;
                    }
                }
            }
        }
        for (size_t k = 0; k < blk.int_R.size(); ++k) {
            const double r2 = blk.int_R[k] * blk.int_R[k];
            const double inv_d = 1.0 / std::max(blk.int_D[k] - lam, 1e-30);
            f_val += r2 * inv_d;
            df_val += r2 * inv_d * inv_d;
        }

        if (f_val < 0.0) lo_b = std::max(lo_b, lam);
        else hi_b = std::min(hi_b, lam);

        double lam_new = lam - f_val / df_val;
        if (lam_new <= lo_b || lam_new >= hi_b) {
            lam_new = 0.5 * (lo_b + hi_b);
        }
        if (std::abs(lam_new - lam) <= tol * std::max(1.0, std::abs(lam)) &&
            std::abs(f_val) <= 1e-14 * std::max(1.0, r_norm)) {
            lam = lam_new;
            break;
        }
        lam = lam_new;
    }

    (void)nv3;
    return std::min(0.0, lam);
}

struct T3Metrics {
    std::vector<std::array<int, 3>> triples;
    std::vector<double> g_q;
    std::vector<double> U_q;   // (d_O, n_q)
    std::vector<double> g_d;
    std::vector<double> U_dS;  // (d_O, n_d)
    std::vector<double> U_dT;  // (d_O, n_d)
};

T3Metrics build_t3_spin_metrics_cpp(
    const double* gam_s,
    const double* Gamma_act,
    int n_act,
    const std::vector<int>& orbs_A,
    const std::vector<int>& orbs_B,
    const std::vector<int>& orbs_C,
    double eig_tol
) {
    T3Metrics out;
    std::vector<int> a_act, b_act, c_act;
    for (int p : orbs_A) if (gam_s[p] > eig_tol) a_act.push_back(p);
    for (int q : orbs_B) if (gam_s[q] > eig_tol) b_act.push_back(q);
    for (int r : orbs_C) if (gam_s[r] > eig_tol) c_act.push_back(r);

    for (int p : a_act) {
        for (int q : b_act) {
            for (int r : c_act) {
                out.triples.push_back({p, q, r});
            }
        }
    }
    const int d_O = static_cast<int>(out.triples.size());
    if (d_O == 0) return out;

    const size_t na = static_cast<size_t>(n_act);
    auto G_at = [&](int p, int q, int r, int s) -> double {
        return Gamma_act[((static_cast<size_t>(p) * na + q) * na + r) * na + s];
    };
    auto K_elem = [&](int p, int q, int p2, int q2) -> double {
        return -0.5 * G_at(p, q2, q, p2) - 0.25 * G_at(p, p2, q, q2);
    };

    std::vector<double> G_q(static_cast<size_t>(d_O) * d_O, 0.0);
    std::vector<double> G_d(static_cast<size_t>(2 * d_O) * (2 * d_O), 0.0);
    const int d2 = 2 * d_O;

    for (int idx1 = 0; idx1 < d_O; ++idx1) {
        const int p = out.triples[idx1][0];
        const int q = out.triples[idx1][1];
        const int r = out.triples[idx1][2];
        for (int idx2 = 0; idx2 < d_O; ++idx2) {
            const int p2 = out.triples[idx2][0];
            const int q2 = out.triples[idx2][1];
            const int r2 = out.triples[idx2][2];

            const double gp = (p == p2) ? gam_s[p] : 0.0;
            const double gq = (q == q2) ? gam_s[q] : 0.0;
            const double gr = (r == r2) ? gam_s[r] : 0.0;
            const double ggg = gp * gq * gr;
            const double t_ab = gr * K_elem(p, q, p2, q2);
            const double t_bc = gp * K_elem(q, r, q2, r2);
            const double t_ca = gq * K_elem(r, p, r2, p2);

            G_q[static_cast<size_t>(idx1) * d_O + idx2] =
                0.5 * ggg + (2.0 / 3.0) * (t_ab + t_bc + t_ca);
            const double g_ss = 0.25 * ggg - t_ab;
            const double g_tt = 0.25 * ggg + (1.0 / 3.0) * t_ab - (2.0 / 3.0) * (t_bc + t_ca);
            const double g_st = kInvSqrt3 * (t_ca - t_bc);

            G_d[static_cast<size_t>(idx1) * d2 + idx2] = g_ss;
            G_d[static_cast<size_t>(d_O + idx1) * d2 + (d_O + idx2)] = g_tt;
            G_d[static_cast<size_t>(idx1) * d2 + (d_O + idx2)] = g_st;
            G_d[static_cast<size_t>(d_O + idx2) * d2 + idx1] = g_st;
        }
    }

    // Symmetrize G_q and G_d identically to NumPy
    for (int i = 0; i < d_O; ++i) {
        for (int j = i + 1; j < d_O; ++j) {
            double s = 0.5 * (G_q[static_cast<size_t>(i) * d_O + j] + G_q[static_cast<size_t>(j) * d_O + i]);
            G_q[static_cast<size_t>(i) * d_O + j] = s;
            G_q[static_cast<size_t>(j) * d_O + i] = s;
        }
    }
    for (int i = 0; i < d2; ++i) {
        for (int j = i + 1; j < d2; ++j) {
            double s = 0.5 * (G_d[static_cast<size_t>(i) * d2 + j] + G_d[static_cast<size_t>(j) * d2 + i]);
            G_d[static_cast<size_t>(i) * d2 + j] = s;
            G_d[static_cast<size_t>(j) * d2 + i] = s;
        }
    }

    std::vector<double> eq(d_O), Uq(static_cast<size_t>(d_O) * d_O);
    lapack_dsyevd(d_O, G_q.data(), eq.data(), Uq.data());
    std::vector<int> kq_idx;
    for (int j = 0; j < d_O; ++j) {
        if (eq[j] > eig_tol) kq_idx.push_back(j);
    }
    const int n_q = static_cast<int>(kq_idx.size());
    out.g_q.resize(n_q);
    out.U_q.resize(static_cast<size_t>(d_O) * n_q);
    for (int b = 0; b < n_q; ++b) {
        const int col = kq_idx[b];
        out.g_q[b] = eq[col];
        for (int i = 0; i < d_O; ++i) {
            out.U_q[static_cast<size_t>(i) * n_q + b] = Uq[static_cast<size_t>(i) * d_O + col];
        }
    }

    std::vector<double> ed(d2), Ud(static_cast<size_t>(d2) * d2);
    lapack_dsyevd(d2, G_d.data(), ed.data(), Ud.data());
    std::vector<int> kd_idx;
    for (int j = 0; j < d2; ++j) {
        if (ed[j] > eig_tol) kd_idx.push_back(j);
    }
    const int n_d = static_cast<int>(kd_idx.size());
    out.g_d.resize(n_d);
    out.U_dS.resize(static_cast<size_t>(d_O) * n_d);
    out.U_dT.resize(static_cast<size_t>(d_O) * n_d);
    for (int b = 0; b < n_d; ++b) {
        const int col = kd_idx[b];
        out.g_d[b] = ed[col];
        for (int i = 0; i < d_O; ++i) {
            out.U_dS[static_cast<size_t>(i) * n_d + b] = Ud[static_cast<size_t>(i) * d2 + col];
            out.U_dT[static_cast<size_t>(i) * n_d + b] = Ud[static_cast<size_t>(d_O + i) * d2 + col];
        }
    }

    return out;
}

struct T2SingletMode {
    double g = 0.0;
    std::vector<double> u_vec;
    std::vector<std::pair<int, int>> pairs_A;
    int r = -1;
};

struct T2TripletMode {
    double g_q = 0.0;
    double g_d = 0.0;
    int p = -1, q = -1, r = -1;
};

struct T2Metrics {
    std::vector<T2SingletMode> singlet_modes;
    std::vector<T2TripletMode> triplet_modes;
};

T2Metrics build_t2_spin_metrics_cpp(
    const double* gam_s,
    const double* Gamma_act,
    int n_act,
    const std::vector<int>& orbs_A,
    const std::vector<int>& orbs_B,
    double eig_tol
) {
    T2Metrics out;
    std::vector<std::pair<int, int>> pairs_A0;
    for (size_t i = 0; i < orbs_A.size(); ++i) {
        for (size_t j = i; j < orbs_A.size(); ++j) {
            pairs_A0.emplace_back(orbs_A[i], orbs_A[j]);
        }
    }
    std::vector<int> b_act;
    for (int r : orbs_B) if (gam_s[r] > eig_tol) b_act.push_back(r);
    if (pairs_A0.empty() || b_act.empty()) return out;

    const size_t na = static_cast<size_t>(n_act);
    auto G_at = [&](int p, int q, int r, int s) -> double {
        return Gamma_act[((static_cast<size_t>(p) * na + q) * na + r) * na + s];
    };

    const int n0 = static_cast<int>(pairs_A0.size());
    std::vector<double> M0(static_cast<size_t>(n0) * n0, 0.0);
    for (int i1 = 0; i1 < n0; ++i1) {
        const int p = pairs_A0[i1].first, q = pairs_A0[i1].second;
        const double fpq = (p == q) ? std::sqrt(2.0) : 1.0;
        for (int i2 = 0; i2 < n0; ++i2) {
            const int p2 = pairs_A0[i2].first, q2 = pairs_A0[i2].second;
            const double fpq2 = (p2 == q2) ? std::sqrt(2.0) : 1.0;
            M0[static_cast<size_t>(i1) * n0 + i2] =
                (G_at(p, p2, q, q2) + G_at(p, q2, q, p2)) / (2.0 * fpq * fpq2);
        }
    }
    for (int i = 0; i < n0; ++i) {
        for (int j = i + 1; j < n0; ++j) {
            double s = 0.5 * (M0[static_cast<size_t>(i) * n0 + j] + M0[static_cast<size_t>(j) * n0 + i]);
            M0[static_cast<size_t>(i) * n0 + j] = s;
            M0[static_cast<size_t>(j) * n0 + i] = s;
        }
    }

    std::vector<double> e0(n0), U0(static_cast<size_t>(n0) * n0);
    lapack_dsyevd(n0, M0.data(), e0.data(), U0.data());

    for (int r : b_act) {
        const double gr = gam_s[r];
        for (int al = 0; al < n0; ++al) {
            if (e0[al] > eig_tol) {
                T2SingletMode sm;
                sm.g = e0[al] * gr;
                sm.u_vec.resize(n0);
                for (int i = 0; i < n0; ++i) {
                    sm.u_vec[i] = U0[static_cast<size_t>(i) * n0 + al];
                }
                sm.pairs_A = pairs_A0;
                sm.r = r;
                out.singlet_modes.push_back(std::move(sm));
            }
        }
    }

    if (orbs_A.size() == 2) {
        const int p = orbs_A[0], q = orbs_A[1];
        const double m1 = (G_at(p, p, q, q) - G_at(p, q, q, p)) / 6.0;
        if (m1 > eig_tol) {
            for (int r : b_act) {
                const double gr = gam_s[r];
                out.triplet_modes.push_back({2.0 * m1 * gr, 1.0 * m1 * gr, p, q, r});
            }
        }
    }

    return out;
}

// Local spin correlation shift de_spin_loc(pair_set) exact match to pcfmt_v2_engine.py lines 1805-1816
double eval_de_spin_loc(
    int n_p,
    const std::vector<double>& e2_mat,
    const std::vector<double>& e3_ten,
    const int* pair_ids,
    int n_ids
) {
    if (n_p < 2 || n_ids == 0) return 0.0;
    std::vector<uint8_t> mask(n_p, 0);
    for (int i = 0; i < n_ids; ++i) mask[pair_ids[i]] = 1;

    double val = 0.0;
    for (int i = 0; i < n_p; ++i) {
        for (int j = 0; j < n_p; ++j) {
            if (mask[i] || mask[j]) {
                val += e2_mat[static_cast<size_t>(i) * n_p + j];
            }
        }
    }
    if (n_p >= 3 && !e3_ten.empty()) {
        for (int i = 0; i < n_p; ++i) {
            for (int j = 0; j < n_p; ++j) {
                for (int k = 0; k < n_p; ++k) {
                    if (mask[i] || mask[j] || mask[k]) {
                        val += e3_ten[(static_cast<size_t>(i) * n_p + j) * n_p + k];
                    }
                }
            }
        }
    }
    return std::max(0.0, -val);
}

void build_internal_3pair_block_cpp(
    int I, int J, int K,
    const TriplesParams& params,
    int n_alpha, int n_mo,
    const std::vector<double>& cos_t,
    const std::vector<double>& sin_t,
    const std::vector<double>& e2_mat,
    const std::vector<double>& e3_ten,
    const std::unordered_map<int, double>& c_bar_cpp,
    double de_dyn_loc_val,
    std::vector<double>& R_rot_out,
    std::vector<double>& D_rot_out
) {
    const int n_c = params.n_c;
    const int n_p = params.n_p;
    const size_t nm = static_cast<size_t>(n_mo);

    auto g_idx = [&](int px) -> int { return n_c + px; };
    auto u_idx = [&](int px) -> int { return n_alpha + px; };
    auto eri_at = [&](int a, int b, int c, int d) -> double {
        return params.eri[((static_cast<size_t>(a) * nm + b) * nm + c) * nm + d];
    };
    auto j_at = [&](int a, int b) -> double {
        return params.j_mat[static_cast<size_t>(a) * nm + b];
    };
    auto k_at = [&](int a, int b) -> double {
        return params.k_mat[static_cast<size_t>(a) * nm + b];
    };
    auto ctt_at = [&](int a, int b) -> double {
        return params.c_tt[static_cast<size_t>(a) * n_p + b];
    };
    auto get_cpp = [&](int a, int b) -> double {
        int lo = std::min(a, b), hi = std::max(a, b);
        auto it = c_bar_cpp.find(lo * n_p + hi);
        return (it != c_bar_cpp.end()) ? it->second : 0.0;
    };

    const int gI_id = n_c + I, gJ_id = n_c + J, gK_id = n_c + K;
    const double s_IJK = std::sqrt(std::max(0.0,
        params.p_bar_1[gI_id] * params.p_bar_1[gJ_id] * params.p_bar_1[gK_id]));
    double p000_val = 1.0;
    if (n_p >= 3 && !params.p000_spin.empty()) {
        p000_val = params.p000_spin[(static_cast<size_t>(I) * n_p + J) * n_p + K];
    }
    const double sp000 = std::sqrt(std::max(0.0, p000_val));

    auto delta_v_perp_TT = [&](int p1, int p2, int pk) -> double {
        const int gk = g_idx(pk), uk = u_idx(pk);
        const double ck = cos_t[pk], sk = sin_t[pk];
        double acc = 0.0;
        const int pxs[2] = {p1, p2};
        for (int px : pxs) {
            const int gx = g_idx(px), ux = u_idx(px);
            const double nxg = cos_t[px] * cos_t[px], nxu = sin_t[px] * sin_t[px];
            const int orbs[2] = {gx, ux};
            const double ns[2] = {nxg, nxu};
            for (int m = 0; m < 2; ++m) {
                const int orb = orbs[m];
                const double jk_g = j_at(gk, orb) - 0.5 * k_at(gk, orb);
                const double jk_u = j_at(uk, orb) - 0.5 * k_at(uk, orb);
                acc += (1.0 - 2.0 * ns[m]) * (jk_g - jk_u);
            }
        }
        return -2.0 * ck * sk * acc;
    };

    auto delta_v_perp_PP = [&](int p1, int p2, int pk) -> double {
        const int gk = g_idx(pk), uk = u_idx(pk);
        const double ck = cos_t[pk], sk = sin_t[pk];
        double acc = 0.0;
        const int pxs[2] = {p1, p2};
        for (int px : pxs) {
            const int gx = g_idx(px), ux = u_idx(px);
            const double nxg = cos_t[px] * cos_t[px], nxu = sin_t[px] * sin_t[px];
            const int orbs[2] = {gx, ux};
            const double dns[2] = {nxu - nxg, nxg - nxu};
            for (int m = 0; m < 2; ++m) {
                const int orb = orbs[m];
                const double jk_g = j_at(gk, orb) - 0.5 * k_at(gk, orb);
                const double jk_u = j_at(uk, orb) - 0.5 * k_at(uk, orb);
                acc += 2.0 * dns[m] * (jk_g - jk_u);
            }
        }
        return -2.0 * ck * sk * acc;
    };

    auto h_tt_perp_tri = [&](int pj, int pk) -> double {
        const int gj = g_idx(pj), uj = u_idx(pj);
        const int gk = g_idx(pk), uk = u_idx(pk);
        const double cj = cos_t[pj], sj = sin_t[pj];
        const double ck = cos_t[pk], sk = sin_t[pk];
        return -(-cj * sk + sj * ck) * eri_at(gj, gk, uj, uk)
               + (cj * ck - sj * sk) * eri_at(uj, gk, uk, gj);
    };

    auto v_tt_p1perp = [&](int p1, int p2) -> double {
        const int g1 = g_idx(p1), u1 = u_idx(p1);
        const int g2 = g_idx(p2), u2 = u_idx(p2);
        const double c1 = cos_t[p1], s1 = sin_t[p1];
        const double c2 = cos_t[p2], s2 = sin_t[p2];
        return kSqrt3 * (
            -(-s1 * c2 + c1 * s2) * eri_at(u1, g2, u2, g1)
            + (-s1 * s2 + c1 * c2) * eri_at(g1, g2, u1, u2)
        );
    };

    const int orientations[3][3] = {{I, J, K}, {I, K, J}, {J, K, I}};
    double R_int[4] = {0.0, 0.0, 0.0, 0.0};
    for (int m = 0; m < 3; ++m) {
        const int p1 = orientations[m][0], p2 = orientations[m][1], pk = orientations[m][2];
        const double t_spin =
            ctt_at(p1, p2) * delta_v_perp_TT(p1, p2, pk)
            + ctt_at(p1, pk) * h_tt_perp_tri(p2, pk)
            + ctt_at(p2, pk) * h_tt_perp_tri(p1, pk);
        const double t_cpp =
            get_cpp(p1, pk) * std::sqrt(std::max(0.0, params.p_bar_1[n_c + p2])) * v_tt_p1perp(p1, p2)
            + get_cpp(p2, pk) * std::sqrt(std::max(0.0, params.p_bar_1[n_c + p1])) * v_tt_p1perp(p2, p1);
        R_int[m] = s_IJK * sp000 * t_spin + t_cpp;
    }
    R_int[3] =
        get_cpp(I, J) * std::sqrt(std::max(0.0, params.p_bar_1[gK_id])) * delta_v_perp_PP(I, J, K)
        + get_cpp(I, K) * std::sqrt(std::max(0.0, params.p_bar_1[gJ_id])) * delta_v_perp_PP(I, K, J)
        + get_cpp(J, K) * std::sqrt(std::max(0.0, params.p_bar_1[gI_id])) * delta_v_perp_PP(J, K, I);

    auto F_ijk_diag = [&](int orb) -> double {
        const size_t diag_off = static_cast<size_t>(orb) * nm + orb;
        const size_t mat_sz = nm * nm;
        return params.f_vavg[diag_off]
             - params.v_grp_full[static_cast<size_t>(gI_id) * mat_sz + diag_off]
             - params.v_grp_full[static_cast<size_t>(gJ_id) * mat_sz + diag_off]
             - params.v_grp_full[static_cast<size_t>(gK_id) * mat_sz + diag_off];
    };

    auto e_ref_1 = [&](int px) -> double {
        const int gx = g_idx(px), ux = u_idx(px);
        const double cx = cos_t[px], sx = sin_t[px];
        return 2.0 * cx * cx * F_ijk_diag(gx) + 2.0 * sx * sx * F_ijk_diag(ux)
             + cx * cx * j_at(gx, gx) + sx * sx * j_at(ux, ux) + 2.0 * cx * sx * k_at(gx, ux);
    };
    auto e_perp_1 = [&](int px) -> double {
        const int gx = g_idx(px), ux = u_idx(px);
        const double cx = cos_t[px], sx = sin_t[px];
        return 2.0 * sx * sx * F_ijk_diag(gx) + 2.0 * cx * cx * F_ijk_diag(ux)
             + sx * sx * j_at(gx, gx) + cx * cx * j_at(ux, ux) - 2.0 * cx * sx * k_at(gx, ux);
    };
    auto e_trip_1 = [&](int px) -> double {
        const int gx = g_idx(px), ux = u_idx(px);
        return F_ijk_diag(gx) + F_ijk_diag(ux) + j_at(gx, ux) - k_at(gx, ux);
    };
    auto inter_sing = [&](int px, int py, bool perp_x, bool perp_y) -> double {
        const int gx = g_idx(px), ux = u_idx(px);
        const int gy = g_idx(py), uy = u_idx(py);
        const double nx0 = perp_x ? (sin_t[px] * sin_t[px]) : (cos_t[px] * cos_t[px]);
        const double nx1 = perp_x ? (cos_t[px] * cos_t[px]) : (sin_t[px] * sin_t[px]);
        const double ny0 = perp_y ? (sin_t[py] * sin_t[py]) : (cos_t[py] * cos_t[py]);
        const double ny1 = perp_y ? (cos_t[py] * cos_t[py]) : (sin_t[py] * sin_t[py]);
        const int oxs[2] = {gx, ux}, oys[2] = {gy, uy};
        const double wxs[2] = {nx0, nx1}, wys[2] = {ny0, ny1};
        double val = 0.0;
        for (int a = 0; a < 2; ++a) {
            for (int b = 0; b < 2; ++b) {
                val += 4.0 * wxs[a] * wys[b] * j_at(oxs[a], oys[b])
                     - 2.0 * wxs[a] * wys[b] * k_at(oxs[a], oys[b]);
            }
        }
        return val;
    };
    auto inter_TT = [&](int px, int py) -> double {
        const int oxs[2] = {g_idx(px), u_idx(px)};
        const int oys[2] = {g_idx(py), u_idx(py)};
        double val = 0.0;
        for (int ox : oxs) {
            for (int oy : oys) {
                val += j_at(ox, oy) + 0.5 * k_at(ox, oy);
            }
        }
        return val;
    };
    auto inter_T_perp = [&](int px, int pk) -> double {
        const int oxs[2] = {g_idx(px), u_idx(px)};
        const int oks[2] = {g_idx(pk), u_idx(pk)};
        const double wks[2] = {sin_t[pk] * sin_t[pk], cos_t[pk] * cos_t[pk]};
        double val = 0.0;
        for (int ox : oxs) {
            for (int b = 0; b < 2; ++b) {
                val += 2.0 * wks[b] * j_at(ox, oks[b]) - wks[b] * k_at(ox, oks[b]);
            }
        }
        return val;
    };

    const double e_ref_tot =
        e_ref_1(I) + e_ref_1(J) + e_ref_1(K)
        + inter_sing(I, J, false, false) + inter_sing(I, K, false, false) + inter_sing(J, K, false, false);
    const int pset[3] = {I, J, K};
    const double shift_loc = eval_de_spin_loc(n_p, e2_mat, e3_ten, pset, 3) + std::max(0.0, -de_dyn_loc_val);

    double H4[16] = {};
    for (int m = 0; m < 3; ++m) {
        const int p1 = orientations[m][0], p2 = orientations[m][1], pk = orientations[m][2];
        const double e_m = e_trip_1(p1) + e_trip_1(p2) + e_perp_1(pk)
                         + inter_TT(p1, p2) + inter_T_perp(p1, pk) + inter_T_perp(p2, pk);
        H4[m * 4 + m] = (e_m - e_ref_tot) + shift_loc;
    }
    const double e_ppp =
        e_perp_1(I) + e_perp_1(J) + e_perp_1(K)
        + inter_sing(I, J, true, true) + inter_sing(I, K, true, true) + inter_sing(J, K, true, true);
    H4[3 * 4 + 3] = (e_ppp - e_ref_tot) + shift_loc;

    auto h_ttp_ttp = [&](int pa, int pb) -> double {
        const int ga = g_idx(pa), ua = u_idx(pa);
        const int gb = g_idx(pb), ub = u_idx(pb);
        const double ca = cos_t[pa], sa = sin_t[pa];
        const double cb = cos_t[pb], sb = sin_t[pb];
        return -(sa * sb + ca * cb) * eri_at(ga, gb, ua, ub)
               - (ca * sb + sa * cb) * eri_at(ua, gb, ub, ga);
    };
    auto h_ttp_ppp = [&](int p1, int p2) -> double {
        const int g1 = g_idx(p1), u1 = u_idx(p1);
        const int g2 = g_idx(p2), u2 = u_idx(p2);
        const double c1 = cos_t[p1], s1 = sin_t[p1];
        const double c2 = cos_t[p2], s2 = sin_t[p2];
        return kSqrt3 * (
            -(c1 * c2 + s1 * s2) * eri_at(u1, g2, u2, g1)
            - (c1 * s2 + s1 * c2) * eri_at(g1, g2, u1, u2)
        );
    };

    H4[0 * 4 + 1] = H4[1 * 4 + 0] = h_ttp_ttp(J, K);
    H4[0 * 4 + 2] = H4[2 * 4 + 0] = h_ttp_ttp(I, K);
    H4[1 * 4 + 2] = H4[2 * 4 + 1] = h_ttp_ttp(I, J);
    for (int m = 0; m < 3; ++m) {
        const double v = h_ttp_ppp(orientations[m][0], orientations[m][1]);
        H4[m * 4 + 3] = H4[3 * 4 + m] = v;
    }

    double evals[4], evecs[16];
    lapack_dsyevd(4, H4, evals, evecs);

    R_rot_out.resize(4);
    D_rot_out.resize(4);
    for (int j = 0; j < 4; ++j) {
        double s = 0.0;
        for (int i = 0; i < 4; ++i) {
            s += evecs[i * 4 + j] * R_int[i];
        }
        R_rot_out[j] = s;
        D_rot_out[j] = std::max(evals[j], 0.0);
    }
}

}  // namespace

double solve_arrowhead_secular(
    const std::vector<const double*>& r2_ptrs,
    const std::vector<const double*>& d_ptrs,
    const std::vector<size_t>& sizes,
    double tol,
    int max_iter
) {
    double r2_sum = 0.0;
    double pt2 = 0.0;
    const size_t n_chunks = sizes.size();
    for (size_t c = 0; c < n_chunks; ++c) {
        const size_t n = sizes[c];
        const double* r2 = r2_ptrs[c];
        const double* d = d_ptrs[c];
        for (size_t i = 0; i < n; ++i) {
            r2_sum += r2[i];
            pt2 += r2[i] / std::max(d[i], 1e-12);
        }
    }
    if (r2_sum <= 1e-32) return 0.0;

    const double r_norm = std::sqrt(r2_sum);
    double lam = -std::min(r_norm, pt2);
    double lo_b = -r_norm * (1.0 + 1e-12);
    double hi_b = 0.0;

    for (int it = 0; it < max_iter; ++it) {
        double f_val = lam;
        double df_val = 1.0;
        for (size_t c = 0; c < n_chunks; ++c) {
            const size_t n = sizes[c];
            const double* r2 = r2_ptrs[c];
            const double* d = d_ptrs[c];
            for (size_t i = 0; i < n; ++i) {
                const double inv_d = 1.0 / std::max(d[i] - lam, 1e-30);
                f_val += r2[i] * inv_d;
                df_val += r2[i] * inv_d * inv_d;
            }
        }
        if (f_val < 0.0) lo_b = std::max(lo_b, lam);
        else hi_b = std::min(hi_b, lam);

        double lam_new = lam - f_val / df_val;
        if (lam_new <= lo_b || lam_new >= hi_b) {
            lam_new = 0.5 * (lo_b + hi_b);
        }
        if (std::abs(lam_new - lam) <= tol * std::max(1.0, std::abs(lam)) &&
            std::abs(f_val) <= 1e-14 * std::max(1.0, r_norm)) {
            lam = lam_new;
            break;
        }
        lam = lam_new;
    }
    return std::min(0.0, lam);
}

TriplesCavityResult solve_triples_cavity_fixed_point(
    int n_occ,
    int n_virt,
    const std::vector<std::vector<int>>& block_O_list,
    const std::vector<double>& W_tot,
    const std::vector<double>& W_int,
    const std::vector<double>& W_va,
    double tol,
    int max_iter,
    double damping
) {
    TriplesCavityResult res;
    const int n_blk = static_cast<int>(block_O_list.size());
    if (n_blk == 0) return res;

    std::vector<std::vector<int>> occ_to_blks(n_occ);
    for (int b = 0; b < n_blk; ++b) {
        for (int I : block_O_list[b]) {
            occ_to_blks[I].push_back(b);
        }
    }

    // Disjointness matrix (n_blk, n_blk) as float64 for fast deterministic GEMM
    std::vector<double> disj(static_cast<size_t>(n_blk) * n_blk, 0.0);
    for (int b1 = 0; b1 < n_blk; ++b1) {
        const auto& O1 = block_O_list[b1];
        for (int b2 = b1 + 1; b2 < n_blk; ++b2) {
            const auto& O2 = block_O_list[b2];
            bool is_disj = true;
            for (int x : O1) {
                for (int y : O2) {
                    if (x == y) { is_disj = false; break; }
                }
                if (!is_disj) break;
            }
            if (is_disj) {
                disj[static_cast<size_t>(b1) * n_blk + b2] = 1.0;
                disj[static_cast<size_t>(b2) * n_blk + b1] = 1.0;
            }
        }
    }

    std::vector<double> S_O(n_blk, 0.0);
    std::vector<double> n_deg(n_blk, 1.0);
    for (int b = 0; b < n_blk; ++b) {
        double s = 0.0;
        for (int a = 0; a < n_virt; ++a) {
            s += W_va[static_cast<size_t>(b) * n_virt + a];
        }
        S_O[b] = s;
        const double w_ext = std::max(0.0, W_tot[b] - W_int[b]);
        double nd = (w_ext > 1e-30) ? (s / std::max(w_ext, 1e-30)) : 1.0;
        n_deg[b] = std::clamp(nd, 1.0, 3.0);
    }

    const size_t bv = static_cast<size_t>(n_blk) * n_virt;
    std::vector<double> m_a_to_O(bv, 1.0);
    std::vector<double> m_O_to_ex_a(bv, 1.0);
    std::vector<std::vector<double>> m_I_to_O(n_blk);
    for (int b = 0; b < n_blk; ++b) {
        m_I_to_O[b].assign(block_O_list[b].size(), 1.0);
    }
    std::vector<double> W_tilde = W_tot;
    std::vector<double> p_bar_O(n_blk, 1.0);

    std::vector<double> W_scr(bv, 0.0);
    std::vector<double> L_Oa(bv, 0.0);
    std::vector<double> R_disj(bv, 0.0);
    std::vector<double> m_a_to_O_new(bv, 1.0);
    std::vector<double> m_O_to_ex_a_new(bv, 1.0);
    std::vector<double> W_tilde_new(n_blk, 0.0);
    std::vector<double> prod_all_new(n_blk, 1.0);
    std::vector<double> p_bar_new(n_blk, 1.0);
    std::vector<std::vector<double>> m_I_to_O_new(n_blk);
    for (int b = 0; b < n_blk; ++b) {
        m_I_to_O_new[b].assign(block_O_list[b].size(), 1.0);
    }

    for (int it = 0; it < max_iter; ++it) {
        if (n_virt > 0) {
            for (int b = 0; b < n_blk; ++b) {
                const double* wv_b = W_va.data() + static_cast<size_t>(b) * n_virt;
                const double* ma_b = m_a_to_O.data() + static_cast<size_t>(b) * n_virt;
                const double* mo_b = m_O_to_ex_a.data() + static_cast<size_t>(b) * n_virt;
                double* ws_b = W_scr.data() + static_cast<size_t>(b) * n_virt;
                double* lo_b = L_Oa.data() + static_cast<size_t>(b) * n_virt;
                double sum_wm = 0.0;
                for (int a = 0; a < n_virt; ++a) sum_wm += wv_b[a] * ma_b[a];
                const double exp_deg = n_deg[b] - 1.0;
                for (int a = 0; a < n_virt; ++a) {
                    const double denom_ex = S_O[b] - wv_b[a];
                    double m_bar_ex = (denom_ex > 1e-30)
                        ? (std::max(0.0, sum_wm - wv_b[a] * ma_b[a]) / std::max(denom_ex, 1e-30))
                        : 1.0;
                    m_bar_ex = std::clamp(m_bar_ex, 0.0, 1.0);
                    const double wscr = wv_b[a] * std::pow(m_bar_ex, exp_deg);
                    ws_b[a] = wscr;
                    lo_b[a] = mo_b[a] * wscr;
                }
            }
            det_dgemm(CblasNoTrans, CblasNoTrans,
                      n_blk, n_virt, n_blk,
                      1.0, disj.data(), n_blk,
                      L_Oa.data(), n_virt,
                      0.0, R_disj.data(), n_virt);
            for (int b = 0; b < n_blk; ++b) {
                double s_wt = 0.0;
                for (int a = 0; a < n_virt; ++a) {
                    const size_t idx = static_cast<size_t>(b) * n_virt + a;
                    const double ma_new = 1.0 / (1.0 + std::max(0.0, R_disj[idx]));
                    m_a_to_O_new[idx] = ma_new;
                    s_wt += W_scr[idx] * ma_new;
                }
                W_tilde_new[b] = W_int[b] + s_wt / n_deg[b];
            }
        } else {
            W_tilde_new = W_int;
        }

        double max_diff_I = 0.0;
        for (int b = 0; b < n_blk; ++b) {
            const auto& O = block_O_list[b];
            double prod_b = 1.0;
            for (size_t pos = 0; pos < O.size(); ++pos) {
                const int I = O[pos];
                double s_other = 0.0;
                for (int b2 : occ_to_blks[I]) {
                    if (b2 == b) continue;
                    const auto& O2 = block_O_list[b2];
                    double p_ex = 1.0;
                    for (size_t pos2 = 0; pos2 < O2.size(); ++pos2) {
                        if (O2[pos2] != I) p_ex *= m_I_to_O[b2][pos2];
                    }
                    s_other += W_tilde_new[b2] * p_ex;
                }
                const double v_new = 1.0 / (1.0 + std::max(0.0, s_other));
                max_diff_I = std::max(max_diff_I, std::abs(v_new - m_I_to_O[b][pos]));
                m_I_to_O_new[b][pos] = v_new;
                prod_b *= v_new;
            }
            prod_all_new[b] = prod_b;
            p_bar_new[b] = prod_b / (1.0 + W_tilde_new[b] * prod_b);
        }

        double max_diff_a = 0.0, max_diff_o = 0.0;
        if (n_virt > 0) {
            for (int b = 0; b < n_blk; ++b) {
                const double pb = prod_all_new[b];
                for (int a = 0; a < n_virt; ++a) {
                    const size_t idx = static_cast<size_t>(b) * n_virt + a;
                    const double w_ex_a = std::max(0.0, W_tilde_new[b] - W_scr[idx] * m_a_to_O_new[idx]);
                    const double mo_new = pb / (1.0 + w_ex_a * pb);
                    m_O_to_ex_a_new[idx] = mo_new;
                    max_diff_a = std::max(max_diff_a, std::abs(m_a_to_O_new[idx] - m_a_to_O[idx]));
                    max_diff_o = std::max(max_diff_o, std::abs(mo_new - m_O_to_ex_a[idx]));
                }
            }
            for (size_t idx = 0; idx < bv; ++idx) {
                m_a_to_O[idx] = (1.0 - damping) * m_a_to_O[idx] + damping * m_a_to_O_new[idx];
                m_O_to_ex_a[idx] = (1.0 - damping) * m_O_to_ex_a[idx] + damping * m_O_to_ex_a_new[idx];
            }
        }
        for (int b = 0; b < n_blk; ++b) {
            for (size_t pos = 0; pos < m_I_to_O[b].size(); ++pos) {
                m_I_to_O[b][pos] = (1.0 - damping) * m_I_to_O[b][pos] + damping * m_I_to_O_new[b][pos];
            }
        }
        W_tilde = W_tilde_new;
        p_bar_O = p_bar_new;

        const double diff = std::max({max_diff_I, max_diff_a, max_diff_o});
        if (diff < tol) break;
    }

    double max_vsat = 0.0;
    for (double v : m_a_to_O) max_vsat = std::max(max_vsat, 1.0 - v);

    res.m_a_to_O = std::move(m_a_to_O);
    res.p_bar_O = std::move(p_bar_O);
    res.m_O_to_ex_a = std::move(m_O_to_ex_a);
    res.W_tilde = std::move(W_tilde);
    res.max_virt_sat = max_vsat;
    return res;
}

TriplesResult compute_triples(const TriplesParams& params, bool use_cuda) {
    const auto t0 = std::chrono::steady_clock::now();
    TriplesResult res;

    const int n_c = params.n_c;
    const int n_p = params.n_p;
    const int n_s = params.n_s;
    const int n_e = params.n_e;
    const int n_vcav = params.n_vcav;
    const int n_alpha = n_c + n_p + n_s;
    const int n_beta = n_c + n_p;
    const int n_act = n_alpha + n_p;
    const int n_mo = n_act + n_e;
    const int n_grp = n_c + n_p + n_s;
    const bool weak_limit_mode = params.weak_limit_mode;
    const double eig_tol = params.eig_tol;

    if (n_grp < 2 || (n_alpha + n_beta) < 3) {
        const auto t1 = std::chrono::steady_clock::now();
        res.time_s = std::chrono::duration<double>(t1 - t0).count();
        return res;
    }

    // Occupied groups layout (matches OrbitalPartition)
    std::vector<std::vector<int>> groups(n_grp);
    std::vector<char> gtypes(n_grp);
    std::vector<double> grp_ne(n_grp);
    std::vector<int> orb_to_grp(n_act, -1);

    for (int c = 0; c < n_c; ++c) {
        groups[c] = {c};
        gtypes[c] = 'C';
        grp_ne[c] = 2.0;
        orb_to_grp[c] = c;
    }
    for (int I = 0; I < n_p; ++I) {
        const int grp = n_c + I;
        const int g = n_c + I;
        const int u = n_alpha + I;
        groups[grp] = {g, u};
        gtypes[grp] = 'P';
        grp_ne[grp] = 2.0;
        orb_to_grp[g] = grp;
        orb_to_grp[u] = grp;
    }
    for (int w = 0; w < n_s; ++w) {
        const int grp = n_c + n_p + w;
        const int o = n_c + n_p + w;
        groups[grp] = {o};
        gtypes[grp] = 'O';
        grp_ne[grp] = 1.0;
        orb_to_grp[o] = grp;
    }

    // Build unique unordered occupied blocks O in O_T (Patch P1-12: merged T-2!)
    std::vector<std::vector<int>> block_O_list;
    for (int A = 0; A < n_grp; ++A) {
        for (int B = A + 1; B < n_grp; ++B) {
            if (gtypes[A] != 'O' || gtypes[B] != 'O') {
                block_O_list.push_back({A, B});
            }
        }
    }
    for (int A = 0; A < n_grp; ++A) {
        for (int B = A + 1; B < n_grp; ++B) {
            for (int C = B + 1; C < n_grp; ++C) {
                block_O_list.push_back({A, B, C});
            }
        }
    }
    if (block_O_list.empty()) {
        const auto t1 = std::chrono::steady_clock::now();
        res.time_s = std::chrono::duration<double>(t1 - t0).count();
        return res;
    }

    // Precompute cos_t, sin_t, e2_mat, e3_ten, c_bar_cpp map
    std::vector<double> cos_t(n_p), sin_t(n_p);
    for (int I = 0; I < n_p; ++I) {
        cos_t[I] = std::cos(params.theta[I]);
        sin_t[I] = std::sin(params.theta[I]);
    }
    std::vector<double> e2_mat(static_cast<size_t>(n_p) * n_p, 0.0);
    if (n_p >= 2) {
        for (int i = 0; i < n_p; ++i) {
            for (int j = 0; j < n_p; ++j) {
                const size_t idx = static_cast<size_t>(i) * n_p + j;
                e2_mat[idx] = params.p00_spin[idx] * params.v_tt_mat[idx] * params.c_tt[idx]
                            + 0.5 * params.p_edge_spin[idx] * params.h_tt_mat[idx];
            }
        }
    }
    std::vector<double> e3_ten;
    if (n_p >= 3 && !params.p000_spin.empty()) {
        e3_ten.assign(static_cast<size_t>(n_p) * n_p * n_p, 0.0);
        for (int i = 0; i < n_p; ++i) {
            for (int j = 0; j < n_p; ++j) {
                if (i == j) continue;
                const double cij = params.c_tt[static_cast<size_t>(i) * n_p + j];
                for (int k = 0; k < n_p; ++k) {
                    if (k == i || k == j) continue;
                    const size_t idx = (static_cast<size_t>(i) * n_p + j) * n_p + k;
                    e3_ten[idx] = params.p000_spin[idx] * cij
                                * params.c_tt[static_cast<size_t>(i) * n_p + k]
                                * params.h_tt_tri_mat[static_cast<size_t>(j) * n_p + k];
                }
            }
        }
    }
    std::unordered_map<int, double> c_bar_cpp;
    for (size_t idx = 0; idx < params.c_bar_cpp_vals.size(); ++idx) {
        int a = params.c_bar_cpp_pairs[2 * idx];
        int b = params.c_bar_cpp_pairs[2 * idx + 1];
        int lo = std::min(a, b), hi = std::max(a, b);
        c_bar_cpp[lo * n_p + hi] = params.c_bar_cpp_vals[idx];
    }

    // Active virtual list v_list = {v : v_eta[v] > 1e-6} (constant across all blocks!)
    std::vector<int> v_list;
    v_list.reserve(n_vcav);
    for (int v = 0; v < n_vcav; ++v) {
        if (params.v_eta[v] > 1e-6) v_list.push_back(v);
    }
    const int nv = static_cast<int>(v_list.size());
    const int nv2 = nv * nv;
    const size_t nv3 = static_cast<size_t>(nv) * nv2;

    // Finding P2-6 locked: 1-RDM occupation weight w_m = min(1, max(0, gam_s[m]))
    std::vector<double> w_m_hole(n_act, 1.0);
    if (!weak_limit_mode) {
        for (int m = 0; m < n_act; ++m) {
            w_m_hole[m] = std::clamp(params.gam_s[m], 0.0, 1.0);
        }
    }

    // Pre-pack BLAS-ready tensors for O(n_o^3 n_v^4) zero-transpose GEMM!
    // V_ovvv_t[w, e, b*nv + c] = eri[w, v_orbs[v_list[c]], v_orbs[v_list[b]], v_orbs[e]]
    // t_bar_u_t[u, a*nv + b, m] = t_bar[u, m, v_list[a], v_list[b]]
    // V_ooov_w[v, w, m, c] = eri[m, v, w, v_orbs[v_list[c]]] * w_m_hole[m]
    std::vector<double> V_ovvv_t;
    std::vector<double> t_bar_u_t;
    std::vector<double> t_bar_uv_sliced;  // (n_act, n_act, nv, n_vcav)
    std::vector<double> V_ooov_w;         // (n_act, n_act, n_act, nv) indexed [v, w, m, c]
    std::unique_ptr<TriplesCudaContext> cuda_ctx;

    const size_t nm = static_cast<size_t>(n_mo);
    const size_t nvc = static_cast<size_t>(n_vcav);
    if (nv >= 2 && n_vcav > 0) {
        V_ovvv_t.resize(static_cast<size_t>(n_act) * n_vcav * nv2);
        t_bar_u_t.resize(static_cast<size_t>(n_act) * nv2 * n_act);
        t_bar_uv_sliced.resize(static_cast<size_t>(n_act) * n_act * nv * n_vcav);
        V_ooov_w.resize(static_cast<size_t>(n_act) * n_act * n_act * nv);

        const int nthreads = get_num_threads();
        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int w = 0; w < n_act; ++w) {
            double* dst_w = V_ovvv_t.data() + static_cast<size_t>(w) * n_vcav * nv2;
            const double* eri_w = params.eri.data() + static_cast<size_t>(w) * nm * nm * nm;
            for (int e = 0; e < n_vcav; ++e) {
                const int oe = params.v_orbs[e];
                double* dst_we = dst_w + static_cast<size_t>(e) * nv2;
                for (int b = 0; b < nv; ++b) {
                    const int ob = params.v_orbs[v_list[b]];
                    for (int c = 0; c < nv; ++c) {
                        const int oc = params.v_orbs[v_list[c]];
                        dst_we[static_cast<size_t>(b) * nv + c] =
                            eri_w[(static_cast<size_t>(oc) * nm + ob) * nm + oe];
                    }
                }
            }
        }

        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int u = 0; u < n_act; ++u) {
            double* dst_u = t_bar_u_t.data() + static_cast<size_t>(u) * nv2 * n_act;
            for (int m = 0; m < n_act; ++m) {
                const double* tb_um = params.t_bar.data() + (static_cast<size_t>(u) * n_act + m) * nvc * nvc;
                double* dst_sl = t_bar_uv_sliced.data() + (static_cast<size_t>(u) * n_act + m) * nv * n_vcav;
                for (int a = 0; a < nv; ++a) {
                    const int va = v_list[a];
                    std::memcpy(dst_sl + static_cast<size_t>(a) * n_vcav,
                                tb_um + static_cast<size_t>(va) * n_vcav,
                                static_cast<size_t>(n_vcav) * sizeof(double));
                    for (int b = 0; b < nv; ++b) {
                        const int vb = v_list[b];
                        dst_u[(static_cast<size_t>(a) * nv + b) * n_act + m] =
                            tb_um[static_cast<size_t>(va) * n_vcav + vb];
                    }
                }
            }
        }

        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int v = 0; v < n_act; ++v) {
            for (int w = 0; w < n_act; ++w) {
                double* dst_vw = V_ooov_w.data() + (static_cast<size_t>(v) * n_act + w) * n_act * nv;
                for (int m = 0; m < n_act; ++m) {
                    const double wm = w_m_hole[m];
                    const double* eri_mvw = params.eri.data() + ((static_cast<size_t>(m) * nm + v) * nm + w) * nm;
                    for (int c = 0; c < nv; ++c) {
                        dst_vw[static_cast<size_t>(m) * nv + c] = eri_mvw[params.v_orbs[v_list[c]]] * wm;
                    }
                }
            }
        }

        if (use_cuda && cuda_is_available()) {
            cuda_ctx = std::make_unique<TriplesCudaContext>(
                n_act, n_vcav, nv, V_ovvv_t.data(), t_bar_u_t.data()
            );
            if (!cuda_ctx->ok()) cuda_ctx.reset();
        }
    }

    // Precompute f_v_diag for both all-SOMO and general blocks
    std::vector<double> fv_diag_avg(nv, 0.0), fv_diag_a(nv, 0.0);
    for (int a = 0; a < nv; ++a) {
        const int orb = params.v_orbs[v_list[a]];
        fv_diag_avg[a] = params.f_vavg_eff[static_cast<size_t>(orb) * nm + orb];
        fv_diag_a[a]   = params.f_va_eff[static_cast<size_t>(orb) * nm + orb];
    }

    auto assemble_block = [&](const std::vector<int>& O) -> BlockResiduals {
        BlockResiduals blk;
        if (nv >= 2) {
            // Compute scale_c(nv)
            std::vector<double> scale_c(nv, 1.0);
            if (!weak_limit_mode) {
                if (O.size() == 2) {
                    const int A = O[0], B = O[1];
                    for (int c = 0; c < nv; ++c) {
                        const int vc = v_list[c];
                        const double mc = params.m_v2[(static_cast<size_t>(vc) * n_grp + A) * n_grp + B];
                        scale_c[c] = params.v_eta[vc] * std::sqrt(std::max(0.0, mc));
                    }
                } else {
                    const int A = O[0], B = O[1], C = O[2];
                    for (int c = 0; c < nv; ++c) {
                        const int vc = v_list[c];
                        const double denom =
                            params.R_tot_L3[vc]
                            - params.R_I_L3[static_cast<size_t>(A) * n_vcav + vc]
                            - params.R_I_L3[static_cast<size_t>(B) * n_vcav + vc]
                            - params.R_I_L3[static_cast<size_t>(C) * n_vcav + vc]
                            + params.L2_L3[(static_cast<size_t>(A) * n_grp + B) * n_vcav + vc]
                            + params.L2_L3[(static_cast<size_t>(A) * n_grp + C) * n_vcav + vc]
                            + params.L2_L3[(static_cast<size_t>(B) * n_grp + C) * n_vcav + vc];
                        const double mc = 1.0 / (1.0 + std::max(0.0, denom));
                        scale_c[c] = params.v_eta[vc] * std::sqrt(std::max(0.0, mc));
                    }
                }
            }

            std::unordered_map<int, std::vector<double>> X_cache;

            auto get_X = [&](int u, int v, int w) -> const std::vector<double>& {
                const int key = (u * n_act + v) * n_act + w;
                auto it = X_cache.find(key);
                if (it != X_cache.end()) return it->second;

                std::vector<double> X_val(nv3);
                const double* t_uv = t_bar_uv_sliced.data() + (static_cast<size_t>(u) * n_act + v) * nv * n_vcav;
                const double* v_vw = V_ooov_w.data() + (static_cast<size_t>(v) * n_act + w) * n_act * nv;

                if (cuda_ctx && cuda_ctx->ok()) {
                    #pragma omp critical(pcfmt_triples_cuda)
                    {
                        cuda_ctx->compute_PH_diff(u, w, t_uv, v_vw, X_val.data());
                    }
                } else {
                    const double* Vw = V_ovvv_t.data() + static_cast<size_t>(w) * n_vcav * nv2;
                    const double* Tu = t_bar_u_t.data() + static_cast<size_t>(u) * nv2 * n_act;
                    // P_abc (nv x nv^2) = t_uv (nv x n_vcav) @ Vw (n_vcav x nv^2)
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                nv, nv2, n_vcav,
                                1.0, t_uv, n_vcav, Vw, nv2,
                                0.0, X_val.data(), nv2);
                    // X_val (nv^2 x nv) -= Tu (nv^2 x n_act) @ v_vw (n_act x nv)
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                nv2, nv, n_act,
                                -1.0, Tu, n_act, v_vw, nv,
                                1.0, X_val.data(), nv);
                }

                double f_spec_sqrt = 1.0;
                if (!weak_limit_mode) {
                    const int gw = orb_to_grp[w];
                    if (gw != orb_to_grp[u] && gw != orb_to_grp[v]) {
                        f_spec_sqrt = std::sqrt(std::max(0.0, params.p_bar_1[gw]));
                    }
                }
                for (int ab = 0; ab < nv2; ++ab) {
                    double* row = X_val.data() + static_cast<size_t>(ab) * nv;
                    for (int c = 0; c < nv; ++c) {
                        row[c] *= scale_c[c] * f_spec_sqrt;
                    }
                }
                auto ins = X_cache.emplace(key, std::move(X_val));
                return ins.first->second;
            };

            auto compute_W_pqr_masked = [&](int p, int q_o, int r, int forbid_owner, std::vector<double>& W_out) {
                const auto& X_pqr = get_X(p, q_o, r);
                const auto& X_qpr = get_X(q_o, p, r);
                const auto& X_prq = get_X(p, r, q_o);
                const auto& X_rpq = get_X(r, p, q_o);
                const auto& X_qrp = get_X(q_o, r, p);
                const auto& X_rqp = get_X(r, q_o, p);

                std::vector<uint8_t> keep(nv, 1);
                for (int a = 0; a < nv; ++a) {
                    const int vo = params.v_orbs[v_list[a]];
                    if (vo == p || vo == q_o || vo == r ||
                        (forbid_owner >= 0 && params.v_owners[v_list[a]] == forbid_owner)) {
                        keep[a] = 0;
                    }
                }

                W_out.assign(nv3, 0.0);
                for (int a = 0; a < nv; ++a) {
                    if (!keep[a]) continue;
                    for (int b = 0; b < nv; ++b) {
                        if (!keep[b]) continue;
                        double* dst = W_out.data() + (static_cast<size_t>(a) * nv + b) * nv;
                        const double* x0 = X_pqr.data() + (static_cast<size_t>(a) * nv + b) * nv;
                        const double* x1 = X_qpr.data() + (static_cast<size_t>(b) * nv + a) * nv;
                        for (int c = 0; c < nv; ++c) {
                            if (!keep[c]) continue;
                            // Exact matches NumPy transpose semantics:
                            // X(p,q,r)[a,b,c] + X(q,p,r)[b,a,c] + X(p,r,q)[a,c,b]
                            // + X(r,p,q)[c,a,b] + X(q,r,p)[b,c,a] + X(r,q,p)[c,b,a]
                            dst[c] =
                                x0[c]
                                + x1[c]
                                + X_prq[(static_cast<size_t>(a) * nv + c) * nv + b]
                                + X_rpq[(static_cast<size_t>(c) * nv + a) * nv + b]
                                + X_qrp[(static_cast<size_t>(b) * nv + c) * nv + a]
                                + X_rqp[(static_cast<size_t>(c) * nv + b) * nv + a];
                        }
                    }
                }
            };

            if (O.size() == 3) {
                const int A = O[0], B = O[1], C = O[2];
                const auto met = build_t3_spin_metrics_cpp(
                    params.gam_s.data(), params.Gamma_act.data(), n_act,
                    groups[A], groups[B], groups[C], eig_tol
                );
                const int d_O = static_cast<int>(met.triples.size());
                const int n_q = static_cast<int>(met.g_q.size());
                const int n_d = static_cast<int>(met.g_d.size());

                if (d_O > 0 && (n_q > 0 || n_d > 0)) {
                    const double de_dyn_O = weak_limit_mode ? 0.0 : std::max(0.0,
                        -(params.e_dyn_grp[A] / grp_ne[A]
                        + params.e_dyn_grp[B] / grp_ne[B]
                        + params.e_dyn_grp[C] / grp_ne[C]));

                    std::vector<double> eps_h_trip(d_O);
                    for (int t = 0; t < d_O; ++t) {
                        const int p = met.triples[t][0], q_o = met.triples[t][1], r = met.triples[t][2];
                        eps_h_trip[t] = params.f_1h[static_cast<size_t>(p) * nm + p]
                                      + params.f_1h[static_cast<size_t>(q_o) * nm + q_o]
                                      + params.f_1h[static_cast<size_t>(r) * nm + r];
                    }

                    // Allocate output modes directly & fuse S3 projection in registers (zero 5*d_O*nv^3 RAM bloat!)
                    const size_t base_m = blk.ext_modes.size();
                    blk.ext_modes.resize(base_m + n_q + 2 * n_d);
                    for (int bq = 0; bq < n_q; ++bq) {
                        auto& em = blk.ext_modes[base_m + bq];
                        em.R.assign(nv3, 0.0);
                        double eh = 0.0;
                        for (int t = 0; t < d_O; ++t) {
                            const double u = met.U_q[static_cast<size_t>(t) * n_q + bq];
                            eh += u * u * eps_h_trip[t];
                        }
                        em.eps_h = eh;
                        em.de_dyn = de_dyn_O;
                    }
                    for (int bd = 0; bd < n_d; ++bd) {
                        auto& em1 = blk.ext_modes[base_m + n_q + 2 * bd];
                        auto& em2 = blk.ext_modes[base_m + n_q + 2 * bd + 1];
                        em1.R.assign(nv3, 0.0);
                        em2.R.assign(nv3, 0.0);
                        double eh = 0.0;
                        for (int t = 0; t < d_O; ++t) {
                            const double uS = met.U_dS[static_cast<size_t>(t) * n_d + bd];
                            const double uT = met.U_dT[static_cast<size_t>(t) * n_d + bd];
                            eh += (uS * uS + uT * uT) * eps_h_trip[t];
                        }
                        em1.eps_h = eh;
                        em1.de_dyn = de_dyn_O;
                        em2.eps_h = eh;
                        em2.de_dyn = de_dyn_O;
                    }

                    std::vector<double> sq_gq(n_q), pref_gd(n_d);
                    for (int bq = 0; bq < n_q; ++bq) sq_gq[bq] = std::sqrt(met.g_q[bq]);
                    for (int bd = 0; bd < n_d; ++bd) pref_gd[bd] = std::sqrt(0.5 * met.g_d[bd]);

                    std::vector<double> W_t;
                    for (int t = 0; t < d_O; ++t) {
                        const int p = met.triples[t][0], q_o = met.triples[t][1], r = met.triples[t][2];
                        compute_W_pqr_masked(p, q_o, r, -1, W_t);

                        std::vector<double> cq(n_q), cS(n_d), cT(n_d);
                        for (int bq = 0; bq < n_q; ++bq) cq[bq] = sq_gq[bq] * met.U_q[static_cast<size_t>(t) * n_q + bq];
                        for (int bd = 0; bd < n_d; ++bd) {
                            cS[bd] = pref_gd[bd] * met.U_dS[static_cast<size_t>(t) * n_d + bd];
                            cT[bd] = pref_gd[bd] * met.U_dT[static_cast<size_t>(t) * n_d + bd];
                        }

                        for (int a = 0; a < nv; ++a) {
                            for (int b = 0; b < nv; ++b) {
                                const size_t ab_off = (static_cast<size_t>(a) * nv + b) * nv;
                                const size_t ba_off = (static_cast<size_t>(b) * nv + a) * nv;
                                for (int c = 0; c < nv; ++c) {
                                    const size_t idx = ab_off + c;
                                    const double w_abc = W_t[idx];
                                    const double w_bac = W_t[ba_off + c];
                                    const double w_acb = W_t[(static_cast<size_t>(a) * nv + c) * nv + b];
                                    const double w_bca = W_t[(static_cast<size_t>(b) * nv + c) * nv + a];
                                    const double w_cab = W_t[(static_cast<size_t>(c) * nv + a) * nv + b];
                                    const double w_cba = W_t[(static_cast<size_t>(c) * nv + b) * nv + a];

                                    const double q_v = kInvSqrt6 * (w_abc - w_bac - w_acb + w_bca + w_cab - w_cba);
                                    const double es1 = kInvSqrt12 * (2.0 * w_abc + 2.0 * w_bac - w_acb - w_bca - w_cab - w_cba);
                                    const double et2 = 0.5 * (w_acb - w_bca + w_cab - w_cba);
                                    const double es2 = 0.5 * (w_acb + w_bca - w_cab - w_cba);
                                    const double et1 = kInvSqrt12 * (2.0 * w_abc - 2.0 * w_bac + w_acb - w_bca - w_cab + w_cba);

                                    for (int bq = 0; bq < n_q; ++bq) {
                                        blk.ext_modes[base_m + bq].R[idx] += cq[bq] * q_v;
                                    }
                                    for (int bd = 0; bd < n_d; ++bd) {
                                        blk.ext_modes[base_m + n_q + 2 * bd].R[idx]     += cS[bd] * es1 + cT[bd] * et2;
                                        blk.ext_modes[base_m + n_q + 2 * bd + 1].R[idx] += cS[bd] * es2 + cT[bd] * et1;
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                // Topology T-2: merge BOTH orientations (A^2, B) and (B^2, A) into single block O = {A, B}
                const int orient[2][2] = {{O[0], O[1]}, {O[1], O[0]}};
                for (int oi = 0; oi < 2; ++oi) {
                    const int A_dbl = orient[oi][0];
                    const int B_sng = orient[oi][1];
                    if (gtypes[A_dbl] == 'O') continue;

                    int n_valid_ext = 0;
                    for (int a = 0; a < nv; ++a) {
                        if (params.v_owners[v_list[a]] != A_dbl) ++n_valid_ext;
                    }
                    if (n_valid_ext < 2) continue;

                    const auto met2 = build_t2_spin_metrics_cpp(
                        params.gam_s.data(), params.Gamma_act.data(), n_act,
                        groups[A_dbl], groups[B_sng], eig_tol
                    );
                    if (met2.singlet_modes.empty() && met2.triplet_modes.empty()) continue;

                    const double de_dyn_or = weak_limit_mode ? 0.0 : std::max(0.0,
                        -(params.e_dyn_grp[A_dbl] + params.e_dyn_grp[B_sng] / grp_ne[B_sng]));

                    double eps_2h_A = 0.0;
                    if (gtypes[A_dbl] == 'P') {
                        const int I_p = A_dbl - n_c;
                        if (weak_limit_mode) {
                            const int gi = n_c + I_p;
                            eps_2h_A = 2.0 * params.f_1h[static_cast<size_t>(gi) * nm + gi];
                        } else {
                            eps_2h_A = params.e_ref_pair[I_p] - eval_de_spin_loc(n_p, e2_mat, e3_ten, &I_p, 1);
                        }
                    } else {
                        const int c_orb = groups[A_dbl][0];
                        const double fcc = params.f_1h[static_cast<size_t>(c_orb) * nm + c_orb];
                        eps_2h_A = weak_limit_mode ? (2.0 * fcc)
                                                   : (2.0 * fcc - params.j_mat[static_cast<size_t>(c_orb) * nm + c_orb]);
                    }

                    // Cache (es1, es2) for each (p <= q, r)
                    struct EsPair { std::vector<double> es1, es2; };
                    std::unordered_map<int, EsPair> W_sym_cache;
                    std::vector<double> W_tmp1, W_tmp2;

                    for (const auto& sm : met2.singlet_modes) {
                        const int r = sm.r;
                        const double pref = std::sqrt(0.5 * sm.g);
                        ExtMode em1, em2;
                        em1.R.assign(nv3, 0.0);
                        em2.R.assign(nv3, 0.0);
                        em1.eps_h = em2.eps_h = eps_2h_A + params.f_1h[static_cast<size_t>(r) * nm + r];
                        em1.de_dyn = em2.de_dyn = de_dyn_or;

                        for (size_t idx_pq = 0; idx_pq < sm.pairs_A.size(); ++idx_pq) {
                            const double uval = sm.u_vec[idx_pq];
                            if (std::abs(uval) < 1e-14) continue;
                            const int p = sm.pairs_A[idx_pq].first;
                            const int q_o = sm.pairs_A[idx_pq].second;
                            const int ckey = (p * n_act + q_o) * n_act + r;
                            auto it = W_sym_cache.find(ckey);
                            if (it == W_sym_cache.end()) {
                                if (p == q_o) {
                                    compute_W_pqr_masked(p, p, r, A_dbl, W_tmp1);
                                } else {
                                    compute_W_pqr_masked(p, q_o, r, A_dbl, W_tmp1);
                                    compute_W_pqr_masked(q_o, p, r, A_dbl, W_tmp2);
                                    for (size_t idx = 0; idx < nv3; ++idx) {
                                        W_tmp1[idx] = kInvSqrt2 * (W_tmp1[idx] + W_tmp2[idx]);
                                    }
                                }
                                EsPair esp;
                                esp.es1.resize(nv3);
                                esp.es2.resize(nv3);
                                for (int a = 0; a < nv; ++a) {
                                    for (int b = 0; b < nv; ++b) {
                                        const size_t ab_off = (static_cast<size_t>(a) * nv + b) * nv;
                                        const size_t ba_off = (static_cast<size_t>(b) * nv + a) * nv;
                                        for (int c = 0; c < nv; ++c) {
                                            const size_t idx = ab_off + c;
                                            const double w_abc = W_tmp1[idx];
                                            const double w_bac = W_tmp1[ba_off + c];
                                            const double w_acb = W_tmp1[(static_cast<size_t>(a) * nv + c) * nv + b];
                                            const double w_bca = W_tmp1[(static_cast<size_t>(b) * nv + c) * nv + a];
                                            const double w_cab = W_tmp1[(static_cast<size_t>(c) * nv + a) * nv + b];
                                            const double w_cba = W_tmp1[(static_cast<size_t>(c) * nv + b) * nv + a];
                                            esp.es1[idx] = kInvSqrt12 * (2.0 * w_abc + 2.0 * w_bac - w_acb - w_bca - w_cab - w_cba);
                                            esp.es2[idx] = 0.5 * (w_acb + w_bca - w_cab - w_cba);
                                        }
                                    }
                                }
                                it = W_sym_cache.emplace(ckey, std::move(esp)).first;
                            }
                            const double coef = pref * uval;
                            const auto& es1 = it->second.es1;
                            const auto& es2 = it->second.es2;
                            for (size_t idx = 0; idx < nv3; ++idx) {
                                em1.R[idx] += coef * es1[idx];
                                em2.R[idx] += coef * es2[idx];
                            }
                        }
                        blk.ext_modes.push_back(std::move(em1));
                        blk.ext_modes.push_back(std::move(em2));
                    }

                    for (const auto& tm : met2.triplet_modes) {
                        compute_W_pqr_masked(tm.p, tm.q, tm.r, A_dbl, W_tmp1);
                        compute_W_pqr_masked(tm.q, tm.p, tm.r, A_dbl, W_tmp2);
                        for (size_t idx = 0; idx < nv3; ++idx) {
                            W_tmp1[idx] = 0.5 * (W_tmp1[idx] - W_tmp2[idx]);
                        }
                        const double eps_h = eps_2h_A + params.f_1h[static_cast<size_t>(tm.r) * nm + tm.r];
                        const double sq_gq = std::sqrt(tm.g_q);
                        const double pref_d = std::sqrt(0.5 * tm.g_d);
                        ExtMode em_q, em_d1, em_d2;
                        em_q.R.resize(nv3);
                        em_d1.R.resize(nv3);
                        em_d2.R.resize(nv3);
                        em_q.eps_h = em_d1.eps_h = em_d2.eps_h = eps_h;
                        em_q.de_dyn = em_d1.de_dyn = em_d2.de_dyn = de_dyn_or;
                        for (int a = 0; a < nv; ++a) {
                            for (int b = 0; b < nv; ++b) {
                                const size_t ab_off = (static_cast<size_t>(a) * nv + b) * nv;
                                const size_t ba_off = (static_cast<size_t>(b) * nv + a) * nv;
                                for (int c = 0; c < nv; ++c) {
                                    const size_t idx = ab_off + c;
                                    const double w_abc = W_tmp1[idx];
                                    const double w_bac = W_tmp1[ba_off + c];
                                    const double w_acb = W_tmp1[(static_cast<size_t>(a) * nv + c) * nv + b];
                                    const double w_bca = W_tmp1[(static_cast<size_t>(b) * nv + c) * nv + a];
                                    const double w_cab = W_tmp1[(static_cast<size_t>(c) * nv + a) * nv + b];
                                    const double w_cba = W_tmp1[(static_cast<size_t>(c) * nv + b) * nv + a];
                                    em_q.R[idx]  = sq_gq * kInvSqrt6 * (w_abc - w_bac - w_acb + w_bca + w_cab - w_cba);
                                    em_d1.R[idx] = pref_d * 0.5 * (w_acb - w_bca + w_cab - w_cba);
                                    em_d2.R[idx] = pref_d * kInvSqrt12 * (2.0 * w_abc - 2.0 * w_bac + w_acb - w_bca - w_cab + w_cba);
                                }
                            }
                        }
                        blk.ext_modes.push_back(std::move(em_q));
                        blk.ext_modes.push_back(std::move(em_d1));
                        blk.ext_modes.push_back(std::move(em_d2));
                    }
                }
            }
        }

        // Sector T-II: Internal 3-pair triples when O = {I, J, K} subset P
        if (!weak_limit_mode && O.size() == 3 &&
            gtypes[O[0]] == 'P' && gtypes[O[1]] == 'P' && gtypes[O[2]] == 'P') {
            const int I_p = O[0] - n_c, J_p = O[1] - n_c, K_p = O[2] - n_c;
            const double de_dyn_O = 0.5 * (params.e_dyn_grp[O[0]] + params.e_dyn_grp[O[1]] + params.e_dyn_grp[O[2]]);
            build_internal_3pair_block_cpp(
                I_p, J_p, K_p, params, n_alpha, n_mo,
                cos_t, sin_t, e2_mat, e3_ten, c_bar_cpp, de_dyn_O,
                blk.int_R, blk.int_D
            );
        }
        return blk;
    };

    const int n_all_blk = static_cast<int>(block_O_list.size());
    const int nthreads = get_num_threads();
    force_single_thread_blas();

    // ---- Weak-limit pure MP4(T)/CCSD[T] shortcut ----
    if (weak_limit_mode) {
        std::vector<double> e_blk(n_all_blk, 0.0);
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
        for (int b = 0; b < n_all_blk; ++b) {
            const auto& O = block_O_list[b];
            bool all_somo = true;
            for (int A : O) if (gtypes[A] != 'O') { all_somo = false; break; }
            const double* fv_d = all_somo ? fv_diag_a.data() : fv_diag_avg.data();

            const auto blk = assemble_block(O);
            double loc = 0.0;
            for (const auto& em : blk.ext_modes) {
                const double* R = em.R.data();
                const double eps_h = em.eps_h;
                const double de_dyn = em.de_dyn;
                for (int a = 0; a < nv; ++a) {
                    const double fa = fv_d[a];
                    for (int bb = 0; bb < nv; ++bb) {
                        const double fab = fa + fv_d[bb] - eps_h;
                        const double* R_ab = R + (static_cast<size_t>(a) * nv + bb) * nv;
                        for (int c = 0; c < nv; ++c) {
                            const double r = R_ab[c];
                            if (r == 0.0) continue;
                            const double d = std::max(0.0, fab + fv_d[c]) + de_dyn;
                            loc -= (r * r) / std::max(d, 1e-12);
                        }
                    }
                }
            }
            e_blk[b] = loc;
        }
        double e_weak = 0.0;
        for (int b = 0; b < n_all_blk; ++b) e_weak += e_blk[b];
        const auto t1 = std::chrono::steady_clock::now();
        res.de_t = e_weak;
        res.n_blocks = n_all_blk;
        res.pass2_triggered = false;
        res.time_s = std::chrono::duration<double>(t1 - t0).count();
        return res;
    }

    // ---- PASS 1: Parallel Streaming Arrowhead Secular Root per Unique Block O ----
    std::vector<uint8_t> blk_active(n_all_blk, 0);
    std::vector<double> blk_lam(n_all_blk, 0.0);
    std::vector<double> blk_W_tot(n_all_blk, 0.0);
    std::vector<double> blk_W_int(n_all_blk, 0.0);
    std::vector<std::vector<double>> blk_W_va(n_all_blk);

    #pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
    for (int b = 0; b < n_all_blk; ++b) {
        const auto& O = block_O_list[b];
        bool all_somo = true;
        for (int A : O) if (gtypes[A] != 'O') { all_somo = false; break; }
        const double* fv_d = all_somo ? fv_diag_a.data() : fv_diag_avg.data();

        const auto blk = assemble_block(O);
        if (blk.ext_modes.empty() && blk.int_R.empty()) continue;

        const double lam_O = solve_arrowhead_compact(blk, nv, fv_d);
        if (lam_O == 0.0) continue;

        double w_int_O = 0.0;
        for (size_t k = 0; k < blk.int_R.size(); ++k) {
            const double t = -blk.int_R[k] / std::max(blk.int_D[k] - lam_O, 1e-30);
            w_int_O += t * t;
        }

        double w_ext_O = 0.0;
        std::vector<double> w_va_O(n_vcav, 0.0);
        if (!blk.ext_modes.empty() && nv > 0) {
            std::vector<double> w_va_loc(nv, 0.0);
            for (int a = 0; a < nv; ++a) {
                const double fa = fv_d[a];
                for (int bb = 0; bb < nv; ++bb) {
                    const double fab = fa + fv_d[bb];
                    const size_t ab_off = (static_cast<size_t>(a) * nv + bb) * nv;
                    for (int c = 0; c < nv; ++c) {
                        const double fv_sum = fab + fv_d[c];
                        double t2 = 0.0;
                        for (const auto& em : blk.ext_modes) {
                            const double r = em.R[ab_off + c];
                            if (r == 0.0) continue;
                            const double d = std::max(0.0, fv_sum - em.eps_h) + em.de_dyn;
                            const double t = -r / std::max(d - lam_O, 1e-30);
                            t2 += t * t;
                        }
                        if (t2 > 0.0) {
                            w_ext_O += t2;
                            w_va_loc[a] += t2;
                            if (bb != a) w_va_loc[bb] += t2;
                            if (c != a && c != bb) w_va_loc[c] += t2;
                        }
                    }
                }
            }
            for (int a = 0; a < nv; ++a) w_va_O[v_list[a]] = w_va_loc[a];
        }

        blk_active[b] = 1;
        blk_lam[b] = lam_O;
        blk_W_tot[b] = w_int_O + w_ext_O;
        blk_W_int[b] = w_int_O;
        blk_W_va[b] = std::move(w_va_O);
    }

    // Compact active blocks in deterministic ascending order
    std::vector<std::vector<int>> active_O_list;
    std::vector<double> lams, W_tot, W_int, W_va;
    for (int b = 0; b < n_all_blk; ++b) {
        if (!blk_active[b]) continue;
        active_O_list.push_back(block_O_list[b]);
        lams.push_back(blk_lam[b]);
        W_tot.push_back(blk_W_tot[b]);
        W_int.push_back(blk_W_int[b]);
        W_va.insert(W_va.end(), blk_W_va[b].begin(), blk_W_va[b].end());
    }

    const int n_act_blk = static_cast<int>(active_O_list.size());
    if (n_act_blk == 0) {
        const auto t1 = std::chrono::steady_clock::now();
        res.time_s = std::chrono::duration<double>(t1 - t0).count();
        return res;
    }

    // ---- Inter-Block Self-Edge-Free Bipartite Cavity Fixed Point ----
    const auto cav = solve_triples_cavity_fixed_point(
        n_grp, n_vcav, active_O_list, W_tot, W_int, W_va
    );
    const bool pass2_triggered = (cav.max_virt_sat >= 1e-5) && (n_vcav > 0);

    double de_t = 0.0;
    if (!pass2_triggered) {
        for (int b = 0; b < n_act_blk; ++b) {
            de_t += cav.p_bar_O[b] * lams[b] * (1.0 + W_tot[b]);
        }
    } else {
        std::vector<double> e_blk2(n_act_blk, 0.0);
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
        for (int b = 0; b < n_act_blk; ++b) {
            const auto& O = active_O_list[b];
            bool all_somo = true;
            for (int A : O) if (gtypes[A] != 'O') { all_somo = false; break; }
            const double* fv_d = all_somo ? fv_diag_a.data() : fv_diag_avg.data();

            const auto blk = assemble_block(O);
            const double lam_O = lams[b];
            const double pb = cav.p_bar_O[b];
            double loc = 0.0;

            for (size_t k = 0; k < blk.int_R.size(); ++k) {
                const double t = -blk.int_R[k] / std::max(blk.int_D[k] - lam_O, 1e-30);
                loc += pb * (2.0 * blk.int_R[k] * t + blk.int_D[k] * t * t);
            }
            if (!blk.ext_modes.empty() && nv > 0) {
                std::vector<double> mv(nv);
                for (int a = 0; a < nv; ++a) {
                    mv[a] = cav.m_a_to_O[static_cast<size_t>(b) * n_vcav + v_list[a]];
                }
                for (int a = 0; a < nv; ++a) {
                    const double fa = fv_d[a];
                    const double mva = mv[a];
                    for (int bb = 0; bb < nv; ++bb) {
                        const double fab = fa + fv_d[bb];
                        const double mvab = mva * ((bb != a) ? mv[bb] : 1.0);
                        const size_t ab_off = (static_cast<size_t>(a) * nv + bb) * nv;
                        for (int c = 0; c < nv; ++c) {
                            const double prod_v = mvab * ((c != a && c != bb) ? mv[c] : 1.0);
                            const double fv_sum = fab + fv_d[c];
                            double e_sum = 0.0;
                            for (const auto& em : blk.ext_modes) {
                                const double r = em.R[ab_off + c];
                                if (r == 0.0) continue;
                                const double d = std::max(0.0, fv_sum - em.eps_h) + em.de_dyn;
                                const double t = -r / std::max(d - lam_O, 1e-30);
                                e_sum += 2.0 * r * t + d * t * t;
                            }
                            loc += pb * prod_v * e_sum;
                        }
                    }
                }
            }
            e_blk2[b] = loc;
        }
        for (int b = 0; b < n_act_blk; ++b) de_t += e_blk2[b];
    }

    double max_W_O = 0.0;
    double min_p_bar = 1.0;
    for (int b = 0; b < n_act_blk; ++b) {
        max_W_O = std::max(max_W_O, W_tot[b]);
        min_p_bar = std::min(min_p_bar, cav.p_bar_O[b]);
    }

    const auto t1 = std::chrono::steady_clock::now();
    res.de_t = de_t;
    res.n_blocks = n_act_blk;
    res.pass2_triggered = pass2_triggered;
    res.max_virt_sat = cav.max_virt_sat;
    res.max_W_O = max_W_O;
    res.min_p_bar_O = min_p_bar;
    res.time_s = std::chrono::duration<double>(t1 - t0).count();
    return res;
}

}  // namespace pcfmt
