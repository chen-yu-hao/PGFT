#include "pcfmt/layer3.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace pcfmt {

namespace {

inline double safe_max_abs(const std::vector<double>& v) {
    double m = 0.0;
    for (double x : v) m = std::max(m, std::abs(x));
    return m;
}

// Generic OVOV term evaluator + exact analytical backward:
//   E = coeff * pb * [ sum_{a,b,c} L_hat[a,b] * M[a,c] * R_hat[c,b] / m[b]
//                    + sum_{a != b} L_mat[a,b] * R_mat[a,b] * m[a]*(1-m[a])*M[a,a]*m[b] ]
// Writes exact partial derivatives into g_pb, g_L_hat, g_R_hat, g_L_mat, g_R_mat, g_m.
// When same_sym == true (L == R and M symmetric), reuses U = M @ R_hat for ZERO second GEMM!
double ovov_pair_val_and_grad(
    int nv,
    double coeff,
    double pb,
    const double* m,
    const double* M,
    const double* L_mat,
    const double* R_mat,
    const double* L_hat,
    const double* R_hat,
    bool same_sym,
    double& g_pb,
    double* g_L_hat,
    double* g_R_hat,
    double* g_L_mat,
    double* g_R_mat,
    double* g_m
) {
    if (nv <= 0) return 0.0;
    const size_t nv_sz = static_cast<size_t>(nv);
    const size_t nv2 = nv_sz * nv_sz;

    std::vector<double> inv_m(nv), inv_m2(nv);
    for (int b = 0; b < nv; ++b) {
        inv_m[b] = 1.0 / m[b];
        inv_m2[b] = inv_m[b] * inv_m[b];
    }

    // U_R = M @ R_hat  (nv x nv)
    std::vector<double> U_R(nv2, 0.0);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                nv, nv, nv, 1.0, M, nv, R_hat, nv, 0.0, U_R.data(), nv);

    double val1 = 0.0;
    std::vector<double> col_dot(nv, 0.0);
    for (int a = 0; a < nv; ++a) {
        const double* Lh_row = L_hat + a * nv_sz;
        const double* UR_row = U_R.data() + a * nv_sz;
        for (int b = 0; b < nv; ++b) {
            double prod = Lh_row[b] * UR_row[b];
            col_dot[b] += prod;
        }
    }
    for (int b = 0; b < nv; ++b) {
        val1 += col_dot[b] * inv_m[b];
        g_m[b] -= coeff * pb * col_dot[b] * inv_m2[b];
    }

    const double s_l = coeff * pb * (same_sym ? 2.0 : 1.0);
    for (int a = 0; a < nv; ++a) {
        double* gLh = g_L_hat + a * nv_sz;
        const double* UR_row = U_R.data() + a * nv_sz;
        for (int b = 0; b < nv; ++b) {
            gLh[b] += s_l * UR_row[b] * inv_m[b];
        }
    }
    if (!same_sym) {
        std::vector<double> U_L(nv2, 0.0);
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                    nv, nv, nv, 1.0, M, nv, L_hat, nv, 0.0, U_L.data(), nv);
        const double s_r = coeff * pb;
        for (int c = 0; c < nv; ++c) {
            double* gRh = g_R_hat + c * nv_sz;
            const double* UL_row = U_L.data() + c * nv_sz;
            for (int b = 0; b < nv; ++b) {
                gRh[b] += s_r * UL_row[b] * inv_m[b];
            }
        }
    }

    // Off-diagonal shared term (a != b)
    double val2 = 0.0;
    for (int a = 0; a < nv; ++a) {
        double Maa = M[a * nv_sz + a];
        double fa = m[a] * (1.0 - m[a]) * Maa;
        double dfa = (1.0 - 2.0 * m[a]) * Maa;
        double acc_a = 0.0;
        const double* Lm_row = L_mat + a * nv_sz;
        const double* Rm_row = R_mat + a * nv_sz;
        double* gLm = g_L_mat + a * nv_sz;
        double* gRm = g_R_mat + a * nv_sz;
        for (int b = 0; b < nv; ++b) {
            if (b == a) continue;
            double lr = Lm_row[b] * Rm_row[b];
            double mb = m[b];
            val2 += lr * fa * mb;
            acc_a += lr * mb;
            g_m[b] += coeff * pb * lr * fa;
            double w = coeff * pb * fa * mb;
            gLm[b] += w * Rm_row[b];
            if (!same_sym) {
                gRm[b] += w * Lm_row[b];
            } else {
                gLm[b] += w * Lm_row[b];
            }
        }
        g_m[a] += coeff * pb * acc_a * dfa;
    }

    double tot = coeff * (val1 + val2);
    g_pb += tot;
    return tot * pb;
}

}  // namespace

Layer3Engine::Layer3Engine(Layer3System sys, bool use_cuda)
    : sys_(std::move(sys))
{
    const int n_dyn = sys_.n_dyn;
    const int nv = sys_.n_virt;
    const size_t nv_sz = static_cast<size_t>(nv);
    const size_t nv2 = nv_sz * nv_sz;

    has_w_scale_ = false;
    for (double ws : sys_.w_scale_vec) {
        if (std::abs(ws - 1.0) > 1e-14) { has_w_scale_ = true; break; }
    }
    has_oo0_ = (sys_.n_m0 > 1) && (safe_max_abs(sys_.h_oo0) > 0.0);
    has_oo1_ = (sys_.n_m1 > 1) && (safe_max_abs(sys_.h_oo1) > 0.0);
    has_b2t_off_ = (!sys_.b2t_idx.empty()) && (safe_max_abs(sys_.H_tt_tri_b2a) > 1e-14);
    has_b2b2_ = (!sys_.v1_compat) && (sys_.n_pair_pp > 0) && (nv > 0);
    has_b2a_2b0_ = has_b2b2_ && (!sys_.b2a0_w.empty()) && (sys_.n_m0 > 0);
    has_b2a_2b1_ = has_b2b2_ && (!sys_.b2a1_w.empty()) && (sys_.n_m1 > 0);
    has_b2s_ring_ = (!sys_.v1_compat) && (!sys_.b2s_ring_idx.empty()) && (safe_max_abs(sys_.H_ring_3d) > 1e-14);
    has_b2s2_ring_ = (!sys_.v1_compat) && (!sys_.b2s2_ring_idx.empty()) && (safe_max_abs(sys_.H_ring_s2_2d) > 1e-14);
    has_b2s2_dir_ = (!sys_.v1_compat) && (sys_.n_b2s2_dir > 0) && (nv > 0);
    has_b23p_ = (!sys_.v1_compat) && (sys_.n_b23p > 0) && (nv > 0);
    has_b2s23p_ = (!sys_.v1_compat) && (sys_.n_b2s23p > 0) && (nv > 0);
    has_r3_1v_ = (!sys_.v1_compat) && (sys_.n_r3_ch > 0) && (nv > 0);
    has_r3_2b0_ = has_r3_1v_ && (!sys_.r3_2b0_w.empty()) && (sys_.n_m0 > 0);
    has_r3_2b1_ = has_r3_1v_ && (!sys_.r3_2b1_w.empty()) && (sys_.n_m1 > 0);

    // Build cavity index buckets once
    for (int mu = 0; mu < n_dyn; ++mu) {
        if (sys_.is_o1[mu]) {
            if (sys_.v_len[mu] == 0) idx_10_.push_back(mu);
            else if (sys_.v_len[mu] == 1) idx_11_.push_back(mu);
            else idx_12_.push_back(mu);
        } else {
            if (sys_.v_len[mu] == 0) idx_20_.push_back(mu);
            else if (sys_.v_len[mu] == 1) idx_21_.push_back(mu);
            else idx_22_.push_back(mu);
        }
    }

    // Pack V_mat (nv^2 x nv^2) into symmetric V_plus (n_p0 x n_p0) and antisymmetric V_minus (n_p1 x n_p1)
    // Cuts VVVV memory by 2x and VVVV FLOPs by 4x (8x total with forward+backward reuse)!
    if (nv > 0 && !sys_.V_mat.empty()) {
        n_p0_ = nv * (nv + 1) / 2;
        n_p1_ = nv * (nv - 1) / 2;
        std::vector<int> a0(n_p0_), b0(n_p0_);
        int p = 0;
        for (int a = 0; a < nv; ++a)
            for (int b = a; b < nv; ++b) { a0[p] = a; b0[p] = b; ++p; }

        std::vector<int> a1(n_p1_), b1(n_p1_);
        p = 0;
        for (int a = 0; a < nv; ++a)
            for (int b = a + 1; b < nv; ++b) { a1[p] = a; b1[p] = b; ++p; }

        const int nthreads = get_num_threads();
        if (sys_.n_m0 > 0) {
            V_plus_.assign(static_cast<size_t>(n_p0_) * n_p0_, 0.0);
            #pragma omp parallel for schedule(static) num_threads(nthreads)
            for (int i = 0; i < n_p0_; ++i) {
                int ai = a0[i], bi = b0[i];
                const double* row_ab = sys_.V_mat.data() + (ai * nv_sz + bi) * nv2;
                double* dst = V_plus_.data() + static_cast<size_t>(i) * n_p0_;
                if (ai == bi) {
                    for (int j = 0; j < n_p0_; ++j) {
                        int cj = a0[j], dj = b0[j];
                        dst[j] = (cj == dj) ? row_ab[cj * nv_sz + cj] : (SQRT2 * row_ab[cj * nv_sz + dj]);
                    }
                } else {
                    for (int j = 0; j < n_p0_; ++j) {
                        int cj = a0[j], dj = b0[j];
                        dst[j] = (cj == dj)
                            ? (SQRT2 * row_ab[cj * nv_sz + cj])
                            : (row_ab[cj * nv_sz + dj] + row_ab[dj * nv_sz + cj]);
                    }
                }
            }
        }
        if (sys_.n_m1 > 0 && n_p1_ > 0) {
            V_minus_.assign(static_cast<size_t>(n_p1_) * n_p1_, 0.0);
            #pragma omp parallel for schedule(static) num_threads(nthreads)
            for (int i = 0; i < n_p1_; ++i) {
                int ai = a1[i], bi = b1[i];
                const double* row_ab = sys_.V_mat.data() + (ai * nv_sz + bi) * nv2;
                double* dst = V_minus_.data() + static_cast<size_t>(i) * n_p1_;
                for (int j = 0; j < n_p1_; ++j) {
                    int cj = a1[j], dj = b1[j];
                    dst[j] = row_ab[cj * nv_sz + dj] - row_ab[dj * nv_sz + cj];
                }
            }
        }
        // Release raw V_mat memory immediately!
        std::vector<double>().swap(sys_.V_mat);
    }

    // Precompute B.1 <-> A shared-virtual arrays (matching lines 6668-6675)
    const int n_b1a = static_cast<int>(sys_.b1a_m0.size());
    const int ne = sys_.n_e;
    if (n_b1a > 0 && ne > 0) {
        const size_t ne_sz = static_cast<size_t>(ne);
        const size_t ne2 = ne_sz * ne_sz;
        const size_t ne3 = ne2 * ne_sz;
        b1a_sh_off_.assign(static_cast<size_t>(n_b1a) * 2 * ne2, 0.0);
        b1a_sh_diag_.assign(static_cast<size_t>(n_b1a) * 2 * ne_sz, 0.0);
        for (int k = 0; k < n_b1a; ++k) {
            for (int pr = 0; pr < 2; ++pr) {
                const double* e_kp = sys_.b1a_eri.data() + (static_cast<size_t>(k) * 2 + pr) * ne3;
                double* off_kp = b1a_sh_off_.data() + (static_cast<size_t>(k) * 2 + pr) * ne2;
                double* dig_kp = b1a_sh_diag_.data() + (static_cast<size_t>(k) * 2 + pr) * ne_sz;
                for (int a = 0; a < ne; ++a) {
                    dig_kp[a] = e_kp[a * ne2 + a * ne_sz + a];
                    for (int c = 0; c < ne; ++c) {
                        if (c == a) continue;
                        off_kp[a * ne_sz + c] = e_kp[a * ne2 + a * ne_sz + c] + e_kp[a * ne2 + c * ne_sz + a];
                    }
                }
            }
        }
    }

    // Pre-transpose b2b2_H_off (n_pair, 8, 8, nv, nv) -> (n_pair, 8*nv, 8*nv)
    if (has_b2b2_) {
        const int np_b = sys_.n_pair_pp;
        const size_t dim = 8 * nv_sz;
        b2b2_H_off_2d_.assign(static_cast<size_t>(np_b) * dim * dim, 0.0);
        for (int pid = 0; pid < np_b; ++pid) {
            const double* src = sys_.b2b2_H_off.data() + static_cast<size_t>(pid) * 64 * nv2;
            double* dst = b2b2_H_off_2d_.data() + static_cast<size_t>(pid) * dim * dim;
            for (int s = 0; s < 8; ++s)
                for (int t = 0; t < 8; ++t)
                    for (int v1 = 0; v1 < nv; ++v1)
                        for (int v2 = 0; v2 < nv; ++v2)
                            dst[(s * nv_sz + v1) * dim + (t * nv_sz + v2)] =
                                src[((s * 8 + t) * nv_sz + v1) * nv_sz + v2];
        }
        std::vector<double>().swap(sys_.b2b2_H_off);
    }

    // Pre-transpose b2s2_H_off (n_s2, 4, 4, nv, nv) -> (n_s2, 4*nv, 4*nv)
    if (has_b2s2_dir_) {
        const int ns2 = sys_.n_b2s2_dir;
        const size_t dim = 4 * nv_sz;
        b2s2_H_off_2d_.assign(static_cast<size_t>(ns2) * dim * dim, 0.0);
        for (int pid = 0; pid < ns2; ++pid) {
            const double* src = sys_.b2s2_H_off.data() + static_cast<size_t>(pid) * 16 * nv2;
            double* dst = b2s2_H_off_2d_.data() + static_cast<size_t>(pid) * dim * dim;
            for (int s = 0; s < 4; ++s)
                for (int t = 0; t < 4; ++t)
                    for (int v1 = 0; v1 < nv; ++v1)
                        for (int v2 = 0; v2 < nv; ++v2)
                            dst[(s * nv_sz + v1) * dim + (t * nv_sz + v2)] =
                                src[((s * 4 + t) * nv_sz + v1) * nv_sz + v2];
        }
        std::vector<double>().swap(sys_.b2s2_H_off);
    }

    // Build deterministic CSR buckets for ca0/ca1 and r3_1b0/r3_1b1
    if (sys_.n_m0 > 0 && !sys_.ca0_m0.empty()) {
        ca0_by_m0_.resize(sys_.n_m0);
        for (size_t k = 0; k < sys_.ca0_m0.size(); ++k) {
            ca0_by_m0_[sys_.ca0_m0[k]].push_back(static_cast<int32_t>(k));
        }
    }
    if (sys_.n_m1 > 0 && !sys_.ca1_m1.empty()) {
        ca1_by_m1_.resize(sys_.n_m1);
        for (size_t k = 0; k < sys_.ca1_m1.size(); ++k) {
            ca1_by_m1_[sys_.ca1_m1[k]].push_back(static_cast<int32_t>(k));
        }
    }
    auto build_r3_groups = [](
        const std::vector<int32_t>& m_arr,
        const std::vector<int32_t>& fp_arr,
        int n_fp,
        std::vector<R3ModeGroup>& out
    ) {
        if (m_arr.empty()) return;
        std::vector<int32_t> order(m_arr.size());
        for (size_t k = 0; k < m_arr.size(); ++k) order[k] = static_cast<int32_t>(k);
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            if (m_arr[a] != m_arr[b]) return m_arr[a] < m_arr[b];
            if (fp_arr[a] != fp_arr[b]) return fp_arr[a] < fp_arr[b];
            return a < b;
        });
        (void)n_fp;
        for (int32_t k : order) {
            if (out.empty() || out.back().m != m_arr[k] || out.back().fp != fp_arr[k]) {
                out.push_back({m_arr[k], fp_arr[k], {k}});
            } else {
                out.back().k_list.push_back(k);
            }
        }
    };
    build_r3_groups(sys_.r3_1b0_m, sys_.r3_1b0_fp, sys_.n_fp, r3_1b0_groups_);
    build_r3_groups(sys_.r3_1b1_m, sys_.r3_1b1_fp, sys_.n_fp, r3_1b1_groups_);

    // Optional CUDA persistent buffer upload
    if (use_cuda && cuda_is_available() && nv > 0 && (sys_.n_m0 > 0 || sys_.n_m1 > 0)) {
        cuda_ctx_ = std::make_unique<Layer3CudaContext>(
            sys_.n_m0, n_p0_, V_plus_.empty() ? nullptr : V_plus_.data(),
            sys_.n_m1, n_p1_, V_minus_.empty() ? nullptr : V_minus_.data(),
            nv
        );
        using_cuda_ = cuda_ctx_->ok();
        if (!using_cuda_) cuda_ctx_.reset();
    }
}

VcavWeights Layer3Engine::accumulate_cavity_weights(const double* C_dyn) const {
    const int no = sys_.n_occ;
    const int nv = sys_.n_virt;
    const size_t no_sz = static_cast<size_t>(no);
    const size_t no2 = no_sz * no_sz;
    const size_t nv_sz = static_cast<size_t>(nv);
    const size_t nv2 = nv_sz * nv_sz;

    VcavWeights w;
    w.n_occ = no;
    w.n_virt = nv;
    w.W1_v0.assign(no_sz, 0.0);
    w.W1_v1.assign(no_sz * nv_sz, 0.0);
    w.W1_v2.assign(no_sz * nv2, 0.0);
    w.W2_v0.assign(no2, 0.0);
    w.W2_v1.assign(no2 * nv_sz, 0.0);
    w.W2_v2.assign(no2 * nv2, 0.0);

    auto w_mu = [&](int mu) -> double {
        double c = C_dyn[mu];
        return has_w_scale_ ? (sys_.w_scale_vec[mu] * c * c) : (c * c);
    };

    for (int mu : idx_10_) w.W1_v0[sys_.o_i[mu]] += w_mu(mu);
    for (int mu : idx_11_) w.W1_v1[sys_.o_i[mu] * nv_sz + sys_.v_a[mu]] += w_mu(mu);
    for (int mu : idx_12_) {
        double v = w_mu(mu);
        int i = sys_.o_i[mu], a = sys_.v_a[mu], b = sys_.v_b[mu];
        w.W1_v2[i * nv2 + a * nv_sz + b] += v;
        w.W1_v2[i * nv2 + b * nv_sz + a] += v;
    }
    for (int mu : idx_20_) {
        double v = w_mu(mu);
        int i = sys_.o_i[mu], j = sys_.o_j[mu];
        w.W2_v0[i * no_sz + j] += v;
        w.W2_v0[j * no_sz + i] += v;
    }
    for (int mu : idx_21_) {
        double v = w_mu(mu);
        int i = sys_.o_i[mu], j = sys_.o_j[mu], a = sys_.v_a[mu];
        w.W2_v1[(i * no_sz + j) * nv_sz + a] += v;
        w.W2_v1[(j * no_sz + i) * nv_sz + a] += v;
    }
    for (int mu : idx_22_) {
        double v = w_mu(mu);
        int i = sys_.o_i[mu], j = sys_.o_j[mu], a = sys_.v_a[mu], b = sys_.v_b[mu];
        w.W2_v2[(i * no_sz + j) * nv2 + a * nv_sz + b] += v;
        w.W2_v2[(i * no_sz + j) * nv2 + b * nv_sz + a] += v;
        w.W2_v2[(j * no_sz + i) * nv2 + a * nv_sz + b] += v;
        w.W2_v2[(j * no_sz + i) * nv2 + b * nv_sz + a] += v;
    }
    return w;
}

Layer3CavityState Layer3Engine::cavity_state(const double* C_dyn) const {
    const int n_dyn = sys_.n_dyn;
    const int no = sys_.n_occ;
    const size_t no_sz = static_cast<size_t>(no);
    const size_t no2 = no_sz * no_sz;

    VcavWeights w = accumulate_cavity_weights(C_dyn);
    Layer3CavityState st;
    st.vcav = vcav_forward(w, sys_.n_c, sys_.n_p, sys_.n_e, sys_.v1_compat, 1e-14, 250);
    st.P_vac.assign(n_dyn, 0.0);

    const auto& pb1 = st.vcav.p_bar_1;
    const auto& pb2 = st.vcav.p_bar_2;
    const auto& mv1 = st.vcav.st_star.m_v1;
    const auto& mv2 = st.vcav.st_star.m_v2;
    const int nv = sys_.n_virt;

    for (int mu = 0; mu < n_dyn; ++mu) {
        double pb = sys_.is_o1[mu] ? pb1[sys_.o_i[mu]] : pb2[sys_.o_i[mu] * no_sz + sys_.o_j[mu]];
        double fv = 1.0;
        if (nv > 0 && sys_.v_len[mu] > 0) {
            int va = sys_.v_a[mu];
            double ma = sys_.is_o1[mu]
                ? mv1[va * no_sz + sys_.o_i[mu]]
                : mv2[va * no2 + sys_.o_i[mu] * no_sz + sys_.o_j[mu]];
            if (sys_.v_len[mu] == 1) {
                fv = ma;
            } else {
                int vb = sys_.v_b[mu];
                double mb = sys_.is_o1[mu]
                    ? mv1[vb * no_sz + sys_.o_i[mu]]
                    : mv2[vb * no2 + sys_.o_i[mu] * no_sz + sys_.o_j[mu]];
                fv = ma * mb;
            }
        }
        st.P_vac[mu] = pb * fv;
    }
    return st;
}

std::pair<double, std::vector<double>> Layer3Engine::value_and_grad(const double* C) const {
    const int n_dyn = sys_.n_dyn;
    const int n_A_end = sys_.n_A_end;
    const int no = sys_.n_occ;
    const int nv = sys_.n_virt;
    const int ne = sys_.n_e;
    const int n_fp = sys_.n_fp;
    const int n_m0 = sys_.n_m0;
    const int n_m1 = sys_.n_m1;

    const size_t no_sz = static_cast<size_t>(no);
    const size_t no2 = no_sz * no_sz;
    const size_t nv_sz = static_cast<size_t>(nv);
    const size_t nv2 = nv_sz * nv_sz;
    const size_t nv3 = nv2 * nv_sz;
    const int nthreads = get_num_threads();

    if (n_dyn == 0) return {0.0, {}};

    // 1. Virtual-cavity + Kikuchi-3 forward
    VcavWeights w = accumulate_cavity_weights(C);
    VcavResult cav = vcav_forward(w, sys_.n_c, sys_.n_p, sys_.n_e, sys_.v1_compat, 1e-14, 250);
    const auto& pb1 = cav.p_bar_1;
    const auto& pb2 = cav.p_bar_2;
    const auto& mv1 = cav.st_star.m_v1;
    const auto& mv2 = cav.st_star.m_v2;
    const auto& m1v = cav.st_star.m_1v;
    const auto& m2v = cav.st_star.m_2v;

    // Flat P_vac (n_dyn)
    std::vector<double> P_vac(n_dyn, 0.0);
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int mu = 0; mu < n_dyn; ++mu) {
        double pb = sys_.is_o1[mu] ? pb1[sys_.o_i[mu]] : pb2[sys_.o_i[mu] * no_sz + sys_.o_j[mu]];
        double fv = 1.0;
        if (nv > 0 && sys_.v_len[mu] > 0) {
            int va = sys_.v_a[mu];
            double ma = sys_.is_o1[mu]
                ? mv1[va * no_sz + sys_.o_i[mu]]
                : mv2[va * no2 + sys_.o_i[mu] * no_sz + sys_.o_j[mu]];
            if (sys_.v_len[mu] == 1) fv = ma;
            else {
                int vb = sys_.v_b[mu];
                double mb = sys_.is_o1[mu]
                    ? mv1[vb * no_sz + sys_.o_i[mu]]
                    : mv2[vb * no2 + sys_.o_i[mu] * no_sz + sys_.o_j[mu]];
                fv = ma * mb;
            }
        }
        P_vac[mu] = pb * fv;
    }

    // Per-footprint cavity views
    std::vector<double> p_bar_fp(n_fp, 0.0);
    std::vector<double> m_v_fp(static_cast<size_t>(n_fp) * nv_sz, 0.0);
    for (int fp = 0; fp < n_fp; ++fp) {
        if (sys_.fp_is1[fp]) {
            int oi = sys_.fp_oi[fp];
            p_bar_fp[fp] = pb1[oi];
            for (int a = 0; a < nv; ++a) m_v_fp[fp * nv_sz + a] = mv1[a * no_sz + oi];
        } else {
            int oi = sys_.fp_oi[fp], oj = sys_.fp_oj[fp];
            p_bar_fp[fp] = pb2[oi * no_sz + oj];
            for (int a = 0; a < nv; ++a) m_v_fp[fp * nv_sz + a] = mv2[a * no2 + oi * no_sz + oj];
        }
    }

    // Cotangent accumulators
    std::vector<double> g_C(n_dyn, 0.0);
    std::vector<double> g_P_vac(n_dyn, 0.0);
    std::vector<double> g_pb1(no_sz, 0.0);
    std::vector<double> g_pb2(no2, 0.0);
    std::vector<double> g_mv1(nv_sz * no_sz, 0.0);
    std::vector<double> g_mv2(nv_sz * no2, 0.0);
    std::vector<double> g_m1v(no_sz * nv_sz, 0.0);
    std::vector<double> g_m2v(no2 * nv_sz, 0.0);
    std::vector<double> g_p_bar_fp(n_fp, 0.0);
    std::vector<double> g_m_v_fp(static_cast<size_t>(n_fp) * nv_sz, 0.0);

    double e_tot = 0.0;

    // 1. Driving energy (ALL classes) + BCD diagonals
    for (int mu = 0; mu < n_dyn; ++mu) {
        double v = sys_.v_vec[mu];
        double c = C[mu];
        double pv = P_vac[mu];
        e_tot += 2.0 * pv * v * c;
        g_P_vac[mu] += 2.0 * v * c;
        g_C[mu] += 2.0 * pv * v;
    }
    for (int mu = n_A_end; mu < n_dyn; ++mu) {
        double hd = sys_.h_diag_vec[mu];
        double c = C[mu];
        double pv = P_vac[mu];
        e_tot += pv * hd * c * c;
        g_P_vac[mu] += hd * c * c;
        g_C[mu] += 2.0 * pv * hd * c;
    }

    // 2. Unpack Class A sigma=0 & sigma=1 tensors
    std::vector<double> T0, T0_hat, pb0_v, m0_v, s0_v;
    std::vector<double> g_T0, g_T0_hat, g_pb0, g_m0;
    if (n_m0 > 0) {
        T0.assign(static_cast<size_t>(n_m0) * nv2, 0.0);
        for (size_t k = 0; k < sys_.d0_src.size(); ++k) {
            T0[sys_.d0_m[k] * nv2 + sys_.d0_a[k] * nv_sz + sys_.d0_a[k]] = C[sys_.d0_src[k]];
        }
        for (size_t k = 0; k < sys_.o0_src.size(); ++k) {
            double v = C[sys_.o0_src[k]] * INV_SQRT2;
            int m = sys_.o0_m[k], a = sys_.o0_a[k], b = sys_.o0_b[k];
            T0[m * nv2 + a * nv_sz + b] = v;
            T0[m * nv2 + b * nv_sz + a] = v;
        }
        pb0_v.assign(n_m0, 0.0);
        m0_v.assign(static_cast<size_t>(n_m0) * nv_sz, 0.0);
        s0_v.assign(static_cast<size_t>(n_m0) * nv_sz, 0.0);
        T0_hat.assign(static_cast<size_t>(n_m0) * nv2, 0.0);
        g_T0.assign(static_cast<size_t>(n_m0) * nv2, 0.0);
        g_T0_hat.assign(static_cast<size_t>(n_m0) * nv2, 0.0);
        g_pb0.assign(n_m0, 0.0);
        g_m0.assign(static_cast<size_t>(n_m0) * nv_sz, 0.0);

        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int m = 0; m < n_m0; ++m) {
            int fp = sys_.m0_fp[m];
            pb0_v[m] = p_bar_fp[fp];
            const double* mf = m_v_fp.data() + fp * nv_sz;
            double* mm = m0_v.data() + m * nv_sz;
            double* sm = s0_v.data() + m * nv_sz;
            for (int a = 0; a < nv; ++a) {
                mm[a] = mf[a];
                sm[a] = (1.0 - mf[a]) / mf[a];
            }
            const double* Tm = T0.data() + m * nv2;
            double* Thm = T0_hat.data() + m * nv2;
            for (int a = 0; a < nv; ++a) {
                double ma = mm[a];
                for (int b = 0; b < nv; ++b) {
                    double gam = (a == b) ? ma : (ma * mm[b]);
                    Thm[a * nv_sz + b] = Tm[a * nv_sz + b] * gam;
                }
            }
        }
    }

    std::vector<double> T1, T1_hat, pb1_v, m1_v, s1_v;
    std::vector<double> g_T1, g_T1_hat, g_pb1_m, g_m1;
    if (n_m1 > 0) {
        T1.assign(static_cast<size_t>(n_m1) * nv2, 0.0);
        for (size_t k = 0; k < sys_.o1_src.size(); ++k) {
            double v = C[sys_.o1_src[k]] * INV_SQRT2;
            int m = sys_.o1_m[k], a = sys_.o1_a[k], b = sys_.o1_b[k];
            T1[m * nv2 + a * nv_sz + b] = +v;
            T1[m * nv2 + b * nv_sz + a] = -v;
        }
        pb1_v.assign(n_m1, 0.0);
        m1_v.assign(static_cast<size_t>(n_m1) * nv_sz, 0.0);
        s1_v.assign(static_cast<size_t>(n_m1) * nv_sz, 0.0);
        T1_hat.assign(static_cast<size_t>(n_m1) * nv2, 0.0);
        g_T1.assign(static_cast<size_t>(n_m1) * nv2, 0.0);
        g_T1_hat.assign(static_cast<size_t>(n_m1) * nv2, 0.0);
        g_pb1_m.assign(n_m1, 0.0);
        g_m1.assign(static_cast<size_t>(n_m1) * nv_sz, 0.0);

        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int m = 0; m < n_m1; ++m) {
            int fp = sys_.m1_fp[m];
            pb1_v[m] = p_bar_fp[fp];
            const double* mf = m_v_fp.data() + fp * nv_sz;
            double* mm = m1_v.data() + m * nv_sz;
            double* sm = s1_v.data() + m * nv_sz;
            for (int a = 0; a < nv; ++a) {
                mm[a] = mf[a];
                sm[a] = (1.0 - mf[a]) / mf[a];
            }
            const double* Tm = T1.data() + m * nv2;
            double* Thm = T1_hat.data() + m * nv2;
            for (int a = 0; a < nv; ++a) {
                double ma = mm[a];
                for (int b = 0; b < nv; ++b) {
                    Thm[a * nv_sz + b] = Tm[a * nv_sz + b] * (ma * mm[b]);
                }
            }
        }
    }

    // === 2a/2b/2c: Class A sigma = 0 ===
    if (n_m0 > 0) {
        // 2a. scalar_h (sigma=0)
        for (size_t k = 0; k < sys_.sh0_m1.size(); ++k) {
            int m1 = sys_.sh0_m1[k], m2 = sys_.sh0_m2[k];
            double val = sys_.sh0_val[k];
            double pb = pb0_v[m1];
            const double* mm = m0_v.data() + m1 * nv_sz;
            const double* T1m = T0.data() + m1 * nv2;
            const double* T2m = T0.data() + m2 * nv2;
            double* gT1m = g_T0.data() + m1 * nv2;
            double* gT2m = g_T0.data() + m2 * nv2;
            double* gmm = g_m0.data() + m1 * nv_sz;
            double acc = 0.0;
            for (int a = 0; a < nv; ++a) {
                double ma = mm[a];
                for (int b = 0; b < nv; ++b) {
                    double t1 = T1m[a * nv_sz + b], t2 = T2m[a * nv_sz + b];
                    double gam = (a == b) ? ma : (ma * mm[b]);
                    acc += t1 * t2 * gam;
                    double w = pb * val;
                    gT1m[a * nv_sz + b] += w * t2 * gam;
                    gT2m[a * nv_sz + b] += w * t1 * gam;
                    if (a == b) {
                        gmm[a] += w * t1 * t2;
                    } else {
                        gmm[a] += w * t1 * t2 * mm[b];
                        gmm[b] += w * t1 * t2 * ma;
                    }
                }
            }
            e_tot += pb * val * acc;
            g_pb0[m1] += val * acc;
        }

        // 2b. VVVV0 (packed symmetric V_plus GEMM: 4x fewer FLOPs + forward/backward reuse!)
        if (nv > 0 && n_p0_ > 0) {
            std::vector<double> X0(static_cast<size_t>(n_m0) * n_p0_, 0.0);
            std::vector<double> Y0(static_cast<size_t>(n_m0) * n_p0_, 0.0);
            #pragma omp parallel for schedule(static) num_threads(nthreads)
            for (int m = 0; m < n_m0; ++m) {
                const double* Thm = T0_hat.data() + m * nv2;
                double* xm = X0.data() + static_cast<size_t>(m) * n_p0_;
                int p = 0;
                for (int a = 0; a < nv; ++a) {
                    xm[p++] = Thm[a * nv_sz + a];
                    for (int b = a + 1; b < nv; ++b) xm[p++] = SQRT2 * Thm[a * nv_sz + b];
                }
            }

            if (using_cuda_) {
                cuda_ctx_->gemm_vvvv_plus(X0.data(), Y0.data());
            } else {
                det_dgemm(CblasNoTrans, CblasNoTrans, n_m0, n_p0_, n_p0_,
                          1.0, X0.data(), n_p0_, V_plus_.data(), n_p0_, 0.0, Y0.data(), n_p0_);
            }

            std::vector<double> em_buf(n_m0, 0.0);
            #pragma omp parallel for schedule(static) num_threads(nthreads)
            for (int m = 0; m < n_m0; ++m) {
                const double* xm = X0.data() + static_cast<size_t>(m) * n_p0_;
                const double* ym = Y0.data() + static_cast<size_t>(m) * n_p0_;
                double dot = 0.0;
                for (int p = 0; p < n_p0_; ++p) dot += xm[p] * ym[p];
                em_buf[m] = dot;
                g_pb0[m] += dot;
                double scale = 2.0 * pb0_v[m];
                double* gTh = g_T0_hat.data() + m * nv2;
                int p = 0;
                for (int a = 0; a < nv; ++a) {
                    gTh[a * nv_sz + a] += scale * ym[p++];
                    for (int b = a + 1; b < nv; ++b) {
                        double v = scale * ym[p++] * INV_SQRT2;
                        gTh[a * nv_sz + b] += v;
                        gTh[b * nv_sz + a] += v;
                    }
                }
            }
            for (int m = 0; m < n_m0; ++m) e_tot += pb0_v[m] * em_buf[m];

            // Shared-virtual O(n_m0 * nv^3) corrections: G_plus, D_plus, K_xxxd, K_xxxx
            std::vector<double> e_sh0_m(n_m0, 0.0);
            force_single_thread_blas();
            #pragma omp parallel for schedule(static) num_threads(nthreads)
            for (int m = 0; m < n_m0; ++m) {
                const double pb = pb0_v[m];
                const double* Th = T0_hat.data() + m * nv2;
                const double* mm = m0_v.data() + m * nv_sz;
                const double* sm = s0_v.data() + m * nv_sz;
                double* gTh = g_T0_hat.data() + m * nv2;
                double* gmm = g_m0.data() + m * nv_sz;
                std::vector<double> g_s(nv, 0.0);
                std::vector<double> tmp_row(nv, 0.0);
                double e_loc = 0.0;

                for (int x = 0; x < nv; ++x) {
                    const double sx = sm[x];
                    const double* Th_x = Th + x * nv_sz;
                    const double* Gx = sys_.G_plus.data() + x * nv2;
                    // tmp_row[d] = sum_b Th[x, b] * G_plus[x, b, d] (G_plus[x] is symmetric!)
                    cblas_dgemv(CblasRowMajor, CblasNoTrans, nv, nv, 1.0, Gx, nv, Th_x, 1, 0.0, tmp_row.data(), 1);
                    double d_g = 0.0;
                    for (int d = 0; d < nv; ++d) {
                        d_g += tmp_row[d] * Th_x[d];
                        gTh[x * nv_sz + d] += 4.0 * pb * sx * tmp_row[d];
                    }
                    e_loc += 2.0 * sx * d_g;
                    g_s[x] += 2.0 * pb * d_g;

                    // D_plus, K_xxxd, K_xxxx
                    double d_t = Th[x * nv_sz + x];
                    double acc_k3 = 0.0;
                    for (int d = 0; d < nv; ++d) {
                        double th_xd = Th_x[d];
                        double dp = sys_.D_plus[x * nv_sz + d];
                        if (dp != 0.0) {
                            double sd = sm[d];
                            double t2 = th_xd * th_xd;
                            e_loc += sx * sd * t2 * dp;
                            g_s[x] += pb * sd * t2 * dp;
                            g_s[d] += pb * sx * t2 * dp;
                            gTh[x * nv_sz + d] += 2.0 * pb * sx * sd * th_xd * dp;
                        }
                        double k3 = sys_.K_xxxd[x * nv_sz + d];
                        if (k3 != 0.0) {
                            acc_k3 += th_xd * k3;
                            gTh[x * nv_sz + d] += -4.0 * pb * sx * d_t * k3;
                        }
                    }
                    e_loc += -4.0 * sx * d_t * acc_k3;
                    g_s[x] += -4.0 * pb * d_t * acc_k3;
                    gTh[x * nv_sz + x] += -4.0 * pb * sx * acc_k3;

                    double k4 = sys_.K_xxxx[x];
                    e_loc += -3.0 * sx * d_t * d_t * k4;
                    g_s[x] += -3.0 * pb * d_t * d_t * k4;
                    gTh[x * nv_sz + x] += -6.0 * pb * sx * d_t * k4;
                }
                e_sh0_m[m] = pb * e_loc;
                g_pb0[m] += e_loc;
                for (int x = 0; x < nv; ++x) {
                    gmm[x] += -g_s[x] / (mm[x] * mm[x]);
                }
            }
            for (int m = 0; m < n_m0; ++m) e_tot += e_sh0_m[m];
        }

        // 2c. OVOV0
        const int n_ov0 = static_cast<int>(sys_.ov0_m1.size());
        if (n_ov0 > 0 && nv > 0) {
            std::vector<double> e_ov0_k(n_ov0, 0.0);
            std::vector<double> gpb_k(n_ov0, 0.0);
            std::vector<double> gm_k(static_cast<size_t>(n_ov0) * nv_sz, 0.0);
            std::vector<double> gLh_k(static_cast<size_t>(n_ov0) * nv2, 0.0);
            std::vector<double> gRh_k(static_cast<size_t>(n_ov0) * nv2, 0.0);
            std::vector<double> gLm_k(static_cast<size_t>(n_ov0) * nv2, 0.0);
            std::vector<double> gRm_k(static_cast<size_t>(n_ov0) * nv2, 0.0);

            force_single_thread_blas();
            #pragma omp parallel for schedule(static) num_threads(nthreads)
            for (int k = 0; k < n_ov0; ++k) {
                int m1 = sys_.ov0_m1[k], m2 = sys_.ov0_m2[k];
                bool same = (m1 == m2);
                double gp = 0.0;
                e_ov0_k[k] = ovov_pair_val_and_grad(
                    nv, 2.0 * sys_.ov0_wt[k], pb0_v[m1],
                    m0_v.data() + m1 * nv_sz,
                    sys_.ov0_M.data() + static_cast<size_t>(k) * nv2,
                    T0.data() + m1 * nv2, T0.data() + m2 * nv2,
                    T0_hat.data() + m1 * nv2, T0_hat.data() + m2 * nv2,
                    same, gp,
                    gLh_k.data() + static_cast<size_t>(k) * nv2,
                    gRh_k.data() + static_cast<size_t>(k) * nv2,
                    gLm_k.data() + static_cast<size_t>(k) * nv2,
                    gRm_k.data() + static_cast<size_t>(k) * nv2,
                    gm_k.data() + static_cast<size_t>(k) * nv_sz
                );
                gpb_k[k] = gp;
            }
            for (int k = 0; k < n_ov0; ++k) {
                int m1 = sys_.ov0_m1[k], m2 = sys_.ov0_m2[k];
                e_tot += e_ov0_k[k];
                g_pb0[m1] += gpb_k[k];
                for (int a = 0; a < nv; ++a) g_m0[m1 * nv_sz + a] += gm_k[static_cast<size_t>(k) * nv_sz + a];
                const double* glh = gLh_k.data() + static_cast<size_t>(k) * nv2;
                const double* glm = gLm_k.data() + static_cast<size_t>(k) * nv2;
                double* gTh1 = g_T0_hat.data() + m1 * nv2;
                double* gT1_p = g_T0.data() + m1 * nv2;
                for (size_t i = 0; i < nv2; ++i) { gTh1[i] += glh[i]; gT1_p[i] += glm[i]; }
                if (m1 != m2) {
                    const double* grh = gRh_k.data() + static_cast<size_t>(k) * nv2;
                    const double* grm = gRm_k.data() + static_cast<size_t>(k) * nv2;
                    double* gTh2 = g_T0_hat.data() + m2 * nv2;
                    double* gT2_p = g_T0.data() + m2 * nv2;
                    for (size_t i = 0; i < nv2; ++i) { gTh2[i] += grh[i]; gT2_p[i] += grm[i]; }
                }
            }
        }
    }

    // === 2d/2e/2f: Class A sigma = 1 ===
    if (n_m1 > 0) {
        // 2d. scalar_h (sigma=1)
        for (size_t k = 0; k < sys_.sh1_m1.size(); ++k) {
            int m1 = sys_.sh1_m1[k], m2 = sys_.sh1_m2[k];
            double val = sys_.sh1_val[k];
            double pb = pb1_v[m1];
            const double* mm = m1_v.data() + m1 * nv_sz;
            const double* T1m = T1.data() + m1 * nv2;
            const double* T2m = T1.data() + m2 * nv2;
            double* gT1m = g_T1.data() + m1 * nv2;
            double* gT2m = g_T1.data() + m2 * nv2;
            double* gmm = g_m1.data() + m1 * nv_sz;
            double acc = 0.0;
            for (int a = 0; a < nv; ++a) {
                double ma = mm[a];
                for (int b = 0; b < nv; ++b) {
                    double t1 = T1m[a * nv_sz + b], t2 = T2m[a * nv_sz + b];
                    double gam = ma * mm[b];
                    acc += t1 * t2 * gam;
                    double w = pb * val;
                    gT1m[a * nv_sz + b] += w * t2 * gam;
                    gT2m[a * nv_sz + b] += w * t1 * gam;
                    gmm[a] += w * t1 * t2 * mm[b];
                    gmm[b] += w * t1 * t2 * ma;
                }
            }
            e_tot += pb * val * acc;
            g_pb1_m[m1] += val * acc;
        }

        // 2e. VVVV1 (packed antisymmetric V_minus GEMM)
        if (nv > 0 && n_p1_ > 0) {
            std::vector<double> X1(static_cast<size_t>(n_m1) * n_p1_, 0.0);
            std::vector<double> Y1(static_cast<size_t>(n_m1) * n_p1_, 0.0);
            #pragma omp parallel for schedule(static) num_threads(nthreads)
            for (int m = 0; m < n_m1; ++m) {
                const double* Thm = T1_hat.data() + m * nv2;
                double* xm = X1.data() + static_cast<size_t>(m) * n_p1_;
                int p = 0;
                for (int a = 0; a < nv; ++a)
                    for (int b = a + 1; b < nv; ++b) xm[p++] = SQRT2 * Thm[a * nv_sz + b];
            }

            if (using_cuda_) {
                cuda_ctx_->gemm_vvvv_minus(X1.data(), Y1.data());
            } else {
                det_dgemm(CblasNoTrans, CblasNoTrans, n_m1, n_p1_, n_p1_,
                          1.0, X1.data(), n_p1_, V_minus_.data(), n_p1_, 0.0, Y1.data(), n_p1_);
            }

            std::vector<double> em_buf(n_m1, 0.0);
            #pragma omp parallel for schedule(static) num_threads(nthreads)
            for (int m = 0; m < n_m1; ++m) {
                const double* xm = X1.data() + static_cast<size_t>(m) * n_p1_;
                const double* ym = Y1.data() + static_cast<size_t>(m) * n_p1_;
                double dot = 0.0;
                for (int p = 0; p < n_p1_; ++p) dot += xm[p] * ym[p];
                em_buf[m] = dot;
                g_pb1_m[m] += dot;
                double scale = 2.0 * pb1_v[m];
                double* gTh = g_T1_hat.data() + m * nv2;
                int p = 0;
                for (int a = 0; a < nv; ++a) {
                    for (int b = a + 1; b < nv; ++b) {
                        double v = scale * ym[p++] * INV_SQRT2;
                        gTh[a * nv_sz + b] += v;
                        gTh[b * nv_sz + a] -= v;
                    }
                }
            }
            for (int m = 0; m < n_m1; ++m) e_tot += pb1_v[m] * em_buf[m];

            // Shared-virtual O(n_m1 * nv^3) corrections: G_minus, D_minus
            std::vector<double> e_sh1_m(n_m1, 0.0);
            force_single_thread_blas();
            #pragma omp parallel for schedule(static) num_threads(nthreads)
            for (int m = 0; m < n_m1; ++m) {
                const double pb = pb1_v[m];
                const double* Th = T1_hat.data() + m * nv2;
                const double* mm = m1_v.data() + m * nv_sz;
                const double* sm = s1_v.data() + m * nv_sz;
                double* gTh = g_T1_hat.data() + m * nv2;
                double* gmm = g_m1.data() + m * nv_sz;
                std::vector<double> g_s(nv, 0.0);
                std::vector<double> tmp_row(nv, 0.0);
                double e_loc = 0.0;

                for (int x = 0; x < nv; ++x) {
                    const double sx = sm[x];
                    const double* Th_x = Th + x * nv_sz;
                    const double* Gx = sys_.G_minus.data() + x * nv2;
                    cblas_dgemv(CblasRowMajor, CblasNoTrans, nv, nv, 1.0, Gx, nv, Th_x, 1, 0.0, tmp_row.data(), 1);
                    double d_g = 0.0;
                    for (int d = 0; d < nv; ++d) {
                        d_g += tmp_row[d] * Th_x[d];
                        gTh[x * nv_sz + d] += 4.0 * pb * sx * tmp_row[d];
                    }
                    e_loc += 2.0 * sx * d_g;
                    g_s[x] += 2.0 * pb * d_g;

                    for (int d = 0; d < nv; ++d) {
                        double dm = sys_.D_minus[x * nv_sz + d];
                        if (dm != 0.0) {
                            double th_xd = Th_x[d];
                            double sd = sm[d];
                            double t2 = th_xd * th_xd;
                            e_loc += sx * sd * t2 * dm;
                            g_s[x] += pb * sd * t2 * dm;
                            g_s[d] += pb * sx * t2 * dm;
                            gTh[x * nv_sz + d] += 2.0 * pb * sx * sd * th_xd * dm;
                        }
                    }
                }
                e_sh1_m[m] = pb * e_loc;
                g_pb1_m[m] += e_loc;
                for (int x = 0; x < nv; ++x) {
                    gmm[x] += -g_s[x] / (mm[x] * mm[x]);
                }
            }
            for (int m = 0; m < n_m1; ++m) e_tot += e_sh1_m[m];
        }

        // 2f. OVOV1
        const int n_ov1 = static_cast<int>(sys_.ov1_m1.size());
        if (n_ov1 > 0 && nv > 0) {
            std::vector<double> e_ov1_k(n_ov1, 0.0);
            std::vector<double> gpb_k(n_ov1, 0.0);
            std::vector<double> gm_k(static_cast<size_t>(n_ov1) * nv_sz, 0.0);
            std::vector<double> gLh_k(static_cast<size_t>(n_ov1) * nv2, 0.0);
            std::vector<double> gRh_k(static_cast<size_t>(n_ov1) * nv2, 0.0);
            std::vector<double> gLm_k(static_cast<size_t>(n_ov1) * nv2, 0.0);
            std::vector<double> gRm_k(static_cast<size_t>(n_ov1) * nv2, 0.0);

            force_single_thread_blas();
            #pragma omp parallel for schedule(static) num_threads(nthreads)
            for (int k = 0; k < n_ov1; ++k) {
                int m1 = sys_.ov1_m1[k], m2 = sys_.ov1_m2[k];
                bool same = (m1 == m2);
                double gp = 0.0;
                e_ov1_k[k] = ovov_pair_val_and_grad(
                    nv, 2.0 * sys_.ov1_wt[k], pb1_v[m1],
                    m1_v.data() + m1 * nv_sz,
                    sys_.ov1_M.data() + static_cast<size_t>(k) * nv2,
                    T1.data() + m1 * nv2, T1.data() + m2 * nv2,
                    T1_hat.data() + m1 * nv2, T1_hat.data() + m2 * nv2,
                    same, gp,
                    gLh_k.data() + static_cast<size_t>(k) * nv2,
                    gRh_k.data() + static_cast<size_t>(k) * nv2,
                    gLm_k.data() + static_cast<size_t>(k) * nv2,
                    gRm_k.data() + static_cast<size_t>(k) * nv2,
                    gm_k.data() + static_cast<size_t>(k) * nv_sz
                );
                gpb_k[k] = gp;
            }
            for (int k = 0; k < n_ov1; ++k) {
                int m1 = sys_.ov1_m1[k], m2 = sys_.ov1_m2[k];
                e_tot += e_ov1_k[k];
                g_pb1_m[m1] += gpb_k[k];
                for (int a = 0; a < nv; ++a) g_m1[m1 * nv_sz + a] += gm_k[static_cast<size_t>(k) * nv_sz + a];
                const double* glh = gLh_k.data() + static_cast<size_t>(k) * nv2;
                const double* glm = gLm_k.data() + static_cast<size_t>(k) * nv2;
                double* gTh1 = g_T1_hat.data() + m1 * nv2;
                double* gT1_p = g_T1.data() + m1 * nv2;
                for (size_t i = 0; i < nv2; ++i) { gTh1[i] += glh[i]; gT1_p[i] += glm[i]; }
                if (m1 != m2) {
                    const double* grh = gRh_k.data() + static_cast<size_t>(k) * nv2;
                    const double* grm = gRm_k.data() + static_cast<size_t>(k) * nv2;
                    double* gTh2 = g_T1_hat.data() + m2 * nv2;
                    double* gT2_p = g_T1.data() + m2 * nv2;
                    for (size_t i = 0; i < nv2; ++i) { gTh2[i] += grh[i]; gT2_p[i] += grm[i]; }
                }
            }
        }
    }

    // === 3. Cross sigma=0 <-> sigma=1 OVOV ===
    const int n_st = static_cast<int>(sys_.st_m0.size());
    if (n_st > 0 && nv > 0) {
        std::vector<double> A0, S1, g_A0, g_S1;
        if (sys_.v1_compat) {
            A0.assign(static_cast<size_t>(n_m0) * nv2, 0.0);
            for (size_t k = 0; k < sys_.o0_src.size(); ++k) {
                double v = C[sys_.o0_src[k]] * INV_SQRT2;
                int m = sys_.o0_m[k], a = sys_.o0_a[k], b = sys_.o0_b[k];
                A0[m * nv2 + a * nv_sz + b] = +v;
                A0[m * nv2 + b * nv_sz + a] = -v;
            }
            S1.assign(static_cast<size_t>(n_m1) * nv2, 0.0);
            for (size_t k = 0; k < sys_.o1_src.size(); ++k) {
                double v = C[sys_.o1_src[k]] * INV_SQRT2;
                int m = sys_.o1_m[k], a = sys_.o1_a[k], b = sys_.o1_b[k];
                S1[m * nv2 + a * nv_sz + b] = +v;
                S1[m * nv2 + b * nv_sz + a] = +v;
            }
            g_A0.assign(A0.size(), 0.0);
            g_S1.assign(S1.size(), 0.0);
        }

        std::vector<double> e_st_k(n_st, 0.0);
        std::vector<double> gpb_k(n_st, 0.0);
        std::vector<double> gm_k(static_cast<size_t>(n_st) * nv_sz, 0.0);
        std::vector<double> gLh_k(static_cast<size_t>(n_st) * nv2, 0.0);
        std::vector<double> gRh_k(static_cast<size_t>(n_st) * nv2, 0.0);
        std::vector<double> gLm_k(static_cast<size_t>(n_st) * nv2, 0.0);
        std::vector<double> gRm_k(static_cast<size_t>(n_st) * nv2, 0.0);

        force_single_thread_blas();
        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int k = 0; k < n_st; ++k) {
            int m0 = sys_.st_m0[k], m1 = sys_.st_m1[k];
            const double* ms = m0_v.data() + m0 * nv_sz;
            double gp = 0.0;
            if (sys_.v1_compat) {
                const double* Lm = A0.data() + m0 * nv2;
                const double* Rm = S1.data() + m1 * nv2;
                std::vector<double> Lh(nv2), Rh(nv2);
                for (int a = 0; a < nv; ++a)
                    for (int b = 0; b < nv; ++b) {
                        double g = ms[a] * ms[b];
                        Lh[a * nv_sz + b] = Lm[a * nv_sz + b] * g;
                        Rh[a * nv_sz + b] = Rm[a * nv_sz + b] * g;
                    }
                e_st_k[k] = ovov_pair_val_and_grad(
                    nv, 4.0, pb0_v[m0], ms,
                    sys_.st_M.data() + static_cast<size_t>(k) * nv2,
                    Lm, Rm, Lh.data(), Rh.data(), false, gp,
                    gLh_k.data() + static_cast<size_t>(k) * nv2,
                    gRh_k.data() + static_cast<size_t>(k) * nv2,
                    gLm_k.data() + static_cast<size_t>(k) * nv2,
                    gRm_k.data() + static_cast<size_t>(k) * nv2,
                    gm_k.data() + static_cast<size_t>(k) * nv_sz
                );
            } else {
                e_st_k[k] = ovov_pair_val_and_grad(
                    nv, 4.0, pb0_v[m0], ms,
                    sys_.st_M.data() + static_cast<size_t>(k) * nv2,
                    T0.data() + m0 * nv2, T1.data() + m1 * nv2,
                    T0_hat.data() + m0 * nv2, T1_hat.data() + m1 * nv2,
                    false, gp,
                    gLh_k.data() + static_cast<size_t>(k) * nv2,
                    gRh_k.data() + static_cast<size_t>(k) * nv2,
                    gLm_k.data() + static_cast<size_t>(k) * nv2,
                    gRm_k.data() + static_cast<size_t>(k) * nv2,
                    gm_k.data() + static_cast<size_t>(k) * nv_sz
                );
            }
            gpb_k[k] = gp;
        }

        for (int k = 0; k < n_st; ++k) {
            int m0 = sys_.st_m0[k], m1 = sys_.st_m1[k];
            e_tot += e_st_k[k];
            g_pb0[m0] += gpb_k[k];
            double* gmm = g_m0.data() + m0 * nv_sz;
            for (int a = 0; a < nv; ++a) gmm[a] += gm_k[static_cast<size_t>(k) * nv_sz + a];
            const double* glh = gLh_k.data() + static_cast<size_t>(k) * nv2;
            const double* grh = gRh_k.data() + static_cast<size_t>(k) * nv2;
            const double* glm = gLm_k.data() + static_cast<size_t>(k) * nv2;
            const double* grm = gRm_k.data() + static_cast<size_t>(k) * nv2;
            if (sys_.v1_compat) {
                const double* ms = m0_v.data() + m0 * nv_sz;
                const double* Lm = A0.data() + m0 * nv2;
                const double* Rm = S1.data() + m1 * nv2;
                double* gA = g_A0.data() + m0 * nv2;
                double* gS = g_S1.data() + m1 * nv2;
                for (int a = 0; a < nv; ++a) {
                    for (int b = 0; b < nv; ++b) {
                        size_t idx = a * nv_sz + b;
                        double g = ms[a] * ms[b];
                        gA[idx] += glm[idx] + glh[idx] * g;
                        gS[idx] += grm[idx] + grh[idx] * g;
                        double d_g = glh[idx] * Lm[idx] + grh[idx] * Rm[idx];
                        gmm[a] += d_g * ms[b];
                        gmm[b] += d_g * ms[a];
                    }
                }
            } else {
                double* gTh0 = g_T0_hat.data() + m0 * nv2;
                double* gTh1 = g_T1_hat.data() + m1 * nv2;
                double* gT0_p = g_T0.data() + m0 * nv2;
                double* gT1_p = g_T1.data() + m1 * nv2;
                for (size_t i = 0; i < nv2; ++i) {
                    gTh0[i] += glh[i]; gT0_p[i] += glm[i];
                    gTh1[i] += grh[i]; gT1_p[i] += grm[i];
                }
            }
        }
        if (sys_.v1_compat) {
            for (size_t k = 0; k < sys_.o0_src.size(); ++k) {
                int m = sys_.o0_m[k], a = sys_.o0_a[k], b = sys_.o0_b[k];
                g_C[sys_.o0_src[k]] += INV_SQRT2 * (g_A0[m * nv2 + a * nv_sz + b] - g_A0[m * nv2 + b * nv_sz + a]);
            }
            for (size_t k = 0; k < sys_.o1_src.size(); ++k) {
                int m = sys_.o1_m[k], a = sys_.o1_a[k], b = sys_.o1_b[k];
                g_C[sys_.o1_src[k]] += INV_SQRT2 * (g_S1[m * nv2 + a * nv_sz + b] + g_S1[m * nv2 + b * nv_sz + a]);
            }
        }
    }

    // === 4. Inter-block OOOO + Hole-Fock (parallel over a = 0..nv-1, O(n_o^4 n_v^2) time, O(n_o^4) RAM) ===
    auto run_interblock_oo = [&](
        int nm, bool is_sigma0,
        const std::vector<double>& T_mat,
        const std::vector<double>& pb_vec,
        const std::vector<double>& m_vec,
        const std::vector<double>& h_oo,
        const std::vector<int32_t>& m_fp,
        std::vector<double>& g_T_mat,
        std::vector<double>& g_pb_vec,
        std::vector<double>& g_m_vec
    ) {
        if (nm <= 1 || nv <= 0) return;
        const size_t nm_sz = static_cast<size_t>(nm);
        const size_t nfp_sz = static_cast<size_t>(n_fp);

        // Precompute Y_up[a][m, b] (for b >= a) and sqrt_arg
        std::vector<double> e_a(nv, 0.0);
        // Per-a cotangent buffers for g_m1v[:, a], g_m2v[:, :, a], and g_Y_up[a]
        std::vector<std::vector<double>> g_Ya_all(nv);
        std::vector<std::vector<double>> g_m1v_a(nv);
        std::vector<std::vector<double>> g_m2v_a(nv);

        force_single_thread_blas();
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
        for (int a = 0; a < nv; ++a) {
            const int nb = nv - a;
            std::vector<double> Ya(nm_sz * nb, 0.0);
            for (int m = 0; m < nm; ++m) {
                double pb = pb_vec[m];
                const double* mm = m_vec.data() + m * nv_sz;
                const double* Tm = T_mat.data() + m * nv2 + a * nv_sz;
                double ma = mm[a];
                for (int j = 0; j < nb; ++j) {
                    int b = a + j;
                    if (!is_sigma0 && b == a) continue;
                    double c_up = (b == a) ? Tm[b] : (SQRT2 * Tm[b]);
                    double gam = (is_sigma0 && b == a) ? ma : (ma * mm[b]);
                    double arg = pb * gam;
                    Ya[m * nb + j] = (arg > 0.0 ? std::sqrt(arg) : 0.0) * c_up;
                }
            }

            // Build fac_fp (n_fp x n_fp) and H_eff (nm x nm)
            std::vector<double> f_dnu(nfp_sz * nfp_sz, 1.0), f_dmu(nfp_sz * nfp_sz, 1.0);
            std::vector<double> fac_fp(nfp_sz * nfp_sz, 1.0);
            for (int f1 = 0; f1 < n_fp; ++f1) {
                for (int f2 = 0; f2 < n_fp; ++f2) {
                    size_t idx = f1 * nfp_sz + f2;
                    int ln = sys_.fp_dnu_len[idx];
                    double fn = (ln == 1) ? m1v[sys_.fp_dnu_0[idx] * nv_sz + a]
                              : (ln == 2) ? m2v[(sys_.fp_dnu_0[idx] * no_sz + sys_.fp_dnu_1[idx]) * nv_sz + a]
                                          : 1.0;
                    int lm = sys_.fp_dmu_len[idx];
                    double fm = (lm == 1) ? m1v[sys_.fp_dmu_0[idx] * nv_sz + a]
                              : (lm == 2) ? m2v[(sys_.fp_dmu_0[idx] * no_sz + sys_.fp_dmu_1[idx]) * nv_sz + a]
                                          : 1.0;
                    f_dnu[idx] = fn;
                    f_dmu[idx] = fm;
                    double prod = fn * fm;
                    fac_fp[idx] = prod > 0.0 ? std::sqrt(prod) : 0.0;
                }
            }

            std::vector<double> H_eff(nm_sz * nm_sz, 0.0);
            for (int m1 = 0; m1 < nm; ++m1) {
                int f1 = m_fp[m1];
                for (int m2 = 0; m2 < nm; ++m2) {
                    double h = h_oo[m1 * nm_sz + m2];
                    if (h != 0.0) H_eff[m1 * nm_sz + m2] = h * fac_fp[f1 * nfp_sz + m_fp[m2]];
                }
            }

            // Za (nm x nb) = H_eff (nm x nm) @ Ya (nm x nb)
            std::vector<double> Za(nm_sz * nb, 0.0);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        nm, nb, nm, 1.0, H_eff.data(), nm, Ya.data(), nb, 0.0, Za.data(), nb);

            double ea_val = 0.0;
            for (size_t i = 0; i < nm_sz * nb; ++i) ea_val += Ya[i] * Za[i];
            e_a[a] = ea_val;

            // g_Ya = 2 * Za
            g_Ya_all[a].resize(nm_sz * nb);
            for (size_t i = 0; i < nm_sz * nb; ++i) g_Ya_all[a][i] = 2.0 * Za[i];

            // Ga (nm x nm) = Ya @ Ya^T -> backprop into fac_fp -> m1v[:, a], m2v[:, :, a]
            std::vector<double> Ga(nm_sz * nm_sz, 0.0);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        nm, nm, nb, 1.0, Ya.data(), nb, Ya.data(), nb, 0.0, Ga.data(), nm);

            std::vector<double> g_fac_fp(nfp_sz * nfp_sz, 0.0);
            for (int m1 = 0; m1 < nm; ++m1) {
                int f1 = m_fp[m1];
                for (int m2 = 0; m2 < nm; ++m2) {
                    double h = h_oo[m1 * nm_sz + m2];
                    if (h != 0.0) g_fac_fp[f1 * nfp_sz + m_fp[m2]] += h * Ga[m1 * nm_sz + m2];
                }
            }

            g_m1v_a[a].assign(no_sz, 0.0);
            g_m2v_a[a].assign(no2, 0.0);
            for (int f1 = 0; f1 < n_fp; ++f1) {
                for (int f2 = 0; f2 < n_fp; ++f2) {
                    size_t idx = f1 * nfp_sz + f2;
                    double gf = g_fac_fp[idx];
                    if (gf == 0.0) continue;
                    double fac = fac_fp[idx];
                    if (fac <= 0.0) continue;
                    double g_prod = gf * (0.5 / fac);
                    double g_fn = g_prod * f_dmu[idx];
                    double g_fm = g_prod * f_dnu[idx];
                    int ln = sys_.fp_dnu_len[idx];
                    if (ln == 1) g_m1v_a[a][sys_.fp_dnu_0[idx]] += g_fn;
                    else if (ln == 2) g_m2v_a[a][sys_.fp_dnu_0[idx] * no_sz + sys_.fp_dnu_1[idx]] += g_fn;
                    int lm = sys_.fp_dmu_len[idx];
                    if (lm == 1) g_m1v_a[a][sys_.fp_dmu_0[idx]] += g_fm;
                    else if (lm == 2) g_m2v_a[a][sys_.fp_dmu_0[idx] * no_sz + sys_.fp_dmu_1[idx]] += g_fm;
                }
            }
        }

        // Deterministic ascending reduction over a = 0..nv-1
        for (int a = 0; a < nv; ++a) {
            e_tot += e_a[a];
            for (int i = 0; i < no; ++i) g_m1v[i * nv_sz + a] += g_m1v_a[a][i];
            for (size_t ij = 0; ij < no2; ++ij) g_m2v[ij * nv_sz + a] += g_m2v_a[a][ij];

            const int nb = nv - a;
            const auto& gYa = g_Ya_all[a];
            for (int m = 0; m < nm; ++m) {
                double pb = pb_vec[m];
                const double* mm = m_vec.data() + m * nv_sz;
                const double* Tm = T_mat.data() + m * nv2 + a * nv_sz;
                double* gTm = g_T_mat.data() + m * nv2 + a * nv_sz;
                double* gmm = g_m_vec.data() + m * nv_sz;
                double ma = mm[a];
                for (int j = 0; j < nb; ++j) {
                    int b = a + j;
                    if (!is_sigma0 && b == a) continue;
                    double gy = gYa[m * nb + j];
                    if (gy == 0.0) continue;
                    double c_up = (b == a) ? Tm[b] : (SQRT2 * Tm[b]);
                    double gam = (is_sigma0 && b == a) ? ma : (ma * mm[b]);
                    double arg = pb * gam;
                    if (arg > 0.0) {
                        double sq = std::sqrt(arg);
                        gTm[b] += gy * sq * ((b == a) ? 1.0 : SQRT2);
                        double g_arg = gy * c_up * (0.5 / sq);
                        g_pb_vec[m] += g_arg * gam;
                        double g_gam = g_arg * pb;
                        if (is_sigma0 && b == a) {
                            gmm[a] += g_gam;
                        } else {
                            gmm[a] += g_gam * mm[b];
                            gmm[b] += g_gam * ma;
                        }
                    }
                }
            }
        }
    };

    if (has_oo0_) {
        run_interblock_oo(n_m0, true, T0, pb0_v, m0_v, sys_.h_oo0, sys_.m0_fp, g_T0, g_pb0, g_m0);
    }
    if (has_oo1_) {
        run_interblock_oo(n_m1, false, T1, pb1_v, m1_v, sys_.h_oo1, sys_.m1_fp, g_T1, g_pb1_m, g_m1);
    }

    // === 5. Matrix-free B.1(I) <-> Class A(O={I}, sigma=0) on external virtuals e_idx ===
    const int n_b1a = static_cast<int>(sys_.b1a_m0.size());
    if (n_b1a > 0 && ne > 0 && n_m0 > 0) {
        const size_t ne_sz = static_cast<size_t>(ne);
        const size_t ne2 = ne_sz * ne_sz;
        const size_t ne3 = ne2 * ne_sz;
        for (int k = 0; k < n_b1a; ++k) {
            int m0 = sys_.b1a_m0[k];
            int grp = sys_.b1a_grp[k];
            double w0 = sys_.b1a_w0[k];
            double pbI = pb1[grp];
            double pref = 2.0 * SQRT2 * w0 * pbI;
            const double* mm = m0_v.data() + m0 * nv_sz;
            const double* sm = s0_v.data() + m0 * nv_sz;
            const double* Th = T0_hat.data() + m0 * nv2;
            double* gTh = g_T0_hat.data() + m0 * nv2;
            double* gmm = g_m0.data() + m0 * nv_sz;

            // Extract T_e (ne x ne)
            std::vector<double> Te(ne2, 0.0);
            for (int a = 0; a < ne; ++a)
                for (int b = 0; b < ne; ++b)
                    Te[a * ne_sz + b] = Th[a * nv_sz + b];

            double e_k = 0.0;
            std::vector<double> g_Te(ne2, 0.0);
            std::vector<double> g_s_e(ne, 0.0);

            for (int pr = 0; pr < 2; ++pr) {
                const int32_t* idx_p = sys_.b1a_b1_idx.data() + (static_cast<size_t>(k) * 2 + pr) * ne_sz;
                const double* F_p = sys_.b1a_F.data() + (static_cast<size_t>(k) * 2 + pr) * ne_sz;
                const double* eri_p = sys_.b1a_eri.data() + (static_cast<size_t>(k) * 2 + pr) * ne3;
                const double* sh_off = b1a_sh_off_.data() + (static_cast<size_t>(k) * 2 + pr) * ne2;
                const double* sh_dig = b1a_sh_diag_.data() + (static_cast<size_t>(k) * 2 + pr) * ne_sz;

                std::vector<double> b1c(ne), b1h(ne), g_b1c(ne, 0.0), g_b1h(ne, 0.0);
                for (int a = 0; a < ne; ++a) {
                    b1c[a] = C[idx_p[a]];
                    b1h[a] = b1c[a] * mm[a];
                }

                // 1-body F term: sum_{a, c} b1c[a] * Te[a, c] * F_p[c]
                std::vector<double> TeF(ne, 0.0);
                cblas_dgemv(CblasRowMajor, CblasNoTrans, ne, ne, 1.0, Te.data(), ne, F_p, 1, 0.0, TeF.data(), 1);
                for (int a = 0; a < ne; ++a) {
                    e_k += b1c[a] * TeF[a];
                    g_b1c[a] += pref * TeF[a];
                    for (int c = 0; c < ne; ++c) g_Te[a * ne_sz + c] += pref * b1c[a] * F_p[c];
                }

                // 2-body ERI term: sum_{a, b, c} b1h[a] * eri_p[a, b, c] * Te[b, c]
                std::vector<double> eTe(ne, 0.0);
                cblas_dgemv(CblasRowMajor, CblasNoTrans, ne, static_cast<int>(ne2), 1.0,
                            eri_p, static_cast<int>(ne2), Te.data(), 1, 0.0, eTe.data(), 1);
                for (int a = 0; a < ne; ++a) {
                    e_k += b1h[a] * eTe[a];
                    g_b1h[a] += pref * eTe[a];
                }
                cblas_dgemv(CblasRowMajor, CblasTrans, ne, static_cast<int>(ne2), pref,
                            eri_p, static_cast<int>(ne2), b1h.data(), 1, 1.0, g_Te.data(), 1);

                // Shared off (a != c) & diag (a == b == c)
                for (int a = 0; a < ne; ++a) {
                    double sa = sm[a];
                    double bh = b1h[a];
                    double acc_off = 0.0;
                    for (int c = 0; c < ne; ++c) {
                        double so = sh_off[a * ne_sz + c];
                        if (so != 0.0) {
                            acc_off += Te[a * ne_sz + c] * so;
                            g_Te[a * ne_sz + c] += pref * bh * sa * so;
                        }
                    }
                    e_k += bh * sa * acc_off;
                    g_b1h[a] += pref * sa * acc_off;
                    g_s_e[a] += pref * bh * acc_off;

                    double taa = Te[a * ne_sz + a];
                    double sd = sh_dig[a];
                    e_k += bh * sa * taa * sd;
                    g_b1h[a] += pref * sa * taa * sd;
                    g_s_e[a] += pref * bh * taa * sd;
                    g_Te[a * ne_sz + a] += pref * bh * sa * sd;
                }

                for (int a = 0; a < ne; ++a) {
                    g_C[idx_p[a]] += g_b1c[a] + g_b1h[a] * mm[a];
                    gmm[a] += g_b1h[a] * b1c[a];
                }
            }
            e_tot += pref * e_k;
            g_pb1[grp] += (2.0 * SQRT2 * w0) * e_k;
            for (int a = 0; a < ne; ++a) {
                gmm[a] += -g_s_e[a] / (mm[a] * mm[a]);
                for (int b = 0; b < ne; ++b) gTh[a * nv_sz + b] += g_Te[a * ne_sz + b];
            }
        }
    }

    // === 6. Matrix-free D_OS / D_PERP <-> Class A ===
    const int n_da = static_cast<int>(sys_.da_d_idx.size());
    if (n_da > 0 && ne > 0 && n_m0 > 0) {
        const size_t ne_sz = static_cast<size_t>(ne);
        const size_t ne2 = ne_sz * ne_sz;
        for (int k = 0; k < n_da; ++k) {
            int did = sys_.da_d_idx[k], m0 = sys_.da_m0[k];
            double pb = pb0_v[m0], cd = C[did];
            const double* Th = T0_hat.data() + m0 * nv2;
            const double* Hk = sys_.da_H.data() + static_cast<size_t>(k) * ne2;
            double* gTh = g_T0_hat.data() + m0 * nv2;
            double dot = 0.0;
            for (int b = 0; b < ne; ++b) {
                for (int c = 0; c < ne; ++c) {
                    double h = Hk[b * ne_sz + c];
                    dot += Th[b * nv_sz + c] * h;
                    gTh[b * nv_sz + c] += 2.0 * pb * cd * h;
                }
            }
            e_tot += 2.0 * pb * cd * dot;
            g_pb0[m0] += 2.0 * cd * dot;
            g_C[did] += 2.0 * pb * dot;
        }
    }

    // === 7. Matrix-free C_PT(I -> J) <-> Class A(O={I}, sigma=0) ===
    const int n_pta = static_cast<int>(sys_.pta_pt_idx.size());
    if (n_pta > 0 && ne > 0 && n_m0 > 0) {
        const size_t ne_sz = static_cast<size_t>(ne);
        const size_t ne2 = ne_sz * ne_sz;
        for (int k = 0; k < n_pta; ++k) {
            int pid = sys_.pta_pt_idx[k], m0 = sys_.pta_m0[k];
            int I = sys_.pta_I[k], J = sys_.pta_J[k];
            double arg_q = pb1[I] * pb1[J] * pb2[I * no_sz + J];
            double q_pre = arg_q > 0.0 ? std::sqrt(arg_q) : 0.0;
            double cp = C[pid];
            const double* Tm = T0.data() + m0 * nv2;
            const double* mm = m0_v.data() + m0 * nv_sz;
            const double* Hk = sys_.pta_H.data() + static_cast<size_t>(k) * ne2;
            double* gTm = g_T0.data() + m0 * nv2;
            double* gmm = g_m0.data() + m0 * nv_sz;

            double dot = 0.0;
            for (int b = 0; b < ne; ++b) {
                double mb = mm[b];
                for (int c = 0; c < ne; ++c) {
                    double gam = (b == c) ? mb : (mb * mm[c]);
                    double sq_g = gam > 0.0 ? std::sqrt(gam) : 0.0;
                    double h = Hk[b * ne_sz + c];
                    double t = Tm[b * nv_sz + c];
                    dot += t * sq_g * h;
                    double w = 2.0 * q_pre * cp * h;
                    gTm[b * nv_sz + c] += w * sq_g;
                    if (gam > 0.0) {
                        double g_gam = w * t * (0.5 / sq_g);
                        if (b == c) gmm[b] += g_gam;
                        else { gmm[b] += g_gam * mm[c]; gmm[c] += g_gam * mb; }
                    }
                }
            }
            e_tot += 2.0 * q_pre * cp * dot;
            g_C[pid] += 2.0 * q_pre * dot;
            if (arg_q > 0.0) {
                double g_arg = (2.0 * cp * dot) * (0.5 / q_pre);
                g_pb1[I] += g_arg * pb1[J] * pb2[I * no_sz + J];
                g_pb1[J] += g_arg * pb1[I] * pb2[I * no_sz + J];
                g_pb2[I * no_sz + J] += g_arg * pb1[I] * pb1[J];
            }
        }
    }

    // === 8. Tiny O(N^3) BCD-only sparse edges ===
    const int n_bso = static_cast<int>(sys_.bso_r.size());
    for (int k = 0; k < n_bso; ++k) {
        int r = sys_.bso_r[k], c = sys_.bso_c[k];
        double h = sys_.bso_h[k];
        bool is1 = sys_.is_o1[r] != 0;
        int oi = sys_.o_i[r], oj = sys_.o_j[r];
        double pb = is1 ? pb1[oi] : pb2[oi * no_sz + oj];
        int v0 = sys_.bso_vu[2 * k], v1 = sys_.bso_vu[2 * k + 1];
        double m_a = (nv > 0 && v0 >= 0) ? (is1 ? mv1[v0 * no_sz + oi] : mv2[v0 * no2 + oi * no_sz + oj]) : 1.0;
        double m_b = (nv > 0 && v1 >= 0) ? (is1 ? mv1[v1 * no_sz + oi] : mv2[v1 * no2 + oi * no_sz + oj]) : 1.0;
        double pm = m_a * m_b;
        double q = pb * pm;
        double cr = C[r], cc = C[c];
        e_tot += 2.0 * q * cr * cc * h;
        g_C[r] += 2.0 * q * cc * h;
        g_C[c] += 2.0 * q * cr * h;
        double gq = 2.0 * cr * cc * h;
        if (is1) g_pb1[oi] += gq * pm;
        else g_pb2[oi * no_sz + oj] += gq * pm;
        if (nv > 0 && v0 >= 0) {
            double gma = gq * pb * m_b;
            if (is1) g_mv1[v0 * no_sz + oi] += gma;
            else g_mv2[v0 * no2 + oi * no_sz + oj] += gma;
        }
        if (nv > 0 && v1 >= 0) {
            double gmb = gq * pb * m_a;
            if (is1) g_mv1[v1 * no_sz + oi] += gmb;
            else g_mv2[v1 * no2 + oi * no_sz + oj] += gmb;
        }
    }

    const int n_bdo = static_cast<int>(sys_.bdo_r.size());
    for (int k = 0; k < n_bdo; ++k) {
        int r = sys_.bdo_r[k], c = sys_.bdo_c[k];
        double h = sys_.bdo_h[k];
        bool has_v = (nv > 0 && sys_.bdo_vlen[k] > 0);
        int va = sys_.bdo_va[k];
        auto get_f = [&](int dlen, int d0, int d1) -> double {
            if (dlen == 1) return has_v ? m1v[d0 * nv_sz + va] : pb1[d0];
            if (dlen == 2) return has_v ? m2v[(d0 * no_sz + d1) * nv_sz + va] : pb2[d0 * no_sz + d1];
            return 1.0;
        };
        auto add_gf = [&](int dlen, int d0, int d1, double g) {
            if (dlen == 1) {
                if (has_v) g_m1v[d0 * nv_sz + va] += g;
                else g_pb1[d0] += g;
            } else if (dlen == 2) {
                if (has_v) g_m2v[(d0 * no_sz + d1) * nv_sz + va] += g;
                else g_pb2[d0 * no_sz + d1] += g;
            }
        };
        double fn = get_f(sys_.bdo_dnu_len[k], sys_.bdo_dnu_0[k], sys_.bdo_dnu_1[k]);
        double fm = get_f(sys_.bdo_dmu_len[k], sys_.bdo_dmu_0[k], sys_.bdo_dmu_1[k]);
        double pvr = P_vac[r], pvc = P_vac[c];
        double arg = pvr * fn * pvc * fm;
        double q = arg > 0.0 ? std::sqrt(arg) : 0.0;
        double cr = C[r], cc = C[c];
        e_tot += 2.0 * q * cr * cc * h;
        g_C[r] += 2.0 * q * cc * h;
        g_C[c] += 2.0 * q * cr * h;
        if (arg > 0.0) {
            double g_arg = (2.0 * cr * cc * h) * (0.5 / q);
            g_P_vac[r] += g_arg * fn * pvc * fm;
            g_P_vac[c] += g_arg * pvr * fn * fm;
            add_gf(sys_.bdo_dnu_len[k], sys_.bdo_dnu_0[k], sys_.bdo_dnu_1[k], g_arg * pvr * pvc * fm);
            add_gf(sys_.bdo_dmu_len[k], sys_.bdo_dmu_0[k], sys_.bdo_dmu_1[k], g_arg * pvr * fn * pvc);
        }
    }

    // === 9. Inter-bond B.2a_T contraction ===
    if (has_b2t_off_) {
        const int np = sys_.b2t_np;
        const size_t stride_i = static_cast<size_t>(np) * 2 * nv_sz;
        std::vector<double> A_b2t(static_cast<size_t>(np) * stride_i, 0.0);
        std::vector<double> sq_b2t(static_cast<size_t>(np) * stride_i, 0.0);
        for (int i = 0; i < np; ++i) {
            int gI = sys_.n_c + i;
            for (int j = 0; j < np; ++j) {
                for (int p = 0; p < 2; ++p) {
                    for (int v = 0; v < nv; ++v) {
                        size_t pos = ((static_cast<size_t>(i) * np + j) * 2 + p) * nv_sz + v;
                        int idx = sys_.b2t_idx[pos];
                        if (idx >= 0) {
                            double arg = std::max(1e-30, P_vac[idx] * m1v[gI * nv_sz + v]);
                            double sq = std::sqrt(arg);
                            sq_b2t[pos] = sq;
                            A_b2t[pos] = sq * C[idx];
                        }
                    }
                }
            }
        }
        // Z[i, j, p, v] = sum_k H[i, k] * A[k, j, p, v]
        std::vector<double> Z_b2t(A_b2t.size(), 0.0);
        det_dgemm(CblasNoTrans, CblasNoTrans, np, static_cast<int>(stride_i), np,
                  1.0, sys_.H_tt_tri_b2a.data(), np, A_b2t.data(), static_cast<int>(stride_i),
                  0.0, Z_b2t.data(), static_cast<int>(stride_i));
        for (size_t pos = 0; pos < A_b2t.size(); ++pos) e_tot += A_b2t[pos] * Z_b2t[pos];

        // Backprop (H is symmetric -> g_A = 2 * Z_b2t)
        for (int i = 0; i < np; ++i) {
            int gI = sys_.n_c + i;
            for (int j = 0; j < np; ++j) {
                for (int p = 0; p < 2; ++p) {
                    for (int v = 0; v < nv; ++v) {
                        size_t pos = ((static_cast<size_t>(i) * np + j) * 2 + p) * nv_sz + v;
                        int idx = sys_.b2t_idx[pos];
                        if (idx >= 0) {
                            double gA = 2.0 * Z_b2t[pos];
                            double sq = sq_b2t[pos];
                            g_C[idx] += gA * sq;
                            double arg_raw = P_vac[idx] * m1v[gI * nv_sz + v];
                            if (arg_raw > 1e-30) {
                                double g_arg = gA * C[idx] * (0.5 / sq);
                                g_P_vac[idx] += g_arg * m1v[gI * nv_sz + v];
                                g_m1v[gI * nv_sz + v] += g_arg * P_vac[idx];
                            }
                        }
                    }
                }
            }
        }
    }

    // === 10. Patch A1-2: B.2a <-> B.2a within same O = {I, J} ===
    std::vector<double> B_c, pb_pair, m_pair;
    std::vector<double> g_B_c, g_pb_pair, g_m_pair;
    if (has_b2b2_) {
        const int np_b = sys_.n_pair_pp;
        const size_t dim8 = 8 * nv_sz;
        B_c.assign(static_cast<size_t>(np_b) * dim8, 0.0);
        pb_pair.assign(np_b, 0.0);
        m_pair.assign(static_cast<size_t>(np_b) * nv_sz, 0.0);
        g_B_c.assign(B_c.size(), 0.0);
        g_pb_pair.assign(np_b, 0.0);
        g_m_pair.assign(m_pair.size(), 0.0);

        for (int pid = 0; pid < np_b; ++pid) {
            int oI = sys_.b2b2_oI[pid], oJ = sys_.b2b2_oJ[pid];
            pb_pair[pid] = pb2[oI * no_sz + oJ];
            for (int v = 0; v < nv; ++v) m_pair[pid * nv_sz + v] = mv2[v * no2 + oI * no_sz + oJ];
            for (size_t sv = 0; sv < dim8; ++sv) {
                int idx = sys_.b2b2_idx[pid * dim8 + sv];
                if (idx >= 0) B_c[pid * dim8 + sv] = C[idx];
            }
        }

        std::vector<double> e_b2_p(np_b, 0.0);
        force_single_thread_blas();
        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int pid = 0; pid < np_b; ++pid) {
            const double pb = pb_pair[pid];
            const double* mp = m_pair.data() + pid * nv_sz;
            const double* Bp = B_c.data() + pid * dim8;
            double* gBp = g_B_c.data() + pid * dim8;
            double* gmp = g_m_pair.data() + pid * nv_sz;

            // Same virtual: sum_{s,t,v} B[s,v] * H_same[s,t,v] * B[t,v] * pb * mp[v]
            const double* Hs = sys_.b2b2_H_same.data() + static_cast<size_t>(pid) * 64 * nv_sz;
            double e_s = 0.0;
            for (int v = 0; v < nv; ++v) {
                double mv = mp[v];
                double acc_v = 0.0;
                for (int s = 0; s < 8; ++s) {
                    double bs = Bp[s * nv_sz + v];
                    double row_dot = 0.0;
                    for (int t = 0; t < 8; ++t) row_dot += Hs[(s * 8 + t) * nv_sz + v] * Bp[t * nv_sz + v];
                    acc_v += bs * row_dot;
                    // H_same is symmetric in s <-> t
                    gBp[s * nv_sz + v] += 2.0 * pb * mv * row_dot;
                }
                e_s += mv * acc_v;
                gmp[v] += pb * acc_v;
            }

            // Diff virtual: B_hat = B * mp; tmp = H_off_2d @ B_hat
            std::vector<double> Bhat(dim8), tmp(dim8, 0.0);
            for (int s = 0; s < 8; ++s)
                for (int v = 0; v < nv; ++v)
                    Bhat[s * nv_sz + v] = Bp[s * nv_sz + v] * mp[v];
            const double* Ho = b2b2_H_off_2d_.data() + static_cast<size_t>(pid) * dim8 * dim8;
            cblas_dgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(dim8), static_cast<int>(dim8),
                        1.0, Ho, static_cast<int>(dim8), Bhat.data(), 1, 0.0, tmp.data(), 1);
            double e_o = 0.0;
            // H_off_2d is symmetric -> g_Bhat = 2 * pb * tmp
            for (int s = 0; s < 8; ++s) {
                for (int v = 0; v < nv; ++v) {
                    size_t sv = s * nv_sz + v;
                    e_o += Bhat[sv] * tmp[sv];
                    double gbh = 2.0 * pb * tmp[sv];
                    gBp[sv] += gbh * mp[v];
                    gmp[v] += gbh * Bp[sv];
                }
            }
            e_b2_p[pid] = pb * (e_s + e_o);
            g_pb_pair[pid] += (e_s + e_o);
        }
        for (int pid = 0; pid < np_b; ++pid) e_tot += e_b2_p[pid];
    }

    // === 11. Patch A1-3: Class C <-> Class A(O={I, J}) (OpenMP by mode, deterministic reduction!) ===
    if (n_m0 > 0 && !sys_.ca0_c_idx.empty()) {
        const size_t n_ca0 = sys_.ca0_c_idx.size();
        std::vector<double> e_ca0(n_ca0, 0.0), gC_ca0(n_ca0, 0.0);
        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int m0 = 0; m0 < n_m0; ++m0) {
            const auto& ks = ca0_by_m0_[m0];
            if (ks.empty()) continue;
            const double pb = pb0_v[m0];
            const double* Th = T0_hat.data() + m0 * nv2;
            double* gTh = g_T0_hat.data() + m0 * nv2;
            double gpb_loc = 0.0;
            for (int32_t k : ks) {
                int cid = sys_.ca0_c_idx[k];
                double cc = C[cid];
                const double* Hk = sys_.ca0_H.data() + static_cast<size_t>(k) * nv2;
                double dot = 0.0;
                const double w = 2.0 * pb * cc;
                for (size_t i = 0; i < nv2; ++i) {
                    dot += Th[i] * Hk[i];
                    gTh[i] += w * Hk[i];
                }
                e_ca0[k] = 2.0 * pb * cc * dot;
                gpb_loc += 2.0 * cc * dot;
                gC_ca0[k] = 2.0 * pb * dot;
            }
            g_pb0[m0] += gpb_loc;
        }
        for (size_t k = 0; k < n_ca0; ++k) {
            e_tot += e_ca0[k];
            g_C[sys_.ca0_c_idx[k]] += gC_ca0[k];
        }
    }
    if (n_m1 > 0 && !sys_.ca1_c_idx.empty()) {
        const size_t n_ca1 = sys_.ca1_c_idx.size();
        std::vector<double> e_ca1(n_ca1, 0.0), gC_ca1(n_ca1, 0.0);
        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int m1 = 0; m1 < n_m1; ++m1) {
            const auto& ks = ca1_by_m1_[m1];
            if (ks.empty()) continue;
            const double pb = pb1_v[m1];
            const double* Th = T1_hat.data() + m1 * nv2;
            double* gTh = g_T1_hat.data() + m1 * nv2;
            double gpb_loc = 0.0;
            for (int32_t k : ks) {
                int cid = sys_.ca1_c_idx[k];
                double cc = C[cid];
                const double* Hk = sys_.ca1_H.data() + static_cast<size_t>(k) * nv2;
                double dot = 0.0;
                const double w = 2.0 * pb * cc;
                for (size_t i = 0; i < nv2; ++i) {
                    dot += Th[i] * Hk[i];
                    gTh[i] += w * Hk[i];
                }
                e_ca1[k] = 2.0 * pb * cc * dot;
                gpb_loc += 2.0 * cc * dot;
                gC_ca1[k] = 2.0 * pb * dot;
            }
            g_pb1_m[m1] += gpb_loc;
        }
        for (size_t k = 0; k < n_ca1; ++k) {
            e_tot += e_ca1[k];
            g_C[sys_.ca1_c_idx[k]] += gC_ca1[k];
        }
    }

    // === 12. Patch A1-4: B.2a <-> Class A(O={I, J}) ===
    if (has_b2b2_) {
        const size_t dim8 = 8 * nv_sz;
        // 1b sigma=0: 2 * pb0[m] * sum_{s,c,a} B_c[pair,s,c] * T0_hat[m,c,a] * K_1b[s,a]
        for (size_t k = 0; k < sys_.b2aA0_m.size(); ++k) {
            if (n_m0 == 0) break;
            int m0 = sys_.b2aA0_m[k], pid = sys_.b2aA0_pair[k];
            double pb = pb0_v[m0];
            const double* Bp = B_c.data() + pid * dim8;
            const double* Th = T0_hat.data() + m0 * nv2;
            const double* K1 = sys_.b2aA0_1b.data() + k * dim8;
            double* gBp = g_B_c.data() + pid * dim8;
            double* gTh = g_T0_hat.data() + m0 * nv2;

            // tmp[s, c] = sum_a Th[c, a] * K1[s, a]  (8 x nv)
            std::vector<double> tmp(dim8, 0.0);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        8, nv, nv, 1.0, K1, nv, Th, nv, 0.0, tmp.data(), nv);
            double dot = 0.0;
            for (size_t i = 0; i < dim8; ++i) {
                dot += Bp[i] * tmp[i];
                gBp[i] += 2.0 * pb * tmp[i];
            }
            // gTh[c, a] += 2 * pb * sum_s Bp[s, c] * K1[s, a]
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                        nv, nv, 8, 2.0 * pb, Bp, nv, K1, nv, 1.0, gTh, nv);
            e_tot += 2.0 * pb * dot;
            g_pb0[m0] += 2.0 * dot;
        }

        // 1b sigma=1: 2 * pb1[m] * sum_{s,c,a} B_c[pair,s,c] * T1_hat[m,a,c] * K_1b[s,a]
        for (size_t k = 0; k < sys_.b2aA1_m.size(); ++k) {
            if (n_m1 == 0) break;
            int m1 = sys_.b2aA1_m[k], pid = sys_.b2aA1_pair[k];
            double pb = pb1_v[m1];
            const double* Bp = B_c.data() + pid * dim8;
            const double* Th = T1_hat.data() + m1 * nv2;
            const double* K1 = sys_.b2aA1_1b.data() + k * dim8;
            double* gBp = g_B_c.data() + pid * dim8;
            double* gTh = g_T1_hat.data() + m1 * nv2;

            // tmp[s, c] = sum_a K1[s, a] * Th[a, c]  (8 x nv)
            std::vector<double> tmp(dim8, 0.0);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        8, nv, nv, 1.0, K1, nv, Th, nv, 0.0, tmp.data(), nv);
            double dot = 0.0;
            for (size_t i = 0; i < dim8; ++i) {
                dot += Bp[i] * tmp[i];
                gBp[i] += 2.0 * pb * tmp[i];
            }
            // gTh[a, c] += 2 * pb * sum_s K1[s, a] * Bp[s, c]
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                        nv, nv, 8, 2.0 * pb, K1, nv, Bp, nv, 1.0, gTh, nv);
            e_tot += 2.0 * pb * dot;
            g_pb1_m[m1] += 2.0 * dot;
        }

        // 2b scan over ip = 0..n_pair_orbs_scan-1 (O(n_p^2 nv^3) BLAS GEMMs)
        if (has_b2a_2b0_ || has_b2a_2b1_) {
            std::vector<double> eta2(nv), eta_ab(nv2);
            for (int a = 0; a < nv; ++a) {
                eta2[a] = sys_.v_eta[a] * sys_.v_eta[a];
                for (int b = 0; b < nv; ++b) eta_ab[a * nv_sz + b] = sys_.v_eta[a] * sys_.v_eta[b];
            }
            const int n_ip = sys_.n_pair_orbs_scan;
            for (int ip = 0; ip < n_ip; ++ip) {
                const double* eri_ip = sys_.eri_pair_vc3.data() + static_cast<size_t>(ip) * nv3; // (c, a*b)
                const double* Ksh0_ip = sys_.K_sh0.data() + static_cast<size_t>(ip) * nv2;
                const double* Ksh1_ip = sys_.K_sh1.data() + static_cast<size_t>(ip) * nv2;

                auto run_2b_side = [&](
                    bool is_s0, int mk,
                    const int32_t* m_arr, const int32_t* p_arr, const double* w_arr,
                    const std::vector<double>& pb_s, const std::vector<double>& m_s,
                    const std::vector<double>& Th_s, const double* Ksh_ip,
                    std::vector<double>& g_pb_s, std::vector<double>& g_m_s, std::vector<double>& g_Th_s
                ) {
                    if (mk <= 0) return;
                    std::vector<double> b_raw(static_cast<size_t>(mk) * nv_sz, 0.0);
                    std::vector<double> b_hat(static_cast<size_t>(mk) * nv_sz, 0.0);
                    std::vector<double> b_sh(static_cast<size_t>(mk) * nv_sz, 0.0);
                    std::vector<double> T_eta(static_cast<size_t>(mk) * nv2, 0.0);

                    for (int k = 0; k < mk; ++k) {
                        const double* wk = w_arr + static_cast<size_t>(k) * 8;
                        bool any_w = false;
                        for (int s = 0; s < 8; ++s) if (wk[s] != 0.0) { any_w = true; break; }
                        if (!any_w) continue;
                        int m_id = m_arr[k], pid = p_arr[k];
                        const double* Bp = B_c.data() + pid * dim8;
                        double pb = pb_s[m_id];
                        const double* mv = m_s.data() + m_id * nv_sz;
                        const double* Thm = Th_s.data() + m_id * nv2;
                        double* br = b_raw.data() + k * nv_sz;
                        double* bh = b_hat.data() + k * nv_sz;
                        double* bs = b_sh.data() + k * nv_sz;
                        for (int c = 0; c < nv; ++c) {
                            double val = 0.0;
                            for (int s = 0; s < 8; ++s) val += wk[s] * Bp[s * nv_sz + c];
                            br[c] = val;
                            bh[c] = (pb * val) * mv[c] * sys_.v_eta[c];
                            bs[c] = (pb * val) * (1.0 - mv[c] * eta2[c]);
                        }
                        double* Te = T_eta.data() + k * nv2;
                        for (size_t i = 0; i < nv2; ++i) Te[i] = Thm[i] * eta_ab[i];
                    }

                    // H_b (mk x nv^2) = b_hat (mk x nv) @ eri_ip (nv x nv^2)
                    std::vector<double> H_b(static_cast<size_t>(mk) * nv2, 0.0);
                    det_dgemm(CblasNoTrans, CblasNoTrans, mk, static_cast<int>(nv2), nv,
                              1.0, b_hat.data(), nv, eri_ip, static_cast<int>(nv2), 0.0, H_b.data(), static_cast<int>(nv2));

                    // g_b_hat (mk x nv) = 2 * T_eta (mk x nv^2) @ eri_ip^T (nv^2 x nv)
                    std::vector<double> g_b_hat(static_cast<size_t>(mk) * nv_sz, 0.0);
                    det_dgemm(CblasNoTrans, CblasTrans, mk, nv, static_cast<int>(nv2),
                              2.0, T_eta.data(), static_cast<int>(nv2), eri_ip, static_cast<int>(nv2), 0.0, g_b_hat.data(), nv);

                    for (int k = 0; k < mk; ++k) {
                        const double* wk = w_arr + static_cast<size_t>(k) * 8;
                        bool any_w = false;
                        for (int s = 0; s < 8; ++s) if (wk[s] != 0.0) { any_w = true; break; }
                        if (!any_w) continue;
                        int m_id = m_arr[k], pid = p_arr[k];
                        double pb = pb_s[m_id];
                        const double* mv = m_s.data() + m_id * nv_sz;
                        const double* Thm = Th_s.data() + m_id * nv2;
                        const double* br = b_raw.data() + k * nv_sz;
                        const double* bs = b_sh.data() + k * nv_sz;
                        const double* Hbk = H_b.data() + k * nv2;
                        const double* Tek = T_eta.data() + k * nv2;
                        const double* gbh = g_b_hat.data() + k * nv_sz;
                        double* gThm = g_Th_s.data() + m_id * nv2;
                        double* gmv = g_m_s.data() + m_id * nv_sz;
                        double* gBp = g_B_c.data() + pid * dim8;

                        // Main energy & g_Th
                        double e_main_k = 0.0;
                        for (size_t i = 0; i < nv2; ++i) {
                            e_main_k += 2.0 * Tek[i] * Hbk[i];
                            gThm[i] += 2.0 * Hbk[i] * eta_ab[i];
                        }
                        e_tot += e_main_k;

                        // Shared term:
                        // s0: sum_{c, a} bs[c] * Th[c, a] * v_eta[a] * Ksh0[c, a]
                        // s1: sum_{c, a} bs[c] * Th[a, c] * v_eta[a] * Ksh1[c, a]
                        std::vector<double> g_bs(nv, 0.0);
                        for (int c = 0; c < nv; ++c) {
                            double acc_c = 0.0;
                            for (int a = 0; a < nv; ++a) {
                                double tk = is_s0 ? Thm[c * nv_sz + a] : Thm[a * nv_sz + c];
                                double w_ca = sys_.v_eta[a] * Ksh_ip[c * nv_sz + a];
                                acc_c += tk * w_ca;
                                double g_tk = 2.0 * bs[c] * w_ca;
                                if (is_s0) gThm[c * nv_sz + a] += g_tk;
                                else gThm[a * nv_sz + c] += g_tk;
                            }
                            e_tot += 2.0 * bs[c] * acc_c;
                            g_bs[c] = 2.0 * acc_c;
                        }

                        // Backprop g_b_hat and g_bs -> pb, mv, b_raw -> g_B_c
                        for (int c = 0; c < nv; ++c) {
                            double g1 = gbh[c], g2 = g_bs[c];
                            double ec = sys_.v_eta[c];
                            double g_pb_br = g1 * mv[c] * ec + g2 * (1.0 - mv[c] * eta2[c]);
                            g_pb_s[m_id] += g_pb_br * br[c];
                            double g_br = g_pb_br * pb;
                            gmv[c] += (pb * br[c]) * (g1 * ec - g2 * eta2[c]);
                            for (int s = 0; s < 8; ++s) {
                                if (wk[s] != 0.0) gBp[s * nv_sz + c] += g_br * wk[s];
                            }
                        }
                    }
                };

                if (has_b2a_2b0_) {
                    run_2b_side(true, sys_.b2a0_mk,
                                sys_.b2a0_m.data() + ip * sys_.b2a0_mk,
                                sys_.b2a0_pair.data() + ip * sys_.b2a0_mk,
                                sys_.b2a0_w.data() + static_cast<size_t>(ip) * sys_.b2a0_mk * 8,
                                pb0_v, m0_v, T0_hat, Ksh0_ip, g_pb0, g_m0, g_T0_hat);
                }
                if (has_b2a_2b1_) {
                    run_2b_side(false, sys_.b2a1_mk,
                                sys_.b2a1_m.data() + ip * sys_.b2a1_mk,
                                sys_.b2a1_pair.data() + ip * sys_.b2a1_mk,
                                sys_.b2a1_w.data() + static_cast<size_t>(ip) * sys_.b2a1_mk * 8,
                                pb1_v, m1_v, T1_hat, Ksh1_ip, g_pb1_m, g_m1, g_T1_hat);
                }
            }
        }
    }

    // === 13. Round-3 Item 1a: B.2a_S & B.2a_S2 Singlet Rings ===
    if (has_b2s_ring_) {
        const int np = sys_.b2s_ring_np;
        // einsum("jipv,ijk,kipv->", A_b2s, H_ring_3d, A_b2s)
        // Note A_b2s indexed [j, i, p, v] where m_J_r = m1v[n_c + j, v]
        std::vector<double> A(static_cast<size_t>(np) * np * 2 * nv_sz, 0.0);
        std::vector<double> sq(A.size(), 0.0);
        for (int j = 0; j < np; ++j) {
            int gJ = sys_.n_c + j;
            for (int i = 0; i < np; ++i) {
                for (int p = 0; p < 2; ++p) {
                    for (int v = 0; v < nv; ++v) {
                        size_t pos = ((static_cast<size_t>(j) * np + i) * 2 + p) * nv_sz + v;
                        int idx = sys_.b2s_ring_idx[pos];
                        if (idx >= 0) {
                            double arg = std::max(1e-30, P_vac[idx] * m1v[gJ * nv_sz + v]);
                            double s = std::sqrt(arg);
                            sq[pos] = s;
                            A[pos] = s * C[idx];
                        }
                    }
                }
            }
        }
        // For each i: H_i[j, k] is symmetric in (j, k)
        std::vector<double> gA(A.size(), 0.0);
        for (int i = 0; i < np; ++i) {
            for (int j = 0; j < np; ++j) {
                for (int k = 0; k < np; ++k) {
                    double h = sys_.H_ring_3d[(i * np + j) * np + k];
                    if (h == 0.0) continue;
                    size_t base_ji = (static_cast<size_t>(j) * np + i) * 2 * nv_sz;
                    size_t base_ki = (static_cast<size_t>(k) * np + i) * 2 * nv_sz;
                    for (size_t pv = 0; pv < 2 * nv_sz; ++pv) {
                        e_tot += h * A[base_ji + pv] * A[base_ki + pv];
                        gA[base_ji + pv] += h * A[base_ki + pv];
                        gA[base_ki + pv] += h * A[base_ji + pv];
                    }
                }
            }
        }
        for (int j = 0; j < np; ++j) {
            int gJ = sys_.n_c + j;
            for (int i = 0; i < np; ++i) {
                for (int p = 0; p < 2; ++p) {
                    for (int v = 0; v < nv; ++v) {
                        size_t pos = ((static_cast<size_t>(j) * np + i) * 2 + p) * nv_sz + v;
                        int idx = sys_.b2s_ring_idx[pos];
                        if (idx >= 0 && gA[pos] != 0.0) {
                            double ga = gA[pos], s = sq[pos];
                            g_C[idx] += ga * s;
                            if (P_vac[idx] * m1v[gJ * nv_sz + v] > 1e-30) {
                                double g_arg = ga * C[idx] * (0.5 / s);
                                g_P_vac[idx] += g_arg * m1v[gJ * nv_sz + v];
                                g_m1v[gJ * nv_sz + v] += g_arg * P_vac[idx];
                            }
                        }
                    }
                }
            }
        }
    }

    if (has_b2s2_ring_) {
        const int np = sys_.b2s2_ring_np;
        const size_t stride_j = static_cast<size_t>(np) * 2 * nv_sz;
        std::vector<double> A(static_cast<size_t>(np) * stride_j, 0.0);
        std::vector<double> sq(A.size(), 0.0);
        for (int j = 0; j < np; ++j) {
            int gJ = sys_.n_c + j;
            for (int i = 0; i < np; ++i) {
                for (int p = 0; p < 2; ++p) {
                    for (int v = 0; v < nv; ++v) {
                        size_t pos = ((static_cast<size_t>(j) * np + i) * 2 + p) * nv_sz + v;
                        int idx = sys_.b2s2_ring_idx[pos];
                        if (idx >= 0) {
                            double arg = std::max(1e-30, P_vac[idx] * m1v[gJ * nv_sz + v]);
                            double s = std::sqrt(arg);
                            sq[pos] = s;
                            A[pos] = s * C[idx];
                        }
                    }
                }
            }
        }
        std::vector<double> Z(A.size(), 0.0);
        det_dgemm(CblasNoTrans, CblasNoTrans, np, static_cast<int>(stride_j), np,
                  1.0, sys_.H_ring_s2_2d.data(), np, A.data(), static_cast<int>(stride_j),
                  0.0, Z.data(), static_cast<int>(stride_j));
        for (size_t pos = 0; pos < A.size(); ++pos) e_tot += A[pos] * Z[pos];
        for (int j = 0; j < np; ++j) {
            int gJ = sys_.n_c + j;
            for (int i = 0; i < np; ++i) {
                for (int p = 0; p < 2; ++p) {
                    for (int v = 0; v < nv; ++v) {
                        size_t pos = ((static_cast<size_t>(j) * np + i) * 2 + p) * nv_sz + v;
                        int idx = sys_.b2s2_ring_idx[pos];
                        if (idx >= 0) {
                            double ga = 2.0 * Z[pos], s = sq[pos];
                            g_C[idx] += ga * s;
                            if (P_vac[idx] * m1v[gJ * nv_sz + v] > 1e-30) {
                                double g_arg = ga * C[idx] * (0.5 / s);
                                g_P_vac[idx] += g_arg * m1v[gJ * nv_sz + v];
                                g_m1v[gJ * nv_sz + v] += g_arg * P_vac[idx];
                            }
                        }
                    }
                }
            }
        }
    }

    // === 14. Round-3 Item 1b: Intra-O B.2a Sector-2 (S2/T2) ===
    if (has_b2s2_dir_) {
        const int ns2 = sys_.n_b2s2_dir;
        const size_t dim4 = 4 * nv_sz;
        for (int pid = 0; pid < ns2; ++pid) {
            int oI = sys_.b2s2_dir_oI[pid], oJ = sys_.b2s2_dir_oJ[pid];
            double pb = pb2[oI * no_sz + oJ];
            std::vector<double> mp(nv), Bp(dim4, 0.0), gBp(dim4, 0.0), gmp(nv, 0.0);
            for (int v = 0; v < nv; ++v) mp[v] = mv2[v * no2 + oI * no_sz + oJ];
            for (size_t sv = 0; sv < dim4; ++sv) {
                int idx = sys_.b2s2_dir_idx[pid * dim4 + sv];
                if (idx >= 0) Bp[sv] = C[idx];
            }

            const double* Hs = sys_.b2s2_H_same.data() + static_cast<size_t>(pid) * 16 * nv_sz;
            double e_s = 0.0;
            for (int v = 0; v < nv; ++v) {
                double mv = mp[v], acc_v = 0.0;
                for (int s = 0; s < 4; ++s) {
                    double row_dot = 0.0;
                    for (int t = 0; t < 4; ++t) row_dot += Hs[(s * 4 + t) * nv_sz + v] * Bp[t * nv_sz + v];
                    acc_v += Bp[s * nv_sz + v] * row_dot;
                    gBp[s * nv_sz + v] += 2.0 * pb * mv * row_dot;
                }
                e_s += mv * acc_v;
                gmp[v] += pb * acc_v;
            }

            std::vector<double> Bhat(dim4), tmp(dim4, 0.0);
            for (int s = 0; s < 4; ++s)
                for (int v = 0; v < nv; ++v)
                    Bhat[s * nv_sz + v] = Bp[s * nv_sz + v] * mp[v];
            const double* Ho = b2s2_H_off_2d_.data() + static_cast<size_t>(pid) * dim4 * dim4;
            cblas_dgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(dim4), static_cast<int>(dim4),
                        1.0, Ho, static_cast<int>(dim4), Bhat.data(), 1, 0.0, tmp.data(), 1);
            double e_o = 0.0;
            for (int s = 0; s < 4; ++s) {
                for (int v = 0; v < nv; ++v) {
                    size_t sv = s * nv_sz + v;
                    e_o += Bhat[sv] * tmp[sv];
                    double gbh = 2.0 * pb * tmp[sv];
                    gBp[sv] += gbh * mp[v];
                    gmp[v] += gbh * Bp[sv];
                }
            }
            e_tot += pb * (e_s + e_o);
            g_pb2[oI * no_sz + oJ] += (e_s + e_o);
            for (int v = 0; v < nv; ++v) g_mv2[v * no2 + oI * no_sz + oJ] += gmp[v];
            for (size_t sv = 0; sv < dim4; ++sv) {
                int idx = sys_.b2s2_dir_idx[pid * dim4 + sv];
                if (idx >= 0) g_C[idx] += gBp[sv];
            }
        }
    }

    // === 14b. Round-3 Item 1c: 3-Pair B.2a(I, J) <-> B.2a(I, K) (OpenMP parallel, deterministic reduction!) ===
    auto run_b23p_block = [&](
        int nt, int nslot,
        const std::vector<int32_t>& idxL, const std::vector<int32_t>& idxR,
        const std::vector<int32_t>& gJ_v, const std::vector<int32_t>& gK_v,
        const std::vector<double>& Hs_all, const std::vector<double>& Ho_all
    ) {
        if (nt <= 0) return;
        const size_t dim = static_cast<size_t>(nslot) * nv_sz;
        const size_t ns2 = static_cast<size_t>(nslot) * nslot;

        std::vector<double> e_t(nt, 0.0);
        std::vector<double> gCL_all(static_cast<size_t>(nt) * dim, 0.0);
        std::vector<double> gCR_all(static_cast<size_t>(nt) * dim, 0.0);
        std::vector<double> gPvL_all(static_cast<size_t>(nt) * dim, 0.0);
        std::vector<double> gPvR_all(static_cast<size_t>(nt) * dim, 0.0);
        std::vector<double> gmK_all(static_cast<size_t>(nt) * nv_sz, 0.0);
        std::vector<double> gmJ_all(static_cast<size_t>(nt) * nv_sz, 0.0);
        std::vector<double> gpbK_t(nt, 0.0);
        std::vector<double> gpbJ_t(nt, 0.0);

        force_single_thread_blas();
        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int t = 0; t < nt; ++t) {
            int gJ = gJ_v[t], gK = gK_v[t];
            const int32_t* Lidx = idxL.data() + static_cast<size_t>(t) * dim;
            const int32_t* Ridx = idxR.data() + static_cast<size_t>(t) * dim;
            const double* Hs = Hs_all.data() + static_cast<size_t>(t) * ns2 * nv_sz;
            const double* Ho = Ho_all.data() + static_cast<size_t>(t) * dim * dim;

            std::vector<double> aLs(dim, 0.0), aRs(dim, 0.0), sqLs(dim, 0.0), sqRs(dim, 0.0);
            std::vector<double> aLo(dim, 0.0), aRo(dim, 0.0), sqLo(dim, 0.0), sqRo(dim, 0.0);
            double pbJ = pb1[gJ], pbK = pb1[gK];

            for (int s = 0; s < nslot; ++s) {
                for (int v = 0; v < nv; ++v) {
                    size_t sv = s * nv_sz + v;
                    int iL = Lidx[sv], iR = Ridx[sv];
                    if (iL >= 0) {
                        double s_s = std::sqrt(std::max(1e-30, P_vac[iL] * m1v[gK * nv_sz + v]));
                        double s_o = std::sqrt(std::max(1e-30, P_vac[iL] * pbK));
                        sqLs[sv] = s_s; aLs[sv] = s_s * C[iL];
                        sqLo[sv] = s_o; aLo[sv] = s_o * C[iL];
                    }
                    if (iR >= 0) {
                        double s_s = std::sqrt(std::max(1e-30, P_vac[iR] * m1v[gJ * nv_sz + v]));
                        double s_o = std::sqrt(std::max(1e-30, P_vac[iR] * pbJ));
                        sqRs[sv] = s_s; aRs[sv] = s_s * C[iR];
                        sqRo[sv] = s_o; aRo[sv] = s_o * C[iR];
                    }
                }
            }

            double e_loc = 0.0;
            std::vector<double> gaLs(dim, 0.0), gaRs(dim, 0.0);
            for (int s = 0; s < nslot; ++s) {
                for (int u = 0; u < nslot; ++u) {
                    const double* hsu = Hs + (s * nslot + u) * nv_sz;
                    for (int v = 0; v < nv; ++v) {
                        double h = hsu[v];
                        if (h == 0.0) continue;
                        size_t sv = s * nv_sz + v, uv = u * nv_sz + v;
                        e_loc += 2.0 * aLs[sv] * h * aRs[uv];
                        gaLs[sv] += 2.0 * h * aRs[uv];
                        gaRs[uv] += 2.0 * h * aLs[sv];
                    }
                }
            }

            std::vector<double> tmp_R(dim, 0.0), tmp_L(dim, 0.0);
            cblas_dgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(dim), static_cast<int>(dim),
                        1.0, Ho, static_cast<int>(dim), aRo.data(), 1, 0.0, tmp_R.data(), 1);
            cblas_dgemv(CblasRowMajor, CblasTrans, static_cast<int>(dim), static_cast<int>(dim),
                        1.0, Ho, static_cast<int>(dim), aLo.data(), 1, 0.0, tmp_L.data(), 1);
            for (size_t i = 0; i < dim; ++i) e_loc += 2.0 * aLo[i] * tmp_R[i];
            e_t[t] = e_loc;

            double* gCL = gCL_all.data() + static_cast<size_t>(t) * dim;
            double* gCR = gCR_all.data() + static_cast<size_t>(t) * dim;
            double* gPvL = gPvL_all.data() + static_cast<size_t>(t) * dim;
            double* gPvR = gPvR_all.data() + static_cast<size_t>(t) * dim;
            double* gmK = gmK_all.data() + static_cast<size_t>(t) * nv_sz;
            double* gmJ = gmJ_all.data() + static_cast<size_t>(t) * nv_sz;
            double gpK = 0.0, gpJ = 0.0;

            for (int s = 0; s < nslot; ++s) {
                for (int v = 0; v < nv; ++v) {
                    size_t sv = s * nv_sz + v;
                    int iL = Lidx[sv], iR = Ridx[sv];
                    if (iL >= 0) {
                        double gs = gaLs[sv], go = 2.0 * tmp_R[sv];
                        gCL[sv] = gs * sqLs[sv] + go * sqLo[sv];
                        double gpv = 0.0;
                        if (P_vac[iL] * m1v[gK * nv_sz + v] > 1e-30) {
                            double garg = gs * C[iL] * (0.5 / sqLs[sv]);
                            gpv += garg * m1v[gK * nv_sz + v];
                            gmK[v] += garg * P_vac[iL];
                        }
                        if (P_vac[iL] * pbK > 1e-30) {
                            double garg = go * C[iL] * (0.5 / sqLo[sv]);
                            gpv += garg * pbK;
                            gpK += garg * P_vac[iL];
                        }
                        gPvL[sv] = gpv;
                    }
                    if (iR >= 0) {
                        double gs = gaRs[sv], go = 2.0 * tmp_L[sv];
                        gCR[sv] = gs * sqRs[sv] + go * sqRo[sv];
                        double gpv = 0.0;
                        if (P_vac[iR] * m1v[gJ * nv_sz + v] > 1e-30) {
                            double garg = gs * C[iR] * (0.5 / sqRs[sv]);
                            gpv += garg * m1v[gJ * nv_sz + v];
                            gmJ[v] += garg * P_vac[iR];
                        }
                        if (P_vac[iR] * pbJ > 1e-30) {
                            double garg = go * C[iR] * (0.5 / sqRo[sv]);
                            gpv += garg * pbJ;
                            gpJ += garg * P_vac[iR];
                        }
                        gPvR[sv] = gpv;
                    }
                }
            }
            gpbK_t[t] = gpK;
            gpbJ_t[t] = gpJ;
        }

        // Deterministic ascending scatter
        for (int t = 0; t < nt; ++t) {
            e_tot += e_t[t];
            int gJ = gJ_v[t], gK = gK_v[t];
            g_pb1[gK] += gpbK_t[t];
            g_pb1[gJ] += gpbJ_t[t];
            const double* gmK = gmK_all.data() + static_cast<size_t>(t) * nv_sz;
            const double* gmJ = gmJ_all.data() + static_cast<size_t>(t) * nv_sz;
            for (int v = 0; v < nv; ++v) {
                g_m1v[gK * nv_sz + v] += gmK[v];
                g_m1v[gJ * nv_sz + v] += gmJ[v];
            }
            const int32_t* Lidx = idxL.data() + static_cast<size_t>(t) * dim;
            const int32_t* Ridx = idxR.data() + static_cast<size_t>(t) * dim;
            const double* gCL = gCL_all.data() + static_cast<size_t>(t) * dim;
            const double* gCR = gCR_all.data() + static_cast<size_t>(t) * dim;
            const double* gPvL = gPvL_all.data() + static_cast<size_t>(t) * dim;
            const double* gPvR = gPvR_all.data() + static_cast<size_t>(t) * dim;
            for (size_t sv = 0; sv < dim; ++sv) {
                int iL = Lidx[sv], iR = Ridx[sv];
                if (iL >= 0) { g_C[iL] += gCL[sv]; g_P_vac[iL] += gPvL[sv]; }
                if (iR >= 0) { g_C[iR] += gCR[sv]; g_P_vac[iR] += gPvR[sv]; }
            }
        }
    };

    if (has_b23p_) {
        run_b23p_block(sys_.n_b23p, 4, sys_.b23p_idxL, sys_.b23p_idxR,
                       sys_.b23p_gJ, sys_.b23p_gK, sys_.b23p_H_same, sys_.b23p_H_off);
    }
    if (has_b2s23p_) {
        run_b23p_block(sys_.n_b2s23p, 2, sys_.b2s23p_idxL, sys_.b2s23p_idxR,
                       sys_.b2s23p_gJ, sys_.b2s23p_gK, sys_.b2s23p_H_same, sys_.b2s23p_H_off);
    }

    // === 15. Round-3 Unified Matrix-Free 1-virt <-> Class A ===
    if (has_r3_1v_) {
        const int nch = sys_.n_r3_ch;
        std::vector<double> C_r3(static_cast<size_t>(nch) * nv_sz, 0.0);
        std::vector<double> g_C_r3(static_cast<size_t>(nch) * nv_sz, 0.0);
        for (size_t i = 0; i < C_r3.size(); ++i) {
            int idx = sys_.r3_1v_idx[i];
            if (idx >= 0) C_r3[i] = C[idx] * sys_.r3_1v_wt[i];
        }

        // 1b grouped OpenMP + BLAS GEMM for sigma=0 and sigma=1 (20-50x faster, 0.00e+00 deterministic!)
        auto run_r3_1b_grouped = [&](
            bool is_s0,
            const std::vector<R3ModeGroup>& groups,
            const std::vector<int32_t>& ch_arr,
            const std::vector<double>& K_arr,
            const std::vector<double>& T_mat,
            std::vector<double>& g_T_mat
        ) {
            const int ng = static_cast<int>(groups.size());
            if (ng == 0) return;
            std::vector<double> e_g(ng, 0.0), gpb_g(ng, 0.0);
            std::vector<std::vector<double>> gTm_all(ng), gmv_all(ng), gck_all(ng);

            force_single_thread_blas();
            #pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
            for (int g = 0; g < ng; ++g) {
                const auto& grp = groups[g];
                const int m_id = grp.m;
                const int fp = grp.fp;
                const int nk = static_cast<int>(grp.k_list.size());
                const double pb = p_bar_fp[fp];
                const double* mv = m_v_fp.data() + fp * nv_sz;
                const double* Tm = T_mat.data() + m_id * nv2;

                // T_gam[c, a] = T0[m, c, a]*gam(c,a) (s0) or T1[m, a, c]*mv[a]*mv[c] (s1)
                std::vector<double> T_gam(nv2);
                for (int c = 0; c < nv; ++c) {
                    const double mc = mv[c];
                    for (int a = 0; a < nv; ++a) {
                        if (is_s0) {
                            const double gam = (c == a) ? mc : (mc * mv[a]);
                            T_gam[c * nv_sz + a] = Tm[c * nv_sz + a] * gam;
                        } else {
                            T_gam[c * nv_sz + a] = Tm[a * nv_sz + c] * (mv[a] * mc);
                        }
                    }
                }

                // Pack C_sub (nk x nv) and K_sub (nk x nv)
                std::vector<double> C_sub(static_cast<size_t>(nk) * nv_sz);
                std::vector<double> K_sub(static_cast<size_t>(nk) * nv_sz);
                for (int j = 0; j < nk; ++j) {
                    const int32_t k = grp.k_list[j];
                    const int ch = ch_arr[k];
                    std::memcpy(C_sub.data() + static_cast<size_t>(j) * nv_sz,
                                C_r3.data() + ch * nv_sz, nv_sz * sizeof(double));
                    std::memcpy(K_sub.data() + static_cast<size_t>(j) * nv_sz,
                                K_arr.data() + static_cast<size_t>(k) * nv_sz, nv_sz * sizeof(double));
                }

                // R_sub (nk x nv) = K_sub (nk x nv) @ T_gam^T (nv x nv)
                std::vector<double> R_sub(static_cast<size_t>(nk) * nv_sz, 0.0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            nk, nv, nv, 1.0, K_sub.data(), nv, T_gam.data(), nv, 0.0, R_sub.data(), nv);

                double acc = 0.0;
                gck_all[g].resize(static_cast<size_t>(nk) * nv_sz);
                for (size_t i = 0; i < R_sub.size(); ++i) {
                    acc += C_sub[i] * R_sub[i];
                    gck_all[g][i] = 2.0 * pb * R_sub[i];
                }
                e_g[g] = 2.0 * pb * acc;
                gpb_g[g] = 2.0 * acc;

                // g_T_gam (nv x nv) = (2*pb) * C_sub^T (nv x nk) @ K_sub (nk x nv)
                std::vector<double> g_T_gam(nv2, 0.0);
                cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                            nv, nv, nk, 2.0 * pb, C_sub.data(), nv, K_sub.data(), nv, 0.0, g_T_gam.data(), nv);

                gTm_all[g].assign(nv2, 0.0);
                gmv_all[g].assign(nv_sz, 0.0);
                double* gTm = gTm_all[g].data();
                double* gmv = gmv_all[g].data();
                for (int c = 0; c < nv; ++c) {
                    const double mc = mv[c];
                    for (int a = 0; a < nv; ++a) {
                        const double w = g_T_gam[c * nv_sz + a];
                        if (is_s0) {
                            const double t = Tm[c * nv_sz + a];
                            const double gam = (c == a) ? mc : (mc * mv[a]);
                            gTm[c * nv_sz + a] = w * gam;
                            if (c == a) gmv[c] += w * t;
                            else { gmv[c] += w * t * mv[a]; gmv[a] += w * t * mc; }
                        } else {
                            const double t = Tm[a * nv_sz + c];
                            gTm[a * nv_sz + c] = w * (mv[a] * mc);
                            gmv[a] += w * t * mc;
                            gmv[c] += w * t * mv[a];
                        }
                    }
                }
            }

            // Deterministic ascending accumulation
            for (int g = 0; g < ng; ++g) {
                const auto& grp = groups[g];
                const int m_id = grp.m;
                const int fp = grp.fp;
                const int nk = static_cast<int>(grp.k_list.size());
                e_tot += e_g[g];
                g_p_bar_fp[fp] += gpb_g[g];
                double* gTm = g_T_mat.data() + m_id * nv2;
                for (size_t i = 0; i < nv2; ++i) gTm[i] += gTm_all[g][i];
                double* gmv = g_m_v_fp.data() + fp * nv_sz;
                for (int a = 0; a < nv; ++a) gmv[a] += gmv_all[g][a];
                for (int j = 0; j < nk; ++j) {
                    const int ch = ch_arr[grp.k_list[j]];
                    double* gck = g_C_r3.data() + ch * nv_sz;
                    const double* src = gck_all[g].data() + static_cast<size_t>(j) * nv_sz;
                    for (int c = 0; c < nv; ++c) gck[c] += src[c];
                }
            }
        };

        if (n_m0 > 0) run_r3_1b_grouped(true, r3_1b0_groups_, sys_.r3_1b0_ch, sys_.r3_1b0_K, T0, g_T0);
        if (n_m1 > 0) run_r3_1b_grouped(false, r3_1b1_groups_, sys_.r3_1b1_ch, sys_.r3_1b1_K, T1, g_T1);

        // 2b scan over ix = 0..n_r3_scan_x-1
        if (has_r3_2b0_ || has_r3_2b1_) {
            std::vector<double> eta2(nv), eta_ab(nv2);
            for (int a = 0; a < nv; ++a) {
                eta2[a] = sys_.v_eta[a] * sys_.v_eta[a];
                for (int b = 0; b < nv; ++b) eta_ab[a * nv_sz + b] = sys_.v_eta[a] * sys_.v_eta[b];
            }
            for (int ix = 0; ix < sys_.n_r3_scan_x; ++ix) {
                const double* eri_ix = sys_.eri_r3_vc3.data() + static_cast<size_t>(ix) * nv3;
                const double* Ksh0_ix = sys_.K_r3_sh0.data() + static_cast<size_t>(ix) * nv2;
                const double* Ksh1_ix = sys_.K_r3_sh1.data() + static_cast<size_t>(ix) * nv2;

                auto run_r3_2b = [&](
                    bool is_s0, int mk,
                    const int32_t* m_arr, const int32_t* ch_arr, const double* w_arr,
                    const std::vector<double>& pb_s, const std::vector<double>& m_s,
                    const std::vector<double>& Th_s, const double* Ksh_ix,
                    std::vector<double>& g_pb_s, std::vector<double>& g_m_s, std::vector<double>& g_Th_s
                ) {
                    if (mk <= 0) return;
                    std::vector<double> b_raw(static_cast<size_t>(mk) * nv_sz, 0.0);
                    std::vector<double> b_hat(static_cast<size_t>(mk) * nv_sz, 0.0);
                    std::vector<double> b_sh(static_cast<size_t>(mk) * nv_sz, 0.0);
                    std::vector<double> T_eta(static_cast<size_t>(mk) * nv2, 0.0);

                    for (int k = 0; k < mk; ++k) {
                        double wk = w_arr[k];
                        if (wk == 0.0) continue;
                        int m_id = m_arr[k], ch = ch_arr[k];
                        const double* ck = C_r3.data() + ch * nv_sz;
                        double pb = pb_s[m_id];
                        const double* mv = m_s.data() + m_id * nv_sz;
                        const double* Thm = Th_s.data() + m_id * nv2;
                        double* br = b_raw.data() + k * nv_sz;
                        double* bh = b_hat.data() + k * nv_sz;
                        double* bs = b_sh.data() + k * nv_sz;
                        for (int c = 0; c < nv; ++c) {
                            double val = wk * ck[c];
                            br[c] = val;
                            bh[c] = (pb * val) * mv[c] * sys_.v_eta[c];
                            bs[c] = (pb * val) * (1.0 - mv[c] * eta2[c]);
                        }
                        double* Te = T_eta.data() + k * nv2;
                        for (size_t i = 0; i < nv2; ++i) Te[i] = Thm[i] * eta_ab[i];
                    }

                    std::vector<double> H_b(static_cast<size_t>(mk) * nv2, 0.0);
                    det_dgemm(CblasNoTrans, CblasNoTrans, mk, static_cast<int>(nv2), nv,
                              1.0, b_hat.data(), nv, eri_ix, static_cast<int>(nv2), 0.0, H_b.data(), static_cast<int>(nv2));
                    std::vector<double> g_b_hat(static_cast<size_t>(mk) * nv_sz, 0.0);
                    det_dgemm(CblasNoTrans, CblasTrans, mk, nv, static_cast<int>(nv2),
                              2.0, T_eta.data(), static_cast<int>(nv2), eri_ix, static_cast<int>(nv2), 0.0, g_b_hat.data(), nv);

                    for (int k = 0; k < mk; ++k) {
                        double wk = w_arr[k];
                        if (wk == 0.0) continue;
                        int m_id = m_arr[k], ch = ch_arr[k];
                        double pb = pb_s[m_id];
                        const double* mv = m_s.data() + m_id * nv_sz;
                        const double* Thm = Th_s.data() + m_id * nv2;
                        const double* br = b_raw.data() + k * nv_sz;
                        const double* bs = b_sh.data() + k * nv_sz;
                        const double* Hbk = H_b.data() + k * nv2;
                        const double* Tek = T_eta.data() + k * nv2;
                        const double* gbh = g_b_hat.data() + k * nv_sz;
                        double* gThm = g_Th_s.data() + m_id * nv2;
                        double* gmv = g_m_s.data() + m_id * nv_sz;
                        double* gck = g_C_r3.data() + ch * nv_sz;

                        for (size_t i = 0; i < nv2; ++i) {
                            e_tot += 2.0 * Tek[i] * Hbk[i];
                            gThm[i] += 2.0 * Hbk[i] * eta_ab[i];
                        }

                        std::vector<double> g_bs(nv, 0.0);
                        for (int c = 0; c < nv; ++c) {
                            double acc_c = 0.0;
                            for (int a = 0; a < nv; ++a) {
                                double tk = is_s0 ? Thm[c * nv_sz + a] : Thm[a * nv_sz + c];
                                double w_ca = sys_.v_eta[a] * Ksh_ix[c * nv_sz + a];
                                acc_c += tk * w_ca;
                                double g_tk = 2.0 * bs[c] * w_ca;
                                if (is_s0) gThm[c * nv_sz + a] += g_tk;
                                else gThm[a * nv_sz + c] += g_tk;
                            }
                            e_tot += 2.0 * bs[c] * acc_c;
                            g_bs[c] = 2.0 * acc_c;
                        }

                        for (int c = 0; c < nv; ++c) {
                            double g1 = gbh[c], g2 = g_bs[c];
                            double ec = sys_.v_eta[c];
                            double g_pb_br = g1 * mv[c] * ec + g2 * (1.0 - mv[c] * eta2[c]);
                            g_pb_s[m_id] += g_pb_br * br[c];
                            gck[c] += (g_pb_br * pb) * wk;
                            gmv[c] += (pb * br[c]) * (g1 * ec - g2 * eta2[c]);
                        }
                    }
                };

                if (has_r3_2b0_) {
                    run_r3_2b(true, sys_.r3_2b0_mk,
                              sys_.r3_2b0_m.data() + ix * sys_.r3_2b0_mk,
                              sys_.r3_2b0_ch.data() + ix * sys_.r3_2b0_mk,
                              sys_.r3_2b0_w.data() + ix * sys_.r3_2b0_mk,
                              pb0_v, m0_v, T0_hat, Ksh0_ix, g_pb0, g_m0, g_T0_hat);
                }
                if (has_r3_2b1_) {
                    run_r3_2b(false, sys_.r3_2b1_mk,
                              sys_.r3_2b1_m.data() + ix * sys_.r3_2b1_mk,
                              sys_.r3_2b1_ch.data() + ix * sys_.r3_2b1_mk,
                              sys_.r3_2b1_w.data() + ix * sys_.r3_2b1_mk,
                              pb1_v, m1_v, T1_hat, Ksh1_ix, g_pb1_m, g_m1, g_T1_hat);
                }
            }
        }

        // Flush g_C_r3 -> g_C
        for (size_t i = 0; i < g_C_r3.size(); ++i) {
            int idx = sys_.r3_1v_idx[i];
            if (idx >= 0) g_C[idx] += g_C_r3[i] * sys_.r3_1v_wt[i];
        }
    }

    // === 16. Round-3 Item 3: a1b2, io0, io1 ===
    if (!sys_.a1b2_m0.empty() && has_b2b2_ && n_m0 > 0) {
        const size_t dim8 = 8 * nv_sz;
        for (size_t k = 0; k < sys_.a1b2_m0.size(); ++k) {
            int m0 = sys_.a1b2_m0[k], pid = sys_.a1b2_pair[k];
            double pb = pb_pair[pid];
            const double* mv = m_pair.data() + pid * nv_sz;
            const double* Tm = T0.data() + m0 * nv2;
            const double* Bp = B_c.data() + pid * dim8;
            const double* Kk = sys_.a1b2_K.data() + k * dim8;
            double* gTm = g_T0.data() + m0 * nv2;
            double* gBp = g_B_c.data() + pid * dim8;
            double* gmv = g_m_pair.data() + pid * nv_sz;

            // T0_p[c, a] = T0[m0, c, a] * gam_p[c, a]
            std::vector<double> Tp(nv2), gTp(nv2, 0.0), tmp(dim8, 0.0);
            for (int c = 0; c < nv; ++c) {
                double mc = mv[c];
                for (int a = 0; a < nv; ++a) {
                    Tp[c * nv_sz + a] = Tm[c * nv_sz + a] * ((c == a) ? mc : (mc * mv[a]));
                }
            }
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        8, nv, nv, 1.0, Kk, nv, Tp.data(), nv, 0.0, tmp.data(), nv);
            double dot = 0.0;
            for (size_t i = 0; i < dim8; ++i) {
                dot += Bp[i] * tmp[i];
                gBp[i] += 2.0 * pb * tmp[i];
            }
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                        nv, nv, 8, 2.0 * pb, Bp, nv, Kk, nv, 0.0, gTp.data(), nv);
            for (int c = 0; c < nv; ++c) {
                double mc = mv[c];
                for (int a = 0; a < nv; ++a) {
                    double gt = gTp[c * nv_sz + a];
                    double t = Tm[c * nv_sz + a];
                    if (c == a) {
                        gTm[c * nv_sz + a] += gt * mc;
                        gmv[c] += gt * t;
                    } else {
                        gTm[c * nv_sz + a] += gt * mc * mv[a];
                        gmv[c] += gt * t * mv[a];
                        gmv[a] += gt * t * mc;
                    }
                }
            }
            e_tot += 2.0 * pb * dot;
            g_pb_pair[pid] += 2.0 * dot;
        }
    }

    // Flush g_B_c, g_pb_pair, g_m_pair now that all B_c consumers are finished!
    if (has_b2b2_) {
        const size_t dim8 = 8 * nv_sz;
        for (int pid = 0; pid < sys_.n_pair_pp; ++pid) {
            int oI = sys_.b2b2_oI[pid], oJ = sys_.b2b2_oJ[pid];
            g_pb2[oI * no_sz + oJ] += g_pb_pair[pid];
            for (int v = 0; v < nv; ++v) g_mv2[v * no2 + oI * no_sz + oJ] += g_m_pair[pid * nv_sz + v];
            for (size_t sv = 0; sv < dim8; ++sv) {
                int idx = sys_.b2b2_idx[pid * dim8 + sv];
                if (idx >= 0) g_C[idx] += g_B_c[pid * dim8 + sv];
            }
        }
    }

    // io0: T1_io0 = T0[m1] * gam0[m2], R_hat = T0_hat[m2], m = m0[m2], pb = pb0[m2]
    const int n_io0 = static_cast<int>(sys_.io0_m1.size());
    if (n_io0 > 0 && n_m0 > 0 && nv > 0) {
        std::vector<double> e_k(n_io0, 0.0), gpb_k(n_io0, 0.0);
        std::vector<double> gm_k(static_cast<size_t>(n_io0) * nv_sz, 0.0);
        std::vector<double> gLh_k(static_cast<size_t>(n_io0) * nv2, 0.0);
        std::vector<double> gRh_k(static_cast<size_t>(n_io0) * nv2, 0.0);
        std::vector<double> gLm_k(static_cast<size_t>(n_io0) * nv2, 0.0);
        std::vector<double> gRm_k(static_cast<size_t>(n_io0) * nv2, 0.0);

        force_single_thread_blas();
        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int k = 0; k < n_io0; ++k) {
            int m1 = sys_.io0_m1[k], m2 = sys_.io0_m2[k];
            const double* mm = m0_v.data() + m2 * nv_sz;
            const double* T1m = T0.data() + m1 * nv2;
            std::vector<double> Lh(nv2);
            for (int a = 0; a < nv; ++a)
                for (int b = 0; b < nv; ++b)
                    Lh[a * nv_sz + b] = T1m[a * nv_sz + b] * ((a == b) ? mm[a] : (mm[a] * mm[b]));
            double gp = 0.0;
            e_k[k] = ovov_pair_val_and_grad(
                nv, 4.0, pb0_v[m2], mm,
                sys_.io0_M.data() + static_cast<size_t>(k) * nv2,
                T1m, T0.data() + m2 * nv2,
                Lh.data(), T0_hat.data() + m2 * nv2,
                false, gp,
                gLh_k.data() + static_cast<size_t>(k) * nv2,
                gRh_k.data() + static_cast<size_t>(k) * nv2,
                gLm_k.data() + static_cast<size_t>(k) * nv2,
                gRm_k.data() + static_cast<size_t>(k) * nv2,
                gm_k.data() + static_cast<size_t>(k) * nv_sz
            );
            gpb_k[k] = gp;
        }
        for (int k = 0; k < n_io0; ++k) {
            int m1 = sys_.io0_m1[k], m2 = sys_.io0_m2[k];
            e_tot += e_k[k];
            g_pb0[m2] += gpb_k[k];
            const double* mm = m0_v.data() + m2 * nv_sz;
            const double* T1m = T0.data() + m1 * nv2;
            double* gmm = g_m0.data() + m2 * nv_sz;
            double* gT1p = g_T0.data() + m1 * nv2;
            double* gT2p = g_T0.data() + m2 * nv2;
            double* gTh2 = g_T0_hat.data() + m2 * nv2;
            const double* glh = gLh_k.data() + static_cast<size_t>(k) * nv2;
            const double* grh = gRh_k.data() + static_cast<size_t>(k) * nv2;
            const double* glm = gLm_k.data() + static_cast<size_t>(k) * nv2;
            const double* grm = gRm_k.data() + static_cast<size_t>(k) * nv2;
            for (int a = 0; a < nv; ++a) gmm[a] += gm_k[static_cast<size_t>(k) * nv_sz + a];
            for (int a = 0; a < nv; ++a) {
                for (int b = 0; b < nv; ++b) {
                    size_t idx = a * nv_sz + b;
                    gT2p[idx] += grm[idx];
                    gTh2[idx] += grh[idx];
                    double g = glh[idx];
                    if (a == b) {
                        gT1p[idx] += glm[idx] + g * mm[a];
                        gmm[a] += g * T1m[idx];
                    } else {
                        gT1p[idx] += glm[idx] + g * mm[a] * mm[b];
                        gmm[a] += g * T1m[idx] * mm[b];
                        gmm[b] += g * T1m[idx] * mm[a];
                    }
                }
            }
        }
    }

    // io1: L_io1 = T0[m0] * gam_io1_0(m1[m1_id]), R_io1 = T1_hat[m1_id], pb = pb1[m1_id]
    const int n_io1 = static_cast<int>(sys_.io1_m0.size());
    if (n_io1 > 0 && n_m0 > 0 && n_m1 > 0 && nv > 0) {
        std::vector<double> e_k(n_io1, 0.0), gpb_k(n_io1, 0.0);
        std::vector<double> gm_k(static_cast<size_t>(n_io1) * nv_sz, 0.0);
        std::vector<double> gLh_k(static_cast<size_t>(n_io1) * nv2, 0.0);
        std::vector<double> gRh_k(static_cast<size_t>(n_io1) * nv2, 0.0);
        std::vector<double> gLm_k(static_cast<size_t>(n_io1) * nv2, 0.0);
        std::vector<double> gRm_k(static_cast<size_t>(n_io1) * nv2, 0.0);

        force_single_thread_blas();
        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int k = 0; k < n_io1; ++k) {
            int m0 = sys_.io1_m0[k], m1 = sys_.io1_m1[k];
            const double* mm = m1_v.data() + m1 * nv_sz;
            const double* T0m = T0.data() + m0 * nv2;
            std::vector<double> Lh(nv2);
            for (int a = 0; a < nv; ++a)
                for (int b = 0; b < nv; ++b)
                    Lh[a * nv_sz + b] = T0m[a * nv_sz + b] * ((a == b) ? mm[a] : (mm[a] * mm[b]));
            double gp = 0.0;
            e_k[k] = ovov_pair_val_and_grad(
                nv, 4.0, pb1_v[m1], mm,
                sys_.io1_M.data() + static_cast<size_t>(k) * nv2,
                T0m, T1.data() + m1 * nv2,
                Lh.data(), T1_hat.data() + m1 * nv2,
                false, gp,
                gLh_k.data() + static_cast<size_t>(k) * nv2,
                gRh_k.data() + static_cast<size_t>(k) * nv2,
                gLm_k.data() + static_cast<size_t>(k) * nv2,
                gRm_k.data() + static_cast<size_t>(k) * nv2,
                gm_k.data() + static_cast<size_t>(k) * nv_sz
            );
            gpb_k[k] = gp;
        }
        for (int k = 0; k < n_io1; ++k) {
            int m0 = sys_.io1_m0[k], m1 = sys_.io1_m1[k];
            e_tot += e_k[k];
            g_pb1_m[m1] += gpb_k[k];
            const double* mm = m1_v.data() + m1 * nv_sz;
            const double* T0m = T0.data() + m0 * nv2;
            double* gmm = g_m1.data() + m1 * nv_sz;
            double* gT0p = g_T0.data() + m0 * nv2;
            double* gT1p = g_T1.data() + m1 * nv2;
            double* gTh1 = g_T1_hat.data() + m1 * nv2;
            const double* glh = gLh_k.data() + static_cast<size_t>(k) * nv2;
            const double* grh = gRh_k.data() + static_cast<size_t>(k) * nv2;
            const double* glm = gLm_k.data() + static_cast<size_t>(k) * nv2;
            const double* grm = gRm_k.data() + static_cast<size_t>(k) * nv2;
            for (int a = 0; a < nv; ++a) gmm[a] += gm_k[static_cast<size_t>(k) * nv_sz + a];
            for (int a = 0; a < nv; ++a) {
                for (int b = 0; b < nv; ++b) {
                    size_t idx = a * nv_sz + b;
                    gT1p[idx] += grm[idx];
                    gTh1[idx] += grh[idx];
                    double g = glh[idx];
                    if (a == b) {
                        gT0p[idx] += glm[idx] + g * mm[a];
                        gmm[a] += g * T0m[idx];
                    } else {
                        gT0p[idx] += glm[idx] + g * mm[a] * mm[b];
                        gmm[a] += g * T0m[idx] * mm[b];
                        gmm[b] += g * T0m[idx] * mm[a];
                    }
                }
            }
        }
    }

    // === Backprop Class A T0_hat/T1_hat -> T0/T1 -> C and (pb0/m0, pb1/m1) -> fp ===
    if (n_m0 > 0) {
        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int m = 0; m < n_m0; ++m) {
            const double* mm = m0_v.data() + m * nv_sz;
            const double* Tm = T0.data() + m * nv2;
            const double* gTh = g_T0_hat.data() + m * nv2;
            double* gTm = g_T0.data() + m * nv2;
            double* gmm = g_m0.data() + m * nv_sz;
            for (int a = 0; a < nv; ++a) {
                double ma = mm[a];
                for (int b = 0; b < nv; ++b) {
                    size_t idx = a * nv_sz + b;
                    double gh = gTh[idx];
                    if (a == b) {
                        gTm[idx] += gh * ma;
                        gmm[a] += gh * Tm[idx];
                    } else {
                        gTm[idx] += gh * ma * mm[b];
                        gmm[a] += gh * Tm[idx] * mm[b];
                        gmm[b] += gh * Tm[idx] * ma;
                    }
                }
            }
        }
        for (size_t k = 0; k < sys_.d0_src.size(); ++k) {
            g_C[sys_.d0_src[k]] += g_T0[sys_.d0_m[k] * nv2 + sys_.d0_a[k] * nv_sz + sys_.d0_a[k]];
        }
        for (size_t k = 0; k < sys_.o0_src.size(); ++k) {
            int m = sys_.o0_m[k], a = sys_.o0_a[k], b = sys_.o0_b[k];
            g_C[sys_.o0_src[k]] += INV_SQRT2 * (g_T0[m * nv2 + a * nv_sz + b] + g_T0[m * nv2 + b * nv_sz + a]);
        }
        for (int m = 0; m < n_m0; ++m) {
            int fp = sys_.m0_fp[m];
            g_p_bar_fp[fp] += g_pb0[m];
            for (int a = 0; a < nv; ++a) g_m_v_fp[fp * nv_sz + a] += g_m0[m * nv_sz + a];
        }
    }

    if (n_m1 > 0) {
        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int m = 0; m < n_m1; ++m) {
            const double* mm = m1_v.data() + m * nv_sz;
            const double* Tm = T1.data() + m * nv2;
            const double* gTh = g_T1_hat.data() + m * nv2;
            double* gTm = g_T1.data() + m * nv2;
            double* gmm = g_m1.data() + m * nv_sz;
            for (int a = 0; a < nv; ++a) {
                double ma = mm[a];
                for (int b = 0; b < nv; ++b) {
                    size_t idx = a * nv_sz + b;
                    double gh = gTh[idx];
                    gTm[idx] += gh * ma * mm[b];
                    gmm[a] += gh * Tm[idx] * mm[b];
                    gmm[b] += gh * Tm[idx] * ma;
                }
            }
        }
        for (size_t k = 0; k < sys_.o1_src.size(); ++k) {
            int m = sys_.o1_m[k], a = sys_.o1_a[k], b = sys_.o1_b[k];
            g_C[sys_.o1_src[k]] += INV_SQRT2 * (g_T1[m * nv2 + a * nv_sz + b] - g_T1[m * nv2 + b * nv_sz + a]);
        }
        for (int m = 0; m < n_m1; ++m) {
            int fp = sys_.m1_fp[m];
            g_p_bar_fp[fp] += g_pb1_m[m];
            for (int a = 0; a < nv; ++a) g_m_v_fp[fp * nv_sz + a] += g_m1[m * nv_sz + a];
        }
    }

    // Backprop footprint cotangents -> g_pb1, g_pb2, g_mv1, g_mv2
    for (int fp = 0; fp < n_fp; ++fp) {
        if (sys_.fp_is1[fp]) {
            int oi = sys_.fp_oi[fp];
            g_pb1[oi] += g_p_bar_fp[fp];
            for (int a = 0; a < nv; ++a) g_mv1[a * no_sz + oi] += g_m_v_fp[fp * nv_sz + a];
        } else {
            int oi = sys_.fp_oi[fp], oj = sys_.fp_oj[fp];
            g_pb2[oi * no_sz + oj] += g_p_bar_fp[fp];
            for (int a = 0; a < nv; ++a) g_mv2[a * no2 + oi * no_sz + oj] += g_m_v_fp[fp * nv_sz + a];
        }
    }

    // Backprop flat g_P_vac -> g_pb1, g_pb2, g_mv1, g_mv2 (deterministic loop)
    for (int mu = 0; mu < n_dyn; ++mu) {
        double gp = g_P_vac[mu];
        if (gp == 0.0) continue;
        bool is1 = sys_.is_o1[mu] != 0;
        int oi = sys_.o_i[mu], oj = sys_.o_j[mu];
        double pb = is1 ? pb1[oi] : pb2[oi * no_sz + oj];
        int vl = sys_.v_len[mu];
        if (nv == 0 || vl == 0) {
            if (is1) g_pb1[oi] += gp;
            else g_pb2[oi * no_sz + oj] += gp;
        } else if (vl == 1) {
            int va = sys_.v_a[mu];
            double ma = is1 ? mv1[va * no_sz + oi] : mv2[va * no2 + oi * no_sz + oj];
            if (is1) {
                g_pb1[oi] += gp * ma;
                g_mv1[va * no_sz + oi] += gp * pb;
            } else {
                g_pb2[oi * no_sz + oj] += gp * ma;
                g_mv2[va * no2 + oi * no_sz + oj] += gp * pb;
            }
        } else {
            int va = sys_.v_a[mu], vb = sys_.v_b[mu];
            double ma = is1 ? mv1[va * no_sz + oi] : mv2[va * no2 + oi * no_sz + oj];
            double mb = is1 ? mv1[vb * no_sz + oi] : mv2[vb * no2 + oi * no_sz + oj];
            if (is1) {
                g_pb1[oi] += gp * ma * mb;
                g_mv1[va * no_sz + oi] += gp * pb * mb;
                g_mv1[vb * no_sz + oi] += gp * pb * ma;
            } else {
                g_pb2[oi * no_sz + oj] += gp * ma * mb;
                g_mv2[va * no2 + oi * no_sz + oj] += gp * pb * mb;
                g_mv2[vb * no2 + oi * no_sz + oj] += gp * pb * ma;
            }
        }
    }

    // === Exact Implicit-Differentiation Adjoint through Virtual-Cavity + Kikuchi-3 ===
    VcavWeights g_w = vcav_backward(
        w, cav,
        g_pb1.data(), g_pb2.data(),
        g_mv1.data(), g_mv2.data(),
        g_m1v.data(), g_m2v.data(),
        1e-14, 250
    );

    // Backprop g_w -> g_C (exact multiplicity matching accumulate_cavity_weights!)
    auto add_gw_to_C = [&](int mu, double gw_mu) {
        double ws = has_w_scale_ ? sys_.w_scale_vec[mu] : 1.0;
        g_C[mu] += 2.0 * ws * C[mu] * gw_mu;
    };
    for (int mu : idx_10_) add_gw_to_C(mu, g_w.W1_v0[sys_.o_i[mu]]);
    for (int mu : idx_11_) add_gw_to_C(mu, g_w.W1_v1[sys_.o_i[mu] * nv_sz + sys_.v_a[mu]]);
    for (int mu : idx_12_) {
        int i = sys_.o_i[mu], a = sys_.v_a[mu], b = sys_.v_b[mu];
        add_gw_to_C(mu, g_w.W1_v2[i * nv2 + a * nv_sz + b] + g_w.W1_v2[i * nv2 + b * nv_sz + a]);
    }
    for (int mu : idx_20_) {
        int i = sys_.o_i[mu], j = sys_.o_j[mu];
        add_gw_to_C(mu, g_w.W2_v0[i * no_sz + j] + g_w.W2_v0[j * no_sz + i]);
    }
    for (int mu : idx_21_) {
        int i = sys_.o_i[mu], j = sys_.o_j[mu], a = sys_.v_a[mu];
        add_gw_to_C(mu, g_w.W2_v1[(i * no_sz + j) * nv_sz + a] + g_w.W2_v1[(j * no_sz + i) * nv_sz + a]);
    }
    for (int mu : idx_22_) {
        int i = sys_.o_i[mu], j = sys_.o_j[mu], a = sys_.v_a[mu], b = sys_.v_b[mu];
        double gw = g_w.W2_v2[(i * no_sz + j) * nv2 + a * nv_sz + b]
                  + g_w.W2_v2[(i * no_sz + j) * nv2 + b * nv_sz + a]
                  + g_w.W2_v2[(j * no_sz + i) * nv2 + a * nv_sz + b]
                  + g_w.W2_v2[(j * no_sz + i) * nv2 + b * nv_sz + a];
        add_gw_to_C(mu, gw);
    }

    return {e_tot, g_C};
}

// --- Fast C++20 Class A CSF & VVVV Builders (sub-second even for >10M CSFs at 120 AO!) ---

ClassAFastPack pack_classA_csfs_fast(
    int n_blocks,
    const int32_t* blk_sigma,
    const int32_t* blk_o_len,
    const int32_t* blk_o0,
    const int32_t* blk_o1,
    const int32_t* blk_base_mode,
    const int32_t* blk_n_al,
    const int32_t* blk_n_vp,
    const int32_t* blk_vp_offset,
    const int32_t* blk_v_offset,
    const int32_t* va_all,
    const int32_t* vb_all,
    const double*  v_blk_all,
    const double*  diag_all
) {
    ClassAFastPack out;
    int total_A = 0;
    int n_d0 = 0, n_o0 = 0, n_o1 = 0;
    for (int b = 0; b < n_blocks; ++b) {
        int n_al = blk_n_al[b], n_vp = blk_n_vp[b], vp0 = blk_vp_offset[b];
        total_A += n_al * n_vp;
        if (blk_sigma[b] == 0) {
            int d_cnt = 0;
            for (int ip = 0; ip < n_vp; ++ip) if (va_all[vp0 + ip] == vb_all[vp0 + ip]) ++d_cnt;
            n_d0 += n_al * d_cnt;
            n_o0 += n_al * (n_vp - d_cnt);
        } else {
            n_o1 += n_al * n_vp;
        }
    }

    out.n_A = total_A;
    out.v_vec.resize(total_A);
    out.h_diag_vec.resize(total_A);
    out.is_o1.resize(total_A);
    out.o_i.resize(total_A);
    out.o_j.resize(total_A);
    out.v_len.resize(total_A);
    out.v_a.resize(total_A);
    out.v_b.resize(total_A);

    out.d0_src.reserve(n_d0); out.d0_m.reserve(n_d0); out.d0_a.reserve(n_d0);
    out.o0_src.reserve(n_o0); out.o0_m.reserve(n_o0); out.o0_a.reserve(n_o0); out.o0_b.reserve(n_o0);
    out.o1_src.reserve(n_o1); out.o1_m.reserve(n_o1); out.o1_a.reserve(n_o1); out.o1_b.reserve(n_o1);

    int src = 0;
    for (int b = 0; b < n_blocks; ++b) {
        const int sig = blk_sigma[b];
        const uint8_t is1 = (blk_o_len[b] == 1) ? 1 : 0;
        const int32_t oi = blk_o0[b], oj = blk_o1[b];
        const int base_m = blk_base_mode[b];
        const int n_al = blk_n_al[b], n_vp = blk_n_vp[b];
        const int vp0 = blk_vp_offset[b], v0 = blk_v_offset[b];
        for (int al = 0; al < n_al; ++al) {
            const int32_t m_id = base_m + al;
            const double* vr = v_blk_all + v0 + static_cast<size_t>(al) * n_vp;
            const double* dr = diag_all + v0 + static_cast<size_t>(al) * n_vp;
            for (int ip = 0; ip < n_vp; ++ip) {
                int32_t va = va_all[vp0 + ip], vb = vb_all[vp0 + ip];
                out.v_vec[src] = vr[ip];
                out.h_diag_vec[src] = dr[ip];
                out.is_o1[src] = is1;
                out.o_i[src] = oi;
                out.o_j[src] = oj;
                if (va == vb) {
                    out.v_len[src] = 1;
                    out.v_a[src] = va;
                    out.v_b[src] = 0;
                } else {
                    out.v_len[src] = 2;
                    out.v_a[src] = va < vb ? va : vb;
                    out.v_b[src] = va < vb ? vb : va;
                }
                if (sig == 0) {
                    if (va == vb) {
                        out.d0_src.push_back(src);
                        out.d0_m.push_back(m_id);
                        out.d0_a.push_back(va);
                    } else {
                        out.o0_src.push_back(src);
                        out.o0_m.push_back(m_id);
                        out.o0_a.push_back(va);
                        out.o0_b.push_back(vb);
                    }
                } else {
                    out.o1_src.push_back(src);
                    out.o1_m.push_back(m_id);
                    out.o1_a.push_back(va);
                    out.o1_b.push_back(vb);
                }
                ++src;
            }
        }
    }
    return out;
}

VVVVPack build_vvvv_tensors_fast(
    const double* eri,
    int n_mo,
    const int32_t* v_orbs,
    int n_vcav
) {
    VVVVPack out;
    if (n_vcav <= 0) return out;
    const size_t M = static_cast<size_t>(n_mo);
    const size_t M2 = M * M;
    const size_t M3 = M2 * M;
    const size_t nv = static_cast<size_t>(n_vcav);
    const size_t nv2 = nv * nv;
    const size_t nv3 = nv2 * nv;

    out.V_mat.assign(nv2 * nv2, 0.0);
    out.G_plus.assign(nv3, 0.0);
    out.G_minus.assign(nv3, 0.0);
    out.D_plus.assign(nv2, 0.0);
    out.D_minus.assign(nv2, 0.0);
    out.K_xxxd.assign(nv2, 0.0);
    out.K_xxxx.assign(nv, 0.0);

    auto eri_at = [&](int p, int q, int r, int s) -> double {
        return eri[p * M3 + q * M2 + r * M + s];
    };

    const int nthreads = get_num_threads();
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int a = 0; a < n_vcav; ++a) {
        int oa = v_orbs[a];
        out.K_xxxx[a] = eri_at(oa, oa, oa, oa);
        for (int b = 0; b < n_vcav; ++b) {
            int ob = v_orbs[b];
            if (a != b) {
                double j = eri_at(oa, oa, ob, ob);
                double k = eri_at(oa, ob, oa, ob);
                out.D_plus[a * nv + b] = j + k;
                out.D_minus[a * nv + b] = j - k;
                out.K_xxxd[a * nv + b] = eri_at(oa, oa, oa, ob);
            }
            for (int d = 0; d < n_vcav; ++d) {
                int od = v_orbs[d];
                double e1 = eri_at(oa, oa, ob, od);
                double e2 = eri_at(oa, od, ob, oa);
                out.G_plus[(a * nv + b) * nv + d] = e1 + e2;
                out.G_minus[(a * nv + b) * nv + d] = e1 - e2;
            }
            double* vrow = out.V_mat.data() + (a * nv + b) * nv2;
            for (int c = 0; c < n_vcav; ++c) {
                int oc = v_orbs[c];
                const double* esl = eri + (oa * M3 + oc * M2 + ob * M);
                for (int d = 0; d < n_vcav; ++d) {
                    vrow[c * nv + d] = esl[v_orbs[d]];
                }
            }
        }
    }
    return out;
}

}  // namespace pcfmt
