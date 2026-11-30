#include "pcfmt/vcav.hpp"
#include "pcfmt/common.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace pcfmt {

namespace {

struct StepCache {
    int no = 0, nv = 0, nc = 0, np = 0, ne = 0;
    bool use_v2 = false;

    // Intermediates saved for exact VJP
    std::vector<double> l1_v2;       // (no, nv)
    std::vector<double> L1;          // (no, nv)
    std::vector<double> l2_v2;       // (no, no, nv)
    std::vector<double> L2;          // (no, no, nv)
    std::vector<double> R_tot;       // (nv,)
    std::vector<double> R_I;         // (no, nv)

    std::vector<double> W1_own_cur;  // (no,)
    std::vector<double> W2_cur;      // (no, no)
    std::vector<double> R_in_1;      // (no,)
    std::vector<double> R_in_2;      // (no, no)
    std::vector<double> D2_cur;      // (no, no)
    std::vector<double> s_occ_mat;   // (no, no)
    std::vector<double> s_sum_p;     // (np,)
    std::vector<double> occ_ex_1;    // (nv, no)
    std::vector<double> occ_ex_2;    // (nv, no, no)
    std::vector<double> occ_ex_1_arg;// (np, no)
    std::vector<double> occ_ex_2_arg;// (np, no, no)

    std::vector<double> arg_v1;      // (nv, no)
    std::vector<double> arg_v2;      // (nv, no, no)
    std::vector<double> m_v1_new;    // (nv, no)
    std::vector<double> m_v2_new;    // (nv, no, no)

    std::vector<double> l1_new;      // (no, nv)
    std::vector<double> W1_a;        // (no, nv)
    std::vector<double> W1_own;      // (no,)
    std::vector<double> l2_new;      // (no, no, nv)
    std::vector<double> W2_a;        // (no, no, nv)
    std::vector<double> W2;          // (no, no)

    std::vector<double> D2;          // (no, no)
    std::vector<double> denom_ij;    // (no, no)
    std::vector<double> w_tilde;     // (no, no)
    Kikuchi3Result<double> km;

    std::vector<double> W1_ex_arg;   // (no, nv)
    std::vector<double> W1_ex;       // (no, nv)
    std::vector<double> W2_ex_arg;   // (no, no, nv)
    std::vector<double> W2_ex;       // (no, no, nv)
    std::vector<double> w_tilde_a;   // (no, no, nv)
    std::vector<double> D1_ex;       // (no, nv)
    std::vector<double> D2_ex_ji;    // (no, no, nv)
    std::vector<double> D2_ex_i;     // (no, no, nv)
    std::vector<double> ratio;       // (no, no, nv)
    std::vector<double> s_j;         // (no, nv)
    std::vector<double> m_1v_new;    // (no, nv)
    std::vector<double> inv_p00;     // (no, no)
    std::vector<double> sub_k;       // (no, no, nv)
    std::vector<double> br_arg;      // (no, no, nv)
    std::vector<double> bracket;     // (no, no, nv)
    std::vector<double> m_2v_new;    // (no, no, nv)
};

// Computes l1_v2[i, a] = sum_b W1_v2[i, a, b] * mv1[b, i]
// and l2_v2[i, j, a] = sum_b W2_v2[i, j, a, b] * mv2[b, i, j]
void compute_lv2(
    int no, int nv,
    const double* W1_v2, const double* mv1, double* l1_out,
    const double* W2_v2, const double* mv2, double* l2_out
) {
    if (nv <= 0) return;
    const size_t nv_sz = static_cast<size_t>(nv);
    const size_t nv2 = nv_sz * nv_sz;
    const size_t no_sz = static_cast<size_t>(no);
    const size_t no2 = no_sz * no_sz;
    force_single_thread_blas();
    const int nthreads = get_num_threads();

    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int i = 0; i < no; ++i) {
        std::vector<double> m_col(nv);
        for (int b = 0; b < nv; ++b) m_col[b] = mv1[b * no_sz + i];
        cblas_dgemv(CblasRowMajor, CblasNoTrans, nv, nv, 1.0,
                    W1_v2 + i * nv2, nv, m_col.data(), 1, 0.0, l1_out + i * nv_sz, 1);
    }

    // Exploit i != j in parallel over all pairs (i, j)
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int ij = 0; ij < no * no; ++ij) {
        int i = ij / no;
        int j = ij % no;
        double* dst = l2_out + static_cast<size_t>(ij) * nv_sz;
        if (i == j) {
            std::memset(dst, 0, sizeof(double) * nv_sz);
            continue;
        }
        std::vector<double> m_col(nv);
        for (int b = 0; b < nv; ++b) m_col[b] = mv2[b * no2 + ij];
        cblas_dgemv(CblasRowMajor, CblasNoTrans, nv, nv, 1.0,
                    W2_v2 + static_cast<size_t>(ij) * nv2, nv, m_col.data(), 1, 0.0, dst, 1);
    }
}

VcavState vcav_step_eval(
    const VcavState& st,
    const VcavWeights& w,
    int n_c, int n_p, int n_e,
    bool use_v2,
    StepCache* cache_out
) {
    const int no = w.n_occ;
    const int nv = w.n_virt;
    const size_t no_sz = static_cast<size_t>(no);
    const size_t no2 = no_sz * no_sz;
    const size_t nv_sz = static_cast<size_t>(nv);

    StepCache local_c;
    StepCache& c = cache_out ? *cache_out : local_c;
    c.no = no; c.nv = nv; c.nc = n_c; c.np = n_p; c.ne = n_e; c.use_v2 = use_v2;

    c.m_v1_new.assign(nv_sz * no_sz, 1.0);
    c.m_v2_new.assign(nv_sz * no2, 1.0);
    c.m_1v_new.assign(no_sz * nv_sz, 1.0);
    c.m_2v_new.assign(no2 * nv_sz, 1.0);

    c.R_in_1.assign(no_sz, 0.0);
    c.R_in_2.assign(no2, 0.0);

    if (nv > 0) {
        c.l1_v2.assign(no_sz * nv_sz, 0.0);
        c.l2_v2.assign(no2 * nv_sz, 0.0);
        compute_lv2(no, nv, w.W1_v2.data(), st.m_v1.data(), c.l1_v2.data(),
                    w.W2_v2.data(), st.m_v2.data(), c.l2_v2.data());

        c.L1.assign(no_sz * nv_sz, 0.0);
        for (size_t idx = 0; idx < no_sz * nv_sz; ++idx) {
            c.L1[idx] = st.m_1v[idx] * (w.W1_v1[idx] + c.l1_v2[idx]);
        }

        c.L2.assign(no2 * nv_sz, 0.0);
        for (int i = 0; i < no; ++i) {
            for (int j = 0; j < no; ++j) {
                if (i == j) continue;
                size_t base = (i * no_sz + j) * nv_sz;
                for (int a = 0; a < nv; ++a) {
                    c.L2[base + a] = st.m_2v[base + a] * (w.W2_v1[base + a] + c.l2_v2[base + a]);
                }
            }
        }

        c.R_tot.assign(nv_sz, 0.0);
        c.R_I.assign(no_sz * nv_sz, 0.0);
        for (int i = 0; i < no; ++i) {
            for (int a = 0; a < nv; ++a) {
                double l1 = c.L1[i * nv_sz + a];
                c.R_tot[a] += l1;
                double s2 = 0.0;
                for (int j = 0; j < no; ++j) {
                    s2 += c.L2[(i * no_sz + j) * nv_sz + a];
                }
                c.R_I[i * nv_sz + a] = l1 + s2;
                c.R_tot[a] += 0.5 * s2;
            }
        }

        c.occ_ex_1.assign(nv_sz * no_sz, 0.0);
        c.occ_ex_2.assign(nv_sz * no2, 0.0);
        if (use_v2) {
            c.W1_own_cur.assign(no_sz, 0.0);
            for (int i = 0; i < no; ++i) {
                double s = w.W1_v0[i];
                for (int a = 0; a < nv; ++a) {
                    double m = st.m_v1[a * no_sz + i];
                    s += w.W1_v1[i * nv_sz + a] * m + 0.5 * c.l1_v2[i * nv_sz + a] * m;
                }
                c.W1_own_cur[i] = s;
            }
            c.W2_cur.assign(no2, 0.0);
            for (int i = 0; i < no; ++i) {
                for (int j = 0; j < no; ++j) {
                    if (i == j) continue;
                    size_t base = (i * no_sz + j) * nv_sz;
                    double s = w.W2_v0[i * no_sz + j];
                    for (int a = 0; a < nv; ++a) {
                        double m = st.m_v2[a * no2 + i * no_sz + j];
                        s += w.W2_v1[base + a] * m + 0.5 * c.l2_v2[base + a] * m;
                    }
                    c.W2_cur[i * no_sz + j] = s;
                }
            }

            for (int k = 0; k < n_p; ++k) {
                int pk = n_c + k;
                int vk = n_e + k;
                double rt = c.R_tot[vk];
                c.R_in_1[pk] = rt > 0.0 ? rt : 0.0;
                for (int j = 0; j < no; ++j) {
                    if (j == pk) continue;
                    double v = rt - c.R_I[j * nv_sz + vk];
                    c.R_in_2[pk * no_sz + j] = v > 0.0 ? v : 0.0;
                }
            }

            c.D2_cur.assign(no2, 0.0);
            for (int i = 0; i < no; ++i) {
                for (int j = 0; j < no; ++j) {
                    c.D2_cur[i * no_sz + j] = 1.0 + c.W1_own_cur[i] + c.R_in_2[i * no_sz + j];
                }
            }

            c.s_occ_mat.assign(no2, 0.0);
            for (int i = 0; i < no; ++i) {
                for (int j = 0; j < no; ++j) {
                    if (i == j) continue;
                    c.s_occ_mat[i * no_sz + j] = (c.W2_cur[i * no_sz + j] / c.D2_cur[j * no_sz + i]) * st.u_ij[j * no_sz + i];
                }
            }

            c.s_sum_p.assign(n_p, 0.0);
            c.occ_ex_1_arg.assign(static_cast<size_t>(n_p) * no_sz, 0.0);
            c.occ_ex_2_arg.assign(static_cast<size_t>(n_p) * no2, 0.0);
            for (int k = 0; k < n_p; ++k) {
                int pk = n_c + k;
                int vk = n_e + k;
                double s_sum = 0.0;
                for (int j = 0; j < no; ++j) s_sum += c.s_occ_mat[pk * no_sz + j];
                c.s_sum_p[k] = s_sum;
                double base_p = c.W1_own_cur[pk] + s_sum;
                for (int i = 0; i < no; ++i) {
                    if (i == pk) continue;
                    double arg1 = base_p - c.s_occ_mat[pk * no_sz + i];
                    c.occ_ex_1_arg[k * no_sz + i] = arg1;
                    c.occ_ex_1[vk * no_sz + i] = arg1 > 0.0 ? arg1 : 0.0;
                    for (int j = 0; j < no; ++j) {
                        if (j == i || j == pk) continue;
                        double arg2 = base_p - c.s_occ_mat[pk * no_sz + i] - c.s_occ_mat[pk * no_sz + j];
                        c.occ_ex_2_arg[(k * no_sz + i) * no_sz + j] = arg2;
                        c.occ_ex_2[vk * no2 + i * no_sz + j] = arg2 > 0.0 ? arg2 : 0.0;
                    }
                }
            }
        }

        c.arg_v1.assign(nv_sz * no_sz, 0.0);
        c.arg_v2.assign(nv_sz * no2, 0.0);
        for (int a = 0; a < nv; ++a) {
            double rt = c.R_tot[a];
            for (int i = 0; i < no; ++i) {
                double a1 = rt - c.R_I[i * nv_sz + a];
                c.arg_v1[a * no_sz + i] = a1;
                double d1 = 1.0 + (a1 > 0.0 ? a1 : 0.0) + c.occ_ex_1[a * no_sz + i];
                c.m_v1_new[a * no_sz + i] = 1.0 / d1;
                for (int j = 0; j < no; ++j) {
                    if (i == j) {
                        c.m_v2_new[a * no2 + i * no_sz + j] = 1.0;
                    } else {
                        double a2 = rt - c.R_I[i * nv_sz + a] - c.R_I[j * nv_sz + a] + c.L2[(i * no_sz + j) * nv_sz + a];
                        c.arg_v2[a * no2 + i * no_sz + j] = a2;
                        double d2 = 1.0 + (a2 > 0.0 ? a2 : 0.0) + c.occ_ex_2[a * no2 + i * no_sz + j];
                        c.m_v2_new[a * no2 + i * no_sz + j] = 1.0 / d2;
                    }
                }
            }
        }

        // Updated weights with m_v1_new, m_v2_new
        c.l1_new.assign(no_sz * nv_sz, 0.0);
        c.l2_new.assign(no2 * nv_sz, 0.0);
        compute_lv2(no, nv, w.W1_v2.data(), c.m_v1_new.data(), c.l1_new.data(),
                    w.W2_v2.data(), c.m_v2_new.data(), c.l2_new.data());

        c.W1_a.assign(no_sz * nv_sz, 0.0);
        c.W1_own.assign(no_sz, 0.0);
        for (int i = 0; i < no; ++i) {
            double s = w.W1_v0[i];
            for (int a = 0; a < nv; ++a) {
                double m = c.m_v1_new[a * no_sz + i];
                c.W1_a[i * nv_sz + a] = m * (w.W1_v1[i * nv_sz + a] + c.l1_new[i * nv_sz + a]);
                s += w.W1_v1[i * nv_sz + a] * m + 0.5 * c.l1_new[i * nv_sz + a] * m;
            }
            c.W1_own[i] = s;
        }

        c.W2_a.assign(no2 * nv_sz, 0.0);
        c.W2.assign(no2, 0.0);
        for (int i = 0; i < no; ++i) {
            for (int j = 0; j < no; ++j) {
                if (i == j) continue;
                size_t base = (i * no_sz + j) * nv_sz;
                double s = w.W2_v0[i * no_sz + j];
                for (int a = 0; a < nv; ++a) {
                    double m = c.m_v2_new[a * no2 + i * no_sz + j];
                    c.W2_a[base + a] = m * (w.W2_v1[base + a] + c.l2_new[base + a]);
                    s += w.W2_v1[base + a] * m + 0.5 * c.l2_new[base + a] * m;
                }
                c.W2[i * no_sz + j] = s;
            }
        }
    } else {
        c.W1_own = w.W1_v0;
        c.W2 = w.W2_v0;
        for (int i = 0; i < no; ++i) c.W2[i * no_sz + i] = 0.0;
    }

    // Kikuchi-3
    c.D2.assign(no2, 0.0);
    c.denom_ij.assign(no2, 0.0);
    c.w_tilde.assign(no2, 0.0);
    for (int i = 0; i < no; ++i) {
        for (int j = 0; j < no; ++j) {
            c.D2[i * no_sz + j] = 1.0 + c.W1_own[i] + c.R_in_2[i * no_sz + j];
        }
    }
    for (int i = 0; i < no; ++i) {
        for (int j = 0; j < no; ++j) {
            double dij = c.D2[i * no_sz + j] * c.D2[j * no_sz + i];
            c.denom_ij[i * no_sz + j] = dij;
            c.w_tilde[i * no_sz + j] = (i == j) ? 0.0 : (c.W2[i * no_sz + j] / dij);
        }
    }
    c.km = kikuchi3_forward<double>(c.w_tilde.data(), no, 1e-15, 500);

    if (nv > 0) {
        c.W1_ex_arg.assign(no_sz * nv_sz, 0.0);
        c.W1_ex.assign(no_sz * nv_sz, 0.0);
        c.D1_ex.assign(no_sz * nv_sz, 0.0);
        for (int i = 0; i < no; ++i) {
            for (int a = 0; a < nv; ++a) {
                double arg = c.W1_own[i] - c.W1_a[i * nv_sz + a];
                c.W1_ex_arg[i * nv_sz + a] = arg;
                double wex = arg > 0.0 ? arg : 0.0;
                c.W1_ex[i * nv_sz + a] = wex;
                c.D1_ex[i * nv_sz + a] = 1.0 + wex + c.R_in_1[i];
            }
        }

        c.W2_ex_arg.assign(no2 * nv_sz, 0.0);
        c.W2_ex.assign(no2 * nv_sz, 0.0);
        c.w_tilde_a.assign(no2 * nv_sz, 0.0);
        c.D2_ex_ji.assign(no2 * nv_sz, 0.0);
        c.D2_ex_i.assign(no2 * nv_sz, 0.0);
        c.ratio.assign(no2 * nv_sz, 0.0);
        for (int i = 0; i < no; ++i) {
            for (int j = 0; j < no; ++j) {
                double inv_dij = 1.0 / c.denom_ij[i * no_sz + j];
                size_t base = (i * no_sz + j) * nv_sz;
                for (int a = 0; a < nv; ++a) {
                    c.w_tilde_a[base + a] = c.W2_a[base + a] * inv_dij;
                    double d_ji = 1.0 + c.W1_ex[j * nv_sz + a] + c.R_in_2[j * no_sz + i];
                    double d_i  = 1.0 + c.W1_ex[i * nv_sz + a] + c.R_in_2[i * no_sz + j];
                    c.D2_ex_ji[base + a] = d_ji;
                    c.D2_ex_i[base + a] = d_i;
                    if (i != j) {
                        double arg = c.W2[i * no_sz + j] - c.W2_a[base + a];
                        c.W2_ex_arg[base + a] = arg;
                        double wex = arg > 0.0 ? arg : 0.0;
                        c.W2_ex[base + a] = wex;
                        c.ratio[base + a] = wex / d_ji;
                    }
                }
            }
        }

        c.s_j.assign(no_sz * nv_sz, 0.0);
        for (int i = 0; i < no; ++i) {
            for (int a = 0; a < nv; ++a) {
                double s = 0.0;
                for (int j = 0; j < no; ++j) {
                    if (j == i) continue;
                    s += c.ratio[(i * no_sz + j) * nv_sz + a] * c.km.u_ij[j * no_sz + i];
                }
                c.s_j[i * nv_sz + a] = s;
                c.m_1v_new[i * nv_sz + a] = 1.0 / (c.D1_ex[i * nv_sz + a] + s);
            }
        }

        c.inv_p00.assign(no2, 0.0);
        for (size_t idx = 0; idx < no2; ++idx) {
            c.inv_p00[idx] = 1.0 / std::max(c.km.p00[idx], 1e-30);
        }

        c.sub_k.assign(no2 * nv_sz, 0.0);
        c.br_arg.assign(no2 * nv_sz, 0.0);
        c.bracket.assign(no2 * nv_sz, 1.0);
        const int nthreads = get_num_threads();
        #pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int ij = 0; ij < no * no; ++ij) {
            int i = ij / no;
            int j = ij % no;
            size_t base = static_cast<size_t>(ij) * nv_sz;
            if (i == j) {
                for (int a = 0; a < nv; ++a) c.m_2v_new[base + a] = 1.0;
                continue;
            }
            for (int a = 0; a < nv; ++a) {
                double sk = 0.0;
                for (int k = 0; k < no; ++k) {
                    if (k == i || k == j) continue;
                    double uk = c.km.u_k_ij[(k * no_sz + i) * no_sz + j];
                    sk += (c.w_tilde_a[(i * no_sz + k) * nv_sz + a]
                         + c.w_tilde_a[(j * no_sz + k) * nv_sz + a]) * uk;
                }
                c.sub_k[base + a] = sk;
                double barg = c.inv_p00[ij] - c.w_tilde_a[base + a] - sk;
                c.br_arg[base + a] = barg;
                double br = barg > 1.0 ? barg : 1.0;
                c.bracket[base + a] = br;
                c.m_2v_new[base + a] = 1.0 / (c.D2_ex_i[base + a] * c.D2_ex_ji[base + a] * br);
            }
        }
    }

    VcavState out;
    out.m_v1 = c.m_v1_new;
    out.m_v2 = c.m_v2_new;
    out.m_1v = c.m_1v_new;
    out.m_2v = c.m_2v_new;
    out.u_ij = c.km.u_ij;
    return out;
}

// Exact analytical VJP of vcav_step_eval at (st, w) wrt st (and optionally wrt w when g_w_out != nullptr)
VcavState vcav_step_vjp(
    const StepCache& c,
    const VcavState& st,
    const VcavWeights& w,
    const VcavState& lam,
    VcavWeights* g_w_out
) {
    const int no = c.no;
    const int nv = c.nv;
    const int nc = c.nc;
    const int np = c.np;
    const int ne = c.ne;
    const size_t no_sz = static_cast<size_t>(no);
    const size_t no2 = no_sz * no_sz;
    const size_t no3 = no2 * no_sz;
    const size_t nv_sz = static_cast<size_t>(nv);
    const size_t nv2 = nv_sz * nv_sz;

    VcavState g_st;
    g_st.m_v1.assign(nv_sz * no_sz, 0.0);
    g_st.m_v2.assign(nv_sz * no2, 0.0);
    g_st.m_1v.assign(no_sz * nv_sz, 0.0);
    g_st.m_2v.assign(no2 * nv_sz, 0.0);
    g_st.u_ij.assign(no2, 0.0);

    if (nv == 0) return g_st;

    std::vector<double> g_W1_ex(no_sz * nv_sz, 0.0);
    std::vector<double> g_W2_ex(no2 * nv_sz, 0.0);
    std::vector<double> g_w_tilde_a(no2 * nv_sz, 0.0);
    std::vector<double> g_R_in_1(no_sz, 0.0);
    std::vector<double> g_R_in_2(no2, 0.0);
    std::vector<double> g_u_ij(no2, 0.0);
    std::vector<double> g_u_k_ij(no3, 0.0);
    std::vector<double> g_p00(no2, 0.0);

    if (c.use_v2) {
        for (size_t idx = 0; idx < no2; ++idx) g_u_ij[idx] += lam.u_ij[idx];
    }

    // Backprop Stage 6: m_2v_new
    for (int i = 0; i < no; ++i) {
        for (int j = 0; j < no; ++j) {
            if (i == j) continue;
            size_t base = (i * no_sz + j) * nv_sz;
            double g_inv_p00 = 0.0;
            for (int a = 0; a < nv; ++a) {
                double gm2 = lam.m_2v[base + a];
                if (gm2 == 0.0) continue;
                double m2 = c.m_2v_new[base + a];
                double d_i = c.D2_ex_i[base + a];
                double d_ji = c.D2_ex_ji[base + a];
                double br = c.bracket[base + a];
                double g_prod = -gm2 * m2 * m2;
                double g_di = g_prod * d_ji * br;
                double g_dji = g_prod * d_i * br;
                double g_br = g_prod * d_i * d_ji;

                g_W1_ex[i * nv_sz + a] += g_di;
                g_R_in_2[i * no_sz + j] += g_di;
                g_W1_ex[j * nv_sz + a] += g_dji;
                g_R_in_2[j * no_sz + i] += g_dji;

                if (c.br_arg[base + a] > 1.0) {
                    g_inv_p00 += g_br;
                    g_w_tilde_a[base + a] -= g_br;
                    for (int k = 0; k < no; ++k) {
                        if (k == i || k == j) continue;
                        double uk = c.km.u_k_ij[(k * no_sz + i) * no_sz + j];
                        double wt_ik = c.w_tilde_a[(i * no_sz + k) * nv_sz + a];
                        double wt_jk = c.w_tilde_a[(j * no_sz + k) * nv_sz + a];
                        g_w_tilde_a[(i * no_sz + k) * nv_sz + a] -= g_br * uk;
                        g_w_tilde_a[(j * no_sz + k) * nv_sz + a] -= g_br * uk;
                        g_u_k_ij[(k * no_sz + i) * no_sz + j] -= g_br * (wt_ik + wt_jk);
                    }
                }
            }
            if (g_inv_p00 != 0.0 && c.km.p00[i * no_sz + j] > 1e-30) {
                double ip = c.inv_p00[i * no_sz + j];
                g_p00[i * no_sz + j] += -g_inv_p00 * ip * ip;
            }
        }
    }

    // Backprop Stage 6: m_1v_new
    for (int i = 0; i < no; ++i) {
        for (int a = 0; a < nv; ++a) {
            double gm1 = lam.m_1v[i * nv_sz + a];
            if (gm1 == 0.0) continue;
            double m1 = c.m_1v_new[i * nv_sz + a];
            double g_den = -gm1 * m1 * m1;
            g_W1_ex[i * nv_sz + a] += g_den;
            g_R_in_1[i] += g_den;
            for (int j = 0; j < no; ++j) {
                if (j == i) continue;
                size_t base = (i * no_sz + j) * nv_sz;
                double uji = c.km.u_ij[j * no_sz + i];
                double g_rat = g_den * uji;
                g_u_ij[j * no_sz + i] += g_den * c.ratio[base + a];
                double d_ji = c.D2_ex_ji[base + a];
                double inv_d = 1.0 / d_ji;
                g_W2_ex[base + a] += g_rat * inv_d;
                double g_dji = -g_rat * c.ratio[base + a] * inv_d;
                g_W1_ex[j * nv_sz + a] += g_dji;
                g_R_in_2[j * no_sz + i] += g_dji;
            }
        }
    }

    // Backprop Stage 6 -> W1_own, W1_a, W2, W2_a, denom_ij
    std::vector<double> g_W1_own(no_sz, 0.0);
    std::vector<double> g_W1_a(no_sz * nv_sz, 0.0);
    std::vector<double> g_W2(no2, 0.0);
    std::vector<double> g_W2_a(no2 * nv_sz, 0.0);
    std::vector<double> g_denom_ij(no2, 0.0);

    for (int i = 0; i < no; ++i) {
        for (int a = 0; a < nv; ++a) {
            if (c.W1_ex_arg[i * nv_sz + a] > 0.0) {
                double g = g_W1_ex[i * nv_sz + a];
                g_W1_own[i] += g;
                g_W1_a[i * nv_sz + a] -= g;
            }
        }
    }
    for (int i = 0; i < no; ++i) {
        for (int j = 0; j < no; ++j) {
            size_t ij = i * no_sz + j;
            double inv_dij = 1.0 / c.denom_ij[ij];
            size_t base = ij * nv_sz;
            for (int a = 0; a < nv; ++a) {
                if (i != j && c.W2_ex_arg[base + a] > 0.0) {
                    double g = g_W2_ex[base + a];
                    g_W2[ij] += g;
                    g_W2_a[base + a] -= g;
                }
                double gwta = g_w_tilde_a[base + a];
                if (gwta != 0.0) {
                    g_W2_a[base + a] += gwta * inv_dij;
                    g_denom_ij[ij] -= gwta * c.w_tilde_a[base + a] * inv_dij;
                }
            }
        }
    }

    // Backprop Stage 5: Kikuchi-3
    std::vector<double> g_w_tilde(no2, 0.0);
    kikuchi3_vjp_add<double>(c.km, g_u_ij.data(), g_u_k_ij.data(), g_p00.data(),
                             nullptr, nullptr, nullptr, g_w_tilde.data(), 1e-15, 500);
    for (int i = 0; i < no; ++i) {
        for (int j = 0; j < no; ++j) {
            if (i == j) continue;
            size_t ij = i * no_sz + j;
            double inv_dij = 1.0 / c.denom_ij[ij];
            double gwt = g_w_tilde[ij];
            g_W2[ij] += gwt * inv_dij;
            g_denom_ij[ij] -= gwt * c.w_tilde[ij] * inv_dij;
        }
    }
    for (int i = 0; i < no; ++i) {
        for (int j = 0; j < no; ++j) {
            double gd = g_denom_ij[i * no_sz + j];
            double g_D2_ij = gd * c.D2[j * no_sz + i];
            double g_D2_ji = gd * c.D2[i * no_sz + j];
            g_W1_own[i] += g_D2_ij;
            g_R_in_2[i * no_sz + j] += g_D2_ij;
            g_W1_own[j] += g_D2_ji;
            g_R_in_2[j * no_sz + i] += g_D2_ji;
        }
    }

    // Backprop Stage 4 -> m_v1_new, m_v2_new (and direct weights if g_w_out)
    std::vector<double> g_mv1_new(lam.m_v1.begin(), lam.m_v1.end());
    std::vector<double> g_mv2_new(lam.m_v2.begin(), lam.m_v2.end());

    force_single_thread_blas();
    for (int i = 0; i < no; ++i) {
        double gw1 = g_W1_own[i];
        if (g_w_out) g_w_out->W1_v0[i] += gw1;
        std::vector<double> g_l1n(nv, 0.0);
        for (int a = 0; a < nv; ++a) {
            double m = c.m_v1_new[a * no_sz + i];
            double gwa = g_W1_a[i * nv_sz + a];
            double w1v = w.W1_v1[i * nv_sz + a];
            double l1n = c.l1_new[i * nv_sz + a];
            g_mv1_new[a * no_sz + i] += gwa * (w1v + l1n) + gw1 * (w1v + l1n);
            g_l1n[a] = gwa * m;
            if (g_w_out) g_w_out->W1_v1[i * nv_sz + a] += (gwa + gw1) * m;
        }
        // Backprop g_l1n through l1_new[i, a] = sum_b W1_v2[i, a, b] * m_v1_new[b, i]
        std::vector<double> dm_col(nv, 0.0);
        cblas_dgemv(CblasRowMajor, CblasTrans, nv, nv, 1.0,
                    w.W1_v2.data() + i * nv2, nv, g_l1n.data(), 1, 0.0, dm_col.data(), 1);
        for (int b = 0; b < nv; ++b) g_mv1_new[b * no_sz + i] += dm_col[b];
        if (g_w_out) {
            double* gW = g_w_out->W1_v2.data() + i * nv2;
            for (int a = 0; a < nv; ++a) {
                double gl = g_l1n[a];
                double ma = 0.5 * gw1 * c.m_v1_new[a * no_sz + i];
                for (int b = 0; b < nv; ++b) {
                    gW[a * nv_sz + b] += (gl + ma) * c.m_v1_new[b * no_sz + i];
                }
            }
        }
    }

    const int nthreads = get_num_threads();
    std::vector<double> g_mv2_delta(nv_sz * no2, 0.0);
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int ij = 0; ij < no * no; ++ij) {
        int i = ij / no;
        int j = ij % no;
        if (i == j) continue;
        size_t base = static_cast<size_t>(ij) * nv_sz;
        double gw2 = g_W2[ij];
        if (g_w_out) g_w_out->W2_v0[ij] += gw2;
        std::vector<double> g_l2n(nv, 0.0);
        for (int a = 0; a < nv; ++a) {
            double m = c.m_v2_new[a * no2 + ij];
            double gwa = g_W2_a[base + a];
            double w2v = w.W2_v1[base + a];
            double l2n = c.l2_new[base + a];
            g_mv2_delta[a * no2 + ij] = gwa * (w2v + l2n) + gw2 * (w2v + l2n);
            g_l2n[a] = gwa * m;
            if (g_w_out) g_w_out->W2_v1[base + a] += (gwa + gw2) * m;
        }
        std::vector<double> dm_col(nv, 0.0);
        cblas_dgemv(CblasRowMajor, CblasTrans, nv, nv, 1.0,
                    w.W2_v2.data() + static_cast<size_t>(ij) * nv2, nv, g_l2n.data(), 1, 0.0, dm_col.data(), 1);
        for (int b = 0; b < nv; ++b) g_mv2_delta[b * no2 + ij] += dm_col[b];
        if (g_w_out) {
            double* gW = g_w_out->W2_v2.data() + static_cast<size_t>(ij) * nv2;
            for (int a = 0; a < nv; ++a) {
                double gl = g_l2n[a];
                double ma = 0.5 * gw2 * c.m_v2_new[a * no2 + ij];
                for (int b = 0; b < nv; ++b) {
                    gW[a * nv_sz + b] += (gl + ma) * c.m_v2_new[b * no2 + ij];
                }
            }
        }
    }
    for (size_t idx = 0; idx < nv_sz * no2; ++idx) g_mv2_new[idx] += g_mv2_delta[idx];

    // Backprop Stage 3: m_v1_new, m_v2_new -> R_tot, R_I, L2, occ_ex_1, occ_ex_2
    std::vector<double> g_R_tot(nv_sz, 0.0);
    std::vector<double> g_R_I(no_sz * nv_sz, 0.0);
    std::vector<double> g_L2(no2 * nv_sz, 0.0);
    std::vector<double> g_occ_ex_1(nv_sz * no_sz, 0.0);
    std::vector<double> g_occ_ex_2(nv_sz * no2, 0.0);

    for (int a = 0; a < nv; ++a) {
        for (int i = 0; i < no; ++i) {
            double g1 = g_mv1_new[a * no_sz + i];
            double m1 = c.m_v1_new[a * no_sz + i];
            double gd1 = -g1 * m1 * m1;
            if (c.arg_v1[a * no_sz + i] > 0.0) {
                g_R_tot[a] += gd1;
                g_R_I[i * nv_sz + a] -= gd1;
            }
            g_occ_ex_1[a * no_sz + i] += gd1;

            for (int j = 0; j < no; ++j) {
                if (i == j) continue;
                size_t idx2 = a * no2 + i * no_sz + j;
                double g2 = g_mv2_new[idx2];
                double m2 = c.m_v2_new[idx2];
                double gd2 = -g2 * m2 * m2;
                if (c.arg_v2[idx2] > 0.0) {
                    g_R_tot[a] += gd2;
                    g_R_I[i * nv_sz + a] -= gd2;
                    g_R_I[j * nv_sz + a] -= gd2;
                    g_L2[(i * no_sz + j) * nv_sz + a] += gd2;
                }
                g_occ_ex_2[idx2] += gd2;
            }
        }
    }

    // Backprop Stage 2 (if use_v2)
    if (c.use_v2) {
        std::vector<double> g_W1_own_cur(no_sz, 0.0);
        std::vector<double> g_s_occ(no2, 0.0);
        for (int k = 0; k < np; ++k) {
            int pk = nc + k;
            int vk = ne + k;
            double g_base_p = 0.0;
            for (int i = 0; i < no; ++i) {
                if (i == pk) continue;
                if (c.occ_ex_1_arg[k * no_sz + i] > 0.0) {
                    double g = g_occ_ex_1[vk * no_sz + i];
                    g_base_p += g;
                    g_s_occ[pk * no_sz + i] -= g;
                }
                for (int j = 0; j < no; ++j) {
                    if (j == i || j == pk) continue;
                    if (c.occ_ex_2_arg[(k * no_sz + i) * no_sz + j] > 0.0) {
                        double g = g_occ_ex_2[vk * no2 + i * no_sz + j];
                        g_base_p += g;
                        g_s_occ[pk * no_sz + i] -= g;
                        g_s_occ[pk * no_sz + j] -= g;
                    }
                }
            }
            g_W1_own_cur[pk] += g_base_p;
            for (int j = 0; j < no; ++j) g_s_occ[pk * no_sz + j] += g_base_p;
        }

        // Backprop s_occ_mat[i, j] = (W2_cur[i, j] / D2_cur[j, i]) * st.u_ij[j, i]
        std::vector<double> g_W2_cur(no2, 0.0);
        for (int i = 0; i < no; ++i) {
            for (int j = 0; j < no; ++j) {
                if (i == j) continue;
                double g = g_s_occ[i * no_sz + j];
                if (g == 0.0) continue;
                double dji = c.D2_cur[j * no_sz + i];
                double inv_d = 1.0 / dji;
                double uji = st.u_ij[j * no_sz + i];
                g_W2_cur[i * no_sz + j] += g * uji * inv_d;
                g_st.u_ij[j * no_sz + i] += g * c.W2_cur[i * no_sz + j] * inv_d;
                double g_dji = -g * c.s_occ_mat[i * no_sz + j] * inv_d;
                g_W1_own_cur[j] += g_dji;
                g_R_in_2[j * no_sz + i] += g_dji;
            }
        }

        // Backprop R_in_1 and R_in_2 -> R_tot, R_I
        for (int k = 0; k < np; ++k) {
            int pk = nc + k;
            int vk = ne + k;
            if (c.R_tot[vk] > 0.0) {
                g_R_tot[vk] += g_R_in_1[pk];
            }
            for (int j = 0; j < no; ++j) {
                if (j == pk) continue;
                if (c.R_tot[vk] - c.R_I[j * nv_sz + vk] > 0.0) {
                    double g = g_R_in_2[pk * no_sz + j];
                    g_R_tot[vk] += g;
                    g_R_I[j * nv_sz + vk] -= g;
                }
            }
        }

        // Backprop W1_own_cur & W2_cur -> st.m_v1, st.m_v2 (and g_w_out)
        for (int i = 0; i < no; ++i) {
            double gw1 = g_W1_own_cur[i];
            if (gw1 == 0.0) continue;
            if (g_w_out) g_w_out->W1_v0[i] += gw1;
            for (int a = 0; a < nv; ++a) {
                double m = st.m_v1[a * no_sz + i];
                g_st.m_v1[a * no_sz + i] += gw1 * (w.W1_v1[i * nv_sz + a] + c.l1_v2[i * nv_sz + a]);
                if (g_w_out) {
                    g_w_out->W1_v1[i * nv_sz + a] += gw1 * m;
                    double* gW = g_w_out->W1_v2.data() + i * nv2 + a * nv_sz;
                    for (int b = 0; b < nv; ++b) gW[b] += 0.5 * gw1 * m * st.m_v1[b * no_sz + i];
                }
            }
        }
        for (int i = 0; i < no; ++i) {
            for (int j = 0; j < no; ++j) {
                if (i == j) continue;
                size_t ij = i * no_sz + j;
                double gw2 = g_W2_cur[ij];
                if (gw2 == 0.0) continue;
                size_t base = ij * nv_sz;
                if (g_w_out) g_w_out->W2_v0[ij] += gw2;
                for (int a = 0; a < nv; ++a) {
                    double m = st.m_v2[a * no2 + ij];
                    g_st.m_v2[a * no2 + ij] += gw2 * (w.W2_v1[base + a] + c.l2_v2[base + a]);
                    if (g_w_out) {
                        g_w_out->W2_v1[base + a] += gw2 * m;
                        double* gW = g_w_out->W2_v2.data() + ij * nv2 + a * nv_sz;
                        for (int b = 0; b < nv; ++b) gW[b] += 0.5 * gw2 * m * st.m_v2[b * no2 + ij];
                    }
                }
            }
        }
    }

    // Backprop Stage 1: R_tot, R_I -> L1, L2 -> st.m_1v, st.m_2v, st.m_v1, st.m_v2 (and g_w_out)
    std::vector<double> g_L1(no_sz * nv_sz, 0.0);
    for (int i = 0; i < no; ++i) {
        for (int a = 0; a < nv; ++a) {
            g_L1[i * nv_sz + a] = g_R_tot[a] + g_R_I[i * nv_sz + a];
        }
    }
    for (int i = 0; i < no; ++i) {
        for (int j = 0; j < no; ++j) {
            if (i == j) continue;
            size_t base = (i * no_sz + j) * nv_sz;
            for (int a = 0; a < nv; ++a) {
                g_L2[base + a] += 0.5 * g_R_tot[a] + g_R_I[i * nv_sz + a];
            }
        }
    }

    // Backprop L1 -> m_1v, W1_v1, l1_v2 -> m_v1, W1_v2
    for (int i = 0; i < no; ++i) {
        std::vector<double> g_l1(nv, 0.0);
        for (int a = 0; a < nv; ++a) {
            double gl1 = g_L1[i * nv_sz + a];
            g_st.m_1v[i * nv_sz + a] += gl1 * (w.W1_v1[i * nv_sz + a] + c.l1_v2[i * nv_sz + a]);
            double g_inner = gl1 * st.m_1v[i * nv_sz + a];
            g_l1[a] = g_inner;
            if (g_w_out) g_w_out->W1_v1[i * nv_sz + a] += g_inner;
        }
        std::vector<double> dm(nv, 0.0);
        cblas_dgemv(CblasRowMajor, CblasTrans, nv, nv, 1.0,
                    w.W1_v2.data() + i * nv2, nv, g_l1.data(), 1, 0.0, dm.data(), 1);
        for (int b = 0; b < nv; ++b) g_st.m_v1[b * no_sz + i] += dm[b];
        if (g_w_out) {
            double* gW = g_w_out->W1_v2.data() + i * nv2;
            for (int a = 0; a < nv; ++a) {
                double g_a = g_l1[a];
                for (int b = 0; b < nv; ++b) gW[a * nv_sz + b] += g_a * st.m_v1[b * no_sz + i];
            }
        }
    }

    // Backprop L2 -> m_2v, W2_v1, l2_v2 -> m_v2, W2_v2
    std::vector<double> g_mv2_l2(nv_sz * no2, 0.0);
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int ij = 0; ij < no * no; ++ij) {
        int i = ij / no;
        int j = ij % no;
        if (i == j) continue;
        size_t base = static_cast<size_t>(ij) * nv_sz;
        std::vector<double> g_l2(nv, 0.0);
        for (int a = 0; a < nv; ++a) {
            double gl2 = g_L2[base + a];
            g_st.m_2v[base + a] += gl2 * (w.W2_v1[base + a] + c.l2_v2[base + a]);
            double g_inner = gl2 * st.m_2v[base + a];
            g_l2[a] = g_inner;
            if (g_w_out) g_w_out->W2_v1[base + a] += g_inner;
        }
        std::vector<double> dm(nv, 0.0);
        cblas_dgemv(CblasRowMajor, CblasTrans, nv, nv, 1.0,
                    w.W2_v2.data() + static_cast<size_t>(ij) * nv2, nv, g_l2.data(), 1, 0.0, dm.data(), 1);
        for (int b = 0; b < nv; ++b) g_mv2_l2[b * no2 + ij] = dm[b];
        if (g_w_out) {
            double* gW = g_w_out->W2_v2.data() + static_cast<size_t>(ij) * nv2;
            for (int a = 0; a < nv; ++a) {
                double g_a = g_l2[a];
                for (int b = 0; b < nv; ++b) gW[a * nv_sz + b] += g_a * st.m_v2[b * no2 + ij];
            }
        }
    }
    for (size_t idx = 0; idx < nv_sz * no2; ++idx) g_st.m_v2[idx] += g_mv2_l2[idx];

    return g_st;
}

}  // namespace

VcavResult vcav_forward(
    const VcavWeights& w,
    int n_c, int n_p, int n_e,
    bool v1_compat,
    double tol,
    int max_iter
) {
    const int no = w.n_occ;
    const int nv = w.n_virt;
    const size_t no_sz = static_cast<size_t>(no);
    const size_t no2 = no_sz * no_sz;
    const size_t nv_sz = static_cast<size_t>(nv);
    const bool use_v2 = (!v1_compat) && (n_p > 0);

    VcavResult res;
    res.n_occ = no;
    res.n_virt = nv;
    res.n_c = n_c;
    res.n_p = n_p;
    res.n_e = n_e;
    res.use_v2_pauli = use_v2;

    VcavState st;
    st.m_v1.assign(nv_sz * no_sz, 1.0);
    st.m_v2.assign(nv_sz * no2, 1.0);
    st.m_1v.assign(no_sz * nv_sz, 1.0);
    st.m_2v.assign(no2 * nv_sz, 1.0);
    st.u_ij.assign(no2, 1.0);

    if (nv > 0) {
        for (int it = 0; it < max_iter; ++it) {
            VcavState st_new = vcav_step_eval(st, w, n_c, n_p, n_e, use_v2, nullptr);
            double diff = 0.0;
            for (size_t i = 0; i < st.m_v1.size(); ++i) diff = std::max(diff, std::abs(st_new.m_v1[i] - st.m_v1[i]));
            for (size_t i = 0; i < st.m_v2.size(); ++i) diff = std::max(diff, std::abs(st_new.m_v2[i] - st.m_v2[i]));
            for (size_t i = 0; i < st.m_1v.size(); ++i) diff = std::max(diff, std::abs(st_new.m_1v[i] - st.m_1v[i]));
            for (size_t i = 0; i < st.m_2v.size(); ++i) diff = std::max(diff, std::abs(st_new.m_2v[i] - st.m_2v[i]));
            if (use_v2) {
                for (size_t i = 0; i < st.u_ij.size(); ++i) diff = std::max(diff, std::abs(st_new.u_ij[i] - st.u_ij[i]));
            }
            for (size_t i = 0; i < st.m_v1.size(); ++i) st.m_v1[i] = 0.5 * st.m_v1[i] + 0.5 * st_new.m_v1[i];
            for (size_t i = 0; i < st.m_v2.size(); ++i) st.m_v2[i] = 0.5 * st.m_v2[i] + 0.5 * st_new.m_v2[i];
            for (size_t i = 0; i < st.m_1v.size(); ++i) st.m_1v[i] = 0.5 * st.m_1v[i] + 0.5 * st_new.m_1v[i];
            for (size_t i = 0; i < st.m_2v.size(); ++i) st.m_2v[i] = 0.5 * st.m_2v[i] + 0.5 * st_new.m_2v[i];
            if (use_v2) {
                for (size_t i = 0; i < st.u_ij.size(); ++i) st.u_ij[i] = 0.5 * st.u_ij[i] + 0.5 * st_new.u_ij[i];
            }
            if (diff <= tol) break;
        }
    }
    res.st_star = st;

    // Post-fixed-point evaluation (exact match to solve_virtual_cavity_agg_v2_jax / _jax)
    res.R_tot.assign(nv_sz, 0.0);
    res.R_I.assign(no_sz * nv_sz, 0.0);
    res.L2.assign(no2 * nv_sz, 0.0);
    res.R_in_1_post.assign(no_sz, 0.0);
    res.R_in_2_post.assign(no2, 0.0);
    res.W1.assign(no_sz, 0.0);
    res.W2.assign(no2, 0.0);

    if (nv > 0) {
        res.l1_v2_post.assign(no_sz * nv_sz, 0.0);
        res.l2_v2_post.assign(no2 * nv_sz, 0.0);
        compute_lv2(no, nv, w.W1_v2.data(), st.m_v1.data(), res.l1_v2_post.data(),
                    w.W2_v2.data(), st.m_v2.data(), res.l2_v2_post.data());

        std::vector<double> L1(no_sz * nv_sz, 0.0);
        for (size_t idx = 0; idx < no_sz * nv_sz; ++idx) {
            L1[idx] = st.m_1v[idx] * (w.W1_v1[idx] + res.l1_v2_post[idx]);
        }
        for (int i = 0; i < no; ++i) {
            for (int j = 0; j < no; ++j) {
                if (i == j) continue;
                size_t base = (i * no_sz + j) * nv_sz;
                for (int a = 0; a < nv; ++a) {
                    res.L2[base + a] = st.m_2v[base + a] * (w.W2_v1[base + a] + res.l2_v2_post[base + a]);
                }
            }
        }
        for (int i = 0; i < no; ++i) {
            for (int a = 0; a < nv; ++a) {
                double l1 = L1[i * nv_sz + a];
                double s2 = 0.0;
                for (int j = 0; j < no; ++j) s2 += res.L2[(i * no_sz + j) * nv_sz + a];
                res.R_I[i * nv_sz + a] = l1 + s2;
                res.R_tot[a] += l1 + 0.5 * s2;
            }
        }
        for (int i = 0; i < no; ++i) {
            double s = w.W1_v0[i];
            for (int a = 0; a < nv; ++a) {
                double m = st.m_v1[a * no_sz + i];
                s += w.W1_v1[i * nv_sz + a] * m + 0.5 * res.l1_v2_post[i * nv_sz + a] * m;
            }
            res.W1[i] = s;
        }
        for (int i = 0; i < no; ++i) {
            for (int j = 0; j < no; ++j) {
                if (i == j) continue;
                size_t base = (i * no_sz + j) * nv_sz;
                double s = w.W2_v0[i * no_sz + j];
                for (int a = 0; a < nv; ++a) {
                    double m = st.m_v2[a * no2 + i * no_sz + j];
                    s += w.W2_v1[base + a] * m + 0.5 * res.l2_v2_post[base + a] * m;
                }
                res.W2[i * no_sz + j] = s;
            }
        }
        if (use_v2) {
            for (int k = 0; k < n_p; ++k) {
                int pk = n_c + k;
                int vk = n_e + k;
                double rt = res.R_tot[vk];
                res.R_in_1_post[pk] = rt > 0.0 ? rt : 0.0;
                for (int j = 0; j < no; ++j) {
                    if (j == pk) continue;
                    double v = rt - res.R_I[j * nv_sz + vk];
                    res.R_in_2_post[pk * no_sz + j] = v > 0.0 ? v : 0.0;
                }
            }
        }
    } else {
        res.W1 = w.W1_v0;
        res.W2 = w.W2_v0;
        for (int i = 0; i < no; ++i) res.W2[i * no_sz + i] = 0.0;
    }

    res.D1_post.assign(no_sz, 0.0);
    res.D2_post.assign(no2, 0.0);
    res.denom_ij_post.assign(no2, 0.0);
    std::vector<double> w_tilde(no2, 0.0);

    for (int i = 0; i < no; ++i) {
        res.D1_post[i] = 1.0 + res.W1[i] + res.R_in_1_post[i];
        for (int j = 0; j < no; ++j) {
            res.D2_post[i * no_sz + j] = 1.0 + res.W1[i] + res.R_in_2_post[i * no_sz + j];
        }
    }
    for (int i = 0; i < no; ++i) {
        for (int j = 0; j < no; ++j) {
            double dij = res.D2_post[i * no_sz + j] * res.D2_post[j * no_sz + i];
            res.denom_ij_post[i * no_sz + j] = dij;
            w_tilde[i * no_sz + j] = (i == j) ? 0.0 : (res.W2[i * no_sz + j] / dij);
        }
    }

    res.km_post = kikuchi3_forward<double>(w_tilde.data(), no, 1e-15, 500);
    res.u_ij = res.km_post.u_ij;
    res.u_k_ij = res.km_post.u_k_ij;
    res.p00 = res.km_post.p00;
    res.p_mono = res.km_post.p_mono;

    res.p_bar_1.assign(no_sz, 0.0);
    res.p_bar_2.assign(no2, 0.0);
    for (int i = 0; i < no; ++i) {
        res.p_bar_1[i] = res.p_mono[i] / res.D1_post[i];
        for (int j = 0; j < no; ++j) {
            res.p_bar_2[i * no_sz + j] = res.p00[i * no_sz + j] / res.denom_ij_post[i * no_sz + j];
        }
    }

    return res;
}

VcavWeights vcav_backward(
    const VcavWeights& w,
    const VcavResult& fwd,
    const double* g_p_bar_1,
    const double* g_p_bar_2,
    const double* g_m_v1,
    const double* g_m_v2,
    const double* g_m_1v,
    const double* g_m_2v,
    double tol,
    int max_iter
) {
    const int no = fwd.n_occ;
    const int nv = fwd.n_virt;
    const size_t no_sz = static_cast<size_t>(no);
    const size_t no2 = no_sz * no_sz;
    const size_t nv_sz = static_cast<size_t>(nv);
    const size_t nv2 = nv_sz * nv_sz;

    VcavWeights g_w;
    g_w.n_occ = no;
    g_w.n_virt = nv;
    g_w.W1_v0.assign(no_sz, 0.0);
    g_w.W1_v1.assign(no_sz * nv_sz, 0.0);
    g_w.W1_v2.assign(no_sz * nv2, 0.0);
    g_w.W2_v0.assign(no2, 0.0);
    g_w.W2_v1.assign(no2 * nv_sz, 0.0);
    g_w.W2_v2.assign(no2 * nv2, 0.0);

    // 1. Backprop post-fixed-point formulas -> (g_st, direct g_w)
    std::vector<double> g_p_mono(no_sz, 0.0);
    std::vector<double> g_p00(no2, 0.0);
    std::vector<double> g_D1(no_sz, 0.0);
    std::vector<double> g_denom_ij(no2, 0.0);

    for (int i = 0; i < no; ++i) {
        double gp1 = g_p_bar_1 ? g_p_bar_1[i] : 0.0;
        double inv_d1 = 1.0 / fwd.D1_post[i];
        g_p_mono[i] += gp1 * inv_d1;
        g_D1[i] -= gp1 * fwd.p_bar_1[i] * inv_d1;
        for (int j = 0; j < no; ++j) {
            size_t ij = i * no_sz + j;
            double gp2 = g_p_bar_2 ? g_p_bar_2[ij] : 0.0;
            double inv_d2 = 1.0 / fwd.denom_ij_post[ij];
            g_p00[ij] += gp2 * inv_d2;
            g_denom_ij[ij] -= gp2 * fwd.p_bar_2[ij] * inv_d2;
        }
    }

    std::vector<double> g_w_tilde(no2, 0.0);
    kikuchi3_vjp_add<double>(fwd.km_post, nullptr, nullptr, g_p00.data(), nullptr,
                             g_p_mono.data(), nullptr, g_w_tilde.data(), 1e-15, 500);

    std::vector<double> g_W1(no_sz, 0.0);
    std::vector<double> g_W2(no2, 0.0);
    std::vector<double> g_R_in_1(no_sz, 0.0);
    std::vector<double> g_R_in_2(no2, 0.0);

    for (int i = 0; i < no; ++i) {
        g_W1[i] += g_D1[i];
        g_R_in_1[i] += g_D1[i];
        for (int j = 0; j < no; ++j) {
            size_t ij = i * no_sz + j;
            if (i != j) {
                double inv_d = 1.0 / fwd.denom_ij_post[ij];
                double gwt = g_w_tilde[ij];
                g_W2[ij] += gwt * inv_d;
                g_denom_ij[ij] -= gwt * (fwd.W2[ij] * inv_d) * inv_d;
            }
        }
    }
    for (int i = 0; i < no; ++i) {
        for (int j = 0; j < no; ++j) {
            double gd = g_denom_ij[i * no_sz + j];
            double g_D2_ij = gd * fwd.D2_post[j * no_sz + i];
            double g_D2_ji = gd * fwd.D2_post[i * no_sz + j];
            g_W1[i] += g_D2_ij;
            g_R_in_2[i * no_sz + j] += g_D2_ij;
            g_W1[j] += g_D2_ji;
            g_R_in_2[j * no_sz + i] += g_D2_ji;
        }
    }

    if (nv == 0) {
        for (int i = 0; i < no; ++i) {
            g_w.W1_v0[i] += g_W1[i];
            for (int j = 0; j < no; ++j) {
                if (i != j) g_w.W2_v0[i * no_sz + j] += g_W2[i * no_sz + j];
            }
        }
        return g_w;
    }

    VcavState g_st;
    g_st.m_v1.assign(nv_sz * no_sz, 0.0);
    g_st.m_v2.assign(nv_sz * no2, 0.0);
    g_st.m_1v.assign(no_sz * nv_sz, 0.0);
    g_st.m_2v.assign(no2 * nv_sz, 0.0);
    g_st.u_ij.assign(no2, 0.0);

    if (g_m_v1) for (size_t i = 0; i < g_st.m_v1.size(); ++i) g_st.m_v1[i] += g_m_v1[i];
    if (g_m_v2) for (size_t i = 0; i < g_st.m_v2.size(); ++i) g_st.m_v2[i] += g_m_v2[i];
    if (g_m_1v) for (size_t i = 0; i < g_st.m_1v.size(); ++i) g_st.m_1v[i] += g_m_1v[i];
    if (g_m_2v) for (size_t i = 0; i < g_st.m_2v.size(); ++i) g_st.m_2v[i] += g_m_2v[i];

    // Direct backprop of W1, W2 -> st_star and g_w
    const auto& st = fwd.st_star;
    for (int i = 0; i < no; ++i) {
        double gw1 = g_W1[i];
        g_w.W1_v0[i] += gw1;
        for (int a = 0; a < nv; ++a) {
            double m = st.m_v1[a * no_sz + i];
            g_st.m_v1[a * no_sz + i] += gw1 * (w.W1_v1[i * nv_sz + a] + fwd.l1_v2_post[i * nv_sz + a]);
            g_w.W1_v1[i * nv_sz + a] += gw1 * m;
            double* gW = g_w.W1_v2.data() + i * nv2 + a * nv_sz;
            for (int b = 0; b < nv; ++b) gW[b] += 0.5 * gw1 * m * st.m_v1[b * no_sz + i];
        }
    }
    for (int i = 0; i < no; ++i) {
        for (int j = 0; j < no; ++j) {
            if (i == j) continue;
            size_t ij = i * no_sz + j;
            double gw2 = g_W2[ij];
            size_t base = ij * nv_sz;
            g_w.W2_v0[ij] += gw2;
            for (int a = 0; a < nv; ++a) {
                double m = st.m_v2[a * no2 + ij];
                g_st.m_v2[a * no2 + ij] += gw2 * (w.W2_v1[base + a] + fwd.l2_v2_post[base + a]);
                g_w.W2_v1[base + a] += gw2 * m;
                double* gW = g_w.W2_v2.data() + ij * nv2 + a * nv_sz;
                for (int b = 0; b < nv; ++b) gW[b] += 0.5 * gw2 * m * st.m_v2[b * no2 + ij];
            }
        }
    }

    // Direct backprop of R_in_1_post, R_in_2_post (when use_v2_pauli) -> R_tot, R_I -> L1, L2 -> st_star & g_w
    if (fwd.use_v2_pauli) {
        std::vector<double> g_R_tot(nv_sz, 0.0), g_R_I(no_sz * nv_sz, 0.0);
        for (int k = 0; k < fwd.n_p; ++k) {
            int pk = fwd.n_c + k;
            int vk = fwd.n_e + k;
            if (fwd.R_tot[vk] > 0.0) g_R_tot[vk] += g_R_in_1[pk];
            for (int j = 0; j < no; ++j) {
                if (j == pk) continue;
                if (fwd.R_tot[vk] - fwd.R_I[j * nv_sz + vk] > 0.0) {
                    double g = g_R_in_2[pk * no_sz + j];
                    g_R_tot[vk] += g;
                    g_R_I[j * nv_sz + vk] -= g;
                }
            }
        }
        force_single_thread_blas();
        for (int i = 0; i < no; ++i) {
            std::vector<double> g_l1(nv, 0.0);
            for (int a = 0; a < nv; ++a) {
                double gl1 = g_R_tot[a] + g_R_I[i * nv_sz + a];
                g_st.m_1v[i * nv_sz + a] += gl1 * (w.W1_v1[i * nv_sz + a] + fwd.l1_v2_post[i * nv_sz + a]);
                double gi = gl1 * st.m_1v[i * nv_sz + a];
                g_l1[a] = gi;
                g_w.W1_v1[i * nv_sz + a] += gi;
            }
            std::vector<double> dm(nv, 0.0);
            cblas_dgemv(CblasRowMajor, CblasTrans, nv, nv, 1.0,
                        w.W1_v2.data() + i * nv2, nv, g_l1.data(), 1, 0.0, dm.data(), 1);
            for (int b = 0; b < nv; ++b) g_st.m_v1[b * no_sz + i] += dm[b];
            double* gW = g_w.W1_v2.data() + i * nv2;
            for (int a = 0; a < nv; ++a)
                for (int b = 0; b < nv; ++b)
                    gW[a * nv_sz + b] += g_l1[a] * st.m_v1[b * no_sz + i];
        }
        for (int i = 0; i < no; ++i) {
            for (int j = 0; j < no; ++j) {
                if (i == j) continue;
                size_t ij = i * no_sz + j;
                size_t base = ij * nv_sz;
                std::vector<double> g_l2(nv, 0.0);
                for (int a = 0; a < nv; ++a) {
                    double gl2 = 0.5 * g_R_tot[a] + g_R_I[i * nv_sz + a];
                    g_st.m_2v[base + a] += gl2 * (w.W2_v1[base + a] + fwd.l2_v2_post[base + a]);
                    double gi = gl2 * st.m_2v[base + a];
                    g_l2[a] = gi;
                    g_w.W2_v1[base + a] += gi;
                }
                std::vector<double> dm(nv, 0.0);
                cblas_dgemv(CblasRowMajor, CblasTrans, nv, nv, 1.0,
                            w.W2_v2.data() + ij * nv2, nv, g_l2.data(), 1, 0.0, dm.data(), 1);
                for (int b = 0; b < nv; ++b) g_st.m_v2[b * no2 + ij] += dm[b];
                double* gW = g_w.W2_v2.data() + ij * nv2;
                for (int a = 0; a < nv; ++a)
                    for (int b = 0; b < nv; ++b)
                        gW[a * nv_sz + b] += g_l2[a] * st.m_v2[b * no2 + ij];
            }
        }
    }

    // 2. Implicit Adjoint Fixed Point: (I - J_st^T) lam* = g_st
    StepCache step_cache;
    (void)vcav_step_eval(st, w, fwd.n_c, fwd.n_p, fwd.n_e, fwd.use_v2_pauli, &step_cache);

    VcavState lam = g_st;
    for (int it = 0; it < max_iter; ++it) {
        VcavState v_st = vcav_step_vjp(step_cache, st, w, lam, nullptr);
        double diff = 0.0;
        for (size_t i = 0; i < lam.m_v1.size(); ++i) {
            double nv_val = g_st.m_v1[i] + v_st.m_v1[i];
            diff = std::max(diff, std::abs(nv_val - lam.m_v1[i]));
            lam.m_v1[i] = 0.5 * lam.m_v1[i] + 0.5 * nv_val;
        }
        for (size_t i = 0; i < lam.m_v2.size(); ++i) {
            double nv_val = g_st.m_v2[i] + v_st.m_v2[i];
            diff = std::max(diff, std::abs(nv_val - lam.m_v2[i]));
            lam.m_v2[i] = 0.5 * lam.m_v2[i] + 0.5 * nv_val;
        }
        for (size_t i = 0; i < lam.m_1v.size(); ++i) {
            double nv_val = g_st.m_1v[i] + v_st.m_1v[i];
            diff = std::max(diff, std::abs(nv_val - lam.m_1v[i]));
            lam.m_1v[i] = 0.5 * lam.m_1v[i] + 0.5 * nv_val;
        }
        for (size_t i = 0; i < lam.m_2v.size(); ++i) {
            double nv_val = g_st.m_2v[i] + v_st.m_2v[i];
            diff = std::max(diff, std::abs(nv_val - lam.m_2v[i]));
            lam.m_2v[i] = 0.5 * lam.m_2v[i] + 0.5 * nv_val;
        }
        if (fwd.use_v2_pauli) {
            for (size_t i = 0; i < lam.u_ij.size(); ++i) {
                double nv_val = g_st.u_ij[i] + v_st.u_ij[i];
                diff = std::max(diff, std::abs(nv_val - lam.u_ij[i]));
                lam.u_ij[i] = 0.5 * lam.u_ij[i] + 0.5 * nv_val;
            }
        }
        if (diff <= tol) break;
    }

    // 3. Final weight gradient accumulation g_w += J_weights^T(lam*)
    (void)vcav_step_vjp(step_cache, st, w, lam, &g_w);
    return g_w;
}

}  // namespace pcfmt
