#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "pcfmt/cholesky.hpp"
#include "pcfmt/common.hpp"
#include "pcfmt/cuda_backend.hpp"
#include "pcfmt/ex2v.hpp"
#include "pcfmt/kikuchi.hpp"
#include "pcfmt/layer12.hpp"
#include "pcfmt/layer3.hpp"
#include "pcfmt/triples.hpp"
#include "pcfmt/vcav.hpp"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <omp.h>

namespace py = pybind11;

namespace {

using ArrF64 = py::array_t<double, py::array::c_style | py::array::forcecast>;
using ArrI64 = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
using ArrI32 = py::array_t<int32_t, py::array::c_style | py::array::forcecast>;
using ArrU8  = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;

py::array_t<double> make_np_f64(const std::vector<double>& v, const std::vector<py::ssize_t>& shape) {
    py::array_t<double> arr(shape);
    if (!v.empty()) {
        std::memcpy(arr.mutable_data(), v.data(), v.size() * sizeof(double));
    }
    return arr;
}

py::array_t<int64_t> make_np_i64_from_i32(const std::vector<int32_t>& v, const std::vector<py::ssize_t>& shape) {
    py::array_t<int64_t> arr(shape);
    auto* dst = arr.mutable_data();
    for (size_t i = 0; i < v.size(); ++i) dst[i] = static_cast<int64_t>(v[i]);
    return arr;
}

py::array_t<int64_t> make_np_i64_from_int(const std::vector<int>& v) {
    py::array_t<int64_t> arr({static_cast<py::ssize_t>(v.size())});
    auto* dst = arr.mutable_data();
    for (size_t i = 0; i < v.size(); ++i) dst[i] = static_cast<int64_t>(v[i]);
    return arr;
}

py::array_t<bool> make_np_bool_from_u8(const std::vector<uint8_t>& v, const std::vector<py::ssize_t>& shape) {
    py::array_t<bool> arr(shape);
    auto* dst = arr.mutable_data();
    for (size_t i = 0; i < v.size(); ++i) dst[i] = (v[i] != 0);
    return arr;
}

std::vector<double> dict_f64(const py::dict& d, const char* key, bool required = false) {
    if (!d.contains(key) || d[key].is_none()) {
        if (required) throw std::invalid_argument(std::string("Missing required key: ") + key);
        return {};
    }
    auto arr = ArrF64::ensure(d[key]);
    if (!arr) throw std::invalid_argument(std::string("Invalid float64 array for key: ") + key);
    const size_t n = static_cast<size_t>(arr.size());
    std::vector<double> out(n);
    if (n > 0) std::memcpy(out.data(), arr.data(), n * sizeof(double));
    return out;
}

std::vector<int32_t> dict_i32(const py::dict& d, const char* key, bool required = false) {
    if (!d.contains(key) || d[key].is_none()) {
        if (required) throw std::invalid_argument(std::string("Missing required key: ") + key);
        return {};
    }
    auto arr = ArrI32::ensure(d[key]);
    if (!arr) throw std::invalid_argument(std::string("Invalid int array for key: ") + key);
    const size_t n = static_cast<size_t>(arr.size());
    std::vector<int32_t> out(n);
    if (n > 0) std::memcpy(out.data(), arr.data(), n * sizeof(int32_t));
    return out;
}

std::vector<uint8_t> dict_u8(const py::dict& d, const char* key, bool required = false) {
    if (!d.contains(key) || d[key].is_none()) {
        if (required) throw std::invalid_argument(std::string("Missing required key: ") + key);
        return {};
    }
    auto arr = ArrU8::ensure(d[key]);
    if (!arr) throw std::invalid_argument(std::string("Invalid bool/uint8 array for key: ") + key);
    const size_t n = static_cast<size_t>(arr.size());
    std::vector<uint8_t> out(n);
    if (n > 0) std::memcpy(out.data(), arr.data(), n * sizeof(uint8_t));
    return out;
}

int dict_shape(const py::dict& d, const char* key, int axis) {
    if (!d.contains(key) || d[key].is_none()) return 0;
    auto arr = py::array::ensure(d[key]);
    if (!arr || axis >= arr.ndim()) return 0;
    return static_cast<int>(arr.shape(axis));
}

int dict_int(const py::dict& d, const char* key, int def = 0) {
    if (!d.contains(key) || d[key].is_none()) return def;
    return d[key].cast<int>();
}

bool dict_bool(const py::dict& d, const char* key, bool def = false) {
    if (!d.contains(key) || d[key].is_none()) return def;
    return d[key].cast<bool>();
}

double dict_double(const py::dict& d, const char* key, double def = 0.0) {
    if (!d.contains(key) || d[key].is_none()) return def;
    return d[key].cast<double>();
}

pcfmt::Layer3System parse_layer3_system(const py::dict& d) {
    pcfmt::Layer3System s;
    s.n_dyn     = dict_int(d, "n_dyn");
    s.n_A_end   = dict_int(d, "n_A_end");
    s.n_occ     = dict_int(d, "n_occ");
    s.n_virt    = dict_int(d, "n_virt");
    s.n_e       = dict_int(d, "n_e");
    s.n_c       = dict_int(d, "n_c");
    s.n_p       = dict_int(d, "n_p");
    s.n_fp      = dict_int(d, "n_fp");
    s.n_m0      = dict_int(d, "n_m0");
    s.n_m1      = dict_int(d, "n_m1");
    s.v1_compat = dict_bool(d, "v1_compat", false);

    s.v_vec       = dict_f64(d, "v_vec", true);
    s.h_diag_vec  = dict_f64(d, "h_diag_vec", true);
    s.w_scale_vec = dict_f64(d, "w_scale_vec");
    s.v_eta       = dict_f64(d, "v_eta");

    s.is_o1 = dict_u8(d, "is_o1", true);
    s.o_i   = dict_i32(d, "o_i", true);
    s.o_j   = dict_i32(d, "o_j", true);
    s.v_len = dict_i32(d, "v_len", true);
    s.v_a   = dict_i32(d, "v_a", true);
    s.v_b   = dict_i32(d, "v_b", true);

    s.fp_is1     = dict_u8(d, "fp_is1");
    s.fp_oi      = dict_i32(d, "fp_oi");
    s.fp_oj      = dict_i32(d, "fp_oj");
    s.fp_dnu_len = dict_i32(d, "fp_dnu_len");
    s.fp_dnu_0   = dict_i32(d, "fp_dnu_0");
    s.fp_dnu_1   = dict_i32(d, "fp_dnu_1");
    s.fp_dmu_len = dict_i32(d, "fp_dmu_len");
    s.fp_dmu_0   = dict_i32(d, "fp_dmu_0");
    s.fp_dmu_1   = dict_i32(d, "fp_dmu_1");

    s.m0_fp  = dict_i32(d, "m0_fp");
    s.m1_fp  = dict_i32(d, "m1_fp");
    s.d0_src = dict_i32(d, "d0_src");
    s.d0_m   = dict_i32(d, "d0_m");
    s.d0_a   = dict_i32(d, "d0_a");
    s.o0_src = dict_i32(d, "o0_src");
    s.o0_m   = dict_i32(d, "o0_m");
    s.o0_a   = dict_i32(d, "o0_a");
    s.o0_b   = dict_i32(d, "o0_b");
    s.o1_src = dict_i32(d, "o1_src");
    s.o1_m   = dict_i32(d, "o1_m");
    s.o1_a   = dict_i32(d, "o1_a");
    s.o1_b   = dict_i32(d, "o1_b");

    s.V_mat   = dict_f64(d, "V_mat");
    s.G_plus  = dict_f64(d, "G_plus");
    s.G_minus = dict_f64(d, "G_minus");
    s.D_plus  = dict_f64(d, "D_plus");
    s.D_minus = dict_f64(d, "D_minus");
    s.K_xxxd  = dict_f64(d, "K_xxxd");
    s.K_xxxx  = dict_f64(d, "K_xxxx");

    s.sh0_m1  = dict_i32(d, "sh0_m1");
    s.sh0_m2  = dict_i32(d, "sh0_m2");
    s.sh0_val = dict_f64(d, "sh0_val");
    s.sh1_m1  = dict_i32(d, "sh1_m1");
    s.sh1_m2  = dict_i32(d, "sh1_m2");
    s.sh1_val = dict_f64(d, "sh1_val");

    s.ov0_m1 = dict_i32(d, "ov0_m1");
    s.ov0_m2 = dict_i32(d, "ov0_m2");
    s.ov0_wt = dict_f64(d, "ov0_wt");
    s.ov0_M  = dict_f64(d, "ov0_M");
    s.ov1_m1 = dict_i32(d, "ov1_m1");
    s.ov1_m2 = dict_i32(d, "ov1_m2");
    s.ov1_wt = dict_f64(d, "ov1_wt");
    s.ov1_M  = dict_f64(d, "ov1_M");

    s.st_m0 = dict_i32(d, "st_m0");
    s.st_m1 = dict_i32(d, "st_m1");
    s.st_M  = dict_f64(d, "st_M");

    s.h_oo0 = dict_f64(d, "h_oo0");
    s.h_oo1 = dict_f64(d, "h_oo1");

    s.b1a_m0     = dict_i32(d, "b1a_m0");
    s.b1a_grp    = dict_i32(d, "b1a_grp");
    s.b1a_w0     = dict_f64(d, "b1a_w0");
    s.b1a_b1_idx = dict_i32(d, "b1a_b1_idx");
    s.b1a_F      = dict_f64(d, "b1a_F");
    s.b1a_eri    = dict_f64(d, "b1a_eri");

    s.da_d_idx = dict_i32(d, "da_d_idx");
    s.da_m0    = dict_i32(d, "da_m0");
    s.da_H     = dict_f64(d, "da_H");

    s.pta_pt_idx = dict_i32(d, "pta_pt_idx");
    s.pta_m0     = dict_i32(d, "pta_m0");
    s.pta_I      = dict_i32(d, "pta_I");
    s.pta_J      = dict_i32(d, "pta_J");
    s.pta_H      = dict_f64(d, "pta_H");

    s.bso_r       = dict_i32(d, "bso_r");
    s.bso_c       = dict_i32(d, "bso_c");
    s.bso_vu      = dict_i32(d, "bso_vu");
    s.bso_h       = dict_f64(d, "bso_h");
    s.bdo_r       = dict_i32(d, "bdo_r");
    s.bdo_c       = dict_i32(d, "bdo_c");
    s.bdo_h       = dict_f64(d, "bdo_h");
    s.bdo_dnu_len = dict_i32(d, "bdo_dnu_len");
    s.bdo_dnu_0   = dict_i32(d, "bdo_dnu_0");
    s.bdo_dnu_1   = dict_i32(d, "bdo_dnu_1");
    s.bdo_dmu_len = dict_i32(d, "bdo_dmu_len");
    s.bdo_dmu_0   = dict_i32(d, "bdo_dmu_0");
    s.bdo_dmu_1   = dict_i32(d, "bdo_dmu_1");
    s.bdo_vlen    = dict_i32(d, "bdo_vlen");
    s.bdo_va      = dict_i32(d, "bdo_va");

    s.b2t_np       = dict_shape(d, "b2t_idx", 0);
    s.b2t_idx      = dict_i32(d, "b2t_idx");
    s.H_tt_tri_b2a = dict_f64(d, "H_tt_tri_b2a");

    s.n_pair_pp   = dict_shape(d, "b2b2_idx", 0);
    s.b2b2_idx    = dict_i32(d, "b2b2_idx");
    s.b2b2_oI     = dict_i32(d, "b2b2_oI");
    s.b2b2_oJ     = dict_i32(d, "b2b2_oJ");
    s.b2b2_H_same = dict_f64(d, "b2b2_H_same");
    s.b2b2_H_off  = dict_f64(d, "b2b2_H_off");

    s.ca0_c_idx = dict_i32(d, "ca0_c_idx");
    s.ca0_m0    = dict_i32(d, "ca0_m0");
    s.ca0_H     = dict_f64(d, "ca0_H");
    s.ca1_c_idx = dict_i32(d, "ca1_c_idx");
    s.ca1_m1    = dict_i32(d, "ca1_m1");
    s.ca1_H     = dict_f64(d, "ca1_H");

    s.b2aA0_m    = dict_i32(d, "b2aA0_m");
    s.b2aA0_pair = dict_i32(d, "b2aA0_pair");
    s.b2aA0_1b   = dict_f64(d, "b2aA0_1b");
    s.b2aA1_m    = dict_i32(d, "b2aA1_m");
    s.b2aA1_pair = dict_i32(d, "b2aA1_pair");
    s.b2aA1_1b   = dict_f64(d, "b2aA1_1b");

    s.n_pair_orbs_scan = dict_shape(d, "eri_pair_vc3", 0);
    s.b2a0_mk          = dict_shape(d, "b2a0_m", 1);
    s.b2a1_mk          = dict_shape(d, "b2a1_m", 1);
    s.eri_pair_vc3     = dict_f64(d, "eri_pair_vc3");
    s.K_sh0            = dict_f64(d, "K_sh0");
    s.K_sh1            = dict_f64(d, "K_sh1");
    s.b2a0_m           = dict_i32(d, "b2a0_m");
    s.b2a0_pair        = dict_i32(d, "b2a0_pair");
    s.b2a0_w           = dict_f64(d, "b2a0_w");
    s.b2a1_m           = dict_i32(d, "b2a1_m");
    s.b2a1_pair        = dict_i32(d, "b2a1_pair");
    s.b2a1_w           = dict_f64(d, "b2a1_w");

    s.b2s_ring_np   = dict_shape(d, "b2s_ring_idx", 0);
    s.b2s_ring_idx  = dict_i32(d, "b2s_ring_idx");
    s.H_ring_3d     = dict_f64(d, "H_ring_3d");
    s.b2s2_ring_np  = dict_shape(d, "b2s2_ring_idx", 0);
    s.b2s2_ring_idx = dict_i32(d, "b2s2_ring_idx");
    s.H_ring_s2_2d  = dict_f64(d, "H_ring_s2_2d");

    s.n_b2s2_dir   = dict_shape(d, "b2s2_dir_idx", 0);
    s.b2s2_dir_idx = dict_i32(d, "b2s2_dir_idx");
    s.b2s2_dir_oI  = dict_i32(d, "b2s2_dir_oI");
    s.b2s2_dir_oJ  = dict_i32(d, "b2s2_dir_oJ");
    s.b2s2_H_same  = dict_f64(d, "b2s2_H_same");
    s.b2s2_H_off   = dict_f64(d, "b2s2_H_off");

    s.n_b23p      = dict_shape(d, "b23p_idxL", 0);
    s.b23p_idxL   = dict_i32(d, "b23p_idxL");
    s.b23p_idxR   = dict_i32(d, "b23p_idxR");
    s.b23p_gJ     = dict_i32(d, "b23p_gJ");
    s.b23p_gK     = dict_i32(d, "b23p_gK");
    s.b23p_H_same = dict_f64(d, "b23p_H_same");
    s.b23p_H_off  = dict_f64(d, "b23p_H_off");

    s.n_b2s23p      = dict_shape(d, "b2s23p_idxL", 0);
    s.b2s23p_idxL   = dict_i32(d, "b2s23p_idxL");
    s.b2s23p_idxR   = dict_i32(d, "b2s23p_idxR");
    s.b2s23p_gJ     = dict_i32(d, "b2s23p_gJ");
    s.b2s23p_gK     = dict_i32(d, "b2s23p_gK");
    s.b2s23p_H_same = dict_f64(d, "b2s23p_H_same");
    s.b2s23p_H_off  = dict_f64(d, "b2s23p_H_off");

    s.n_r3_ch   = dict_shape(d, "r3_1v_idx", 0);
    s.r3_1v_idx = dict_i32(d, "r3_1v_idx");
    s.r3_1v_wt  = dict_f64(d, "r3_1v_wt");
    s.r3_1b0_m  = dict_i32(d, "r3_1b0_m");
    s.r3_1b0_ch = dict_i32(d, "r3_1b0_ch");
    s.r3_1b0_fp = dict_i32(d, "r3_1b0_fp");
    s.r3_1b0_K  = dict_f64(d, "r3_1b0_K");
    s.r3_1b1_m  = dict_i32(d, "r3_1b1_m");
    s.r3_1b1_ch = dict_i32(d, "r3_1b1_ch");
    s.r3_1b1_fp = dict_i32(d, "r3_1b1_fp");
    s.r3_1b1_K  = dict_f64(d, "r3_1b1_K");

    s.n_r3_scan_x = dict_shape(d, "eri_r3_vc3", 0);
    s.r3_2b0_mk   = dict_shape(d, "r3_2b0_m", 1);
    s.r3_2b1_mk   = dict_shape(d, "r3_2b1_m", 1);
    s.eri_r3_vc3  = dict_f64(d, "eri_r3_vc3");
    s.K_r3_sh0    = dict_f64(d, "K_r3_sh0");
    s.K_r3_sh1    = dict_f64(d, "K_r3_sh1");
    s.r3_2b0_m    = dict_i32(d, "r3_2b0_m");
    s.r3_2b0_ch   = dict_i32(d, "r3_2b0_ch");
    s.r3_2b0_w    = dict_f64(d, "r3_2b0_w");
    s.r3_2b1_m    = dict_i32(d, "r3_2b1_m");
    s.r3_2b1_ch   = dict_i32(d, "r3_2b1_ch");
    s.r3_2b1_w    = dict_f64(d, "r3_2b1_w");

    s.a1b2_m0   = dict_i32(d, "a1b2_m0");
    s.a1b2_pair = dict_i32(d, "a1b2_pair");
    s.a1b2_K    = dict_f64(d, "a1b2_K");
    s.io0_m1    = dict_i32(d, "io0_m1");
    s.io0_m2    = dict_i32(d, "io0_m2");
    s.io0_M     = dict_f64(d, "io0_M");
    s.io1_m0    = dict_i32(d, "io1_m0");
    s.io1_m1    = dict_i32(d, "io1_m1");
    s.io1_M     = dict_f64(d, "io1_M");

    return s;
}

py::dict vcav_result_to_dict(const pcfmt::VcavResult& r) {
    const py::ssize_t no = r.n_occ;
    const py::ssize_t nv = r.n_virt;
    py::dict d;
    d["m_v1"]    = make_np_f64(r.st_star.m_v1, {nv, no});
    d["m_v2"]    = make_np_f64(r.st_star.m_v2, {nv, no, no});
    d["m_1v"]    = make_np_f64(r.st_star.m_1v, {no, nv});
    d["m_2v"]    = make_np_f64(r.st_star.m_2v, {no, no, nv});
    d["p_bar_1"] = make_np_f64(r.p_bar_1, {no});
    d["p_bar_2"] = make_np_f64(r.p_bar_2, {no, no});
    d["u_ij"]    = make_np_f64(r.u_ij, {no, no});
    d["u_k_ij"]  = make_np_f64(r.u_k_ij, {no, no, no});
    d["p00"]     = make_np_f64(r.p00, {no, no});
    d["p_mono"]  = make_np_f64(r.p_mono, {no});
    d["W1"]      = make_np_f64(r.W1, {no});
    d["W2"]      = make_np_f64(r.W2, {no, no});
    d["R_tot"]   = make_np_f64(r.R_tot, {nv});
    d["R_I"]     = make_np_f64(r.R_I, {no, nv});
    d["L2"]      = make_np_f64(r.L2, {no, no, nv});
    return d;
}

}  // namespace

PYBIND11_MODULE(_pcfmt_cpp, m) {
    m.doc() = "PC-FMT v2 + Intruder-Free PC-FMT(T) C++20/OpenMP/BLAS(+CUDA FP64) production kernel";

    // --- 1. Introspection & Threading ---
    m.def("has_cuda", &pcfmt::cuda_is_available, "Return True if CUDA/cuBLAS FP64 backend is compiled and a GPU is available.");
    m.def("cuda_device_name", &pcfmt::cuda_device_name, "Return active CUDA device name or empty string.");
    m.def("set_num_threads", &pcfmt::set_num_threads, py::arg("n"), "Set deterministic OpenMP thread count (0 = OpenMP default).");
    m.def("get_num_threads", &pcfmt::get_num_threads, "Return current deterministic OpenMP thread count.");
    m.def("build_info", []() {
        const auto ci = pcfmt::get_cuda_device_info();
        py::dict info;
        info["version"]        = "2.0.0";
        info["cxx_standard"]   = 20;
        info["blas"]           = PCFMT_BLAS_NAME;
        info["openmp"]         = true;
        info["max_threads"]    = omp_get_max_threads();
        info["num_threads"]    = pcfmt::get_num_threads();
        info["cuda_compiled"]  = ci.compiled;
        info["cuda_available"] = ci.available;
        info["cuda_device"]    = ci.device_name;
        info["cuda_sm_count"]  = ci.sm_count;
        info["cuda_cc"]        = ci.available ? (std::to_string(ci.cc_major) + "." + std::to_string(ci.cc_minor)) : "";
        info["cuda_mem_mb"]    = ci.total_mem_mb;
        return info;
    }, "Return C++20/BLAS/OpenMP/CUDA build and runtime configuration dictionary.");

    // --- 2. Cholesky ERI ---
    m.def("cholesky_eri_exact", [](ArrF64 eri_ao, double tol, int pad_multiple) {
        if (eri_ao.ndim() != 4 || eri_ao.shape(0) != eri_ao.shape(1) ||
            eri_ao.shape(0) != eri_ao.shape(2) || eri_ao.shape(0) != eri_ao.shape(3)) {
            throw std::invalid_argument("eri_ao must have shape (M, M, M, M)");
        }
        const int n_ao = static_cast<int>(eri_ao.shape(0));
        pcfmt::CholeskyResult res;
        {
            py::gil_scoped_release release;
            res = pcfmt::cholesky_eri_exact(eri_ao.data(), n_ao, tol, pad_multiple);
        }
        return make_np_f64(res.B_ao, {res.n_chol, res.n_ao, res.n_ao});
    }, py::arg("eri_ao"), py::arg("tol") = 1e-15, py::arg("pad_multiple") = 1);

    m.def("mo_eri_from_cholesky", [](ArrF64 B_ao, ArrF64 C) {
        if (B_ao.ndim() != 3 || C.ndim() != 2 || B_ao.shape(1) != B_ao.shape(2) || B_ao.shape(1) != C.shape(0)) {
            throw std::invalid_argument("B_ao must be (n_chol, M, M) and C must be (M, n_mo)");
        }
        const int n_chol = static_cast<int>(B_ao.shape(0));
        const int n_ao   = static_cast<int>(B_ao.shape(1));
        const int n_mo   = static_cast<int>(C.shape(1));
        pcfmt::MoEriResult res;
        {
            py::gil_scoped_release release;
            res = pcfmt::mo_eri_from_cholesky(B_ao.data(), n_chol, n_ao, C.data(), n_mo);
        }
        auto B_mo   = make_np_f64(res.B_mo, {res.n_chol, res.n_mo, res.n_mo});
        auto eri_mo = make_np_f64(res.eri_mo, {res.n_mo, res.n_mo, res.n_mo, res.n_mo});
        return py::make_tuple(B_mo, eri_mo);
    }, py::arg("B_ao"), py::arg("C"));

    // --- 3. Kikuchi-3 & Virtual Cavity v2 ---
    m.def("kikuchi3_marginals", [](ArrF64 w, double tol, int max_iter) {
        if (w.ndim() != 2 || w.shape(0) != w.shape(1)) {
            throw std::invalid_argument("w must have shape (n, n)");
        }
        const int n = static_cast<int>(w.shape(0));
        pcfmt::Kikuchi3Result<double> r;
        {
            py::gil_scoped_release release;
            r = pcfmt::kikuchi3_forward<double>(w.data(), n, tol, max_iter);
        }
        py::dict d;
        d["u_ij"]   = make_np_f64(r.u_ij, {n, n});
        d["u_k_ij"] = make_np_f64(r.u_k_ij, {n, n, n});
        d["p00"]    = make_np_f64(r.p00, {n, n});
        d["p_edge"] = make_np_f64(r.p_edge, {n, n});
        d["p_mono"] = make_np_f64(r.p_mono, {n});
        d["p000"]   = make_np_f64(r.p000, {n, n, n});
        return d;
    }, py::arg("w"), py::arg("tol") = 1e-15, py::arg("max_iter") = 500);

    m.def("solve_virtual_cavity_v2", [](
        ArrF64 W1_v0, ArrF64 W1_v1, ArrF64 W1_v2,
        ArrF64 W2_v0, ArrF64 W2_v1, ArrF64 W2_v2,
        int n_c, int n_p, int n_e,
        bool v1_compat, double tol, int max_iter
    ) {
        pcfmt::VcavWeights w;
        w.n_occ  = static_cast<int>(W1_v0.shape(0));
        w.n_virt = (W1_v1.ndim() >= 2) ? static_cast<int>(W1_v1.shape(1)) : 0;
        w.W1_v0.assign(W1_v0.data(), W1_v0.data() + W1_v0.size());
        w.W1_v1.assign(W1_v1.data(), W1_v1.data() + W1_v1.size());
        w.W1_v2.assign(W1_v2.data(), W1_v2.data() + W1_v2.size());
        w.W2_v0.assign(W2_v0.data(), W2_v0.data() + W2_v0.size());
        w.W2_v1.assign(W2_v1.data(), W2_v1.data() + W2_v1.size());
        w.W2_v2.assign(W2_v2.data(), W2_v2.data() + W2_v2.size());
        pcfmt::VcavResult res;
        {
            py::gil_scoped_release release;
            res = pcfmt::vcav_forward(w, n_c, n_p, n_e, v1_compat, tol, max_iter);
        }
        return vcav_result_to_dict(res);
    }, py::arg("W1_v0"), py::arg("W1_v1"), py::arg("W1_v2"),
       py::arg("W2_v0"), py::arg("W2_v1"), py::arg("W2_v2"),
       py::arg("n_c"), py::arg("n_p"), py::arg("n_e"),
       py::arg("v1_compat") = false, py::arg("tol") = 1e-14, py::arg("max_iter") = 250);

    // --- 4. Layer 1+2 Engine ---
    py::class_<pcfmt::Layer12Engine>(m, "Layer12Engine")
        .def(py::init([](ArrF64 h_ao, ArrF64 B_ao, double e_nuc,
                         int n_mo, int n_alpha, int n_beta,
                         int n_c, int n_p, int n_s, int n_e) {
            if (h_ao.ndim() != 2 || h_ao.shape(0) != n_mo || h_ao.shape(1) != n_mo) {
                throw std::invalid_argument("h_ao must have shape (n_mo, n_mo)");
            }
            if (B_ao.ndim() != 3 || B_ao.shape(1) != n_mo || B_ao.shape(2) != n_mo) {
                throw std::invalid_argument("B_ao must have shape (n_chol, n_mo, n_mo)");
            }
            const int n_chol = static_cast<int>(B_ao.shape(0));
            return std::make_unique<pcfmt::Layer12Engine>(
                h_ao.data(), B_ao.data(), n_chol, e_nuc,
                n_mo, n_alpha, n_beta, n_c, n_p, n_s, n_e
            );
        }), py::arg("h_ao"), py::arg("B_ao"), py::arg("e_nuc"),
            py::arg("n_mo"), py::arg("n_alpha"), py::arg("n_beta"),
            py::arg("n_c"), py::arg("n_p"), py::arg("n_s"), py::arg("n_e"))
        .def_property_readonly("n_mo", &pcfmt::Layer12Engine::n_mo)
        .def_property_readonly("n_act", &pcfmt::Layer12Engine::n_act)
        .def_property_readonly("n_p", &pcfmt::Layer12Engine::n_p)
        .def_property_readonly("n_tt", &pcfmt::Layer12Engine::n_tt)
        .def_property_readonly("n_kap", &pcfmt::Layer12Engine::n_kap)
        .def_property_readonly("n_tot", &pcfmt::Layer12Engine::n_tot)
        .def_property_readonly("ku", [](const pcfmt::Layer12Engine& self) { return make_np_i64_from_int(self.ku()); })
        .def_property_readonly("kv", [](const pcfmt::Layer12Engine& self) { return make_np_i64_from_int(self.kv()); })
        .def("value_and_grad", [](const pcfmt::Layer12Engine& self, ArrF64 p, ArrF64 C0) {
            if (p.size() != self.n_tot()) throw std::invalid_argument("p has wrong length");
            if (C0.ndim() != 2 || C0.shape(0) != self.n_mo() || C0.shape(1) != self.n_mo()) {
                throw std::invalid_argument("C0 must have shape (n_mo, n_mo)");
            }
            std::pair<double, std::vector<double>> res;
            {
                py::gil_scoped_release release;
                res = self.value_and_grad(p.data(), C0.data());
            }
            return py::make_tuple(res.first, make_np_f64(res.second, {self.n_tot()}));
        }, py::arg("p"), py::arg("C0"))
        .def("hvp", [](const pcfmt::Layer12Engine& self, ArrF64 p, ArrF64 v, ArrF64 C0) {
            if (p.size() != self.n_tot() || v.size() != self.n_tot()) {
                throw std::invalid_argument("p and v must have length n_tot");
            }
            std::vector<double> hv;
            {
                py::gil_scoped_release release;
                hv = self.hvp(p.data(), v.data(), C0.data());
            }
            return make_np_f64(hv, {self.n_tot()});
        }, py::arg("p"), py::arg("v"), py::arg("C0"))
        .def("diag_precond", [](const pcfmt::Layer12Engine& self, ArrF64 C0, ArrF64 theta, ArrF64 c_tt) {
            std::vector<double> hd;
            {
                py::gil_scoped_release release;
                hd = self.diag_precond(C0.data(), theta.data(), c_tt.data());
            }
            return make_np_f64(hd, {self.n_tot()});
        }, py::arg("C0"), py::arg("theta"), py::arg("c_tt"))
        .def("build_rdms", [](const pcfmt::Layer12Engine& self, ArrF64 h1e, ArrF64 eri, ArrF64 theta, ArrF64 c_tt) {
            pcfmt::Layer12RdmResult r;
            {
                py::gil_scoped_release release;
                r = self.build_rdms(h1e.data(), eri.data(), theta.data(), c_tt.data());
            }
            const py::ssize_t nm = r.n_mo;
            const py::ssize_t na = r.n_act;
            const py::ssize_t np = r.n_p;
            py::dict d;
            d["e0"]          = r.e0;
            d["e_spin"]      = r.e_spin;
            d["e_spin_rdm"]  = r.e_spin_rdm;
            d["s2_spin"]     = r.s2_spin;
            d["v_tt"]        = make_np_f64(r.v_tt, {np, np});
            d["h_tt_diag"]   = make_np_f64(r.h_tt_diag, {np, np});
            d["h_tt_tri_jk"] = make_np_f64(r.h_tt_tri_jk, {np, np});
            d["p00"]         = make_np_f64(r.p00, {np, np});
            d["p_edge"]      = make_np_f64(r.p_edge, {np, np});
            d["p_mono"]      = make_np_f64(r.p_mono, {np});
            d["p000"]        = make_np_f64(r.p000, {np, np, np});
            d["n_as"]        = make_np_f64(r.n_as, {nm});
            d["n_bs"]        = make_np_f64(r.n_bs, {nm});
            d["gam_s"]       = make_np_f64(r.gam_s, {nm});
            d["Gamma_s_act"] = make_np_f64(r.Gamma_s_act, {na, na, na, na});
            d["f_gen"]       = make_np_f64(r.f_gen, {nm, nm});
            d["f_virt_avg"]  = make_np_f64(r.f_virt_avg, {nm, nm});
            d["f_virt_a"]    = make_np_f64(r.f_virt_a, {nm, nm});
            d["f_virt_b"]    = make_np_f64(r.f_virt_b, {nm, nm});
            return d;
        }, py::arg("h1e"), py::arg("eri"), py::arg("theta"), py::arg("c_tt"));

    // --- 5. EX2-V ---
    m.def("ex2v_value_and_grad_kappa", [](ArrF64 M, ArrF64 C_act, ArrF64 B_ao) {
        if (M.ndim() != 2 || C_act.ndim() != 2 || B_ao.ndim() != 3) {
            throw std::invalid_argument("Invalid shapes for ex2v_value_and_grad_kappa");
        }
        const int n_ao   = static_cast<int>(M.shape(0));
        const int n_e    = static_cast<int>(M.shape(1));
        const int n_act  = static_cast<int>(C_act.shape(1));
        const int n_chol = static_cast<int>(B_ao.shape(0));
        std::pair<double, std::vector<double>> res;
        {
            py::gil_scoped_release release;
            res = pcfmt::ex2v_value_and_grad_kappa(M.data(), n_ao, n_e, C_act.data(), n_act, B_ao.data(), n_chol);
        }
        return py::make_tuple(res.first, make_np_f64(res.second, {static_cast<py::ssize_t>(res.second.size())}));
    }, py::arg("M"), py::arg("C_act"), py::arg("B_ao"));

    m.def("ex2v_cayley_value_and_grad", [](ArrF64 kap, ArrF64 Bee_c, ArrF64 Bea_tc) {
        const int n_c_ee = static_cast<int>(Bee_c.shape(0));
        const int n_ek   = static_cast<int>(Bee_c.shape(1));
        const int n_c_ea = static_cast<int>(Bea_tc.shape(0));
        const int n_act  = static_cast<int>(Bea_tc.shape(1));
        std::pair<double, std::vector<double>> res;
        {
            py::gil_scoped_release release;
            res = pcfmt::ex2v_cayley_value_and_grad(
                kap.data(), n_ek, Bee_c.data(), n_c_ee, Bea_tc.data(), n_c_ea, n_act
            );
        }
        return py::make_tuple(res.first, make_np_f64(res.second, {static_cast<py::ssize_t>(res.second.size())}));
    }, py::arg("kap"), py::arg("Bee_c"), py::arg("Bea_tc"));

    // --- 6. Layer 3 Engine & Fast Builders ---
    py::class_<pcfmt::Layer3Engine>(m, "Layer3Engine")
        .def(py::init([](const py::dict& sys_mf, bool use_cuda) {
            auto sys = parse_layer3_system(sys_mf);
            py::gil_scoped_release release;
            return std::make_unique<pcfmt::Layer3Engine>(std::move(sys), use_cuda);
        }), py::arg("sys_mf"), py::arg("use_cuda") = false)
        .def_property_readonly("n_dyn", &pcfmt::Layer3Engine::n_dyn)
        .def_property_readonly("using_cuda", &pcfmt::Layer3Engine::using_cuda)
        .def("value_and_grad", [](const pcfmt::Layer3Engine& self, ArrF64 C_dyn) {
            if (C_dyn.size() != self.n_dyn()) {
                throw std::invalid_argument("C_dyn has wrong length");
            }
            std::pair<double, std::vector<double>> res;
            {
                py::gil_scoped_release release;
                res = self.value_and_grad(C_dyn.data());
            }
            return py::make_tuple(res.first, make_np_f64(res.second, {self.n_dyn()}));
        }, py::arg("C_dyn"))
        .def("cavity_state", [](const pcfmt::Layer3Engine& self, ArrF64 C_dyn) {
            if (C_dyn.size() != self.n_dyn()) {
                throw std::invalid_argument("C_dyn has wrong length");
            }
            pcfmt::Layer3CavityState st;
            {
                py::gil_scoped_release release;
                st = self.cavity_state(C_dyn.data());
            }
            py::dict d = vcav_result_to_dict(st.vcav);
            d["P_vac"] = make_np_f64(st.P_vac, {self.n_dyn()});
            return d;
        }, py::arg("C_dyn"));

    m.def("pack_classA_csfs_fast", [](
        ArrI32 blk_sigma, ArrI32 blk_o_len, ArrI32 blk_o0, ArrI32 blk_o1,
        ArrI32 blk_base_mode, ArrI32 blk_n_al, ArrI32 blk_n_vp,
        ArrI32 blk_vp_offset, ArrI32 blk_v_offset,
        ArrI32 va_all, ArrI32 vb_all, ArrF64 v_blk_all, ArrF64 diag_all
    ) {
        const int n_blocks = static_cast<int>(blk_sigma.size());
        pcfmt::ClassAFastPack p;
        {
            py::gil_scoped_release release;
            p = pcfmt::pack_classA_csfs_fast(
                n_blocks,
                blk_sigma.data(), blk_o_len.data(), blk_o0.data(), blk_o1.data(),
                blk_base_mode.data(), blk_n_al.data(), blk_n_vp.data(),
                blk_vp_offset.data(), blk_v_offset.data(),
                va_all.data(), vb_all.data(), v_blk_all.data(), diag_all.data()
            );
        }
        py::dict d;
        d["n_A"]        = p.n_A;
        d["v_vec"]      = make_np_f64(p.v_vec, {p.n_A});
        d["h_diag_vec"] = make_np_f64(p.h_diag_vec, {p.n_A});
        d["is_o1"]      = make_np_bool_from_u8(p.is_o1, {p.n_A});
        d["o_i"]        = make_np_i64_from_i32(p.o_i, {p.n_A});
        d["o_j"]        = make_np_i64_from_i32(p.o_j, {p.n_A});
        d["v_len"]      = make_np_i64_from_i32(p.v_len, {p.n_A});
        d["v_a"]        = make_np_i64_from_i32(p.v_a, {p.n_A});
        d["v_b"]        = make_np_i64_from_i32(p.v_b, {p.n_A});
        d["d0_src"]     = make_np_i64_from_i32(p.d0_src, {static_cast<py::ssize_t>(p.d0_src.size())});
        d["d0_m"]       = make_np_i64_from_i32(p.d0_m, {static_cast<py::ssize_t>(p.d0_m.size())});
        d["d0_a"]       = make_np_i64_from_i32(p.d0_a, {static_cast<py::ssize_t>(p.d0_a.size())});
        d["o0_src"]     = make_np_i64_from_i32(p.o0_src, {static_cast<py::ssize_t>(p.o0_src.size())});
        d["o0_m"]       = make_np_i64_from_i32(p.o0_m, {static_cast<py::ssize_t>(p.o0_m.size())});
        d["o0_a"]       = make_np_i64_from_i32(p.o0_a, {static_cast<py::ssize_t>(p.o0_a.size())});
        d["o0_b"]       = make_np_i64_from_i32(p.o0_b, {static_cast<py::ssize_t>(p.o0_b.size())});
        d["o1_src"]     = make_np_i64_from_i32(p.o1_src, {static_cast<py::ssize_t>(p.o1_src.size())});
        d["o1_m"]       = make_np_i64_from_i32(p.o1_m, {static_cast<py::ssize_t>(p.o1_m.size())});
        d["o1_a"]       = make_np_i64_from_i32(p.o1_a, {static_cast<py::ssize_t>(p.o1_a.size())});
        d["o1_b"]       = make_np_i64_from_i32(p.o1_b, {static_cast<py::ssize_t>(p.o1_b.size())});
        return d;
    });

    m.def("build_vvvv_tensors_fast", [](ArrF64 eri, ArrI32 v_orbs) {
        if (eri.ndim() != 4) throw std::invalid_argument("eri must be 4D");
        const int n_mo = static_cast<int>(eri.shape(0));
        const int nv   = static_cast<int>(v_orbs.size());
        pcfmt::VVVVPack vp;
        {
            py::gil_scoped_release release;
            vp = pcfmt::build_vvvv_tensors_fast(eri.data(), n_mo, v_orbs.data(), nv);
        }
        py::dict d;
        d["V_mat"]   = make_np_f64(vp.V_mat, {nv * nv, nv * nv});
        d["G_plus"]  = make_np_f64(vp.G_plus, {nv, nv, nv});
        d["G_minus"] = make_np_f64(vp.G_minus, {nv, nv, nv});
        d["D_plus"]  = make_np_f64(vp.D_plus, {nv, nv});
        d["D_minus"] = make_np_f64(vp.D_minus, {nv, nv});
        d["K_xxxd"]  = make_np_f64(vp.K_xxxd, {nv, nv});
        d["K_xxxx"]  = make_np_f64(vp.K_xxxx, {nv});
        return d;
    }, py::arg("eri"), py::arg("v_orbs"));

    m.def("build_classA_fast", [](const py::dict& inp) {
        py::dict out;
        if (inp.contains("eri") && inp.contains("v_orbs")) {
            auto eri    = ArrF64::ensure(inp["eri"]);
            auto v_orbs = ArrI32::ensure(inp["v_orbs"]);
            const int n_mo = static_cast<int>(eri.shape(0));
            const int nv   = static_cast<int>(v_orbs.size());
            pcfmt::VVVVPack vp;
            {
                py::gil_scoped_release release;
                vp = pcfmt::build_vvvv_tensors_fast(eri.data(), n_mo, v_orbs.data(), nv);
            }
            out["V_mat"]   = make_np_f64(vp.V_mat, {nv * nv, nv * nv});
            out["G_plus"]  = make_np_f64(vp.G_plus, {nv, nv, nv});
            out["G_minus"] = make_np_f64(vp.G_minus, {nv, nv, nv});
            out["D_plus"]  = make_np_f64(vp.D_plus, {nv, nv});
            out["D_minus"] = make_np_f64(vp.D_minus, {nv, nv});
            out["K_xxxd"]  = make_np_f64(vp.K_xxxd, {nv, nv});
            out["K_xxxx"]  = make_np_f64(vp.K_xxxx, {nv});
        }
        if (inp.contains("blk_sigma")) {
            auto blk_sigma     = ArrI32::ensure(inp["blk_sigma"]);
            auto blk_o_len     = ArrI32::ensure(inp["blk_o_len"]);
            auto blk_o0        = ArrI32::ensure(inp["blk_o0"]);
            auto blk_o1        = ArrI32::ensure(inp["blk_o1"]);
            auto blk_base_mode = ArrI32::ensure(inp["blk_base_mode"]);
            auto blk_n_al      = ArrI32::ensure(inp["blk_n_al"]);
            auto blk_n_vp      = ArrI32::ensure(inp["blk_n_vp"]);
            auto blk_vp_offset = ArrI32::ensure(inp["blk_vp_offset"]);
            auto blk_v_offset  = ArrI32::ensure(inp["blk_v_offset"]);
            auto va_all        = ArrI32::ensure(inp["va_all"]);
            auto vb_all        = ArrI32::ensure(inp["vb_all"]);
            auto v_blk_all     = ArrF64::ensure(inp["v_blk_all"]);
            auto diag_all      = ArrF64::ensure(inp["diag_all"]);
            const int n_blocks = static_cast<int>(blk_sigma.size());
            pcfmt::ClassAFastPack p;
            {
                py::gil_scoped_release release;
                p = pcfmt::pack_classA_csfs_fast(
                    n_blocks,
                    blk_sigma.data(), blk_o_len.data(), blk_o0.data(), blk_o1.data(),
                    blk_base_mode.data(), blk_n_al.data(), blk_n_vp.data(),
                    blk_vp_offset.data(), blk_v_offset.data(),
                    va_all.data(), vb_all.data(), v_blk_all.data(), diag_all.data()
                );
            }
            out["n_A"]        = p.n_A;
            out["v_vec"]      = make_np_f64(p.v_vec, {p.n_A});
            out["h_diag_vec"] = make_np_f64(p.h_diag_vec, {p.n_A});
            out["is_o1"]      = make_np_bool_from_u8(p.is_o1, {p.n_A});
            out["o_i"]        = make_np_i64_from_i32(p.o_i, {p.n_A});
            out["o_j"]        = make_np_i64_from_i32(p.o_j, {p.n_A});
            out["v_len"]      = make_np_i64_from_i32(p.v_len, {p.n_A});
            out["v_a"]        = make_np_i64_from_i32(p.v_a, {p.n_A});
            out["v_b"]        = make_np_i64_from_i32(p.v_b, {p.n_A});
            out["d0_src"]     = make_np_i64_from_i32(p.d0_src, {static_cast<py::ssize_t>(p.d0_src.size())});
            out["d0_m"]       = make_np_i64_from_i32(p.d0_m, {static_cast<py::ssize_t>(p.d0_m.size())});
            out["d0_a"]       = make_np_i64_from_i32(p.d0_a, {static_cast<py::ssize_t>(p.d0_a.size())});
            out["o0_src"]     = make_np_i64_from_i32(p.o0_src, {static_cast<py::ssize_t>(p.o0_src.size())});
            out["o0_m"]       = make_np_i64_from_i32(p.o0_m, {static_cast<py::ssize_t>(p.o0_m.size())});
            out["o0_a"]       = make_np_i64_from_i32(p.o0_a, {static_cast<py::ssize_t>(p.o0_a.size())});
            out["o0_b"]       = make_np_i64_from_i32(p.o0_b, {static_cast<py::ssize_t>(p.o0_b.size())});
            out["o1_src"]     = make_np_i64_from_i32(p.o1_src, {static_cast<py::ssize_t>(p.o1_src.size())});
            out["o1_m"]       = make_np_i64_from_i32(p.o1_m, {static_cast<py::ssize_t>(p.o1_m.size())});
            out["o1_a"]       = make_np_i64_from_i32(p.o1_a, {static_cast<py::ssize_t>(p.o1_a.size())});
            out["o1_b"]       = make_np_i64_from_i32(p.o1_b, {static_cast<py::ssize_t>(p.o1_b.size())});
        }
        return out;
    }, py::arg("sys_inputs_dict"));

    // --- 7. Intruder-Free Connected Triples PC-FMT(T) ---
    m.def("compute_triples", [](const py::dict& params_dict, bool use_cuda) {
        pcfmt::TriplesParams p;
        p.n_c             = dict_int(params_dict, "n_c");
        p.n_p             = dict_int(params_dict, "n_p");
        p.n_s             = dict_int(params_dict, "n_s");
        p.n_e             = dict_int(params_dict, "n_e");
        p.weak_limit_mode = dict_bool(params_dict, "weak_limit_mode", false);
        p.eig_tol         = dict_double(params_dict, "eig_tol", 1e-10);

        p.eri          = dict_f64(params_dict, "eri", true);
        p.j_mat        = dict_f64(params_dict, "j_mat", true);
        p.k_mat        = dict_f64(params_dict, "k_mat", true);
        p.theta        = dict_f64(params_dict, "theta");
        p.gam_s        = dict_f64(params_dict, "gam_s", true);
        p.Gamma_act    = dict_f64(params_dict, "Gamma_act", true);
        p.p00_spin     = dict_f64(params_dict, "p00_spin");
        p.p_edge_spin  = dict_f64(params_dict, "p_edge_spin");
        p.p000_spin    = dict_f64(params_dict, "p000_spin");
        p.v_tt_mat     = dict_f64(params_dict, "v_tt_mat");
        p.h_tt_mat     = dict_f64(params_dict, "h_tt_mat");
        p.h_tt_tri_mat = dict_f64(params_dict, "h_tt_tri_mat");
        p.f_1h         = dict_f64(params_dict, "f_1h", true);
        p.f_vavg       = dict_f64(params_dict, "f_vavg", true);
        p.f_vavg_eff   = dict_f64(params_dict, "f_vavg_eff", true);
        p.f_va_eff     = dict_f64(params_dict, "f_va_eff", true);
        p.v_grp_full   = dict_f64(params_dict, "v_grp_full", true);
        p.e_ref_pair   = dict_f64(params_dict, "e_ref_pair");

        // Accept c_tt as either 2D (n_p, n_p) or 1D utri (n_p*(n_p-1)/2,)
        p.c_tt.assign(static_cast<size_t>(p.n_p) * p.n_p, 0.0);
        if (params_dict.contains("c_tt") && !params_dict["c_tt"].is_none()) {
            auto c_arr = ArrF64::ensure(params_dict["c_tt"]);
            if (c_arr.ndim() == 2) {
                if (c_arr.size() > 0) std::memcpy(p.c_tt.data(), c_arr.data(), static_cast<size_t>(c_arr.size()) * sizeof(double));
            } else if (c_arr.ndim() == 1 && p.n_p >= 2) {
                const double* src = c_arr.data();
                int k = 0;
                for (int i = 0; i < p.n_p; ++i) {
                    for (int j = i + 1; j < p.n_p; ++j) {
                        p.c_tt[static_cast<size_t>(i) * p.n_p + j] = src[k];
                        p.c_tt[static_cast<size_t>(j) * p.n_p + i] = src[k];
                        ++k;
                    }
                }
            }
        }

        p.v_orbs   = dict_i32(params_dict, "v_orbs");
        p.v_owners = dict_i32(params_dict, "v_owners");
        p.v_eta    = dict_f64(params_dict, "v_eta");
        p.n_vcav   = static_cast<int>(p.v_orbs.size());
        p.t_bar    = dict_f64(params_dict, "t_bar");
        p.e_dyn_grp = dict_f64(params_dict, "e_dyn_grp");

        p.c_bar_cpp_pairs = dict_i32(params_dict, "c_bar_cpp_pairs");
        p.c_bar_cpp_vals  = dict_f64(params_dict, "c_bar_cpp_vals");

        p.p_bar_1  = dict_f64(params_dict, "p_bar_1");
        p.m_v2     = dict_f64(params_dict, "m_v2");
        p.R_tot_L3 = dict_f64(params_dict, "R_tot_L3");
        p.R_I_L3   = dict_f64(params_dict, "R_I_L3");
        p.L2_L3    = dict_f64(params_dict, "L2_L3");

        pcfmt::TriplesResult res;
        {
            py::gil_scoped_release release;
            res = pcfmt::compute_triples(p, use_cuda);
        }
        py::dict out;
        out["de_t"]            = res.de_t;
        out["n_blocks"]        = res.n_blocks;
        out["pass2_triggered"] = res.pass2_triggered;
        out["max_virt_sat"]    = res.max_virt_sat;
        out["max_W_O"]         = res.max_W_O;
        out["min_p_bar_O"]     = res.min_p_bar_O;
        out["time_s"]          = res.time_s;
        return out;
    }, py::arg("params"), py::arg("use_cuda") = false);
}
