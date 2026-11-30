"""Generate Figure 5: High-Performance C++20 / OpenMP / CUDA >100 AO Scaling,
Memory Footprint, Speedup vs JAX, and Bitwise-Deterministic Parallelism.

4-panel 2x2 publication figure (Nature Chemistry double-column, 183 mm x 150 mm):
  a) Log-log Layer-3 solve & per-iteration wall-time scaling across N = 13 -> 120 AO
     (C++20/OpenMP 4c vs CUDA FP64 Tesla T4 vs Python/JAX v2, empirical power fits).
  b) Peak memory scaling (GiB, log-log) across N = 13 -> 120 AO: C++20/OpenMP O(N^4)
     (45.2 GiB at 120 AO) vs Python/JAX (51 GiB OOM at 72 AO) vs v1 dense O(N^8) (1.01 PiB).
  c) Head-to-head C++20/OpenMP speedup & peak RAM reduction vs Python/JAX v2
     across converged 24 -> 62 AO cc-pVDZ benchmarks.
  d) OpenMP thread scaling (1 -> 8 threads on 4 physical Zen-2 cores) across
     48 -> 114 AO with <1e-13 Ha JAX/CUDA FP64 parity & 0.00 Ha determinism badge.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _pub_style import (
    COLORS,
    OUT_DIR,
    QA_DIR,
    add_panel_label,
    apply_nature_rc,
    load_json,
    require_matplotlib_panel_alignment,
)

# Mandatory editable-text & Nature rcParams (explicit for static preflight)
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans", "Helvetica"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "legend.frameon": False,
})

CPP_BENCH_PATH = Path("/root/new-DFT/pcfmt_pkg/benchmarks/cpp_cuda_perf_results.json")


def _disable_minor_tick_labels(ax: mpl.axes.Axes) -> None:
    """Keep clean log minor tick marks while suppressing matplotlib's tiny mathtext labels."""
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())


def main() -> None:
    apply_nature_rc()

    with open(CPP_BENCH_PATH, "r", encoding="utf-8") as fh:
        cpp_data = json.load(fh)
    jax_scaling = load_json("v2_scaling_results.json")

    systems = cpp_data["systems"]
    fits = cpp_data["empirical_scaling_fits"]
    cuda_sys = cpp_data["cuda_fp64_benchmark"]["systems"]
    threads_data = cpp_data["thread_scaling_studies"]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(7.20, 5.90),
        gridspec_kw=dict(
            left=0.098, right=0.978, top=0.935, bottom=0.088,
            wspace=0.285, hspace=0.380,
        ),
    )
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # ── Panel a: Log-log wall-time scaling (13 -> 120 AO) ───────────────────
    nao_cpp = np.array([s["nao"] for s in systems], dtype=float)
    l3_solve_cpp = np.array([s["time_l3_solve_s"] for s in systems], dtype=float)
    l3_iter_cpp_s = np.array([s["l3_iter_ms_full"] / 1e3 for s in systems], dtype=float)

    t_sys = [s for s in systems if s.get("time_t_s") is not None]
    nao_t_cpp = np.array([s["nao"] for s in t_sys], dtype=float)
    t_cpp_s = np.array([s["time_t_s"] for s in t_sys], dtype=float)

    jax_conv = [s for s in systems if (s.get("jax_v2_ref") or {}).get("time_l3_s") is not None]
    nao_jax_l3 = np.array([s["nao"] for s in jax_conv], dtype=float)
    l3_jax_s = np.array([s["jax_v2_ref"]["time_l3_s"] for s in jax_conv], dtype=float)

    nao_cuda = np.array([c["nao"] for c in cuda_sys], dtype=float)
    iter_cuda_s = np.array([c["l3_iter_ms_cuda_t4"] / 1e3 for c in cuda_sys], dtype=float)

    assert not np.any(l3_solve_cpp <= 0), "Log-scale wall times must be strictly positive"
    assert not np.any(iter_cuda_s <= 0), "Log-scale CUDA times must be strictly positive"

    # Subtle >100 AO frontier band matched to axis right limit
    ax_a.axvspan(100.0, 158.0, color=COLORS["tint_blue"], alpha=0.70, zorder=0)
    ax_a.axvline(100.0, color=COLORS["v2"], lw=0.75, ls="--", zorder=1)

    # Empirical power-law fit guide lines (subtle thin dashes behind markers)
    x_fit = np.geomspace(22.0, 126.0, 60)
    y_fit_solve = fits["time_l3_solve_s_vs_nao"]["prefactor"] * (x_fit ** fits["time_l3_solve_s_vs_nao"]["exponent"])
    y_fit_iter = (fits["l3_iter_ms_full_vs_nao"]["prefactor"] / 1e3) * (x_fit ** fits["l3_iter_ms_full_vs_nao"]["exponent"])
    ax_a.plot(x_fit, y_fit_solve, color=COLORS["v2_t"], lw=0.7, ls=":", alpha=0.65, zorder=2)
    ax_a.plot(x_fit, y_fit_iter, color=COLORS["v2"], lw=0.7, ls=":", alpha=0.65, zorder=2)

    ax_a.plot(nao_jax_l3, l3_jax_s, color=COLORS["rccsd_t"], lw=1.25, ls="--",
              marker="^", ms=3.4, mfc=COLORS["rccsd_t"], mec="white", mew=0.35,
              label="JAX v2 L3 total (OOM ≥72)", zorder=4)
    ax_a.plot(nao_cpp, l3_solve_cpp, color=COLORS["v2_t"], lw=1.65, ls="-",
              marker="o", ms=3.7, mfc=COLORS["v2_t"], mec="white", mew=0.45,
              label="C++20 L3 solve (N³·⁹⁹)", zorder=6)
    ax_a.plot(nao_t_cpp, t_cpp_s, color=COLORS["rmp2"], lw=1.25, ls="-.",
              marker="d", ms=3.3, mfc="white", mec=COLORS["rmp2"], mew=0.85,
              label="C++20 PC-FMT(T) (N⁵·⁹³)", zorder=5)
    ax_a.plot(nao_cpp, l3_iter_cpp_s, color=COLORS["v2"], lw=1.35, ls="-",
              marker="s", ms=3.2, mfc="white", mec=COLORS["v2"], mew=0.85,
              label="C++20 L3 / iter (4 cores)", zorder=5)
    ax_a.plot(nao_cuda, iter_cuda_s, color=COLORS["nevpt2"], lw=1.15, ls=":",
              marker="D", ms=2.8, mfc=COLORS["nevpt2"], mec="white", mew=0.35,
              label="CUDA FP64 / iter (T4 1:32)", zorder=4)

    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(11.5, 158.0)
    ax_a.set_ylim(4e-3, 1.2e4)
    ax_a.set_xticks([15, 25, 40, 60, 100, 120])
    ax_a.set_xticklabels(["15", "25", "40", "60", "100", "120"], fontsize=6.5)
    ax_a.set_yticks([1e-2, 1e-1, 1e0, 1e1, 1e2, 1e3])
    ax_a.set_yticklabels(["10⁻²", "10⁻¹", "10⁰", "10¹", "10²", "10³"], fontsize=6.5)
    _disable_minor_tick_labels(ax_a)
    ax_a.set_xlabel("Basis size, N (atomic orbitals)")
    ax_a.set_ylabel("Wall time (s)")
    ax_a.set_title("Wall-time scaling to 120 AO (11.9M CSFs)", loc="left", pad=6.5, fontsize=7.4, fontweight="bold")
    ax_a.legend(loc="upper left", frameon=False, fontsize=5.65, handlelength=1.7, labelspacing=0.25)

    ax_a.text(126.0, 7.0e-3, ">100 AO\nfrontier", fontsize=5.4, fontweight="bold",
              color=COLORS["v2_t"], ha="center", va="bottom")
    ax_a.annotate(
        "C₆H₆ (114)\n(H₂O)₅ (120)",
        xy=(117.0, 1180.0), xytext=(58.0, 3200.0),
        fontsize=5.6, fontweight="bold", color=COLORS["v2_t"], ha="center", va="center",
        arrowprops=dict(arrowstyle="-|>", color=COLORS["v2_t"], lw=0.7, shrinkA=2, shrinkB=3),
    )

    # ── Panel b: Peak RAM scaling (GiB, log-log, 13 -> 120 AO) ──────────────
    jax_13 = [s for s in jax_scaling["systems"] if s["nao"] == 13][0]
    nao_v1_ram = np.concatenate([[13.0], nao_cpp])
    gib_v1_dense = np.concatenate([[jax_13["v2"]["v1_dense_H_gb"]],
                                   [s["v1_dense_H_gb"] for s in systems]])
    nao_jax_ram = np.concatenate([[13.0], nao_jax_l3])
    gib_jax_ram = np.concatenate([[jax_13["v2"]["peak_rss_mb"] / 1024.0],
                                  [s["jax_v2_ref"]["peak_rss_mb"] / 1024.0 for s in jax_conv]])
    gib_cpp_ram = np.array([s["peak_rss_gb"] for s in systems], dtype=float)

    assert not np.any(gib_cpp_ram <= 0), "Log-scale RAM must be strictly positive"

    ax_b.axvspan(100.0, 158.0, color=COLORS["tint_blue"], alpha=0.70, zorder=0)
    ax_b.axvline(100.0, color=COLORS["v2"], lw=0.75, ls="--", zorder=1)
    ax_b.axhline(51.0, color=COLORS["rccsd"], lw=0.85, ls="--", zorder=1)

    ax_b.plot(nao_v1_ram, gib_v1_dense, color=COLORS["rccsd_t"], lw=1.4, ls="--",
              marker="^", ms=3.4, mfc=COLORS["rccsd_t"], mec="white", mew=0.35,
              label="PC-FMT v1 dense H (O(N⁸))", zorder=4)
    ax_b.plot(nao_jax_ram, gib_jax_ram, color=COLORS["rccsd"], lw=1.3, ls=":",
              marker="v", ms=3.3, mfc="white", mec=COLORS["rccsd"], mew=0.8,
              label="JAX v2 full MR (OOM ≥72)", zorder=4)
    ax_b.scatter([72.0, 86.0], [51.0, 51.0], marker="x", s=24, color=COLORS["rccsd_t"], linewidths=1.1, zorder=6)
    ax_b.plot(nao_cpp, gib_cpp_ram, color=COLORS["v2_t"], lw=1.75, ls="-",
              marker="o", ms=3.7, mfc=COLORS["v2_t"], mec="white", mew=0.45,
              label="C++20 v2 full MR (N²·⁸¹)", zorder=6)

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(11.5, 158.0)
    ax_b.set_ylim(0.07, 1.0e7)
    ax_b.set_xticks([15, 25, 40, 60, 100, 120])
    ax_b.set_xticklabels(["15", "25", "40", "60", "100", "120"], fontsize=6.5)
    ax_b.set_yticks([0.1, 1.0, 10.0, 100.0, 1024.0, 10240.0, 102400.0, 1048576.0])
    ax_b.set_yticklabels(["0.1", "1", "10", "10²", "1 TiB", "10 TiB", "100 TiB", "1 PiB"], fontsize=6.0)
    _disable_minor_tick_labels(ax_b)
    ax_b.set_xlabel("Basis size, N (atomic orbitals)")
    ax_b.set_ylabel("Peak memory (GiB)")
    ax_b.set_title("Memory breakthrough: 1.01 PiB → 45.2 GiB", loc="left", pad=6.5, fontsize=7.4, fontweight="bold")
    ax_b.legend(loc="upper left", frameon=False, fontsize=5.7, handlelength=1.7, labelspacing=0.28)

    ax_b.text(12.3, 72.0, "51 GiB VM limit", fontsize=5.7, fontweight="bold", color=COLORS["rccsd"], ha="left", va="bottom")
    ax_b.annotate(
        "1.01 PiB\n(23,365×)",
        xy=(118.0, 1.056e6), xytext=(62.0, 2.5e6),
        fontsize=5.7, fontweight="bold", color=COLORS["rccsd_t"], ha="center", va="center",
        arrowprops=dict(arrowstyle="-|>", color=COLORS["rccsd_t"], lw=0.75, shrinkA=2, shrinkB=3),
    )
    ax_b.annotate(
        "45.2 GiB\n(120 AO)",
        xy=(119.0, 41.0), xytext=(78.0, 1.05),
        fontsize=5.7, fontweight="bold", color=COLORS["v2_t"], ha="center", va="center",
        arrowprops=dict(arrowstyle="-|>", color=COLORS["v2_t"], lw=0.75, shrinkA=2, shrinkB=3),
    )

    # ── Panel c: Head-to-head C++20 speedup & RAM reduction vs JAX (barh) ───
    # Ordered top-to-bottom from H2O (24 AO) down to C3H4 (62 AO)
    cmp_names = ["c3h4_allene_ccpvdz", "c2h6_ccpvdz", "c2h4_ccpvdz", "n2_ccpvdz", "h2o_ccpvdz"]
    cmp_labels = ["C₃H₄\n(62)", "C₂H₆\n(58)", "C₂H₄\n(48)", "N₂\n(28)", "H₂O\n(24)"]
    sys_by_name = {s["name"]: s for s in systems}

    sp_l3 = np.array([sys_by_name[n]["speedup_vs_jax"]["speedup_l3_solve_vs_jax_x"] for n in cmp_names], dtype=float)
    sp_t = np.array([sys_by_name[n]["speedup_vs_jax"].get("speedup_t_vs_jax_x", np.nan) for n in cmp_names], dtype=float)
    ram_red = np.array([sys_by_name[n]["speedup_vs_jax"]["ram_reduction_vs_jax_x"] for n in cmp_names], dtype=float)

    log_left_c = 1.0
    assert not np.any(sp_l3 <= 0), "Log-scale speedups must be strictly positive"

    yc = np.arange(len(cmp_labels), dtype=float)
    bh = 0.22
    off = 0.27

    ax_c.barh(yc + off, np.maximum(sp_l3, log_left_c) - log_left_c, left=log_left_c, height=bh,
              color=COLORS["v2_t"], edgecolor=COLORS["ink"], lw=0.5, label="L3 total speedup")
    mask_t = np.isfinite(sp_t)
    ax_c.barh(yc[mask_t], np.maximum(sp_t[mask_t], log_left_c) - log_left_c, left=log_left_c, height=bh,
              color=COLORS["rmp2"], edgecolor=COLORS["ink"], lw=0.5, label="PC-FMT(T) speedup")
    ax_c.barh(yc - off, np.maximum(ram_red, log_left_c) - log_left_c, left=log_left_c, height=bh,
              color=COLORS["nevpt2"], edgecolor=COLORS["ink"], lw=0.5, label="Peak RAM reduction")

    # Crisp right-aligned value labels strictly within each bar's own vertical lane
    for i in range(len(cmp_labels)):
        ax_c.text(sp_l3[i] * 1.13, yc[i] + off, f"{sp_l3[i]:.1f}×", fontsize=5.2, fontweight="bold",
                  color=COLORS["v2_t"], ha="left", va="center")
        if mask_t[i]:
            ax_c.text(sp_t[i] * 1.13, yc[i], f"{sp_t[i]:.1f}×", fontsize=5.2, fontweight="bold",
                      color=COLORS["rmp2"], ha="left", va="center")
        ax_c.text(ram_red[i] * 1.13, yc[i] - off, f"{ram_red[i]:.1f}×", fontsize=5.2, fontweight="bold",
                  color=COLORS["nevpt2"], ha="left", va="center")

    ax_c.text(1.16, yc[0], "JAX skipped (T)", fontsize=5.1, style="italic",
              color=COLORS["muted"], ha="left", va="center")

    ax_c.set_xscale("log")
    ax_c.set_xlim(log_left_c, 155.0)
    ax_c.set_ylim(-0.58, 4.58)
    ax_c.set_xticks([1, 2, 5, 10, 20, 50, 100])
    ax_c.set_xticklabels(["1×", "2×", "5×", "10×", "20×", "50×", "100×"], fontsize=6.3)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(cmp_labels, fontsize=6.1)
    _disable_minor_tick_labels(ax_c)
    ax_c.set_xlabel("Factor vs Python/JAX v2")
    ax_c.set_ylabel("Molecule (cc-pVDZ; AO)")
    ax_c.set_title("C++20/OpenMP speedup & RAM gain vs JAX", loc="left", pad=6.5, fontsize=7.4, fontweight="bold")
    ax_c.legend(loc="lower right", frameon=False, fontsize=5.7, handlelength=1.2, labelspacing=0.28)

    # ── Panel d: OpenMP thread scaling (48 -> 114 AO) + parity/det badge ────
    t_specs = [
        ("c2h4_ccpvdz",           "C₂H₄ (48 AO, 219k)",    COLORS["v1"],     ":",  "v", 1.15),
        ("h2o_trimer_ccpvdz",     "(H₂O)₃ (72 AO, 1.60M)", COLORS["nevpt2"], "-.", "D", 1.25),
        ("c4h6_butadiene_ccpvdz", "C₄H₆ (86 AO, 2.50M)",   COLORS["v2"],     "--", "s", 1.35),
        ("c6h6_benzene_ccpvdz",   "C₆H₆ (114 AO, 8.61M)",  COLORS["v2_t"],   "-",  "o", 1.75),
    ]
    tx = np.array([0, 1, 2, 3], dtype=float)
    t_keys = ["1", "2", "4", "8"]

    # Draw 4-core physical boundary line strictly above the lower-right verification badge
    ax_d.plot([2.0, 2.0], [1.34, 2.82], color=COLORS["grid"], lw=0.85, ls="--", zorder=0)

    for key, lbl, col, ls, mk, lw in t_specs:
        td = threads_data[key]["threads"]
        ys = [td[t]["speedup_vs_1t_x"] for t in t_keys]
        ax_d.plot(
            tx, ys, color=col, linestyle=ls, linewidth=lw,
            marker=mk, markersize=3.8 if key == "c6h6_benzene_ccpvdz" else 3.2,
            markerfacecolor=col if key == "c6h6_benzene_ccpvdz" else "white",
            markeredgecolor="white" if key == "c6h6_benzene_ccpvdz" else col,
            markeredgewidth=0.5 if key == "c6h6_benzene_ccpvdz" else 0.85,
            label=lbl, zorder=5 if key == "c6h6_benzene_ccpvdz" else 4,
        )

    ax_d.set_xlim(-0.22, 3.30)
    ax_d.set_ylim(0.62, 2.86)
    ax_d.set_xticks(tx)
    ax_d.set_xticklabels(["1", "2", "4\n(phys.)", "8\n(SMT)"], fontsize=6.3)
    ax_d.set_yticks([1.0, 1.5, 2.0, 2.5])
    ax_d.set_yticklabels(["1.0×", "1.5×", "2.0×", "2.5×"], fontsize=6.4)
    ax_d.set_xlabel("OpenMP threads (4-core EPYC 7B12)")
    ax_d.set_ylabel("L3 iteration speedup vs 1 thread")
    ax_d.set_title("OpenMP scaling, parity & determinism", loc="left", pad=6.5, fontsize=7.4, fontweight="bold")
    ax_d.legend(loc="upper left", frameon=False, fontsize=5.7, handlelength=1.6, labelspacing=0.25)

    ax_d.text(3.03, 2.48, "2.38×", fontsize=6.0, fontweight="bold", color=COLORS["v2_t"], ha="center", va="bottom")

    # Verification badge in open lower-right whitespace (completely below C2H4 curve & 4c guide)
    ax_d.text(
        3.23, 0.68,
        "10/10 JAX parity: ≤ 8.0×10⁻¹⁴ Ha\n"
        "6/6 CUDA T4 FP64: ≤ 5.6×10⁻¹⁷ Ha\n"
        "OpenMP 1/4/8t ΔE: 0.00 Ha\n"
        "CTest: 19/19 CPU · 20/20 CUDA",
        fontsize=5.4, color=COLORS["v2_t"], fontweight="bold", ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.30", fc=COLORS["tint_blue"], ec="none"),
    )

    for ax, letter in zip((ax_a, ax_b, ax_c, ax_d), ("a", "b", "c", "d")):
        add_panel_label(ax, letter, x_offset_pt=-28.0, y_offset_pt=6.0, fontsize=9.0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    stem = "fig5_cpp_cuda_scaling_100ao"

    require_matplotlib_panel_alignment(
        fig,
        json_out=str(QA_DIR / f"{stem}.alignment.json"),
        overlay_svg=str(QA_DIR / f"{stem}.alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )

    fig.savefig(OUT_DIR / f"{stem}.svg")
    fig.savefig(OUT_DIR / f"{stem}.pdf")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=600)
    fig.savefig(OUT_DIR / f"{stem}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print(f"Saved {stem} (.pdf, .svg, .png, .tiff)")


if __name__ == "__main__":
    main()
