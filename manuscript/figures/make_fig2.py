"""Generate Figure 2: Multi-Bond Dissociation Benchmarks Across Single, Double,
Triple, and Correlation-Bound Covalent Bonds.

4-panel 2x2 publication figure (Nature Chemistry double-column, 183 mm x 150 mm):
  a) H2 / cc-pVDZ single-bond dissociation (exact 0.000 mHa overlay onto FCI).
  b) H2O / 6-31G symmetric double-bond dissociation signed error E - E_FCI (mHa)
     against 1.66M-determinant FCI (PC-FMT v2/v2(T) NPE 2.84/2.69 mHa vs
     RCCSD(T) -79.8 mHa collapse).
  c) N2 / cc-pVDZ triple-bond dissociation relative to 2 N(4S) exact FCI limit
     with N2 / STO-3G exact-FCI inset (monotonic dissociation vs RCCSD(T) collapse).
  d) F2 / cc-pVDZ binding curve relative to each method's 2 F(2P) limit
     (cleanly bound PC-FMT v2/v2(T) vs unbound RHF and RCCSD(T) turnover).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _pub_style import (
    COLORS,
    HARTREE_TO_KCAL,
    METHOD_STYLES,
    OUT_DIR,
    QA_DIR,
    add_panel_label,
    apply_nature_rc,
    extract_energy,
    load_json,
    plot_clipped_series,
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


def main() -> None:
    apply_nature_rc()

    fci_ref = load_json("fci_references.json")
    v2_ref = load_json("v2_references.json")
    v2_res = load_json("v2_results.json")
    v1_res = load_json("pcfmt_benchmark_results.json")

    fig, axes = plt.subplots(
        2, 2,
        figsize=(7.20, 5.90),
        gridspec_kw=dict(
            left=0.095, right=0.978, top=0.865, bottom=0.082,
            wspace=0.255, hspace=0.355,
        ),
    )
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # ── Panel a: H2 / cc-pVDZ (E(R) - 2 E_FCI(H) in mHa) ────────────────────
    h2_rpts = fci_ref["h2_ccpvdz"]["points"]
    h2_vpts = v2_res["results"]["h2_ccpvdz"]["points"]
    e2h = 2.0 * v2_res["results"]["h2_ccpvdz"]["h_atom"]["energy_v2"]
    r_h2 = [p["r_ang"] for p in h2_rpts]

    def _h2_mha(vals):
        return [(v - e2h) * 1e3 if v is not None else np.nan for v in vals]

    y_lo_a, y_hi_a = -185.0, 260.0
    ax_a.axhline(0.0, color=COLORS["muted"], lw=0.7, ls="--", zorder=1)
    plot_clipped_series(ax_a, r_h2, _h2_mha([extract_energy(p["rhf"]) for p in h2_rpts]), "rhf", y_lo_a, y_hi_a)
    plot_clipped_series(ax_a, r_h2, _h2_mha([extract_energy(p["rmp2"]) for p in h2_rpts]), "rmp2", y_lo_a, y_hi_a)
    plot_clipped_series(ax_a, r_h2, _h2_mha([extract_energy(p["fci"]) for p in h2_rpts]), "fci", y_lo_a, y_hi_a, linewidth=2.0)
    plot_clipped_series(ax_a, r_h2, _h2_mha([p["energy_v2"] for p in h2_vpts]), "v2", y_lo_a, y_hi_a,
                        linestyle="none", markersize=4.5, markeredgewidth=0.95)
    plot_clipped_series(ax_a, r_h2, _h2_mha([p["energy_t"] for p in h2_vpts]), "v2_t", y_lo_a, y_hi_a,
                        linestyle="none", markersize=2.5, markeredgewidth=0.3)

    ax_a.set_xlim(0.42, 5.15)
    ax_a.set_ylim(y_lo_a, y_hi_a)
    ax_a.set_yticks([-150, -100, -50, 0, 50, 100, 150, 200, 250])
    ax_a.set_xlabel("H–H bond length, R (Å)")
    ax_a.set_ylabel("E(R) − 2E(H) (mHa)")
    ax_a.set_title("H₂ / cc-pVDZ (single bond)", loc="left", pad=6.5, fontsize=7.5, fontweight="bold")

    ax_a.text(3.30, 222, "RHF", fontsize=6.5, color=COLORS["rhf"], fontweight="bold", ha="center", va="bottom")
    ax_a.text(3.15, 88, "RMP2", fontsize=6.5, color=COLORS["rmp2"], fontweight="bold", ha="center", va="bottom")
    ax_a.text(
        3.12, -122,
        "PC-FMT v2 & v2(T) = FCI\nmax |ΔE| = 1.8×10⁻¹² mHa\nΔE(T) ≡ 0",
        fontsize=6.3, color=COLORS["v2_t"], ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.38", fc=COLORS["tint_blue"], ec="none"),
    )

    # ── Panel b: H2O / 6-31G signed error E - E_FCI (mHa) ───────────────────
    w_rpts = fci_ref["h2o_sym_631g"]["points"]
    w_vpts = v2_res["results"]["h2o_sym_631g"]["points"]
    w_1pts = v1_res["results"]["h2o_sym_631g"]["points"]
    r_w = [p["r_ang"] for p in w_rpts]
    e_fci_w = [extract_energy(p["fci"]) for p in w_rpts]

    def _err_mha(vals):
        return [(v - f) * 1e3 if (v is not None and f is not None) else np.nan
                for v, f in zip(vals, e_fci_w)]

    y_lo_b, y_hi_b = -88.0, 25.0
    ax_b.axhspan(y_lo_b, 0.0, color=COLORS["collapse"], alpha=0.62, zorder=0)
    ax_b.axhline(0.0, color=COLORS["fci"], lw=0.95, ls="-", zorder=2)

    plot_clipped_series(ax_b, r_w, _err_mha([p["energy"] for p in w_1pts]), "v1", y_lo_b, y_hi_b)
    plot_clipped_series(ax_b, r_w, _err_mha([extract_energy(p["rccsd"]) for p in w_rpts]), "rccsd", y_lo_b, y_hi_b)
    plot_clipped_series(ax_b, r_w, _err_mha([extract_energy(p["rccsd_t"]) for p in w_rpts]), "rccsd_t", y_lo_b, y_hi_b)
    plot_clipped_series(ax_b, r_w, _err_mha([p["energy_v2"] for p in w_vpts]), "v2", y_lo_b, y_hi_b)
    plot_clipped_series(ax_b, r_w, _err_mha([p["energy_t"] for p in w_vpts]), "v2_t", y_lo_b, y_hi_b)

    ax_b.set_xlim(0.75, 2.88)
    ax_b.set_ylim(y_lo_b, y_hi_b)
    ax_b.set_yticks([-80, -60, -40, -20, 0, 20])
    ax_b.set_xlabel("Symmetric O–H bond length, R (Å)")
    ax_b.set_ylabel("Signed error, E − E(FCI) (mHa)")
    ax_b.set_title("H₂O / 6-31G (double bond, 1.66M-det FCI)", loc="left", pad=6.5, fontsize=7.5, fontweight="bold")

    ax_b.text(0.80, -77.5, "Sub-FCI collapse (E < E(FCI))", fontsize=6.2,
              color=COLORS["rccsd_t"], style="italic", ha="left", va="center")
    ax_b.text(2.35, 16.8, "v1 (+13.9)", fontsize=6.2, color=COLORS["v1"], fontweight="bold", ha="center", va="bottom")
    ax_b.text(2.83, -24.5, "RCCSD (−18.2)", fontsize=6.1, color=COLORS["rccsd"], fontweight="bold", ha="right", va="top")
    ax_b.text(2.46, -69.5, "RCCSD(T)\n(−79.8 mHa)", fontsize=6.2, color=COLORS["rccsd_t"], fontweight="bold", ha="right", va="center")
    ax_b.annotate(
        "v2 / v2(T): NPE 2.84 / 2.69 mHa",
        xy=(1.70, 3.2), xytext=(0.82, -28.0),
        fontsize=6.2, fontweight="bold", color=COLORS["v2_t"],
        arrowprops=dict(arrowstyle="-|>", color=COLORS["v2_t"], lw=0.8, shrinkA=2, shrinkB=3),
        bbox=dict(boxstyle="round,pad=0.3", fc=COLORS["tint_blue"], ec="none"),
    )

    # ── Panel c: N2 / cc-pVDZ + inset N2 / STO-3G exact FCI ─────────────────
    n2_rpts = v2_ref["n2_ccpvdz"]["points"]
    n2_vpts = v2_res["results"]["n2_ccpvdz"]["points"]
    e2n_fci = v2_ref["n2_ccpvdz"]["dissociation_limit_2n_fci"]
    r_n2 = [p["r_ang"] for p in n2_rpts]

    def _n2_ha(vals):
        return [(v - e2n_fci) if v is not None else np.nan for v in vals]

    y_lo_c, y_hi_c = -0.39, 0.40
    ax_c.axhline(0.0, color=COLORS["fci"], lw=0.8, ls="--", zorder=1)
    plot_clipped_series(ax_c, r_n2, _n2_ha([extract_energy(p["rhf"]) for p in n2_rpts]), "rhf", y_lo_c, y_hi_c)
    plot_clipped_series(ax_c, r_n2, _n2_ha([extract_energy(p["casscf_10_8"], "e_nevpt2") for p in n2_rpts]), "nevpt2", y_lo_c, y_hi_c)
    plot_clipped_series(ax_c, r_n2, _n2_ha([extract_energy(p["rccsd"]) for p in n2_rpts]), "rccsd", y_lo_c, y_hi_c)
    plot_clipped_series(ax_c, r_n2, _n2_ha([extract_energy(p["rccsd_t"]) for p in n2_rpts]), "rccsd_t", y_lo_c, y_hi_c)
    plot_clipped_series(ax_c, r_n2, _n2_ha([p["energy_v2"] for p in n2_vpts]), "v2", y_lo_c, y_hi_c)
    plot_clipped_series(ax_c, r_n2, _n2_ha([p["energy_t"] for p in n2_vpts]), "v2_t", y_lo_c, y_hi_c)

    ax_c.set_xlim(0.85, 3.60)
    ax_c.set_ylim(y_lo_c, y_hi_c)
    ax_c.set_yticks([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4])
    ax_c.set_xlabel("N–N bond length, R (Å)")
    ax_c.set_ylabel("E(R) − 2E(N ⁴S, FCI) (Ha)")
    ax_c.set_title("N₂ / cc-pVDZ (triple bond)", loc="left", pad=6.5, fontsize=7.5, fontweight="bold")

    ax_c.text(1.62, 0.29, "RHF", fontsize=6.4, color=COLORS["rhf"], fontweight="bold", ha="left", va="center")
    ax_c.annotate(
        "v2(T) − 2N = −47 μHa",
        xy=(3.48, -0.004), xytext=(3.52, -0.145),
        fontsize=6.1, fontweight="bold", color=COLORS["v2_t"], ha="right", va="top",
        arrowprops=dict(arrowstyle="-|>", color=COLORS["v2_t"], lw=0.75, shrinkA=2, shrinkB=3),
    )
    ax_c.annotate(
        "RCCSD(T)\ncollapse & div.",
        xy=(2.48, -0.3517), xytext=(1.55, -0.335),
        fontsize=6.1, fontweight="bold", color=COLORS["rccsd_t"], ha="left", va="center",
        arrowprops=dict(arrowstyle="-|>", color=COLORS["rccsd_t"], lw=0.8, shrinkA=2, shrinkB=3),
    )

    # Inset cleanly above y = +0.13 in pure white upper-right space (zero curve contact!)
    ax_in = ax_c.inset_axes([0.56, 0.655, 0.42, 0.280])
    n2s_rpts = fci_ref["n2_sto3g"]["points"]
    n2s_vpts = v2_res["results"]["n2_sto3g"]["points"]
    e2n_sto = fci_ref["n2_sto3g"]["points"][-1]["fci"]["energy"]
    r_n2s = [p["r_ang"] for p in n2s_rpts]

    y_in_lo, y_in_hi = -0.265, 0.055
    ax_in.axhline(0.0, color=COLORS["muted"], lw=0.55, ls="--", zorder=1)
    plot_clipped_series(ax_in, r_n2s, [extract_energy(p["fci"]) - e2n_sto for p in n2s_rpts],
                        "fci", y_in_lo, y_in_hi, linewidth=1.25)
    plot_clipped_series(ax_in, r_n2s, [p["energy_t"] - e2n_sto for p in n2s_vpts],
                        "v2_t", y_in_lo, y_in_hi, linewidth=1.15, markersize=2.0, markeredgewidth=0.25)
    rct_sto = [extract_energy(p["rccsd_t"]) - e2n_sto if extract_energy(p["rccsd_t"]) is not None else np.nan
               for p in n2s_rpts]
    plot_clipped_series(ax_in, r_n2s, rct_sto, "rccsd_t", y_in_lo, y_in_hi, linewidth=0.95, markersize=0)
    ax_in.set_xlim(0.95, 3.55)
    ax_in.set_ylim(y_in_lo, y_in_hi)
    ax_in.set_xticks([1.0, 2.0, 3.0])
    ax_in.set_yticks([-0.2, 0.0])
    ax_in.tick_params(labelsize=5.8, length=2.0, pad=1.5)
    ax_in.set_title("N₂ / STO-3G vs FCI", fontsize=6.1, fontweight="bold", pad=3.5)
    ax_in.patch.set_facecolor("#FAFBFD")
    for sp in ("left", "bottom"):
        ax_in.spines[sp].set_linewidth(0.6)

    # ── Panel d: F2 / cc-pVDZ binding curve E(R) - 2 E(F 2P) (kcal/mol) ─────
    f2_rpts = v2_ref["f2_ccpvdz"]["points"]
    f2_vpts = v2_res["results"]["f2_ccpvdz"]["points"]
    r_f2 = [p["r_ang"] for p in f2_rpts]

    f_atom_ref = v2_ref["f2_ccpvdz"]["f_atom_doublet"]
    e2f_rhf = 2.0 * extract_energy(f_atom_ref["rhf"])
    e2f_ccsd = 2.0 * extract_energy(f_atom_ref["rohf_uccsd"])
    e2f_ccsdt = 2.0 * extract_energy(f_atom_ref["rohf_uccsd_t"])
    e2f_nev = v2_ref["f2_ccpvdz"]["dissociation_limit_2f_nevpt2_7_4"]
    e2f_v2 = 2.0 * v2_res["results"]["f2_ccpvdz"]["f_atom_doublet"]["energy_v2"]
    e2f_v2t = 2.0 * v2_res["results"]["f2_ccpvdz"]["f_atom_doublet"]["energy_t"]

    def _kcal(vals, e0):
        return [(v - e0) * HARTREE_TO_KCAL if v is not None else np.nan for v in vals]

    y_lo_d, y_hi_d = -44.0, 70.0
    ax_d.axhline(0.0, color=COLORS["muted"], lw=0.8, ls="--", zorder=1)
    plot_clipped_series(ax_d, r_f2, _kcal([extract_energy(p["rhf"]) for p in f2_rpts], e2f_rhf), "rhf", y_lo_d, y_hi_d)
    plot_clipped_series(ax_d, r_f2, _kcal([extract_energy(p["casscf_14_8"], "e_nevpt2") for p in f2_rpts], e2f_nev), "nevpt2", y_lo_d, y_hi_d)
    plot_clipped_series(ax_d, r_f2, _kcal([extract_energy(p["rccsd"]) for p in f2_rpts], e2f_ccsd), "rccsd", y_lo_d, y_hi_d)
    plot_clipped_series(ax_d, r_f2, _kcal([extract_energy(p["rccsd_t"]) for p in f2_rpts], e2f_ccsdt), "rccsd_t", y_lo_d, y_hi_d)
    plot_clipped_series(ax_d, r_f2, _kcal([p["energy_v2"] for p in f2_vpts], e2f_v2), "v2", y_lo_d, y_hi_d)
    plot_clipped_series(ax_d, r_f2, _kcal([p["energy_t"] for p in f2_vpts], e2f_v2t), "v2_t", y_lo_d, y_hi_d)

    ax_d.set_xlim(1.05, 3.60)
    ax_d.set_ylim(y_lo_d, y_hi_d)
    ax_d.set_yticks([-40, -20, 0, 20, 40, 60])
    ax_d.set_xlabel("F–F bond length, R (Å)")
    ax_d.set_ylabel("E(R) − 2E(F ²P) (kcal/mol)")
    ax_d.set_title("F₂ / cc-pVDZ (correlation-bound)", loc="left", pad=6.5, fontsize=7.5, fontweight="bold")

    ax_d.text(1.78, 56.0, "RHF (unbound)", fontsize=6.4, color=COLORS["rhf"], fontweight="bold", ha="left", va="center")
    ax_d.text(3.52, 34.5, "RCCSD", fontsize=6.3, color=COLORS["rccsd"], fontweight="bold", ha="right", va="bottom")
    ax_d.text(
        3.52, 14.5,
        "v2(T): Dₑ = 26.0 kcal/mol\n(+6.8 mHa @ 3.5 Å)",
        fontsize=6.1, fontweight="bold", color=COLORS["v2_t"], ha="right", va="center",
    )
    ax_d.annotate(
        "RCCSD(T)\nturnover",
        xy=(3.48, -19.8), xytext=(2.82, -33.5),
        fontsize=6.1, fontweight="bold", color=COLORS["rccsd_t"], ha="center", va="center",
        arrowprops=dict(arrowstyle="-|>", color=COLORS["rccsd_t"], lw=0.8, shrinkA=2, shrinkB=3),
    )

    # ── Shared top legend strip (clean 2-row grid, zero per-panel legends) ───
    legend_keys = ["fci", "v2_t", "v2", "v1", "nevpt2", "rccsd_t", "rccsd", "rmp2", "rhf"]
    handles = []
    for k in legend_keys:
        st = METHOD_STYLES[k]
        handles.append(
            Line2D(
                [0], [0],
                color=st["color"],
                linestyle=st["linestyle"],
                linewidth=st["linewidth"],
                marker=st["marker"] if st["marker"] else None,
                markersize=st["markersize"],
                markerfacecolor=st.get("markerfacecolor", st["color"]),
                markeredgecolor=st.get("markeredgecolor", st["color"]),
                markeredgewidth=st.get("markeredgewidth", 0.6),
                label=st["label"],
            )
        )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.535, 0.992),
        ncol=5,
        frameon=False,
        columnspacing=1.25,
        handlelength=2.1,
        handletextpad=0.45,
        fontsize=6.9,
    )

    for ax, letter in zip((ax_a, ax_b, ax_c, ax_d), ("a", "b", "c", "d")):
        add_panel_label(ax, letter, x_offset_pt=-28.0, y_offset_pt=6.0, fontsize=9.0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    stem = "fig2_multibond_dissociation"

    require_matplotlib_panel_alignment(
        fig,
        exclude_axes=[ax_in],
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
