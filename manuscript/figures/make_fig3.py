"""Generate Figure 3: Unified Static Correlation, Biradical Torsion, Avoided
Crossing, Open-Shell Transition State, and van der Waals Dispersion Showcase.

4-panel 2x2 publication figure (Nature Chemistry double-column, 183 mm x 152 mm):
  a) D4h H4 / 6-31G VHG barrier (with H4 Compact / 6-31G inset): cusp-free
     variational PC-FMT v2/v2(T) vs inverted/exploding RCCSD & RCCSD(T).
  b) C2H4 / cc-pVDZ (48 AO) 90° biradical torsion (with 75°-90° zoom inset):
     74.45 vs 74.30 kcal/mol CASSCF(4,4)+NEVPT2, cusp-free.
  c) BeH2 C2v insertion avoided crossing (cc-pVDZ) with H + H2 -> H3‡ (cc-pVDZ
     exact FCI barrier +0.40 kcal/mol) inset.
  d) He2 / aug-cc-pVDZ CP dispersion well & -C6/R6 tail with EX2-V 328,000x
     He...Be/6-31G size-consistency log-bar inset.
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
        figsize=(7.20, 5.95),
        gridspec_kw=dict(
            left=0.095, right=0.978, top=0.870, bottom=0.082,
            wspace=0.265, hspace=0.360,
        ),
    )
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # ── Panel a: D4h H4 VHG / 6-31G + inset H4 Compact / 6-31G ──────────────
    vhg_r = fci_ref["h4_vhg_631g"]["points"]
    vhg_v = v2_res["results"]["h4_vhg_631g"]["points"]
    th_vhg = [p["theta_deg"] for p in vhg_r]
    e0_vhg = extract_energy(vhg_r[0]["fci"])

    def _mha_rel(vals, e0):
        return [(v - e0) * 1e3 if v is not None else np.nan for v in vals]

    y_lo_a, y_hi_a = -94.0, 128.0
    ax_a.axvline(90.0, color=COLORS["grid"], lw=0.9, ls="--", zorder=0)
    plot_clipped_series(ax_a, th_vhg, _mha_rel([extract_energy(p["fci"]) for p in vhg_r], e0_vhg),
                        "fci", y_lo_a, y_hi_a, linewidth=1.85)
    plot_clipped_series(ax_a, th_vhg, _mha_rel([extract_energy(p["rccsd"]) for p in vhg_r], e0_vhg),
                        "rccsd", y_lo_a, y_hi_a)
    plot_clipped_series(ax_a, th_vhg, _mha_rel([extract_energy(p["rccsd_t"]) for p in vhg_r], e0_vhg),
                        "rccsd_t", y_lo_a, y_hi_a)
    plot_clipped_series(ax_a, th_vhg, _mha_rel([p["energy_v2"] for p in vhg_v], e0_vhg),
                        "v2", y_lo_a, y_hi_a, markersize=3.0)
    plot_clipped_series(ax_a, th_vhg, _mha_rel([p["energy_t"] for p in vhg_v], e0_vhg),
                        "v2_t", y_lo_a, y_hi_a, markersize=2.6)

    ax_a.set_xlim(58.0, 122.0)
    ax_a.set_ylim(y_lo_a, y_hi_a)
    ax_a.set_xticks([60, 75, 90, 105, 120])
    ax_a.set_yticks([-80, -40, 0, 40, 80, 120])
    ax_a.set_xlabel("Angle, θ (°)")
    ax_a.set_ylabel("E(θ) − E(60°, FCI) (mHa)")
    ax_a.set_title("D₄ₕ H₄ / 6-31G (VHG & Compact)", loc="left", pad=6.5, fontsize=7.5, fontweight="bold")

    ax_a.annotate(
        "RCCSD cusp\n(+61.4 mHa)",
        xy=(89.4, 118.6), xytext=(60.5, 104.0),
        fontsize=6.0, fontweight="bold", color=COLORS["rccsd"], ha="left", va="center",
        arrowprops=dict(arrowstyle="-|>", color=COLORS["rccsd"], lw=0.75, shrinkA=2, shrinkB=3),
    )
    ax_a.annotate(
        "RCCSD(T)\n(−135.8 mHa)",
        xy=(89.3, -78.6), xytext=(60.0, -58.0),
        fontsize=6.0, fontweight="bold", color=COLORS["rccsd_t"], ha="left", va="center",
        arrowprops=dict(arrowstyle="-|>", color=COLORS["rccsd_t"], lw=0.75, shrinkA=2, shrinkB=3),
    )
    ax_a.text(120.0, 98.0, "v2(T): MAE 0.22 mHa\n0 cusp", fontsize=6.0, fontweight="bold",
              color=COLORS["v2_t"], ha="right", va="center")

    # Compact inset: H4 Compact / 6-31G zoomed at θ = 85°..95° (clear of θ=90° spike & right curve!)
    ax_in_a = ax_a.inset_axes([0.595, 0.080, 0.375, 0.295])
    cmp_r = [p for p in fci_ref["h4_compact_631g"]["points"] if 85.0 <= p["theta_deg"] <= 95.0]
    cmp_v = [a for a, p in zip(v2_res["results"]["h4_compact_631g"]["points"],
                               fci_ref["h4_compact_631g"]["points"]) if 85.0 <= p["theta_deg"] <= 95.0]
    th_cmp = [p["theta_deg"] for p in cmp_r]
    e90_cmp = extract_energy([p for p in cmp_r if p["theta_deg"] == 90.0][0]["fci"])
    yia_lo, yia_hi = -13.5, 4.5
    ax_in_a.axvline(90.0, color=COLORS["grid"], lw=0.6, ls="--", zorder=0)
    plot_clipped_series(ax_in_a, th_cmp, _mha_rel([extract_energy(p["fci"]) for p in cmp_r], e90_cmp),
                        "fci", yia_lo, yia_hi, linewidth=1.2)
    plot_clipped_series(ax_in_a, th_cmp, _mha_rel([extract_energy(p["rccsd"]) for p in cmp_r], e90_cmp),
                        "rccsd", yia_lo, yia_hi, linewidth=0.95, markersize=2.0)
    plot_clipped_series(ax_in_a, th_cmp, _mha_rel([extract_energy(p["rccsd_t"]) for p in cmp_r], e90_cmp),
                        "rccsd_t", yia_lo, yia_hi, linewidth=0.95, markersize=2.0)
    plot_clipped_series(ax_in_a, th_cmp, _mha_rel([p["energy_t"] for p in cmp_v], e90_cmp),
                        "v2_t", yia_lo, yia_hi, linewidth=1.2, markersize=2.2, markeredgewidth=0.25)
    ax_in_a.set_xlim(84.5, 95.5)
    ax_in_a.set_ylim(yia_lo, yia_hi)
    ax_in_a.set_xticks([85, 90, 95])
    ax_in_a.set_yticks([-10, 0])
    ax_in_a.tick_params(labelsize=5.6, length=1.8, pad=1.2)
    ax_in_a.set_title("H₄ Compact (mHa)", fontsize=5.8, fontweight="bold", pad=2.0, loc="left")
    ax_in_a.patch.set_facecolor("#FAFBFD")
    for sp in ("left", "bottom"):
        ax_in_a.spines[sp].set_linewidth(0.6)

    # ── Panel b: C2H4 / cc-pVDZ (48 AO) 90° biradical torsion ───────────────
    et_r = v2_ref["c2h4_torsion_ccpvdz"]["points"]
    et_v = v2_res["results"]["c2h4_torsion_ccpvdz"]["points"]
    phi = [p["phi_deg"] for p in et_r]

    def _rel_kcal(vals):
        e0 = vals[0]
        return [(v - e0) * HARTREE_TO_KCAL if v is not None else np.nan for v in vals]

    y_lo_b, y_hi_b = -4.0, 118.0
    plot_clipped_series(ax_b, phi, _rel_kcal([extract_energy(p["rhf"]) for p in et_r]), "rhf", y_lo_b, y_hi_b)
    plot_clipped_series(ax_b, phi, _rel_kcal([extract_energy(p["rccsd"]) for p in et_r]), "rccsd", y_lo_b, y_hi_b)
    plot_clipped_series(ax_b, phi, _rel_kcal([extract_energy(p["rccsd_t"]) for p in et_r]), "rccsd_t", y_lo_b, y_hi_b)
    plot_clipped_series(ax_b, phi, _rel_kcal([extract_energy(p["casscf_4_4"], "e_nevpt2") for p in et_r]), "nevpt2", y_lo_b, y_hi_b)
    plot_clipped_series(ax_b, phi, _rel_kcal([p["energy_v2"] for p in et_v]), "v2", y_lo_b, y_hi_b)
    plot_clipped_series(ax_b, phi, _rel_kcal([p["energy_t"] for p in et_v]), "v2_t", y_lo_b, y_hi_b)

    ax_b.set_xlim(-3.0, 94.0)
    ax_b.set_ylim(y_lo_b, y_hi_b)
    ax_b.set_xticks([0, 30, 60, 75, 90])
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_xlabel("C=C torsion angle, φ (°)")
    ax_b.set_ylabel("ΔE(φ) = E(φ) − E(0°) (kcal/mol)")
    ax_b.set_title("C₂H₄ / cc-pVDZ (48 AO biradical torsion)", loc="left", pad=6.5, fontsize=7.5, fontweight="bold")

    ax_b.text(88.0, 111.5, "RHF (110.2)", fontsize=6.0, color=COLORS["rhf"], fontweight="bold", ha="right", va="bottom")
    # Cleanly placed in pure open lower-right corner (φ=50..90, y=3..18)
    ax_b.text(
        91.0, 12.5,
        "v2(T): 74.45 vs 74.30\n(+0.15 kcal/mol, ⟨Ŝ²⟩ = 0)",
        fontsize=5.85, fontweight="bold", color=COLORS["v2_t"], ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.32", fc=COLORS["tint_blue"], ec="none"),
    )

    # Clean zoom inset of 75°..90° shifted right of left spine!
    ax_in_b = ax_b.inset_axes([0.145, 0.565, 0.405, 0.370])
    idx_et_z = [i for i, p in enumerate(phi) if p >= 75.0]
    phi_z = [phi[i] for i in idx_et_z]
    yib_lo, yib_hi = 61.5, 93.0

    def _slice_z(vals):
        rel = _rel_kcal(vals)
        return [rel[i] for i in idx_et_z]

    plot_clipped_series(ax_in_b, phi_z, _slice_z([extract_energy(p["rccsd"]) for p in et_r]),
                        "rccsd", yib_lo, yib_hi, linewidth=1.0, markersize=2.3)
    plot_clipped_series(ax_in_b, phi_z, _slice_z([extract_energy(p["rccsd_t"]) for p in et_r]),
                        "rccsd_t", yib_lo, yib_hi, linewidth=1.05, markersize=2.5)
    plot_clipped_series(ax_in_b, phi_z, _slice_z([extract_energy(p["casscf_4_4"], "e_nevpt2") for p in et_r]),
                        "nevpt2", yib_lo, yib_hi, linewidth=1.1, markersize=2.3)
    plot_clipped_series(ax_in_b, phi_z, _slice_z([p["energy_v2"] for p in et_v]),
                        "v2", yib_lo, yib_hi, linewidth=1.05, markersize=2.3)
    plot_clipped_series(ax_in_b, phi_z, _slice_z([p["energy_t"] for p in et_v]),
                        "v2_t", yib_lo, yib_hi, linewidth=1.35, markersize=2.5, markeredgewidth=0.25)
    ax_in_b.set_xlim(74.0, 91.2)
    ax_in_b.set_ylim(yib_lo, yib_hi)
    ax_in_b.set_xticks([75, 85, 90])
    ax_in_b.set_yticks([65, 75, 85])
    ax_in_b.tick_params(labelsize=5.6, length=1.8, pad=1.2)
    ax_in_b.set_title("Zoom: 75°–90°", fontsize=5.8, fontweight="bold", pad=2.0)
    ax_in_b.patch.set_facecolor("#FAFBFD")
    for sp in ("left", "bottom"):
        ax_in_b.spines[sp].set_linewidth(0.6)

    # ── Panel c: BeH2 C2v insertion (cc-pVDZ, z >= 2.0) + H + H2 -> H3‡ inset
    be_pairs = [(a, b) for a, b in zip(v2_res["results"]["beh2_c2v_ccpvdz"]["points"],
                                       v2_ref["beh2_c2v_ccpvdz"]["points"]) if b["z_bohr"] >= 2.0]
    be_v = [x[0] for x in be_pairs]
    be_r = [x[1] for x in be_pairs]
    z_be = [p["z_bohr"] for p in be_r]
    e_base_be = -15.770

    y_lo_c, y_hi_c = -2.0, 138.0
    plot_clipped_series(ax_c, z_be, _mha_rel([extract_energy(p["casscf_4_6"], "e_nevpt2") for p in be_r], e_base_be),
                        "nevpt2", y_lo_c, y_hi_c)
    plot_clipped_series(ax_c, z_be, _mha_rel([extract_energy(p["rccsd"]) for p in be_r], e_base_be),
                        "rccsd", y_lo_c, y_hi_c)
    plot_clipped_series(ax_c, z_be, _mha_rel([extract_energy(p["rccsd_t"]) for p in be_r], e_base_be),
                        "rccsd_t", y_lo_c, y_hi_c)
    plot_clipped_series(ax_c, z_be, _mha_rel([p["energy_v2"] for p in be_v], e_base_be),
                        "v2", y_lo_c, y_hi_c)
    plot_clipped_series(ax_c, z_be, _mha_rel([p["energy_t"] for p in be_v], e_base_be),
                        "v2_t", y_lo_c, y_hi_c)

    ax_c.set_xlim(1.94, 4.08)
    ax_c.set_ylim(y_lo_c, y_hi_c)
    ax_c.set_xticks([2.0, 2.5, 3.0, 3.5, 4.0])
    ax_c.set_yticks([0, 20, 40, 60, 80, 100, 120])
    ax_c.set_xlabel("Be–H₂ insertion coordinate, z (bohr)")
    ax_c.set_ylabel("E(z) + 15.77 Ha (mHa)")
    ax_c.set_title("BeH₂ C₂ᵥ avoided crossing (cc-pVDZ) & H₃‡", loc="left", pad=6.5, fontsize=7.5, fontweight="bold")

    ax_c.annotate(
        "RCCSD / (T)\ncrossing spike",
        xy=(2.85, 123.1), xytext=(2.02, 120.0),
        fontsize=6.0, fontweight="bold", color=COLORS["rccsd_t"], ha="left", va="center",
        arrowprops=dict(arrowstyle="-|>", color=COLORS["rccsd_t"], lw=0.75, shrinkA=2, shrinkB=3),
    )
    ax_c.text(4.02, 122.0, "Smooth v2(T)\nNPE 9.5 mHa", fontsize=6.0, fontweight="bold",
              color=COLORS["v2_t"], ha="right", va="center")

    # Inset: H + H2 -> H3‡ / cc-pVDZ exact FCI barrier cleanly tucked under BeH2 arch
    ax_in_c = ax_c.inset_axes([0.255, 0.140, 0.405, 0.275])
    h3_r = v2_ref["h3_barrier_ccpvdz"]["profile"]
    h3_v = v2_res["results"]["h3_barrier_ccpvdz"]["profile"]
    e_sep_fci = extract_energy(v2_ref["h3_barrier_ccpvdz"]["h_atom"]["fci"]) + extract_energy(v2_ref["h3_barrier_ccpvdz"]["h2_reactant"]["fci"])
    e_sep_v2t = v2_res["results"]["h3_barrier_ccpvdz"]["h_atom"]["energy_t"] + v2_res["results"]["h3_barrier_ccpvdz"]["h2_reactant"]["energy_t"]
    idx_h3 = [1, 2, 3, 4, 5]
    x_h3 = [h3_r[i]["r2_ang"] - h3_r[i]["r1_ang"] for i in idx_h3]
    y_h3_fci = [(extract_energy(h3_r[i]["fci"]) - e_sep_fci) * HARTREE_TO_KCAL for i in idx_h3]
    y_h3_v2t = [(h3_v[i]["energy_t"] - e_sep_v2t) * HARTREE_TO_KCAL for i in idx_h3]

    yic_lo, yic_hi = -1.2, 15.0
    plot_clipped_series(ax_in_c, x_h3, y_h3_fci, "fci", yic_lo, yic_hi, linewidth=1.2)
    plot_clipped_series(ax_in_c, x_h3, y_h3_v2t, "v2_t", yic_lo, yic_hi, linewidth=1.15, markersize=2.3, markeredgewidth=0.25)
    ax_in_c.set_xlim(2.40, -0.15)
    ax_in_c.set_ylim(yic_lo, yic_hi)
    ax_in_c.set_xticks([2.0, 1.0, 0.0])
    ax_in_c.set_yticks([0, 5, 10])
    ax_in_c.set_xlabel("r₂ − r₁ (Å)", fontsize=5.5, labelpad=1.0)
    ax_in_c.tick_params(labelsize=5.4, length=1.8, pad=1.0)
    # Place title cleanly INSIDE upper-left open quadrant of inset (zero arch collision!)
    ax_in_c.text(2.30, 14.0, "H+H₂→H₃‡ (kcal/mol)\n+0.40 vs FCI", fontsize=5.3, fontweight="bold",
                 color=COLORS["ink"], ha="left", va="top")
    ax_in_c.patch.set_facecolor("#FAFBFD")
    for sp in ("left", "bottom"):
        ax_in_c.spines[sp].set_linewidth(0.6)

    # ── Panel d: He2 / aug-cc-pVDZ CP dispersion (R >= 2.60 Å) + EX2-V inset ─
    he_pairs = [(a, b) for a, b in zip(v2_res["results"]["he2_augccpvdz_cp"]["points"],
                                       fci_ref["he2_augccpvdz_cp"]["points"]) if b["r_ang"] >= 2.60]
    he_v = [x[0] for x in he_pairs]
    he_r = [x[1] for x in he_pairs]
    r_he = [p["r_ang"] for p in he_r]

    y_lo_d, y_hi_d = -34.0, 84.0
    ax_d.axhline(0.0, color=COLORS["muted"], lw=0.75, ls="--", zorder=1)
    plot_clipped_series(ax_d, r_he, [p["e_int_cp_uha"]["rmp2"] for p in he_r], "rmp2", y_lo_d, y_hi_d)
    plot_clipped_series(ax_d, r_he, [p["e_int_cp_uha"]["rccsd"] for p in he_r], "rccsd", y_lo_d, y_hi_d)
    plot_clipped_series(ax_d, r_he, [p["e_int_cp_uha"]["rccsd_t"] for p in he_r], "rccsd_t", y_lo_d, y_hi_d)
    plot_clipped_series(ax_d, r_he, [p["e_int_cp_uha"]["fci"] for p in he_r], "fci", y_lo_d, y_hi_d, linewidth=1.65)
    plot_clipped_series(ax_d, r_he, [p["e_int_cp_uha"]["v2"] for p in he_v], "v2", y_lo_d, y_hi_d)
    plot_clipped_series(ax_d, r_he, [p["e_int_cp_uha"]["v2_t"] for p in he_v], "v2_t", y_lo_d, y_hi_d)

    ax_d.set_xlim(2.54, 6.12)
    ax_d.set_ylim(y_lo_d, y_hi_d)
    ax_d.set_xticks([2.6, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0])
    ax_d.set_yticks([-20, 0, 20, 40, 60, 80])
    ax_d.set_xlabel("He–He distance, R (Å)")
    ax_d.set_ylabel("CP interaction energy, ΔE(CP) (μHa)")
    ax_d.set_title("He₂ / aug-cc-pVDZ dispersion & EX2-V", loc="left", pad=6.5, fontsize=7.5, fontweight="bold")

    # Cleanly placed well below the tail in open lower-right whitespace (R=3.9..6.0, y=-14..-31)
    ax_d.text(
        6.02, -21.5,
        "13/13 var. · R≥3 Å MAE 0.96 μHa\nFlat −C₆/R⁶ (30.9×10³ μHa·Å⁶)",
        fontsize=5.8, fontweight="bold", color=COLORS["v2_t"], ha="right", va="center",
    )

    # Inset: EX2-V He...Be/6-31G size-consistency breakthrough (log bar with explicit bottom & Unicode ticks!)
    ax_in_d = ax_d.inset_axes([0.46, 0.48, 0.51, 0.45])
    log_floor = 1e-7
    sc_vals = np.maximum(
        np.array([
            abs(v1_res["scorecard"]["size_consistency_uha"]["he_be_631g"]),
            abs(v2_res["scorecard"]["size_consistency_uha"]["v2"]["he_be_631g"]),
        ], dtype=float),
        log_floor * 1.1,
    )
    assert not np.any(sc_vals <= 0), "Log-scale bar heights must be strictly positive"
    ax_in_d.bar(
        [0, 1], sc_vals - log_floor, bottom=log_floor, width=0.52,
        color=[COLORS["v1"], COLORS["v2_t"]], edgecolor=COLORS["ink"], linewidth=0.6,
    )
    ax_in_d.set_yscale("log")
    ax_in_d.set_ylim(log_floor, 1e1)
    ax_in_d.set_xlim(-0.55, 1.55)
    ax_in_d.set_xticks([0, 1])
    ax_in_d.set_xticklabels(["v1\n(Boys/h)", "v2\n(EX2-V)"], fontsize=5.7)
    ax_in_d.set_yticks([1e-6, 1e-3, 1e0])
    ax_in_d.set_yticklabels(["10⁻⁶", "10⁻³", "10⁰"], fontsize=5.7)
    ax_in_d.tick_params(axis="y", length=1.8, pad=1.2)
    ax_in_d.tick_params(axis="x", length=0, pad=2.0)
    ax_in_d.set_ylabel("|ΔE(SC)| (μHa)", fontsize=5.7, labelpad=1.5)
    ax_in_d.set_title("He···Be / 6-31G (328,000×)", fontsize=5.8, fontweight="bold", pad=2.0)
    ax_in_d.text(0, sc_vals[0] * 1.8, "0.487", fontsize=5.6, ha="center", va="bottom", color=COLORS["ink"])
    ax_in_d.text(1, sc_vals[1] * 2.2, "1.5×10⁻⁶", fontsize=5.6, fontweight="bold", ha="center", va="bottom", color=COLORS["v2_t"])
    ax_in_d.patch.set_facecolor("#FAFBFD")
    for sp in ("left", "bottom"):
        ax_in_d.spines[sp].set_linewidth(0.6)

    # ── Shared top legend strip ──────────────────────────────────────────────
    legend_keys = ["fci", "v2_t", "v2", "nevpt2", "rccsd_t", "rccsd", "rmp2", "rhf"]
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
        ncol=4,
        frameon=False,
        columnspacing=1.5,
        handlelength=2.1,
        handletextpad=0.45,
        fontsize=6.9,
    )

    for ax, letter in zip((ax_a, ax_b, ax_c, ax_d), ("a", "b", "c", "d")):
        add_panel_label(ax, letter, x_offset_pt=-28.0, y_offset_pt=6.0, fontsize=9.0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    stem = "fig3_degeneracy_biradical_dispersion"

    require_matplotlib_panel_alignment(
        fig,
        exclude_axes=[ax_in_a, ax_in_b, ax_in_c, ax_in_d],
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
