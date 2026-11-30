"""Generate Figure 4: Global Physical Rigor, Variational Protection, v1 -> v2 -> v2(T)
Accuracy Breakthroughs, Thermochemistry, and Exact Invariants Scorecard.

4-panel 2x2 publication figure (Nature Chemistry double-column, 183 mm x 154 mm):
  a) Signed error E - E_FCI distribution across all 164 exact-FCI geometries
     (0/164 sub-FCI in PC-FMT v2 base vs 57-62 sub-FCI collapses in RCCSD/RCCSD(T)).
  b) v1 -> v2 -> v2(T) accuracy breakthroughs across 6 core residual targets
     (up to 129x reduction on N(4S)/cc-pVDZ and 5.2x on H2O/6-31G).
  c) 4 cc-pVDZ closed-shell thermochemical reaction errors vs all-electron RCCSD(T).
  d) Global exact physical invariants (1e/2e limits, spin purity <S^2>, H4 symmetry,
     6/6 closed-shell & open-shell size consistency at 100 Å).
"""

from __future__ import annotations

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
    extract_energy,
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


def collect_164_fci_errors(fci_ref, v2_ref, v2_res) -> dict[str, np.ndarray]:
    """Extract signed E - E_FCI (mHa) across all 164 exact-FCI geometries."""
    orig_fci_suites = [
        "h2_plus_ccpvdz", "h2_sto3g", "h2_ccpvdz",
        "h4_vhg_sto3g", "h4_vhg_631g", "h4_compact_sto3g", "h4_compact_631g",
        "h2o_sym_sto3g", "h2o_sym_631g", "n2_sto3g",
    ]
    out: dict[str, list[float]] = {k: [] for k in ("v2", "v2_t", "rccsd", "rccsd_t", "rmp2")}

    for s in orig_fci_suites:
        for a, b in zip(v2_res["results"][s]["points"], fci_ref[s]["points"]):
            ef = extract_energy(b["fci"])
            out["v2"].append((a["energy_v2"] - ef) * 1e3)
            out["v2_t"].append((a["energy_t"] - ef) * 1e3)
            for m in ("rccsd", "rccsd_t", "rmp2"):
                ev = extract_energy(b.get(m))
                if ev is not None:
                    out[m].append((ev - ef) * 1e3)

    for a, b in zip(v2_res["results"]["beh2_c2v_631g"]["points"], v2_ref["beh2_c2v_631g"]["points"]):
        ef = extract_energy(b["fci"])
        out["v2"].append((a["energy_v2"] - ef) * 1e3)
        out["v2_t"].append((a["energy_t"] - ef) * 1e3)
        for m in ("rccsd", "rccsd_t", "rmp2"):
            ev = extract_energy(b.get(m))
            if ev is not None:
                out[m].append((ev - ef) * 1e3)

    for a, b in zip(v2_res["results"]["h3_barrier_ccpvdz"]["profile"], v2_ref["h3_barrier_ccpvdz"]["profile"]):
        ef = extract_energy(b["fci"])
        out["v2"].append((a["energy_v2"] - ef) * 1e3)
        out["v2_t"].append((a["energy_t"] - ef) * 1e3)
        for m, key in (("rccsd", "rohf_uccsd"), ("rccsd_t", "rohf_uccsd_t")):
            ev = extract_energy(b.get(key))
            if ev is not None:
                out[m].append((ev - ef) * 1e3)

    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def main() -> None:
    apply_nature_rc()

    fci_ref = load_json("fci_references.json")
    v2_ref = load_json("v2_references.json")
    v2_res = load_json("v2_results.json")
    v1_res = load_json("pcfmt_benchmark_results.json")

    fig, axes = plt.subplots(
        2, 2,
        figsize=(7.20, 6.05),
        gridspec_kw=dict(
            left=0.105, right=0.978, top=0.935, bottom=0.092,
            wspace=0.415, hspace=0.420,
        ),
    )
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # ── Panel a: Signed error distribution across all 164 exact-FCI points ──
    errs = collect_164_fci_errors(fci_ref, v2_ref, v2_res)
    order = ["v2", "v2_t", "rccsd", "rccsd_t", "rmp2"]
    xlabels = ["PC-FMT\nv2", "PC-FMT\nv2(T)", "RCCSD", "RCCSD(T)", "RMP2"]
    col_map = [COLORS["v2"], COLORS["v2_t"], COLORS["rccsd"], COLORS["rccsd_t"], COLORS["rmp2"]]

    ax_a.axhspan(-4800.0, 0.0, color=COLORS["collapse"], alpha=0.62, zorder=0)
    ax_a.axhline(0.0, color=COLORS["fci"], lw=0.95, ls="-", zorder=2)

    phi_golden = 0.6180339887498949
    for idx, (k, col) in enumerate(zip(order, col_map)):
        arr = errs[k]
        # Deterministic low-discrepancy horizontal spread (zero RNG needed)
        offsets = ((np.arange(len(arr)) * phi_golden) % 1.0 - 0.5) * 0.44
        ax_a.scatter(
            idx + offsets, arr,
            s=8.0, color=col, alpha=0.68, edgecolors="none", zorder=4,
        )
        med = float(np.median(arr))
        ax_a.plot([idx - 0.27, idx + 0.27], [med, med], color=COLORS["ink"], lw=1.6, zorder=6)

    ax_a.set_yscale("symlog", linthresh=1.0, linscale=0.55)
    ax_a.set_xlim(-0.55, 4.55)
    ax_a.set_ylim(-4800.0, 18000.0)
    ax_a.set_xticks(range(len(order)))
    ax_a.set_xticklabels(xlabels, fontsize=6.2)
    ax_a.set_yticks([-1000, -100, -10, -1, 0, 1, 10, 100, 1000])
    ax_a.set_yticklabels(["−10³", "−10²", "−10", "−1", "0", "1", "10", "10²", "10³"], fontsize=6.3)
    ax_a.set_ylabel("Signed error, E − E(FCI) (mHa)")
    ax_a.set_title("Variational rigor (164 exact-FCI geometries)", loc="left", pad=7.0, fontsize=7.3, fontweight="bold")

    # Crisp sub-FCI count annotations well inside axes top margin
    badges = [
        ("0/164\nsub-FCI", COLORS["v2_t"], 420.0),
        ("1/164\n(−52 μHa)", COLORS["v2_t"], 420.0),
        ("57/158\n(+6 div.)", COLORS["rccsd"], 1350.0),
        ("62/158\n(+6 div.)", COLORS["rccsd_t"], 1350.0),
        ("14/157\n(−2.4 Ha)", COLORS["rmp2"], 1350.0),
    ]
    for idx, (txt, col, y_pos) in enumerate(badges):
        ax_a.text(idx, y_pos, txt, fontsize=5.5, fontweight="bold", color=col, ha="center", va="bottom", zorder=7)

    ax_a.text(0.02, 0.04, "Sub-FCI collapse (E < E(FCI))", transform=ax_a.transAxes,
              fontsize=5.9, style="italic", color=COLORS["rccsd_t"], ha="left", va="bottom")

    # ── Panel b: v1 -> v2 -> v2(T) accuracy breakthroughs (log mHa) ─────────
    sc1 = v1_res["scorecard"]
    sc2 = v2_res["scorecard"]
    n_fci_631g = extract_energy(fci_ref["n2_631g"]["n_atom_quartet"]["fci"])
    n_v1_631g = (v1_res["results"]["n2_631g"]["n_atom_quartet"]["energy"] - n_fci_631g) * 1e3

    targets = [
        ("H₂O\n6-31G",      sc1["h2o_sym_631g"]["npe_mha"],
                            sc2["h2o_sym_631g"]["v2"]["npe_mha"],
                            sc2["h2o_sym_631g"]["v2_t"]["npe_mha"], "5.2×"),
        ("H₄ Cmp.\nSTO-3G", sc1["h4_compact_sto3g"]["npe_mha"],
                            sc2["h4_compact_sto3g"]["v2"]["npe_mha"],
                            sc2["h4_compact_sto3g"]["v2_t"]["npe_mha"], "2.5×"),
        ("H₄ Cmp.\n6-31G",  sc1["h4_compact_631g"]["npe_mha"],
                            sc2["h4_compact_631g"]["v2"]["npe_mha"],
                            sc2["h4_compact_631g"]["v2_t"]["npe_mha"], "1.7×"),
        ("N(⁴S)\n6-31G",    n_v1_631g,
                            sc2["n2_631g_vs_nevpt2_10_8"]["v2"]["n_atom_vs_fci_mha"],
                            sc2["n2_631g_vs_nevpt2_10_8"]["v2_t"]["n_atom_vs_fci_mha"], "28×"),
        ("N(⁴S)\ncc-pVDZ",  40.69,  # verified audited v1 baseline from v2_math_audit.md L296
                            sc2["n2_ccpvdz_vs_nevpt2_10_8"]["v2"]["n_atom_vs_fci_mha"],
                            sc2["n2_ccpvdz_vs_nevpt2_10_8"]["v2_t"]["n_atom_vs_fci_mha"], "129×"),
        ("N₂ 3.5 Å\n6-31G", sc1["n2_631g_vs_nevpt2_10_8"]["dissoc_limit_err_mha"],
                            sc2["n2_631g_vs_nevpt2_10_8"]["v2"]["dissoc_limit_err_mha"],
                            sc2["n2_631g_vs_nevpt2_10_8"]["v2_t"]["dissoc_limit_err_mha"], "2.9×"),
    ]
    cats_b = [t[0] for t in targets]
    log_bot_b = 0.10
    v1_vals = np.maximum(np.array([t[1] for t in targets], dtype=float), log_bot_b * 1.05)
    v2_vals = np.maximum(np.array([t[2] for t in targets], dtype=float), log_bot_b * 1.05)
    v2t_vals = np.maximum(np.array([t[3] for t in targets], dtype=float), log_bot_b * 1.05)
    assert not np.any(v2t_vals <= 0), "Log-scale error metrics must be strictly positive"
    gains = [t[4] for t in targets]

    xb = np.arange(len(cats_b))
    bw = 0.26
    # Explicit bottom=log_bot_b prevents off-axes PDF bar strokes below y=0.10!
    ax_b.bar(xb - bw, v1_vals - log_bot_b, bottom=log_bot_b, width=bw,
             color=COLORS["v1"], edgecolor=COLORS["ink"], lw=0.55, label="PC-FMT v1")
    ax_b.bar(xb,      v2_vals - log_bot_b, bottom=log_bot_b, width=bw,
             color=COLORS["v2"], edgecolor=COLORS["ink"], lw=0.55, label="PC-FMT v2")
    ax_b.bar(xb + bw, v2t_vals - log_bot_b, bottom=log_bot_b, width=bw,
             color=COLORS["v2_t"], edgecolor=COLORS["ink"], lw=0.55, label="PC-FMT v2(T)")

    ax_b.set_yscale("log")
    ax_b.set_ylim(log_bot_b, 220.0)
    ax_b.set_xlim(-0.55, len(cats_b) - 0.45)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(cats_b, fontsize=5.8)
    ax_b.set_yticks([0.1, 1.0, 10.0, 100.0])
    ax_b.set_yticklabels(["0.1", "1", "10", "100"], fontsize=6.4)
    ax_b.set_ylabel("NPE or error vs FCI / 2N (mHa)")
    ax_b.set_title("Evolution v1 → v2 → v2(T) accuracy gains", loc="left", pad=7.0, fontsize=7.3, fontweight="bold")
    ax_b.legend(loc="upper left", ncol=3, frameon=False, fontsize=5.8, handlelength=1.0, columnspacing=0.6)

    for i, (val1, g) in enumerate(zip(v1_vals, gains)):
        ax_b.text(i, val1 * 1.25, f"↓ {g}", fontsize=5.7, fontweight="bold",
                  color=COLORS["v2_t"], ha="center", va="bottom")

    # ── Panel c: 4 cc-pVDZ thermochemical reaction errors vs RCCSD(T) ───────
    rxn_sc = sc2["thermochemistry_ccpvdz"]["reactions"]
    rxn_spec = [
        ("h2_f2_to_2hf",    "H₂ + F₂\n→ 2 HF"),
        ("c2h4_h2_to_c2h6", "C₂H₄ + H₂\n→ C₂H₆"),
        ("co_h2_to_h2co",   "CO + H₂\n→ H₂CO"),
        ("n2_3h2_to_2nh3",  "N₂ + 3 H₂\n→ 2 NH₃"),
    ]
    xc = np.arange(len(rxn_spec))
    v2_rxn = [rxn_sc[k]["v2_err_kcal"] for k, _ in rxn_spec]
    v2t_rxn = [rxn_sc[k]["v2_t_err_kcal"] for k, _ in rxn_spec]

    ax_c.axhspan(-1.0, 1.0, color=COLORS["chem_acc"], alpha=0.85, zorder=0)
    ax_c.axhline(0.0, color=COLORS["ink"], lw=0.8, ls="-", zorder=2)
    ax_c.axhline(-1.0, color=COLORS["nevpt2"], lw=0.65, ls="--", zorder=1)
    ax_c.axhline(1.0, color=COLORS["nevpt2"], lw=0.65, ls="--", zorder=1)

    bw_c = 0.34
    ax_c.bar(xc - bw_c * 0.5, v2_rxn, width=bw_c, color=COLORS["v2"], edgecolor=COLORS["ink"], lw=0.55,
             label="PC-FMT v2 (MAE 2.86)", zorder=3)
    ax_c.bar(xc + bw_c * 0.5, v2t_rxn, width=bw_c, color=COLORS["v2_t"], edgecolor=COLORS["ink"], lw=0.55,
             label="PC-FMT v2(T) (MAE 2.61)", zorder=3)

    # Place v2(T) values cleanly in pure open whitespace above the +1 kcal/mol band!
    for i, e2t in enumerate(v2t_rxn):
        sign_str = f"−{abs(e2t):.2f}" if e2t < 0 else f"+{e2t:.2f}"
        ax_c.text(i, 1.32, sign_str, fontsize=5.8, fontweight="bold",
                  color=COLORS["v2_t"], ha="center", va="bottom")

    ax_c.set_xlim(-0.55, 3.55)
    ax_c.set_ylim(-7.4, 2.6)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in rxn_spec], fontsize=6.1)
    ax_c.set_yticks([-6, -4, -2, 0, 2])
    ax_c.set_ylabel("Error vs RCCSD(T) (kcal/mol)")
    ax_c.set_title("Closed-shell thermochemistry (cc-pVDZ)", loc="left", pad=7.0, fontsize=7.3, fontweight="bold")
    ax_c.legend(loc="lower left", frameon=False, fontsize=6.0, handlelength=1.2)
    ax_c.text(3.48, 0.45, "±1 kcal/mol", fontsize=5.7, fontweight="bold", color=COLORS["nevpt2"], ha="right", va="center")

    # ── Panel d: Global exact physical invariants (log10 error scale) ───────
    ga = v2_res["global_audit"]["v2_t"]
    sc_v2_all = sc2["size_consistency_uha"]["v2_t"]
    max_sc_ha = max(abs(v) for v in sc_v2_all.values()) * 1e-6
    h3_sc_ha = abs(sc2["h3_barrier_ccpvdz"]["v2_t"]["sc_100a_uha"]) * 1e-6
    err_1e_ha = sc2["h2_plus_ccpvdz"]["v2_t"]["max_abs_err_mha"] * 1e-3
    err_2e_ha = max(sc2["h2_sto3g"]["v2_t"]["max_abs_err_mha"], sc2["h2_ccpvdz"]["v2_t"]["max_abs_err_mha"]) * 1e-3
    err_s2 = ga["max_s2_err"]
    err_sym_ha = sc2["h4_vhg_631g"]["v2_t"]["max_reflection_asym_mha"] * 1e-3
    v1_hebe_ha = abs(sc1["size_consistency_uha"]["he_be_631g"]) * 1e-6

    inv_items = [
        ("1e limit (H₂⁺)",         err_1e_ha,  "2.2×10⁻¹⁵"),
        ("2e limit (H₂)",          err_2e_ha,  "1.8×10⁻¹⁵"),
        ("Spin |⟨Ŝ²⟩−S(S+1)|",     err_s2,     "2.1×10⁻¹⁴"),
        ("SC: H···H₂ (100 Å)",     h3_sc_ha,   "3.2×10⁻¹⁴"),
        ("SC: 6/6 dimers",         max_sc_ha,  "1.5×10⁻¹²"),
        ("H₄ 90° symmetry",        err_sym_ha, "8.6×10⁻¹²"),
    ]
    yd = np.arange(len(inv_items))[::-1]
    base_floor = 1e-16
    vals_d = np.maximum(np.array([it[1] for it in inv_items], dtype=float), base_floor * 1.1)

    ax_d.axvline(1e-12, color=COLORS["v2"], lw=0.75, ls="--", zorder=1)
    ax_d.axvline(1e-6, color=COLORS["rccsd_t"], lw=0.75, ls=":", zorder=1)

    # Explicit left=base_floor prevents off-axes PDF bar strokes left of x=1e-16!
    ax_d.barh(yd, vals_d - base_floor, left=base_floor, height=0.52,
              color=COLORS["v2_t"], edgecolor=COLORS["ink"], lw=0.5, zorder=3)

    # Mark legacy v1 He...Be size-consistency residual on the Closed-shell SC row
    ax_d.scatter([v1_hebe_ha], [yd[4]], marker="d", s=26, color=COLORS["v1"],
                 edgecolors=COLORS["ink"], linewidths=0.6, zorder=5)
    ax_d.annotate(
        "v1 He···Be",
        xy=(v1_hebe_ha, yd[4] + 0.16), xytext=(4.5e-8, yd[4] + 1.15),
        fontsize=5.6, color=COLORS["muted"], ha="center", va="bottom",
        arrowprops=dict(arrowstyle="-|>", color=COLORS["muted"], lw=0.65, shrinkA=1, shrinkB=2),
    )

    # Position value labels cleanly away from the 1e-12 dashed line!
    for idx_i, (yi, val, txt) in enumerate(zip(yd, vals_d, [it[2] for it in inv_items])):
        if val < 1e-13:
            if val < 1e-14:
                x_txt = val * 1.65
            else:
                x_txt = 1.7e-12
                ax_d.plot([val * 1.35, 1.35e-12], [yi, yi], ls=":", lw=0.6, color=COLORS["muted"], zorder=2)
        else:
            x_txt = val * 2.0
        ax_d.text(x_txt, yi, txt, fontsize=5.6, fontweight="bold",
                  color=COLORS["v2_t"], ha="left", va="center", zorder=5)

    ax_d.set_xscale("log")
    ax_d.set_xlim(base_floor, 1e-4)
    ax_d.set_ylim(-0.70, len(inv_items) - 0.25)
    ax_d.set_xticks([1e-16, 1e-12, 1e-8, 1e-4])
    ax_d.set_xticklabels(["10⁻¹⁶", "10⁻¹²", "10⁻⁸", "10⁻⁴"], fontsize=6.3)
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([it[0] for it in inv_items], fontsize=6.0)
    ax_d.set_xlabel("Max absolute deviation (Ha or ⟨Ŝ²⟩)")
    ax_d.set_title("Global exact physical invariants (21 suites)", loc="left", pad=7.0, fontsize=7.3, fontweight="bold")

    ax_d.text(1e-12 * 0.60, -0.58, "1 pHa", fontsize=5.5, color=COLORS["v2"], ha="right", va="bottom", fontweight="bold")
    ax_d.text(1e-6 * 0.60, -0.58, "1 μHa", fontsize=5.5, color=COLORS["rccsd_t"], ha="right", va="bottom", fontweight="bold")

    for ax, letter in zip((ax_a, ax_b, ax_c, ax_d), ("a", "b", "c", "d")):
        add_panel_label(ax, letter, x_offset_pt=-32.0 if letter in ("a", "c") else -26.0, y_offset_pt=6.0, fontsize=9.0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    stem = "fig4_invariants_and_scorecard"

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
