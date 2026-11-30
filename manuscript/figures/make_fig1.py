"""Generate Figure 1: PC-FMT v2 + Intruder-Free PC-FMT(T) Architecture Schematic.

Publication-ready 3-panel vector schematic (Nature Chemistry double-column,
183 mm x 138 mm) drawn in true physical millimeter coordinates (`aspect='equal'`)
so every circle, rounded corner, arrowhead, and text element is geometrically exact.
  a) 4-factor spin-pure single-configuration wavefunction & zero-active-space
     topological orbital partition (Layers 1 -> 4).
  b) EPV spin-collision breakdown of exponential CCSD vs Pauli-disjoint
     bipartite hypermatching with Kikuchi-3 & self-edge-free virtual cavity.
  c) EX2-V SO(3) shell locking & Intruder-Free Arrowhead PC-FMT(T) manifold.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _pub_style import (
    COLORS,
    OUT_DIR,
    QA_DIR,
    add_panel_label,
    apply_nature_rc,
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


def _box(
    ax: mpl.axes.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 0.85,
    ls: str = "-",
    r: float = 1.6,
    zorder: int = 2,
) -> FancyBboxPatch:
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(p)
    return p


def _arrow(
    ax: mpl.axes.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = COLORS["ink"],
    lw: float = 1.15,
    ms: float = 8.0,
    ls: str = "-",
    zorder: int = 4,
) -> None:
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>",
        mutation_scale=ms,
        color=color,
        linewidth=lw,
        linestyle=ls,
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(arr)


def _setup_mm_canvas(ax: mpl.axes.Axes, w_mm: float, h_mm: float) -> None:
    ax.set_xlim(0.0, w_mm)
    ax.set_ylim(0.0, h_mm)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_facecolor("white")


def draw_panel_a(ax: mpl.axes.Axes, W: float, H: float) -> None:
    """Panel a: 4-factor wavefunction & zero-active-space topological partition."""
    _setup_mm_canvas(ax, W, H)
    _box(ax, 0.3, 0.3, W - 0.6, H - 0.6, fc="#FAFBFD", ec="#D5DBE3", lw=0.75, r=2.0, zorder=0)

    # Top centered 2-line banner: 4-factor wavefunction (zero text overlap!)
    bx, by, bw, bh = 3.0, H - 15.5, W - 6.0, 12.8
    _box(ax, bx, by, bw, bh, fc=COLORS["tint_blue"], ec=COLORS["v2_t"], lw=0.95, r=1.8, zorder=2)
    ax.text(
        W * 0.5, by + bh * 0.69,
        "4-Factor Spin-Pure Wavefunction:   |Ψ⟩ = Û₁(κ) · Ûₚ(θ) · M̂ᵈʸⁿ(C) · M̂ˢᵖⁱⁿ(cᵀᵀ) |Φ₀⟩",
        fontsize=7.7, fontweight="bold", color=COLORS["ink"], ha="center", va="center", zorder=3,
    )
    ax.text(
        W * 0.5, by + bh * 0.24,
        "Pure wavefunction · Zero DFT · Zero active-space choice · Exact ⟨Ŝ²⟩ = S(S + 1) · Strictly size-consistent",
        fontsize=6.3, color=COLORS["v2_t"], ha="center", va="center", zorder=3,
    )

    # 4 equal-width horizontal layer cards
    stages = [
        dict(
            num="1",
            title="Layer 1: Pair-Canonical",
            sub="Û₁(κ) · Ûₚ(θ)",
            lines=[
                "Auto-partition, zero input:",
                "nₚ = Σ min(nᵈ, nᵛ) pairs",
                "Bonding–antibonding (gᵢ, uᵢ)",
                "2nd-order L1+2 precond.",
            ],
            fc=COLORS["tint_slate"],
            ec="#6E7C8C",
            badge_fc="#4D5B6B",
        ),
        dict(
            num="2",
            title="Layer 2: Spin Recoupling",
            sub="M̂ˢᵖⁱⁿ(cᵀᵀ)",
            lines=[
                "Triplet-pair recoupling",
                "[Tᵢ ⊗ Tⱼ]₀ (multi-bond)",
                "Heilmann–Lieb Kikuchi-3",
                "Z(spin) ≥ Z(CI) (variational)",
            ],
            fc=COLORS["tint_teal"],
            ec=COLORS["nevpt2"],
            badge_fc=COLORS["nevpt2"],
        ),
        dict(
            num="3",
            title="Layer 3: Dynamic Cavity",
            sub="M̂ᵈʸⁿ(C)  [O(N⁶) / O(N⁴)]",
            lines=[
                "Matrix-free Classes A–D,",
                "A(Oβ)/A(rad) & 15×15 Cl. C",
                "Self-edge-free virt. cavity",
                "EX2-V SO(3) virtual gauge",
            ],
            fc=COLORS["tint_blue"],
            ec=COLORS["v2"],
            badge_fc=COLORS["v2"],
        ),
        dict(
            num="4",
            title="Layer 4: PC-FMT(T)",
            sub="ΔE(T)  [O(N⁷) / O(N⁴)]",
            lines=[
                "Orthogonal T(ext) ⊕ T(int)",
                "Pure-2-RDM S₃ spin metric",
                "2-pass Arrowhead secular",
                "Intruder-free; ≡ 0 (N ≤ 2)",
            ],
            fc="#E3EDF8",
            ec=COLORS["v2_t"],
            badge_fc=COLORS["v2_t"],
        ),
    ]

    gap = 5.4
    cw = (W - 6.0 - 3 * gap) / 4.0
    cy = 15.2
    ch = 28.8

    for idx, st in enumerate(stages):
        xc = 3.0 + idx * (cw + gap)
        _box(ax, xc, cy, cw, ch, fc=st["fc"], ec=st["ec"], lw=0.95, r=1.6, zorder=2)

        # True geometric circle badge
        cx_b, cy_b = xc + 3.6, cy + ch - 4.0
        ax.add_patch(Circle((cx_b, cy_b), 2.1, fc=st["badge_fc"], ec="none", zorder=4))
        ax.text(cx_b, cy_b, st["num"], fontsize=6.2, fontweight="bold", color="white",
                ha="center", va="center", zorder=5)

        ax.text(xc + 6.4, cy_b, st["title"], fontsize=5.95, fontweight="bold", color=COLORS["ink"],
                ha="left", va="center", zorder=4)
        ax.text(xc + cw * 0.5, cy + ch - 8.7, st["sub"], fontsize=6.15, fontweight="bold",
                color=st["badge_fc"], ha="center", va="center", zorder=4)

        ax.plot([xc + 2.2, xc + cw - 2.2], [cy + ch - 11.4, cy + ch - 11.4],
                color=st["ec"], lw=0.55, alpha=0.55, zorder=3)

        for j, line in enumerate(st["lines"]):
            ax.text(xc + 2.3, cy + ch - 14.5 - j * 3.55, "· " + line,
                    fontsize=5.85, color=COLORS["ink"], ha="left", va="center", zorder=4)

        if idx < 3:
            _arrow(ax, xc + cw + 0.8, cy + ch * 0.5, xc + cw + gap - 0.8, cy + ch * 0.5,
                   color=COLORS["v2_t"], lw=1.35, ms=8.5, zorder=5)

    # Bottom topological orbital partition strip: M = C ⊔ G ⊔ O ⊔ U ⊔ E (fits strictly inside [3.0, W-3.0])
    y_bar, h_bar = 2.8, 9.8
    ax.text(3.0, y_bar + h_bar * 0.5, "Orbital Partition M:",
            fontsize=6.4, fontweight="bold", color=COLORS["ink"], ha="left", va="center", zorder=4)

    # Total inner span from bx_start=29.2 to W-3.0=173.18 -> 143.98 mm across 5 blocks + 4*1.5 mm gaps = 137.98 mm
    blocks = [
        ("C  Core", "n = 2", 20.5, "#D9E1EC", "#5C6B7A"),
        ("G  Bonding Pairs", "n(g) = 2c²", 31.0, "#BFE0F5", COLORS["v2"]),
        ("O  SOMOs", "n = 1 (↑)", 20.5, "#C7E8DC", COLORS["nevpt2"]),
        ("U  Antibonding", "η(u) = p(c² − s²)", 31.5, "#F9E2C4", COLORS["rccsd"]),
        ("E  External Virtuals", "EX2-V  (η = 1)", 34.4, "#E3DFF2", COLORS["rmp2"]),
    ]
    bx_cur = 29.2
    bgap = 1.5
    for name, occ, bw_i, bfc, bec in blocks:
        _box(ax, bx_cur, y_bar, bw_i, h_bar, fc=bfc, ec=bec, lw=0.8, r=1.2, zorder=2)
        ax.text(bx_cur + bw_i * 0.5, y_bar + h_bar * 0.67, name,
                fontsize=6.05, fontweight="bold", color=COLORS["ink"], ha="center", va="center", zorder=4)
        ax.text(bx_cur + bw_i * 0.5, y_bar + h_bar * 0.27, occ,
                fontsize=5.75, color=COLORS["muted"], ha="center", va="center", zorder=4)
        bx_cur += bw_i + bgap


def draw_panel_b(ax: mpl.axes.Axes, W: float, H: float) -> None:
    """Panel b: EPV spin-collision breakdown of CCSD vs Pauli-disjoint hypermatching."""
    _setup_mm_canvas(ax, W, H)

    # Top container: Exponential CCSD breakdown
    h_top = 30.5
    y_top = H - h_top
    _box(ax, 0.3, y_top, W - 0.6, h_top - 0.3, fc=COLORS["tint_red"], ec=COLORS["rccsd_t"], lw=0.95, r=1.8, zorder=1)
    ax.text(3.0, y_top + h_top - 4.0,
            "Exponential CCSD:  eᵀ² |Φ₀⟩ = (1 + T̂₂ + ½ T̂₂² + …)|Φ₀⟩",
            fontsize=6.6, fontweight="bold", color=COLORS["rccsd_t"], ha="left", va="center", zorder=3)

    # Colliding nodes (true circles & squares in mm!)
    occ_y = y_top + 18.8
    virt_y = y_top + 8.6
    xs = [10.0, 23.5, 37.0]
    r_node = 2.6

    for i, x in enumerate(xs):
        ax.add_patch(Circle((x, occ_y), r_node, fc="white", ec=COLORS["ink"], lw=0.85, zorder=4))
        ax.text(x, occ_y, f"I{i+1}", fontsize=5.8, ha="center", va="center", zorder=5)
        ax.add_patch(Rectangle((x - r_node, virt_y - r_node), 2 * r_node, 2 * r_node,
                               fc="white", ec=COLORS["ink"], lw=0.85, zorder=4))
        ax.text(x, virt_y, f"v{i+1}", fontsize=5.8, ha="center", va="center", zorder=5)

    _arrow(ax, 10.0, occ_y - r_node - 0.4, 21.8, virt_y + r_node + 0.5, color=COLORS["rccsd_t"], lw=1.2, ms=6.8, zorder=3)
    _arrow(ax, 23.5, occ_y - r_node - 0.4, 23.5, virt_y + r_node + 0.5, color=COLORS["rccsd_t"], lw=1.2, ms=6.8, zorder=3)
    _arrow(ax, 37.0, occ_y - r_node - 0.4, 25.2, virt_y + r_node + 0.5, color=COLORS["rccsd_t"], lw=1.2, ms=6.8, zorder=3)

    ax.add_patch(Circle((23.5, virt_y), 4.2, fc="none", ec=COLORS["rccsd_t"], lw=1.15, ls="--", zorder=5))
    ax.text(23.5, y_top + 2.4, "EPV / shared-vertex collision!", fontsize=5.7, fontweight="bold",
            color=COLORS["rccsd_t"], ha="center", va="center", zorder=5)

    # Right callout box
    _box(ax, 45.5, y_top + 3.2, W - 48.2, 19.8, fc="white", ec=COLORS["rccsd_t"], lw=0.7, ls="--", r=1.4, zorder=2)
    ax.text(47.8, y_top + 19.6, "Unphysical breakdown", fontsize=6.3, fontweight="bold", color=COLORS["rccsd_t"], ha="left", va="center", zorder=4)
    ax.text(47.8, y_top + 14.5, "· Shared O or V vertices", fontsize=5.8, color=COLORS["ink"], ha="left", va="center", zorder=4)
    ax.text(47.8, y_top + 10.2, "· Non-variational proj.", fontsize=5.8, color=COLORS["ink"], ha="left", va="center", zorder=4)
    ax.text(47.8, y_top + 5.9,  "· Sub-FCI collapse (H₂O, N₂)", fontsize=5.8, color=COLORS["rccsd_t"], ha="left", va="center", zorder=4)

    # Bottom container: Pauli-disjoint PC-FMT hypermatching
    h_bot = 36.2
    _box(ax, 0.3, 0.3, W - 0.6, h_bot - 0.3, fc=COLORS["tint_blue"], ec=COLORS["v2_t"], lw=0.95, r=1.8, zorder=1)
    ax.text(3.0, h_bot - 4.0,
            "PC-FMT v2:  Pauli-Disjoint Bipartite Hypermatching Cavity",
            fontsize=6.6, fontweight="bold", color=COLORS["v2_t"], ha="left", va="center", zorder=3)

    occ_y2 = 23.6
    virt_y2 = 10.6
    ox2 = [7.2, 16.8, 27.6, 37.2]

    _box(ax, 3.3, 6.8, 17.4, 20.6, fc="#D5E8F7", ec=COLORS["v2_t"], lw=0.9, r=1.8, zorder=2)
    _box(ax, 23.7, 6.8, 17.4, 20.6, fc="#D6EFE6", ec=COLORS["nevpt2"], lw=0.9, r=1.8, zorder=2)

    for i, x in enumerate(ox2):
        ec = COLORS["v2_t"] if i < 2 else COLORS["nevpt2"]
        ax.add_patch(Circle((x, occ_y2), 2.3, fc="white", ec=ec, lw=0.9, zorder=4))
        ax.text(x, occ_y2, f"I{i+1}", fontsize=5.6, ha="center", va="center", zorder=5)
        ax.add_patch(Rectangle((x - 2.2, virt_y2 - 2.2), 4.4, 4.4, fc="white", ec=ec, lw=0.9, zorder=4))
        ax.text(x, virt_y2, f"v{i+1}", fontsize=5.6, ha="center", va="center", zorder=5)
        _arrow(ax, x, occ_y2 - 2.6, x, virt_y2 + 2.6, color=ec, lw=1.1, ms=6.0, zorder=4)

    ax.text(12.0, 3.4, "Hyperedge μ", fontsize=5.6, fontweight="bold", color=COLORS["v2_t"], ha="center", va="center", zorder=4)
    ax.text(32.4, 3.4, "Disjoint ν (⊥)", fontsize=5.6, fontweight="bold", color=COLORS["nevpt2"], ha="center", va="center", zorder=4)

    _box(ax, 44.2, 3.8, W - 46.8, 25.0, fc="white", ec=COLORS["v2_t"], lw=0.8, r=1.4, zorder=2)
    ax.text(46.2, 25.2, "Exact Cavity Marginals", fontsize=6.2, fontweight="bold", color=COLORS["v2_t"], ha="left", va="center", zorder=4)
    ax.text(46.2, 20.0, "Pᵛᵃᶜ(μ) = p̄(O) ∏ m(a→O)", fontsize=5.9, fontweight="bold", color=COLORS["ink"], ha="left", va="center", zorder=4)
    ax.text(46.2, 14.8, "· Kikuchi-3 occ. exclusion", fontsize=5.7, color=COLORS["ink"], ha="left", va="center", zorder=4)
    ax.text(46.2, 10.6, "· Self-edge-free virt. cavity", fontsize=5.7, color=COLORS["ink"], ha="left", va="center", zorder=4)
    ax.text(46.2, 6.4,  "· 0 / 164 sub-FCI violations", fontsize=5.8, fontweight="bold", color=COLORS["v2_t"], ha="left", va="center", zorder=4)


def draw_panel_c(ax: mpl.axes.Axes, W: float, H: float) -> None:
    """Panel c: EX2-V SO(3) shell locking & Intruder-Free Arrowhead PC-FMT(T)."""
    _setup_mm_canvas(ax, W, H)

    # Top container: EX2-V SO(3) Shell Locking
    h_top = 30.5
    y_top = H - h_top
    _box(ax, 0.3, y_top, W - 0.6, h_top - 0.3, fc=COLORS["tint_violet"], ec=COLORS["rmp2"], lw=0.95, r=1.8, zorder=1)
    ax.text(3.0, y_top + h_top - 4.0,
            "EX2-V Gauge:  max ‖K(U)‖F²  (C∞-Smooth, SO(3)-Invariant)",
            fontsize=6.5, fontweight="bold", color="#5B4982", ha="left", va="center", zorder=3)

    # True concentric circles in mm!
    cy1 = y_top + 13.8
    r1, r2 = 4.6, 8.0
    cx1 = 12.2
    ax.add_patch(Circle((cx1, cy1), r2, fc="white", ec="#8C96A5", lw=0.8, ls="--", zorder=2))
    ax.add_patch(Circle((cx1, cy1), r1, fc="#ECE8F5", ec="#5B4982", lw=0.85, zorder=2))
    ax.plot([cx1 - r1, cx1 + r1], [cy1, cy1], color="#5B4982", lw=1.0, zorder=3)
    ax.plot([cx1, cx1], [cy1 - r1, cy1 + r1], color="#5B4982", lw=1.0, zorder=3)
    ang = np.deg2rad(32.0)
    ax.plot([cx1 - r2 * np.cos(ang), cx1 + r2 * np.cos(ang)],
            [cy1 - r2 * np.sin(ang), cy1 + r2 * np.sin(ang)], color=COLORS["rccsd_t"], lw=1.0, ls=":", zorder=3)
    ax.plot([cx1 + r2 * np.sin(ang), cx1 - r2 * np.sin(ang)],
            [cy1 - r2 * np.cos(ang), cy1 + r2 * np.cos(ang)], color=COLORS["rccsd_t"], lw=1.0, ls=":", zorder=3)
    ax.text(cx1, y_top + 2.8, "v1: random Δφ", fontsize=5.8, color=COLORS["rccsd_t"], ha="center", va="center", zorder=4)

    _arrow(ax, 21.8, cy1, 28.0, cy1, color="#5B4982", lw=1.2, ms=7.2, zorder=4)

    cx2 = 37.8
    ax.add_patch(Circle((cx2, cy1), r2, fc="white", ec=COLORS["v2_t"], lw=0.95, zorder=2))
    ax.add_patch(Circle((cx2, cy1), r1, fc="#D5E8F7", ec=COLORS["v2_t"], lw=0.95, zorder=2))
    ax.plot([cx2 - r2, cx2 + r2], [cy1, cy1], color=COLORS["v2_t"], lw=1.1, zorder=3)
    ax.plot([cx2, cx2], [cy1 - r2, cy1 + r2], color=COLORS["v2_t"], lw=1.1, zorder=3)
    ax.text(cx2, y_top + 2.8, "EX2-V: Δφ ≡ 0", fontsize=5.8, fontweight="bold", color=COLORS["v2_t"], ha="center", va="center", zorder=4)

    _box(ax, 48.2, y_top + 3.2, W - 50.8, 19.8, fc="white", ec=COLORS["rmp2"], lw=0.75, r=1.4, zorder=2)
    ax.text(50.3, y_top + 19.6, "Analytic Shell Locking", fontsize=6.3, fontweight="bold", color="#5B4982", ha="left", va="center", zorder=4)
    ax.text(50.3, y_top + 14.5, "−(K∥ − K⊥)² sin²(2Δφ)", fontsize=5.9, color=COLORS["ink"], ha="left", va="center", zorder=4)
    ax.text(50.3, y_top + 10.2, "· Zero cutoff jumps", fontsize=5.8, color=COLORS["ink"], ha="left", va="center", zorder=4)
    ax.text(50.3, y_top + 5.9,  "· He···Be SC: 328,000× cut", fontsize=5.8, fontweight="bold", color=COLORS["v2_t"], ha="left", va="center", zorder=4)

    # Bottom container: Intruder-Free Arrowhead PC-FMT(T)
    h_bot = 36.2
    _box(ax, 0.3, 0.3, W - 0.6, h_bot - 0.3, fc=COLORS["tint_teal"], ec=COLORS["nevpt2"], lw=0.95, r=1.8, zorder=1)
    ax.text(3.0, h_bot - 4.0,
            "Intruder-Free PC-FMT(T):  Collective Arrowhead + Cavity",
            fontsize=6.5, fontweight="bold", color="#1E6B50", ha="left", va="center", zorder=3)

    # Clean square Arrowhead secular matrix (generous column width, diag label clear of line!)
    mx, my, ms = 3.5, 6.8, 22.0
    _box(ax, mx, my, ms, ms, fc="white", ec="#1E6B50", lw=0.85, r=1.2, zorder=2)
    # 0 corner (6.2 x 5.2 mm)
    ax.add_patch(Rectangle((mx + 1.0, my + ms - 6.0), 6.0, 5.0, fc="#E8F4F1", ec="#1E6B50", lw=0.6, zorder=3))
    ax.text(mx + 4.0, my + ms - 3.5, "0", fontsize=6.1, fontweight="bold", ha="center", va="center", zorder=4)
    # R(O)^T top row
    ax.add_patch(Rectangle((mx + 7.6, my + ms - 6.0), ms - 8.6, 5.0, fc="#D5E8F7", ec=COLORS["v2_t"], lw=0.6, zorder=3))
    ax.text(mx + 7.6 + (ms - 8.6) * 0.5, my + ms - 3.5, "R(O)ᵀ", fontsize=6.0, fontweight="bold", color=COLORS["v2_t"], ha="center", va="center", zorder=4)
    # R(O) left col (wider 6.0 mm box so R(O) sits with plenty of margin!)
    ax.add_patch(Rectangle((mx + 1.0, my + 1.0), 6.0, ms - 7.6, fc="#D5E8F7", ec=COLORS["v2_t"], lw=0.6, zorder=3))
    ax.text(mx + 4.0, my + 1.0 + (ms - 7.6) * 0.5, "R(O)", fontsize=5.8, fontweight="bold", color=COLORS["v2_t"], ha="center", va="center", zorder=4)
    # Diagonal line cleanly from upper-left of inner block to lower-right
    ax.plot([mx + 8.6, mx + ms - 1.8], [my + ms - 7.4, my + 1.8], color=COLORS["nevpt2"], lw=2.0, zorder=3)
    # Place "Δ(τ)" cleanly in the lower-left triangle of the diagonal block, zero contact with line!
    ax.text(mx + 11.4, my + 4.0, "Δ(τ)", fontsize=6.0, fontweight="bold", color="#1E6B50", ha="center", va="center", zorder=4)
    ax.text(mx + 17.5, my + 11.8, "0", fontsize=5.7, color=COLORS["muted"], ha="center", va="center", zorder=4)
    ax.text(mx + ms * 0.5, 3.4, "Block O ∈ Oᵀ", fontsize=5.8, fontweight="bold", color="#1E6B50", ha="center", va="center", zorder=4)

    _arrow(ax, mx + ms + 1.5, my + ms * 0.5, 33.0, my + ms * 0.5, color="#1E6B50", lw=1.25, ms=7.2, zorder=4)

    _box(ax, 34.0, 3.8, W - 36.6, 25.0, fc="white", ec="#1E6B50", lw=0.8, r=1.4, zorder=2)
    ax.text(36.0, 25.2, "Secular Root & Cavity Damping", fontsize=6.3, fontweight="bold", color="#1E6B50", ha="left", va="center", zorder=4)
    ax.text(36.0, 20.0, "λ(O) + Σ R(τ)² / (Δ(τ) − λ(O)) = 0", fontsize=5.8, fontweight="bold", color=COLORS["ink"], ha="left", va="center", zorder=4)
    ax.text(36.0, 14.8, "· −‖R(O)‖₂ ≤ λ(O) ≤ 0 as Δ(τ) → 0⁺", fontsize=5.7, color=COLORS["ink"], ha="left", va="center", zorder=4)
    ax.text(36.0, 10.6, "· Exact −√M|R| bound (no 1/Δ pole)", fontsize=5.7, color=COLORS["ink"], ha="left", va="center", zorder=4)
    ax.text(36.0, 6.4,  "· Streaming O(N⁷) / O(N⁴) RAM, SC", fontsize=5.8, fontweight="bold", color=COLORS["v2_t"], ha="left", va="center", zorder=4)


def main() -> None:
    apply_nature_rc()
    # Physical figure: 7.20 in x 5.65 in = 182.9 mm x 143.5 mm
    fig = plt.figure(figsize=(7.20, 5.65))

    # Exact physical axes positions in inches -> mm so aspect='equal' fills 100% cleanly
    W_mm = 182.88
    H_mm = 143.51
    pad_l, pad_r, pad_b, pad_t = 4.2, 2.5, 2.5, 5.5
    gap_x = 5.5
    gap_y = 7.2
    inner_w = W_mm - pad_l - pad_r        # 176.18 mm
    h_top = 60.0                           # Panel a height (mm)
    h_bot = 68.0                           # Panels b & c height (mm) -> top=137.7 < 143.5 mm
    w_half = (inner_w - gap_x) * 0.5      # 85.34 mm

    # Convert mm boxes to figure-fraction [left, bottom, width, height]
    y_bot = pad_b
    y_top = pad_b + h_bot + gap_y

    ax_a = fig.add_axes([pad_l / W_mm, y_top / H_mm, inner_w / W_mm, h_top / H_mm])
    ax_b = fig.add_axes([pad_l / W_mm, y_bot / H_mm, w_half / W_mm, h_bot / H_mm])
    ax_c = fig.add_axes([(pad_l + w_half + gap_x) / W_mm, y_bot / H_mm, w_half / W_mm, h_bot / H_mm])

    draw_panel_a(ax_a, inner_w, h_top)
    draw_panel_b(ax_b, w_half, h_bot)
    draw_panel_c(ax_c, w_half, h_bot)

    add_panel_label(ax_a, "a", x_offset_pt=-9.0, y_offset_pt=3.0, fontsize=9.0)
    add_panel_label(ax_b, "b", x_offset_pt=-9.0, y_offset_pt=3.0, fontsize=9.0)
    add_panel_label(ax_c, "c", x_offset_pt=-9.0, y_offset_pt=3.0, fontsize=9.0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    stem = "fig1_pcfmt_architecture"

    require_matplotlib_panel_alignment(
        fig,
        axes=[ax_a, ax_b, ax_c],
        panel_ids=["a", "b", "c"],
        row_groups=[["b", "c"]],
        column_groups=[],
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
