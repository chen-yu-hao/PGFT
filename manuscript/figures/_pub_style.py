"""Shared Nature Chemistry / JCP publication figure styling and QA helpers.

Enforces consistent typography (DejaVu Sans full-Unicode sans-serif with Arial /
Helvetica fallback), colorblind-safe Okabe-Ito / muted Nature Chemistry palette,
exact curve boundary clipping (zero off-axes vector strokes), and data loaders.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.transforms import ScaledTranslation
import numpy as np

SKILL_SCRIPTS_DIR = "/root/.gemini/config/skills/nature-figure/scripts"
if SKILL_SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SKILL_SCRIPTS_DIR)

from audit_panel_alignment import require_matplotlib_panel_alignment

DATA_DIR = Path("/root/new-DFT/theory_proposal/code")
OUT_DIR = Path("/root/new-DFT/manuscript/figures")
QA_DIR = OUT_DIR / "qa"
HARTREE_TO_KCAL = 627.5094740631

# Nature double-column width = 183 mm = 7.2047 in
FIG_WIDTH_DOUBLE_IN = 7.20

# Unified colorblind-safe Okabe-Ito / muted Nature Chemistry palette
# Same method -> exact same color, linestyle, and marker across ALL 5 figures.
COLORS = {
    "v2_t":        "#0F4D92",  # Deep royal blue (Hero proposed: PC-FMT v2(T))
    "v2":          "#2B8CBE",  # Cerulean blue (Proposed base: PC-FMT v2)
    "v1":          "#8C96A5",  # Soft cool slate (Legacy PC-FMT v1)
    "fci":         "#1F2328",  # Charcoal black (Exact FCI)
    "nevpt2":      "#2A8C6A",  # Muted forest teal (CASSCF + NEVPT2)
    "rccsd_t":     "#C0392B",  # Vermilion red (RCCSD(T) — highlights collapses)
    "rccsd":       "#D97724",  # Burnt amber/orange (RCCSD)
    "rmp2":        "#7E6BA8",  # Muted violet (RMP2)
    "rhf":         "#8C929C",  # Neutral medium gray (RHF)
    "grid":        "#E6E8EC",  # Subtle structural hairline
    "collapse":    "#FCE8E6",  # Very pale rose tint for E < E_FCI collapse zone
    "chem_acc":    "#E6F4EA",  # Very pale mint tint for ±1 kcal/mol chem accuracy
    "ink":         "#1F2328",  # Primary dark ink for text
    "muted":       "#57606A",  # Secondary neutral text
    "tint_blue":   "#EBF3FA",
    "tint_teal":   "#E8F4F1",
    "tint_slate":  "#F3F5F8",
    "tint_amber":  "#FDF3E7",
    "tint_red":    "#FCECEB",
    "tint_violet": "#F2EFF8",
}

METHOD_STYLES: dict[str, dict[str, Any]] = {
    "fci": dict(
        label="FCI (exact)",
        color=COLORS["fci"],
        linestyle="-",
        linewidth=1.55,
        marker="",
        markersize=0,
        zorder=5,
    ),
    "v2_t": dict(
        label="PC-FMT v2(T)",
        color=COLORS["v2_t"],
        linestyle="-",
        linewidth=1.7,
        marker="o",
        markersize=3.5,
        markerfacecolor=COLORS["v2_t"],
        markeredgecolor="white",
        markeredgewidth=0.45,
        zorder=7,
    ),
    "v2": dict(
        label="PC-FMT v2",
        color=COLORS["v2"],
        linestyle="-",
        linewidth=1.35,
        marker="s",
        markersize=3.2,
        markerfacecolor="white",
        markeredgecolor=COLORS["v2"],
        markeredgewidth=0.9,
        zorder=6,
    ),
    "v1": dict(
        label="PC-FMT v1",
        color=COLORS["v1"],
        linestyle="--",
        linewidth=1.15,
        marker="d",
        markersize=3.0,
        markerfacecolor="white",
        markeredgecolor=COLORS["v1"],
        markeredgewidth=0.75,
        zorder=4,
    ),
    "nevpt2": dict(
        label="CASSCF+NEVPT2",
        color=COLORS["nevpt2"],
        linestyle="-.",
        linewidth=1.25,
        marker="D",
        markersize=2.9,
        markerfacecolor="white",
        markeredgecolor=COLORS["nevpt2"],
        markeredgewidth=0.8,
        zorder=4,
    ),
    "rccsd_t": dict(
        label="RCCSD(T)",
        color=COLORS["rccsd_t"],
        linestyle="--",
        linewidth=1.3,
        marker="^",
        markersize=3.3,
        markerfacecolor=COLORS["rccsd_t"],
        markeredgecolor="white",
        markeredgewidth=0.35,
        zorder=5,
    ),
    "rccsd": dict(
        label="RCCSD",
        color=COLORS["rccsd"],
        linestyle=":",
        linewidth=1.25,
        marker="v",
        markersize=3.1,
        markerfacecolor="white",
        markeredgecolor=COLORS["rccsd"],
        markeredgewidth=0.8,
        zorder=4,
    ),
    "rmp2": dict(
        label="RMP2",
        color=COLORS["rmp2"],
        linestyle=(0, (3, 1.5, 1, 1.5)),
        linewidth=1.15,
        marker="",
        markersize=0,
        zorder=3,
    ),
    "rhf": dict(
        label="RHF",
        color=COLORS["rhf"],
        linestyle=":",
        linewidth=1.2,
        marker="",
        markersize=0,
        zorder=2,
    ),
}


def apply_nature_rc() -> None:
    """Apply mandatory Nature-standard rcParams with full-Unicode sans-serif."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans", "Helvetica", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.4,
        "axes.titlesize": 7.6,
        "axes.labelsize": 7.6,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.75,
        "axes.edgecolor": COLORS["ink"],
        "axes.labelcolor": COLORS["ink"],
        "xtick.color": COLORS["ink"],
        "ytick.color": COLORS["ink"],
        "text.color": COLORS["ink"],
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "mathtext.fontset": "dejavusans",
        "mathtext.default": "regular",
    })


def add_panel_label(
    ax: mpl.axes.Axes,
    label: str,
    x_offset_pt: float = -26.0,
    y_offset_pt: float = 6.0,
    fontsize: float = 9.0,
) -> mpl.text.Text:
    """Place bold lowercase panel label with fixed physical point offset."""
    offset = ScaledTranslation(
        x_offset_pt / 72.0,
        y_offset_pt / 72.0,
        ax.figure.dpi_scale_trans,
    )
    return ax.text(
        0.0,
        1.0,
        label,
        transform=ax.transAxes + offset,
        fontsize=fontsize,
        fontweight="bold",
        color=COLORS["ink"],
        ha="left",
        va="bottom",
    )


def clip_curve_to_ylim(
    x: Any,
    y: Any,
    ymin: float,
    ymax: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Clip a 1D polyline cleanly to [ymin, ymax] inserting exact boundary crossings.

    Prevents invisible off-axes vector strokes from crossing adjacent subplots
    in PDF/SVG exports while preserving identical visible geometry.
    """
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    out_x: list[float] = []
    out_y: list[float] = []

    def _in(v: float) -> bool:
        return np.isfinite(v) and ymin <= v <= ymax

    def _cross(x0: float, y0: float, x1: float, y1: float, yb: float) -> tuple[float, float]:
        t = (yb - y0) / (y1 - y0)
        return x0 + t * (x1 - x0), yb

    n = len(xa)
    for i in range(n):
        xi, yi = xa[i], ya[i]
        if i == 0:
            if _in(yi):
                out_x.append(xi)
                out_y.append(yi)
            continue

        x0, y0 = xa[i - 1], ya[i - 1]
        if not (np.isfinite(y0) and np.isfinite(yi)):
            if out_x and np.isfinite(out_y[-1]):
                out_x.append(np.nan)
                out_y.append(np.nan)
            if _in(yi):
                out_x.append(xi)
                out_y.append(yi)
            continue

        in0, in1 = _in(y0), _in(yi)
        if in0 and in1:
            out_x.append(xi)
            out_y.append(yi)
        elif in0 and not in1:
            yb = ymax if yi > ymax else ymin
            xc, yc = _cross(x0, y0, xi, yi, yb)
            out_x.extend([xc, np.nan])
            out_y.extend([yc, np.nan])
        elif (not in0) and in1:
            yb = ymax if y0 > ymax else ymin
            xc, yc = _cross(x0, y0, xi, yi, yb)
            if out_x and np.isfinite(out_y[-1]):
                out_x.append(np.nan)
                out_y.append(np.nan)
            out_x.extend([xc, xi])
            out_y.extend([yc, yi])
        else:
            # Segment crosses completely across [ymin, ymax]
            if (y0 < ymin and yi > ymax) or (y0 > ymax and yi < ymin):
                yb0 = ymin if y0 < ymin else ymax
                yb1 = ymax if y0 < ymin else ymin
                xc0, yc0 = _cross(x0, y0, xi, yi, yb0)
                xc1, yc1 = _cross(x0, y0, xi, yi, yb1)
                if out_x and np.isfinite(out_y[-1]):
                    out_x.append(np.nan)
                    out_y.append(np.nan)
                out_x.extend([xc0, xc1, np.nan])
                out_y.extend([yc0, yc1, np.nan])

    return np.asarray(out_x, dtype=float), np.asarray(out_y, dtype=float)


def plot_clipped_series(
    ax: mpl.axes.Axes,
    x: Any,
    y: Any,
    key: str,
    ymin: float,
    ymax: float,
    **overrides: Any,
) -> None:
    """Plot a method curve clipped cleanly to [ymin, ymax] with unclipped original markers."""
    st = dict(METHOD_STYLES[key])
    st.update(overrides)
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)

    # Draw line segments clipped cleanly to [ymin, ymax] (no markers on boundary intersections)
    if st.get("linestyle", "-") != "none":
        cx, cy = clip_curve_to_ylim(xa, ya, ymin, ymax)
        line_st = dict(st)
        line_st["marker"] = ""
        line_st["markersize"] = 0
        ax.plot(cx, cy, **line_st)

    # Draw real data markers only at genuine in-bounds observations
    if st.get("marker", "") not in ("", "none", None) and st.get("markersize", 0) > 0:
        mask = np.isfinite(ya) & (ya >= ymin) & (ya <= ymax)
        mk_st = dict(st)
        mk_st["linestyle"] = "none"
        mk_st.pop("label", None)
        ax.plot(xa[mask], ya[mask], **mk_st)


def load_json(filename: str) -> dict[str, Any]:
    path = DATA_DIR / filename
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def extract_energy(entry: Any, key: str = "energy") -> Optional[float]:
    if entry is None:
        return None
    if isinstance(entry, dict):
        if entry.get("converged") is False:
            return None
        val = entry.get(key)
        return None if val is None else float(val)
    return float(entry)
