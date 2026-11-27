"""Shared matplotlib style for all paper figures (light theme, validated categorical palette)."""
from __future__ import annotations

import matplotlib as mpl

# Categorical slots, assigned in fixed order (never cycled). Validated for CVD separation.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"

# Fixed entity -> color maps so the same entity has the same color in every figure.
SPLIT_COLORS = {"test_primesense": SERIES[0], "train_primesense": SERIES[1], "train_pbr": SERIES[2]}
SPLIT_LABELS = {"test_primesense": "Real test (Primesense)", "train_primesense": "Real train (Primesense)",
                "train_pbr": "Synthetic (PBR)"}
SYM_COLORS = {"none": SERIES[0], "discrete": SERIES[1], "continuous": SERIES[2]}


def apply_style() -> None:
    """Set global matplotlib defaults; every figure script calls this once before plotting."""
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "lines.linewidth": 2.0,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "patch.linewidth": 0,
    })
