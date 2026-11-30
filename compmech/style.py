"""Shared plot style: black and grey only, fonts, grid and helpers.

Series are told apart by line style, marker shape and direct labels - never
by colour - so every figure also prints cleanly in black and white.
"""
from __future__ import annotations

import os
from typing import Iterable, List, Sequence, Tuple

import matplotlib as mpl
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

# ---- palette: black and grey only ------------------------------------------ #
INK = "#191919"              # main curves, text
GREY = "#6e6e6e"             # secondary lines, secondary text
LIGHT = "#bdbdbd"            # reference lines
FILL = "#ececec"             # shaded areas
GRID_MAJOR = "#cfcfcf"
GRID_MINOR = "#eeeeee"
AXIS = "#9e9e9e"             # spines

# line styles used to tell series apart
LS_A = "-"                   # phase A / Tsai-Wu
LS_B = (0, (6, 3))           # phase B / Max stress (dashed)
LS_K1 = (0, (5, 3))          # sigma_k1
LS_K2 = (0, (1.5, 2))        # sigma_k2 (dotted)
LS_REF = (0, (8, 3, 1.5, 3))  # matrix strength reference (dash-dot)
MK_A, MK_B = "o", "s"

FORMATS = ("png", "svg", "pdf")


def apply_style() -> None:
    """Set matplotlib rcParams for all figures in this package."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "font.size": 9,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.labelsize": 10,
        "axes.labelcolor": INK,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID_MAJOR,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "lines.linewidth": 2.0,
        "lines.markersize": 7,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "text.color": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })


def tidy_axes(ax, n_ticks: int = 7, minor: int = 0) -> None:
    """Round-number major ticks plus a faint minor grid on both axes.

    minor = number of minor subdivisions per major step (0 = automatic)."""
    nice = [1, 2, 2.5, 5, 10]
    ax.xaxis.set_major_locator(MaxNLocator(n_ticks, steps=nice))
    ax.yaxis.set_major_locator(MaxNLocator(n_ticks, steps=nice))
    ax.xaxis.set_minor_locator(AutoMinorLocator(minor or None))
    ax.yaxis.set_minor_locator(AutoMinorLocator(minor or None))
    ax.grid(True, which="major", color=GRID_MAJOR, lw=0.6)
    ax.grid(True, which="minor", color=GRID_MINOR, lw=0.4)
    ax.set_axisbelow(True)


def stagger(values: Sequence[float], min_gap: float) -> List[int]:
    """Return a 'level' (0, 1, 2, ...) per value so that values closer than
    ``min_gap`` to an already-placed value at the same level get bumped up.
    Used to keep labels of nearby points/lines from overlapping."""
    placed: List[Tuple[float, int]] = []
    levels = []
    for v in values:
        lvl = 0
        while any(abs(v - pv) < min_gap and pl == lvl for pv, pl in placed):
            lvl += 1
        placed.append((v, lvl))
        levels.append(lvl)
    return levels


def label_points(ax, points: Iterable[Tuple[float, float, str]], *,
                 x_range: float, y_range: float, min_frac: float = 0.08,
                 color: str = INK, fontsize: int = 8) -> None:
    """Annotate points; labels of points that are close to each other (in
    axis-fraction terms) are pushed apart vertically."""
    pts = list(points)
    # distance in normalised units, so x and y count equally
    norm = [(x / x_range, y / y_range) for x, y, _ in pts]
    levels = [0] * len(pts)
    for i in range(len(pts)):
        for j in range(i):
            if (abs(norm[i][0] - norm[j][0]) < min_frac
                    and abs(norm[i][1] - norm[j][1]) < min_frac
                    and levels[i] == levels[j]):
                levels[i] = levels[j] + 1
    for (x, y, text), lvl in zip(pts, levels):
        dy = -6 - 26 * lvl if lvl else 6
        ax.annotate(text, (x, y), textcoords="offset points", xytext=(7, dy),
                    fontsize=fontsize, color=color,
                    va="bottom" if lvl == 0 else "top")


def save_figure(fig, path_no_ext: str, fmt: str = "png") -> str:
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {FORMATS}")
    d = os.path.dirname(path_no_ext)
    if d:
        os.makedirs(d, exist_ok=True)
    path = f"{path_no_ext}.{fmt}"
    fig.savefig(path)
    return path
