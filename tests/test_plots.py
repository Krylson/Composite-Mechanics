import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pytest

from compmech.failure import check_all, normalise
from compmech.materials import get_material
from compmech.plots_ply import envelope_grid, make_ply_figures
from compmech.plots_twophase import make_figures
from compmech.ply import analyse_ply
from compmech.twophase import analyse

M = get_material("T300/5208")


def _is_grey(c):
    r, g, b, _ = mcolors.to_rgba(c)
    return max(r, g, b) - min(r, g, b) < 0.02


def _all_colours(fig):
    cols = []
    for ax in fig.axes:
        for ln in ax.get_lines():
            cols += [ln.get_color(), ln.get_markeredgecolor(), ln.get_markerfacecolor()]
        for coll in ax.collections:
            cols += [tuple(c) for c in coll.get_facecolors()] + [tuple(c) for c in coll.get_edgecolors()]
    return [c for c in cols if not (isinstance(c, str) and c == "none")]


@pytest.mark.parametrize("args", [(400, 40, 300, 10, 0.2), (3500, 230, 70, 3, 0.6),
                                  (400, 40, 100, 10, 0.3), (200, 40, 300, 10, 0.5)])
def test_twophase_figures_black_and_grey_only(args):
    fig, _ = make_figures(analyse(*args[:4]), args[4])
    assert all(_is_grey(c) for c in _all_colours(fig))
    plt.close(fig)


@pytest.mark.parametrize("s", [[600, 10, 20], [400, 60, 30], [-1200, -150, 40]])
def test_ply_figure_grey_two_panels_points_inside(s):
    st = analyse_ply(M, s)
    res = check_all(M, st.s12)
    fig, _ = make_ply_figures(st, res)
    main_axes = [ax for ax in fig.axes if ax.get_label() != "<colorbar>" and ax.get_aspect() == 1.0]
    assert len(main_axes) == 2
    assert all(_is_grey(c) for c in _all_colours(fig))
    n = normalise(st.s12, M)
    pts = [n] + [normalise(r.s12_failure, M) for r in res]
    for ax, (i, j) in zip(main_axes, ((0, 1), (1, 2))):
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        for p in pts:
            assert x0 < p[i] < x1 and y0 < p[j] < y1
    plt.close(fig)


def test_envelope_grid_unit_points_at_zero_slice():
    U, V, val = envelope_grid(M, -0.5, "12", 0.0, 1.3, n=261)   # grid step 0.01
    for x, y in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        iy, ix = np.argmin(abs(V[:, 0] - y)), np.argmin(abs(U[0] - x))
        assert val[iy, ix] == pytest.approx(1.0, abs=1e-9)
