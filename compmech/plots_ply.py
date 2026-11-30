"""Failure-envelope plots for a UD ply, in stresses normalised by the ply
strengths: s1/X, s2/Y, t12/S with X = Xt or Xc and Y = Yt or Yc by sign.

In these coordinates the Max-stress envelope is the square [-1, 1]^2 and the
Tsai-Wu curve passes through (+-1, 0) and (0, +-1), so fibre, matrix and shear
directions are equally readable whatever the material. A proportional load
path is a straight line from the origin.

Two panels: s1/X - s2/Y (sliced at the t12 of the Tsai-Wu failure point) and
s2/Y - t12/S (sliced at its s1), so the Tsai-Wu failure point always lies on the
drawn curve. Black and grey only.
"""
from __future__ import annotations

import numpy as np
from matplotlib.ticker import MultipleLocator

from .failure import denormalise, normalise, tsai_wu_coeffs
from .ply import PlyState
from .style import (FILL, GREY, GRID_MAJOR, GRID_MINOR, INK, LIGHT, LS_B, apply_style,
                    save_figure)

PLANES = {
    # key: (indices of the two plotted components, index of the sliced one)
    "12": ((0, 1), 2),
    "2t": ((1, 2), 0),
}


def envelope_grid(m, f12, plane, fixed_mpa, lim, n=601):
    """Tsai-Wu value on a grid of normalised coordinates [-lim, lim]^2."""
    (i, j), k = PLANES[plane]
    u = np.linspace(-lim, lim, n)
    U, V = np.meshgrid(u, u)
    nvec = [np.zeros_like(U), np.zeros_like(U), np.zeros_like(U)]
    nvec[i], nvec[j] = U, V
    s = denormalise(nvec, m)
    s[k] = np.full_like(U, fixed_mpa)
    return U, V, tsai_wu_coeffs(m, f12).value(s)


def _limit(points, base=1.3):
    """Symmetric axis limit: at least `base`, larger if a point lies further out."""
    far = max([abs(c) for p in points for c in p] + [0.0])
    lim = max(base, 1.12 * far)
    return np.ceil(lim * 10) / 10


def _strength_labels(ax, m, plane):
    """Strength values as tick labels at +-1 on a secondary top / right axis."""
    if plane == "12":
        x_lbl = (f"$-X_c$ = {-m.Xc:g}", f"$X_t$ = {m.Xt:g}")
        y_lbl = (f"$-Y_c$ = {-m.Yc:g}", f"$Y_t$ = {m.Yt:g}")
    else:
        x_lbl = (f"$-Y_c$ = {-m.Yc:g}", f"$Y_t$ = {m.Yt:g}")
        y_lbl = (f"$-S$ = {-m.S:g}", f"$S$ = {m.S:g}")
    ident = (lambda v: v, lambda v: v)
    top = ax.secondary_xaxis("top", functions=ident)
    top.set_xticks([-1, 1], labels=list(x_lbl))
    right = ax.secondary_yaxis("right", functions=ident)
    right.set_yticks([-1, 1], labels=list(y_lbl))
    for sec in (top, right):
        sec.tick_params(labelsize=8, colors=GREY, length=3)
        sec.minorticks_off()
    top.set_xlabel("strength (MPa)", fontsize=8, color=GREY)
    right.set_ylabel("strength (MPa)", fontsize=8, color=GREY)


def _draw_plane(ax, st: PlyState, results, f12, plane):
    m = st.material
    (i, j), k = PLANES[plane]
    tw = next(r for r in results if r.name == "Tsai-Wu")
    ms = next(r for r in results if r.name == "Max stress")
    ref = tw.s12_failure if tw.s12_failure is not None else st.s12
    fixed = float(ref[k])

    applied = normalise(st.s12, m)[[i, j]]
    fails = [(r, normalise(r.s12_failure, m)[[i, j]]) for r in (tw, ms)
             if r.s12_failure is not None]
    lim = _limit([applied] + [p for _, p in fails])

    # Tsai-Wu envelope (slice)
    U, V, val = envelope_grid(m, f12, plane, fixed, lim)
    ax.contourf(U, V, val, levels=[-1e12, 1.0], colors=[FILL])
    ax.contour(U, V, val, levels=[1.0], colors=[INK], linewidths=2)
    ax.plot([], [], color=INK, lw=2, label="Tsai-Wu")

    # Max-stress envelope: the unit square, valid while the sliced component is inside its limit
    sliced_ok = abs(float(normalise(ref, m)[k])) < 1.0
    if sliced_ok:
        ax.plot([-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1], color=GREY, ls=LS_B, lw=1.5,
                label="Max stress")
    ax.axhline(0, color=LIGHT, lw=0.9, zorder=1)
    ax.axvline(0, color=LIGHT, lw=0.9, zorder=1)

    # load path from the origin through the applied load to the farthest failure point
    far = max([applied] + [p for _, p in fails], key=lambda p: np.hypot(*p))
    ax.plot([0, far[0]], [0, far[1]], color=GREY, lw=1, ls=":", zorder=3)
    ax.plot(*applied, "o", color=INK, mfc="white", mew=2, ms=8, zorder=6, label="applied load")
    for r, p in fails:
        if r.name == "Tsai-Wu":
            ax.plot(*p, "X", color=INK, mec="white", mew=0.8, ms=11, zorder=7,
                    label=f"Tsai-Wu failure, SF = {r.SF:.3g}")
        else:
            ax.plot(*p, "D", color=GREY, mec="white", mew=0.8, ms=7, zorder=7,
                    label=f"Max-stress failure, SF = {r.SF:.3g}")

    _strength_labels(ax, m, plane)

    if plane == "12":
        ax.set_title(r"Envelope $\sigma_1$ – $\sigma_2$", loc="left")
        ax.set_title(f"slice $\\tau_{{12}}$ = {fixed:.3g} MPa  "
                     f"($\\tau_{{12}}/S$ = {fixed / m.S:.2f})",
                     loc="right", fontsize=8, color=GREY, fontweight="normal")
        ax.set_xlabel(r"$\sigma_1 / X$   ($X = X_t$ or $X_c$)")
        ax.set_ylabel(r"$\sigma_2 / Y$   ($Y = Y_t$ or $Y_c$)")
    else:
        n1 = float(normalise(ref, m)[0])
        ax.set_title(r"Envelope $\sigma_2$ – $\tau_{12}$", loc="left")
        ax.set_title(f"slice $\\sigma_1$ = {fixed:.4g} MPa  ($\\sigma_1/X$ = {n1:.2f})",
                     loc="right", fontsize=8, color=GREY, fontweight="normal")
        ax.set_xlabel(r"$\sigma_2 / Y$   ($Y = Y_t$ or $Y_c$)")
        ax.set_ylabel(r"$\tau_{12} / S$")

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    step = 0.5 if lim <= 2 else 1.0
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(step))
        axis.set_minor_locator(MultipleLocator(step / 5))
    ax.grid(True, which="major", color=GRID_MAJOR, lw=0.6)
    ax.grid(True, which="minor", color=GRID_MINOR, lw=0.4)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)
    return lim


def plot_sigma12(ax, st, results, f12=-0.5):
    return _draw_plane(ax, st, results, f12, "12")


def plot_sigma2_tau(ax, st, results, f12=-0.5):
    return _draw_plane(ax, st, results, f12, "2t")


def make_ply_figures(st: PlyState, results, f12=-0.5, save=False, prefix="ply", fmt="png"):
    import matplotlib.pyplot as plt

    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 7), layout="constrained")
    plot_sigma12(axes[0], st, results, f12)
    plot_sigma2_tau(axes[1], st, results, f12)
    fig.suptitle(f"{st.material.name}, t = {st.t:g} mm, θ = {st.theta:g}°", x=0.01,
                 ha="left", fontsize=10, color=GREY)
    saved = []
    if save:
        saved.append(save_figure(fig, f"{prefix}_all", fmt))
        for name, fn in (("sigma1_sigma2", lambda ax: plot_sigma12(ax, st, results, f12)),
                         ("sigma2_tau12", lambda ax: plot_sigma2_tau(ax, st, results, f12))):
            f, ax = plt.subplots(figsize=(6.8, 7), layout="constrained")
            fn(ax)
            saved.append(save_figure(f, f"{prefix}_{name}", fmt))
            plt.close(f)
    return fig, saved
