"""Plots for a UD ply: Tsai-Wu / Max-stress envelopes with the load path,
and safety factor vs ply angle."""
from __future__ import annotations

import numpy as np

from .failure import check_all, tsai_wu_coeffs
from .ply import PlyState, analyse_ply, to_material, thermal_stress
from .style import (AXIS, BAD, COLOR_A, COLOR_AUX, INK, INK_2, apply_style,
                    save_figure, tidy_axes)

C_TW, C_MS = COLOR_A, COLOR_AUX


def _envelope_grid(F, xs, ys, fixed, plane):
    X, Y = np.meshgrid(xs, ys)
    Z0 = np.zeros_like(X) + fixed
    if plane == "12":      # sigma1-sigma2 at fixed tau12
        s = (X, Y, Z0)
    else:                  # sigma2-tau12 at fixed sigma1
        s = (Z0, X, Y)
    val = (F.F1 * s[0] + F.F2 * s[1] + F.F11 * s[0] ** 2 + F.F22 * s[1] ** 2
           + F.F66 * s[2] ** 2 + 2 * F.F12 * s[0] * s[1])
    return X, Y, val


def _path_points(st: PlyState, results, idx):
    th = st.s12_th
    tot = st.s12_total
    fails = [(r, r.s12_failure) for r in results if r.s12_failure is not None]
    return th[list(idx)], tot[list(idx)], [(r, f[list(idx)]) for r, f in fails]


def _draw_plane(ax, st: PlyState, results, f12, plane):
    m = st.material
    F = tsai_wu_coeffs(m, f12)
    tw = next(r for r in results if r.name == "Tsai-Wu")
    ref = tw.s12_failure if tw.s12_failure is not None else st.s12_total
    if plane == "12":
        idx, fixed = (0, 1), ref[2]
        xs = np.linspace(-1.3 * m.Xc, 1.3 * m.Xt, 500)
        ys = np.linspace(-1.3 * m.Yc, 1.3 * m.Yt, 500)
        xl, yl = r"$\sigma_1$ (MPa)", r"$\sigma_2$ (MPa)"
        rect = (-m.Xc, m.Xt, -m.Yc, m.Yt)
        rect_ok = abs(fixed) < m.S
        title = r"Envelope in $\sigma_1$–$\sigma_2$" + f"  ($\\tau_{{12}}$ = {fixed:.3g} MPa)"
    else:
        idx, fixed = (1, 2), ref[0]
        xs = np.linspace(-1.3 * m.Yc, 1.3 * m.Yt, 500)
        ys = np.linspace(-1.3 * m.S, 1.3 * m.S, 500)
        xl, yl = r"$\sigma_2$ (MPa)", r"$\tau_{12}$ (MPa)"
        rect = (-m.Yc, m.Yt, -m.S, m.S)
        rect_ok = -m.Xc < fixed < m.Xt
        title = r"Envelope in $\sigma_2$–$\tau_{12}$" + f"  ($\\sigma_1$ = {fixed:.4g} MPa)"

    th_, tot_, fails_ = _path_points(st, results, idx)
    allp = np.array([th_, tot_] + [f for _, f in fails_])
    xs = np.linspace(min(xs[0], allp[:, 0].min() * 1.1), max(xs[-1], allp[:, 0].max() * 1.1), 500)
    ys = np.linspace(min(ys[0], allp[:, 1].min() * 1.1), max(ys[-1], allp[:, 1].max() * 1.1), 500)
    X, Y, val = _envelope_grid(F, xs, ys, fixed, plane)
    ax.contourf(X, Y, val, levels=[-1e9, 1.0], colors=[C_TW], alpha=0.07)
    ax.contour(X, Y, val, levels=[1.0], colors=[C_TW], linewidths=2)
    ax.plot([], [], color=C_TW, lw=2, label="Tsai-Wu")
    if rect_ok:
        x0, x1, y0, y1 = rect
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=C_MS, lw=1.6,
                ls=(0, (5, 2)), label="Max stress")
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.axvline(0, color=AXIS, lw=0.8)

    th, tot, fails = _path_points(st, results, idx)
    far = max([tot] + [f for _, f in fails], key=lambda p: np.hypot(*(p - th) / [np.ptp(xs), np.ptp(ys)]))
    ax.plot([th[0], far[0]], [th[1], far[1]], color=INK_2, lw=1, ls=":", zorder=3)
    if st.constrained and st.dT:
        ax.plot(*th, "s", color=INK_2, ms=6, zorder=5, label="thermal stress only")
    ax.plot(*tot, "o", color=INK, mfc="white", mew=2, ms=8, zorder=6, label="applied (total)")
    for r, f in fails:
        c = C_TW if r.name == "Tsai-Wu" else C_MS
        ax.plot(*f, "X", color=c, mec="white", mew=1, ms=10, zorder=7,
                label=f"{r.name} failure, SF = {r.SF:.3g}")
    ax.set_title(title)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    # make sure every plotted point is inside the axes
    pts = np.array([th, tot] + [f for _, f in fails])
    x_lo, x_hi = min(xs[0], pts[:, 0].min()), max(xs[-1], pts[:, 0].max())
    y_lo, y_hi = min(ys[0], pts[:, 1].min()), max(ys[-1], pts[:, 1].max())
    pad_x, pad_y = 0.06 * (x_hi - x_lo), 0.06 * (y_hi - y_lo)
    ax.set_xlim(x_lo - (pad_x if x_lo < xs[0] else 0), x_hi + (pad_x if x_hi > xs[-1] else 0))
    ax.set_ylim(y_lo - (pad_y if y_lo < ys[0] else 0), y_hi + (pad_y if y_hi > ys[-1] else 0))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8)
    tidy_axes(ax)


def plot_sigma12(ax, st, results, f12=-0.5):
    _draw_plane(ax, st, results, f12, "12")


def plot_sigma2_tau(ax, st, results, f12=-0.5):
    _draw_plane(ax, st, results, f12, "2t")


def plot_sf_vs_angle(ax, st: PlyState, f12=-0.5):
    thetas = np.linspace(0, 90, 181) if st.theta >= 0 else np.linspace(-90, 0, 181)
    sf_ms, sf_tw = [], []
    for th in thetas:
        s12 = to_material(st.s_xy, th)
        ms, tw = check_all(st.material, s12, thermal_stress(st.material, st.dT, st.constrained), f12)
        sf_ms.append(ms.SF)
        sf_tw.append(tw.SF)
    sf_ms, sf_tw = np.array(sf_ms), np.array(sf_tw)
    finite = np.concatenate([sf_ms[np.isfinite(sf_ms) & (sf_ms > 0)],
                             sf_tw[np.isfinite(sf_tw) & (sf_tw > 0)]])
    ax.plot(thetas, sf_tw, color=C_TW, label="Tsai-Wu")
    ax.plot(thetas, sf_ms, color=C_MS, ls=(0, (5, 2)), label="Max stress")
    ax.axhline(1.0, color=BAD, lw=1)
    ax.text(thetas[-1], 1.0, "SF = 1 ", color=INK, fontsize=8, ha="right", va="bottom")
    ms, tw = check_all(st.material, st.s12_mech, st.s12_th, f12)
    ax.plot(st.theta, tw.SF, "o", color=INK, mfc="white", mew=2, ms=8, zorder=6)
    ax.annotate(f"θ = {st.theta:g}°\nSF = {tw.SF:.3g}", (st.theta, tw.SF), xytext=(8, 8),
                textcoords="offset points", fontsize=8)
    ax.set_yscale("log")
    if finite.size:
        ax.set_ylim(max(min(finite.min(), 1.0) / 2, 1e-3), max(finite.max(), 1.0) * 2)
    ax.set_xlim(thetas[0], thetas[-1])
    ax.set_xticks(np.arange(thetas[0], thetas[-1] + 1, 15))
    ax.set_title("Safety factor vs ply angle (same loads)")
    ax.set_xlabel(r"ply angle $\theta$ (°)")
    ax.set_ylabel("safety factor on mechanical load (log)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8)


def make_ply_figures(st: PlyState, results, f12=-0.5, save=False, prefix="ply", fmt="png"):
    import matplotlib.pyplot as plt

    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.4), layout="constrained")
    plot_sigma12(axes[0], st, results, f12)
    plot_sigma2_tau(axes[1], st, results, f12)
    plot_sf_vs_angle(axes[2], st, f12)
    fig.suptitle(f"{st.material.name}, t = {st.t:g} mm, θ = {st.theta:g}°"
                 + (f", ΔT = {st.dT:g} K ({'constrained' if st.constrained else 'free'})"
                    if st.dT else ""), x=0.01, ha="left", fontsize=10, color=INK_2)
    saved = []
    if save:
        saved.append(save_figure(fig, f"{prefix}_all", fmt))
        for name, fn in (("sigma1_sigma2", lambda ax: plot_sigma12(ax, st, results, f12)),
                         ("sigma2_tau12", lambda ax: plot_sigma2_tau(ax, st, results, f12)),
                         ("sf_vs_angle", lambda ax: plot_sf_vs_angle(ax, st, f12))):
            f, ax = plt.subplots(figsize=(7, 6.4), layout="constrained")
            fn(ax)
            saved.append(save_figure(f, f"{prefix}_{name}", fmt))
            plt.close(f)
    return fig, saved
