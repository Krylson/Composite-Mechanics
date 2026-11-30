"""Plots for the two-phase (A + B) model: constituents, stress-strain curve of
the A+B material, and strength vs volume fraction. Black and grey only:
A = solid line / circle, B = dashed line / square."""
from __future__ import annotations

from typing import Optional

import numpy as np

from .style import (FILL, GREY, INK, LIGHT, LS_A, LS_B, LS_K1, LS_K2, LS_REF, MK_A,
                    MK_B, apply_style, label_points, save_figure, stagger, tidy_axes)
from .twophase import Analysis, at_fraction

LS = {"A": LS_A, "B": LS_B}
MK = {"A": MK_A, "B": MK_B}


def _strain_axes(ax):
    ax.set_xlabel(r"strain $\varepsilon$ (%)")
    ax.set_ylabel(r"stress $\sigma$ (MPa)")


def _marker(ax, x, y, phase, size=7):
    ax.plot(x, y, MK[phase], color=INK, mfc="white", mew=1.6, ms=size, zorder=5)


# ---- 1) constituents ------------------------------------------------------ #
def plot_constituents(an: Analysis, ax):
    xmax = 100 * max(an.eps_A, an.eps_B) * 1.35
    ymax = max(an.R_A, an.R_B) * 1.18
    pts = []
    for ph, R, E, eps in (("A", an.R_A, an.E_A, an.eps_A), ("B", an.R_B, an.E_B, an.eps_B)):
        ax.plot([0, 100 * eps], [0, R], color=INK, ls=LS[ph], lw=1.8,
                label=f"{ph}   $E_{ph}$ = {E:g} GPa")
        _marker(ax, 100 * eps, R, ph)
        pts.append((100 * eps, R,
                    f"$R_{{m,{ph}}}$ = {R:g} MPa\n$\\varepsilon_{ph}^*$ = {100 * eps:.3g} %"))
    label_points(ax, pts, x_range=xmax, y_range=ymax)
    ax.set_title("Constituents A and B")
    _strain_axes(ax)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.legend(loc="upper left")
    tidy_axes(ax)


# ---- 2) stress-strain of A+B --------------------------------------------- #
def plot_composite_curve(an: Analysis, V_A: float, ax, background: bool = True):
    r = at_fraction(an, V_A)
    if background:
        for ph, R, eps in (("A", an.R_A, an.eps_A), ("B", an.R_B, an.eps_B)):
            ax.plot([0, 100 * eps], [0, R], color=LIGHT, ls=LS[ph], lw=1.1,
                    label=f"{ph} alone")

    x_w = 100 * (an.eps_A if an.simultaneous else an.eps_w)
    ax.plot([0, x_w], [0, r.R_mc], color=INK, lw=2.2, label=f"A+B,  $V_A$ = {V_A:g}")
    ax.text(x_w * 0.5, r.R_mc * 0.5, f"  $E_1$ = {r.E1:.3g} GPa", fontsize=8, ha="left", va="top")
    if an.simultaneous:
        ax.plot(x_w, r.R_mc, "D", color=INK, mfc="white", mew=1.6, ms=6, zorder=5)
        ax.annotate("A and B break", (x_w, r.R_mc), xytext=(6, 4), textcoords="offset points",
                    fontsize=8)
        x_max = x_w
    else:
        _marker(ax, x_w, r.R_mc, an.w)
        ax.annotate(f"{an.w} breaks", (x_w, r.R_mc), xytext=(6, 4), textcoords="offset points",
                    fontsize=8)
        x_max = x_w
        x_s = 100 * an.eps_s
        if r.sigma_k2 > r.R_mc:
            ax.plot([x_w, x_w], [r.R_mc, r.drop_to], ls=(0, (3, 2)), color=INK, lw=1.3)
            ax.plot([x_w, x_s], [r.drop_to, r.sigma_k2], color=INK, lw=2.2)
            ax.text((x_w + x_s) / 2, (r.drop_to + r.sigma_k2) / 2, f"  $E_2$ = {r.E2:.3g} GPa",
                    fontsize=8, ha="left", va="top")
            _marker(ax, x_s, r.sigma_k2, an.s)
            ax.annotate(f"{an.s} breaks\n{r.sigma_k2:.4g} MPa", (x_s, r.sigma_k2), xytext=(6, -4),
                        textcoords="offset points", fontsize=8, va="top")
            x_max = x_s
        else:
            ax.plot([x_w, x_w], [r.R_mc, 0], ls=":", color=INK, lw=1)
            ax.annotate(f"{an.s} breaks too\n($\\sigma_{{k2}}$ = {r.sigma_k2:.4g} < $R_{{mc}}$)",
                        (x_w, r.R_mc * 0.45), xytext=(6, 0), textcoords="offset points",
                        fontsize=8, color=GREY)
    # reference lines R_mc and eps_w*
    ax.plot([0, x_w], [r.R_mc, r.R_mc], ls=(0, (4, 3)), color=LIGHT, lw=1)
    ax.text(0, r.R_mc, f" $R_{{mc}}$ = {r.R_mc:.4g}", fontsize=8, color=GREY, va="bottom")
    lbl = "\\varepsilon^*" if an.simultaneous else f"\\varepsilon_{an.w}^*"
    ax.text(x_w, 0, f" ${lbl}$", fontsize=8, va="bottom", ha="left", color=GREY)

    ax.set_title(f"Stress–strain of A+B  ($V_A$ = {V_A:g})")
    _strain_axes(ax)
    if background:
        top, xr = max(an.R_A, an.R_B), 100 * max(an.eps_A, an.eps_B)
    else:
        top, xr = max(r.R_mc, r.final_stress), x_max
    ax.set_ylim(0, top * 1.18)
    ax.set_xlim(0, xr * 1.35)
    ax.legend(loc="upper left")
    tidy_axes(ax)


# ---- 3) strength vs V_A --------------------------------------------------- #
def plot_strength_vs_fraction(an: Analysis, V_A: Optional[float], ax):
    V = np.linspace(0, 1, 801)
    k1, k2, env = an.sigma_k1(V), an.sigma_k2(V), an.strength(V)
    top = max(float(env.max()), an.R_A, an.R_B) * 1.22

    if an.simultaneous:
        ax.plot(V, env, color=INK, lw=2.2, label=r"$R_{mk}$ (both break together)")
    else:
        Rs = an.R_s
        ax.fill_between(V, env, Rs, where=env < Rs, facecolor=FILL, edgecolor=LIGHT,
                        hatch="////", lw=0, interpolate=True,
                        label=f"strength lost vs {an.s} alone")
        ax.plot(V, k1, ls=LS_K1, color=GREY, lw=1.2,
                label=fr"$\sigma_{{k1}}$: both intact, fails when {an.w} breaks")
        ax.plot(V, k2, ls=LS_K2, color=GREY, lw=1.5,
                label=fr"$\sigma_{{k2}}$: only {an.s} carries load")
        ax.axhline(Rs, color=GREY, lw=0.9, ls=LS_REF)
        ax.text(1.0, Rs, f"$R_{{m,{an.s}}}$ = {Rs:g} MPa ", ha="right", va="bottom",
                fontsize=8, color=GREY)
        ax.plot(V, env, color=INK, lw=2.2, label=r"$R_{mk}$ = max($\sigma_{k1}$, $\sigma_{k2}$)")

        # V_min / V_crit: thin lines, labels at the top, staggered when close
        marks = []
        if an.V_min_A is not None and 0 <= an.V_min_A <= 1:
            marks.append((an.V_min_A, r"$V_{min}$", ":"))
        if an.can_improve:
            marks.append((an.V_crit_A, r"$V_{crit}$", "-"))
        levels = stagger([m[0] for m in marks], min_gap=0.12)
        for (x, name, ls), lvl in zip(marks, levels):
            ax.axvline(x, color=INK, lw=0.9, ls=ls)
            txt = f" {name} = {x:.4f}" if x < 0.05 or x > 0.95 else f" {name} = {x:.3f}"
            ax.text(x, top * (0.97 - 0.09 * lvl), txt, ha="left" if x < 0.75 else "right",
                    va="top", fontsize=8, bbox=dict(fc="white", ec="none", pad=1.0))

        # spoils / improves: black text with arrows pointing away from V_crit
        y_txt = top * 0.05
        if an.can_improve:
            vc = an.V_crit_A
            spoil_left = an.w == "A"      # A breaks first -> small V_A spoils
            for txt, to_left in (("spoils", spoil_left), ("improves", not spoil_left)):
                ax.annotate(f"{'← ' if to_left else ''}{txt}{'' if to_left else ' →'}",
                            (vc, y_txt), xytext=(-8 if to_left else 8, 0),
                            textcoords="offset points", ha="right" if to_left else "left",
                            va="center", fontsize=9, fontweight="bold")
        else:
            ax.text(0.5, y_txt, f"adding {an.w} never improves strength", ha="center",
                    va="center", fontsize=9, fontweight="bold")

    if V_A is not None:
        y = float(an.strength(V_A))
        ax.plot(V_A, y, "o", color=INK, mfc="white", mew=2, ms=8, zorder=6)
        dv = 0.01
        rising = float(an.strength(min(V_A + dv, 1))) >= float(an.strength(max(V_A - dv, 0)))
        ax.annotate(f"$V_A$ = {V_A:g}\n{y:.4g} MPa", (V_A, y),
                    xytext=(10, -10) if rising else (10, 10),
                    textcoords="offset points", fontsize=8, va="top" if rising else "bottom",
                    bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.85))
    ax.set_title("Strength of A+B vs volume fraction of A")
    ax.set_xlabel(r"volume fraction of A, $V_A$ (–)")
    ax.set_ylabel(r"strength $\sigma$ (MPa)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, top)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    tidy_axes(ax)


def make_figures(an: Analysis, V_A: float, save: bool = False, prefix: str = "vcrit",
                 fmt: str = "png"):
    import matplotlib.pyplot as plt

    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2), layout="constrained")
    plot_constituents(an, axes[0])
    plot_composite_curve(an, V_A, axes[1])
    plot_strength_vs_fraction(an, V_A, axes[2])

    saved = []
    if save:
        saved.append(save_figure(fig, f"{prefix}_all", fmt))
        for name, fn in (("constituents", lambda ax: plot_constituents(an, ax)),
                         ("stress_strain", lambda ax: plot_composite_curve(an, V_A, ax)),
                         ("strength_vs_VA", lambda ax: plot_strength_vs_fraction(an, V_A, ax))):
            f, ax = plt.subplots(figsize=(7, 6.2), layout="constrained")
            fn(ax)
            saved.append(save_figure(f, f"{prefix}_{name}", fmt))
            plt.close(f)
    return fig, saved
