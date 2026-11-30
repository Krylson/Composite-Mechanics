"""Plots for the two-phase (A + B) model: constituents, stress-strain curve of
the A+B material, and strength vs volume fraction."""
from __future__ import annotations

from typing import Optional

import numpy as np

from .style import (AXIS, BAD, COLOR_A, COLOR_B, GOOD, INK, INK_2, apply_style,
                    label_points, save_figure, stagger, tidy_axes)
from .twophase import Analysis, analyse, at_fraction

PHASE_COLOR = {"A": COLOR_A, "B": COLOR_B}


def _pct_axis(ax):
    ax.set_xlabel(r"strain $\varepsilon$ (%)")
    ax.set_ylabel(r"stress $\sigma$ (MPa)")


# ---- 1) constituents ------------------------------------------------------ #
def plot_constituents(an: Analysis, ax):
    xmax = 100 * max(an.eps_A, an.eps_B) * 1.35
    ymax = max(an.R_A, an.R_B) * 1.18
    pts = []
    for ph, R, E, eps in (("A", an.R_A, an.E_A, an.eps_A), ("B", an.R_B, an.E_B, an.eps_B)):
        c = PHASE_COLOR[ph]
        ax.plot([0, 100 * eps], [0, R], color=c, label=f"{ph}   $E_{ph}$ = {E:g} GPa")
        ax.plot(100 * eps, R, "o", color=c, mec="white", mew=1.5, zorder=4)
        pts.append((100 * eps, R,
                    f"$R_{{m,{ph}}}$ = {R:g} MPa\n$\\varepsilon_{ph}^*$ = {100 * eps:.3g} %"))
    label_points(ax, pts, x_range=xmax, y_range=ymax)
    ax.set_title("Constituents A and B")
    _pct_axis(ax)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.legend(loc="upper left")
    tidy_axes(ax)


# ---- 2) stress-strain of A+B --------------------------------------------- #
def plot_composite_curve(an: Analysis, V_A: float, ax, background: bool = True):
    r = at_fraction(an, V_A)
    if background:
        # phases inside the A+B material: start at their residual stress
        for ph, R, E in (("A", an.R_A, an.E_A), ("B", an.R_B, an.E_B)):
            e_end = float(an.eps_eff(ph, V_A))
            s0 = r.res_A if ph == "A" else r.res_B
            ax.plot([0, 100 * e_end], [s0, R], color=PHASE_COLOR[ph], lw=1.2, alpha=0.35,
                    label=f"phase {ph} (in the mix)")
            if an.thermal:
                ax.plot(0, s0, "o", color=PHASE_COLOR[ph], ms=5, alpha=0.6, clip_on=False)
                ax.annotate(f"$\\sigma_{{{ph},res}}$ = {s0:+.0f}", (0, s0), xytext=(6, 0),
                            textcoords="offset points", fontsize=7, color=INK_2, va="center")

    x_w = 100 * max(r.eps_w_eff, 0.0)
    ax.plot([0, x_w], [0, r.R_mc], color=INK, label=f"A+B,  $V_A$ = {V_A:g}")
    ax.text(x_w * 0.5, r.R_mc * 0.5, f"  $E_1$ = {r.E1:.3g} GPa", fontsize=8, color=INK,
            ha="left", va="top")
    first = "A and B break" if an.simultaneous else f"{an.w} breaks"
    ax.plot(x_w, r.R_mc, "o", color=INK if an.simultaneous else PHASE_COLOR[an.w],
            mec="white", mew=1.5, zorder=5)
    ax.annotate(first, (x_w, r.R_mc), xytext=(6, 4), textcoords="offset points", fontsize=8)
    x_max = x_w
    if not an.simultaneous:
        x_s = 100 * r.eps_s_eff
        if r.sigma_k2 > r.R_mc:
            ax.plot([x_w, x_w], [r.R_mc, r.drop_to], ls=(0, (3, 2)), color=INK, lw=1.4)
            ax.plot([x_w, x_s], [r.drop_to, r.sigma_k2], color=INK)
            ax.text((x_w + x_s) / 2, (r.drop_to + r.sigma_k2) / 2, f"  $E_2$ = {r.E2:.3g} GPa",
                    fontsize=8, ha="left", va="top")
            ax.plot(x_s, r.sigma_k2, "o", color=PHASE_COLOR[an.s], mec="white", mew=1.5, zorder=5)
            ax.annotate(f"{an.s} breaks\n{r.sigma_k2:.4g} MPa", (x_s, r.sigma_k2), xytext=(6, -4),
                        textcoords="offset points", fontsize=8, va="top")
            x_max = x_s
        else:
            ax.plot([x_w, x_w], [r.R_mc, 0], ls=":", color=INK, lw=1)
            ax.annotate(f"{an.s} breaks too\n($\\sigma_{{k2}}$ = {r.sigma_k2:.4g} < $R_{{mc}}$)",
                        (x_w, r.R_mc * 0.45), xytext=(6, 0), textcoords="offset points",
                        fontsize=8, color=INK_2)
    # reference lines R_mc and eps_w
    ax.plot([0, x_w], [r.R_mc, r.R_mc], ls=(0, (4, 3)), color=AXIS, lw=1)
    ax.text(0, r.R_mc, f" $R_{{mc}}$ = {r.R_mc:.4g}", fontsize=8, color=INK_2, va="bottom")
    lbl = "\\varepsilon^*" if an.simultaneous else f"\\varepsilon_{an.w}"
    ax.text(x_w, 0, f" ${lbl}$", fontsize=8, va="bottom", ha="left", color=INK_2)

    ax.set_title(f"Stress–strain of A+B  ($V_A$ = {V_A:g})")
    _pct_axis(ax)
    if background:
        top = max(an.R_A, an.R_B)
        xr = 100 * max(float(an.eps_eff("A", V_A)), float(an.eps_eff("B", V_A)), x_max / 100)
    else:
        top, xr = max(r.R_mc, r.final_stress), x_max
    lo = min(0.0, r.res_A, r.res_B) * 1.2 if an.thermal else 0.0
    ax.set_ylim(lo, top * 1.18)
    ax.set_xlim(0, xr * 1.35)
    ax.legend(loc="upper left")
    tidy_axes(ax)


# ---- 3) strength vs V_A --------------------------------------------------- #
def plot_strength_vs_fraction(an: Analysis, V_A: Optional[float], ax):
    V = np.linspace(0, 1, 801)
    k1, k2, env = an.sigma_k1(V), an.sigma_k2(V), an.strength(V)
    top = max(float(env.max()), an.R_A, an.R_B) * 1.22

    if an.thermal:
        ref = analyse(an.R_A, an.E_A, an.R_B, an.E_B)
        ax.plot(V, ref.strength(V), color=INK, lw=1.2, alpha=0.3, label=r"$R_{mk}$ without $\Delta T$")

    if an.simultaneous:
        ax.plot(V, env, color=INK, label=r"$R_{mk}$ (both break together)")
    else:
        Rs = an.R_s
        ax.fill_between(V, env, Rs, where=env < Rs, color=BAD, alpha=0.12, lw=0,
                        interpolate=True, label=f"weaker than {an.s} alone")
        ax.fill_between(V, env, Rs, where=env > Rs, color=GOOD, alpha=0.12, lw=0,
                        interpolate=True, label=f"stronger than {an.s} alone")
        ax.plot(V, k1, ls=(0, (5, 3)), color=INK_2, lw=1.2,
                label=fr"$\sigma_{{k1}}$: both intact, fails when {an.w} breaks")
        ax.plot(V, k2, ls=(0, (1.5, 2)), color=INK_2, lw=1.5,
                label=fr"$\sigma_{{k2}}$: only {an.s} carries load")
        ax.axhline(Rs, color=INK_2, lw=0.9, ls=(0, (6, 2, 1, 2)))
        ax.text(1.0, Rs, f"$R_{{m,{an.s}}}$ = {Rs:g} MPa ", ha="right", va="bottom",
                fontsize=8, color=INK_2)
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
            ax.text(x, top * (0.97 - 0.09 * lvl), f" {name} = {x:.4f}" if x < 0.05 or x > 0.95 else f" {name} = {x:.3f}",
                    ha="left" if x < 0.75 else "right", va="top", fontsize=8,
                    bbox=dict(fc="white", ec="none", pad=1.0))

        # status strip along the x-axis
        strip = dict(ymin=0, ymax=0.022, lw=0)
        y_txt = top * 0.035
        if an.can_improve:
            vc = an.V_crit_A
            spoil = (0, vc) if an.w == "A" else (vc, 1)
            good = (vc, 1) if an.w == "A" else (0, vc)
            ax.axvspan(*spoil, color=BAD, **strip)
            ax.axvspan(*good, color=GOOD, **strip)
            for (lo_, hi_), txt in ((spoil, "✗ spoils"), (good, "✓ improves")):
                # narrow region: anchor the label at its edge so it isn't clipped
                if hi_ - lo_ >= 0.2:
                    xt, ha = (lo_ + hi_) / 2, "center"
                elif lo_ <= 0.0:
                    xt, ha = 0.005, "left"
                else:
                    xt, ha = 0.995, "right"
                ax.text(xt, y_txt, txt, ha=ha, fontsize=9, fontweight="bold")
        else:
            ax.axvspan(0, 1, color=BAD, **strip)
            ax.text(0.5, y_txt, f"✗ adding {an.w} never improves strength", ha="center",
                    fontsize=9, fontweight="bold")

    if V_A is not None:
        y = float(an.strength(V_A))
        ax.plot(V_A, y, "o", color=INK, mfc="white", mew=2, ms=8, zorder=6)
        # put the label on the side of the curve that is free: below a rising
        # curve, above a falling one
        dv = 0.01
        rising = float(an.strength(min(V_A + dv, 1))) >= float(an.strength(max(V_A - dv, 0)))
        ax.annotate(f"$V_A$ = {V_A:g}\n{y:.4g} MPa", (V_A, y),
                    xytext=(10, -10) if rising else (10, 10),
                    textcoords="offset points", fontsize=8, va="top" if rising else "bottom",
                    bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.8))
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
