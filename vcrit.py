#!/usr/bin/env python3
"""Critical volume fraction calculator for a two-phase material (A + B).

Model: A and B loaded in parallel (iso-strain), perfectly bonded, both linear
elastic up to brittle fracture. Area fraction = volume fraction.

Units: strengths/stresses in MPa, moduli in GPa (converted internally to MPa),
strains dimensionless (printed in %).

Notation: k = composite, w = first-failing phase ("reinforcement"),
s = the other phase ("matrix"). The user-facing fraction is always V_A.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

GPA_TO_MPA = 1000.0
COLOR_A = "tab:blue"
COLOR_B = "tab:orange"
COLOR_K = "black"


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
@dataclass
class Analysis:
    R_A: float          # MPa
    E_A: float          # GPa
    R_B: float          # MPa
    E_B: float          # GPa
    eps_A: float        # failure strain of A (-)
    eps_B: float        # failure strain of B (-)
    simultaneous: bool  # eps_A == eps_B -> both fail together
    w: Optional[str]    # "A" or "B" (first-failing phase), None if simultaneous
    s: Optional[str]
    R_w: float = math.nan
    E_w: float = math.nan
    R_s: float = math.nan
    E_s: float = math.nan
    eps_w: float = math.nan
    eps_s: float = math.nan
    sigma_s: float = math.nan            # stress in s when w breaks, E_s*eps_w* (MPa)
    V_min_w: Optional[float] = None      # in terms of V_w
    V_crit_w: Optional[float] = None     # in terms of V_w; None -> w never improves
    can_improve: bool = True

    # ---- conversions between V_A and V_w -------------------------------- #
    def to_Vw(self, V_A):
        if self.w == "B":
            return 1.0 - np.asarray(V_A, dtype=float)
        return V_A  # w == "A" (or simultaneous failure: no conversion needed)

    def to_VA(self, V_w):
        if V_w is None:
            return None
        return V_w if self.w == "A" else 1.0 - V_w

    @property
    def V_min_A(self) -> Optional[float]:
        return self.to_VA(self.V_min_w)

    @property
    def V_crit_A(self) -> Optional[float]:
        return self.to_VA(self.V_crit_w)

    # ---- strengths as function of V_A ----------------------------------- #
    def sigma_k1(self, V_A):
        """Both intact; composite load when w breaks (R_mc)."""
        V_A = np.asarray(V_A, dtype=float)
        if self.simultaneous:
            return V_A * self.R_A + (1 - V_A) * self.R_B
        Vw = self.to_Vw(V_A)
        return self.R_w * Vw + self.sigma_s * (1 - Vw)

    def sigma_k2(self, V_A):
        """After w breaks, only s carries the load."""
        V_A = np.asarray(V_A, dtype=float)
        if self.simultaneous:
            return np.zeros_like(V_A)
        Vw = self.to_Vw(V_A)
        return self.R_s * (1 - Vw)

    def strength(self, V_A):
        """R_mk = max(sigma_k1, sigma_k2)."""
        return np.maximum(self.sigma_k1(V_A), self.sigma_k2(V_A))

    def spoils(self, V_A: float) -> Optional[bool]:
        """True if this V_A makes the material weaker than s alone."""
        if self.simultaneous:
            return None
        if not self.can_improve:
            return True
        return float(self.to_Vw(V_A)) < self.V_crit_w


def analyse(R_A: float, E_A: float, R_B: float, E_B: float) -> Analysis:
    for name, v in (("R_mA", R_A), ("E_A", E_A), ("R_mB", R_B), ("E_B", E_B)):
        if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
            raise ValueError(f"{name} must be a positive finite number, got {v!r}")

    eps_A = R_A / (E_A * GPA_TO_MPA)
    eps_B = R_B / (E_B * GPA_TO_MPA)

    if math.isclose(eps_A, eps_B, rel_tol=1e-9, abs_tol=1e-15):
        return Analysis(R_A, E_A, R_B, E_B, eps_A, eps_B, True, None, None)

    w, s = ("A", "B") if eps_A < eps_B else ("B", "A")
    p = {"A": (R_A, E_A, eps_A), "B": (R_B, E_B, eps_B)}
    R_w, E_w, eps_w = p[w]
    R_s, E_s, eps_s = p[s]

    sigma_s = E_s * GPA_TO_MPA * eps_w          # NOT R_ms
    V_min_w = (R_s - sigma_s) / (R_w + R_s - sigma_s)

    denom = R_w - sigma_s
    if R_w <= R_s or denom <= 0:
        V_crit_w, can_improve = None, False
    else:
        V_crit_w = (R_s - sigma_s) / denom
        can_improve = V_crit_w < 1.0
        if not can_improve:
            V_crit_w = None

    return Analysis(R_A, E_A, R_B, E_B, eps_A, eps_B, False, w, s,
                    R_w, E_w, R_s, E_s, eps_w, eps_s, sigma_s,
                    V_min_w, V_crit_w, can_improve)


@dataclass
class PointResult:
    V_A: float
    R_mc: float          # stress when first phase breaks (MPa)
    E1: float            # GPa, before first failure
    E2: float            # GPa, after first failure (V_s*E_s)
    drop_to: float       # MPa, load right after w breaks (V_s*E_s*eps_w)
    load_drop: float     # MPa, R_mc - drop_to
    sigma_k2: float      # V_s*R_ms (MPa)
    final_stress: float  # MPa, strength of the A+B material
    final_strain: float  # strain at final failure (-)
    spoils: Optional[bool]


def at_fraction(an: Analysis, V_A: float) -> PointResult:
    if not (0.0 <= V_A <= 1.0):
        raise ValueError(f"V_A must be in [0, 1], got {V_A}")
    E1 = V_A * an.E_A + (1 - V_A) * an.E_B
    if an.simultaneous:
        R_mc = float(an.sigma_k1(V_A))
        return PointResult(V_A, R_mc, E1, 0.0, 0.0, R_mc, 0.0, R_mc, an.eps_A, None)
    Vw = float(an.to_Vw(V_A))
    Vs = 1 - Vw
    R_mc = float(an.sigma_k1(V_A))
    E2 = Vs * an.E_s
    drop_to = E2 * GPA_TO_MPA * an.eps_w
    k2 = float(an.sigma_k2(V_A))
    if k2 > R_mc:
        final, final_eps = k2, an.eps_s
    else:
        final, final_eps = R_mc, an.eps_w
    return PointResult(V_A, R_mc, E1, E2, drop_to, R_mc - drop_to, k2,
                       final, final_eps, an.spoils(V_A))


# --------------------------------------------------------------------------- #
# Text output
# --------------------------------------------------------------------------- #
def _pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.4f} ({100 * x:.2f} %)"


def summary(an: Analysis, V_A: Optional[float] = None) -> str:
    L = ["=== Two-phase material A + B (parallel / iso-strain) ===",
         f"A: R_mA = {an.R_A:g} MPa, E_A = {an.E_A:g} GPa -> eps_A* = {100 * an.eps_A:.4g} %",
         f"B: R_mB = {an.R_B:g} MPa, E_B = {an.E_B:g} GPa -> eps_B* = {100 * an.eps_B:.4g} %"]

    if an.simultaneous:
        L += ["Both phases have the same failure strain: they break together.",
              "Strength = rule of mixtures: R_mk = V_A*R_mA + (1 - V_A)*R_mB.",
              "V_min and V_crit are not defined in this case."]
    else:
        L += [f"Phase {an.w} breaks first (w = {an.w}, s = {an.s}).",
              f"sigma_s = E_{an.s} * eps_{an.w}* = {an.sigma_s:.4g} MPa",
              f"V_min  (as V_A) = {_pct(an.V_min_A)}"]
        if an.can_improve:
            L.append(f"V_crit (as V_A) = {_pct(an.V_crit_A)}")
            if an.w == "A":
                L.append(f"Verdict: V_A < {an.V_crit_A:.4f} -> adding A SPOILS the material "
                         f"(weaker than B alone); V_A > {an.V_crit_A:.4f} -> it IMPROVES it.")
            else:
                L.append(f"Verdict: V_A > {an.V_crit_A:.4f} (i.e. V_B < {an.V_crit_w:.4f}) -> "
                         f"adding B SPOILS the material (weaker than A alone); "
                         f"V_A < {an.V_crit_A:.4f} -> it IMPROVES it.")
        else:
            L += ["V_crit (as V_A) = n/a (V_crit >= 1)",
                  f"Verdict: R_m{an.w} <= R_m{an.s} (or E_{an.w} <= E_{an.s}): adding {an.w} can "
                  f"NEVER make the material stronger than {an.s} alone "
                  f"(it can still make it stiffer)."]

    if V_A is not None:
        r = at_fraction(an, V_A)
        L += ["", f"--- At V_A = {V_A:g} ---",
              f"E1 (before first failure) = {r.E1:.4g} GPa",
              f"R_mc (first phase breaks)  = {r.R_mc:.4g} MPa"]
        if not an.simultaneous:
            L += [f"E2 (after {an.w} breaks)    = {r.E2:.4g} GPa",
                  f"Load drop at eps_{an.w}* = {100 * an.eps_w:.4g} %: "
                  f"{r.R_mc:.4g} -> {r.drop_to:.4g} MPa (drop {r.load_drop:.4g} MPa)",
                  f"sigma_k2 = V_s*R_ms        = {r.sigma_k2:.4g} MPa"]
        L.append(f"Final failure stress       = {r.final_stress:.4g} MPa "
                 f"(at eps = {100 * r.final_strain:.4g} %)")
        if r.spoils is True:
            L.append(f"This V_A SPOILS the material (weaker than {an.s} alone).")
        elif r.spoils is False:
            L.append(f"This V_A IMPROVES the material (stronger than {an.s} alone).")
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_constituents(an: Analysis, ax):
    for name, R, E, eps, c in (("A", an.R_A, an.E_A, an.eps_A, COLOR_A),
                               ("B", an.R_B, an.E_B, an.eps_B, COLOR_B)):
        ax.plot([0, 100 * eps], [0, R], color=c, lw=2, label=f"{name}: E_{name} = {E:g} GPa")
        ax.plot(100 * eps, R, "o", color=c, ms=7)
        low = R < 0.2 * max(an.R_A, an.R_B)   # near the x-axis: put label above the point
        ax.annotate(f"R_m{name} = {R:g} MPa\nε_{name}* = {100 * eps:.3g} %",
                    (100 * eps, R), textcoords="offset points",
                    xytext=(6, 6) if low else (6, -4),
                    fontsize=8, color=c, va="bottom" if low else "top")
        ax.text(50 * eps, R / 2, f"E_{name}", color=c, fontsize=9,
                ha="right", va="bottom", fontweight="bold")
    ax.set_title("1) Constituents A and B")
    ax.set_xlabel("strain ε (%)")
    ax.set_ylabel("stress σ (MPa)")
    ax.set_xlim(0, 100 * max(an.eps_A, an.eps_B) * 1.45)
    ax.set_ylim(0, max(an.R_A, an.R_B) * 1.15)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)


def plot_composite_curve(an: Analysis, V_A: float, ax, background: bool = True):
    r = at_fraction(an, V_A)
    if background:
        for R, eps, c in ((an.R_A, an.eps_A, COLOR_A), (an.R_B, an.eps_B, COLOR_B)):
            ax.plot([0, 100 * eps], [0, R], color=c, lw=1, alpha=0.25)

    if an.simultaneous:
        x_w = 100 * an.eps_A
        ax.plot([0, x_w], [0, r.R_mc], color=COLOR_K, lw=2, label=f"A+B, V_A = {V_A:g}")
        ax.plot(x_w, r.R_mc, "x", color="red", ms=9)
        ax.annotate("A and B break", (x_w, r.R_mc), xytext=(5, 5), textcoords="offset points",
                    fontsize=8)
        x_max = x_w
    else:
        x_w, x_s = 100 * an.eps_w, 100 * an.eps_s
        cw = COLOR_A if an.w == "A" else COLOR_B
        cs = COLOR_B if an.w == "A" else COLOR_A
        ax.plot([0, x_w], [0, r.R_mc], color=COLOR_K, lw=2, label=f"A+B, V_A = {V_A:g}")
        ax.text(x_w * 0.45, r.R_mc * 0.45, f"E1 = {r.E1:.3g} GPa", fontsize=8,
                ha="right", va="bottom")
        ax.plot(x_w, r.R_mc, "o", color=cw, ms=6)
        ax.annotate(f"{an.w} breaks", (x_w, r.R_mc), xytext=(5, 5),
                    textcoords="offset points", fontsize=8, color=cw)
        if r.sigma_k2 > r.R_mc:
            ax.plot([x_w, x_w], [r.R_mc, r.drop_to], "--", color=COLOR_K, lw=1.5)
            ax.plot([x_w, x_s], [r.drop_to, r.sigma_k2], color=COLOR_K, lw=2)
            ax.text((x_w + x_s) / 2, (r.drop_to + r.sigma_k2) / 2,
                    f"E2 = {r.E2:.3g} GPa", fontsize=8, ha="left", va="top")
            ax.plot(x_s, r.sigma_k2, "o", color=cs, ms=6)
            ax.annotate(f"{an.s} breaks\n{r.sigma_k2:.4g} MPa", (x_s, r.sigma_k2),
                        xytext=(5, -5), textcoords="offset points", fontsize=8,
                        color=cs, va="top")
            x_max = x_s
        else:
            ax.plot([x_w, x_w], [r.R_mc, 0], ":", color=COLOR_K, lw=1)
            ax.annotate(f"{an.s} breaks too\n(σ_k2 = {r.sigma_k2:.4g} < R_mc)",
                        (x_w, r.R_mc / 2), xytext=(6, 0), textcoords="offset points",
                        fontsize=8, color=cs)
            x_max = x_w
        # reference lines R_mc and eps_w*
        ax.plot([0, x_w], [r.R_mc, r.R_mc], "--", color="gray", lw=1)
        ax.plot([x_w, x_w], [0, min(r.R_mc, r.drop_to) if r.sigma_k2 > r.R_mc else 0],
                "--", color="gray", lw=1)
        ax.text(0, r.R_mc, f" R_mc = {r.R_mc:.4g}", fontsize=8, va="bottom", color="gray")
        ax.text(x_w, 0, f" ε_{an.w}*", fontsize=8, va="bottom", ha="left", color="gray")

    ax.set_title(f"2) Stress–strain of A+B (V_A = {V_A:g})")
    ax.set_xlabel("strain ε (%)")
    ax.set_ylabel("stress σ (MPa)")
    top = max(an.R_A, an.R_B) if background else max(r.R_mc, r.final_stress)
    ax.set_ylim(0, top * 1.15)
    xr = max(an.eps_A, an.eps_B) * 100 if background else x_max
    ax.set_xlim(0, xr * 1.45)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)


def plot_strength_vs_fraction(an: Analysis, V_A: Optional[float], ax):
    V = np.linspace(0, 1, 501)
    k1, k2, env = an.sigma_k1(V), an.sigma_k2(V), an.strength(V)
    if an.simultaneous:
        ax.plot(V, env, color=COLOR_K, lw=2, label="R_mk = V_A·R_mA + (1−V_A)·R_mB")
    else:
        ax.plot(V, k1, "--", color="tab:green", lw=1.3,
                label=f"σ_k1 (both intact, fails when {an.w} breaks)")
        ax.plot(V, k2, "--", color="tab:purple", lw=1.3,
                label=f"σ_k2 (only {an.s} carries load)")
        ax.plot(V, env, color=COLOR_K, lw=2.2, label="R_mk = max(σ_k1, σ_k2)")
        ax.axhline(an.R_s, color="gray", lw=1, ls="-.", label=f"R_m{an.s} = {an.R_s:g} MPa")
        top = max(env.max(), an.R_s)
        if an.V_min_A is not None and 0 <= an.V_min_A <= 1:
            ax.axvline(an.V_min_A, color="tab:red", ls=":", lw=1)
            # different heights + anchored away from the nearest edge -> never overlap/clip
            ax.text(an.V_min_A, top * 0.88, f" V_min\n {an.V_min_A:.4f} ",
                    ha="left" if an.V_min_A < 0.5 else "right", fontsize=8, color="tab:red")
        if an.can_improve:
            vc = an.V_crit_A
            ax.axvline(vc, color="tab:red", ls="--", lw=1.2)
            ax.text(vc, top * 1.07, f" V_crit\n {vc:.4f} ",
                    ha="left" if vc < 0.5 else "right", fontsize=8, color="tab:red")
            spoil = (0, vc) if an.w == "A" else (vc, 1)
            good = (vc, 1) if an.w == "A" else (0, vc)
            ax.axvspan(*spoil, color="tab:red", alpha=0.08)
            ax.text(sum(spoil) / 2, top * 0.08, "spoils", ha="center", color="tab:red",
                    fontweight="bold")
            ax.text(sum(good) / 2, top * 0.08, "improves", ha="center", color="tab:green",
                    fontweight="bold")
        else:
            ax.axvspan(0, 1, color="tab:red", alpha=0.05)
            ax.text(0.5, top * 0.08, f"adding {an.w} never improves strength",
                    ha="center", color="tab:red", fontweight="bold")
    if V_A is not None:
        ax.plot(V_A, float(an.strength(V_A)), "o", color="tab:red", ms=8, zorder=5,
                label=f"V_A = {V_A:g}: {float(an.strength(V_A)):.4g} MPa")
    ax.set_title("3) Strength of A+B vs V_A")
    ax.set_xlabel("volume fraction of A, V_A (–)")
    ax.set_ylabel("strength σ (MPa)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, max(an.R_A, an.R_B) * 1.6)   # headroom so the legend clears the labels
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    ax.grid(alpha=0.3)


def make_figures(an: Analysis, V_A: float, save: bool = False, prefix: str = "vcrit"):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    plot_constituents(an, axes[0])
    plot_composite_curve(an, V_A, axes[1])
    plot_strength_vs_fraction(an, V_A, axes[2])
    fig.tight_layout()

    saved = []
    if save:
        path = f"{prefix}_all.png"
        fig.savefig(path, dpi=150)
        saved.append(path)
        for name, fn in (("constituents", lambda ax: plot_constituents(an, ax)),
                         ("stress_strain", lambda ax: plot_composite_curve(an, V_A, ax)),
                         ("strength_vs_VA", lambda ax: plot_strength_vs_fraction(an, V_A, ax))):
            f, ax = plt.subplots(figsize=(7, 5.5))
            fn(ax)
            f.tight_layout()
            p = f"{prefix}_{name}.png"
            f.savefig(p, dpi=150)
            plt.close(f)
            saved.append(p)
    return fig, saved


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Critical volume fraction of a two-phase "
                                             "material A+B (parallel / iso-strain).")
    ap.add_argument("--RA", type=float, required=True, help="ultimate strength of A (MPa)")
    ap.add_argument("--EA", type=float, required=True, help="Young's modulus of A (GPa)")
    ap.add_argument("--RB", type=float, required=True, help="ultimate strength of B (MPa)")
    ap.add_argument("--EB", type=float, required=True, help="Young's modulus of B (GPa)")
    ap.add_argument("--VA", type=float, default=0.2, help="volume fraction of A (default 0.2)")
    ap.add_argument("--save", action="store_true", help="write PNG files")
    ap.add_argument("--prefix", default="vcrit", help="file name prefix for PNGs")
    ap.add_argument("--no-show", action="store_true", help="do not open a plot window")
    args = ap.parse_args(argv)

    try:
        an = analyse(args.RA, args.EA, args.RB, args.EB)
        print(summary(an, args.VA))
    except ValueError as e:
        ap.error(str(e))

    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, saved = make_figures(an, args.VA, save=args.save, prefix=args.prefix)
    for p in saved:
        print(f"saved {p}")
    if not args.no_show:
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
