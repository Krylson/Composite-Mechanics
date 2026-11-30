"""Two-phase material A + B loaded in parallel (iso-strain).

Model: A and B are perfectly bonded, linear elastic up to brittle fracture,
area fraction = volume fraction. Units: strengths/stresses in MPa, moduli in
GPa (converted internally), strains dimensionless.

Notation: k = composite, w = first-failing phase, s = the other phase.
The user-facing fraction is always V_A.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

GPA_TO_MPA = 1000.0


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
        return V_w if self.w != "B" else 1.0 - V_w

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
        if an.R_A != an.R_B:
            stronger, weaker = ("A", "B") if an.R_A > an.R_B else ("B", "A")
            L.append(f"Verdict: strength lies between R_mA and R_mB; adding {stronger} always "
                     f"improves it, adding {weaker} always lowers it.")
        else:
            L.append("Verdict: A and B are equally strong; the mix has the same strength.")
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
