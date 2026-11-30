"""Two-phase material A + B loaded in parallel (iso-strain), with optional
thermal residual stress from a CTE mismatch.

Model: A and B are perfectly bonded, linear elastic up to brittle fracture,
area fraction = volume fraction. Units: strengths/stresses in MPa, moduli in
GPa (converted internally), CTE in 1/K (the CLI takes 1e-6/K), dT in K.
Strains are dimensionless; the strain axis of the stress-strain curve is the
MECHANICAL strain measured from the stress-free-of-load state after cooling.

Notation: k = composite, w = first-failing phase, s = the other phase.
The user-facing fraction is always V_A.

Thermal residual stress (no external load, iso-strain + equilibrium):
    a_bar(V)  = (V_A E_A a_A + V_B E_B a_B) / (V_A E_A + V_B E_B)
    s_i,res   = E_i (a_bar - a_i) dT ,   sum V_i s_i,res = 0
Under a mechanical strain e_m each phase carries E_i (e_m + (a_bar - a_i) dT),
so phase i breaks at the effective strain
    e_i,eff   = e_i* - (a_bar - a_i) dT .
With dT = 0 everything reduces to the closed-form course equations.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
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
    eps_A: float        # free failure strain of A (-)
    eps_B: float        # free failure strain of B (-)
    simultaneous: bool  # effective failure strains equal -> both fail together
    w: Optional[str]    # "A" or "B" (first-failing phase), None if simultaneous
    s: Optional[str]
    a_A: float = 0.0    # CTE of A (1/K)
    a_B: float = 0.0    # CTE of B (1/K)
    dT: float = 0.0     # temperature change since stress-free state (K)
    R_w: float = math.nan
    E_w: float = math.nan
    R_s: float = math.nan
    E_s: float = math.nan
    eps_w: float = math.nan
    eps_s: float = math.nan
    sigma_s: float = math.nan            # E_s*eps_w* (MPa), stress in s when w breaks, dT = 0
    V_min_w: Optional[float] = None      # in terms of V_w
    V_crit_w: Optional[float] = None     # in terms of V_w; None -> w never improves
    can_improve: bool = True
    warnings: list = field(default_factory=list)

    @property
    def thermal(self) -> bool:
        return self.dT != 0.0 and self.a_A != self.a_B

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

    # ---- thermal residual state as function of V_A ----------------------- #
    def alpha_bar(self, V_A):
        V = np.asarray(V_A, dtype=float)
        EA, EB = self.E_A * GPA_TO_MPA, self.E_B * GPA_TO_MPA
        return (V * EA * self.a_A + (1 - V) * EB * self.a_B) / (V * EA + (1 - V) * EB)

    def residual(self, V_A):
        """(sigma_A,res, sigma_B,res) in MPa at fraction V_A."""
        ab = self.alpha_bar(V_A)
        return (self.E_A * GPA_TO_MPA * (ab - self.a_A) * self.dT,
                self.E_B * GPA_TO_MPA * (ab - self.a_B) * self.dT)

    def eps_eff(self, phase: str, V_A):
        """Mechanical strain at which `phase` breaks (includes residual strain)."""
        eps, a = (self.eps_A, self.a_A) if phase == "A" else (self.eps_B, self.a_B)
        return eps - (self.alpha_bar(V_A) - a) * self.dT

    def E1(self, V_A):
        V = np.asarray(V_A, dtype=float)
        return V * self.E_A + (1 - V) * self.E_B   # GPa

    # ---- strengths as function of V_A ----------------------------------- #
    def sigma_k1(self, V_A):
        """Both intact; composite stress when the first phase breaks (R_mc)."""
        V_A = np.asarray(V_A, dtype=float)
        first = "A" if self.w in (None, "A") else "B"
        e = np.maximum(self.eps_eff(first, V_A), 0.0)  # <0: already cracked on cooling
        return self.E1(V_A) * GPA_TO_MPA * e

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


# ---- root finding (numpy only) ------------------------------------------- #
def _roots(f, lo=0.0, hi=1.0, n=2001, tol=1e-12):
    """All sign changes of f on [lo, hi], each refined by bisection."""
    x = np.linspace(lo, hi, n)
    y = f(x)
    out = []
    for i in range(n - 1):
        if y[i] == 0:
            out.append(float(x[i]))
        elif y[i] * y[i + 1] < 0:
            a, b, fa = x[i], x[i + 1], y[i]
            while b - a > tol:
                m = 0.5 * (a + b)
                fm = f(np.array([m]))[0]
                if fa * fm <= 0:
                    b = m
                else:
                    a, fa = m, fm
            out.append(float(0.5 * (a + b)))
    return out


def solve_fractions(an: Analysis):
    """V_min_w and V_crit_w found numerically (works for any dT)."""
    VA = an.to_VA  # V_w -> V_A (same map both ways)

    def k1_minus_k2(Vw):
        return an.sigma_k1(VA(Vw)) - an.sigma_k2(VA(Vw))

    def k1_minus_Rs(Vw):
        return an.sigma_k1(VA(Vw)) - an.R_s

    r_min = _roots(k1_minus_k2)
    V_min = r_min[0] if r_min else None
    r_crit = _roots(k1_minus_Rs)
    # last crossing: above it adding w always improves the material
    V_crit = r_crit[-1] if (r_crit and an.R_w > an.R_s) else None
    if V_crit is not None and V_crit >= 1.0:
        V_crit = None
    return V_min, V_crit


def analyse(R_A: float, E_A: float, R_B: float, E_B: float,
            a_A: float = 0.0, a_B: float = 0.0, dT: float = 0.0) -> Analysis:
    """a_A, a_B in 1/K; dT in K (cool-down after cure is negative)."""
    for name, v in (("R_mA", R_A), ("E_A", E_A), ("R_mB", R_B), ("E_B", E_B)):
        if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
            raise ValueError(f"{name} must be a positive finite number, got {v!r}")
    for name, v in (("alpha_A", a_A), ("alpha_B", a_B), ("dT", dT)):
        if not (isinstance(v, (int, float)) and math.isfinite(v)):
            raise ValueError(f"{name} must be a finite number, got {v!r}")

    eps_A = R_A / (E_A * GPA_TO_MPA)
    eps_B = R_B / (E_B * GPA_TO_MPA)
    base = dict(a_A=a_A, a_B=a_B, dT=dT)

    # e_A,eff - e_B,eff does not depend on V: who breaks first is fixed
    diff = (eps_A - eps_B) + (a_A - a_B) * dT
    if math.isclose(diff, 0.0, abs_tol=1e-12 * max(eps_A, eps_B)):
        an = Analysis(R_A, E_A, R_B, E_B, eps_A, eps_B, True, None, None, **base)
        _thermal_warnings(an)
        return an

    w, s = ("A", "B") if diff < 0 else ("B", "A")
    p = {"A": (R_A, E_A, eps_A), "B": (R_B, E_B, eps_B)}
    R_w, E_w, eps_w = p[w]
    R_s, E_s, eps_s = p[s]
    sigma_s = E_s * GPA_TO_MPA * eps_w          # NOT R_ms

    an = Analysis(R_A, E_A, R_B, E_B, eps_A, eps_B, False, w, s, **base,
                  R_w=R_w, E_w=E_w, R_s=R_s, E_s=E_s, eps_w=eps_w, eps_s=eps_s,
                  sigma_s=sigma_s)

    if not an.thermal:
        # closed-form course equations
        an.V_min_w = (R_s - sigma_s) / (R_w + R_s - sigma_s)
        denom = R_w - sigma_s
        if R_w <= R_s or denom <= 0:
            an.V_crit_w, an.can_improve = None, False
        else:
            an.V_crit_w = (R_s - sigma_s) / denom
            an.can_improve = an.V_crit_w < 1.0
            if not an.can_improve:
                an.V_crit_w = None
    else:
        an.V_min_w, an.V_crit_w = solve_fractions(an)
        an.can_improve = an.V_crit_w is not None
    _thermal_warnings(an)
    return an


def _thermal_warnings(an: Analysis) -> None:
    if not an.thermal:
        return
    V = np.linspace(0, 1, 201)
    for ph, R in (("A", an.R_A), ("B", an.R_B)):
        bad = an.eps_eff(ph, V) <= 0
        if np.any(bad):
            an.warnings.append(
                f"Phase {ph} already cracks from the residual stress alone (no load) for "
                f"V_A in [{V[bad].min():.2f}, {V[bad].max():.2f}].")


@dataclass
class PointResult:
    V_A: float
    R_mc: float          # stress when first phase breaks (MPa)
    E1: float            # GPa, before first failure
    E2: float            # GPa, after first failure (V_s*E_s)
    drop_to: float       # MPa, load right after w breaks
    load_drop: float     # MPa, R_mc - drop_to
    sigma_k2: float      # V_s*R_ms (MPa)
    final_stress: float  # MPa, strength of the A+B material
    final_strain: float  # mechanical strain at final failure (-)
    spoils: Optional[bool]
    alpha_bar: float = 0.0   # 1/K
    res_A: float = 0.0       # MPa, residual stress in A
    res_B: float = 0.0       # MPa, residual stress in B
    eps_w_eff: float = math.nan  # mechanical strain at first failure
    eps_s_eff: float = math.nan  # mechanical strain at which s alone breaks
    strength_no_dT: float = math.nan  # same V_A, dT = 0


def at_fraction(an: Analysis, V_A: float) -> PointResult:
    if not (0.0 <= V_A <= 1.0):
        raise ValueError(f"V_A must be in [0, 1], got {V_A}")
    E1 = float(an.E1(V_A))
    ab = float(an.alpha_bar(V_A))
    rA, rB = (float(x) for x in an.residual(V_A))
    ref = analyse(an.R_A, an.E_A, an.R_B, an.E_B) if an.thermal else an
    no_dT = float(ref.strength(V_A))
    th = dict(alpha_bar=ab, res_A=rA, res_B=rB, strength_no_dT=no_dT)

    if an.simultaneous:
        R_mc = float(an.sigma_k1(V_A))
        e = float(an.eps_eff("A", V_A))
        return PointResult(V_A, R_mc, E1, 0.0, 0.0, R_mc, 0.0, R_mc, e, None,
                           eps_w_eff=e, eps_s_eff=e, **th)
    Vw = float(an.to_Vw(V_A))
    Vs = 1 - Vw
    R_mc = float(an.sigma_k1(V_A))
    e_w = float(an.eps_eff(an.w, V_A))
    e_s = float(an.eps_eff(an.s, V_A))
    a_s = an.a_A if an.s == "A" else an.a_B
    E2 = Vs * an.E_s
    # stress in s at the instant w breaks (includes its residual part)
    drop_to = Vs * an.E_s * GPA_TO_MPA * (max(e_w, 0.0) + (ab - a_s) * an.dT)
    k2 = float(an.sigma_k2(V_A))
    if k2 > R_mc:
        final, final_eps = k2, e_s
    else:
        final, final_eps = R_mc, e_w
    return PointResult(V_A, R_mc, E1, E2, drop_to, R_mc - drop_to, k2,
                       final, final_eps, an.spoils(V_A),
                       eps_w_eff=e_w, eps_s_eff=e_s, **th)


# --------------------------------------------------------------------------- #
# Text output
# --------------------------------------------------------------------------- #
def _pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.4f} ({100 * x:.2f} %)"


def summary(an: Analysis, V_A: Optional[float] = None) -> str:
    L = ["=== Two-phase material A + B (parallel / iso-strain) ===",
         f"A: R_mA = {an.R_A:g} MPa, E_A = {an.E_A:g} GPa -> eps_A* = {100 * an.eps_A:.4g} %",
         f"B: R_mB = {an.R_B:g} MPa, E_B = {an.E_B:g} GPa -> eps_B* = {100 * an.eps_B:.4g} %"]
    if an.thermal:
        L.append(f"Thermal: alpha_A = {an.a_A * 1e6:g}e-6/K, alpha_B = {an.a_B * 1e6:g}e-6/K, "
                 f"dT = {an.dT:g} K  (residual stresses included)")

    if an.simultaneous:
        same = "same failure strain" if not an.thermal else "same effective failure strain"
        stronger = "A" if an.R_A > an.R_B else "B" if an.R_B > an.R_A else None
        L += [f"Both phases have the {same}: they break together.",
              "Strength = rule of mixtures: R_mk = V_A*R_mA + (1 - V_A)*R_mB."
              if not an.thermal else "Strength = E1 * eps_eff (both break together).",
              "V_min and V_crit are not defined in this case."]
        if stronger:
            weaker = "B" if stronger == "A" else "A"
            L.append(f"Verdict: strength lies between R_mA and R_mB; adding {stronger} always "
                     f"improves it, adding {weaker} always lowers it.")
        else:
            L.append("Verdict: A and B are equally strong; the mix has the same strength.")
    else:
        L.append(f"Phase {an.w} breaks first (w = {an.w}, s = {an.s}).")
        if not an.thermal:
            L.append(f"sigma_s = E_{an.s} * eps_{an.w}* = {an.sigma_s:.4g} MPa")
        L.append(f"V_min  (as V_A) = {_pct(an.V_min_A)}")
        if an.can_improve:
            L.append(f"V_crit (as V_A) = {_pct(an.V_crit_A)}")
            if an.thermal:
                ref = analyse(an.R_A, an.E_A, an.R_B, an.E_B)
                if ref.w == an.w and ref.V_crit_A is not None:
                    L.append(f"   (without dT: V_crit = {ref.V_crit_A:.4f}, "
                             f"shift {an.V_crit_A - ref.V_crit_A:+.4f})")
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
    for wmsg in an.warnings:
        L.append(f"WARNING: {wmsg}")

    if V_A is not None:
        r = at_fraction(an, V_A)
        L += ["", f"--- At V_A = {V_A:g} ---"]
        if an.thermal:
            L += [f"Residual stress after dT: sigma_A = {r.res_A:+.4g} MPa, "
                  f"sigma_B = {r.res_B:+.4g} MPa  (alpha_bar = {r.alpha_bar * 1e6:.4g}e-6/K)"]
        L += [f"E1 (before first failure) = {r.E1:.4g} GPa",
              f"R_mc (first phase breaks)  = {r.R_mc:.4g} MPa"]
        if not an.simultaneous:
            L += [f"E2 (after {an.w} breaks)    = {r.E2:.4g} GPa",
                  f"Load drop at eps_{an.w} = {100 * r.eps_w_eff:.4g} %: "
                  f"{r.R_mc:.4g} -> {r.drop_to:.4g} MPa (drop {r.load_drop:.4g} MPa)",
                  f"sigma_k2 = V_s*R_ms        = {r.sigma_k2:.4g} MPa"]
        L.append(f"Final failure stress       = {r.final_stress:.4g} MPa "
                 f"(at eps = {100 * r.final_strain:.4g} %)")
        if an.thermal:
            ch = r.final_stress - r.strength_no_dT
            L.append(f"Without dT the strength would be {r.strength_no_dT:.4g} MPa "
                     f"({ch:+.4g} MPa, {100 * ch / r.strength_no_dT:+.1f} %)")
        if r.spoils is True:
            L.append(f"This V_A SPOILS the material (weaker than {an.s} alone).")
        elif r.spoils is False:
            L.append(f"This V_A IMPROVES the material (stronger than {an.s} alone).")
    return "\n".join(L)
