"""Failure criteria for a UD ply in plane stress: Maximum stress and Tsai-Wu.

Stresses are in the material axes {s1, s2, t12} (MPa).

Failure index FI: the criterion value at the applied stress
(Max stress: largest stress/strength ratio; Tsai-Wu: the polynomial value).
FI >= 1 -> failed.
Safety factor SF: the factor by which the whole applied stress can be scaled
until the criterion is reached (SF < 1 -> fails under the applied load).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .materials import PlyMaterial


@dataclass
class CriterionResult:
    name: str
    FI: float                 # failure index at the applied stress
    SF: float                 # safety factor on the applied stress
    mode: str                 # governing failure mode
    ratios: Optional[dict] = None   # per-component ratios (max stress)
    s12_failure: Optional[np.ndarray] = None  # stress at failure = SF * applied (MPa)

    @property
    def failed(self) -> bool:
        return self.FI >= 1.0 - 1e-12


# ---- normalised stresses ---------------------------------------------------- #
def normalise(s12, m: PlyMaterial) -> np.ndarray:
    """(s1/X, s2/Y, t12/S) with X = Xt or Xc and Y = Yt or Yc by sign; sign kept.
    The Max-stress envelope becomes the cube [-1, 1]^3. Works on arrays."""
    s1, s2, t = (np.asarray(v, dtype=float) for v in s12)
    return np.array([np.where(s1 >= 0, s1 / m.Xt, s1 / m.Xc),
                     np.where(s2 >= 0, s2 / m.Yt, s2 / m.Yc),
                     t / m.S])


def denormalise(n12, m: PlyMaterial) -> np.ndarray:
    """Inverse of `normalise`."""
    n1, n2, nt = (np.asarray(v, dtype=float) for v in n12)
    return np.array([np.where(n1 >= 0, n1 * m.Xt, n1 * m.Xc),
                     np.where(n2 >= 0, n2 * m.Yt, n2 * m.Yc),
                     nt * m.S])


# ---- Maximum stress ------------------------------------------------------- #
def _component_ratios(m: PlyMaterial, s) -> dict:
    s1, s2, t = s
    return {
        "fibre tension" if s1 >= 0 else "fibre compression": s1 / m.Xt if s1 >= 0 else -s1 / m.Xc,
        "matrix tension" if s2 >= 0 else "matrix compression": s2 / m.Yt if s2 >= 0 else -s2 / m.Yc,
        "in-plane shear": abs(t) / m.S,
    }


def max_stress(m: PlyMaterial, s12) -> CriterionResult:
    s = np.asarray(s12, float)
    ratios = _component_ratios(m, s)
    FI = max(ratios.values())
    mode = max(ratios, key=ratios.get)
    SF = math.inf if FI == 0 else 1.0 / FI
    s_fail = SF * s if math.isfinite(SF) else None
    return CriterionResult("Max stress", FI, SF, mode, ratios, s_fail)


# ---- Tsai-Wu ---------------------------------------------------------------- #
@dataclass(frozen=True)
class TsaiWuCoeffs:
    F1: float
    F2: float
    F11: float
    F22: float
    F66: float
    F12: float

    def linear(self, s):
        return self.F1 * s[0] + self.F2 * s[1]

    def quadratic(self, s):
        return (self.F11 * s[0] ** 2 + self.F22 * s[1] ** 2 + self.F66 * s[2] ** 2
                + 2 * self.F12 * s[0] * s[1])

    def value(self, s):
        return self.linear(s) + self.quadratic(s)


def tsai_wu_coeffs(m: PlyMaterial, f12_star: float = -0.5) -> TsaiWuCoeffs:
    if not -1.0 < f12_star < 1.0:
        raise ValueError("F12* must be in (-1, 1) for a closed (elliptic) envelope")
    F11 = 1 / (m.Xt * m.Xc)
    F22 = 1 / (m.Yt * m.Yc)
    return TsaiWuCoeffs(1 / m.Xt - 1 / m.Xc, 1 / m.Yt - 1 / m.Yc, F11, F22,
                        1 / m.S ** 2, f12_star * math.sqrt(F11 * F22))


def tsai_wu(m: PlyMaterial, s12, f12_star: float = -0.5) -> CriterionResult:
    F = tsai_wu_coeffs(m, f12_star)
    s = np.asarray(s12, float)
    FI = F.value(s)
    # F(SF * s) = 1  ->  a SF^2 + b SF - 1 = 0
    a, b = F.quadratic(s), F.linear(s)
    if a == 0 and b <= 0:
        SF = math.inf
    elif a == 0:
        SF = 1.0 / b
    else:
        SF = (-b + math.sqrt(b * b + 4 * a)) / (2 * a)
    s_fail = SF * s if math.isfinite(SF) else None
    # name the mode by the largest stress/strength ratio at the failure point
    r = _component_ratios(m, s_fail if s_fail is not None else s)
    return CriterionResult("Tsai-Wu", FI, SF, max(r, key=r.get), None, s_fail)


def check_all(m: PlyMaterial, s12, f12_star: float = -0.5):
    return [max_stress(m, s12), tsai_wu(m, s12, f12_star)]
