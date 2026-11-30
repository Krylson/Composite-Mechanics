"""Failure criteria for a UD ply in plane stress: Maximum stress and Tsai-Wu.

Stresses are in the material axes {s1, s2, t12} (MPa). The thermal stress is
treated as a fixed (dead) part of the state; the safety factor SF scales only
the MECHANICAL load:  sigma = sigma_th + SF * sigma_mech  reaches failure.
SF < 1 means the ply fails under the applied load; SF = 0 means the thermal
stress alone already fails it.

Failure index FI: the criterion value at the actual total stress
(Max stress: largest stress/strength ratio; Tsai-Wu: the polynomial value).
FI >= 1 -> failed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .materials import PlyMaterial

MODES = ("fibre tension", "fibre compression", "matrix tension",
         "matrix compression", "in-plane shear")


@dataclass
class CriterionResult:
    name: str
    FI: float                 # failure index at the applied total stress
    SF: float                 # safety factor on the mechanical load
    mode: str                 # governing failure mode
    ratios: Optional[dict] = None   # per-component ratios (max stress)
    s12_failure: Optional[np.ndarray] = None  # stress at failure (MPa)

    @property
    def failed(self) -> bool:
        return self.FI >= 1.0 - 1e-12


# ---- Maximum stress ------------------------------------------------------- #
def _component_ratios(m: PlyMaterial, s) -> dict:
    s1, s2, t = s
    return {
        "fibre tension" if s1 >= 0 else "fibre compression": s1 / m.Xt if s1 >= 0 else -s1 / m.Xc,
        "matrix tension" if s2 >= 0 else "matrix compression": s2 / m.Yt if s2 >= 0 else -s2 / m.Yc,
        "in-plane shear": abs(t) / m.S,
    }


def max_stress(m: PlyMaterial, s12_mech, s12_th=(0.0, 0.0, 0.0)) -> CriterionResult:
    sm = np.asarray(s12_mech, float)
    st = np.asarray(s12_th, float)
    ratios = _component_ratios(m, st + sm)
    FI = max(ratios.values())

    # SF: smallest load factor at which any component reaches its limit
    limits = [((m.Xt, -m.Xc), ("fibre tension", "fibre compression")),
              ((m.Yt, -m.Yc), ("matrix tension", "matrix compression"))]
    th_ratios = _component_ratios(m, st)
    if max(th_ratios.values()) >= 1.0:
        mode = max(th_ratios, key=th_ratios.get)
        return CriterionResult("Max stress", FI, 0.0, mode + " (thermal alone)", ratios, st)
    best, mode = math.inf, max(ratios, key=ratios.get)
    for i, ((lt, lc), (nt, nc)) in enumerate(limits):
        if sm[i] > 0:
            lam, name = (lt - st[i]) / sm[i], nt
        elif sm[i] < 0:
            lam, name = (lc - st[i]) / sm[i], nc
        else:
            continue
        if lam < best:
            best, mode = lam, name
    if sm[2] != 0:
        lam = (math.copysign(m.S, sm[2]) - st[2]) / sm[2]
        if lam < best:
            best, mode = lam, "in-plane shear"
    s_fail = st + best * sm if math.isfinite(best) else None
    return CriterionResult("Max stress", FI, best, mode, ratios, s_fail)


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

    def bilinear(self, a, b):
        """Symmetric quadratic form B(a, b); B(s, s) is the quadratic part."""
        return (self.F11 * a[0] * b[0] + self.F22 * a[1] * b[1] + self.F66 * a[2] * b[2]
                + self.F12 * (a[0] * b[1] + a[1] * b[0]))

    def value(self, s):
        return self.linear(s) + self.bilinear(s, s)


def tsai_wu_coeffs(m: PlyMaterial, f12_star: float = -0.5) -> TsaiWuCoeffs:
    if not -1.0 < f12_star < 1.0:
        raise ValueError("F12* must be in (-1, 1) for a closed (elliptic) envelope")
    F11 = 1 / (m.Xt * m.Xc)
    F22 = 1 / (m.Yt * m.Yc)
    return TsaiWuCoeffs(1 / m.Xt - 1 / m.Xc, 1 / m.Yt - 1 / m.Yc, F11, F22,
                        1 / m.S ** 2, f12_star * math.sqrt(F11 * F22))


def tsai_wu(m: PlyMaterial, s12_mech, s12_th=(0.0, 0.0, 0.0),
            f12_star: float = -0.5) -> CriterionResult:
    F = tsai_wu_coeffs(m, f12_star)
    sm = np.asarray(s12_mech, float)
    st = np.asarray(s12_th, float)
    FI = F.value(st + sm)

    # F(st + L sm) = 1  ->  a L^2 + b L + c = 0
    a = F.bilinear(sm, sm)
    b = F.linear(sm) + 2 * F.bilinear(st, sm)
    c = F.value(st) - 1.0
    if c >= 0:
        SF = 0.0
    elif a == 0 and b == 0:
        SF = math.inf
    elif a == 0:
        SF = -c / b if b > 0 else math.inf
    else:
        SF = (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)   # c < 0 -> real, positive
    s_fail = st + SF * sm if math.isfinite(SF) else None
    # name the mode by the largest stress/strength ratio at the failure point
    probe = s_fail if s_fail is not None else st + sm
    r = _component_ratios(m, probe)
    mode = max(r, key=r.get)
    if SF == 0.0:
        mode += " (thermal alone)"
    return CriterionResult("Tsai-Wu", FI, SF, mode, None, s_fail)


def check_all(m: PlyMaterial, s12_mech, s12_th=(0.0, 0.0, 0.0), f12_star: float = -0.5):
    return [max_stress(m, s12_mech, s12_th), tsai_wu(m, s12_mech, s12_th, f12_star)]
