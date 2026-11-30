"""Micromechanics: unidirectional ply constants from fibre + matrix.

E1, nu12 : rule of mixtures
E2, G12  : Halpin-Tsai (xi = 2 for E2, xi = 1 for G12)
a1, a2   : Schapery
Xt       : the two-phase iso-strain model of `twophase` (fibre = A, matrix = B)

Xc, Yt, Yc and S depend on fibre buckling, interface and defects and cannot
be predicted reliably from these simple models - they must be supplied.
Units: GPa, MPa, 1/K.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .materials import PlyMaterial
from .twophase import analyse


@dataclass(frozen=True)
class Fibre:
    E1: float                 # GPa, axial
    nu12: float
    a1: float                 # 1/K, axial
    R: Optional[float] = None  # MPa, tensile strength (for Xt)
    E2: Optional[float] = None   # GPa, transverse (default = E1, isotropic)
    G12: Optional[float] = None  # GPa (default E1 / 2(1+nu))
    a2: Optional[float] = None   # 1/K (default = a1)

    @property
    def E2_(self):
        return self.E1 if self.E2 is None else self.E2

    @property
    def G12_(self):
        return self.E1 / (2 * (1 + self.nu12)) if self.G12 is None else self.G12

    @property
    def a2_(self):
        return self.a1 if self.a2 is None else self.a2


@dataclass(frozen=True)
class Matrix:
    E: float          # GPa
    nu: float
    a: float          # 1/K
    R: Optional[float] = None  # MPa, tensile strength (for Xt)

    @property
    def G(self):
        return self.E / (2 * (1 + self.nu))


def halpin_tsai(Mf: float, Mm: float, Vf: float, xi: float) -> float:
    eta = (Mf / Mm - 1) / (Mf / Mm + xi)
    return Mm * (1 + xi * eta * Vf) / (1 - eta * Vf)


def ply_from_constituents(f: Fibre, m: Matrix, Vf: float, *, Xc: float, Yt: float,
                          Yc: float, S: float, Xt: Optional[float] = None,
                          name: str = "micromechanics ply") -> PlyMaterial:
    if not 0.0 <= Vf <= 1.0:
        raise ValueError(f"Vf must be in [0, 1], got {Vf}")
    Vm = 1 - Vf
    E1 = Vf * f.E1 + Vm * m.E
    nu12 = Vf * f.nu12 + Vm * m.nu
    E2 = halpin_tsai(f.E2_, m.E, Vf, 2.0)
    G12 = halpin_tsai(f.G12_, m.G, Vf, 1.0)
    a1 = (f.E1 * f.a1 * Vf + m.E * m.a * Vm) / E1
    a2 = (1 + f.nu12) * f.a2_ * Vf + (1 + m.nu) * m.a * Vm - a1 * nu12
    if Xt is None:
        if f.R is None or m.R is None:
            raise ValueError("Xt not given: supply fibre and matrix strengths to estimate it")
        Xt = float(analyse(f.R, f.E1, m.R, m.E).strength(Vf))
        src = f"micromechanics, Vf = {Vf:g} (Xt from two-phase iso-strain model)"
    else:
        src = f"micromechanics, Vf = {Vf:g}"
    return PlyMaterial(name, E1, E2, G12, nu12, Xt, Xc, Yt, Yc, S, a1, a2, src).validate()
