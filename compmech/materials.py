"""Unidirectional ply materials (plane stress, 4 elastic constants).

Units: moduli in GPa, strengths in MPa (Xc and Yc are positive magnitudes),
CTE in 1/K. Library values are typical textbook data - check them against the
values used in your course before relying on the numbers.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields, replace
from typing import Dict


@dataclass(frozen=True)
class PlyMaterial:
    name: str
    E1: float      # GPa, fibre direction
    E2: float      # GPa, transverse
    G12: float     # GPa, in-plane shear
    nu12: float    # major Poisson's ratio
    Xt: float      # MPa, tensile strength along fibres
    Xc: float      # MPa, compressive strength along fibres (magnitude)
    Yt: float      # MPa, transverse tensile strength
    Yc: float      # MPa, transverse compressive strength (magnitude)
    S: float       # MPa, in-plane shear strength
    a1: float = 0.0   # 1/K, CTE along fibres
    a2: float = 0.0   # 1/K, CTE transverse
    source: str = "user input"

    @property
    def nu21(self) -> float:
        return self.nu12 * self.E2 / self.E1

    def validate(self) -> "PlyMaterial":
        for f in ("E1", "E2", "G12", "Xt", "Xc", "Yt", "Yc", "S"):
            v = getattr(self, f)
            if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
                raise ValueError(f"{f} must be a positive finite number, got {v!r}")
        if not (0 <= self.nu12 < math.sqrt(self.E1 / self.E2)):
            raise ValueError("nu12 must satisfy 0 <= nu12 < sqrt(E1/E2) (positive-definite stiffness)")
        for f in ("a1", "a2"):
            if not math.isfinite(getattr(self, f)):
                raise ValueError(f"{f} must be finite")
        return self

    def with_overrides(self, **kw) -> "PlyMaterial":
        kw = {k: v for k, v in kw.items() if v is not None}
        if kw:
            kw.setdefault("source", f"{self.source} (modified)")
        return replace(self, **kw).validate()


_TH = "Tsai & Hahn, Introduction to Composite Materials (1980)"
_DI = "Daniel & Ishai, Engineering Mechanics of Composite Materials"
LIBRARY: Dict[str, PlyMaterial] = {
    m.name: m.validate() for m in (
        PlyMaterial("T300/5208", 181.0, 10.3, 7.17, 0.28, 1500, 1500, 40, 246, 68,
                    0.02e-6, 22.5e-6, f"carbon/epoxy - {_TH}"),
        PlyMaterial("AS4/3501-6", 142.0, 10.3, 7.2, 0.27, 2280, 1440, 57, 228, 71,
                    -0.9e-6, 27.0e-6, f"carbon/epoxy - {_DI}"),
        PlyMaterial("E-glass/epoxy", 38.6, 8.27, 4.14, 0.26, 1062, 610, 31, 118, 72,
                    8.6e-6, 22.1e-6, f"Scotchply 1002 - {_TH}"),
        PlyMaterial("Kevlar49/epoxy", 76.0, 5.5, 2.3, 0.34, 1400, 235, 12, 53, 34,
                    -4.0e-6, 79.0e-6, f"aramid/epoxy - {_TH}"),
    )
}


def get_material(name: str) -> PlyMaterial:
    key = {k.lower(): k for k in LIBRARY}.get(name.lower())
    if key is None:
        raise ValueError(f"unknown material {name!r}; choose from {', '.join(LIBRARY)}")
    return LIBRARY[key]


def load_json(path: str) -> PlyMaterial:
    """JSON keys = PlyMaterial fields; a1/a2 given in 1e-6/K."""
    with open(path) as f:
        d = json.load(f)
    allowed = {f.name for f in fields(PlyMaterial)}
    unknown = set(d) - allowed
    if unknown:
        raise ValueError(f"unknown keys in {path}: {sorted(unknown)}")
    for k in ("a1", "a2"):
        if k in d:
            d[k] = d[k] * 1e-6
    d.setdefault("name", path)
    d.setdefault("source", path)
    return PlyMaterial(**d).validate()


def to_dict(m: PlyMaterial) -> dict:
    return asdict(m)
