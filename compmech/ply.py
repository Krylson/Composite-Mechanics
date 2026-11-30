"""Single unidirectional ply in plane stress (thin-walled plate).

Plane stress: sigma_3 = tau_13 = tau_23 = 0, so the ply is described by
E1, E2, G12, nu12. Applied in-plane loads sigma_x, sigma_y, tau_xy (or running
loads N/t) are rotated into the material axes 1-2 by the ply angle theta
(angle from x to the fibre direction, counter-clockwise positive).

Units: stresses MPa, moduli GPa (matrices are returned in GPa), strains
dimensionless, angles in degrees, thickness in mm, N in N/mm.

Engineering shear strain gamma is used throughout; the Reuter matrix R
converts between tensor and engineering shear strain.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .materials import PlyMaterial

GPA = 1000.0
R_REUTER = np.diag([1.0, 1.0, 2.0])


def compliance(m: PlyMaterial) -> np.ndarray:
    """S (1/GPa): {e1, e2, g12} = S {s1, s2, t12}."""
    return np.array([[1 / m.E1, -m.nu12 / m.E1, 0.0],
                     [-m.nu12 / m.E1, 1 / m.E2, 0.0],
                     [0.0, 0.0, 1 / m.G12]])


def stiffness(m: PlyMaterial) -> np.ndarray:
    """Reduced stiffness Q (GPa) in the material axes."""
    d = 1 - m.nu12 * m.nu21
    return np.array([[m.E1 / d, m.nu12 * m.E2 / d, 0.0],
                     [m.nu12 * m.E2 / d, m.E2 / d, 0.0],
                     [0.0, 0.0, m.G12]])


def T_matrix(theta_deg: float) -> np.ndarray:
    """Stress transformation x-y -> 1-2: {s1, s2, t12} = T {sx, sy, txy}."""
    t = np.radians(theta_deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c * c, s * s, 2 * c * s],
                     [s * s, c * c, -2 * c * s],
                     [-c * s, c * s, c * c - s * s]])


def to_material(sxy, theta_deg: float) -> np.ndarray:
    return T_matrix(theta_deg) @ np.asarray(sxy, dtype=float)


def to_global(s12, theta_deg: float) -> np.ndarray:
    return np.linalg.solve(T_matrix(theta_deg), np.asarray(s12, dtype=float))


def Qbar(m: PlyMaterial, theta_deg: float) -> np.ndarray:
    """Transformed reduced stiffness (GPa) in x-y axes."""
    T = T_matrix(theta_deg)
    return np.linalg.inv(T) @ stiffness(m) @ R_REUTER @ T @ np.linalg.inv(R_REUTER)


def stresses_from_running_loads(Nx: float, Ny: float, Nxy: float, t_mm: float) -> np.ndarray:
    """Thin-walled plate: sigma = N / t (N/mm / mm = MPa)."""
    if t_mm <= 0:
        raise ValueError("thickness t must be > 0")
    return np.array([Nx, Ny, Nxy], dtype=float) / t_mm


@dataclass
class PlyState:
    material: PlyMaterial
    theta: float
    t: float                    # mm
    s_xy: np.ndarray            # applied stress, x-y (MPa)
    s12: np.ndarray             # stress in material axes (MPa)
    e12: np.ndarray             # strain in material axes (-)


def analyse_ply(m: PlyMaterial, s_xy, theta: float = 0.0, t: float = 0.5) -> PlyState:
    m.validate()
    if t <= 0:
        raise ValueError("thickness t must be > 0")
    s_xy = np.asarray(s_xy, dtype=float)
    s12 = to_material(s_xy, theta) + 0.0   # +0.0 avoids printing -0
    e12 = (compliance(m) / GPA) @ s12
    return PlyState(m, theta, t, s_xy, s12, e12)
