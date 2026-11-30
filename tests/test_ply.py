import json

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from compmech.materials import LIBRARY, PlyMaterial, get_material, load_json
from compmech.micromech import Fibre, Matrix, halpin_tsai, ply_from_constituents
from compmech.ply import (Qbar, T_matrix, analyse_ply, compliance, stiffness,
                          stresses_from_running_loads, thermal_stress, to_global,
                          to_material)
from plycheck import main as plycheck_main

T300 = get_material("T300/5208")


# ---- stiffness / compliance ----------------------------------------------- #
def test_T300_Q_matrix_textbook_values():
    Q = stiffness(T300)
    assert Q[0, 0] == pytest.approx(181.8, abs=0.1)
    assert Q[1, 1] == pytest.approx(10.35, abs=0.01)
    assert Q[0, 1] == pytest.approx(2.897, abs=0.005)
    assert Q[2, 2] == pytest.approx(7.17)


def test_Q_is_inverse_of_S():
    assert np.allclose(stiffness(T300) @ compliance(T300), np.eye(3))


def test_Qbar_at_zero_and_90():
    assert np.allclose(Qbar(T300, 0), stiffness(T300))
    Q90 = Qbar(T300, 90)
    assert Q90[0, 0] == pytest.approx(stiffness(T300)[1, 1])
    assert Q90[1, 1] == pytest.approx(stiffness(T300)[0, 0])


# ---- transformation --------------------------------------------------------- #
def test_theta_zero_is_identity():
    assert np.allclose(T_matrix(0), np.eye(3))


def test_45_deg_under_sigma_x():
    s = to_material([100, 0, 0], 45)
    assert s == pytest.approx([50, 50, -50])


def test_transform_round_trip():
    s = np.array([120.0, -30.0, 45.0])
    assert np.allclose(to_global(to_material(s, 30), 30), s)


def test_running_loads_thin_plate():
    assert stresses_from_running_loads(100, 10, 5, 0.5) == pytest.approx([200, 20, 10])
    with pytest.raises(ValueError):
        stresses_from_running_loads(1, 0, 0, 0)


# ---- thermal ------------------------------------------------------------------ #
def test_free_ply_has_no_thermal_stress():
    assert np.allclose(thermal_stress(T300, -150, constrained=False), 0)


def test_constrained_ply_thermal_stress():
    s = thermal_stress(T300, -150, constrained=True)
    Q = stiffness(T300) * 1000
    expected = -Q @ np.array([T300.a1, T300.a2, 0]) * -150
    assert np.allclose(s, expected)
    assert s[1] == pytest.approx(34.9, abs=0.1)   # transverse tension on cool-down


def test_free_thermal_strain_reported():
    st = analyse_ply(T300, [0, 0, 0], dT=-100)
    assert st.e12_free_th[:2] == pytest.approx([T300.a1 * -100, T300.a2 * -100])


# ---- materials ---------------------------------------------------------------- #
def test_library_and_lookup_case_insensitive():
    assert get_material("t300/5208") is LIBRARY["T300/5208"]
    with pytest.raises(ValueError):
        get_material("unobtainium")


def test_invalid_material_rejected():
    with pytest.raises(ValueError):
        PlyMaterial("bad", 100, 10, 5, 0.3, 1000, 1000, 40, 200, -1).validate()
    with pytest.raises(ValueError):
        PlyMaterial("bad", 100, 10, 5, 5.0, 1000, 1000, 40, 200, 60).validate()  # nu12 too big


def test_load_json(tmp_path):
    p = tmp_path / "m.json"
    p.write_text(json.dumps(dict(name="X", E1=100, E2=8, G12=4, nu12=0.3, Xt=1000, Xc=800,
                                 Yt=30, Yc=150, S=60, a1=0.5, a2=30)))
    m = load_json(str(p))
    assert m.a2 == pytest.approx(30e-6)


# ---- micromechanics --------------------------------------------------------- #
F = Fibre(E1=230, nu12=0.2, a1=-0.5e-6, R=3500, E2=15, G12=15, a2=10e-6)
M = Matrix(E=3.5, nu=0.35, a=55e-6, R=70)
STR = dict(Xc=1200, Yt=40, Yc=200, S=70)


def test_micromech_limits():
    pf = ply_from_constituents(Fibre(230, 0.2, -0.5e-6, 3500), M, 1.0, **STR)
    assert pf.E1 == pytest.approx(230) and pf.E2 == pytest.approx(230)
    assert pf.a1 == pytest.approx(-0.5e-6) and pf.a2 == pytest.approx(-0.5e-6)
    pm = ply_from_constituents(F, M, 0.0, **STR)
    assert pm.E1 == pytest.approx(3.5) and pm.E2 == pytest.approx(3.5)
    assert pm.G12 == pytest.approx(M.G)
    assert pm.a1 == pytest.approx(55e-6) and pm.a2 == pytest.approx(55e-6)


def test_micromech_typical_cf_epoxy():
    p = ply_from_constituents(F, M, 0.6, **STR)
    assert p.E1 == pytest.approx(0.6 * 230 + 0.4 * 3.5)
    assert 7 < p.E2 < 11        # Halpin-Tsai, typical carbon/epoxy
    assert -0.5e-6 < p.a1 < 0.5e-6
    assert 25e-6 < p.a2 < 40e-6
    # Xt from the two-phase model: fibre breaks first, R_mc = E1 * eps_f*
    assert p.Xt == pytest.approx(p.E1 * 1000 * 3500 / 230000, rel=1e-9)


def test_halpin_tsai_bounds():
    v = halpin_tsai(100, 4, 0.5, 2)
    assert 1 / (0.5 / 100 + 0.5 / 4) < v < 0.5 * 100 + 0.5 * 4


# ---- CLI ------------------------------------------------------------------------ #
def test_plycheck_cli(tmp_path, capsys):
    prefix = str(tmp_path / "p")
    assert plycheck_main(["--material", "T300/5208", "--t", "0.5", "--Nx", "300", "--Ny", "5",
                          "--Nxy", "10", "--dT", "-150", "--constrained", "--theta", "10",
                          "--save", "--no-show", "--prefix", prefix]) == 0
    out = capsys.readouterr().out
    assert "Tsai-Wu" in out and "Max stress" in out and "(from N/t)" in out
    for n in ("all", "sigma1_sigma2", "sigma2_tau12", "sf_vs_angle"):
        assert (tmp_path / f"p_{n}.png").stat().st_size > 0


def test_plycheck_rejects_mixed_loads():
    with pytest.raises(SystemExit):
        plycheck_main(["--material", "T300/5208", "--sx", "1", "--Nx", "1", "--no-show"])


def test_plycheck_micromech_cli(capsys):
    assert plycheck_main(["--micromech", "--Vf", "0.6", "--Ef1", "230", "--Ef2", "15",
                          "--Gf12", "15", "--nuf", "0.2", "--af1", "-0.5", "--af2", "10",
                          "--Rf", "3500", "--Em", "3.5", "--num", "0.35", "--am", "55",
                          "--Rm", "70", "--Xc", "1200", "--Yt", "40", "--Yc", "200",
                          "--S", "70", "--sx", "500", "--no-show"]) == 0
    assert "micromechanics" in capsys.readouterr().out
