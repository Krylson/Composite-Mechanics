import math

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from compmech.twophase import analyse, at_fraction, summary
from vcrit import main


# ---- reference case from the course ------------------------------------- #
@pytest.fixture
def ref():
    return analyse(R_A=400, E_A=40, R_B=300, E_B=10)


def test_reference_global(ref):
    assert ref.eps_A == pytest.approx(0.01)
    assert ref.eps_B == pytest.approx(0.03)
    assert ref.w == "A" and ref.s == "B"
    assert ref.sigma_s == pytest.approx(100)
    assert ref.V_min_A == pytest.approx(1 / 3)
    assert ref.V_crit_A == pytest.approx(2 / 3)
    assert ref.can_improve


def test_reference_at_VA_02(ref):
    r = at_fraction(ref, 0.2)
    assert r.E1 == pytest.approx(16)
    assert r.R_mc == pytest.approx(160)
    assert r.drop_to == pytest.approx(80)
    assert r.E2 == pytest.approx(8)
    assert r.final_stress == pytest.approx(240)
    assert r.final_strain == pytest.approx(0.03)
    assert r.spoils is True


def test_envelope_lines_cross_at_vmin(ref):
    v = ref.V_min_A
    assert ref.sigma_k1(v) == pytest.approx(ref.sigma_k2(v))


def test_strength_equals_matrix_at_vcrit(ref):
    assert ref.strength(ref.V_crit_A) == pytest.approx(ref.R_s)
    assert at_fraction(ref, 0.8).spoils is False
    assert ref.strength(0.8) > ref.R_s


def test_swapped_phases_mirror(ref):
    """Same materials with labels swapped: B breaks first, V_A is mirrored."""
    an = analyse(R_A=300, E_A=10, R_B=400, E_B=40)
    assert an.w == "B"
    assert an.V_min_A == pytest.approx(1 - 1 / 3)
    assert an.V_crit_A == pytest.approx(1 - 2 / 3)
    r = at_fraction(an, 0.8)   # V_B = 0.2
    assert r.R_mc == pytest.approx(160)
    assert r.final_stress == pytest.approx(240)
    assert r.spoils is True
    assert np.allclose(an.strength(np.linspace(0, 1, 11)),
                       ref.strength(1 - np.linspace(0, 1, 11)))


# ---- edge case: R_mw <= R_ms --------------------------------------------- #
def test_weaker_reinforcement_never_improves():
    # A: eps = 200/40000 = 0.5 %, breaks first, but R_mA (200) < R_mB (300)
    an = analyse(R_A=200, E_A=40, R_B=300, E_B=10)
    assert an.w == "A"
    assert not an.can_improve
    assert an.V_crit_A is None
    V = np.linspace(0, 1, 101)
    assert np.all(an.strength(V) <= an.R_s + 1e-9)
    assert at_fraction(an, 0.5).spoils is True
    assert "NEVER" in summary(an, 0.5)


# ---- edge case: equal failure strains ------------------------------------ #
def test_equal_failure_strains_rule_of_mixtures():
    an = analyse(R_A=400, E_A=40, R_B=100, E_B=10)  # both eps* = 1 %
    assert an.simultaneous
    assert an.w is None
    assert an.V_min_A is None and an.V_crit_A is None
    assert float(an.strength(0.3)) == pytest.approx(0.3 * 400 + 0.7 * 100)
    r = at_fraction(an, 0.3)
    assert r.final_stress == pytest.approx(190)
    assert r.E1 == pytest.approx(0.3 * 40 + 0.7 * 10)
    assert "same failure strain" in summary(an, 0.3)


# ---- input validation ----------------------------------------------------- #
@pytest.mark.parametrize("args", [(0, 40, 300, 10), (400, -1, 300, 10),
                                  (400, 40, math.nan, 10), (400, 40, 300, 0)])
def test_invalid_inputs(args):
    with pytest.raises(ValueError):
        analyse(*args)


def test_invalid_VA(ref):
    with pytest.raises(ValueError):
        at_fraction(ref, 1.5)


# ---- CLI smoke test -------------------------------------------------------- #
@pytest.mark.parametrize("args", [
    ["--RA", "400", "--EA", "40", "--RB", "300", "--EB", "10", "--VA", "0.2"],
    ["--RA", "400", "--EA", "40", "--RB", "300", "--EB", "10", "--VA", "0.5"],
    ["--RA", "200", "--EA", "40", "--RB", "300", "--EB", "10"],
    ["--RA", "400", "--EA", "40", "--RB", "100", "--EB", "10"],
    ["--RA", "300", "--EA", "10", "--RB", "400", "--EB", "40", "--VA", "0"],
])
def test_cli_saves_pngs(tmp_path, capsys, args):
    prefix = str(tmp_path / "out")
    assert main(args + ["--save", "--no-show", "--prefix", prefix]) == 0
    for name in ("all", "constituents", "stress_strain", "strength_vs_VA"):
        assert (tmp_path / f"out_{name}.png").stat().st_size > 0
    assert "eps_A*" in capsys.readouterr().out


# ---- moved from the former thermal test module (non-thermal parts) -------- #
def test_simultaneous_verdict_line():
    s = summary(analyse(400, 40, 100, 10), 0.3)
    assert "adding A always improves" in s


def test_cli_svg_output(tmp_path):
    prefix = str(tmp_path / "v")
    assert main(["--RA", "400", "--EA", "40", "--RB", "300", "--EB", "10", "--save",
                 "--no-show", "--prefix", prefix, "--format", "svg"]) == 0
    assert (tmp_path / "v_all.svg").stat().st_size > 0


def test_cli_rejects_thermal_flags():
    with pytest.raises(SystemExit):
        main(["--RA", "400", "--EA", "40", "--RB", "300", "--EB", "10", "--dT", "-100",
              "--no-show"])
