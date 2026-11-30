import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from compmech.twophase import analyse, at_fraction, solve_fractions, summary
from vcrit import main


def test_dT_zero_reproduces_reference():
    an = analyse(400, 40, 300, 10, a_A=1e-6, a_B=50e-6, dT=0.0)
    assert not an.thermal
    assert an.V_min_A == pytest.approx(1 / 3)
    assert an.V_crit_A == pytest.approx(2 / 3)
    assert at_fraction(an, 0.2).final_stress == pytest.approx(240)


def test_numeric_solver_matches_closed_form():
    an = analyse(400, 40, 300, 10)
    V_min, V_crit = solve_fractions(an)
    assert V_min == pytest.approx(1 / 3, abs=1e-9)
    assert V_crit == pytest.approx(2 / 3, abs=1e-9)


def test_hand_case_residual_stresses():
    # E_A 40 GPa, a_A 0; E_B 10 GPa, a_B 20e-6; V_A 0.5; dT -100 K
    an = analyse(400, 40, 300, 10, a_A=0.0, a_B=20e-6, dT=-100)
    assert float(an.alpha_bar(0.5)) == pytest.approx(4e-6)
    sA, sB = (float(x) for x in an.residual(0.5))
    assert sA == pytest.approx(-16)
    assert sB == pytest.approx(+16)


@pytest.mark.parametrize("VA", [0.05, 0.3, 0.5, 0.9])
def test_residual_self_equilibrium(VA):
    an = analyse(3500, 230, 70, 3, a_A=-0.5e-6, a_B=55e-6, dT=-120)
    sA, sB = an.residual(VA)
    assert VA * sA + (1 - VA) * sB == pytest.approx(0, abs=1e-9)


def test_residual_shifts_first_failure_and_strength():
    # A is compressed, B (matrix) pulled by cool-down: A breaks later, B earlier
    an = analyse(400, 40, 300, 10, a_A=0.0, a_B=20e-6, dT=-100)
    r = at_fraction(an, 0.5)
    assert r.eps_w_eff == pytest.approx(0.01 + 16 / 40000)   # A needs extra strain
    assert r.eps_s_eff == pytest.approx(0.03 - 16 / 10000)   # B breaks earlier
    # R_mc = E1 * eps_A,eff  (residuals cancel in the total)
    assert r.R_mc == pytest.approx(25_000 * (0.01 + 0.0004))
    assert r.strength_no_dT == pytest.approx(analyse(400, 40, 300, 10).strength(0.5))


def test_thermal_changes_vcrit_consistently():
    an = analyse(400, 40, 300, 10, a_A=0.0, a_B=20e-6, dT=-100)
    assert an.can_improve
    # at V_crit the strength equals the matrix strength
    assert float(an.strength(an.V_crit_A)) == pytest.approx(an.R_s, rel=1e-6)
    assert float(an.sigma_k1(an.V_min_A)) == pytest.approx(float(an.sigma_k2(an.V_min_A)), rel=1e-6)


def test_who_breaks_first_can_swap():
    # equal free strains (1 %); B expands more -> on cool-down B is in tension -> B first
    an = analyse(400, 40, 100, 10, a_A=0.0, a_B=30e-6, dT=-100)
    assert an.w == "B"
    an2 = analyse(400, 40, 100, 10)
    assert an2.simultaneous


def test_cracks_on_cooldown_warning():
    an = analyse(400, 40, 30, 3, a_A=0.0, a_B=80e-6, dT=-200)
    assert an.warnings
    assert "residual stress alone" in summary(an, 0.5)


def test_simultaneous_verdict_line():
    s = summary(analyse(400, 40, 100, 10), 0.3)
    assert "adding A always improves" in s


def test_cli_thermal(tmp_path, capsys):
    prefix = str(tmp_path / "th")
    assert main(["--RA", "3500", "--EA", "230", "--RB", "70", "--EB", "3", "--aA", "-0.5",
                 "--aB", "55", "--dT", "-100", "--VA", "0.6", "--save", "--no-show",
                 "--prefix", prefix, "--format", "svg"]) == 0
    out = capsys.readouterr().out
    assert "Residual stress after dT" in out
    assert (tmp_path / "th_all.svg").stat().st_size > 0
