import math

import numpy as np
import pytest

from compmech.failure import check_all, max_stress, tsai_wu, tsai_wu_coeffs
from compmech.materials import get_material
from compmech.ply import thermal_stress

M = get_material("T300/5208")   # Xt = Xc = 1500, Yt 40, Yc 246, S 68


@pytest.mark.parametrize("s, mode", [
    ([1500, 0, 0], "fibre tension"),
    ([-1500, 0, 0], "fibre compression"),
    ([0, 40, 0], "matrix tension"),
    ([0, -246, 0], "matrix compression"),
    ([0, 0, 68], "in-plane shear"),
    ([0, 0, -68], "in-plane shear"),
])
def test_uniaxial_strengths_give_FI_1(s, mode):
    ms = max_stress(M, s)
    tw = tsai_wu(M, s)
    assert ms.FI == pytest.approx(1.0)
    assert ms.SF == pytest.approx(1.0)
    assert ms.mode == mode
    assert tw.FI == pytest.approx(1.0)
    assert tw.SF == pytest.approx(1.0)
    assert tw.mode == mode


def test_safety_factor_scales_load_to_failure():
    s = np.array([400.0, 20.0, 30.0])
    tw = tsai_wu(M, s)
    F = tsai_wu_coeffs(M)
    assert F.value(tw.SF * s) == pytest.approx(1.0)
    ms = max_stress(M, s)
    assert ms.SF == pytest.approx(40 / 20)      # matrix tension governs: Yt / s2
    assert ms.mode == "matrix tension"


def test_zero_load_infinite_SF():
    assert math.isinf(tsai_wu(M, [0, 0, 0]).SF)
    assert math.isinf(max_stress(M, [0, 0, 0]).SF)


def test_tsai_wu_is_more_conservative_under_combined_load():
    s = [600, 10, 20]
    ms, tw = check_all(M, s)
    assert tw.SF < ms.SF


def test_thermal_stress_reduces_safety_factor():
    s = [0, 10, 0]
    th = thermal_stress(M, -150, constrained=True)     # ~ +35 MPa transverse
    free = max_stress(M, s)
    cons = max_stress(M, s, th)
    assert free.SF == pytest.approx(4.0)
    assert cons.SF == pytest.approx((40 - th[1]) / 10)
    tw = tsai_wu(M, s, th)
    F = tsai_wu_coeffs(M)
    assert F.value(th + tw.SF * np.array(s)) == pytest.approx(1.0)
    assert tw.SF < tsai_wu(M, s).SF


def test_thermal_alone_failure_gives_SF_zero():
    th = np.array([0.0, 45.0, 0.0])        # above Yt = 40
    assert max_stress(M, [10, 0, 0], th).SF == 0.0
    assert tsai_wu(M, [10, 0, 0], th).SF == 0.0
    assert "thermal alone" in tsai_wu(M, [10, 0, 0], th).mode


def test_f12_range_checked():
    with pytest.raises(ValueError):
        tsai_wu_coeffs(M, 1.0)
