import math

import numpy as np
import pytest

from compmech.failure import (check_all, denormalise, max_stress, normalise, tsai_wu,
                              tsai_wu_coeffs)
from compmech.materials import get_material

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
    assert ms.s12_failure == pytest.approx(2 * s)


def test_zero_load_infinite_SF():
    assert math.isinf(tsai_wu(M, [0, 0, 0]).SF)
    assert math.isinf(max_stress(M, [0, 0, 0]).SF)


def test_tsai_wu_is_more_conservative_under_combined_load():
    s = [600, 10, 20]
    ms, tw = check_all(M, s)
    assert tw.SF < ms.SF


def test_f12_range_checked():
    with pytest.raises(ValueError):
        tsai_wu_coeffs(M, 1.0)


# ---- normalised stresses ---------------------------------------------------- #
@pytest.mark.parametrize("s, n", [
    ([1500, 0, 0], [1, 0, 0]), ([-1500, 0, 0], [-1, 0, 0]),
    ([0, 40, 0], [0, 1, 0]), ([0, -246, 0], [0, -1, 0]),
    ([0, 0, 68], [0, 0, 1]), ([0, 0, -68], [0, 0, -1]),
])
def test_normalise_maps_strengths_to_unit(s, n):
    assert normalise(s, M) == pytest.approx(n)


def test_normalise_round_trip_and_arrays():
    s = np.array([[-700.0, 900.0], [30.0, -100.0], [-20.0, 50.0]])
    assert np.allclose(denormalise(normalise(s, M), M), s)


@pytest.mark.parametrize("n", [(1, 0), (-1, 0), (0, 1), (0, -1)])
def test_tsai_wu_passes_through_unit_points_in_normalised_plane(n):
    s = denormalise([n[0], n[1], 0.0], M)
    assert tsai_wu_coeffs(M).value(s) == pytest.approx(1.0)
