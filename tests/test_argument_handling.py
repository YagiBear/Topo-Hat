import math

import numpy as np
import pytest

from itm_pybind import itm_area_loss_db, itm_p2p_loss_db
from tests.paths import BASE, flat


@pytest.mark.parametrize("mdvar", [-1, 4, 9, 14, 19, 24, 29, 34, 100])
def test_bad_mdvar_raises_value_error(mdvar):
    with pytest.raises(ValueError, match="mdvar"):
        itm_p2p_loss_db(terrain_profile_m=flat(), distance_km=5.0, **BASE, mdvar=mdvar)
    with pytest.raises(ValueError, match="mdvar"):
        itm_area_loss_db(distance_km=16.0, delta_h_m=0.0, tx_siting_criteria=0, rx_siting_criteria=0, **BASE, mdvar=mdvar)


@pytest.mark.parametrize("mdvar", [0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33])
def test_good_mdvar_is_accepted(mdvar):
    assert math.isfinite(itm_p2p_loss_db(terrain_profile_m=flat(), distance_km=5.0, **BASE, mdvar=mdvar))


def test_percentages_accept_floats_and_whole_numbers_keep_working():
    kw = dict(terrain_profile_m=flat(), distance_km=5.0, **BASE)
    lo, mid, hi = (itm_p2p_loss_db(**kw, confidence_pct=c) for c in (97, 97.5, 98))
    assert lo < mid < hi
    assert itm_p2p_loss_db(**kw, confidence_pct=97) == itm_p2p_loss_db(**kw, confidence_pct=97.0)
    assert itm_p2p_loss_db(**kw, reliability_pct=np.int64(90)) == itm_p2p_loss_db(**kw, reliability_pct=90.0)
    area = dict(distance_km=16.0, delta_h_m=0.0, tx_siting_criteria=0, rx_siting_criteria=0, **BASE)
    assert itm_area_loss_db(**area, reliability_pct=90) < itm_area_loss_db(**area, reliability_pct=90.5)


@pytest.mark.parametrize("make", [
    lambda p: p.astype(np.float32), lambda p: list(p), lambda p: np.repeat(p, 2)[::2], lambda p: p.astype(np.int64),
])
def test_profile_forms_give_the_same_loss(make):
    p = flat() + np.arange(101) % 7
    kw = dict(distance_km=5.0, **BASE)
    assert itm_p2p_loss_db(terrain_profile_m=make(p), **kw) == itm_p2p_loss_db(terrain_profile_m=p, **kw)


def test_two_dimensional_profile_raises_value_error():
    with pytest.raises(ValueError):
        itm_p2p_loss_db(terrain_profile_m=np.zeros((4, 4)), distance_km=5.0, **BASE)


def test_profile_that_is_not_an_array_raises_type_error():
    with pytest.raises(TypeError):
        itm_p2p_loss_db(terrain_profile_m="hill", distance_km=5.0, **BASE)
