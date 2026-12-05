import json
import math
from pathlib import Path

import numpy as np
import pytest

from itm_pybind import (
    ERROR__SURFACE_REFRACTIVITY_SMALL,
    MODE__DIFFRACTION,
    MODE__LINE_OF_SIGHT,
    MODE__TROPOSCATTER,
    WARN__PATH_DISTANCE_TOO_SMALL_2,
    ItmError,
    itm_p2p_ex,
    itm_p2p_loss_db,
    mode_name,
    warning_names,
)
from tests.golden_cases import golden_cases
from tests.paths import BASE, flat, ridge

GOLDEN = json.loads((Path(__file__).parent / "data" / "golden_0_1_0.json").read_text())


def ex(profile, km, **over):
    return itm_p2p_ex(terrain_profile_m=profile, distance_km=km, **{**BASE, **over})


def test_flat_path_values():
    r = ex(flat(), 5.0)
    assert r.loss_db == pytest.approx(112.004858, abs=1e-4)
    assert (r.warnings, r.warning_names, r.mode) == (0, (), MODE__LINE_OF_SIGHT)
    assert r.free_space_loss_db == pytest.approx(32.45 + 20 * math.log10(450.0) + 20 * math.log10(5.0), abs=0.01)
    assert (r.d_hzn_tx_m, r.d_hzn_rx_m) == pytest.approx((22507.6, 5811.4), abs=0.5)
    assert r.delta_h_m == 0.0 and r.theta_hzn_tx < 0 and r.theta_hzn_rx < 0


def test_loss_equals_the_plain_call_on_every_golden_p2p_case():
    for case in golden_cases():
        if case["function"] == "itm_p2p_loss_db" and not isinstance(GOLDEN[case["id"]], dict):
            assert itm_p2p_ex(**case["kwargs"]).loss_db == itm_p2p_loss_db(**case["kwargs"])


def test_path_under_1_km_warns_that_distance_is_small():
    r = ex(flat(), 0.5)
    assert r.warnings == WARN__PATH_DISTANCE_TOO_SMALL_2 == 0x40
    assert r.warning_names == ("WARN__PATH_DISTANCE_TOO_SMALL_2",)
    assert r.warning_names == warning_names(r.warnings)


@pytest.mark.parametrize(
    "profile,km,over,flag",
    [
        (flat(h=2000.0), 10.0, {}, 0x4000),
        (flat(), 5.0, {"tx_height_m": 0.7}, 0x0001),
        (flat(), 5.0, {"reliability_pct": 99.999}, 0x2000),
    ],
)
def test_other_warnings(profile, km, over, flag):
    assert ex(profile, km, **over).warnings == flag


def test_mode_line_of_sight_diffraction_troposcatter():
    assert ex(flat(), 5.0).mode == MODE__LINE_OF_SIGHT
    blocked = ex(ridge(), 30.0, tx_height_m=10.0)
    assert blocked.mode == MODE__DIFFRACTION
    assert (blocked.d_hzn_tx_m, blocked.d_hzn_rx_m) == pytest.approx((14500.0, 14500.0), abs=1.0)
    assert ex(flat(), 300.0, tx_height_m=10.0).mode == MODE__TROPOSCATTER


def test_mode_is_ntias_distance_rule_not_an_obstruction_test():
    # A ridge blocks this 20 km path, but it is shorter than the smooth-earth horizon distance,
    # so NTIA calls it line of sight.
    r = ex(ridge(), 20.0)
    assert r.mode == MODE__LINE_OF_SIGHT and r.loss_db > r.free_space_loss_db + 60


def test_bad_arguments_raise_value_error_like_the_plain_call():
    for bad in (
        dict(profile=np.array([1.0]), km=1.0),
        dict(profile=np.array([1.0, np.nan, 3.0]), km=1.0),
        dict(profile=flat(), km=0.0),
        dict(profile=flat(), km=5.0, rx_height_m=float("nan")),
        dict(profile=flat(), km=5.0, mdvar=4),
        dict(profile=np.zeros((3, 3)), km=1.0),
    ):
        with pytest.raises(ValueError):
            ex(**bad)


def test_ntia_error_raises_itm_error():
    with pytest.raises(ItmError) as info:
        ex(flat(h=5000.0), 10.0, ens0=250.0)
    assert info.value.code == ERROR__SURFACE_REFRACTIVITY_SMALL


def test_absurd_elevations_end_as_an_error_not_a_number():
    with pytest.raises(ItmError) as info:
        ex(np.array([0.0, 1e300, 0.0, 1e300, 0.0]), 5.0)
    assert info.value.code == ERROR__SURFACE_REFRACTIVITY_SMALL


def test_result_is_read_only_and_has_a_repr():
    r = ex(flat(), 5.0)
    with pytest.raises(AttributeError):
        r.loss_db = 1.0
    with pytest.raises(TypeError):
        type(r)()
    text = repr(r)
    assert "line_of_sight" in text and "112.00" in text
    assert mode_name(r.mode) == "line_of_sight"


def test_ntia_error_carries_the_same_warnings_as_the_plain_call():
    profile = np.array([0.0, 1e300, 0.0, 1e300, 0.0])
    with pytest.raises(ItmError) as plain:
        itm_p2p_loss_db(terrain_profile_m=profile, distance_km=5.0, **BASE)
    with pytest.raises(ItmError) as extended:
        ex(profile, 5.0)
    assert extended.value.code == plain.value.code == ERROR__SURFACE_REFRACTIVITY_SMALL
    assert extended.value.warnings == plain.value.warnings
    assert extended.value.warnings != 0


_RESULT_ATTRS = (
    "loss_db",
    "warnings",
    "warning_names",
    "mode",
    "d_hzn_tx_m",
    "d_hzn_rx_m",
    "theta_hzn_tx",
    "theta_hzn_rx",
    "delta_h_m",
    "free_space_loss_db",
)


def test_p2p_result_pickles():
    import copy
    import pickle

    r = ex(ridge(), 10.0)
    for clone in (pickle.loads(pickle.dumps(r)), copy.deepcopy(r)):
        assert type(clone) is type(r)
        for name in _RESULT_ATTRS:
            assert getattr(clone, name) == getattr(r, name), name
        assert repr(clone) == repr(r)


def _state_with(index, value):
    state = list(ex(ridge(), 10.0).__getstate__())
    state[index] = value
    return tuple(state)


@pytest.mark.parametrize(
    "state,exc,message",
    [
        ((1.0, 2), ValueError, "tuple of 10 items"),
        (_state_with(2, 4), ValueError, "mode outside 0 to 3"),
        (_state_with(2, 2**40), TypeError, "wrong type or out of range"),
        (_state_with(2, -1), TypeError, "wrong type or out of range"),
        (_state_with(1, -1), TypeError, "wrong type or out of range"),
        (_state_with(3, 2**40), TypeError, "wrong type or out of range"),
        (_state_with(0, "loud"), TypeError, "wrong type or out of range"),
    ],
)
def test_p2p_result_rejects_bad_state(state, exc, message):
    r = ex(ridge(), 10.0)
    with pytest.raises(exc, match=message):
        type(r).__new__(type(r)).__setstate__(state)
