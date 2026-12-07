"""Small public checks of the Python P.1812-8 reference."""

import math

import numpy as np
import pytest

from .p1812_reference import J, bt_loss, inv_cum_norm

FIELDS = ("Lb", "Lbfs", "Ld50", "Lbulla", "Lbulls", "Ldsph", "Lba", "Lbs", "theta")
RADIO = dict(f_ghz=0.45, p=50.0, pol_1h_2v=1, dn=45.0, n0=325.0, phi_deg=40.0)


def _run(d, h, R, zone, htg=30.0, hrg=2.0, **over):
    args = {**RADIO, **over}
    return bt_loss(args.pop("f_ghz"), args.pop("p"), d, h, R, zone, htg, hrg,
                   args.pop("pol_1h_2v"), args.pop("dn"), args.pop("n0"), args.pop("phi_deg"),
                   **args)  # fmt: skip


def _assert_finite(res):
    for key in FIELDS:
        assert math.isfinite(res[key]), (key, res[key])
    assert res["path_type"] in (1, 2)


@pytest.fixture(autouse=True)
def _no_numpy_warnings():
    with np.errstate(all="raise"):
        yield


def test_knife_edge_function_is_zero_below_minus_0_78():
    assert J(-0.78) == 0.0
    assert J(-2.0) == 0.0
    assert J(0.0) > 0.0


def test_inverse_normal_at_one_half_is_zero():
    assert abs(inv_cum_norm(0.5)) <= 1e-9


def test_inverse_normal_is_antisymmetric_and_decreasing():
    assert inv_cum_norm(0.01) > inv_cum_norm(0.1) > 0 > inv_cum_norm(0.9)
    assert inv_cum_norm(0.3) == pytest.approx(-inv_cum_norm(0.7), abs=1e-12)


def test_free_space_loss_for_one_km_at_one_ghz():
    n = 11
    d = np.linspace(0.0, 1.0, n)
    res = _run(d, np.full(n, 100.0), np.zeros(n), np.full(n, 4), htg=10.0, hrg=10.0, f_ghz=1.0)
    assert res["Lbfs"] == pytest.approx(92.4 + 0.0 + 0.0, abs=1e-9)


def test_flat_sea_path_is_finite():
    n = 101
    d = np.linspace(0.0, 30.0, n)
    _assert_finite(_run(d, np.zeros(n), np.zeros(n), np.full(n, 1)))


def test_three_point_path():
    res = _run(np.array([0.0, 0.03, 0.06]), np.array([100.0, 100.0, 100.0]),
               np.array([0.0, 20.0, 0.0]), np.full(3, 4))  # fmt: skip
    _assert_finite(res)
    assert res["path_type"] == 1


def test_extreme_clutter():
    n = 51
    d = np.linspace(0.0, 10.0, n)
    clutter = np.full(n, 100.0)
    clutter[0] = clutter[-1] = 0.0
    _assert_finite(_run(d, np.full(n, 100.0), clutter, np.full(n, 4), hrg=1.5))


def test_long_hilly_transhorizon_path_is_finite():
    n = 201
    d = np.linspace(0.0, 120.0, n)
    h = 200.0 + 150.0 * np.sin(d / 7.0) + 80.0 * np.sin(d / 2.3)
    res = _run(d, h, np.zeros(n), np.full(n, 4))
    _assert_finite(res)
    assert res["path_type"] == 2


def test_median_location_adds_nothing():
    n = 101
    d = np.linspace(0.0, 40.0, n)
    h = 100.0 + 60.0 * np.sin(d / 5.0)
    base = _run(d, h, np.zeros(n), np.full(n, 4))["Lb"]
    assert _run(d, h, np.zeros(n), np.full(n, 4), pl=50.0, sigma_l=6.0)["Lb"] == base
    assert _run(d, h, np.zeros(n), np.full(n, 4), pl=10.0, sigma_l=0.0)["Lb"] == base


def test_location_variability_moves_loss_in_the_expected_direction():
    n = 101
    d = np.linspace(0.0, 40.0, n)
    h = 100.0 + 60.0 * np.sin(d / 5.0)
    zone = np.full(n, 4)
    median = _run(d, h, np.zeros(n), zone)
    lo = _run(d, h, np.zeros(n), zone, pl=10.0, sigma_l=6.0)["Lb"]
    hi = _run(d, h, np.zeros(n), zone, pl=90.0, sigma_l=6.0)["Lb"]
    assert lo <= median["Lb"] <= hi
    assert hi > median["Lb"]
    # eq. 69 never goes below the free-space-with-enhancements floor, however low pl is
    floor = _run(d, h, np.zeros(n), zone, pl=1.0, sigma_l=30.0)["Lb"]
    assert math.isfinite(floor)
    assert floor >= median["Lbfs"]


def test_receiver_over_sea_ignores_location_variability():
    n = 101
    d = np.linspace(0.0, 40.0, n)
    h = np.zeros(n)
    zone = np.full(n, 1)
    base = _run(d, h, np.zeros(n), zone)["Lb"]
    assert _run(d, h, np.zeros(n), zone, pl=90.0, sigma_l=6.0)["Lb"] == base
