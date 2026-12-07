"""Argument checks of p1812_bt_loss."""

import math

import numpy as np
import pytest

from itm_pybind import p1812_bt_loss

BASE = dict(freq_ghz=0.45, p_pct=50.0, tx_height_m=30.0, rx_height_m=2.0, polarization=0, dn=45.0, n0=325.0,
            phi_path_deg=40.0, pl_pct=50.0, sigma_l_db=0.0, dct_km=500.0, dcr_km=500.0)  # fmt: skip
D = np.linspace(0.0, 10.0, 10)
H = np.full(10, 20.0)


def _call(**over):
    args = dict(BASE)
    args.update(over)
    arrays = {k: args.pop(k) for k in ("d_km", "h_m", "r_m", "zone") if k in args}
    arrays.setdefault("d_km", D)
    arrays.setdefault("h_m", H)
    return p1812_bt_loss(**arrays, **args)


# (argument, bad low, bad high, message)
RANGES = [
    ("freq_ghz", 0.029, 6.1, "freq_ghz must be in [0.03, 6]"),
    ("p_pct", 0.9, 50.1, "p_pct must be in [1, 50]"),
    ("pl_pct", 0.9, 99.1, "pl_pct must be in [1, 99]"),
    ("sigma_l_db", -0.1, 30.1, "sigma_l_db must be in [0, 30]"),
    ("dn", -0.1, 157.0, "dn must be in [0, 156.9]"),
    ("n0", 199.9, 450.1, "n0 must be in [200, 450]"),
    ("phi_path_deg", -90.1, 90.1, "phi_path_deg must be in [-90, 90]"),
    ("tx_height_m", 0.9, 3000.1, "tx_height_m must be in [1, 3000] meters"),
    ("rx_height_m", 0.9, 3000.1, "rx_height_m must be in [1, 3000] meters"),
]
CASES = [(name, bad, msg) for name, lo, hi, msg in RANGES for bad in (lo, hi)]


@pytest.mark.parametrize("name,bad,message", CASES)
def test_out_of_range_raises(name, bad, message):
    with pytest.raises(ValueError) as exc:
        _call(**{name: bad})
    assert message in str(exc.value)


@pytest.mark.parametrize("name,low,high,message", RANGES)
def test_range_ends_are_accepted(name, low, high, message):
    edges = {
        "freq_ghz": (0.03, 6.0), "p_pct": (1.0, 50.0), "pl_pct": (1.0, 99.0), "sigma_l_db": (0.0, 30.0),
        "dn": (0.0, 156.9), "n0": (200.0, 450.0), "phi_path_deg": (-90.0, 90.0),
        "tx_height_m": (1.0, 3000.0), "rx_height_m": (1.0, 3000.0),
    }  # fmt: skip
    for v in edges[name]:
        assert math.isfinite(_call(**{name: v}).lb_db)


@pytest.mark.parametrize("name", ["dct_km", "dcr_km"])
@pytest.mark.parametrize("bad", [-0.1, math.nan, math.inf])
def test_coastal_distance_must_be_finite_and_not_negative(name, bad):
    with pytest.raises(ValueError) as exc:
        _call(**{name: bad})
    assert f"{name} must be finite and >= 0" in str(exc.value)
    assert math.isfinite(_call(**{name: 0.0}).lb_db)


@pytest.mark.parametrize("name,_lo,_hi,message", RANGES)
def test_nan_scalar_raises(name, _lo, _hi, message):
    with pytest.raises(ValueError) as exc:
        _call(**{name: math.nan})
    assert message in str(exc.value)


def test_arrays_must_match_in_length():
    with pytest.raises(ValueError, match="d_km and h_m must have the same length"):
        _call(h_m=H[:5])
    with pytest.raises(ValueError, match="r_m must have the same length as d_km"):
        _call(r_m=np.zeros(4))
    with pytest.raises(ValueError, match="zone must have the same length as d_km"):
        _call(zone=np.full(4, 4))


def test_needs_three_points():
    with pytest.raises(ValueError, match="d_km must have at least 3 points"):
        _call(d_km=D[:2], h_m=H[:2])


@pytest.mark.parametrize(
    "d",
    [
        np.linspace(1.0, 10.0, 10),  # does not start at 0
        np.array([0.0, 1, 2, 2, 4, 5, 6, 7, 8, 9]),  # repeated distance
        np.array([0.0, 1, 2, 3, 2.5, 5, 6, 7, 8, 9]),  # goes back
        np.array([-1.0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),  # negative start
    ],
)
def test_distances_must_start_at_zero_and_increase(d):
    with pytest.raises(ValueError, match="d_km must start at 0 and increase"):
        _call(d_km=d)


def test_clutter_heights_range():
    for bad in (-0.1, 100.1):
        r = np.zeros(10)
        r[4] = bad
        with pytest.raises(ValueError, match=r"r_m values must be in \[0, 100\]"):
            _call(r_m=r)
    r = np.zeros(10)
    r[4] = np.nan
    with pytest.raises(ValueError, match=r"r_m values must be in \[0, 100\]"):
        _call(r_m=r)
    r[4] = 100.0
    assert math.isfinite(_call(r_m=r).lb_db)


def test_non_numeric_array_is_type_error():
    for name in ("d_km", "h_m", "r_m", "zone"):
        with pytest.raises(TypeError):
            _call(**{name: ["a"] * 10})
        with pytest.raises(TypeError):
            _call(**{name: [None] * 10})


def test_r_and_zone_default_to_zero_and_inland():
    h = 100 + 30 * np.sin(D)
    default = _call(h_m=h)
    explicit = _call(h_m=h, r_m=np.zeros(10), zone=np.full(10, 4))
    for attr in ("lb_db", "lbfs_db", "ld50_db", "lbulla_db", "lbulls_db", "ldsph_db", "lba_db", "lbs_db", "theta_mrad"):
        assert getattr(default, attr) == getattr(explicit, attr)
    assert default.path_type == explicit.path_type


@pytest.mark.parametrize("bad", [2, -1])
def test_polarization_must_be_0_or_1(bad):
    with pytest.raises(ValueError) as exc:
        _call(polarization=bad)
    assert "polarization must be 0 (horizontal) or 1 (vertical)" in str(exc.value)
