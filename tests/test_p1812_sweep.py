"""p1812_sweep: a grid sweep must equal the single call on the profile it samples, bit for bit."""

import concurrent.futures
import re

import numpy as np
import pytest

import itm_pybind
from itm_pybind import BatchResult, p1812_bt_loss, p1812_sweep

from .sweep_reference import _locate, fractal_grid, reference_profile

RADIO = dict(freq_ghz=0.45, p_pct=50.0, polarization=0, dn=45.0, n0=325.0, phi_path_deg=40.0, pl_pct=50.0,
             sigma_l_db=3.0, dct_km=40.0, dcr_km=60.0)  # fmt: skip
HEIGHTS = dict(tx_height_m=30.0, rx_height_m=2.0)
PIXEL = 30.0


def _nearest(f):
    """Nearest pixel index for f >= 0, halves rounding up: the same as std::lround."""
    fl = np.floor(f)
    return (fl + (f - fl >= 0.5)).astype(np.int64)


def _sweep(elev, tx, rx, **over):
    args = dict(step_m=PIXEL, **HEIGHTS, **RADIO)
    args.update(over)
    rows = elev.shape[0]
    return p1812_sweep(elev, 0.0, (rows - 1) * PIXEL, PIXEL, -PIXEL, tx[0], tx[1], rx[0], rx[1], **args)


def _single(elev, clutter, zone, p0, p1, step_m=PIXEL, tx_h=30.0, rx_h=2.0):
    """One path through p1812_bt_loss with the profile rebuilt from the documented sampling rules."""
    rows = elev.shape[0]
    oy = (rows - 1) * PIXEL
    h, km = reference_profile(elev, 0.0, oy, PIXEL, -PIXEL, p0[0], p0[1], p1[0], p1[1], step_m, min_intervals=2)
    n = len(h)
    intervals = n - 1
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    distance_m = float(np.hypot(dx, dy))
    frac = np.arange(n, dtype=np.float64) / float(intervals)
    d_km = (frac * distance_m) / 1000.0
    fx, fy = _locate(0.0, oy, PIXEL, -PIXEL, p0[0] + frac * dx, p0[1] + frac * dy)
    ci, cj = _nearest(fy), _nearest(fx)
    r = clutter[ci, cj].astype(np.float64) if clutter is not None else None
    z = zone[ci, cj].astype(np.float64) if zone is not None else None
    return p1812_bt_loss(d_km=d_km, h_m=h, r_m=r, zone=z, tx_height_m=tx_h, rx_height_m=rx_h, **RADIO)


def _case(seed=20261208, n_tx=3, n_rx=50):
    rng = np.random.default_rng(seed)
    elev = fractal_grid(200, 200, seed)
    clutter = rng.uniform(0.0, 30.0, elev.shape).astype(np.float32)
    zone = rng.choice(np.array([1, 3, 4], dtype=np.uint8), size=elev.shape)
    ext = 199 * PIXEL
    tx = rng.uniform(0, ext, (2, n_tx))
    rx = rng.uniform(0, ext, (2, n_rx))
    # Put some end points on the pixel-centre half-way lattice so that nearest-pixel ties happen.
    tx[:, 0] = np.round(tx[:, 0] / 15.0) * 15.0
    rx[:, ::3] = np.round(rx[:, ::3] / 15.0) * 15.0
    return elev, clutter, zone, tx, rx


def _same(a, b):
    return all(np.array_equal(x, y, equal_nan=True) for x, y in zip(a, b))


def test_sweep_equals_single_call_bitwise():
    elev, clutter, zone, tx, rx = _case()
    res = _sweep(elev, tx, rx, clutter_height=clutter, zone=zone)
    assert isinstance(res, BatchResult)
    assert res.loss_db.shape == (3, 50)
    assert (res.errors == 0).all()
    assert (res.warnings == 0).all()
    assert set(np.unique(res.mode)) <= {1, 2}
    for t in range(3):
        for r in range(50):
            want = _single(elev, clutter, zone, (tx[0, t], tx[1, t]), (rx[0, r], rx[1, r]))
            assert res.loss_db[t, r] == want.lb_db
            assert res.mode[t, r] == want.path_type


def test_pairs_equals_all_diagonal():
    elev, clutter, zone, tx, rx = _case(n_tx=20, n_rx=20)
    both = _sweep(elev, tx, rx, clutter_height=clutter, zone=zone)
    pairs = _sweep(elev, tx, rx, clutter_height=clutter, zone=zone, pairing="pairs")
    assert pairs.loss_db.shape == (20,)
    for a, b in zip(pairs, both):
        assert np.array_equal(a, np.diagonal(b), equal_nan=True)


def test_threads_bit_identical():
    elev, clutter, zone, tx, rx = _case(n_tx=4, n_rx=300)
    elev[60:70, 80:90] = np.nan
    clutter[100, 100:110] = np.nan
    zone[120, 20:30] = 2
    rx[:, ::50] += 20000.0  # some end points outside the grid
    one = _sweep(elev, tx, rx, clutter_height=clutter, zone=zone, threads=1)
    assert (one.errors != 0).any() and (one.errors == 0).any()
    for threads in (2, 8):
        assert _same(_sweep(elev, tx, rx, clutter_height=clutter, zone=zone, threads=threads), one)


def _row_paths(n):
    """Path i runs along grid row i from column 0 to column 40; samples land on pixel centres."""
    oy = 49 * PIXEL
    ys = oy - np.arange(n) * PIXEL
    return np.stack([np.zeros(n), ys]), np.stack([np.full(n, 40 * PIXEL), ys])


def test_bad_clutter_and_zone_codes():
    elev = np.full((50, 50), 100.0, dtype=np.float32)
    clutter = np.full((50, 50), 5.0, dtype=np.float32)
    zone = np.full((50, 50), 4.0)
    clutter[0, 20] = np.nan  # 2000
    clutter[1, 20] = -1.0  # 2006
    clutter[2, 20] = 101.0  # 2006
    clutter[3, 20] = np.inf  # 2006
    zone[4, 20] = 2.0  # 2005
    zone[5, 20] = np.nan  # 2000
    zone[6, 20] = 0.0  # 2005
    zone[7, 20] = 255.0  # 2005
    clutter[9, 20], zone[9, 20] = 101.0, 2.0  # clutter is checked first: 2006
    clutter[10, 20], zone[10, 20] = np.nan, 2.0  # 2000
    zone[11, 20], clutter[11, 20] = np.nan, 101.0  # clutter first: 2006
    clutter[12, 20] = 100.0  # edge of the range: fine
    clutter[13, 20] = 0.0  # fine
    zone[14, 20], zone[15, 20], zone[16, 20] = 1.0, 3.0, 4.0  # fine
    clutter[30, 20] = np.nan  # not on any path of rows 0-17: other rows unaffected
    tx, rx = _row_paths(18)
    res = _sweep(elev, tx, rx, clutter_height=clutter, zone=zone, pairing="pairs")
    assert list(res.errors) == [2000, 2006, 2006, 2006, 2005, 2000, 2005, 2005, 0, 2006, 2000, 2006, 0, 0, 0, 0, 0, 0]
    bad = res.errors != 0
    assert np.isnan(res.loss_db[bad]).all() and (res.mode[bad] == 0).all()
    assert np.isfinite(res.loss_db[~bad]).all()
    # a uint8 zone array: 255 and 2 are invalid values, not "missing"
    zone8 = np.full((50, 50), 4, dtype=np.uint8)
    zone8[0, 20], zone8[1, 20] = 255, 2
    res = _sweep(elev, tx[:, :3], rx[:, :3], zone=zone8, pairing="pairs")
    assert list(res.errors) == [2005, 2005, 0]


def test_bad_clutter_does_not_raise_or_change_other_paths():
    elev, clutter, zone, tx, rx = _case(n_tx=2, n_rx=10)
    good = _sweep(elev, tx, rx, clutter_height=clutter, zone=zone)
    clutter[:, :] = np.inf
    res = _sweep(elev, tx, rx, clutter_height=clutter, zone=zone)
    assert (res.errors == 2006).all()
    assert (good.errors == 0).all()


def test_outside_grid_is_2000():
    elev = np.full((50, 50), 100.0, dtype=np.float32)
    inside = (300.0, 300.0)
    res = _sweep(
        elev,
        np.array([[inside[0]] * 4, [inside[1]] * 4]),
        np.array([[1000.0, -0.5, 49 * PIXEL + 0.5, 900.0], [900.0, 400.0, 400.0, 49 * PIXEL + 1.0]]),
        pairing="pairs",
    )
    assert list(res.errors) == [0, 2000, 2000, 2000]
    nan_elev = elev.copy()
    nan_elev[20:23, 20:23] = np.nan
    res = _sweep(nan_elev, np.array([[100.0], [840.0]]), np.array([[1000.0], [840.0]]))
    assert res.errors[0, 0] == 2000


def test_short_path_is_2001():
    elev = np.full((50, 50), 100.0, dtype=np.float32)
    tx = np.array([[300.0, 300.0, 300.0], [300.0, 300.0, 300.0]])
    rx = np.array([[300.0, 300.5, 301.0], [300.0, 300.0, 300.0]])
    res = _sweep(elev, tx, rx, pairing="pairs", step_m=0.25)
    assert list(res.errors) == [2001, 2001, 0]
    # 1 m is allowed and gets the minimum of two intervals
    elev, clutter, zone, _, _ = _case()
    p0, p1 = (1000.0, 1000.0), (1040.0, 1000.0)
    res = _sweep(elev, np.array([[p0[0]], [p0[1]]]), np.array([[p1[0]], [p1[1]]]), clutter_height=clutter, zone=zone)
    assert res.errors[0, 0] == 0
    assert res.loss_db[0, 0] == _single(elev, clutter, zone, p0, p1).lb_db


def test_check_order_first_failure_wins():
    elev = np.full((50, 50), 100.0, dtype=np.float32)
    clutter = np.full((50, 50), np.nan, dtype=np.float32)
    tx = np.array([[300.0] * 4, [300.0] * 4])
    rx = np.array([[300.2, 1000.0, 1000.0, 9000.0], [300.0, 300.0, 300.0, 300.0]])
    res = _sweep(
        elev, tx, rx, pairing="pairs", clutter_height=clutter, tx_height_m=np.array([0.5, 0.5, 30, 30.0]),
        rx_height_m=np.array([2.0, 2.0, 5000.0, 2.0]),
    )  # fmt: skip
    # too short, then tx height, then rx height, then end point outside the grid (before any clutter sample)
    assert list(res.errors) == [2001, 1000, 1001, 2000]


def test_terminal_heights():
    elev, clutter, zone, tx, rx = _case(n_tx=2, n_rx=3)
    for name in ("tx_height_m", "rx_height_m"):
        for bad in (0.99, 3000.1, float("nan")):
            with pytest.raises(ValueError, match=name + r" must be in \[1, 3000\] meters"):
                _sweep(elev, tx, rx, **{name: bad})
    ok = _sweep(elev, tx, rx, tx_height_m=1.0, rx_height_m=3000.0)
    assert (ok.errors == 0).all()
    res = _sweep(elev, tx, rx, tx_height_m=np.array([0.99, 30.0]), rx_height_m=np.array([2.0, np.nan, 3000.5]))
    assert list(res.errors[0]) == [1000, 1000, 1000]
    assert list(res.errors[1]) == [0, 1001, 1001]


@pytest.mark.parametrize(
    "name,bad,text",
    [
        ("freq_ghz", 0.029, "freq_ghz must be in [0.03, 6]"),
        ("p_pct", 51.0, "p_pct must be in [1, 50]"),
        ("pl_pct", 0.5, "pl_pct must be in [1, 99]"),
        ("sigma_l_db", 31.0, "sigma_l_db must be in [0, 30]"),
        ("dn", -1.0, "dn must be in [0, 156.9]"),
        ("n0", 199.0, "n0 must be in [200, 450]"),
        ("phi_path_deg", 91.0, "phi_path_deg must be in [-90, 90]"),
        ("dct_km", -1.0, "dct_km must be finite and >= 0"),
        ("dcr_km", float("inf"), "dcr_km must be finite and >= 0"),
        ("polarization", 2, "polarization must be 0 (horizontal) or 1 (vertical)"),
        ("threads", -1, "threads must be >= 0"),
        ("step_m", 0.0, "step_m must be finite and > 0"),
        ("pairing", "some", 'pairing must be "all" or "pairs"'),
    ],
)
def test_scalar_checks(name, bad, text):
    elev, clutter, zone, tx, rx = _case(n_tx=2, n_rx=3)
    with pytest.raises(ValueError, match=re.escape(text)):
        _sweep(elev, tx, rx, **{name: bad})


def test_clutter_and_zone_shape_must_match_elevation():
    elev, clutter, zone, tx, rx = _case(n_tx=2, n_rx=3)
    for bad in (clutter[:-1], clutter[:, :-1], clutter.ravel(), clutter[None]):
        with pytest.raises(ValueError, match="clutter_height must have the same shape as elevation"):
            _sweep(elev, tx, rx, clutter_height=bad)
    for bad in (zone[:-1], zone[:, :-1], zone.ravel(), zone[None]):
        with pytest.raises(ValueError, match="zone must have the same shape as elevation"):
            _sweep(elev, tx, rx, zone=bad)
    with pytest.raises(TypeError):
        _sweep(elev, tx, rx, zone=np.full(elev.shape, "4"))
    with pytest.raises(TypeError):
        _sweep(elev, tx, rx, clutter_height=np.full(elev.shape, "4"))


def test_none_clutter_and_zone_equal_zero_and_inland():
    elev, clutter, zone, tx, rx = _case(n_tx=2, n_rx=20)
    none = _sweep(elev, tx, rx)
    explicit = _sweep(elev, tx, rx, clutter_height=np.zeros(elev.shape, np.float32), zone=np.full(elev.shape, 4, np.uint8))
    assert (none.errors == 0).all()
    assert _same(none, explicit)
    assert not _same(none, _sweep(elev, tx, rx, clutter_height=clutter, zone=zone))


def test_zone_array_may_be_any_numeric_dtype():
    elev, clutter, zone, tx, rx = _case(n_tx=2, n_rx=10)
    want = _sweep(elev, tx, rx, zone=zone)
    for dtype in (np.int32, np.int64, np.float32, np.float64):
        assert _same(_sweep(elev, tx, rx, zone=zone.astype(dtype)), want)


def test_empty_inputs():
    elev = np.full((50, 50), 100.0, dtype=np.float32)
    empty = np.zeros((2, 0))
    some = np.array([[300.0], [300.0]])
    assert _sweep(elev, empty, some).loss_db.shape == (0, 1)
    assert _sweep(elev, some, empty).loss_db.shape == (1, 0)
    assert _sweep(elev, empty, empty, pairing="pairs").loss_db.shape == (0,)


def test_new_codes_are_named():
    assert itm_pybind.ERROR__INVALID_ZONE == 2005
    assert itm_pybind.ERROR__INVALID_CLUTTER_HEIGHT == 2006
    assert itm_pybind.error_name(2005) == "ERROR__INVALID_ZONE"
    assert itm_pybind.error_name(2006) == "ERROR__INVALID_CLUTTER_HEIGHT"
    assert itm_pybind.error_meaning(2005) == "A zone value is not 1 (sea), 3 (coastal land) or 4 (inland)"
    assert itm_pybind.error_meaning(2006) == "A clutter height is negative or above 100 m"


def test_gil_released():
    elev, clutter, zone, tx, rx = _case(n_tx=2, n_rx=40)
    want = _sweep(elev, tx, rx, clutter_height=clutter, zone=zone, threads=1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(lambda _: _sweep(elev, tx, rx, clutter_height=clutter, zone=zone, threads=1), range(8)))
    for r in results:
        assert _same(r, want)


def test_uint8_zone_equals_float64_zone():
    elev, clutter, zone, tx, rx = _case(n_tx=3, n_rx=20)
    a = _sweep(elev, tx, rx, clutter_height=clutter, zone=zone)
    b = _sweep(elev, tx, rx, clutter_height=clutter, zone=zone.astype(np.float64))
    assert (a.errors == 0).all()
    assert _same(a, b)


def test_uint8_zone_with_2_and_255_gives_2005_only_on_those_paths():
    elev = np.full((50, 50), 100.0, dtype=np.float32)
    zone8 = np.full((50, 50), 4, dtype=np.uint8)
    zone8[0, 20], zone8[1, 20] = 255, 2
    zone64 = zone8.astype(np.float64)
    tx = np.array([[30.0 * 20] * 3, [30.0 * 49, 30.0 * 48, 30.0 * 10]])
    rx = np.array([[30.0 * 20] * 3, [30.0 * 40, 30.0 * 35, 30.0 * 5]])
    a = _sweep(elev, tx, rx, zone=zone8, pairing="pairs")
    b = _sweep(elev, tx, rx, zone=zone64, pairing="pairs")
    assert list(a.errors) == [2005, 2005, 0]
    assert _same(a, b)


@pytest.mark.parametrize("kind", ["sliced", "fortran", "reversed"])
def test_non_contiguous_uint8_zone_equals_contiguous_copy(kind):
    elev, clutter, zone, tx, rx = _case(n_tx=3, n_rx=20)
    if kind == "sliced":
        big = np.full((200, 400), 2, dtype=np.uint8)
        big[:, ::2] = zone
        view = big[:, ::2]
    elif kind == "fortran":
        view = np.asfortranarray(zone)
    else:
        view = np.ascontiguousarray(zone[::-1, ::-1])[::-1, ::-1]
    assert not view.flags.c_contiguous
    a = _sweep(elev, tx, rx, clutter_height=clutter, zone=view)
    b = _sweep(elev, tx, rx, clutter_height=clutter, zone=np.ascontiguousarray(view))
    assert _same(a, b)
    assert (a.errors == 0).all()
