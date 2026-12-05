"""itm_sweep against an independent numpy sampler followed by itm_p2p_batch."""

import numpy as np

from itm_pybind import itm_sweep

from .paths import BASE
from .sweep_reference import (
    fractal_grid,
    reference_profile,
    reference_sweep,
    wall_grid,
)

SEED = 20261205


def _compare(label, elev, ox, oy, dx, dy, txx, txy, rxx, rxy, step, pairing="all", **over):
    radio = {**BASE, **over}
    got = itm_sweep(elev, ox, oy, dx, dy, txx, txy, rxx, rxy, step_m=step, pairing=pairing, threads=2, **radio)
    ref = reference_sweep(elev, ox, oy, dx, dy, txx, txy, rxx, rxy, step_m=step, pairing=pairing, **radio)
    assert got.errors.shape == ref.errors.shape
    assert np.array_equal(got.errors, ref.errors), label
    ok = ref.errors == 0
    assert ok.any(), label
    assert np.array_equal(got.mode[ok], ref.mode[ok]), label
    assert np.array_equal(got.warnings[ok], ref.warnings[ok]), label
    assert np.isnan(got.loss_db[~ok]).all()
    diff = float(np.max(np.abs(got.loss_db[ok] - ref.loss_db[ok])))
    assert diff <= 0.01, (label, diff)
    assert diff == 0.0, (label, diff)
    return ok, got


def _points(rng, n, lo, hi):
    return rng.uniform(lo, hi, n), rng.uniform(lo, hi, n)


def test_matches_reference_on_a_wall():
    elev = wall_grid(401, 401)
    ox, oy, d = 0.0, 400 * 30.0, 30.0
    rng = np.random.default_rng(SEED)
    extent = 400 * 30.0
    rx_x, rx_y = _points(rng, 2000, 0, extent)
    out_x = np.concatenate([rx_x, rng.uniform(-3000, 0, 25), rng.uniform(extent + 1, extent + 3000, 25)])
    out_y = np.concatenate([rx_y, rng.uniform(0, extent, 50)])
    tx_x = np.array([3000.0, 6000.0, 9000.0])
    tx_y = np.array([2500.0, 4000.0, 3000.0])
    ok, _ = _compare("wall", elev, ox, oy, d, -d, tx_x, tx_y, out_x, out_y, 30.0)
    assert (~ok).sum() >= 50


def test_matches_reference_on_a_fractal_surface():
    elev = fractal_grid(257, 257, SEED)
    elev[100:110, 120:130] = np.nan
    ox, oy, d = 0.0, 256 * 30.0, 30.0
    rng = np.random.default_rng(SEED)
    ext = 256 * 30.0
    tx_x, tx_y = _points(rng, 3, 0, ext)
    rx_x, rx_y = _points(rng, 600, -200, ext + 200)
    ok, _ = _compare("fractal all", elev, ox, oy, d, -d, tx_x, tx_y, rx_x, rx_y, 30.0)
    assert (~ok).any()
    n = 700
    px, py = _points(rng, n, 0, ext)
    qx, qy = _points(rng, n, 0, ext)
    ok, _ = _compare("fractal pairs", elev, ox, oy, d, -d, px, py, qx, qy, 30.0, pairing="pairs")
    assert (~ok).any()


def test_matches_reference_south_up():
    north = fractal_grid(257, 257, SEED)
    north[100:110, 120:130] = np.nan
    elev = np.ascontiguousarray(north[::-1])
    ox, oy, d = 0.0, 0.0, 30.0
    rng = np.random.default_rng(SEED)
    ext = 256 * 30.0
    tx_x, tx_y = _points(rng, 3, 0, ext)
    rx_x, rx_y = _points(rng, 600, -200, ext + 200)
    _compare("south-up", elev, ox, oy, d, d, tx_x, tx_y, rx_x, rx_y, 30.0)
    # the same ground points on the north-up copy give the same losses
    _, a = _compare("north", north, 0.0, ext, d, -d, tx_x, tx_y, rx_x, rx_y, 30.0)
    _, b = _compare("south", elev, ox, oy, d, d, tx_x, tx_y, rx_x, rx_y, 30.0)
    assert np.allclose(a.loss_db, b.loss_db, equal_nan=True, atol=0.01)


def test_matches_reference_with_rectangular_pixels():
    rows, cols = 257, 193
    elev = fractal_grid(rows, cols, SEED)
    elev[100:110, 120:130] = np.nan
    w, h = (cols - 1) * 20.0, (rows - 1) * 30.0
    ox, oy = 0.0, h
    rng = np.random.default_rng(SEED)
    tx_x = rng.uniform(0, w, 3)
    tx_y = rng.uniform(0, h, 3)
    rx_x = rng.uniform(-100, w + 100, 600)
    rx_y = rng.uniform(-100, h + 100, 600)
    ok, _ = _compare("rectangular", elev, ox, oy, 20.0, -30.0, tx_x, tx_y, rx_x, rx_y, 25.0)
    assert (~ok).any()


def test_half_step_lengths_round_to_even():
    elev = fractal_grid(64, 64, SEED)
    # whole-metre grid, 10 m pixels; whole-metre end points make the lengths exact
    args = (elev, 0.0, 630.0, 10.0, -10.0)
    p25, _ = reference_profile(*args, 100.0, 300.0, 125.0, 300.0, 10.0)  # 25 m = 2.5 steps -> 2
    p35, _ = reference_profile(*args, 100.0, 300.0, 135.0, 300.0, 10.0)  # 35 m = 3.5 steps -> 4
    assert len(p25) == 3 and len(p35) == 5
    for length in (25.0, 35.0):
        r = itm_sweep(elev, 0.0, 630.0, 10.0, -10.0, [100.0], [300.0], [100.0 + length], [300.0],
                      step_m=10.0, threads=1, **BASE)
        ref = reference_sweep(elev, 0.0, 630.0, 10.0, -10.0, [100.0], [300.0], [100.0 + length], [300.0],
                              step_m=10.0, **BASE)
        assert r.errors[0, 0] == 0
        assert r.loss_db[0, 0] == ref.loss_db[0, 0]
