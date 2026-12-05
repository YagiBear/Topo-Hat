import numpy as np

from itm_pybind import MODE__DIFFRACTION, MODE__LINE_OF_SIGHT, itm_p2p_ex, itm_sweep

from .paths import BASE, flat, ridge
from .sweep_reference import reference_sweep


def test_wall_south_of_the_site_shadows_the_south():
    n, d = 341, 30.0
    ox, oy = -5100.0, 5100.0
    ys = oy - d * np.arange(n)
    elev = np.full((n, n), 100.0, dtype=np.float32)
    elev[(ys <= -1000.0) & (ys >= -1060.0), :] = 400.0  # 60 m thick, 300 m above the ground
    dist = np.array([2000.0, 3000.0, 4000.0, 5000.0])
    rx_x = np.zeros(8)
    rx_y = np.concatenate([-dist, dist])
    r = itm_sweep(elev, ox, oy, d, -d, [0.0], [0.0], rx_x, rx_y, step_m=30.0, **BASE)
    assert (r.errors == 0).all()
    loss = r.loss_db[0]
    margin = loss[:4] - loss[4:]
    # measured margins: about 10.3 dB at 2 km and 39.7 / 39.8 / 38.5 dB at 3 / 4 / 5 km, with every
    # path reported as line of sight; the nearest receiver has a 5 dB bar and the others 20 dB
    assert margin[0] >= 5.0, margin
    assert (margin[1:] >= 20.0).all(), margin
    ref = reference_sweep(elev, ox, oy, d, -d, [0.0], [0.0], rx_x, rx_y, step_m=30.0, **BASE)
    assert abs(ref.loss_db[0, 0] - r.loss_db[0, 0]) <= 0.01


def test_orientation_cannot_hide_a_flip():
    n, d = 341, 30.0
    ox, oy = -5100.0, 5100.0
    rr, cc = np.mgrid[0:n, 0:n]
    x = ox + d * cc
    y = oy - d * rr
    north_up = (100.0 + 500.0 * np.exp(-((x - 1500.0) ** 2 + (y - 1500.0) ** 2) / (2 * 300.0 ** 2))).astype(np.float32)
    south_up = np.ascontiguousarray(north_up[::-1])
    rng = np.random.default_rng(20261205)
    px = rng.uniform(-4000.0, 4000.0, 500)
    py = rng.uniform(-4000.0, 4000.0, 500)
    a = itm_sweep(north_up, ox, oy, d, -d, [0.0], [0.0], px, py, step_m=30.0, **BASE)
    b = itm_sweep(south_up, ox, -5100.0, d, d, [0.0], [0.0], px, py, step_m=30.0, **BASE)
    assert np.array_equal(a.errors, b.errors)
    assert np.allclose(a.loss_db, b.loss_db, rtol=0, atol=0.01, equal_nan=True)
    # behind the hill (north-east, on the line from the site) against the mirror points south-west
    t = np.array([3000.0, 3500.0, 4000.0, 4500.0, 5000.0]) / np.sqrt(2.0)
    for elev, oy_, dy in ((north_up, oy, -d), (south_up, -5100.0, d)):
        r = itm_sweep(elev, ox, oy_, d, dy, [0.0], [0.0], np.r_[t, -t], np.r_[t, -t], step_m=30.0, **BASE)
        assert (r.errors == 0).all()
        loss = r.loss_db[0]
        assert ((loss[:5] - loss[5:]) >= 10.0).all(), loss[:5] - loss[5:]


def test_mode_comes_through_from_the_kernel():
    # (a) ridge, 30 km: diffraction
    strip = np.vstack([ridge(), ridge()]).astype(np.float32)
    r = itm_sweep(strip, 0.0, 0.0, 100.0, -100.0, [0.0], [0.0], [30000.0], [0.0], step_m=100.0,
                  **{**BASE, "tx_height_m": 10.0, "rx_height_m": 2.0})
    want = itm_p2p_ex(terrain_profile_m=ridge(), distance_km=30.0, **{**BASE, "tx_height_m": 10.0, "rx_height_m": 2.0})
    assert r.errors[0, 0] == 0
    assert r.mode[0, 0] == MODE__DIFFRACTION == want.mode
    assert abs(r.loss_db[0, 0] - want.loss_db) <= 0.01
    # (b) flat, 5 km: line of sight
    strip = np.full((2, 101), 100.0, dtype=np.float32)
    r = itm_sweep(strip, 0.0, 0.0, 50.0, -50.0, [0.0], [0.0], [5000.0], [0.0], step_m=50.0, **BASE)
    want = itm_p2p_ex(terrain_profile_m=flat(), distance_km=5.0, **BASE)
    assert r.errors[0, 0] == 0
    assert r.mode[0, 0] == MODE__LINE_OF_SIGHT == want.mode
    assert abs(r.loss_db[0, 0] - 112.004858) <= 1e-6
