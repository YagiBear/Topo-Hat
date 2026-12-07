"""An independent numpy sampler for itm_sweep, written from the documented grid rules.

It shares no code with the extension. reference_sweep builds each profile here, then sends the
profiles through itm_p2p_batch, so a sweep must agree with "sample in numpy, then batch".
"""

import math

import numpy as np

import itm_pybind
from itm_pybind import BatchResult

_HEIGHT_MIN, _HEIGHT_MAX = 0.5, 3000.0


def _inside(fx, fy, rows, cols):
    return np.isfinite(fx) & np.isfinite(fy) & (fx >= 0) & (fx <= cols - 1) & (fy >= 0) & (fy <= rows - 1)


def _locate(origin_x, origin_y, pixel_dx, pixel_dy, x, y):
    return (np.asarray(x, dtype=np.float64) - origin_x) / pixel_dx, (np.asarray(y, dtype=np.float64) - origin_y) / pixel_dy


def point_is_inside(elev, origin_x, origin_y, pixel_dx, pixel_dy, x, y):
    rows, cols = elev.shape
    fx, fy = _locate(origin_x, origin_y, pixel_dx, pixel_dy, x, y)
    return bool(_inside(fx, fy, rows, cols))


def reference_profile(elev, origin_x, origin_y, pixel_dx, pixel_dy, x0, y0, x1, y1, step_m, min_intervals=1):
    """Heights along one path (float64), and the path length in km; None for the profile if any sample is missing."""
    rows, cols = elev.shape
    dx = x1 - x0
    dy = y1 - y0
    distance_m = float(np.hypot(dx, dy))
    intervals = max(min_intervals, int(np.rint(distance_m / step_m)))
    k = np.arange(intervals + 1, dtype=np.float64)
    frac = k / float(intervals)
    x = x0 + frac * dx
    y = y0 + frac * dy
    fx, fy = _locate(origin_x, origin_y, pixel_dx, pixel_dy, x, y)
    ok = _inside(fx, fy, rows, cols)
    distance_km = distance_m / 1000.0
    if not ok.all():
        return None, distance_km
    j0 = np.minimum(np.floor(fx), cols - 2).astype(np.int64)
    i0 = np.minimum(np.floor(fy), rows - 2).astype(np.int64)
    j1 = j0 + 1
    i1 = i0 + 1
    tx = fx - j0
    ty = fy - i0
    e00 = elev[i0, j0].astype(np.float64)
    e01 = elev[i0, j1].astype(np.float64)
    e10 = elev[i1, j0].astype(np.float64)
    e11 = elev[i1, j1].astype(np.float64)
    if np.isnan(e00 + e01 + e10 + e11).any():
        return None, distance_km
    top = e00 * (1 - tx) + e01 * tx
    bot = e10 * (1 - tx) + e11 * tx
    return top * (1 - ty) + bot * ty, distance_km


def _bad_height(h):
    return not (math.isfinite(h) and _HEIGHT_MIN <= h <= _HEIGHT_MAX)


def reference_sweep(elev, origin_x, origin_y, pixel_dx, pixel_dy, tx_x, tx_y, rx_x, rx_y, *,
                    step_m, pairing="all", tx_height_m, rx_height_m, **radio):
    tx_x, tx_y, rx_x, rx_y = (np.asarray(a, dtype=np.float64) for a in (tx_x, tx_y, rx_x, rx_y))
    if pairing == "all":
        n_tx, n_rx = len(tx_x), len(rx_x)
        ti = np.repeat(np.arange(n_tx), n_rx)
        ri = np.tile(np.arange(n_rx), n_tx)
        shape = (n_tx, n_rx)
    else:
        ti = ri = np.arange(len(tx_x))
        shape = (len(tx_x),)
    n = len(ti)
    txh = np.broadcast_to(np.asarray(tx_height_m, dtype=np.float64), (len(tx_x),))[ti]
    rxh = np.broadcast_to(np.asarray(rx_height_m, dtype=np.float64), (len(rx_x),))[ri]

    loss = np.full(n, np.nan)
    warnings = np.zeros(n, dtype=np.int32)
    mode = np.zeros(n, dtype=np.int8)
    errors = np.zeros(n, dtype=np.int32)

    good, profiles, dists = [], [], []
    for p in range(n):
        x0, y0, x1, y1 = tx_x[ti[p]], tx_y[ti[p]], rx_x[ri[p]], rx_y[ri[p]]
        if float(np.hypot(x1 - x0, y1 - y0)) < 1.0:
            errors[p] = itm_pybind.ERROR__PATH_TOO_SHORT
        elif _bad_height(txh[p]):
            errors[p] = itm_pybind.ERROR__TX_TERMINAL_HEIGHT
        elif _bad_height(rxh[p]):
            errors[p] = itm_pybind.ERROR__RX_TERMINAL_HEIGHT
        elif not (point_is_inside(elev, origin_x, origin_y, pixel_dx, pixel_dy, x0, y0)
                  and point_is_inside(elev, origin_x, origin_y, pixel_dx, pixel_dy, x1, y1)):
            errors[p] = itm_pybind.ERROR__TERRAIN_MISSING
        else:
            prof, km = reference_profile(elev, origin_x, origin_y, pixel_dx, pixel_dy, x0, y0, x1, y1, step_m)
            if prof is None:
                errors[p] = itm_pybind.ERROR__TERRAIN_MISSING
            else:
                good.append(p)
                profiles.append(prof)
                dists.append(km)

    if good:
        offsets = np.zeros(len(profiles) + 1, dtype=np.int64)
        for i, prof in enumerate(profiles):
            offsets[i + 1] = offsets[i] + len(prof)
        r = itm_pybind.itm_p2p_batch(
            np.concatenate(profiles), offsets, np.array(dists),
            tx_height_m=txh[good], rx_height_m=rxh[good], threads=1, **radio)
        idx = np.array(good)
        loss[idx] = r.loss_db
        warnings[idx] = r.warnings
        mode[idx] = r.mode
        errors[idx] = r.errors
    return BatchResult(loss.reshape(shape), warnings.reshape(shape), mode.reshape(shape), errors.reshape(shape))


def flat_grid(rows, cols, h):
    return np.full((rows, cols), h, dtype=np.float32)


def wall_grid(rows, cols, base=100.0, height=400.0, row_a=None, thickness=3):
    """Flat ground with an east-west wall `thickness` rows thick starting at row_a (default the middle)."""
    g = np.full((rows, cols), base, dtype=np.float32)
    a = rows // 2 if row_a is None else row_a
    g[a:a + thickness, :] = height
    return g


def hill_grid(rows, cols, base=100.0, height=500.0, sigma_px=None):
    sigma = (min(rows, cols) / 8.0) if sigma_px is None else sigma_px
    r, c = np.mgrid[0:rows, 0:cols]
    d2 = (r - (rows - 1) / 2.0) ** 2 + (c - (cols - 1) / 2.0) ** 2
    return (base + height * np.exp(-d2 / (2 * sigma ** 2))).astype(np.float32)


def fractal_grid(rows, cols, seed):
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(rows)[:, None]
    fx = np.fft.fftfreq(cols)[None, :]
    f2 = fx ** 2 + fy ** 2
    f2[0, 0] = 1.0
    amp = 1.0 / f2
    amp[0, 0] = 0.0
    spec = amp * np.exp(2j * np.pi * rng.random((rows, cols)))
    z = np.real(np.fft.ifft2(spec))
    z = (z - z.min()) / (z.max() - z.min())
    return (z * 800.0).astype(np.float32)
