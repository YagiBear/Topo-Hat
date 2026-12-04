"""Shared terrain builders and base arguments for tests."""

import math

import numpy as np

BASE = dict(freq_mhz=450.0, tx_height_m=30.0, rx_height_m=2.0, polarization=1, climate=5)


def flat(n=101, h=100.0):
    return np.full(n, h, dtype=np.float64)


def ridge():
    p = np.full(301, 100.0, dtype=np.float64)
    p[145:156] = 400.0
    return p


def pack(profiles):
    """Join profiles into one flat float64 array and the int64 offsets that cut it again."""
    offsets = np.zeros(len(profiles) + 1, dtype=np.int64)
    for i, p in enumerate(profiles):
        offsets[i + 1] = offsets[i] + len(p)
    flat_arr = np.concatenate([np.asarray(p, dtype=np.float64) for p in profiles]) if profiles else np.array([])
    return flat_arr, offsets


def single(profile, km, tx, rx, **over):
    """What one path should give: (loss, warnings, mode, error)."""
    from itm_pybind import ItmError, itm_p2p_ex

    try:
        r = itm_p2p_ex(terrain_profile_m=profile, distance_km=km, **{**BASE, "tx_height_m": tx, "rx_height_m": rx, **over})
        return r.loss_db, r.warnings, r.mode, 0
    except ItmError as e:
        return math.nan, 0, 0, e.code
    except ValueError:
        return math.nan, 0, 0, None  # the batch must report some non-zero code
