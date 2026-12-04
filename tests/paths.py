"""Shared terrain builders and base arguments for tests."""

import numpy as np

BASE = dict(freq_mhz=450.0, tx_height_m=30.0, rx_height_m=2.0, polarization=1, climate=5)


def flat(n=101, h=100.0):
    return np.full(n, h, dtype=np.float64)


def ridge():
    p = np.full(301, 100.0, dtype=np.float64)
    p[145:156] = 400.0
    return p
