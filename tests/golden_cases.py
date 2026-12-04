"""Deterministic input cases for the recorded 0.1.0 results.

Every input comes from index arithmetic and closed-form profiles with no
random generator, so the cases are rebuilt the same way on every run. Last-bit
differences between CPU architectures are absorbed by the test tolerance.
"""

import math

import numpy as np

FREQS = [30.0, 75.0, 150.0, 220.0, 450.0, 700.0, 900.0, 1500.0, 2000.0]
DISTS_KM = [0.2, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 60.0, 120.0, 250.0]
SAMPLES = [2, 3, 5, 11, 26, 51, 101, 201, 400]
HEIGHTS = [0.5, 1.5, 2.0, 10.0, 30.0, 75.0, 300.0, 1000.0, 3000.0]
MDVARS = [0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33]
PCTS = [1, 10, 50, 90, 99]
KINDS = ["flat", "sine", "step", "ridge", "high"]
EPS = [4.0, 15.0, 25.0, 81.0]
SGM = [0.001, 0.005, 0.02, 5.0]
ENS0 = [250.0, 301.0, 350.0, 400.0]


def make_profile(kind: str, n: int, base: float, amp: float) -> np.ndarray:
    idx = np.arange(n, dtype=np.float64)
    frac = idx / float(max(n - 1, 1))
    if kind == "flat":
        out = np.full(n, base, dtype=np.float64)
    elif kind == "sine":
        out = base + amp * np.sin(2.0 * math.pi * 3.0 * frac)
    elif kind == "step":
        out = np.where(frac < 0.5, base, base + amp)
    elif kind == "ridge":
        out = base + amp * np.exp(-(((frac - 0.45) / 0.05) ** 2))
    elif kind == "high":
        out = 2500.0 + 0.2 * amp * frac + 20.0 * np.sin(2.0 * math.pi * 7.0 * frac)
    else:
        raise ValueError(kind)
    return np.asarray(out, dtype=np.float64)


def _pick(seq, j, mult, shift):
    """Index arithmetic: any len(seq) consecutive j cover every item once.

    mult must be coprime to len(seq); the block term (j // len) shifts the
    pattern so that lists of equal length do not move in lockstep.
    """
    n = len(seq)
    return seq[(j * mult + (j // n) * shift) % n]


def _p2p_common(j):
    kind = _pick(KINDS, j, 2, 1)
    n = _pick(SAMPLES, j, 1, 2)
    base = _pick([0.0, 100.0, 450.0, 1200.0], j, 3, 1)
    amp = _pick([5.0, 30.0, 120.0, 400.0], j, 1, 1)
    return {
        "terrain_profile_m": make_profile(kind, n, base, amp),
        "distance_km": _pick(DISTS_KM, j, 3, 1),
        "freq_mhz": _pick(FREQS, j, 2, 4),
        "tx_height_m": _pick(HEIGHTS, j, 4, 3),
        "rx_height_m": _pick(HEIGHTS, j, 5, 7),
        "polarization": (j + j // 2) % 2,
        "climate": 1 + (j * 3 + (j // 7) * 2) % 7,
        "eps": _pick(EPS, j, 1, 1),
        "sgm": _pick(SGM, j, 3, 1),
        "ens0": _pick(ENS0, j, 1, 3),
        "mdvar": _pick(MDVARS, j, 5, 3),
    }


def _area_common(j):
    return {
        "distance_km": _pick(DISTS_KM, j, 3, 1),
        "delta_h_m": _pick([0.0, 10.0, 30.0, 90.0, 200.0, 500.0], j, 5, 1),
        "tx_siting_criteria": (j + j // 3) % 3,
        "rx_siting_criteria": (2 * j + j // 3 + j // 9) % 3,
        "freq_mhz": _pick(FREQS, j, 2, 4),
        "tx_height_m": _pick(HEIGHTS, j, 4, 3),
        "rx_height_m": _pick(HEIGHTS, j, 5, 7),
        "polarization": (j + j // 2) % 2,
        "climate": 1 + (j * 3 + (j // 7) * 2) % 7,
        "eps": _pick(EPS, j, 1, 1),
        "sgm": _pick(SGM, j, 3, 1),
        "ens0": _pick(ENS0, j, 1, 3),
        "mdvar": _pick(MDVARS, j, 5, 3),
    }


def golden_cases() -> list[dict]:
    cases = []
    for i in range(240):
        kw = _p2p_common(i)
        kw["confidence_pct"] = _pick(PCTS, i, 1, 0)
        kw["reliability_pct"] = _pick(PCTS, i, 3, 0)
        cases.append({"id": f"p2p-{i:03d}", "function": "itm_p2p_loss_db", "kwargs": kw})
    for i in range(60):
        kw = _p2p_common(i + 17)
        kw["time_pct"] = float(_pick(PCTS, i, 1, 0))
        kw["location_pct"] = float(_pick(PCTS, i, 2, 0))
        kw["situation_pct"] = float(_pick(PCTS, i, 3, 0))
        cases.append({"id": f"p2ptls-{i:03d}", "function": "itm_p2p_tls_loss_db", "kwargs": kw})
    for i in range(60):
        kw = _area_common(i)
        kw["confidence_pct"] = _pick(PCTS, i, 1, 0)
        kw["reliability_pct"] = _pick(PCTS, i, 3, 0)
        cases.append({"id": f"area-{i:03d}", "function": "itm_area_loss_db", "kwargs": kw})
    for i in range(40):
        kw = _area_common(i + 5)
        kw["time_pct"] = float(_pick(PCTS, i, 1, 0))
        kw["location_pct"] = float(_pick(PCTS, i, 2, 0))
        kw["situation_pct"] = float(_pick(PCTS, i, 3, 0))
        cases.append({"id": f"areatls-{i:03d}", "function": "itm_area_tls_loss_db", "kwargs": kw})
    return cases
