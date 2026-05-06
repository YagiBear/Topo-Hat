"""NTIA maps CR variability to TLS via fixed median location (50%); verify bindings match."""

from __future__ import annotations

import math

import numpy as np
import pytest

from itm_pybind import itm_area_loss_db, itm_p2p_loss_db
from itm_pybind._native import itm_area_tls_loss_db, itm_p2p_tls_loss_db


@pytest.mark.parametrize("confidence_pct", [10, 50, 90])
@pytest.mark.parametrize("reliability_pct", [10, 50, 90, 99])
def test_p2p_cr_matches_tls_decomposition(confidence_pct: int, reliability_pct: int):
    rng = np.linspace(0.0, 1.0, 64)
    elev = (120.0 + 25.0 * np.sin(np.pi * rng)).astype(np.float64)
    kw = dict(
        terrain_profile_m=elev,
        distance_km=12.0,
        freq_mhz=410.0,
        tx_height_m=35.0,
        rx_height_m=4.0,
        polarization=1,
        climate=5,
        eps=15.0,
        sgm=0.005,
        ens0=301.0,
        mdvar=12,
    )
    cr = itm_p2p_loss_db(**kw, confidence_pct=confidence_pct, reliability_pct=reliability_pct)
    tls = itm_p2p_tls_loss_db(
        **kw,
        time_pct=float(reliability_pct),
        location_pct=50.0,
        situation_pct=float(confidence_pct),
    )
    assert math.isclose(cr, tls, rel_tol=0.0, abs_tol=1e-9)


@pytest.mark.parametrize("confidence_pct", [10, 50, 90])
@pytest.mark.parametrize("reliability_pct", [10, 50, 90, 99])
def test_area_cr_matches_tls_decomposition(confidence_pct: int, reliability_pct: int):
    kw = dict(
        distance_km=22.0,
        delta_h_m=15.0,
        tx_siting_criteria=1,
        rx_siting_criteria=0,
        freq_mhz=200.0,
        tx_height_m=12.0,
        rx_height_m=3.0,
        polarization=0,
        climate=5,
        eps=15.0,
        sgm=0.005,
        ens0=301.0,
        mdvar=12,
    )
    cr = itm_area_loss_db(**kw, confidence_pct=confidence_pct, reliability_pct=reliability_pct)
    tls = itm_area_tls_loss_db(
        **kw,
        time_pct=float(reliability_pct),
        location_pct=50.0,
        situation_pct=float(confidence_pct),
    )
    assert math.isclose(cr, tls, rel_tol=0.0, abs_tol=1e-9)


def test_p2p_cr_tls_on_synthetic_profiles():
    rng = np.random.default_rng(0)
    for _ in range(40):
        n_pts = int(rng.integers(16, 96))
        dist_km = float(rng.uniform(2.0, 80.0))
        base = float(rng.uniform(50.0, 400.0))
        kind = rng.integers(0, 4)
        x = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
        if kind == 0:
            elev = np.full(n_pts, base)
        elif kind == 1:
            elev = base + 80.0 * np.sin(np.pi * x)
        elif kind == 2:
            elev = base + 40.0 * (x > 0.5)
        else:
            elev = base + np.cumsum(rng.standard_normal(n_pts) * 3.0)

        freq_mhz = float(rng.uniform(150.0, 900.0))
        tx_h = float(rng.uniform(5.0, 80.0))
        rx_h = float(rng.uniform(1.5, 30.0))
        confidence = int(rng.choice([10, 50, 90]))
        reliability = int(rng.choice([10, 50, 90, 99]))

        kw = dict(
            terrain_profile_m=elev,
            distance_km=dist_km,
            freq_mhz=freq_mhz,
            tx_height_m=tx_h,
            rx_height_m=rx_h,
            polarization=1,
            climate=5,
            eps=15.0,
            sgm=0.005,
            ens0=301.0,
            mdvar=12,
        )
        cr = itm_p2p_loss_db(**kw, confidence_pct=confidence, reliability_pct=reliability)
        tls = itm_p2p_tls_loss_db(
            **kw,
            time_pct=float(reliability),
            location_pct=50.0,
            situation_pct=float(confidence),
        )
        assert math.isclose(cr, tls, rel_tol=0.0, abs_tol=1e-9)
