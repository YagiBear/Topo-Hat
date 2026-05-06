import numpy as np
import pytest

from itm_pybind import itm_p2p_loss_db


def test_profile_too_short():
    with pytest.raises(ValueError):
        itm_p2p_loss_db(
            terrain_profile_m=np.array([1.0], dtype=np.float64),
            distance_km=1.0,
            freq_mhz=150.0,
            tx_height_m=10.0,
            rx_height_m=2.0,
            polarization=1,
            climate=5,
        )


def test_nan_profile():
    prof = np.array([1.0, np.nan, 3.0], dtype=np.float64)
    with pytest.raises(ValueError):
        itm_p2p_loss_db(
            terrain_profile_m=prof,
            distance_km=1.0,
            freq_mhz=150.0,
            tx_height_m=10.0,
            rx_height_m=2.0,
            polarization=1,
            climate=5,
        )


def test_bad_polarization():
    prof = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    with pytest.raises(ValueError):
        itm_p2p_loss_db(
            terrain_profile_m=prof,
            distance_km=2.0,
            freq_mhz=150.0,
            tx_height_m=10.0,
            rx_height_m=2.0,
            polarization=3,
            climate=5,
        )
