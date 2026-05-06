import concurrent.futures
import math

import numpy as np

from itm_pybind import itm_p2p_loss_db


def _one_call() -> float:
    rng = np.linspace(0.0, 1.0, 256)
    prof = (100.0 + 10.0 * np.sin(np.pi * rng)).astype(np.float64)
    return itm_p2p_loss_db(
        terrain_profile_m=prof,
        distance_km=10.0,
        freq_mhz=450.0,
        tx_height_m=30.0,
        rx_height_m=2.0,
        polarization=1,
        climate=5,
    )


def test_concurrent_calls_match_serial_reference():
    """Native ITM releases the GIL; verify thread-safe, deterministic results under load.

    Wall-clock speedup vs serial is not asserted here: scheduling tens of thousands of
    tiny tasks in a ThreadPoolExecutor often loses to a tight serial loop due to Python
    overhead, even when native sections run in parallel.
    """
    ref = _one_call()
    n = 2_000
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda _: _one_call(), range(n)))
    for r in results:
        assert math.isclose(r, ref, rel_tol=0.0, abs_tol=1e-9)
