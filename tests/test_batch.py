import threading
import time

import numpy as np
import pytest

from itm_pybind import (
    ERROR__NON_FINITE_ELEVATION,
    ERROR__PATH_TOO_SHORT,
    ERROR__PROFILE_TOO_SHORT,
    ERROR__RX_TERMINAL_HEIGHT,
    ERROR__SURFACE_REFRACTIVITY_SMALL,
    ERROR__TX_TERMINAL_HEIGHT,
    BatchResult,
    itm_p2p_ex,
    itm_p2p_batch,
)
from tests.paths import BASE, flat, pack, ridge, single


def test_batch_equals_single_calls_and_keeps_order():
    profiles = [flat(), ridge(), flat(n=2), flat(h=2000.0), flat()]
    kms = np.array([5.0, 30.0, 12.0, 10.0, 0.5])
    flat_arr, offsets = pack(profiles)
    res = itm_p2p_batch(flat_arr, offsets, kms, **{**BASE, "tx_height_m": 10.0}, threads=1)
    assert [a.dtype for a in res] == [np.float64, np.uint32, np.uint8, np.int32]
    loss, warn, mode, err = res
    for i, p in enumerate(profiles):
        assert (loss[i], warn[i], mode[i], err[i]) == single(p, kms[i], 10.0, 2.0)


def test_bad_paths_get_codes_and_do_not_disturb_the_rest():
    nan_p = flat()
    nan_p[40] = np.nan
    profiles = [flat(), np.array([100.0]), nan_p, flat(), np.array([]), flat(), flat(), flat(h=5000.0), flat()]
    kms = np.array([5.0, 5.0, 5.0, 0.0, 5.0, np.nan, 5.0, 10.0, 5.0])
    tx = np.array([30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 0.1, 30.0, 30.0])
    rx = np.full(9, 2.0)
    flat_arr, offsets = pack(profiles)
    loss, warn, mode, err = itm_p2p_batch(
        flat_arr, offsets, kms, **{**BASE, "tx_height_m": tx, "rx_height_m": rx, "ens0": 250.0}, threads=1
    )
    assert list(err) == [
        0,
        ERROR__PROFILE_TOO_SHORT,
        ERROR__NON_FINITE_ELEVATION,
        ERROR__PATH_TOO_SHORT,
        ERROR__PROFILE_TOO_SHORT,
        ERROR__PATH_TOO_SHORT,
        ERROR__TX_TERMINAL_HEIGHT,
        ERROR__SURFACE_REFRACTIVITY_SMALL,
        0,
    ]
    bad = err != 0
    assert np.isnan(loss[bad]).all() and (warn[bad] == 0).all() and (mode[bad] == 0).all()
    assert loss[0] == loss[8] == single(flat(), 5.0, 30.0, 2.0, ens0=250.0)[0]


def test_rx_height_array_out_of_range_and_nan_are_per_path_errors():
    flat_arr, offsets = pack([flat()] * 3)
    _, _, _, err = itm_p2p_batch(
        flat_arr, offsets, np.full(3, 5.0), **{**BASE, "rx_height_m": np.array([2.0, 4000.0, np.nan])}, threads=1
    )
    assert list(err) == [0, ERROR__RX_TERMINAL_HEIGHT, ERROR__RX_TERMINAL_HEIGHT]


def test_absurd_elevations_end_as_an_error_not_a_number():
    flat_arr, offsets = pack([np.array([0.0, 1e300, 0.0, 1e300, 0.0]), flat()])
    loss, warn, _, err = itm_p2p_batch(flat_arr, offsets, np.array([5.0, 5.0]), **BASE, threads=1)
    assert list(err) == [1021, 0]
    assert np.isnan(loss[0]) and warn[0] == 0 and np.isfinite(loss[1])


@pytest.mark.parametrize(
    "change",
    [
        dict(tx_height_m=0.1),
        dict(rx_height_m=float("nan")),
        dict(freq_mhz=5.0),
        dict(mdvar=4),
        dict(polarization=3),
        dict(climate=9),
        dict(confidence_pct=0.0),
        dict(reliability_pct=100.0),
        dict(threads=-1),
        dict(tx_height_m=np.full(7, 30.0)),
        dict(rx_height_m=np.full((2, 2), 2.0)),
    ],
)
def test_bad_shared_arguments_raise_before_any_work(change):
    flat_arr, offsets = pack([flat()] * 3)
    with pytest.raises(ValueError):
        itm_p2p_batch(flat_arr, offsets, np.full(3, 5.0), **{**BASE, "threads": 1, **change})


@pytest.mark.parametrize(
    "offsets",
    [
        np.array([0, 101, 50]),
        np.array([0, 101, 500]),
        np.array([-1, 101, 202]),
        np.array([0.0, 101.0, 202.0]),
        np.array([], dtype=np.int64),
        np.array([[0, 101, 202]]),
        np.array([0, 101]),  # last one: n=1 but 2 distances
    ],
)
def test_bad_offsets_raise(offsets):
    with pytest.raises(ValueError):
        itm_p2p_batch(np.tile(flat(), 2), offsets, np.full(2, 5.0), **BASE, threads=1)


def test_input_forms():
    flat_arr, offsets = pack([flat() + np.arange(101) % 5] * 4)
    kms = np.full(4, 5.0)
    want = itm_p2p_batch(flat_arr, offsets, kms, **BASE, threads=1)
    for prof, off, d in [
        (flat_arr.astype(np.float32), offsets.astype(np.int32), list(kms)),
        (list(flat_arr), list(offsets), kms.astype(np.float32)),
        (np.repeat(flat_arr, 2)[::2], offsets.astype(np.uint16), kms),
    ]:
        got = itm_p2p_batch(prof, off, d, **BASE, threads=1)
        assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(got, want))


def test_empty_and_single():
    empty = itm_p2p_batch(np.array([]), np.array([0]), np.array([]), **BASE)
    assert [(a.shape, a.dtype) for a in empty] == [
        ((0,), np.float64),
        ((0,), np.uint32),
        ((0,), np.uint8),
        ((0,), np.int32),
    ]
    one = itm_p2p_batch(flat(), np.array([0, 101]), np.array([5.0]), **BASE)
    assert one.loss_db[0] == itm_p2p_ex(terrain_profile_m=flat(), distance_km=5.0, **BASE).loss_db
    assert one.errors[0] == 0 and isinstance(one, BatchResult)


def test_offsets_need_not_start_at_zero_or_cover_everything():
    arr = np.concatenate([np.full(10, 9999.0), flat(), np.full(10, 9999.0)])
    res = itm_p2p_batch(arr, np.array([10, 111]), np.array([5.0]), **BASE)
    assert res.loss_db[0] == itm_p2p_ex(terrain_profile_m=flat(), distance_km=5.0, **BASE).loss_db


def test_the_interpreter_lock_is_released_during_a_batch():
    flat_arr, offsets = pack([ridge()] * 20000)
    ticks, stop = [0], threading.Event()

    def spin():
        while not stop.is_set():
            ticks[0] += 1

    t = threading.Thread(target=spin)
    t.start()
    time.sleep(0.05)
    before = ticks[0]
    itm_p2p_batch(flat_arr, offsets, np.full(20000, 30.0), **BASE, threads=1)
    during = ticks[0] - before
    stop.set()
    t.join()
    assert during > 1000


@pytest.mark.parametrize(
    "over",
    [
        {"tx_height_m": "30"},
        {"rx_height_m": None},
        {"tx_height_m": ["30", "30", "30"]},
        {"distances_km": ["5", "5", "5"]},
    ],
)
def test_text_and_none_are_type_errors(over):
    flat_arr, offsets = pack([flat()] * 3)
    args = {"distances_km": np.full(3, 5.0), **BASE, **over}
    kms = args.pop("distances_km")
    with pytest.raises(TypeError):
        itm_p2p_batch(flat_arr, offsets, kms, **args, threads=1)


def test_numeric_height_forms_still_work_and_agree():
    flat_arr, offsets = pack([flat()] * 3)
    kms = np.full(3, 5.0)
    runs = [
        itm_p2p_batch(flat_arr, offsets, kms, **{**BASE, "tx_height_m": tx}, threads=1)
        for tx in (np.float64(30.0), 30, [30, 30, 30])
    ]
    for other in runs[1:]:
        assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(other, runs[0]))


@pytest.mark.parametrize(
    "over",
    [
        {"distances_km": np.array([5, 5, 5], dtype="m8[s]")},
        {"tx_height_m": np.array([30, 30, 30], dtype="M8[s]")},
    ],
)
def test_dates_and_time_spans_are_type_errors(over):
    flat_arr, offsets = pack([flat()] * 3)
    args = {"distances_km": np.full(3, 5.0), **BASE, **over}
    kms = args.pop("distances_km")
    with pytest.raises(TypeError):
        itm_p2p_batch(flat_arr, offsets, kms, **args, threads=1)


def test_bool_height_is_accepted_as_one():
    flat_arr, offsets = pack([flat()] * 3)
    kms = np.full(3, 5.0)
    a = itm_p2p_batch(flat_arr, offsets, kms, **{**BASE, "tx_height_m": True}, threads=1)
    b = itm_p2p_batch(flat_arr, offsets, kms, **{**BASE, "tx_height_m": 1.0}, threads=1)
    assert np.array_equal(a.loss_db, b.loss_db)
