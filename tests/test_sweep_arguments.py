import numpy as np
import pytest

import itm_pybind
from itm_pybind import (
    ERROR__PATH_TOO_SHORT,
    ERROR__RX_TERMINAL_HEIGHT,
    ERROR__TERRAIN_MISSING,
    ERROR__TX_TERMINAL_HEIGHT,
    BatchResult,
    itm_sweep,
)

ROWS = COLS = 60
PIXEL = 100.0
TOP = (ROWS - 1) * PIXEL  # y of row 0 for the north-up grid below


def args(**over):
    """A valid north-up call on a flat 100 m grid: pixel (i, j) is centred at x = 100 j, y = 5900 - 100 i."""
    base = dict(
        elevation=np.full((ROWS, COLS), 100.0, dtype=np.float32),
        origin_x=0.0,
        origin_y=TOP,
        pixel_dx=PIXEL,
        pixel_dy=-PIXEL,
        tx_x=np.array([1000.0]),
        tx_y=np.array([4000.0]),
        rx_x=np.array([3000.0]),
        rx_y=np.array([4000.0]),
        step_m=100.0,
        tx_height_m=30.0,
        rx_height_m=2.0,
        freq_mhz=450.0,
        polarization=1,
        climate=5,
        threads=1,
    )
    base.update(over)
    return base


def one(**over):
    """Run a one-path call and return (loss, warnings, mode, error) of that path."""
    r = itm_sweep(**args(pairing="pairs", **over))
    return r.loss_db[0], r.warnings[0], r.mode[0], r.errors[0]


def test_a_valid_call_works():
    r = itm_sweep(**args())
    assert isinstance(r, BatchResult)
    assert r.errors.tolist() == [[0]]
    assert np.isfinite(r.loss_db[0, 0])


BAD = [
    # (rule, overrides, exception)
    ("elevation 1-D", dict(elevation=np.zeros(10, dtype=np.float32)), ValueError),
    ("elevation 3-D", dict(elevation=np.zeros((3, 3, 3), dtype=np.float32)), ValueError),
    ("elevation 1 row", dict(elevation=np.zeros((1, 5), dtype=np.float32)), ValueError),
    ("elevation 1 column", dict(elevation=np.zeros((5, 1), dtype=np.float32)), ValueError),
    ("elevation +inf", dict(elevation=np.where(np.arange(9).reshape(3, 3) == 4, np.inf, 1.0)), ValueError),
    ("elevation -inf", dict(elevation=np.where(np.arange(9).reshape(3, 3) == 4, -np.inf, 1.0)), ValueError),
    pytest.param(
        "elevation beyond float32",
        dict(elevation=np.full((3, 3), 1e300)),
        ValueError,
        marks=pytest.mark.filterwarnings("ignore:overflow encountered in cast:RuntimeWarning"),
    ),
    ("elevation text", dict(elevation="abc"), TypeError),
    ("origin_x nan", dict(origin_x=float("nan")), ValueError),
    ("origin_x inf", dict(origin_x=float("inf")), ValueError),
    ("origin_y nan", dict(origin_y=float("nan")), ValueError),
    ("origin_y inf", dict(origin_y=float("-inf")), ValueError),
    ("pixel_dx nan", dict(pixel_dx=float("nan")), ValueError),
    ("pixel_dx inf", dict(pixel_dx=float("inf")), ValueError),
    ("pixel_dx zero", dict(pixel_dx=0.0), ValueError),
    ("pixel_dx negative", dict(pixel_dx=-100.0), ValueError),
    ("pixel_dy nan", dict(pixel_dy=float("nan")), ValueError),
    ("pixel_dy inf", dict(pixel_dy=float("inf")), ValueError),
    ("pixel_dy zero", dict(pixel_dy=0.0), ValueError),
    ("tx_x 2-D", dict(tx_x=np.zeros((1, 1))), ValueError),
    ("rx_y 2-D", dict(rx_y=np.zeros((1, 1))), ValueError),
    ("tx_x and tx_y lengths differ", dict(tx_x=np.array([1000.0, 1100.0])), ValueError),
    ("rx_x and rx_y lengths differ", dict(rx_y=np.array([4000.0, 4100.0])), ValueError),
    ("tx_x nan", dict(tx_x=np.array([np.nan])), ValueError),
    ("tx_y inf", dict(tx_y=np.array([np.inf])), ValueError),
    ("rx_x nan", dict(rx_x=np.array([np.nan])), ValueError),
    ("rx_y -inf", dict(rx_y=np.array([-np.inf])), ValueError),
    ("tx_x text", dict(tx_x=["a"]), TypeError),
    ("rx_x scalar", dict(rx_x=3000.0), ValueError),
    ("step_m nan", dict(step_m=float("nan")), ValueError),
    ("step_m inf", dict(step_m=float("inf")), ValueError),
    ("step_m zero", dict(step_m=0.0), ValueError),
    ("step_m negative", dict(step_m=-5.0), ValueError),
    ("diagonal over step_m above 10 million", dict(step_m=1e-4), ValueError),
    ("pairing unknown", dict(pairing="every"), ValueError),
    ("pairing wrong case", dict(pairing="ALL"), ValueError),
    ("pairs with different counts", dict(pairing="pairs", tx_x=np.zeros(2), tx_y=np.zeros(2)), ValueError),
    ("tx height scalar too low", dict(tx_height_m=0.1), ValueError),
    ("tx height scalar too high", dict(tx_height_m=3001.0), ValueError),
    ("rx height scalar nan", dict(rx_height_m=float("nan")), ValueError),
    ("tx height 2-D", dict(tx_height_m=np.full((1, 1), 30.0)), ValueError),
    ("tx height wrong length", dict(tx_height_m=np.full(2, 30.0)), ValueError),
    ("rx height wrong length", dict(rx_height_m=np.full(3, 2.0)), ValueError),
    ("rx height text", dict(rx_height_m="2"), TypeError),
    ("freq out of range", dict(freq_mhz=0.0), ValueError),
    ("polarization", dict(polarization=2), ValueError),
    ("climate", dict(climate=9), ValueError),
    ("eps", dict(eps=0.5), ValueError),
    ("mdvar", dict(mdvar=99), ValueError),
    ("confidence", dict(confidence_pct=0.0), ValueError),
    ("reliability", dict(reliability_pct=100.0), ValueError),
    ("threads negative", dict(threads=-1), ValueError),
]


@pytest.mark.parametrize(
    "rule,over,exc",
    BAD,
    ids=[b.values[0] if hasattr(b, "values") else b[0] for b in BAD],
)
def test_each_bad_argument_raises_before_work(rule, over, exc):
    with pytest.raises(exc):
        itm_sweep(**args(**over))


def test_a_two_by_two_array_works():
    # pixel centres at x = 0, 100 and y = 100, 0; whole-metre coordinates on the four centres and the middle
    elev = np.array([[100.0, 110.0], [120.0, 130.0]], dtype=np.float32)
    r = itm_sweep(
        elevation=elev,
        origin_x=0.0,
        origin_y=100.0,
        pixel_dx=100.0,
        pixel_dy=-100.0,
        tx_x=np.array([0.0]),
        tx_y=np.array([0.0]),
        rx_x=np.array([0.0, 100.0, 0.0, 100.0, 50.0]),
        rx_y=np.array([100.0, 100.0, 0.0, 0.0, 50.0]),
        step_m=10.0,
        tx_height_m=30.0,
        rx_height_m=2.0,
        freq_mhz=450.0,
        polarization=1,
        climate=5,
        threads=1,
    )
    # the receiver on the transmitter's own centre is a zero-length path; the other four are valid
    assert r.errors.tolist() == [[0, 0, ERROR__PATH_TOO_SHORT, 0, 0]]
    assert np.isfinite(r.loss_db[0, [0, 1, 3, 4]]).all()


def test_per_path_heights_have_the_length_of_their_own_side():
    # "all": tx heights per transmitter, rx heights per receiver
    r = itm_sweep(
        **args(
            tx_x=np.array([1000.0, 1100.0, 1200.0]),
            tx_y=np.full(3, 4000.0),
            rx_x=np.array([3000.0, 3100.0]),
            rx_y=np.full(2, 4000.0),
            tx_height_m=np.array([30.0, 0.1, 30.0]),
            rx_height_m=np.array([2.0, 5000.0]),
        )
    )
    assert r.errors.tolist() == [
        [0, ERROR__RX_TERMINAL_HEIGHT],
        [ERROR__TX_TERMINAL_HEIGHT, ERROR__TX_TERMINAL_HEIGHT],
        [0, ERROR__RX_TERMINAL_HEIGHT],
    ]


def test_empty_inputs_give_empty_arrays_of_the_right_shape_and_dtype():
    none = np.zeros(0)
    two = dict(tx_x=np.array([1000.0, 1100.0]), tx_y=np.array([4000.0, 4000.0]))
    cases = [
        (dict(tx_x=none, tx_y=none, rx_x=np.array([3000.0] * 5), rx_y=np.array([4000.0] * 5)), (0, 5)),
        (dict(**two, rx_x=none, rx_y=none), (2, 0)),
        (dict(tx_x=none, tx_y=none, rx_x=none, rx_y=none), (0, 0)),
        (dict(tx_x=none, tx_y=none, rx_x=none, rx_y=none, pairing="pairs"), (0,)),
    ]
    for over, shape in cases:
        r = itm_sweep(**args(**over))
        for arr, dt in zip(r, (np.float64, np.uint32, np.uint8, np.int32)):
            assert arr.shape == shape
            assert arr.dtype == dt


def test_shapes_for_all_and_pairs():
    r = itm_sweep(
        **args(
            tx_x=np.linspace(500, 900, 3),
            tx_y=np.full(3, 4000.0),
            rx_x=np.linspace(2000, 3000, 5),
            rx_y=np.full(5, 4000.0),
        )
    )
    assert [a.shape for a in r] == [(3, 5)] * 4
    assert r.errors.sum() == 0
    r = itm_sweep(
        **args(
            pairing="pairs",
            tx_x=np.linspace(500, 900, 4),
            tx_y=np.full(4, 4000.0),
            rx_x=np.linspace(2000, 3000, 4),
            rx_y=np.full(4, 4000.0),
        )
    )
    assert [a.shape for a in r] == [(4,)] * 4


def test_all_mode_index_is_transmitter_major():
    tx_x = np.array([1000.0, 1500.0])
    rx_x = np.array([3000.0, 3500.0, 4000.0])
    r = itm_sweep(**args(tx_x=tx_x, tx_y=np.full(2, 4000.0), rx_x=rx_x, rx_y=np.full(3, 4000.0)))
    for t in range(2):
        for k in range(3):
            single = itm_sweep(
                **args(
                    pairing="pairs",
                    tx_x=tx_x[t : t + 1],
                    tx_y=[4000.0],
                    rx_x=rx_x[k : k + 1],
                    rx_y=[4000.0],
                )
            )
            assert r.loss_db[t, k] == single.loss_db[0]


def test_cap_counts_paths_not_points():
    n_tx, n_rx = 8000, 7000
    x = np.full(n_tx, 1000.0)
    with pytest.raises(ValueError, match="56000000"):
        itm_sweep(**args(tx_x=x, tx_y=np.full(n_tx, 4000.0), rx_x=np.full(n_rx, 3000.0), rx_y=np.full(n_rx, 4000.0)))
    r = itm_sweep(
        **args(
            pairing="pairs",
            tx_x=x,
            tx_y=np.full(n_tx, 4000.0),
            rx_x=np.full(n_tx, 3000.0),
            rx_y=np.full(n_tx, 4000.0),
            threads=2,
        )
    )
    assert r.loss_db.shape == (n_tx,)
    assert r.errors.sum() == 0


def test_float64_elevation_is_rounded_to_float32():
    rng = np.random.default_rng(3)
    elev64 = 100.123456789 + rng.random((ROWS, COLS)) * 50.0
    a = itm_sweep(**args(elevation=elev64))
    b = itm_sweep(**args(elevation=elev64.astype(np.float32)))
    assert np.array_equal(a.loss_db, b.loss_db)
    assert a.errors.tolist() == b.errors.tolist() == [[0]]


def test_path_under_1m_is_2001():
    assert one(tx_x=[1000.0], tx_y=[4000.0], rx_x=[1000.5], rx_y=[4000.0])[3] == 2001
    assert one(tx_x=[1000.0], tx_y=[4000.0], rx_x=[1000.3], rx_y=[4000.4])[3] == 2001
    loss, warn, mode, err = one(tx_x=[1000.0], tx_y=[4000.0], rx_x=[1000.5], rx_y=[4000.0])
    assert np.isnan(loss) and warn == 0 and mode == 0
    # exactly 1 m is not under 1 m: it goes on to the model (which may or may not accept it, but not as 2001)
    assert one(tx_x=[1000.0], tx_y=[4000.0], rx_x=[1001.0], rx_y=[4000.0])[3] != 2001


def test_zero_length_path_is_2001():
    assert one(tx_x=[1000.0], tx_y=[4000.0], rx_x=[1000.0], rx_y=[4000.0])[3] == 2001


def test_2001_wins_over_height_and_position_errors():
    got = one(tx_x=[-9000.0], tx_y=[4000.0], rx_x=[-9000.0], rx_y=[4000.0], tx_height_m=np.array([0.1]))
    assert got[3] == 2001


def test_point_outside_is_2000():
    assert one(tx_x=[-50.0])[3] == ERROR__TERRAIN_MISSING
    assert one(rx_x=[9000.0])[3] == ERROR__TERRAIN_MISSING
    assert one(rx_y=[-1.0])[3] == ERROR__TERRAIN_MISSING
    assert one(tx_y=[TOP + 1.0])[3] == ERROR__TERRAIN_MISSING


def test_a_nan_pixel_in_the_middle_of_a_path_is_2000():
    elev = np.full((ROWS, COLS), 100.0, dtype=np.float32)
    elev[10, 20] = np.nan  # row 10 is y = 4900; column 20 is x = 2000
    assert one(elevation=elev, tx_y=[4900.0], rx_y=[4900.0], rx_x=[3000.0])[3] == ERROR__TERRAIN_MISSING


def test_nan_corner_with_zero_weight_is_2000():
    # The receiver is exactly on the centre of pixel (10, 10): x = 1000, y = 5900 - 1000 = 4900.
    # Its cell has corners (10, 10), (10, 11), (11, 10), (11, 11); the NaN at (10, 11) has weight zero.
    elev = np.full((ROWS, COLS), 100.0, dtype=np.float32)
    elev[10, 11] = np.nan
    path = dict(tx_x=[1000.0], tx_y=[4000.0], rx_x=[1000.0], rx_y=[4900.0])
    assert one(elevation=elev, **path)[3] == ERROR__TERRAIN_MISSING
    elev[10, 11] = 100.0
    elev[30, 30] = np.nan  # far from the path
    assert one(elevation=elev, **path)[3] == 0


def test_point_on_the_outer_centre_is_inside():
    corner = dict(tx_x=[5000.0], tx_y=[1000.0])
    for rx in ([5900.0, 0.0], [0.0, 0.0], [0.0, 5900.0], [5900.0, 5900.0]):
        assert one(rx_x=[rx[0]], rx_y=[rx[1]], **corner)[3] == 0, rx
    assert one(rx_x=[5900.001], rx_y=[0.0], **corner)[3] == ERROR__TERRAIN_MISSING
    assert one(rx_x=[5900.0], rx_y=[-0.001], **corner)[3] == ERROR__TERRAIN_MISSING


def test_per_path_height_out_of_range_is_1000_or_1001():
    n = 6
    r = itm_sweep(
        **args(
            pairing="pairs",
            tx_x=np.full(n, 1000.0),
            tx_y=np.full(n, 4000.0),
            rx_x=np.full(n, 3000.0),
            rx_y=np.full(n, 4000.0),
            tx_height_m=np.array([30.0, 0.1, 30.0, 4000.0, np.nan, 0.1]),
            rx_height_m=np.array([2.0, 2.0, 0.1, 2.0, 2.0, 0.1]),
        )
    )
    assert r.errors.tolist() == [
        0,
        ERROR__TX_TERMINAL_HEIGHT,
        ERROR__RX_TERMINAL_HEIGHT,
        ERROR__TX_TERMINAL_HEIGHT,
        ERROR__TX_TERMINAL_HEIGHT,
        ERROR__TX_TERMINAL_HEIGHT,
    ]
    assert np.isnan(r.loss_db[1:]).all()
    assert (r.warnings[1:] == 0).all() and (r.mode[1:] == 0).all()
    assert np.isfinite(r.loss_db[0])


def test_error_meaning_2001():
    assert itm_pybind.error_meaning(2001) == (
        "Path distance is too short: not a finite number greater than zero (single and batch calls), "
        "or under 1 m (sweep)"
    )
