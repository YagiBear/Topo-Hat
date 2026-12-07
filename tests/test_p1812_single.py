"""p1812_bt_loss against the Python reference, field by field."""

import math
import pickle

import numpy as np
import pytest

from itm_pybind import ItmError, P1812Result, p1812_bt_loss

from .p1812_reference import bt_loss

TOL = 1e-9
FIELDS = (
    ("lb_db", "Lb"),
    ("lbfs_db", "Lbfs"),
    ("ld50_db", "Ld50"),
    ("lbulla_db", "Lbulla"),
    ("lbulls_db", "Lbulls"),
    ("ldsph_db", "Ldsph"),
    ("lba_db", "Lba"),
    ("lbs_db", "Lbs"),
    ("theta_mrad", "theta"),
)


def _both(d, h, r, zone, *, f=0.45, p=50.0, htg=30.0, hrg=2.0, pol=0, dn=45.0, n0=325.0, phi=40.0, pl=50.0,
          sigma_l=0.0, dct=500.0, dcr=500.0):  # fmt: skip
    got = p1812_bt_loss(d_km=d, h_m=h, r_m=r, zone=zone, freq_ghz=f, p_pct=p, tx_height_m=htg, rx_height_m=hrg,
                        polarization=pol, dn=dn, n0=n0, phi_path_deg=phi, pl_pct=pl, sigma_l_db=sigma_l,
                        dct_km=dct, dcr_km=dcr)  # fmt: skip
    ref_r = np.zeros(len(d)) if r is None else r
    ref_zone = np.full(len(d), 4) if zone is None else zone
    with np.errstate(all="ignore"):
        ref = bt_loss(f, p, d, h, ref_r, ref_zone, htg, hrg, pol + 1, dn, n0, phi, dct=dct, dcr=dcr, pl=pl, sigma_l=sigma_l)
    return got, ref


def _worst(got, ref):
    worst = 0.0
    for attr, key in FIELDS:
        a, b = getattr(got, attr), ref[key]
        assert math.isfinite(a), (attr, a)
        worst = max(worst, abs(a - b))
    assert got.path_type == ref["path_type"]
    return worst


def _profile(rng):
    length = 10 ** rng.uniform(math.log10(0.06), 2.0)
    n = int(round(10 ** rng.uniform(math.log10(3), math.log10(3000))))
    d = np.linspace(0.0, length, n)
    h = np.clip(rng.uniform(0, 1500) * 0.5 + np.cumsum(rng.normal(0, rng.uniform(1, 40), n)), 0, 1500)
    r = rng.uniform(0, 25, n)
    zone = np.empty(n, dtype=int)
    i = 0
    while i < n:
        run = int(rng.integers(1, max(2, n // 3) + 1))
        zone[i : i + run] = rng.choice([1, 3, 4])
        i += run
    return d, h, r, zone


def test_matches_reference_on_generated_profiles():
    rng = np.random.default_rng(1812)
    worst = 0.0
    for k in range(200):
        d, h, r, zone = _profile(rng)
        got, ref = _both(
            d, h, r, zone,
            f=float(rng.uniform(0.03, 6.0)),
            p=float(rng.choice([1.0, 10.0, 50.0])),
            htg=float(rng.uniform(1, 100)), hrg=float(rng.uniform(1, 30)),
            pol=int(k % 2),
            dn=float(rng.uniform(20, 80)), n0=float(rng.uniform(250, 400)),
            phi=float(rng.uniform(-80, 80)),
            pl=float(rng.choice([5.0, 50.0, 95.0])), sigma_l=float(rng.choice([0.0, 5.5])),
            dct=float(rng.uniform(0, 50)), dcr=float(rng.uniform(0, 50)),
        )  # fmt: skip
        worst = max(worst, _worst(got, ref))
        assert abs(got.lb_db - ref["Lb"]) <= TOL, k
    assert worst <= TOL


def test_none_means_no_clutter_and_inland():
    d = np.linspace(0, 20, 41)
    h = 100 + 30 * np.sin(d)
    got, ref = _both(d, h, np.zeros(41), np.full(41, 4))
    explicit = got
    none = p1812_bt_loss(d_km=d, h_m=h, freq_ghz=0.45, p_pct=50.0, tx_height_m=30.0, rx_height_m=2.0, polarization=0,
                         dn=45.0, n0=325.0, phi_path_deg=40.0)  # fmt: skip
    assert _worst(none, ref) <= TOL
    assert none.lb_db == explicit.lb_db


def test_flat_sea_path_is_finite():
    n = 50
    got, ref = _both(np.linspace(0, 10, n), np.zeros(n), np.zeros(n), np.ones(n, dtype=int), htg=10.0, hrg=5.0)
    assert math.isfinite(got.lb_db)
    assert _worst(got, ref) <= TOL


def test_three_point_path():
    got, ref = _both([0.0, 0.03, 0.06], [0.0, 0.0, 0.0], [0.0, 20.0, 0.0], [4, 4, 4], htg=10.0, hrg=5.0)
    assert math.isfinite(got.lb_db)
    assert _worst(got, ref) <= TOL


def test_extreme_clutter():
    n = 30
    d = np.linspace(0, 5, n)
    clutter = np.full(n, 100.0)
    clutter[[0, -1]] = 0.0
    got, ref = _both(d, np.full(n, 50.0), clutter, np.full(n, 4), htg=20.0, hrg=1.5)
    assert math.isfinite(got.lb_db)
    assert _worst(got, ref) <= TOL
    # a tall mast on the same ground, and a receiver at the shortest legal height
    got, ref = _both(d, np.full(n, 50.0), clutter, np.full(n, 3), htg=3000.0, hrg=1.0, pol=1)
    assert _worst(got, ref) <= TOL


@pytest.mark.parametrize("pol", [0, 1])
def test_p50_matches_reference(pol):
    rng = np.random.default_rng(50)
    for _ in range(5):
        d, h, r, zone = _profile(rng)
        got, ref = _both(d, h, r, zone, p=50.0, pol=pol, pl=95.0, sigma_l=5.5)
        assert abs(got.lb_db - ref["Lb"]) <= TOL


def test_result_is_read_only_picklable_and_printable():
    n = 20
    got, _ = _both(np.linspace(0, 10, n), np.full(n, 10.0), None, None)
    assert isinstance(got, P1812Result)
    assert got.path_type in (1, 2)
    with pytest.raises(AttributeError):
        got.lb_db = 1.0
    again = pickle.loads(pickle.dumps(got))
    for attr, _key in FIELDS:
        assert getattr(again, attr) == getattr(got, attr)
    assert again.path_type == got.path_type
    assert "P1812Result" in repr(got)


def test_structural_checks():
    base = dict(freq_ghz=0.45, p_pct=50.0, tx_height_m=30.0, rx_height_m=2.0, polarization=0, dn=45.0, n0=325.0,
                phi_path_deg=40.0)  # fmt: skip
    d = np.linspace(0, 10, 10)
    h = np.zeros(10)
    with pytest.raises(ValueError, match="same length"):
        p1812_bt_loss(d_km=d, h_m=h[:5], **base)
    with pytest.raises(ValueError, match="at least 3"):
        p1812_bt_loss(d_km=d[:2], h_m=h[:2], **base)
    with pytest.raises(ValueError, match="1-D"):
        p1812_bt_loss(d_km=d.reshape(2, 5), h_m=h.reshape(2, 5), **base)
    with pytest.raises(ValueError, match="non-finite"):
        p1812_bt_loss(d_km=d, h_m=np.where(d > 5, np.nan, 0.0), **base)
    with pytest.raises(ValueError, match="zone values must be 1, 3 or 4"):
        p1812_bt_loss(d_km=d, h_m=h, zone=np.full(10, 2), **base)
    with pytest.raises(ValueError, match="same length"):
        p1812_bt_loss(d_km=d, h_m=h, r_m=np.zeros(4), **base)
    with pytest.raises(TypeError):
        p1812_bt_loss(d_km=["a"] * 10, h_m=h, **base)


def test_non_finite_result_raises_itm_error():
    # Every argument is valid, but a path of 1e300 km overflows the model.
    with pytest.raises(ItmError) as exc:
        p1812_bt_loss(d_km=[0.0, 1.0, 1.0e300], h_m=np.zeros(3), freq_ghz=0.45, p_pct=50.0, tx_height_m=30.0,
                      rx_height_m=2.0, polarization=0, dn=45.0, n0=325.0, phi_path_deg=40.0)  # fmt: skip
    assert exc.value.code == 2004
