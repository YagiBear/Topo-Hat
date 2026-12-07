"""The Python P.1812-8 reference against the ITU validation set (optional, needs a download).

The set is the one that accompanies the py1812 reference implementation by Ivica Stevanovic
(OFCOM, Switzerland). It is not part of this repository. Download it and point the
environment variable TOPOHAT_P1812_VALIDATION_DIR at the folder that holds
``validation_profiles`` and ``validation_results``. Without the variable the test is skipped.
"""

import glob
import os

import numpy as np
import pytest

from .p1812_reference import bt_loss

VALIDATION_ENV = "TOPOHAT_P1812_VALIDATION_DIR"


def _parse_profile(path):
    with open(path, encoding="latin-1") as fh:
        lines = [line.rstrip("\n") for line in fh]
    params = {}
    for line in lines:
        if ":," in line:
            key, value = line.split(":,", 1)
            params[key.strip()] = value.split(",")[0]
    i0 = next(i for i, line in enumerate(lines) if line.startswith("{Begin of Profile}"))
    i1 = next(i for i, line in enumerate(lines) if line.startswith("{End of Profile}"))
    profile = np.array([[float(x) if x else np.nan for x in line.split(",")[:5]] for line in lines[i0 + 2 : i1]])
    m0 = next(i for i, line in enumerate(lines) if line.startswith("{Begin of Measurements}"))
    m1 = next(i for i, line in enumerate(lines) if line.startswith("{End of Measurements}"))
    return params, profile, [line.split(",") for line in lines[m0 + 1 : m1]]


def _log_value(path, key):
    with open(path, encoding="latin-1") as fh:
        for line in fh:
            if line.startswith(key):
                return float(line.split(",")[3])
    raise KeyError(f"{key!r} not in {path}")


def load_cases(directory):
    """One dict per measurement row: profile arrays, inputs and the expected Lb."""
    cases = []
    for path in sorted(glob.glob(os.path.join(directory, "validation_profiles", "*.csv"))):
        params, profile, rows = _parse_profile(path)
        name = os.path.splitext(os.path.basename(path))[0]
        d, h, _cov, clutter, zone = profile.T
        if not params.get("First Point TX or RX", "T").strip().upper().startswith("T"):
            d, h, clutter, zone = d[-1] - d[::-1], h[::-1], clutter[::-1], zone[::-1]
        clutter = np.nan_to_num(clutter, nan=0.0)
        for k, row in enumerate(rows):
            log = os.path.join(directory, "validation_results", f"{name}_{k}_log.csv")
            cases.append(
                dict(
                    name=f"{name}_{k}",
                    d=d, h=h, R=clutter, zone=zone.astype(int),
                    f_ghz=float(row[0]) / 1000.0,
                    htg=float(row[1]), hrg=float(row[3]),
                    pol=int(float(row[4])), p=float(row[14]),
                    dn=_log_value(log, "DN "),
                    n0=_log_value(log, "N0 "),
                    phi=_log_value(log, "phi (deg)"),
                    lb=_log_value(log, "Lb (dB)"),
                )
            )  # fmt: skip
    return cases


@pytest.mark.skipif(not os.environ.get(VALIDATION_ENV), reason=f"{VALIDATION_ENV} is not set")
def test_reference_matches_itu_cases():
    cases = load_cases(os.environ[VALIDATION_ENV])
    assert len(cases) == 63
    for c in cases:
        got = bt_loss(c["f_ghz"], c["p"], c["d"], c["h"], c["R"], c["zone"], c["htg"], c["hrg"],
                      c["pol"], c["dn"], c["n0"], c["phi"])["Lb"]  # fmt: skip
        assert abs(got - c["lb"]) <= 1e-6, (c["name"], got, c["lb"])


@pytest.mark.skipif(not os.environ.get(VALIDATION_ENV), reason=f"{VALIDATION_ENV} is not set")
def test_cpp_matches_itu_cases():
    from itm_pybind import p1812_bt_loss

    cases = load_cases(os.environ[VALIDATION_ENV])
    assert len(cases) == 63
    for c in cases:
        got = p1812_bt_loss(d_km=c["d"], h_m=c["h"], r_m=c["R"], zone=c["zone"], freq_ghz=c["f_ghz"], p_pct=c["p"],
                            tx_height_m=c["htg"], rx_height_m=c["hrg"], polarization=c["pol"] - 1, dn=c["dn"],
                            n0=c["n0"], phi_path_deg=c["phi"]).lb_db  # fmt: skip
        assert abs(got - c["lb"]) <= 1e-6, (c["name"], got, c["lb"])
