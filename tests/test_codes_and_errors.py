import pickle
import re
from pathlib import Path

import pytest

import itm_pybind
from tests.paths import BASE, flat

INC = Path(__file__).resolve().parents[1] / "third_party" / "itm" / "include"


@pytest.mark.parametrize("header,prefix", [("Errors.h", "ERROR__"), ("Warnings.h", "WARN__")])
def test_constants_match_the_vendored_headers(header, prefix):
    found = re.findall(r"#define\s+(%s\w+)\s+(0x[0-9A-Fa-f]+|\d+)" % prefix, (INC / header).read_text())
    assert len(found) == (22 if prefix == "ERROR__" else 15)
    for name, value in found:
        assert getattr(itm_pybind, name) == int(value, 0)
        if prefix == "ERROR__":
            assert itm_pybind.error_name(int(value, 0)) == name
            assert len(itm_pybind.error_meaning(int(value, 0))) > 10


def test_topo_hat_codes():
    assert [
        itm_pybind.ERROR__TERRAIN_MISSING,
        itm_pybind.ERROR__PATH_TOO_SHORT,
        itm_pybind.ERROR__NON_FINITE_ELEVATION,
        itm_pybind.ERROR__PROFILE_TOO_SHORT,
        itm_pybind.ERROR__NON_FINITE_RESULT,
        itm_pybind.ERROR__INVALID_ZONE,
        itm_pybind.ERROR__INVALID_CLUTTER_HEIGHT,
    ] == [2000, 2001, 2002, 2003, 2004, 2005, 2006]
    assert itm_pybind.error_name(2003) == "ERROR__PROFILE_TOO_SHORT"
    assert itm_pybind.error_name(0) == "SUCCESS"
    assert itm_pybind.error_meaning(0) == "Successful execution"
    with pytest.raises(ValueError):
        itm_pybind.error_name(999)
    with pytest.raises(ValueError):
        itm_pybind.error_meaning(999)
    with pytest.raises(ValueError):
        itm_pybind.error_name(1)


def test_warning_names():
    assert itm_pybind.warning_names(0) == ()
    assert itm_pybind.warning_names(0x41) == ("WARN__TX_TERMINAL_HEIGHT", "WARN__PATH_DISTANCE_TOO_SMALL_2")
    assert itm_pybind.warning_names(0x8000) == ("WARN__UNKNOWN_0x8000",)


def test_mode_names():
    assert [itm_pybind.mode_name(m) for m in range(4)] == ["not_set", "line_of_sight", "diffraction", "troposcatter"]
    assert [itm_pybind.MODE__NOT_SET, itm_pybind.MODE__LINE_OF_SIGHT, itm_pybind.MODE__DIFFRACTION,
            itm_pybind.MODE__TROPOSCATTER] == [0, 1, 2, 3]


def test_ntia_failure_raises_a_named_error():
    with pytest.raises(itm_pybind.ItmError) as info:
        itm_pybind.itm_p2p_loss_db(terrain_profile_m=flat(h=5000.0), distance_km=10.0, **BASE, ens0=250.0)
    e = info.value
    assert isinstance(e, RuntimeError)
    assert (e.code, e.name) == (1021, "ERROR__SURFACE_REFRACTIVITY_SMALL")
    assert str(e) == f"ITM_P2P_CR failed: {e.name} (1021): {e.meaning}"
    back = pickle.loads(pickle.dumps(e))
    assert (back.code, back.name, back.meaning, back.warnings, str(back)) == (
        e.code, e.name, e.meaning, e.warnings, str(e))
