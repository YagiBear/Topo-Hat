import json
from pathlib import Path

import pytest

import itm_pybind
from tests.golden_cases import golden_cases

GOLDEN = json.loads((Path(__file__).parent / "data" / "golden_0_1_0.json").read_text())


@pytest.mark.parametrize("case", golden_cases(), ids=lambda c: c["id"])
def test_result_is_unchanged_since_0_1_0(case):
    expected = GOLDEN[case["id"]]
    fn = getattr(itm_pybind, case["function"])
    if isinstance(expected, dict):
        with pytest.raises(RuntimeError):
            fn(**case["kwargs"])
    else:
        assert abs(fn(**case["kwargs"]) - expected) <= 1e-6


def _group(name):
    return [c for c in golden_cases() if c["function"] == name]


def _vals(cases, key):
    return {c["kwargs"][key] for c in cases}


@pytest.mark.parametrize(
    "name",
    ["itm_p2p_loss_db", "itm_p2p_tls_loss_db", "itm_area_loss_db", "itm_area_tls_loss_db"],
)
def test_cases_cover_the_input_space(name):
    from tests.golden_cases import DISTS_KM, FREQS, HEIGHTS, MDVARS

    cases = _group(name)
    assert _vals(cases, "polarization") == {0, 1}
    assert _vals(cases, "climate") == set(range(1, 8))
    assert _vals(cases, "distance_km") == set(DISTS_KM)
    assert _vals(cases, "freq_mhz") == set(FREQS)
    assert _vals(cases, "tx_height_m") == set(HEIGHTS)
    assert _vals(cases, "rx_height_m") == set(HEIGHTS)
    assert _vals(cases, "mdvar") == set(MDVARS)
    if name.startswith("itm_area"):
        assert _vals(cases, "tx_siting_criteria") == {0, 1, 2}
        assert _vals(cases, "rx_siting_criteria") == {0, 1, 2}
    else:
        lens = {len(c["kwargs"]["terrain_profile_m"]) for c in cases}
        assert min(lens) == 2 and max(lens) == 400
        pairs = {(len(c["kwargs"]["terrain_profile_m"]), c["kwargs"]["tx_height_m"]) for c in cases}
        assert len(pairs) > (20 if name == "itm_p2p_loss_db" else 10)
