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
