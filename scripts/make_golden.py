"""Record the results of the 0.1.0 build into tests/data/golden_0_1_0.json.

This was run once, against the untouched 0.1.0 build. The output file is
never regenerated: it is the fixed reference that later releases must match.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from itm_pybind import _native  # noqa: E402
from tests.golden_cases import golden_cases  # noqa: E402


def main() -> None:
    out = {}
    n_raise = {}
    n_ok = {}
    for case in golden_cases():
        fn = getattr(_native, case["function"])
        try:
            out[case["id"]] = float(fn(**case["kwargs"]))
            n_ok[case["function"]] = n_ok.get(case["function"], 0) + 1
        except RuntimeError:
            out[case["id"]] = {"raises": "RuntimeError"}
            n_raise[case["function"]] = n_raise.get(case["function"], 0) + 1
    path = ROOT / "tests" / "data" / "golden_0_1_0.json"
    path.write_text(json.dumps(out, indent=0, sort_keys=True) + "\n")
    print("numeric:", n_ok)
    print("raises:", n_raise)


if __name__ == "__main__":
    main()
