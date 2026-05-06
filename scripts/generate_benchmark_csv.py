#!/usr/bin/env python3
"""Generate docs/superpowers/perf/itm_pybind_synthetic_timing.csv (loss + native timing).

Run from repo root after ``pip install -e .``.

This records synthetic-case timing for the native extension only. The legacy Python
``itmlogic`` port is not a tight numeric reference for modern NTIA C++; parity is
validated against NTIA CSV fixtures in pytest.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from itm_pybind import itm_p2p_loss_db  # noqa: E402


def _synthetic_cases(rng: np.random.Generator, n_cases: int):
    for case_id in range(n_cases):
        n_pts = int(rng.integers(16, 128))
        dist_km = float(rng.uniform(2.0, 80.0))
        base = float(rng.uniform(50.0, 400.0))

        kind = rng.integers(0, 4)
        x = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
        if kind == 0:
            elev = np.full(n_pts, base)
        elif kind == 1:
            elev = base + 80.0 * np.sin(np.pi * x)
        elif kind == 2:
            elev = base + 40.0 * (x > 0.5)
        else:
            elev = base + np.cumsum(rng.standard_normal(n_pts) * 3.0)

        freq_mhz = float(rng.uniform(150.0, 900.0))
        tx_h = float(rng.uniform(5.0, 80.0))
        rx_h = float(rng.uniform(1.5, 30.0))
        confidence = int(rng.choice([10, 50, 90]))
        reliability = int(rng.choice([10, 50, 90, 99]))

        yield case_id, elev, dist_km, freq_mhz, tx_h, rx_h, confidence, reliability


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=500, help="number of synthetic profiles")
    ap.add_argument("--warm", type=int, default=20, help="timed repeats per case (average wall time)")
    ap.add_argument(
        "-o",
        "--output",
        type=Path,
        default=_REPO_ROOT / "docs/superpowers/perf/itm_pybind_synthetic_timing.csv",
    )
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "loss_db", "native_s_per_call"])

        for case_id, elev, dist_km, freq_mhz, tx_h, rx_h, confidence, reliability in _synthetic_cases(
            rng, args.cases
        ):
            kw = dict(
                terrain_profile_m=elev,
                distance_km=dist_km,
                freq_mhz=freq_mhz,
                tx_height_m=tx_h,
                rx_height_m=rx_h,
                polarization=1,
                climate=5,
                eps=15.0,
                sgm=0.005,
                ens0=301.0,
                confidence_pct=confidence,
                reliability_pct=reliability,
                mdvar=12,
            )

            loss_db = itm_p2p_loss_db(**kw)

            t0 = time.perf_counter()
            for _ in range(args.warm):
                itm_p2p_loss_db(**kw)
            native_s = (time.perf_counter() - t0) / args.warm

            w.writerow([case_id, f"{loss_db:.12g}", f"{native_s:.12g}"])

    print(f"Wrote {args.output} ({args.cases} rows)")


if __name__ == "__main__":
    main()
