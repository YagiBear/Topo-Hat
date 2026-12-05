"""Advisory benchmark: numpy sampling + itm_p2p_batch against itm_sweep.

Advisory only: never run in CI, and no test calls it. Appends rows to
benchmarks/sweep_timing.csv. Refuses to run on a busy machine unless --force.

    python scripts/benchmark_sweep.py [--force] [--radius-km 15] [--csv PATH]
"""

import argparse
import csv
import datetime
import os
import platform
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)  # so the tests package gives us the one sampler

import numpy as np  # noqa: E402

import itm_pybind  # noqa: E402
from tests.paths import BASE, pack  # noqa: E402
from tests.sweep_reference import fractal_grid, reference_profile  # noqa: E402

HEADER = ["date", "call", "threads", "paths", "elapsed_s", "us_per_path", "load_1m", "cpu_model", "notes"]
SEED = 20261205
SIZE = 1025
PIXEL_M = 30.0
STEP_M = 30.0
LOAD_LIMIT = 4.0
REPEATS = 3
THREAD_COUNTS = (1, 8)
CALL_BATCH = "numpy_sampling+itm_p2p_batch"
CALL_SWEEP = "itm_sweep"


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def build_case(radius_km):
    elev = fractal_grid(SIZE, SIZE, SEED)
    c = SIZE // 2
    tx_x = tx_y = c * PIXEL_M  # origin is the centre of pixel [0, 0]
    r_px = int(radius_km * 1000.0 // PIXEL_M)
    rows, cols = np.mgrid[c - r_px : c + r_px + 1, c - r_px : c + r_px + 1]
    keep = ((rows - c) ** 2 + (cols - c) ** 2) * PIXEL_M**2 <= (radius_km * 1000.0) ** 2
    keep &= ~((rows == c) & (cols == c))
    rx_x = cols[keep].astype(np.float64) * PIXEL_M
    rx_y = rows[keep].astype(np.float64) * PIXEL_M
    return elev, tx_x, tx_y, rx_x, rx_y


def run_batch(elev, tx_x, tx_y, rx_x, rx_y, threads):
    profiles = []
    dists = np.empty(len(rx_x))
    for i in range(len(rx_x)):
        p, d = reference_profile(elev, 0.0, 0.0, PIXEL_M, PIXEL_M, tx_x, tx_y, rx_x[i], rx_y[i], STEP_M)
        if p is None:
            raise RuntimeError("benchmark path has no terrain")
        profiles.append(p)
        dists[i] = d
    flat_arr, offsets = pack(profiles)
    return itm_pybind.itm_p2p_batch(flat_arr, offsets, dists, threads=threads, **BASE)


def run_sweep(elev, tx_x, tx_y, rx_x, rx_y, threads):
    return itm_pybind.itm_sweep(
        elev, 0.0, 0.0, PIXEL_M, PIXEL_M,
        np.array([tx_x]), np.array([tx_y]), rx_x, rx_y,
        step_m=STEP_M, threads=threads, **BASE,
    )


def best_of(fn, repeats):
    best = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="run even when the load is high")
    ap.add_argument("--radius-km", type=float, default=15.0)
    ap.add_argument("--csv", default=os.path.join(ROOT, "benchmarks", "sweep_timing.csv"))
    args = ap.parse_args()

    load = os.getloadavg()[0]
    if load >= LOAD_LIMIT and not args.force:
        print("load is too high for a benchmark (1-minute load %.2f)" % load, file=sys.stderr)
        return 3
    notes = "measured under load" if load >= LOAD_LIMIT else ""

    elev, tx_x, tx_y, rx_x, rx_y = build_case(args.radius_km)
    n = len(rx_x)
    print("paths: %d (radius %.1f km)" % (n, args.radius_km))

    a = run_batch(elev, tx_x, tx_y, rx_x, rx_y, 0)
    b = run_sweep(elev, tx_x, tx_y, rx_x, rx_y, 0)
    a_loss, b_loss = np.asarray(a.loss_db).ravel(), np.asarray(b.loss_db).ravel()
    a_err, b_err = np.asarray(a.errors).ravel(), np.asarray(b.errors).ravel()
    same_err = bool(np.array_equal(a_err, b_err))
    both = (a_err == 0) & (b_err == 0)
    worst = float(np.max(np.abs(a_loss[both] - b_loss[both]))) if both.any() else 0.0
    print("largest loss difference: %.6f dB; errors equal: %s" % (worst, same_err))
    if not same_err or worst > 0.01:
        print("batch and sweep disagree", file=sys.stderr)
        return 1

    new = not os.path.exists(args.csv) or os.path.getsize(args.csv) == 0
    os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
    model = cpu_model()
    with open(args.csv, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(HEADER)
        for name, fn in ((CALL_BATCH, run_batch), (CALL_SWEEP, run_sweep)):
            for th in THREAD_COUNTS:
                el = best_of(lambda: fn(elev, tx_x, tx_y, rx_x, rx_y, th), REPEATS)
                row = [
                    datetime.date.today().isoformat(), name, th, n,
                    "%.4f" % el, "%.3f" % (el / n * 1e6), "%.2f" % os.getloadavg()[0], model, notes,
                ]
                w.writerow(row)
                f.flush()
                print(",".join(str(x) for x in row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
