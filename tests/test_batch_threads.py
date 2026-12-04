import math
import os
import subprocess
import sys

import numpy as np
import pytest

from itm_pybind import itm_p2p_batch
from tests.paths import BASE, flat, pack, ridge, single


def random_batch(n=5000, seed=1202):
    """Mixed terrain, 2 to 200 samples, 0.05 to 150 km, per-path heights, about 2% deliberately bad paths."""
    rng = np.random.default_rng(seed)
    profiles = []
    for _ in range(n):
        m = int(rng.integers(2, 201))
        kind = int(rng.integers(0, 4))
        base = float(rng.uniform(0.0, 1500.0))
        x = np.arange(m, dtype=np.float64)
        if kind == 0:
            p = np.full(m, base)
        elif kind == 1:
            p = base + rng.uniform(5.0, 150.0) * np.sin(x * rng.uniform(0.02, 0.5))
        elif kind == 2:
            p = np.where(x < m // 2, base, base + rng.uniform(5.0, 300.0))
        else:
            p = base + np.cumsum(rng.normal(0.0, 8.0, m))
        profiles.append(p.astype(np.float64))
    kms = rng.uniform(0.05, 150.0, n)
    tx = rng.uniform(3.0, 100.0, n)
    rx = rng.uniform(1.0, 30.0, n)
    bad = rng.choice(n, size=max(1, n // 50), replace=False)
    for j, i in enumerate(bad):
        k = j % 4
        if k == 0:
            profiles[i] = profiles[i].copy()
            profiles[i][len(profiles[i]) // 2] = np.nan
        elif k == 1:
            profiles[i] = profiles[i][:1].copy()
        elif k == 2:
            kms[i] = 0.0
        else:
            tx[i] = 0.1
    return profiles, kms, tx, rx


def test_5000_random_paths_identical_to_single_calls_for_1_2_and_8_threads():
    profiles, kms, tx, rx = random_batch()
    flat_arr, offsets = pack(profiles)
    want = [single(p, kms[i], tx[i], rx[i]) for i, p in enumerate(profiles)]
    assert sum(1 for w in want if w[3] != 0) >= 50
    runs = [
        itm_p2p_batch(flat_arr, offsets, kms, **{**BASE, "tx_height_m": tx, "rx_height_m": rx}, threads=t)
        for t in (1, 2, 8)
    ]
    loss, warn, mode, err = runs[0]
    for i, (w_loss, w_warn, w_mode, w_err) in enumerate(want):
        if w_err == 0:
            assert (loss[i], warn[i], mode[i], err[i]) == (w_loss, w_warn, w_mode, 0)
        else:
            assert err[i] != 0 and math.isnan(loss[i]) and (w_err is None or err[i] == w_err)
    for other in runs[1:]:
        assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(other, runs[0]))


@pytest.mark.parametrize("threads", [0, 3, 64, 10000])
def test_thread_counts_at_the_edges(threads):
    flat_arr, offsets = pack([flat(), ridge(), flat(h=2000.0)])
    kms = np.array([5.0, 30.0, 10.0])
    want = itm_p2p_batch(flat_arr, offsets, kms, **BASE, threads=1)
    got = itm_p2p_batch(flat_arr, offsets, kms, **BASE, threads=threads)
    assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(got, want))


FORK_SCRIPT = """
import os, sys, numpy as np, itm_pybind
prof = np.tile(np.full(101, 100.0), 4000); off = np.arange(0, 4001 * 101, 101); km = np.full(4000, 5.0)
kw = dict(freq_mhz=450.0, tx_height_m=30.0, rx_height_m=2.0, polarization=1, climate=5, threads=8)
want = itm_pybind.itm_p2p_batch(prof, off, km, **kw).loss_db
pid = os.fork()
if pid == 0:
    got = itm_pybind.itm_p2p_batch(prof, off, km, **kw).loss_db
    os._exit(0 if np.array_equal(got, want) else 3)
_, status = os.waitpid(pid, 0)
print("ok" if os.waitstatus_to_exitcode(status) == 0 else "child failed")
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_batch_works_in_a_forked_child_and_exits_cleanly():
    r = subprocess.run(
        [sys.executable, "-W", "ignore::DeprecationWarning", "-c", FORK_SCRIPT],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert (r.returncode, r.stdout.strip(), r.stderr.strip()) == (0, "ok", "")
