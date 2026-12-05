import concurrent.futures
import os
import subprocess
import sys

import numpy as np
import pytest

from itm_pybind import itm_sweep

from .paths import BASE
from .sweep_reference import fractal_grid

SEED = 20261205


def _case():
    elev = fractal_grid(257, 257, SEED)
    elev[100:110, 120:130] = np.nan
    ext = 256 * 30.0
    rng = np.random.default_rng(SEED)
    tx = rng.uniform(0, ext, (2, 3))
    rx = rng.uniform(-200, ext + 200, (2, 600))
    return (elev, 0.0, ext, 30.0, -30.0, tx[0], tx[1], rx[0], rx[1])


def _run(threads, case=None):
    return itm_sweep(*(case or _case()), step_m=30.0, threads=threads, **BASE)


def test_thread_counts_give_identical_arrays():
    runs = [_run(t) for t in (1, 2, 8)]
    assert (runs[0].errors != 0).any() and (runs[0].errors == 0).any()
    for other in runs[1:]:
        for a, b in zip(other, runs[0]):
            assert np.array_equal(a, b, equal_nan=True)


def test_thread_counts_at_the_edges():
    case = _case()
    case = case[:5] + tuple(a[:3] for a in case[5:])
    want = _run(1, case)
    for threads in (0, 64, 10000):
        got = _run(threads, case)
        assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(got, want))
    with pytest.raises(ValueError):
        _run(-1, case)


def test_sweep_releases_the_gil():
    case = _case()
    want = _run(1, case)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(lambda _: _run(1, case), range(8)))
    for r in results:
        assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(r, want))


FORK_SCRIPT = """
import os, sys, numpy as np, itm_pybind
from tests.sweep_reference import fractal_grid
elev = fractal_grid(257, 257, 20261205)
ext = 256 * 30.0
rng = np.random.default_rng(1)
tx = rng.uniform(0, ext, (2, 3)); rx = rng.uniform(0, ext, (2, 1500))
kw = dict(step_m=30.0, freq_mhz=450.0, tx_height_m=30.0, rx_height_m=2.0, polarization=1, climate=5, threads=8)
def run():
    return itm_pybind.itm_sweep(elev, 0.0, ext, 30.0, -30.0, tx[0], tx[1], rx[0], rx[1], **kw)
want = run()
pid = os.fork()
if pid == 0:
    got = run()
    os._exit(0 if all(np.array_equal(a, b, equal_nan=True) for a, b in zip(got, want)) else 3)
_, status = os.waitpid(pid, 0)
print("ok" if os.waitstatus_to_exitcode(status) == 0 else "child failed")
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_sweep_works_in_a_forked_child_and_exits_cleanly():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = subprocess.run([sys.executable, "-c", FORK_SCRIPT], capture_output=True, text=True, timeout=180, cwd=repo)
    assert (r.returncode, r.stdout.strip(), r.stderr.strip()) == (0, "ok", "")
