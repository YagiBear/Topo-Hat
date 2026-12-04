import subprocess
import sys

SCRIPT = """
import concurrent.futures, numpy as np, itm_pybind
kw = dict(terrain_profile_m=np.full(101, 100.0), distance_km=5.0, freq_mhz=450.0, tx_height_m=30.0, rx_height_m=2.0, polarization=1, climate=5)
with concurrent.futures.ThreadPoolExecutor(8) as ex:
    out = list(ex.map(lambda _: itm_pybind.itm_p2p_loss_db(**kw), range(800)))
assert len(set(out)) == 1
print("ok")
"""


def test_import_call_from_8_threads_and_exit_cleanly():
    r = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=120)
    assert (r.returncode, r.stdout.strip(), r.stderr.strip()) == (0, "ok", "")
