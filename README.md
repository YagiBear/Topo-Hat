# itm-pybind

Python bindings for the [NTIA ITS Irregular Terrain Model (ITM)](https://github.com/NTIA/itm) C++ library. The extension releases the GIL during native computation so multi-threaded callers can scale on CPU.

## Install

From a source checkout (requires CMake, a C++17 compiler, and Ninja recommended):

```bash
pip install -e ".[test]"
```

Prebuilt manylinux wheels for CPython 3.11 and 3.12 on x86_64 are produced in CI (see `.github/workflows/wheels.yml`).

## API

### Point-to-point (`confidence` / `reliability` variability)

```python
import numpy as np
from itm_pybind import itm_p2p_loss_db

elev_m_amsl = np.array([100.0, 101.0, 102.0], dtype=np.float64)
loss_db = itm_p2p_loss_db(
    terrain_profile_m=elev_m_amsl,
    distance_km=2.0,
    freq_mhz=450.0,
    tx_height_m=30.0,
    rx_height_m=2.0,
    polarization=1,
    climate=5,
)
```

### Terrain profile contract (PFL)

Inputs follow NTIA’s point-to-point profile layout:

- `terrain_profile_m` is a 1-D sequence of **terrain elevations in meters AMSL** with **uniform spacing** along the great-circle path.
- With `N = len(terrain_profile_m)` samples and path length `distance_km`, the implied sample spacing is  
  `(distance_km * 1000.0) / (N - 1)` meters.

Internally the wrapper builds NTIA’s `pfl[]` with `np = N - 1`, `delta_x` in meters, then `np + 3` elements total (`pfl[0..np+2]`). A vendored copy of NTIA ITM lives under `third_party/itm/` with small GCC/Linux patches; see `THIRD_PARTY_NOTICES.md`.

### Area prediction mode

```python
from itm_pybind import itm_area_loss_db

loss_db = itm_area_loss_db(
    distance_km=16.0,
    delta_h_m=0.0,
    tx_siting_criteria=0,
    rx_siting_criteria=0,
    freq_mhz=230.0,
    tx_height_m=10.0,
    rx_height_m=1.0,
    polarization=0,
    climate=5,
)
```

### Variability modes

- Public functions use **confidence / reliability** (`ITM_*_CR` in NTIA headers).
- NTIA’s sample CSV files use **time / location / situation** (`ITM_*_TLS`). Tests call TLS helpers exported from `itm_pybind._native`.

CR maps to TLS in NTIA as **time = reliability**, **location = 50** (median), **situation = confidence**. Pytest checks that `itm_*_loss_db` matches that decomposition against `*_tls_loss_db` on synthetic inputs.

Numeric truth tests use **NTIA’s own CSV fixtures** (≤ 0.1 dB). The third-party Python package `itmlogic` is an older port and can diverge by multiple dB from this C++ library on the same inputs, so it is not used as a reference here.

## Performance

Compared to calling **`itmlogic`** from Python on **identical synthetic inputs** (mixed terrain profiles, 16–127 samples, CR parameters), a Linux dev measurement showed roughly **~30× lower mean latency per call** for this native wrapper (~5 µs vs ~150 µs per invocation in one run; repeat with `pip install itmlogic` and your own harness—numbers vary by CPU and batch shape). The native path also avoids the heavy per-call interpreted stack (`qlrpfl` / `avar` / large `prop` dicts), so **CPU time and allocation churn** are typically far lower than a pure-Python ITM port.

Committed regression data: `docs/superpowers/perf/itm_pybind_synthetic_timing.csv` (from `scripts/generate_benchmark_csv.py`).

## Use from another project (e.g. Comm-Piler)

Treat **`itm-pybind`** like any other dependency.

**From GitHub (no PyPI release yet):** in Comm-Piler’s environment,

```bash
pip install "itm-pybind @ git+https://github.com/<your-user>/Topo-Hat.git@main"
```

Or in **`pyproject.toml`**:

```toml
dependencies = [
  "itm-pybind @ git+https://github.com/<your-user>/Topo-Hat.git@main",
]
```

Replace `<your-user>` with your GitHub username or org. Pin a tag or commit SHA instead of `@main` when you want reproducible builds.

**Local development:** from the Comm-Piler repo,

```bash
pip install -e "/absolute/path/to/Topo-Hat"
```

**Build note:** installs from Git/source need CMake, a C++17 toolchain, and Ninja (recommended). After you publish **manylinux wheels** from CI to GitHub Releases or PyPI, consumers can `pip install itm-pybind` without a compiler.

```python
from itm_pybind import itm_p2p_loss_db, itm_area_loss_db
```

## Platforms

Primary targets: Linux x86_64, Python 3.11 and 3.12. macOS and Windows builds are not part of the initial matrix.

## License

MIT for wrapper code. NTIA ITM upstream terms are in `third_party/itm/LICENSE.md`.
