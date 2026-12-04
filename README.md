# itm-pybind

Python bindings for the [NTIA Irregular Terrain Model (ITM)](https://github.com/NTIA/itm), the radio path loss model from the US National Telecommunications and Information Administration. The extension releases the GIL while it computes, so threaded callers scale across cores, and it can predict many paths in one call.

The package does one job: it turns a terrain profile and radio settings into a basic transmission loss in dB. It does not read terrain files, project maps, model clutter or buildings, apply thresholds, use antenna patterns, or implement any other propagation model. You supply the profile.

## Install

```bash
pip install itm-pybind
```

Wheels are built for CPython 3.11, 3.12 and 3.13 on Linux x86_64 and aarch64 (manylinux). Until the first release is on PyPI, the same wheels are attached to each GitHub release. Other platforms build from source and are not tested. A source build needs CMake and a C++17 compiler.

From a source checkout:

```bash
pip install ".[test]"
```

## The four basic calls

All arguments are keywords. Heights are in metres, frequency in MHz, distances in km.

```python
import numpy as np
from itm_pybind import (
    itm_p2p_loss_db, itm_p2p_tls_loss_db, itm_area_loss_db, itm_area_tls_loss_db,
)

profile = np.full(101, 100.0)  # terrain elevation in metres above sea level
common = dict(freq_mhz=450.0, tx_height_m=30.0, rx_height_m=2.0, polarization=1, climate=5)

# Point to point, with confidence and reliability.
print(itm_p2p_loss_db(terrain_profile_m=profile, distance_km=5.0, **common))

# Point to point, with time, location and situation.
print(itm_p2p_tls_loss_db(
    terrain_profile_m=profile, distance_km=5.0,
    time_pct=50.0, location_pct=50.0, situation_pct=50.0, **common,
))

# Area prediction: no profile, a terrain irregularity (delta_h_m) instead.
print(itm_area_loss_db(
    distance_km=16.0, delta_h_m=90.0, tx_siting_criteria=0, rx_siting_criteria=0, **common,
))
print(itm_area_tls_loss_db(
    distance_km=16.0, delta_h_m=90.0, tx_siting_criteria=0, rx_siting_criteria=0,
    time_pct=50.0, location_pct=50.0, situation_pct=50.0, **common,
))
```

`polarization` is 0 for horizontal and 1 for vertical. `climate` is NTIA's radio climate number (1 to 7). `eps`, `sgm`, `ens0` and `mdvar` default to 15.0, 0.005, 301.0 and 12. `confidence_pct` and `reliability_pct` default to 50. They are percentages strictly between 0 and 100 and may have a fractional part, for example 97.5.

### Terrain profile contract

- `terrain_profile_m` is a 1-D sequence of terrain elevations in metres above sea level, evenly spaced along the path.
- With `N` samples and path length `distance_km`, the spacing is `distance_km * 1000 / (N - 1)` metres.
- A profile needs at least 2 samples and every value must be a finite number.

### Variability modes

The functions without `tls` use confidence and reliability. NTIA's own sample files use time, location and situation. The two are linked: time is the reliability, location is 50 (the median) and situation is the confidence. The tests check that the `tls` calls agree with this mapping.

## Point to point with detail: `itm_p2p_ex`

`itm_p2p_ex` takes the same arguments as `itm_p2p_loss_db` and returns a `P2PResult`, so you also get the warnings and some path geometry.

```python
import numpy as np
from itm_pybind import itm_p2p_ex, mode_name

result = itm_p2p_ex(
    terrain_profile_m=np.full(101, 100.0), distance_km=5.0,
    freq_mhz=450.0, tx_height_m=30.0, rx_height_m=2.0, polarization=1, climate=5,
)
print(result.loss_db)             # 112.00485824812483
print(result.warning_names)       # ()
print(mode_name(result.mode))     # line_of_sight
print(result.free_space_loss_db)  # 99.49365036222724
```

The attributes are read-only:

| Attribute | Meaning |
|---|---|
| `loss_db` | Basic transmission loss, dB |
| `warnings` | Bit mask of `WARN__*` flags |
| `warning_names` | The same warnings as a tuple of names |
| `mode` | Propagation mode: `MODE__LINE_OF_SIGHT` (1), `MODE__DIFFRACTION` (2) or `MODE__TROPOSCATTER` (3); `MODE__NOT_SET` is 0 |
| `d_hzn_tx_m`, `d_hzn_rx_m` | Horizon distance of the transmitter and receiver, metres |
| `theta_hzn_tx`, `theta_hzn_rx` | Horizon angle of the transmitter and receiver, radians |
| `delta_h_m` | Terrain irregularity of the path, metres |
| `free_space_loss_db` | Free-space loss for the same distance and frequency, dB |

`mode` is NTIA's distance-based propagation mode. NTIA picks it by comparing the path distance with the smooth-earth horizon distance, not by checking whether terrain blocks the path. A path blocked by a hill, but shorter than that horizon distance, still reports line of sight. For example, a 20 km path blocked by a 300 m ridge, with 30 m and 2 m antennas at 450 MHz, reports line of sight. Do not use `mode` to decide whether a path is obstructed.

## Many paths at once: `itm_p2p_batch`

`itm_p2p_batch` predicts many paths with one call. Frequency, polarization, climate and the other radio settings are shared by every path. Profiles are packed end to end in one array, and `offsets` marks where each path starts.

```python
import numpy as np
from itm_pybind import itm_p2p_batch, error_name

flat = np.full(101, 100.0)
profiles = np.concatenate([flat, flat + 50.0, flat[:1]])  # three paths, packed
offsets = np.array([0, 101, 202, 203])                    # n paths need n + 1 offsets
distances_km = np.array([5.0, 8.0, 3.0])

result = itm_p2p_batch(
    profiles, offsets, distances_km,
    freq_mhz=450.0, tx_height_m=30.0, rx_height_m=np.array([2.0, 2.0, 2.0]),
    polarization=1, climate=5,
)
print(result.loss_db)   # [112.00485825 120.51328923         nan]
print(result.errors)    # [   0    0 2003]
print(error_name(int(result.errors[2])))  # ERROR__PROFILE_TOO_SHORT
```

- Path `i` uses `profiles[offsets[i]:offsets[i + 1]]` and `distances_km[i]`. `offsets` must be integers (floats raise), must not be negative, must not decrease and must not run past the end of `profiles`.
- `tx_height_m` and `rx_height_m` are either one number for all paths or a 1-D array with one value per path.
- The result is a `BatchResult` named tuple, so you can unpack it or use the names. Each array has one value per path:

  | Field | dtype | Meaning |
  |---|---|---|
  | `loss_db` | float64 | Loss in dB; NaN for a failed path |
  | `warnings` | uint32 | Warning bit mask; 0 for a failed path |
  | `mode` | uint8 | Propagation mode; 0 for a failed path |
  | `errors` | int32 | 0 for a good path, otherwise an error code |

- A bad path never raises. It gets NaN loss, warnings 0, mode 0 and a non-zero code in `errors`, and the other paths are unaffected. Always check `errors` before you use `loss_db`.
- Arguments shared by the whole batch (frequency, polarization, climate, `mdvar`, percentages, `threads`) are checked first, and a bad value raises `ValueError` before any path runs.
- `threads=0` (the default) uses the machine's cores, at most 8. An explicit count is capped at 64, and a negative count raises. Threads are started for the call and joined before it returns; nothing keeps running afterwards. A batch of 32 paths or fewer runs on the calling thread. The GIL is released while the paths compute.

## Errors and warnings

Bad arguments raise `ValueError`, or `TypeError` when a value cannot be read as numbers. When NTIA itself reports an error, the call raises `ItmError`, a subclass of `RuntimeError`. It has these attributes:

- `code`: the error code
- `name`: for example `ERROR__SURFACE_REFRACTIVITY_SMALL`
- `meaning`: a one-line description
- `warnings`: the warning bit mask at the time of the failure

```python
import numpy as np
from itm_pybind import ItmError, itm_p2p_ex

try:
    itm_p2p_ex(
        terrain_profile_m=np.full(101, 5000.0), distance_km=10.0, freq_mhz=450.0,
        tx_height_m=30.0, rx_height_m=2.0, polarization=1, climate=5, ens0=250.0,
    )
except ItmError as err:
    print(err.code, err.name)  # 1021 ERROR__SURFACE_REFRACTIVITY_SMALL
```

The module exports every code as a constant (`ERROR__*`, `WARN__*`, `MODE__*`) and four helpers:

- `error_name(code)` and `error_meaning(code)`
- `warning_names(mask)`, which returns the names of the bits set in a mask
- `mode_name(mode)`

Codes 1000 to 1022 are NTIA's. This package adds these, which appear in the `errors` array of a batch:

| Code | Name | Meaning |
|---|---|---|
| 2000 | `ERROR__TERRAIN_MISSING` | Reserved. No call returns it yet. |
| 2001 | `ERROR__PATH_TOO_SHORT` | The path distance is not a finite number greater than zero |
| 2002 | `ERROR__NON_FINITE_ELEVATION` | The profile holds a value that is not a finite number |
| 2003 | `ERROR__PROFILE_TOO_SHORT` | The profile has fewer than 2 samples |
| 2004 | `ERROR__NON_FINITE_RESULT` | The model reported success but the loss is not a finite number |

## Predictions are estimates

ITM is a statistical model. Its predictions are estimates, not guarantees. The tests check that NTIA's reference cases are reproduced to within 0.1 dB; they say nothing about how close a prediction is to a measurement on your terrain.

## Maintenance

Maintained for the author's needs. Issues and pull requests are welcome; there is no support promise.

## Performance

Compared to calling `itmlogic` (a pure-Python ITM port) from Python on identical synthetic inputs (mixed terrain profiles, 16 to 127 samples), a Linux dev measurement showed roughly 30 times lower mean latency per call for this wrapper (about 5 µs against about 150 µs per call in one run). Numbers vary by CPU and batch shape; repeat with `pip install itmlogic` and your own harness. The timings are in `docs/superpowers/perf/itm_pybind_synthetic_timing.csv`, written by `scripts/generate_benchmark_csv.py`.

For `itm_p2p_batch`, on a 20-core Linux x86_64 machine under moderate load, a batch of 20,000 paths of 301 samples took 0.104 s on one thread and 0.015 s on eight threads (about 5 µs and 0.75 µs per path).

## Licence

The wrapper code is MIT licensed (see `LICENSE`). The vendored NTIA ITM source is a US Government work with its own terms in `third_party/itm/LICENSE.md`. See `THIRD_PARTY_NOTICES.md`.
