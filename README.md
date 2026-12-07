# itm-pybind

Python bindings for two radio path loss models: the [NTIA Irregular Terrain Model (ITM)](https://github.com/NTIA/itm), from the US National Telecommunications and Information Administration, and Recommendation ITU-R P.1812-8. The extension releases the GIL while it computes, so threaded callers scale across cores, and it can predict many paths in one call.

The package does one job: it turns a terrain profile and radio settings into a basic transmission loss in dB. It does not read terrain files, project maps, model buildings, apply thresholds, use antenna patterns, or implement any propagation model other than these two. The ITM calls do not model clutter; the P.1812-8 calls take clutter heights from you. You supply the profile.

## Install

```bash
pip install itm-pybind
```

Wheels are built for CPython 3.11, 3.12 and 3.13 on Linux x86_64 and aarch64 (built in the manylinux_2_28 image, so they need glibc 2.28 or newer). Until the first release is on PyPI, the same wheels are attached to each GitHub release. Other platforms build from source and are not tested. A source build needs CMake and a C++17 compiler.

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

`eps`, `sgm`, `ens0` and `mdvar` default to 15.0, 0.005, 301.0 and 12. `confidence_pct` and `reliability_pct` default to 50. Values outside these ranges raise `ValueError`:

| Argument | Valid values |
|---|---|
| `tx_height_m`, `rx_height_m` | 0.5 to 3000 m |
| `freq_mhz` | 20 to 20000 MHz |
| `ens0` | 250 to 400 |
| `eps` | greater than 1 |
| `sgm` | greater than 0 |
| `confidence_pct`, `reliability_pct`, `time_pct`, `location_pct`, `situation_pct` | strictly between 0 and 100; may have a fractional part, for example 97.5 |
| `polarization` | 0 horizontal, 1 vertical |
| `climate` | 1 equatorial, 2 continental subtropical, 3 maritime subtropical, 4 desert, 5 continental temperate, 6 maritime temperate over land, 7 maritime temperate over sea |
| `mdvar` | 0 single message, 1 accidental, 2 mobile, 3 broadcast; adding 10 and/or 20 to one of these gives 10 to 13, 20 to 23 and 30 to 33, which are also accepted; see NTIA's ITM documentation for what the +10 and +20 variants do. Default 12 |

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
| `d_hzn_tx_m`, `d_hzn_rx_m` | NTIA's horizon distance for the transmitter and for the receiver, metres. On a line-of-sight path these are NTIA's smooth-earth estimates and can be longer than the path (for example 22.5 km on a 5 km flat path with a 30 m antenna) |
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
- `tx_height_m` and `rx_height_m` are either one number for all paths or a 1-D array with one value per path. A single number outside 0.5 to 3000 m raises `ValueError`. An element of an array that is not a finite number in that range fails only its own path: code 1000 (transmitter) or 1001 (receiver). For example, `tx_height_m=[0.1, 30.0]` on two paths gives `errors == [1000, 0]`.
- The result is a `BatchResult` named tuple, so you can unpack it or use the names. Each array has one value per path:

  | Field | dtype | Meaning |
  |---|---|---|
  | `loss_db` | float64 | Loss in dB; NaN for a failed path |
  | `warnings` | uint32 | Warning bit mask; 0 for a failed path |
  | `mode` | uint8 | Propagation mode; 0 for a failed path |
  | `errors` | int32 | 0 for a good path, otherwise an error code (see below) |

- A bad path does not raise. It gets NaN loss, warnings 0, mode 0 and a non-zero code in `errors`, and the other paths are unaffected. `errors` holds 0 for a good path, NTIA's code (1000 to 1022; there is no 1015), or one of this package's codes 2000 to 2006. Code 2000 comes only from the sweeps, and codes 2005 and 2006 only from `p1812_sweep`. Always check `errors` before you use `loss_db`.
- Everything shared by the whole batch is checked before any path runs, and a bad value raises `ValueError`, or `TypeError` when a value cannot be read as numbers. That covers the radio arguments (`freq_mhz`, `polarization`, `climate`, `eps`, `sgm`, `ens0`, `mdvar`), the percentages, `threads`, the shape and dtype of `profiles`, `offsets` and `distances_km`, the offsets themselves, and a single-number height.
- `threads=0` (the default) uses the number of cores the machine reports, at most 8. That number ignores CPU affinity and container limits, so pass an explicit `threads` inside a container with a CPU quota. An explicit count is capped at 64, and a negative count raises. Threads are started for the call and joined before it returns; nothing keeps running afterwards. A batch of 32 paths or fewer runs on the calling thread. The GIL is released while the paths compute.

## A whole grid at once: `itm_sweep`

`itm_sweep` predicts every path between some transmitters and some receivers over an elevation array. You give it the array and the coordinates. It cuts each terrain profile out of the array inside the call, then runs the model on it, on several threads, with the GIL released. It returns the same `BatchResult` as `itm_p2p_batch`.

```python
import numpy as np
from itm_pybind import itm_sweep

# A synthetic 201 x 201 surface with 30 m pixels. Heights are in metres.
rows, cols = np.mgrid[0:201, 0:201]
elevation = 100.0 + 20.0 * np.sin(rows / 15.0) * np.cos(cols / 11.0)

# One transmitter at the centre of the array, every pixel centre as a receiver.
tx_x, tx_y = np.array([3000.0]), np.array([3000.0])
rx_x = (cols * 30.0).ravel().astype(float)
rx_y = (rows * 30.0).ravel().astype(float)

result = itm_sweep(
    elevation, 0.0, 0.0, 30.0, 30.0,   # origin_x, origin_y, pixel_dx, pixel_dy
    tx_x, tx_y, rx_x, rx_y,
    step_m=30.0, tx_height_m=30.0, rx_height_m=2.0,
    freq_mhz=450.0, polarization=1, climate=5,
)
print(result.loss_db.shape)           # (1, 40401)
print(np.count_nonzero(result.errors), result.errors.max())  # 1 2001: the zero-length path
```

The grid:

- `elevation` is a 2-D array in metres, at least 2 x 2. It is rounded to float32, which keeps heights to within 0.0005 m up to 8,000 m. NaN means missing terrain. Infinity (or a value too large for float32) raises `ValueError`.
- `elevation[row, col]` has its centre at `x = origin_x + col * pixel_dx`, `y = origin_y + row * pixel_dy`. So `(origin_x, origin_y)` is the centre of pixel `[0, 0]`. `pixel_dx` must be greater than zero. `pixel_dy` is any non-zero number: make it negative when row 0 is the north edge.
- All coordinates are metres on one flat plane. The package does no map projection: give it coordinates in a local metric plane.
- Heights are bilinear between pixel centres. A point outside the rectangle of the outer pixel centres has no terrain. A sample also has no terrain when any of the four pixel centres around it is NaN, even one that adds nothing to its height.
- A path is sampled every `step_m` metres: the nearest whole number of steps, at least one, with halves rounded to the even number. Both end points are always samples.

The call:

- `tx_x`, `tx_y`, `rx_x` and `rx_y` are 1-D arrays of finite numbers. `tx_x` and `tx_y` must have the same length, and so must `rx_x` and `rx_y`.
- `pairing="all"` (the default) predicts every transmitter to every receiver. Each result array has shape `(n_tx, n_rx)`, and path `t * n_rx + r` runs from transmitter `t` to receiver `r`. `pairing="pairs"` predicts transmitter `i` to receiver `i`: the arrays have shape `(n,)`, and there must be as many transmitters as receivers.
- At most 50,000,000 paths in one call. `step_m` must also be large enough that the array's diagonal needs at most 10,000,000 samples per path.
- `tx_height_m` and `rx_height_m` are one number for every path, or a 1-D array with one value per transmitter and per receiver (per path with `pairing="pairs"`). As in the batch, a bad element fails only its own path, with code 1000 or 1001.
- The radio arguments, the percentages and `threads` work as in `itm_p2p_batch`, and the same checks apply.
- A bad path does not raise. Its loss is NaN and its code is in `errors`. Besides the codes of the batch, a sweep reports 2000 when the path has no terrain, and 2001 when the path is under 1 m long. A path from a point to itself is code 2001. Always check `errors` before you use `loss_db`.

As in the batch, `mode` is chosen by distance, not by obstruction. Do not use it to decide whether a path is blocked.

## P.1812-8: `p1812_bt_loss` and `p1812_sweep`

Implements Recommendation ITU-R P.1812-8 (09/2025). Developed against, but not derived from, the py1812 reference implementation by Ivica Stevanovic (OFCOM, Switzerland).

P.1812 is a second model, beside ITM. It predicts the basic transmission loss Lb, in dB, of a terrestrial point-to-area path from 30 MHz to 6 GHz. The result is the loss that is not exceeded for `p_pct` percent of the time and `pl_pct` percent of the locations. The two calls mirror the ITM calls: `p1812_bt_loss` takes one profile, like `itm_p2p_ex`, and `p1812_sweep` takes an elevation array, like `itm_sweep`.

Not included: building entry loss, the alternative method of Attachment 3 of the Recommendation, and conversion to field strength.

### One profile: `p1812_bt_loss`

```python
import numpy as np
from itm_pybind import p1812_bt_loss

d_km = np.linspace(0.0, 10.0, 101)    # distance from the transmitter, km
h_m = 100.0 + 20.0 * np.sin(d_km)     # made-up terrain, metres above sea level
r_m = np.full(101, 10.0)              # made-up clutter height, metres

result = p1812_bt_loss(
    d_km=d_km, h_m=h_m, r_m=r_m, freq_ghz=0.45, p_pct=50.0,
    tx_height_m=30.0, rx_height_m=2.0, polarization=1,
    dn=50.0, n0=325.0, phi_path_deg=45.0,   # example values only
    pl_pct=90.0, sigma_l_db=5.5,
)
print(result.lb_db)                    # 149.54751372035034
print(result.path_type, result.theta_mrad)  # 2 16.500761185022917
```

All arguments are keywords. Values outside the ranges below raise `ValueError`.

| Argument | Meaning and valid values |
|---|---|
| `d_km` | Distance from the transmitter, km. A 1-D array that starts at 0 and strictly increases. At least 3 points |
| `h_m` | Terrain height at each point, metres above sea level. Same length as `d_km` |
| `r_m` | Representative clutter height at each point, metres, each in [0, 100]; see Table 2 of the Recommendation. `None` (the default) means no clutter |
| `zone` | Radio-climatic zone at each point: 1 sea, 3 coastal land, 4 inland. `None` (the default) means all inland |
| `freq_ghz` | 0.03 to 6 GHz |
| `p_pct` | Percentage of time, 1 to 50 |
| `tx_height_m`, `rx_height_m` | Antenna height above ground, 1 to 3000 m (the `itm_*` calls allow 0.5 to 3000 m) |
| `polarization` | 0 horizontal, 1 vertical (the same convention as the `itm_*` calls) |
| `dn` | Average radio-refractivity lapse rate through the lowest 1 km, N-units/km, 0 to 156.9 |
| `n0` | Sea-level surface refractivity, N-units, 200 to 450 |
| `phi_path_deg` | Latitude of the path centre, degrees, -90 to 90 |
| `pl_pct` | Percentage of locations, 1 to 99. Default 50 |
| `sigma_l_db` | Location standard deviation, dB, 0 to 30. Default 0. You supply it, including any height factor |
| `dct_km`, `dcr_km` | Distance over land from the transmitter and from the receiver to the coast, along the path, km. Default 500. A terminal over sea counts as 0 |

- `dn`, `n0` and `phi_path_deg` describe the radio climate. You read `dn` and `n0` at the path centre from the digital maps that come with Recommendation ITU-R P.1812 on the ITU-R web page for the Recommendation (the files `DN50.TXT` and `N050.TXT`). The maps are not shipped with this package.
- No location term is added when `sigma_l_db` is 0, when `pl_pct` is 50, or when the receiver is over sea.
- The surface-height method of section 3.2.2 of the Recommendation needs no extra code: pass the surface height minus the terrain height as `r_m`.
- The call raises `ItmError` (code 2004) when the loss is not a finite number.

The result is a `P1812Result`. Its attributes are read-only, and all losses are in dB:

| Attribute | Meaning |
|---|---|
| `lb_db` | Basic transmission loss Lb, the final result |
| `lbfs_db` | Free-space loss for the path |
| `ld50_db` | Diffraction loss that the median (50 %) path gets: the delta-Bullington method with a spherical-earth term |
| `lbulla_db` | Bullington diffraction loss of the actual profile |
| `lbulls_db` | Bullington diffraction loss of the smooth profile, with no terrain or clutter |
| `ldsph_db` | Spherical-earth diffraction loss |
| `lba_db` | Loss from ducting and layer reflection |
| `lbs_db` | Loss from troposcatter |
| `path_type` | 1 line of sight, 2 transhorizon |
| `theta_mrad` | Path angular distance, milliradians |

### A whole grid at once: `p1812_sweep`

`p1812_sweep` works like `itm_sweep` and returns the same `BatchResult`. The geometry, the pairing (`"all"` or `"pairs"`), the limits (50,000,000 paths; 10,000,000 samples per path), `threads` and the release of the GIL are the same.

```python
import numpy as np
from itm_pybind import p1812_sweep

# A synthetic 201 x 201 surface with 30 m pixels. Heights are in metres.
rows, cols = np.mgrid[0:201, 0:201]
elevation = 100.0 + 20.0 * np.sin(rows / 15.0) * np.cos(cols / 11.0)
clutter = np.full(elevation.shape, 10.0, dtype=np.float32)  # made-up clutter height, metres
zone = np.full(elevation.shape, 4, dtype=np.uint8)          # all inland

result = p1812_sweep(
    elevation, 0.0, 0.0, 30.0, 30.0,   # origin_x, origin_y, pixel_dx, pixel_dy
    np.array([3000.0]), np.array([3000.0]),
    (cols * 30.0).ravel().astype(float), (rows * 30.0).ravel().astype(float),
    step_m=30.0, tx_height_m=30.0, rx_height_m=2.0,
    freq_ghz=0.45, p_pct=50.0, polarization=1,
    dn=50.0, n0=325.0, phi_path_deg=45.0,   # example values only
    clutter_height=clutter, zone=zone,
)
print(result.loss_db.shape)                                  # (1, 40401)
print(np.count_nonzero(result.errors), result.errors.max())  # 1 2001: the zero-length path
```

- A path is sampled every `step_m` metres, in at least 2 intervals (3 samples). Elevation is bilinear between pixel centres. The clutter height and the zone come from the pixel nearest to each sample.
- `clutter_height` and `zone` must have the same shape as `elevation`. `None` means no clutter and all inland. Only the pixels that a path samples matter.
- `zone` may be any numeric array. A uint8 array is read as it is, with no copy. Any other dtype is converted through a temporary float64 copy (8 bytes per pixel) before it is narrowed. Values 1, 3 and 4 are kept, NaN means missing (code 2000), and any other value is invalid (code 2005).
- `dn`, `n0` and `phi_path_deg` are single values for the whole call. Pass the values for the middle of your area. `pl_pct`, `sigma_l_db`, `dct_km` and `dcr_km` are single values too.
- `tx_height_m` and `rx_height_m` must be in 1 to 3000 m. A bad element of a height array fails only its own path, with code 1000 or 1001.
- In the result, `loss_db` is Lb, `mode` holds the path type (1 line of sight, 2 transhorizon) and `warnings` is 0.
- A bad path does not raise. Its loss is NaN and its code is in `errors`. Always check `errors` before you use `loss_db`. The codes are:
  - 2000, 2001, 1000, 1001 and 2004, as for the other sweeps.
  - 2005 `ERROR__INVALID_ZONE`: a zone value on the path is not 1, 3 or 4.
  - 2006 `ERROR__INVALID_CLUTTER_HEIGHT`: a clutter height on the path is negative or above 100 m.
  A NaN clutter height or zone gives 2000.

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

Codes 1000 to 1022 are NTIA's (there is no 1015). `itm_p2p_ex` raises them as `ItmError`; a batch or a sweep reports them in `errors`, together with a failed per-path height (1000 for the transmitter, 1001 for the receiver). This package adds these codes:

| Code | Name | Meaning |
|---|---|---|
| 2000 | `ERROR__TERRAIN_MISSING` | Returned by `itm_sweep` and `p1812_sweep` only: an end point or a sample of the path is outside the array, or a sample has a NaN among the four pixel centres around it. `p1812_sweep` also returns it for a NaN clutter height or zone |
| 2001 | `ERROR__PATH_TOO_SHORT` | The path is too short. For a single or batch call: the distance is not a finite number greater than zero. For a sweep: the path is under 1 m long |
| 2002 | `ERROR__NON_FINITE_ELEVATION` | The profile holds a value that is not a finite number |
| 2003 | `ERROR__PROFILE_TOO_SHORT` | The profile has fewer than 2 samples |
| 2004 | `ERROR__NON_FINITE_RESULT` | The model reported success but the loss is not a finite number. A guard: `itm_p2p_ex` and `p1812_bt_loss` would raise it as `ItmError`; a batch or a sweep reports it in `errors` |
| 2005 | `ERROR__INVALID_ZONE` | A zone value is not 1 (sea), 3 (coastal land) or 4 (inland). Returned by `p1812_sweep` only. |
| 2006 | `ERROR__INVALID_CLUTTER_HEIGHT` | A clutter height is negative or above 100 m. Returned by `p1812_sweep` only. |

## Predictions are estimates

ITM and P.1812 are statistical models. Their predictions are estimates, not guarantees. The tests check that NTIA's reference cases are reproduced to within 0.1 dB; they say nothing about how close a prediction is to a measurement on your terrain.

## Maintenance

Maintained for the author's needs. Issues and pull requests are welcome; there is no support promise.

## Performance

Compared to calling `itmlogic` (a pure-Python ITM port) from Python on identical synthetic inputs (mixed terrain profiles, 16 to 127 samples), a Linux dev measurement showed roughly 30 times lower mean latency per call for this wrapper (about 5 µs against about 150 µs per call in one run). Numbers vary by CPU and batch shape; repeat with `pip install itmlogic` and your own harness. The committed file `benchmarks/itm_pybind_synthetic_timing.csv`, written by `scripts/generate_benchmark_csv.py`, holds timings of this package's native calls only; it does not contain the comparison numbers.

For `itm_p2p_batch`, on a 20-core Linux x86_64 machine under moderate load, a batch of 20,000 paths of 301 samples took 0.104 s on one thread and 0.015 s on eight threads (about 5 µs and 0.75 µs per path).

For `itm_sweep`, the test was a 1025 x 1025 fractal surface with 30 m pixels, one transmitter at the centre, and every pixel centre within 15 km as a receiver (785,348 paths), with a 30 m step. The machine was a 13th Gen Intel Core i9-13900HK with 20 logical CPUs, Linux and CPython 3.12. The timings were measured under load: the machine was shared, and its 1-minute load average was 6.6 to 10.5 during the run (that includes the benchmark's own threads). The baseline cut each profile with numpy in a plain Python loop over the paths, then called `itm_p2p_batch`.

| Call | 1 thread | 8 threads |
|---|---|---|
| numpy sampling + `itm_p2p_batch` | 52.7 µs per path | 45.4 µs per path |
| `itm_sweep` | 9.8 µs per path | 1.8 µs per path |

The baseline cuts profiles in a Python loop, so part of the gap is Python overhead and not the model itself. Numbers vary by CPU and load. The rows are in `benchmarks/sweep_timing.csv`, written by `scripts/benchmark_sweep.py`. The older file `benchmarks/itm_pybind_synthetic_timing.csv` (see above) holds the timings of the single calls.

## Licence

The wrapper code is MIT licensed (see `LICENSE`). The vendored NTIA ITM source is a US Government work with its own terms in `third_party/itm/LICENSE.md`. See `THIRD_PARTY_NOTICES.md`.
