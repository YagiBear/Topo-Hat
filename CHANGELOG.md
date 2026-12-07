# Changelog

## 0.4.0 (unreleased)

### Added

- Added `p1812_bt_loss` and `p1812_sweep` (ITU-R P.1812-8).
- `p1812_bt_loss` returns the basic transmission loss of one profile, with the intermediate losses, as a `P1812Result`. `p1812_sweep` does the same for every path over an elevation array, like `itm_sweep`, and returns a `BatchResult`.
- New per-path error codes for `p1812_sweep`: 2005 (`ERROR__INVALID_ZONE`, a zone value is not 1, 3 or 4) and 2006 (`ERROR__INVALID_CLUTTER_HEIGHT`, a clutter height is negative or above 100 m). A NaN clutter height or zone gives 2000.
- The README has a section on P.1812-8.

### Changed

- The P.1812-8 calls accept terminal heights of 1 to 3000 m. The `itm_*` calls keep 0.5 to 3000 m.

Results of the existing calls for the same valid inputs are unchanged from 0.3.0.

## 0.3.0 (2026-12-06)

### Added

- `itm_sweep`: predicts every path between transmitters and receivers over a 2-D elevation array. It cuts each terrain profile out of the array inside the call and runs the model on several threads, with the GIL released. It returns a `BatchResult`. Pairings: every transmitter to every receiver, or transmitter `i` to receiver `i`.
- `itm_sweep` returns code 2000 (`ERROR__TERRAIN_MISSING`) for a path with no terrain: an end point or a sample outside the array, or a sample with a NaN among the four pixel centres around it.
- `P2PResult` can be pickled.

### Changed

- `error_meaning(2001)` now says the path is too short: the distance is not a finite number greater than zero (single and batch calls), or under 1 m (sweep).
- The benchmark timing file moved to `benchmarks/itm_pybind_synthetic_timing.csv`. The new `benchmarks/sweep_timing.csv` holds the sweep timings.
- The README has a section on `itm_sweep`, and its error table and performance section are updated.

### Fixed

- The docstrings now name `TypeError` and code 2004.
- The argument order of `itm_p2p_batch` in the type stub now matches the function.
- The README wording about the glibc version of the wheels.

Results of the existing calls for the same valid inputs are unchanged from 0.2.0.

## 0.2.0 (2026-12-04)

### Added

- `itm_p2p_ex`: point-to-point loss that also returns the warnings, the propagation mode and the path geometry, as a `P2PResult`.
- `itm_p2p_batch`: predicts many paths in one call, on several threads, with the GIL released. Returns a `BatchResult` of `loss_db`, `warnings`, `mode` and `errors`. A failed path is marked in `errors` and never raises.
- `ItmError`, a `RuntimeError` subclass with `code`, `name`, `meaning` and `warnings`.
- The constants `ERROR__*`, `WARN__*` and `MODE__*`, and the helpers `error_name`, `error_meaning`, `warning_names` and `mode_name`.
- Package error codes 2000 to 2004 (2000 is reserved and not returned yet).
- All four existing functions are now importable from the top level of `itm_pybind`.
- Wheels for CPython 3.11, 3.12 and 3.13 on Linux x86_64 and aarch64.

### Fixed

- Linux wheels now build. The 0.1.0 wheel build failed at link time.

### Changed

- An invalid `mdvar` raises `ValueError` (it was `RuntimeError`).
- When NTIA reports an error, the call raises `ItmError`, a `RuntimeError` subclass, with the error's name and meaning.
- `confidence_pct` and `reliability_pct` accept fractional values such as 97.5.
- A profile that cannot be read as numbers raises `TypeError`.

Results for the same valid inputs are unchanged from 0.1.0.
