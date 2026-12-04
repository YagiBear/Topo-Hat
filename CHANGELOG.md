# Changelog

## 0.2.0 (unreleased)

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
