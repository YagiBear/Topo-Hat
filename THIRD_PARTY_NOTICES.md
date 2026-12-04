# Third-party notices

## NTIA ITS Irregular Terrain Model (ITM)

This project vendors the C++ implementation maintained by NTIA (not a submodule, so Linux patches below are present in every clone):

- Upstream repository: https://github.com/NTIA/itm
- Vendored tree: `third_party/itm/`
- Upstream revision the source was based on: `183ad95bd813a8be11009df396e1c631356864b2` (see the end of this file for the licence file)
- Upstream license: see `third_party/itm/LICENSE.md` (public-domain dedication per upstream file)

The wrapper code in this repository (CMake, pybind11 bindings, Python package) is licensed under the MIT License unless noted otherwise.

### Local patches applied to vendored NTIA sources

These edits are required to build on Linux with GCC:

1. `third_party/itm/include/itm.h` — define `DLLEXPORT` as `extern "C"` on non-MSVC toolchains.
2. `third_party/itm/src/*.cpp` — replace `#include "..\\include\\*.h"` with `#include "*.h"` so POSIX compilers resolve headers correctly.

### Source and licence file revisions

The source code under `third_party/itm/src/` and `third_party/itm/include/` equals NTIA commit `183ad95bd813a8be11009df396e1c631356864b2` plus the two patches listed above.

`third_party/itm/LICENSE.md` is taken from NTIA commit `62168e686e8af4a234cf3f8067d80b543a5d52ef` (2026-11-23, NTIA pull request #27). That commit changed no source file; it changed one line of the licence text ("Title 15" became "Title 17" in the citation of the US Code).
