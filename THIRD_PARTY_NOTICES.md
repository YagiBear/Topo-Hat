# Third-party notices

## NTIA ITS Irregular Terrain Model (ITM)

This project vendors the C++ implementation maintained by NTIA (not a submodule, so Linux patches below are present in every clone):

- Upstream repository: https://github.com/NTIA/itm
- Vendored tree: `third_party/itm/`
- Upstream revision this tree was based on: `183ad95bd813a8be11009df396e1c631356864b2`
- Upstream license: see `third_party/itm/LICENSE.md` (public-domain dedication per upstream file)

The wrapper code in this repository (CMake, pybind11 bindings, Python package) is licensed under the MIT License unless noted otherwise.

### Local patches applied to vendored NTIA sources

These edits are required to build on Linux with GCC:

1. `third_party/itm/include/itm.h` — define `DLLEXPORT` as `extern "C"` on non-MSVC toolchains.
2. `third_party/itm/src/*.cpp` — replace `#include "..\\include\\*.h"` with `#include "*.h"` so POSIX compilers resolve headers correctly.
