"""Bindings for NTIA ITS Irregular Terrain Model (ITM) C++."""

from importlib.metadata import PackageNotFoundError, version

from itm_pybind._native import (
    itm_area_loss_db,
    itm_area_tls_loss_db,
    itm_p2p_loss_db,
    itm_p2p_tls_loss_db,
)

try:
    __version__ = version("itm-pybind")
except PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = [
    "__version__",
    "itm_p2p_loss_db",
    "itm_p2p_tls_loss_db",
    "itm_area_loss_db",
    "itm_area_tls_loss_db",
]
