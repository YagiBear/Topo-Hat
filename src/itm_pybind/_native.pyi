from typing import Any

from itm_pybind._types import BatchResult

ERROR__TX_TERMINAL_HEIGHT: int
ERROR__RX_TERMINAL_HEIGHT: int
ERROR__INVALID_RADIO_CLIMATE: int
ERROR__INVALID_TIME: int
ERROR__INVALID_LOCATION: int
ERROR__INVALID_SITUATION: int
ERROR__INVALID_CONFIDENCE: int
ERROR__INVALID_RELIABILITY: int
ERROR__REFRACTIVITY: int
ERROR__FREQUENCY: int
ERROR__POLARIZATION: int
ERROR__EPSILON: int
ERROR__SIGMA: int
ERROR__GROUND_IMPEDANCE: int
ERROR__MDVAR: int
ERROR__EFFECTIVE_EARTH: int
ERROR__PATH_DISTANCE: int
ERROR__DELTA_H: int
ERROR__TX_SITING_CRITERIA: int
ERROR__RX_SITING_CRITERIA: int
ERROR__SURFACE_REFRACTIVITY_SMALL: int
ERROR__SURFACE_REFRACTIVITY_LARGE: int
ERROR__TERRAIN_MISSING: int
ERROR__PATH_TOO_SHORT: int
ERROR__NON_FINITE_ELEVATION: int
ERROR__PROFILE_TOO_SHORT: int
ERROR__NON_FINITE_RESULT: int
ERROR__INVALID_ZONE: int
ERROR__INVALID_CLUTTER_HEIGHT: int
WARN__TX_TERMINAL_HEIGHT: int
WARN__RX_TERMINAL_HEIGHT: int
WARN__FREQUENCY: int
WARN__PATH_DISTANCE_TOO_BIG_1: int
WARN__PATH_DISTANCE_TOO_BIG_2: int
WARN__PATH_DISTANCE_TOO_SMALL_1: int
WARN__PATH_DISTANCE_TOO_SMALL_2: int
WARN__TX_HORIZON_ANGLE: int
WARN__RX_HORIZON_ANGLE: int
WARN__TX_HORIZON_DISTANCE_1: int
WARN__RX_HORIZON_DISTANCE_1: int
WARN__TX_HORIZON_DISTANCE_2: int
WARN__RX_HORIZON_DISTANCE_2: int
WARN__EXTREME_VARIABILITIES: int
WARN__SURFACE_REFRACTIVITY: int
MODE__NOT_SET: int
MODE__LINE_OF_SIGHT: int
MODE__DIFFRACTION: int
MODE__TROPOSCATTER: int

class P2PResult:
    @property
    def loss_db(self) -> float: ...
    @property
    def warnings(self) -> int: ...
    @property
    def warning_names(self) -> tuple[str, ...]: ...
    @property
    def mode(self) -> int: ...
    @property
    def d_hzn_tx_m(self) -> float: ...
    @property
    def d_hzn_rx_m(self) -> float: ...
    @property
    def theta_hzn_tx(self) -> float: ...
    @property
    def theta_hzn_rx(self) -> float: ...
    @property
    def delta_h_m(self) -> float: ...
    @property
    def free_space_loss_db(self) -> float: ...

class P1812Result:
    @property
    def lb_db(self) -> float: ...
    @property
    def lbfs_db(self) -> float: ...
    @property
    def ld50_db(self) -> float: ...
    @property
    def lbulla_db(self) -> float: ...
    @property
    def lbulls_db(self) -> float: ...
    @property
    def ldsph_db(self) -> float: ...
    @property
    def lba_db(self) -> float: ...
    @property
    def lbs_db(self) -> float: ...
    @property
    def path_type(self) -> int: ...
    @property
    def theta_mrad(self) -> float: ...

def error_name(code: int) -> str: ...
def error_meaning(code: int) -> str: ...
def warning_names(mask: int) -> tuple[str, ...]: ...
def mode_name(mode: int) -> str: ...

def itm_p2p_loss_db(
    *,
    terrain_profile_m: Any,
    distance_km: float,
    freq_mhz: float,
    tx_height_m: float,
    rx_height_m: float,
    polarization: int,
    climate: int,
    eps: float = 15.0,
    sgm: float = 0.005,
    ens0: float = 301.0,
    confidence_pct: float = 50.0,
    reliability_pct: float = 50.0,
    mdvar: int = 12,
) -> float: ...

def itm_p2p_tls_loss_db(
    *,
    terrain_profile_m: Any,
    distance_km: float,
    freq_mhz: float,
    tx_height_m: float,
    rx_height_m: float,
    polarization: int,
    climate: int,
    eps: float = 15.0,
    sgm: float = 0.005,
    ens0: float = 301.0,
    mdvar: int = 12,
    time_pct: float,
    location_pct: float,
    situation_pct: float,
) -> float: ...

def itm_area_loss_db(
    *,
    distance_km: float,
    delta_h_m: float,
    tx_siting_criteria: int,
    rx_siting_criteria: int,
    freq_mhz: float,
    tx_height_m: float,
    rx_height_m: float,
    polarization: int,
    climate: int,
    eps: float = 15.0,
    sgm: float = 0.005,
    ens0: float = 301.0,
    mdvar: int = 12,
    confidence_pct: float = 50.0,
    reliability_pct: float = 50.0,
) -> float: ...

def itm_area_tls_loss_db(
    *,
    distance_km: float,
    delta_h_m: float,
    tx_siting_criteria: int,
    rx_siting_criteria: int,
    freq_mhz: float,
    tx_height_m: float,
    rx_height_m: float,
    polarization: int,
    climate: int,
    eps: float = 15.0,
    sgm: float = 0.005,
    ens0: float = 301.0,
    mdvar: int = 12,
    time_pct: float,
    location_pct: float,
    situation_pct: float,
) -> float: ...

def itm_p2p_ex(
    *,
    terrain_profile_m: Any,
    distance_km: float,
    freq_mhz: float,
    tx_height_m: float,
    rx_height_m: float,
    polarization: int,
    climate: int,
    eps: float = 15.0,
    sgm: float = 0.005,
    ens0: float = 301.0,
    confidence_pct: float = 50.0,
    reliability_pct: float = 50.0,
    mdvar: int = 12,
) -> P2PResult: ...

def itm_p2p_batch(
    profiles: Any,
    offsets: Any,
    distances_km: Any,
    *,
    tx_height_m: Any,
    rx_height_m: Any,
    freq_mhz: float,
    polarization: int,
    climate: int,
    eps: float = 15.0,
    sgm: float = 0.005,
    ens0: float = 301.0,
    mdvar: int = 12,
    confidence_pct: float = 50.0,
    reliability_pct: float = 50.0,
    threads: int = 0,
) -> BatchResult: ...

def itm_sweep(
    elevation: Any,
    origin_x: float,
    origin_y: float,
    pixel_dx: float,
    pixel_dy: float,
    tx_x: Any,
    tx_y: Any,
    rx_x: Any,
    rx_y: Any,
    *,
    step_m: float,
    tx_height_m: Any,
    rx_height_m: Any,
    freq_mhz: float,
    polarization: int,
    climate: int,
    eps: float = 15.0,
    sgm: float = 0.005,
    ens0: float = 301.0,
    mdvar: int = 12,
    confidence_pct: float = 50.0,
    reliability_pct: float = 50.0,
    pairing: str = "all",
    threads: int = 0,
) -> BatchResult: ...

def p1812_bt_loss(
    *,
    d_km: Any,
    h_m: Any,
    r_m: Any = None,
    zone: Any = None,
    freq_ghz: float,
    p_pct: float,
    tx_height_m: float,
    rx_height_m: float,
    polarization: int,
    dn: float,
    n0: float,
    phi_path_deg: float,
    pl_pct: float = 50.0,
    sigma_l_db: float = 0.0,
    dct_km: float = 500.0,
    dcr_km: float = 500.0,
) -> P1812Result: ...

def p1812_sweep(
    elevation: Any,
    origin_x: float,
    origin_y: float,
    pixel_dx: float,
    pixel_dy: float,
    tx_x: Any,
    tx_y: Any,
    rx_x: Any,
    rx_y: Any,
    *,
    step_m: float,
    tx_height_m: Any,
    rx_height_m: Any,
    freq_ghz: float,
    p_pct: float,
    polarization: int,
    dn: float,
    n0: float,
    phi_path_deg: float,
    clutter_height: Any = None,
    zone: Any = None,
    pl_pct: float = 50.0,
    sigma_l_db: float = 0.0,
    dct_km: float = 500.0,
    dcr_km: float = 500.0,
    pairing: str = "all",
    threads: int = 0,
) -> BatchResult: ...
