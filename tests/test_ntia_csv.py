import csv
from pathlib import Path

import numpy as np
import pytest

from itm_pybind._native import itm_p2p_tls_loss_db

ROOT = Path(__file__).resolve().parents[1]
P2P = ROOT / "third_party" / "itm" / "p2p.csv"
PFLS = ROOT / "third_party" / "itm" / "pfls.csv"


def _read_p2p_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _read_pfl_row(path: Path, row_index: int) -> tuple[int, float, list[float]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    cells = [float(x) for x in rows[row_index]]
    np_v = int(cells[0])
    dx = cells[1]
    elevs = cells[2 : 2 + np_v + 1]
    assert len(elevs) == np_v + 1
    return np_v, dx, elevs


@pytest.mark.skipif(not P2P.exists() or not PFLS.exists(), reason="NTIA CSV fixtures missing under third_party/itm/")
def test_ntia_p2p_csv_matches_expected():
    p2p_rows = _read_p2p_rows(P2P)
    tol = 0.1
    for i, pr in enumerate(p2p_rows):
        np_v, dx, elevs = _read_pfl_row(PFLS, i)
        distance_km = (np_v * dx) / 1000.0
        got = itm_p2p_tls_loss_db(
            terrain_profile_m=np.array(elevs, dtype=np.float64),
            distance_km=distance_km,
            freq_mhz=float(pr["f__mhz"]),
            tx_height_m=float(pr["h_tx__meter"]),
            rx_height_m=float(pr["h_rx__meter"]),
            polarization=int(float(pr["pol"])),
            climate=int(float(pr["climate"])),
            eps=float(pr["epsilon"]),
            sgm=float(pr["sigma"]),
            ens0=float(pr["N_0"]),
            mdvar=int(float(pr["mdvar"])),
            time_pct=float(pr["time"]),
            location_pct=float(pr["location"]),
            situation_pct=float(pr["situation"]),
        )
        exp = float(pr["A__db"])
        assert abs(got - exp) <= tol, f"row {i}: got={got} exp={exp}"
