import csv
from pathlib import Path

import pytest

from itm_pybind._native import itm_area_tls_loss_db

ROOT = Path(__file__).resolve().parents[1]
AREA = ROOT / "third_party" / "itm" / "area.csv"


def _read_area_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.mark.skipif(not AREA.exists(), reason="NTIA area.csv missing under third_party/itm/")
def test_ntia_area_csv_matches_expected():
    rows = _read_area_rows(AREA)
    tol = 0.1
    for i, r in enumerate(rows):
        got = itm_area_tls_loss_db(
            distance_km=float(r["d__km"]),
            delta_h_m=float(r["delta_h__meter"]),
            tx_siting_criteria=int(float(r["tx_siting_criteria"])),
            rx_siting_criteria=int(float(r["rx_siting_criteria"])),
            freq_mhz=float(r["f__mhz"]),
            tx_height_m=float(r["h_tx__meter"]),
            rx_height_m=float(r["h_rx__meter"]),
            polarization=int(float(r["pol"])),
            climate=int(float(r["climate"])),
            eps=float(r["epsilon"]),
            sgm=float(r["sigma"]),
            ens0=float(r["N_0"]),
            mdvar=int(float(r["mdvar"])),
            time_pct=float(r["time"]),
            location_pct=float(r["location"]),
            situation_pct=float(r["situation"]),
        )
        exp = float(r["A__db"])
        assert abs(got - exp) <= tol, f"row {i}: got={got} exp={exp}"
