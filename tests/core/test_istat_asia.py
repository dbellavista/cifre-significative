"""Unit tests for the ISTAT ASIA loaders (`core.sources.istat_asia`), on synthetic SDMX CSVs."""
from pathlib import Path

import pandas as pd

from cifresignificative.core.sources import istat_asia

COLS = ["DATAFLOW", "FREQ", "REF_AREA", "DATA_TYPE", "ECON_ACTIVITY_NACE_2007", "PERS_EMPL_SIZE_CLASS", "TIME_PERIOD", "OBS_VALUE"]


def _write(path: Path, rows: list[tuple]) -> None:
    pd.DataFrame([("f", "A", *r) for r in rows], columns=COLS).to_csv(path, index=False)


def test_load_areas_keeps_total_apart_from_food_and_translates_nuts(tmp_path: Path) -> None:
    """With numeric divisions only, a naive read would turn '0010' (total) into 10 (food) and average them."""
    rows = [
        ("ITD58", "LUEMPDAA", "0010", "TOTAL", 2021, 100000.0),
        ("ITD58", "LUEMPDAA", "10", "TOTAL", 2021, 7310.0),
        ("ITD58", "LUEMPDAA", "10", "TOTAL", 2022, 4443.38),
        ("ITD58", "LU", "10", "TOTAL", 2022, 700.0),
        ("ITD58", "LUEMPDAA", "10", "W0_9", 2022, 999.0),  # other size class: dropped
        ("ITD58", "LUEMPDAA", "A", "TOTAL", 2022, 5.0),  # section: dropped
    ]
    _write(istat_asia.areas_raw_path(tmp_path), rows)
    d = istat_asia.load_areas(tmp_path)
    food = d[d.ateco_2d == "10"].set_index("year")
    assert food.loc[2021, "employees"] == 7310.0
    assert food.loc[2022, "employees"] == 4443.38 and food.loc[2022, "local_units"] == 700.0
    assert d[d.ateco_2d == "TOTAL"].employees.item() == 100000.0
    assert set(d.nuts) == {"ITH58"} and set(d.area) == {"ITD58"}
    assert set(d.ateco_2d) == {"10", "TOTAL"}


def test_area_codes_are_nuts_2010() -> None:
    assert "ITD58" in istat_asia.AREA_CODES and "ITH58" not in istat_asia.AREA_CODES
    assert len([c for c in istat_asia.AREA_CODES if len(c) == 5]) == 9


def test_load_province_sizes_reads_divisions_and_classes(tmp_path: Path) -> None:
    rows = [
        ("40043", "LUEMPDAA", "10", "W_GE250", 2021, 1031.25),  # leading zero lost in a numeric read: format_comune_id restores it
        ("040043", "LU", "10", "W_GE250", 2021, 1.0),
        ("040043", "LUEMPDAA", "10", "TOTAL", 2022, 14.0),
        ("040007", "LUEMPDAA", "78", "W50_249", 2024, 300.0),
    ]
    _write(istat_asia.province_size_raw_path(tmp_path), rows)
    d = istat_asia.load_province_sizes(tmp_path)
    big = d[(d.comune_id == "040043") & (d.size_class == "W_GE250")].set_index("year")
    assert big.loc[2021, "employees"] == 1031.25 and big.loc[2021, "local_units"] == 1.0
    assert set(d.ateco_2d) == {"10", "78"} and set(d.comune_id) == {"040043", "040007"}


def test_fetch_province_sizes_batches_the_codes(tmp_path: Path, monkeypatch) -> None:
    """All 30 codes in one URL give HTTP 400; batches of 10 keep the key short and are joined under one header."""
    urls: list[str] = []

    class R:
        def __init__(self, url: str) -> None:
            self.text = "H1,H2\n" + url.split("/A.")[1].split(".")[0] + ",1\n"

        def raise_for_status(self) -> None:
            pass

    monkeypatch.setattr(istat_asia.requests, "get", lambda url, **_: urls.append(url) or R(url))
    monkeypatch.setattr(istat_asia, "record", lambda *a, **k: None)
    out = istat_asia.fetch_province_sizes(raw_dir=tmp_path, pause=0)
    assert len(urls) == 3 and all(len(u.split("/A.")[1].split(".")[0]) < 260 for u in urls)
    lines = out.read_text().splitlines()
    assert lines[0] == "H1,H2" and len(lines) == 4
    assert len(set(istat_asia.FC_COMUNI_IDS)) == 30 and all(c.startswith("040") for c in istat_asia.FC_COMUNI_IDS)


def test_municipal_totals_keep_leading_zero_and_do_not_mix_industries(tmp_path: Path) -> None:
    path = tmp_path / "asia.csv"
    _write(path, [
        ("058091", "LU", "0010", "TOTAL", 2012, 10.0),
        ("058091", "LUEMPDAA", "0010", "TOTAL", 2012, 21.5),
        ("058091", "LUEMPDAA", "10", "TOTAL", 2012, 7.0),
        ("058091", "LUEMPDAA", "0010", "W50_249", 2012, 9.0),
        ("ITI4", "LUEMPDAA", "0010", "TOTAL", 2012, 200.0),
    ])
    assert istat_asia.load_municipal_totals(path).to_dict("records") == [
        {"comune_id": "058091", "year": 2012, "local_units": 10.0, "persons_employed": 21.5},
    ]
