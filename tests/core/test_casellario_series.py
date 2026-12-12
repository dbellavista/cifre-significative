"""Hand-transcribed Casellario series (Istat-INPS and INPS reports, 2007-2022): consistent editions, plausible ratios, and the overlap with the INPS interactive tables (2021-2025)."""
from pathlib import Path

import pandas as pd
import pytest

TABLE = Path("data/external/casellario_pensioni_series.csv")
PROCESSED = Path("data/processed/inps_pensioni.parquet")


def test_series_is_consistent():
    d = pd.read_csv(TABLE)
    assert not d.duplicated(["year", "edition"]).any() and d.evidence.str.startswith("primary").all() and d.url.str.startswith("https://").all()
    b = d.dropna(subset=["benefits"])
    assert (b.benefits / b.pensioners).between(1.38, 1.44).all()  # 1.41-1.42 in every edition read
    assert (d.amount_meur * 1e6 / d.pensioners).between(13_000, 21_000).all()  # mean pension income, EUR a year
    for _, g in d.groupby("year"):  # editions revise the previous year by at most 0.1%
        for c in ("pensioners", "amount_meur", "benefits"):
            v = g[c].dropna()
            assert v.empty or (v.max() - v.min()) / v.max() < 0.001
    assert set(range(2007, 2023)) - set(d.year) == {2020}  # 2020 not found in the reports read on 2026-12-08


@pytest.mark.skipif(not PROCESSED.exists(), reason="processed data missing")
def test_overlap_with_the_inps_tables():
    d = pd.read_csv(TABLE); c = pd.read_parquet(PROCESSED)
    for year in (2021, 2022):
        api = c[(c.year == year) & (c.table == "benef_tipo_sesso")]["count"].sum()
        assert (d.loc[d.year == year, "pensioners"] == api).all()
