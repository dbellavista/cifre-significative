"""Pension tables (ESSPROS, national accounts): kept out of the annual panel, glossary rows present, and a data-dependent check on the processed table."""
import csv
from pathlib import Path

import pandas as pd
import pytest

from cifresignificative.core.catalog import EUROSTAT, EUROSTAT_PENSIONS

PROCESSED = Path("data/processed/pensions_esspros.parquet")
GLOSSARY = Path("data/external/glossary.csv")


def test_pension_tables_stay_out_of_the_panel():
    names = [i.name for i in EUROSTAT_PENSIONS]
    assert len(names) == len(set(names))
    assert not set(names) & {i.name for i in EUROSTAT}  # the national correlation screens read the panel only


def test_pension_tables_have_glossary_rows():
    with GLOSSARY.open(newline="", encoding="utf-8") as f:
        rows = {r["key"]: r for r in csv.DictReader(f)}
    for ind in EUROSTAT_PENSIONS:
        assert ind.name in rows and rows[ind.name]["title_it"] and rows[ind.name]["definition_it"]


@pytest.mark.skipif(not PROCESSED.exists(), reason="processed data missing")
def test_processed_pension_table_is_consistent():
    df = pd.read_parquet(PROCESSED)
    dims = ["spdepb", "spdepm", "sex", "age", "wstatus"]  # kept dimensions of the multi-dimension tables (NaN elsewhere)
    assert not df.duplicated(["geo", "year", "table", *[c for c in dims if c in df]]).any()
    simple = df[~df.table.isin(["pension_beneficiaries_by_type", "pension_spend_by_type_meur", "lfs_status_55plus_ths", "lfs_employment_rate_by_age"]) & ~df.table.str.startswith("nuts2_")]
    W = simple[simple.iso3 == "ITA"].pivot(index="year", columns="table", values="value")
    assert W.pension_beneficiaries.dropna().between(15e6, 17.5e6).all()  # Casellario INPS 2025: 16.4 million (Italy, persons)
    B = W[["pension_beneficiaries", "pension_beneficiaries_female"]].dropna()
    assert len(B) > 10 and (B.pension_beneficiaries_female <= B.pension_beneficiaries).all()
    assert W.old_age_net_pct_gross.dropna().between(60, 100).all()
    S = W[["pension_spend_means_tested_pct_gdp", "pension_spend_esspros_pct_gdp"]].dropna()
    assert len(S) > 10 and (S.pension_spend_means_tested_pct_gdp < S.pension_spend_esspros_pct_gdp).all()
    T = df[(df.table == "pension_beneficiaries_by_type") & (df.iso3 == "ITA") & (df.sex == "T")].pivot(index="year", columns="spdepb", values="value").dropna(subset=["TOTAL", "OLD_TOT"])
    assert len(T) > 10 and (T.OLD_TOT <= T.OLD_SRV).all() and (T.OLD_SRV <= T.TOTAL).all()  # persons counted once in each aggregate
    E = df[(df.table == "pension_spend_by_type_meur") & (df.iso3 == "ITA") & (df.spdepm == "TOTAL")].pivot(index="year", columns="spdepb", values="value")
    assert ((E.OLD + E.AOLD.fillna(0)) < E.TOTAL).dropna().all()
    L = df[(df.table == "lfs_status_55plus_ths") & (df.iso3 == "ITA") & (df.sex == "T") & (df.age == "Y55-64")].pivot(index="year", columns="wstatus", values="value").dropna()
    assert len(L) > 10 and ((L.EMP + L.UNE + L.INAC) / L.POP).between(0.98, 1.02).all()
    R = df[df.table.str.startswith("nuts2_") & df.geo.str.startswith("IT")]
    if len(R):  # 21 Italian NUTS2 regions (Trentino as two provinces), adding up to the national totals
        assert R.geo.str.len().eq(4).all() and R.groupby("table").geo.nunique().eq(21).all()
        emp = R[(R.table == "nuts2_employed_ths") & (R.year == 2024)].value.sum()
        nat = df[(df.table == "lfs_status_55plus_ths") & (df.iso3 == "ITA")]
        assert 23_000 < emp < 24_500  # Istat LFS 2024: about 23.9 million employed aged 15+
        assert nat.empty or emp > nat[(nat.year == 2024) & (nat.sex == "T") & (nat.age == "Y55-64") & (nat.wstatus == "EMP")].value.sum()
        o65 = R[(R.table == "nuts2_population_65plus") & (R.year == 2024)].value.sum()
        assert 14.0e6 < o65 < 14.8e6  # Istat 1 January 2024: 14.36 million aged 65+
