"""OECD side flows for the pension posts (SOCX old age public vs private, asset-backed pensions): code mapping and a data-dependent check."""
from pathlib import Path

import pandas as pd
import pytest

from cifresignificative.core.sources import oecd

PROCESSED = Path("data/processed/pensions_oecd_private.parquet")


def test_side_flows_have_a_name_for_every_code():
    assert set(oecd.SIDE_MEASURES.values()) == {"socx_oldage_public_pct_gdp", "socx_oldage_private_pct_gdp", "pension_assets_pct_gdp",
                                               "pension_contributions_pct_gdp", "pension_fund_benefits_pct_gdp"}
    assert {name for name, _ in oecd.SIDE_MEASURES} == set(oecd.SIDE_FLOWS)


@pytest.mark.skipif(not PROCESSED.exists(), reason="processed data missing")
def test_processed_side_table_is_consistent():
    d = pd.read_parquet(PROCESSED)
    assert not d.duplicated(["iso3", "year", "indicator"]).any()
    w = d[d.iso3 == "ITA"].pivot(index="year", columns="indicator", values="value")
    assert 13 < w.loc[2021, "socx_oldage_public_pct_gdp"] < 19 and w.loc[2021, "socx_oldage_private_pct_gdp"] < 2
    nld = d[(d.iso3 == "NLD") & (d.indicator == "pension_assets_pct_gdp")].set_index("year").value
    assert nld.max() > 100 and w["pension_assets_pct_gdp"].dropna().between(1, 25).all()  # funded second pillar: large in NL, small in IT
