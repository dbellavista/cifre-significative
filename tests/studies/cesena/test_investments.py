"""OpenCoesione 2021-2027 per municipality stays in nominal euro (`studies.cesena.analysis.investments`)."""
from pathlib import Path

import pandas as pd
import pytest

from cifresignificative.core.geo import CESENA
from cifresignificative.studies.cesena.analysis.investments import (
    opencoesione_2127_by_comune,
)

P = Path("data/processed/cesena")


def test_2127_by_comune_is_nominal_per_resident():
    """No deflation: the open cycle has no start dates, so allocations are summed as published and divided by residents of the reference year."""
    projects = pd.DataFrame({"comune_id": [CESENA, CESENA, "040012"], "allocated_eur": [600.0, 400.0, 300.0], "disbursed_eur": [100.0, 0.0, 30.0], "status": ["Concluso", "In corso", "In corso"]})
    demo = pd.DataFrame({"comune_id": [CESENA, "040012", CESENA], "year": [2024, 2024, 2023], "pop_total": [10.0, 5.0, 99.0]})
    out = opencoesione_2127_by_comune(projects, demo).set_index("comune_id")
    assert out.loc[CESENA, "allocated_pc"] == 100.0 and out.loc[CESENA, "disbursed_pc"] == 10.0
    assert out.loc[CESENA, "completion_rate_pct"] == 50.0 and out.loc[CESENA, "comune"] == "Cesena"
    assert out.loc["040012", "allocated_pc"] == 60.0


@pytest.mark.skipif(not (P / "projects_2021_2027.parquet").exists() or not (P / "claims.parquet").exists(), reason="cesena data not built")
def test_2127_by_comune_matches_the_quoted_claim():
    """The dashboard chart and finding 12 (`oc2127_pc`) must show the same nominal figure."""
    out = opencoesione_2127_by_comune(pd.read_parquet(P / "projects_2021_2027.parquet"), pd.read_parquet(P / "demography.parquet")).set_index("comune_id")
    claim = pd.read_parquet(P / "claims.parquet").set_index("id").loc["oc2127_pc", "value"]
    assert out.loc[CESENA, "allocated_pc"] == pytest.approx(claim)
