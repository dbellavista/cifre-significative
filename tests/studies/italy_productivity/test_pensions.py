"""Pension spending decomposition (notebook 44): the three factors multiply to the spending ratio, log gaps and counterfactuals against the median of the others, Casellario amount classes."""
import numpy as np
import pandas as pd
import pytest

from cifresignificative.studies.italy_productivity.analysis import pensions as P

COUNTRIES = ["ITA", "DEU", "FRA", "ESP"]


def _esspros() -> pd.DataFrame:
    spend = {"ITA": (200.0, 20.0, 0.0, 40.0), "DEU": (300.0, 0.0, 10.0, 30.0), "FRA": (250.0, 30.0, 0.0, 35.0), "ESP": (120.0, 0.0, 0.0, 20.0)}  # OLD, AOLD, PART, SRV (EUR million)
    benef = {"ITA": (8.0, 10.0, 11.0), "DEU": (20.0, 22.0, 24.0), "FRA": (15.0, 17.0, 18.0), "ESP": (6.0, 7.0, 8.0)}  # OLD_TOT, OLD_SRV, TOTAL (thousand persons -> persons below)
    rows = []
    for c in COUNTRIES:
        for t, v in zip(["OLD", "AOLD", "PART", "SRV"], spend[c], strict=True):
            rows.append({"iso3": c, "year": 2024, "table": "pension_spend_by_type_meur", "spdepb": t, "spdepm": "TOTAL", "sex": np.nan, "value": v})
        for t, v in zip(["OLD_TOT", "OLD_SRV", "TOTAL"], benef[c], strict=True):
            rows.append({"iso3": c, "year": 2024, "table": "pension_beneficiaries_by_type", "spdepb": t, "spdepm": np.nan, "sex": "T", "value": v * 1000})
    return pd.DataFrame(rows)


def _panel() -> pd.DataFrame:
    vals = {"gdp_nominal_meur": {"ITA": 2000.0, "DEU": 4000.0, "FRA": 3000.0, "ESP": 1500.0}, "population": {"ITA": 60e3, "DEU": 84e3, "FRA": 68e3, "ESP": 48e3},
            "wb_pop_65plus_pct": {"ITA": 25.0, "DEU": 23.0, "FRA": 22.0, "ESP": 20.0}}
    return pd.DataFrame([{"indicator": k, "iso3": c, "year": 2024, "value": v} for k, d in vals.items() for c, v in d.items()])


def test_factors_multiply_to_the_spending_ratio():
    f = P.old_age_factors(_esspros(), _panel(), 2024)
    assert np.allclose(f.product_pct_gdp, f.spend_pct_gdp)
    assert f.loc["ITA", "spend_meur"] == 220 and f.loc["DEU", "spend_meur"] == 310  # survivors excluded, anticipated and partial included
    assert f.loc["ITA", "coverage"] == pytest.approx(8000 / (60e3 * 0.25))
    assert f.loc["ITA", "per_benef_pct_gdppc"] == pytest.approx(220e6 / 8000 / (2000e6 / 60e3) * 100)


def test_log_gaps_and_counterfactual():
    f = P.old_age_factors(_esspros(), _panel(), 2024)
    g = P.log_gap_shares(f)
    for c in ("spend_pct_gdp", "coverage", "share65_pct", "per_benef_pct_gdppc"):
        assert g[f"log_gap_{c}"] == pytest.approx(np.log(f.loc["ITA", c]) - np.log(f[c].drop("ITA").median()))
    assert g[["share_coverage", "share_share65_pct", "share_per_benef_pct_gdppc"]].sum() + g.residual_share == pytest.approx(1)
    assert g.share_coverage == pytest.approx(g.log_gap_coverage / g.log_gap_spend_pct_gdp)
    cf = P.counterfactual_at_median(f, "coverage")
    assert cf == pytest.approx(f.coverage.drop("ITA").median() * f.loc["ITA", "share65_pct"] * f.loc["ITA", "per_benef_pct_gdppc"] / 100)


def test_vs_others_excludes_italy_from_the_median():
    out = P.vs_others(pd.Series({"ITA": 10.0, "DEU": 1.0, "FRA": 2.0, "ESP": 3.0, "PRT": np.nan}))
    assert out == {"italy": 10.0, "median": 2.0, "rank": 1, "n": 4}
    assert P.vs_others(pd.Series({"ITA": 10.0, "DEU": 1.0}), ascending=True)["rank"] == 2


def test_casellario_amount_shares_and_share_below():
    df = pd.DataFrame({"year": 2025, "sesso": ["Maschi"] * 3 + ["Femmine"] * 3, "imp": ["Fino a 249", "750 - 999", "1000 - 1249"] * 2, "count": [1, 1, 2, 3, 1, 0]})
    s = P.casellario_amount_shares(df, 2025)
    assert list(s.index) == P.AMOUNT_ORDER and s.sum().round(6).tolist() == [100.0, 100.0]
    assert P.share_below(s.Maschi, 1000) == pytest.approx(50.0) and P.share_below(s.Femmine, 1000) == pytest.approx(100.0)
    with pytest.raises(AssertionError):
        P.share_below(s.Maschi, 1100)
    assert P.amount_lower_bound("5000 ed oltre") == 5000 and P.amount_lower_bound("Fino a 249") == 0
