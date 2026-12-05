"""Governments against the median of the other members: constant vs changing peer set (`analysis/timeline.py`, notebook 22)."""
from pathlib import Path

import pandas as pd
import pytest

from cifresignificative.studies.italy_productivity.analysis import timeline as T

LONG = Path("data/processed/long_history.parquet")


def _long(entry_level: float) -> pd.DataFrame:
    """Twelve members growing 2% a year from 1985; Italy 1.5%; from 1995 ten new members enter growing `entry_level`% a year."""
    old = ["AUT", "BEL", "DEU", "DNK", "ESP", "FIN", "FRA", "GRC", "IRL", "LUX", "NLD", "PRT"]
    new = ["CZE", "EST", "HUN", "LTU", "LVA", "POL", "ROU", "SVK", "SVN", "BGR", "HRV", "CYP", "MLT", "SWE"]
    rows = []
    for y in range(1985, 2011):
        for c in [*old, "ITA", *new]:
            if c in new and y < 1995:
                continue
            g = 0.015 if c == "ITA" else (entry_level / 100 if c in new else 0.02)
            v = 100 * (1 + g) ** (y - 1985)
            rows += [{"iso3": c, "geo": c, "year": y, "variable": k, "value": v} for k in ("gdp_real_ncu_bn", "gdp_real_per_head_ncu")]
            rows += [{"iso3": c, "geo": c, "year": y, "variable": k, "value": 5.0} for k in ("unemployment_rate", "gfcf_pct_gdp", "gov_debt_pct_gdp")]
    return pd.DataFrame(rows)


def _govs() -> pd.DataFrame:
    g = pd.DataFrame({"government": ["A", "B"], "pm": ["a", "b"], "start": pd.to_datetime(["1988-01-01", "2000-01-01"]), "end": pd.to_datetime(["2000-01-01", "2010-12-31"])})
    return g.assign(end_filled=g.end, label=g.government)


def test_balanced_set_ignores_entrants():
    lh = _long(entry_level=5.0)
    assert T.balanced_members(lh, "1988-01-01") == sorted(["AUT", "BEL", "DEU", "DNK", "ESP", "FIN", "FRA", "GRC", "IRL", "LUX", "NLD", "PRT"])
    every = T.government_stats(lh, _govs(), "1988-01-01").set_index("government")
    bal = T.government_stats(lh, _govs(), "1988-01-01", members="balanced").set_index("government")
    assert every.loc["B", "n_others"] == 26 and bal.loc["B", "n_others"] == 12
    assert bal.loc["B", "gdp_per_head_growth_pa_others"] == pytest.approx(2.0)  # constant set: the old members' 2%
    assert every.loc["B", "gdp_per_head_growth_pa_others"] == pytest.approx(5.0)  # 14 fast entrants out of 26 move the median


def test_unknown_member_option_fails():
    with pytest.raises(ValueError):
        T.government_stats(_long(2.0), _govs(), members="some")


@pytest.mark.skipif(not LONG.exists(), reason="long_history not built")
def test_constant_set_since_1989_and_findings_counts():
    from cifresignificative.studies.italy_productivity.analysis.data import load_long
    lh = load_long()
    assert len(T.balanced_members(lh, "1989-01-01")) == 13
    assert set(lh.loc[lh.flag.eq("backcast"), "iso3"]) == {"DEU"} and lh.loc[lh.flag.eq("backcast"), "year"].max() == 1990
    counts = {}
    for m in ("all", "balanced"):
        st = T.government_stats(lh, T.load_governments("1989-01-01"), "1989-01-01", members=m).dropna(subset=["gdp_growth_pa_italy", "gdp_growth_pa_others"])
        counts[m] = {k: int((st[f"{k}_italy"] < st[f"{k}_others"]).sum()) for k in ("gdp_growth_pa", "gdp_per_head_growth_pa")} | {"n": len(st)}
    assert counts == {"all": {"gdp_growth_pa": 21, "gdp_per_head_growth_pa": 21, "n": 22}, "balanced": {"gdp_growth_pa": 21, "gdp_per_head_growth_pa": 18, "n": 22}}  # findings entry 22
