"""Pension series (posts 07, 07.1, 07.2): ESSPROS spending and beneficiaries by type, the old-age spending decomposition, net against gross, and Casellario (INPS) summaries.

Decomposition (ESSPROS old age = OLD + AOLD + PART; beneficiaries `OLD_TOT`, persons counted once):
    old-age spending / GDP = (beneficiaries / people 65+) x (people 65+ / population) x (spending per beneficiary / GDP per head)
The three factors multiply exactly, so log differences against the median of the other members add up (`log_gap_shares`); the median of a product is
not the product of the medians, so the parts are shares of Italy's log gap to each factor's median, reported with the residual. Coverage divides year-end old-age beneficiaries, including those living abroad, by the resident population aged 65+.
Beneficiaries living abroad or under age 65 can raise the ratio.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from cifresignificative.studies.italy_productivity.analysis.data import (
    EU27_ISO3,
    ITALY,
    PROCESSED,
    wide,
)

ESSPROS = PROCESSED / "pensions_esspros.parquet"
OLD_TYPES = ["OLD", "AOLD", "PART"]  # ESSPROS old-age pensions: old age, anticipated, partial


def load_esspros(path: Path = ESSPROS) -> pd.DataFrame:
    d = pd.read_parquet(path)
    return d[d.iso3.isin(EU27_ISO3)]


def vs_others(s: pd.Series, ascending: bool = False) -> dict:
    """Italy's value, the median of the other members with data, Italy's rank (1 = highest unless `ascending`) and the number of countries."""
    s = s.dropna()
    return {"italy": float(s[ITALY]), "median": float(s.drop(ITALY).median()), "rank": int(s.rank(ascending=ascending, method="min")[ITALY]), "n": len(s)}


def spending_by_type(d: pd.DataFrame, means: str = "TOTAL") -> pd.DataFrame:
    """year x iso3 rows, one column per ESSPROS pension type (EUR million), plus `OLD_ALL` = old age incl. anticipated and partial."""
    e = d[(d.table == "pension_spend_by_type_meur") & (d.spdepm == means)].pivot_table(index=["year", "iso3"], columns="spdepb", values="value")
    e["OLD_ALL"] = e.reindex(columns=OLD_TYPES).sum(axis=1, min_count=1)
    return e


def beneficiaries_by_type(d: pd.DataFrame, sex: str = "T") -> pd.DataFrame:
    return d[(d.table == "pension_beneficiaries_by_type") & (d.sex == sex)].pivot_table(index=["year", "iso3"], columns="spdepb", values="value")


def old_age_factors(d: pd.DataFrame, panel: pd.DataFrame, year: int) -> pd.DataFrame:
    """Per member in `year`: old-age spending (% GDP), coverage (beneficiaries per person 65+), share 65+ (% of population),
    spending per beneficiary (EUR and % of GDP per head), and the product check."""
    e, b = spending_by_type(d).xs(year), beneficiaries_by_type(d).xs(year)
    gdp, pop, sh = (wide(panel, n, EU27_ISO3).loc[year] for n in ("gdp_nominal_meur", "population", "wb_pop_65plus_pct"))
    out = pd.DataFrame({"spend_meur": e["OLD_ALL"], "beneficiaries": b["OLD_TOT"], "gdp_meur": gdp, "population": pop, "share65_pct": sh})
    out["spend_pct_gdp"] = out.spend_meur / out.gdp_meur * 100
    out["coverage"] = out.beneficiaries / (out.population * out.share65_pct / 100)
    out["per_benef_eur"] = out.spend_meur * 1e6 / out.beneficiaries
    out["per_benef_pct_gdppc"] = out.per_benef_eur / (out.gdp_meur * 1e6 / out.population) * 100
    out["product_pct_gdp"] = out.coverage * out.share65_pct * out.per_benef_pct_gdppc / 100
    return out.dropna(subset=["spend_pct_gdp", "coverage", "per_benef_pct_gdppc"])


def log_gap_shares(f: pd.DataFrame, factors: tuple[str, ...] = ("coverage", "share65_pct", "per_benef_pct_gdppc"), total: str = "spend_pct_gdp") -> pd.Series:
    """Italy's log gap to the median of the others for the total and for each factor; shares of the total gap and the residual (median of a product != product of medians)."""
    g = {c: np.log(f.loc[ITALY, c]) - np.log(f[c].drop(ITALY).median()) for c in (total, *factors)}
    out = pd.Series(g)
    shares = out[list(factors)] / out[total]
    return pd.concat([out.add_prefix("log_gap_"), shares.add_prefix("share_"), pd.Series({"residual_share": 1 - shares.sum()})])


def counterfactual_at_median(f: pd.DataFrame, factor: str) -> float:
    """Italy's old-age spending (% GDP) if one factor were at the median of the other members and the others stayed Italian."""
    return float(f.loc[ITALY, "spend_pct_gdp"] * f[factor].drop(ITALY).median() / f.loc[ITALY, factor])


def net_gross(d: pd.DataFrame, table: str = "old_age_net_pct_gross") -> pd.DataFrame:
    return d[d.table == table].pivot_table(index="year", columns="iso3", values="value")


def casellario_amount_shares(df: pd.DataFrame, year: int, by: str = "sesso") -> pd.DataFrame:
    """Share of pensioners (persons) in each monthly amount class (gross yearly pension income / 12), by `by` (sex, or area for the area table), in `year`."""
    t = df[df.year == year].groupby([by, "imp"], sort=False)["count"].sum().unstack(by)
    return (t / t.sum() * 100).reindex(AMOUNT_ORDER)


def share_below(shares: pd.DataFrame, limit: float) -> pd.Series:
    """Share of pensioners in classes whose upper bound is below `limit` EUR a month (a class boundary: 1000 -> classes up to "750 - 999")."""
    lows = pd.Series([amount_lower_bound(c) for c in shares.index], index=shares.index)
    assert (lows == limit).any(), f"{limit} is not a class boundary"
    return shares[lows < limit].sum()


AMOUNT_ORDER = ["Fino a 249", "250 - 499", "500 - 749", "750 - 999", "1000 - 1249", "1250 - 1499", "1500 - 1749", "1750 - 1999", "2000 - 2249", "2250 - 2499",
                "2500 - 2999", "3000 - 3499", "3500 - 3999", "4000 - 4499", "4500 - 4999", "5000 ed oltre"]  # Casellario labels (gross monthly = yearly / 12)


def amount_lower_bound(label: str) -> float:
    """Lower bound in EUR of a Casellario monthly amount class ("Fino a 249" -> 0, "1000 - 1249" -> 1000, "5000 ed oltre" -> 5000)."""
    return 0.0 if label.lower().startswith("fino") else float(label.split()[0])
