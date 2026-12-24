"""Italy beside the other EU27 members: the country sets and the two helpers every chart and study shares."""
import numpy as np
import pandas as pd

from cifresignificative.core.countries import EU27

EU27_ISO3 = sorted(EU27.values())
BENCHMARKS = ["GBR", "USA", "JPN"]
ITALY = "ITA"


def wide(panel: pd.DataFrame, indicator: str, countries=None) -> pd.DataFrame:
    """year x iso3 table for one indicator (EU27 members + benchmarks; aggregates excluded)."""
    d = panel[panel.indicator == indicator]
    d = d[d.iso3.isin(countries or [*EU27_ISO3, *BENCHMARKS])]
    return d.pivot(index="year", columns="iso3", values="value").sort_index()


def eu_median_ex_italy(w: pd.DataFrame, min_share: float = 0.7) -> pd.Series:
    """Median of the other EU27 members (Italy excluded so it is not compared with itself).

    A year is left empty when fewer than `min_share` of the countries that ever report this series have a value, so a
    handful of early reporters (e.g. provisional last-year data) cannot masquerade as the EU median.
    """
    others = w[[c for c in w.columns if c in EU27_ISO3 and c != ITALY]]
    needed = max(3, int(np.ceil(min_share * others.notna().any().sum())))
    return others.median(axis=1).where(others.notna().sum(axis=1) >= needed)
