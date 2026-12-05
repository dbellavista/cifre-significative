"""Competition indicators from public data: accounting markups by industry (national accounts) and enterprise births and deaths (business demography), Italy against the other EU27 members.

Prompted by the AGCM-Banca d'Italia report "Lo stato della concorrenza in Italia" (October 2026), which finds with Eurostat data (its Appendix C) that Italy's markups are above the EU average, mostly in services, but in line
with it once the labour of the self-employed is costed, and that Italy's enterprise birth and death rates are about 3 and 2 points below the EU average in 2021-23. Both claims are re-computed here from public tables.

Markup (accounting, as in the report): output over output minus gross operating surplus and mixed income, mu = P1 / (P1 - GOS), GOS = B1G - D1 - D29X39 (value added minus compensation of employees minus other taxes less
subsidies on production). In national accounts, mixed income (the self-employed's pay for their own work) sits inside GOS, so a country with many self-employed looks like a high-margin country. The `corrected` markup imputes to
each self-employed person the average compensation of an employee of the same industry and year: GOS_c = GOS - (EMP - SAL) x D1 / SAL. Both are accounting ratios (average, not marginal cost) and both are descriptive.

Aggregates follow the report: the output-weighted mean of the section markups over C-J, M, N (`CJMN`), industry C-F (`CF`) and services G-N without K and L (`GN`), only for country-years with every section of the aggregate.
Italy is judged by its rank among the members (placebo ranking: two-sided p = 2 min(rank from top, rank from bottom) / n, smallest 2/n, about 0.074 with 27 members, so nothing can reach q < 0.05: the results are orderings).

Business demography: birth rate = births / active enterprises, death rate = deaths / active, net = the difference, per section and over the ten sections of the report (sums, only with all ten). Two Eurostat vintages
(`old` 2004-2020, `new` 2021 onwards) that are never combined; deaths of the last year are provisional."""
import numpy as np
import pandas as pd

from cifresignificative.studies.italy_productivity.analysis import corr
from cifresignificative.studies.italy_productivity.analysis.data import (
    EU27_ISO3,
    ITALY,
    PROCESSED,
)

SECTIONS = {"C": "manufacturing", "D": "electricity and gas", "E": "water and waste", "F": "construction", "G": "trade", "H": "transport and storage", "I": "accommodation and food", "J": "information and communication",
            "M": "professional services", "N": "administrative services"}
AGGREGATES = {"CJMN": list(SECTIONS), "CF": ["C", "D", "E", "F"], "GN": ["G", "H", "I", "J", "M", "N"]}
DETAIL = {"C21": "pharmaceuticals", "E36": "water supply", "G45": "motor vehicle trade", "G46": "wholesale", "G47": "retail", "H51": "air transport", "J61": "telecommunications", "M69_M70": "legal, accounting, management",
          "M71": "architecture and engineering", "M74_M75": "other professional, veterinary", "N77": "rental and leasing"}
WINDOWS = {"start": (2010, 2012), "report": (2021, 2023), "pre_covid": (2017, 2019)}
PEERS = ["DEU", "FRA", "ESP"]
MIN_COUNTRIES = 15


def load_markup() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "markup.parquet")


def load_bd() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "business_demography.parquet")


def markups(m: pd.DataFrame, self_wage: float = 1.0) -> pd.DataFrame:
    """Per (iso3, year, nace_r2) of the EU27 members: `gos`, `raw` and `corrected` markups, `self_share` (self-employed share of employment) and `p1` (weight). `self_wage` scales the compensation imputed to a self-employed
    person relative to the average employee of the industry (1 = the same; 0.5 is a robustness check: many own-account workers earn less). Rows without positive output, employees or cost base are dropped."""
    d = m[m.iso3.isin(EU27_ISO3)].dropna(subset=["p1", "b1g", "d1", "d29x39"]).copy()
    d["gos"] = d.b1g - d.d1 - d.d29x39
    d["self_share"] = ((d.emp - d.sal) / d.emp).where(d.emp > 0)
    imputed = self_wage * (d.emp - d.sal).clip(lower=0) * d.d1 / d.sal.where(d.sal > 0)
    d["gos_c"] = d.gos - imputed
    d["raw"] = (d.p1 / (d.p1 - d.gos)).where((d.p1 > 0) & (d.p1 > d.gos))
    d["corrected"] = (d.p1 / (d.p1 - d.gos_c)).where((d.p1 > 0) & (d.p1 > d.gos_c) & imputed.notna())
    return d[["iso3", "year", "nace_r2", "p1", "gos", "gos_c", "self_share", "raw", "corrected", "flag"]].reset_index(drop=True)


def aggregate(mk: pd.DataFrame, aggregates: dict[str, list[str]] = AGGREGATES) -> pd.DataFrame:
    """Output-weighted mean of the section markups (and of the self-employed share, weighted by output too: a weight, not an employment share) for each aggregate, only for country-years with all its sections."""
    out = []
    for name, secs in aggregates.items():
        d = mk[mk.nace_r2.isin(secs)].dropna(subset=["raw", "corrected"])
        n = d.groupby(["iso3", "year"]).nace_r2.nunique()
        d = d.set_index(["iso3", "year"]).loc[n[n == len(secs)].index].reset_index()
        g = d.assign(wr=d.raw * d.p1, wc=d.corrected * d.p1, ws=d.self_share * d.p1).groupby(["iso3", "year"])[["wr", "wc", "ws", "p1"]].sum()
        out.append(pd.DataFrame({"raw": g.wr / g.p1, "corrected": g.wc / g.p1, "self_share": g.ws / g.p1, "p1": g.p1}).reset_index().assign(nace_r2=name))
    return pd.concat(out, ignore_index=True)


def window_mean(d: pd.DataFrame, years: tuple[int, int], cols: list[str]) -> pd.DataFrame:
    """Mean of `cols` per (iso3, nace_r2) over the inclusive window, only where every year of the window has a value."""
    w = d[d.year.between(*years)].dropna(subset=cols)
    n = w.groupby(["iso3", "nace_r2"]).year.nunique()
    full = n[n == years[1] - years[0] + 1].index
    return w.groupby(["iso3", "nace_r2"])[cols].mean().loc[full]


def rank_position(v: pd.Series, iso3: str = ITALY) -> dict:
    """Italy's value, the median and mean of the others, rank (1 = highest), n and the two-sided placebo p."""
    v = v.dropna()
    top, bottom = int((v >= v[iso3] - 1e-12).sum()), int((v <= v[iso3] + 1e-12).sum())
    o = v.drop(iso3)
    return {"n": len(v), "italy": float(v[iso3]), "median_others": float(o.median()), "mean_others": float(o.mean()), "rank": top, "p": min(1.0, 2 * min(top, bottom) / len(v))}


def levels(mk: pd.DataFrame, window: tuple[int, int] = WINDOWS["report"], units: list[str] | None = None, peers: list[str] = PEERS, iso3: str = ITALY) -> pd.DataFrame:
    """Italy's position on the raw and corrected markup averaged over `window`, per unit (aggregates and sections), with the value of each peer. BH q within each measure over the ten sections (the family); aggregates carry none."""
    units = units or [*AGGREGATES, *SECTIONS]
    w = window_mean(mk, window, ["raw", "corrected", "self_share"])
    rows = []
    for u in units:
        if u not in w.index.get_level_values("nace_r2"):
            continue
        x = w.xs(u, level="nace_r2")
        for measure in ("raw", "corrected"):
            v = x[measure]
            if iso3 not in v.index or v.notna().sum() < MIN_COUNTRIES:
                continue
            rows.append({"unit": u, "measure": measure, "window": f"{window[0]}-{window[1]}", **rank_position(v, iso3), "italy_self_share": float(x.self_share.get(iso3, np.nan)),
                         **{f"value_{p}": float(v.get(p, np.nan)) for p in peers}})
    d = pd.DataFrame(rows)
    return _sections_fdr(d)


def changes(mk: pd.DataFrame, start: tuple[int, int] = WINDOWS["start"], end: tuple[int, int] = WINDOWS["report"], units: list[str] | None = None, iso3: str = ITALY) -> pd.DataFrame:
    """Italy's position on the change of the raw and corrected markup between two windows (difference of window means, in markup units x 100 = points), per unit; BH q within each measure over the ten sections."""
    units = units or [*AGGREGATES, *SECTIONS]
    a, b = window_mean(mk, start, ["raw", "corrected"]), window_mean(mk, end, ["raw", "corrected"])
    dd = (b - a).dropna(how="all") * 100
    rows = []
    for u in units:
        if u not in dd.index.get_level_values("nace_r2"):
            continue
        x = dd.xs(u, level="nace_r2")
        for measure in ("raw", "corrected"):
            v = x[measure]
            if iso3 not in v.dropna().index or v.notna().sum() < MIN_COUNTRIES:
                continue
            rows.append({"unit": u, "measure": measure, "window": f"{start[0]}-{start[1]} to {end[0]}-{end[1]}", **rank_position(v, iso3)})
    return _sections_fdr(pd.DataFrame(rows))


def _sections_fdr(d: pd.DataFrame) -> pd.DataFrame:
    if d.empty:
        return d
    parts = []
    for _, g in d[d.unit.isin(list(SECTIONS))].groupby("measure"):
        parts.append(corr.fdr(g.reset_index(drop=True))[["unit", "measure", "q_value"]])
    q = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["unit", "measure", "q_value"])
    return d.merge(q, how="left", on=["unit", "measure"])


def placebo_focus(mk: pd.DataFrame, window: tuple[int, int] = WINDOWS["report"], measure: str = "raw") -> pd.DataFrame:
    """Every member in turn as the focus country: its median rank across the ten sections and the number of sections where it is in the top three. Italy's numbers are read against this distribution (a placebo ranking of the
    pattern, not of one value): a country with many self-employed should look 'high' on the raw measure and ordinary on the corrected one."""
    w = window_mean(mk, window, [measure])[measure].unstack("nace_r2")[list(SECTIONS)]
    w = w[w.notna().sum(axis=1) >= len(SECTIONS) - 1]
    rk = w.rank(ascending=False)
    return pd.DataFrame({"median_rank": rk.median(axis=1), "top3_sections": (rk <= 3).sum(axis=1), "n_sections": w.notna().sum(axis=1)}).assign(n_countries=len(w)).sort_values("median_rank")


def correction_gap(mk: pd.DataFrame, window: tuple[int, int] = WINDOWS["report"], unit: str = "CJMN") -> pd.DataFrame:
    """Per country: raw minus corrected markup (points) and the self-employed share, window means. The gap is mechanically larger where self-employment is larger: shown to read Italy's position, not as a finding."""
    w = window_mean(mk, window, ["raw", "corrected", "self_share"]).xs(unit, level="nace_r2")
    return w.assign(gap=(w.raw - w.corrected) * 100).sort_values("gap", ascending=False)


def series(mk: pd.DataFrame, unit: str, iso3: str = ITALY) -> pd.DataFrame:
    """Year by year: Italy's raw and corrected markup of `unit`, the median of the other members and their number."""
    d = mk[mk.nace_r2 == unit].dropna(subset=["raw", "corrected"])
    o = d[d.iso3 != iso3].groupby("year")
    it = d[d.iso3 == iso3].set_index("year")
    return pd.DataFrame({"italy_raw": it.raw, "italy_corrected": it.corrected, "median_raw": o.raw.median(), "median_corrected": o.corrected.median(), "n_others": o.size()}).dropna(subset=["italy_raw"])


# Business demography

def bd_rates(bd: pd.DataFrame, sections: tuple[str, ...] = tuple(SECTIONS)) -> pd.DataFrame:
    """Birth, death and net rates (% of active enterprises) per (iso3, year, vintage, nace_r2) of the EU27 members, plus `CJMN` = the sums over the ten sections (only with births, deaths and active in all ten)."""
    d = bd[bd.iso3.isin(EU27_ISO3)].copy()
    s = d[d.nace_r2.isin(list(sections))].dropna(subset=["active", "births", "deaths"])
    n = s.groupby(["iso3", "year", "vintage"]).nace_r2.nunique()
    s = s.set_index(["iso3", "year", "vintage"]).loc[n[n == len(sections)].index].groupby(level=["iso3", "year", "vintage"])[["active", "births", "deaths"]].sum().reset_index().assign(nace_r2="CJMN")
    d = pd.concat([d, s], ignore_index=True)
    d = d[d.active > 0]
    d["birth_rate"], d["death_rate"] = d.births / d.active * 100, d.deaths / d.active * 100
    d["net_rate"] = d.birth_rate - d.death_rate
    return d[["iso3", "year", "vintage", "nace_r2", "active", "births", "deaths", "birth_rate", "death_rate", "net_rate", "flag"]].reset_index(drop=True)


def bd_position(r: pd.DataFrame, years: tuple[int, int] = WINDOWS["report"], vintage: str = "new", units: list[str] | None = None, iso3: str = ITALY) -> pd.DataFrame:
    """Italy's position on the window means of the three rates per unit (`CJMN`, the economy aggregate of the vintage, sections); BH q within each rate over the ten sections."""
    units = units or ["CJMN", "B-S_X_O_S94" if vintage == "new" else "B-S_X_K642", *SECTIONS]
    d = r[r.vintage == vintage]
    w = window_mean(d, years, ["birth_rate", "death_rate", "net_rate"])
    rows = []
    for u in units:
        if u not in w.index.get_level_values("nace_r2"):
            continue
        x = w.xs(u, level="nace_r2")
        for measure in ("birth_rate", "death_rate", "net_rate"):
            v = x[measure]
            if iso3 not in v.dropna().index or v.notna().sum() < MIN_COUNTRIES:
                continue
            rows.append({"unit": u, "measure": measure, "window": f"{years[0]}-{years[1]}", **rank_position(v, iso3)})
    return _sections_fdr(pd.DataFrame(rows))


def bd_series(r: pd.DataFrame, unit: str = "CJMN", iso3: str = ITALY) -> pd.DataFrame:
    """Year by year, per vintage: Italy's three rates, the median of the others, Italy's rank on the birth rate and the number of members."""
    rows = []
    for (v, y), g in r[r.nace_r2.isin([unit])].groupby(["vintage", "year"]):
        g = g.set_index("iso3")
        if iso3 not in g.index or len(g) < MIN_COUNTRIES:
            continue
        o = g.drop(iso3)
        rows.append({"vintage": v, "year": y, "n": len(g), **{f"italy_{m}": g.at[iso3, m] for m in ("birth_rate", "death_rate", "net_rate")},
                     **{f"median_{m}": o[m].median() for m in ("birth_rate", "death_rate", "net_rate")}, "rank_birth": int((g.birth_rate >= g.at[iso3, "birth_rate"] - 1e-12).sum()),
                     "italy_flag": g.at[iso3, "flag"]})
    return pd.DataFrame(rows)


def run_markup_all(out=None) -> dict[str, pd.DataFrame]:
    from .experiments import OUT
    out = OUT if out is None else out
    out.mkdir(parents=True, exist_ok=True)
    raw = load_markup()
    sec = markups(raw)
    mk = pd.concat([sec, aggregate(sec)], ignore_index=True)
    half = markups(raw, self_wage=0.5)
    mk_half = pd.concat([half, aggregate(half)], ignore_index=True)
    r = bd_rates(load_bd())
    res = {"k1_markup": mk, "k2_levels": levels(mk), "k3_changes": changes(mk), "k4_levels_pre_covid": levels(mk, WINDOWS["pre_covid"]), "k5_levels_half_wage": levels(mk_half),
           "k6_detail": levels(mk, units=list(DETAIL)), "k7_placebo_raw": placebo_focus(mk, measure="raw").reset_index(), "k8_placebo_corrected": placebo_focus(mk, measure="corrected").reset_index(),
           "k9_bd_rates": r, "k10_bd_position": bd_position(r), "k11_bd_series": bd_series(r), "k12_bd_position_old": bd_position(r, (2017, 2019), "old")}
    for k, v in res.items():
        v.to_parquet(out / f"{k}.parquet")
    return res
