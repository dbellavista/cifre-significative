"""Pension series (posts 07-07.5): ESSPROS spending and beneficiaries by type, the old-age spending decomposition, net against gross, and Casellario (INPS) summaries;
for post 07.1 (notebook 45) also people aged 55+ by labour status, pensioners against people 65+, retirements by channel and age, the 55-64 employment event study, and the regions.

Decomposition (ESSPROS old age = OLD + AOLD + PART; beneficiaries `OLD_TOT`, persons counted once):
    old-age spending / GDP = (beneficiaries / people 65+) x (people 65+ / population) x (spending per beneficiary / GDP per head)
The three factors multiply exactly, so log differences against the median of the other members add up (`log_gap_shares`); the median of a product is
not the product of the medians, so the parts are shares of Italy's log gap to each factor's median, reported with the residual. Coverage divides year-end old-age beneficiaries, including those living abroad, by the resident population aged 65+.
Beneficiaries living abroad or under age 65 can raise the ratio.
"""
from collections.abc import Sequence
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
EXTERNAL = Path(__file__).resolve().parents[5] / "data" / "external"  # committed curated tables, found from any working directory (as core/glossary.py)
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


# --- Post 07.1 (notebook 45): who receives a pension -------------------------------------------------------------------------------

CASELLARIO_SERIES = EXTERNAL / "casellario_pensioni_series.csv"
EXIT_CHANNELS = EXTERNAL / "pension_exit_channels.csv"
INPS = PROCESSED / "inps_pensioni.parquet"


def lfs_status(d: pd.DataFrame) -> pd.DataFrame:
    """People 55+ by labour status (LFS `lfsa_pganws`): one row per iso3, year, sex, age band, with the shares of the population employed, unemployed and inactive (%)."""
    w = d[d.table == "lfs_status_55plus_ths"].pivot_table(index=["iso3", "year", "sex", "age"], columns="wstatus", values="value")
    for c in ("EMP", "UNE", "INAC"):
        w[f"{c.lower()}_pct"] = w[c] / w.POP * 100
    return w.reset_index()


def lfs_compare(st: pd.DataFrame, col: str, year: int, sex: str, age: str, ascending: bool = False) -> dict:
    """`vs_others` for one status share (rank 1 = highest unless `ascending`)."""
    g = st[(st.year == year) & (st.sex == sex) & (st.age == age)].set_index("iso3")[col]
    return vs_others(g, ascending)


def pensioners_series(ip: pd.DataFrame, path: Path = CASELLARIO_SERIES) -> pd.DataFrame:
    """Pensioners (persons) and pension benefits at 31 December, all institutions (Casellario): Istat-INPS PDF editions to 2019 (for each year and column the latest edition
    that reports a value: the "Condizioni di vita" editions of 2013 and 2014 have pensioners but no benefits, so benefits come from the edition before; no 2020; benefits missing 2015-2017)
    and the INPS interactive tables from 2021, with benefits per pensioner."""
    cs = pd.read_csv(path).groupby("year")[["pensioners", "benefits"]].last()  # last non-empty value per column, in file (edition) order
    new = pd.DataFrame({"pensioners": ip[ip.table == "benef_tipo_sesso"].groupby("year")["count"].sum(), "benefits": ip[ip.table == "prest_tipo_sesso"].groupby("year")["count"].sum()})
    out = pd.concat([cs[cs.index < new.index.min()], new]).sort_index()
    out["benefits_per_pensioner"] = out.benefits / out.pensioners
    return out


def pensioners_per_65(d: pd.DataFrame, panel: pd.DataFrame, spdepb: str = "TOTAL") -> pd.DataFrame:
    """ESSPROS pension beneficiaries (persons, counted once within `spdepb`) per resident aged 65+, year x member (includes recipients under 65 and abroad)."""
    b = beneficiaries_by_type(d)[spdepb].unstack("iso3")
    pop, sh = (wide(panel, n, EU27_ISO3) for n in ("population", "wb_pop_65plus_pct"))
    return (b / (pop * sh / 100)).dropna(how="all").reindex(columns=[c for c in EU27_ISO3 if c in b.columns])


def awarded_by_channel(ip: pd.DataFrame) -> pd.DataFrame:
    """INPS pensions awarded each year (osservatorio 376, year of award, 1997-2025): old-age and early (`Anticipate`) counts, mean ages, mean monthly amounts, early per 100 old-age."""
    a = ip[ip.table == "liquidate_serie"].pivot_table(index="year", columns="sottocateg", values=["count", "mean_age", "mean_month_eur"])
    out = pd.DataFrame({"old_age": a[("count", "Vecchiaia")], "early": a[("count", "Anticipate")], "age_old_age": a[("mean_age", "Vecchiaia")], "age_early": a[("mean_age", "Anticipate")],
                        "eur_old_age": a[("mean_month_eur", "Vecchiaia")], "eur_early": a[("mean_month_eur", "Anticipate")]})
    out["early_per_100_old_age"] = out.early / out.old_age * 100
    return out


def exit_channels(path: Path = EXIT_CHANNELS) -> pd.DataFrame:
    """Hand-transcribed counts by start year: old age, early net of Quota 100, Quota 100 (UPB-INPS 2022, Tab. 4, 2018-2021) and Opzione donna (INPS flow reports, Tav. 3, 2020-2025; 2026 is January-September)."""
    return pd.read_csv(path).pivot(index="year", columns="channel", values="count")


COHORT_55_59 = {2005: "Y35-39", 2010: "Y40-44", 2015: "Y45-49", 2020: "Y50-54", 2025: "Y55-59"}  # the generation born about 1966-1970


def employment_by_age(d: pd.DataFrame, sex: str, ages: dict[int, str] | None = None) -> pd.DataFrame:
    """`vs_others` of the employment rate (LFS `lfsa_ergan`) for one sex, one row per (year, age) of `ages` (default: the generation aged 55-59 in 2025, followed every five years), with the gap in points.
    A generation is a repeated cross-section: residents of that age in that year, so migration and deaths change its members."""
    e = d[(d.table == "lfs_employment_rate_by_age") & (d.sex == sex)]
    rows = {y: {"age": a, **vs_others(e[(e.year == y) & (e.age == a)].set_index("iso3")["value"])} for y, a in (ages or COHORT_55_59).items()}
    out = pd.DataFrame(rows).T
    out["gap"] = out.italy - out["median"]
    return out


def employment_age_profile(d: pd.DataFrame, sex: str, year: int) -> pd.DataFrame:
    """The same comparison across age groups in one year (rows = age groups 35-39 to 60-64)."""
    e = d[(d.table == "lfs_employment_rate_by_age") & (d.sex == sex) & (d.year == year)]
    out = pd.DataFrame({a: vs_others(g.set_index("iso3")["value"]) for a, g in e.groupby("age")}).T
    out["gap"] = out.italy - out["median"]
    return out


def exits_by_sex(ip: pd.DataFrame) -> pd.DataFrame:
    """INPS flows (osservatorio 475) by year of start, sex and channel (old age, early): count, mean monthly amount and mean age at start (weighted by count), and the early share of the two channels (%)."""
    f = ip[(ip.table == "flussi") & ip.categ.isin(["Vecchiaia", "Anticipata"])]
    f = f.assign(eur=f.mean_month_eur * f["count"], age=f.mean_age_start * f["count"])
    g = f.groupby(["year", "sesso", "categ"])[["count", "eur", "age"]].sum()
    g[["eur", "age"]] = g[["eur", "age"]].div(g["count"], axis=0)
    out = g.unstack("categ")
    out["early_pct"] = out[("count", "Anticipata")] / out["count"].sum(axis=1) * 100
    return out


def _frame(panel: pd.DataFrame | None, indicator: str | pd.DataFrame) -> pd.DataFrame:
    if isinstance(indicator, pd.DataFrame):
        return indicator
    assert panel is not None, "a panel indicator name needs the panel"
    return wide(panel, indicator)


def _deviations(w: pd.DataFrame, base: tuple[int, int], exclude: tuple[str, ...], min_years: int) -> pd.DataFrame:
    units = [c for c in EU27_ISO3 if c not in exclude and w.get(c, pd.Series(dtype=float)).notna().sum() >= min_years]
    return w[units] - w.loc[slice(*base), units].mean()


def event_gaps(panel: pd.DataFrame | None, indicator: str | pd.DataFrame, window: tuple[int, int], base: tuple[int, int] = (2008, 2010), exclude: tuple[str, ...] = (), min_years: int = 16) -> dict:
    """Notebook 19's design with any post window: for each member, the change of `indicator` (a panel name, or a year x iso3 frame) against its `base` mean minus the median change
    of the other members, averaged over `window`; Italy's value, the median of the placebo values (controls without Italy) and Italy's rank (1 = largest rise).
    Members in `exclude` leave the comparison."""
    dev = _deviations(_frame(panel, indicator), base, exclude, min_years)
    g = {u: float((dev[u] - dev.drop(columns=list({u, ITALY})).median(axis=1)).loc[slice(*window)].mean()) for u in dev.columns}  # Italy never in a placebo's controls (as notebook 19)
    s = pd.Series(g)
    return {"italy": s[ITALY], "placebo_median": float(s.drop(ITALY).median()), "rank": int(s.rank(ascending=False, method="min")[ITALY]), "n": len(s)}


def event_path(panel: pd.DataFrame | None, indicator: str | pd.DataFrame, unit: str = ITALY, base: tuple[int, int] = (2008, 2010), exclude: tuple[str, ...] = (), min_years: int = 16) -> pd.Series:
    """Yearly path of the same gap for one member (change against the base mean minus the median change of the other members, Italy excluded from a placebo's controls)."""
    dev = _deviations(_frame(panel, indicator), base, exclude, min_years)
    return dev[unit] - dev.drop(columns=list({unit, ITALY})).median(axis=1)


def lfs_wide(st: pd.DataFrame, col: str, sex: str, age: str) -> pd.DataFrame:
    """year x iso3 frame of one LFS status share, for `event_gaps` / `event_path`."""
    return st[(st.sex == sex) & (st.age == age)].pivot(index="year", columns="iso3", values=col)


# Regions and NUTS2 (2021) codes; kept here because core/it_regions.py is not in the public export (publish/manifest.toml, author's call 2026-11-28)
REGION_NUTS2: dict[str, tuple[str, ...]] = {
    "PIEMONTE": ("ITC1",), "VALLE D'AOSTA": ("ITC2",), "LIGURIA": ("ITC3",), "LOMBARDIA": ("ITC4",), "TRENTINO ALTO ADIGE": ("ITH1", "ITH2"), "VENETO": ("ITH3",),
    "FRIULI VENEZIA GIULIA": ("ITH4",), "EMILIA ROMAGNA": ("ITH5",), "TOSCANA": ("ITI1",), "UMBRIA": ("ITI2",), "MARCHE": ("ITI3",), "LAZIO": ("ITI4",), "ABRUZZO": ("ITF1",),
    "MOLISE": ("ITF2",), "CAMPANIA": ("ITF3",), "PUGLIA": ("ITF4",), "BASILICATA": ("ITF5",), "CALABRIA": ("ITF6",), "SICILIA": ("ITG1",), "SARDEGNA": ("ITG2",)}
NUTS2_TO_REGION = {c: k for k, cs in REGION_NUTS2.items() for c in cs}


def region_key(name: str) -> str | None:
    """INPS and Casellario region labels ("Trentino-Alto-Adige", "EMILIA ROMAGNA", "FRIULI V.G.", "Valle d'Aosta/Vallee d'Aoste") -> a key of `REGION_NUTS2`; None for abroad and not allocable."""
    key = str(name).split("/")[0].replace("-", " ").upper().strip()
    key = {"FRIULI V.G.": "FRIULI VENEZIA GIULIA", "TRENTINO A.A.": "TRENTINO ALTO ADIGE"}.get(key, key)
    return key if key in REGION_NUTS2 else None
SOUTH = {"ABRUZZO", "MOLISE", "CAMPANIA", "PUGLIA", "BASILICATA", "CALABRIA", "SICILIA", "SARDEGNA"}  # Mezzogiorno (Istat)


def regions(ip: pd.DataFrame, d: pd.DataFrame, year: int) -> pd.DataFrame:
    """Per region in `year` (Casellario, region of residence; INPS in force and top-ups, region of the INPS office; Eurostat population 65+ and LFS employed, NUTS2 summed):
    pensioners, pensioners per person 65+ and per employed person, benefits per employed person, mean pension income a month (gross yearly / 12),
    shares of assistance and survivors' benefits, share of INPS pensions topped up to the minimum (totally, partially or frozen).
    Timing: pensioners at 31 December of `year` over the population aged 65+ at 1 January of the same `year` (the population of the following 1 January is published later);
    with a growing population 65+ this raises the ratio by about 1.5% (Italy 2024: 1.136 against 1.118, notebook 45)."""
    key = lambda df: df.assign(key=df.regione.map(region_key)).dropna(subset=["key"])  # drops abroad and not allocable
    y = ip[ip.year == year]
    b = key(y[y.table == "benef_regione_sesso"]).groupby("key")[["count", "amount_meur"]].sum()
    pr = key(y[y.table == "prest_regione_tipo_sesso"]).pivot_table(index="key", columns="tipo", values="count", aggfunc="sum")
    im = key(y[y.table == "integrate_minimo_regione"]).groupby("key")["count"].sum()
    vg = key(y[y.table == "vigenti_serie_regione"]).groupby("key")["count"].sum()
    r = d[d.table.isin(["nuts2_population_65plus", "nuts2_employed_ths"]) & (d.year == year) & d.geo.str.startswith("IT")]
    r = r.assign(key=r.geo.map(NUTS2_TO_REGION)).pivot_table(index="key", columns="table", values="value", aggfunc="sum")
    out = pd.DataFrame({"pensioners": b["count"], "pop65": r.nuts2_population_65plus, "employed": r.nuts2_employed_ths * 1e3, "benefits": pr.sum(axis=1)})
    out["pensioners_per_65"] = out.pensioners / out.pop65
    out["pensioners_per_employed"] = out.pensioners / out.employed
    out["benefits_per_employed"] = out.benefits / out.employed
    out["income_month_eur"] = b.amount_meur * 1e6 / b["count"] / 12
    out["assistance_pct"] = pr["Assistenziale"] / out.benefits * 100
    out["survivors_pct"] = pr["Superstiti"] / out.benefits * 100
    out["topped_up_pct"] = im / vg * 100
    out["south"] = out.index.isin(SOUTH)
    return out


# --- Post 07.1 (notebook 46): the cumulo of pensions --------------------------------------------------------------------------------

CUMULO_SERIES = EXTERNAL / "casellario_cumulo_series.csv"
CUMULO_TYPES = ("vecchiaia", "superstiti", "invalidita", "assistenza")  # INPS osservatori 415, 410, 414, 411


def cumulo(ip: pd.DataFrame, kind: str, cut: str, year: int | None = None) -> pd.DataFrame:
    """Casellario pensioners receiving pension type `kind`, split into "only this type" and "cumulo with other types", by `cut` (sesso, area, importo, regione, regione_sesso):
    long frame with `cum` (bool), count and amounts in EUR million of this type, of the other types and in total. The survivors' table has no amount of its own type:
    it is total minus other (only-survivors rows: total)."""
    t = ip[ip.table == f"cumulo_{kind}_{cut}"]
    if year is not None:
        t = t[t.year == year]
    t = t.assign(cum=t.tiposi.str.startswith("Cumulo"))
    own = t.amount_meur - t.amount_other_meur.fillna(0)
    return t.assign(amount_type_meur=t.amount_type_meur.where(t.amount_type_meur.notna() & (t.amount_type_meur > 0), own), amount_other_meur=t.amount_other_meur.fillna(0))


def cumulo_summary(ip: pd.DataFrame, kind: str, by: str | list[str], cut: str | None = None, year: int | None = None) -> pd.DataFrame:
    """Per group `by` (columns of the cut: sesso, zona, regione, imp): recipients, recipients in cumulo and their share (%), and the mean yearly amount (EUR) of this type and of the other types
    for those in cumulo, and of this type for those with only this type. `cut` defaults to `by` (area for zona, regione_sesso for regione + sesso)."""
    by = [by] if isinstance(by, str) else by
    t = cumulo(ip, kind, cut or by[0], year)
    if t.empty:
        raise ValueError(f"no cumulo_{kind}_{cut or by[0]} rows for {year}")
    g = t.groupby([*by, "cum"])[["count", "amount_type_meur", "amount_other_meur"]].sum().unstack("cum")
    out = pd.DataFrame({"recipients": g[("count", False)] + g[("count", True)], "in_cumulo": g[("count", True)]})
    out["cumulo_pct"] = out.in_cumulo / out.recipients * 100
    out["eur_type_cumulo"] = g[("amount_type_meur", True)] * 1e6 / g[("count", True)]
    out["eur_other_cumulo"] = g[("amount_other_meur", True)] * 1e6 / g[("count", True)]
    out["eur_type_only"] = g[("amount_type_meur", False)] * 1e6 / g[("count", False)]
    return out


def cumulo_classes(ip: pd.DataFrame, kind: str, year: int) -> pd.DataFrame:
    """Distribution (%) of recipients of `kind` by class of total pension income a month (gross yearly / 12, INPS classes in EUR), only this type against cumulo; INPS class order kept."""
    t = cumulo(ip, kind, "importo", year)
    g = t.groupby(["imp", "cum"], sort=False)["count"].sum().unstack("cum")
    return (g / g.sum() * 100).rename(columns={False: "only", True: "cumulo"})


def cumulo_series(path: Path = CUMULO_SERIES) -> pd.DataFrame:
    """Hand-transcribed Istat-INPS shares (2008-2022): pensioners with one, two, three or more pensions, women among those with two, survivors with another type (year x measure)."""
    return pd.read_csv(path).pivot(index="year", columns="measure", values="value")


def type_overlap(d: pd.DataFrame, year: int, sex: str = "T", early_labour: bool = False) -> pd.DataFrame:
    """ESSPROS, per member: pension types per pensioner ((old age + disability + survivors recipients) / persons with any pension; 1 = nobody combines types) and the share of
    survivors' pension recipients who also receive an old-age pension ((OLD_TOT + SRV - OLD_SRV) / SRV, %).
    The persons with any pension (TOTAL) include the recipients of early retirement for labour-market reasons (ERLM), a fourth type that the default numerator leaves out (as published in post 07.1);
    `early_labour` adds them where reported (the sensitivity check of notebook 46: it moves Slovakia, Belgium, Luxembourg and Poland, and Italy by 0.001)."""
    b = beneficiaries_by_type(d, sex).xs(year)
    types = b.OLD_TOT + b.DIS_TOT + b.SRV + (b.get("ERLM", pd.Series(0.0, index=b.index)).fillna(0.0) if early_labour else 0.0)
    return pd.DataFrame({"types_per_pensioner": types / b.TOTAL, "survivors_with_old_age_pct": (b.OLD_TOT + b.SRV - b.OLD_SRV) / b.SRV * 100})


def per_person_vs_per_type(d: pd.DataFrame, panel: pd.DataFrame, year: int) -> pd.DataFrame:
    """ESSPROS old age + survivors, per member, in % of GDP per head: spending per person receiving either (a person with both counts once, as in post 07) and spending per
    type received ((OLD_TOT + SRV) in the denominator, as if nobody combined the two types); `types_per_person` is their ratio. The gap between the two is what the cumulo
    of old-age and survivors' pensions adds to spending per pensioner."""
    e, b = spending_by_type(d).xs(year), beneficiaries_by_type(d).xs(year)
    gdp, pop = (wide(panel, n, EU27_ISO3).loc[year] for n in ("gdp_nominal_meur", "population"))
    gdppc, spend = gdp * 1e6 / pop, (e.OLD_ALL + e.SRV) * 1e6
    out = pd.DataFrame({"per_person_pct_gdppc": spend / b.OLD_SRV / gdppc * 100, "per_type_pct_gdppc": spend / (b.OLD_TOT + b.SRV) / gdppc * 100, "types_per_person": (b.OLD_TOT + b.SRV) / b.OLD_SRV})
    return out.dropna()


# --- Post 07.2 (notebook 47): monthly pension income -------------------------------------------------------------------------------
# Casellario tables of pensioners (persons) by class of total gross pension income a month (yearly / 12): `benef_importo` (sex, 2021-2025),
# `benef_area_importo_sesso` (area and sex, 2025), `benef_eta` (age and sex, counts and amounts), `benef_regione_sesso`, `benef_tipo_sesso`.

def class_bounds(labels: pd.Index | list[str]) -> pd.DataFrame:
    """Lower and upper bound (EUR a month) of each Casellario class; the top class ("5000 ed oltre") is open (upper = NaN)."""
    def upper(label: str) -> float:
        return np.nan if "oltre" in label else float(label.split()[-1]) + 1  # "500 - 749" -> 750, "Fino a 249" -> 250
    b = pd.DataFrame({"lo": [amount_lower_bound(c) for c in labels], "hi": [upper(c) for c in labels]}, index=list(labels))
    return b.sort_values("lo")


def class_percentile(counts: pd.Series, q: float) -> float:
    """Percentile `q` (0-1) of pension income a month from counts per class (index = Casellario labels), linear within the class it falls in.
    Raises if it falls in the open top class."""
    b = class_bounds(counts.index)
    c = counts.reindex(b.index).astype(float)
    cum = c.cumsum() / c.sum()
    i = int(np.searchsorted(cum.to_numpy(), q))
    prev = cum.iloc[i - 1] if i else 0.0
    lo, hi = b.lo.iloc[i], b.hi.iloc[i]
    if np.isnan(hi):
        raise ValueError(f"percentile {q} falls in the open top class")
    return float(lo + (q - prev) / (cum.iloc[i] - prev) * (hi - lo))


def class_of_percentile(counts: pd.Series, q: float) -> str:
    """Label of the class that contains percentile `q` (bounds of the interpolated value: the class is exact, the point inside it is not)."""
    b = class_bounds(counts.index)
    cum = counts.reindex(b.index).astype(float).cumsum() / counts.sum()
    return str(b.index[int(np.searchsorted(cum.to_numpy(), q))])


INCOME_QS = {"p10": 0.10, "p25": 0.25, "median": 0.50, "p75": 0.75, "p90": 0.90}


def income_summary(t: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    """Per group `by` of a Casellario table with classes (`imp`, `count`, `amount_meur`): pensioners, mean income a month (EUR, yearly / 12),
    interpolated percentiles (`INCOME_QS`), class holding the median, shares below 750 and 1000 and at or above 3000 EUR a month (%),
    and share of total pension income going to those at or above 3000 (%)."""
    by = [by] if isinstance(by, str) else by
    rows = []
    for key, g in t.groupby(by):
        c = g.groupby("imp")["count"].sum()
        a = g.groupby("imp")["amount_meur"].sum()
        lo = pd.Series([amount_lower_bound(x) for x in c.index], index=c.index)
        r = dict(zip(by, key if isinstance(key, tuple) else (key,), strict=True))
        r |= {"pensioners": c.sum(), "mean_month": a.sum() * 1e6 / c.sum() / 12}
        r |= {k: class_percentile(c, q) for k, q in INCOME_QS.items()}
        r |= {"median_class": class_of_percentile(c, 0.5), "below_750_pct": c[lo < 750].sum() / c.sum() * 100, "below_1000_pct": c[lo < 1000].sum() / c.sum() * 100,
              "from_3000_pct": c[lo >= 3000].sum() / c.sum() * 100, "income_from_3000_pct": a[lo >= 3000].sum() / a.sum() * 100}
        rows.append(r)
    return pd.DataFrame(rows).set_index(by)


# Six bands of monthly pension income (gross yearly / 12) used in post 07.2; all edges are INPS class boundaries. TIERS_SPLIT splits 2000-2999 at 2500.
TIERS: list[tuple[str, float, float]] = [("<750", 0, 750), ("750-999", 750, 1000), ("1000-1499", 1000, 1500), ("1500-1999", 1500, 2000), ("2000-2999", 2000, 3000), ("3000+", 3000, np.inf)]
TIERS_SPLIT: list[tuple[str, float, float]] = TIERS[:4] + [("2000-2499", 2000, 2500), ("2500-2999", 2500, 3000), TIERS[5]]


def tier_of(t: pd.DataFrame, tiers: Sequence[tuple[str, float, float]] = TIERS) -> pd.Series:
    """Band label of each row of a Casellario table with classes (`imp`), by the lower bound of its class (every band edge is a class boundary)."""
    lows = t.imp.map(amount_lower_bound)
    assert all(any(lo <= x < hi for _, lo, hi in tiers) for x in lows.unique())
    return lows.map(lambda x: next(lab for lab, lo, hi in tiers if lo <= x < hi))


def tier_table(t: pd.DataFrame, by: str | list[str], value: str = "count", tiers: Sequence[tuple[str, float, float]] = TIERS) -> pd.DataFrame:
    """Sum of `value` (`count` = persons, `amount_meur` = EUR million a year) per group `by` (rows) and band (columns, in band order) of a Casellario table with classes."""
    by = [by] if isinstance(by, str) else by
    g = t.assign(tier=tier_of(t, tiers)).groupby([*by, "tier"])[value].sum().unstack("tier")
    return g.reindex(columns=[lab for lab, _, _ in tiers]).fillna(0.0)


# Real-terms pairs: 2021 threshold -> 2025 class boundary closest to it after the HICP rise (2500 x 1.184 = 2959 ~ 3000; 1250 -> 1480 ~ 1500; 1500 -> 1776 ~ 1750).
# APPROXIMATE: the boundary is up to 1.4% away from the exact equivalent, which moves the 2025 share by 0.8-0.9 points, as much as the changes it would measure.
# The exact counts at the boundaries stay valid as counts (2.51 million at 3000 or more in 2025); for the real comparison use `real_shares`.
REAL_PAIRS = [(1250, 1500), (1500, 1750), (2500, 3000)]


def class_cdf(counts: pd.Series, x: float) -> float:
    """Share (0-1) of persons with pension income below `x` EUR a month, from counts per Casellario class, uniform inside each class (the open top class is taken as 3 times its lower bound)."""
    b = class_bounds(counts.index); c = counts.reindex(b.index).astype(float); c = c / c.sum()
    hi = b.hi.fillna(b.lo * 3)
    return float((c * ((x - b.lo) / (hi - b.lo)).clip(0, 1)).sum())


def real_shares(t: pd.DataFrame, year0: int, year1: int, deflator: pd.Series, thresholds: Sequence[float] = tuple(lo for lo, _ in REAL_PAIRS)) -> pd.DataFrame:
    """Share of pensioners (%) at or above each threshold of `year0` and at or above its equivalent in euros of `year1` (threshold x deflator[year1] / deflator[year0]),
    from a Casellario table with classes (`year`, `sesso`, `imp`, `count`), for both sexes ("Totale") and each sex. The `year0` share is exact when the threshold is a class boundary;
    the `year1` share is interpolated with `class_cdf` (persons evenly spread inside the class the equivalent falls in: an estimate). `boundary` and `pct1_boundary` give the nearest class boundary
    of `year1` and the exact share at or above it: an approximation of the equivalent, not a real comparison."""
    f = float(deflator.loc[year1] / deflator.loc[year0]); bounds = np.array(sorted({amount_lower_bound(i) for i in t.imp.unique()})); rows = []
    for lo in thresholds:
        eq = lo * f; near = float(bounds[np.abs(bounds - eq).argmin()])
        for sex, g in [("Totale", t), *t.groupby("sesso")]:
            c0, c1 = (g[g.year == y].groupby("imp")["count"].sum() for y in (year0, year1))
            rows.append({"threshold": lo, "sesso": sex, "equivalent": eq, "pct0": (1 - class_cdf(c0, lo)) * 100, "pct1": (1 - class_cdf(c1, eq)) * 100, "boundary": near, "pct1_boundary": (1 - class_cdf(c1, near)) * 100})
    out = pd.DataFrame(rows).set_index(["threshold", "sesso"])
    return out.assign(change=out.pct1 - out.pct0)


REGION_AREA = {"Nord ovest": ["PIEMONTE", "VALLE D'AOSTA", "LOMBARDIA", "LIGURIA"], "Nord est": ["TRENTINO ALTO ADIGE", "VENETO", "FRIULI VENEZIA GIULIA", "EMILIA ROMAGNA"],
               "Centro": ["TOSCANA", "UMBRIA", "MARCHE", "LAZIO"], "Sud": ["ABRUZZO", "MOLISE", "CAMPANIA", "PUGLIA", "BASILICATA", "CALABRIA"], "Isole": ["SICILIA", "SARDEGNA"]}  # INPS areas


def region_tier_estimate(ip: pd.DataFrame, year: int = 2025, tiers: Sequence[tuple[str, float, float]] = TIERS_SPLIT) -> pd.DataFrame:
    """ESTIMATE of the persons per band of pension income by region and sex (INPS publishes classes only for the 5 areas, and means and counts by region).
    Each region takes the true class distribution of its area and sex, rescaled by k = (mean of the region) / (mean of the area) (income x k, shape unchanged).
    Rows: region x sex, with `n` (exact), `k` and the estimated persons per band. Backtest (notebook 47): predicting each area from its zone (Centre-North / South) with the same rule
    errs by 1.5 points on average and 3.4 at most for the share below 1000, by under 1 on average above 2500 and 3000."""
    a = ip[(ip.table == "benef_area_importo_sesso") & (ip.year == year)]
    r = ip[(ip.table == "benef_regione_sesso") & (ip.year == year)].assign(reg=lambda t: t.regione.map(region_key)).dropna(subset=["reg"])
    rows = []
    for zona, regs in REGION_AREA.items():
        for sex in ("Femmine", "Maschi"):
            g = a[(a.zona == zona) & (a.sesso == sex)]; cz = g.groupby("imp")["count"].sum(); mz = g.amount_meur.sum() / g["count"].sum()
            for _, x in r[(r.sesso == sex) & r.reg.isin(regs)].iterrows():
                k = x.amount_meur / x["count"] / mz; edges = [class_cdf(cz, e / k) for e in sorted({t[1] for t in tiers})[1:] + [np.inf] if np.isfinite(e)]
                cuts = [0.0, *edges, 1.0]
                rows.append({"regione": x.reg, "sesso": sex, "zona": zona, "n": x["count"], "k": k} | {lab: (cuts[i + 1] - cuts[i]) * x["count"] for i, (lab, _, _) in enumerate(tiers)})
    return pd.DataFrame(rows).set_index(["regione", "sesso"])


def top_income_threshold(t: pd.DataFrame, share: float = 0.5) -> dict[str, float]:
    """Monthly income `x` (EUR, yearly / 12) such that the pensioners at `x` or more receive `share` of all pension income, from a Casellario table with classes (`imp`, `count`, `amount_meur`).
    The point falls inside one INPS class; there the persons are taken as evenly spread (an estimate: the class is exact, `x` is not). Also returns the persons from `x` up (`persons`, `persons_pct`),
    and the exact bracket: lower bound of the class, with the share of income and of persons from that bound up (`lo`, `lo_income_pct`, `lo_persons_pct`) and the same from the next class bound (`hi`...)."""
    c = t.groupby("imp")[["count", "amount_meur"]].sum().reindex(AMOUNT_ORDER).fillna(0.0)
    lows = pd.Series([amount_lower_bound(i) for i in c.index], index=c.index); n, a = c["count"].sum(), c.amount_meur.sum()
    n_top, a_top = c["count"][::-1].cumsum()[::-1], c.amount_meur[::-1].cumsum()[::-1]
    i = int(np.argmax((a_top / a < share).to_numpy())) - 1  # last class from which the top still receives at least `share`
    i = max(i, 0)
    lo = lows.iloc[i]; hi = lows.iloc[i + 1]; cl = c.iloc[i]; need = share * a - a_top.iloc[i + 1]  # income still needed from inside class i, EUR million a year
    w = hi - lo  # persons uniform on [lo, hi): income from the persons above x = N (hi^2 - x^2) / (2 w) x 12 / 1e6
    x = float(np.sqrt(hi**2 - 2 * w * need * 1e6 / (cl["count"] * 12)))
    persons = n_top.iloc[i + 1] + cl["count"] * (hi - x) / w
    return {"x": x, "persons": float(persons), "persons_pct": float(persons / n * 100), "lo": float(lo), "lo_income_pct": float(a_top.iloc[i] / a * 100), "lo_persons_pct": float(n_top.iloc[i] / n * 100),
            "hi": float(hi), "hi_income_pct": float(a_top.iloc[i + 1] / a * 100), "hi_persons_pct": float(n_top.iloc[i + 1] / n * 100)}


# --- Indexation (perequazione) of the January of year t, on the monthly instalment (rata) of December t-1 ------------------------------------------------
# rate = % change applied (final values); minimo = monthly minimum pension (EUR) on which the bands are multiples: the final value of the year before (2101.52 = 4 x 525.38 in 2023, 2271.76 = 4 x 567.94 in 2024); kind: "marginal" = the coefficient applies to the slice of the pension
# inside each band (100% up to 4 x minimo, 90% from 4 to 5, 75% above 5: law 388/2000 art. 69 and 160/2019 c. 478, years 2022, 2025, 2026); "bracket" = one coefficient on the whole pension by its band (law 197/2022 c. 309 for 2023,
# 213/2023 c. 135 for 2024), with the guarantee that a pension never ends below the top of the previous band after its own indexation. Sources: INPS circulars 197/2021, 20/2023, 1/2024, 23/2025 (rates, thresholds), notice of 19 Dec 2025 (2026).
INDEX_BREAKS = (4, 5, 6, 8, 10)  # multiples of the minimo where the coefficient changes
INDEX_RULES: dict[int, dict] = {
    2022: {"rate": 1.9, "minimo": 515.58, "kind": "marginal", "coefs": (1.0, 0.90, 0.75)},
    2023: {"rate": 8.1, "minimo": 525.38, "kind": "bracket", "coefs": (1.0, 0.85, 0.53, 0.47, 0.37, 0.32)},
    2024: {"rate": 5.4, "minimo": 567.94, "kind": "bracket", "coefs": (1.0, 0.85, 0.53, 0.47, 0.37, 0.22)},
    2025: {"rate": 0.8, "minimo": 598.61, "kind": "marginal", "coefs": (1.0, 0.90, 0.75)},
    2026: {"rate": 1.4, "minimo": 603.40, "kind": "marginal", "coefs": (1.0, 0.90, 0.75)},
}
NORMAL_COEFS = (1.0, 0.90, 0.75)  # the ordinary rule by slices (law 160/2019 c. 478), suspended in 2023 and 2024: the yardstick for the cuts
# January 2027, kept out of INDEX_RULES because the rate is provisional (decree of 13 November 2026, Gazzetta Ufficiale 274 of 24 November, art. 2) and the Casellario of December 2026 is not out: budget bill for 2027, bracket rule with guarantee bands for that year only.
# "chamber" = art. 1 c. 234 as passed by the Chamber on 22 December 2026 (Senate bill 2132); "initial" = art. 55 of the government's text; "normal" = the ordinary rule by slices. The minimo is the 2026 one (611.85 EUR).
RULES_2027: dict[str, dict] = {
    "chamber": {"rate": 3.2, "minimo": 611.85, "kind": "bracket", "coefs": (1.0, 0.90, 0.60, 0.47, 0.37, 0.32)},
    "initial": {"rate": 3.2, "minimo": 611.85, "kind": "bracket", "coefs": (1.0, 0.85, 0.53, 0.47, 0.37, 0.32)},
    "normal": {"rate": 3.2, "minimo": 611.85, "kind": "marginal", "coefs": NORMAL_COEFS},
}
RULE_2027_EVERY_YEAR: dict[int, dict] = {t: {**r, "kind": "bracket", "coefs": RULES_2027["chamber"]["coefs"]} for t, r in INDEX_RULES.items()}  # what if: the bands of the 2027 bill in every January 2022-2026, at each year's own rate and minimo (the bill has them for 2027 only)
MIN_EXTRA = {2023: 1.5, 2024: 2.7, 2025: 2.2, 2026: 1.3}  # extra percentage points for pensions at or below the minimo (law 197/2022 c. 310, then budget laws); the 6.4 for people 75+ in 2023 is not modelled


def indexed_rata(y: np.ndarray, rule: dict) -> np.ndarray:
    """Monthly instalment after the January indexation, from the instalment `y` (EUR) of December before, under `rule` (an `INDEX_RULES` entry)."""
    y = np.asarray(y, dtype=float); r = rule["rate"] / 100; m = rule["minimo"]; c = rule["coefs"]; lim = np.array(INDEX_BREAKS, dtype=float) * m
    if rule["kind"] == "marginal":
        return y + r * (np.minimum(y, lim[0]) * c[0] + np.clip(y - lim[0], 0, lim[1] - lim[0]) * c[1] + np.maximum(y - lim[1], 0) * c[2])
    k = np.searchsorted(lim, y, side="left")  # 0: up to 4 x minimo ... 5: above 10 x minimo
    coef = np.array(c)[k]; new = y * (1 + r * coef)
    floor = np.where(k > 0, lim[np.maximum(k - 1, 0)] * (1 + r * np.array(c)[np.maximum(k - 1, 0)]), 0.0)  # guarantee band: top of the previous band, indexed
    return np.maximum(new, floor)


def person_grid(counts: pd.Series, amounts_meur: pd.Series, bins: int = 40, tail_bins: int = 400) -> pd.DataFrame:
    """Persons spread inside each Casellario class (columns `x` = income a month in the post's measure, yearly / 12, and `w` = persons) so that each class keeps its persons and its total amount.
    Evenly inside closed classes; the open top class follows a Pareto tail from its lower bound with the class mean."""
    rows = []
    for imp in counts.index:
        n, a = float(counts[imp]), float(amounts_meur[imp])
        if n <= 0:
            continue
        lo = amount_lower_bound(imp); mean = a * 1e6 / n / 12
        if "oltre" in imp:
            alpha = mean / (mean - lo) if mean > lo else 50.0; u = (np.arange(tail_bins) + 0.5) / tail_bins; x = lo * (1 - u) ** (-1 / alpha); k = tail_bins
        else:
            hi = float(imp.split()[-1]) + 1 if not imp.lower().startswith("fino") else 250.0; x = lo + (np.arange(bins) + 0.5) * (hi - lo) / bins; k = bins
        x = x * mean / x.mean()  # keep the class total amount exactly
        rows.append(pd.DataFrame({"x": x, "w": n / k, "imp": imp}))
    return pd.concat(rows, ignore_index=True)


def indexation_cost(g: pd.DataFrame, rule: dict, line: float | None = None, tiers: Sequence[tuple[str, float, float]] = TIERS_SPLIT) -> pd.DataFrame:
    """Cost of one January indexation on the persons of `person_grid` `g` (EUR million a year, gross): `actual` (rule), `normal` (the ordinary rule by slices at the same rate: `normal - actual` is what a cut took away) and `full` (the whole rate on every pension), total and by band of income in `tiers`,
    plus the same for those at or above `line` EUR a month (`top` = the top quarter, the half-income line). Instalment = x x 12 / 13 (13 instalments a year)."""
    y = g.x.to_numpy() * 12 / 13; new = indexed_rata(y, rule); gain = new / y - 1; normal = indexed_rata(y, {**rule, "kind": "marginal", "coefs": NORMAL_COEFS}) / y - 1; annual = g.x.to_numpy() * 12 * g.w.to_numpy()  # yearly amount of each group of persons
    d = pd.DataFrame({"actual": annual * gain / 1e6, "normal": annual * normal / 1e6, "full": annual * rule["rate"] / 100 / 1e6, "x": g.x, "w": g.w}); d["band"] = [next(lab for lab, lo, hi in tiers if lo <= v < hi) for v in d.x]
    d["persons"] = d.w; out = d.groupby("band")[["actual", "normal", "full", "persons"]].sum().reindex([t[0] for t in tiers]); out.loc["Totale"] = out.sum()
    if line is not None:
        out.loc["Top quarto"] = d[d.x >= line][["actual", "normal", "full", "persons"]].sum()
    return out


def indexation_costs(ip: pd.DataFrame, rules: dict[int, dict] | None = None, base: int | None = None) -> pd.DataFrame:
    """`indexation_cost` for every January in `rules` on the Casellario of the December before (both sexes), the top quarter being the persons at or above the half-income line of that December.
    Rows: year x (band, "Totale", "Top quarto"); columns `actual`, `normal`, `full`, `persons`; `line` = the half-income line (EUR a month) of the base year.
    `base` = one Casellario year for every January, when that of the December before is not out yet (January 2027 on 2025)."""
    parts = []
    for t, rule in (rules or INDEX_RULES).items():
        b = ip[(ip.table == "benef_importo") & (ip.year == (t - 1 if base is None else base))]; c = b.groupby("imp")[["count", "amount_meur"]].sum().reindex(AMOUNT_ORDER)
        line = top_income_threshold(b)["x"]; o = indexation_cost(person_grid(c["count"], c.amount_meur), rule, line); o["line"] = line; o["year"] = t; parts.append(o.reset_index(names="row"))
    return pd.concat(parts).set_index(["year", "row"])


def indexation_factors(prices: pd.Series, wages: pd.Series, gdp: pd.Series) -> pd.DataFrame:
    """Yearly growth (%) of prices, wages per head and real GDP (years with all three), `rule` = the lowest of the three, not below zero, and `binding` = which one is the lowest (ties: the first in the order prices, wages, gdp).
    `tie` flags the years in which two or three factors share the lowest value (the published rates have one decimal, so prices and real GDP can coincide) and `lowest` names every factor at the lowest value ("prices+gdp" in a tie):
    count the years by `lowest`, not by `binding`, which gives a tie to the first factor in the order."""
    d = pd.DataFrame({"prices": prices, "wages": wages, "gdp": gdp}).dropna()
    at_min = pd.DataFrame(np.isclose(d.to_numpy(), d.min(axis=1).to_numpy()[:, None], rtol=0, atol=1e-9), index=d.index, columns=d.columns)
    return d.assign(rule=d.min(axis=1).clip(lower=0.0), binding=d.idxmin(axis=1), tie=at_min.sum(axis=1) > 1, lowest=["+".join(c for c in d.columns if r[c]) for _, r in at_min.iterrows()])


def anchor_rates(prices: float, wages: float, gdp: float) -> dict[str, float]:
    """Yearly increase (%) under five anchors, none below zero: `prices`; `wages` (may exceed prices); `half` = half prices and half real GDP growth, never above prices (the Greek formula: min(50% GDP + 50% CPI, CPI)); `lowest` = the lowest of the three; `highest` = the highest of prices, wages and 2.5% (the UK rule for the state pension)."""
    return {k: max(0.0, float(v)) for k, v in {"prices": prices, "wages": wages, "half": min(prices, (prices + gdp) / 2), "lowest": min(prices, wages, gdp), "highest": max(prices, wages, 2.5)}.items()}


def protected_income(x: np.ndarray, prices: float, rate: float, threshold: float) -> np.ndarray:
    """Pension income a month `x` after an indexation by slices: the full price increase (%) on the part up to `threshold`, `rate` (%) on the part above it."""
    x = np.asarray(x, dtype=float)
    return x + (np.minimum(x, threshold) * prices + np.maximum(x - threshold, 0) * rate) / 100


def protected_costs(ip: pd.DataFrame, rates: dict[int, float], threshold: float) -> pd.DataFrame:
    """Cost (EUR billion a year, gross) of `protected_income` for every January of `INDEX_RULES`, on the Casellario of the December before (same persons and amounts as `indexation_costs`: each year starts from the real pensions, not from those the rule would have left).
    `rates` = the rate above the threshold by January (above prices too, if the anchor grew more); columns `total` and `top` (persons at or above the half-income line)."""
    out = {}
    for t, rule in INDEX_RULES.items():
        b = ip[(ip.table == "benef_importo") & (ip.year == t - 1)]; c = b.groupby("imp")[["count", "amount_meur"]].sum().reindex(AMOUNT_ORDER); g = person_grid(c["count"], c.amount_meur); x = g.x.to_numpy()
        gain = (protected_income(x, rule["rate"], rates[t], threshold) - x) * 12 * g.w.to_numpy() / 1e9
        out[t] = {"total": gain.sum(), "top": gain[x >= top_income_threshold(b)["x"]].sum()}
    return pd.DataFrame(out).T


def income_by_sex(ip: pd.DataFrame) -> pd.DataFrame:
    """`income_summary` of `benef_importo` by year and sex, plus a "Totale" sex for both together."""
    t = ip[ip.table == "benef_importo"]
    return pd.concat([income_summary(t, ["year", "sesso"]), income_summary(t.assign(sesso="Totale"), ["year", "sesso"])]).sort_index()


def mean_income(ip: pd.DataFrame, table: str, by: str | list[str], year: int | None = None) -> pd.DataFrame:
    """Pensioners and mean pension income a month (EUR, yearly / 12) per group of a Casellario table without classes (benef_eta, benef_regione_sesso, benef_tipo_sesso)."""
    t = ip[ip.table == table]
    if year is not None:
        t = t[t.year == year]
    g = t.groupby(by, sort=False)[["count", "amount_meur"]].sum()
    return g.assign(mean_month=g.amount_meur * 1e6 / g["count"] / 12).rename(columns={"count": "pensioners"})[["pensioners", "mean_month"]]


def to_real(values: pd.DataFrame | pd.Series, base_year: int, deflator: pd.Series) -> pd.DataFrame | pd.Series:
    """Rows indexed by year (first level) in EUR of `base_year`: values x deflator[base] / deflator[year]."""
    years = values.index.get_level_values(0)
    f = (deflator.loc[base_year] / deflator.reindex(years)).to_numpy()
    return values.mul(f, axis=0)


CONTRIBUTION_RATES = EXTERNAL / "oecd_pension_contribution_rates.csv"
SURVIVOR_RULES = EXTERNAL / "survivor_pension_rules.csv"
OECD_PRIVATE = PROCESSED / "pensions_oecd_private.parquet"
GIAS = PROCESSED / "inps_gias.parquet"
GIAS_SUPPLEMENTS = {"fourteenth": (28,), "social_supplements": (2, 38, 43)}  # group numbers of table 13A in the 2025 report (numbering changes between reports)
GIAS_SUPPLEMENTS_BY_REPORT = {2024: {"fourteenth": (29,), "social_supplements": (2, 39, 47)}, 2025: GIAS_SUPPLEMENTS}  # same items (law 127/2007 art. 5; law 140/1985, law 448/2001 art. 38, law 197/2022 c. 310), read by name in each report


def minimum_topup_meur(ip: pd.DataFrame, year: int, categories: Sequence[str] = ("Vecchiaia", "Superstite")) -> float:
    """Yearly cost (EUR million) of the top-up to the minimum pension alone, not of the whole pension: INPS pensions topped up on 1 January of `year` x mean top-up a month x 13 instalments."""
    t = ip[(ip.table == "integrate_minimo") & (ip.year == year) & ip.catego.isin(list(categories))]
    return float((t["count"] * t.mean_topup_month_eur).sum() * 13 / 1e6)


def assistance_in_pensions(ip: pd.DataFrame, gias: pd.DataFrame, year: int = 2024, report: int = 2025, categories: Sequence[str] = ("Vecchiaia", "Superstite")) -> pd.Series:
    """Income-related parts paid inside Italy's old-age and survivors' pensions (EUR million): social allowance (with its supplements), top-up to the minimum, fourteenth instalment, social supplements.
    An upper bound for these two types: the GIAS items of the last two also cover some disability pensions. Civil invalidity benefits are not here: ESSPROS puts them outside old age and survivors.
    `report` = the INPS report the GIAS table comes from (its group numbers: `GIAS_SUPPLEMENTS_BY_REPORT`); `categories` = the pension categories whose top-up to the minimum is counted
    (old age only: ("Vecchiaia",); the GIAS items cannot be split by category and stay whole)."""
    g = gias[(gias.table == "13A") & (gias.report == report) & (gias.year == year) & (gias["item"] == "Totale")].groupby("group_no").amount_eur.sum() / 1e6
    return pd.Series({"social_allowance": g.loc[1], "minimum_topup": minimum_topup_meur(ip, year, categories), **{k: g.loc[list(n)].sum() for k, n in GIAS_SUPPLEMENTS_BY_REPORT[report].items()}})


def pension_ratio(d: pd.DataFrame, panel: pd.DataFrame, year: int, net: bool = False) -> pd.DataFrame:
    """ESSPROS old-age and survivors' pensions per member, % of GDP (`old`, `survivors`, `total`). `net`: after taxes and contributions, applying to pensions the net/gross ratio of the whole function (approximation)."""
    e, gdp = spending_by_type(d).xs(year), wide(panel, "gdp_nominal_meur", EU27_ISO3).loc[year]
    out = pd.DataFrame({"old": e.OLD_ALL / gdp * 100, "survivors": e.SRV / gdp * 100}).reindex(EU27_ISO3)
    if net:
        out["old"] *= net_gross(d).loc[year] / 100; out["survivors"] *= net_gross(d, "survivors_net_pct_gross").loc[year] / 100
    return out.assign(total=out.old + out.survivors)


def survivors_factors(d: pd.DataFrame, panel: pd.DataFrame, year: int) -> pd.DataFrame:
    """Survivors' pensions per member: recipients per 100 residents aged 65+ (recipients of any age, also abroad), spending per recipient (% of GDP per head) and spending (% of GDP)."""
    e, b = spending_by_type(d).xs(year).SRV, beneficiaries_by_type(d).xs(year).SRV
    gdp, pop, sh = (wide(panel, n, EU27_ISO3).loc[year] for n in ("gdp_nominal_meur", "population", "wb_pop_65plus_pct"))
    return pd.DataFrame({"per_100_65plus": b / (pop * sh / 100) * 100, "per_recipient_pct_gdppc": e / b * pop / gdp * 100, "spend_pct_gdp": e / gdp * 100}).reindex(EU27_ISO3)


def public_private(year: int = 2021, path: Path = OECD_PRIVATE) -> pd.DataFrame:
    """OECD SOCX old-age and survivors' spending, public and private (mandatory + voluntary), % of GDP, EU members with both. Italy's private part is mostly the severance pay (TFR), not pension funds."""
    o = pd.read_parquet(path); o = o[o.iso3.isin(EU27_ISO3) & (o.year == year)]
    w = o[o.indicator.str.startswith("socx_oldage")].pivot_table(index="iso3", columns="indicator", values="value").rename(columns={"socx_oldage_public_pct_gdp": "public", "socx_oldage_private_pct_gdp": "private"}).dropna()
    return w.assign(total=w.public + w.private)


def funded_share(d: pd.DataFrame, year: int = 2021) -> pd.Series:
    """Funded schemes' share (%) of all accrued pension entitlements (national accounts, stock on stock)."""
    f, u = (d[(d.table == f"{k}_pension_entitlements_pct_gdp") & (d.year == year)].set_index("iso3").value for k in ("funded", "unfunded"))
    return f / (f + u) * 100


def contribution_rates(path: Path = CONTRIBUTION_RATES) -> pd.Series:
    """OECD effective mandatory pension contribution rate at the average wage, employee + employer (%), the 22 EU members in the OECD."""
    return pd.read_csv(path, comment="#").set_index("iso3").effective_rate_pct


def explanation_tests(d: pd.DataFrame, panel: pd.DataFrame, ip: pd.DataFrame, gias: pd.DataFrame) -> pd.DataFrame:
    """Post 07.5: Italy against the median of the other members before and after each explanation, one at a time. Each pair has its own year and countries, so gaps are compared within a pair and never added up.
    `assistance` takes the assistance out of Italy only (the case most favourable to the explanation); `survivors` drops survivors' pensions everywhere; `funds` adds private spending, `funds_no_tfr` without Italy's private part."""
    b24, b23, n23, pp = pension_ratio(d, panel, 2024).total, pension_ratio(d, panel, 2023).total, pension_ratio(d, panel, 2023, net=True).total, public_private()
    a = b24.copy(); a[ITALY] -= assistance_in_pensions(ip, gias).sum() / wide(panel, "gdp_nominal_meur", EU27_ISO3).loc[2024, ITALY] * 100
    nt = pp.total.copy(); nt[ITALY] = pp.public[ITALY]
    pairs = {"assistance": (b24, a), "survivors": (b24, pension_ratio(d, panel, 2024).old), "funds": (pp.public, pp.total), "funds_no_tfr": (pp.public, nt), "taxes": (b23, n23)}
    rows = {(k, w): vs_others(s) for k, pair in pairs.items() for w, s in zip(("before", "after"), pair, strict=True)}
    return pd.DataFrame(rows).T.assign(gap=lambda x: x.italy - x["median"])


def combined_tests(d: pd.DataFrame, panel: pd.DataFrame, ip: pd.DataFrame, gias: pd.DataFrame, year: int = 2023, report: int = 2024) -> pd.DataFrame:
    """Post 07.5: the explanations that can be put on one base, taken together. One year (`year`, the latest with ESSPROS net benefits) and one source family for every member (ESSPROS, % of GDP),
    so that the steps, unlike the pairs of `explanation_tests`, are comparable with each other. Rows (Italy, median of the other members, rank, members, gap in points of GDP):
    `gross` = old-age and survivors' pensions; `net` = after taxes and contributions; `gross_no_survivors` = old-age pensions only; `net_no_survivors` = taxes and survivors together
    (old-age pensions net of taxes: the figure of post 07); `net_no_survivors_no_assistance` = the same with the assistance paid inside Italy's old-age pensions in `year` taken out of Italy only
    (INPS accounts of `report`, in % of GDP: social allowance, top-up to the minimum of old-age pensions, fourteenth instalment and social supplements).
    The last step is rough and the most favourable to the explanations: the assistance is an upper bound (see `assistance_in_pensions`), it is taken out in full as if no tax were paid on it,
    the other members keep theirs, and it sets an INPS amount against ESSPROS spending. Private pensions are not here: OECD SOCX is another source family, with 20 members and 2021 data."""
    g, n = pension_ratio(d, panel, year), pension_ratio(d, panel, year, net=True)
    a = n.old.copy(); a[ITALY] -= assistance_in_pensions(ip, gias, year, report, categories=("Vecchiaia",)).sum() / wide(panel, "gdp_nominal_meur", EU27_ISO3).loc[year, ITALY] * 100
    steps = {"gross": g.total, "net": n.total, "gross_no_survivors": g.old, "net_no_survivors": n.old, "net_no_survivors_no_assistance": a}
    return pd.DataFrame({k: vs_others(v) for k, v in steps.items()}).T.assign(gap=lambda x: x.italy - x["median"])
