"""Pension series (posts 07-07.4): ESSPROS spending and beneficiaries by type, the old-age spending decomposition, net against gross, and Casellario (INPS) summaries;
for post 07.1 (notebook 45) also people aged 55+ by labour status, pensioners against people 65+, retirements by channel and age, the 55-64 employment event study, and the regions.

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


# --- Post 07.1 (notebook 45): who receives a pension -------------------------------------------------------------------------------

CASELLARIO_SERIES = Path("data/external/casellario_pensioni_series.csv")
EXIT_CHANNELS = Path("data/external/pension_exit_channels.csv")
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
    """Pensioners (persons) and pension benefits at 31 December, all institutions (Casellario): Istat-INPS PDF editions to 2019 (latest edition of each year;
    no 2020; benefits missing 2013-2017) and the INPS interactive tables from 2021, with benefits per pensioner."""
    cs = pd.read_csv(path).drop_duplicates("year", keep="last").set_index("year")[["pensioners", "benefits"]]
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
    """Hand-transcribed counts by start year: old age, early net of Quota 100, Quota 100 (UPB-INPS 2022, Tab. 4, 2018-2021) and Opzione donna (INPS flow reports, Tav. 3, 2020-2025)."""
    return pd.read_csv(path).pivot(index="year", columns="channel", values="count")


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
    shares of assistance and survivors' benefits, share of INPS pensions topped up to the minimum (totally, partially or frozen)."""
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

CUMULO_SERIES = Path("data/external/casellario_cumulo_series.csv")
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


def type_overlap(d: pd.DataFrame, year: int, sex: str = "T") -> pd.DataFrame:
    """ESSPROS, per member: pension types per pensioner ((old age + disability + survivors recipients) / persons with any pension; 1 = nobody combines types) and the share of
    survivors' pension recipients who also receive an old-age pension ((OLD_TOT + SRV - OLD_SRV) / SRV, %)."""
    b = beneficiaries_by_type(d, sex).xs(year)
    return pd.DataFrame({"types_per_pensioner": (b.OLD_TOT + b.DIS_TOT + b.SRV) / b.TOTAL, "survivors_with_old_age_pct": (b.OLD_TOT + b.SRV - b.OLD_SRV) / b.SRV * 100})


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
