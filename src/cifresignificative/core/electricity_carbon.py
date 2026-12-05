"""Carbon intensity of the electricity CONSUMED in each EU27 member (g CO2e/kWh, imports included), 2019 onwards.

No official series measures it (the EEA indicator and Eurostat are production-based), so it is computed from public tables:
- domestic generation intensity g: EEA "GHG emission intensity of electricity generation" (direct emissions, `sources.eea_electricity`);
- physical imports by partner: Eurostat `nrg_ti_eh`; gross production, imports, exports: Eurostat `nrg_cb_e` (`catalog.EUROSTAT_ELECTRICITY`);
- intensity of the non-EU partners: Ember (LIFE-CYCLE, `sources.ember`), an upper bound for a direct figure.

Two methods, both annual (they ignore that flows and the mix vary hour by hour, which the hourly flow-tracing of Electricity Maps does capture):
- `one_step` (headline): imports carry the generation intensity of the exporting country; exports leave at the domestic generation intensity.
  C_i = (g_i (GEP_i - EXP_i) + sum_p M_ip g_p) / (GEP_i - EXP_i + IMP_i)
- `pooled`: production and imports mix in one pool; exports and consumption take the pool's intensity, so re-exports (transit countries) pass on what they imported.
  C_i = (g_i GEP_i + sum_p M_ip C_p) / (GEP_i + IMP_i), solved jointly for the 27 (non-EU partners fixed at their generation intensity).
Non-EU partners have two bounds: `nonEU = "ember"` (their Ember life-cycle intensity, headline) and `nonEU = "zero"` (lower bound). Imports Germany reports as partner NSP (not specified) are
allocated to the EU members whose exports to Germany are missing from its partner list, using those members' own reported exports to Germany (mirror data), capped at the NSP total;
the rest (Switzerland and Norway, which are not EU reporters) gets the EU-27 average generation intensity under `ember` and zero under `zero`.
The partner tables end one year before the supply table: for the last supply year the partner shares of the previous year are applied to that year's total imports (`partner_year` records
it) and the EEA value is an early estimate (`provisional`). EEA intensities are CO2-equivalent (CO2 is nearly all of it for power plants); the request asked g CO2/kWh.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from cifresignificative.core.clean import jsonstat
from cifresignificative.core.countries import EU27
from cifresignificative.core.sources import eea_electricity, ember, eurostat

FIRST_YEAR = 2019
TINY_GWH = 1.0  # a partner without an intensity is tolerated only below this yearly flow
MEMBERS = sorted(EU27)
RAW = eurostat.ELECTRICITY_DIR


def load_inputs(raw: Path = RAW) -> dict[str, pd.DataFrame]:
    """Raw inputs: `supply` [geo, year, GEP, IMP, EXP], `imports`/`exports` [geo, year, partner, gwh], `g` [geo, year, gco2e_kwh, last_year] (EEA), `nonEU` [partner, year, gco2e_kwh_lca] (Ember)."""
    sup = jsonstat.parse(raw / "elec_supply.json", keep=("nrg_bal",))
    sup = sup[sup.geo.isin(MEMBERS)].pivot_table(index=["geo", "year"], columns="nrg_bal", values="value").reset_index()
    flows = {}
    for k in ("imports", "exports"):
        d = jsonstat.parse(raw / f"elec_{k}_partner.json", keep=("partner",))
        flows[k] = d[d.geo.isin(MEMBERS) & d.partner.ne("TOTAL") & d.value.gt(0)].rename(columns={"value": "gwh"})[["geo", "year", "partner", "gwh"]]
    return {"supply": sup, **flows, "g": eea_electricity.load(), "nonEU": ember.load_intensity()}


def allocate_nsp(imports: pd.DataFrame, exports: pd.DataFrame) -> pd.DataFrame:
    """Replace partner NSP (not specified) with mirror exports of EU members absent from the reporter's partner list (scaled down if they exceed NSP); the remainder becomes partner `NSP_REST`."""
    out = [imports[imports.partner.ne("NSP")]]
    for (geo, year), nsp in imports[imports.partner.eq("NSP")].groupby(["geo", "year"]).gwh.sum().items():
        listed = set(imports[(imports.geo == geo) & (imports.year == year)].partner)
        mirror = exports[(exports.partner == geo) & (exports.year == year) & ~exports.geo.isin(listed)].groupby("geo").gwh.sum()
        scale = min(1.0, nsp / mirror.sum()) if mirror.sum() > 0 else 0.0
        alloc = pd.DataFrame({"geo": geo, "year": year, "partner": mirror.index, "gwh": mirror.to_numpy() * scale})
        rest = nsp - alloc.gwh.sum()
        out += [alloc, pd.DataFrame({"geo": [geo], "year": [year], "partner": ["NSP_REST"], "gwh": [rest]})] if rest > 1e-9 else [alloc]
    return pd.concat(out, ignore_index=True)


def extend_partners(imports: pd.DataFrame, supply: pd.DataFrame) -> pd.DataFrame:
    """Add the supply years after the last partner year: previous partner shares times that year's total imports; column `partner_year` = year of the shares used."""
    imports = imports.assign(partner_year=imports.year)
    last = int(imports.year.max())
    extra = []
    for year in sorted(supply.year[supply.year > last].unique()):
        shares = imports[imports.year == last].assign(gwh=lambda d: d.gwh / d.groupby("geo").gwh.transform("sum"))
        total = supply[supply.year == year].set_index("geo").IMP
        extra.append(shares.assign(year=year, gwh=shares.gwh * shares.geo.map(total)).dropna(subset=["gwh"]))
    return pd.concat([imports, *extra], ignore_index=True)


def partner_intensity(year: int, g: pd.DataFrame, non_eu: pd.DataFrame, mode: str) -> dict[str, float]:
    """Generation intensity of every possible partner in `year`: EEA for EU members, Ember (or zero) for the rest, EU-27 average (or zero) for `NSP_REST`."""
    gy = g[g.year == year].set_index("geo").gco2e_kwh
    out = {k: float(v) for k, v in gy.items() if k in EU27}
    if mode == "zero":
        return out | {p: 0.0 for p in non_eu.partner.unique()} | {"NSP_REST": 0.0}
    carried = non_eu[non_eu.year <= year].sort_values("year").groupby("partner").last()  # Ukraine has no Ember value from 2023: last value carried forward
    return out | carried.gco2e_kwh_lca.to_dict() | {"NSP_REST": float(gy["EU27_2020"])}


def compute(inputs: dict[str, pd.DataFrame], first_year: int = FIRST_YEAR) -> pd.DataFrame:
    """One row per (geo, year, method, nonEU): `gco2e_kwh` consumed, `gen_gco2e_kwh` (EEA, production), import share of consumption, non-EU share of imports, `partner_year`, `provisional`."""
    sup, g = inputs["supply"], inputs["g"]
    imp = extend_partners(allocate_nsp(inputs["imports"], inputs["exports"]), sup)
    last_eea = int(g.year.max())
    rows = []
    for year in range(first_year, min(int(sup.year.max()), last_eea) + 1):
        s = sup[sup.year == year].set_index("geo").reindex(MEMBERS)
        gi = g[g.year == year].set_index("geo").gco2e_kwh.reindex(MEMBERS)
        m = imp[imp.year == year]
        if s[["GEP", "EXP"]].isna().any().any() or gi.isna().any():
            raise ValueError(f"{year}: missing supply or EEA values for {sorted(set(s.index[s.GEP.isna()]) | set(gi.index[gi.isna()]))}")
        mat = m.pivot_table(index="geo", columns="partner", values="gwh", aggfunc="sum").reindex(MEMBERS).fillna(0.0)
        imports = mat.sum(axis=1)
        non_eu = mat[[c for c in mat.columns if c not in EU27]].sum(axis=1)
        p_year = m.groupby("geo").partner_year.max().reindex(MEMBERS)
        for mode in ("ember", "zero"):
            gp = partner_intensity(year, g, inputs["nonEU"], mode)
            unknown = [c for c in mat.columns if c not in gp and mat[c].sum() > TINY_GWH]
            if unknown:
                raise ValueError(f"{year}: no intensity for partners {unknown}")
            gp_vec = pd.Series({c: gp.get(c, gp["NSP_REST"]) for c in mat.columns})  # partners without a value (Andorra, Liechtenstein: < 0.1 GWh a year) as NSP_REST
            # one step: exports at the domestic generation intensity
            dom = s.GEP - s.EXP
            one = (gi * dom + mat.mul(gp_vec, axis=1).sum(axis=1)) / (dom + imports)
            # pooled: solve C = (g GEP + M_eu C + M_noneu g_noneu) / (GEP + IMP) by fixed-point iteration (import shares < 1, so it converges)
            eu_cols = [c for c in mat.columns if c in EU27]
            m_eu = mat[eu_cols].reindex(columns=MEMBERS, fill_value=0.0).to_numpy()
            fixed = (gi * s.GEP).to_numpy() + mat.drop(columns=eu_cols).mul(gp_vec.drop(eu_cols), axis=1).sum(axis=1).to_numpy()
            denom = (s.GEP + imports).to_numpy()
            c = one.to_numpy()
            for _ in range(500):
                new = (fixed + m_eu @ c) / denom
                if np.max(np.abs(new - c)) < 1e-9:
                    break
                c = new
            else:
                raise RuntimeError(f"{year}: pooled intensities did not converge")
            for method, val in (("one_step", one.to_numpy()), ("pooled", c)):
                rows.append(pd.DataFrame({"geo": MEMBERS, "year": year, "method": method, "nonEU": mode, "gco2e_kwh": val, "gen_gco2e_kwh": gi.to_numpy(),
                                          "import_share": (imports / (dom + imports)).to_numpy(), "nonEU_import_share": (non_eu / imports.where(imports > 0)).fillna(0.0).to_numpy(),
                                          "partner_year": p_year.to_numpy(), "provisional": year == last_eea}))
    out = pd.concat(rows, ignore_index=True)
    out["iso3"] = out.geo.map(EU27)
    return out


def ranked(d: pd.DataFrame) -> pd.DataFrame:
    """Add, within each (year, method, nonEU): `rank` (1 = lowest intensity of 27, ties share the lower rank) and `median_others` (median of the other 26)."""
    def one(x: pd.DataFrame) -> pd.DataFrame:
        v = x.gco2e_kwh.to_numpy()
        med = [float(np.median(np.delete(v, i))) for i in range(len(v))]
        return x.assign(rank=x.gco2e_kwh.rank(method="min").astype(int), median_others=med)
    return pd.concat([one(x) for _, x in d.groupby(["year", "method", "nonEU"])], ignore_index=True)


def claims(d: pd.DataFrame, focus: str = "IT") -> dict[str, float | int]:
    """Computed figures for the focus country (headline: one_step, nonEU=ember) plus the robustness checks."""
    r = ranked(d)
    head = r[(r.method == "one_step") & (r.nonEU == "ember")].set_index(["geo", "year"])
    firm = int(r.loc[~r.provisional, "year"].max())
    last = int(r.year.max())
    out: dict[str, float | int] = {"first_year": FIRST_YEAR, "last_firm_year": firm, "last_year": last}
    for y in range(FIRST_YEAR, last + 1):
        f = head.loc[(focus, y)]
        out |= {f"{focus}_{y}": round(float(f.gco2e_kwh)), f"{focus}_{y}_median_others": round(float(f.median_others)), f"{focus}_{y}_rank": int(f["rank"]),
                f"{focus}_{y}_generation": round(float(f.gen_gco2e_kwh))}
    for y in (firm, last):
        alt = r[(r.geo == focus) & (r.year == y)].set_index(["method", "nonEU"])
        out |= {f"{focus}_{y}_rank_min": int(alt["rank"].min()), f"{focus}_{y}_rank_max": int(alt["rank"].max()),
                f"{focus}_{y}_min": round(float(alt.gco2e_kwh.min())), f"{focus}_{y}_max": round(float(alt.gco2e_kwh.max()))}
    change = head.gco2e_kwh.unstack("year").pipe(lambda w: w[firm] / w[FIRST_YEAR] - 1)
    out[f"{focus}_change_{FIRST_YEAR}_{firm}_pct"] = round(100 * float(change[focus]), 1)
    out[f"{focus}_change_{FIRST_YEAR}_{firm}_rank"] = int(change.rank(method="min", ascending=False)[focus])  # 1 = smallest fall (or largest rise) of 27
    others = head.reset_index()
    others = others[others.geo.ne(focus)].groupby("year").gco2e_kwh.median()
    out[f"others_median_change_{FIRST_YEAR}_{firm}_pct"] = round(100 * float(others[firm] / others[FIRST_YEAR] - 1), 1)  # change of the median of the other 26
    return out
