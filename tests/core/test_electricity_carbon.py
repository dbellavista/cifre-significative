"""Consumption-based electricity carbon intensity: the formulas on a toy system, then coverage and invariants on the local data (skipped when absent)."""
import pandas as pd
import pytest

from cifresignificative.core import electricity_carbon as ec
from cifresignificative.core.countries import EU27
from cifresignificative.core.sources import eea_electricity, ember


def _toy() -> dict[str, pd.DataFrame]:
    """27 members, all isolated with g = 100, except IT importing 20 from FR (g 50) and 10 from CH (Ember 40), and DE with 30 not specified of which AT reports 12 as exports to DE."""
    members = sorted(EU27)
    sup = pd.DataFrame({"geo": members, "year": 2024, "GEP": 100.0, "IMP": 0.0, "EXP": 0.0})
    sup.loc[sup.geo == "IT", ["IMP", "EXP"]] = [30.0, 10.0]
    sup.loc[sup.geo == "DE", "IMP"] = 30.0
    imports = pd.DataFrame({"geo": ["IT", "IT", "DE"], "year": 2024, "partner": ["FR", "CH", "NSP"], "gwh": [20.0, 10.0, 30.0]})
    exports = pd.DataFrame({"geo": ["AT"], "year": 2024, "partner": ["DE"], "gwh": [12.0]})
    g = pd.DataFrame({"geo": [*members, "EU27_2020"], "year": 2024, "gco2e_kwh": 100.0})
    g.loc[g.geo == "FR", "gco2e_kwh"] = 50.0
    non_eu = pd.DataFrame({"partner": ["CH"], "iso3": ["CHE"], "year": [2024], "gco2e_kwh_lca": [40.0]})
    return {"supply": sup, "imports": imports, "exports": exports, "g": g.assign(last_year=True), "nonEU": non_eu}


def test_one_step_formula_and_bounds():
    d = ec.compute(_toy(), first_year=2024).set_index(["geo", "method", "nonEU"]).gco2e_kwh
    assert d[("IT", "one_step", "ember")] == pytest.approx((100 * 90 + 20 * 50 + 10 * 40) / 120)
    assert d[("IT", "one_step", "zero")] == pytest.approx((100 * 90 + 20 * 50) / 120)
    # DE: 12 GWh allocated to AT (100), the other 18 to NSP_REST (EU-27 average 100 under ember, 0 under zero)
    assert d[("DE", "one_step", "ember")] == pytest.approx(100.0)
    assert d[("DE", "one_step", "zero")] == pytest.approx((100 * 100 + 12 * 100) / 130)
    assert d[("SE", "pooled", "ember")] == pytest.approx(100.0)


def test_pooled_passes_on_imports():
    """A transit country re-exporting what it imported: pooled gives the importer the origin's intensity, one-step gives it the transit country's own generation."""
    t = _toy()
    t["supply"].loc[t["supply"].geo == "SI", ["GEP", "IMP", "EXP"]] = [10.0, 50.0, 50.0]
    t["supply"].loc[t["supply"].geo == "HR", "IMP"] = 50.0
    t["imports"] = pd.concat([t["imports"], pd.DataFrame({"geo": ["SI", "HR"], "year": 2024, "partner": ["PL", "SI"], "gwh": [50.0, 50.0]})], ignore_index=True)
    t["g"].loc[t["g"].geo == "PL", "gco2e_kwh"] = 700.0
    t["g"].loc[t["g"].geo == "SI", "gco2e_kwh"] = 0.0
    d = ec.compute(t, first_year=2024).set_index(["geo", "method", "nonEU"]).gco2e_kwh
    assert d[("HR", "one_step", "ember")] == pytest.approx((100 * 100 + 50 * 0) / 150)
    si = 50 * 700 / 60  # SI pool: 10 at 0 and 50 at 700
    assert d[("SI", "pooled", "ember")] == pytest.approx(si)
    assert d[("HR", "pooled", "ember")] == pytest.approx((100 * 100 + 50 * si) / 150)


def test_ranked_median_of_others():
    d = ec.compute(_toy(), first_year=2024)
    r = ec.ranked(d)
    it = r[(r.geo == "IT") & (r.method == "one_step") & (r.nonEU == "ember")].iloc[0]
    assert it.median_others == pytest.approx(100.0) and it["rank"] == 2  # FR (isolated, 50) is the lowest


def test_extend_partners_uses_previous_shares():
    imp = pd.DataFrame({"geo": ["IT", "IT"], "year": 2024, "partner": ["FR", "CH"], "gwh": [30.0, 10.0]})
    sup = pd.DataFrame({"geo": ["IT", "IT"], "year": [2024, 2025], "IMP": [40.0, 80.0]})
    out = ec.extend_partners(imp, sup).set_index(["year", "partner"])
    assert out.loc[(2025, "FR"), "gwh"] == pytest.approx(60.0) and out.loc[(2025, "CH"), "partner_year"] == 2024


needs_data = pytest.mark.skipif(not ((ec.RAW / "elec_supply.json").exists() and eea_electricity.RAW.exists() and ember.RAW.exists()), reason="local electricity data absent")


@needs_data
def test_real_data_coverage_and_invariants():
    inp = ec.load_inputs()
    d = ec.compute(inp)
    assert d.groupby(["year", "method", "nonEU"]).geo.nunique().eq(27).all()
    assert d.gco2e_kwh.between(0, 1200).all()
    assert d.year.min() == ec.FIRST_YEAR and d.loc[d.provisional, "year"].nunique() == 1
    lo, hi = (d[d.nonEU == m].set_index(["geo", "year", "method"]).gco2e_kwh for m in ("zero", "ember"))
    assert (hi - lo).ge(-1e-9).all()  # the zero bound never exceeds the Ember bound
    # consumption-weighted EU mean stays close to the EEA EU-27 generation intensity (trade outside the EU is small)
    s = inp["supply"].set_index(["geo", "year"])
    for y in range(ec.FIRST_YEAR, int(d.year.max()) + 1):
        h = d[(d.year == y) & (d.method == "one_step") & (d.nonEU == "ember")].set_index("geo").gco2e_kwh
        cons = (s.GEP - s.EXP + s.IMP).xs(y, level="year").reindex(h.index)
        eu = float(inp["g"].query("geo == 'EU27_2020' and year == @y").gco2e_kwh.iloc[0])
        assert abs((h * cons).sum() / cons.sum() / eu - 1) < 0.05, y
    c = ec.claims(d)
    assert c["last_year"] == c["last_firm_year"] + 1 and all(isinstance(v, int | float) and not hasattr(v, "dtype") for v in c.values())
    assert c["IT_2024_rank_min"] <= c["IT_2024_rank"] <= c["IT_2024_rank_max"]
