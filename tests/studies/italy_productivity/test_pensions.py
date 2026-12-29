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


# --- notebook 45 (post 07.1) ---------------------------------------------------------------------------------------------------------

def test_event_gaps_match_a_hand_computation():
    years = list(range(2005, 2026))
    # each member flat at its base level; Italy +6 from 2015, DEU +1, FRA -1 (ESP flat)
    w = pd.DataFrame({c: [50.0] * len(years) for c in COUNTRIES}, index=years)
    w.loc[2015:, "ITA"] += 6; w.loc[2015:, "DEU"] += 1; w.loc[2015:, "FRA"] -= 1
    g = P.event_gaps(None, w, (2015, 2019), min_years=10)
    assert g["italy"] == pytest.approx(6 - 0)  # median change of DEU, FRA, ESP = 0
    assert g["rank"] == 1 and g["n"] == 4
    # placebos never use Italy: DEU against median(FRA, ESP) = -0.5 -> +1.5; FRA against median(DEU, ESP) = 0.5 -> -1.5; ESP against median(DEU, FRA) = 0 -> 0
    assert g["placebo_median"] == pytest.approx(0.0)
    assert P.event_path(None, w, min_years=10).loc[2016] == pytest.approx(6.0)
    assert P.event_gaps(None, w, (2015, 2019), exclude=("FRA",), min_years=10)["n"] == 3


def test_awarded_by_channel_and_exit_channels(tmp_path):
    ip = pd.DataFrame([{"table": "liquidate_serie", "year": 2019, "sottocateg": s, "count": n, "mean_age": a, "mean_month_eur": m}
                       for s, n, a, m in [("Vecchiaia", 100.0, 67.0, 1000.0), ("Anticipate", 250.0, 62.0, 2000.0), ("Superstite da pensionato", 80.0, 75.0, 700.0)]])
    a = P.awarded_by_channel(ip).loc[2019]
    assert a.early_per_100_old_age == pytest.approx(250) and a.age_early == 62.0 and a.eur_old_age == 1000.0
    x = P.exit_channels()  # the committed table: UPB-INPS Tab. 4 total and the Quota 100 years
    assert x.loc[2019:2021, "quota100"].sum() == 374_432
    tot = x.loc[2018:2021, ["vecchiaia", "anticipata_senza_quota100", "quota100"]].sum(axis=1)
    assert tot.sum() == 1_955_587 and tot[2019] == 461_705  # Tab. 4 totals (2018-2021, and 2019)


def test_employment_by_age_follows_the_generation():
    rows = [{"table": "lfs_employment_rate_by_age", "sex": "F", "age": a, "year": y, "iso3": c, "value": v}
            for y, a, it, fr, de in [(2005, "Y35-39", 60.0, 70.0, 80.0), (2025, "Y55-59", 58.0, 76.0, 78.0), (2025, "Y35-39", 65.0, 80.0, 82.0)] for c, v in (("ITA", it), ("FRA", fr), ("DEU", de))]
    d = pd.DataFrame(rows)
    g = P.employment_by_age(d, "F", {2005: "Y35-39", 2025: "Y55-59"})
    assert g.gap.tolist() == [-15.0, -19.0] and g["rank"].tolist() == [3, 3] and g.age.tolist() == ["Y35-39", "Y55-59"]
    assert P.employment_age_profile(d, "F", 2025).gap.to_dict() == {"Y35-39": -16.0, "Y55-59": -19.0}


def test_exits_by_sex_weights_amounts_by_count():
    ip = pd.DataFrame([{"table": "flussi", "year": 2025, "sesso": "Femmine", "categ": c, "count": n, "mean_month_eur": m, "mean_age_start": a}
                       for c, n, m, a in [("Vecchiaia", 100.0, 800.0, 67.0), ("Vecchiaia", 300.0, 1200.0, 68.0), ("Anticipata", 100.0, 1800.0, 62.0), ("Superstiti", 50.0, 700.0, 75.0)]])
    r = P.exits_by_sex(ip).loc[(2025, "Femmine")]
    assert r[("early_pct", "")] == pytest.approx(20) and r[("eur", "Vecchiaia")] == pytest.approx(1100) and r[("age", "Vecchiaia")] == pytest.approx(67.75)


def test_regions_map_names_and_split_trentino():
    ip = pd.DataFrame([
        {"table": "benef_regione_sesso", "year": 2025, "regione": "Trentino-Alto-Adige", "count": 100.0, "amount_meur": 2.4},
        {"table": "benef_regione_sesso", "year": 2025, "regione": "Estero", "count": 50.0, "amount_meur": 1.0},
        {"table": "prest_regione_tipo_sesso", "year": 2025, "regione": "Trentino-Alto-Adige", "tipo": "Assistenziale", "count": 20.0},
        {"table": "prest_regione_tipo_sesso", "year": 2025, "regione": "Trentino-Alto-Adige", "tipo": "Superstiti", "count": 30.0},
        {"table": "prest_regione_tipo_sesso", "year": 2025, "regione": "Trentino-Alto-Adige", "tipo": "Vecchiaia", "count": 90.0},
        {"table": "integrate_minimo_regione", "year": 2025, "regione": "TRENTINO-ALTO-ADIGE", "count": 9.0},
        {"table": "vigenti_serie_regione", "year": 2025, "regione": "TRENTINO A.A.", "count": 90.0}])
    e = pd.DataFrame([{"table": t, "year": 2025, "geo": g, "value": v} for t, g, v in
                      [("nuts2_population_65plus", "ITH1", 40.0), ("nuts2_population_65plus", "ITH2", 50.0), ("nuts2_employed_ths", "ITH1", 0.1), ("nuts2_employed_ths", "ITH2", 0.1)]])
    r = P.regions(ip, e, 2025)
    assert list(r.index) == ["TRENTINO ALTO ADIGE"]  # abroad dropped
    t = r.iloc[0]
    assert t.pop65 == 90 and t.employed == 200 and t.pensioners_per_employed == pytest.approx(0.5)
    assert t.income_month_eur == pytest.approx(2.4e6 / 100 / 12) and t.assistance_pct == pytest.approx(20 / 140 * 100) and t.topped_up_pct == pytest.approx(10)
    assert not t.south


def _cumulo_rows():
    rows = []
    for sex, only, cum in (("Femmine", (100, 2.0, None), (50, 0.5, 0.75)), ("Maschi", (300, 9.0, None), (100, 2.0, 1.0))):
        rows.append({"table": "cumulo_vecchiaia_sesso", "year": 2025, "sesso": sex, "tiposi": "Una o piu' pensioni di vecchiaia", "count": only[0], "amount_type_meur": only[1], "amount_other_meur": only[2], "amount_meur": only[1]})
        rows.append({"table": "cumulo_vecchiaia_sesso", "year": 2025, "sesso": sex, "tiposi": "Cumulo con altri tipi di pensione", "count": cum[0], "amount_type_meur": cum[1], "amount_other_meur": cum[2], "amount_meur": cum[1] + cum[2]})
    # survivors: no amount of the type itself (osservatorio 410), so it is total minus other
    rows.append({"table": "cumulo_superstiti_sesso", "year": 2025, "sesso": "Femmine", "tiposi": "Una o piu' pensioni ai superstiti", "count": 10, "amount_type_meur": np.nan, "amount_other_meur": np.nan, "amount_meur": 0.1})
    rows.append({"table": "cumulo_superstiti_sesso", "year": 2025, "sesso": "Femmine", "tiposi": "Cumulo con altri tipi di pensione", "count": 20, "amount_type_meur": np.nan, "amount_other_meur": 0.3, "amount_meur": 0.5})
    return pd.DataFrame(rows)


def test_cumulo_summary_shares_and_amounts():
    s = P.cumulo_summary(_cumulo_rows(), "vecchiaia", "sesso", year=2025)
    assert s.loc["Femmine", "cumulo_pct"] == pytest.approx(50 / 150 * 100) and s.loc["Maschi", "recipients"] == 400
    assert s.loc["Femmine", "eur_type_only"] == pytest.approx(20_000) and s.loc["Femmine", "eur_type_cumulo"] == pytest.approx(10_000) and s.loc["Femmine", "eur_other_cumulo"] == pytest.approx(15_000)
    sv = P.cumulo_summary(_cumulo_rows(), "superstiti", "sesso", year=2025)
    assert sv.loc["Femmine", "eur_type_only"] == pytest.approx(10_000) and sv.loc["Femmine", "eur_type_cumulo"] == pytest.approx(10_000) and sv.loc["Femmine", "eur_other_cumulo"] == pytest.approx(15_000)
    with pytest.raises(ValueError):
        P.cumulo_summary(_cumulo_rows(), "vecchiaia", "zona", year=2025)  # no such cut: area is the cut name


def test_cumulo_series_committed_table():
    h = P.cumulo_series()
    assert h.loc[2008, "one_pct"] == 67.6 and h.loc[2022, "two_pct"] == 24.2
    full = h.dropna(subset=["one_pct", "two_pct", "three_plus_pct"])
    assert ((full.one_pct + full.two_pct + full.three_plus_pct - 100).abs() <= 0.15).all()  # rounding in the source text


def test_type_overlap_counts_types_once(monkeypatch):
    idx = pd.MultiIndex.from_product([[2024], ["ITA"]], names=["year", "iso3"])
    b = pd.DataFrame({"OLD_TOT": [10.0], "DIS_TOT": [2.0], "SRV": [4.0], "OLD_SRV": [11.0], "TOTAL": [13.0]}, index=idx)
    monkeypatch.setattr(P, "beneficiaries_by_type", lambda d, sex: b)
    o = P.type_overlap(pd.DataFrame(), 2024)
    assert o.loc["ITA", "types_per_pensioner"] == pytest.approx(16 / 13) and o.loc["ITA", "survivors_with_old_age_pct"] == pytest.approx(75.0)


def test_per_person_vs_per_type_splits_the_cumulo():
    srv = pd.DataFrame([{"iso3": c, "year": 2024, "table": "pension_beneficiaries_by_type", "spdepb": "SRV", "spdepm": np.nan, "sex": "T", "value": v * 1000}
                        for c, v in {"ITA": 4.0, "DEU": 3.0, "FRA": 4.0, "ESP": 2.0}.items()])
    o = P.per_person_vs_per_type(pd.concat([_esspros(), srv]), _panel(), 2024)
    gdppc = 2000e6 / 60e3
    assert o.loc["ITA", "per_person_pct_gdppc"] == pytest.approx(260e6 / 10000 / gdppc * 100)  # old age 220 + survivors 40, 10 000 persons with either
    assert o.loc["ITA", "per_type_pct_gdppc"] == pytest.approx(260e6 / 12000 / gdppc * 100)  # 8000 old-age + 4000 survivors' recipients
    assert o.loc["ITA", "types_per_person"] == pytest.approx(1.2) and np.allclose(o.per_person_pct_gdppc / o.per_type_pct_gdppc, o.types_per_person)


def _income_rows() -> pd.DataFrame:
    # 100 people: 20 below 250, 30 in 250-499, 40 in 500-749, 10 at 5000 or more (amounts in EUR million a year)
    imp = ["Fino a 249", "250 - 499", "500 - 749", "5000 ed oltre"]
    return pd.DataFrame({"table": "benef_importo", "year": 2025, "sesso": "Femmine", "imp": imp, "count": [20.0, 30.0, 40.0, 10.0], "amount_meur": [12e-6 * 20, 36e-6 * 20, 60e-6 * 40, 720e-6 * 10]})


def test_class_percentile_interpolates_within_the_class():
    c = _income_rows().set_index("imp")["count"]
    assert P.class_percentile(c, 0.2) == pytest.approx(250.0)  # exactly at the end of the first class
    assert P.class_percentile(c, 0.5) == pytest.approx(250 + 30 / 30 * 250)  # cum 0.2 -> 0.5 spans the 250-499 class
    assert P.class_percentile(c, 0.7) == pytest.approx(500 + 0.2 / 0.4 * 250)
    assert P.class_of_percentile(c, 0.7) == "500 - 749"
    with pytest.raises(ValueError):
        P.class_percentile(c, 0.95)


def test_income_summary_and_mean_income():
    t = _income_rows()
    s = P.income_summary(t, "sesso").loc["Femmine"]
    assert s.pensioners == 100
    assert s.mean_month == pytest.approx((12 * 20 + 36 * 20 + 60 * 40 + 720 * 10) / 100 / 12)
    assert s.below_750_pct == pytest.approx(90.0) and s.below_1000_pct == pytest.approx(90.0) and s.from_3000_pct == pytest.approx(10.0)
    assert s.income_from_3000_pct == pytest.approx(7200 / (240 + 720 + 2400 + 7200) * 100)
    m = P.mean_income(t.assign(table="benef_eta"), "benef_eta", "sesso", year=2025)
    assert m.loc["Femmine", "mean_month"] == pytest.approx(s.mean_month)
    b = P.income_by_sex(t)
    assert set(b.index.get_level_values("sesso")) == {"Femmine", "Totale"}


def test_to_real_rebases_to_the_base_year():
    v = pd.Series([100.0, 120.0], index=pd.Index([2021, 2025], name="year"))
    d = pd.Series({2021: 1.0, 2025: 1.2})
    assert P.to_real(v, 2025, d).tolist() == pytest.approx([120.0, 120.0])


def test_tier_table_bands_and_split():
    d = pd.DataFrame({"imp": ["Fino a 249", "500 - 749", "750 - 999", "2250 - 2499", "2500 - 2999", "3000 - 3499", "5000 ed oltre"], "count": [1.0, 2, 3, 4, 5, 6, 7], "sesso": "F"})
    g = P.tier_table(d, "sesso").loc["F"]
    assert g.to_dict() == {"<750": 3, "750-999": 3, "1000-1499": 0, "1500-1999": 0, "2000-2999": 9, "3000+": 13}
    s = P.tier_table(d, "sesso", tiers=P.TIERS_SPLIT).loc["F"]
    assert s["2000-2499"] == 4 and s["2500-2999"] == 5 and s.sum() == d["count"].sum()


def test_class_cdf_and_region_estimate_keeps_the_count():
    c = pd.Series({"Fino a 249": 10.0, "250 - 499": 10, "500 - 749": 20, "750 - 999": 20, "1000 - 1249": 40})
    assert P.class_cdf(c, 500) == pytest.approx(0.2) and P.class_cdf(c, 1000) == pytest.approx(0.6) and P.class_cdf(c, 625) == pytest.approx(0.3)
    # every area and sex: 100 persons in each of three classes, at the middle of the class (mean 1375 EUR a month)
    mids = {"500 - 749": 625.0, "1000 - 1249": 1125.0, "2500 - 2999": 2750.0}
    area = [{"table": "benef_area_importo_sesso", "year": 2025, "zona": z, "sesso": sx, "imp": i, "count": 100.0, "amount_meur": 100 * m * 12 / 1e6} for z in P.REGION_AREA for sx in ("Femmine", "Maschi") for i, m in mids.items()]
    reg = [{"table": "benef_regione_sesso", "year": 2025, "regione": r, "sesso": "Femmine", "count": n, "amount_meur": n * mean * 12 / 1e6}
           for r, n, mean in (("Toscana", 60.0, 1500.0), ("Lazio", 90.0, 3000.0), ("Estero", 10.0, 500.0))]  # the mean of the area, twice the mean of the area, abroad (dropped)
    e = P.region_tier_estimate(pd.DataFrame(area + reg), 2025)
    lab = [t[0] for t in P.TIERS_SPLIT]
    assert sorted(e.index.get_level_values("regione")) == ["LAZIO", "TOSCANA"] and np.allclose(e[lab].sum(axis=1), e.n)  # the bands keep the exact regional count
    t = e.loc[("TOSCANA", "Femmine")]; assert t.k == pytest.approx(1.0) and t[lab].tolist() == pytest.approx([20, 0, 20, 0, 0, 20, 0])  # same mean: the area's own distribution
    z = e.loc[("LAZIO", "Femmine")]; assert z.k == pytest.approx(2.0) and z[lab].tolist() == pytest.approx([0, 0, 30, 0, 30, 0, 30])  # incomes doubled: 625 -> 1250, 1125 -> 2250, 2750 -> 5500


def test_top_income_threshold_inside_a_class():
    d = pd.DataFrame({"imp": ["1000 - 1249", "2250 - 2499", "5000 ed oltre"], "count": [10.0, 5.0, 1.0], "amount_meur": [10 * 1100 * 12 / 1e6, 5 * 2375 * 12 / 1e6, 1 * 5000 * 12 / 1e6]})
    r = P.top_income_threshold(d, 0.5)  # the top class has 18% of the income: the other 32% come from inside 2250-2499
    assert 2250 < r["x"] < 2500 and r["lo"] == 2250 and r["hi"] == 2500 and r["lo_income_pct"] > 50 > r["hi_income_pct"]
    assert r["persons"] == pytest.approx(1 + 5 * (2500 - r["x"]) / 250)


def test_indexed_rata_matches_the_inps_tables():
    r23 = {"rate": 7.3, "minimo": 525.38, "kind": "bracket", "coefs": (1.0, 0.85, 0.53, 0.47, 0.37, 0.32)}
    assert P.indexed_rata(np.array([2000.0]), r23)[0] == pytest.approx(2000 * 1.073)  # up to 4 x minimo: the whole rate
    assert P.indexed_rata(np.array([2110.0]), r23)[0] == pytest.approx(2254.93, abs=0.01)  # guarantee band 2101.52-2123.19 (circolare 20/2023)
    assert P.indexed_rata(np.array([2500.0]), r23)[0] == pytest.approx(2500 * (1 + 0.073 * 0.85))  # 85%: 6.205%
    assert P.indexed_rata(np.array([3500.0]), r23)[0] == pytest.approx(3500 * (1 + 0.073 * 0.47))  # 6 to 8 x: 3.431%
    r25 = {"rate": 0.8, "minimo": 598.61, "kind": "marginal", "coefs": (1.0, 0.90, 0.75)}
    y = 3000.0; lim4, lim5 = 4 * 598.61, 5 * 598.61
    assert P.indexed_rata(np.array([y]), r25)[0] == pytest.approx(y + 0.008 * (lim4 + 0.9 * (lim5 - lim4) + 0.75 * (y - lim5)))  # slices


def test_index_rules_use_the_minimo_of_the_year_before():
    r = P.INDEX_RULES
    for t in (2022, 2023, 2024, 2025):  # each minimo is the previous one indexed at the final rate
        assert r[t]["minimo"] * (1 + r[t]["rate"] / 100) == pytest.approx(r[t + 1]["minimo"], abs=0.01)


def test_irpef_growth_at_levels():
    from cifresignificative.studies.italy_productivity.analysis import irpef
    rows = [{"code": "AAPFDIP0105", "variable": "taxpayers", "measure": "freq", "is_total": False, "tax_year": y, "class_lo": lo, "class_hi": hi, "value": n}
            for y, ns in ((2021, (50.0, 40.0, 10.0)), (2024, (25.0, 65.0, 10.0))) for (lo, hi), n in zip(((0, 1000), (1000, 2000), (2000, np.inf)), ns, strict=True)]
    g = irpef.growth_at_levels(pd.DataFrame(rows), "DIP", [1000], 2021, 2024)
    assert g[1000] == pytest.approx((25 / 65) * 100)  # the median moves from 1000 to 1000 + 25/65 of the next class
    with pytest.raises(ValueError):
        irpef.growth_at_levels(pd.DataFrame(rows), "DIP", [2500], 2021, 2024)


def test_person_grid_keeps_classes_and_full_cost_is_the_rate():
    c = pd.Series({"500 - 749": 100.0, "2000 - 2249": 50.0, "5000 ed oltre": 10.0}); a = pd.Series({"500 - 749": 100 * 600 * 12 / 1e6, "2000 - 2249": 50 * 2100 * 12 / 1e6, "5000 ed oltre": 10 * 6500 * 12 / 1e6})
    g = P.person_grid(c, a)
    assert g.groupby("imp").w.sum().to_dict() == pytest.approx(c.to_dict()) and (g.x * g.w * 12 / 1e6).groupby(g.imp).sum().to_dict() == pytest.approx(a.to_dict())
    o = P.indexation_cost(g, {"rate": 5.0, "minimo": 600.0, "kind": "marginal", "coefs": (1.0, 0.9, 0.75)}, line=2000.0)
    assert o.loc["Totale", "normal"] == pytest.approx(o.loc["Totale", "actual"])  # an ordinary year has no cut
    cut = P.indexation_cost(g, P.INDEX_RULES[2024]).loc["Totale"]; assert cut.actual < cut.normal < cut.full
    assert o.loc["Totale", "full"] == pytest.approx(a.sum() * 0.05) and o.loc["Totale", "actual"] < o.loc["Totale", "full"] and 50 <= o.loc["Top quarto", "persons"] <= 60  # the line cuts the 2000-2249 class: part of it counts


def test_indexation_factors_take_the_lowest_and_never_go_below_zero():
    yrs = [2020, 2021, 2022]
    f = P.indexation_factors(pd.Series([1.0, 2.0, 8.0], yrs), pd.Series([0.5, 6.0, 3.7], yrs), pd.Series([-8.0, 9.0, 4.9], yrs))
    assert f.rule.tolist() == [0.0, 2.0, 3.7] and f.binding.tolist() == ["gdp", "prices", "wages"]


def test_protected_income_by_slices():
    x = np.array([500.0, 1000.0, 3000.0])
    assert P.protected_income(x, 10.0, 1.0, 1000.0) == pytest.approx([550, 1100, 3000 + 100 + 20])
    assert P.protected_income(x, 10.0, 10.0, 1000.0) == pytest.approx(x * 1.1)  # same rate above and below: plain full indexation


def test_anchor_rates():
    assert P.anchor_rates(2.0, 2.5, 1.0) == pytest.approx({"prices": 2.0, "wages": 2.5, "half": 1.5, "lowest": 1.0, "highest": 2.5})
    assert P.anchor_rates(1.9, 6.8, 9.2) == pytest.approx({"prices": 1.9, "wages": 6.8, "half": 1.9, "lowest": 1.9, "highest": 6.8})  # half and lowest never exceed prices
    assert P.anchor_rates(1.0, -4.0, -8.7) == pytest.approx({"prices": 1.0, "wages": 0.0, "half": 0.0, "lowest": 0.0, "highest": 2.5})  # no nominal cut


def test_survivors_factors_and_pension_ratio():
    d = _esspros(); extra = pd.DataFrame([{"iso3": c, "year": 2024, "table": "pension_beneficiaries_by_type", "spdepb": "SRV", "spdepm": np.nan, "sex": "T", "value": 4000.0} for c in COUNTRIES])
    f = P.survivors_factors(pd.concat([d, extra]), _panel(), 2024).loc["ITA"]
    assert f.per_100_65plus == pytest.approx(4000 / 15e3 * 100) and f.spend_pct_gdp == pytest.approx(2.0)
    assert f.per_100_65plus * f.per_recipient_pct_gdppc * 25.0 / 1e4 == pytest.approx(f.spend_pct_gdp)  # recipients x amount x share 65+
    r = P.pension_ratio(d, _panel(), 2024).loc["ITA"]; assert (r.old, r.survivors, r.total) == pytest.approx((11.0, 2.0, 13.0))


def test_assistance_in_pensions_counts_only_the_topup():
    ip = pd.DataFrame({"table": "integrate_minimo", "year": 2024, "catego": ["Vecchiaia", "Superstite", "Invalidita'"], "count": [1000.0, 500.0, 900.0], "mean_topup_month_eur": [200.0, 100.0, 300.0]})
    g = pd.DataFrame({"report": 2025, "table": "13A", "year": 2024, "item": "Totale", "group_no": [1, 2, 3, 28, 38, 43], "amount_eur": [6e6, 1e6, 99e6, 2e6, 1e6, 1e6]})
    a = P.assistance_in_pensions(ip, g)
    assert a.minimum_topup == pytest.approx((1000 * 200 + 500 * 100) * 13 / 1e6)  # disability left out
    assert (a.social_allowance, a.fourteenth, a.social_supplements) == pytest.approx((6.0, 2.0, 3.0))  # the State share of every instalment (group 3) is not assistance


def test_curated_tables_for_the_european_comparison():
    c = P.contribution_rates(); assert len(c) == 22 and c.index.is_unique and c.idxmax() == "ITA" and c["ITA"] == 33.0
    r = pd.read_csv(P.SURVIVOR_RULES); assert r.iso3.is_unique and r.evidence.notna().all() and "ITA" in set(r.iso3)


# --- review of 2026-12-24: functions behind published numbers ------------------------------------------------------------------------

def test_curated_tables_are_found_from_any_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert all(q.is_absolute() and q.exists() for q in (P.CASELLARIO_SERIES, P.EXIT_CHANNELS, P.CUMULO_SERIES, P.CONTRIBUTION_RATES, P.SURVIVOR_RULES))
    assert P.exit_channels().loc[2019, "quota100"] > 0 and P.cumulo_series().loc[2008, "one_pct"] == 67.6 and len(P.contribution_rates()) == 22


def test_pensioners_series_keeps_the_latest_non_empty_value(tmp_path):
    # 2013: the last edition has pensioners but no benefits (as "Condizioni di vita 2013-2014"): the benefits of the edition before stay; 2021 comes from the INPS tables
    csv = tmp_path / "series.csv"
    csv.write_text("year,benefits,pensioners,edition\n2012,150,100,t2012\n2013,140,90,t2013\n2013,141,91,t2014\n2013,,92,c2014\n2015,,80,c2015\n2021,999,999,c2021\n")
    ip = pd.DataFrame([{"table": "benef_tipo_sesso", "year": 2021, "count": 70.0}, {"table": "benef_tipo_sesso", "year": 2021, "count": 30.0}, {"table": "prest_tipo_sesso", "year": 2021, "count": 141.0}])
    s = P.pensioners_series(ip, csv)
    assert s.index.tolist() == [2012, 2013, 2015, 2021]
    assert s.loc[2013, "pensioners"] == 92 and s.loc[2013, "benefits"] == 141 and s.loc[2013, "benefits_per_pensioner"] == pytest.approx(141 / 92)
    assert np.isnan(s.loc[2015, "benefits"]) and s.loc[2015, "pensioners"] == 80
    assert s.loc[2021, "pensioners"] == 100 and s.loc[2021, "benefits_per_pensioner"] == pytest.approx(1.41)  # the INPS tables replace the PDF row of the same year
    real = P.pensioners_series(ip)  # the committed table: benefits of 2013 and 2014 exist, 2015-2017 do not
    assert real.loc[2013, "benefits"] == 23_316_004 and real.loc[2014, "benefits"] == 23_198_474 and real.loc[2015:2017, "benefits"].isna().all() and real.loc[2015:2017, "pensioners"].notna().all()


def test_real_shares_interpolate_at_the_exact_equivalent():
    rows = [{"year": y, "sesso": "Femmine", "imp": i, "count": 50.0} for y, imps in ((2021, ("1000 - 1249", "1250 - 1499")), (2025, ("1250 - 1499", "1500 - 1749"))) for i in imps]
    r = P.real_shares(pd.DataFrame(rows), 2021, 2025, pd.Series({2021: 1.0, 2025: 1.12}), thresholds=(1250,))
    assert r.index.tolist() == [(1250, "Totale"), (1250, "Femmine")]
    t = r.loc[(1250, "Totale")]
    assert t.equivalent == pytest.approx(1400) and t.pct0 == pytest.approx(50)  # 1250 is a class boundary: exact
    assert t.pct1 == pytest.approx(70)  # 1400 is 150/250 into the 1250-1499 class: 20 of its 50 persons are above, plus the 50 of the next class
    assert t.boundary == 1500 and t.pct1_boundary == pytest.approx(50) and t.change == pytest.approx(20)  # the boundary comparison would have shown no change
    same = P.real_shares(pd.DataFrame(rows).assign(imp=lambda x: x.imp.where(x.year == 2025, x.imp.map({"1000 - 1249": "1250 - 1499", "1250 - 1499": "1500 - 1749"}))), 2021, 2025, pd.Series({2021: 1.0, 2025: 1.0}), thresholds=(1500,))
    assert same.change.abs().max() == pytest.approx(0)  # same distribution and no inflation: no change


def test_indexation_factors_flag_ties():
    yrs = [2018, 2019, 2024]
    f = P.indexation_factors(pd.Series([1.2, 0.6, 1.1], yrs), pd.Series([1.6, 1.3, 3.3], yrs), pd.Series([1.0, 0.6, 1.1], yrs))
    assert f.tie.tolist() == [False, True, True] and f.lowest.tolist() == ["gdp", "prices+gdp", "prices+gdp"]
    assert f.binding.tolist() == ["gdp", "prices", "prices"] and f.rule.tolist() == [1.0, 0.6, 1.1]  # `binding` and the rate are unchanged by the flag
    assert f.lowest.value_counts().to_dict() == {"prices+gdp": 2, "gdp": 1}


def test_type_overlap_with_early_retirement_in_the_numerator(monkeypatch):
    idx = pd.MultiIndex.from_product([[2024], ["ITA", "SVK"]], names=["year", "iso3"])
    b = pd.DataFrame({"OLD_TOT": [10.0, 10.0], "DIS_TOT": [2.0, 2.0], "SRV": [4.0, 3.0], "OLD_SRV": [11.0, 11.0], "TOTAL": [13.0, 13.0], "ERLM": [np.nan, 1.0]}, index=idx)
    monkeypatch.setattr(P, "beneficiaries_by_type", lambda d, sex: b)
    o, o4 = P.type_overlap(pd.DataFrame(), 2024).types_per_pensioner, P.type_overlap(pd.DataFrame(), 2024, early_labour=True).types_per_pensioner
    assert o.to_dict() == pytest.approx({"ITA": 16 / 13, "SVK": 15 / 13}) and o4.to_dict() == pytest.approx({"ITA": 16 / 13, "SVK": 16 / 13})  # a missing count adds nothing


def test_indexed_rata_at_a_band_edge_and_in_a_guarantee_band():
    r = P.INDEX_RULES[2023]; rate, lim4 = r["rate"] / 100, 4 * r["minimo"]  # one coefficient on the whole pension: 100% up to 4 x minimo, 85% from 4 to 5
    top = lim4 * (1 + rate)  # the pension at the edge takes the whole rate
    assert P.indexed_rata(np.array([lim4]), r)[0] == pytest.approx(top)
    end = top / (1 + rate * 0.85)  # above the edge 85% of the rate would give less than `top` up to here: the guarantee band
    assert lim4 < end < 5 * r["minimo"]
    assert P.indexed_rata(np.array([lim4 + 0.01, (lim4 + end) / 2, end - 0.01]), r) == pytest.approx([top] * 3)
    assert P.indexed_rata(np.array([end + 10]), r)[0] == pytest.approx((end + 10) * (1 + rate * 0.85))
    for t, rule in P.INDEX_RULES.items():  # no rule lets a higher pension end below a lower one, and none gives more than the whole rate
        y = np.arange(300.0, 9000.0, 0.5); new = P.indexed_rata(y, rule)
        assert (np.diff(new) >= -1e-9).all() and (new <= y * (1 + rule["rate"] / 100) + 1e-9).all() and (new >= y).all(), t
    m = P.INDEX_RULES[2025]; e4 = 4 * m["minimo"]  # by slices: continuous at the edge, 90% of the rate on the part above it
    assert P.indexed_rata(np.array([e4, e4 + 100]), m) == pytest.approx([e4 * 1.008, e4 * 1.008 + 100 * (1 + 0.008 * 0.9)])


def test_rules_2027_match_the_upb_table_and_the_bill():
    r = P.RULES_2027; m = r["chamber"]["minimo"]
    assert m == pytest.approx(P.INDEX_RULES[2026]["minimo"] * 1.014, abs=0.01) and 2027 not in P.INDEX_RULES  # 2025 minimo at the final 1.4%; the provisional January stays out of the totals
    y = m * np.array([4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 11])  # UPB hearing of 12 November 2026, table 3.12: the government's text and the ordinary rule at 2.9% (within 0.2 EUR: its amounts and coefficients are rounded)
    assert P.indexed_rata(y, {**r["initial"], "rate": 2.9}) == pytest.approx([2821.2, 3416.9, 4031.2, 4651.5, 5256.5, 5875.0, 6792.9], abs=0.2)
    assert P.indexed_rata(y, {**r["normal"], "rate": 2.9}) == pytest.approx([2832.3, 3458.8, 4083.9, 4709.1, 5334.2, 5959.4, 6897.3], abs=0.2)
    assert (P.indexed_rata(y, r["chamber"]) / y - 1) * 100 == pytest.approx(3.2 * np.array([0.90, 0.60, 0.47, 0.47, 0.37, 0.37, 0.32]))
    for k, lim in enumerate(np.array(P.INDEX_BREAKS) * m):  # c. 234, guarantee bands: just above a limit the pension gets the limit indexed at the higher coefficient
        assert P.indexed_rata(np.array([lim + 0.01]), r["chamber"])[0] == pytest.approx(lim * (1 + 0.032 * r["chamber"]["coefs"][k]))


def test_rule_2027_every_year_changes_only_the_bands():
    e = P.RULE_2027_EVERY_YEAR; assert list(e) == list(P.INDEX_RULES)
    assert all(e[t]["rate"] == r["rate"] and e[t]["minimo"] == r["minimo"] for t, r in P.INDEX_RULES.items())
    y = np.array([4.5, 5.5, 7, 9, 11])  # multiples of the minimo, away from the guarantee bands
    for r in e.values():
        assert (P.indexed_rata(y * r["minimo"], r) / (y * r["minimo"]) - 1) * 100 == pytest.approx(r["rate"] * np.array([0.90, 0.60, 0.47, 0.37, 0.32]))
    cost = {k: P.indexation_costs(_casellario(), v).xs("Totale", level="row").actual for k, v in (("applied", P.INDEX_RULES), ("2027", e))}
    assert (cost["2027"][[2022, 2025, 2026]] < cost["applied"][[2022, 2025, 2026]]).all() and (cost["2027"][[2023, 2024]] > cost["applied"][[2023, 2024]]).all()  # a cut where the ordinary rule held, a milder one than in 2023 and 2024


def _casellario(years=range(2021, 2026)) -> pd.DataFrame:
    """100 persons in each of the 16 classes, each class at its middle (the open one at 7000 EUR a month), the same every year."""
    b = P.class_bounds(P.AMOUNT_ORDER); mid = ((b.lo + b.hi) / 2).fillna(7000.0)
    return pd.DataFrame([{"table": "benef_importo", "year": y, "sesso": "Femmine", "imp": i, "count": 100.0, "amount_meur": 100 * mid[i] * 12 / 1e6} for y in years for i in P.AMOUNT_ORDER])


def test_indexation_costs_on_a_synthetic_casellario():
    ip = _casellario(); total = ip[ip.year == 2024].amount_meur.sum()
    flat = {"rate": 2.0, "minimo": 1e6, "kind": "marginal", "coefs": (1.0, 0.9, 0.75)}  # every instalment is below 4 x minimo (the tail of the open class too): everybody takes the whole rate
    cut = {"rate": 2.0, "minimo": 500.0, "kind": "bracket", "coefs": (1.0, 0.85, 0.53, 0.47, 0.37, 0.32)}
    o = P.indexation_costs(ip, {2025: flat}).loc[2025]
    assert o.loc["Totale", "actual"] == pytest.approx(total * 0.02) and o.loc["Totale", "full"] == pytest.approx(total * 0.02) and o.loc["Totale", "persons"] == pytest.approx(1600)
    assert o.loc[[t[0] for t in P.TIERS_SPLIT], "actual"].sum() == pytest.approx(o.loc["Totale", "actual"])  # the bands add up to the total
    line = P.top_income_threshold(ip[ip.year == 2024])
    assert (o.line == line["x"]).all() and o.loc["Top quarto", "persons"] == pytest.approx(line["persons"], abs=100 / 40)  # persons at or above the half-income line, to one cell of the grid
    assert o.loc["Top quarto", "actual"] / o.loc["Totale", "actual"] == pytest.approx(0.5, abs=0.01)  # same rate for everybody: half of the income, half of the cost
    later = P.indexation_costs(ip, {2027: flat}, base=2024).loc[2027]; assert later.actual.tolist() == pytest.approx(o.actual.tolist())  # a January without its own December uses the base year given
    c = P.indexation_costs(ip, {2025: cut}).loc[2025]
    assert c.loc["Totale", "actual"] < c.loc["Totale", "normal"] < c.loc["Totale", "full"] == pytest.approx(total * 0.02)
    assert c.loc["<750", "actual"] == pytest.approx(c.loc["<750", "full"]) and c.loc["3000+", "actual"] < c.loc["3000+", "normal"]  # the cut is above four times the minimo
    assert c.loc["1500-1999", "actual"] == pytest.approx(c.loc["1500-1999", "normal"]) and c.loc["2000-2499", "actual"] < c.loc["2000-2499", "normal"]  # 4 x minimo is 2167 EUR a month in the yearly / 12 measure
    assert 0 < c.loc["Top quarto", "normal"] - c.loc["Top quarto", "actual"] < c.loc["Totale", "normal"] - c.loc["Totale", "actual"]  # here the half-income line is above 2167: part of the cut falls below it


def test_protected_costs_on_a_synthetic_casellario():
    ip = _casellario(); b = P.class_bounds(P.AMOUNT_ORDER); mid = ((b.lo + b.hi) / 2).fillna(7000.0)
    rates = {t: r["rate"] for t, r in P.INDEX_RULES.items()}
    same = P.protected_costs(ip, rates, 1000.0)  # the price rate above the threshold too: plain full indexation
    assert same.index.tolist() == list(P.INDEX_RULES) and same.total.tolist() == pytest.approx([r / 100 * 100 * mid.sum() * 12 / 1e9 for r in rates.values()])
    zero = P.protected_costs(ip, dict.fromkeys(rates, 0.0), 1000.0)  # nothing above 1000 EUR a month: prices on the whole income below it, on the first 1000 EUR above
    base = 100 * (mid[b.lo < 1000].sum() + 1000.0 * (b.lo >= 1000).sum()) * 12 / 1e9
    assert zero.total.tolist() == pytest.approx([r / 100 * base for r in rates.values()])
    assert (zero.top < zero.total).all() and (zero.top / zero.total < same.top / same.total).all()  # the top quarter loses the most


def _europe() -> tuple[pd.DataFrame, pd.DataFrame]:
    """`_esspros` and `_panel` for 2023 and 2024, with the net/gross ratios of 2023: Italy keeps 80% of old-age benefits, everybody else and survivors 100%."""
    d = pd.concat([_esspros().assign(year=y) for y in (2023, 2024)])
    net = pd.DataFrame([{"iso3": c, "year": 2023, "table": t, "value": 80.0 if (c == "ITA" and t.startswith("old")) else 100.0} for c in COUNTRIES for t in ("old_age_net_pct_gross", "survivors_net_pct_gross")])
    return pd.concat([d, net]), pd.concat([_panel().assign(year=y) for y in (2023, 2024)])


def _italy_assistance() -> tuple[pd.DataFrame, pd.DataFrame]:
    ip = pd.DataFrame({"table": "integrate_minimo", "year": [2023] * 2 + [2024] * 2, "catego": ["Vecchiaia", "Superstite"] * 2, "count": [1000.0, 500.0] * 2, "mean_topup_month_eur": [200.0, 100.0] * 2})
    g25 = pd.DataFrame({"report": 2025, "table": "13A", "year": 2024, "item": "Totale", "group_no": [1, 2, 3, 28, 38, 43], "amount_eur": [8.75e6, 1e6, 99e6, 5e6, 1e6, 1e6]})  # with the top-ups (2.6 + 0.65): 20 EUR million = 1% of GDP
    g24 = pd.DataFrame({"report": 2024, "table": "13A", "year": 2023, "item": "Totale", "group_no": [1, 2, 3, 28, 29, 39, 47], "amount_eur": [6e6, 1e6, 99e6, 77e6, 2e6, 1e6, 1e6]})  # other group numbers in the 2024 report
    return ip, pd.concat([g25, g24])


def test_explanation_tests_one_at_a_time(monkeypatch):
    d, panel = _europe(); ip, gias = _italy_assistance()
    pp = pd.DataFrame({"public": [12.0, 8.0, 10.0, 9.0], "private": [2.0, 1.0, 3.0, 0.0]}, index=COUNTRIES).assign(total=lambda x: x.public + x.private)
    monkeypatch.setattr(P, "public_private", lambda: pp)
    t = P.explanation_tests(d, panel, ip, gias)
    # totals (% of GDP): ITA 13, DEU 8.5, FRA 10.5, ESP 9.33; old age only: 11, 7.75, 9.33, 8
    assert t.loc[("assistance", "before"), "gap"] == pytest.approx(13 - 28 / 3) and t.loc[("assistance", "after"), "gap"] == pytest.approx(12 - 28 / 3)  # 1% of GDP out of Italy only
    assert t.loc[("survivors", "after"), "italy"] == pytest.approx(11) and t.loc[("survivors", "after"), "median"] == pytest.approx(8)
    assert t.loc[("funds", "before"), "gap"] == pytest.approx(3) and t.loc[("funds", "after"), "gap"] == pytest.approx(14 - 9) and t.loc[("funds_no_tfr", "after"), "gap"] == pytest.approx(12 - 9)
    assert t.loc[("taxes", "after"), "italy"] == pytest.approx(0.8 * 11 + 2) and t.loc[("taxes", "after"), "median"] == pytest.approx(28 / 3) and t.loc[("taxes", "after"), "rank"] == 1
    assert (t.n == 4).all()


def test_combined_tests_put_taxes_and_survivors_on_one_base():
    d, panel = _europe(); ip, gias = _italy_assistance()
    c = P.combined_tests(d, panel, ip, gias)
    assert c.index.tolist() == ["gross", "net", "gross_no_survivors", "net_no_survivors", "net_no_survivors_no_assistance"]
    assert c.gap.tolist()[:4] == pytest.approx([13 - 28 / 3, 10.8 - 28 / 3, 11 - 8, 8.8 - 8])  # the last two: against the median of old-age pensions only
    a = P.assistance_in_pensions(ip, gias, 2023, 2024, categories=("Vecchiaia",))  # 2024 report numbering; survivors' top-ups left out
    assert a.to_dict() == pytest.approx({"social_allowance": 6.0, "minimum_topup": 2.6, "fourteenth": 2.0, "social_supplements": 3.0})
    last = c.loc["net_no_survivors_no_assistance"]
    assert last.italy == pytest.approx(8.8 - 13.6 / 2000 * 100) and last["median"] == pytest.approx(8) and last["rank"] == 2 and last.gap == pytest.approx(0.12)  # only Italy moves; France (9.33) is now above it

