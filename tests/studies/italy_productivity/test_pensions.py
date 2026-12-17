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
