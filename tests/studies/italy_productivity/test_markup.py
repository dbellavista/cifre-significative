"""Accounting markups and business demography: the self-employed correction, aggregates and rank positions on synthetic data with known answers, and data-dependent checks on the processed tables."""
from pathlib import Path

import pandas as pd
import pytest

from cifresignificative.studies.italy_productivity.analysis import markup as K
from cifresignificative.studies.italy_productivity.analysis.data import EU27_ISO3

OTHERS = [c for c in EU27_ISO3 if c != "ITA"]


def _row(iso3, year, nace, p1=100.0, b1g=40.0, d1=20.0, tax=0.0, emp=10.0, sal=10.0):
    return {"iso3": iso3, "geo": iso3[:2], "year": year, "nace_r2": nace, "p1": p1, "b1g": b1g, "d1": d1, "d29x39": tax, "emp": emp, "sal": sal, "flag": None}


def test_markup_and_self_employed_correction_by_hand():
    # GOS = 40 - 20 - 0 = 20, markup = 100 / 80 = 1.25; 5 self-employed at the employee wage 20 / 5 = 4 -> imputed 20, GOS_c = 0, corrected = 1
    m = pd.DataFrame([_row("ITA", 2022, "M", emp=10.0, sal=5.0)])
    d = K.markups(m).iloc[0]
    assert d.raw == pytest.approx(1.25) and d.corrected == pytest.approx(1.0) and d.self_share == pytest.approx(0.5)
    assert K.markups(m, self_wage=0.5).iloc[0].corrected == pytest.approx(100 / 90)
    # without self-employed the two markups coincide
    d = K.markups(pd.DataFrame([_row("ITA", 2022, "C")])).iloc[0]
    assert d.raw == pytest.approx(d.corrected)


def test_markups_drop_non_members_and_missing_employees():
    m = pd.DataFrame([_row("NOR", 2022, "C"), _row("ITA", 2022, "C", sal=0.0)])
    d = K.markups(m)
    assert set(d.iso3) == {"ITA"} and d.corrected.isna().all() and d.raw.notna().all()


def test_aggregate_is_output_weighted_and_needs_every_section():
    rows = [_row("ITA", 2022, "C", p1=300.0, b1g=40.0, d1=20.0), _row("ITA", 2022, "D", p1=100.0, b1g=40.0, d1=0.0), _row("FRA", 2022, "C")]
    mk = K.markups(pd.DataFrame(rows))
    ag = K.aggregate(mk, {"CD": ["C", "D"]}).set_index("iso3")
    mu_c, mu_d = 300 / 280, 100 / 60
    assert ag.loc["ITA", "raw"] == pytest.approx((mu_c * 300 + mu_d * 100) / 400)
    assert "FRA" not in ag.index  # one section missing


def _panel(italy_value, values, unit="M", years=(2021, 2022, 2023)):
    rows = [{"iso3": c, "year": y, "nace_r2": unit, "raw": v, "corrected": v, "self_share": 0.1, "p1": 1.0} for c, v in values.items() for y in years]
    rows += [{"iso3": "ITA", "year": y, "nace_r2": unit, "raw": italy_value, "corrected": 1.0, "self_share": 0.6, "p1": 1.0} for y in years]
    return pd.DataFrame(rows)


def test_levels_rank_and_placebo_p():
    vals = {c: 1.1 + i * 0.01 for i, c in enumerate(OTHERS)}  # 26 others
    lv = K.levels(_panel(2.0, vals), units=["M"]).set_index("measure")
    assert lv.loc["raw", "rank"] == 1 and lv.loc["raw", "n"] == 27 and lv.loc["raw", "p"] == pytest.approx(2 / 27)
    assert lv.loc["corrected", "rank"] == 27  # 1.0 is below every other
    assert lv.loc["raw", "median_others"] == pytest.approx(pd.Series(list(vals.values())).median())


def test_window_mean_requires_every_year():
    d = _panel(2.0, {c: 1.2 for c in OTHERS[:20]})
    d = d[~((d.iso3 == "ITA") & (d.year == 2022))]
    assert "ITA" not in K.window_mean(d, (2021, 2023), ["raw"]).index.get_level_values("iso3")


def test_changes_in_points():
    d = pd.concat([_panel(1.20, {c: 1.2 for c in OTHERS[:20]}, years=(2010, 2011, 2012)), _panel(1.25, {c: 1.2 for c in OTHERS[:20]})])
    ch = K.changes(d, units=["M"]).set_index("measure")
    assert ch.loc["raw", "italy"] == pytest.approx(5.0) and ch.loc["raw", "median_others"] == pytest.approx(0.0)


def test_bd_rates_and_ten_section_sum():
    rows = [{"iso3": c, "geo": c[:2], "year": 2022, "vintage": "new", "nace_r2": s, "active": 100.0, "births": 10.0, "deaths": 8.0, "flag": None} for c in ["ITA", "FRA"] for s in K.SECTIONS]
    rows = [r for r in rows if not (r["iso3"] == "FRA" and r["nace_r2"] == "N")]  # France lacks one section
    r = K.bd_rates(pd.DataFrame(rows))
    agg = r[r.nace_r2 == "CJMN"].set_index("iso3")
    assert list(agg.index) == ["ITA"] and agg.loc["ITA", "birth_rate"] == pytest.approx(10.0) and agg.loc["ITA", "net_rate"] == pytest.approx(2.0)


@pytest.mark.skipif(not Path("data/processed/markup.parquet").exists(), reason="processed markup table not built")
def test_processed_markup_identity_and_coverage():
    m = K.load_markup()
    assert not m.duplicated(["iso3", "year", "nace_r2"]).any()
    mk = K.markups(m)
    it = mk[(mk.iso3 == "ITA") & (mk.year == 2022)].set_index("nace_r2")
    assert set(K.SECTIONS) <= set(it.index)
    assert (it.raw >= it.corrected - 1e-9).all()  # imputing labour cost can only lower the markup
    ag = K.aggregate(mk)
    assert ag[(ag.nace_r2 == "CJMN") & (ag.year == 2022)].iso3.nunique() >= 20


@pytest.mark.skipif(not Path("data/processed/business_demography.parquet").exists(), reason="processed business demography table not built")
def test_processed_bd_vintages_do_not_overlap():
    bd = K.load_bd()
    assert bd[bd.vintage == "old"].year.max() < bd[bd.vintage == "new"].year.min()
    assert not bd.duplicated(["iso3", "year", "vintage", "nace_r2"]).any()
