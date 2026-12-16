"""INPS pension observatories: number format, nested-pivot flattening (totals dropped), refusal and malformed-JSON handling, and a data-dependent check against the Casellario report for 2025."""
import json
from pathlib import Path

import pandas as pd
import pytest

from cifresignificative.core.sources import inps_pensioni as P

PROCESSED = Path("data/processed/inps_pensioni.parquet")


def _cell(value, count, amount):
    return {"value": value, "measures": [{"label": "_FREQ_SUM", "statistic": "SUM", "value": count}, {"label": "redditoSUM", "statistic": "SUM", "value": amount}]}


PIVOT = {"row_id": "Anno", "dimension": "anno", "values": [
    {"value": "2025", "rows": [{"row_id": "Sesso", "dimension": "Sesso-", "values": [
        {"value": "Maschi", "columns": [{"col_id": "Tipologia", "dimension": "Tiposi-", "values": [_cell("Ivs", "5.848.221", "145.750"), _cell("Totale", "6.000.000", "150.000")]}]},
        {"value": "Femmine", "columns": [{"col_id": "Tipologia", "dimension": "Tiposi-", "values": [_cell("Ivs", "6.001.910", "-")]}]},
    ]}]},
    _cell(" ", "99", "99"),  # grand total with a blank label
]}


def test_number_reads_italian_format():
    assert P.number("16.405.073") == 16405073 and P.number("16.066,5") == pytest.approx(16066.5)
    assert pd.isna(P.number("-")) and pd.isna(P.number("")) and pd.isna(P.number(None))


def test_parse_flattens_nested_pivot_and_drops_totals(tmp_path, monkeypatch):
    monkeypatch.setitem(P.TABLES, "fixture", ("413", ["anno", "sesso", "tiposi"], [P.N, "redditoSUM"]))
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps({"structure": {}, "data": PIVOT}))
    df = P.parse(path)
    assert list(df.columns) == ["anno", "sesso", "tiposi", "count", "amount_meur"]
    assert df[["sesso", "tiposi"]].values.tolist() == [["Maschi", "Ivs"], ["Femmine", "Ivs"]]
    assert df["count"].tolist() == [5848221, 6001910] and pd.isna(df.amount_meur.iloc[1])


class _Resp:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


class _Session:
    def __init__(self, text):
        self.text, self.body = text, ""

    def post(self, url, data, headers, timeout):
        self.body = data
        return _Resp(self.text)


def test_post_repairs_missing_comma_and_sends_compact_json():
    s = _Session('{"values": [{"value": "x", "measures": [{"label": "a", "value": "1"}{"label": "b", "value": "2"}]}]}')
    out = P._post("getDatiOsservatorio/", {"a": 1, "b": [1, 2]}, s)  # ty: ignore[invalid-argument-type]
    assert [m["label"] for m in out["values"][0]["measures"]] == ["a", "b"] and " " not in s.body


def test_query_raises_on_confidentiality_refusal(monkeypatch):
    monkeypatch.setattr(P, "_post", lambda *a, **k: {"dbmsg": -1, "message": "La tavola richiesta non e' visualizzabile"})
    with pytest.raises(P.RefusedTable):
        P.query("413", ["anno", "regio", "sesso"], [P.N])


def test_query_puts_the_year_in_the_filters(monkeypatch):
    sent = {}
    monkeypatch.setattr(P, "_post", lambda endpoint, body, session=None: sent.update(body) or {"values": []})
    P.query("413", ["regio", "sesso"], [P.N], year="2025")
    assert sent["selections"]["filters"] == [{"id": "Anno-", "label": "Anno-", "values": ["2025"]}]
    assert [r["id"] for r in sent["selections"]["rows"]] == ["regio", "sesso"]


def test_fetch_by_year_skips_refused_years(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "RAW", tmp_path); monkeypatch.setattr(P, "PAUSE", 0); monkeypatch.setattr(P, "record", lambda *a, **k: None)
    monkeypatch.setattr(P, "structure", lambda oss, s=None: {"definition": {"fields": [{"id": "anno", "distinctValues": ["2024", "2025"]}]}, "DateAgg": ""})

    def fake_query(oss, rows, measures, session=None, year=None):
        if year == "2024":
            raise P.RefusedTable("refused")
        return {"values": [{"value": "Piemonte", "rows": [{"values": [_cell("Maschi", "10", "1"), _cell("Femmine", "12", "1")]}]}]}
    monkeypatch.setattr(P, "query", fake_query)
    P.fetch(only=["benef_regione_sesso"])
    saved = json.loads((tmp_path / "benef_regione_sesso.json").read_text())
    assert saved["data"]["refused_years"] == ["2024"]
    df = P.parse(tmp_path / "benef_regione_sesso.json")
    assert df[["anno", "regio", "sesso"]].values.tolist() == [["2025", "Piemonte", "Maschi"], ["2025", "Piemonte", "Femmine"]] and df["count"].tolist() == [10, 12]


@pytest.mark.skipif(not PROCESSED.exists(), reason="processed data missing")
def test_processed_totals_match_the_casellario_report():
    d = pd.read_parquet(PROCESSED)
    y = d[d.year == 2025]
    for table in ("benef_tipo_sesso", "benef_importo", "benef_eta"):
        assert y.loc[y.table == table, "count"].sum() == 16_405_073  # INPS, Statistiche in breve, 31.12.2025
    if "benef_regione_sesso" in set(d.table):  # territorial tables (2025): regions and areas add up to the national totals
        for table in ("benef_regione_sesso", "benef_area_importo_sesso"):
            assert y.loc[y.table == table, "count"].sum() == 16_405_073
        assert y.loc[y.table == "prest_regione_tipo_sesso", "count"].sum() == 23_181_898
    for table in ("prest_tipo_sesso", "prest_importo"):
        assert y.loc[y.table == table, "count"].sum() == 23_181_898
    assert abs(y.loc[y.table == "benef_tipo_sesso", "amount_meur"].sum() - 372_450) <= 5  # rounding of cells in EUR million


@pytest.mark.skipif(not PROCESSED.exists(), reason="processed data missing")
def test_processed_awarded_series_cuts_add_up():
    d = pd.read_parquet(PROCESSED)
    if "liquidate_serie" not in set(d.table):
        pytest.skip("awarded-pension series not fetched")
    tot = {t: d[d.table == t].groupby("year")["count"].sum() for t in ("liquidate_serie", "liquidate_serie_sesso", "liquidate_serie_regione")}
    assert tot["liquidate_serie"].index.min() == 1997
    pd.testing.assert_series_equal(tot["liquidate_serie"], tot["liquidate_serie_sesso"], check_names=False)
    assert (tot["liquidate_serie_regione"] - tot["liquidate_serie"]).abs().max() <= 0.001 * tot["liquidate_serie"].max()  # pensions paid abroad have no INPS-office region
    s = d[(d.table == "liquidate_serie") & (d.sottocateg == "Anticipate")].set_index("year")
    assert s.loc[2019, "count"] > 1.3 * s.loc[2018, "count"]  # the Quota 100 year
