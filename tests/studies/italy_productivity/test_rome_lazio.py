import zipfile

import pandas as pd
import pytest

from cifresignificative.studies.italy_productivity.analysis import rome_lazio


def test_project_geography_and_programmer_are_independent(tmp_path, monkeypatch):
    monkeypatch.setattr(rome_lazio, "FUNDS", ["FSC"])
    cols = ["COD_LOCALE_PROGETTO", "COD_PROVINCIA", "COD_COMUNE"]
    locations = pd.DataFrame([
        ("precise", "058", "001"),
        ("precise", "058", "001"),
        ("multi", "058", "001"),
        ("multi", "058", "002"),
        ("partial", "058", "001"),
        ("partial", "000", "000"),
        ("area_only", "058", "000"),
    ], columns=cols)
    projects = pd.DataFrame([
        ("precise", "Ministero:::Ministero", "Programme", "Topic", "100,00", "80,00"),
        ("multi", "Regione", "Programme", "Topic", "100,00", "80,00"),
        ("partial", "Ministero:::Comune", "Programme", "Topic", "300,00", "250,00"),
        ("area_only", "", "Programme", "Topic", "400,00", "350,00"),
    ], columns=[cols[0], "OC_DESCR_FORMA_GIU_PROGRAMMATORE", "OC_DESCRIZIONE_PROGRAMMA", "OC_TEMA_SINTETICO", *rome_lazio.FINANCE])
    for name, table in [("localizzazioni", locations), ("progetti_esteso_FSC_2014-2020", projects)]:
        with zipfile.ZipFile(tmp_path / f"{name}.zip", "w") as archive:
            archive.writestr(f"{name}.csv", table.to_csv(sep=";", index=False))

    selected, audit = rome_lazio.load_projects({"058001"}, {"058001", "058002"}, tmp_path)
    assert selected.set_index("project_id").location_scope.to_dict() == {
        "precise": "single", "multi": "multiple", "partial": "partial",
    }
    assert selected.set_index("project_id").programmer_tier.to_dict() == {
        "precise": "central", "multi": "regional_local", "partial": "mixed",
    }
    assert audit.set_index("location_scope").payments_eur.to_dict() == {
        "single": 80, "multiple": 80, "partial": 250, "unlocated": 350,
    }
    assert audit.set_index("programmer_tier").projects.to_dict() == {
        "central": 1, "regional_local": 1, "mixed": 1, "unknown": 1,
    }
    ids = pd.Index(["058001", "058003"], name="comune_id")
    totals = rome_lazio.spending_per_municipality(selected, ids).set_index("comune_id")
    assert totals.payments_single_all_eur.to_dict() == {"058001": 80, "058003": 0}
    assert totals.payments_equal_share_all_eur.to_dict() == {"058001": 120, "058003": 0}


def test_growth_uses_matched_positive_endpoints():
    business = pd.DataFrame([
        ("058001", 2019, "totale", 100, 25),
        ("058001", 2023, "totale", 110, 30),
        ("058002", 2019, "totale", 0, None),
        ("058002", 2023, "totale", 50, 20),
        ("058003", 2019, "totale", 100, 50),
    ], columns=["comune_id", "year", "macro_sector", "addetti", "va_per_addetto_real_eur"])
    result = rome_lazio.growth(business, 2019, 2023).set_index("comune_id")
    assert result.loc["058001", "jobs_growth_pct"] == pytest.approx(10)
    assert result.loc["058001", "productivity_growth_pct"] == pytest.approx(20)
    assert result.loc[["058002", "058003"]].isna().all().all()


def test_programmer_tier_ignores_no_break_and_repeated_spaces():
    forms = pd.Series(["Città\xa0 metropolitana", "Città\xa0 metropolitana:::Ministero", "Società\xa0 per azioni", None])
    assert rome_lazio.programmer_tier(forms).tolist() == ["regional_local", "mixed", "unknown", "unknown"]
