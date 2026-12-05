"""InfoCamere Movimprese CSV parser."""
import pytest

from cifresignificative.core.sources import movimprese as M

CSV = '''﻿"Anno";"Trimestre";"Settore";"Divisione";"Regione";"Provincia";"Forma giuridica";"Tipo ricerca";"Registrate";"Attive";"Iscrizioni";"Cessazioni non d ufficio";"Saldo"
"2025";"0";"C Attività manifatturiere";"C 10 Industrie alimentari";"MARCHE";"MACERATA";"SOCIETA' DI CAPITALE";"Totale imprese";"58";"52";"1";"2";"-1"
"2025";"0";"X Imprese non classificate";"X Imprese non classificate";"MARCHE";"MACERATA";"IMPRESE INDIVIDUALI";"Totale imprese";"40";"0";"30";"1";"29"
"2026";"1";"C Attività manifatturiere";"C 10 Industrie alimentari";"MARCHE";"FERMO";"ALTRE FORME";"Totale imprese";"5";"4";"0";"0";"0"
"2005";"0";"D Attività manifatturiere";"DI26 Fabbric.prodotti lavoraz.min.non metallif.";"MARCHE";"MACERATA";"PERSONA FISICA";"Totale imprese";"120";"92";"3";"";""
'''


def test_parse_codes_measures_and_ateco_break(tmp_path):
    f = tmp_path / "2025_movimprese_csv.csv"
    f.write_text(CSV, encoding="utf-8")
    d = M.parse(f)
    assert d["section"].tolist() == ["C", "X", "C", "D"] and d.loc[0, "division"] == "10" and d["division"].isna().iloc[1]
    assert d.loc[3, "division"] == "26" and d.loc[3, "section_label"] == "Attività manifatturiere"
    assert d["legal_form"].tolist() == ["capital", "sole", "other", "natural_person"]
    assert d["ateco"].tolist() == ["2007", "2007", "2025", "2002"]
    assert d.loc[3, ["closures", "net"]].isna().all() and d.loc[3, "births"] == 3  # no closures published before 2009
    assert d.loc[0, ["registered", "active", "births", "closures", "net"]].tolist() == [58, 52, 1, 2, -1]
    t = M.totals(d[d["year"] == 2025], ("year", "province"))
    assert t.set_index("province").loc["MACERATA", "registered"] == 98


def test_parse_rejects_unknown_layout(tmp_path):
    f = tmp_path / "x_movimprese_csv.csv"
    f.write_text('"Anno";"Provincia"\n"2025";"MACERATA"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        M.parse(f)


@pytest.mark.skipif(not list(M.RAW.glob(M.GLOB)), reason="Movimprese files not downloaded")
def test_marche_2025_matches_the_published_totals():
    t = M.totals(M.load(), ("year", "quarter", "region")).set_index(["year", "quarter", "region"])
    if (2025, 0, "MARCHE") not in t.index:
        pytest.skip("2025 annual file absent")
    assert t.loc[(2025, 0, "MARCHE"), ["registered", "active", "net"]].tolist() == [145279, 130880, 397]  # Camera delle Marche, 2025
    if (2009, 0, "MARCHE") in t.index:
        assert t.loc[(2009, 0, "MARCHE"), "active"] == 160237  # Camera delle Marche open data, 2009
