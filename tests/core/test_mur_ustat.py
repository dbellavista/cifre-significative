"""Unit tests for the MUR USTAT university enrolments and graduates source loader."""
from pathlib import Path

import pandas as pd
import pytest

from cifresignificative.core.sources import mur_ustat


@pytest.fixture
def mock_mur_raw_dir(tmp_path: Path) -> Path:
    """Create mock MUR USTAT CSV files in a temporary directory."""
    # Mock iscritti 2019-2025
    isc_2019 = pd.DataFrame({
        "AnnoA": ["2024/2025", "2024/2025", "2024/2025"],
        "AteneoCOD": ["3701", "3701", "3701"],
        "AteneoNOME": ["Bologna", "Bologna", "Bologna"],
        "ClasseNUMERO": ["L-31", "L-8", "L-24"],
        "CorsoNOME": ["Ingegneria Informatica", "Ingegneria Elettronica", "Psicologia"],
        "SedeP": ["40", "40", "40"],
        "SedeC": ["40007", "40007", "40007"],
        "GruppoCODICE": [10, 12, 6],
        "Sesso": ["M", "M", "F"],
        "Iscritti": [600, 1400, 1000],
    })
    isc_2019.to_csv(tmp_path / "iscritti_2019_2025.csv", sep=";", index=False, encoding="latin1")

    # Mock iscritti 2016-2018
    isc_2016 = pd.DataFrame({
        "AnnoA": ["2018/2019"],
        "AteneoCOD": ["3701"],
        "AteneoNOME": ["Bologna"],
        "ClasseNUMERO": ["L-31"],
        "CorsoNOME": ["Ingegneria Informatica"],
        "SedeP": ["40"],
        "SedeC": ["40007"],
        "GruppoCODICE": [10],
        "Sesso": ["M"],
        "Isc": [500],
    })
    isc_2016.to_csv(tmp_path / "iscritti_2016_2018.csv", sep=";", index=False, encoding="latin1")

    # Mock laureati 2018-2025
    lau_2018 = pd.DataFrame({
        "ANNO_LAUREA": [2024],
        "COD_Ateneo": [3701],
        "NomeOperativo": ["Bologna"],
        "NUMERO": ["L-31"],
        "NOME_CORSO": ["Ingegneria Informatica"],
        "COMUNE": ["CESENA"],
        "ID_PROVINCIA_ISTAT": [40],
        "ID_SESSO": ["M"],
        "laureati": [120],
    })
    lau_2018.to_csv(tmp_path / "laureati_2018_2025.csv", sep=";", index=False, encoding="latin1")

    return tmp_path


def test_load_enrolments_mock(mock_mur_raw_dir: Path):
    df = mur_ustat.load_enrolments(comuni_ids=["040007"], raw_dir=mock_mur_raw_dir)
    assert not df.empty
    assert len(df) == 4
    assert set(df["comune_id"]) == {"040007"}
    assert set(df["calendar_year"]) == {2018, 2024}
    assert (df[df["macro_group"] == "stem_ict"]["students"].sum()) == 1100


def test_load_graduates_mock(mock_mur_raw_dir: Path):
    df = mur_ustat.load_graduates(comuni_ids=["040007"], raw_dir=mock_mur_raw_dir)
    assert not df.empty
    assert len(df) == 1
    assert df.iloc[0]["comune_id"] == "040007"
    assert df.iloc[0]["graduates"] == 120


def test_summarize_university_poles_mock(mock_mur_raw_dir: Path):
    summary = mur_ustat.summarize_university_poles(comuni_ids=["040007"], raw_dir=mock_mur_raw_dir)
    assert not summary.empty
    row_24 = summary[summary["calendar_year"] == 2024].iloc[0]
    assert row_24["students_total"] == 3000
    assert row_24["students_stem"] == 2000  # 600 ICT (group 10) + 1400 Eng (group 12)
    assert row_24["stem_share"] == pytest.approx(2000 / 3000)
    assert row_24["ict_share"] == pytest.approx(600 / 3000)
    assert row_24["graduates_total"] == 120


def test_missing_sex_cells_counts_one_sex_cells(mock_mur_raw_dir: Path):
    # 2024/25: three course-class cells, each with a single sex row; add the women of one course, which closes that cell
    isc = pd.read_csv(mock_mur_raw_dir / "iscritti_2019_2025.csv", sep=";", encoding="latin1")
    women = isc[isc["CorsoNOME"] == "Ingegneria Elettronica"].assign(Sesso="F", Iscritti=mur_ustat.SUPPRESSION_FLOOR, CorsoNOME="Ingegneria  elettronica")  # capitals and spaces differ
    pd.concat([isc, women]).to_csv(mock_mur_raw_dir / "iscritti_2019_2025.csv", sep=";", index=False, encoding="latin1")

    cells = mur_ustat.missing_sex_cells(comuni_ids=["040007"], raw_dir=mock_mur_raw_dir).set_index("calendar_year")
    assert cells.loc[2024, "cells_missing_sex"] == 2 and cells.loc[2024, "max_hidden"] == 2 * (mur_ustat.SUPPRESSION_FLOOR - 1)
    assert cells.loc[2018, "cells_missing_sex"] == 1
    grads = mur_ustat.missing_sex_cells(comuni_ids=["040007"], raw_dir=mock_mur_raw_dir, kind="graduates")
    assert grads[["calendar_year", "cells_missing_sex", "max_hidden"]].to_dict("records") == [{"calendar_year": 2024, "cells_missing_sex": 1, "max_hidden": 5}]
    assert mur_ustat.missing_sex_cells(comuni_ids=["099014"], raw_dir=mock_mur_raw_dir).empty
    with pytest.raises(ValueError):
        mur_ustat.missing_sex_cells(raw_dir=mock_mur_raw_dir, kind="courses")


def test_missing_sex_cells_real_files_keep_the_floor():
    """If the raw files are present, the floor and the Cesena counts quoted in the posts still hold."""
    if not (mur_ustat.RAW_DIR / "iscritti_2019_2025.csv").exists() or not (mur_ustat.RAW_DIR / "iscritti_2010_2015.csv").exists():
        pytest.skip("Raw MUR enrolment files not downloaded.")
    raw = pd.read_csv(mur_ustat.RAW_DIR / "iscritti_2019_2025.csv", sep=";", encoding="latin1", low_memory=False)
    assert raw["Iscritti"].min() == mur_ustat.SUPPRESSION_FLOOR
    cells = mur_ustat.missing_sex_cells(comuni_ids=["040007"]).set_index("calendar_year")["cells_missing_sex"]
    assert cells[2010] == 13 and cells[2025] == 4


def test_processed_tables_exist_if_built():
    """If real processed tables exist, verify structural integrity and Cesena presence."""
    p = Path("data/processed/cesena/mur_university_summary.parquet")
    if not p.exists():
        pytest.skip("Processed university summary parquet not built yet.")
    df = pd.read_parquet(p)
    assert not df.empty
    assert "040007" in set(df["comune_id"])
    ces = df[df["comune_id"] == "040007"]
    assert len(ces) >= 10
    # Cesena STEM share should be substantially above zero
    assert ces["stem_share"].mean() > 0.50


def _by_sex_dir(tmp_path: Path, smallest: int) -> Path:
    for fname, col, year in (("iscritti_2010_2015.csv", "Isc", "2010/2011"), ("iscritti_2016_2018.csv", "Isc", "2016/2017"), ("iscritti_2019_2025.csv", "Iscritti", "2025/2026")):
        pd.DataFrame({"AnnoA": [year] * 2, "AteneoCOD": [1, 1], "SedeC": ["40007", "15146"], "CorsoNOME": ["A", "B"], "ClasseNUMERO": ["L-8", "L-8"], "GruppoCODICE": [12, 12],
                      "Sesso": ["F", "M"], col: [smallest, 100]}).to_csv(tmp_path / fname, sep=";", index=False, encoding="latin1")
    return tmp_path


def test_enrolments_by_sex_cover_italy_and_guard_the_floor(tmp_path: Path):
    d = mur_ustat.load_enrolments_by_sex(_by_sex_dir(tmp_path, 6))
    assert sorted(d.year.unique()) == [2010, 2016, 2025] and set(d.comune_id) == {"040007", "015146"} and d[d.sex == "F"].students.sum() == 18
    with pytest.raises(ValueError, match="floor"):
        mur_ustat.load_enrolments_by_sex(_by_sex_dir(tmp_path, 5))
