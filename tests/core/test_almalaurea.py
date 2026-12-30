"""Rebuilding the joint status from two AlmaLaurea sheets, on planted numbers."""
from pathlib import Path

import pytest

from cifresignificative.core.sources import almalaurea as al


def _sheet(n: str, employed: str, enrolled: str, year: int = 2025) -> str:
    c = [al.SELECTIONS["L-31"][3], "anni dalla laurea: 1", f"anno di indagine: {year}", "Numero di intervistati", n, "Sono attualmente iscritti", enrolled, "Tasso di occupazione", "Uomini", "1,0", "Totale", employed]
    return "".join(f"<td>{x}</td>\n" for x in c)


def test_joint_status_is_exact():
    # 1000 interviewed: 300 work only, 150 work and study, 450 study only, 100 neither
    s = al.joint_status({"interviewed": 1000, "employed_pct": 45, "enrolled_pct": 60}, {"interviewed": 600, "employed_pct": 25, "enrolled_pct": 100})
    assert s == pytest.approx({"work": 30, "both": 15, "study": 45, "neither": 10})


def test_status_reads_italian_numbers_and_checks_the_sheet(tmp_path: Path):
    a, b = al.SHEETS[2025, "L-31"]
    (tmp_path / f"{a}.html").write_text(_sheet("2.000", "45,0", "60,0"), encoding="latin1")
    (tmp_path / f"{b}.html").write_text(_sheet("1.200", "25,0", "100,0"), encoding="latin1")
    s = al.status(2025, "L-31", tmp_path)
    assert s["n"] == 2000 and s["work"] == pytest.approx(30)
    (tmp_path / f"{b}.html").write_text(_sheet("900", "25,0", "100,0"), encoding="latin1")
    with pytest.raises(ValueError, match="disagree"):
        al.status(2025, "L-31", tmp_path)
    (tmp_path / f"{a}.html").write_text(_sheet("2.000", "45,0", "60,0", 2024), encoding="latin1")
    with pytest.raises(ValueError, match="wrong sheet"):
        al.status(2025, "L-31", tmp_path)


def test_urls_differ_only_in_the_enrolled_filter():
    a, b = al.url(2025, "L-31", False), al.url(2025, "L-31", True)
    assert a.replace("iscrls=tutti", "iscrls=1") == b and "classe=10026" in a
