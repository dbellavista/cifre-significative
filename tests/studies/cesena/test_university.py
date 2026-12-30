"""Course families, bounds on the share of women, and the local data when present."""
import pandas as pd
import pytest

from cifresignificative.studies.cesena.analysis import university as u


def _rows(*rows: tuple) -> pd.DataFrame:
    d = pd.DataFrame(rows, columns=["year", "course_name", "degree_class", "sex", "students"])
    return d.assign(comune_id=u.CESENA, university_id=1, group_id=12)


def test_course_family():
    assert u.course_family("Biomedical Engineering") == u.course_family("INGEGNERIA BIOMEDICA") == u.BIOMEDICAL
    assert u.course_family("Tecnologie dei Sistemi Informatici") == u.course_family("Digital Transformation Management") == u.NEW
    assert u.course_family("Ingegneria Elettronica, Informatica e Telecomunicazioni") == u.COMPUTING


def test_bounds_count_only_cells_with_one_sex():
    d = _rows((2025, "A", "L-8", "F", 20), (2025, "a ", "L-8", "M", 60), (2025, "B", "L-8", "M", 20))  # A is complete despite the capitals; B hides 0-5 women
    b = u.women_share_bounds(d).loc[2025]
    assert b.published == b.low == pytest.approx(20) and b.high == pytest.approx(25 / 105 * 100) and b.cells_without_women == 1
    b = u.women_share_bounds(_rows((2025, "A", "L-8", "F", 20), (2025, "B", "L-8", "M", 20))).loc[2025]
    assert b.low == pytest.approx(20 / 45 * 100) and b.high == pytest.approx(25 / 45 * 100)


def test_course_table_refuses_an_unlisted_course():
    d = _rows((2025, "Ingegneria Biomedica", "L-8", "F", 60), (2025, "Ingegneria Biomedica", "L-8", "M", 40))
    assert u.course_table(d).loc["Ingegneria biomedica", "women_pct"] == 60
    with pytest.raises(ValueError, match="hold"):
        u.course_table(pd.concat([d, _rows((2025, "Ingegneria Navale", "L-9", "M", 10))]))


def test_real_data():
    if not u.raw_data_present():
        pytest.skip("MUR, UniBo or AlmaLaurea files not in data/raw")
    check = u.rebuild_check()
    assert check.difference.abs().max() < .4 and (check[check.graduates == 2024].difference.abs() < .2).all()
    after = u.after_degree()
    assert (after.sum(axis=1).round(6) == 100).all() and (after > -.2).all(axis=None)
