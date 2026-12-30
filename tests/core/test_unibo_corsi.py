"""Parser of the UniBo "Corso in cifre" pages on a small synthetic page."""
from pathlib import Path

import pytest

from cifresignificative.core.sources import unibo_corsi as uc


def _page(edition: str = uc.EDITION, first: str = "40.0%") -> str:
    labels = [uc.WORK, uc.BOTH, uc.STUDY, "Non lavora e cerca", "Altro"]
    now = [(first, "20.0%"), ("10.0%", "20.0%"), ("50.0%", "55.0%"), ("0.0%", "3.0%"), ("0.0%", "2.0%")]
    old = [("30.0%", "15.0%"), ("20.0%", "20.0%"), ("50.0%", "60.0%"), ("0.0%", "3.0%"), ("0.0%", "2.0%")]
    cells = ["menu 99.9%", edition, "Istituti tecnici", "55.9%", "Istituti tecnici", "48.0%", "Condizione occupazionale e formativa a un anno", "Anno di laurea 2024", "Anno di laurea 2023", "Per questo corso"]
    for block in (now, old):
        for (a, b), lab in zip(block, labels, strict=True):
            cells += [a, b, lab]
    return "<nav>Istituti tecnici</nav><script>var x='1%'</script>" + "".join(f"<td><b>{c}</b></td>\n" for c in cells)


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    (tmp_path / "isi_l.html").write_text(_page())
    return tmp_path


def test_cohorts_and_outcomes(raw: Path):
    page = uc.cells("isi_l", raw)
    assert page[0] == uc.EDITION and uc.cohorts(page, "Istituti tecnici") == [55.9, 48.0]
    assert uc.outcomes(page)[uc.WORK] == (40.0, 20.0)
    assert uc.outcomes(page, back=1)[uc.WORK] == (30.0, 15.0)


def test_other_edition_and_missing_label_are_refused(raw: Path):
    (raw / "isi_l.html").write_text(_page("Dati aggiornati al 22 giugno 2027"))
    with pytest.raises(ValueError, match="expected"):
        uc.cells("isi_l", raw)
    with pytest.raises(ValueError, match="label not found"):
        uc.cohorts(["a", "1%"], "b")


def test_outcomes_must_sum_to_100(raw: Path):
    (raw / "isi_l.html").write_text(_page(first="10.0%"))
    with pytest.raises(ValueError, match="sum to 100"):
        uc.outcomes(uc.cells("isi_l", raw))
