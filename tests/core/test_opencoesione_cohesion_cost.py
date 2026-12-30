"""`opencoesione.cohesion_cost` on a small archive with decimal commas."""
import zipfile
from pathlib import Path

from cifresignificative.core.sources.opencoesione import cohesion_cost


def test_cohesion_cost(tmp_path: Path):
    p = tmp_path / "x.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("projects_20260831.csv", "COD_LOCALE_PROGETTO;OC_COSTO_COESIONE;OTHER\nA;5300000,50;1\nB;1,00;2\n")
    assert cohesion_cost(p, {"A"}).to_dict() == {"A": 5300000.5}
