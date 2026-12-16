"""Register checks of research track R1 (`economy.size_class_gaps`, `economy.register_vs_inps`) on synthetic tables."""
import pandas as pd

from cifresignificative.studies.cesena.analysis.economy import (
    register_vs_inps,
    size_class_gaps,
)


def _sizes(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["comune_id", "year", "ateco_2d", "size_class", "local_units", "employees"])


def test_size_class_gaps_finds_a_unit_that_leaves_and_returns() -> None:
    rows = [("A", y, "10", "W_GE250", 1.0, e) for y, e in ((2021, 1031.0), (2024, 1000.0))]  # 2022-2023 absent
    rows += [("B", y, "10", "W_GE250", 1.0, 600.0) for y in (2021, 2022, 2023, 2024)]  # always there
    rows += [("C", y, "10", "W_GE250", 1.0, 300.0) for y in (2021, 2022)]  # leaves for good: not a gap
    rows += [("D", y, "10", "W_GE250", 1.0, e) for y, e in ((2021, 400.0), (2022, 100.0), (2023, 120.0), (2024, 400.0))]  # below min_jobs in between
    rows += [("A", y, "78", "W_GE250", 1.0, 500.0) for y in (2021, 2024)]  # other division: ignored
    rows += [("Z", y, "10", "TOTAL", 5.0, 10.0) for y in (2021, 2022, 2023, 2024)]  # brings every year into the panel
    g = size_class_gaps(_sizes(rows)).set_index("comune_id")
    assert set(g.index) == {"A", "D"}
    assert g.loc["A", ["last_year_before", "gap_start", "gap_end", "first_year_after"]].tolist() == [2021, 2022, 2023, 2024]
    assert g.loc["A", "employees_before"] == 1031.0 and g.loc["A", "employees_after"] == 1000.0
    assert size_class_gaps(_sizes(rows), min_jobs=50.0).comune_id.tolist() == ["A"]


def test_register_vs_inps_ranks_both_sources() -> None:
    areas = pd.DataFrame([(a, y, "TOTAL", e) for a, (e0, e1) in {"X1": (100.0, 101.0), "X2": (100.0, 104.0)}.items() for y, e in ((2021, e0), (2022, e1))],
                         columns=["area", "year", "ateco_2d", "employees"])
    inps = pd.DataFrame([(p, y, w) for p, (w0, w1) in {"P1": (100.0, 105.0), "P2": (100.0, 102.0)}.items() for y, w in ((2021, w0), (2022, w1))],
                        columns=["province", "year", "workers"])
    r = register_vs_inps(areas, inps, 2022, {"X1": "P1", "X2": "P2"}).set_index("area")
    assert round(r.loc["X1", "asia_pct"], 6) == 1.0 and round(r.loc["X1", "inps_pct"], 6) == 5.0
    assert (r.loc["X1", "asia_rank"], r.loc["X1", "inps_rank"]) == (2, 1)
