"""Spending-against-outcome residuals (notebook 15, dashboard `efficiency` view)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cifresignificative.studies.italy_productivity.analysis import efficiency as E
from cifresignificative.studies.italy_productivity.analysis.data import EU27_ISO3, ITALY


def _pair(italy_offset: float, seed: int) -> tuple[pd.Series, pd.Series]:
    """y = 70 + 2x + noise (sd 0.5) for the other members; Italy sits `italy_offset` noise-sds off the line."""
    rng = np.random.default_rng(seed)
    x = pd.Series(rng.uniform(4, 10, len(EU27_ISO3)), index=EU27_ISO3)
    y = 70 + 2 * x + pd.Series(rng.normal(0, 0.5, len(EU27_ISO3)), index=EU27_ISO3)
    y[ITALY] = 70 + 2 * x[ITALY] + italy_offset * 0.5
    return x, y


def test_planted_outlier_is_found_and_the_direction_follows_lower_is_better():
    x, y = _pair(4.0, 1)
    r = E.residual_summary(x, y, lower_better=False)
    assert r["n"] == 27 and r["residual (SD)"] > 3 and r["rank (1 = best)"] == 1 and r["corr (others)"] > 0.9
    assert abs(r["fitted y"] - (70 + 2 * x[ITALY])) < 0.5 and r["Italy y"] == y[ITALY]
    worst = E.residual_summary(x, y, lower_better=True)  # same residual, read as a bad outcome (e.g. mortality)
    assert worst["residual (SD)"] == r["residual (SD)"] and worst["rank (1 = best)"] == 27


def test_italy_on_the_line_is_not_an_outlier():
    for seed in range(5):
        x, y = _pair(0.0, seed)
        r = E.residual_summary(x, y, lower_better=False)
        assert abs(r["residual (SD)"]) < 0.5 and 5 < r["rank (1 = best)"] < 23


def test_italy_does_not_shape_its_own_benchmark_line():
    x, y = _pair(0.0, 7)
    far = y.copy()
    far[ITALY] += 100
    a, b = E.residual_summary(x, y, False), E.residual_summary(x, far, False)
    assert a["fitted y"] == pytest.approx(b["fitted y"]) and a["corr (others)"] == pytest.approx(b["corr (others)"])


def test_missing_values_shrink_n():
    x, y = _pair(0.0, 3)
    y[["AUT", "BEL"]] = np.nan
    assert E.residual_summary(x, y, False)["n"] == 25


def test_pairs_on_the_built_data():
    if not (Path("data/processed/panel.parquet").exists() and Path("data/processed/spending.parquet").exists()):
        pytest.skip("panel or spending not built")
    from cifresignificative.studies.italy_productivity.analysis.data import (
        load_panel,
        load_spending,
    )
    pairs = E.pair_data(load_panel(), load_spending())
    assert set(pairs) == set(E.PAIRS)
    res = {k: E.residual_summary(x, y, E.PAIRS[k][3]) for k, (x, y) in pairs.items()}
    assert all(r["n"] >= 20 for r in res.values())
    # findings entry 15 (2015-2019): life expectancy 82.9 vs 80.4 predicted, treatable mortality 66.7 vs 97.5
    assert abs(res["health_le"]["Italy y"] - 82.9) < 0.2 and abs(res["health_le"]["fitted y"] - 80.4) < 0.3
    assert abs(res["health_tm"]["Italy y"] - 66.7) < 0.3 and abs(res["health_tm"]["fitted y"] - 97.5) < 1.0 and res["health_tm"]["residual (SD)"] < 0
