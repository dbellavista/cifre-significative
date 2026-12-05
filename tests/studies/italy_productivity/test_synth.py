"""Synthetic control (notebook 16, `scripts/publication_robustness.py`)."""
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pytest

from cifresignificative.studies.italy_productivity.analysis import synth as S

UNITS = ["AUT", "BEL", "DNK", "FIN", "FRA", "DEU", "GRC", "NLD", "PRT", "ESP", "SWE"]
YEARS = list(range(1970, 2025))
PRE, POST = (1970, 1994), (1995, 2024)


def _panel(effect: float, seed: int) -> pd.DataFrame:
    """Random-walk donors; ITA = 0.6 DEU + 0.4 FRA + small noise, minus `effect` log points a year from 1995."""
    rng = np.random.default_rng(seed)
    p = pd.DataFrame(rng.normal(0.02, 1.0, (len(YEARS), len(UNITS))).cumsum(axis=0), index=YEARS, columns=UNITS)
    trend = np.where(np.array(YEARS) >= 1995, np.array(YEARS) - 1994, 0)
    p["ITA"] = 0.6 * p["DEU"] + 0.4 * p["FRA"] + rng.normal(0, 0.1, len(YEARS)) - effect * trend
    return p


def test_weights_recover_the_planted_mix():
    p = _panel(0.0, 1)
    w, s = S.synthetic_control(p, "ITA", PRE, UNITS)
    assert (w >= -1e-9).all() and w.sum() == pytest.approx(1.0, abs=1e-6)
    assert w["DEU"] == pytest.approx(0.6, abs=0.05) and w["FRA"] == pytest.approx(0.4, abs=0.05)
    assert S.rmspe(p["ITA"], s, PRE) < 0.2


def test_planted_divergence_ranks_first_among_placebos():
    p = _panel(0.5, 2)
    _, s = S.synthetic_control(p, "ITA", PRE, UNITS)
    gap = p["ITA"] - s
    assert gap.loc[2024] < -10 and abs(gap.loc[PRE[0]:PRE[1]]).max() < 1
    r = S.placebo_ratios(p, ["ITA", *UNITS], PRE, POST)
    assert r.idxmax() == "ITA" and r["ITA"] > 5 * r.drop("ITA").median()


def test_no_effect_gives_no_divergence():
    for seed in range(10, 20):
        p = _panel(0.0, seed)
        _, s = S.synthetic_control(p, "ITA", PRE, UNITS)
        # same noise before and after: the gap stays at the noise scale (sd 0.1) and the ratio far below the planted case (~80)
        assert (p["ITA"] - s).loc[1995:].abs().max() < 1.5 and S.rmspe(p["ITA"], s, POST) / S.rmspe(p["ITA"], s, PRE) < 6


def test_rmspe_uses_only_the_window():
    a = pd.Series([0.0, 0.0, 3.0, 4.0], index=[1, 2, 3, 4])
    assert S.rmspe(a, a * 0, (1, 2)) == 0 and S.rmspe(a, a * 0, (3, 4)) == pytest.approx(np.sqrt(12.5))


def test_synthetic_italy_on_ameco():
    if not Path("data/processed/long_history.parquet").exists():
        pytest.skip("long_history not built")
    from cifresignificative.studies.italy_productivity.analysis.data import (
        ITALY,
        load_long,
        long_wide,
    )
    y = cast(pd.DataFrame, np.log(long_wide(load_long(), "gdp_real_per_head_ncu")))
    y = (y - y.loc[1995]) * 100
    units = [c for c in ["AUT", "BEL", "DNK", "FIN", "FRA", "DEU", "GRC", "IRL", "LUX", "NLD", "PRT", "ESP", "SWE", "GBR", "USA", "JPN", ITALY] if y.loc[1970:2024, c].notna().all()]
    w, s = S.synthetic_control(y.loc[1970:2024], ITALY, PRE, [c for c in units if c != ITALY])
    assert w.sum() == pytest.approx(1.0, abs=1e-6) and (w >= -1e-9).all()
    gap = y[ITALY] - s
    assert S.rmspe(y[ITALY], s, PRE) < 2 and gap.loc[2024] < -10  # notebook 16: pre-1995 error 0.8, gap -20.0 in 2024


def test_treated_unit_is_left_out_of_the_placebo_pools():
    p = _panel(effect=1.0, seed=2)
    units = ["ITA", *UNITS]
    with_it, without = S.placebo_ratios(p, units, PRE, POST), S.placebo_ratios(p, units, PRE, POST, treated="ITA")
    assert with_it["ITA"] == pytest.approx(without["ITA"])  # Italy's own ratio does not depend on the option
    assert without.rank(ascending=False)["ITA"] == 1
    # DEU and FRA are Italy's ingredients: with Italy in their pool they borrow its post-1995 divergence, so their ratios move
    assert not np.isclose(with_it["DEU"], without["DEU"])
