"""Shared statistics: BH q-values, permutation Spearman (planted effect and shuffled null), focus rank."""
import numpy as np
import pandas as pd
import pytest

from cifresignificative.core import stats
from cifresignificative.core.countries import EU27

GEOS = list(EU27)


def test_bh_matches_definition_and_keeps_nan():
    p = pd.Series([0.01, 0.04, 0.03, np.nan, 0.5], index=list("abcde"))
    q = stats.bh(p)
    assert q["a"] == pytest.approx(0.04) and q["b"] == pytest.approx(0.04 * 4 / 3) and q["c"] == pytest.approx(0.04 * 4 / 3)
    assert np.isnan(q["d"]) and q["e"] == pytest.approx(0.5)


def test_spearman_perm_planted_effect_is_found():
    rng = np.random.default_rng(1)
    x = pd.Series(rng.normal(size=27), index=GEOS)
    rho, p, n = stats.spearman_perm(x, -2 * x + rng.normal(scale=0.3, size=27), n_perm=999)
    assert n == 27 and rho < -0.8 and p < 0.01


def test_spearman_perm_shuffled_null_gives_about_no_discoveries():
    rng = np.random.default_rng(2)
    ps = []
    for k in range(40):
        x, y = pd.Series(rng.normal(size=27), index=GEOS), pd.Series(rng.normal(size=27), index=GEOS)
        ps.append(stats.spearman_perm(x, y, n_perm=199, seed=k)[1])
    assert (stats.bh(pd.Series(ps)) < 0.05).sum() == 0


def test_spearman_perm_aligns_on_index_and_needs_four_points():
    x = pd.Series([1.0, 2, 3, 4, 5], index=list("abcde"))
    y = pd.Series([5.0, 4, np.nan, 2, 1, 9], index=list("abcdeZ"))
    rho, _, n = stats.spearman_perm(x, y, n_perm=99)
    assert n == 4 and rho == pytest.approx(-1)
    assert np.isnan(stats.spearman_perm(x.iloc[:3], y.iloc[:3])[0])


def test_focus_rank_excludes_focus_from_median():
    v = pd.Series([10.0, 20, 30, 40, np.nan], index=["IT", "DE", "FR", "ES", "PL"])
    r = stats.focus_rank(v, "IT")
    assert r["median_others"] == 30 and r["gap"] == -20 and r["rank"] == 4 and r["n"] == 4
    assert stats.focus_rank(v, "IT", ascending=True)["rank"] == 1
    assert np.isnan(stats.focus_rank(v, "PL")["value"])
