"""Debt arithmetic: the decomposition identity, the implicit interest rate and the illustrative scenarios (synthetic data; the data checks skip without a panel)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cifresignificative.studies.italy_productivity.analysis import data as D
from cifresignificative.studies.italy_productivity.analysis import scenarios as SC

PANEL = Path("data/processed/panel.parquet")
AGEING = Path("data/processed/ageing_report.parquet")


def _fiscal_panel(sf: float = 0.0, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A country whose debt follows D_t = D_{t-1} + I_t - PB_t + SF_t exactly, in euro; returns the long panel and the euro flows."""
    rng = np.random.default_rng(seed)
    years = range(2000, 2021)
    y, debt = 1000.0, 1200.0
    rows, flows = [], []
    for t in years:
        if t > 2000:
            y *= 1 + rng.uniform(-0.02, 0.06)
            interest = rng.uniform(0.02, 0.05) * debt  # I_t charged on the stock at the end of t-1
            pb = rng.uniform(-0.03, 0.03) * y
            debt = debt + interest - pb + sf * y
            flows.append({"year": t, "interest": interest, "pb": pb, "debt_prev": debt - interest + pb - sf * y})
        else:
            interest, pb = 0.03 * debt, 0.0
        for ind, v in (("gdp_nominal_meur", y), ("gov_debt_pct_gdp", debt / y * 100), ("gov_interest_pct_gdp", interest / y * 100),
                       ("gov_balance_pct_gdp", (pb - interest) / y * 100)):
            rows.append({"iso3": "ITA", "year": t, "indicator": ind, "value": v})
    return pd.DataFrame(rows), pd.DataFrame(flows).set_index("year")


def test_decomposition_adds_up_with_no_stock_flow():
    panel, _ = _fiscal_panel()
    dec = D.debt_decomposition(panel, "ITA", 2000, 2020)
    d = D.wide(panel, "gov_debt_pct_gdp")["ITA"]
    assert dec.sum() == pytest.approx(d[2020] - d[2000])
    assert abs(dec["other (stock-flow)"]) < 1e-9  # the old (1+g) division left a residual of a few points here


def test_decomposition_parts_are_the_flows():
    panel, flows = _fiscal_panel(sf=0.01)
    one = D.debt_decomposition(panel, "ITA", 2009, 2010)
    y = D.wide(panel, "gdp_nominal_meur")["ITA"]
    assert one["interest"] == pytest.approx(flows.interest[2010] / y[2010] * 100)
    assert one["primary balance"] == pytest.approx(-flows.pb[2010] / y[2010] * 100)
    assert one["other (stock-flow)"] == pytest.approx(1.0)


def test_implicit_rate_is_interest_over_last_years_debt():
    panel, flows = _fiscal_panel()
    r = D.implicit_interest_rate(panel)["ITA"]
    expected = flows.interest / flows.debt_prev * 100
    assert np.allclose(r.loc[expected.index], expected)


def test_simulation_is_flat_at_r_equal_g_and_at_the_stabilising_balance():
    years = range(2025, 2041)
    assert np.allclose(SC.simulate_debt(130.0, years, 0.0, 0.03, 0.03), 130.0)
    pb = SC.stabilising_primary_balance(130.0, 0.04, 0.03)
    assert pb == pytest.approx(130 * 0.01 / 1.03)
    assert np.allclose(SC.simulate_debt(130.0, years, pb, 0.04, 0.03), 130.0)
    up, down = SC.simulate_debt(130.0, years, pb - 1, 0.04, 0.03), SC.simulate_debt(130.0, years, pb + 1, 0.04, 0.03)
    assert up.is_monotonic_increasing and down.is_monotonic_decreasing


def test_simulation_drift_and_rate_shift_raise_debt():
    years = range(2025, 2051)
    base = SC.simulate_debt(130.0, years, 1.0, 0.035, 0.03)
    assert (SC.simulate_debt(130.0, years, 1.0, 0.035, 0.03, drift=0.5) > base).all()
    assert (SC.simulate_debt(130.0, years, 1.0, 0.045, 0.03) > base).all()


@pytest.mark.skipif(not (PANEL.exists() and AGEING.exists()), reason="processed panel or Ageing Report not built")
def test_scenario_start_matches_the_implicit_rate():
    panel = D.load_panel()
    inp = SC.scenario_inputs(panel, D.load_ageing())
    assert inp["r0"] * 100 == pytest.approx(D.implicit_interest_rate(panel).loc[2024, "ITA"])
    assert 2.5 < inp["r0"] * 100 < 3.5  # 3.0% with the autumn 2026 data
    assert len(inp["r"]) == len(inp["g"]) == len(inp["drift"]) == len(inp["years"])


@pytest.mark.skipif(not PANEL.exists(), reason="processed panel not built")
def test_italy_decomposition_matches_findings():
    panel = D.load_panel()
    a, b = D.debt_decomposition(panel, "ITA", 2005, 2014), D.debt_decomposition(panel, "ITA", 2014, 2024)
    assert round(a["interest"]) == 42 and round(b["interest"]) == 37  # findings entry 3
    assert round(b["nominal growth"]) == -42
