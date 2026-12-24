import numpy as np
import pandas as pd

from cifresignificative.studies.italy_productivity.analysis.rome_lazio_timing import (
    attach_payments,
    jobs_panel,
    municipal_payment_flows,
    project_sites,
    reconcile_projects,
    timing_associations,
)


def test_location_audit_respects_coarse_rows_and_duplicate_sites():
    locations = pd.DataFrame([
        ("p1", "058", "001", "C"), ("p1", "058", "001", "C"),
        ("p2", "058", "001", "C"), ("p2", "058", "001", "P"),
        ("p3", "058", "001", "C"), ("p3", "058", "002", "C"),
        ("p4", "058", "001", "R"),
    ], columns=["COD_LOCALE_PROGETTO", "COD_PROVINCIA", "COD_COMUNE", "OC_TERRITORIO_PROG"])
    sites = project_sites(locations, {"058001", "058002"}).set_index("project_id")
    assert sites.location_scope.to_dict() == {"p1": "single", "p2": "partial", "p3": "multiple", "p4": "unlocated"}
    assert sites.comune_id.dropna().to_dict() == {"p1": "058001"}


def test_project_totals_reconcile_before_using_calendar_year():
    projects = pd.DataFrame([
        ("ok", "058001", "03", 2, "central", 100.0),
        ("gap", "058001", "03", 2, "regional_local", 200.0),
        ("instrument", "058001", "08", 2, "central", 400.0),
        ("new_cycle", "058001", "03", 3, "regional_local", 50.0),
    ], columns=["project_id", "comune_id", "nature", "cycle", "programmer_tier", "snapshot_total_eur"])
    dates = pd.DataFrame([
        ("ok", 2020, 80.0), ("ok", 0, 20.0), ("gap", 2020, 90.0),
        ("instrument", 2020, 400.0), ("new_cycle", 2020, 50.0),
    ], columns=["project_id", "year", "payments_eur"])
    audit = reconcile_projects(projects, dates).set_index("project_id")
    assert audit.reconciled.to_dict() == {"ok": True, "gap": False, "instrument": True, "new_cycle": True}
    assert audit.undated_eur.sum() == 20.0
    flows = municipal_payment_flows(dates, audit.reset_index())
    assert flows.set_index("cycle").payments_eur.to_dict() == {2: 80.0, 3: 50.0}
    panel = pd.DataFrame({"comune_id": ["058001"], "year": [2020], "population_2019": [1]})
    attached = attach_payments(panel, flows)
    assert attached.total_payments_real_pc.item() == 80.0


def test_missing_job_year_breaks_both_adjacent_growth_rates():
    jobs = pd.DataFrame({"comune_id": ["058001"] * 3, "year": [2012, 2014, 2015], "persons_employed": [10, 12, 24]})
    baseline = pd.DataFrame({"comune_id": ["058001"], "population_2019": [20]})
    panel = jobs_panel(jobs, baseline, {"058001"}).set_index("year")
    assert pd.isna(panel.loc[2014, "jobs_growth_pct"])
    assert panel.loc[2015, "jobs_growth_pct"] == 100
    assert not panel.complete_jobs_history.any()


def test_lead_associations_recover_planted_next_year_signal():
    rng = np.random.default_rng(42)
    n, years = 200, list(range(2012, 2025))
    spending = rng.normal(size=(n, len(years)))
    growth = np.column_stack([rng.normal(size=n), spending[:, :-1]])
    panel = pd.DataFrame({
        "centre": "Roma", "region_id": "12", "distance_band": "25–50",
        "comune_id": np.repeat(np.arange(n).astype(str), len(years)), "year": np.tile(years, n),
        "population_2019": 1000, "complete_jobs_history": True, "large_jobs_jump": False,
        "jobs_growth_pct": growth.ravel(), "central_payments_real_pc": spending.ravel(),
        "total_payments_real_pc": spending.ravel(), "regional_local_payments_real_pc": rng.normal(size=spending.size),
    })
    results = timing_associations(panel).query("centre == 'Roma' & sample == 'balanced'")
    rho = results.set_index(["payments", "jobs_growth"]).rank_correlation_within_place_year
    assert rho.loc["central_payments_real_pc", "subsequent_growth"] > .99
    # Short-panel demeaning can induce some covariance between shifted copies of the same signal.
    assert abs(rho.loc["central_payments_real_pc", "previous_growth"]) < .2
    assert abs(rho.loc["regional_local_payments_real_pc", "subsequent_growth"]) < .1
