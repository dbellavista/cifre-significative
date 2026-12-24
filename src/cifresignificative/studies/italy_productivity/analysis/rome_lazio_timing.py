"""Calendar-year cohesion payments and municipal ASIA jobs in the Rome and peer catchments."""
from pathlib import Path

import pandas as pd

from cifresignificative.core.deflators import deflate
from cifresignificative.core.geo import from_prov_comune
from cifresignificative.core.sources.istat_asia import load_municipal_totals
from cifresignificative.core.sources.istat_demo_bulk import load_population
from cifresignificative.core.sources.opencoesione import dated_project_payments
from cifresignificative.studies.italy_productivity.analysis.rome_lazio import (
    DISTANCE_DIR,
    OUT_DIR,
    programmer_tier,
)

VINTAGE = "20260831"
ASIA_FILE = "asia_employment_2012_2024.csv"
TIERS = {"central": "central_payments_eur", "regional_local": "regional_local_payments_eur"}
MAIN_CYCLES = (1, 2)  # 2007–2013 and 2014–2020
REAL_PAYMENT_COLUMNS = ["total_payments_real_pc", "central_payments_real_pc", "regional_local_payments_real_pc"]


def project_sites(locations: pd.DataFrame, known_ids: set[str]) -> pd.DataFrame:
    """Classify single, multiple or incomplete municipal coverage at national scale."""
    key = "COD_LOCALE_PROGETTO"
    codes = from_prov_comune(locations.COD_PROVINCIA, locations.COD_COMUNE)
    sites = locations[[key]].assign(
        comune_id=codes.where(locations.OC_TERRITORIO_PROG.eq("C") & codes.isin(known_ids))
    )
    coverage = sites.groupby(key, sort=False).comune_id.agg(["nunique", "size", "count", "first"])
    coverage["location_scope"] = (
        coverage["nunique"].map({0: "unlocated", 1: "single"}).fillna("multiple")
        .mask(coverage["count"].between(1, coverage["size"] - 1), "partial")
    )
    coverage["comune_id"] = coverage["first"].where(coverage.location_scope.eq("single"))
    return coverage[["comune_id", "location_scope"]].rename_axis("project_id").reset_index()


def reconcile_projects(projects: pd.DataFrame, dates: pd.DataFrame) -> pd.DataFrame:
    """Identify projects whose signed movements reproduce the same-vintage snapshot to a cent."""
    total = dates.groupby("project_id").payments_eur.sum()
    undated = dates.loc[dates.year.eq(0)].groupby("project_id").payments_eur.sum()
    audited = projects.assign(
        ledger_total_eur=projects.project_id.map(total).fillna(0.0),
        undated_eur=projects.project_id.map(undated).fillna(0.0),
    )
    audited["difference_eur"] = audited.ledger_total_eur - audited.snapshot_total_eur
    audited["reconciled"] = audited.difference_eur.abs().lt(0.011)
    return audited


def municipal_payment_flows(dates: pd.DataFrame, projects: pd.DataFrame) -> pd.DataFrame:
    """Sum dated single-site project payments, including reconciliation gaps in the audit only."""
    included = projects.loc[projects.reconciled & projects.nature.ne("08"), ["project_id", "comune_id", "cycle", "programmer_tier"]]
    dated = dates.loc[dates.year.gt(0)].merge(included, on="project_id", validate="m:1")
    return dated.groupby(["comune_id", "year", "cycle", "programmer_tier"], as_index=False).payments_eur.sum()


def jobs_panel(jobs: pd.DataFrame, baseline: pd.DataFrame, ids: set[str]) -> pd.DataFrame:
    """Keep annual gaps explicit and calculate year-over-year changes within each code."""
    grid = pd.MultiIndex.from_product([sorted(ids), range(2012, 2025)], names=["comune_id", "year"])
    panel = jobs.set_index(["comune_id", "year"]).reindex(grid).reset_index().merge(baseline, on="comune_id", how="left", validate="m:1")
    by_municipality = panel.groupby("comune_id").persons_employed
    prior = by_municipality.shift()
    panel["jobs_growth_pct"] = (100 * (panel.persons_employed / prior - 1)).where(prior.gt(0) & panel.persons_employed.gt(0))
    panel["complete_jobs_history"] = by_municipality.transform("min").gt(0) & by_municipality.transform("count").eq(13)
    panel["large_jobs_jump"] = panel.jobs_growth_pct.abs().gt(50).groupby(panel.comune_id).transform("any")
    return panel


def attach_payments(panel: pd.DataFrame, flows: pd.DataFrame) -> pd.DataFrame:
    """Join dated payments for the two main cycles per 2019 resident in 2020 euros."""
    main = flows.loc[flows.cycle.isin(MAIN_CYCLES)]
    by_place = main.groupby(["comune_id", "year"]).payments_eur.sum().rename("total_payments_eur")
    tier = main.loc[main.programmer_tier.isin(TIERS)].pivot_table(
        index=["comune_id", "year"], columns="programmer_tier", values="payments_eur", aggfunc="sum",
    )
    tier = tier.reindex(columns=list(TIERS)).rename(columns=TIERS)
    amounts = by_place.to_frame().join(tier).reset_index()
    out = panel.merge(amounts, on=["comune_id", "year"], how="left", validate="1:1")
    for col in ["total_payments_eur", *TIERS.values()]:
        out[col] = out[col].fillna(0.0)
        out[col.removesuffix("_eur") + "_real_pc"] = deflate(out[col], out.year) / out.population_2019.where(out.population_2019.gt(0))
    return out


def _city_groups(panel: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    outskirts = panel.loc[panel.distance_band.ne("centre")]
    return list(outskirts.groupby("centre")) + [
        ("Roma (Lazio only)", outskirts.loc[outskirts.centre.eq("Roma") & outskirts.region_id.eq("12")])
    ]


def distance_growth(access_panel: pd.DataFrame) -> pd.DataFrame:
    """Compare distance–jobs rank coefficients on an identical balanced cohort across windows."""
    records = []
    balanced = access_panel.loc[access_panel.complete_jobs_history]
    for centre, area in _city_groups(balanced):
        wide = area.pivot(index="comune_id", columns="year", values="persons_employed")
        geography = area.drop_duplicates("comune_id").set_index("comune_id")
        for start, end in [(2012, 2019), (2019, 2024), (2023, 2024)]:
            percent = 100 * (wide[end] / wide[start] - 1)
            for sample, selected in [("balanced", geography), ("without_large_jobs_jumps", geography.loc[~geography.large_jobs_jump])]:
                rho = selected.road_km.corr(percent.reindex(selected.index), method="spearman")
                records.append({"centre": centre, "start": start, "end": end, "sample": sample,
                                "n": len(selected), "spearman_rho": rho})
    return pd.DataFrame(records)


def timing_associations(access_panel: pd.DataFrame) -> pd.DataFrame:
    """Compare past, same-year and subsequent jobs growth against the same payment years."""
    data = access_panel.loc[access_panel.complete_jobs_history & access_panel.population_2019.gt(0)].copy()
    data = data.sort_values(["centre", "comune_id", "year"])
    groups = data.groupby(["centre", "comune_id"]).jobs_growth_pct
    data["previous_growth"] = groups.shift(1)
    data["subsequent_growth"] = groups.shift(-1)
    data = data.loc[data.year.between(2014, 2023)].rename(columns={"jobs_growth_pct": "same_year_growth"})
    outcomes = ["previous_growth", "same_year_growth", "subsequent_growth"]
    records = []
    for centre, area in _city_groups(data):
        for sample, selected in [("balanced", area), ("without_large_jobs_jumps", area.loc[~area.large_jobs_jump])]:
            ranked = selected.groupby("year")[REAL_PAYMENT_COLUMNS + outcomes].rank(pct=True)
            within_place = ranked - ranked.groupby(selected.comune_id).transform("mean")
            within_place_year = within_place - within_place.groupby(selected.year).transform("mean")
            for x in REAL_PAYMENT_COLUMNS:
                for y in outcomes:
                    records.append({"centre": centre, "sample": sample, "payments": x, "jobs_growth": y,
                                    "municipalities": selected.comune_id.nunique(), "observations": len(selected),
                                    "rank_correlation_within_place_year": within_place_year[x].corr(within_place_year[y])})
    return pd.DataFrame(records)


def distance_payments(access_panel: pd.DataFrame) -> pd.DataFrame:
    """Compare distance–payment rank coefficients before and after the pandemic."""
    records = []
    balanced = access_panel.loc[access_panel.complete_jobs_history & access_panel.population_2019.gt(0)]
    for centre, area in _city_groups(balanced):
        geography = area.drop_duplicates("comune_id").set_index("comune_id").road_km
        for start, end in [(2014, 2019), (2020, 2024)]:
            totals = area.loc[area.year.between(start, end)].groupby("comune_id")[REAL_PAYMENT_COLUMNS].sum()
            for measure in REAL_PAYMENT_COLUMNS:
                records.append({"centre": centre, "start": start, "end": end, "payments": measure, "n": len(totals),
                                "spearman_rho": geography.corr(totals[measure], method="spearman")})
    return pd.DataFrame(records)


def annual_panel(ids: set[str], raw_dir: Path = DISTANCE_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (jobs and payments by year, payment flows, project reconciliation, national geography audit) for the municipalities `ids`."""
    jobs = load_municipal_totals(raw_dir / ASIA_FILE)
    pop = load_population()
    known_ids = set(jobs.comune_id) | set(pop.istat_code) | ids
    baseline = pop.loc[pop.basis.eq("census") & pop.year.eq(2019), ["istat_code", "population"]].rename(
        columns={"istat_code": "comune_id", "population": "population_2019"}
    )
    locations = pd.read_parquet(raw_dir / f"localizzazioni_{VINTAGE}.parquet",
                                columns=["COD_LOCALE_PROGETTO", "COD_PROVINCIA", "COD_COMUNE", "OC_TERRITORIO_PROG"])
    sites = project_sites(locations, known_ids)
    projects = pd.read_parquet(raw_dir / f"progetti_esteso_{VINTAGE}.parquet", columns=[
        "COD_LOCALE_PROGETTO", "CUP_COD_NATURA", "OC_COD_CICLO", "TOT_PAGAMENTI",
        "OC_DESCR_FORMA_GIU_PROGRAMMATORE", "OC_CODICE_PROGRAMMA", "OC_MACROAREA_PROGRAMMA", "OC_TEMA_SINTETICO",
    ]).rename(columns={
        "COD_LOCALE_PROGETTO": "project_id", "CUP_COD_NATURA": "nature", "OC_COD_CICLO": "cycle", "TOT_PAGAMENTI": "snapshot_total_eur",
    })
    projects["programmer_tier"] = programmer_tier(projects.OC_DESCR_FORMA_GIU_PROGRAMMATORE)
    projects = projects.merge(sites, on="project_id", how="left", validate="1:1")
    projects["location_scope"] = projects.location_scope.fillna("unlocated")
    grouped = projects.groupby(["cycle", "programmer_tier", "location_scope"])
    geography_audit = grouped.snapshot_total_eur.agg(["sum", "size"]).reset_index()
    selected = projects.loc[projects.comune_id.isin(ids)]
    dates = dated_project_payments(raw_dir / f"pagamenti_{VINTAGE}.zip", set(selected.project_id))
    if dates.year.max() > int(VINTAGE[:4]):
        raise ValueError("Payment year lies beyond the OpenCoesione snapshot")
    audited = reconcile_projects(selected, dates)
    flows = municipal_payment_flows(dates, audited)
    return attach_payments(jobs_panel(jobs, baseline, ids), flows), flows, audited, geography_audit


def build(raw_dir: Path = DISTANCE_DIR, base_dir: Path = OUT_DIR) -> None:
    """Build the annual extension using the distance geography from the initial pilot."""
    access = pd.read_parquet(base_dir / "municipalities_2019_2023.parquet", columns=["comune_id", "centre", "road_km", "region_id", "distance_band"])
    panel, flows, audited, geography_audit = annual_panel(set(access.comune_id), raw_dir)
    by_city = access.merge(panel, on="comune_id", validate="m:m")
    outputs = base_dir / "annual"
    outputs.mkdir(parents=True, exist_ok=True)
    for name, table in {"asia_jobs_and_payments": panel, "municipal_payment_flows": flows, "project_payment_audit": audited}.items():
        table.to_parquet(outputs / f"{name}.parquet", index=False)
    geography_audit.to_csv(outputs / "national_geography_audit.csv", index=False)
    distance_growth(by_city).to_csv(outputs / "distance_growth.csv", index=False)
    distance_payments(by_city).to_csv(outputs / "distance_payments.csv", index=False)
    timing_associations(by_city).to_csv(outputs / "timing_associations.csv", index=False)


if __name__ == "__main__":
    build()
