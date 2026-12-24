"""Descriptive municipal comparisons of employment, productivity and cohesion spending."""
import warnings
import zipfile
from pathlib import Path

import pandas as pd

from cifresignificative.core.clean import jsonstat
from cifresignificative.core.deflators import deflate
from cifresignificative.core.geo import from_prov_comune
from cifresignificative.core.sources.istat_demo_bulk import load_population
from cifresignificative.core.sources.istat_frame_sbs import RAW_DIR as SBS_DIR
from cifresignificative.core.sources.istat_frame_sbs import (
    SOURCES,
    parse_annual_workbook,
)
from cifresignificative.core.sources.opencoesione import FUNDS, RAW_DIR, _read

DISTANCE_DIR = Path("data/raw/rome_lazio")
OUT_DIR = Path("data/processed/italy_productivity/rome_lazio")
CENTRES = {
    "Roma": ("Lazio", "RM", "058091"),
    "Milano": ("Lombardia", "MI", "015146"),
    "Torino": ("Piemonte", "TO", "001272"),
    "Bologna": ("Emilia", "BO", "037006"),
    "Firenze": ("Toscana", "FI", "048017"),
    "Napoli": ("Campania", "NA", "063049"),
}
CENTRAL = {"Ministero", "Presidenza del consiglio", "Agenzia dello Stato"}
REGIONAL_LOCAL = {"Regione", "Comune", "Provincia", "Città metropolitana", "Unione di comuni"}
FINANCE = {"OC_FINANZ_TOT_PUB_NETTO": "financing_eur", "TOT_PAGAMENTI": "payments_eur"}
BANDS = ["centre", "0–25", "25–50", "50–100", "100–150"]
POPULATION_BINS = [0, 1000, 3000, 10_000, 30_000, float("inf")]
LAZIO_PROVINCES = ("056", "057", "058", "059", "060")


def load_access(distance_dir: Path = DISTANCE_DIR, centres: dict[str, tuple[str, str, str]] = CENTRES) -> pd.DataFrame:
    """Road kilometres of Istat's fastest route outward from each centre (`name: (archive, province, municipality code)`)."""
    tables = []
    cols = ["OR_PROCOM", "OR_REG", "DEST_PROCOM", "DEST_REG", "KM_TOT"]
    for centre, (archive, province, code) in centres.items():
        with zipfile.ZipFile(distance_dir / f"{archive}.zip") as z:
            member = next(name for name in z.namelist() if name.upper().endswith(f"_{province}.CSV"))
            with z.open(member) as f:
                chunks = pd.read_csv(f, sep=";", usecols=cols, dtype=str, chunksize=200_000)
                rows = pd.concat([chunk.loc[chunk.OR_PROCOM.str.zfill(6).eq(code)] for chunk in chunks])
        if rows.empty:
            raise ValueError(f"No distances from {centre} in {archive}.zip")
        region = rows.OR_REG.str.zfill(2).unique().item()
        rows["road_km"] = pd.to_numeric(rows.KM_TOT.str.replace(",", "."), errors="coerce")
        rows["comune_id"] = rows.DEST_PROCOM.str.zfill(6)
        rows["region_id"] = rows.DEST_REG.str.zfill(2)
        rows = rows.loc[rows.road_km.between(0, 150) & rows.comune_id.ne(code)]
        core = pd.DataFrame({"comune_id": [code], "region_id": [region], "road_km": [0.0]})
        area = pd.concat([core, rows[["comune_id", "region_id", "road_km"]]], ignore_index=True)
        if area.comune_id.duplicated().any():
            raise ValueError(f"Duplicate municipality distance from {centre}")
        area["centre"] = centre
        area["distance_band"] = pd.cut(area.road_km, [-1, 0, 25, 50, 100, 150], labels=BANDS)
        tables.append(area)
    return pd.concat(tables, ignore_index=True)


def load_business(comune_ids: set[str], raw_dir: Path = SBS_DIR) -> pd.DataFrame:
    """Keep annual published totals and sectors, with a national consumer-price adjustment."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Cannot parse header or footer.*", module=r"openpyxl\.worksheet\.header_footer")
        records = [
            row for year, (suffix, *_) in SOURCES.items()
            for row in parse_annual_workbook(year, raw_dir / f"frame_sbs_{year}.{suffix}", comune_ids)
        ]
    business = pd.DataFrame(records)
    if business.duplicated(["comune_id", "year", "macro_sector"]).any():
        raise ValueError("Frame SBS contains repeated municipality-years by sector")
    business["va_per_addetto_real_eur"] = deflate(business.va_per_addetto_eur, business.year)
    return business


def programmer_tier(legal_form: pd.Series) -> pd.Series:
    """Use the recorded programmer's legal form as a proxy for the tier of programme design.

    The source writes a no-break space and a space after an accented final letter ("Città\\xa0 metropolitana"): `split` collapses both."""
    forms = legal_form.fillna("").str.split(":::").map(lambda values: {" ".join(value.split()) for value in values})
    return forms.map(lambda values: (
        "mixed" if values & CENTRAL and values & REGIONAL_LOCAL
        else "central" if values <= CENTRAL
        else "regional_local" if values <= REGIONAL_LOCAL
        else "unknown"
    ))


def load_projects(comune_ids: set[str], known_ids: set[str], raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retain precise project sites and audit nationwide localisation coverage by fund."""
    key = "COD_LOCALE_PROGETTO"
    locations = _read(raw_dir / "localizzazioni.zip", [key, "COD_PROVINCIA", "COD_COMUNE"])
    codes = from_prov_comune(locations.COD_PROVINCIA, locations.COD_COMUNE)
    locations["comune_id"] = codes.where(codes.isin(known_ids))
    location_counts = locations.groupby(key).comune_id.agg(["nunique", "size", "count"])
    mixed = location_counts["count"].lt(location_counts["size"])
    location_counts["location_scope"] = (
        location_counts["nunique"].map({0: "unlocated", 1: "single"}).fillna("multiple")
        .mask(mixed & location_counts["count"].gt(0), "partial")
    )
    site = locations.loc[locations.comune_id.isin(comune_ids), [key, "comune_id"]].drop_duplicates()
    columns = [key, "OC_DESCR_FORMA_GIU_PROGRAMMATORE", "OC_DESCRIZIONE_PROGRAMMA", "OC_TEMA_SINTETICO", *FINANCE]
    frames, audits = [], []
    for fund in FUNDS:
        projects = _read(raw_dir / f"progetti_esteso_{fund}_2014-2020.zip", columns)
        if projects[key].isna().any() or projects[key].duplicated().any():
            raise ValueError(f"Project keys are missing or repeated in {fund}")
        projects = projects.merge(location_counts[["nunique", "location_scope"]], on=key, how="left", validate="1:1")
        projects["location_scope"] = projects.location_scope.fillna("unlocated")
        projects = projects.rename(columns=FINANCE).assign(fund=fund)
        for column in FINANCE.values():
            projects[column] = pd.to_numeric(projects[column].str.replace(",", "."), errors="raise")
        projects["programmer_tier"] = programmer_tier(projects.OC_DESCR_FORMA_GIU_PROGRAMMATORE)
        group = projects.groupby(["fund", "location_scope", "programmer_tier"], observed=True)
        audit = group[list(FINANCE.values())].sum(min_count=1).assign(
            projects=group.size(), projects_with_payments=group.payments_eur.count()
        )
        audits.append(audit.reset_index())
        local = projects.merge(site, on=key, validate="1:m")
        frames.append(local.rename(columns={key: "project_id", "nunique": "municipalities"}))
    located = pd.concat(frames, ignore_index=True)
    if located.duplicated(["project_id", "comune_id"]).any():
        raise ValueError("A local project appears in multiple fund files")
    return located, pd.concat(audits, ignore_index=True)


def spending_per_municipality(projects: pd.DataFrame, indexed_municipalities: pd.Index) -> pd.DataFrame:
    """Keep strict single-site payments as primary and equal allocation as sensitivity."""
    series = []
    for label, scope in [("single", ["single"]), ("equal_share", ["single", "multiple"])]:
        local = projects.loc[projects.location_scope.isin(scope)].copy()
        local["payments_eur"] /= local.municipalities
        groups = [("all", local), ("central", local.loc[local.programmer_tier.eq("central")]),
                  ("regional_local", local.loc[local.programmer_tier.eq("regional_local")])]
        for tier, subset in groups:
            totals = subset.groupby("comune_id").payments_eur.sum(min_count=1)
            series.append(totals.reindex(indexed_municipalities, fill_value=0).rename(f"payments_{label}_{tier}_eur"))
    return pd.concat(series, axis=1).reset_index()


def growth(business: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    """Cumulative percent changes where both endpoint levels are positive."""
    columns = ["addetti", "va_per_addetto_real_eur"]
    total = business.loc[business.macro_sector.eq("totale"), ["comune_id", "year", *columns]]
    wide = total.set_index(["comune_id", "year"])[columns].unstack("year")
    first = wide.xs(start, axis=1, level="year")
    last = wide.xs(end, axis=1, level="year")
    result = (100 * (last / first - 1)).where(first.gt(0) & last.gt(0))
    return result.rename(columns={"addetti": "jobs_growth_pct", "va_per_addetto_real_eur": "productivity_growth_pct"}).reset_index()


def summarize_lazio_jobs(business: pd.DataFrame) -> pd.DataFrame:
    """Matched 2019–2023 jobs totals for all Lazio municipalities, including those outside the road sample."""
    data = business.loc[business.macro_sector.eq("totale") & business.comune_id.str.startswith(LAZIO_PROVINCES)]
    wide = data.pivot(index="comune_id", columns="year", values="addetti")[[2019, 2023]]
    rome = wide.index == CENTRES["Roma"][2]
    metro = wide.index.str.startswith("058")
    areas = {
        "Lazio": wide, "Lazio outside Roma Capitale": wide.loc[~rome],
        "Metropolitan City of Rome": wide.loc[metro], "Metropolitan City excluding Roma Capitale": wide.loc[metro & ~rome],
        "Roma Capitale": wide.loc[rome],
    }
    records = []
    for label, area in areas.items():
        matched = area.dropna()
        start, end = matched.sum(min_count=1)
        records.append({"area": label, "municipalities": len(area), "matched": len(matched),
                        "jobs_2019": start, "jobs_2023": end, "jobs_growth_pct": 100 * (end / start - 1)})
    return pd.DataFrame(records)


def summarize(panel: pd.DataFrame) -> pd.DataFrame:
    """Median municipal outcomes and coverage by benchmark city and distance band."""
    measures = ["jobs_growth_pct", "productivity_growth_pct", "payments_single_all_pc", "payments_single_central_pc",
                "payments_single_regional_local_pc", "payments_equal_share_all_pc"]
    grouped = panel.groupby(["centre", "distance_band"], observed=True)
    sizes = pd.Series(grouped.size(), name="municipalities")
    return pd.concat([sizes, grouped[measures].count().add_suffix("_n"), grouped[measures].median()], axis=1).reset_index()


def rank_association(data: pd.DataFrame, x: str, y: str) -> dict:
    """Spearman correlation of two columns, raw and on ranks demeaned within region and population band (`region_id`, `population`)."""
    data = data[[x, y, "region_id", "population"]].dropna(subset=[x, y])
    rho = data[x].corr(data[y], method="spearman") if data[[x, y]].nunique().min() > 1 else float("nan")
    stratified = data.dropna(subset=["population", "region_id"])
    size = pd.cut(stratified.population, POPULATION_BINS)
    ranks = stratified[[x, y]].rank()
    strata = ranks.groupby([stratified.region_id, size], observed=True)
    comparable = strata[x].transform("size").gt(1)
    residuals = (ranks - strata.transform("mean")).loc[comparable]
    conditional_rho = residuals[x].corr(residuals[y]) if residuals.nunique().min() > 1 else float("nan")
    return {"n": len(data), "spearman_rho": rho, "within_region_size_n": len(residuals), "within_region_size_rho": conditional_rho}


def describe_associations(panel: pd.DataFrame) -> pd.DataFrame:
    """Rank correlations outside central municipalities, with a region and size sensitivity."""
    jobs = "jobs_growth_pct"
    productivity = "productivity_growth_pct"
    spending = "payments_single_all_pc"
    pairs = [("road_km", jobs), ("road_km", productivity), ("road_km", spending),
             ("road_km", "payments_single_central_pc"), ("road_km", "payments_single_regional_local_pc"),
             ("road_km", "payments_equal_share_all_pc"), (spending, jobs), (spending, productivity)]
    outskirts = panel.loc[panel.distance_band.ne("centre")]
    groups = list(outskirts.groupby("centre")) + [("Roma (Lazio only)", outskirts.loc[outskirts.centre.eq("Roma") & outskirts.region_id.eq("12")])]
    return pd.DataFrame([{"centre": label, "x": x, "y": y, **rank_association(group, x, y)} for label, group in groups for x, y in pairs])


def regional_context() -> pd.DataFrame:
    """CPT regional capital spending per resident by tier and real GDP indices."""
    account = pd.read_parquet("data/processed/italy_cpt_spending.parquet").query("account == 'capital'")
    sums = account.groupby(["geo", "year", "level"], as_index=False).value.sum(min_count=1).rename(columns={"value": "capital_meur"})
    regional = pd.read_parquet("data/processed/regional_nuts2021.parquet")
    regional = regional.loc[regional.country.eq("IT") & regional.indicator.isin(["nuts2_population", "nuts2_employment_rate_20_64"])]
    regional = regional.pivot(index=["geo", "year"], columns="indicator", values="value").reset_index()
    gdp = jsonstat.parse(DISTANCE_DIR / "regional_gdp.json", keep=("unit",))
    gdp = gdp.loc[gdp.unit.eq("I20"), ["geo", "year", "value", "flag"]].rename(
        columns={"value": "real_gdp_index_2020", "flag": "real_gdp_flag"}
    )
    regional = regional.merge(gdp, on=["geo", "year"], how="left", validate="1:1")
    population_2020 = regional.loc[regional.year.eq(2020)].set_index("geo").nuts2_population
    regional["real_gdp_per_resident_index_2020"] = regional.real_gdp_index_2020 * regional.geo.map(population_2020) / regional.nuts2_population
    joined = sums.merge(regional, on=["geo", "year"], how="left", validate="m:1")
    joined["capital_eur_per_resident"] = 1_000_000 * joined.capital_meur / joined.nuts2_population
    return joined


def municipal_panel(access: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (panel with payments per resident, business, projects, national localisation audit) for the municipalities of `access`."""
    ids = set(access.comune_id)
    population = load_population()
    baseline = population.loc[population.basis.eq("census") & population.year.eq(2019), ["istat_code", "population"]]
    known_ids = set(population.istat_code) | ids
    lazio_ids = set(baseline.loc[baseline.istat_code.str.startswith(LAZIO_PROVINCES), "istat_code"])
    business = load_business(ids | lazio_ids)
    projects, audit = load_projects(ids, known_ids)
    payments = spending_per_municipality(projects, pd.Index(sorted(ids), name="comune_id"))
    panel = access.merge(baseline.rename(columns={"istat_code": "comune_id"}), on="comune_id", how="left", validate="m:1")
    panel = panel.merge(payments, on="comune_id", validate="m:1")
    for col in payments.columns.drop("comune_id"):
        panel[col.removesuffix("_eur") + "_pc"] = panel[col] / panel.population.where(panel.population.gt(0))
    return panel, business, projects, audit


def build(out_dir: Path = OUT_DIR) -> None:
    """Build the municipal panels and write coverage and distance-band summaries."""
    panel, business, projects, audit = municipal_panel(load_access())
    panel_1923 = panel.merge(growth(business, 2019, 2023), on="comune_id", how="left", validate="m:1")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in {"business": business, "projects": projects, "municipalities_2019_2023": panel_1923}.items():
        frame.to_parquet(out_dir / f"{name}.parquet", index=False)
    audit.to_csv(out_dir / "project_localisation_audit.csv", index=False)
    summarize_lazio_jobs(business).to_csv(out_dir / "lazio_jobs_2019_2023.csv", index=False)
    regional_context().to_csv(out_dir / "regional_cpt_context.csv", index=False)
    for start, end in [(2017, 2019), (2019, 2023)]:
        data = panel.merge(growth(business, start, end), on="comune_id", how="left", validate="m:1")
        summarize(data).to_csv(out_dir / f"distance_bands_{start}_{end}.csv", index=False)
        describe_associations(data).to_csv(out_dir / f"associations_{start}_{end}.csv", index=False)


if __name__ == "__main__":
    build()
