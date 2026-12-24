"""Placebo ranking of the Rome distance gradients: the same correlations around 50 other provincial capitals.

A municipality-level shuffle ignores that neighbouring municipalities resemble each other, so it would make almost any distance
gradient look unusual. Measuring the same gradient around other centres keeps the real spatial clustering. The capitals are those of
the six cached Istat distance archives (Lazio, Lombardia with Trento and Bolzano, Piemonte, Emilia-Romagna, Toscana, Campania).
Their 150 km areas overlap, so the ranks are descriptive placebo p-values, not independent draws.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from cifresignificative.core.stats import bh, focus_rank
from cifresignificative.studies.italy_productivity.analysis.rome_lazio import (
    OUT_DIR,
    growth,
    load_access,
    municipal_panel,
    rank_association,
)
from cifresignificative.studies.italy_productivity.analysis.rome_lazio_timing import (
    REAL_PAYMENT_COLUMNS,
    annual_panel,
)

FOCUS = "Roma"
PEERS = ["Roma", "Milano", "Torino", "Bologna", "Firenze", "Napoli"]
LAZIO_CAPITALS = ["Frosinone", "Latina", "Rieti", "Viterbo"]
CAPITALS = {
    "Lazio": {"FR": ("Frosinone", "060038"), "LT": ("Latina", "059011"), "RI": ("Rieti", "057059"), "RM": ("Roma", "058091"), "VT": ("Viterbo", "056059")},
    "Lombardia": {
        "BG": ("Bergamo", "016024"), "BS": ("Brescia", "017029"), "CO": ("Como", "013075"), "CR": ("Cremona", "019036"), "LC": ("Lecco", "097042"),
        "LO": ("Lodi", "098031"), "MB": ("Monza", "108033"), "MI": ("Milano", "015146"), "MN": ("Mantova", "020030"), "PV": ("Pavia", "018110"),
        "SO": ("Sondrio", "014061"), "VA": ("Varese", "012133"), "BZ": ("Bolzano", "021008"), "TN": ("Trento", "022205"),
    },
    "Piemonte": {
        "AL": ("Alessandria", "006003"), "AT": ("Asti", "005005"), "BI": ("Biella", "096004"), "CN": ("Cuneo", "004078"), "NO": ("Novara", "003106"),
        "TO": ("Torino", "001272"), "VB": ("Verbania", "103072"), "VC": ("Vercelli", "002158"),
    },
    "Emilia": {
        "BO": ("Bologna", "037006"), "FC": ("Forlì", "040012"), "FE": ("Ferrara", "038008"), "MO": ("Modena", "036023"), "PC": ("Piacenza", "033032"),
        "PR": ("Parma", "034027"), "RA": ("Ravenna", "039014"), "RE": ("Reggio nell'Emilia", "035033"), "RN": ("Rimini", "099014"),
    },
    "Toscana": {
        "AR": ("Arezzo", "051002"), "FI": ("Firenze", "048017"), "GR": ("Grosseto", "053011"), "LI": ("Livorno", "049009"), "LU": ("Lucca", "046017"),
        "MS": ("Massa", "045010"), "PI": ("Pisa", "050026"), "PO": ("Prato", "100005"), "PT": ("Pistoia", "047014"), "SI": ("Siena", "052032"),
    },
    "Campania": {"AV": ("Avellino", "064008"), "BN": ("Benevento", "062008"), "CE": ("Caserta", "061022"), "NA": ("Napoli", "063049"), "SA": ("Salerno", "065116")},
}
CENTRES = {name: (archive, province, code) for archive, provinces in CAPITALS.items() for province, (name, code) in provinces.items()}
PAYMENTS = {"payments_single_all_pc": "payments_cumulative_all", "payments_single_central_pc": "payments_cumulative_central",
            "payments_single_regional_local_pc": "payments_cumulative_regional_local"}
COEFFICIENTS = {"raw": "spearman_rho", "within_region_size": "within_region_size_rho"}
WORKERS = 6


def _access(name: str) -> pd.DataFrame:
    return load_access(centres={name: CENTRES[name]})


def annual_measures(annual: pd.DataFrame) -> pd.DataFrame:
    """One row per municipality with a complete jobs history: jobs growth and real payments per resident by window."""
    balanced = annual.loc[annual.complete_jobs_history & annual.population_2019.gt(0)]
    jobs = balanced.pivot(index="comune_id", columns="year", values="persons_employed")
    out = pd.DataFrame({f"asia_jobs_{s}_{e}": 100 * (jobs[e] / jobs[s] - 1) for s, e in [(2012, 2019), (2019, 2024), (2023, 2024)]})
    for start, end in [(2014, 2019), (2020, 2024)]:
        totals = balanced.loc[balanced.year.between(start, end)].groupby("comune_id")[REAL_PAYMENT_COLUMNS].sum()
        out = out.join(totals.rename(columns=lambda c, w=f"{start}_{end}": f"dated_{c.removesuffix('_real_pc')}_{w}"))
    return out


def measures(panel: pd.DataFrame, business: pd.DataFrame, annual: pd.DataFrame) -> pd.DataFrame:
    """Municipality table with every outcome of the two Rome analyses, plus `region_id` and `population`."""
    out = panel.drop_duplicates("comune_id").set_index("comune_id")[["region_id", "population", *PAYMENTS]].rename(columns=PAYMENTS)
    for start, end in [(2017, 2019), (2019, 2023)]:
        g = growth(business, start, end).set_index("comune_id")
        out = out.join(g.rename(columns=lambda c, w=f"{start}_{end}": f"sbs_{c.removesuffix('_growth_pct')}_{w}"))
    return out.join(annual_measures(annual))


def gradients(access: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Distance correlation of every outcome around every centre, without the centre itself."""
    outcomes = table.columns.drop(["region_id", "population"])
    joined = access.loc[access.distance_band.ne("centre"), ["centre", "comune_id", "road_km"]].join(table, on="comune_id")
    return pd.DataFrame([{"centre": centre, "outcome": y, **rank_association(area, "road_km", y)}
                         for centre, area in joined.groupby("centre") for y in outcomes])


def placebo_table(slopes: pd.DataFrame, exclude: list[str] | None = None) -> pd.DataFrame:
    """Two-sided placebo p of the focus centre, (1 + others at least as steep) / (others + 1), with BH q-values by coefficient."""
    slopes = slopes.loc[~slopes.centre.isin(exclude or [])]
    tables = []
    for label, column in COEFFICIENTS.items():
        wide = slopes.pivot(index="outcome", columns="centre", values=column)
        records = []
        for outcome, row in wide.iterrows():
            others = row.drop(FOCUS).dropna()
            peers = focus_rank(row.abs(), FOCUS, PEERS)
            records.append({"outcome": outcome, "coefficient": label, "rome": row[FOCUS], "median_others": others.median(), "others": len(others),
                            "p_placebo": (1 + others.abs().ge(abs(row[FOCUS]) - 1e-12).sum()) / (len(others) + 1),
                            "steepness_rank_in_six_cities": peers["rank"]})
        tables.append(pd.DataFrame(records).assign(q_bh=lambda d: bh(d.p_placebo)))
    return pd.concat(tables, ignore_index=True)


def shuffled_discoveries(access: pd.DataFrame, table: pd.DataFrame, seed: int) -> dict:
    """Placebo results after giving each municipality the outcomes of a random other one (geography kept)."""
    outcomes = table.columns.drop(["region_id", "population"])
    order = np.random.default_rng(seed).permutation(len(table))
    shuffled = table.copy()
    shuffled[outcomes] = table[outcomes].to_numpy()[order]
    result = placebo_table(gradients(access, shuffled))
    return {"seed": seed, "p_below_05": result.p_placebo.lt(0.05).mean(), "bh_discoveries": int(result.q_bh.lt(0.05).sum())}


def build(out_dir: Path = OUT_DIR / "placebo", n_shuffles: int = 100) -> None:
    """Write the gradients of the 51 centres, the placebo tables and the shuffled calibration."""
    with ProcessPoolExecutor(WORKERS) as pool:
        access = pd.concat(pool.map(_access, CENTRES), ignore_index=True)
        panel, business, _, _ = municipal_panel(access)
        annual, *_ = annual_panel(set(access.comune_id))
        table = measures(panel, business, annual)
        slopes = gradients(access, table)
        n = n_shuffles
        shuffles = pd.DataFrame(pool.map(shuffled_discoveries, [access] * n, [table] * n, range(n)))
    out_dir.mkdir(parents=True, exist_ok=True)
    slopes.to_csv(out_dir / "gradients.csv", index=False)
    placebo_table(slopes).to_csv(out_dir / "placebo.csv", index=False)
    placebo_table(slopes, exclude=LAZIO_CAPITALS).to_csv(out_dir / "placebo_without_lazio_capitals.csv", index=False)
    shuffles.to_csv(out_dir / "shuffled_calibration.csv", index=False)


if __name__ == "__main__":
    build()
