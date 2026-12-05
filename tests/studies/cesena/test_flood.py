"""Tests for May 2023 Romagna flood shock & resilience analysis (`studies.cesena.analysis.flood`)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cifresignificative.core.geo import ALL_COMUNI_IDS, CESENA, COMPRENSORIO_COMUNI_IDS
from cifresignificative.studies.cesena.analysis.data import load_flood_shock
from cifresignificative.studies.cesena.analysis.flood import (
    FLOOD_TIERS,
    _growth,
    _per_capita,
    build_flood_shock_panel,
    compare_flood_tiers,
)

needs_processed = pytest.mark.skipif(not Path("data/processed/cesena/demography.parquet").exists(), reason="cesena data not built")


def test_flood_tier_classification():
    assert FLOOD_TIERS["040007"] == "whole_territory"  # Cesena
    assert FLOOD_TIERS["040012"] == "whole_territory"  # Forlì
    assert FLOOD_TIERS["039010"] == "whole_territory"  # Faenza
    assert FLOOD_TIERS["039014"] == "whole_territory"  # Ravenna
    assert FLOOD_TIERS["037032"] == "part_territory" # Imola
    assert FLOOD_TIERS["037006"] == "part_territory" # Bologna
    assert FLOOD_TIERS["099014"] == "not_listed" # Rimini
    assert FLOOD_TIERS["035033"] == "not_listed" # Reggio Emilia
    assert FLOOD_TIERS["034027"] == "not_listed" # Parma
    assert FLOOD_TIERS["036023"] == "not_listed" # Modena
    assert FLOOD_TIERS["033032"] == "not_listed" # Piacenza
    assert FLOOD_TIERS["036005"] == "not_listed" # Carpi
    assert FLOOD_TIERS["038008"] == "not_listed" # Ferrara


@needs_processed
def test_build_flood_shock_panel_structure(tmp_path):
    df = build_flood_shock_panel(out_dir=tmp_path)
    assert len(df) == len(ALL_COMUNI_IDS)
    assert set(df["comune_id"]) == set(ALL_COMUNI_IDS)

    required_cols = [
        "comune_id",
        "comune_name",
        "flood_tier",
        "flood_tier_label",
        "is_cesena",
        "pop_2022",
        "pop_2025",
        "pop_growth_22_25_pct",
        "net_migr_rate_2022",
        "net_migr_rate_2023",
        "net_migr_rate_2024",
        "real_mean_income_2022",
        "real_mean_income_2023",
        "income_growth_22_23_pct",
        "taxpayer_growth_22_23_pct",
        "capitale_cassa_pc_2022",
        "capitale_cassa_pc_2024",
        "capitale_cassa_growth_22_24_pct",
        "employees_2022",
        "employees_2024",
        "emp_growth_22_24_pct",
        "local_units_2022",
        "local_units_2024",
        "units_growth_23_24_pct",
        "real_va_growth_22_23_pct",
    ]
    for col in required_cols:
        assert col in df.columns, f"Missing column {col}"

    ces = df[df["is_cesena"]].iloc[0]
    assert ces["comune_id"] == CESENA
    assert ces["flood_tier"] == "whole_territory"
    assert ces["emp_growth_22_24_pct"] > 5.0
    assert ces["capitale_cassa_growth_22_24_pct"] > 100.0


@needs_processed
def test_compare_flood_tiers():
    panel = load_flood_shock()
    tiers = compare_flood_tiers(panel)
    assert len(tiers) == 4
    assert set(tiers["flood_tier"]) == {
        "cesena_focal",
        "whole_territory",
        "part_territory",
        "not_listed",
    }

    # Group medians leave Cesena out: the whole-territory group is Forlì, Faenza and Ravenna
    whole = tiers[tiers["flood_tier"] == "whole_territory"].iloc[0]
    assert whole["n_municipalities"] == 3 and "Cesena" not in whole["municipalities"]
    others = panel[(panel["flood_tier"] == "whole_territory") & ~panel["is_cesena"]]
    assert whole["capitale_cassa_growth_22_24_pct_median"] == pytest.approx(others["capitale_cassa_growth_22_24_pct"].median())
    assert tiers.set_index("flood_tier").loc[["part_territory", "not_listed"], "n_municipalities"].tolist() == [2, 7]


def test_growth_guards_treat_nan_as_missing():
    """`if a and b` lets NaN through (NaN is truthy) and drops real zeros; the helpers must do the opposite."""
    assert np.isnan(_growth(np.nan, 5.0)) and np.isnan(_growth(5.0, np.nan)) and np.isnan(_growth(0.0, 5.0))
    assert _growth(4.0, 5.0) == pytest.approx(25.0) and _growth(5.0, 0.0) == pytest.approx(-100.0)
    assert _per_capita(0.0, 10.0) == 0.0 and np.isnan(_per_capita(1.0, np.nan)) and np.isnan(_per_capita(1.0, 0.0))


def test_compare_flood_tiers_excludes_cesena_synthetic():
    panel = pd.DataFrame({
        "comune_name": ["Cesena", "A", "B", "C", "D", "E", "F"], "is_cesena": [True] + [False] * 6,
        "flood_tier": ["whole_territory", "whole_territory", "whole_territory", "part_territory", "part_territory", "not_listed", "not_listed"],
    })
    metric_cols = [
        "income_growth_22_23_pct", "taxpayer_growth_22_23_pct", "capitale_cassa_pc_2022", "capitale_cassa_pc_2024", "capitale_cassa_growth_22_24_pct",
        "capitale_cassa_growth_base_24_pct", "emp_growth_22_24_pct", "emp_growth_x10_22_24_pct", "units_growth_23_24_pct", "real_va_growth_22_23_pct",
        "net_migr_rate_2023", "net_migr_rate_2024", "pop_growth_22_25_pct",
    ]
    for c in metric_cols:
        panel[c] = [1000.0, 1.0, 3.0, 5.0, 7.0, 9.0, 11.0]  # Cesena far above: it would move the whole-territory median if included
    t = compare_flood_tiers(panel).set_index("flood_tier")
    assert t.loc["whole_territory", "capitale_cassa_growth_22_24_pct_median"] == 2.0
    assert t.loc["cesena_focal", "capitale_cassa_growth_22_24_pct_median"] == 1000.0


@needs_processed
def test_build_flood_shock_panel_with_belt_comuni(tmp_path):
    df_belt = build_flood_shock_panel(out_dir=tmp_path, comuni_ids=COMPRENSORIO_COMUNI_IDS[:5])
    assert len(df_belt) == 5
    # Allegato 1 was checked only for the 13 benchmark municipalities
    for _, row in df_belt.iterrows():
        assert row["flood_tier"] == FLOOD_TIERS.get(row["comune_id"], "not_checked")
