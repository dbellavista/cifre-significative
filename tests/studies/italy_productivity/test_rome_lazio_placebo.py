import numpy as np
import pandas as pd
import pytest

from cifresignificative.studies.italy_productivity.analysis import rome_lazio
from cifresignificative.studies.italy_productivity.analysis import (
    rome_lazio_placebo as P,
)


def test_placebo_centres_include_the_six_cities_with_the_same_codes():
    assert len(P.CENTRES) == 51 and len({code for *_, code in P.CENTRES.values()}) == 51
    assert all(P.CENTRES[name] == spec for name, spec in rome_lazio.CENTRES.items())


def test_placebo_p_counts_steeper_slopes_on_both_sides():
    slopes = pd.DataFrame({"centre": ["Roma", "Milano", "Napoli", "Rieti"], "outcome": "jobs", "spearman_rho": [-0.2, 0.3, -0.1, -0.25],
                           "within_region_size_rho": [-0.4, 0.1, 0.1, 0.1]})
    result = P.placebo_table(slopes).set_index("coefficient")
    assert result.p_placebo.to_dict() == pytest.approx({"raw": 3 / 4, "within_region_size": 1 / 4})
    assert result.steepness_rank_in_six_cities.to_dict() == {"raw": 2, "within_region_size": 1}
    assert P.placebo_table(slopes, exclude=["Rieti"]).p_placebo.iloc[0] == pytest.approx(2 / 3)


def test_gradients_leave_out_the_centre_and_recover_a_planted_slope():
    n = 60
    ids = [f"{i:06d}" for i in range(n)]
    access = pd.DataFrame({"centre": "Roma", "comune_id": ids, "road_km": np.arange(n, dtype=float), "distance_band": ["centre"] + ["25–50"] * (n - 1)})
    table = pd.DataFrame({"region_id": "12", "population": 2000, "jobs": -np.arange(n, dtype=float)}, index=pd.Index(ids, name="comune_id"))
    row = P.gradients(access, table).iloc[0]
    assert row.n == n - 1 and row.spearman_rho == pytest.approx(-1) and row.within_region_size_rho == pytest.approx(-1)
