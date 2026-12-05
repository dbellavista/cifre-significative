"""Ember yearly electricity data (global release, CC BY 4.0): generation and emissions intensity by country, 2000 onwards.

Used only for the electricity-trade partners outside the EU (Norway, Switzerland, the United Kingdom, the Western Balkans, Ukraine, Moldova, Belarus, Russia, Turkey), which the EEA indicator does not
cover. Ember's intensity is LIFE-CYCLE (g CO2e/kWh with IPCC life-cycle factors, so it includes upstream emissions and is not zero for hydro, wind, nuclear): it is higher than a direct
(combustion) intensity, much higher in relative terms for low-carbon systems (Sweden 2024: Ember 35, EEA 6). Never put it on one axis with the EEA series; here it is an upper bound for the
non-EU partners (`core.electricity_carbon` also reports the bound with those imports at zero). Ukraine has no value from 2023 (the last value is carried forward there, flagged).
Cite "Ember, Yearly electricity data".
"""
from pathlib import Path

import pandas as pd
import requests
import truststore

from cifresignificative.core.sources._common import record

truststore.inject_into_ssl()

URL = "https://files.ember-energy.org/public-downloads/generation/outputs/release_generation_yearly_global.csv"
RAW = Path("data/raw/ember/release_generation_yearly_global.csv")
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/124.0 Safari/537.36"}
# ISO3 -> Eurostat partner code for the partners that matter (Kosovo is XKX in Ember, XK in Eurostat)
PARTNERS = {"NOR": "NO", "CHE": "CH", "GBR": "UK", "BIH": "BA", "SRB": "RS", "MNE": "ME", "MKD": "MK", "ALB": "AL", "XKX": "XK", "UKR": "UA", "MDA": "MD", "BLR": "BY", "RUS": "RU",
            "TUR": "TR", "ISL": "IS", "LIE": "LI", "AND": "AD", "MAR": "MA", "DZA": "DZ", "TUN": "TN", "LBY": "LY", "EGY": "EG", "ISR": "IL", "GEO": "GE", "ARM": "AM", "AZE": "AZ"}


def fetch(force: bool = False) -> Path:
    if RAW.exists() and not force:
        return RAW
    resp = requests.get(URL, headers=UA, timeout=300)
    resp.raise_for_status()
    if not resp.text.startswith("Area,"):
        raise RuntimeError(f"Ember: not the expected CSV: {resp.text[:80]!r}")
    RAW.parent.mkdir(parents=True, exist_ok=True)
    RAW.write_bytes(resp.content)
    record("ember_yearly", source="ember-energy.org", dataset="release_generation_yearly_global", url=URL)
    return RAW


def load_intensity(path: Path = RAW) -> pd.DataFrame:
    """DataFrame[partner, iso3, year, gco2e_kwh_lca] (life-cycle intensity of total generation) for the partners in `PARTNERS`."""
    d = pd.read_csv(path, usecols=["ISO 3 code", "Year", "Area type", "Electricity source", "Emissions intensity (gCO2e/kWh)"])
    d = d[d["Area type"].eq("Country or economy") & d["Electricity source"].str.lower().eq("total generation") & d["ISO 3 code"].isin(PARTNERS)]
    out = d.rename(columns={"ISO 3 code": "iso3", "Year": "year", "Emissions intensity (gCO2e/kWh)": "gco2e_kwh_lca"}).dropna(subset=["gco2e_kwh_lca"])
    return out.assign(partner=out.iso3.map(PARTNERS))[["partner", "iso3", "year", "gco2e_kwh_lca"]].sort_values(["partner", "year"]).reset_index(drop=True)
