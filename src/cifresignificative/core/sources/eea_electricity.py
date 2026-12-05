"""EEA indicator "Greenhouse gas emission intensity of electricity generation" (ENER 038), country level, EU27, 1990 onwards.

Production-based and direct: CO2e emissions of public electricity production (the electricity share of public electricity and heat production, from the national inventories reported to the UNFCCC and the EU)
divided by gross electricity production (Eurostat energy balances), g CO2e/kWh. Imports are not counted. The last year is an EEA early estimate (proxy inventory), revised at the next edition: 2025 in the
edition of November 2026. The figure's data are read from the JSON of the website's visualisation (the Plone `++api++` route), the only machine-readable copy published; country names are mapped to
Eurostat geo codes and the EU-27 row is kept as `EU27_2020`. Values are whole numbers as published.
"""
import json
from pathlib import Path

import pandas as pd
import requests
import truststore

from cifresignificative.core.countries import EU27
from cifresignificative.core.sources._common import record

truststore.inject_into_ssl()

PAGE = "https://www.eea.europa.eu/en/analysis/indicators/greenhouse-gas-emission-intensity-of-1"
URL = "https://www.eea.europa.eu/++api++/en/analysis/indicators/greenhouse-gas-emission-intensity-of-1/greenhouse-gas-emission-intensity-of-electricity-generation"
RAW = Path("data/raw/eea/ghg_intensity_electricity_country.json")
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/124.0 Safari/537.36"}
NAMES = {"Austria": "AT", "Belgium": "BE", "Bulgaria": "BG", "Croatia": "HR", "Cyprus": "CY", "Czech Republic": "CZ", "Czechia": "CZ", "Denmark": "DK", "Estonia": "EE", "Finland": "FI",
         "France": "FR", "Germany": "DE", "Greece": "EL", "Hungary": "HU", "Ireland": "IE", "Italy": "IT", "Latvia": "LV", "Lithuania": "LT", "Luxembourg": "LU", "Malta": "MT",
         "Netherlands": "NL", "Poland": "PL", "Portugal": "PT", "Romania": "RO", "Slovakia": "SK", "Slovenia": "SI", "Spain": "ES", "Sweden": "SE", "EU-27": "EU27_2020"}


def fetch(force: bool = False) -> Path:
    if RAW.exists() and not force:
        return RAW
    resp = requests.get(URL, headers=UA, timeout=120)
    resp.raise_for_status()
    js = resp.json()
    if "Countries" not in js.get("visualization", {}).get("dataSources", {}):
        raise RuntimeError(f"EEA intensity: no country table in {URL}")
    RAW.parent.mkdir(parents=True, exist_ok=True)
    RAW.write_bytes(resp.content)
    record("eea_ghg_intensity_electricity", source="eea.europa.eu", dataset="ENER 038 country level", url=PAGE, source_updated=js.get("modified"))
    return RAW


def load(path: Path = RAW) -> pd.DataFrame:
    """DataFrame[geo, year, gco2e_kwh, last_year] for the EU27 members and `EU27_2020`; `last_year` marks the edition's newest year (an EEA early estimate)."""
    src = json.loads(Path(path).read_text())["visualization"]["dataSources"]
    names = [n.replace("<b>", "").replace("</b>", "").strip() for n in src["Countries"]]
    unknown = sorted(set(names) - set(NAMES))
    if unknown:
        raise ValueError(f"EEA intensity: unmapped country names {unknown}")
    years = sorted(int(k) for k in src if k.isdigit())
    rows = [{"geo": NAMES[n], "year": y, "gco2e_kwh": float(v)} for y in years for n, v in zip(names, src[str(y)]) if v not in ("", None)]
    out = pd.DataFrame(rows)
    missing = sorted(set(EU27) - set(out.geo))
    if missing:
        raise ValueError(f"EEA intensity: members missing {missing}")
    return out.assign(last_year=out.year.eq(max(years))).sort_values(["geo", "year"]).reset_index(drop=True)
