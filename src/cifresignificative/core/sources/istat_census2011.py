"""Istat 2011 population and housing census, variables by census section ("basi territoriali e variabili censuarie").

File: `www.istat.it/storage/cartografia/variabili-censuarie/dati-cpa_2011.zip` (one `R{region}_indicatori_2011_sezioni.csv`
per region, `;`-separated, latin-1; layout in `tracciato_2011_sezioni.csv`). It sits on www.istat.it, not behind the
esploradati IP block. Municipality codes are those of 2011: later mergers must be mapped by the caller.
Dwellings: A2 occupied by at least one resident, A3 = A6 empty + A7 occupied only by non-residents (holiday homes,
students, workers); P1 residents.
"""
import zipfile
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw/istat_census2011")
URL = "https://www.istat.it/storage/cartografia/variabili-censuarie/dati-cpa_2011.zip"
COLS = ["P1", "A2", "A3", "A6", "A7", "E3"]


def load_municipalities(regions: list[int] | None = None, cols: list[str] = COLS) -> pd.DataFrame:
    """Census 2011 section variables summed by municipality (index: 6-digit 2011 Istat code), with the name and region code."""
    zf = zipfile.ZipFile(RAW_DIR / "dati-cpa_2011.zip")
    names = [n for n in zf.namelist() if n.endswith("_indicatori_2011_sezioni.csv")
             and (regions is None or int(Path(n).name[1:3]) in regions)]
    if not names:
        raise FileNotFoundError(f"no census section files in {RAW_DIR}; download {URL}")
    parts = [pd.read_csv(zf.open(n), sep=";", encoding="latin-1", usecols=["CODREG", "PROCOM", "COMUNE", *cols]) for n in names]
    s = pd.concat(parts)
    out = s.groupby("PROCOM").agg(name=("COMUNE", "first"), region=("CODREG", "first"), **{c: (c, "sum") for c in cols})
    out.index = out.index.astype(str).str.zfill(6).rename("istat_code_2011")
    return out
