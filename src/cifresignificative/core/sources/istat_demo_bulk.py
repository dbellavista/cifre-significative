"""Istat demo.istat.it bulk files: resident population of every Italian municipality on 1 January, 2002-2026.

- `ricostruzione/PopolazioneEta-Territorio-Comuni.zip` (app RIC): intercensal reconstruction 2002-2019 by single age,
  on the municipal territory of the release (2017 mergers such as Valfornace already summed back); one CSV per province,
  latin-1, yearly blocks for all citizens, then again for Italians and for foreigners, each split by sex; ages 0-100, no total column.
- `p2/P2_YYYY_it_Comuni.zip` (app P02): demographic balance of year YYYY on the census basis: population on 1 January,
  births, deaths, moves, population on 31 December (= 1 January of YYYY+1).

The two sources meet in 2019: the reconstruction ends at 1 January 2019 and the census basis starts there. Rows carry
`basis` ("intercensal" or "census"); never compute a change across the switch without saying so (both are returned for 2019).
Downloads are plain files on demo.istat.it (not the esploradati API); fetch one at a time.
"""
import io
import re
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import truststore

from cifresignificative.core.sources._common import record

truststore.inject_into_ssl()

RAW_DIR = Path("data/raw/istat_demo")
RIC_URL = "https://demo.istat.it/data/ricostruzione/PopolazioneEta-Territorio-Comuni.zip"
P2_URL = "https://demo.istat.it/data/p2/P2_{year}_it_Comuni.zip"
UA = {"User-Agent": "cifresignificative-research (python urllib)"}


def fetch(years: range = range(2019, 2026), raw_dir: Path = RAW_DIR, delay: float = 15.0) -> list[Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for url in [RIC_URL, *(P2_URL.format(year=y) for y in years)]:
        path = raw_dir / url.rsplit("/", 1)[1]
        if not (path.exists() and zipfile.is_zipfile(path)):
            path.write_bytes(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600).read())
            time.sleep(delay)
        out.append(path)
    record("istat_demo_bulk", source="demo.istat.it", files=len(out))
    return out


def parse_ric(text: str) -> pd.DataFrame:
    """Totals (both sexes) per municipality and year from one province CSV of the reconstruction."""
    rows, year, sex, everyone = [], None, None, False
    for line in text.splitlines():
        if m := re.search(r"^\"?(.*?) - Anno: (\d{4})", line):
            year, everyone = int(m.group(2)), m.group(1) == "Tutte le cittadinanze"  # the file repeats the years for Italians and foreigners
        elif line.startswith("Codice comune;"):
            sex = line.split(";")[2].strip()
        elif everyone and sex == "Totale" and re.match(r"^\d{6};", line):
            cells = line.split(";")  # code, name, ages 0..100 (100 = 100 and over); there is no total column
            rows.append({"istat_code": cells[0], "name": cells[1], "year": year, "population": sum(int(x) for x in cells[2:103] if x.strip())})
    return pd.DataFrame(rows)


def load_population(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Population on 1 January by municipality: `istat_code`, `name`, `year`, `population`, `basis`."""
    frames = []
    with zipfile.ZipFile(raw_dir / "PopolazioneEta-Territorio-Comuni.zip") as z:
        for n in z.namelist():
            frames.append(parse_ric(z.read(n).decode("latin-1")))
    ric = pd.concat(frames, ignore_index=True).assign(basis="intercensal")
    p2 = []
    for path in sorted(raw_dir.glob("P2_*_it_Comuni.zip")):
        y = int(re.search(r"P2_(\d{4})_", path.name).group(1))  # ty: ignore[unresolved-attribute]
        with zipfile.ZipFile(path) as z:
            df = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), sep=";", skiprows=1, dtype={"Codice comune": str}, encoding="utf-8-sig")
        df = df[df["Codice comune"].str.fullmatch(r"\d{6}", na=False)]
        start = next(c for c in df.columns if c.startswith("Popolazione censita al 1") and c.endswith("Totale"))
        # 2019-2024 files say "Popolazione censita al 31 dicembre", 2025 "Popolazione al 31 dicembre"
        end = next(c for c in df.columns if re.fullmatch(r"Popolazione (censita )?al 31 dicembre - Totale", c))
        base = df[["Codice comune", "Comune"]].set_axis(["istat_code", "name"], axis=1)
        p2.append(base.assign(year=y, population=df[start].astype(int).to_numpy()))
        p2.append(base.assign(year=y + 1, population=df[end].astype(int).to_numpy()))
    cen = pd.concat(p2, ignore_index=True).drop_duplicates(["istat_code", "year"], keep="last").assign(basis="census")
    return pd.concat([ric, cen], ignore_index=True).sort_values(["istat_code", "year", "basis"]).reset_index(drop=True)
