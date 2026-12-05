"""InfoCamere Movimprese: business register stocks and flows by province, sector and legal form.

Source: https://www.infocamere.it/movimprese, "Ricerca tabelle online" -> "Scarica CSV". The form is gated by a Google
reCAPTCHA, so the author downloads the files in their own browser (one year per file, period "Anno" or a quarter) and
saves them as `data/raw/movimprese/<year>_movimprese_csv.csv` (the name the site gives). Reuse is allowed with citation:
"Movimprese, © InfoCamere".

Layout (UTF-8 with BOM, `;`, every cell quoted): `Anno; Trimestre (0 = year, 1-4); Settore ("C Attività manifatturiere");
Divisione ("C 10 Industrie alimentari", labels cut at 60 characters); Regione; Provincia; Forma giuridica; Tipo ricerca;
Registrate; Attive; Iscrizioni; Cessazioni non d ufficio; Saldo`. Leaf rows only (province x division x legal form): there
are no total rows, so totals are sums. Stocks (`registered`, `active`) are at the end of the period; `closures` exclude
office cancellations (cancellazioni d'ufficio), so `net` = births - closures does not equal the change in the stock.

Pitfalls: three classifications (`ateco` column): ATECO 2002 for 2000-2008 (17 sections, manufacturing is `D`, divisions
written `DI26`), ATECO 2007 for 2009-2025 (manufacturing `C`), ATECO 2025 from Q1 2026 (letters from `J` on shift: `K` is
telecommunications and IT, `L` finance). Section letters mean different things across the breaks: compare sectors only
within one classification; province totals are not affected. Closures and the balance are not published before 2009
(empty in 2001-2008, zero in 2000): `closures` and `net` are NaN there, births and stocks are fine. The 2026 annual file is
empty until the year closes: use the quarterly files (`2026q1_movimprese_csv.csv`...). Provinces follow the Camera di Commercio areas (105 in 2025: no Barletta-Andria-Trani or Sud Sardegna; Sardinia keeps
Cagliari, Sassari, Nuoro, Oristano), with InfoCamere spellings (`FORLI' - CESENA`, `REGGIO DI CALABRIA`, `VERBANIA`).
`X` is "Imprese non classificate" (firms with no declared activity yet, mostly new ones).
"""
from pathlib import Path

import pandas as pd

RAW = Path("data/raw/movimprese")
GLOB = "*_movimprese_csv.csv"
SOURCE = "Movimprese, © InfoCamere"
MEASURES = {"Registrate": "registered", "Attive": "active", "Iscrizioni": "births", "Cessazioni non d ufficio": "closures", "Saldo": "net"}
LEGAL_FORMS = {"SOCIETA' DI CAPITALE": "capital", "SOCIETA' DI PERSONE": "partnership", "IMPRESE INDIVIDUALI": "sole", "ALTRE FORME": "other",
               "PERSONA FISICA": "natural_person"}  # a few hundred rows in 2012-2015 only; part of the totals
ATECO_2007_FROM, ATECO_2025_FROM = 2009, 2026
FLOWS_FROM = 2009  # closures and balance are not published before


def ateco(year: int) -> str:
    return "2002" if year < ATECO_2007_FROM else "2007" if year < ATECO_2025_FROM else "2025"


def parse(path: Path) -> pd.DataFrame:
    """One Movimprese CSV -> tidy rows: year, quarter (0 = year), ateco, section, division, region, province, legal_form,
    kind (`Tipo ricerca`: all firms or artisan firms), registered, active, births, closures, net."""
    d = pd.read_csv(path, sep=";", encoding="utf-8-sig", dtype=str)
    missing = {"Anno", "Trimestre", "Settore", "Divisione", "Regione", "Provincia", "Forma giuridica", *MEASURES} - set(d.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
    div = d["Divisione"].str.extract(r"^[A-Z]{1,2}\s?(\d{2})\b", expand=False)  # "C 10 ...", "DI26 ..."; X has none
    out = pd.DataFrame({
        "year": d["Anno"].astype(int), "quarter": d["Trimestre"].astype(int),
        "section": d["Settore"].str[0], "section_label": d["Settore"].str[2:].str.strip(),
        "division": div,
        "region": d["Regione"].str.strip(), "province": d["Provincia"].str.strip(),
        "legal_form": d["Forma giuridica"].map(LEGAL_FORMS),
        "kind": d.get("Tipo ricerca", pd.Series("Totale imprese", index=d.index)),
    })
    if out["legal_form"].isna().any():
        raise ValueError(f"{path.name}: unknown legal forms {sorted(d.loc[out['legal_form'].isna(), 'Forma giuridica'].unique())}")
    for src, name in MEASURES.items():
        out[name] = pd.to_numeric(d[src])
    out.loc[out["year"] < FLOWS_FROM, ["closures", "net"]] = float("nan")
    out.insert(2, "ateco", out["year"].map(ateco))
    return out


def load(raw: Path = RAW) -> pd.DataFrame:
    """All downloaded files, one frame; a year-period seen in two files is kept once (the later file wins)."""
    files = sorted(raw.glob(GLOB))
    if not files:
        raise FileNotFoundError(f"no {GLOB} in {raw}: download from infocamere.it/movimprese (see module docstring)")
    d = pd.concat([parse(f).assign(file=f.name) for f in files], ignore_index=True)
    last = d.groupby(["year", "quarter", "kind"])["file"].transform("max")
    return d[d["file"] == last].drop(columns="file").reset_index(drop=True)


def totals(d: pd.DataFrame, by: tuple[str, ...] = ("year", "quarter", "province")) -> pd.DataFrame:
    """Sum the leaf rows of all firms (`Totale imprese`) by `by`."""
    d = d[d["kind"] == "Totale imprese"]
    return d.groupby(list(by), as_index=False)[list(MEASURES.values())].sum(min_count=1)
