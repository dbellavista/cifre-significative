"""INPS, GIAS (Gestione degli interventi assistenziali e di sostegno alle gestioni previdenziali): the State-funded management that pays the assistance part of pensions and the State's share of every pension instalment. Two tables of Allegato 24 of the INPS Rendiconto generale, item by item.

Source: the published PDF of each year's Rendiconto (approved about June of the next year), downloaded by script from www.inps.it (`URLS`). Text PDFs: pypdf reads them, no OCR.

Tables (`TABLES`, output `data/processed/inps_gias.parquet`, one row per item and year: `report` (year of the Rendiconto), `table`, `group_no`, `group`, `item`, `year`, `amount_eur`):
- `8A`, "Trasferimenti dal bilancio dello Stato" for pension charges: one row per budget chapter (`item` = chapter code + description; `group` empty), current and previous year (accrual "consuntivo"). Its sum is the "per oneri pensionistici" total of the report (99 315 EUR million in 2025, 97 375 in 2024).
- `13A`, "Spese per prestazioni istituzionali per erogazioni pensionistiche": numbered groups (1 = social allowance and social pension, 2 = social supplements, 3 = State share of every instalment, ...), each with items by fund and a "Totale" row (kept as `item` = "Totale"), and the grand total (`group_no` 0, `item` "TOTALE COMPLESSIVO"); `year` = economic figure of the report year ("dato economico", commitments minus the accrual of the previous year plus that of the current one) and of the previous year. The sum of the group totals is the GIAS pension spending of the report (71 280 EUR million in 2025).

Caveat: the GIAS is not "assistance". Part of it is a general State contribution to the pension funds (group 3, the share of every instalment; group 33, the transfer to the public employees' fund), and most of the minimum top-up (integrazione al minimo) is paid by the funds themselves, not by the GIAS. Civil invalidity benefits are in a separate management (Allegato 25). A definition of assistance must list the groups it takes.
"""
import re
from pathlib import Path

import pandas as pd
import pypdf
import requests
import truststore

from cifresignificative.core.sources._common import record

truststore.inject_into_ssl()

RAW = Path("data/raw/inps_gias")
_BASE = "https://www.inps.it/content/dam/inps-site/pdf/datiebilanci/bilanci-e-rendiconti/rendicontigenerali/documents"
URLS = {2024: f"{_BASE}/2024/CA2025_0087_Rend_2024_37_Del_All_24_GIAS.pdf", 2025: f"{_BASE}/2025/CA2026_0087_Rend_2025_38_Del_All_24_GIAS.pdf"}
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; cifresignificative-research; public open data)"}
TABLES = ("8A", "13A")
NUM = r"-?\d{1,3}(?:\.\d{3})*,\d{1,2}"  # Italian-format amount; the text layer sometimes cuts the last decimal of the variation column
_ROW_8A = re.compile(rf"^(?P<head>.*?)\s*(?P<code>\d\.\d\.\d\.\d{{2}}\.\d{{3}})\s+(?P<cur>{NUM})\s+(?P<prev>{NUM})\s+{NUM}\s*$")
_ROW_13A = re.compile(rf"^(?P<head>.*?)\s*(?P<v>(?:{NUM}\s+){{5}}{NUM})\s*$")
_GROUP = re.compile(r"^(?P<no>\d+)\)\s*(?P<title>.*)$")


def fetch(force: bool = False) -> list[Path]:
    RAW.mkdir(parents=True, exist_ok=True)
    out = []
    for year, url in URLS.items():
        path = RAW / f"gias_{year}.pdf"
        if force or not path.exists():
            r = requests.get(url, headers=HEADERS, timeout=120)
            r.raise_for_status()
            if not r.content.startswith(b"%PDF"):
                raise RuntimeError(f"INPS GIAS {year}: not a PDF ({r.headers.get('content-type')})")
            path.write_bytes(r.content)
            record(f"inps_gias_{year}", source="inps_rendiconti", url=url)
        out.append(path)
    return out


def amount(s: str) -> float:
    return float(s.replace(".", "").replace(",", "."))


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip(" -")


def table_lines(pages: list[str], table: str) -> list[str]:
    """Text lines of one allegato: from the page whose header names "Allegato <table>" up to the next allegato header; page headers dropped."""
    out, inside = [], False
    for text in pages:
        lines = [ln.strip() for ln in text.splitlines()]
        heads = [ln for ln in lines[:8] if ln.startswith("Allegato ")]
        if heads:
            inside = heads[0] == f"Allegato {table}"
        if inside:
            out += [ln for ln in lines if ln and not ln.startswith(("Rendiconti Generali", "Gestione n.")) and not re.fullmatch(r"\d{4} Gestione n\. 24", ln)]
    return out


def parse_8a(lines: list[str], report: int) -> pd.DataFrame:
    rows, buf = [], []
    for ln in lines:
        m = _ROW_8A.match(ln)
        if not m:
            buf.append(ln)
            continue
        desc = _clean(" ".join([*buf, m["head"]]))
        desc = desc.split("VARIAZIONI", 1)[-1].strip() if "VARIAZIONI" in desc else desc  # first item after the column headers
        for year, v in ((report, m["cur"]), (report - 1, m["prev"])):
            rows.append({"report": report, "table": "8A", "group_no": 0, "group": "", "item": f"{m['code']} {desc}", "year": year, "amount_eur": amount(v)})
        buf = []
    return pd.DataFrame(rows)


def parse_13a(lines: list[str], report: int) -> pd.DataFrame:
    rows, buf, no, title, in_title = [], [], 0, "", False
    for ln in lines:
        g = _GROUP.match(ln)
        if g:
            no, title, in_title, buf = int(g["no"]), g["title"], True, []
            continue
        if in_title and not ln.startswith("-") and not _ROW_13A.match(ln):  # group titles wrap over several lines
            title += " " + ln
            continue
        in_title = False
        m = _ROW_13A.match(ln)
        if not m:
            buf.append(ln)
            continue
        vals = re.findall(NUM, m["v"])
        item = _clean(" ".join([*buf, m["head"]]))
        if item.upper() == "TOTALE COMPLESSIVO":  # grand total of the table, not part of the last group
            no, title = 0, ""
        for year, v in ((report, vals[3]), (report - 1, vals[4])):  # economic figure of the report year, then of the previous year
            rows.append({"report": report, "table": "13A", "group_no": no, "group": _clean(title).rstrip(":"), "item": item, "year": year, "amount_eur": amount(v)})
        buf = []
    return pd.DataFrame(rows)


def parse(path: Path) -> pd.DataFrame:
    report = int(re.search(r"(\d{4})", path.stem)[1])  # ty: ignore[not-subscriptable]
    pages = [p.extract_text() or "" for p in pypdf.PdfReader(path).pages]
    return pd.concat([parse_8a(table_lines(pages, "8A"), report), parse_13a(table_lines(pages, "13A"), report)], ignore_index=True)


def load() -> pd.DataFrame:
    return pd.concat([parse(p) for p in sorted(RAW.glob("gias_*.pdf"))], ignore_index=True)
