"""University of Bologna, "Qualità: il Corso in cifre": one public page per degree course (school of origin, residence, drop-outs, status after the degree).

The pages list the latest cohort first and are updated in place about once a year, so a later download gives other cohorts: `EDITION` is the
edition the parser was checked on, and `cells` refuses another one. Saved pages go to `data/raw/unibo_corsi/` (not redistributed).
The status after the degree comes from AlmaLaurea; the page compares every course with one degree class only (L-8 for the three-year
engineering courses, also for the computing course, most of whose students are in class L-31: see `sources/almalaurea.py`).

    uv run python -m cifresignificative.core.sources.unibo_corsi [--force]
"""
import html
import re
import sys
import time
from pathlib import Path

import requests
import truststore

from cifresignificative.core.sources._common import record

truststore.inject_into_ssl()

RAW_DIR = Path("data/raw/unibo_corsi")
EDITION = "Dati aggiornati al 22 giugno 2026"
LAST_DEGREE_YEAR = 2024  # latest graduates in the AlmaLaurea block of this edition
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/124.0 Safari/537.36"}
COURSES = {  # Cesena campus, engineering and computing: `_l` three-year degree, `_lm` second-level degree
    "isi_l": "laurea/IngegneriaScienzeInformatiche", "isi_lm": "magistrale/IngegneriaScienzeInformatiche",
    "biomedica_l": "laurea/IngegneriaBiomedica", "biomedica_lm": "magistrale/IngegneriaBiomedica",
    "elettronica_l": "laurea/IngegneriaElettronica", "elettronica_lm": "magistrale/IngegneriaElettronicaIntelligenzaArtificiale",
    "tecnologie_l": "laurea/TecnologieSistemiInformatici", "digital_lm": "magistrale/DigitalTransformationManagement",
}
WORK, BOTH, STUDY = "Lavora e non prosegue gli studi", "Lavora e prosegue gli studi", "Non lavora e prosegue gli studi"


def url(key: str) -> str:
    return f"https://corsi.unibo.it/{COURSES[key]}/qualita-corso"


def fetch(force: bool = False) -> Path:
    """Save the pages of `COURSES`, one request a second."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for key in COURSES:
        p = RAW_DIR / f"{key}.html"
        if p.exists() and not force:
            continue
        r = requests.get(url(key), headers=UA, timeout=60)
        r.raise_for_status()
        p.write_bytes(r.content)
        record(f"unibo_corsi_{key}", source="Università di Bologna", dataset=key, url=url(key))
        time.sleep(1)
    return RAW_DIR


def cells(key: str, raw_dir: Path = RAW_DIR) -> list[str]:
    """Text cells of a saved page, from the update date on. Raises when the page is another edition."""
    t = (raw_dir / f"{key}.html").read_text(errors="ignore")
    t = re.sub(r"(?s)<(script|style|nav|header|footer)\b.*?</\1>", "", t)
    t = re.sub(r"(?i)</?(b|strong|em|span|a|i)\b[^>]*>", "", t)
    out = [c for c in (re.sub(r"\s+", " ", x).strip() for x in html.unescape(re.sub(r"<[^>]+>", "\n", t)).split("\n")) if c]
    start = next((i for i, c in enumerate(out) if c.startswith("Dati aggiornati")), None)
    if start is None or out[start] != EDITION:
        raise ValueError(f"{key}: expected {EDITION!r}, found {None if start is None else out[start]!r}")
    return out[start:]


def cohorts(page: list[str], label: str) -> list[float]:
    """Percentages printed after `label`, one per cohort, latest first."""
    out = []
    for i, c in enumerate(page):
        if c == label:
            v = next((x for x in page[i + 1:] if re.fullmatch(r"[\d.]+%", x)), None)
            if v is None:
                raise ValueError(f"no percentage after {label!r}")
            out.append(float(v[:-1]))
    if not out:
        raise ValueError(f"label not found: {label!r}")
    return out


def outcomes(page: list[str], second_level: bool = False, back: int = 0) -> dict[str, tuple[float, float]]:
    """Status one year after the degree: {label: (course, its degree class in Italy)}, in percent, for the latest graduates or those `back` years earlier.

    The page prints the two values before each label: five labels for a three-year degree, three for a second-level one.
    """
    i = next(k for k, c in enumerate(page) if c.startswith("Condizione occupazionale e formativa"))
    years = [f"Anno di laurea {LAST_DEGREE_YEAR - b}" for b in (0, back)]
    if [page[i + 1], page[i + 1 + back]] != years:
        raise ValueError(f"unexpected years of the degree: {page[i + 1: i + 2 + back]}")
    n = 3 if second_level else 5
    vals = [c for c in page[i + 1:] if not c.startswith(("Anno di laurea", "Per questo corso", "Per corsi della stessa"))][3 * n * back:][: 3 * n]
    res = {lab: (float(a[:-1]), float(b[:-1])) for a, b, lab in zip(vals[::3], vals[1::3], vals[2::3], strict=True)}
    for j in (0, 1):
        if not 99 <= sum(v[j] for v in res.values()) <= 101:
            raise ValueError(f"the outcomes do not sum to 100: {res}")
    return res


if __name__ == "__main__":
    print(fetch("--force" in sys.argv))
