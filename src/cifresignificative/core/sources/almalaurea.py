"""AlmaLaurea, graduates' employment survey: public sheets by degree class or course, first-level graduates one year after the degree.

Two sheets per selection: everyone interviewed, and only those enrolled in a second-level degree. The rows of the joint status (works and
does not study, ...) are empty ("-") in the public sheets, so `status` rebuilds it from the employment rate, the share enrolled in a
second-level degree and the employment rate of those enrolled. The survey of year `t` covers the graduates of `t - 1`. The classes include
the courses of the old system (L-8 with 9, L-31 with 26) and only the member universities. Saved sheets go to `data/raw/almalaurea/`
(not redistributed); cite "AlmaLaurea, Condizione occupazionale dei Laureati".

    uv run python -m cifresignificative.core.sources.almalaurea [--force]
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

RAW_DIR = Path("data/raw/almalaurea")
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/124.0 Safari/537.36"}
BASE = "https://www2.almalaurea.it/cgi-php/universita/statistiche/visualizza.php"
# selection: (university, degree class, course code, text of the selection printed on the sheet)
SELECTIONS = {
    "L-8": ("tutti", "10009", "tutti", "classe di laurea: ingegneria dell'informazione (L-8, 9)"),
    "L-31": ("tutti", "10026", "tutti", "classe di laurea: scienze e tecnologie informatiche (L-31, 26)"),
    "isi": ("70003", "tutti", "0370106200800008", "corso di laurea: ingegneria e scienze informatiche (L-8,L-31)"),  # Bologna, Cesena campus
}
# (survey, selection): file names of the two sheets (everyone, enrolled in a second-level degree)
SHEETS = {
    (2025, "L-8"): ("cl_10009", "n_10009_1"), (2025, "L-31"): ("cl_10026", "n_10026_1"), (2025, "isi"): ("c_isi_tutti", "c_isi_1"),
    (2024, "L-8"): ("y2024_10009_tutti", "y2024_10009_1"), (2024, "L-31"): ("y2024_10026_tutti", "y2024_10026_1"),
    (2023, "L-8"): ("y2023_10009_tutti", "y2023_10009_1"), (2023, "L-31"): ("y2023_10026_tutti", "y2023_10026_1"),
}


def url(survey: int, key: str, enrolled_only: bool) -> str:
    uni, cls, course, _ = SELECTIONS[key]
    return (f"{BASE}?anno={survey}&corstipo=L&ateneo={uni}&facolta=tutti&gruppo=tutti&livello=1&area4=tutti&pa=tutti&classe={cls}&postcorso={course}"
            f"&isstella=0&annolau=1&condocc=tutti&iscrls={'1' if enrolled_only else 'tutti'}&disaggregazione=&LANG=it&CONFIG=occupazione")


def fetch(force: bool = False) -> Path:
    """Save the sheets of `SHEETS`, one request a second."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for (survey, key), names in SHEETS.items():
        for name, only in zip(names, (False, True), strict=True):
            p = RAW_DIR / f"{name}.html"
            if p.exists() and not force:
                continue
            r = requests.get(url(survey, key, only), headers=UA, timeout=60)
            r.raise_for_status()
            p.write_bytes(r.content)
            record(f"almalaurea_{name}", source="AlmaLaurea", dataset=name, url=url(survey, key, only))
            time.sleep(1)
    return RAW_DIR


def sheet(survey: int, key: str, enrolled_only: bool, raw_dir: Path = RAW_DIR) -> dict[str, float]:
    """`interviewed`, `employed_pct` and `enrolled_pct` of one sheet; raises when the file is not the selection asked for."""
    t = (raw_dir / f"{SHEETS[survey, key][int(enrolled_only)]}.html").read_text(encoding="latin1")
    t = re.sub(r"(?s)<(script|style)\b.*?</\1>", "", t)
    c = [x for x in (re.sub(r"\s+", " ", y).strip() for y in html.unescape(re.sub(r"<[^>]+>", "\n", t)).split("\n")) if x]
    for need in (SELECTIONS[key][3], "anni dalla laurea: 1", f"anno di indagine: {survey}"):
        if need not in c:
            raise ValueError(f"wrong sheet for {survey} {key}: {need!r} not found")

    def num(label: str, start: int = 0) -> float:
        return float(c[c.index(label, start) + 1].replace(".", "").replace(",", "."))

    return {"interviewed": num("Numero di intervistati"), "employed_pct": num("Totale", c.index("Tasso di occupazione")), "enrolled_pct": num("Sono attualmente iscritti")}


def joint_status(everyone: dict[str, float], enrolled: dict[str, float]) -> dict[str, float]:
    """Joint status in percent of the interviewed: works only, works and studies, studies only, neither."""
    if enrolled["enrolled_pct"] != 100 or abs(enrolled["interviewed"] / everyone["interviewed"] * 100 - everyone["enrolled_pct"]) >= .06:
        raise ValueError("the two sheets disagree on the number enrolled in a second-level degree")
    both = enrolled["interviewed"] * enrolled["employed_pct"] / everyone["interviewed"]
    work, study = everyone["employed_pct"] - both, everyone["enrolled_pct"] - both
    return {"work": work, "both": both, "study": study, "neither": 100 - work - both - study}


def status(survey: int, key: str, raw_dir: Path = RAW_DIR) -> dict[str, float]:
    """`joint_status` of one selection, with the number interviewed (`n`)."""
    a, b = sheet(survey, key, False, raw_dir), sheet(survey, key, True, raw_dir)
    return {**joint_status(a, b), "n": a["interviewed"]}


if __name__ == "__main__":
    print(fetch("--force" in sys.argv))
