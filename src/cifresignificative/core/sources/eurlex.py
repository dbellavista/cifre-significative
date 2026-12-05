"""EU legal acts from the Publications Office (Cellar), split into recitals, articles (by paragraph) and annexes.

`eur-lex.europa.eu` answers scripts with HTTP 202 and an empty body, but Cellar serves the same documents by content
negotiation: `https://publications.europa.eu/resource/celex/<CELEX>` with `Accept: application/xhtml+xml` and
`Accept-Language: eng` (or `ita`, ...). CELEX `3YYYYRNNNN` is the act as published in the Official Journal (with
recitals); `0YYYYRNNNN-YYYYMMDD` is a consolidated version (no recitals; amended passages carry a `▼M1` marker
linking to the amending act). `consolidated_versions()` lists the consolidated versions known to Cellar (SPARQL).

Both layouts use ELI ids (`rct_12`, `art_5`, `anx_III`, `cpt_III.sct_1`), which the parser relies on.
`fetch()` caches one XHTML per CELEX and language under `data/raw/eurlex/`; `parse()` returns one row per recital,
per article paragraph and per annex; `exists()` checks a citation such as "Art. 5(1)(ba)" against those rows.
"""
import re
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
import truststore
from lxml import html

from cifresignificative.core.sources._common import record

truststore.inject_into_ssl()

RAW_DIR = Path("data/raw/eurlex")
CELLAR = "https://publications.europa.eu/resource/celex/"
SPARQL = "https://publications.europa.eu/webapi/rdf/sparql"
LANGS = {"en": "eng", "it": "ita", "fr": "fra", "de": "deu", "es": "spa"}
COLUMNS = ["celex", "kind", "number", "paragraph", "points", "chapter", "section", "title", "text", "amended_by"]
LATIN = {"bis": "a", "ter": "b", "quater": "c", "quinquies": "d", "sexies": "e", "septies": "f", "octies": "g", "novies": "h", "decies": "i"}
_SUF = "|".join(LATIN)
PAR = re.compile(rf"^(\d+[a-z]?)(?:\s?({_SUF}))?\.\s")         # "1. ", "1a. ", Italian "1 bis. " open a numbered paragraph
POINT = re.compile(rf"^\(?([0-9]+[a-z]*|[a-z]+)(?:\s?({_SUF}))?\)$")  # "(a)", "(ba)", "(14a)", Italian "a)", "b bis)"
INLINE_POINT = re.compile(rf"^(\d+[a-z]?)(?:\s?({_SUF}))?\)\s+\S")      # Italian GDPR Art. 4: "1) «dato personale»: ..." in one paragraph
CITE = re.compile(r"^(?:Art(?:icle|icolo|\.)?\s*)?(\d+[a-z]?)(?:\((\d+[a-z]?)\))?(?:\(([0-9a-z]+)\))?$", re.IGNORECASE)


def path(celex: str, lang: str = "en", raw_dir: Path = RAW_DIR) -> Path:
    return raw_dir / (f"{celex}.xhtml" if lang == "en" else f"{celex}_{lang}.xhtml")


def fetch(celex: str, lang: str = "en", raw_dir: Path = RAW_DIR, force: bool = False) -> Path:
    """Download one act (OJ or consolidated CELEX) in one language; cached unless `force`."""
    out = path(celex, lang, raw_dir)
    if out.exists() and not force:
        return out
    req = urllib.request.Request(CELLAR + celex, headers={"Accept": "application/xhtml+xml", "Accept-Language": LANGS[lang],
                                                          "User-Agent": "Mozilla/5.0 (cifresignificative research)"})
    body = urllib.request.urlopen(req, timeout=120).read()
    if b"eli-subdivision" not in body:
        raise RuntimeError(f"Cellar {celex} ({lang}): no ELI subdivisions in {len(body)} bytes")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(body)
    record(f"eurlex/{out.name}", url=CELLAR + celex, lang=lang, bytes=len(body))
    return out


def consolidated_versions(celex: str) -> list[str]:
    """Consolidated CELEX ids of an act (`32024R1689` -> ['02024R1689-20240712', ...]), oldest first."""
    q = ("PREFIX cdm: <http://publications.europa.eu/ontology/cdm#> SELECT DISTINCT ?celex WHERE { "
         f'?act cdm:resource_legal_id_celex "{celex}"^^<http://www.w3.org/2001/XMLSchema#string> . '
         "?cons cdm:act_consolidated_consolidates_resource_legal ?act . ?cons cdm:resource_legal_id_celex ?celex . }")
    url = SPARQL + "?" + urllib.parse.urlencode({"query": q, "format": "text/csv"})
    rows = urllib.request.urlopen(url, timeout=120).read().decode().split()[1:]
    return sorted(c.strip('"') for c in rows if c.strip('"').startswith("0" + celex[1:]))


def _text(e) -> str:
    t = re.sub(r"▼\w+|▲", " ", e.text_content())
    return re.sub(r"\s+", " ", t).strip()


def _number(m: re.Match) -> str:
    """Number plus Latin suffix as a letter, so Italian "1 bis" and "b bis" line up with English "1a" and "ba"."""
    return m.group(1) + (LATIN[m.group(2)] if m.group(2) else "")


def _points(e) -> list[str]:
    out = []
    for leaf in e.iter("span", "p"):
        text = (leaf.text_content() or "").strip()
        m = POINT.match(text) if len(leaf) == 0 else None
        m = m or (INLINE_POINT.match(text) if leaf.tag == "p" else None)
        if m:
            out.append(_number(m))
    return out


def _amended(e) -> list[str]:
    return [a.get("href").rsplit("/", 1)[-1] for a in e.iter("a") if "/resource/celex/" in (a.get("href") or "")]


def _mark_amendments(root) -> None:
    """Consolidated texts: a `▼M1` marker (`p.modref`) holds until the next marker (`▼B` = base act, `▼M2`, ...).
    Walk the document in order and stamp every element with the act in force at that point (`data-mod`)."""
    state = ""
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        if "modref" in (el.get("class") or ""):
            state = (_amended(el) or [state])[-1]
        el.set("data-mod", state)


def _mods(e) -> list[str]:
    return [d.get("data-mod") for d in e.iter() if isinstance(d.tag, str) and d.get("data-mod")]


def _heading(root, eid: str | None) -> str:
    if not eid:
        return ""
    e = root.get_element_by_id(eid, None)
    if e is None:
        return ""
    ps = [_text(p) for p in e.iter("p") if "ti" in (p.get("class") or "") or "title" in (p.get("class") or "")][:2]
    return " - ".join(ps)


def _article_rows(root, art, celex: str) -> list[dict]:
    number = art.get("id").removeprefix("art_")
    title_div = root.get_element_by_id(f"art_{number}.tit_1", None)
    title = _text(title_div).rstrip("'`") if title_div is not None else ""   # the AI Act prints "Subject matter`" (OJ) and "Subject matter'" (consolidated)
    anc = [a.get("id") for a in art.iterancestors() if (a.get("id") or "").startswith("cpt_")]
    section = next((a for a in anc if ".sct_" in a), None)
    chapter = next((a for a in anc if ".sct_" not in a), section.split(".")[0] if section else None)
    base = {"celex": celex, "kind": "article", "number": number, "chapter": (chapter or "").removeprefix("cpt_"),
            "section": section.split(".sct_")[1] if section else "", "title": title}
    blocks: list[tuple[str, list[str], list[str], list[str]]] = []   # (paragraph, texts, points, amending acts)
    for child in art:
        cls, cid = child.get("class") or "", child.get("id") or ""
        if cid.endswith(".tit_1") or "title-article" in cls or "oj-ti-art" in cls or "eli-title" in cls or "modref" in cls:
            continue
        text = _text(child)
        if not text:
            continue
        m = PAR.match(text)
        oj = re.fullmatch(r"\d{3}\.(\d{3})", cid)     # OJ layout: the paragraph div id is "AAA.PPP" (the Italian GDPR prints "4" without its period in Art. 38)
        if m or oj or not blocks:
            blocks.append((str(int(oj.group(1))) if oj else _number(m) if m else "", [], [], []))
        blocks[-1][1].append(text)
        blocks[-1][2].extend(_points(child))
        blocks[-1][3].extend(_mods(child))
    return [{**base, "paragraph": par, "points": ",".join(dict.fromkeys(pts)), "text": " ".join(texts), "amended_by": ",".join(sorted(set(mods)))}
            for par, texts, pts, mods in blocks]


def parse(file: Path, celex: str | None = None) -> pd.DataFrame:
    """Recitals, article paragraphs and annexes of one act, in document order."""
    root = html.parse(str(file)).getroot()
    for sup in root.iter("span"):                 # exponents ("10^25 FLOPs" in Art. 51(2)) would read as "1025"; footnote markers stay as they are
        cls = sup.get("class") or ""
        prev = sup.getprevious()
        before = (prev.tail if prev is not None else sup.getparent().text) or ""
        if "super" in cls and "note" not in cls and (sup.text or "").strip().isdigit() and before.rstrip().endswith(("10", "2", "3")):
            sup.text = "^" + sup.text.strip()
    _mark_amendments(root)
    celex = celex or file.stem.split("_")[0]
    rows = []
    for e in root.iter("div"):
        eid = e.get("id") or ""
        if re.fullmatch(r"rct_\d+", eid):
            text = re.sub(r"^\(\d+\)\s*", "", _text(e))
            rows.append({"celex": celex, "kind": "recital", "number": eid[4:], "paragraph": "", "points": "", "chapter": "", "section": "",
                         "title": "", "text": text, "amended_by": ""})
        elif re.fullmatch(r"art_\d+[a-z]*", eid):
            rows += _article_rows(root, e, celex)
        elif re.fullmatch(r"anx_[IVXL]+[a-z]*", eid):
            title = _heading(root, eid)
            rows.append({"celex": celex, "kind": "annex", "number": eid[4:], "paragraph": "", "points": ",".join(dict.fromkeys(_points(e))),
                         "chapter": "", "section": "", "title": title, "text": _text(e), "amended_by": ",".join(sorted(set(_mods(e))))})
    out = pd.DataFrame(rows, columns=COLUMNS)
    base = "3" + celex.split("-")[0][1:]                     # `▼B` markers of a consolidated text point to the base act itself
    out["amended_by"] = out["amended_by"].map(lambda s: ",".join(c for c in s.split(",") if c and c != base))
    return out


def load(celex: str, lang: str = "en", raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Parse a cached act; raises FileNotFoundError when it has not been fetched."""
    file = path(celex, lang, raw_dir)
    if not file.exists():
        raise FileNotFoundError(f"{file} missing: run eurlex.fetch({celex!r}, {lang!r})")
    return parse(file, celex)


def parse_citation(ref: str) -> tuple[str, str, str]:
    """'Art. 5(1)(ba)' -> ('5', '1', 'ba'); 'Article 6' -> ('6', '', ''). Raises ValueError on anything else."""
    m = CITE.match(re.sub(r"\s+", " ", ref.strip()))
    if not m:
        raise ValueError(f"not an article citation: {ref!r}")
    return m.group(1), m.group(2) or "", m.group(3) or ""


def exists(units: pd.DataFrame, ref: str) -> bool:
    """True when the article, paragraph and point of a citation are all in `units` (rows of `parse`).

    A point is looked up in the cited paragraph, or anywhere in the article when no paragraph is cited
    (Art. 3(1) is "point (1)" of the unnumbered definitions list)."""
    art, par, point = parse_citation(ref)
    rows = units[(units["kind"] == "article") & (units["number"] == art)]
    if rows.empty:
        return False
    if par and not point and par not in set(rows["paragraph"]):
        return par in ",".join(rows["points"]).split(",")       # Art. 3(1): a numbered point, not a paragraph
    if par and point:
        rows = rows[rows["paragraph"] == par]
        if rows.empty:
            return False
    return not point or point in ",".join(rows["points"]).split(",")


if __name__ == "__main__":
    import sys
    for c in sys.argv[1:] or ["32024R1689", "32016R0679"]:
        for lang in ("en", "it"):
            print(fetch(c, lang))
