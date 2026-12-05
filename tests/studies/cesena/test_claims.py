"""`findings.md` must quote only computed figures: every number carries a tag, and every tag matches `claims.parquet`."""
import re
from pathlib import Path

import pandas as pd
import pytest

FINDINGS = Path("studies/cesena/reports/findings.md")
CLAIMS = Path("data/processed/cesena/claims.parquet")
TAG = re.compile(r"<!-- c:(\w+) -->")
# A figure a reader would take for a result: decimals, percentages, euro, thousands, ranks.
FIGURE = re.compile(r"\d+\.\d+|\d+%|€\s?\d|\d,\d{3}|#\d+")
# Bare integers of two or more digits that are not years. Structural numbers (group sizes, size classes, codes, references to notebooks, findings and laws,
# calendar days) are allowed by context below; any other bare integer must be a tagged claim.
BARE_INT = re.compile(r"(?<![\w.,#€/–-])(?!(?:19|20)\d\d(?!\d))\d{2,}(?![\w.,%/–-])")
STRUCTURAL_BEFORE = re.compile(r"(?:notebook|findings?|ATECO|art\.|c\.|post|Allegato|n\.|R)\s*$|(?:\d+,\s*)$|\d+ and\s*$", re.IGNORECASE)  # the last two: lists of finding numbers
STRUCTURAL_VALUES = {
    "10", "12", "13", "16", "95",  # group sizes: poles with 1k+ students, peers, cities, belt towns, provinces
    "25", "44", "50", "249", "250", "40", "120",  # age cohort 25-44, size classes, taxpayer windows
    "24", "30",  # calendar days (24 November, 30 September)
    "21",  # 2019-21 base
}
CAUSAL = re.compile(
    r"\b(prov(?:es?|ing|en)|proof|explains?|explained by|driven by|natural experiment|confirms?|confirmed|resolves?|refut\w+|caused? by"
    r"|accounts? for|accounted for|weighs? on|weighed on|lowers|lowered|raises|raised by|comes? mainly from|because|due to|leads? to|results? in)\b",
    re.IGNORECASE,
)

needs_claims = pytest.mark.skipif(not CLAIMS.exists(), reason="run the cesena build first")


def _strip_tagged(text: str, claims: dict[str, str]) -> tuple[str, list[str]]:
    """Remove each tagged figure from the text; return what is left and the mismatches."""
    errors: list[str] = []
    out, pos = [], 0
    for m in TAG.finditer(text):
        before = text[pos:m.start()]
        expected = claims.get(m.group(1))
        if expected is None:
            errors.append(f"unknown tag {m.group(1)}")
            out.append(before)
        elif not before.endswith(expected):
            errors.append(f"{m.group(1)}: expected {expected!r}, text has {before[-25:]!r}")
            out.append(before)
        else:
            out.append(before[: -len(expected)])
        pos = m.end()
    out.append(text[pos:])
    return "".join(out), errors


def _untagged_integers(rest: str) -> list[str]:
    """Bare integers left after the tagged figures are removed, minus the structural ones."""
    found = []
    for m in BARE_INT.finditer(rest):
        if m.group() in STRUCTURAL_VALUES or STRUCTURAL_BEFORE.search(rest[max(0, m.start() - 12):m.start()]):
            continue
        found.append(rest[max(0, m.start() - 20):m.end() + 5])
    return found


@needs_claims
def test_every_tag_matches_the_computed_claim():
    claims = pd.read_parquet(CLAIMS).set_index("id")["text"].to_dict()
    _, errors = _strip_tagged(FINDINGS.read_text(), claims)
    assert not errors, errors


@needs_claims
def test_no_untagged_figures():
    claims = pd.read_parquet(CLAIMS).set_index("id")["text"].to_dict()
    rest, _ = _strip_tagged(FINDINGS.read_text(), claims)
    assert not FIGURE.findall(rest), FIGURE.findall(rest)
    assert not _untagged_integers(rest), _untagged_integers(rest)


@needs_claims
def test_stored_claims_are_not_stale():
    """`claims.parquet` must equal a fresh computation from the processed tables (a table rebuilt without rerunning `build_claims` would pass the text tests)."""
    from cifresignificative.studies.cesena.analysis.claims import build_claims

    try:
        fresh = build_claims(write=False).set_index("id")["text"]
    except (FileNotFoundError, KeyError) as exc:  # a processed table or raw export is missing locally
        pytest.skip(f"cannot recompute the claims here: {exc}")
    stored = pd.read_parquet(CLAIMS).set_index("id")["text"]
    common = stored.index.intersection(fresh.index)
    changed = {k: (stored[k], fresh[k]) for k in common if stored[k] != fresh[k]}
    assert not changed, f"claims.parquet is stale, rerun `python -m cifresignificative.studies.cesena.analysis.claims`: {changed}"
    assert not sorted(set(fresh.index) - set(stored.index)), "claims added since the last build"


def test_no_causal_wording():
    assert not CAUSAL.findall(FINDINGS.read_text()), CAUSAL.findall(FINDINGS.read_text())


def test_causal_wording_is_caught():
    for phrase in ("food accounts for most of it", "part-time weighs on pay", "the share lowers pay", "the gap comes mainly from deaths", "it rose because of the flood"):
        assert CAUSAL.search(phrase), phrase
    assert not CAUSAL.search("Cesena has a lower ratio")


def test_strip_tagged_catches_a_wrong_number():
    _, errors = _strip_tagged("grew +4.70%<!-- c:a --> and <!-- c:b -->", {"a": "+4.76%"})
    assert len(errors) == 2


def test_untagged_figure_is_found():
    rest, errors = _strip_tagged("grew +4.76%<!-- c:a --> and +3.1% more", {"a": "+4.76%"})
    assert not errors
    assert FIGURE.findall(rest) == ["3.1", "3.1%"] or FIGURE.findall(rest) == ["3.1"]


def test_untagged_integer_is_found():
    rest, _ = _strip_tagged("7<!-- c:a --> of 15 company-years, notebook 05, the 13 cities in 2024, ATECO 78", {"a": "7"})
    found = _untagged_integers(rest)
    assert len(found) == 1 and "of 15" in found[0], found
