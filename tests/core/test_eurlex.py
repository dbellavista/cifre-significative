"""EUR-Lex (Cellar) parser: OJ and consolidated XHTML layouts, Italian numbering, citation checks; real acts when cached."""
import pytest

from cifresignificative.core.sources import eurlex

OJ = """<html><body>
<div class="eli-subdivision" id="rct_1"><p class="oj-normal">(1)</p><p class="oj-normal">The purpose of this Regulation is X.</p></div>
<div id="cpt_I"><p class="oj-ti-section-1">CHAPTER I</p>
<div class="eli-subdivision" id="art_3"><p class="oj-ti-art">Article 3</p><div class="eli-title" id="art_3.tit_1"><p class="oj-sti-art">Definitions</p></div>
<p class="oj-normal">For the purposes of this Regulation:</p>
<table><tr><td><p class="oj-normal">(1)</p></td><td><p class="oj-normal">'AI system' means a system;</p></td></tr>
<tr><td><p class="oj-normal">(2)</p></td><td><p class="oj-normal">'risk' means a risk;</p></td></tr></table></div>
<div class="eli-subdivision" id="art_5"><p class="oj-ti-art">Article 5</p><div class="eli-title" id="art_5.tit_1"><p class="oj-sti-art">Prohibited</p></div>
<div id="005.001"><p class="oj-normal">1.   The following are prohibited:</p>
<table><tr><td><p class="oj-normal">(a)</p></td><td><p class="oj-normal">manipulation;</p></td></tr></table></div>
<div id="005.002"><p class="oj-normal">2   Typo without a period.</p></div></div></div>
<div class="eli-subdivision" id="anx_III"><p class="oj-doc-ti">ANNEX III</p><p class="oj-doc-ti">High-risk AI systems</p><p class="oj-normal">1. Biometrics</p></div>
</body></html>"""

CONSOLIDATED = """<html><body><div id="cpt_II"><p class="title-division-1">CHAPTER II</p>
<div class="eli-subdivision" id="art_5"><p class="title-article-norm">Article 5</p><div class="eli-title" id="art_5.tit_1"><p class="stitle-article-norm">Prohibited AI practices</p></div>
<div class="norm"><span class="no-parag">1.  </span><div class="norm inline-element"><p class="norm">The following shall be prohibited:</p>
<div class="grid-container grid-list"><div class="list grid-list-column-1"><span>(a) </span></div><div class="grid-list-column-2"><p class="norm">manipulation;</p></div></div>
<p class="modref"><a href="http://publications.europa.eu/resource/celex/32026R1744" title="INSERTED">&#9660;M1</a></p>
<div class="grid-container grid-list"><div class="list grid-list-column-1"><span>(ba) </span></div><div class="grid-list-column-2"><p class="norm">intimate material;</p></div></div></div></div>
<p class="modref"><a href="http://publications.europa.eu/resource/celex/32026R1744" title="INSERTED">&#9660;M1</a></p>
<div class="norm"><span class="no-parag">1a.  </span><div class="norm inline-element"><p class="norm">For the purposes of point (ba)...</p></div></div>
<p class="modref"><a href="http://publications.europa.eu/resource/celex/32024R1689">&#9660;B</a></p>
<div class="norm"><span class="no-parag">2.  </span><div class="norm inline-element"><p class="norm">Unchanged.</p></div></div>
</div>
<p class="modref"><a href="http://publications.europa.eu/resource/celex/32026R1744" title="32026R1744: INSERTED">&#9660;M1</a></p>
<div class="eli-subdivision" id="art_5a"><p class="title-article-norm">Article 5a</p><div class="norm"><span class="no-parag">1.  </span><p class="norm">New.</p></div></div>
</div></body></html>"""

ITALIAN = """<html><body><div class="eli-subdivision" id="art_5"><p class="title-article-norm">Articolo 5</p>
<div class="norm"><span class="no-parag">1.  </span><div class="norm inline-element"><p class="norm">Sono vietate:</p>
<div class="grid-container grid-list"><div class="list grid-list-column-1"><span>a) </span></div><div class="grid-list-column-2"><p class="norm">manipolazione;</p></div></div>
<div class="grid-container grid-list"><div class="list grid-list-column-1"><span>b bis) </span></div><div class="grid-list-column-2"><p class="norm">materiale intimo;</p></div></div></div></div>
<div class="norm"><span class="no-parag">1 bis.  </span><div class="norm inline-element"><p class="norm">Ai fini della lettera b bis)...</p></div></div>
</div>
<div class="eli-subdivision" id="art_4"><p class="oj-ti-art">Articolo 4</p><p class="oj-normal">Si intende per:</p>
<p class="oj-normal">1) <span class="oj-bold">«dato personale»</span>: qualsiasi informazione;</p></div></body></html>"""


def _parse(tmp_path, text, name):
    f = tmp_path / f"{name}.xhtml"
    f.write_text(text, encoding="utf-8")
    return eurlex.parse(f)


def test_oj_layout(tmp_path):
    d = _parse(tmp_path, OJ, "32024R1689")
    assert d["kind"].tolist() == ["recital", "article", "article", "article", "annex"]
    rec = d.iloc[0]
    assert rec["number"] == "1" and rec["text"] == "The purpose of this Regulation is X."
    art3 = d[d["number"] == "3"].iloc[0]
    assert art3["paragraph"] == "" and art3["points"] == "1,2" and art3["chapter"] == "I" and art3["title"] == "Definitions"
    art5 = d[(d["kind"] == "article") & (d["number"] == "5")]
    assert art5["paragraph"].tolist() == ["1", "2"] and art5["points"].tolist() == ["a", ""]   # "2" found from the div id despite the typo
    anx = d[d["kind"] == "annex"].iloc[0]
    assert anx["number"] == "III" and anx["title"] == "ANNEX III - High-risk AI systems"


def test_consolidated_layout_marks_amendments(tmp_path):
    d = _parse(tmp_path, CONSOLIDATED, "02024R1689-20260727")
    assert d["paragraph"].tolist() == ["1", "1a", "2", "1"] and d["points"].tolist() == ["a,ba", "", "", ""]
    assert d["amended_by"].tolist() == ["32026R1744", "32026R1744", "", "32026R1744"]   # ▼B (base act) is no amendment; 5a is inserted whole
    assert d["chapter"].unique().tolist() == ["II"] and "▼" not in " ".join(d["text"])


def test_italian_latin_suffixes_and_inline_points(tmp_path):
    d = _parse(tmp_path, ITALIAN, "32016R0679")
    art5 = d[d["number"] == "5"]
    assert art5["paragraph"].tolist() == ["1", "1a"] and art5["points"].iloc[0] == "a,ba"
    assert d[d["number"] == "4"]["points"].iloc[0] == "1"


@pytest.mark.parametrize(("ref", "expected"), [("Art. 5(1)(ba)", True), ("Article 5(1a)", True), ("Art. 5", True), ("Art. 5(1)(zz)", False),
                                               ("Art. 5(3)", False), ("Art. 6", False)])
def test_exists(tmp_path, ref, expected):
    assert eurlex.exists(_parse(tmp_path, CONSOLIDATED, "02024R1689-20260727"), ref) is expected


def test_exists_numbered_definition(tmp_path):
    d = _parse(tmp_path, OJ, "32024R1689")
    assert eurlex.exists(d, "Art. 3(1)") and eurlex.exists(d, "Art. 3(2)") and not eurlex.exists(d, "Art. 3(3)")


def test_parse_citation():
    assert eurlex.parse_citation("Article 6(3)") == ("6", "3", "")
    assert eurlex.parse_citation("Art. 4a") == ("4a", "", "")
    with pytest.raises(ValueError):
        eurlex.parse_citation("Annex III")


@pytest.mark.parametrize(("celex", "articles"), [("02024R1689-20260727", 119), ("32024R1689", 113), ("32016R0679", 99)])
def test_real_acts_english_and_italian_align(celex, articles):
    if not all(eurlex.path(celex, lang).exists() for lang in ("en", "it")):
        pytest.skip(f"{celex} not cached in data/raw/eurlex")
    en, it = eurlex.load(celex), eurlex.load(celex, "it")
    assert en[en["kind"] == "article"]["number"].nunique() == articles
    assert (en["kind"] + en["number"] + "|" + en["paragraph"]).tolist() == (it["kind"] + it["number"] + "|" + it["paragraph"]).tolist()
    assert en["points"].tolist() == it["points"].tolist()
    assert not en.duplicated(["kind", "number", "paragraph"]).any()


def test_consolidated_ai_act_carries_the_omnibus():
    celex = "02024R1689-20260727"
    if not eurlex.path(celex).exists():
        pytest.skip(f"{celex} not cached")
    d = eurlex.load(celex)
    assert eurlex.exists(d, "Art. 5(1)(ba)") and eurlex.exists(d, "Art. 4a") and eurlex.exists(d, "Art. 6(1a)")
    art113 = " ".join(d[(d["kind"] == "article") & (d["number"] == "113")]["text"])
    assert "2 December 2027" in art113 and "2 August 2028" in art113
    assert set(",".join(d["amended_by"]).split(",")) - {""} == {"32026R1744"}


def test_exponent_kept_footnote_marker_dropped(tmp_path):
    doc = """<html><body><div class="eli-subdivision" id="art_51"><p class="title-article-norm">Article 51</p>
<div class="norm"><span class="no-parag">2.  </span><div class="norm inline-element"><p class="norm">greater than 10<span class="superscript">25</span>.
See note<span class="superscript">*1</span>.</p></div></div></div></body></html>"""
    text = _parse(tmp_path, doc, "02024R1689-20260727")["text"].iloc[0]
    assert "10^25." in text and "^*" not in text
