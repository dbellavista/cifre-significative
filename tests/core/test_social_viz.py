"""Social image helpers: figure counts and level lines must encode the numbers exactly; renders must keep clear of the edges."""
import re
import shutil

import pytest

from cifresignificative.core.viz import social as S


def _fills(svg_text: str) -> dict[str, int]:
    """Count filled figures (one circle per head) by color."""
    out: dict[str, int] = {}
    for c in re.findall(r'<circle [^>]*fill="(#[0-9a-f]{6}|none)"', svg_text):
        out[c] = out.get(c, 0) + 1
    return out


def test_people_grid_counts_runs_and_empty():
    counts = _fills(S.people_grid(0, 0, 10, [(59, S.BLUE), (17, S.ORANGE)]))
    assert counts == {S.BLUE: 59, S.ORANGE: 17, "none": 24}


def test_coin_grid_counts_runs_and_empty():
    counts = _fills(S.people_grid(0, 0, 10, [(93, S.BLUE), (7, S.ORANGE)], shape=S.coin))
    assert counts == {S.BLUE: 93, S.ORANGE: 7}
    assert _fills(S.people_grid(0, 0, 10, [(90, S.BLUE)], shape=S.coin)) == {S.BLUE: 90, "none": 10}


def test_people_grid_rejects_overflow():
    with pytest.raises(ValueError):
        S.people_grid(0, 0, 10, [(80, S.BLUE), (30, S.ORANGE)])


def test_level_follows_the_partial_row():
    # 59 of 100 bottom-up: five full rows plus 9 in the sixth, so the step is at x = 9 cells, between the tops of rows 6 and 5
    path, hi, lo = S.level(0, 0, 10, 59, S.BLUE, ext_l=0, ext_r=0)
    assert (hi, lo) == (40, 50) and "H90.0 V50.0" in path
    _, hi, lo = S.level(0, 0, 10, 60, S.BLUE)
    assert hi == lo == 40


def test_text_is_escaped():
    assert "&lt;5 &amp; più" in S.text(0, 0, "<5 & più", 10)


@pytest.mark.skipif(shutil.which("rsvg-convert") is None, reason="rsvg-convert not installed")
def test_render_checks_margins(tmp_path):
    ok = S.render(S.svg((200, 200), S.text(100, 100, "ok", 20)), tmp_path / "ok.png")
    assert ok.exists()
    with pytest.raises(AssertionError, match="edge"):
        S.render(S.svg((200, 200), '<rect x="0" y="90" width="30" height="20" fill="#ffffff"/>'), tmp_path / "bad.png")
