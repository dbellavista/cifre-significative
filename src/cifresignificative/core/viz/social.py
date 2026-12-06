"""SVG building blocks for social images (Instagram carousels 4:5, TikTok/Stories 9:16), rendered to PNG with rsvg-convert.

Same dark background and blue/orange pair as the publication covers. Shapes encode checked numbers (one figure per person
out of 100, a level line at a count), so a reader can count them; study generators compute the values and compose slides.
The palette is repeated here because `core.viz.style` imports a study and `core` must not.
"""
import shutil
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image

BLUE, ORANGE = "#2a78d6", "#eb6834"  # same as core.viz.style ITALY_C / EU_C
BG, FG, DIM, MUTED, FAINT, PANEL = "#14181f", "#ffffff", "#9aa3b2", "#6b7384", "#2b3240", "#1d2330"
FONT = "Inter, DejaVu Sans, sans-serif"
FEED, STORY = (1080, 1350), (1080, 1920)  # Instagram 4:5 portrait; TikTok, Reels and Stories 9:16


def text(x: float, y: float, s: str, size: float, color: str = FG, weight: int = 400, anchor: str = "middle", extra: str = "") -> str:
    """One line of text, `y` is the baseline; the string is XML-escaped."""
    return f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}" {extra}>{escape(s)}</text>'


def lines(x: float, y: float, rows: list[str], size: float, gap: float, **kw) -> str:
    """Several lines with a fixed line distance."""
    return "".join(text(x, y + i * gap, r, size, **kw) for i, r in enumerate(rows))


def svg(size: tuple[int, int], body: str) -> str:
    w, h = size
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}"><rect width="{w}" height="{h}" fill="{BG}"/>{body}</svg>'


def footer(w: float, y: float, source: str, brand: str = "Cifre significative") -> str:
    """Brand and source, centred; `y` is the brand baseline."""
    return text(w / 2, y, brand, 26, DIM, 500) + text(w / 2, y + 34, source, 20, MUTED)


def person(cx: float, cy: float, s: float, color: str | None) -> str:
    """A minimal figure (head and shoulders) in a cell of size `s`; `color=None` draws an empty outline."""
    head = (cx, cy - s * 0.30, s * 0.16)
    body = f"M{cx - s * 0.26:.1f},{cy + s * 0.38:.1f} Q{cx - s * 0.26:.1f},{cy - s * 0.08:.1f} {cx:.1f},{cy - s * 0.08:.1f} Q{cx + s * 0.26:.1f},{cy - s * 0.08:.1f} {cx + s * 0.26:.1f},{cy + s * 0.38:.1f} Z"
    paint = f'fill="{color}"' if color else f'fill="none" stroke="{FAINT}" stroke-width="{s * 0.05:.1f}"'
    return f'<circle cx="{head[0]:.1f}" cy="{head[1]:.1f}" r="{head[2]:.1f}" {paint}/><path d="{body}" {paint}/>'


def coin(cx: float, cy: float, s: float, color: str | None) -> str:
    """A coin with the euro sign in a cell of size `s`, for money out of 100; `color=None` draws an empty outline."""
    r = s * 0.40
    if color is None:
        return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="none" stroke="{FAINT}" stroke-width="{s * 0.05:.1f}"/>' + text(cx, cy + s * 0.17, "€", s * 0.46, FAINT, 700)
    return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{color}"/>' + text(cx, cy + s * 0.17, "€", s * 0.46, BG, 700)


def people_grid(x0: float, y0: float, s: float, runs: list[tuple[int, str]], total: int = 100, cols: int = 10, shape=person) -> str:
    """`total` figures filled bottom-up, row by row from the left, like a rising level; `runs` are consecutive (count, color) blocks, the rest is empty.
    `shape(cx, cy, s, color)` draws one unit: `person` by default, `coin` for euro."""
    if sum(k for k, _ in runs) > total or any(k < 0 for k, _ in runs):
        raise ValueError(f"runs {runs} do not fit in {total}")
    colors = [c for k, c in runs for _ in range(k)] + [None] * (total - sum(k for k, _ in runs))
    rows = -(-total // cols)
    return "".join(shape(x0 + (i % cols) * s + s / 2, y0 + (rows - 1 - i // cols) * s + s / 2, s, c) for i, c in enumerate(colors))


def level(x0: float, y0: float, s: float, k: int, color: str, total: int = 100, cols: int = 10, ext_l: float = 10, ext_r: float = 10) -> tuple[str, float, float]:
    """Dashed stepped line on the exact boundary after the k-th figure of `people_grid`; returns the path, its highest and its lowest y."""
    rows = -(-total // cols); full, rem = divmod(k, cols); top = lambda r: y0 + (rows - 1 - r) * s
    if rem == 0:
        y = top(full - 1); d, hi, lo = f"M{x0 - ext_l:.1f},{y:.1f} H{x0 + cols * s + ext_r:.1f}", y, y
    else:
        hi, lo = top(full), top(full - 1); d = f"M{x0 - ext_l:.1f},{hi:.1f} H{x0 + rem * s:.1f} V{lo:.1f} H{x0 + cols * s + ext_r:.1f}"
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="4" stroke-dasharray="10 7"/>', hi, lo


def render(svg_text: str, png: Path, margin: int = 40) -> Path:
    """Render the SVG to `png` with rsvg-convert (the SVG is not kept) and check that nothing is drawn within `margin` px of the edges."""
    exe = shutil.which("rsvg-convert")
    if exe is None:
        raise RuntimeError("rsvg-convert not found: install librsvg (brew install librsvg)")
    png.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([exe, "-o", str(png)], input=svg_text.encode(), check=True)
    check_margins(png, margin)
    return png


def check_margins(png: Path, margin: int) -> None:
    """Fail if any pixel in the outer band differs from the background: text cut by the edge or by a platform crop."""
    px = np.asarray(Image.open(png).convert("RGB"), dtype=int); h, w, _ = px.shape; bg = np.array([int(BG[i:i + 2], 16) for i in (1, 3, 5)])
    for box in [(0, 0, w, margin), (0, h - margin, w, h), (0, 0, margin, h), (w - margin, 0, w, h)]:
        x0, y0, x1, y1 = box
        if (np.abs(px[y0:y1, x0:x1] - bg).max(axis=-1) > 8).any():
            raise AssertionError(f"{png.name}: something is drawn within {margin} px of the edge {box}")
