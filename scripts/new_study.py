"""Scaffold a new study: `uv run python scripts/new_study.py NAME "Title" "One-sentence question" [--private] [--report] [--editor WHO]`
(or `uv run inv study.new ...`).

Creates studies/NAME (copy of studies/_template with study.toml filled in), src/cifresignificative/studies/NAME/{__init__,analysis/__init__}.py
and tests/studies/NAME/test_registry.py. `--private` marks the study private (then list its three folders in `exclude` of
publish/manifest.toml: tests/tooling/test_export_public.py fails until you do); `--report` makes the deliverable one comprehensive
reports/report.md instead of a post series; `--editor` names who decides what the deliverable omits (private studies only).
Nothing outside those three folders is touched; add the files with `git add` before `inv publish.check`."""
import argparse
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME_RE = re.compile(r"[a-z][a-z0-9_]*")


REPORT = """# {title}

> Deliverable of a {visibility} study: one comprehensive report, no scheduled posts. Editor: {editor}.
> The editor decides what to omit: include every verified result and tag sensitive passages instead of cutting them.

## Sintesi

## Domande e metodo

## Risultati

## Limiti

## Decisioni per l'editore

Every passage tagged `<!-- review:KIND -->` (KIND: `names` identifies firms or people, `allegation` reports an unproven
judicial hypothesis, `press` rests on press reports only, `inference` is the author's reading), with a one-line note each.

## Controlli

Internal: sources and download dates, claims checked against `analysis/claims.py`, open checks.
"""


def scaffold(name: str, title: str, description: str, root: Path = ROOT, *, private: bool = False, report: bool = False, editor: str = "") -> list[Path]:
    if not NAME_RE.fullmatch(name):
        raise ValueError(f"study name must be a lowercase python identifier, got {name!r}")
    if editor and not private:
        raise ValueError("an external editor is only allowed for a private study")
    content, code, tests = root / "studies" / name, root / "src/cifresignificative/studies" / name, root / "tests/studies" / name
    for p in (content, code, tests):
        if p.exists():
            raise FileExistsError(f"{p} exists")
    shutil.copytree(root / "studies/_template", content, ignore=shutil.ignore_patterns("__pycache__"))
    toml = (content / "study.toml").read_text()
    toml = re.sub(r'^name = "template"', f'name = "{name}"', toml, flags=re.MULTILINE)
    toml = re.sub(r'^title = ".*?"', lambda _: f'title = {_q(title)}', toml, flags=re.MULTILINE)
    toml = re.sub(r'^description = ".*?"', lambda _: f'description = {_q(description)}', toml, flags=re.MULTILINE)
    toml = re.sub(r'^visibility = "public"', 'visibility = "private"' if private else 'visibility = "public"', toml, flags=re.MULTILINE)
    toml = re.sub(r'^deliverable = "series"', 'deliverable = "report"' if report else 'deliverable = "series"', toml, flags=re.MULTILINE)
    toml = re.sub(r'^editor = ""', lambda _: f'editor = {_q(editor)}', toml, flags=re.MULTILINE)
    (content / "study.toml").write_text(toml)
    if report:
        (content / "reports" / "report.md").write_text(REPORT.format(title=title, visibility="private" if private else "public", editor=editor or "the author"))
    readme = (content / "README.md").read_text().replace("<Study title>", title).replace("<name>", name)
    (content / "README.md").write_text(readme)
    (code / "analysis").mkdir(parents=True)
    (code / "__init__.py").write_text(f'"""{title}: study code (may import cifresignificative.core, never another study)."""\n')
    (code / "analysis" / "__init__.py").write_text('"""Pure statistics and loaders of this study; runners that write to data/processed live in experiments."""\n')
    tests.mkdir(parents=True)
    (tests / "test_registry.py").write_text(
        f'"""The study is registered and its code package imports."""\nfrom cifresignificative.study import load_studies\n\n\n'
        f'def test_{name}_is_registered():\n    s = load_studies()["{name}"]\n    assert s.title and s.notebooks.exists()\n\n\n'
        f'def test_{name}_package_imports():\n    import cifresignificative.studies.{name}.analysis  # noqa: F401\n'
    )
    return [content, code, tests]


def _q(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name"), ap.add_argument("title"), ap.add_argument("description")
    ap.add_argument("--private", action="store_true"), ap.add_argument("--report", action="store_true"), ap.add_argument("--editor", default="")
    a = ap.parse_args()
    for p in scaffold(a.name, a.title, a.description, private=a.private, report=a.report, editor=a.editor):
        print("created", p.relative_to(ROOT))
    if a.private:
        print(f"private study: add studies/{a.name}/**, src/cifresignificative/studies/{a.name}/** and tests/studies/{a.name}/** to `exclude` in publish/manifest.toml", file=sys.stderr)
