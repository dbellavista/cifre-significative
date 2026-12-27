"""`core` is the shared platform: it never imports a study (studies import `core`, not the reverse)."""
import ast
from pathlib import Path

from cifresignificative import core

CORE_DIR = Path(core.__file__).parent
STUDIES = "cifresignificative.studies"


def study_imports(source: str, module: str) -> list[str]:
    """Study modules imported anywhere in `source` (top level or inside a function), as `line: module`."""
    package = module.split(".")[:-1]
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = ".".join([*package[: len(package) - node.level + 1], node.module or ""]).strip(".") if node.level else node.module or ""
            names = [base, *(f"{base}.{a.name}" for a in node.names)]
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in {"import_module", "__import__"}:
            names = [a.value for a in node.args[:1] if isinstance(a, ast.Constant) and isinstance(a.value, str)]
        else:
            continue
        found += [f"{node.lineno}: {n}" for n in names if n == STUDIES or n.startswith(STUDIES + ".")]
    return found


def test_core_never_imports_a_study():
    offenders = {}
    for path in sorted(CORE_DIR.rglob("*.py")):
        rel = path.relative_to(CORE_DIR.parent)
        module = "cifresignificative." + ".".join(rel.with_suffix("").parts)
        if hits := study_imports(path.read_text(encoding="utf-8"), module):
            offenders[str(rel)] = hits
    assert not offenders, f"core imports a study (move the shared piece to core): {offenders}"


def test_study_imports_are_detected():
    """The check itself: absolute, `from ... import`, relative, lazy and `import_module` forms are all caught."""
    source = (
        "import cifresignificative.studies.cesena\n"
        "from cifresignificative.studies.cesena.analysis import claims\n"
        "from cifresignificative import studies\n"
        "from ...studies.cesena import analysis\n"
        "def f():\n"
        "    from cifresignificative.studies import cesena\n"
        "    import importlib\n"
        "    importlib.import_module('cifresignificative.studies.cesena')\n"
        "from cifresignificative.core.countries import EU27\n"
        "from . import style\n"
    )
    lines = sorted({int(h.split(":")[0]) for h in study_imports(source, "cifresignificative.core.viz.style")})
    assert lines == [1, 2, 3, 4, 6, 8]
