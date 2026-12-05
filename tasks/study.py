"""Study scaffolding and registry."""
from invoke import Context, task


@task(help={"private": "exclude the study from the public export", "report": "one comprehensive report instead of a post series",
            "editor": "who decides what the report omits (private studies only)"})
def new(c: Context, name: str, title: str, description: str, private: bool = False, report: bool = False, editor: str = "") -> None:
    """Scaffold a study from studies/_template: content folder, code package and a registry test."""
    flags = (" --private" if private else "") + (" --report" if report else "") + (f' --editor "{editor}"' if editor else "")
    c.run(f'uv run python scripts/new_study.py {name} "{title}" "{description}"{flags}', pty=True)


@task
def list(c: Context) -> None:
    """List the registered studies (name, status, title)."""
    c.run('uv run python -c "from cifresignificative.study import load_studies; [print(s.name, s.status, s.title, sep=\' | \') for s in load_studies().values()]"', pty=True)
