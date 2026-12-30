"""Engineering and computing students at the Cesena campus: courses, women, origin, status one year after the degree (post 06-bis, notebook 07).

Enrolments come from the MUR files with the split by sex (`mur_ustat.load_enrolments_by_sex`), groups 10 (computing) and 12 (industrial and
information engineering). MUR publishes no course-class-sex cell below six, so shares of women have bounds (`women_share_bounds`).
Descriptive only: a course opened after the move to the new building is not evidence that the building brought its students.
"""
import re
from pathlib import Path

import pandas as pd

from cifresignificative.core.geo import CESENA, COMUNI_BY_ID
from cifresignificative.core.sources import (
    almalaurea,
    mur_ustat,
    opencoesione,
    unibo_corsi,
)
from cifresignificative.core.sources.mur_ustat import SUPPRESSION_FLOOR

GROUPS = (10, 12)
Y0, Y_MOVE, Y1 = 2010, 2018, 2025  # first year of the academic year; the new building opened in September 2018
COMPUTING, BIOMEDICAL, NEW = "Computing and electronics", "Biomedical", "Courses opened in 2021/22"
COURSES = {  # label: pattern in the course name (every course of the campus in 2025/26 matches exactly one)
    "Ingegneria e scienze informatiche": "scienze informatiche", "Ingegneria biomedica": "biomed", "Ingegneria elettronica": "elettronic",
    "Tecnologie dei sistemi informatici": "sistemi informatici", "Digital transformation management": "digital",
}


def course_family(name: str) -> str:
    """Family of a course. Computing and electronics stay together: until 2018 one L-8 course covered both ("Ingegneria Elettronica, Informatica e Telecomunicazioni")."""
    n = name.lower()
    if re.search("biomed|bioing|bioeng", n):
        return BIOMEDICAL
    return NEW if re.search("tecnologie dei sistemi informatici|digital transformation", n) else COMPUTING


def engineering(enrolments: pd.DataFrame) -> pd.DataFrame:
    """Rows of groups 10 and 12, all of Italy, with `family` and `biomedical`."""
    d = enrolments[enrolments.group_id.isin(GROUPS)].copy()
    d["family"] = d.course_name.map(course_family)
    d["biomedical"] = d.family == BIOMEDICAL
    return d


def family_students(d: pd.DataFrame) -> pd.DataFrame:
    """Students by year and family, with the total."""
    out = d.pivot_table(index="year", columns="family", values="students", aggfunc="sum").reindex(columns=[COMPUTING, BIOMEDICAL, NEW]).fillna(0)
    out["Total"] = out.sum(axis=1)
    return out


def course_table(d: pd.DataFrame, year: int = Y1) -> pd.DataFrame:
    """Students, women and women's share of each course of `COURSES` (three-year and second-level together). Raises when a course is left out or counted twice."""
    now = d[d.year == year]
    rows = {}
    for label, pat in COURSES.items():
        c = now[now.course_name.str.lower().str.contains(pat)]
        rows[label] = {"students": c.students.sum(), "women": c[c.sex == "F"].students.sum()}
    out = pd.DataFrame(rows).T
    if out.students.sum() != now.students.sum():
        raise ValueError(f"the courses hold {out.students.sum()} students of {now.students.sum()}")
    out["women_pct"] = out.women / out.students * 100
    return out


def women_share_bounds(d: pd.DataFrame) -> pd.DataFrame:
    """Women's share by year in percent: as published, with its lowest and highest value given the suppression floor, and the cells without women.

    A course-class cell published for one sex only hides 0 to `SUPPRESSION_FLOOR - 1` students of the other sex. `published` reads them as zero.
    Cells below the floor for both sexes have no row and cannot be seen.
    """
    d = d.assign(course_name=d.course_name.str.casefold().str.split().str.join(" "))  # one course can differ in capitals between its two sex rows
    q = d.pivot_table(index=["year", "university_id", "comune_id", "group_id", "degree_class", "course_name"], columns="sex", values="students", aggfunc="sum").reindex(columns=["F", "M"])
    g = q.fillna(0).assign(no_women=q.F.isna(), no_men=q.M.isna()).groupby("year").sum()
    h = SUPPRESSION_FLOOR - 1
    return pd.DataFrame({
        "published": g.F / (g.F + g.M) * 100, "low": g.F / (g.F + g.M + h * g.no_men) * 100,
        "high": (g.F + h * g.no_women) / (g.F + g.M + h * g.no_women) * 100, "cells_without_women": g.no_women,
    })


def university_cities(enrolments: pd.DataFrame, year: int = Y1, minimum: int = 1000) -> list[str]:
    """Study municipalities with at least `minimum` students of any subject in `year`."""
    s = enrolments[(enrolments.year == year) & enrolments.comune_id.isin(COMUNI_BY_ID)].groupby("comune_id").students.sum()
    return sorted(s[s >= minimum].index)


def origin_table() -> pd.DataFrame:
    """New students of each course (enrolled 2025/26: school, residence) and drop-outs after the first year (enrolled 2024/25), in percent, from the UniBo pages."""
    labels = {"technical_school": "Istituti tecnici", "lyceum": "Liceo classico, scientifico e linguistico", "other_region": "Residenti in altre regioni italiane",
              "abroad": "Residenti all'estero", "dropped_out": "Abbandonano gli studi"}
    rows = {}
    for key in unibo_corsi.COURSES:
        page = unibo_corsi.cells(key)
        rows[key] = {c: unibo_corsi.cohorts(page, lab)[0] if key.endswith("_l") or c not in ("technical_school", "lyceum") else float("nan") for c, lab in labels.items()}
    return pd.DataFrame(rows).T


def after_degree() -> pd.DataFrame:
    """Status of the 2024 three-year graduates one year on, in percent: two Cesena courses and the two national classes the computing course belongs to.

    Courses and class L-8 as printed on the UniBo pages; class L-31, which the pages do not show, rebuilt from the AlmaLaurea sheets.
    """
    isi, bio = (unibo_corsi.outcomes(unibo_corsi.cells(k)) for k in ("isi_l", "biomedica_l"))
    lab = {"work": unibo_corsi.WORK, "both": unibo_corsi.BOTH, "study": unibo_corsi.STUDY}
    rows = {"Computing, Cesena": {c: isi[x][0] for c, x in lab.items()}, "Italy, class L-31 (computer science)": {c: almalaurea.status(2025, "L-31")[c] for c in lab},
            "Biomedical, Cesena": {c: bio[x][0] for c, x in lab.items()}, "Italy, class L-8 (information engineering)": {c: isi[x][1] for c, x in lab.items()}}
    out = pd.DataFrame(rows).T
    out["neither"] = 100 - out.sum(axis=1)
    return out


def work_only_by_year() -> pd.DataFrame:
    """Share that works and does not study one year on, by year of the degree: the Cesena computing course and class L-8 (UniBo page), class L-31 (rebuilt)."""
    page = unibo_corsi.cells("isi_l")
    rows = {}
    for back in (2, 1, 0):
        course, l8 = unibo_corsi.outcomes(page, back=back)[unibo_corsi.WORK]
        y = unibo_corsi.LAST_DEGREE_YEAR - back
        rows[y] = {"Computing, Cesena": course, "Class L-8": l8, "Class L-31": almalaurea.status(y + 1, "L-31")["work"]}
    return pd.DataFrame(rows).T


def rebuild_check() -> pd.DataFrame:
    """The rebuilt status against the figures printed by UniBo wherever both exist (percent and difference in points)."""
    page, rows = unibo_corsi.cells("isi_l"), []
    lab = {"work": unibo_corsi.WORK, "both": unibo_corsi.BOTH, "study": unibo_corsi.STUDY}
    for survey, key, col in ((2025, "isi", 0), (2025, "L-8", 1), (2024, "L-8", 1), (2023, "L-8", 1)):
        printed, built = unibo_corsi.outcomes(page, back=2025 - survey), almalaurea.status(survey, key)
        rows += [{"graduates": survey - 1, "selection": key, "status": c, "printed": printed[x][col], "rebuilt": built[c]} for c, x in lab.items()]
    out = pd.DataFrame(rows)
    out["difference"] = out.rebuilt - out.printed
    return out


def psychology_building(projects: pd.DataFrame, raw_zip: Path) -> pd.Series:
    """The new psychology building in the OpenCoesione 2021-2027 projects: public money allocated, paid, and the part from cohesion funds (euro, nominal). Payments are not progress of the works."""
    row = projects[(projects.comune_id == CESENA) & projects.title.str.contains("Dipartimento Psicologia", na=False)]
    if len(row) != 1:
        raise ValueError(f"{len(row)} projects match the psychology building")
    out = row.iloc[0]
    cost = opencoesione.cohesion_cost(raw_zip, {out.project_id})
    if len(cost) != 1:
        raise ValueError(f"{len(cost)} raw rows for project {out.project_id}")
    return pd.Series({"allocated_eur": out.allocated_eur, "disbursed_eur": out.disbursed_eur, "cohesion_eur": cost.iloc[0], "largest_in_cesena": out.allocated_eur == projects[projects.comune_id == CESENA].allocated_eur.max()})


def raw_data_present() -> bool:
    """True when the MUR files and the saved UniBo and AlmaLaurea pages are all on disk."""
    pages = [unibo_corsi.RAW_DIR / f"{k}.html" for k in unibo_corsi.COURSES] + [almalaurea.RAW_DIR / f"{n}.html" for p in almalaurea.SHEETS.values() for n in p]
    return all(p.exists() for p in pages + [mur_ustat.RAW_DIR / f for f in mur_ustat.FILES if f.startswith("iscritti")])


def cesena(d: pd.DataFrame) -> pd.DataFrame:
    return d[d.comune_id == CESENA]
