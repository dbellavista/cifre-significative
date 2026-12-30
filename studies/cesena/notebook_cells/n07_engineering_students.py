"""Cells of notebook 07_engineering_students (figures of post 06-bis, "Chi studia Ingegneria a Cesena")."""
from . import NOTEBOOKS, C, M

NOTEBOOKS["07_engineering_students"] = [
    (M, """# Who studies engineering in Cesena (`2010/11–2025/26`)

The computation behind the post [Chi studia Ingegneria a Cesena](https://danielebellavista.substack.com/p/chi-studia-ingegneria-a-cesena) (30 December 2026). Notebook 04 counts engineering and computing together; here they are split by course: how many students, how many women, where they come from, and what they do one year after the degree.

**Data**
- **Enrolments:** MUR, Ufficio di statistica, students by course, degree class, sex and municipality of the site (`core/sources/mur_ustat.py`), groups 10 (computing) and 12 (industrial and information engineering).
- **Origin, drop-outs, status after the degree:** University of Bologna, *Qualità: il Corso in cifre*, edition of 22 June 2026 (`core/sources/unibo_corsi.py`).
- **National comparison by degree class:** AlmaLaurea, *Condizione occupazionale dei Laureati*, surveys 2023–2025 (`core/sources/almalaurea.py`).
- **The new psychology building:** OpenCoesione, cycle 2021–2027.

The raw files are not redistributed: each module has a `fetch` (`uv run python -m cifresignificative.core.sources.<module>`; for MUR add `fetch`). UniBo updates its pages in place, so a later download gives another edition and the parser refuses it.

**Limits (stated before the results)**
- MUR publishes no course, class and sex cell below six students. Totals are floors, and shares of women have bounds, shown below.
- Percentages for single courses rest on small groups (tens to a couple of hundred people) and move from year to year.
- One campus, chosen in advance. Descriptive only, not causal."""),
    (C, '''from cifresignificative.core.sources import mur_ustat, opencoesione, unibo_corsi
from cifresignificative.studies.cesena.analysis import university as u

enrolments = mur_ustat.load_enrolments_by_sex()
eng = u.engineering(enrolments)  # all of Italy
ces = u.cesena(eng)
print(f"smallest published cell: {enrolments.students.min()}; years {ces.year.min()}-{ces.year.max()}; Cesena rows {len(ces)}")
ay = lambda y: f"{y}/{(y + 1) % 100:02d}"'''),
    (M, """## 1. Students by course

Computing and electronics are kept together over time: until 2018 one course covered both in its name, so a split backwards would be invented."""),
    (C, '''fam = u.family_students(ces)
display(fam.rename(index=ay).astype(int))
display(u.course_table(ces).round(1))
print(f"growth {ay(u.Y0)} to {ay(u.Y1)}: {(fam.Total[u.Y1] / fam.Total[u.Y0] - 1) * 100:.1f}%")

fig, ax = plt.subplots(figsize=(8, 4))
bottom = 0
for col, color in ((u.COMPUTING, ITALY_C), (u.BIOMEDICAL, EU_C), (u.NEW, "#7a5195")):
    ax.bar(fam.index, fam[col], bottom=bottom, color=color, label=col, width=.75)
    bottom = bottom + fam[col]
ax.axvline(u.Y_MOVE - .5, color="black", ls="--", lw=1)
ax.set_xticks([2010, 2015, 2020, 2025], [ay(y) for y in (2010, 2015, 2020, 2025)])
ax.set_title("Engineering and computing students, Cesena (dashed: new building, September 2018)"); ax.legend(loc="upper left"); ax.set_ylim(0, 2900)
plt.tight_layout(); plt.show()'''),
    (M, """### After the move to the new building

Change since 2018/19, the first year in the new building, and since 2017/18, the last one before it. The data cannot say whether the new courses would have opened in the old site too."""),
    (C, '''display(pd.DataFrame({f"since {ay(y)}": fam.loc[u.Y1] - fam.loc[y] for y in (2018, 2017)}).astype(int))'''),
    (M, """## 2. Women

`published` reads the missing cells as zero; `low` and `high` are the bounds when each cell published for one sex only hides 0 to 5 students of the other."""),
    (C, '''groups = {"Cesena, biomedical": ces[ces.biomedical], "Cesena, other courses": ces[~ces.biomedical], "Cesena, all": ces,
          "Italy, biomedical": eng[eng.biomedical], "Italy, other courses": eng[~eng.biomedical],
          "Cesena, computing and electronics only": ces[ces.family == u.COMPUTING],
          "Cesena, electronics": ces[ces.course_name.str.lower().str.contains("elettronic")]}
bounds = {k: u.women_share_bounds(v) for k, v in groups.items()}
display(pd.concat({k: b.loc[[y for y in (u.Y0, u.Y1) if y in b.index]].rename(index=ay) for k, b in bounds.items()}).round(1))

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
for ax, kind, color, low in ((axes[0], "biomedical", EU_C, 40), (axes[1], "other courses", ITALY_C, 0)):
    a, b = bounds[f"Cesena, {kind}"], bounds[f"Italy, {kind}"]
    ax.fill_between(a.index, a.low, a.high, color=color, alpha=.2, lw=0)
    ax.plot(a.index, a.published, color=color, lw=2.5, label="Cesena"); ax.plot(b.index, b.published, color=color, ls="--", label="Italy")
    ax.set_ylim(low, low + 25); ax.set_title(f"Women, {kind} (% of students)"); ax.legend()  # same scale, different start
plt.tight_layout(); plt.show()'''),
    (M, """Biomedical engineering elsewhere in the region, among the cities with at least a thousand university students:"""),
    (C, '''cities = u.university_cities(enrolments)
now = eng[(eng.year == u.Y1) & eng.comune_id.isin(cities)]
print(len(cities), "cities:", cities)
display(now[now.biomedical].groupby("comune_id").students.sum())'''),
    (M, """## 3. School, residence, drop-outs

Percent of the new students of 2025/26 (school and residence) and of those who enrolled in 2024/25 (drop-outs after the first year, course changes excluded). `_l` three-year degree, `_lm` second-level degree."""),
    (C, '''display(u.origin_table().round(1))
page = unibo_corsi.cells("isi_l")
print("computing, latest cohort first | technical schools", unibo_corsi.cohorts(page, "Istituti tecnici"), "| lyceums", unibo_corsi.cohorts(page, "Liceo classico, scientifico e linguistico"))'''),
    (M, """## 4. One year after the three-year degree

The UniBo page compares every course with class L-8 (information engineering). The computing course belongs to two classes, L-8 and L-31 (computer science), and each student chooses one, so L-31 is a needed second comparison. The public AlmaLaurea sheet leaves the joint status empty; it is rebuilt here: employment rate minus (share enrolled in a second-level degree × their employment rate). First the check: the same arithmetic against the figures UniBo prints."""),
    (C, '''check = u.rebuild_check()
display(check.round(2)); print("largest difference, points:", round(check.difference.abs().max(), 2))
three_year = ces[(ces.year == u.Y1) & ces.course_name.str.lower().str.contains("scienze informatiche") & ces.degree_class.isin(["L-8", "L-31"])]
print("computing, three-year students by class:", three_year.groupby("degree_class").students.sum().to_dict())
after = u.after_degree()
display(after.round(1))
display(u.work_only_by_year().round(1))

fig, ax = plt.subplots(figsize=(8, 3.2))
left = 0
for col, color, label in (("work", ITALY_C, "works, does not study"), ("both", "#8db8ea", "works and studies"), ("study", EU_C, "studies, does not work"), ("neither", PEER_C, "neither")):
    ax.barh(after.index[::-1], after[col][::-1], left=left, color=color, label=label)
    left = left + after[col][::-1]
ax.set_xlim(0, 100); ax.set_title("2024 graduates one year on (%)"); ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.4, -.12), fontsize=8)
plt.tight_layout(); plt.show()
print("second-level degrees, (course, class in Italy):", {k: unibo_corsi.outcomes(unibo_corsi.cells(k), second_level=True)["Lavora"] for k in ("isi_lm", "biomedica_lm")})'''),
    (M, """## 5. The new psychology building

Public money in the OpenCoesione data (release of 31 August 2026), nominal million euro. Payments do not measure the progress of the works."""),
    (C, '''psy = u.psychology_building(pd.read_parquet("data/processed/cesena/projects_2021_2027.parquet"), opencoesione.RAW_DIR / "progetti_esteso_EMR_2021-2027.zip")
print({k: round(psy[k] / 1e6, 1) for k in ("allocated_eur", "disbursed_eur", "cohesion_eur")}, "| largest project in Cesena:", bool(psy.largest_in_cesena))'''),
    (M, """## 6. Claims computed from the data

The figures of the post, computed in `analysis/claims.py` (`_engineering`). Not computed here, read on the sources cited in the post: the size and cost of the 2018 building, the floor area of the psychology building, the 1989 start of the computing degree, the share of students who changed course."""),
    (C, '''from cifresignificative.studies.cesena.analysis.claims import claims_for_notebook

with pd.option_context("display.max_rows", 200, "display.max_colwidth", 60):
    display(claims_for_notebook("07"))'''),
    (M, """## Takeaways

*Descriptive, not causal; one campus; enrolments 2010/11–2025/26, graduates of 2024 unless stated.*

1. **More students, partly in new courses.** From 1,442 to 2,217 in fifteen years (+54%). Since 2018/19 the increase is 477: 266 in the two courses opened in 2021/22, +232 in computing and electronics, −21 in biomedical. This coincides with the new building and does not show an effect of it.
2. **The average share of women (31%) describes almost no course.** Biomedical 60%, digital transformation management 53%, computing 17%, electronics 12% (up to 17% with the hidden cells). The same split is found in Italy: 59% in biomedical, 21% in the other courses.
3. **Women's shares rise in both groups.** Biomedical from 45% to 60%; the other courses from between 10.3% and 14.2% to between 19.1% and 19.9%. Whether Cesena moved closer to Italy in the other courses cannot be said within these bounds. Without the two new courses the share is 16%.
4. **Different schools, different regions.** Technical schools are 56% of new computing students and 19% of biomedical ones; lyceums 35% and 78%. In computing the order is the same in the three cohorts, but the previous one was closer (48% and 44%).
5. **After three years, computing graduates often work, biomedical ones continue.** 42% of the 2024 computing graduates work and do not study, against 11% in biomedical. The computing figure equals the national computer science class (42%) and is far above information engineering (17%): the choice of the comparison class decides the reading. For the 2022 and 2023 graduates the Cesena share was lower (24.7% and 39.5%), with class L-31 at about 43%.
6. **After the second-level degree the two courses look alike:** 95% and 94% work after one year, 94% in both national classes.

**Limits.** 85 computing graduates interviewed; small cohorts; the rebuilt status is within 0.3 points of the printed one; class L-31 includes old-system courses and only AlmaLaurea member universities, Cesena included; where graduates work is not measured."""),
]
