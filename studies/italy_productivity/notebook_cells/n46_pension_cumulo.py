"""Cells of notebook 46_pension_cumulo (post 07.1, second of the pension series)."""
from . import NOTEBOOKS, C, M

NOTEBOOKS["46_pension_cumulo"] = [
    (M, ("# 46 - Pensioners and pensions: the cumulo (post 07.1)\n"
        "How many pensioners receive more than one pension, of which types, and how much each part is worth; whether that changed since 2008; how Italy compares with the other EU members; "
        "the rules that limit the cumulo of a survivors' pension; and how the regions differ.\n\n"
        "Sources: Casellario centrale dei pensionati, INPS osservatori 415 (old age), 410 (survivors), 414 (invalidity), 411 (assistance), pensioners with only that type or in cumulo with other types, "
        "2021-2025 by sex, area, region and class of pension income (`inps_pensioni.parquet`; some years refused for confidentiality); Istat-INPS reports 2008-2022, shares by number of pensions "
        "(`data/external/casellario_cumulo_series.csv`, transcribed with page); ESSPROS pension beneficiaries by type (`spr_pns_ben`); for the regions also the Casellario by region, INPS pensions topped up to the minimum "
        "and Eurostat NUTS2 population 65+ and employed (`pensions_esspros.parquet`). Benchmark = median of the other 26 members. Descriptive: nothing here says why people combine pensions.")),
    (C, '''from cifresignificative.studies.italy_productivity.analysis import pensions as P
d = P.load_esspros(); e = pd.read_parquet(P.ESSPROS); ip = pd.read_parquet(P.INPS); Y = 2025
print("cumulo tables:", sorted(t for t in ip.table.unique() if t.startswith("cumulo_")))'''),
    (M, ("## 1. Pensioners and pensions since 2008\n"
        "A pensioner is a person; a pension is one benefit paid. Istat-INPS reports give the shares of pensioners with one, two, three or more pensions (any type: two old-age pensions from two funds also count as two). "
        "The INPS tables of the next sections count instead people who combine *different types* (old age, survivors, invalidity, assistance).")),
    (C, '''H = P.cumulo_series(); display(H)
S = P.pensioners_series(ip); print("benefits per pensioner:", S.benefits_per_pensioner.dropna().round(2).to_dict())
print(f"one pension: {H.one_pct.dropna().min():.1f}-{H.one_pct.dropna().max():.1f}% over {H.one_pct.dropna().index.min()}-{H.one_pct.dropna().index.max()}; two or more 2008 {100 - H.loc[2008, 'one_pct']:.1f}%, 2022 {100 - H.loc[2022, 'one_pct']:.1f}%")
print(f"women among pensioners with two pensions: 2012 {H.loc[2012, 'women_among_two_pct']:.1f}%, 2022 {H.loc[2022, 'women_among_two_pct']:.1f}%")
fig, ax = plt.subplots(figsize=(6.4, 3.6)); h = H.dropna(subset=["one_pct"])
ax.plot(h.index, 100 - h.one_pct, color=ITALY_C, lw=2.6, marker="o", label="two or more pensions"); ax.plot(h.dropna(subset=["three_plus_pct"]).index, h.three_plus_pct.dropna(), color=EU_C, lw=2, marker="o", label="three or more")
ax.set(ylim=(0, 40), ylabel="% of pensioners", title="One pensioner in three receives more than one pension"); ax.legend(frameon=False); fig.tight_layout(); save(fig, "46_cumulo_series")'''),
    (M, ("## 2. Who combines which types (2025)\n"
        "For each type, its recipients split into those who receive only that type (one or more pensions of it) and those who also receive another type. "
        "A person in cumulo appears in the table of each type they receive, so the four tables overlap.")),
    (C, '''rows = []
for k in P.CUMULO_TYPES:
    s = P.cumulo_summary(ip, k, "sesso", year=Y); tot = s.sum()
    for sex, r in [*s.iterrows(), ("Totale", tot)]:
        share = r.in_cumulo / r.recipients * 100
        rows.append({"type": k, "sex": sex, "recipients_m": r.recipients / 1e6, "in_cumulo_m": r.in_cumulo / 1e6, "cumulo_pct": share})
T2 = pd.DataFrame(rows); display(T2.round(2))
for k in P.CUMULO_TYPES:
    print(k, "in cumulo, %:", {y: round(P.cumulo_summary(ip, k, "sesso", year=y).pipe(lambda s: s.in_cumulo.sum() / s.recipients.sum() * 100), 1) for y in range(2021, Y + 1)})
v = P.cumulo_summary(ip, "vecchiaia", "sesso", year=Y); sv = P.cumulo_summary(ip, "superstiti", "sesso", year=Y)
print(f"old-age pensioners in cumulo: women {v.loc['Femmine', 'in_cumulo'] / 1e6:.2f} m ({v.loc['Femmine', 'cumulo_pct']:.1f}%), men {v.loc['Maschi', 'in_cumulo'] / 1e6:.2f} m ({v.loc['Maschi', 'cumulo_pct']:.1f}%)")
print(f"survivors' pensions: women {sv.loc['Femmine', 'recipients'] / 1e6:.2f} m recipients ({sv.loc['Femmine', 'recipients'] / sv.recipients.sum() * 100:.1f}%), {sv.loc['Femmine', 'cumulo_pct']:.1f}% in cumulo; men {sv.loc['Maschi', 'recipients'] / 1e6:.2f} m, {sv.loc['Maschi', 'cumulo_pct']:.1f}%")
fig, ax = plt.subplots(figsize=(6.6, 3.6)); lab = {"vecchiaia": "old age", "superstiti": "survivors", "invalidita": "invalidity", "assistenza": "assistance"}
t = T2[T2.sex != "Totale"].pivot(index="type", columns="sex", values="cumulo_pct").loc[list(P.CUMULO_TYPES)]; yy = np.arange(len(t))
ax.barh(yy + 0.2, t.Femmine, 0.4, color=ITALY_C, label="women"); ax.barh(yy - 0.2, t.Maschi, 0.4, color=EU_C, label="men"); ax.set_yticks(yy, [lab[k] for k in t.index]); ax.invert_yaxis()
ax.set(xlabel=f"% of recipients who also receive another type, {Y}", title="Survivors' pensions rarely come alone"); ax.legend(frameon=False); fig.tight_layout(); save(fig, "46_cumulo_by_type_sex")'''),
    (M, ("## 3. What each part is worth (2025)\n"
        "Mean gross yearly amounts per person: the pension of this type and the other pensions, for people in cumulo; the pension of this type for people with only that type. "
        "Osservatorio 410 gives no amount of the survivors' type itself: it is total pension income minus the other types.")),
    (C, '''rows = []
for k in ("vecchiaia", "superstiti"):
    s = P.cumulo_summary(ip, k, "sesso", year=Y)
    for sex, r in s.iterrows(): rows.append({"type": k, "sex": sex, "only_type": r.eur_type_only, "cumulo_type": r.eur_type_cumulo, "cumulo_other": r.eur_other_cumulo, "cumulo_total": r.eur_type_cumulo + r.eur_other_cumulo})
T3 = pd.DataFrame(rows).set_index(["type", "sex"]); display(T3.round(0))
w = T3.loc[("vecchiaia", "Femmine")]; m = T3.loc[("vecchiaia", "Maschi")]
print(f"women with an old-age pension: only that type {w.only_type:,.0f} EUR a year; in cumulo own {w.cumulo_type:,.0f} + other {w.cumulo_other:,.0f} = {w.cumulo_total:,.0f}")
print(f"men with an old-age pension: only that type {m.only_type:,.0f}; in cumulo own {m.cumulo_type:,.0f} + other {m.cumulo_other:,.0f} = {m.cumulo_total:,.0f}")
f = T3.loc[("superstiti", "Femmine")]; print(f"women with a survivors' pension: only that type {f.only_type:,.0f}; in cumulo survivors' {f.cumulo_type:,.0f} + other {f.cumulo_other:,.0f} = {f.cumulo_total:,.0f}")
fig, ax = plt.subplots(figsize=(6.6, 3.4)); bars = [("women, old age only", w.only_type, 0), ("women, old age + other", w.cumulo_type, w.cumulo_other), ("men, old age only", m.only_type, 0), ("men, old age + other", m.cumulo_type, m.cumulo_other)]
yy = np.arange(len(bars)); ax.barh(yy, [b[1] / 1e3 for b in bars], color=ITALY_C, label="old-age pension"); ax.barh(yy, [b[2] / 1e3 for b in bars], left=[b[1] / 1e3 for b in bars], color=PEER_C, label="other pensions")
ax.set_yticks(yy, [b[0] for b in bars]); ax.invert_yaxis(); ax.set(xlabel=f"thousand EUR a year, gross, {Y}", title="Women's own pension is smaller; the cumulo closes part of the gap"); ax.legend(frameon=False, loc="upper right"); fig.tight_layout(); save(fig, "46_cumulo_amounts")'''),
    (M, ("## 4. Does the cumulo lift income? Classes of pension income\n"
        "INPS classes of total pension income a month (gross yearly / 12), only this type against cumulo; old age 2023 and 2024 and age classes are refused. "
        "A class is total income, so it cannot say what income would be without the other pension.")),
    (C, '''for k, yrs in (("superstiti", (2021, Y)), ("vecchiaia", (2021, 2022, Y))):
    for yr in yrs:
        c = P.cumulo_classes(ip, k, yr)
        print(f"{k} {yr}: below 1,000 EUR a month only {c.only.iloc[:4].sum():.1f}% / cumulo {c.cumulo.iloc[:4].sum():.1f}%; below 2,000 only {c.only.iloc[:8].sum():.1f}% / cumulo {c.cumulo.iloc[:8].sum():.1f}%")
C4 = P.cumulo_classes(ip, "superstiti", Y); display(C4.round(1))
fig, ax = plt.subplots(figsize=(7, 3.6)); xx = np.arange(len(C4))
ax.bar(xx - 0.2, C4.only, 0.4, color=PEER_C, label="survivors' pension only"); ax.bar(xx + 0.2, C4.cumulo, 0.4, color=ITALY_C, label="with other pensions")
ax.set_xticks(xx, [i.replace("Fino a ", "<").replace(" ed oltre", "+") for i in C4.index], rotation=60, fontsize=7); ax.set(ylabel="% of recipients", xlabel=f"pension income a month, EUR gross, {Y}", title="Survivors' pension alone is small (classes widen above 2,500)")
ax.legend(frameon=False); fig.tight_layout(); save(fig, "46_survivors_income_classes")'''),
    (M, ("## 5. The rules that limit the cumulo of a survivors' pension\n"
        "The survivor receives a share of the deceased's pension: 60% to the spouse alone, 80% with one child, 100% with two or more (law 903/1965 art. 22 as amended; INPS). "
        "The share is cut when the survivor's other income (subject to IRPEF, the survivors' pension itself excluded) exceeds 3, 4 or 5 times the yearly minimum pension: by 25%, 40% and 50% "
        "(law 8 August 1995 n. 335, art. 1 c. 41 and table F; after a cut the pension is never below what it would be at the top of the previous band); not when the household includes minor, student or disabled children; since the Constitutional Court ruling 162/2022 the cut cannot exceed the other income. "
        "The yearly minimum pension is 7,844.20 EUR in 2025 (603.40 a month x 13, INPS circular 23/2025). The INPS classes are of pension income only, so they bound, not count, the cuts.")),
    (C, '''MIN = 603.40 * 13; print(f"minimum pension 2025: {603.40:.2f} EUR a month, {MIN:,.2f} a year"); thr = {k: k * MIN for k in (3, 4, 5)}; print("thresholds, EUR a year:", {k: round(v, 2) for k, v in thr.items()}, "| a month over 12:", {k: round(v / 12, 2) for k, v in thr.items()})
c = P.cumulo_classes(ip, "superstiti", Y); n = P.cumulo(ip, "superstiti", "importo", Y).groupby("cum")["count"].sum()
print(f"survivors in cumulo with total pension income below 2,000 EUR a month (3 x the yearly minimum / 12 = {thr[3] / 12:,.0f}; the minimum itself is paid 13 times): {c.cumulo.iloc[:8].sum():.1f}%, about {c.cumulo.iloc[:8].sum() / 100 * n[True] / 1e6:.2f} m people; "
      f"for almost all of them other pensions alone stay below the first threshold, so only other income (work, rents) can cut their survivors' pension")'''),
    (M, ("## 6. Italy against Europe (ESSPROS)\n"
        "ESSPROS counts each person once within a type: (old-age + disability + survivors recipients) / persons with any pension is the number of types per pensioner (1 = nobody combines types). "
        "The share of survivors' recipients who also receive an old-age pension is (OLD_TOT + SRV - OLD_SRV) / SRV. Rank 1 = highest.")),
    (C, '''for y in (2008, 2015, 2024):
    o = P.type_overlap(d, y); print(y, "types per pensioner", {k: round(v, 3) for k, v in P.vs_others(o.types_per_pensioner).items()}, "| survivors with old age %", {k: round(v, 1) for k, v in P.vs_others(o.survivors_with_old_age_pct).items()})
for sex in ("F", "M"):
    o = P.type_overlap(d, 2024, sex); print(sex, 2024, "types per pensioner", {k: round(v, 3) for k, v in P.vs_others(o.types_per_pensioner).items()})
o = P.type_overlap(d, 2024); print("highest 2024:", o.types_per_pensioner.sort_values(ascending=False).round(3).head(8).to_dict())
# Sensitivity: the persons with any pension (TOTAL) include the recipients of early retirement for labour-market reasons (ERLM), a fourth type the numerator above leaves out
erlm = P.beneficiaries_by_type(d).xs(2024).ERLM; print("ERLM recipients 2024:", erlm[erlm > 0].astype(int).sort_values(ascending=False).to_dict())
for sex in ("T", "F", "M"):
    o4 = P.type_overlap(d, 2024, sex, early_labour=True); print(sex, 2024, "types per pensioner with ERLM in the numerator", {k: round(v, 3) for k, v in P.vs_others(o4.types_per_pensioner).items()})
o4 = P.type_overlap(d, 2024, early_labour=True); print("highest 2024 with ERLM:", o4.types_per_pensioner.sort_values(ascending=False).round(3).head(8).to_dict())'''),
    (M, ("### How much does the cumulo add to spending per pensioner? (the question of post 07)\n"
        "Post 07 ranks Italy 2nd for old-age spending per old-age pensioner (ESSPROS, % of GDP per head). Two channels could lift it. "
        "(a) Several pensions of the same type: a person counts once while all their old-age pensions are in the spending; ESSPROS counts persons, not pensions, so other countries are unknown. "
        "Upper bound for Italy: divide by the Casellario old-age pensions per old-age pensioner (as if every extra pension were removed and worth an average pension; others left as they are). "
        "(b) Different types: they do not enter the old-age measure; in old age + survivors (persons with either, counted once) they do. Spending per type received, (OLD_TOT + SRV) in the denominator, "
        "is the same spending as if nobody combined the two types.")),
    (C, '''f = P.old_age_factors(d, panel, 2024); print("old-age spending per pensioner, % GDP per head:", P.vs_others(f.per_benef_pct_gdppc), f.per_benef_pct_gdppc.sort_values(ascending=False).round(1).head(4).to_dict())
pt = ip[(ip.year == Y) & (ip.table == "prest_tipo_sesso")].groupby("tipo")["count"].sum(); per_old = pt["Vecchiaia"] / P.cumulo_summary(ip, "vecchiaia", "sesso", year=Y).recipients.sum()
print(f"(a) Casellario {Y}: {per_old:.3f} old-age pensions per old-age pensioner; upper bound without the extra pensions {f.loc[ITALY, 'per_benef_pct_gdppc'] / per_old:.1f}% of GDP per head")
pp = P.per_person_vs_per_type(d, panel, 2024)
for c in pp.columns: print(f"(b) {c}:", {k: round(v, 3) for k, v in P.vs_others(pp[c]).items()})
print("per type, highest:", pp.per_type_pct_gdppc.sort_values(ascending=False).round(1).head(4).to_dict())
print(f"Italy / median: per person {pp.loc[ITALY, 'per_person_pct_gdppc'] / pp.per_person_pct_gdppc.drop(ITALY).median():.2f}, per type {pp.loc[ITALY, 'per_type_pct_gdppc'] / pp.per_type_pct_gdppc.drop(ITALY).median():.2f}")'''),
    (M, ("## 7. The regions (2025)\n"
        "Casellario pensioners by region of residence (people abroad and not allocable excluded); population 65+ and LFS employed by NUTS2 (Trentino-Alto Adige = Bolzano + Trento); "
        "INPS pensions topped up to the minimum against INPS pensions in force, both by region of the INPS office that pays them (not always the region of residence). "
        "Pension income is the pensioner's gross yearly pension income / 12. Pensioners per employed person is not a financing ratio: pensions are paid nationally, not by each region's workers.")),
    (C, '''R = P.regions(ip, e, Y).sort_values("pensioners_per_employed"); display(R.round(2))
it = R[["pensioners", "pop65", "employed", "benefits"]].sum()
print(f"Italy (regions): pensioners per 65+ {it.pensioners / it.pop65:.2f}, per employed {it.pensioners / it.employed:.2f}, benefits per employed {it.benefits / it.employed:.2f}")
for col in ("pensioners_per_65", "pensioners_per_employed", "income_month_eur", "assistance_pct", "survivors_pct", "topped_up_pct"):
    print(f"{col}: min {R[col].min():.2f} ({R[col].idxmin()}), max {R[col].max():.2f} ({R[col].idxmax()}), coefficient of variation {R[col].std() / R[col].mean():.3f}")
g = R.groupby("south")[["pensioners", "pop65", "employed", "benefits"]].sum(); g.index = ["Centre-North", "South"]
inc = R.assign(amt=R.income_month_eur * R.pensioners).groupby("south").amt.sum() / R.groupby("south").pensioners.sum()
print("Centre-North vs South: pensioners per 65+", (g.pensioners / g.pop65).round(2).to_dict(), "| per employed", (g.pensioners / g.employed).round(2).to_dict(), "| income a month", inc.round(0).to_dict())
print("employed per person 65+:", (g.employed / g.pop65).round(2).to_dict())
# Assistance over time. The share of benefits (`assistance_pct`) exists for 2025 only; the recipients of an assistance benefit by region (osservatorio 411) exist for 2022-2025: a different measure (persons, per resident aged 65+ or per pensioner)
ak = ip[ip.table == "cumulo_assistenza_regione"]; ak = ak.assign(key=ak.regione.map(P.region_key)).dropna(subset=["key"]); rec = ak.groupby(["year", "key"])["count"].sum().unstack("year")
n2 = e[(e.table == "nuts2_population_65plus") & e.geo.str.startswith("IT")]; p65r = n2.assign(key=n2.geo.map(P.NUTS2_TO_REGION)).groupby(["year", "key"]).value.sum().unstack("year"); per65 = rec / p65r.reindex(columns=rec.columns) * 100
print("Lazio, assistance recipients per 100 residents aged 65+ (value, rank of 20; 1 = highest):", {int(y): (round(float(per65.loc["LAZIO", y]), 1), int(per65[y].rank(ascending=False)["LAZIO"])) for y in per65.columns})
print(f"  {Y}: the five regions above Lazio", per65[Y].sort_values(ascending=False).round(1).head(5).to_dict(), f"| Lazio by share of benefits ({Y} only): {R.loc['LAZIO', 'assistance_pct']:.1f}%, rank {int(R.assistance_pct.rank(ascending=False)['LAZIO'])} of {len(R)}; per pensioner: {rec.loc['LAZIO', Y] / R.loc['LAZIO', 'pensioners'] * 100:.1f}%, rank {int((rec[Y] / R.pensioners).rank(ascending=False)['LAZIO'])}")'''),
    (C, '''fig, ax = plt.subplots(figsize=(6.6, 5.4)); y_ = np.arange(len(R))
ax.barh(y_, R.pensioners_per_employed, color=[ITALY_C if s else PEER_C for s in R.south]); ax.set_yticks(y_, [k.title() for k in R.index], fontsize=8)
ax.axvline(it.pensioners / it.employed, color=INK2, lw=0.8, ls=":"); ax.set(xlabel=f"pensioners per employed person, {Y}", title="Same pensioners per older person, fewer workers in the South")
fig.tight_layout(); save(fig, "46_regions_per_employed")'''),
    (M, ("### The cumulo by region (2025)\n"
        "Share of recipients in cumulo with another type, by region of residence (INPS osservatori; abroad and not allocable excluded). Old age by sex; survivors for both sexes (the split by sex is refused). "
        "Age is refused, so a region's older population is not taken into account.")),
    (C, '''v = P.cumulo_summary(ip, "vecchiaia", ["regione", "sesso"], cut="regione_sesso", year=Y).cumulo_pct.unstack("sesso")
sv = P.cumulo_summary(ip, "superstiti", "regione", year=Y)
CR = pd.DataFrame({"women_old_age_pct": v.Femmine, "men_old_age_pct": v.Maschi, "survivors_pct": sv.cumulo_pct, "survivors_recipients": sv.recipients})
CR.index = CR.index.map(P.region_key); CR = CR[CR.index.notna()]; CR["south"] = CR.index.isin(P.SOUTH); display(CR.sort_values("women_old_age_pct").round(1))
for col in ("women_old_age_pct", "men_old_age_pct", "survivors_pct"):
    print(f"{col}: min {CR[col].min():.1f} ({CR[col].idxmin()}), max {CR[col].max():.1f} ({CR[col].idxmax()})")
for k, col in (("vecchiaia", None), ("superstiti", None)):
    s = P.cumulo_summary(ip, k, "regione", year=Y); s.index = s.index.map(P.region_key); s = s[s.index.notna()]; g = s.groupby(s.index.isin(P.SOUTH))[["in_cumulo", "recipients"]].sum()
    print(k, "in cumulo, Centre-North {:.1f}%, South {:.1f}%".format(*(g.in_cumulo / g.recipients * 100).values))
fig, ax = plt.subplots(figsize=(6.6, 5.4)); r = CR.sort_values("women_old_age_pct"); yy = np.arange(len(r))
ax.hlines(yy, r.men_old_age_pct, r.women_old_age_pct, color=PEER_C, lw=2); ax.scatter(r.women_old_age_pct, yy, color=ITALY_C, label="women", zorder=3); ax.scatter(r.men_old_age_pct, yy, color=EU_C, label="men", zorder=3)
ax.set_yticks(yy, [k.title() + (" *" if s else "") for k, s in zip(r.index, r.south, strict=True)], fontsize=8); ax.legend(frameon=False)
ax.set(xlabel=f"% of old-age pensioners who also receive another type, {Y} (* South)", title="Old-age cumulo is more common in the South, for women and men"); fig.tight_layout(); save(fig, "46_regions_cumulo_women")'''),
]

NOTEBOOKS["46_pension_cumulo"].append((M, """## Takeaways (descriptive, not causal)
- **The cumulo is old and stable.** One pensioner in three receives more than one pension: 32.4% in 2008, 32.0% in 2022 (one pension between 66.7% and 68.0% in every year with data); benefits per pensioner 1.41 in 2007 and 2025. Women are 59.6% of pensioners with two pensions in 2012 and 58.4% in 2022. The share in cumulo by type barely moved in 2021-2025: old age 27.8 to 27.7%, survivors 67.5 to 68.7%, invalidity 48.9 to 46.3%, assistance 50.2 to 47.7%.
- **Who combines (2025).** 2.09 million women with an old-age pension (39.7%) also receive another type, against 1.10 million men (17.6%). Survivors' pensions go to 3.51 million women (85.3% of recipients): 66.3% of them also receive another pension; of the 0.61 million men, 82.1%.
- **What each part is worth (2025, gross a year).** A woman with only an old-age pension receives 20,683 EUR; a woman in cumulo 14,496 of her own old-age pension plus 13,300 of other pensions, 27,796 in all. Men: 29,787 with only an old-age pension, 23,679 + 7,974 = 31,653 in cumulo. A woman with only a survivors' pension receives 13,486; with other pensions 12,483 + 14,864 = 27,347. The cumulo closes much of the gap that women's own pensions leave.
- **Alone, a survivors' pension is small.** In 2025 56.3% of people with only a survivors' pension have pension income below 1,000 EUR a month, against 2.8% of those in cumulo (2021: 66.4% and 8.7%). For old age, 17.8% against 2.6%. The classes are total income: they do not say what income would be without the other pension.
- **Rules.** The survivors' share (60% of the deceased's pension to a spouse alone) is cut by 25, 40 or 50% when other income exceeds 3, 4 or 5 times the yearly minimum (23,532.6, 31,376.8 and 39,221.0 EUR in 2025). 46.2% of survivors in cumulo (about 1.31 million) have total pension income below 2,000 EUR a month, close to the first threshold (1,961.05): their other pensions alone cannot trigger the cut.
- **Europe (ESSPROS).** Italy has 1.162 pension types per pensioner in 2024 against 1.109 for the median member, 7th of 26 (2008: 1.172 against 1.083, 6th of 27); women 1.251 against 1.166 (6th), men 1.067 against 1.035 (8th). France (1.214), Lithuania, Czechia, Germany, Portugal and Belgium are higher. The persons with any pension include the recipients of early retirement for labour-market reasons, a fourth type that this numerator leaves out: with them Italy is 1.163 and 8th of 26 (Slovakia goes from 1.149 to 1.172 and passes it), the median stays 1.109. 57.7% of Italian survivors' recipients also receive an old-age pension, against 48.6% (13th of 27). Italy is above the median, not an outlier.
- **Regions (2025).** Pensioners per person 65+ are almost the same everywhere (1.04 in Liguria to 1.18 in Calabria; coefficient of variation 0.032); pensioners per employed person are not (0.55 in Trentino-Alto Adige to 0.94 in Calabria; Centre-North 0.62, South 0.80), because the South has fewer workers per older person (1.39 against 1.78). Mean pension income a month 2,048 EUR in the Centre-North against 1,661 in the South. The cumulo of women with an old-age pension goes from 32.9% (Trentino-Alto Adige) to 49.5% (Calabria): old-age pensioners in cumulo 27.0% in the Centre-North, 31.5% in the South. For survivors the order flips: 73.4% in cumulo in the Centre-North against 63.1% in the South (55.0% in Sicily to 80.0% in Emilia-Romagna), so in the South more survivors live on that pension alone. Assistance benefits from 6.99% of benefits (Trentino-Alto Adige) to 35.23% (Campania); Lazio 27.1%, close to the South (the share of benefits exists for 2025 only; by recipients of an assistance benefit per 100 residents aged 65+, another measure, Lazio is 6th of 20 in every year from 2022 to 2025, 32.8 to 35.0); INPS pensions topped up to the minimum from 8.16% (Emilia-Romagna) to 16.04% (Molise).
- **Limits.** Cumulo tables start in 2021 and INPS refuses some years and every age cut, so age and widowhood cannot be held constant; the 2008-2022 shares count any second pension, the INPS tables only other types; amounts are gross; regional INPS pensions topped up are by paying office, the Casellario by residence; pensioners per employed person is a ratio of counts, not a financing measure. ESSPROS overlap counts types, not pensions, and members' coverage changes over time."""))
