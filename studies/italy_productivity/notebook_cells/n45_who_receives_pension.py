"""Cells of notebook 45_who_receives_pension (post 07.4, fifth of the pension series)."""
from . import NOTEBOOKS, C, M

NOTEBOOKS["45_who_receives_pension"] = [
    (M, ("# 45 - Who receives a pension, and how it changed with the reforms (post `07.4`)\n"
        "What people aged 55+ do (employed, unemployed, inactive) in Italy and in the other EU members; how many pensioners there are per older person and how many pensions per pensioner; "
        "how retirements split between old-age and early channels, and at what age, since 1997 (Quota 100 and Opzione donna included); what happened to the employment of 55-64 year-olds after the 2011 reform, "
        "with the latest years. The cumulo of pensions and the regions are in notebook 46.\n\n"
        "Sources: Eurostat LFS by labour status (`lfsa_pganws`), ESSPROS pension beneficiaries (`spr_pns_ben`), World Bank share 65+ and panel population, Eurostat NUTS2 population 65+ (`demo_r_pjanaggr3`) "
        "(all in `pensions_esspros.parquet`); Casellario centrale dei pensionati (Istat-INPS PDF editions 2007-2019, `data/external/casellario_pensioni_series.csv`; INPS tables 2021-2025); INPS pensions awarded 1997-2025 (osservatorio 376), "
        "(`inps_pensioni.parquet`); UPB-INPS note on Quota 100 (2022) and INPS flow reports (`data/external/pension_exit_channels.csv`). "
        "Benchmark = median of the other 26 members. Descriptive: coincidences in time are not effects.")),
    (C, '''from cifresignificative.studies.italy_productivity.analysis import pensions as P
from cifresignificative.studies.italy_productivity.analysis.corr import fdr
d = P.load_esspros(); e = pd.read_parquet(P.ESSPROS); ip = pd.read_parquet(P.INPS)
st = P.lfs_status(d); Y = 2025
print("LFS years", st.year.min(), "-", st.year.max(), "| members", st.iso3.nunique())'''),
    (M, ("## 1. What people aged 55+ do\n"
        "Shares of the population (private households) employed, unemployed and outside the labour force, by sex and age band, Italy against the median of the other members. "
        "The LFS has no 'retired' status: most inactive people over 60 are retired, but inactive also covers people who never worked or stopped for other reasons. Break in 2021 (new LFS regulation, all members).")),
    (C, '''rows = []
for sex in ("M", "F"):
    for age in ("Y55-59", "Y60-64", "Y65-69", "Y70-74"):
        for y in (2005, 2011, 2019, Y):
            em, ina = P.lfs_compare(st, "emp_pct", y, sex, age), P.lfs_compare(st, "inac_pct", y, sex, age)
            rows.append({"sex": sex, "age": age, "year": y, "employed_italy": em["italy"], "employed_median": em["median"], "employed_rank": f"{em['rank']}/{em['n']}",
                         "inactive_italy": ina["italy"], "inactive_median": ina["median"], "inactive_rank": f"{ina['rank']}/{ina['n']}"})
T1 = pd.DataFrame(rows); display(T1.round(1))'''),
    (C, '''fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
for ax, (sex, age) in zip(axes, [("M", "Y55-59"), ("F", "Y55-59"), ("M", "Y60-64"), ("F", "Y60-64")], strict=True):
    w = P.lfs_wide(st, "emp_pct", sex, age)
    ax.plot(w[ITALY], color=ITALY_C, lw=2.6, label="Italy"); ax.plot(w.drop(columns=ITALY).median(axis=1), color=EU_C, lw=2, ls="--", label="median of the others")
    ax.set_title(f"{'Men' if sex == 'M' else 'Women'} {age[1:]}", fontsize=10)
axes[0].set_ylabel("employed, % of the age group"); axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); save(fig, "45_employment_55_64_sex")
for sex in ("M", "F"):
    w = P.lfs_wide(st, "emp_pct", sex, "Y55-64"); print(f"{sex} 55-64 employed: Italy {w.loc[2005, ITALY]:.1f} -> {w.loc[Y, ITALY]:.1f}, median {w.loc[2005].drop(ITALY).median():.1f} -> {w.loc[Y].drop(ITALY).median():.1f}, gap {w.loc[Y, ITALY] - w.loc[Y].drop(ITALY).median():.1f} pp")'''),
    (C, '''# The women's gap in people: inactive women 55-64 in Italy against the share of the median member
w_in, pop = P.lfs_wide(st, "inac_pct", "F", "Y55-64"), st[(st.sex == "F") & (st.age == "Y55-64") & (st.iso3 == ITALY)].set_index("year").POP
extra = (w_in.loc[Y, ITALY] - w_in.loc[Y].drop(ITALY).median()) / 100 * pop[Y]
print(f"women 55-64 inactive {Y}: Italy {w_in.loc[Y, ITALY]:.1f}% against {w_in.loc[Y].drop(ITALY).median():.1f}%; at the median share about {extra:,.0f} thousand fewer inactive women (of {pop[Y]:,.0f} thousand)")'''),
    (M, ("## 1b. Does the women's gap open at 55?\n"
        "Employment rate by five-year age group (`lfsa_ergan`): the generation aged 55-59 in 2025, followed every five years since it was 35-39 (2005), and every age group in 2025. "
        "A repeated cross-section, not a panel of persons: migration and deaths change who is in the group; LFS break in 2021.")),
    (C, '''for sex in ("F", "M"):
    print(sex, "generation aged 55-59 in 2025"); display(P.employment_by_age(d, sex).infer_objects().round(1)); print(sex, "by age group in 2025"); display(P.employment_age_profile(d, sex, Y).round(1))
g = P.employment_by_age(d, "F"); print("women, median of the others with two decimals (a median of 26 members can be an exact half, which one decimal rounds either way):", g["median"].astype(float).round(2).to_dict(), "| 55-59 in the table by labour status (section 1):", round(P.lfs_compare(st, "emp_pct", Y, "F", "Y55-59")["median"], 2))
fig, ax = plt.subplots(figsize=(6.4, 3.8)); lab = [f"{a[1:]}\\n({y})" for y, a in g.age.items()]
ax.plot(lab, g.italy.astype(float), color=ITALY_C, lw=2.6, marker="o", label="Italy"); ax.plot(lab, g["median"].astype(float), color=EU_C, lw=2, ls="--", marker="o", label="median of the others")
ax.set(ylabel="employed women, % of the age group", title="Women aged 55-59 in 2025, since they were 35-39", ylim=(50, 85)); ax.legend(frameon=False); fig.tight_layout(); save(fig, "45_women_generation")'''),
    (M, ("## 2. Pensioners and pensions\n"
        "A pensioner is a person; a benefit is one pension paid (a person can receive an old-age and a survivors' pension, or a pension and an assistance benefit). "
        "Casellario: all institutions, 31 December, residents and people abroad, recipients of every age. ESSPROS counts persons once within each pension type. "
        "Pensioners per person aged 65+ is a ratio of two counts, not a coverage rate: recipients under 65 (invalidity, survivors, early retirement) and abroad are in the numerator. "
        "Timing: pensioners at 31 December of a year over the population aged 65+ at 1 January of the same year (the series of posts 07 and 07.1); the population of the following 1 January is one day from the count of pensioners, "
        "but is not published yet for the latest year. Both are printed: the level differs by about 1%, the fall does not.")),
    (C, '''S = P.pensioners_series(ip)
p65 = e[(e.table == "nuts2_population_65plus") & e.geo.str.startswith("IT")].groupby("year").value.sum()
S["pop65"] = p65; S["pensioners_per_65"] = S.pensioners / S.pop65; S["per_65_next_1_jan"] = S.pensioners / p65.reindex(S.index + 1).to_numpy(); display(S.round(3))
print("benefits: years without a count", S.index[S.benefits.isna()].tolist(), "| pensioners per person 65+ with the population of the following 1 January:", S.per_65_next_1_jan.loc[[2007, 2019, 2024]].round(3).to_dict(), "against", S.pensioners_per_65.loc[[2007, 2019, 2024]].round(3).to_dict(),
      f"| ratio of the two, %: {((S.per_65_next_1_jan / S.pensioners_per_65 - 1) * 100).min():.1f} to {((S.per_65_next_1_jan / S.pensioners_per_65 - 1) * 100).max():.1f}; change 2007-2024: {(S.pensioners_per_65[2024] / S.pensioners_per_65[2007] - 1) * 100:.1f}% and {(S.per_65_next_1_jan[2024] / S.per_65_next_1_jan[2007] - 1) * 100:.1f}%")
print(f"pensioners 2008 {S.loc[2008, 'pensioners'] / 1e6:.2f} m, 2018 {S.loc[2018, 'pensioners'] / 1e6:.2f} m, {Y} {S.loc[Y, 'pensioners'] / 1e6:.2f} m; people 65+ {S.loc[2008, 'pop65'] / 1e6:.2f} m -> {S.loc[Y, 'pop65'] / 1e6:.2f} m")
print(f"pensioners per person 65+: 2007 {S.loc[2007, 'pensioners_per_65']:.2f}, {Y} {S.loc[Y, 'pensioners_per_65']:.2f}; benefits per pensioner 2007 {S.loc[2007, 'benefits_per_pensioner']:.2f}, {Y} {S.loc[Y, 'benefits_per_pensioner']:.2f}")'''),
    (C, '''# Europe: ESSPROS pensioners per person 65+ (all pensions; old-age pensions only)
for typ in ("TOTAL", "OLD_TOT"):
    r = P.pensioners_per_65(d, panel, typ)
    print(typ, {y: {k: round(v, 3) for k, v in P.vs_others(r.loc[y]).items()} for y in (2008, 2012, 2019, 2024)})
    ch = (r.loc[2024] / r.loc[2008] - 1) * 100; print(f"  change 2008-2024, % (rank 1 = largest fall):", {k: round(v, 1) for k, v in P.vs_others(ch, ascending=True).items()})
    print("  the same without Spain and France (break flags in the beneficiary counts: Spain 2009, France 2010, as in notebook 44):", {k: round(v, 1) for k, v in P.vs_others(ch.drop(["ESP", "FRA"]), ascending=True).items()}, "| Spain", round(ch["ESP"], 1), "France", round(ch["FRA"], 1))
r = P.pensioners_per_65(d, panel, "OLD_TOT")
fig, ax = plt.subplots(figsize=(6.4, 3.8)); ax.plot(r[ITALY], color=ITALY_C, lw=2.6, label="Italy"); ax.plot(r.drop(columns=ITALY).median(axis=1), color=EU_C, lw=2, ls="--", label="median of the others")
ax.set(ylabel="old-age pensioners per person 65+", title="Fewer old-age pensioners per older person"); ax.legend(frameon=False); fig.tight_layout(); save(fig, "45_pensioners_per_65")'''),
    (C, '''y = ip[ip.year == Y]
mix = y[y.table == "benef_tipo_sesso"].pivot(index="tiposi", columns="sesso", values="count"); display((mix / mix.sum() * 100).round(1))
ben = y[y.table == "prest_tipo_sesso"].pivot(index="tipo", columns="sesso", values="count"); display(ben)
print("benefits per pensioner by sex:", (ben.sum() / mix.sum()).round(3).to_dict(), "| women share of pensioners", round(mix.sum()["Femmine"] / mix.sum().sum() * 100, 1))
print("survivors' benefits, millions:", (ben.loc["Superstiti"] / 1e6).round(2).to_dict(), "| women share", round(ben.loc["Superstiti", "Femmine"] / ben.loc["Superstiti"].sum() * 100, 1))
more = mix.drop(index=["Ivs", "Assistenziali", "Indennitarie"]).sum(); print("pensioners with more than one type of benefit, %:", (more / mix.sum() * 100).round(1).to_dict())
age = y[y.table == "benef_eta"].groupby("eta")["count"].sum()
low = lambda a: 0 if a.lower().startswith("fino") else int(a.split()[0])  # noqa: E731
u65 = age[[a for a in age.index if low(a) < 65]].sum(); u60 = age[[a for a in age.index if low(a) < 60]].sum()
print(f"pensioners under 65: {u65 / 1e6:.2f} m ({u65 / age.sum() * 100:.1f}%), of whom under 60: {u60 / 1e6:.2f} m; aged 60-64: {age['60 - 64'] / 1e6:.2f} m")'''),
    (M, ("## 3. Retirements by channel and age, 1997-2025 (INPS)\n"
        "INPS pensions awarded in each year (osservatorio 376): old age against early retirement (*anticipate*: by contributions regardless of age, and Quota 100/102/103, Opzione donna and the other early channels). "
        "Counted by year of award (liquidation), so a pension starting in December can fall in the next year; INPS only (no other institutions); public employees enter the INPS series from 2012 (their pensions were with INPDAP before). "
        "Quota 100 by year of start comes from the UPB-INPS note (2022), Opzione donna from the INPS flow reports.")),
    (C, '''A = P.awarded_by_channel(ip); display(A.round(1))
for y in (1997, 2005, 2011, 2012, 2018, 2019, Y):
    print(f"{y}: old age {A.loc[y, 'old_age']:,.0f} at {A.loc[y, 'age_old_age']:.1f} | early {A.loc[y, 'early']:,.0f} at {A.loc[y, 'age_early']:.1f} | early per 100 old age {A.loc[y, 'early_per_100_old_age']:.0f}")
X = P.exit_channels(); display(X)
q = X.loc[2019:2021]; print(f"Quota 100 2019-2021: {q.quota100.sum():,.0f} pensions; share of early pensions (incl. Quota 100) {q.quota100.sum() / (q.quota100 + q.anticipata_senza_quota100).sum() * 100:.1f}%; 2019: {q.loc[2019, 'quota100'] / (q.loc[2019, 'quota100'] + q.loc[2019, 'anticipata_senza_quota100']) * 100:.1f}%")
print("Opzione donna by year of start:", X.opzione_donna.dropna().astype(int).to_dict(), "(2026: January-September)")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8))
a1.plot(A.old_age / 1e3, color=EU_C, lw=2, label="old age"); a1.plot(A.early / 1e3, color=ITALY_C, lw=2.4, label="early"); a1.axvspan(2019, 2021, color=PEER_C, alpha=0.25); a1.set(ylabel="thousand pensions awarded"); a1.legend(frameon=False)
a2.plot(A.age_old_age, color=EU_C, lw=2, label="old age"); a2.plot(A.age_early, color=ITALY_C, lw=2.4, label="early"); a2.axvline(2011.5, color=INK2, lw=0.8, ls=":"); a2.set(ylabel="mean age at award")
fig.tight_layout(); save(fig, "45_awarded_by_channel")'''),
    (M, ("### Channels by sex, by year of start (INPS flows, osservatorio 475)\n"
        "New INPS pensions by year of start (not of award): old age and early, by sex. The last year is January-September only; amounts are gross, a month, at the start.")),
    (C, '''F_ = P.exits_by_sex(ip); display(F_.round(1))
for s in ("Femmine", "Maschi"):
    r = F_.loc[(Y, s)]; print(f"{s} {Y}: old age {r[('count', 'Vecchiaia')]:,.0f} ({r[('eur', 'Vecchiaia')]:,.0f} EUR), early {r[('count', 'Anticipata')]:,.0f} ({r[('eur', 'Anticipata')]:,.0f} EUR), early share {r[('early_pct', '')]:.1f}%")'''),
    (M, ("## 4. Employment of 55-64 year-olds after the 2011 reform, to the latest year\n"
        "Notebook 19's design: for each member, the change of the employment rate against its 2008-2010 mean, minus the median change of the other members (Italy never among a placebo's controls), averaged over a window; "
        "each other member is treated in turn as if it had reformed. Placebo p = Italy's rank / number of members (one-sided, largest rise); Benjamini-Hochberg q over the family below (two age groups, by sex and in total, two windows). "
        "With 27 members the smallest possible p is 1/27 = 0.037, so the family can hardly produce a discovery: read the ranks, not significance. "
        "Sensitivity: without the six members that also raised retirement ages in 2010-2015 (Spain, Greece, Portugal, France, the Netherlands, Germany). LFS break in 2021.")),
    (C, '''REF = ("ESP", "GRC", "PRT", "FRA", "NLD", "DEU"); rows = []
for sex in ("T", "M", "F"):
    for age in ("Y55-64", "Y60-64") if sex == "T" else ("Y55-59", "Y60-64"):
        w = P.lfs_wide(st, "emp_pct", sex, age)
        for win in ((2015, 2019), (2021, 2025)):
            g, gx = P.event_gaps(None, w, win), P.event_gaps(None, w, win, exclude=REF)
            rows.append({"sex": sex, "age": age, "window": f"{win[0]}-{win[1]}", "italy_pp": g["italy"], "placebo_median": g["placebo_median"], "rank": g["rank"], "n": g["n"], "p": g["rank"] / g["n"],
                         "italy_pp_ex_reformers": gx["italy"], "rank_ex_reformers": f"{gx['rank']}/{gx['n']}"})
E = fdr(pd.DataFrame(rows)); display(E.round(3))
print("panel series (notebook 19 check):", {w: {k: round(v, 2) for k, v in P.event_gaps(panel, "employment_rate_55_64", w).items()} for w in ((2015, 2019), (2021, 2025))})
print("Italy's path, 55-64 (pp):", P.event_path(panel, "employment_rate_55_64").loc[2009:].round(1).to_dict())'''),
    (C, '''# Placebo null: the same family for every other member as if it were Italy; share of members with a discovery at q <= 0.05
disc = 0
for u in [c for c in EU27_ISO3 if c != ITALY]:
    ps = []
    for sex, age in [("T", "Y55-64"), ("T", "Y60-64"), ("M", "Y55-59"), ("M", "Y60-64"), ("F", "Y55-59"), ("F", "Y60-64")]:
        w = P.lfs_wide(st, "emp_pct", sex, age)
        if w.get(u, pd.Series(dtype=float)).notna().sum() < 16: continue
        dev = w.drop(columns=ITALY) - w.drop(columns=ITALY).loc[2008:2010].mean(); units = [c for c in dev.columns if w[c].notna().sum() >= 16]
        for win in ((2015, 2019), (2021, 2025)):
            s = pd.Series({v: (dev[v] - dev[[c for c in units if c != v]].median(axis=1)).loc[slice(*win)].mean() for v in units})
            ps.append(int(s.rank(ascending=False, method="min")[u]) / len(s))
    disc += int(fdr(pd.DataFrame({"p": ps})).significant.any()) if ps else 0
print(f"placebo members with at least one discovery: {disc} of {len(EU27_ISO3) - 1}")'''),
    (C, '''fig, ax = plt.subplots(figsize=(7, 3.8))
for sex, col, lab in (("M", EU_C, "men"), ("F", ITALY_C, "women")):
    ax.plot(P.event_path(None, P.lfs_wide(st, "emp_pct", sex, "Y60-64")).loc[2005:], color=col, lw=2.4, label=f"{lab} 60-64")
ax.axhline(0, color=INK2, lw=0.8); ax.axvline(2011.5, color=INK2, lw=0.8, ls=":"); ax.axvspan(2019, 2021, color=PEER_C, alpha=0.25)
ax.set(ylabel="pp against 2008-2010, minus the median member", title="Italy, employment 60-64 after the 2011 reform"); ax.legend(frameon=False); fig.tight_layout(); save(fig, "45_event_60_64_sex")
for sex in ("M", "F"):
    p_ = P.event_path(None, P.lfs_wide(st, "emp_pct", sex, "Y60-64")); print(sex, "60-64 path:", p_.loc[[2011, 2015, 2017, 2019, 2021, 2023, 2025]].round(1).to_dict())'''),
]

NOTEBOOKS["45_who_receives_pension"].append((M, """## Takeaways (descriptive, not causal)
- **The gap after 55 is a women's gap.** In 2025 men aged 55-64 are employed as in the median member (71.8% against 71.9; 55-59: 82.6 against 81.9, 13th of 27); women 51.0% against 62.5 (2005: 20.8 against 31.1). Women aged 55-59 (LFS table by labour status, lfsa_pganws): 59.6% employed against 76.7, last of 27, and 38.0% outside the labour force against 20.2, first; 60-64: 41.6 against 51.0 (19th). At the median inactivity share there would be about 585 thousand fewer inactive women aged 55-64. Over 65 Italy is close to the median for men and a little below for women.
- **The women's gap does not open at 55.** The women aged 55-59 in 2025 were 35-39 in 2005: 61.7% were employed then against 73.6 for the median member, and 59.6% now against 76.65 (employment rates by age, lfsa_ergan: an exact half between two members, 76.6 in the table above and 76.7 when rounded up; the table by labour status of the first point gives 76.68); in between the Italian rate stayed around 60-62% while the median rose to 79-80. In 2025 the gap is between 16.2 and 17.2 points in every age group from 35 to 59 (last of 27 in each), 9.4 at 60-64. For the men of the same generation it stays between -1.8 and +1.2 points. Repeated cross-sections, not the same persons.
- **Men and women leave by different doors.** Pensions starting in 2025 (INPS): women 144,625 old-age (961 EUR gross a month on average) and 75,046 early (1,844), 34.2% early; men 142,628 (1,327) and 139,323 (2,182), 49.4% early.
- **Fewer pensioners per older person.** Pensioners (all institutions, every age) went from 16.78 million in 2008 to 16.00 in 2018 and 16.41 in 2025, while people aged 65+ rose from 11.89 to 14.58 million: pensioners per person 65+ from 1.43 (2007) to 1.13 (2025). Benefits per pensioner did not change (1.41 in 2007 and 2025). In ESSPROS, old-age pensioners per person 65+ fell 22.3% from 2008 to 2024 against 9.2% for the median member (6th largest fall; 1.112 against 1.211 in 2008, 0.865 against 1.091 in 2024, from 19th to 24th of 27). The 2008-2024 change crosses two flagged breaks in the beneficiary counts (Spain 2009, France 2010): without those two members the median fall is still 9.2% and Italy's is the 6th largest of 25. The ratio counts recipients under 65 and abroad.
- **Who receives more than one benefit.** Women hold 1.50 benefits per pensioner, men 1.32 (2025): women receive 3.81 million survivors' pensions, men 0.64 million (85.5% to women); 15.4% of women and 12.4% of men receive more than one type of benefit. 3.21 million pensioners (19.6%) are under 65, 1.36 million of them aged 60-64.
- **Retirements by channel (INPS, by year of award).** The mean age at an old-age pension rose from 61.1 (1997) to 63.6 (2011), 67.1 (2019) and 67.6 (2025); at an early pension from 56.0 to 58.8, 62.4 and 61.9. Early pensions per 100 old-age ones peaked at 235 in 2019, the first year of Quota 100, and were 72 in 2025. Quota 100 gave 374,432 pensions starting in 2019-2021 (UPB-INPS), 45.4% of early pensions in 2019 and 38.7% over the three years; Opzione donna peaked at 24,644 pensions in 2022 and fell to 3,603 in 2024 and 2,955 in 2025 after the 2023 restrictions. Public employees enter the INPS series in 2012 (amounts and ages jump that year).
- **Employment after the 2011 reform, to 2025.** Against 2008-2010 and the median member, 55-64 employment rose 5.8 points more in 2015-2019 (3rd of 27; placebo median 0.17) and 3.9 points more in 2021-2025 (9th; panel series of notebook 19, 3.8 in the LFS table by status). By sex: men 60-64 10.7 points in 2015-2019 (4th) and 4.8 in 2021-2025 (10th); women 60-64 7.0 (6th) and 0.6 (14th, placebo median 0.25); women 55-59 3.2 and -0.4. The 2015-2019 rise held without the six members that also reformed; women's relative gain was gone by 2021-2025, the years of Quota 100, the pandemic and the 2021 LFS break. Placebo p from 0.111 to 0.519, no q below 0.444, and 0 of 26 placebo members get a discovery: with 27 members the test can rank, not prove.
- **Limits.** The LFS has no retired status and breaks in 2021; the Casellario series misses 2020 and benefits in 2015-2017; pensioners at 31 December are set against the population aged 65+ at 1 January of the same year, which is 0.8-2.1% above the ratio with the population of the following 1 January (1.118 against 1.136 in 2024; not yet published for 2025) and leaves the fall unchanged; INPS flows count by year of award and only INPS pensions; Nothing here separates the effect of a reform from the crisis, the pandemic or the other changes of the same years."""))
