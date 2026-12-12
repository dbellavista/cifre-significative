"""Cells of notebook 44_pension_spending (post 07, first of the pension series)."""
from . import NOTEBOOKS, C, M

NOTEBOOKS["44_pension_spending"] = [
    (M, ("# 44 - Pension spending: how much, and why (post 07)\n"
        "How much Italy spends on old-age and survivors' pensions compared with the other EU members, and how much of the gap comes from the number of older people, the number of pensioners per older person, and the spending per pensioner; gross against net of the taxes paid on pensions; how pension incomes are spread (Casellario INPS, 2025).\n\n"
        "Sources: Eurostat COFOG (`gov_10a_exp`, the post's headline), ESSPROS (`spr_exp_pens`, `spr_pns_ben`, `spr_net_func`; `pensions_esspros.parquet`), World Bank share 65+, Eurostat GDP and population (panel), INPS Casellario centrale dei pensionati (`inps_pensioni.parquet`). "
        "Benchmark = median of the other 26 members. Descriptive: the factors multiply to the spending ratio by construction, they do not explain it.")),
    (C, '''from cifresignificative.studies.italy_productivity.analysis import pensions as P
Y = 2024  # last year with COFOG and ESSPROS for all 27 members
d = P.load_esspros(); sp = load_spending(); cas = pd.read_parquet(PROCESSED / "inps_pensioni.parquet")
cofog = sp[(sp.kind == "cofog") & (sp.unit == "PC_GDP") & sp.iso3.isin(EU27_ISO3)]
C_ = lambda item: cofog[cofog.item == item].pivot(index="year", columns="iso3", values="value")
old, surv = C_("GF1002"), C_("GF1003")
print("COFOG", Y, {k: P.vs_others(v.loc[Y]) for k, v in {"old age": old, "survivors": surv, "old age + survivors": old + surv}.items()})'''),
    (M, "## 1. The headline and the age of the population\nCOFOG old age (GF1002) divided by the share of people aged 65+ gives spending per older person in % of GDP per head; the share times this ratio is the spending. Counterfactual: Italy's older people at the median spending per older person."),
    (C, '''sh = wide(panel, "wb_pop_65plus_pct", EU27_ISO3).loc[Y]; per = old.loc[Y] / sh * 100
cf = P.vs_others(per)["median"] * sh[ITALY] / 100; gap = old.loc[Y, ITALY] - old.loc[Y].drop(ITALY).median()
print("share 65+", P.vs_others(sh), "\\nspending per person 65+ (% GDP per head)", P.vs_others(per))
print(f"Italy at the median spending per older person: {cf:.2f}% of GDP; gap {gap:.2f} pp = {cf - old.loc[Y].drop(ITALY).median():.2f} from the number of older people + {old.loc[Y, ITALY] - cf:.2f} from spending per older person")'''),
    (M, ("## 2. Older people, pensioners and spending per pensioner (ESSPROS)\n"
        "ESSPROS old-age pensions (old age + anticipated + partial) and the persons receiving at least one (`OLD_TOT`, counted once):\n\n"
        "spending / GDP = (pensioners / people 65+) x (people 65+ / population) x (spending per pensioner / GDP per head).\n\n"
        "ESSPROS old age (12.8% of GDP for Italy in 2024) is narrower than COFOG old age (13.9: COFOG also counts other old-age cash and in-kind items), so the levels differ from section 1; the decomposition uses ESSPROS throughout. "
        "Eurostat counts beneficiaries at year-end, including people living abroad. The denominator counts residents aged 65+. Benefits paid to people under 65 or to people living abroad can raise the ratio.")),
    (C, '''F = {y: P.old_age_factors(d, panel, y) for y in (2014, 2019, 2022, 2023, 2024)}
f = F[Y]; assert np.allclose(f.product_pct_gdp, f.spend_pct_gdp)
cols = ["spend_pct_gdp", "coverage", "share65_pct", "per_benef_pct_gdppc", "per_benef_eur"]
display(pd.DataFrame({c: P.vs_others(f[c]) for c in cols}).T.round(3))
for y, g in F.items():
    sh_ = P.log_gap_shares(g); print(y, "log gaps", sh_.filter(like="log_gap").round(3).to_dict(), "| counterfactual at the median:", {c: round(P.counterfactual_at_median(g, c), 2) for c in ("coverage", "share65_pct", "per_benef_pct_gdppc")})
display(f.sort_values("per_benef_pct_gdppc", ascending=False)[cols].round(2).head(10))'''),
    (C, '''# Robustness: old age + survivors (persons with either; a widow with both counts once)
e, b = P.spending_by_type(d).xs(Y), P.beneficiaries_by_type(d).xs(Y)
pop, gdp = (wide(panel, n, EU27_ISO3).loc[Y] for n in ("population", "gdp_nominal_meur"))
cov2 = b.OLD_SRV / (pop * sh / 100); per2 = (e.OLD_ALL + e.SRV) * 1e6 / b.OLD_SRV / (gdp * 1e6 / pop) * 100
print("old + survivors: spending", P.vs_others((e.OLD_ALL + e.SRV) / gdp * 100), "\\ncoverage", P.vs_others(cov2), "\\nper beneficiary", P.vs_others(per2))
print("survivors' pension recipients per person 65+", P.vs_others(b.SRV / (pop * sh / 100)))
print("women among old-age pensioners", P.vs_others(P.beneficiaries_by_type(d, "F").xs(Y).OLD_TOT / b.OLD_TOT * 100))
ar = pd.read_parquet(PROCESSED / "ageing_report.parquet"); ar = ar[ar.iso3.isin(EU27_ISO3) & (ar.year == 2022)]
for v in ("Share of pensioners below age 65 as % of all pensioners", "Public pension scheme, tax revenues"):
    print(f"Ageing Report 2024, {v}, 2022:", {k: round(x, 1) for k, x in P.vs_others(ar[ar.variable == v].groupby("iso3").value.first()).items()})'''),
    (C, '''fig, ax = plt.subplots(figsize=(6.4, 4.6)); o = [c for c in f.index if c != ITALY]
ax.axvline(f.coverage.drop(ITALY).median(), color=EU_C, lw=1.2, ls="--"); ax.axhline(f.per_benef_pct_gdppc.drop(ITALY).median(), color=EU_C, lw=1.2, ls="--")
ax.scatter(f.loc[o, "coverage"], f.loc[o, "per_benef_pct_gdppc"], s=40, color=PEER_C, edgecolor=SURFACE, zorder=3)
ax.scatter(f.loc[ITALY, "coverage"], f.loc[ITALY, "per_benef_pct_gdppc"], s=110, color=ITALY_C, edgecolor=SURFACE, zorder=4)
for c in [ITALY, "ESP", "GRC", "AUT", "FRA", "LUX", "SVK", "IRL", "DEU"]:
    ax.annotate(c, (f.loc[c, "coverage"], f.loc[c, "per_benef_pct_gdppc"]), xytext=(5, 3), textcoords="offset points", fontsize=9, color=ITALY_C if c == ITALY else INK2)
ax.set(xlabel=f"Old-age pensioners per person aged 65+, {Y}", ylabel="Old-age spending per pensioner,\\n% of GDP per head"); ax.set_title("Fewer pensioners per older person, more spending per pensioner")
fig.tight_layout(); save(fig, "44_coverage_per_pensioner")'''),
    (M, "## 3. Over time\nThe same factors since 2006. The growth comparison also excludes countries with flagged series breaks as a sensitivity check."),
    (C, '''years = range(2006, Y + 1); rows = []
for y in years:
    try:
        g = P.old_age_factors(d, panel, y)
    except KeyError:
        continue
    if ITALY in g.index and len(g) >= 24:
        rows.append({"year": y, **{f"{c}_{k}": P.vs_others(g[c])[k] for c in ("spend_pct_gdp", "coverage", "per_benef_pct_gdppc") for k in ("italy", "median", "rank")}, "n": len(g)})
T = pd.DataFrame(rows).set_index("year"); display(T.round(2))
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, (c, t) in zip(axes, [("spend_pct_gdp", "Old-age pensions, % GDP"), ("coverage", "Pensioners per person 65+"), ("per_benef_pct_gdppc", "Per pensioner, % GDP per head")], strict=True):
    ax.plot(T[f"{c}_median"], color=EU_C, lw=2); ax.plot(T[f"{c}_italy"], color=ITALY_C, lw=2.6); ax.set_title(t)
fig.tight_layout(); save(fig, "44_factors_over_time")'''),
    (C, '''# The ratio per pensioner / GDP per head moves with both terms: nominal growth 2006 -> Y of each, Italy against the median of the others' growth
g0, g1 = P.old_age_factors(d, panel, 2006), F[Y]; both = g0.index.intersection(g1.index)
gr = pd.DataFrame({"per_pensioner_eur": g1.per_benef_eur / g0.per_benef_eur, "gdp_per_head_eur": (g1.gdp_meur / g1.population) / (g0.gdp_meur / g0.population)}).loc[both]
gr = (gr - 1) * 100; gr["ratio_change_pct"] = ((1 + gr.per_pensioner_eur / 100) / (1 + gr.gdp_per_head_eur / 100) - 1) * 100
display(pd.DataFrame({c: P.vs_others(gr[c]) for c in gr.columns}).T.round(1))
print("Italy: per pensioner", round(gr.loc[ITALY, "per_pensioner_eur"], 1), "% vs GDP per head", round(gr.loc[ITALY, "gdp_per_head_eur"], 1), "%; countries", len(gr))
# Break flags in the cached ESSPROS series: beneficiaries (ESP 2009, FRA 2010),
# and old-age spending (DNK 2007, HUN 2015).
without_breaks = gr.drop(index=["ESP", "FRA", "DNK", "HUN"])
print("Without the four countries with flagged breaks:")
display(pd.DataFrame({c: P.vs_others(without_breaks[c]) for c in without_breaks.columns}).T.round(1))'''),
    (M, ("## 4. Gross and net\nESSPROS publishes benefits net of the income tax and social contributions paid on them (`spr_net_func`, function level, to 2023). "
        "Applying the old-age function's net/gross ratio to old-age pensions is an approximation (the function also holds non-pension benefits, mostly untaxed in-kind ones).")),
    (C, '''NY = 2023; ng = P.net_gross(d).reindex(columns=EU27_ISO3)
print("old age, net in % of gross:", {y: P.vs_others(ng.loc[y]) for y in (2019, 2021, 2022, NY)})
print("lowest", ng.loc[NY].sort_values().round(1).head(5).to_dict())
g = F[NY]; net = g.spend_pct_gdp * ng.loc[NY].reindex(g.index) / 100
print(f"{NY} old-age pensions gross", P.vs_others(g.spend_pct_gdp), "\\napprox. net", P.vs_others(net))
print(f"gap to the median: gross {g.spend_pct_gdp[ITALY] - g.spend_pct_gdp.drop(ITALY).median():.2f} pp, net {net[ITALY] - net.drop(ITALY).median():.2f} pp")
print("Estimated net spending (% of GDP), Italy and Greece:", net.loc[[ITALY, "GRC"]].round(3).to_dict())
print(f"Difference (Greece minus Italy): {net['GRC'] - net[ITALY]:.3f} pp")'''),
    (M, ("## 5. Pensioners and pension benefits in Italy (Casellario INPS, 31 December 2025)\n"
        "A pensioner is a person; a benefit is one pension paid. Amount classes are the pensioner's total gross pension income for the year divided by 12 (so the thirteenth instalment is spread over the months).")),
    (C, '''y25 = cas[cas.year == 2025]
nb, npr = y25.loc[y25.table == "benef_tipo_sesso", "count"].sum(), y25.loc[y25.table == "prest_tipo_sesso", "count"].sum()
print(f"pensioners {nb:,.0f}, benefits {npr:,.0f}, benefits per pensioner {npr / nb:.2f}")
print("persons by benefit mix, millions:", (y25[y25.table == "benef_tipo_sesso"].groupby("tiposi")["count"].sum() / 1e6).round(2).to_dict(), f"| pensioners {nb / 1e6:.2f} million, benefits {npr / 1e6:.2f} million")
bt = y25[y25.table == "benef_tipo_sesso"].groupby("tiposi")[["count", "amount_meur"]].sum().sort_values("count", ascending=False); display(bt)
bs = y25[y25.table == "benef_tipo_sesso"].groupby("sesso")[["count", "amount_meur"]].sum(); bs["mean_eur_year"] = bs.amount_meur * 1e6 / bs["count"]; bs["share_count"] = bs["count"] / bs["count"].sum() * 100; bs["share_amount"] = bs.amount_meur / bs.amount_meur.sum() * 100; display(bs.round(1))
print("benefits per pensioner by year:", {y: round(cas.loc[(cas.year == y) & (cas.table == "prest_tipo_sesso"), "count"].sum() / cas.loc[(cas.year == y) & (cas.table == "benef_tipo_sesso"), "count"].sum(), 3) for y in range(2021, 2026)})'''),
    (C, '''S = P.casellario_amount_shares(cas[cas.table == "benef_importo"], 2025)
display(S.round(1).assign(cum_men=S.Maschi.cumsum().round(1), cum_women=S.Femmine.cumsum().round(1)))
for lim in (1000, 1500, 2000):
    print(f"below {lim} EUR a month: men {P.share_below(S.Maschi, lim):.1f}%, women {P.share_below(S.Femmine, lim):.1f}%")
A = P.casellario_amount_shares(cas[cas.table == "benef_area_importo_sesso"], 2025, by="zona").drop(columns="Estero")
print("below 1000 EUR a month by area:", {a: round(P.share_below(A[a], 1000), 1) for a in A.columns})
fig, ax = plt.subplots(figsize=(7.5, 3.8)); x = np.arange(len(S))
ax.bar(x - 0.2, S.Maschi, 0.4, color=PEER_C, label="men"); ax.bar(x + 0.2, S.Femmine, 0.4, color=ITALY_C, label="women")
ax.set_xticks(x, S.index, rotation=60, ha="right", fontsize=8); ax.set(ylabel="% of pensioners", title="Monthly pension income (gross, yearly / 12), 2025"); ax.legend(frameon=False)
fig.tight_layout(); save(fig, "44_amount_classes")'''),
    (C, '''R = cas[(cas.table == "benef_regione_sesso") & (cas.year == 2025)].groupby("regione")[["count", "amount_meur"]].sum()
R["mean_eur_year"] = R.amount_meur * 1e6 / R["count"]; R = R.sort_values("mean_eur_year", ascending=False)
print("Italy mean", round(R.amount_meur.sum() * 1e6 / R["count"].sum())); display(R.round(0))
Rt = cas[(cas.table == "prest_regione_tipo_sesso") & (cas.year == 2025)].groupby(["regione", "tipo"])["count"].sum().unstack()
display((Rt.div(Rt.sum(axis=1), axis=0) * 100).round(1).sort_values(Rt.columns[0]))'''),
]

NOTEBOOKS["44_pension_spending"].append((M, """## Takeaways (descriptive, not causal)
- **Headline (COFOG 2024).** Old age + survivors 16.3% of GDP against 10.2 for the median of the other 26 (1st); old age alone 13.9 against 9.6 (3rd, after Finland and Austria); survivors 2.4 against 0.85 (1st). With the median spending per person aged 65+ Italy would spend 11.25% of GDP: of the 4.3-point old-age gap, 1.65 comes from having more older people (24.6% against 20.9, 1st) and 2.65 from spending per older person (56.4% of GDP per head against 45.7, 5th).
- **Fewer pensioners, not more.** ESSPROS old-age pensions (12.8% of GDP in 2024, a narrower measure than COFOG; 2nd after Austria) split into three factors: old-age pensioners per person aged 65+ 0.86 against 1.09 (24th of 27), share 65+ (1st), spending per pensioner 60.1% of GDP per head against 36.6 (2nd, after Spain). In log terms the per-pensioner gap (+0.50) is larger than the whole spending gap (+0.41); low coverage (-0.23) offsets more than the extra older people add (+0.17). Same ordering in 2019, 2022 and 2023 (in 2014 the per-pensioner gap was smaller, +0.36 against +0.44) and with old-age plus survivors' pensions (coverage 0.99 against 1.15, 24th; per beneficiary 62.3% against 36.9, 2nd). Estimating the contribution of early retirement requires comparable data on beneficiaries’ ages and residence.
- **Over time.** Coverage fell from 1.13 in 2006 (median 1.19, 18th) to 0.86 in 2024 (24th); spending per pensioner rose from 48.5% to 60.1% of GDP per head while the median fell from 42.7 to 36.6. Nominal spending per pensioner grew 73.6% from 2006 to 2024, close to the median of the others (78.3%, 14th of 26); GDP per head grew 40.1% (25th of 26, median 78.6%). Without the four countries with flagged breaks, the peer medians are 78.3% for nominal spending per pensioner and 103.3% for nominal GDP per head. The direction holds across both samples, and the size of the GDP growth gap depends on the sample.
- **Gross and net.** Italy keeps 78.6% of old-age benefits after the taxes and contributions paid on them, against 89.5% (25th of 27; only the Netherlands and Denmark keep less), stable since 2019. Applying that ratio to ESSPROS old-age pensions (an approximation), 2023 spending goes from 12.5% of GDP (1st; gap 4.2 points) to an estimated 9.8% net, about the same as Greece. The gap to the peer median falls from 4.22 to 2.42 percentage points of GDP. The estimated difference between Italy and Greece is about 0.002 points.
- **Casellario INPS, 31 December 2025.** 16.41 million pensioners and 23.18 million benefits: 1.41 benefits per pensioner, unchanged since 2021 (1.411-1.414). 11.82 million receive only social-insurance pensions (IVS), 2.13 million only assistance benefits, 1.87 million both. Women are 51.4% of pensioners and receive 44.2% of pension income (mean 19,553 EUR a year against 26,031). Monthly pension income (yearly / 12) below 1,000 EUR: 33.5% of women and 21.2% of men; below 1,500: 53.8% and 35.7%. By area, below 1,000: North-West 20.4%, North-East 19.9%, Centre 25.3%, South 35.4%, Islands 35.3%. Mean pension income by region of residence from 25,291 EUR (Lombardy) to 19,051 (Calabria); assistance benefits are 7-16% of benefits in the northern regions, 27% in Lazio and 31-35% in Puglia, Sicily, Calabria and Campania.
- **Limits.** Shares of GDP depend on GDP; ESSPROS and COFOG differ in scope; the net ratio is at function level; ESSPROS old-age spending includes only old-age payments. The combined old-age and survivors measure includes both payments and counts a person receiving both once. The Casellario’s 1.41 benefits per person spans all types and leaves the contribution of multiple old-age payments to the ESSPROS rank unknown; the Casellario has no comparable European counterpart; region tables exist only for 2025 (and 2021 for persons)."""))
