"""Cells of notebook 47_pension_income (post 07.2, third of the pension series)."""
from . import NOTEBOOKS, C, M

NOTEBOOKS["47_pension_income"] = [
    (M, ("# 47 - How much pensioners receive a month (post 07.2)\n"
        "The distribution of monthly pension income across pensioners (persons): by sex, age, type of pension and cumulo, area and region, and its change 2021-2025 in nominal and real terms.\n\n"
        "Sources: Casellario centrale dei pensionati (INPS osservatori; all institutions, pensioners at 31 December) in `inps_pensioni.parquet`: `benef_importo` (classes of income by sex, 2021-2025), "
        "`benef_area_importo_sesso` (classes by area and sex, 2025 only), `benef_eta` (age and sex), `benef_regione_sesso` (region and sex, 2021 and 2025), `benef_tipo_sesso` (groups of types), "
        "`cumulo_*_sesso` and `cumulo_*_importo` (only one type against cumulo). Income a month = total gross pension income of the year / 12. Percentiles are interpolated linearly inside the INPS classes "
        "(the class is exact, the point inside it is not). Prices: Italian HICP (`hicp_inflation`, panel). "
        "Limits: gross amounts, pensions only (no earnings, rents or household income); INPS refuses classes by region and by type except old age and survivors. Descriptive, not causal.")),
    (C, '''from cifresignificative.studies.italy_productivity.analysis import pensions as P
from cifresignificative.core.deflators import italy_deflator
ip = pd.read_parquet(P.INPS); Y = 2025; Y0 = 2021
defl = italy_deflator(2020); print("HICP index (2020 = 1):", defl.loc[Y0:Y].round(4).to_dict())
SEXL = {"Femmine": "women", "Maschi": "men", "Totale": "all"}'''),
    (M, ("## 1. The distribution in 2025, women and men\n"
        "Pensioners by class of total pension income a month. The classes are 250 EUR wide up to 2500, 500 EUR wide up to 5000, then open.")),
    (C, '''S = P.income_by_sex(ip); display(S.loc[Y].round(1))
sh = P.casellario_amount_shares(ip[ip.table == "benef_importo"], Y); display(sh.round(1))
for s in ("Femmine", "Maschi", "Totale"):
    r = S.loc[(Y, s)]
    print(f"{SEXL[s]}: {r.pensioners / 1e6:.2f} m, mean {r.mean_month:,.0f}, median {r['median']:,.0f} (class {r.median_class}), p10 {r.p10:,.0f}, p25 {r.p25:,.0f}, p75 {r.p75:,.0f}, p90 {r.p90:,.0f}; "
          f"below 750 {r.below_750_pct:.1f}%, below 1000 {r.below_1000_pct:.1f}%, 3000+ {r.from_3000_pct:.1f}% (who get {r.income_from_3000_pct:.1f}% of the income)")
w, m = S.loc[(Y, "Femmine")], S.loc[(Y, "Maschi")]
print(f"women / men: mean {w.mean_month / m.mean_month:.3f}, median {w['median'] / m['median']:.3f}, p10 {w.p10 / m.p10:.3f}, p90 {w.p90 / m.p90:.3f}")
print(f"women among pensioners: {w.pensioners / (w.pensioners + m.pensioners) * 100:.1f}%; among those below 1000: {w.pensioners * w.below_1000_pct / (w.pensioners * w.below_1000_pct + m.pensioners * m.below_1000_pct) * 100:.1f}%; among 3000+: {w.pensioners * w.from_3000_pct / (w.pensioners * w.from_3000_pct + m.pensioners * m.from_3000_pct) * 100:.1f}%")
fig, ax = plt.subplots(figsize=(7.2, 3.8)); xx = np.arange(len(sh))
ax.bar(xx - 0.2, sh.Femmine, 0.4, color=ITALY_C, label="women"); ax.bar(xx + 0.2, sh.Maschi, 0.4, color=EU_C, label="men")
ax.set_xticks(xx, [c.replace("Fino a ", "<").replace(" ed oltre", "+") for c in sh.index], rotation=60, fontsize=7)
ax.set(ylabel="% of pensioners", xlabel=f"gross pension income a month, EUR, {Y}", title="Women cluster below 1000 EUR, men spread higher"); ax.legend(frameon=False); fig.tight_layout(); save(fig, "47_classes_sex")'''),
    (M, ("### Robustness: interpolation\n"
        "The interpolated median assumes people spread evenly inside the class. The class bounds give the range the true median must lie in.")),
    (C, '''for s in ("Femmine", "Maschi", "Totale"):
    b = P.class_bounds([S.loc[(Y, s)].median_class]).iloc[0]
    print(f"{SEXL[s]} {Y}: median between {b.lo:,.0f} and {b.hi - 1:,.0f} (interpolated {S.loc[(Y, s)]['median']:,.0f})")'''),
    (M, ("## 2. By age (2025)\n"
        "Mean pension income a month by five-year age band. Below 55 pensioners are mostly recipients of invalidity, assistance or survivors' (orphans) benefits.")),
    (C, '''A = P.mean_income(ip, "benef_eta", ["eta", "sesso"], year=Y).unstack("sesso"); display(A.round(0))
old = ["65 - 69", "70 - 74", "75 - 79", "80 - 84", "85 - 89", "90 - 94", "95 ed oltre"]
print("women / men, 65+ bands:", (A.mean_month.Femmine / A.mean_month.Maschi).loc[old].round(3).to_dict())
for s in ("Femmine", "Maschi"):
    mm = A.mean_month[s].loc[old]; print(f"{SEXL[s]} 65+: mean from {mm.min():,.0f} ({mm.idxmin()}) to {mm.max():,.0f} ({mm.idxmax()})")
n = A.pensioners; print(f"pensioners 65+: {n.loc[old].sum().sum() / n.sum().sum() * 100:.1f}% of all; women among 85+: {n.loc[old[4:], 'Femmine'].sum() / n.loc[old[4:]].sum().sum() * 100:.1f}%")
fig, ax = plt.subplots(figsize=(6.8, 3.6)); a = A.mean_month.iloc[4:]; xx = np.arange(len(a))
ax.plot(xx, a.Femmine, color=ITALY_C, lw=2.4, marker="o", label="women"); ax.plot(xx, a.Maschi, color=EU_C, lw=2.4, marker="o", label="men")
ax.set_xticks(xx, [c.replace(" ed oltre", "+") for c in a.index], rotation=45, fontsize=7); ax.set(ylim=(0, None), ylabel="EUR a month, gross", title=f"The gap opens at retirement and stays, {Y}"); ax.legend(frameon=False); fig.tight_layout(); save(fig, "47_age_sex")'''),
    (M, ("## 3. By type and cumulo (2025)\n"
        "Groups of types (IVS = old age, early, invalidity and survivors' pensions from contributions; indemnity = work-injury annuities; assistance = social and civil-invalidity benefits) and the cumulo tables of 07.1.")),
    (C, '''TT = P.mean_income(ip, "benef_tipo_sesso", ["tiposi", "sesso"], year=Y).unstack("sesso"); display(TT.round(0))
rows = []
for k in P.CUMULO_TYPES:
    s = P.cumulo_summary(ip, k, "sesso", year=Y)
    for sex, r in s.iterrows():
        rows.append({"type": k, "sex": sex, "only_month": r.eur_type_only / 12, "cumulo_month": (r.eur_type_cumulo + r.eur_other_cumulo) / 12, "own_in_cumulo_month": r.eur_type_cumulo / 12, "only_m": (r.recipients - r.in_cumulo) / 1e6, "cumulo_m": r.in_cumulo / 1e6})
TC = pd.DataFrame(rows).set_index(["type", "sex"]); display(TC.round(2))
for k in ("vecchiaia", "superstiti"):
    cl = P.cumulo_classes(ip, k, Y); lo = pd.Series([P.amount_lower_bound(c) for c in cl.index], index=cl.index)
    med = {c: P.class_percentile((lambda t: t[t.cum == (c == "cumulo")])(P.cumulo(ip, k, "importo", Y)).groupby("imp")["count"].sum(), 0.5) for c in ("only", "cumulo")}
    print(f"{k} {Y}: below 1000 only {cl.only[lo < 1000].sum():.1f}% / cumulo {cl.cumulo[lo < 1000].sum():.1f}%; median only {med['only']:,.0f}, cumulo {med['cumulo']:,.0f}")
fig, ax = plt.subplots(figsize=(6.8, 3.6)); bars = [("old age only", "vecchiaia"), ("survivors' only", "superstiti"), ("invalidity only", "invalidita"), ("assistance only", "assistenza")]
yy = np.arange(len(bars)); ax.barh(yy + 0.2, [TC.loc[(k, "Femmine"), "only_month"] for _, k in bars], 0.4, color=ITALY_C, label="women"); ax.barh(yy - 0.2, [TC.loc[(k, "Maschi"), "only_month"] for _, k in bars], 0.4, color=EU_C, label="men")
ax.set_yticks(yy, [b[0] for b in bars]); ax.invert_yaxis(); ax.set(xlabel=f"mean pension income a month, EUR, gross, {Y}", title="With a single type, women receive less in every type but survivors'"); ax.legend(frameon=False); fig.tight_layout(); save(fig, "47_type_sex")'''),
    (M, ("## 4. By area (2025)\n"
        "Classes by area of residence and sex. Centre-North = North-West, North-East, Centre; South = South and Islands; abroad shown apart (pensions paid abroad are often partial, for short Italian careers).")),
    (C, '''t = ip[ip.table == "benef_area_importo_sesso"]
AR = P.income_summary(t, ["zona", "sesso"]); display(AR.round(1))
macro = t.assign(zona=t.zona.map({"Nord ovest": "Centre-North", "Nord est": "Centre-North", "Centro": "Centre-North", "Sud": "South", "Isole": "South", "Estero": "Abroad"}))
MA = pd.concat([P.income_summary(macro, ["zona", "sesso"]), P.income_summary(macro.assign(sesso="Totale"), ["zona", "sesso"])]).sort_index(); display(MA.round(1))
for z in ("Centre-North", "South"):
    for s in ("Femmine", "Maschi", "Totale"):
        r = MA.loc[(z, s)]; print(f"{z} {SEXL[s]}: mean {r.mean_month:,.0f}, median {r['median']:,.0f}, below 1000 {r.below_1000_pct:.1f}%, 3000+ {r.from_3000_pct:.1f}%")
print(f"South / Centre-North median: women {MA.loc[('South', 'Femmine'), 'median'] / MA.loc[('Centre-North', 'Femmine'), 'median']:.3f}, men {MA.loc[('South', 'Maschi'), 'median'] / MA.loc[('Centre-North', 'Maschi'), 'median']:.3f}")
print(f"women / men median: Centre-North {MA.loc[('Centre-North', 'Femmine'), 'median'] / MA.loc[('Centre-North', 'Maschi'), 'median']:.3f}, South {MA.loc[('South', 'Femmine'), 'median'] / MA.loc[('South', 'Maschi'), 'median']:.3f}")
fig, ax = plt.subplots(figsize=(6.8, 3.4)); grp = [(z, s) for z in ("Centre-North", "South") for s in ("Femmine", "Maschi")]; yy = np.arange(len(grp))
ax.barh(yy, [MA.loc[g, "below_1000_pct"] for g in grp], color=[ITALY_C if g[1] == "Femmine" else EU_C for g in grp])
ax.set_yticks(yy, [f"{g[0]}, {SEXL[g[1]]}" for g in grp]); ax.invert_yaxis(); ax.set(xlabel=f"% of pensioners with less than 1000 EUR a month, gross, {Y}", title="Four women in ten in the South are below 1000 EUR"); fig.tight_layout(); save(fig, "47_area_below_1000")'''),
    (M, ("## 5. By region (2025)\n"
        "Mean income a month by region of residence and sex (INPS refuses classes by region, so no medians). Rank 1 = highest. For a single region's claim, its rank among the 20 is the placebo test.")),
    (C, '''R = P.mean_income(ip, "benef_regione_sesso", ["regione", "sesso"], year=Y).mean_month.unstack("sesso")
R.index = R.index.map(P.region_key); R = R[R.index.notna()]
R["gap_pct"] = (1 - R.Femmine / R.Maschi) * 100; R["south"] = R.index.isin(P.SOUTH)
R0 = P.mean_income(ip, "benef_regione_sesso", ["regione", "sesso"], year=Y0).mean_month.unstack("sesso"); R0.index = R0.index.map(P.region_key); R0 = R0[R0.index.notna()]
R["women_real_chg_pct"] = (R.Femmine / (R0.Femmine * defl.loc[Y] / defl.loc[Y0]) - 1) * 100; R["men_real_chg_pct"] = (R.Maschi / (R0.Maschi * defl.loc[Y] / defl.loc[Y0]) - 1) * 100
display(R.sort_values("Femmine").round(1))
for c in ("Femmine", "Maschi", "gap_pct"):
    print(f"{c}: min {R[c].min():,.1f} ({R[c].idxmin()}), max {R[c].max():,.1f} ({R[c].idxmax()}); rank of Calabria {int(R[c].rank(ascending=False)['CALABRIA'])} of {len(R)}")
print("South regions in the bottom 8 for women:", R.Femmine.nsmallest(8).index.isin(P.SOUTH).sum(), "| gap, South median", round(R[R.south].gap_pct.median(), 1), "Centre-North median", round(R[~R.south].gap_pct.median(), 1))
fig, ax = plt.subplots(figsize=(6.6, 5.4)); r = R.sort_values("Femmine"); yy = np.arange(len(r))
ax.hlines(yy, r.Femmine, r.Maschi, color=PEER_C, lw=2); ax.scatter(r.Femmine, yy, color=ITALY_C, label="women", zorder=3); ax.scatter(r.Maschi, yy, color=EU_C, label="men", zorder=3)
ax.set_yticks(yy, [k.title() + (" *" if s else "") for k, s in zip(r.index, r.south, strict=True)], fontsize=8); ax.legend(frameon=False, loc="lower right")
ax.set(xlabel=f"mean pension income a month, EUR, gross, {Y} (* South)", title="Lower in the South, for women and men"); fig.tight_layout(); save(fig, "47_regions_sex")'''),
    (M, ("## 6. 2021-2025: nominal and real\n"
        "Means of each year, in EUR of 2025 (HICP). These are not the same people: every year new retirees enter (with higher pensions on average) and the oldest leave. "
        "Pensions are indexed every January to the previous year's prices (FOI index, provisional, settled later): 2022 +1.7% provisional (1.9% final), 2023 +7.3% provisional (8.1% final, settled in December 2023), "
        "2024 +5.4%; in 2023 and 2024 pensions above four times the minimum got only a share of it, on their whole amount (INPS circulars 197/2021, 20/2023, 1/2024). "
        "Means are exact (total amount / pensioners); percentiles are interpolated, and the 10th and 25th are not reliable here: fixed amounts such as the social allowance and the minimum pension "
        "cross class boundaries between years (the social allowance moved from the 250-499 to the 500-749 class), so uniform spreading inside a class misplaces them.")),
    (C, '''cols = ["mean_month", *P.INCOME_QS]
N = S[cols]; RL = P.to_real(N, Y, defl)
for s in ("Femmine", "Maschi", "Totale"):
    n, r = N.xs(s, level="sesso"), RL.xs(s, level="sesso")
    print(f"--- {SEXL[s]}"); display(pd.DataFrame({"nominal_chg_pct": (n.loc[Y] / n.loc[Y0] - 1) * 100, "real_chg_pct": (r.loc[Y] / r.loc[Y0] - 1) * 100}).round(1).T)
print("real mean, EUR of 2025:", RL.mean_month.unstack("sesso").round(0).to_dict())
print("year-on-year HICP %:", (defl.pct_change() * 100).loc[Y0:Y].round(1).to_dict())
M_ = RL.mean_month.unstack("sesso"); idx = M_ / M_.loc[Y0] * 100; display(idx.round(1))
fig, ax = plt.subplots(figsize=(6.8, 3.6))
for s, col in (("Femmine", ITALY_C), ("Maschi", EU_C)): ax.plot(idx.index, idx[s], color=col, lw=2.6, marker="o", label=SEXL[s])
ax.axhline(100, color=INK2, lw=0.8, ls=":"); ax.set_xticks(idx.index); ax.set(ylabel=f"real mean, {Y0} = 100", title="2022 cut real pensions; by 2025 women are back, men are not"); ax.legend(frameon=False); fig.tight_layout(); save(fig, "47_real_mean")'''),
    (M, ("### Robustness: a real threshold on a class boundary\n"
        "Prices rose 18.4% from 2021 to 2025, so 2500 EUR of 2021 are about 2959 EUR of 2025, close to the 3000 boundary. The share at or above 2500 in 2021 against the share at or above 3000 in 2025 "
        "compares (almost) the same real threshold without interpolation; 2959 < 3000, so the 2025 share is slightly understated.")),
    (C, '''b = ip[ip.table == "benef_importo"]; f = defl.loc[Y] / defl.loc[Y0]; print(f"2500 EUR of {Y0} = {2500 * f:,.0f} EUR of {Y}")
for s in ("Femmine", "Maschi", None):
    g = b if s is None else b[b.sesso == s]; lo = g.imp.map(P.amount_lower_bound)
    a = g[(g.year == Y0) & (lo >= 2500)]["count"].sum() / g[g.year == Y0]["count"].sum() * 100; c = g[(g.year == Y) & (lo >= 3000)]["count"].sum() / g[g.year == Y]["count"].sum() * 100
    print(f"{SEXL.get(s, 'all')}: {Y0} at or above 2500 {a:.1f}% -> {Y} at or above 3000 {c:.1f}%")'''),
    (M, ("### Robustness: turnover\n"
        "Within each five-year age band 65-84 the mean is still not a fixed group (people move up a band), but entries of new retirees, concentrated at 60-69, and deaths, concentrated at 85+, weigh less. "
        "The year-by-year path separates the 2023 indexation step.")),
    (C, '''AG = P.mean_income(ip, "benef_eta", ["year", "eta", "sesso"]).mean_month.unstack(["eta", "sesso"])
AGR = P.to_real(AG, Y, defl)
bands = ["65 - 69", "70 - 74", "75 - 79", "80 - 84"]
chg = ((AGR.loc[Y] / AGR.loc[Y0] - 1) * 100).unstack("sesso").loc[bands]; display(chg.round(1))
print("real mean, all ages, by year:", RL.mean_month.unstack("sesso").round(0).to_dict("index"))
yoy = (RL.mean_month.unstack("sesso").pct_change() * 100).round(1); display(yoy)'''),
]

NOTEBOOKS["47_pension_income"].append((M, """## Takeaways (descriptive, not causal)
- **The distribution (2025).** 16.41 million pensioners; gross pension income a month (yearly / 12): women mean 1,629 EUR, median about 1,420 (class 1250-1499); men 2,169 and about 1,941 (class 1750-1999). Women's mean is 75% of men's. Below 1,000 EUR: 33.5% of women, 21.2% of men; 3,000 or more: 9.9% and 21.0%. The 15.3% of pensioners at 3,000 or more receive 34.3% of all pension income.
- **Age.** The gap opens at 55-64 and stays: from 65 to 84 women receive 70-73% of men's mean; above 85 the ratio rises to 77-84%, where survivors' pensions weigh more (women are 63.5% of pensioners aged 85+).
- **Type.** With only one type, women receive less in old age (1,724 against 2,482 a month), invalidity (1,069 against 1,448) and assistance (641 against 665), more in survivors' pensions (1,124 against 571). Women with an old-age pension in cumulo reach 2,316, of which 1,208 their own old-age pension.
- **Area.** Median 1,550 (women) and 2,125 (men) in the Centre-North, 1,240 and 1,551 in the South; below 1,000 EUR 27.6% and 15.4% in the Centre-North, 41.6% and 29.0% in the South. The gap between women and men is smaller in the South (median ratio 0.80 against 0.73) because men's pensions are lower there. Pensioners living abroad (0.37 million) have a median of about 218 EUR: mostly partial pensions for short Italian careers.
- **Regions (means; INPS refuses classes by region).** Women from 1,431 (Puglia) to 1,806 (Emilia-Romagna), men from 1,707 (Calabria) to 2,450 (Lombardia); the eight southern regions are the eight lowest for women. The gap is smallest in Calabria (13.5%, 20th of 20) and largest in Veneto (29.2%).
- **2021-2025 in real terms (HICP).** Mean real pension income fell 5.5% in 2022 (prices +8.7%, January indexation 1.7%), recovered with the 2023 and 2024 indexations, and in 2025 is back to 2021 for women (+0.1%) but 2.7% lower for men (all −1.3%). 2023-24 indexation gave pensions above four times the minimum only part of the price rise, on their whole amount. Without interpolation: 16.1% had at least 2,500 EUR in 2021 (2,959 of 2025), 15.3% at least 3,000 in 2025 (men 22.3% to 21.0%, women 10.3% to 9.9%).
- **Robustness.** Means are exact; 10th and 25th percentiles are not reliable (fixed amounts such as the social allowance cross class boundaries). These are different people each year: within age bands 70-84 the real mean rose (men +0.4 to +2.5%, women +4.4 to +6.4%), at 65-69 it fell (−8.6% and −7.6%), so turnover moves the totals and the 2021-2025 change of the same people is not identified.
- **Limits.** Gross amounts; pensions only (no earnings, rents, household income); income a month is yearly / 12 (pensions are paid in 13 instalments, so the cheque is about 12/13 of these amounts; to be confirmed for the class definition); the minimum-based indexation thresholds are in monthly instalments, not in these units. Descriptive: nothing here says why women's or the South's pensions are lower.
"""))
