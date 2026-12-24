"""Cells of notebook 49_pensions_europe (post 07.5, last of the pension series)."""
from . import NOTEBOOKS, C, M

NOTEBOOKS["49_pensions_europe"] = [
    (M, ("# 49 - Why Italy's pension spending differs from the other members (post `07.5`)\n"
        "Four explanations are often given for Italy's pension spending: assistance counted as pensions, survivors' pensions, small pension funds, taxes on pensions. Each is tested alone: how much of the distance from the median of the other members is left once it is taken into account? "
        "**The tests use different years, sources and countries: their effects are never added up.** Base: ESSPROS old-age and survivors' pensions, 2024, which also count occupational schemes run by private bodies (narrower than COFOG in post 07: no services, no lump sums). "
        "Sources: Eurostat ESSPROS and national accounts, INPS (topped-up pensions, GIAS accounts), OECD SOCX and Pensions at a Glance 2025, European Commission Ageing Report 2024 and MISSOC. Descriptive, not causal.")),
    (C, '''from cifresignificative.studies.italy_productivity.analysis import pensions as P
d, ip, gias = P.load_esspros(), pd.read_parquet(P.INPS), pd.read_parquet(P.GIAS)
show = lambda name, s: print(f"{name}:", {k: round(v, 2) for k, v in P.vs_others(s).items()}, "| top", s.sort_values(ascending=False).round(1).head(5).to_dict())
for y in (2008, 2014, 2019, 2023, 2024):
    r = P.pension_ratio(d, panel, y)
    for c in ("total", "old", "survivors"): show(f"{y} {c}", r[c])'''),
    (M, ("## 1. Assistance inside pensions\n"
        "Income-related parts paid within old-age and survivors' pensions in Italy, 2024. The State's share of every instalment (GIAS group 3) is a way of financing, not assistance, and is left out. "
        "The means-tested share of ESSPROS is not comparable: Spain and Austria record their minimum supplements as means-tested benefits, Italy does not (the entitlement does not depend on income, only the amount does).")),
    (C, '''a = P.assistance_in_pensions(ip, gias); gdp24 = wide(panel, "gdp_nominal_meur", [ITALY])[ITALY][2024]
print((a / 1e3).round(2).to_dict(), f"total {a.sum() / 1e3:.2f} bn = {a.sum() / gdp24 * 100:.2f}% of GDP")
print("top-up on 1 January, old age + survivors, bn:", {y: round(P.minimum_topup_meur(ip, y) / 1e3, 2) for y in range(2022, 2027)})
t = ip[(ip.table == "integrate_minimo") & (ip.year == 2024) & ip.catego.isin(["Vecchiaia", "Superstite"])]; print(f"topped-up pensions: {t['count'].sum() / 1e6:.2f} m")
mt = (P.spending_by_type(d, "MT").loc[2024] / P.spending_by_type(d).loc[2024] * 100)[["OLD", "SRV"]]; display(mt.round(1).dropna(how="all"))'''),
    (M, "## 2. Survivors' pensions: more recipients or larger amounts?"),
    (C, '''for y in (2019, 2023, 2024):
    f = P.survivors_factors(d, panel, y)
    for c in f: show(f"{y} {c}", f[c])
f = P.survivors_factors(d, panel, 2024); display(f.sort_values("spend_pct_gdp", ascending=False).round(1))
it, md = f.loc[ITALY], f.drop(ITALY).median()
print(f"Italy's spending with the median recipients: {it.spend_pct_gdp * md.per_100_65plus / it.per_100_65plus:.2f}; with the median amount: {it.spend_pct_gdp * md.per_recipient_pct_gdppc / it.per_recipient_pct_gdppc:.2f}; actual {it.spend_pct_gdp:.2f}")
display(pd.read_csv(P.SURVIVOR_RULES).drop(columns=["source", "url", "evidence"]))'''),
    (M, ("## 3. Pension funds\n"
        "OECD SOCX 2021, public and private spending for old age and survivors (20 members with both). Italy's private part is mostly the severance pay (TFR), so the test is run with and without it. Stock on stock: funded share of accrued entitlements.")),
    (C, '''pp = P.public_private(); display(pp.sort_values("total", ascending=False).round(2)); print(len(pp), "members; missing:", sorted(set(EU27_ISO3) - set(pp.index)))
s = P.funded_share(d); show("funded share of entitlements 2021", s); print(s.round(1).sort_values().to_dict())'''),
    (M, "## 4. The four explanations, one at a time"),
    (C, '''T = P.explanation_tests(d, panel, ip, gias); display(T.round(2)); print(T.round(2).to_string())
g = T.gap.unstack()[["before", "after"]]; print(((1 - g.after / g.before) * 100).round(1).to_dict())'''),
    (M, "## 5. How pensions are paid for"),
    (C, '''c = P.contribution_rates(); show("contribution rate at the average wage 2024", c); print(len(c), "members; missing:", sorted(set(EU27_ISO3) - set(c.index)))
ar = pd.read_parquet(PROCESSED / "ageing_report.parquet"); ar = ar[(ar.sheet == "b") & (ar.year == 2022) & ar.iso3.isin(EU27_ISO3) & (ar.section == "Baseline as % of GDP")]
z = {v: ar[ar.variable == v].drop_duplicates("iso3").set_index("iso3").value for v in ("Public pensions, contributions", "Public pensions, gross")}
for k, v in z.items(): show(k, v)
cov = (z["Public pensions, contributions"] / z["Public pensions, gross"] * 100).dropna(); show("contributions / spending", cov)'''),
]

NOTEBOOKS["49_pensions_europe"].append((M, """## Takeaways (descriptive, not causal)
- **No single explanation closes the gap.** Old-age and survivors' pensions were 15.15% of GDP in 2024 against 9.07% for the median of the other 26 (1st): 6.08 points. Taking the assistance out of Italy only leaves 5.43; dropping survivors' pensions everywhere 4.31; adding private pensions (2021, 20 members, before 5.87) 5.66, or 4.86 without Italy's severance pay; after taxes (2023, before 5.64) 3.70. Italy stays in the first three each time. The effects are not added up.
- **Assistance** inside these pensions: 14.36 billion EUR in 2024, 0.65% of GDP (social allowance 6.42, minimum top-up 5.45, fourteenth 1.47, supplements 1.02), an upper bound.
- **Survivors**: 28.8 recipients per 100 residents aged 65+ against 25.8 (12th), but 33.0% of GDP per head each against 19.5% (4th). With the median recipients Italy would spend 2.10% of GDP, with the median amount 1.38%, against 2.35%.
- **Funds**: funded schemes hold 2.1% of accrued entitlements in Italy and 3.1% in the median member (18th of 27); Denmark (74%), the Netherlands (49%) and Sweden (36%) are the exceptions.
- **Contributions**: 33.0% of the average wage, the highest of the 22 members in the OECD (median 22.0); in 2022 contributions covered 70% of public pension spending against 93% (22nd of 24).
- **Limits.** Different years, samples and sources per test; net/gross ratios of the whole function applied to pensions; members record State payments and income-related supplements differently; the data do not separate longer careers from more generous rules.
"""))
