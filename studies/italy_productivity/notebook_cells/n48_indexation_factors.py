"""Cells of notebook 48_indexation_factors (post 07.3, fourth of the pension series)."""
from . import NOTEBOOKS, C, M

NOTEBOOKS["48_indexation_factors"] = [
    (M, ("# 48 - Anchoring the indexation of pensions to prices, wages and GDP (post `07.3`)\n"
        "Pensions in payment follow prices in most OECD countries, but eight mix prices and wages and four prices and GDP or the wage bill (OECD, Pensions at a Glance 2025). In Italy wages counted too from 1975 to the 1992 reform (d.lgs. 503/1992, art. 11: prices only, from 1994). "
        "Five anchors are compared: prices; wages; half prices and half real GDP growth, never above prices (the Greek formula); the lowest of prices, wages and real GDP; the highest of prices, wages and 2.5% (the UK rule for the state pension). All with a floor at 0% (our choice for every anchor), and on two levels: full price increase up to a threshold, the anchor only above it, with thresholds of 1000, 2000 and 3000 EUR gross a month.\n\n"
        "**Disclosure**: the lowest of three with a threshold of 2000 EUR is the proposal of the party ORA! (interview of its secretary to Il Progressista, 7 November 2026), of which the author is a volunteer. It is one of the cases compared, with the same tests as the others.\n\n"
        "**What stays open**: which wage series and which year. "
        "Sources: panel (Eurostat HICP, real and nominal GDP; AMECO compensation per employee), Istat contractual wages, INPS Casellario 2021-2025, INPS rules of notebook 47. Descriptive: what each rule would have given with the figures of those years, not what would have happened to spending or to the economy.")),
    (C, '''from cifresignificative.core.sources import istat_contracts
from cifresignificative.studies.italy_productivity.analysis import pensions as P
ip = pd.read_parquet(P.INPS); one = lambda ind: wide(panel, ind, [ITALY])[ITALY]
prices, gdp, ngdp, wages = one("hicp_inflation"), one("gdp_growth"), one("gdp_nominal_meur").pct_change() * 100, one("ameco_comp_per_employee_ncu").pct_change() * 100
w = istat_contracts.load_wages(); w = w[w.group == "Z3620"].set_index("month")["index"]; g = w.groupby(w.index.year).agg(["mean", "count"]); contract = g["mean"].where(g["count"] == 12).pct_change() * 100'''),
    (M, ("## 1. The three factors, year by year\n"
        "Growth over the year before, %. `wages` = compensation per employee (AMECO, national accounts); `contract` = contractual hourly wages (Istat, yearly mean). `rule` = the lowest of prices, wages and real GDP, not below zero. Prices and real GDP are published with one decimal, so two factors can share the lowest value: those years are counted as ties (`lowest`), not given to one factor.")),
    (C, '''F = P.indexation_factors(prices, wages, gdp); D = F.assign(contract=contract, nominal_gdp=ngdp); display(D.round(2))
print("years:", len(F), "| which factor is the lowest (a tie is its own case):", F.lowest.value_counts().to_dict(), "| ties:", {int(y): (r.lowest, r.prices, r.gdp) for y, r in F[F.tie].iterrows()}, "| with ties given to the first of prices, wages, GDP (not used):", F.binding.value_counts().to_dict(), "| years at zero:", int((F.rule == 0).sum()), F.index[F.rule == 0].tolist(), "| years with the lowest factor below prices:", int((F.rule < F.prices.clip(lower=0) - 1e-9).sum()))
cum = lambda s, a, b: (np.prod(1 + s.loc[a + 1:b] / 100) - 1) * 100
print("2005-2025 cumulated %:", {k: round(float(cum(s, 2005, 2025)), 1) for k, s in {"prices": prices, "wages": wages, "contractual wages": contract, "real GDP": gdp, "nominal GDP": ngdp}.items()})
for name, ws in (("compensation per employee", wages), ("contractual wages", contract)):
    H = pd.DataFrame({y: P.anchor_rates(prices.loc[y], ws.loc[y], gdp.loc[y]) for y in range(2006, 2026)}).T; c20 = ((1 + H / 100).prod() - 1) * 100
    print(f"anchors 2005-2025, {name}: cumulated", c20.round(1).to_dict(), "| purchasing power", (((1 + c20 / 100) / (1 + cum(prices, 2005, 2025) / 100) - 1) * 100).round(1).to_dict(), "| years at zero", (H == 0).sum().to_dict(), "| years above prices (wages)", int((ws.loc[2006:2025] > prices.loc[2006:2025]).sum()))
    paid = (1 + H / 100).cumprod().sum() * 12  # EUR thousand paid in 2006-2025 (20 years) on a pension of 1000 EUR a month in 2005
    print(f"  paid in 20 years on 1000 EUR a month in 2005, {name}, EUR thousand:", paid.round(1).to_dict(), "| against prices", (paid - paid["prices"]).round(1).to_dict(), "| %", ((paid / paid["prices"] - 1) * 100).round(1).to_dict())
'''),
    (M, ("## 2. What each anchor would have given in January 2022-2026\n"
        "Each January uses the factors of the year before; for prices, the rate actually set for pensions (final value), which is the official one.")),
    (C, '''fac = pd.DataFrame({t: {"prices (official rate)": r["rate"], "wages": wages.loc[t - 1], "contractual wages": contract.loc[t - 1], "real GDP": gdp.loc[t - 1]} for t, r in P.INDEX_RULES.items()}).T; display(fac.round(2)); print(fac.round(2).to_dict("index"))
R = {k: pd.DataFrame({t: P.anchor_rates(fac.loc[t, "prices (official rate)"], fac.loc[t, k], fac.loc[t, "real GDP"]) for t in fac.index}).T for k in ("wages", "contractual wages")}
for k, v in R.items(): print(k); print(v.round(2).to_string())'''),
    (M, ("## 3. Cost by anchor and threshold\n"
        "Sum of the five January increases, EUR billion a year at full effect, gross. Same pensioners and amounts for every rule (Casellario of the December before; each January starts from the real pensions). The income is the yearly amount / 12, all pensions of a person together. "
        "Yardsticks: rules applied, ordinary rule by slices, full price increase for everybody.")),
    (C, '''IC = P.indexation_costs(ip); tt, tq = IC.xs("Totale", level="row").sum() / 1e3, IC.xs("Top quarto", level="row").sum() / 1e3
print(f"applied {tt.actual:.1f} (top quarter {tq.actual:.1f}); ordinary rule {tt.normal:.1f} ({tq.normal:.1f})")
rows = []
for k, v in R.items():
    for anchor in v.columns:
        for th in (1000, 2000, 3000):
            q = P.protected_costs(ip, v[anchor].to_dict(), th).sum(); rows.append({"wage series": k, "anchor": anchor, "threshold": th, "total": q.total, "top quarter": q.top, "others": q.total - q.top})
Q = pd.DataFrame(rows); T = Q.pivot_table(index=["wage series", "anchor"], columns="threshold", values=["total", "top quarter"], sort=False).round(1); display(T); print(T.to_string())
b25 = ip[(ip.table == "benef_importo") & (ip.year == 2025)]; c25 = b25.groupby("imp")[["count", "amount_meur"]].sum(); lo = c25.index.map(P.amount_lower_bound)
for th in (1000, 2000, 3000): print(f"{th} EUR or more a month in 2025 (exact, INPS classes): {c25['count'][lo >= th].sum() / 1e6:.2f} m persons = {c25['count'][lo >= th].sum() / c25['count'].sum() * 100:.1f}%")'''),
    (M, ("## 4. A pension of a given amount, December 2021 to January 2025\n"
        "Four steps, as in notebook 47: rules applied, and the five anchors above 2000 EUR.")),
    (C, '''x0 = np.array([1500, 2000, 2500, 3000, 5000.0]); a = x0 * 12 / 13; four = (2022, 2023, 2024, 2025)
for t in four: a = P.indexed_rata(a, P.INDEX_RULES[t])
L = {"applied": (a / (x0 * 12 / 13) - 1) * 100}
for k, v in R.items():
    for anchor in v.columns:
        b = x0.copy()
        for t in four: b = P.protected_income(b, P.INDEX_RULES[t]["rate"], v.loc[t, anchor], 2000)
        L[f"{anchor} ({k})"] = (b / x0 - 1) * 100
L = pd.DataFrame(L, index=x0.astype(int)).T.round(1); display(L); print(L.to_string())'''),
    (M, ("## 5. January 2027 with the budget bill\n"
        "The bill passed by the Chamber on 22 December 2026 (Senate bill 2132, art. 1 c. 234) goes back, for 2027 only, to one coefficient on the whole pension: 100% up to four times the minimum, then 90, 60, 47, 37 and 32%, with guarantee bands. The government's first text (art. 55) had 85 and 53%. "
        "The rate is provisional: 3.2% (decree of 13 November 2026, Gazzetta Ufficiale 274 of 24 November, art. 2). Persons and amounts are those of December 2025, the latest Casellario, so this January stays out of the totals above.\n\n"
        "Checks on the first text: the technical report has a saving of 1.476 billion EUR at 2.8%; the Parliamentary Budget Office (UPB, hearing of 12 November 2026) has 23.5% of pensioners above four times the minimum and an elasticity of spending to prices of 82.1%, against 96.8% with the ordinary rule.")),
    (C, '''cost = lambda rule: P.indexation_costs(ip, {2027: rule}, base=2025).loc[2027]
B = {k: cost(r) for k, r in P.RULES_2027.items()}
for k, o in B.items(): a, q = o.loc["Totale"], o.loc["Top quarto"]; print(f"{k}: {a.actual / 1e3:.2f} bn (full {a.full / 1e3:.2f}), less than the ordinary rule {(a.normal - a.actual) / 1e3:.2f}; top quarter {q.actual / 1e3:.2f} = {q.actual / a.actual * 100:.1f}% of the cost, its part of the cut {(q.normal - q.actual) / 1e3:.2f}; elasticity to prices {a.actual / a.full * 100:.1f}%")
b = ip[(ip.table == "benef_importo") & (ip.year == 2025)].groupby("imp")[["count", "amount_meur"]].sum().reindex(P.AMOUNT_ORDER); g = P.person_grid(b["count"], b.amount_meur); l4 = 4 * P.RULES_2027["chamber"]["minimo"]; up = g.x > l4 * 13 / 12
print(f"above four times the minimum ({l4:.2f} EUR an instalment = {l4 * 13 / 12:.0f} a month, yearly / 12): {g.w[up].sum() / 1e6:.2f} m persons = {g.w[up].sum() / g.w.sum() * 100:.1f}%, with {(g.x * g.w)[up].sum() / (g.x * g.w).sum() * 100:.1f}% of the income; half-income line {B['chamber'].line.iloc[0]:.0f}")
i28 = cost({**P.RULES_2027["initial"], "rate": 2.8}).loc["Totale"]; print(f"first text at 2.8%: cut {(i28.normal - i28.actual) / 1e3:.2f} bn (technical report 1.476) | UPB, first text: 23.5% of pensioners above four times the minimum, elasticity 82.1%, ordinary rule 96.8% (compare with the lines above)")
x7 = np.array([2000, 2500, 3000, 4000, 5000, 6000.0]); y7 = x7 * 12 / 13; E = pd.DataFrame({f"{k}, {u}": (P.indexed_rata(y7, P.RULES_2027[k]) / y7 - 1) * (100 if u == "%" else x7) for k in ("chamber", "normal") for u in ("%", "EUR a month")}, index=x7.astype(int)); display(E.round(2)); print(E.round(2).to_string())'''),
    (M, ("## 6. What if the bands of the 2027 bill had applied in every January 2022-2026\n"
        "Same exercise as sections 3 and 4: the bands of the bill (100, 90, 60, 47, 37, 32% on the whole pension, with guarantee bands) at each year's own rate and minimum. It has no threshold to choose and no other indicator than prices, so it stands beside the anchors, not among them. **Hypothetical**: the bill has this rule for 2027 only.")),
    (C, '''I27 = P.indexation_costs(ip, P.RULE_2027_EVERY_YEAR); h, hq = (I27.xs(k, level="row") / 1e3 for k in ("Totale", "Top quarto")); ap = IC.xs("Totale", level="row") / 1e3; diff = h.actual - ap.actual
print(f"2027 bands every January: {h.actual.sum():.1f} bn (applied {ap.actual.sum():.1f}, difference {diff.sum():.1f}); top quarter {hq.actual.sum():.1f} = {hq.actual.sum() / h.actual.sum() * 100:.1f}%")
print("by January:", h.actual.round(2).to_dict(), "| against the rules applied:", diff.round(2).to_dict(), f"| 2023-2024 {diff[[2023, 2024]].sum():+.1f}, 2022, 2025 and 2026 {diff[[2022, 2025, 2026]].sum():+.1f}")
z = x0 * 12 / 13
for t in four: z = P.indexed_rata(z, P.RULE_2027_EVERY_YEAR[t])
print("by amount, December 2021 to January 2025, %:", dict(zip(x0.astype(int).tolist(), ((z / (x0 * 12 / 13) - 1) * 100).round(1).tolist())), "| applied", L.loc["applied"].to_dict())'''),
]

NOTEBOOKS["48_indexation_factors"].append((M, """## Takeaways (descriptive, not causal)
- **Real GDP is the lowest most often.** From 2006 to 2025 the lowest of the three is real GDP growth alone in 13 years of 20, prices alone in 3 and wages in 2; in the other 2 years (2019 and 2024) prices and real GDP tie at the published decimal (0.6 and 1.1), and the rule gives the same rate whichever is named. Prices and wages are nominal and real GDP is not.
- **Over twenty years.** Prices +48.0%, compensation per employee +35.6%, real GDP +7.6%. An amount indexed every year only with the anchor would have grown 43.1% with wages, 29.3% with half prices and half GDP, 17.2% with the lowest of three: purchasing power -3.3%, -12.6% and -20.8%. With the highest of prices, wages and 2.5% it would have grown 93.5% (+30.7%): it takes the best year of each and never gives it back. With contractual wages: 42.4% (wages) and 12.8% (lowest).
- **What twenty years of payments add up to.** A pension of 1000 EUR a month in 2005, paid from 2006 to 2025, costs 291.6 thousand EUR gross with prices; 282.2 with wages (-3.2%), 269.1 half and half (-7.7%), 258.4 with the lowest of three (-11.4%), 331.4 with the highest (+13.6%). One pension, not total spending: INPS classes start in December 2021 here, and the pensioners of 2005 are mostly not those of 2025.
- **Cost, threshold 2000 EUR.** The increases of January 2022-2026 would have cost 58.9 billion EUR a year with full prices, 60.5 with wages, 55.9 with the half-and-half formula, 52.2 with the lowest of three, 65.2 with the highest (UK rule); applied 50.2, ordinary rule 57.3. Wages cost more than prices because compensation per employee grew 6.79% in 2021, after the short-time work of 2020: with contractual wages they give 55.4 (the lowest of three 49.8, the highest 62.6).
- **The threshold matters as much as the anchor.** Lowest of three: 42.8 with 1000 EUR, 56.1 with 3000; half and half: 51.8 and 57.6; wages: 62.5 and 59.5; highest: 74.0 and 61.6. Pensioners at or above the threshold in 2025: 11.90, 6.31 and 2.51 million (72.5, 38.4, 15.3%).
- **By amount**, December 2021 to January 2025, threshold 2000: a pension of 3000 EUR +17.2% with wages, +15.5% half and half, +13.5% lowest, +20.2% highest, +10.1% with the rules applied; one of 5000 +17.3, +14.4, +11.2, +22.4, +7.6%.
- **January 2027.** With the bill passed by the Chamber, at the provisional 3.2% and with the pensioners of 2025, the increase would cost 10.06 billion EUR a year, against 11.62 with the ordinary rule (9.87 with the government's first text): 1.56 less, all of it from pensions above four times the minimum (2651 EUR a month, yearly / 12), 3.59 million persons = 21.9%, all in the top quarter, which would get 40.7% of the increase instead of 48.7%. A pension of 3000 EUR a month would rise by 86.40 EUR instead of 94.88, one of 5000 by 75.20 instead of 144.39.
- **The 2027 bands in every January 2022-2026 (hypothetical).** The five increases would have cost 49.0 billion EUR a year against the 50.2 applied: 0.8 more in 2023-2024, when the cuts applied were deeper, and 2.0 less in 2022, 2025 and 2026, when the ordinary rule held. The top quarter would have got 19.6 (39.9%). By amount, December 2021 to January 2025: +15.3% for 2500 EUR a month, +10.0% for 3000, +6.1% for 5000 (applied +14.8, +10.1, +7.6%).
- **Limits.** The wage series, the year and the floor at zero are our choice; data are the revised ones, not those known each January; each January starts from the real pensions, so the differences do not add up from one year to the next; no effect on the economy is considered.
"""))
