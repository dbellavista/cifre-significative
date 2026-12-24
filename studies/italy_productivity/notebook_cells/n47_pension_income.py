"""Cells of notebook 47_pension_income (post 07.2, third of the pension series)."""
from . import NOTEBOOKS, C, M

NOTEBOOKS["47_pension_income"] = [
    (M, ("# 47 - How much pensioners receive a month (post 07.2)\n"
        "Pensioners (persons) by band of monthly pension income, in absolute numbers: by sex, area, cumulo, and the 2021-2025 change in real terms; a short look at 2500 EUR and more; age by means; regions by an estimate.\n\n"
        "Sources: Casellario centrale dei pensionati (INPS osservatori; all institutions, pensioners at 31 December) in `inps_pensioni.parquet`: `benef_importo` (classes of income by sex, 2021-2025), "
        "`benef_area_importo_sesso` (classes by area and sex, 2025 only), `cumulo_vecchiaia_importo` and `cumulo_superstiti_importo` (classes, only that type against cumulo), `benef_eta` (age and sex), "
        "`benef_regione_sesso` (region and sex, 2025), `benef_tipo_sesso` (groups of types). Income a month = total gross pension income of the year / 12. "
        "Six bands, all INPS class boundaries: below 750, 750-999, 1000-1499, 1500-1999, 2000-2999, 3000 and more; 2000-2999 is split at 2500 where the post looks at it. Prices: Italian HICP (`hicp_inflation`, panel), yearly averages; the law indexes pensions on another index (FOI) and with a lag of one year: see the index offset in section 8. "
        "Limits: gross amounts, pensions only (no earnings, rents or household income); INPS publishes no classes by age, region or type except old age and survivors (cumulo tables). Descriptive, not causal.")),
    (C, '''from cifresignificative.studies.italy_productivity.analysis import pensions as P
from cifresignificative.core.deflators import italy_deflator
ip = pd.read_parquet(P.INPS); Y = 2025; Y0 = 2021
defl = italy_deflator(2020); print("HICP index (2020 = 1):", defl.loc[Y0:Y].round(4).to_dict())
SEXL = {"Femmine": "women", "Maschi": "men", "Totale": "all"}
LAB = [t[0] for t in P.TIERS_SPLIT]'''),
    (M, ("## 1. How many pensioners in each band (2025)\n"
        "Persons per band by sex, their shares, women's share of each band, and the share of all pension income each band receives.")),
    (C, '''b = ip[(ip.table == "benef_importo") & (ip.year == Y)]
T = P.tier_table(b, "sesso", tiers=P.TIERS_SPLIT); T.loc["Totale"] = T.sum(); display((T / 1e6).round(2)); sh = T.div(T.sum(axis=1), axis=0) * 100; display(sh.round(1))
print(f"pensioners: {T.loc['Totale'].sum() / 1e6:.2f} m", int(T.loc["Totale"].sum()), "women", int(T.loc["Femmine"].sum()), f"({T.loc['Femmine'].sum() / T.loc['Totale'].sum() * 100:.1f}%)")
print("women's share of each band %:", (T.loc["Femmine"] / T.loc["Totale"] * 100).round(1).to_dict()); print(f"women among those below 1000: {(T.loc['Femmine', '<750'] + T.loc['Femmine', '750-999']) / (T.loc['Totale', '<750'] + T.loc['Totale', '750-999']) * 100:.1f}%")
A = P.tier_table(b.assign(sesso="Totale"), "sesso", value="amount_meur", tiers=P.TIERS_SPLIT).loc["Totale"]; print(f"pension income {A.sum() / 1e3:.1f} bn EUR; share by band %:", (A / A.sum() * 100).round(1).to_dict())
six = P.tier_table(b, "sesso", tiers=P.TIERS); six.loc["Totale"] = six.sum(); print("six bands, millions:", (six / 1e6).round(2).to_dict("index")); print("six bands, share %:", six.div(six.sum(axis=1), axis=0).mul(100).round(1).to_dict("index"))
lo = T["<750"] + T["750-999"]; print(f"below 1000: {lo.loc['Totale'] / 1e6:.2f} m (women {lo.loc['Femmine'] / 1e6:.2f}, men {lo.loc['Maschi'] / 1e6:.2f}); {lo.loc['Femmine'] / T.loc['Femmine'].sum() * 100:.1f}% of women, {lo.loc['Maschi'] / T.loc['Maschi'].sum() * 100:.1f}% of men")'''),
    (M, ("## 2. Between 2500 and 3000 EUR (2025)\n"
        "The 2500 EUR line is an INPS class boundary, so these counts are exact. Persons from 2500 up, by sex, area and cumulo; and the line in the measure of a monthly instalment (13 a year): 2500 x 12 / 13.")),
    (C, '''hi = T["2500-2999"] + T["3000+"]; print(f"2500 and more: {hi.loc['Totale'] / 1e6:.2f} m = {hi.loc['Totale'] / T.loc['Totale'].sum() * 100:.1f}% of pensioners (women {hi.loc['Femmine'] / 1e6:.2f} m = {hi.loc['Femmine'] / T.loc['Femmine'].sum() * 100:.1f}%, men {hi.loc['Maschi'] / 1e6:.2f} m = {hi.loc['Maschi'] / T.loc['Maschi'].sum() * 100:.1f}%)")
print(f"2500-2999: {T.loc['Totale', '2500-2999'] / 1e6:.2f} m (women {T.loc['Femmine', '2500-2999'] / 1e6:.2f}, men {T.loc['Maschi', '2500-2999'] / 1e6:.2f}); income share of 2500+ {(A['2500-2999'] + A['3000+']) / A.sum() * 100:.1f}% ({A['2500-2999'] / A.sum() * 100:.1f}% from 2500-2999)")
cc = b.groupby("imp")[["count", "amount_meur"]].sum().reindex(P.AMOUNT_ORDER); top = cc[::-1].cumsum()[::-1] / cc.sum() * 100; display(top.round(1).rename(columns={"count": "persons_pct_from_here", "amount_meur": "income_pct_from_here"}))
print(f"below 1500: {100 - top.loc['1500 - 1749', 'count']:.1f}% of pensioners receive {100 - top.loc['1500 - 1749', 'amount_meur']:.1f}% of the income; below 1000: {100 - top.loc['1000 - 1249', 'count']:.1f}% of pensioners, {100 - top.loc['1000 - 1249', 'amount_meur']:.1f}% of the income")
for nm, g in (("all", b), ("women", b[b.sesso == "Femmine"]), ("men", b[b.sesso == "Maschi"]), ("all, 2021", ip[(ip.table == "benef_importo") & (ip.year == Y0)])):
    r = P.top_income_threshold(g); print(f"half of the pension income goes to those at {r['x']:.0f} EUR or more a month ({nm}): {r['persons'] / 1e6:.2f} m = {r['persons_pct']:.1f}% of pensioners; exact bracket: from {r['lo']:.0f} {r['lo_income_pct']:.1f}% of the income ({r['lo_persons_pct']:.1f}% of pensioners), from {r['hi']:.0f} {r['hi_income_pct']:.1f}% ({r['hi_persons_pct']:.1f}%)")
print(f"2021 half-income line in euro of {Y}: {P.top_income_threshold(ip[(ip.table == 'benef_importo') & (ip.year == Y0)])['x'] * defl.loc[Y] / defl.loc[Y0]:.0f}")
print(f"2500 EUR a month in the post's measure = {2500 * 12 / 13:.0f} EUR per instalment (13 a year)")
ar = ip[(ip.table == "benef_area_importo_sesso") & (ip.year == Y)]; Z = P.tier_table(ar, "zona", tiers=P.TIERS_SPLIT); Zh = Z["2500-2999"] + Z["3000+"]
print("2500+ by area, thousands:", (Zh / 1e3).round(0).to_dict(), "| % of the area:", (Zh / Z.sum(axis=1) * 100).round(1).to_dict(), "| % of all 2500+:", (Zh / Zh.sum() * 100).round(1).to_dict())
print("2500-2999 by area, thousands:", (Z["2500-2999"] / 1e3).round(0).to_dict())
for k in ("vecchiaia", "superstiti"):
    g = P.tier_table(P.cumulo(ip, k, "importo", Y), "cum", tiers=P.TIERS_SPLIT); print(f"{k}: share in cumulo by band %:", (g.loc[True] / g.sum() * 100).round(1).to_dict())'''),
    (M, ("## 3. Where: the five areas (2025)\n"
        "Bands by area of residence (North-West, North-East, Centre, South, Islands) and abroad. INPS publishes this table for 2025 only.")),
    (C, '''Z6 = P.tier_table(ar, "zona"); display((Z6 / 1e3).round(0)); print("% of the area:", Z6.div(Z6.sum(axis=1), axis=0).mul(100).round(1).to_dict("index")); print("% of the band:", Z6.div(Z6.sum()).mul(100).round(1).to_dict("index"))
print("% of the area below 1000:", ((Z6["<750"] + Z6["750-999"]) / Z6.sum(axis=1) * 100).round(1).to_dict())
res = Z6.drop("Estero"); print("% of the band, residents in Italy only:", res.div(res.sum()).mul(100).round(1).to_dict("index")); print("% of pensioners resident in Italy:", (res.sum(axis=1) / res.sum().sum() * 100).round(1).to_dict()); print(f"residents in Italy {res.sum().sum() / 1e6:.2f} m; abroad {Z6.loc['Estero'].sum():,.0f}, below 750: {Z6.loc['Estero', '<750'] / Z6.loc['Estero'].sum() * 100:.1f}%")
Zs = P.tier_table(ar, ["zona", "sesso"]); print("below 1000 by area and sex, % of the group:", ((Zs["<750"] + Zs["750-999"]) / Zs.sum(axis=1) * 100).round(1).to_dict())'''),
    (M, ("## 4. Cumulo by band (2025)\n"
        "Recipients of old-age and of survivors' pensions by band of total pension income, only that type against cumulo with other types (exact: classes by cumulo are published).")),
    (C, '''for k in ("vecchiaia", "superstiti"):
    g = P.tier_table(P.cumulo(ip, k, "importo", Y), "cum", tiers=P.TIERS_SPLIT); print(f"{k} millions, only / cumulo:", (g / 1e6).round(2).to_dict("index")); print(f"{k} cumulo share by band %:", (g.loc[True] / g.sum() * 100).round(1).to_dict(), f"| all {g.loc[True].sum() / g.sum().sum() * 100:.1f}%")
SV = P.cumulo(ip, "superstiti", "importo", Y); SV = SV[SV.cum]
W = pd.DataFrame({v: P.tier_table(SV, "cum", value=v, tiers=P.TIERS_SPLIT).loc[True] for v in ("count", "amount_type_meur", "amount_other_meur")})
W = W.groupby([{"<750": "<1000", "750-999": "<1000", "2500-2999": "2000-2999", "2000-2499": "2000-2999"}.get(i, i) for i in W.index], sort=False).sum(); W.loc["all"] = W.sum()
W["survivors_month"] = W.amount_type_meur * 1e6 / W["count"] / 12; W["other_month"] = W.amount_other_meur * 1e6 / W["count"] / 12; W["survivors_pct"] = W.amount_type_meur / (W.amount_type_meur + W.amount_other_meur) * 100
print("survivors' pension with other types, by band of total income (persons, mean EUR a month of each part, weight %):"); print(W[["count", "survivors_month", "other_month", "survivors_pct"]].round(1).to_string())'''),
    (M, ("## 5. Age and type (means: no classes published)\n"
        "Mean pension income a month by five-year age band, and by type for those who receive only one type.")),
    (C, '''AG = P.mean_income(ip, "benef_eta", ["eta", "sesso"], year=Y).unstack("sesso"); display(AG.round(0))
old = ["65 - 69", "70 - 74", "75 - 79", "80 - 84", "85 - 89", "90 - 94", "95 ed oltre"]
print("women / men, 65+ bands:", (AG.mean_month.Femmine / AG.mean_month.Maschi).loc[old].round(3).to_dict())
n = AG.pensioners; print(f"women among 85+: {n.loc[old[4:], 'Femmine'].sum() / n.loc[old[4:]].sum().sum() * 100:.1f}%")
rows = {k: P.cumulo_summary(ip, k, "sesso", year=Y) for k in P.CUMULO_TYPES}
for k, c in rows.items(): print(f"{k}: only this type, mean a month", (c.eur_type_only / 12).round(0).to_dict(), "| cumulo total", ((c.eur_type_cumulo + c.eur_other_cumulo) / 12).round(0).to_dict(), "| own", (c.eur_type_cumulo / 12).round(0).to_dict())
S = P.income_by_sex(ip); print("mean a month 2025:", S.loc[Y, "mean_month"].round(1).to_dict(), "women / men", round(S.loc[(Y, "Femmine"), "mean_month"] / S.loc[(Y, "Maschi"), "mean_month"], 3))'''),
    (M, ("## 5b. Medians, Centre-North and South, regional means, real means\n"
        "Percentiles are interpolated inside the INPS class they fall in (`class_percentile`: the class is exact, the point inside it is an estimate); the 10th and 25th percentiles are not reliable, because fixed amounts (minimum pension, social allowance) pile up near class boundaries. "
        "Centre-North = North-West, North-East and Centre; South = South and Islands (residents in Italy; classes by area exist for 2025 only). Regional means by sex: `benef_regione_sesso`; the gap is 1 - women's mean / men's mean. "
        "Real means: nominal means in euros of 2025 (`to_real`, HICP yearly averages). The pensioners of each year are different people (new pensions, deaths), so a change of the mean is not the change of anybody's pension; "
        "and the HICP rose a little more than the index the pensions follow (section 8).")),
    (C, '''cols = ["mean_month", "p10", "p25", "median", "p75", "p90", "median_class", "below_1000_pct", "from_3000_pct", "income_from_3000_pct"]; display(S.loc[Y][cols].round(1))
print("median a month 2025 (interpolated):", S.loc[Y, "median"].round(0).to_dict(), "| class of the median:", S.loc[Y, "median_class"].to_dict(), "| women / men", round(S.loc[(Y, "Femmine"), "median"] / S.loc[(Y, "Maschi"), "median"], 3))
arz = ar[ar.zona != "Estero"]; arz = arz.assign(zone=np.where(arz.zona.isin(["Sud", "Isole"]), "South", "Centre-North")); ZS = P.income_summary(arz, ["zone", "sesso"]); display(ZS[["pensioners", "mean_month", "median", "median_class", "below_1000_pct", "from_3000_pct"]].round(1))
print("median by zone and sex:", ZS["median"].round(0).to_dict()); print("below 1000 by zone and sex %:", ZS.below_1000_pct.round(1).to_dict())
RM = P.mean_income(ip, "benef_regione_sesso", ["regione", "sesso"], year=Y).mean_month.unstack("sesso"); RM.index = RM.index.map(P.region_key); RM = RM[RM.index.notna()]; RM["gap_pct"] = (1 - RM.Femmine / RM.Maschi) * 100; RM["south"] = RM.index.isin(P.SOUTH); display(RM.sort_values("Femmine").round(1))
print(f"women's mean by region: {RM.Femmine.min():,.0f} ({RM.Femmine.idxmin()}) to {RM.Femmine.max():,.0f} ({RM.Femmine.idxmax()}); the eight lowest are all in the South: {bool(RM.sort_values('Femmine').south.iloc[:8].all())}")
print(f"gap women / men by region: smallest {RM.gap_pct.min():.1f}% ({RM.gap_pct.idxmin()}), largest {RM.gap_pct.max():.1f}% ({RM.gap_pct.idxmax()}); median South {RM.gap_pct[RM.south].median():.1f}%, Centre-North {RM.gap_pct[~RM.south].median():.1f}%; Italy {(1 - S.loc[(Y, 'Femmine'), 'mean_month'] / S.loc[(Y, 'Maschi'), 'mean_month']) * 100:.1f}%")
mm = S.mean_month.unstack("sesso"); real = P.to_real(mm, Y, defl); display(pd.concat({"nominal": mm, f"euro of {Y}": real}, axis=1).round(0))
print(f"real mean against {Y0}, % (HICP):", ((real / real.loc[Y0] - 1) * 100).round(1).to_dict("index"))
ag = P.mean_income(ip, "benef_eta", ["year", "eta"]).mean_month.unstack("eta"); agr = P.to_real(ag, Y, defl); print(f"real mean by age band, {Y0} to {Y}, % (different people each year):", ((agr.loc[Y] / agr.loc[Y0] - 1) * 100).round(1).to_dict())'''),
    (M, ("## 6. Regions: an estimate\n"
        "INPS publishes classes by area, and counts and means by region, not classes by region. Estimate: each region takes the true class distribution of its area and sex, rescaled by (mean of the region) / (mean of the area). "
        "Backtest: predict each of the five areas from its zone (Centre-North = North-West, North-East, Centre; South = South, Islands) with the same rule and compare with the true classes. "
        "The step region-in-area is smaller than area-in-zone (regional means are within 9% of the area mean), so the backtest is, if anything, harsh.")),
    (C, '''errs = []
for zs in (["Nord ovest", "Nord est", "Centro"], ["Sud", "Isole"]):
    for sx in ("Femmine", "Maschi"):
        g = ar[ar.zona.isin(zs) & (ar.sesso == sx)]; cg = g.groupby("imp")["count"].sum(); mg = g.amount_meur.sum() / g["count"].sum()
        for z in zs:
            a = ar[(ar.zona == z) & (ar.sesso == sx)]; ca = a.groupby("imp")["count"].sum(); k = a.amount_meur.sum() / a["count"].sum() / mg
            for lim in (1000, 2500, 3000):
                act, pred = P.class_cdf(ca, lim) * 100, P.class_cdf(cg, lim / k) * 100
                errs.append({"area": z, "sex": sx, "limit": lim, "below_pred_minus_actual": pred - act})
E = pd.DataFrame(errs); print("error in points, share below the limit (estimate - actual):"); display(E.groupby("limit").below_pred_minus_actual.agg(mean="mean", mean_abs=lambda x: x.abs().mean(), max_abs=lambda x: x.abs().max()).round(2))
R = P.region_tier_estimate(ip, Y); print("max difference between estimated bands and the exact regional count:", round((R[LAB].sum(axis=1) - R.n).abs().max(), 6)); print("k of the regions against their area: min", round(R.k.min(), 3), "max", round(R.k.max(), 3), "sd", round(R.k.std(), 3))
G = R.groupby("regione")[["n", *LAB]].sum(); G["below1000"] = (G["<750"] + G["750-999"]) / G.n * 100; G["from2500"] = (G["2500-2999"] + G["3000+"]) / G.n * 100; G["n_below1000"] = G["<750"] + G["750-999"]; G["n_from2500"] = G["2500-2999"] + G["3000+"]
display(G[["n", "below1000", "from2500", "n_below1000", "n_from2500"]].sort_values("below1000").round(1)); print("estimated persons below 1000 in the South regions:", int(G.loc[sorted(P.SOUTH), "n_below1000"].sum()), "of", int(G.n_below1000.sum()))'''),
    (M, ("## 7. 2021-2025 in real terms\n"
        "Prices rose by the HICP between 2021 and 2025. Each 2021 threshold (an INPS class boundary: exact) is compared with its exact equivalent in 2025 euros, which falls inside a class: 1250 -> 1479, 1500 -> 1775, 2500 -> 2959. "
        "The 2025 share is interpolated there, with the persons of that class evenly spread (`real_shares`: an estimate). The class boundary nearest to the equivalent (1500, 1750, 3000) is shown beside it and is NOT a real comparison: "
        "it is off the equivalent by the percentage printed below, and that alone moves the share by about as much as the changes to be measured. The counts at the boundaries stay exact as counts. "
        "The nominal counts per band by year are shown for completeness: they mix prices and people and are not read as real changes.")),
    (C, '''bi = ip[ip.table == "benef_importo"]; print("HICP 2021-2025 %:", round((defl.loc[Y] / defl.loc[Y0] - 1) * 100, 1), "| year on year:", (defl.pct_change() * 100).loc[Y0:Y].round(1).to_dict())
RS = P.real_shares(bi, Y0, Y, defl); display(RS.round(2))
for (lo21, sx), r in RS.iterrows():
    print(f"{SEXL[sx]}: {Y0} at least {lo21} {r.pct0:.1f}% -> {Y} at least {r.equivalent:.0f} (the same in euro of {Y}; interpolated) {r.pct1:.1f}%: {r.change:+.1f} points")
print("nearest class boundary against the exact equivalent, %:", {int(k): round(v, 1) for k, v in ((RS.boundary / RS.equivalent - 1) * 100).xs("Totale", level="sesso").items()}, "| share at the boundary minus share at the equivalent, points:", (RS.pct1_boundary - RS.pct1).round(1).to_dict())
print("counts at the class boundaries (exact as counts; only an approximate real comparison):")
for lo21, lo25 in P.REAL_PAIRS:
    for sx in (None, "Femmine", "Maschi"):
        g = bi if sx is None else bi[bi.sesso == sx]; lo = g.imp.map(P.amount_lower_bound); n21, n25 = g[g.year == Y0]["count"].sum(), g[g.year == Y]["count"].sum()
        a21, a25 = g[(g.year == Y0) & (lo >= lo21)]["count"].sum(), g[(g.year == Y) & (lo >= lo25)]["count"].sum()
        print(f"  {SEXL.get(sx, 'all')}: {Y0} at least {lo21} ({lo21 * defl.loc[Y] / defl.loc[Y0]:.0f} of {Y}) {a21 / 1e6:.2f} m = {a21 / n21 * 100:.1f}% | {Y} at least {lo25} {a25 / 1e6:.2f} m = {a25 / n25 * 100:.1f}%")
Tn = P.tier_table(bi.assign(sesso="Totale"), ["year"], tiers=P.TIERS_SPLIT); display((Tn / 1e6).round(2))'''),
    (M, ("## 8. What the indexation cost, by band (2022-2026)\n"
        "Each January the pensions are indexed on the instalment of the December before. The Casellario of December t-1 (persons by class, with the yearly amount of each class) gives the base of the January t indexation. "
        "Persons are spread inside each class (evenly; the open top class with a Pareto tail) keeping each class's persons and total amount; the INPS rule of the year is applied to the instalment (amount a month x 12 / 13): "
        "2022 and 2025-2026 by slices (100% up to 4 times the minimum pension, 90% from 4 to 5, 75% above), 2023 and 2024 one coefficient on the whole pension by band (100, 85, 53, 47, 37, 32% in 2023; 22% above 10 times the minimum in 2024) with the guarantee band, "
        "from the INPS circulars 197/2021, 20/2023, 1/2024 and the 2025-2026 notices. Rates are final values; the minimum pension of each rule is the final one of the year before. `normal` is the same January under the ordinary rule by slices (the yardstick for the cuts of 2023 and 2024), `full` with the whole rate on every pension. "
        "The top quarter is the persons at or above the half-income line of the base December. Limits: the Casellario also contains pensions that follow other rules (assistance, other institutions), persons are not followed, "
        "the 75+ increase of 2023 and the timing of conguagli and of the advance of October-December 2022 are not modelled. Compared with INPS's own figure for 2023.")),
    (C, '''IC = P.indexation_costs(ip); gdp = wide(panel, "gdp_nominal_meur", [ITALY])[ITALY]; casellario = ip[ip.table == "benef_importo"].groupby("year").amount_meur.sum()
rows = []
for t, rule in P.INDEX_RULES.items():
    o = IC.loc[t]; tot, top = o.loc["Totale"], o.loc["Top quarto"]; below = tot.actual - top.actual
    gd = gdp.loc[min(t, 2025)]
    print(f"{t}: rate {rule['rate']}%, bands x minimo {rule['minimo']}: base {casellario.loc[t - 1] / 1e3:.1f} bn; cost {tot.actual / 1e3:.2f} bn (ordinary rule {tot.normal / 1e3:.2f}, cut {(tot.normal - tot.actual) / 1e3:.2f}; full {tot.full / 1e3:.2f}); "
          f"top quarter (from {o.line.iloc[0]:.0f} a month, {top.persons / 1e6:.2f} m) {top.actual / 1e3:.2f} bn = {top.actual / tot.actual * 100:.1f}% of the cost; rest {below / 1e3:.2f} bn; cost / GDP {tot.actual / gd * 100:.2f}%{' (GDP 2025)' if t == 2026 else ''}; "
          f"per pensioner: top quarter {top.actual * 1e6 / top.persons:,.0f} EUR a year, rest {below * 1e6 / (tot.persons - top.persons):,.0f}")
    rows.append({"year": t, "total": tot.actual / 1e3, "normal": tot.normal / 1e3, "top_normal": top.normal / 1e3, "full": tot.full / 1e3, "top": top.actual / 1e3, "top_full": top.full / 1e3})
R8 = pd.DataFrame(rows).set_index("year"); display(R8.round(2))
print(f"2022-2026: cost {R8.total.sum():.1f} bn (full {R8.full.sum():.1f}); top quarter {R8.top.sum():.1f} bn = {R8.top.sum() / R8.total.sum() * 100:.1f}%; taken by the cuts of 2023 and 2024 against the ordinary rule: {(R8.normal - R8.total).loc[[2023, 2024]].sum():.2f} bn, of which top quarter {(R8.top_normal - R8.top).loc[[2023, 2024]].sum():.2f} bn; against full indexation {(R8.full - R8.total).loc[[2023, 2024]].sum():.2f} bn")
print(f"top quarter share of the cost under the ordinary rule in all five years: {R8.top_normal.sum() / R8.normal.sum() * 100:.1f}%")
print(f"cost 2022-2026 as % of the Casellario pension income of 2025: {R8.total.sum() / (casellario.loc[2025] / 1e3) * 100:.1f}%; top quarter received {R8.top.sum() / R8.total.sum() * 100:.1f}% while receiving {P.top_income_threshold(ip[(ip.table == 'benef_importo') & (ip.year == 2025)])['persons_pct']:.1f}% of the persons and half of the income")
pp = {t: (IC.loc[(t, "Top quarto"), "actual"] * 1e6 / IC.loc[(t, "Top quarto"), "persons"], (IC.loc[(t, "Totale"), "actual"] - IC.loc[(t, "Top quarto"), "actual"]) * 1e6 / (IC.loc[(t, "Totale"), "persons"] - IC.loc[(t, "Top quarto"), "persons"])) for t in P.INDEX_RULES}
print(f"per pensioner, sum of the five steps (EUR a year, at full effect): top quarter {sum(v[0] for v in pp.values()):,.0f}, the other three quarters {sum(v[1] for v in pp.values()):,.0f}")
tq = P.top_income_threshold(ip[(ip.table == "benef_importo") & (ip.year == 2025)]); print(f"income per head 2025: top quarter {0.5 * casellario.loc[2025] * 1e6 / tq['persons'] / 12:,.0f} a month, the others {0.5 * casellario.loc[2025] * 1e6 / (16405073 - tq['persons']) / 12:,.0f}: ratio {(0.5 / tq['persons']) / (0.5 / (16405073 - tq['persons'])):.2f}")
print(f"2021 to 2025: pension income (Casellario) +{(casellario.loc[2025] / casellario.loc[2021] - 1) * 100:.1f}%; nominal GDP +{(gdp.loc[2025] / gdp.loc[2021] - 1) * 100:.1f}% (+{(gdp.loc[2025] - gdp.loc[2021]) / 1e3:.0f} bn); indexation 2022-2025 {R8.total.loc[2022:2025].sum():.1f} bn = {R8.total.loc[2022:2025].sum() / ((gdp.loc[2025] - gdp.loc[2021]) / 1e3) * 100:.1f}% of that GDP growth")
for t in (2023, 2024):
    print(f"{t} cost by band, bn:", (IC.loc[t].actual / 1e3).round(2).to_dict())'''),
    (M, ("### Checks of the model\n"
        "(1) INPS's own figure for the 2023 indexation is about 19 billion EUR (presentation of the INPS president) at the provisional rate 7.3%; the model at 7.3% should be close. "
        "(2) The yearly change of the Casellario total is the indexation plus the net flow of new pensions and deaths: the implied flow should be small and of the same order each year. "
        "(3) The CGIL SPI reports, from the technical report of the 2023 budget law, a gross saving against the ordinary rule of 3.535 bn in 2023 and 6.831 bn in 2024 (cumulated), at the rates forecast then: the model against the same rule should be close. "
        "(4) `person_grid` keeps each class's persons and total amount by rescaling the evenly spread incomes to the class mean; when the mean is not at the middle of the class this pushes some persons past a class edge. "
        "Counted here for each base December, with the persons that end in another band; the totals do not depend on it (a class keeps its amount), the split of the cost by band does a little.")),
    (C, '''r73 = dict(P.INDEX_RULES[2023]); r73["rate"] = 7.3; b22 = ip[(ip.table == "benef_importo") & (ip.year == 2022)]; c22 = b22.groupby("imp")[["count", "amount_meur"]].sum().reindex(P.AMOUNT_ORDER)
o73 = P.indexation_cost(P.person_grid(c22["count"], c22.amount_meur), r73).loc["Totale"]; print(f"2023 at the provisional rate 7.3%: cost {o73.actual / 1e3:.2f} bn (full {o73.full / 1e3:.2f}; cut against the ordinary rule {(o73.normal - o73.actual) / 1e3:.2f}, CGIL SPI 3.535, and 6.831 for 2023 and 2024 together); INPS: about 19 bn")
for t in P.INDEX_RULES:
    if t - 1 in casellario.index and t in casellario.index:
        d = (casellario.loc[t] - casellario.loc[t - 1]) / 1e3; idx = R8.total.loc[t]
        print(f"{t}: Casellario total {casellario.loc[t - 1] / 1e3:.1f} -> {casellario.loc[t] / 1e3:.1f} bn (+{d:.1f}); indexation in the model {idx:.1f}; the rest (net flow of new pensions and deaths, extra for the minimum) {d - idx:.1f} bn")
for t in P.INDEX_RULES:  # (4) persons that the rescaling to the class mean moves outside their class
    ct = ip[(ip.table == "benef_importo") & (ip.year == t - 1)].groupby("imp")[["count", "amount_meur"]].sum().reindex(P.AMOUNT_ORDER); gt = P.person_grid(ct["count"], ct.amount_meur); cb = P.class_bounds(P.AMOUNT_ORDER)
    out_ = (gt.x < gt.imp.map(cb.lo)) | (gt.x >= gt.imp.map(cb.hi).fillna(np.inf)); band = lambda v: next(lab for lab, lo, hi in P.TIERS_SPLIT if lo <= v < hi)  # noqa: E731
    moved = gt.x.map(band) != gt.imp.map(cb.lo).map(band)
    print(f"December {t - 1}: {gt.w[out_].sum():,.0f} persons of {gt.w.sum() / 1e6:.2f} m ({gt.w[out_].sum() / gt.w.sum() * 100:.1f}%) outside their class in the grid, {gt.w[moved].sum():,.0f} ({gt.w[moved].sum() / gt.w.sum() * 100:.1f}%) in another band")'''),
    (M, ("### Extra increase for pensions at or below the minimum\n"
        "Law 197/2022 c. 310 and the following budget laws added 1.5 points in 2023 (6.4 for people 75 or older), 2.7 in 2024, 2.2 in 2025, 1.3 in 2026 for pensions at or below the minimum pension. "
        "Order of magnitude: the amount paid to pensions integrated to the minimum (INPS table `integrate_minimo`, totally and partially integrated) times the extra points; it is not in the cost above and the 75+ share of 2023 is missing.")),
    (C, '''im = ip[ip.table == "integrate_minimo"]; ex = {}
for t, e in P.MIN_EXTRA.items():
    a = im[(im.year == t) & im.tipoimp.isin(["Totalmente integrate", "Parzialmente integrate"])]; n_, am = a["count"].sum(), a.amount_meur.sum(); ex[t] = am * e / 100 / 1e3
    print(f"{t}: {n_ / 1e6:.2f} m pensions integrated to the minimum, {am / 1e3:.1f} bn a year; extra {e}% = {ex[t]:.2f} bn")'''),
    (M, ("### Against prices, wages and GDP\n"
        "The January indexations of 2022-2025 are compared with the change of prices (HICP) and of compensation per employee (AMECO, current prices) from 2021 to 2025, and the cost of each with nominal GDP. "
        "A pension of the instalment `y` in December 2021 grows by the product of the four steps; the 2026 step is shown apart. Full indexation is the product of the rates.\n\n"
        "**Index offset.** The two price measures are not the same. The January rates are set by law on the FOI index (consumer prices for the households of workers and employees, without tobacco) and each compensates the inflation of the year before: the four steps of 2022-2025 answer the inflation of 2021-2024. "
        "The deflator of this notebook is the HICP, average of 2021 to average of 2025. A pension indexed in full therefore shows a small 'real' loss by construction, printed below, also against the HICP on the aligned window (average 2020 to average 2024). "
        "It is of the same size as the real changes of the means in section 5b and of the shares in section 7, which are to be read with it.")),
    (C, '''comp = wide(panel, "ameco_comp_per_employee_ncu", [ITALY])[ITALY]; hicp = defl.loc[2025] / defl.loc[2021]
print(f"2021 to 2025: prices +{(hicp - 1) * 100:.1f}%, compensation per employee +{(comp.loc[2025] / comp.loc[2021] - 1) * 100:.1f}%, nominal GDP +{(gdp.loc[2025] / gdp.loc[2021] - 1) * 100:.1f}%")
full4 = np.prod([1 + P.INDEX_RULES[t]["rate"] / 100 for t in (2022, 2023, 2024, 2025)]); print(f"full indexation 2022-2025: +{(full4 - 1) * 100:.1f}%; with 2026: +{(full4 * 1.014 - 1) * 100:.1f}%")
h_ = wide(panel, "hicp_inflation", [ITALY])[ITALY]; al = np.prod(1 + h_.loc[2021:2024] / 100)  # HICP, average 2020 to average 2024: the years the four steps compensate
print(f"index offset: the four January steps (FOI, inflation of 2021-2024) compound to +{(full4 - 1) * 100:.2f}%; HICP average 2021 to average 2025 +{(hicp - 1) * 100:.2f}% (the deflator used here), HICP average 2020 to average 2024 +{(al - 1) * 100:.2f}%: "
      f"a pension indexed in full shows {(full4 / hicp - 1) * 100:.1f}% (aligned window: {(full4 / al - 1) * 100:.1f}%) in real terms by construction")
xf = np.arange(500, 6001, 1.0); yf = xf * 12 / 13
for t in (2022, 2023, 2024, 2025): yf = P.indexed_rata(yf, P.INDEX_RULES[t])
gf = yf / (xf * 12 / 13) - 1; print(f"whole indexation 2022-2025 up to {xf[gf >= gf[0] - 1e-4].max():.0f} EUR a month in December 2021")
x0 = np.array([500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 5000, 6000, 8000.0]); y = x0 * 12 / 13; path = {}
for t in (2022, 2023, 2024, 2025, 2026):
    y = P.indexed_rata(y, P.INDEX_RULES[t]); path[t] = (y / (x0 * 12 / 13) - 1) * 100
PT = pd.DataFrame(path, index=x0).rename_axis("monthly pension income December 2021 (post's measure)"); display(PT.round(1))
for t in (2023, 2024):  # who the cut touched: pensions above four times the minimum
    bt = ip[(ip.table == "benef_importo") & (ip.year == t - 1)].groupby("imp")[["count", "amount_meur"]].sum().reindex(P.AMOUNT_ORDER); gt = P.person_grid(bt["count"], bt.amount_meur); l4 = 4 * P.INDEX_RULES[t]["minimo"] * 13 / 12; m_ = gt.x >= l4
    print(f"January {t}: above four times the minimum ({l4:,.0f} a month): {gt.w[m_].sum() / 1e6:.2f} m pensioners = {gt.w[m_].sum() / gt.w.sum() * 100:.1f}%, with {(gt.x * gt.w)[m_].sum() / (gt.x * gt.w).sum() * 100:.1f}% of the pension income")
lim4 = [4 * P.INDEX_RULES[t]["minimo"] * 13 / 12 for t in (2022, 2023, 2024, 2025, 2026)]; print("four times the minimum in the post's measure, by year:", [round(v) for v in lim4])
for t, v in zip((2022, 2023, 2024, 2025, 2026), lim4, strict=True): print(f"  January {t}: {v:,.0f}; half-income line of the base December {IC.loc[(t, 'Totale'), 'line']:,.0f}")'''),
    (M, ("### Employees' incomes at similar levels, 2021-2024\n"
        "Is there a growth of wages by band? The MEF tables give employees (prevalent income from employment) by class of reddito complessivo, to tax year 2024. For each 2021 level (a month = yearly / 12) the growth is that of the income at the same position in the ranking (percentile). "
        "It is not the same measure as the pension path: positions and not persons, total income and not only the wage, and at the bottom the months and hours worked in the year count too. The pension column is a pension of that amount under the rules, December 2021 to January 2024.")),
    (C, '''from cifresignificative.studies.italy_productivity.analysis import irpef
mef = pd.read_parquet("data/processed/mef_irpef.parquet"); lv = np.array([1000, 1500, 2000, 2500, 3000, 4000, 5000]); yl = lv * 12 / 13
for t in (2022, 2023, 2024): yl = P.indexed_rata(yl, P.INDEX_RULES[t])
W = pd.DataFrame({"employees_2021_24_pct": irpef.growth_at_levels(mef, "DIP", (lv * 12).tolist(), 2021, 2024).to_numpy(), "pension_to_jan_2024_pct": (yl / (lv * 12 / 13) - 1) * 100}, index=lv); display(W.round(1))
n = irpef.taxpayers(mef, "DIP"); print("employees, millions (classes from zero up):", (n.loc[[2021, 2024]] / 1e6).round(2).to_dict(), f"| compensation per employee 2021-2024 +{(comp.loc[2024] / comp.loc[2021] - 1) * 100:.1f}%, nominal GDP +{(gdp.loc[2024] / gdp.loc[2021] - 1) * 100:.1f}%")'''),
]

NOTEBOOKS["47_pension_income"].append((M, """## Takeaways (descriptive, not causal)
- **The bands (2025).** 16.41 million pensioners; gross pension income a month (yearly / 12). Below 1000 EUR: 4.51 million (2.75 below 750 and 1.76 from 750 to 999), 33.5% of women and 21.2% of men; 2.87 million from 1000 to 1499, 2.72 from 1500 to 1999, 3.79 from 2000 to 2999, 2.51 at 3000 or more (15.3%). Women are 62.6% of those below 1000 and 33.2% of those at 3000 or more. Income share: the 3000 and more band receives 34.3% of all pension income, the 4.51 million below 1000 receive 8.6%.
- **2500 and more.** 4.17 million pensioners (25.4%): 1.66 million between 2500 and 2999 and 2.51 at 3000 or more; women 1.55 million (18.4%), men 2.62 million (32.9%). They receive 48.8% of pension income; half of it goes to those at about 2463 EUR or more (4.32 million, 26.3% of pensioners; estimate inside the class 2250-2499), 2120 for women and 2755 for men, and in 2021 the line was 2083, which is 2465 in euro of 2025. 2500 EUR in the post's measure is 2308 EUR per instalment (13 a year).
- **Areas.** Among residents in Italy, the South has 22.1% of pensioners, 31.6% of those below 750 and 16.4% of those at 3000 or more; the North-West 27.5% of pensioners and 31.6% of those at 3000 or more. Share of the area below 1000: North-West 20.4%, North-East 19.9%, Centre 25.3%, South 35.4%, Islands 35.3%. Pensioners abroad: 0.37 million, 80.8% below 750.
- **Cumulo.** Of survivors' pensioners, 94.5% of those at 3000 or more and 61.0% of those from 1000 to 1499 also receive another type; of old-age pensioners about 31% above 1000, 5% below. For those who combine it, the survivors' pension is 45% of pension income below 1000, 49% at 1000-1499, 47% at 1500-1999, 42% at 2000-2999 and 35% from 3000 (means of the band).
- **Regions (an estimate).** Share below 1000 from about 19% (Emilia-Romagna) to about 36% (Calabria); 2500 and more from 18% (Calabria) to 31% (Lombardia). Backtest on the areas: mean error 1.5 points below 1000, 0.2 at 2500, 0.6 at 3000; maximum 3.4, 0.9 and 1.3.
- **Age and type (means).** Women receive 70-73% of men's mean from 65 to 84, 77-84% from 85. With one type: old age 1724 against 2482, survivors' 1124 against 571.
- **Medians and places (2025).** Median pension income a month about 1420 EUR for women and 1941 for men (interpolated inside the INPS class; means 1629 and 2169). Centre-North 1550 and 2125, South 1240 and 1551; below 1000 EUR 41.6% of women in the South. Women's regional mean goes from 1431 (Puglia) to 1806 (Emilia-Romagna), the eight southern regions the lowest; the gap with men is smallest in Calabria (13.5%) and largest in Veneto (29.2%), median 20.6% in the South against 25.4% in the Centre-North.
- **Real means (HICP).** In euros of 2025 the mean fell 5.5% in 2022 and then recovered; 2025 against 2021: women +0.1%, men -2.7%, all -1.3%. By age band the mean rose 2.7-3.8% from 70 to 84 and fell 8.3% at 65-69 (different people each year). A pension indexed in full shows -1.1% on this deflator by construction (index offset, below), so about one point of each of these changes is the offset.
- **2021-2025 in real terms.** The shares at or above a 2021 threshold and at or above its exact equivalent in 2025 euros (interpolated inside the INPS class) are essentially unchanged: 1250 (1479 in 2025) 56.0% to 55.9%; 1500 (1775) 46.1% to 46.2%; 2500 (2959) 16.1% to 16.1%. Women's shares are slightly up (47.1 to 47.2%, 36.0 to 36.8%, 10.3 to 10.6%), men's slightly down (65.6 to 65.0%, 56.9 to 56.1%, 22.3 to 22.0%). Every change is below one point, no more than the uncertainty of the interpolation and of the index offset. The nearest class boundaries (1500, 1750, 3000) are 1.4% away from the equivalents and their shares 0.7-1.0 points away (55.0, 47.1 and 15.3%): they are exact counts (2.51 million at 3000 or more in 2025, 2.59 million at 2500 or more in 2021), not a real comparison.
- **Indexation 2022-2026 (model, not INPS data).** The five January indexations cost 50.2 billion EUR a year (gross): 5.78 in 2022, 21.26 in 2023, 15.28 in 2024, 2.84 in 2025, 5.08 in 2026, that is 0.29%, 0.99%, 0.69% and 0.13% of nominal GDP in the first four. The top quarter (the persons at or above the half-income line) received 20.8 billion, 41.3% of the cost; its share was 48.6-48.7% in 2022, 2025 and 2026 and 38.4-38.8% in 2023 and 2024. Against the ordinary rule by slices, the cuts of 2023 and 2024 (pensions above four times the minimum) took 7.0 billion, all of it inside the top quarter (4.09 in 2023, 2.95 in 2024); against full indexation the distance is 8.3. At the provisional rate the model gives 19.15 billion for 2023 against about 19 from INPS, and a cut of 3.69 against 3.5 reported by the CGIL SPI. A pension up to about 2230 EUR a month in December 2021 grew by 17.0% to January 2025, against prices +18.4% (HICP) and compensation per employee +13.3%; one of 3000 by 10.1%, of 5000 by 7.6%.
- **Against the economy.** From 2021 to 2025 pension income grew by 19.0%, nominal GDP by 23.2% and compensation per employee by 13.3%. Per pensioner, the sum of the five steps is about 4943 EUR a year for the top quarter and 2457 for the others, while its income per head is 2.80 times that of the others. Employees' declared income at the same position in the ranking grew from 2021 to 2024 by 19.7% at 1000 EUR a month, 13.1% at 2000, 8.8% at 3000 and 8.1% at 4000 (positions, not persons).
- **Index offset.** The four January steps of 2022-2025 compound to 17.03% and compensate the inflation of 2021-2024 on the FOI index; the deflator here is the HICP from the average of 2021 to the average of 2025 (+18.36%; +18.59% on the aligned window, average 2020 to average 2024). A pension indexed in full therefore shows -1.1% (-1.3% on the aligned window) in real terms by construction: real changes of this size are not losses or gains of purchasing power measured on the index the law uses.
- **Limits.** Gross amounts; pensions only; yearly / 12 (13 instalments); regions are an estimate; no classes by age or type except old age and survivors; percentiles and the 2025 shares at the real equivalents are interpolated inside a class (persons evenly spread), and the 10th and 25th percentiles are not reliable; the pensioners of each year are different people. In the indexation model the grid moves 2.7-4.0% of the persons past an edge of their class (1.4-2.7% into another band): each class keeps its persons and amount, so the totals hold, while the split of the cost by band is approximate. Descriptive: nothing here says why.
"""))
