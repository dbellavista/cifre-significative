"""Cells of notebook 16_long_history_counterfactual."""
from . import NOTEBOOKS, C, M

NOTEBOOKS["16_long_history_counterfactual"] = [
    (M, "# 16 - Long history and a synthetic-control counterfactual (1960-2024)\nAMECO long series in national currency: compare countries through indices and ratios only. The synthetic Italy is a weighted mix of other countries that best reproduces Italy's real GDP per head before 1995; the gap afterwards is a *descriptive* measure of divergence from that peer mix, not a causal effect of any single policy (the donors are themselves exposed to the euro, the single market and global shocks)."),
    (C, '''lh = load_long(); gdppc = long_wide(lh, "gdp_real_per_head_ncu")
idx = gdppc / gdppc.loc[1995] * 100
fig, ax = plt.subplots(figsize=(8.5, 4.4))
for c, lab in [("DEU", "Germany"), ("FRA", "France"), ("ESP", "Spain"), ("GBR", "UK")]:
    ax.plot(idx.index, idx[c], color=PEER_C, lw=1.5); ax.annotate(lab, (2024, idx.loc[2024, c]), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK2, va="center")
ax.plot(idx.index, idx[ITALY], color=ITALY_C, lw=2.8); ax.annotate("Italy", (2024, idx.loc[2024, ITALY]), xytext=(4, 0), textcoords="offset points", color=ITALY_C, fontweight="bold", va="center")
ax.axvline(1999, color=INK2, lw=0.8, ls=":"); ax.annotate("euro", (1999.3, 20), fontsize=8, color=INK2); ax.set_title("Real GDP per head, 1995 = 100"); ax.set_ylabel("index"); ax.set_xlim(1960, 2030); save(fig, "16_gdp_per_head_long")
g = np.log(gdppc).diff() * 100; dec = pd.DataFrame({f"{d}s": g.loc[d:d + 9].mean() for d in range(1960, 2020, 10)}); dec["2020-24"] = g.loc[2020:2024].mean()
tab = dec.loc[[ITALY, "DEU", "FRA", "ESP"]]; oth = [c for c in EU27_ISO3 if c != ITALY and c in dec.index]
bal = [c for c in oth if gdppc.loc[1960:, c].notna().all()]  # constant set: the 13 members with data since 1960 (Germany before 1991 is AMECO's back-cast)
tab.loc["median of other EU27 (all with data)"] = dec.loc[oth].median(); tab.loc["n members in that median"] = dec.loc[oth].notna().sum()
tab.loc[f"median of the {len(bal)} members with data since 1960"] = dec.loc[bal].median()
print("Average annual growth of real GDP per head, % (decades); the all-members median changes composition in the 1990s (13 to 1989, 20 in 1990, 23 in 1991, 26 from 1995):"); display(tab.round(1))
print("constant set:", bal)'''),
    (C, '''items = [(long_wide(lh, "gfcf_pct_gdp"), "Investment (GFCF), % of GDP", "%"), (long_wide(lh, "gov_debt_pct_gdp"), "Government debt, % of GDP", "%"),
         (long_wide(lh, "wage_share_adjusted_pct_gdp"), "Adjusted wage share, % of GDP", "%"), (long_wide(lh, "unemployment_rate"), "Unemployment rate", "%"),
         (long_wide(lh, "employment_per_head"), "Persons employed per 100 inhabitants", ""), (long_wide(lh, "gdp_real_per_hour_ncu") / long_wide(lh, "gdp_real_per_hour_ncu").loc[1995] * 100, "Real output per hour, 1995 = 100", "index")]
small_multiples_wide(items, ncols=3, name="16_long_overview")'''),
    (C, '''from cifresignificative.studies.italy_productivity.analysis.synth import synthetic_control, placebo_ratios, rmspe
y = np.log(gdppc); y = (y - y.loc[1995]) * 100  # log points relative to 1995
units = [c for c in ["AUT", "BEL", "DNK", "FIN", "FRA", "DEU", "GRC", "IRL", "LUX", "NLD", "PRT", "ESP", "SWE", "GBR", "USA", "JPN", ITALY] if y.loc[1970:2024, c].notna().all()]
donors = [c for c in units if c != ITALY]; pre = (1970, 1994)
w, synth = synthetic_control(y.loc[1970:2024], ITALY, pre, donors)
gap = y[ITALY] - synth
print("Donor weights (> 1%):", {k: round(v, 2) for k, v in w[w > 0.01].sort_values(ascending=False).items()})
print("Pre-1995 fit RMSPE: %.1f log points | gap (Italy minus synthetic) in 2005: %.1f, 2024: %.1f" % (rmspe(y[ITALY], synth, pre), gap.loc[2005], gap.loc[2024]))
ratios = placebo_ratios(y.loc[1970:2024, units], units, pre, (1995, 2024), treated=ITALY)  # Italy is not a donor of the placebos
print("Post/pre RMSPE ratio: Italy %.1f; rank %d of %d; donors' median %.1f" % (ratios[ITALY], int(ratios.rank(ascending=False)[ITALY]), len(ratios), ratios.drop(ITALY).median()))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
axes[0].plot(y.loc[1970:2024].index, y.loc[1970:2024, ITALY], color=ITALY_C, lw=2.6, label="Italy"); axes[0].plot(synth.index, synth, color=EU_C, lw=2.2, ls="--", label="synthetic Italy"); axes[0].axvline(1995, color=INK2, lw=0.8, ls=":")
axes[0].set_title("Real GDP per head (log points, 1995 = 0)"); axes[0].legend(fontsize=8)
for u in donors:
    _, s = synthetic_control(y.loc[1970:2024, units], u, pre, [c for c in units if c not in (u, ITALY)]); axes[1].plot(s.index, y.loc[1970:2024, u] - s, color=PEER_C, lw=0.8, alpha=0.8)
axes[1].plot(gap.index, gap, color=ITALY_C, lw=2.8); axes[1].axhline(0, color=INK2, lw=0.8); axes[1].axvline(1995, color=INK2, lw=0.8, ls=":"); axes[1].set_title("Gap to synthetic control: Italy (blue) and placebo donors (gray)"); axes[1].set_ylabel("log points")
fig.tight_layout(); save(fig, "16_synthetic_control")'''),
]

NOTEBOOKS["16_long_history_counterfactual"].append((M, """## Takeaways (AMECO 1960-2024)
- **Growth faded in steps.** Real GDP per head grew 5.6% a year in the 1960s, 3.2% in the 1970s, 2.2% in the 1980s and 1.4% in the 1990s, then 0.1% in the 2000s and 0.3% in the 2010s (the median of other members: 3.9%, 3.2%, 2.0%, 2.0%, 1.9%, 1.7%). 2020-24 shows a rebound of 1.6% (median 1.4%). Italy was keeping pace until the 1980s and began to lag in the 1990s. **The median changes composition:** it covers the 13 members with data since 1960 up to the 1980s and 26 from the 1990s (20 in 1990, 23 in 1991). On the constant set of 13 (Germany before 1991 is AMECO's back-cast) it is 3.9%, 3.2%, 2.0%, 2.1%, 1.2%, 0.9% and 0.7% in 2020-24: part of the higher all-member median after 2000 comes from the members that joined from 2004. Italy is below the constant set too in the 1990s, 2000s and 2010s, and above it in 2020-24 (the post-pandemic rebound).
- **Counterfactual.** A synthetic Italy built from other countries (mostly Germany 49%, Finland 22%, Belgium 20%) tracks Italian GDP per head almost perfectly in 1970-1994 (error 0.8 log points). From 1995 Italy falls behind: -8.5 log points by 2005 and -20.0 by 2024. Italy's post/pre error ratio is 22.0, the largest of the 17 units tested (donors' median 3.3; each placebo is built from the other donors, without Italy), so the divergence is unusual relative to placebo comparisons. Before the autumn 2026 AMECO edition Germany had no data before 1991 and was left out: the donors were then mostly France, Austria and Japan, with a similar gap and Italy also first in the placebo ranking.
- **Interpretation limits:** the donors are also exposed to the euro, the single market and global shocks, the pool is small (no donor can isolate one policy), and Germany before 1991 is AMECO's back-cast for unified Germany (no level break at 1991, but an estimate by the source, not observed data for that territory). Read it as 'Italy's trajectory departs from its previous peer mix after 1995', not as the effect of one event.
- Other long series (investment, debt, unemployment, employment per head, output per hour) are in the figure for context; hours-based productivity has risen only 8% since 1995 vs 34% in Germany (notebook 17)."""))
