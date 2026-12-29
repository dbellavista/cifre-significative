"""Figures for the Italian series of posts, with optional English labels and the notebook palette.

Figures are drawn for a phone screen (narrow, large text, few labels); see apply_mobile_style.

Usage: uv run python scripts/publication_figures.py [00 ... 07.5]   -> figures/NN_name.png; the numbers quoted in
the post are printed so they can be re-checked against the notebooks before publishing.
Add --lang en for published posts 00-06; --out PATH overrides the figure directory.
"""
import argparse
import textwrap
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from publication_labels import EN

from cifresignificative.core.sources import oecd_regulation as OR
from cifresignificative.core.viz import style
from cifresignificative.core.viz.style import (
    EU_C,
    INK,
    INK2,
    ITALY_C,
    PEER_C,
    SURFACE,
    apply_style,
)
from cifresignificative.core.viz.translation import translate_figure
from cifresignificative.studies.italy_productivity.analysis import industry_panel
from cifresignificative.studies.italy_productivity.analysis import pensions as PEN
from cifresignificative.studies.italy_productivity.analysis import regulation as RGL
from cifresignificative.studies.italy_productivity.analysis import size_class as SC
from cifresignificative.studies.italy_productivity.analysis import size_growth as SG
from cifresignificative.studies.italy_productivity.analysis.data import (
    EU27_ISO3,
    ITALY,
    NINE_SECTIONS,
    PROCESSED,
    aggregate_productivity,
    gdp_pc_growth_decomposition,
    load_long,
    load_panel,
    load_sectors,
    load_sectors64,
    long_wide,
    shift_share,
    wide,
)
from cifresignificative.studies.italy_productivity.analysis.synth import (
    placebo_ratios,
    rmspe,
    synthetic_control,
)
from cifresignificative.studies.italy_productivity.analysis.timeline import (
    government_stats,
    load_governments,
)

OUT = Path("figures")
LANG = "it"
def apply_mobile_style() -> None:
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 11.5, "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11, "axes.titlelocation": "left"})
W_PX = 1080  # phone layout: figures are 5.4 in wide at 200 dpi, shown at about 360 px on a phone, so text is at least 11 pt
END = 2025  # last year of the post: 2025 is a first estimate, said in the text
NAMES = {"DEU": "Germania", "FRA": "Francia", "ESP": "Spagna", "GBR": "Regno Unito", "PRT": "Portogallo", "GRC": "Grecia", "AUT": "Austria", "BEL": "Belgio", "DNK": "Danimarca", "FIN": "Finlandia", "IRL": "Irlanda", "LUX": "Lussemburgo", "NLD": "Paesi Bassi", "SWE": "Svezia", "USA": "Stati Uniti", "JPN": "Giappone"}


def save(fig, name: str, note: str = "", dy: float = -0.02) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if note:
        fig.text(0.0, dy, note, fontsize=7.5, color=INK2, ha="left", va="top")
    if LANG == "en":
        translate_figure(fig, EN)
    fig.savefig(OUT / f"{name}.png", dpi=round(W_PX / 5.4), bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def spread(vals: dict[str, float], gap: float) -> dict[str, float]:
    """Label heights at least `gap` apart (in data units), in the order of the values, so end-of-line labels do not overlap."""
    out, last = {}, -1e9
    for c, v in sorted(vals.items(), key=lambda kv: kv[1]):
        out[c] = max(v, last + gap); last = out[c]
    return out


def fig00_decomposition(panel) -> None:
    dec = gdp_pc_growth_decomposition(panel, 2005, END)
    parts = ["employment rate", "hours per worker", "productivity & demography (residual)"]
    labels = ["Occupazione", "Ore per lavoratore", "Residuo (produttività e demografia)"]
    show = dec.loc[["ITA", "DEU", "FRA", "ESP"]].copy()
    show.loc["Mediana\ndegli altri 26"] = dec.drop("ITA").median()
    show.index = [NAMES.get(i, "Italia" if i == "ITA" else i) for i in show.index]
    print(f"00 decomposition 2005-{END} ({len(dec)} countries, log points x100):\n", show.round(1).to_string())
    print("   rank of Italy by total (1 = lowest):", int(dec["real GDP per head"].rank()["ITA"]), "| lowest:", dec["real GDP per head"].nsmallest(4).round(1).to_dict())
    fig, ax = plt.subplots(figsize=(5.4, 5.6))
    cols = ["#2a78d6", "#eda100", "#8a8a85"]
    pos, neg = np.zeros(len(show)), np.zeros(len(show))
    for part, lab, col in zip(parts, labels, cols, strict=True):
        v = show[part].values; base = np.where(v >= 0, pos, neg)
        ax.barh(range(len(show)), v, left=base, color=col, height=0.62, label=lab, edgecolor=SURFACE, linewidth=2)
        pos += np.where(v >= 0, v, 0); neg += np.where(v < 0, v, 0)
    ax.scatter(show["real GDP per head"], range(len(show)), color=INK, zorder=5, s=28, label="Totale (PIL reale per abitante)")
    for i, t in enumerate(show["real GDP per head"]): ax.annotate(f"{t:+.0f}", (t, i), xytext=(7, -11), textcoords="offset points", fontsize=12, color=INK, fontweight="bold")
    ax.set_yticks(range(len(show)), show.index); ax.invert_yaxis(); ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("punti logaritmici (x100)")
    ax.set_title(f"Da dove viene la crescita\ndel PIL per abitante, 2005-{END}", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.16), ncol=1)
    save(fig, "00_decomposizione_crescita")


def fig00_long(lh) -> None:
    gdp = long_wide(lh, "gdp_real_per_head_ncu"); idx = gdp / gdp.loc[1995] * 100
    g = gdp.apply(np.log).diff() * 100
    dec = pd.DataFrame({f"{d}s": g.loc[d:d + 9].mean() for d in range(1960, 2020, 10)}); dec[f"2020-{END % 100}"] = g.loc[2020:END].mean()
    print("00 growth by decade (% a year):\n", dec.loc[[ITALY, "DEU", "FRA", "ESP"]].round(1).to_string())
    print(f"00 index 1995=100 in {END}:", idx.loc[END, [ITALY, "DEU", "FRA", "ESP", "GBR"]].round(1).to_dict())
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    peers = ["DEU", "FRA", "ESP"]; ypos = spread(idx.loc[END, peers].to_dict(), 9)  # end labels at least 4 index points apart
    for c in peers:
        ax.plot(idx.index, idx[c], color=PEER_C, lw=2)
        ax.annotate(f"{NAMES[c]} {idx.loc[END, c]:.0f}", (END, idx.loc[END, c]), xytext=(END + 2, ypos[c]), textcoords="data", fontsize=11, color=INK2, va="center", arrowprops={"arrowstyle": "-", "color": PEER_C, "lw": 0.6, "shrinkA": 0, "shrinkB": 0})
    ax.plot(idx.index, idx[ITALY], color=ITALY_C, lw=2.8)
    ax.annotate(f"Italia {idx.loc[END, ITALY]:.0f}", (END, idx.loc[END, ITALY]), xytext=(END + 2, idx.loc[END, ITALY] - 4), textcoords="data", color=ITALY_C, fontweight="bold", va="center", fontsize=12)
    ax.axvline(1999, color=INK2, lw=0.8, ls=":"); ax.annotate("euro", (1999.5, 30), fontsize=11, color=INK2)
    ax.axhline(100, color=INK2, lw=0.6, ls=":"); ax.annotate("1995 = 100", (1961, 104), fontsize=11, color=INK2)
    ax.set_title("Crescita del PIL reale per abitante\n(indice, 1995 = 100)", loc="left"); ax.set_ylabel("indice di crescita, non un livello"); ax.set_xlim(1960, END + 22); ax.set_xticks(range(1960, END, 20))
    save(fig, "00_pil_pro_capite_lungo_periodo")


def fig00_synth(lh) -> None:
    gdp = long_wide(lh, "gdp_real_per_head_ncu"); y = (np.log(gdp) - np.log(gdp.loc[1995])) * 100
    units = [c for c in y.columns if c != "EU27" and y.loc[1970:END, c].notna().all()]  # every country of the panel with a complete series from 1970
    donors = [c for c in units if c != ITALY]; pre = (1970, 1994); yy = y.loc[1970:END, units]
    w, synth = synthetic_control(yy, ITALY, pre, donors)
    gap = yy[ITALY] - synth
    ratios = placebo_ratios(yy, units, pre, (1995, END), treated=ITALY)  # Italy is left out of the placebos' donor pools
    print(f"00 synthetic ({len(donors)} donors): weights", {k: round(v, 2) for k, v in w[w > 0.01].sort_values(ascending=False).items()},
          f"| RMSPE pre {rmspe(yy[ITALY], synth, pre):.1f} | gap 2005 {gap.loc[2005]:.1f}, {END} {gap.loc[END]:.1f} | ratio Italy {ratios[ITALY]:.1f} rank {int(ratios.rank(ascending=False)[ITALY])} of {len(ratios)}")
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    ax.plot(yy.index, yy[ITALY], color=ITALY_C, lw=2.8); ax.plot(synth.index, synth, color=EU_C, lw=2.2, ls="--")
    ax.annotate("Italia", (2014, yy.loc[2014, ITALY]), xytext=(2014, yy.loc[2014, ITALY] - 14), textcoords="data", color=ITALY_C, fontweight="bold", ha="center", va="top", fontsize=13)
    ax.annotate("Italia sintetica", (END, synth.loc[END]), xytext=(-4, 10), textcoords="offset points", color=EU_C, fontweight="bold", ha="right", va="bottom", fontsize=13)
    ax.axvline(1995, color=INK2, lw=0.8, ls=":"); ax.annotate("1995", (1995.8, -58), fontsize=11, color=INK2); ax.set_xlim(1970, END + 1)
    ax.set_title("PIL reale per abitante:\nItalia e Italia sintetica", loc="left"); ax.set_ylabel("punti logaritmici (1995 = 0)")
    save(fig, "00_italia_sintetica")
    gaps: dict[str, pd.Series] = {}; pre_err: dict[str, float] = {}; post_err: dict[str, float] = {}  # every unit against its own mix of the others
    for u in units:
        _, s = synthetic_control(yy, u, pre, [c for c in units if c != u and (u == ITALY or c != ITALY)]); gaps[u] = yy[u] - s; pre_err[u] = rmspe(yy[u], s, pre); post_err[u] = rmspe(yy[u], s, (1995, END))
    cut = float(np.median(list(pre_err.values())))
    print(f"00 placebo split at the median pre-1995 error {cut:.2f}:")
    for u in sorted(units, key=lambda u: pre_err[u]): print(f"   {u} pre {pre_err[u]:.1f} post {post_err[u]:.1f} ratio {ratios[u]:.1f} gap {END} {gaps[u].loc[END]:.1f}")
    for name, title, members in [("00_placebo_ben_riprodotti", "Paesi riprodotti bene prima del 1995", [u for u in units if pre_err[u] <= cut]), ("00_placebo_mal_riprodotti", "Paesi riprodotti male prima del 1995", [u for u in units if pre_err[u] > cut])]:
        fig, ax = plt.subplots(figsize=(5.4, 5.6)); others = [u for u in members if u != ITALY]
        ends = spread({u: float(gaps[u].loc[END]) for u in others}, 5.5)
        for u in others:
            gp = gaps[u]; ax.plot(gp.index, gp, color=PEER_C, lw=1.8)
            ax.annotate(NAMES.get(u, u), (END, gp.loc[END]), xytext=(END + 2, ends[u]), textcoords="data", fontsize=11, color=INK2, va="center", arrowprops={"arrowstyle": "-", "color": PEER_C, "lw": 0.5, "shrinkA": 0, "shrinkB": 0})
        ax.plot(gap.index, gap, color=ITALY_C, lw=3); ax.annotate("Italia", (END, gap.loc[END]), xytext=(END + 2, gap.loc[END]), color=ITALY_C, fontweight="bold", va="center", fontsize=12)
        ax.axhline(0, color=INK2, lw=0.8); ax.axvline(1995, color=INK2, lw=0.8, ls=":"); ax.set_xlim(1970, END + 20); ax.set_xticks(range(1970, END, 10))
        ax.set_title(title.replace(" prima", "\nprima"), loc="left"); ax.set_ylabel("scarto dalla propria versione\nsintetica (punti logaritmici)")
        save(fig, name)


def fig00_governments(lh) -> None:
    stats = government_stats(lh, load_governments("1989-01-01"), "1989-01-01")
    st = stats.dropna(subset=["gdp_growth_pa_italy", "gdp_growth_pa_others"]).reset_index(drop=True)
    slower = int((st.gdp_growth_pa_italy < st.gdp_growth_pa_others).sum())
    print(f"00 governments: slower under {slower} of {len(st)}; faster under:", st[st.gdp_growth_pa_italy >= st.gdp_growth_pa_others].government.tolist())
    print(st[["government", "start", "months", "gdp_growth_pa_italy", "gdp_growth_pa_others"]].round(1).to_string())
    diff = st.gdp_growth_pa_italy - st.gdp_growth_pa_others; yy = np.arange(len(st))  # one bar per government: Italy minus the median of the others
    fig, ax = plt.subplots(figsize=(5.4, 0.3 * len(st) + 1.8))
    ax.barh(yy, diff, height=0.65, color=[ITALY_C if d >= 0 else "#e34948" for d in diff])
    ax.set_yticks(yy, [f"{g} ({s.year})" for g, s in zip(st.government, st.start, strict=True)], fontsize=11); ax.invert_yaxis(); ax.axvline(0, color=INK2, lw=0.8)
    ax.set_title(f"Crescita dell'Italia meno mediana UE,\npunti % l'anno, per governo (Italia più lenta: {slower} su {len(st)})", loc="left", fontsize=12); ax.set_ylim(len(st) - 0.4, -0.7)
    ax.set_xlabel("punti percentuali l'anno (rosso: Italia più lenta)")
    save(fig, "00_crescita_per_governo")


SAFE_X = (3.6, 8.4)  # inches of the 12-inch cover: a centred column inside the narrowest crop (4:5 portrait keeps 3.48-8.52); square (3.0-9.0) and 1.5:1 (1.27-10.73) are wider


def _cover(name: str, title: str, subtitle: str, rows: list[tuple[str, float, str]], text, scale: float) -> None:
    """Share/preview image 1200x630 that survives landscape, square and 4:5 portrait centre crops: one stacked column inside SAFE_X (title, subtitle, then label, number and bar per row); the drawn text extents are asserted."""
    bg, fg, dim = "#14181f", "#ffffff", "#9aa3b2"; x0, x1 = SAFE_X
    fig = plt.figure(figsize=(12, 6.3), dpi=100, facecolor=bg); ax = fig.add_axes((0, 0, 1, 1)); ax.set_xlim(0, 12); ax.set_ylim(0, 6.3); ax.axis("off")
    lo = min(0.0, *(v for _, v, _ in rows)); span = scale - lo; zero = x0 + (x1 - x0) * -lo / span  # bars start at zero; a negative value extends left of it
    texts = [ax.text(6, 5.65, textwrap.fill(title, 22), color=fg, fontsize=26, fontweight="bold", ha="center", va="center", linespacing=1.15), ax.text(6, 4.8, textwrap.fill(subtitle, 36), color=dim, fontsize=15, ha="center", va="center")]
    for y, (who, val, col) in zip((3.5, 1.7), rows, strict=True):  # series palette, same as the figures
        texts += [ax.text(x0, y + 0.62, who, color=col, fontsize=22, fontweight="bold", ha="left", va="center"), ax.text(x0, y, text(val), color=col, fontsize=62, fontweight="bold", ha="left", va="center")]
        ax.barh(y - 0.55, (x1 - x0) * val / span, left=zero, height=0.22, color=col)
        if lo < 0: ax.plot([zero, zero], [y - 0.75, y - 0.35], color=dim, lw=2)  # zero mark when a value is negative
    texts.append(ax.text(6, 0.3, "Cifre significative", color=dim, fontsize=12, ha="center", va="center"))
    if LANG == "en":
        translate_figure(fig, EN)
    fig.canvas.draw(); inv = ax.transData.inverted()
    for t in texts:
        a, b = inv.transform(t.get_window_extent()); assert a[0] >= x0 - 0.01 and b[0] <= x1 + 0.01, f"cover {name}: {t.get_text()!r} leaves the portrait-crop safe zone ({a[0]:.2f}-{b[0]:.2f} in)"
    OUT.mkdir(parents=True, exist_ok=True); fig.savefig(OUT / f"{name}_copertina.png", dpi=100, facecolor=bg); plt.close(fig)


def cover00(panel) -> None:
    """Share/preview image 1200x630: the two numbers of the post, readable at thumbnail size and under a centre crop."""
    tot = gdp_pc_growth_decomposition(panel, 2005, END)["real GDP per head"]; it, eu = np.expm1(tot[ITALY] / 100) * 100, np.expm1(tot.drop(ITALY).median() / 100) * 100
    print(f"00 cover: Italy {it:+.1f}%, median of the other {len(tot) - 1} {eu:+.1f}% (real GDP per head 2005-{END})")
    _cover("00", "L'Italia non è povera, è ferma", f"PIL reale per abitante, 2005 - {END}", [("Italia", it, ITALY_C), ("Mediana UE", eu, EU_C)], lambda v: f"{v:+.0f}%".replace("-", "−"), eu)


SECTORS_IT = {"A": "Agricoltura", "B-E": "Industria", "F": "Costruzioni", "G-I": "Commercio, trasporti,\nalloggio e ristorazione", "J": "Informazione e\ncomunicazione", "K": "Finanza e assicurazioni",
              "M_N": "Servizi professionali\ne amministrativi", "O-Q": "PA, istruzione, sanità", "R-U": "Arte e altri servizi"}
INDUSTRIES_IT = {"F": "Costruzioni", "C26": "Computer ed elettronica", "A01": "Agricoltura e allevamento", "M69_M70": "Servizi legali e contabili", "G47": "Commercio al dettaglio", "D": "Elettricità e gas",
                 "I": "Alloggio e ristorazione", "H49": "Trasporto terrestre", "E37-E39": "Rifiuti e fognature", "M71": "Architettura e ingegneria", "G46": "Commercio all'ingrosso", "C13-C15": "Tessile e abbigliamento", "K64": "Servizi finanziari",
                 "H52": "Logistica e magazzinaggio", "J61": "Telecomunicazioni", "N79": "Agenzie di viaggio", "C28": "Macchinari", "M74_M75": "Altri servizi professionali", "C19": "Raffinazione del petrolio", "C24": "Metallurgia di base", "H50": "Trasporto marittimo", "H53": "Poste e corrieri", "G45": "Commercio e riparazione auto", "R93": "Sport e ricreazione", "C33": "Riparazione di macchinari"}
SECT_A, SECT_B = 2005, 2025  # nine sections: 25 members have both years (2025 is a first estimate, Bulgaria and Latvia have no 2025 value added)
IND_B = 2024  # A*64 industries: 2025 exists for few industries yet (Italy 15 of 57)


def _sector_sample(s: pd.DataFrame) -> list[str]:
    """EU27 members with a complete shift-share for the two years (all nine sections)."""
    return [c for c in EU27_ISO3 if c in s.iso3.unique() and shift_share(s, c, SECT_A, SECT_B).notna().all()]


def fig01_index(s: pd.DataFrame, others: list[str]) -> None:
    agg = aggregate_productivity(s)
    cov = agg[[c for c in agg if c in EU27_ISO3]].notna().sum(axis=1); last = SECT_B
    idx = agg.loc[:last] / agg.loc[SECT_A] * 100; med = idx[others].median(axis=1)
    allmed = (agg.loc[:last] / agg.loc[SECT_A] * 100)[[c for c in EU27_ISO3 if c != ITALY and c in agg]].median(axis=1).loc[last]
    print(f"01 (all members with a series in {last}: median {allmed:.1f}; the sample here: {len(others)} others)")
    print(f"01 index 2005=100 in {last}: Italy {idx.loc[last, ITALY]:.1f}, median of {len(others)} others {med.loc[last]:.1f}, DEU {idx.loc[last, 'DEU']:.1f}, FRA {idx.loc[last, 'FRA']:.1f}, ESP {idx.loc[last, 'ESP']:.1f}; coverage {cov.loc[last]} members")
    idx, med = idx.loc[SECT_A:], med.loc[SECT_A:]
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    for c in ["FRA", "ESP"]: ax.plot(idx.index, idx[c], color=PEER_C, lw=1.6)
    ax.plot(idx.index, idx["DEU"], color=PEER_C, lw=2.2); ax.plot(med.index, med, color=EU_C, lw=2.6, ls="--"); ax.plot(idx.index, idx[ITALY], color=ITALY_C, lw=2.8)
    ends = spread({"MED": med.loc[last], "DEU": idx.loc[last, "DEU"], ITALY: idx.loc[last, ITALY]}, 5.5)
    for k, lab, col, v in [("MED", "Mediana UE", EU_C, med.loc[last]), ("DEU", "Germania", INK2, idx.loc[last, "DEU"]), (ITALY, "Italia", ITALY_C, idx.loc[last, ITALY])]:
        ax.annotate(f"{lab} {v:.0f}", (last, v), xytext=(last + 0.7, ends[k]), textcoords="data", color=col, fontweight="bold" if k != "DEU" else "normal", fontsize=11.5, va="center")
    ax.axhline(100, color=INK2, lw=0.6, ls=":"); ax.set_xlim(SECT_A, last + 6.5); ax.set_xticks(range(2005, last, 5))
    ax.set_title("Valore aggiunto reale per ora lavorata\n(indice, 2005 = 100)", loc="left"); ax.set_ylabel("indice di crescita")
    save(fig, "01_produttivita_oraria")


def fig01_shift(s: pd.DataFrame, others: list[str]) -> None:
    dec = pd.DataFrame({c: shift_share(s, c, SECT_A, SECT_B) for c in [ITALY, "DEU", "FRA", "ESP", *others]}).T
    parts = ["within-sector productivity", "reallocation of hours", "interaction"]; labels = ["Dentro i settori", "Spostamento di ore tra settori", "Interazione"]
    show = dec.loc[[ITALY, "DEU", "FRA", "ESP"]].copy(); show.loc[f"Mediana\ndegli altri {len(others)}"] = dec.drop(ITALY).median()
    tot = show.sum(axis=1); tot.iloc[-1] = dec.drop(ITALY).sum(axis=1).median()  # median of totals: medians of the parts do not add up
    show.index = [NAMES.get(i, "Italia" if i == ITALY else i) for i in show.index]
    print(f"01 shift-share {SECT_A}-{SECT_B} (% of 2005 output per hour, {len(others)} others plus Italy):\n", show.round(1).assign(total=tot.values.round(1)).to_string())
    fig, ax = plt.subplots(figsize=(5.4, 5.2)); cols = ["#2a78d6", "#eda100", "#8a8a85"]; pos, neg = np.zeros(len(show)), np.zeros(len(show))
    for part, lab, col in zip(parts, labels, cols, strict=True):
        v = show[part].values; base = np.where(v >= 0, pos, neg)
        ax.barh(range(len(show)), v, left=base, color=col, height=0.62, label=lab, edgecolor=SURFACE, linewidth=2); pos += np.where(v >= 0, v, 0); neg += np.where(v < 0, v, 0)
    ax.scatter(tot.values, range(len(show)), color=INK, zorder=5, s=28, label="Totale")
    for i, (t, end) in enumerate(zip(tot.values, pos, strict=True)): ax.annotate(f"totale {t:+.1f}%", (max(end, t), i), xytext=(6, 0), textcoords="offset points", fontsize=11.5, color=INK, fontweight="bold", va="center")
    ax.set_xlim(None, pos.max() + 9); ax.set_yticks(range(len(show)), show.index); ax.invert_yaxis(); ax.axvline(0, color=INK2, lw=0.8); ax.set_xlabel("variazione % della produttività oraria aggregata")
    ax.set_title(f"Da dove viene la crescita della\nproduttività oraria, {SECT_A}-{SECT_B}", loc="left"); ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.16), ncol=1)
    save(fig, "01_scomposizione_settori")


def fig01_sectors(s: pd.DataFrame, others: list[str]) -> None:
    p = s.pivot_table(index="iso3", columns=["nace_r2", "year"], values="prod")
    g = pd.DataFrame({n: np.log(p[(n, SECT_B)] / p[(n, SECT_A)]) / (SECT_B - SECT_A) * 100 for n in NINE_SECTIONS}); gi = g.loc[ITALY]; gm = g.loc[others].median()
    cnt = g.loc[others].notna().sum()
    print(f"01 sector growth % a year {SECT_A}-{SECT_B} (log): Italy / median of others / n\n", pd.DataFrame({"ITA": gi, "med": gm, "n": cnt}).round(2).to_string(), "\n   Italy below median in", int((gi < gm).sum()), "of", len(gi))
    order = gi.sort_values().index; fig, ax = plt.subplots(figsize=(5.4, 6.4)); yy = np.arange(len(order))
    ax.barh(yy, gi[order], color=ITALY_C, height=0.5, zorder=2); ax.scatter(gm[order], yy, color=EU_C, marker="D", s=46, zorder=3)
    xl = max(gi.max(), gm.max()) + 1.25; xr = xl + 1.15; ax.set_xlim(min(gi.min(), gm.min()) - 0.3, xr + 0.65)
    for y, n in zip(yy, order, strict=True):
        ax.annotate(f"{gi[n]:+.1f}".replace("-0.0", "0.0"), (xl, y), color=ITALY_C, fontweight="bold", fontsize=11.5, ha="right", va="center"); ax.annotate(f"{gm[n]:+.1f}".replace("-0.0", "0.0"), (xr, y), color=EU_C, fontweight="bold", fontsize=11.5, ha="right", va="center")
    ax.annotate("Italia", (xl, -0.9), color=ITALY_C, fontweight="bold", fontsize=11.5, ha="right", va="center"); ax.annotate("Mediana", (xr + 0.1, -0.9), color=EU_C, fontweight="bold", fontsize=11.5, ha="right", va="center")
    ax.set_ylim(len(order) - 0.5, -1.4); ax.set_yticks(yy, [SECTORS_IT[n] for n in order]); ax.axvline(0, color=INK2, lw=0.8); ax.set_xticks(range(-1, 4))
    ax.set_title(f"Produttività oraria per settore,\ncrescita media annua {SECT_A}-{SECT_B}", loc="left"); ax.set_xlabel("% l'anno (barra: Italia, rombo: mediana UE)")
    save(fig, "01_crescita_per_settore")


def fig01_industries() -> None:
    """Within-industry gap against the median of the others, 62 market industries (the accounting of notebook 13), ten largest shortfalls."""
    s64 = load_sectors64(); pv = s64.pivot_table(index="iso3", columns=["nace_r2", "year"], values="prod"); hv = s64.pivot_table(index="iso3", columns=["nace_r2", "year"], values="hours_ths")
    inds = sorted({n for n, _ in pv.columns})

    def within(iso: str) -> pd.Series:
        rows = []
        for n in inds:
            try: p0, p1, h0, h1 = pv.loc[iso, (n, SECT_A)], pv.loc[iso, (n, IND_B)], hv.loc[iso, (n, SECT_A)], hv.loc[iso, (n, IND_B)]
            except KeyError: continue
            if min(p0, p1, h0, h1) > 0 and np.isfinite([p0, p1, h0, h1]).all(): rows.append((n, p0, p1, h0, h1))
        d = pd.DataFrame(rows, columns=["ind", "p0", "p1", "h0", "h1"]).set_index("ind"); s0 = d.h0 / d.h0.sum()
        return s0 * (d.p1 - d.p0) / (s0 * d.p0).sum() * 100
    eu = [c for c in EU27_ISO3 if c in pv.index and c != ITALY]; wi = within(ITALY); wm = pd.DataFrame({c: within(c) for c in eu}).median(axis=1)
    gap = (wi - wm.reindex(wi.index)).dropna().sort_values(); worst = gap.head(10)
    print(f"01 industries: within-industry Italy {wi.sum():.1f}, sum of medians {wm.sum():.1f}, total gap {gap.sum():.1f}, ten largest {worst.sum():.1f} ({worst.sum() / gap.sum() * 100:.0f}%), {len(eu)} others\n", gap.round(2).head(10).to_dict(), "\n   best:", gap.tail(4).round(2).to_dict())
    fig, ax = plt.subplots(figsize=(5.4, 4.8)); yy = np.arange(len(worst))
    ax.barh(yy, worst.values, color="#e34948", height=0.62)
    for y, v in zip(yy, worst.values, strict=True): ax.annotate(f"{v:.1f}", (0, y), xytext=(-5, 0), textcoords="offset points", ha="right", va="center", fontsize=11, color="white", fontweight="bold")
    ax.set_yticks(yy, [INDUSTRIES_IT.get(n, n) for n in worst.index]); ax.invert_yaxis(); ax.axvline(0, color=INK2, lw=0.8)
    ax.set_title(f"Le dieci industrie con il maggiore scarto\n(su {len(gap)}), {SECT_A}-{IND_B}", loc="left"); ax.set_xlabel("punti % della produttività oraria aggregata,\nItalia meno mediana degli altri")
    save(fig, "01_scarto_per_industria")
    best = gap.tail(10).iloc[::-1]; print(f"   ten best: {best.round(2).to_dict()} | above the median: {int((gap > 0).sum())} of {len(gap)}; sum of the ten {best.sum():.1f}; sum of all positives {gap[gap > 0].sum():.2f}, of all negatives {gap[gap < 0].sum():.2f}")
    fig, ax = plt.subplots(figsize=(5.4, 4.8)); yy = np.arange(len(best)); ax.barh(yy, best.values, color=ITALY_C, height=0.62)
    for y, v in zip(yy, best.values, strict=True): ax.annotate(f"+{v:.1f}", (max(v, 0), y), xytext=(5, 0), textcoords="offset points", ha="left", va="center", fontsize=11, color=INK, fontweight="bold")
    ax.set_yticks(yy, [INDUSTRIES_IT.get(n, n) for n in best.index]); ax.invert_yaxis(); ax.axvline(0, color=INK2, lw=0.8); ax.set_xlim(-0.1, 2.0)
    ax.set_title(f"Le dieci industrie con il maggiore vantaggio\n(su {len(gap)}), {SECT_A}-{IND_B}", loc="left"); ax.set_xlabel("punti % della produttività oraria aggregata,\nItalia meno mediana degli altri")
    save(fig, "01_vantaggio_per_industria")


SEC_IT = {"A": "Agricoltura", "B": "Estrattive", "C": "Manifattura", "D-E": "Energia, acqua, rifiuti", "F": "Costruzioni", "G": "Commercio", "H": "Trasporti", "I": "Alloggio e rist.", "J": "Informazione e com.", "K": "Finanza", "M-N": "Servizi professionali", "R-S": "Arte e altri servizi"}


def fig01_myths() -> None:
    """Three common beliefs against the data: growth of output per hour 2005-2024, Italy and the median of the others, for a few industries."""
    s64 = load_sectors64(); p = s64.pivot_table(index="iso3", columns=["nace_r2", "year"], values="prod"); eu = [c for c in EU27_ISO3 if c in p.index and c != ITALY]
    g = lambda n: np.log(p[(n, IND_B)] / p[(n, SECT_A)]) / (IND_B - SECT_A) * 100
    rows = [("Alta tecnologia", None), ("Computer ed elettronica", "C26"), ("Servizi informatici", "J62_J63"), ("Telecomunicazioni", "J61"), ("Turismo", None), ("Alloggio e ristorazione", "I"), ("Dove l'Italia va bene", None), ("Farmaceutica", "C21")]
    vals = {n: (g(n)[ITALY], g(n)[eu].median(), int(g(n)[eu].notna().sum())) for _, n in rows if n}
    print(f"01 myths {SECT_A}-{IND_B}, % a year (log), Italy / median / n others:", {k: tuple(round(x, 2) for x in v) for k, v in vals.items()})
    fig, ax = plt.subplots(figsize=(5.4, 4.8)); lo, hi = min(min(v[:2]) for v in vals.values()), max(max(v[:2]) for v in vals.values()); xl = hi + 1.5; xr = xl + 1.75
    ax.set_xlim(lo - 0.4, xr + 0.2); ax.set_ylim(len(rows) - 0.4, -1.3); yy = {}
    for i, (lab, n) in enumerate(rows):
        if n is None: ax.annotate(lab, (lo - 0.4, i), fontsize=12, fontweight="bold", color=INK, va="center"); continue
        it, md, _ = vals[n]; yy[n] = i
        ax.barh(i, it, color=ITALY_C, height=0.5, zorder=2); ax.scatter([md], [i], color=EU_C, marker="D", s=46, zorder=3)
        ax.annotate(f"{it:+.1f}", (xl, i), color=ITALY_C, fontweight="bold", fontsize=11.5, ha="right", va="center"); ax.annotate(f"{md:+.1f}", (xr, i), color=EU_C, fontweight="bold", fontsize=11.5, ha="right", va="center")
    ax.annotate("Italia", (xl, -0.9), color=ITALY_C, fontweight="bold", fontsize=11.5, ha="right", va="center"); ax.annotate("Mediana", (xr + 0.1, -0.9), color=EU_C, fontweight="bold", fontsize=11.5, ha="right", va="center")
    ax.set_yticks([yy[n] for _, n in rows if n], [lab for lab, n in rows if n]); ax.axvline(0, color=INK2, lw=0.8)
    ax.set_title(f"Tre luoghi comuni\nProduttività oraria, crescita media annua {SECT_A}-{IND_B}", loc="left", fontsize=12); ax.set_xlabel("% l'anno (barra: Italia, rombo: mediana UE)"); ax.set_xticks(range(-2, 5))
    save(fig, "01_luoghi_comuni")


def fig01_ict() -> None:
    """Italy's growth gap per KLEMS section against the section's ICT-capital intensity elsewhere (benchmark of notebook 28), with an illustrative line."""
    ek = pd.read_parquet(PROCESSED / "euklems_growth.parquet"); s = load_sectors64()
    G = industry_panel.industry_growth(s, *industry_panel.WINDOWS["full"]); G = G[G.iso3.isin(EU27_ISO3)]
    it = G[G.iso3 == ITALY].set_index("nace_r2").g; md = G[G.iso3 != ITALY].groupby("nace_r2").g.median()
    d = pd.DataFrame({"gap": (it - md) * 100}).dropna(); d["sec"] = d.index.map(industry_panel.section_of)
    x = industry_panel.intensity(ek, "LP1ConTangICT") * 100  # hundredths of a point a year of labour-productivity growth contributed by ICT capital, median of the other members, 1996-2004
    t = d.groupby("sec").agg(gap=("gap", "mean"), n=("gap", "size")).join(x.rename("ict")).dropna()
    print(f"01 ICT figure: {len(d)} industries in {len(t)} sections; Pearson {t.gap.corr(t.ict):.2f}, Spearman {t.gap.corr(t.ict, method='spearman'):.2f}\n", t.round(2).to_string())
    t = t.drop(index="B")  # mining: one industry, 0.2% of hours, far off the scale (+5.8)
    print(f"   without mining: Pearson {t.gap.corr(t.ict):.2f}, Spearman {t.gap.corr(t.ict, method='spearman'):.2f}, {len(t)} sections")
    fig, axes = plt.subplots(2, 1, figsize=(5.4, 7.0), sharex=True, sharey=True); size = 40 + 18 * t.n
    hyp = -0.25 * t.ict  # invented example: the lag grows by 0.25 points for each basis point of ICT relevance
    axes[0].scatter(t.ict, hyp, s=size, color=EU_C, zorder=3, alpha=0.85, edgecolor=SURFACE); axes[0].set_title("Se la tecnologia fosse il problema\n(esempio inventato)", loc="left", fontsize=12)
    axes[1].scatter(t.ict, t.gap, s=size, color=ITALY_C, zorder=3, alpha=0.85, edgecolor=SURFACE); axes[1].set_title("I dati dell'Italia", loc="left", fontsize=12)
    off = {"G": (6, 8), "A": (6, 2), "R-S": (6, 7), "C": (10, 6), "I": (6, -8), "F": (6, -2), "H": (8, 0), "J": (-6, -11), "K": (-4, 11)}
    for sec, r in t.iterrows(): axes[1].annotate(SEC_IT.get(sec, sec), (r.ict, r.gap), xytext=off.get(sec, (6, 4)), textcoords="offset points", fontsize=10, color=INK2, ha="right" if sec in ("K", "J") else "left", va="center")
    for ax in axes: ax.axhline(0, color=INK2, lw=0.8)
    axes[1].set_xlabel("Rilevanza ICT (punti base)"); fig.supylabel("Produttività Italia − mediana (%)", fontsize=11.5, x=0.0); fig.tight_layout()
    save(fig, "01_ritardo_e_tecnologia")


def fig01_torneria() -> None:
    """Invented example of the post: a small lathe shop, 320 hours, value added 16,000 then 17,600 euro."""
    rows = [("Ore lavorate", [320, 320], "{:.0f}"), ("Valore aggiunto (€)", [16000, 17600], "{:,.0f}"), ("Euro per ora lavorata", [50, 55], "{:.0f}")]
    fig, axes = plt.subplots(3, 1, figsize=(5.4, 4.4)); fig.suptitle("Una torneria (numeri inventati)", x=0.02, ha="left", fontsize=13, fontweight="bold")
    for ax, (lab, v, f) in zip(axes, rows, strict=True):
        ax.barh([0, 1], v, color=[PEER_C, ITALY_C], height=0.7); ax.set_yticks([0, 1], ["Anno 1", "Anno 2"]); ax.invert_yaxis(); ax.set_xlim(0, max(v) * 1.3); ax.set_xticks([]); ax.set_title(lab, loc="left", fontsize=12)
        for i, x in enumerate(v): ax.annotate(f.format(x).replace(",", " "), (x, i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=12, fontweight="bold", color=INK)
        ax.grid(False)
    axes[2].annotate("+10%", (55, 1), xytext=(52, 1), fontsize=12, color="white", fontweight="bold", va="center", ha="right")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); save(fig, "01_torneria")


def fig01_tfp() -> None:
    """TFP contribution to labour productivity growth 1996-2019 (EU KLEMS), Italy and the median of the other members: market economy and four industries."""
    ek = pd.read_parquet(PROCESSED / "euklems_growth.parquet")
    def avg(n: str) -> pd.Series:
        d = ek[(ek.nace_r2_code == n) & (ek.variable == "LP1ConTFP") & ek.year.between(1996, 2019)]; return d.groupby("iso3").value.mean()
    rows = [("Economia di mercato", "MARKT"), ("Manifattura", "C"), ("Costruzioni", "F"), ("Servizi professionali\ne amministrativi", "M-N"), ("Energia, acqua, rifiuti", "D-E")]
    vals = {}
    for lab, n in rows:
        a = avg(n); o = a[[c for c in a.index if c in EU27_ISO3 and c != ITALY]].dropna(); vals[n] = (a[ITALY], o.median(), len(o))
    print("01 TFP 1996-2019 (pp a year), Italy / median / n others:", {k: tuple(round(float(x), 2) for x in v) for k, v in vals.items()})
    fig, ax = plt.subplots(figsize=(5.4, 4.2)); yy = np.arange(len(rows)); lo, hi = min(min(v[:2]) for v in vals.values()), max(max(v[:2]) for v in vals.values()); xl = hi + 1.0; xr = xl + 1.7
    ax.set_xlim(lo - 0.3, xr + 0.2); ax.set_ylim(len(rows) - 0.5, -1.3)
    for y, (_, n) in zip(yy, rows, strict=True):
        it, md, _ = vals[n]; ax.barh(y, it, color=ITALY_C, height=0.5, zorder=2); ax.scatter([md], [y], color=EU_C, marker="D", s=46, zorder=3)
        ax.annotate(f"{it:+.2f}".replace("-0.00", "0.00"), (xl, y), color=ITALY_C, fontweight="bold", fontsize=11.5, ha="right", va="center"); ax.annotate(f"{md:+.2f}", (xr, y), color=EU_C, fontweight="bold", fontsize=11.5, ha="right", va="center")
    ax.annotate("Italia", (xl, -0.9), color=ITALY_C, fontweight="bold", fontsize=11.5, ha="right", va="center"); ax.annotate("Mediana", (xr + 0.1, -0.9), color=EU_C, fontweight="bold", fontsize=11.5, ha="right", va="center")
    ax.set_yticks(yy, [lab for lab, _ in rows]); ax.axvline(0, color=INK2, lw=0.8); ax.set_xticks(range(-4, 2))
    ax.set_title("Produttività totale dei fattori,\ncontributo medio annuo 1996-2019", loc="left", fontsize=12); ax.set_xlabel("punti % l'anno (barra: Italia, rombo: mediana)")
    save(fig, "01_tfp")


def cover01(s: pd.DataFrame, others: list[str]) -> None:
    """Share/preview image 1200x630: the two numbers of the post (within-sector productivity growth, Italy and the median of the others)."""
    dec = pd.DataFrame({c: shift_share(s, c, SECT_A, SECT_B) for c in [ITALY, *others]}).T["within-sector productivity"]; it, eu = dec[ITALY], dec.drop(ITALY).median()
    print(f"01 cover: Italy {it:+.1f}%, median of the other {len(dec) - 1} {eu:+.1f}% (within-sector productivity per hour {SECT_A}-{SECT_B})")
    _cover("01", "Un problema di produttività", f"Produttività oraria nei settori, {SECT_A} - {SECT_B}", [("Italia", it, ITALY_C), ("Mediana UE", eu, EU_C)], lambda v: f"{v:+.0f}%".replace("-", "−"), eu)


CLASS_NAMES_H = ["0-9 addetti (micro)", "10-19 addetti", "20-49 addetti", "50-249 addetti (medie)", "250 e oltre (grandi)"]


SEC02_IT = {"C": "Manifattura", "F": "Costruzioni", "G": "Commercio", "H": "Trasporti", "I": "Alloggio e ristorazione", "J": "Informazione", "L": "Immobiliari", "M": "Servizi professionali", "N": "Servizi amministrativi"}
S02_YEAR = 2023  # newest year with all 27 members and no break flag
EU27_IT = {"AUT": "Austria", "BEL": "Belgio", "BGR": "Bulgaria", "CYP": "Cipro", "CZE": "Cechia", "DEU": "Germania", "DNK": "Danimarca", "ESP": "Spagna", "EST": "Estonia", "FIN": "Finlandia", "FRA": "Francia", "GRC": "Grecia", "HRV": "Croazia", "HUN": "Ungheria", "IRL": "Irlanda", "ITA": "Italia", "LTU": "Lituania", "LUX": "Lussemburgo", "LVA": "Lettonia", "MLT": "Malta", "NLD": "Paesi Bassi", "POL": "Polonia", "PRT": "Portogallo", "ROU": "Romania", "SVK": "Slovacchia", "SVN": "Slovenia", "SWE": "Svezia"}
S02_LABELS = {"ITA": "Italia", "DEU": "Germania", "FRA": "Francia", "ESP": "Spagna", "PRT": "Portogallo", "GRC": "Grecia", "SVK": "Slovacchia", "LUX": "Lussemburgo", "NLD": "Paesi Bassi", "ROU": "Romania"}


def _top_axis(ax: Axes, label: str) -> None:
    """Repeat a tall figure's x axis at the top, with its own title, so that the figure title does not read as the axis title."""
    top = ax.secondary_xaxis("top"); top.set_xticks(ax.get_xticks()); top.set_xlabel(label, fontsize=11, color=INK2); top.tick_params(length=0)
    for side in top.spines.values(): side.set_visible(False)


def fig02_micro(size: pd.DataFrame) -> None:
    """Micro share of employment, all 27 members, one year."""
    m = SG.micro_shares(size, "new")[S02_YEAR].dropna().sort_values(); med = m.drop(ITALY).median()
    print(f"02 micro share {S02_YEAR}: {len(m)} members, Italy {m[ITALY]:.1f}, median {med:.1f}, rank {(m >= m[ITALY]).sum()}; top {m.tail(5).round(1).to_dict()}")
    fig, ax = plt.subplots(figsize=(5.4, 7.8)); cols = [ITALY_C if c == ITALY else "#c9ced6" for c in m.index]
    ax.barh([EU27_IT[c] for c in m.index], m.values, color=cols, height=0.74); ax.axvline(med, color=EU_C, lw=1.8)
    ax.text(med + 0.5, 0.5, f"Mediana degli altri\n{med:.1f}%", color=EU_C, fontsize=11, fontweight="bold", va="center")
    ax.annotate(f"{m[ITALY]:.1f}%", (m[ITALY], list(m.index).index(ITALY)), xytext=(4, 0), textcoords="offset points", va="center", fontsize=12, fontweight="bold", color=ITALY_C)
    ax.set_xlim(0, 52); ax.tick_params(axis="y", labelsize=10.5); ax.grid(axis="y", visible=False); ax.margins(y=0.01); ax.set_xlabel("Quota di occupati (%)", fontsize=11); _top_axis(ax, "Quota di occupati (%)")
    ax.set_title(f"Occupati in imprese con meno di 10 addetti, {S02_YEAR}", loc="left", pad=12); fig.tight_layout(); save(fig, "02_quota_micro")


def fig02_sections(size: pd.DataFrame) -> None:
    """Micro share by section, Italy against the median of the others."""
    codes = ["L", "M", "F", "I", "G", "J", "C", "H", "N"]
    d = size[(size.vintage == "new") & (size.year == S02_YEAR) & size.nace_r2.isin(codes) & size.iso3.isin(EU27_ISO3) & size.size_emp.isin(["0-9", "TOTAL"])]
    p = d.pivot_table(index=["iso3", "nace_r2"], columns="size_emp", values="persons"); M = (p["0-9"] / p["TOTAL"]).unstack("nace_r2")[codes] * 100
    it, md = M.loc[ITALY], M.drop(ITALY).median(); ord_ = (it - md).sort_values().index
    print("02 sections:", pd.DataFrame({"it": it, "med": md, "n": M.notna().sum(), "rank": [(M[c] >= it[c]).sum() for c in codes]}).round(1).to_string())
    fig, ax = plt.subplots(figsize=(5.4, 5.2)); y = np.arange(len(ord_))
    ax.barh(y, it[ord_], color=ITALY_C, height=0.62); ax.scatter(md[ord_], y, marker="D", s=62, color=EU_C, zorder=3, edgecolor=SURFACE)
    for i, c in enumerate(ord_): ax.text(124, i, f"{it[c]:.0f} / {md[c]:.0f}", va="center", ha="right", fontsize=11, color=INK)
    ax.set_yticks(y, [SEC02_IT[c] for c in ord_]); ax.set_xlim(0, 125); ax.grid(axis="y", visible=False); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel("Quota di occupati (%)", fontsize=11); _top_axis(ax, "Quota di occupati (%)")
    ax.set_title(f"Occupati nelle microimprese, {S02_YEAR}\nItalia (barra) e mediana degli altri (rombo)", loc="left", fontsize=12.5, pad=12); fig.tight_layout(); save(fig, "02_settori")


def fig02_classes(size: pd.DataFrame, panel: pd.DataFrame) -> None:
    """Italy's productivity per hour against Germany's and France's, class by class, as a percentage difference."""
    lg = SC.level_gap(size, panel, vintage="new", year=S02_YEAR); h = lg[lg.basis == "hour"].set_index("size_emp"); labs = ["0-9", "10-19", "20-49", "50-249", "250+"]
    print("02 classes per hour:", h[["ratio_DEU", "ratio_FRA", "ratio_to_median", "rank", "n"]].round(3).to_string()); print("per head:", lg[lg.basis == "head"].set_index("size_emp")[["ratio_DEU", "ratio_FRA"]].round(3).to_string())
    fig, ax = plt.subplots(figsize=(5.4, 4.6)); cl = SC.CLASSES; x = np.arange(5); d, f = (h.loc[cl, "ratio_DEU"] - 1) * 100, (h.loc[cl, "ratio_FRA"] - 1) * 100
    ax.axhline(0, color=INK, lw=1.1); ax.plot(x, f, color=EU_C, lw=2.6, marker="o", ms=6); ax.plot(x, d, color=ITALY_C, lw=2.6, marker="o", ms=6)
    for i in x:
        up = f.iloc[i] >= d.iloc[i]
        ax.annotate(f"{f.iloc[i]:+.0f}".replace("-", "−"), (i, f.iloc[i]), xytext=(0, 9 if up else -16), textcoords="offset points", ha="center", fontsize=12, fontweight="bold", color=EU_C)
        ax.annotate(f"{d.iloc[i]:+.0f}".replace("-", "−"), (i, d.iloc[i]), xytext=(0, -16 if up else 9), textcoords="offset points", ha="center", fontsize=12, fontweight="bold", color=ITALY_C)
    ax.text(-0.2, 18, "Rispetto alla Francia", color=EU_C, fontsize=11.5, fontweight="bold", va="center"); ax.text(-0.2, 11, "Rispetto alla Germania", color=ITALY_C, fontsize=11.5, fontweight="bold", va="center")
    ax.set_xticks(x, labs); ax.set_xlabel("Addetti dell'impresa"); ax.set_ylabel("Differenza (%)"); ax.set_ylim(-48, 24); ax.set_xlim(-0.3, 4.3); ax.grid(axis="x", visible=False)
    ax.set_title(f"Produttività oraria dell'Italia per classe, {S02_YEAR}\nsopra o sotto Germania e Francia", loc="left", fontsize=12.5); fig.tight_layout(); save(fig, "02_classi")


def fig02_example() -> None:
    """Two invented countries: shops and factories, the two parts of the gap, in the colours of the real split."""
    fig, axes = plt.subplots(2, 1, figsize=(5.4, 5.6), height_ratios=[1, 1.5]); shop, factory = "#c9ced6", "#7d8590"
    ax = axes[0]
    for yi, s, a, b in ((1, 60, 50, 90), (0, 30, 55, 100)):
        ax.barh(yi, s, color=shop, height=0.72); ax.barh(yi, 100 - s, left=s, color=factory, height=0.72)
        ax.text(s / 2, yi, f"{s}% botteghe\n{a} € l'ora", ha="center", va="center", fontsize=10.5, color=INK); ax.text(s + (100 - s) / 2, yi, f"{100 - s}% fabbriche\n{b} € l'ora", ha="center", va="center", fontsize=10.5, color="white", fontweight="bold")
    ax.set_yticks([1, 0], ["Paese A", "Paese B"]); ax.set_xlim(0, 100); ax.set_xticks([]); ax.grid(visible=False); ax.set_title("Dove lavorano gli addetti e quanto si produce", loc="left", fontsize=12.5)
    for s in ax.spines.values(): s.set_visible(False)
    ax = axes[1]; y = [3, 2, 1, 0]; a, m, b = 0.6 * 50 + 0.4 * 90, 0.3 * 50 + 0.7 * 90, 0.3 * 55 + 0.7 * 100
    ax.barh(y, [a, m - a, b - m, b], left=[0, a, m, 0], color=[PEER_C, EU_C, ITALY_C, PEER_C], height=0.62)
    for yi, xpos, lab, col in ((3, a, f"{a:.0f} €", INK), (2, m, f"+{m - a:.0f} €", EU_C), (1, b, f"+{b - m:.1f} €", ITALY_C), (0, b, f"{b:.1f} €", INK)): ax.text(xpos + 1.5, yi, lab, va="center", fontsize=12, fontweight="bold", color=col)
    ax.set_yticks(y, ["Paese A", "Effetto\ndistribuzione", "Effetto\nproduttività", "Paese B"]); ax.set_xlim(0, 106); ax.grid(axis="y", visible=False); ax.set_xlabel("Valore aggiunto medio per ora (€)")
    ax.set_title("Da A a B, in due passi", loc="left", fontsize=12.5); fig.tight_layout(); save(fig, "02_esempio")


def fig02_split(size: pd.DataFrame, panel: pd.DataFrame) -> None:
    """Exact split of Italy's gap per hour into size mix and within class, against four members and the median of the others."""
    g = SC.gap_decomposition(size, panel, vintage="new", year=S02_YEAR, basis="hour").set_index("reference").loc[["DEU", "NLD", "FRA", "ESP", "typical"]]
    print("02 split:", g[["n", "total", "size_mix", "within"]].round(4).to_string())
    t, s, w = g.total.astype(float) * 100, g.size_mix.astype(float) * 100, g.within.astype(float) * 100; labs = ["Germania", "Paesi Bassi", "Francia", "Spagna", "Mediana\ndegli altri"]; y = np.arange(5)[::-1]
    fig, ax = plt.subplots(figsize=(5.4, 4.4)); _split_bars(ax, y, labs, s, w, t)
    ax.set_title(f"Divario di produttività oraria, {S02_YEAR}\ne le sue due parti", loc="left"); fig.tight_layout(); save(fig, "02_scomposizione")


def _split_bars(ax: Axes, y: np.ndarray, labs: list[str], s: pd.Series, w: pd.Series, t: pd.Series) -> None:
    """Horizontal split of a gap into the distribution and the productivity effect, with the total as a point and a number on the right."""
    ax.barh(y, s, color=EU_C, height=0.56, label="Effetto distribuzione")
    ax.barh(y, w, left=np.where(np.sign(w) == np.sign(s), s, 0), color=ITALY_C, height=0.56, label="Effetto produttività"); ax.scatter(t, y, color=INK, s=46, zorder=4, label="Divario totale"); ax.axvline(0, color=INK, lw=0.9)
    for yi, v in zip(y, t, strict=True): ax.text(29, float(yi), f"{v:+.0f}".replace("-", "−"), ha="right", va="center", fontsize=12, fontweight="bold", color=INK)
    ax.set_yticks(y, labs); ax.set_xlim(-30, 30); ax.grid(axis="y", visible=False); ax.set_xlabel("Punti logaritmici (Italia − confronto)"); ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.18), ncol=3, frameon=False, fontsize=10, columnspacing=0.8, handletextpad=0.3)


def fig02_coverage(sc: dict[str, pd.DataFrame]) -> None:
    """The hypothetical exercise: the gap to Germany when the value added missing from the size-class statistics is put in Italy's micro class."""
    d = sc["scenarios"]; print("02 coverage:\n", d.round(2).to_string(), "\n", sc["ratio"].ratio[[ITALY, "DEU"]].round(3).to_dict(), "median others", round(float(sc["ratio"].ratio.drop(ITALY).median()), 3))
    fig, ax = plt.subplots(figsize=(5.4, 4.1)); y = np.arange(3)[::-1]; _split_bars(ax, y, ["Dati pubblicati", "Scenario 1\n+65 miliardi", "Scenario 2\n+131 miliardi"], d.mix_vs_germany, d.within_vs_germany, d.total_vs_germany)
    ax.set_title("Esercizio ipotetico: divario con la Germania\nse una parte del mancante fosse nelle micro, 2019", loc="left", fontsize=12); fig.tight_layout(); save(fig, "02_scenari")


def fig02_time(size: pd.DataFrame, sec: pd.DataFrame) -> None:
    """Italy's micro share over time (two vintages, not joined) above real value added per hour of the business economy."""
    old, new = SG.micro_shares(size, "old").loc[ITALY].dropna(), SG.micro_shares(size, "new").loc[ITALY].dropna(); acc = SG.business_accounts(sec, size).pivot(index="year", columns="iso3", values="real"); R = acc.loc[2012:2024]; R = R / R.loc[2012] * 100; med = R.drop(columns=ITALY).median(axis=1)
    print("02 time: micro old", old.round(1).to_dict(), "new", new.round(1).to_dict(), "index 2024", R.loc[2024, [ITALY, "DEU"]].round(1).to_dict(), "median", round(med[2024], 1))
    fig, axes = plt.subplots(2, 1, figsize=(5.4, 6.4), sharex=True)
    ax = axes[0]; ax.plot(old.index, old.values, color=ITALY_C, lw=2.6, marker="o", ms=4); ax.plot(new.index, new.values, color=ITALY_C, lw=2.6, marker="o", ms=4, ls="-"); ax.axvline(2017, color=INK2, lw=0.8, ls=":"); ax.axvspan(2020.2, 2020.8, color="#e5e7eb", zorder=0)
    ax.text(2017.1, 47.3, "interruzione\ndi serie", fontsize=10, color=INK2, va="top"); ax.text(2012, 39.6, "Le due linee sono serie diverse:\nnon vanno unite", fontsize=10, color=INK2, va="bottom"); ax.set_ylim(39, 48)
    for x, v, dx, dy in ((2012, old[2012], 4, 8), (2019, old[2019], 0, -17), (2021, new[2021], 12, 8), (2024, new[2024], 16, 3)): ax.annotate(f"{v:.1f}", (x, v), xytext=(dx, dy), textcoords="offset points", fontsize=12, fontweight="bold", color=ITALY_C, ha="center")
    ax.tick_params(axis="x", labeltop=True); ax.set_title("Occupati nelle microimprese in Italia (%)", loc="left", pad=12)
    ax = axes[1]; ax.plot(R.index, med, color=EU_C, lw=2.4); ax.plot(R.index, R["DEU"], color=PEER_C, lw=2); ax.plot(R.index, R[ITALY], color=ITALY_C, lw=2.8); ax.set_xlim(2011.6, 2026.9); ax.set_xticks([2012, 2016, 2020, 2024])
    for c, v, col, name in [("m", med[2024], EU_C, "Mediana"), ("d", R.loc[2024, "DEU"], PEER_C, "Germania"), ("i", R.loc[2024, ITALY], ITALY_C, "Italia")]: ax.text(2024.2, v, f"{name} {v:.0f}", color=col, fontsize=11, fontweight="bold", va="center")
    ax.set_title("Produttività oraria reale, 2012 = 100", loc="left"); fig.tight_layout(); save(fig, "02_quota_e_produttivita")


def fig02_cross(link: dict[str, pd.DataFrame]) -> None:
    """The micro share against the level and the growth of productivity, all members."""
    t = link["table"]; print("02 cross:\n", link["links"].round(3).to_string(), "\n", link["partial"].round(3).to_string()); print(t.round(1).sort_values("micro").to_string())
    fig, axes = plt.subplots(2, 1, figsize=(5.4, 7.6), sharex=True)
    panels = [(axes[0], "level", f"Livello: € per ora a parità di prezzi, {S02_YEAR}", 70), (axes[1], "growth_pct", "Crescita della produttività, 2005-2024 (%)", 100)]
    off = {"level": {"ITA": (7, 3), "DEU": (6, 0), "FRA": (6, 3), "ESP": (-4, -10), "PRT": (6, -9), "GRC": (-6, 5), "SVK": (-6, -10), "LUX": (5, 5), "NLD": (6, 4), "ROU": (6, -5)},
           "growth_pct": {"ITA": (-6, -11), "DEU": (6, 3), "FRA": (-2, -11), "ESP": (6, -6), "PRT": (7, 3), "GRC": (-6, 4), "SVK": (-6, 5), "LUX": (5, -8), "NLD": (5, 5), "ROU": (6, 3)}}
    for ax, col, title, top in panels:
        d = t.dropna(subset=["micro", col]); hi = d[col] > top; v = d[~hi]
        ax.scatter(v.micro, v[col], s=34, color="#c9ced6", zorder=2)
        for c, lab in S02_LABELS.items():
            if c in v.index:
                ax.scatter(v.micro[c], v[col][c], s=78 if c == ITALY else 44, color=ITALY_C if c == ITALY else INK2, zorder=3, edgecolor=SURFACE)
                dx, dy = off[col].get(c, (5, 4)); ax.annotate(lab, (v.micro[c], v[col][c]), xytext=(dx, dy), textcoords="offset points", fontsize=10.5 if c != ITALY else 12, color=ITALY_C if c == ITALY else INK, fontweight="bold" if c == ITALY else "normal", ha="left" if dx > 0 else "right")
        ax.set_title(title, loc="left", fontsize=12.5, pad=12); ax.set_ylim(top=top * 1.03)
    _top_axis(axes[0], "Occupati nelle microimprese, 2023 (%)"); axes[1].axhline(0, color=INK2, lw=0.8); axes[1].set_xlabel("Occupati nelle microimprese, 2023 (%)"); fig.tight_layout(); save(fig, "02_livello_e_crescita")


def fig02_sections_gap(sl: dict[str, pd.DataFrame]) -> None:
    """Italy's micro excess against its growth gap by section."""
    d = sl["italy"].rename(index=SG.SECTIONS).dropna(subset=["gap", "excess"]); print("02 sections gap:\n", sl["italy"].round(2).to_string(), "\n", sl["pooled"].round(3).to_string()); c = sl["countries"].rho
    print(f"   Italy rho {c[ITALY]:.2f}, rank {(c <= c[ITALY]).sum()} of {len(c)} (1 = most negative); median others {c.drop(ITALY).median():.2f}; negative {(c < 0).sum()}; members {sorted(c.index)}")
    fig, ax = plt.subplots(figsize=(5.4, 4.8)); ax.scatter(d.excess, d.gap, s=70, color=ITALY_C, zorder=3, edgecolor=SURFACE); ax.set_title("Microimprese in più e ritardo di crescita\nItalia, settore per settore, 2005-2024", loc="left", fontsize=12)
    off = {"Commercio": (-6, 8, "right"), "Alloggio e ristoraz.": (-4, -11, "right"), "Costruzioni": (-6, 9, "right"), "Serv. professionali": (7, -9, "left"), "Manifattura": (6, 7, "left"), "Informazione": (7, -2, "left"), "Serv. amministrativi": (7, -3, "left"), "Trasporti": (7, 0, "left")}
    for s, r in d.iterrows():
        dx, dy, ha = off.get(str(s), (6, 4, "left")); ax.annotate(str(s), (r.excess, r.gap), xytext=(dx, dy), textcoords="offset points", fontsize=10.5, color=INK, ha=ha, va="center")
    ax.axhline(0, color=INK2, lw=0.8); ax.set_xlabel("Microimprese: Italia − mediana (punti di quota)"); ax.set_ylabel("Crescita: Italia − mediana (punti l'anno)", fontsize=11); ax.set_xlim(-13, 28); fig.tight_layout(); save(fig, "02_settori_e_ritardo")


def cover02(size: pd.DataFrame) -> None:
    """Share/preview image 1200x630: the micro share of employment, Italy and the median of the others."""
    m = SG.micro_shares(size, "new")[S02_YEAR].dropna(); it, eu = m[ITALY], m.drop(ITALY).median()
    _cover("02", "Le piccole imprese", f"Occupati in imprese sotto i 10 addetti, {S02_YEAR}", [("Italia", it, ITALY_C), ("Mediana UE", eu, EU_C)], lambda v: f"{v:.0f}%", it)


S03_PMR = 2018  # PMR wave matched to the growth window of the test; the professions' and retail indicators are identical in 2023
POS03_IT = {"ACCOUNTANTS": "Commercialisti", "ARCHITECTS": "Architetti", "SERVBARRIER": "Barriere nei servizi", "RETAIL_TRADE": "Commercio al dettaglio", "ENGINEERS": "Ingegneri", "LAWYERS": "Avvocati",
            "ECOMM": "Telecomunicazioni", "ENERGY": "Energia", "TRANSPORT": "Trasporti", "NETWORK_SECTORS": "Settori a rete (media)", "PUBLIC_PROCUREMENT": "Appalti pubblici"}
SEC03_IT = {"D": "Elettricità e gas", "G47": "Commercio al dettaglio", "H49": "Trasporto terrestre", "J61": "Telecomunicazioni", "M69_M70": "Servizi legali e contabili", "M71": "Architettura e ingegneria", "H50": "Trasporto per vie d'acqua", "H51": "Trasporto aereo"}
N_IT = {6: "sei", 7: "sette", 8: "otto"}


def _rank03(rank: float, n: float | None = None) -> str:
    """Rank label: Italian ordinal (1°, 13ª su 27) or English #1 / #13 of 27, which the label table translates."""
    if LANG == "en":
        return f"#{int(rank)}" if n is None else f"#{int(rank)} su {int(n)}"
    return f"{int(rank)}°" if n is None else f"{int(rank)}° su {int(n)}"


def fig03_position(pmr: pd.DataFrame) -> None:
    """Italy's PMR indicator against the median of the other members, ordered by Italy's excess, with Italy's rank."""
    pos = RGL.position(pmr, measures=list(POS03_IT), years=(S03_PMR,)).set_index("measure").loc[list(POS03_IT)]
    pos = pos.assign(diff=pos.italy - pos.median_others).sort_values("diff"); print("03 position:\n", pos.round(2).to_string())
    fig, ax = plt.subplots(figsize=(5.4, 5.4)); y = np.arange(len(pos))
    ax.barh(y, pos.italy, color=ITALY_C, height=0.6); ax.scatter(pos.median_others, y, marker="D", s=62, color=EU_C, zorder=3, edgecolor=SURFACE)
    for i, (m, r) in enumerate(pos.iterrows()): ax.text(6.6, i, f"{r.italy:.1f} / {r.median_others:.1f}  ({_rank03(r['rank'])})", va="center", ha="right", fontsize=10.5, color=INK)
    ax.set_yticks(y, [POS03_IT[m] for m in pos.index]); ax.set_xlim(0, 6.7); ax.set_xticks([0, 2, 4]); ax.grid(axis="y", visible=False); ax.set_xlabel("Indicatore OCSE (0-6, più alto = più restrittivo)", fontsize=11); _top_axis(ax, "Indicatore OCSE (0-6)")
    fig.suptitle(f"Regolamentazione dei mercati, {S03_PMR}\nItalia (barra), mediana degli altri (rombo)", x=0.02, ha="left", fontsize=12, fontweight="bold"); fig.tight_layout(); save(fig, "03_posizione")


def fig03_scatter(d: pd.DataFrame, res: pd.DataFrame) -> None:
    """The country x sector pairs: within-sector rank of the regulation against the within-sector rank of productivity growth."""
    pooled = res[res.sector == "pooled"].iloc[0]; print(f"03 scatter: n {len(d)}, rho {pooled.rho:+.3f}, p {pooled.p:.3f}")
    fig, ax = plt.subplots(figsize=(5.4, 5.0)); o = d[d.iso3 != ITALY]; it = d[d.iso3 == ITALY]
    ax.scatter(o.rr, o.rg, s=26, color="#c9ced6", zorder=2); ax.scatter(it.rr, it.rg, s=90, color=ITALY_C, zorder=3, edgecolor=SURFACE)
    ax.axhline(0, color=INK2, lw=0.8); ax.axvline(0, color=INK2, lw=0.8); ax.set_xlabel("Regolamentazione del settore (← meno restrittivo, più restrittivo →)", fontsize=10.5); ax.set_ylabel("Crescita della produttività\n(← più lenta, più rapida →)", fontsize=10.5)
    ax.set_xticks([]); ax.set_yticks([]); ax.text(0.03, 0.97, f"Correlazione {pooled.rho:+.2f}".replace("-", "−"), transform=ax.transAxes, va="top", fontsize=12, fontweight="bold", color=INK); ax.text(0.03, 0.89, "Punti blu: Italia", transform=ax.transAxes, va="top", fontsize=11, color=ITALY_C, fontweight="bold")
    ax.set_title(f"{len(d)} coppie paese-settore, {N_IT[d.nace_r2.nunique()]} settori\nposizione dentro ogni settore", loc="left", fontsize=12.5); fig.tight_layout(); save(fig, "03_legame")


def fig03_italy(it: pd.DataFrame) -> None:
    """Italy's productivity growth per year against the median of the others, sector by sector, ordered by Italy's regulation rank."""
    it = it.assign(lab=it.nace_r2.map(SEC03_IT)).sort_values("reg_rank"); print("03 italy:\n", it.round(2).to_string())
    fig, ax = plt.subplots(figsize=(5.4, 4.0 + 0.1 * len(it))); y = np.arange(len(it))[::-1]
    ax.axvline(0, color=INK, lw=1.0); ax.scatter(it.growth_median_others_pct, y, marker="D", s=70, color=EU_C, zorder=3, edgecolor=SURFACE); ax.scatter(it.growth_italy_pct, y, s=90, color=ITALY_C, zorder=4, edgecolor=SURFACE)
    for yy, (_, r) in zip(y, it.iterrows(), strict=True): ax.plot([r.growth_median_others_pct, r.growth_italy_pct], [yy, yy], color="#c9ced6", lw=2.4, zorder=1); ax.text(4.9, float(yy), f"{r.growth_italy_pct:+.1f} / {r.growth_median_others_pct:+.1f}".replace("-", "−"), va="center", ha="left", fontsize=10.5, color=INK)
    ax.set_yticks(y, [f"{r.lab} ({_rank03(r.reg_rank, r.n)})" for _, r in it.iterrows()]); lo = min(-2.6, np.floor(it.growth_italy_pct.min()) - 0.6); ax.set_xlim(lo, 9.2); ax.set_xticks(np.arange(np.ceil(lo / 2) * 2, 5, 2)); ax.grid(axis="y", visible=False); ax.set_xlabel("Crescita della produttività oraria (% l'anno)", fontsize=11); _top_axis(ax, "% l'anno")
    fig.suptitle("Dal 2005-07 al 2017-19, per settore\nItalia (cerchio), mediana degli altri (rombo)", x=0.02, ha="left", fontsize=12, fontweight="bold"); fig.tight_layout(); save(fig, "03_italia_settori")


def cover03(pmr: pd.DataFrame) -> None:
    """Share/preview image 1200x630: overall PMR in the latest wave, Italy near the median of the other EU members."""
    year = 2023
    p = RGL.position(pmr, measures=["PMR"], years=(year,)).iloc[0]; print(f"03 cover ({year}, overall PMR): Italy {p.italy:.2f}, median {p.median_others:.2f}, rank {p['rank']:.0f} of {p.n_eu:.0f}")
    _cover("03", "Italia a metà classifica", f"Regolamentazione: indice OCSE, {year} (0-6)", [(f"Italia ({int(p['rank'])}ª su {int(p.n_eu)})" if LANG == "it" else f"Italia (#{int(p['rank'])} su {int(p.n_eu)})", p.italy, ITALY_C), (f"Mediana altri {int(p.n_eu) - 1} UE", p.median_others, EU_C)], lambda v: f"{v:.2f}", max(p.italy, p.median_others))


def fig04_wages(panel: pd.DataFrame, lh: pd.DataFrame) -> None:
    """Consumer-price real compensation, with fixed complete EU membership."""
    comp = long_wide(lh, "comp_per_employee_nominal_th")
    price = (1 + wide(panel, "hicp_inflation") / 100).cumprod()
    real = (comp / comp.loc[2005] / (price / price.loc[2005]) * 100).reindex(columns=EU27_ISO3).loc[2005:2025]
    assert real.notna().all().all(), "Post 04 needs every member in every year"
    others = real.drop(columns=ITALY)
    print("04 HICP indices, 2005=100:\n", pd.DataFrame({"Italy": real[ITALY], "median_26": others.median(axis=1)}).loc[[2019, 2021, 2023, 2025]].round(3))
    print("04 central countries:", others.loc[2025].sort_values().iloc[12:14].to_dict(), "missing: none")
    fig, ax = plt.subplots(figsize=(5.4, 4.5))
    for values, label, color in [(real[ITALY], "Italia", ITALY_C), (others.median(axis=1), "Mediana altri 26 UE", EU_C)]:
        ax.plot(values.index, values, color=color, lw=2.5, label=label, marker="o", ms=3.5)
        ax.scatter([2025], [values.loc[2025]], s=60, color=color, zorder=4, edgecolor=SURFACE); ax.annotate(f"{values.loc[2025]:.1f}", (2025, values.loc[2025]), xytext=(6, 0), textcoords="offset points", va="center", ha="left", fontsize=11.5, fontweight="bold", color=color, annotation_clip=False)
    ax.axhline(100, color=INK2, lw=0.8, ls=":")
    ax.set_xticks(range(2005, 2026), minor=True); ax.grid(axis="x", which="minor", color="#e3e6ea", lw=0.6); ax.grid(axis="x", which="major", color="#c9ced6", lw=0.8)  # one vertical line per year
    ax.set(title="Compenso reale per dipendente", ylabel="Indice, 2005 = 100", xlim=(2005, 2025), xticks=[2005, 2010, 2015, 2020, 2025])
    ax.legend(loc="upper left"); fig.tight_layout(); save(fig, "04_compenso_reale")
    defl = long_wide(lh, "gdp_deflator_2020_100")
    alternative = comp / comp.loc[2005] / (defl / defl.loc[2005]) * 100
    check = pd.DataFrame({"HICP": real.loc[2025], "GDP": alternative.loc[2025]}).reindex(EU27_ISO3)
    print("04 deflators:", check.loc[ITALY].to_dict(), "median", check.drop(ITALY).median().to_dict(), "rank lowest", check.rank().loc[ITALY].to_dict())


def cover04(panel: pd.DataFrame, lh: pd.DataFrame) -> None:
    """Share/preview image 1200x630: consumer-price real compensation per employee 2005-2025, Italy and the median of the other 26 (the opening numbers of the post)."""
    comp = long_wide(lh, "comp_per_employee_nominal_th"); price = (1 + wide(panel, "hicp_inflation") / 100).cumprod()
    real = (comp.loc[END] / comp.loc[2005] / (price.loc[END] / price.loc[2005]) * 100 - 100).reindex(EU27_ISO3); assert real.notna().all(), "Post 04 cover needs every member"
    it, eu = real[ITALY], real.drop(ITALY).median(); print(f"04 cover: Italy {it:+.1f}%, median of the other {len(real) - 1} {eu:+.1f}% (HICP-deflated compensation per employee 2005-{END})")
    _cover("04", "Compensi reali sotto il 2005", f"Compenso per dipendente tolta l'inflazione, 2005 - {END}", [("Italia", it, ITALY_C), ("Mediana UE", eu, EU_C)], lambda v: f"{v:+.1f}%".replace("-", "−"), eu)


def fig04_productivity(lh: pd.DataFrame) -> None:
    """Productivity per hour and per person against real pay (GDP deflator), 2005-2025, Italy, median of the other 26 and three peers."""
    comp = long_wide(lh, "comp_per_employee_nominal_th") / long_wide(lh, "gdp_deflator_2020_100")
    hour = long_wide(lh, "gdp_real_per_hour_ncu")
    person = long_wide(lh, "gdp_real_ncu_bn") / long_wide(lh, "employment_th")
    hpw = long_wide(lh, "hours_total_m") / long_wide(lh, "employment_th")
    series = [("Produttività per ora", hour), ("Produttività per occupato", person), ("Compenso reale per dipendente", comp)]
    for a in (2005, 1995):
        full = pd.DataFrame({label: (v.loc[2025] / v.loc[a] - 1) * 100 for label, v in series}).reindex(EU27_ISO3)
        assert full.notna().all().all(), f"Post 04 needs every member for {a}-2025"
        print(f"04 {a}-2025 percent (n={len(full)}, missing: none):\n", full.loc[["ITA", "DEU", "FRA", "ESP"]].round(3), "\nmedian 26:", full.drop(ITALY).median().round(3).to_dict(), "\nrank lowest ITA:", full.rank().loc[ITALY].to_dict(), "\nthree lowest:", {c: full[c].nsmallest(3).round(1).to_dict() for c in full})
        print(f"04 hours per worker {a}-2025 percent:", ((hpw.loc[2025] / hpw.loc[a] - 1) * 100).loc[["ITA", "DEU", "FRA", "ESP"]].round(1).to_dict())
    full = pd.DataFrame({label: (v.loc[2025] / v.loc[2005] - 1) * 100 for label, v in series}).reindex(EU27_ISO3)
    changes = pd.concat([full.loc[[ITALY]], full.drop(ITALY).median().to_frame("MED").T, full.loc[["DEU", "FRA", "ESP"]]])
    names = ["Italia", "Mediana altri 26 UE", "Germania", "Francia", "Spagna"]
    fig, axes = plt.subplots(3, 1, figsize=(5.4, 8.6), sharex=True)
    for ax, label in zip(axes, changes, strict=True):
        vals = changes[label]; y = np.arange(len(vals))[::-1]
        ax.barh(y, vals, color=[ITALY_C, EU_C, PEER_C, PEER_C, PEER_C])
        ax.set_yticks(y, names); ax.axvline(0, color=INK2, lw=0.8)
        ax.set_title(label, fontsize=12)
        for yy, val in zip(y, vals, strict=True):
            ax.text(max(0, val) + 0.6, yy, f"{val:+.1f}%".replace("-", "−"), va="center", fontsize=11)
    axes[-1].set(xlabel="Variazione 2005-2025 (%)", xlim=(-10, 36))
    fig.tight_layout(); save(fig, "04_produttivita")


SECT05 = {"goods": ("Industria e agricoltura", ITALY_C), "services": ("Servizi privati", EU_C), "all-items": ("Pubblico", "#5d6470")}  # sector of a leaf group (`contracts.deflator_of`: all-items = public groups)
EX05 = {"Z0800": "Meccanica generale", "Z1260": "Commercio"}  # the two staircases of figure 1: a renewed agreement with yearly June steps and an expired one


def data05() -> dict:
    """Notebook 39 tables for post 05 (Istat contractual wages by agreement group, December 2021 to December 2024/25), with the sector of every leaf and parent group."""
    from cifresignificative.core.sources import istat_contracts as IC
    from cifresignificative.studies.italy_productivity.analysis import contracts as CT
    from cifresignificative.studies.italy_productivity.analysis.experiments import (
        run_contracts_all,
    )
    from cifresignificative.studies.italy_productivity.analysis.hf import load_highfreq
    groups = IC.load_groups(); cres = run_contracts_all(); sector = CT.deflator_of(groups)
    lv = cres["c1_leaf_groups"].set_index("group"); lv = lv.assign(sector=sector.reindex(lv.index), name=groups.set_index("code").name_it.reindex(lv.index))
    clu = cres["c12_clusters"].set_index("group").join(lv.groupby("parent").sector.first())
    dec = CT.december_inflation(load_highfreq()); infl = {e: CT.cumulative_inflation(dec, 2021, e) for e in (2024, 2025)}
    agg = cres["c10_aggregates"].set_index(["end", "group"])
    print(f"05 leaves: {len(lv)} ({lv.branch.value_counts().to_dict()}), losing to 2024 {int((lv.real_change < 0).sum())}, to 2025 {int((lv.real_change_25 < 0).sum())}; median nominal {lv.nominal_change.median():.2f}, real {lv.real_change.median():.2f} (2025 {lv.real_change_25.median():.2f}); range {lv.real_change.min():.2f} to {lv.real_change.max():.2f}")
    print("05 medians by branch:", lv.groupby("branch")[["nominal_change", "real_change", "staleness_months"]].median().round(2).to_dict())
    print("05 leaves by sector (n, losing, median real 2024):", {k: (len(v), int((v.real_change < 0).sum()), round(float(v.real_change.median()), 2)) for k, v in lv.groupby("sector")})
    print("05 zero nominal change to 2024:", lv[lv.nominal_change == 0].name.tolist())
    print("05 parents by sector (n, mean staleness, mean real 2024):", {k: (len(v), round(float(v.staleness_months.mean()), 1), round(float(v.real_change.mean()), 2)) for k, v in clu.groupby("sector")})
    print(f"05 inflation Dec-Dec {dec.loc[2021:2025].round(1).to_dict()}, cumulative 2021-24 {infl[2024]:.2f}, 2021-25 {infl[2025]:.2f}")
    print("05 aggregates:\n", agg[["name_en", "nominal_change", "real_change"]].round(2).to_string())
    for c in ("c2_cluster_family", "c7_placebo_2016_19", "c21_sector_deflator_proxy", "c24_proxy_within_sector", "c36_weighted_proxy_all", "c41_weighted_variants"):
        t = cres[c]; print(f"05 {c}:\n", t[[k for k in ("level", "family", "parent_mean", "year", "extended", "x", "y", "n", "n_eff", "rho", "rho_weighted", "p", "q_value") if k in t]].round(3).to_string())
    print("05 weighted summary (all employees):\n", cres["c34_weighted_summary_all"].round(3).to_string())
    return {"lv": lv, "clu": clu, "dec": dec, "infl": infl, "agg": agg, "wages": IC.load_wages(), "tension": IC.load_tension(), "cres": cres}


def fig05_steps(d: dict) -> None:
    """Two real staircases (index December 2021 = 100) against consumer prices at each December: increments arrive when an agreement is renewed."""
    w = d["wages"]; ix = w[w.group.isin(list(EX05))].pivot(index="month", columns="group", values="index").loc["2021-06":"2025-12"]
    ix = ix / ix.loc["2021-12-31"] * 100; price = pd.Series({pd.Timestamp(f"{y}-12-31"): 100 * np.prod([1 + d["dec"][k] / 100 for k in range(2022, y + 1)]) for y in range(2021, 2026)})
    print("05 steps, December values:\n", pd.concat([ix[ix.index.month == 12], price.rename("prices")], axis=1).round(1).to_string())
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    ax.plot(price.index, price, color=INK2, lw=1.6, ls="--", marker="o", ms=5, zorder=2)
    for (g, lab), col in zip(EX05.items(), (ITALY_C, EU_C), strict=True):
        ax.step(ix.index, ix[g], where="post", color=col, lw=2.6, zorder=3)
        ax.annotate(lab, (ix.index[-1], ix[g].iloc[-1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=11, fontweight="bold", color=col, annotation_clip=False)
    ax.annotate("Prezzi al\nconsumo", (price.index[1], price.iloc[1]), xytext=(-10, -4), textcoords="offset points", va="top", ha="right", fontsize=11, fontweight="bold", color=INK2)
    ax.axhline(100, color=INK2, lw=0.8, ls=":"); ax.set(ylabel="Indice, dicembre 2021 = 100", ylim=(97, 119))
    ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(2022, 2026)], [str(y) for y in range(2022, 2026)])
    ax.set_title("Salario contrattuale orario, due contratti\nprezzi al consumo: valori di dicembre", fontsize=12.5); fig.tight_layout(); save(fig, "05_scalini")


def fig05_groups(d: dict) -> None:
    """Every leaf agreement group: real change of the contractual wage December 2021 to December 2024, one row per sector, with the sector median."""
    lv = d["lv"]; rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    for i, (k, (lab, col)) in enumerate(SECT05.items()):
        s = lv[lv.sector == k].real_change; y = 2 - i
        ax.scatter(s, y + rng.uniform(-0.22, 0.22, len(s)), s=34, color=col, alpha=0.85, edgecolor=SURFACE, lw=0.5, zorder=3)
        ax.plot([s.median()] * 2, [y - 0.36, y + 0.36], color=INK, lw=2.2, zorder=4)
        ax.text(-15.6, y + 0.43, f"{lab}: {int((s < 0).sum())} su {len(s)} in perdita, mediana {s.median():+.1f}%".replace("-", "−").replace(".", ".", 1), fontsize=10.5, color=col, fontweight="bold", va="bottom")
    ax.axvline(0, color=INK, lw=1.0); ax.set(xlim=(-16, 7), ylim=(-0.6, 2.9), xlabel="Variazione reale 2021-2024 (%)"); ax.set_yticks([]); ax.grid(axis="y", visible=False)
    ax.set_title(f"{len(lv)} gruppi contrattuali: {int((lv.real_change < 0).sum())} hanno perso", fontsize=12.5); fig.tight_layout(); save(fig, "05_gruppi")


def fig05_waiting(d: dict) -> None:
    """Monthly inflation and the months private-sector employees waited for a renewal (averaged over all employees), the 2015 and 2021 bases side by side, not spliced."""
    from cifresignificative.studies.italy_productivity.analysis.hf import load_highfreq
    hf = load_highfreq(); infl = hf[(hf.iso3 == ITALY) & (hf.indicator == "m_hicp_inflation")].set_index("date").value.loc["2015-01":]
    t = d["tension"]; t = t[(t.indicator == "months_all") & (t.sector == "private sector")]
    old, new = t[(t.base == "2015") & (t.month < "2021-01-01")].set_index("month").value, t[t.base == "2021"].set_index("month").value
    print("05 waiting, private sector, December values:", pd.concat([old, new])[lambda s: s.index.month == 12].round(1).to_dict(), "| last:", new.index[-1].date(), round(float(new.iloc[-1]), 1))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(5.4, 5.6), sharex=True, gridspec_kw={"height_ratios": [1, 1.4]})
    a1.fill_between(infl.index, infl, color=EU_C, alpha=0.35, lw=0); a1.plot(infl.index, infl, color=EU_C, lw=1.6); a1.axhline(0, color=INK2, lw=0.8)
    a1.set_title("Inflazione, % sullo stesso mese dell'anno prima", fontsize=12); a1.set_ylim(-1, 14)
    for s in (old, new): a2.plot(s.index, s, color=ITALY_C, lw=2.2)
    a2.axvline(pd.Timestamp("2021-01-01"), color=INK2, lw=0.8, ls=":"); a2.text(pd.Timestamp("2021-02-01"), 22.5, "nuova base\nIstat", fontsize=9.5, color=INK2, va="top")
    a2.set_title("Settore privato: mesi di attesa del rinnovo,\nmedia su tutti i dipendenti", fontsize=12); a2.set_ylim(0, 23); a2.set_ylabel("Mesi")
    fig.tight_layout(); save(fig, "05_attese")


def fig05_age(d: dict) -> None:
    """The 30 parent groups: months since the last increment at December 2021 against the real change to December 2024, coloured by sector."""
    c = d["clu"]
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    for k, (lab, col) in SECT05.items():
        s = c[c.sector == k]; ax.scatter(s.staleness_months, s.real_change, s=60, color=col, edgecolor=SURFACE, zorder=3, label=f"{lab} ({len(s)})")
    ax.axhline(0, color=INK2, lw=0.8); ax.set(xlabel="Mesi dall'ultimo aumento a dicembre 2021", ylabel="Variazione reale 2021-2024 (%)", xlim=(-2, 66))
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2, fontsize=10.5, frameon=False); ax.set_title(f"{len(c)} raggruppamenti di contratti", fontsize=12.5); fig.tight_layout(); save(fig, "05_eta_settore")


AGG05 = {"Z0060": ("Industria", ITALY_C), "Z1240": ("Servizi privati", EU_C), "Z2540": ("Pubblico", "#5d6470")}  # Istat aggregates for the sector lines (agriculture, a single leaf, is not in the industry aggregate)


def _dec_prices(d: dict) -> pd.Series:
    return pd.Series({pd.Timestamp(f"{y}-12-31"): 100 * np.prod([1 + d["dec"][k] / 100 for k in range(2022, y + 1)]) for y in range(2021, 2026)})


def fig05_sectors(d: dict) -> None:
    """Istat contractual-wage aggregates for industry, private services and the public sector, month by month (December 2021 = 100), against consumer prices at each December."""
    w = d["wages"]; ix = w[w.group.isin(list(AGG05))].pivot(index="month", columns="group", values="index").loc["2021-06":"2025-12"]
    ix = ix / ix.loc["2021-12-31"] * 100; price = _dec_prices(d)
    spike = pd.Timestamp("2023-12-31"); print(f"05 sectors: public December 2023 {ix.loc[spike, 'Z2540']:.1f} (Istat: advance of the whole 2024 vacancy allowance to central-government staff, paid in December 2023), drawn at the November value {ix.loc['2023-11-30', 'Z2540']:.1f}")
    ix.loc[spike, "Z2540"] = ix.loc["2023-11-30", "Z2540"]  # stated in the caption: the spike would flatten every other line on a phone
    print("05 sectors, December values:\n", pd.concat([ix[ix.index.month == 12], price.rename("prices")], axis=1).round(1).to_string())
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    ax.plot(price.index, price, color=INK2, lw=1.6, ls="--", marker="o", ms=5, zorder=2)
    for g, (lab, col) in AGG05.items():
        ax.step(ix.index, ix[g], where="post", color=col, lw=2.4, zorder=3)
        ax.annotate(lab, (ix.index[-1], ix[g].iloc[-1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=11, fontweight="bold", color=col, annotation_clip=False)
    ax.annotate("Prezzi al\nconsumo", (price.index[1], price.iloc[1]), xytext=(-10, -4), textcoords="offset points", va="top", ha="right", fontsize=11, fontweight="bold", color=INK2)
    ax.axhline(100, color=INK2, lw=0.8, ls=":"); ax.set(ylabel="Indice, dicembre 2021 = 100", ylim=(97, 119))
    ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(2022, 2026)], [str(y) for y in range(2022, 2026)])
    ax.set_title("Salario contrattuale orario per settore\nprezzi al consumo: valori di dicembre", fontsize=12.5); fig.tight_layout(); save(fig, "05_settori")


def _rho(x: pd.Series, y: pd.Series) -> float:
    return float(x.rank().corr(y.rank()))


def fig05_within(d: dict) -> None:
    """The 30 parent groups of figure 4 split by sector, one small panel each: inside a sector the slope between contract age and real loss flattens."""
    c = d["clu"]
    fig, axes = plt.subplots(1, 3, figsize=(5.4, 3.6), sharey=True)
    for ax, (k, (lab, col)) in zip(axes, SECT05.items(), strict=True):
        s = c[c.sector == k]; r = _rho(s.staleness_months, s.real_change); print(f"05 within {k}: n {len(s)}, spearman {r:.2f}")
        ax.scatter(s.staleness_months, s.real_change, s=46, color=col, edgecolor=SURFACE, zorder=3); ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(f"{lab.replace(' e ', ' e\n')}\n({len(s)})" if " e " in lab else f"{lab}\n({len(s)})", fontsize=10.5, color=col, fontweight="bold")
        ax.set_xlim(-3, 66); ax.set_xticks([0, 30, 60]); ax.tick_params(labelsize=10)
    axes[0].set_ylabel("Variazione reale 2021-2024 (%)"); axes[1].set_xlabel("Mesi dall'ultimo aumento a dicembre 2021")
    fig.tight_layout(); save(fig, "05_dentro_settore")


def fig05_sector_prices(d: dict) -> None:
    """Figure 4 redrawn with sector consumer prices (goods for industry, services for private services, all items for the public sector): the gap between sectors narrows and the age-loss slope nearly vanishes."""
    from cifresignificative.core.sources import istat_contracts as IC
    from cifresignificative.studies.italy_productivity.analysis import contracts as CT
    from cifresignificative.studies.italy_productivity.analysis.hf import load_highfreq
    hf = load_highfreq(); decs = {k: CT.december_inflation(hf, indicator=v) for k, v in CT.DEFLATOR_INDICATORS.items()}
    lv = d["lv"]; defl = CT.deflator_of(IC.load_groups())
    sec = CT.cluster_table(lv.drop(columns=["sector", "name"]).assign(real_change=CT.sector_real_change(lv, defl, decs, 2021, 2024))).join(d["clu"].sector)
    nat = d["clu"]
    print(f"05 sector prices: spearman national {_rho(nat.staleness_months, nat.real_change):.2f}, sector {_rho(sec.staleness_months, sec.real_change):.2f}; mean real by sector national {nat.groupby('sector').real_change.mean().round(2).to_dict()}, sector prices {sec.groupby('sector').real_change.mean().round(2).to_dict()}")
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 4.4), sharey=True, layout="constrained")
    for ax, t, ttl in zip(axes, (nat, sec), ("Con i prezzi di tutti\ni beni e servizi", "Con i prezzi\ndel settore"), strict=True):
        for k, (lab, col) in SECT05.items():
            s = t[t.sector == k]; ax.scatter(s.staleness_months, s.real_change, s=40, color=col, edgecolor=SURFACE, zorder=3, label=lab)
        ax.axhline(0, color=INK2, lw=0.8); ax.set_title(ttl, fontsize=11.5); ax.set_xlim(-3, 66); ax.set_xticks([0, 20, 40, 60])
    axes[0].set_ylabel("Variazione reale 2021-2024 (%)"); fig.supxlabel("Mesi dall'ultimo aumento a dicembre 2021", fontsize=11)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3, fontsize=9.5, frameon=False, handletextpad=0.2, columnspacing=0.8)
    save(fig, "05_prezzi_settore")


def cover05(d: dict) -> None:
    """Share/preview image 1200x630: contractual wages of the whole economy against consumer prices, December 2021 to December 2024."""
    nom = float(d["agg"].loc[(2024, "Z3620"), "nominal_change"]); p = d["infl"][2024]; print(f"05 cover: contractual wages {nom:+.1f}%, prices {p:+.1f}% (Dec 2021 - Dec 2024)")
    _cover("05", "Salari contrattuali dietro i prezzi", "Dicembre 2021 - dicembre 2024", [("Salari contrattuali", nom, ITALY_C), ("Prezzi al consumo", p, EU_C)], lambda v: f"{v:+.1f}%".replace("-", "−"), p)


def _r1(v: float) -> str:
    """One decimal, half up (81.45 -> 81.5), so labels match the text whatever the binary representation."""
    from decimal import ROUND_HALF_UP, Decimal
    return str(Decimal(repr(round(float(v), 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


Q06 = "2026-Q2"  # latest quarter of the seasonally adjusted LFS employment rates (lfsi_emp_q)
L4_06 = ["2025-Q3", "2025-Q4", "2026-Q1", "2026-Q2"]  # last four quarters for the not seasonally adjusted series (part time, managers)


def data06() -> dict:
    """Post 06 uses the latest data of every series: quarterly LFS to Q06, annual Eurostat tables to their last year."""
    from cifresignificative.studies.italy_productivity.analysis.hf import load_highfreq
    panel = load_panel(); hf = load_highfreq(); hf = hf[hf.iso3.isin(EU27_ISO3)]
    W = lambda n: wide(panel, n, EU27_ISO3); Q = lambda n: hf[hf.indicator == n].pivot(index="period", columns="iso3", values="value")
    return {"W": W, "Q": Q, "m": Q("q_employment_rate_20_64_male"), "f": Q("q_employment_rate_20_64_female"), "t": Q("q_employment_rate_20_64")}


def _vs06(s: pd.Series) -> tuple[float, float, int, int]:
    """Italy, median of the other members, rank from the top and number of members with a value."""
    s = s.dropna(); return float(s[ITALY]), float(s.drop(ITALY).median()), int(s.rank(ascending=False)[ITALY]), len(s)


def fig06_employment(d: dict) -> None:
    """Employment rate 20-64 in the latest quarter, Italy against the median of the other 26, for men and for women (dumbbells)."""
    fig, ax = plt.subplots(figsize=(5.4, 2.8)); rows = []
    it_t, md_t, rk_t, n_t = _vs06(d["t"].loc[Q06]); print(f"06 employment {Q06} total: Italy {it_t}, median {md_t}, rank {rk_t}/{n_t}")
    for yy, (lab, w) in zip((1, 0), (("Uomini", d["m"]), ("Donne", d["f"])), strict=True):
        it, md, rk, n = _vs06(w.loc[Q06]); rows.append((lab, it, md, f"{rk}/{n}"))
        ax.plot([it, md], [yy, yy], color=INK2, lw=2, zorder=2); ax.scatter([md], [yy], color=EU_C, s=90, marker="D", zorder=3); ax.scatter([it], [yy], color=ITALY_C, s=110, zorder=3)
        lo = it < md  # labels sit outside the segment so close values do not overlap
        ax.annotate(f"{_r1(it)}%", (it, yy), xytext=(-9 if lo else 9, 12), textcoords="offset points", ha="right" if lo else "left", fontsize=12, fontweight="bold", color=ITALY_C); ax.annotate(f"{_r1(md)}%", (md, yy), xytext=(9 if lo else -9, 12), textcoords="offset points", ha="left" if lo else "right", fontsize=12, fontweight="bold", color=EU_C)
        ax.annotate(f"{lab}: −{_r1(md - it)} punti", (90, yy), xytext=(0, -24), textcoords="offset points", ha="right", fontsize=11, color=INK)
    print("06 fig employment:", rows, "(label, Italy, median of the other 26, rank from the top)")
    ax.set(xlim=(50, 90), ylim=(-0.75, 1.5), yticks=[]); ax.set_xlabel("Tasso di occupazione 20-64, secondo trimestre 2026 (%)"); ax.spines[["left", "right", "top"]].set_visible(False)
    ax.scatter([], [], color=ITALY_C, s=60, label="Italia"); ax.scatter([], [], color=EU_C, marker="D", s=50, label="Mediana degli altri 26"); ax.legend(loc="upper left", bbox_to_anchor=(0, 1.2), ncol=2, frameon=False, fontsize=10.5)
    fig.tight_layout(); save(fig, "06_occupazione")


def fig06_gap(d: dict) -> None:
    """Employment gap men minus women, Italy and the median of the other 26, quarterly and seasonally adjusted from 2009-Q1 (first quarter with all 27) to Q06."""
    g = d["m"] - d["f"]; g = g[g.notna().sum(axis=1) == len(EU27_ISO3)].loc[:Q06]; it = g[ITALY]; md = g.drop(columns=ITALY).median(axis=1); dist = it - md
    x = pd.PeriodIndex(g.index, freq="Q").to_timestamp(how="end")
    print(f"06 fig gap: {g.index[0]}-{g.index[-1]} ({len(g)} quarters, all 27); Italy {it.iloc[0]:.1f} -> {it.iloc[-1]:.1f}, median {md.iloc[0]:.2f} -> {md.iloc[-1]:.2f}; distance {dist.iloc[0]:.2f} -> {dist.iloc[-1]:.2f} (min {dist.min():.2f} {dist.idxmin()}, max {dist.max():.2f} {dist.idxmax()})")
    f = d["f"].loc[g.index]; fd = f.drop(columns=ITALY).median(axis=1) - f[ITALY]; print(f"06 women's rate: Italy {f[ITALY].iloc[0]} -> {f[ITALY].iloc[-1]}, median {f.drop(columns=ITALY).median(axis=1).iloc[0]} -> {f.drop(columns=ITALY).median(axis=1).iloc[-1]}; distance {fd.iloc[0]:.2f} -> {fd.iloc[-1]:.2f}")
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    ax.plot(x, md.values, color=EU_C, lw=2.2); ax.plot(x, it.values, color=ITALY_C, lw=2.8)
    ax.annotate(f"Italia {_r1(it.iloc[-1])}", (x[-1], it.iloc[-1]), xytext=(-4, 9), textcoords="offset points", ha="right", fontsize=11.5, fontweight="bold", color=ITALY_C)
    ax.annotate(f"Mediana\n{_r1(md.iloc[-1])}", (x[-1], md.iloc[-1]), xytext=(-4, 9), textcoords="offset points", ha="right", fontsize=11.5, fontweight="bold", color=EU_C)
    ax.set(ylim=(0, 29), ylabel="Punti percentuali"); ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in (2010, 2014, 2018, 2022, 2026)], ["2010", "2014", "2018", "2022", "2026"])
    ax.set_title("Occupazione degli uomini meno quella delle donne\n20-64 anni, dati trimestrali", fontsize=12.5); fig.tight_layout(); save(fig, "06_divario")


def fig06_indicators(d: dict) -> None:
    """Involuntary part time and pension gap (annual, last year), part time and women among managers (last four quarters): Italy against the median of the other members (dumbbells)."""
    Q = d["Q"]; mgr_f, mgr_t = Q("q_managers_female_ths").loc[L4_06], Q("q_managers_total_ths").loc[L4_06]
    W = d["W"]; inv, pen = W("involuntary_part_time_female_15_64"), W("gender_pension_gap_65"); yi, yp = int(inv[ITALY].dropna().index.max()), int(pen[ITALY].dropna().index.max())
    assert Q("q_part_time_female_20_64").loc[L4_06].notna().all().all() and mgr_f.notna().all().all() and mgr_t.notna().all().all(), "a member misses a quarter"
    items = [(inv.loc[yi], f"Part-time involontario, {yi}\n(% delle donne in part-time)"), (Q("q_part_time_female_20_64").loc[L4_06].mean(), "Donne in part-time\n(% delle occupate)"),
             (mgr_f.sum() / mgr_t.sum() * 100, "Donne tra i dirigenti\n(% dei dirigenti)"), (pen.loc[yp], f"Pensioni delle donne\npiù basse, {yp} (%)")]
    fig, ax = plt.subplots(figsize=(5.4, 4.2)); out = []
    for yy, (s, lab) in zip(range(len(items) - 1, -1, -1), items, strict=True):
        it, md, rk, n = _vs06(s); out.append((lab.split("\n")[0], round(it, 2), round(md, 2), f"{rk}/{n}"))
        ax.plot([it, md], [yy, yy], color=INK2, lw=2, zorder=2); ax.scatter([md], [yy], color=EU_C, s=80, marker="D", zorder=3); ax.scatter([it], [yy], color=ITALY_C, s=100, zorder=3)
        hi = it >= md; ax.annotate(_r1(it), (it, yy), xytext=(9 if hi else -9, 0), textcoords="offset points", ha="left" if hi else "right", va="center", fontsize=11.5, fontweight="bold", color=ITALY_C)
        ax.annotate(_r1(md), (md, yy), xytext=(-9 if hi else 9, 0), textcoords="offset points", ha="right" if hi else "left", va="center", fontsize=11.5, fontweight="bold", color=EU_C)
    print("06 fig indicators:", out, "(label, Italy, median of the others, rank from the top/n); part time and managers:", L4_06)
    ax.set_yticks(range(len(items) - 1, -1, -1), [lab for _, lab in items], fontsize=10.5); ax.set(xlim=(0, 56), ylim=(-0.6, len(items) - 0.4)); ax.set_xlabel("%")
    ax.scatter([], [], color=ITALY_C, s=60, label="Italia"); ax.scatter([], [], color=EU_C, marker="D", s=50, label="Mediana degli altri"); ax.legend(loc="upper center", bbox_to_anchor=(0.35, -0.16), ncol=2, frameon=False, fontsize=10.5)
    fig.tight_layout(); save(fig, "06_indicatori")


def fig06_paygap(d: dict) -> None:
    """Unadjusted hourly pay gap against women's employment across the EU27 in the last year of the pay gap: where fewer women work, the measured gap tends to be smaller."""
    pg = d["W"]("gender_pay_gap"); y0 = int(pg[ITALY].dropna().index.max())
    x, y = d["W"]("employment_rate_20_64_female").loc[y0], pg.loc[y0]; dd = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna()
    rng = np.random.default_rng(6); r = dd.x.corr(dd.y); perm = np.mean([abs(np.corrcoef(dd.x, rng.permutation(dd.y.values))[0, 1]) >= abs(r) for _ in range(10000)])
    print(f"06 fig paygap {y0}: n {len(dd)}, pearson {r:.2f} (permutation p {perm:.3f}), spearman {dd.x.corr(dd.y, method='spearman'):.2f}, without Italy {dd.drop(ITALY).x.corr(dd.drop(ITALY).y):.2f}; Italy employment {x[ITALY]:.1f}, pay gap {y[ITALY]:.1f}, median gap of the others {y.drop(ITALY).median():.1f}, rank from the bottom {int(y.rank()[ITALY])}")
    fig, ax = plt.subplots(figsize=(5.4, 4.0)); o = dd.drop(ITALY)
    ax.scatter(o.x, o.y, s=46, color=PEER_C, edgecolor=SURFACE, zorder=3); ax.scatter([dd.loc[ITALY, "x"]], [dd.loc[ITALY, "y"]], s=110, color=ITALY_C, edgecolor=SURFACE, zorder=4)
    ax.annotate("Italia", (dd.loc[ITALY, "x"], dd.loc[ITALY, "y"]), xytext=(8, 6), textcoords="offset points", fontsize=11.5, fontweight="bold", color=ITALY_C)
    ax.set(xlabel=f"Occupazione delle donne 20-64, {y0} (%)", ylabel="Divario retributivo orario (%)"); ax.set_title("Meno donne occupate, divario misurato più basso", fontsize=12.5); fig.tight_layout(); save(fig, "06_retribuzioni")


def cover06(d: dict) -> None:
    """Share/preview image 1200x630: women's employment rate 20-64 in the latest quarter, Italy against the median of the other 26."""
    it, md, _, _ = _vs06(d["f"].loc[Q06]); print(f"06 cover: women's employment {it:.1f}% vs {md:.2f}% ({Q06})")
    _cover("06", "Un divario femminile", "Donne occupate 20-64, 2° trim. 2026", [("Italia", it, ITALY_C), ("Mediana degli altri 26", md, EU_C)], lambda v: f"{_r1(v)}%", md)


def _quarter_it(q: str) -> str:
    """'2026-Q2' -> '2° trimestre 2026'."""
    y, n = q.split("-Q"); return f"{n}° trimestre {y}"


def social06(d: dict) -> None:
    """Instagram carousel 4:5 (1080x1350): the cover as 100 women (Italy blue, the gap to the median orange), then one finding per slide; values from the same data as the figures."""
    from cifresignificative.core.viz import social as S
    out = OUT.parent / "social"; W, H = S.FEED; neg = lambda v: f"−{_r1(v)}"
    f_it, f_md, f_rk, f_n = _vs06(d["f"].loc[Q06]); m_it, m_md, _, _ = _vs06(d["m"].loc[Q06])
    IT, MD = round(f_it), round(f_md); assert f_rk == f_n and abs((f_md - f_it) - (MD - IT)) < 0.6, (f_it, f_md, f_rk)
    src_q = f"Eurostat, {_quarter_it(Q06)} · elaborazione propria"; slides = []

    # 1 cover: 100 women aged 20-64, 59 at work in Italy, 17 more at the median of the other 26
    s = 60; gx, gy = 70, 330; gw = 10 * s; lx = gx + gw + 40
    pm, ym, _ = S.level(gx, gy, s, MD, S.ORANGE, ext_r=30); pi, _, yi = S.level(gx, gy, s, IT, S.BLUE, ext_r=30)
    b = S.text(W / 2, 160, "Quante donne lavorano?", 76, weight=800) + S.text(W / 2, 228, "Su 100 donne dai 20 ai 64 anni", 38, S.DIM)
    b += S.people_grid(gx, gy, s, [(IT, S.BLUE), (MD - IT, S.ORANGE)]) + pm + pi
    b += S.text(lx, ym - 82, f"{MD}", 92, S.ORANGE, 800, "start") + S.text(lx, ym - 42, "Altri paesi UE", 32, S.ORANGE, 700, "start") + S.text(lx, ym - 10, "valore mediano", 26, S.DIM, anchor="start")
    b += S.text(lx, yi + 78, f"{IT}", 92, S.BLUE, 800, "start") + S.text(lx, yi + 118, "Italia", 32, S.BLUE, 700, "start") + S.text(lx, yi + 150, f"ultima su {f_n}", 26, S.DIM, anchor="start")
    b += S.text(W / 2, gy + gw + 110, f"In Italia {MD - IT} donne in meno al lavoro", 46, weight=700) + S.text(W - 70, H - 110, "Scorri →", 26, S.DIM, 600, "end")
    slides.append(b + S.footer(W, H - 110, src_q))

    # 2 the gap is almost all among women: men and women on one 0-100 line each
    X = lambda v: 120 + 840 * v / 100
    b = S.lines(W / 2, 150, ["Lo scarto è quasi", "tutto tra le donne"], 68, 80, weight=800) + S.text(W / 2, 300, "Occupati su 100 persone dai 20 ai 64 anni", 34, S.DIM)
    for y0, lab, it, md in [(470, "Uomini", m_it, m_md), (860, "Donne", f_it, f_md)]:
        b += S.text(120, y0, lab, 44, weight=700, anchor="start") + S.text(960, y0, f"{neg(md - it)} punti", 56, weight=800, anchor="end")
        ty = y0 + 170
        b += f'<rect x="120" y="{ty - 6}" width="840" height="12" rx="6" fill="{S.FAINT}"/><rect x="{X(it):.1f}" y="{ty - 6}" width="{X(md) - X(it):.1f}" height="12" fill="{S.FG}"/>'
        b += f'<circle cx="{X(it):.1f}" cy="{ty}" r="20" fill="{S.BLUE}"/><circle cx="{X(md):.1f}" cy="{ty}" r="20" fill="{S.ORANGE}"/>'
        b += S.text(X(it) - 12, ty - 42, _r1(it), 44, S.BLUE, 800, "end") + S.text(X(md) + 12, ty - 42, _r1(md), 44, S.ORANGE, 800, "start")
        b += S.text(X(it) - 12, ty + 62, "Italia", 28, S.BLUE, 700, "end") + S.text(X(md) + 12, ty + 62, "Mediana altri 26", 28, S.ORANGE, 700, "start")
    slides.append(b + S.footer(W, H - 110, src_q))

    # 3 men minus women, quarterly since 2009: Italy flat since 2014, the others still falling
    g = d["m"] - d["f"]; g = g[g.notna().sum(axis=1) == len(EU27_ISO3)].loc[:Q06]; gi = g[ITALY]; gm = g.drop(columns=ITALY).median(axis=1)
    x0, x1, y0, y1, top = 110, 830, 1040, 420, 28; n = len(g); P = lambda i, v: (x0 + (x1 - x0) * i / (n - 1), y0 - (y0 - y1) * v / top)
    path = lambda ser: "M" + " L".join(f"{P(i, v)[0]:.1f},{P(i, v)[1]:.1f}" for i, v in enumerate(ser.values))
    b = S.lines(W / 2, 150, ["Un divario fermo", "da dieci anni"], 68, 80, weight=800) + S.lines(W / 2, 300, ["Occupazione degli uomini meno quella", "delle donne, in punti, dal 2009"], 34, 44, color=S.DIM)
    b += f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" stroke="{S.FAINT}" stroke-width="2"/>'
    b += f'<path d="{path(gm)}" fill="none" stroke="{S.ORANGE}" stroke-width="6" stroke-linejoin="round"/><path d="{path(gi)}" fill="none" stroke="{S.BLUE}" stroke-width="8" stroke-linejoin="round"/>'
    for ser, col, lab in [(gi, S.BLUE, "Italia"), (gm, S.ORANGE, "Mediana altri 26")]:
        (ax, ay), (bx, by) = P(0, ser.iloc[0]), P(n - 1, ser.iloc[-1])
        b += f'<circle cx="{ax:.1f}" cy="{ay:.1f}" r="9" fill="{col}"/><circle cx="{bx:.1f}" cy="{by:.1f}" r="12" fill="{col}"/>'
        b += S.text(ax, ay - 24, _r1(ser.iloc[0]), 40, col, 800, "start") + S.text(bx + 24, by + 14, _r1(ser.iloc[-1]), 52, col, 800, "start") + S.text(bx + 24, by + 52, lab.split()[0], 26, col, 700, "start")
    k14 = list(g.index).index("2014-Q1"); xm = P(k14, 0)[0]  # the post: Italy falls until 2014, then stays between 19 and 20
    b += f'<line x1="{xm:.1f}" y1="{y1 - 20}" x2="{xm:.1f}" y2="{y0}" stroke="{S.MUTED}" stroke-width="2" stroke-dasharray="6 6"/>' + S.text(xm, y0 + 50, "2014", 28, S.MUTED)
    b += S.text(x0, y0 + 50, g.index[0][:4], 28, S.MUTED, anchor="start") + S.text(x1, y0 + 50, g.index[-1][:4], 28, S.MUTED, anchor="end")
    print(f"06 social: men minus women {g.index[0]} Italy {gi.iloc[0]:.1f} median {gm.iloc[0]:.2f} -> {g.index[-1]} Italy {gi.iloc[-1]:.1f} median {gm.iloc[-1]:.2f}")
    slides.append(b + S.footer(W, H - 110, f"Eurostat, dati trimestrali {g.index[0][:4]}-{g.index[-1][:4]} · elaborazione propria"))

    # 4 involuntary part time: of 100 women in part time, how many want a full-time job they cannot find
    inv = d["W"]("involuntary_part_time_female_15_64"); yi4 = int(inv[ITALY].dropna().index.max()); p_it, p_md, p_rk, p_n = _vs06(inv.loc[yi4]); PI, PM = round(p_it), round(p_md); assert p_rk == 1
    s = 60; gx, gy = 70, 400; gw = 10 * s; lx = gx + gw + 40
    pi, yb, _ = S.level(gx, gy, s, PI, S.BLUE, ext_r=30); pm, yo, _ = S.level(gx, gy, s, PM, S.ORANGE, ext_r=30)
    b = S.lines(W / 2, 150, ["Part-time per scelta?"], 68, 80, weight=800) + S.lines(W / 2, 230, ["Su 100 donne in part-time, quante vorrebbero", f"un lavoro a tempo pieno senza trovarlo ({yi4})"], 34, 44, color=S.DIM)
    b += S.people_grid(gx, gy, s, [(PI, S.BLUE)]) + pi + pm
    b += S.text(lx, yb - 82, f"{PI}", 92, S.BLUE, 800, "start") + S.text(lx, yb - 42, "Italia", 32, S.BLUE, 700, "start") + S.text(lx, yb - 10, f"prima su {p_n}", 26, S.DIM, anchor="start")
    b += S.text(lx, yo - 82, f"{PM}", 92, S.ORANGE, 800, "start") + S.text(lx, yo - 42, "Altri paesi UE", 32, S.ORANGE, 700, "start") + S.text(lx, yo - 10, "valore mediano", 26, S.DIM, anchor="start")
    b += S.text(W / 2, gy + gw + 100, "Quasi metà delle italiane in part-time", 42, weight=700) + S.text(W / 2, gy + gw + 152, "vorrebbe lavorare a tempo pieno", 42, weight=700)
    print(f"06 social: involuntary part time {yi4} Italy {p_it:.1f} -> {PI}/100, median {p_md:.1f} -> {PM}/100, rank {p_rk}/{p_n}")
    slides.append(b + S.footer(W, H - 110, f"Eurostat, {yi4}, donne 15-64 anni · elaborazione propria"))

    # 5 the hourly pay gap looks small because it only compares people at work
    pg = d["W"]("gender_pay_gap"); y5 = int(pg[ITALY].dropna().index.max()); g_it, g_md, _, _ = _vs06(pg.loc[y5]); low = int(pg.loc[y5].dropna().rank()[ITALY]) - 1
    b = S.lines(W / 2, 150, ["Il divario di paga", "che sembra piccolo"], 68, 80, weight=800) + S.lines(W / 2, 300, ["Di quanto la paga oraria delle donne", f"è più bassa di quella degli uomini, {y5}"], 34, 44, color=S.DIM)
    for y0, lab, v, col in [(500, "Italia", g_it, S.BLUE), (720, "Mediana altri 26", g_md, S.ORANGE)]:
        b += S.text(240, y0, lab, 36, col, 700, "start") + S.text(240, y0 + 110, f"{_r1(v)}%", 110, col, 800, "start") + f'<rect x="240" y="{y0 + 140}" width="{600 * v / g_md:.1f}" height="18" fill="{col}"/>'
    b += S.lines(W / 2, 1000, ["Ma il confronto conta solo chi lavora:", "dove lavorano poche donne, il divario", "misurato tende a essere più basso"], 36, 50, weight=600)
    print(f"06 social: pay gap {y5} Italy {g_it:.1f} median {g_md:.2f}, {low} members lower")
    slides.append(b + S.footer(W, H - 110, f"Eurostat, {y5}, imprese con almeno 10 dipendenti · elaborazione propria"))

    # 6 close: what the data do not say, and where to read more
    b = S.lines(W / 2, 330, ["Sono descrizioni,", "non spiegazioni"], 76, 92, weight=800)
    b += S.lines(W / 2, 560, ["Un confronto tra paesi non dice quanto", "pesino la domanda di lavoro, la cura", "dei familiari, le norme sociali", "o le differenze tra Nord e Sud."], 38, 54, color=S.DIM)
    b += S.text(W / 2, 900, "Post completo, fonti e codice", 44, weight=700) + S.text(W / 2, 970, "link in bio", 52, S.ORANGE, 800)
    slides.append(b + S.footer(W, H - 110, "Fonti: Eurostat, elaborazione propria"))

    for i, body in enumerate(slides, 1):
        print(S.render(S.svg(S.FEED, body), out / f"06_instagram_{i}.png"))

Y07 = 2024  # last year of COFOG spending by function for all 27 (2025 has only the EU aggregate on 5 December 2026)
BASE07, POST07, LAST07 = slice(2008, 2010), slice(2015, 2019), slice(2021, 2025)  # event study: pre-reform base, notebook 19 window, latest five years
NAMES07 = {"FIN": "Finlandia", "AUT": "Austria", "FRA": "Francia", "LUX": "Lussemburgo", "GRC": "Grecia", "POL": "Polonia", "DEU": "Germania", "ESP": "Spagna", "IRL": "Irlanda", "PRT": "Portogallo", "SVN": "Slovenia", "BGR": "Bulgaria", "SVK": "Slovacchia",
           "ROU": "Romania", "HRV": "Croazia", "CYP": "Cipro", "CZE": "Cechia", "LVA": "Lettonia", "EST": "Estonia", "HUN": "Ungheria", "LTU": "Lituania", "MLT": "Malta", "BEL": "Belgio", "SWE": "Svezia", "DNK": "Danimarca", "NLD": "Paesi Bassi"}


def data07() -> dict:
    """Post 07: COFOG old age (GF1002) and survivors (GF1003) in % of GDP, share of people aged 65+, LFS employment 55-64, Ageing Report 2024 projections."""
    panel = load_panel(); sp = pd.read_parquet(PROCESSED / "spending.parquet"); sp = sp[(sp.kind == "cofog") & (sp.unit == "PC_GDP") & sp.iso3.isin(EU27_ISO3)]
    C = lambda item: sp[sp.item == item].pivot(index="year", columns="iso3", values="value")
    ar = pd.read_parquet(PROCESSED / "ageing_report.parquet"); ar = ar[(ar.variable == "Public pensions, gross") & (ar.section == "Baseline as % of GDP")].pivot_table(index="year", columns="iso3", values="value")
    return {"W": lambda n: wide(panel, n, EU27_ISO3), "old": C("GF1002"), "surv": C("GF1003"), "share65": wide(panel, "wb_pop_65plus_pct", EU27_ISO3), "ar": ar[[c for c in EU27_ISO3 if c in ar.columns]], "panel": panel}


def fig07_spending(d: dict) -> None:
    """Old-age and survivors' spending in % of GDP, Y07, all 27 members sorted by the total (stacked horizontal bars)."""
    o, s = d["old"].loc[Y07], d["surv"].loc[Y07]; tot = (o + s).sort_values(); assert tot.notna().sum() == 27
    ito, its = _vs06(o), _vs06(s); itt = _vs06(o + s)
    print(f"07 spending {Y07}: old age Italy {ito[0]} median {ito[1]:.2f} rank {ito[2]}/{ito[3]}; survivors Italy {its[0]} median {its[1]:.2f} rank {its[2]}; total Italy {itt[0]:.1f} median {itt[1]:.2f} rank {itt[2]}; top old age {o.sort_values(ascending=False).head(3).to_dict()}")
    fig, ax = plt.subplots(figsize=(5.4, 7.6)); y = np.arange(len(tot))
    col = [ITALY_C if c == ITALY else PEER_C for c in tot.index]; col2 = ["#f4a582" if c == ITALY else "#c9ced6" for c in tot.index]
    ax.barh(y, o[tot.index], color=col, height=0.72); ax.barh(y, s[tot.index], left=o[tot.index], color=col2, height=0.72)
    names = {**NAMES, **NAMES07, "ITA": "Italia"}
    ax.set_yticks(y, [names.get(c, c) for c in tot.index], fontsize=9.5)
    for t in ax.get_yticklabels():
        if t.get_text() == "Italia": t.set_fontweight("bold"); t.set_color(ITALY_C)
    i = list(tot.index).index(ITALY); ax.annotate(f"{_r1(o[ITALY])} + {_r1(s[ITALY])} = {_r1(tot[ITALY])}", (tot[ITALY], i), xytext=(6, 0), textcoords="offset points", va="center", fontsize=11, fontweight="bold", color=ITALY_C)
    ax.axvline(tot.drop(ITALY).median(), color=EU_C, lw=1.6, ls="--"); ax.annotate(f"Mediana degli\naltri 26: {_r1(tot.drop(ITALY).median())}", (tot.drop(ITALY).median(), 6), xytext=(5, 0), textcoords="offset points", fontsize=10.5, color=EU_C, fontweight="bold")
    ax.set(xlim=(0, 21), ylim=(-0.7, len(tot) - 0.3)); ax.set_xlabel(f"% del PIL, {Y07}"); ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=PEER_C, label="Vecchiaia"), Patch(color="#c9ced6", label="Reversibilità")], loc="lower right", frameon=False, fontsize=10.5)
    ax.set_title("Spesa pubblica per vecchiaia e reversibilità", fontsize=12.5); fig.tight_layout(); save(fig, "07_spesa")


def fig07_per_head(d: dict) -> None:
    """Share of people aged 65+ (x) against old-age spending per person aged 65+ as % of GDP per head (y), Y07; the product of the two is the spending in % of GDP."""
    sh = d["share65"].loc[Y07]; per = d["old"].loc[Y07] / sh * 100; it_sh, md_sh, rk_sh, n_sh = _vs06(sh); it_p, md_p, rk_p, n_p = _vs06(per)
    as_median = md_p * it_sh / 100; gap = d["old"].loc[Y07, ITALY] - d["old"].loc[Y07].drop(ITALY).median()
    print(f"07 per head {Y07}: share 65+ Italy {it_sh:.1f} median {md_sh:.1f} rank {rk_sh}/{n_sh}; spending per person 65+ Italy {it_p:.1f}% of GDP per head, median {md_p:.1f}, rank {rk_p}/{n_p} (top {per.sort_values(ascending=False).round(1).head(5).to_dict()})")
    print(f"07 counterfactual: Italy at the median spending per person 65+ would spend {as_median:.2f}% of GDP (actual {d['old'].loc[Y07, ITALY]}); gap to median {gap:.2f} pp, of which from spending per person {d['old'].loc[Y07, ITALY] - as_median:.2f} ({(d['old'].loc[Y07, ITALY] - as_median) / gap:.0%})")
    x = np.polyfit(d["W"]("old_age_dependency").loc[Y07].drop(ITALY), d["old"].loc[Y07].drop(ITALY), 1); dep_it = d["W"]("old_age_dependency").loc[Y07, ITALY]
    print(f"07 check, line of the other 26 on the old-age dependency ratio: Italy {d['old'].loc[Y07, ITALY]} vs predicted {np.polyval(x, dep_it):.2f} (+{d['old'].loc[Y07, ITALY] - np.polyval(x, dep_it):.2f} pp)")
    fig, ax = plt.subplots(figsize=(5.4, 4.4)); o = [c for c in EU27_ISO3 if c != ITALY]
    ax.axvline(md_sh, color=EU_C, lw=1.2, ls="--"); ax.axhline(md_p, color=EU_C, lw=1.2, ls="--")
    ax.scatter(sh[o], per[o], s=46, color=PEER_C, edgecolor=SURFACE, zorder=3); ax.scatter([it_sh], [it_p], s=120, color=ITALY_C, edgecolor=SURFACE, zorder=4)
    ax.annotate("Italia", (it_sh, it_p), xytext=(8, 4), textcoords="offset points", fontsize=12, fontweight="bold", color=ITALY_C)
    for c, (dx, dy) in {"FIN": (6, 2), "AUT": (6, 2), "LUX": (6, 2), "FRA": (6, -12), "IRL": (6, -2)}.items():
        ax.annotate(NAMES07[c], (sh[c], per[c]), xytext=(dx, dy), textcoords="offset points", fontsize=10, color=INK2)
    ax.annotate("mediane degli altri 26", (sh.min(), md_p), xytext=(0, 4), textcoords="offset points", fontsize=10, color=EU_C)
    ax.set(xlabel=f"Persone con 65 anni e più, % della popolazione, {Y07}", ylabel="Spesa per anziano,\n% del PIL per abitante"); ax.set_title("Più anziani, e più spesa per ogni anziano", fontsize=12.5)
    fig.tight_layout(); save(fig, "07_per_anziano")


def _event07(w: pd.DataFrame, treated: str, controls: list[str]) -> pd.Series:
    """Change from the 2008-2010 average, treated country minus the median of the controls (notebook 19)."""
    dd = w - w.loc[BASE07].mean(); return (dd[treated] - dd[controls].median(axis=1)).loc[2005:2025]


def fig07_employment(d: dict) -> None:
    """Employment rate 55-64, Italy and the median of the other 26, 2005-2025."""
    w = d["W"]("employment_rate_55_64").loc[2005:2025]; it = w[ITALY]; md = w.drop(columns=ITALY).median(axis=1)
    print(f"07 employment 55-64: Italy {it[2005]} -> {it[2011]} (2011) -> {it[2025]}, median {md[2005]:.2f} -> {md[2011]:.2f} -> {md[2025]:.2f}; rank 2005 {int(w.loc[2005].rank(ascending=False)[ITALY])}, 2025 {int(w.loc[2025].rank(ascending=False)[ITALY])}")
    fig, ax = plt.subplots(figsize=(5.4, 3.8)); ax.plot(md, color=EU_C, lw=2.2); ax.plot(it, color=ITALY_C, lw=2.8); ax.axvline(2011.5, color=INK2, lw=0.9, ls=":")
    ax.annotate("riforma\n2011", (2011.6, 33), fontsize=10, color=INK2)
    ax.annotate(f"Italia {_r1(it[2025])}", (2025, it[2025]), xytext=(0, -26), textcoords="offset points", ha="right", fontsize=11.5, fontweight="bold", color=ITALY_C)
    ax.annotate(f"Mediana degli altri 26\n{_r1(md[2025])}", (2025, md[2025]), xytext=(-4, 8), textcoords="offset points", ha="right", fontsize=11.5, fontweight="bold", color=EU_C)
    ax.set_xticks([2005, 2010, 2015, 2020, 2025]); ax.set(ylim=(25, 78), ylabel="% delle persone di 55-64 anni"); ax.set_title("Occupati tra i 55 e i 64 anni", fontsize=12.5); fig.tight_layout(); save(fig, "07_occupazione")


def fig07_reform(d: dict) -> None:
    """Event study of notebook 19 to 2025: employment 55-64 change from 2008-2010, each country minus the median of the others; Italy against the 26 placebos."""
    w = d["W"]("employment_rate_55_64"); others = [c for c in EU27_ISO3 if c != ITALY]
    it = _event07(w, ITALY, others); pl = pd.DataFrame({u: _event07(w, u, [c for c in others if c != u]) for u in others})
    for win in (POST07, LAST07):
        v = it.loc[win].mean(); post = pl.loc[win].mean(); print(f"07 reform {win.start}-{win.stop}: Italy {v:.2f} pp, placebo median {post.median():.2f}, rank {int((post > v).sum()) + 1}/{len(post) + 1}")
    print("07 reform path:", it.round(1).to_dict())
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    for u in others: ax.plot(pl[u], color=PEER_C, lw=0.7, alpha=0.6)
    ax.plot(it, color=ITALY_C, lw=2.8); ax.axhline(0, color=INK2, lw=0.8); ax.axvline(2011.5, color=INK2, lw=0.9, ls=":")
    ax.axvspan(2019, 2021, color="#e8e8e8", zorder=0); ax.annotate("Quota\n100", (2019.15, -18.5), fontsize=10, color=INK2)
    ax.annotate("Italia", (2016, it[2016]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=11.5, fontweight="bold", color=ITALY_C)
    ax.annotate("altri 26 paesi", (2005.2, 16), fontsize=10, color=INK2)
    ax.set_xticks([2005, 2010, 2015, 2020, 2025]); ax.set(ylim=(-20, 20), xlim=(2005, 2025), ylabel="Punti rispetto al 2008-2010,\nmeno la mediana degli altri"); ax.set_title("Occupati 55-64: la variazione dell'Italia\nconfrontata con quella degli altri", fontsize=12.5)
    fig.tight_layout(); save(fig, "07_riforma")


def fig07_projections(d: dict) -> None:
    """Ageing Report 2024 baseline: gross public pensions in % of GDP, Italy and the median of the other members with data, 2022-2070."""
    ar = d["ar"].loc[2022:2070]; it = ar[ITALY]; md = ar.drop(columns=ITALY).median(axis=1)
    print(f"07 projections (n={ar.shape[1]}): Italy 2022 {it[2022]:.1f}, peak {it.max():.2f} in {it.idxmax()}, 2040 {it[2040]:.1f}, 2070 {it[2070]:.1f}; median 2022 {md[2022]:.1f}, 2040 {md[2040]:.1f}, 2070 {md[2070]:.1f}; rank 2070 {int(ar.loc[2070].rank(ascending=False)[ITALY])}")
    fig, ax = plt.subplots(figsize=(5.4, 3.8)); ax.plot(md, color=EU_C, lw=2.2); ax.plot(it, color=ITALY_C, lw=2.8)
    ax.annotate(f"Italia {_r1(it[2022])}", (2022, it[2022]), xytext=(0, -20), textcoords="offset points", fontsize=11, fontweight="bold", color=ITALY_C)
    ax.annotate(f"{_r1(it.max())} nel {it.idxmax()}", (it.idxmax(), it.max()), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=11, fontweight="bold", color=ITALY_C)
    ax.annotate(_r1(it[2070]), (2070, it[2070]), xytext=(-2, 8), textcoords="offset points", ha="right", fontsize=11, fontweight="bold", color=ITALY_C)
    ax.annotate(f"Mediana degli altri {ar.shape[1] - 1}", (2070, md[2070]), xytext=(-2, -18), textcoords="offset points", ha="right", fontsize=11, fontweight="bold", color=EU_C)
    ax.set(ylim=(0, 20), ylabel="% del PIL"); ax.set_title("Spesa pubblica per pensioni prevista\n(lorda, scenario di base)", fontsize=12.5); fig.tight_layout(); save(fig, "07_proiezioni")


def fig07_pensioners(d: dict) -> None:
    """ESSPROS old-age pensioners per person aged 65+ (x) against old-age spending per pensioner in % of GDP per head (y), Y07 (notebook 44); plus the checks the post quotes."""
    es = PEN.load_esspros(); f = PEN.old_age_factors(es, d["panel"], Y07); f0 = PEN.old_age_factors(es, d["panel"], 2006)
    cov, per, spend = PEN.vs_others(f.coverage), PEN.vs_others(f.per_benef_pct_gdppc), PEN.vs_others(f.spend_pct_gdp)
    print(f"07 pensioners {Y07}: ESSPROS old age {spend}; coverage {cov}; per pensioner {per}; Spain {f.loc['ESP', 'per_benef_pct_gdppc']:.1f}")
    print(f"07 pensioners 2006: coverage {PEN.vs_others(f0.coverage)}; per pensioner {PEN.vs_others(f0.per_benef_pct_gdppc)}")
    both = f.index.intersection(f0.index); gp = (f.per_benef_eur / f0.per_benef_eur - 1)[both] * 100; gy = ((f.gdp_meur / f.population) / (f0.gdp_meur / f0.population) - 1)[both] * 100
    print(f"07 growth 2006-{Y07} (nominal EUR): per pensioner {PEN.vs_others(gp)}; GDP per head {PEN.vs_others(gy)}")
    ng = PEN.net_gross(es).reindex(columns=EU27_ISO3); g23 = PEN.old_age_factors(es, d["panel"], 2023); net = g23.spend_pct_gdp * ng.loc[2023].reindex(g23.index) / 100
    print(f"07 net 2023: kept {PEN.vs_others(ng.loc[2023])}; gross {PEN.vs_others(g23.spend_pct_gdp)}; net {PEN.vs_others(net)}; top {net.sort_values(ascending=False).round(2).head(4).to_dict()}")
    fig, ax = plt.subplots(figsize=(5.4, 4.6)); o = [c for c in f.index if c != ITALY]
    ax.axvline(cov["median"], color=EU_C, lw=1.2, ls="--"); ax.axhline(per["median"], color=EU_C, lw=1.2, ls="--")
    ax.scatter(f.loc[o, "coverage"], f.loc[o, "per_benef_pct_gdppc"], s=46, color=PEER_C, edgecolor=SURFACE, zorder=3)
    ax.scatter([cov["italy"]], [per["italy"]], s=120, color=ITALY_C, edgecolor=SURFACE, zorder=4)
    ax.annotate("Italia", (cov["italy"], per["italy"]), xytext=(8, 2), textcoords="offset points", fontsize=12, fontweight="bold", color=ITALY_C)
    for c, (dx, dy) in {"ESP": (6, 2), "GRC": (6, -12), "AUT": (6, 2), "LUX": (-10, 8), "SVK": (6, 2), "IRL": (6, -4)}.items():
        ax.annotate(NAMES07[c], (f.loc[c, "coverage"], f.loc[c, "per_benef_pct_gdppc"]), xytext=(dx, dy), textcoords="offset points", fontsize=10, color=INK2)
    ax.annotate("mediane degli altri 26", (f.coverage.min(), per["median"]), xytext=(0, 4), textcoords="offset points", fontsize=10, color=EU_C)
    ax.set(xlabel=f"Pensionati di vecchiaia per ogni persona\ncon 65 anni e più, {Y07}", ylabel="Spesa per pensionato,\n% del PIL per abitante"); ax.set_title("Meno pensionati per anziano,\nma più spesa per ogni pensionato", fontsize=12.5)
    fig.tight_layout(); save(fig, "07_pensionati")


def fig07_ratios(d: dict) -> None:
    """Pensions against wages, Italy and the median of the others: Ageing Report 2024 benefit ratio in 2022 and 2070, OECD net replacement rate for an average earner entering at 22
    (mandatory plus voluntary schemes, `OPTIONALITY` MV: the file also has the mandatory-only variant M, printed for the note)."""
    ar = pd.read_parquet(PROCESSED / "ageing_report.parquet"); br = ar[ar.variable == "Benefit ratio (total public pensions, gross)"].pivot_table(index="year", columns="iso3", values="value")
    br = br[[c for c in EU27_ISO3 if c in br.columns]]
    oe = pd.read_parquet(PROCESSED / "pensions_oecd_2024.parquet"); oe = oe[(oe.flow == "pag") & (oe.MEASURE == "NPRR100") & oe.SEX.isin(["M", "_Z"]) & oe.REF_AREA.isin(EU27_ISO3)]
    opt = {k: g.set_index("REF_AREA").OBS_VALUE for k, g in oe.groupby("OPTIONALITY")}; nrr = opt["MV"]; assert nrr.index.is_unique and len(nrr) == 27
    print("07 ratios, OECD net replacement rate by scheme:", {k: (round(float(v[ITALY]), 1), round(float(v.drop(ITALY).median()), 1), int(v.rank(ascending=False)[ITALY]), len(v)) for k, v in opt.items()}, "| M differs from MV in", sorted(opt["M"].index[(opt["M"] - opt["MV"]).abs() > 1e-9]))
    rows = [("Pensione media\nsul salario medio, 2022", br.loc[2022]), ("La stessa misura\nprevista nel 2070", br.loc[2070]), ("Pensione futura sull'ultimo\nstipendio, al netto (OCSE)", nrr)]
    vals = [(lab, s[ITALY], s.drop(ITALY).median(), s.notna().sum()) for lab, s in rows]
    print("07 ratios:", [(lab.replace("\n", " "), round(it, 1), round(md, 1), n) for lab, it, md, n in vals])
    fig, ax = plt.subplots(figsize=(5.4, 3.9)); y = np.arange(len(vals))[::-1]
    for yy, (lab, it, md, _) in zip(y, vals):
        ax.plot([md, it], [yy, yy], color="#c9ced6", lw=3, zorder=1)
        ax.scatter([md], [yy], s=110, color=EU_C, edgecolor=SURFACE, zorder=3); ax.scatter([it], [yy], s=130, color=ITALY_C, edgecolor=SURFACE, zorder=4)
        ax.annotate(f"{it:.0f}", (it, yy), xytext=(10, 0), textcoords="offset points", ha="left", va="center", fontsize=12, fontweight="bold", color=ITALY_C)
        ax.annotate(f"{md:.0f}", (md, yy), xytext=(-10, 0), textcoords="offset points", ha="right", va="center", fontsize=12, fontweight="bold", color=EU_C)
    ax.annotate("Italia", (vals[0][1], y[0]), xytext=(0, -24), textcoords="offset points", ha="center", fontsize=11, fontweight="bold", color=ITALY_C)
    ax.annotate("Mediana\ndegli altri", (vals[0][2], y[0]), xytext=(0, -34), textcoords="offset points", ha="center", fontsize=11, fontweight="bold", color=EU_C)
    ax.set_yticks(y, [v[0] for v in vals], fontsize=10.5); ax.set(xlim=(20, 95), ylim=(-0.6, len(vals) - 0.4)); ax.set_xlabel("% del salario"); ax.grid(axis="y", visible=False)
    ax.set_title("Pensioni di oggi molto sopra la mediana,\nquelle future poco sopra", fontsize=12.5); fig.tight_layout(); save(fig, "07_rapporti")


def checks07_casellario() -> None:
    """INPS Casellario, 31 December 2025: pensioners and benefits, by sex, amount class and area (notebook 44)."""
    cas = pd.read_parquet(PROCESSED / "inps_pensioni.parquet"); y = cas[cas.year == 2025]
    nb, npr = y.loc[y.table == "benef_tipo_sesso", "count"].sum(), y.loc[y.table == "prest_tipo_sesso", "count"].sum()
    bs = y[y.table == "benef_tipo_sesso"].groupby("sesso")[["count", "amount_meur"]].sum()
    print(f"07 Casellario 2025: pensioners {nb:,.0f}, benefits {npr:,.0f}, {npr / nb:.2f} per pensioner; mean {y.loc[y.table == 'benef_tipo_sesso', 'amount_meur'].sum() * 1e6 / nb:,.0f} EUR; by sex {(bs.amount_meur * 1e6 / bs['count']).round(0).to_dict()}, women {bs.loc['Femmine', 'count'] / nb:.1%} of pensioners")
    S = PEN.casellario_amount_shares(cas[cas.table == "benef_importo"], 2025); A = PEN.casellario_amount_shares(cas[cas.table == "benef_area_importo_sesso"], 2025, by="zona")
    print("07 below 1000 EUR a month:", {k: round(PEN.share_below(S[k], 1000), 1) for k in S}, {k: round(PEN.share_below(A[k], 1000), 1) for k in A if k != "Estero"}, "| below 1500:", {k: round(PEN.share_below(S[k], 1500), 1) for k in S})


def cover07(d: dict) -> None:
    """Share/preview image 1200x630: old-age plus survivors' spending in % of GDP, Italy against the median of the other 26."""
    t = (d["old"] + d["surv"]).loc[Y07]; it, md, _, _ = _vs06(t); print(f"07 cover: {it:.1f} vs {md:.2f} ({Y07})")
    _cover("07", "Pensioni: non solo l'età", f"Spesa per pensioni di vecchiaia e reversibilità, % del PIL, {Y07}", [("Italia", it, ITALY_C), ("Mediana degli altri 26", md, EU_C)], lambda v: f"{_r1(v)}%", it)

def social07(d: dict) -> None:
    """Instagram carousel 4:5 (1080x1350) in social/07_pensioni/: 100 euro of GDP as coins, then one finding per slide; values from the same data as the figures."""
    from cifresignificative.core.viz import social as S
    out = OUT.parent / "social" / "07_pensioni"; W, H = S.FEED; slides = []
    lab_r = lambda lx, y, num, col, l1, l2: S.text(lx, y, num, 92, col, 800, "start") + S.text(lx, y + 40, l1, 32, col, 700, "start") + S.text(lx, y + 72, l2, 26, S.DIM, anchor="start")

    # 1 cover: of 100 euro of GDP, how many go to old-age and survivors' pensions (Italy 16, median of the other 26 10)
    t = (d["old"] + d["surv"]).loc[Y07]; t_it, t_md, t_rk, t_n = _vs06(t); IT, MD = round(t_it), round(t_md); assert t_rk == 1 and abs((t_it - t_md) - (IT - MD)) < 0.6, (t_it, t_md)
    s = 60; gx, gy = 70, 300; gw = 10 * s; lx = gx + gw + 40
    pi, yi, _ = S.level(gx, gy, s, IT, S.BLUE, ext_r=30); pm, _, ym = S.level(gx, gy, s, MD, S.ORANGE, ext_r=30)
    b = S.text(W / 2, 140, "Quanto va in pensioni?", 76, weight=800) + S.lines(W / 2, 208, ["Su 100 euro di PIL, spesa pubblica per", f"vecchiaia e reversibilità, {Y07}"], 34, 44, color=S.DIM)
    b += S.people_grid(gx, gy, s, [(IT, S.BLUE)], shape=S.coin) + pm + pi
    b += lab_r(lx, yi - 100, f"{IT}", S.BLUE, "Italia", f"prima su {t_n}") + lab_r(lx, ym + 92, f"{MD}", S.ORANGE, "Altri paesi UE", "valore mediano")
    b += S.text(W / 2, gy + gw + 200, f"In Italia {IT - MD} euro in più ogni 100", 46, weight=700) + S.text(W - 70, H - 110, "Scorri →", 26, S.DIM, 600, "end")
    print(f"07 social: old age + survivors {Y07} Italy {t_it:.1f} -> {IT}/100, median {t_md:.2f} -> {MD}/100, rank {t_rk}/{t_n}")
    slides.append(b + S.footer(W, H - 110, f"Eurostat, spesa pubblica per funzione, {Y07} · elaborazione propria"))

    # 2 not only age: the gap on old age alone, split into more elderly and more spending per elderly person
    o = d["old"].loc[Y07]; sh = d["share65"].loc[Y07]; per = o / sh * 100; md_o, md_p = o.drop(ITALY).median(), per.drop(ITALY).median()
    as_md = round(md_p * sh[ITALY] / 100, 1); gap = o[ITALY] - md_o; g_age, g_per = as_md - md_o, o[ITALY] - as_md  # the post rounds the counterfactual first (11.2), so 1.6 + 2.7 = 4.3
    b = S.lines(W / 2, 150, ["Non solo perché", "siamo anziani"], 68, 80, weight=800) + S.lines(W / 2, 300, ["Spesa per la vecchiaia, % del PIL,", f"Italia contro il paese mediano, {Y07}"], 34, 44, color=S.DIM)
    b += S.text(W / 2, 470, f"{_r1(o[ITALY])} contro {_r1(md_o)}", 64, weight=800) + S.text(W / 2, 530, f"{_r1(gap)} punti di distanza", 38, S.DIM, 600)
    x0, wbar = 120, 840; wa = wbar * g_age / gap
    b += f'<rect x="{x0}" y="600" width="{wa:.1f}" height="90" fill="{S.ORANGE}"/><rect x="{x0 + wa + 6:.1f}" y="600" width="{wbar - wa - 6:.1f}" height="90" fill="{S.BLUE}"/>'
    b += S.text(x0, 800, _r1(g_age), 92, S.ORANGE, 800, "start") + S.lines(x0, 850, ["perché abbiamo", "più anziani"], 32, 42, color=S.ORANGE, weight=700, anchor="start")
    b += S.text(x0 + wbar, 800, _r1(g_per), 92, S.BLUE, 800, "end") + S.lines(x0 + wbar, 850, ["perché spendiamo di più", "per ogni anziano"], 32, 42, color=S.BLUE, weight=700, anchor="end")
    b += S.lines(W / 2, 1040, ["Abbiamo più anziani di tutti, ma l'età", "pesa per meno della metà della distanza"], 36, 50, weight=600)
    print(f"07 social: old age Italy {o[ITALY]} median {md_o:.2f}, gap {gap:.2f} = age {g_age:.2f} + spending per person 65+ {g_per:.2f}")
    slides.append(b + S.footer(W, H - 110, f"Eurostat e Banca Mondiale, {Y07} · elaborazione propria"))

    # 3 fewer pensioners per elderly person, much more spending per pensioner (ESSPROS, old-age pensions only)
    es = PEN.load_esspros(); f = PEN.old_age_factors(es, d["panel"], Y07); cov, pb = PEN.vs_others(f.coverage), PEN.vs_others(f.per_benef_pct_gdppc)
    b = S.lines(W / 2, 150, ["Meno pensionati,", "più spesa per ciascuno"], 68, 80, weight=800) + S.text(W / 2, 300, f"Pensioni di vecchiaia, {Y07}", 34, S.DIM)
    rows3 = [(440, "Pensionati per ogni persona con 65+ anni", cov, 1.5, lambda v: f"{v:.2f}", f"{cov['rank']}ª su {cov['n']}"),
             (800, "Spesa per pensionato, % del PIL per abitante", pb, 80, lambda v: f"{_r1(v)}%", f"{pb['rank']}ª su {pb['n']}")]
    for y0, lab, v, top, fmt, rk in rows3:
        X = lambda x, top=top: 120 + 840 * x / top; it, md = v["italy"], v["median"]; ty = y0 + 170
        b += S.text(120, y0, lab, 34, weight=700, anchor="start") + S.text(120, y0 + 46, f"Italia {rk}", 28, S.DIM, anchor="start")
        b += f'<rect x="120" y="{ty - 6}" width="840" height="12" rx="6" fill="{S.FAINT}"/><rect x="{min(X(it), X(md)):.1f}" y="{ty - 6}" width="{abs(X(md) - X(it)):.1f}" height="12" fill="{S.FG}"/>'
        b += f'<circle cx="{X(it):.1f}" cy="{ty}" r="20" fill="{S.BLUE}"/><circle cx="{X(md):.1f}" cy="{ty}" r="20" fill="{S.ORANGE}"/>'
        lo_it = it < md; a_it, a_md = ("end", "start") if lo_it else ("start", "end"); d_it, d_md = (-12, 12) if lo_it else (12, -12)
        b += S.text(X(it) + d_it, ty - 42, fmt(it), 44, S.BLUE, 800, a_it) + S.text(X(md) + d_md, ty - 42, fmt(md), 44, S.ORANGE, 800, a_md)
        b += S.text(X(it) + d_it, ty + 62, "Italia", 28, S.BLUE, 700, a_it) + S.text(X(md) + d_md, ty + 62, "Mediana altri 26", 28, S.ORANGE, 700, a_md)
    print(f"07 social: coverage {cov}; per pensioner {pb}")
    slides.append(b + S.footer(W, H - 110, f"Eurostat, ESSPROS, e Banca Mondiale, {Y07} · elaborazione propria"))

    # 4 how much is left after taxes and contributions: 100 euro of gross old-age benefits, 2023
    ng = PEN.net_gross(es).reindex(columns=EU27_ISO3); yn = int(ng[ITALY].dropna().index.max()); n_it, n_md, _, n_n = _vs06(ng.loc[yn]); n_rk = int(ng.loc[yn].dropna().rank()[ITALY])
    NI, NM = round(n_it), round(n_md); assert yn == 2023 and abs((100 - n_it) - (100 - NI)) < 0.6 and abs((100 - n_md) - (100 - NM)) < 0.6, (n_it, n_md)
    s = 54; gx, gy = 70, 400; lx = gx + 10 * s + 40
    pi, _, yb = S.level(gx, gy, s, NI, S.BLUE, ext_r=30); pm, yo, _ = S.level(gx, gy, s, NM, S.ORANGE, ext_r=30)
    b = S.text(W / 2, 140, "Quanto torna allo Stato?", 72, weight=800) + S.lines(W / 2, 208, ["Su 100 euro lordi di prestazioni per la", f"vecchiaia, quanti restano dopo tasse e contributi ({yn})"], 32, 42, color=S.DIM)
    b += S.people_grid(gx, gy, s, [(NI, S.BLUE)], shape=S.coin) + pm + pi
    b += lab_r(lx, yo - 120, f"{NM}", S.ORANGE, "Altri paesi UE", "valore mediano") + lab_r(lx, yb + 92, f"{NI}", S.BLUE, "Italia", f"{n_rk}ª più bassa su {n_n}")
    b += S.lines(W / 2, gy + 10 * s + 100, [f"Tasse e contributi riprendono {100 - NI} euro", f"su 100, contro {100 - NM} nel paese mediano"], 40, 52, weight=700)
    print(f"07 social: net/gross {yn} Italy {n_it:.2f} -> {NI}/100, median {n_md:.2f} -> {NM}/100, {n_rk}th lowest of {n_n}")
    slides.append(b + S.footer(W, H - 110, f"Eurostat, ESSPROS, {yn} · elaborazione propria"))

    # 5 projections: Italy rises to the mid-2030s, then falls; the median rises slowly
    ar = d["ar"].loc[2022:2070]; it, md = ar[ITALY], ar.drop(columns=ITALY).median(axis=1); x0, x1, y0, y1, top = 110, 830, 1040, 420, 20; yrs = list(ar.index)
    P = lambda yv, v: (x0 + (x1 - x0) * (yv - yrs[0]) / (yrs[-1] - yrs[0]), y0 - (y0 - y1) * v / top)
    path = lambda ser: "M" + " L".join(f"{P(k, v)[0]:.1f},{P(k, v)[1]:.1f}" for k, v in ser.items())
    b = S.lines(W / 2, 150, ["Cresce fino al 2036,", "poi scende"], 68, 80, weight=800) + S.lines(W / 2, 300, ["Spesa pubblica per pensioni prevista,", "% del PIL, scenario di base"], 34, 44, color=S.DIM)
    b += f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" stroke="{S.FAINT}" stroke-width="2"/>'
    b += f'<path d="{path(md)}" fill="none" stroke="{S.ORANGE}" stroke-width="6" stroke-linejoin="round"/><path d="{path(it)}" fill="none" stroke="{S.BLUE}" stroke-width="8" stroke-linejoin="round"/>'
    for ser, col, lab in [(it, S.BLUE, "Italia"), (md, S.ORANGE, "Mediana")]:
        (ax_, ay), (bx, by) = P(yrs[0], ser.iloc[0]), P(yrs[-1], ser.iloc[-1])
        b += f'<circle cx="{ax_:.1f}" cy="{ay:.1f}" r="9" fill="{col}"/><circle cx="{bx:.1f}" cy="{by:.1f}" r="12" fill="{col}"/>'
        b += S.text(ax_, ay + (-34 if col == S.BLUE else 50), _r1(ser.iloc[0]), 40, col, 800, "start") + S.text(bx + 24, by + 14, _r1(ser.iloc[-1]), 52, col, 800, "start") + S.text(bx + 24, by + 52, lab, 26, col, 700, "start")
    px, py = P(it.idxmax(), it.max()); b += f'<circle cx="{px:.1f}" cy="{py:.1f}" r="12" fill="{S.BLUE}"/>' + S.text(px, py - 30, f"{_r1(it.max())} nel {it.idxmax()}", 40, S.BLUE, 800)
    b += S.text(x0, y0 + 50, str(yrs[0]), 28, S.MUTED, anchor="start") + S.text(x1, y0 + 50, str(yrs[-1]), 28, S.MUTED, anchor="end")
    b += S.lines(W / 2, 1150, ["Sono proiezioni, non previsioni"], 32, 44, color=S.DIM, weight=600)
    print(f"07 social: projections Italy {it.iloc[0]:.1f} peak {it.max():.2f} in {it.idxmax()} -> {it.iloc[-1]:.1f}; median {md.iloc[0]:.1f} -> {md.iloc[-1]:.1f} (n={ar.shape[1]})")
    slides.append(b + S.footer(W, H - 110, f"Commissione europea, Ageing Report 2024, {yrs[0]}-{yrs[-1]}, altri {ar.shape[1] - 1} paesi · elaborazione propria"))

    # 6 close: what the data do not say yet, and where to read more
    b = S.lines(W / 2, 330, ["Sono descrizioni,", "non spiegazioni"], 76, 92, weight=800)
    b += S.lines(W / 2, 560, ["Questi confronti non separano ancora", "previdenza e assistenza e non contano", "i fondi pensione privati: ne parlo", "nei prossimi due post."], 38, 54, color=S.DIM)
    b += S.text(W / 2, 900, "Post completo, fonti e codice", 44, weight=700) + S.text(W / 2, 970, "link in bio", 52, S.ORANGE, 800)
    slides.append(b + S.footer(W, H - 110, "Fonti: Eurostat, Banca Mondiale, Commissione europea, elaborazione propria"))

    for i, body in enumerate(slides, 1):
        print(S.render(S.svg(S.FEED, body), out / f"instagram_{i}.png"))


# --- Post 07.1: the cumulo of pensions (notebook 46) -----------------------------------------------------------------------------------
Y071 = 2025
REG_IT = {"VALLE D'AOSTA": "Valle d'Aosta", "TRENTINO ALTO ADIGE": "Trentino-Alto Adige", "FRIULI VENEZIA GIULIA": "Friuli-Venezia Giulia", "EMILIA ROMAGNA": "Emilia-Romagna"}
_reg = lambda k: REG_IT.get(k, k.title())
_n = lambda v: f"{v:,.0f}".replace(",", " ") if abs(v) >= 10000 else f"{v:.0f}"  # house style: no separator below five digits, non-breaking space from five


def data071() -> dict:
    """Post 07.1: INPS Casellario tables (cumulo by type, sex, class and region), Istat-INPS shares 2008-2022, ESSPROS beneficiaries, NUTS2 population and employment."""
    return {"ip": pd.read_parquet(PEN.INPS), "d": PEN.load_esspros(), "e": pd.read_parquet(PEN.ESSPROS), "panel": load_panel()}


def checks071(d: dict) -> None:
    """Numbers of the text that are not in a figure: pensioners and pensions, old-age pensions per old-age pensioner (the question left open by post 07), survivors' rules and ESSPROS overlap."""
    ip = d["ip"]; y = ip[ip.year == Y071]
    nb, npr = y.loc[y.table == "benef_tipo_sesso", "count"].sum(), y.loc[y.table == "prest_tipo_sesso", "count"].sum()
    pt = y[y.table == "prest_tipo_sesso"].groupby("tipo")[["count", "amount_meur"]].sum()
    print(f"07.1 Casellario {Y071}: pensioners {nb:,.0f}, pensions {npr:,.0f}, {npr / nb:.2f} per pensioner; work-injury (indennitarie) {pt.loc['Indennitaria', 'count']:,.0f} = {pt.loc['Indennitaria', 'count'] / npr * 100:.1f}% of pensions")
    for k, tipo in (("vecchiaia", "Vecchiaia"), ("superstiti", "Superstiti")):
        s = PEN.cumulo_summary(ip, k, "sesso", year=Y071); r = s.recipients.sum()
        print(f"07.1 {k}: {pt.loc[tipo, 'count']:,.0f} pensions to {r:,.0f} people = {pt.loc[tipo, 'count'] / r:.2f} pensions of the type per recipient; in cumulo {s.in_cumulo.sum() / r * 100:.1f}%")
    for k in PEN.CUMULO_TYPES:
        s = PEN.cumulo_summary(ip, k, "sesso", year=Y071); print(f"07.1 {k} {Y071}: recipients {s.recipients.sum() / 1e6:.2f} m, in cumulo {s.in_cumulo.sum() / 1e6:.2f} m ({s.in_cumulo.sum() / s.recipients.sum() * 100:.1f}%), by sex {s.cumulo_pct.round(1).to_dict()}, recipients by sex (m) {(s.recipients / 1e6).round(2).to_dict()}")
    MIN = 603.40 * 13; c = PEN.cumulo_classes(ip, "superstiti", Y071); n = PEN.cumulo(ip, "superstiti", "importo", Y071).groupby("cum")["count"].sum()
    print(f"07.1 rules: minimum {MIN:,.2f} a year; thresholds {[round(k * MIN, 1) for k in (3, 4, 5)]} a year, {[round(k * MIN / 12, 2) for k in (3, 4, 5)]} a month; survivors in cumulo below 2000 a month {c.cumulo.iloc[:8].sum():.1f}% = {c.cumulo.iloc[:8].sum() / 100 * n[True] / 1e6:.2f} m")
    for yy in (2008, 2024):
        o = PEN.type_overlap(d["d"], yy); print(f"07.1 ESSPROS {yy}: types per pensioner {PEN.vs_others(o.types_per_pensioner)}; survivors with old age {PEN.vs_others(o.survivors_with_old_age_pct)}")
    o8, o24 = (PEN.type_overlap(d["d"], yy).types_per_pensioner.dropna() for yy in (2008, 2024)); both = o8.index.intersection(o24.index)
    for lab, idx in ((f"same {len(both)} members", both), ("without ESP and FRA (breaks 2009, 2010)", both.difference(["ESP", "FRA"]))):
        print(f"07.1 ESSPROS types per pensioner, {lab}: median of the others {o8[idx].drop(ITALY).median():.3f} (2008) -> {o24[idx].drop(ITALY).median():.3f} (2024); Italy {o8[ITALY]:.3f} -> {o24[ITALY]:.3f}; missing in 2024 {sorted(set(o8.index) - set(o24.index))}")
    for sex in ("F", "M"):
        print(f"07.1 ESSPROS 2024 {sex}: {PEN.vs_others(PEN.type_overlap(d['d'], 2024, sex).types_per_pensioner)}")
    print("07.1 ESSPROS 2024 top:", PEN.type_overlap(d["d"], 2024).types_per_pensioner.sort_values(ascending=False).round(3).head(7).to_dict())
    f = PEN.old_age_factors(d["d"], d["panel"], 2024); per_old = pt.loc["Vecchiaia", "count"] / PEN.cumulo_summary(ip, "vecchiaia", "sesso", year=Y071).recipients.sum(); pp = PEN.per_person_vs_per_type(d["d"], d["panel"], 2024)
    print(f"07.1 post 07 question: old-age spending per pensioner {PEN.vs_others(f.per_benef_pct_gdppc)}; without extra old-age pensions (upper bound) {f.loc['ITA', 'per_benef_pct_gdppc'] / per_old:.1f}")
    print("07.1 old age + survivors 2024:", {c: PEN.vs_others(pp[c]) for c in pp.columns}, "| per type top:", pp.per_type_pct_gdppc.sort_values(ascending=False).round(1).head(4).to_dict(),
          f"| Italy/median per person {pp.loc['ITA', 'per_person_pct_gdppc'] / pp.per_person_pct_gdppc.drop('ITA').median():.2f}, per type {pp.loc['ITA', 'per_type_pct_gdppc'] / pp.per_type_pct_gdppc.drop('ITA').median():.2f}")


def fig071_series(d: dict) -> None:
    """Share of pensioners with two or more pensions, 2008-2022 (Istat-INPS reports, years with the figure in the text)."""
    h = PEN.cumulo_series().dropna(subset=["one_pct"]); two = 100 - h.one_pct
    print("07.1 two or more pensions, %:", two.round(1).to_dict())
    fig, ax = plt.subplots(figsize=(5.4, 3.3)); ax.plot(two.index, two, color=ITALY_C, lw=2.6, marker="o", ms=6)
    for yr in (two.index.min(), two.index.max()):
        ax.annotate(f"{_r1(two[yr])}%", (yr, two[yr]), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=12, fontweight="bold", color=ITALY_C)
    ax.set(ylim=(0, 45), xlim=(2007, 2023), ylabel="% dei pensionati"); ax.set_xticks([2008, 2012, 2016, 2020])
    ax.set_title("Pensionati con più di una pensione", fontsize=12.5); fig.tight_layout(); save(fig, "07_1_serie")


LAB071 = {"vecchiaia": "Vecchiaia\n(anche anticipata)", "superstiti": "Reversibilità", "invalidita": "Invalidità", "assistenza": "Assistenza"}


def fig071_types(d: dict) -> None:
    """Share of the recipients of each type who also receive another type, women and men, Y071."""
    rows = {k: PEN.cumulo_summary(d["ip"], k, "sesso", year=Y071).cumulo_pct for k in PEN.CUMULO_TYPES}
    print("07.1 types, % in cumulo by sex:", {k: v.round(1).to_dict() for k, v in rows.items()})
    fig, ax = plt.subplots(figsize=(5.4, 4.2)); yy = np.arange(len(rows))[::-1]
    for y_, (k, v) in zip(yy, rows.items(), strict=True):
        for dy, sex, col in ((0.19, "Femmine", ITALY_C), (-0.19, "Maschi", EU_C)):
            ax.barh(y_ + dy, v[sex], 0.36, color=col); ax.text(float(v[sex]) + 1.2, float(y_ + dy), f"{_r1(v[sex])}%", va="center", fontsize=11, color=col, fontweight="bold")
    ax.set_yticks(yy, [LAB071[k] for k in rows]); ax.set(xlim=(0, 100), xlabel=f"% di chi la riceve, {Y071}"); ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ITALY_C, label="donne"), Patch(color=EU_C, label="uomini")], loc="lower right", bbox_to_anchor=(1.06, -0.03), frameon=False)
    ax.set_title("Chi riceve anche un altro tipo di pensione", fontsize=12.5); fig.tight_layout(); save(fig, "07_1_tipi")


def fig071_amounts(d: dict) -> None:
    """Mean gross yearly amounts, Y071: people with only an old-age pension against people in cumulo (own old-age pension + other pensions), women and men."""
    s = PEN.cumulo_summary(d["ip"], "vecchiaia", "sesso", year=Y071); sv = PEN.cumulo_summary(d["ip"], "superstiti", "sesso", year=Y071)
    w, m, f = s.loc["Femmine"], s.loc["Maschi"], sv.loc["Femmine"]
    print(f"07.1 amounts {Y071}: women old age only {w.eur_type_only:,.0f}, cumulo {w.eur_type_cumulo:,.0f} + {w.eur_other_cumulo:,.0f} = {w.eur_type_cumulo + w.eur_other_cumulo:,.0f}; men {m.eur_type_only:,.0f}, {m.eur_type_cumulo:,.0f} + {m.eur_other_cumulo:,.0f} = {m.eur_type_cumulo + m.eur_other_cumulo:,.0f}; "
          f"women survivors only {f.eur_type_only:,.0f}, cumulo {f.eur_type_cumulo:,.0f} + {f.eur_other_cumulo:,.0f} = {f.eur_type_cumulo + f.eur_other_cumulo:,.0f}")
    bars = [("Donne, solo\nvecchiaia", w.eur_type_only, 0), ("Donne, vecchiaia\n+ altre", w.eur_type_cumulo, w.eur_other_cumulo), ("Uomini, solo\nvecchiaia", m.eur_type_only, 0), ("Uomini, vecchiaia\n+ altre", m.eur_type_cumulo, m.eur_other_cumulo)]
    fig, ax = plt.subplots(figsize=(5.4, 3.9)); yy = np.arange(len(bars))[::-1]
    for y_, (_, own, oth) in zip(yy, bars, strict=True):
        ax.barh(y_, own, 0.62, color=ITALY_C); ax.barh(y_, oth, 0.62, left=own, color=PEER_C)
        ax.text(float(own + oth) + 500, float(y_), _n(own + oth), va="center", fontsize=11.5, fontweight="bold", color=INK)
    ax.set_yticks(yy, [b[0] for b in bars]); ax.set(xlim=(0, 40000), xlabel=f"euro lordi all'anno, {Y071}"); ax.set_xticks([0, 10000, 20000, 30000, 40000], ["0", *(_n(v) for v in (10000, 20000, 30000, 40000))]); ax.grid(axis="y", visible=False)
    ax.text(600, yy[1], "vecchiaia", color="white", fontsize=11, fontweight="bold", va="center"); ax.text(bars[1][1] + 600, yy[1], "altre", color=INK, fontsize=11, fontweight="bold", va="center")
    ax.set_title("Quanto vale ogni parte", fontsize=12.5); fig.tight_layout(); save(fig, "07_1_importi")


GROUPS071 = [("meno di\n500", 2), ("500-\n999", 4), ("1000-\n1499", 6), ("1500-\n1999", 8), ("2000-\n2999", 11), ("3000\ne più", 16)]  # cumulative number of INPS classes in each group


def fig071_survivors(d: dict) -> None:
    """Survivors' pension recipients by class of total pension income a month (gross yearly / 12), only survivors' pensions against cumulo, Y071, INPS classes grouped."""
    c = PEN.cumulo_classes(d["ip"], "superstiti", Y071); cut = [0] + [g[1] for g in GROUPS071]
    g = pd.DataFrame({lab: c.iloc[a:b].sum() for (lab, _), a, b in zip(GROUPS071, cut[:-1], cut[1:], strict=True)}).T
    assert abs(g.sum() - 100).max() < 1e-6; print("07.1 survivors by group, %:", g.round(1).to_dict(), "| below 1000:", g.iloc[:2].sum().round(1).to_dict())
    fig, ax = plt.subplots(figsize=(5.4, 3.6)); xx = np.arange(len(g))
    ax.bar(xx - 0.2, g.only, 0.4, color=PEER_C); ax.bar(xx + 0.2, g.cumulo, 0.4, color=ITALY_C)
    for x_, v in zip(xx, g.only, strict=True): ax.text(x_ - 0.2, v + 0.8, f"{v:.0f}", ha="center", fontsize=10, color=INK2)
    for x_, v in zip(xx, g.cumulo, strict=True): ax.text(x_ + 0.2, v + 0.8, f"{v:.0f}", ha="center", fontsize=10, color=ITALY_C, fontweight="bold")
    ax.set_xticks(xx, [lab for lab, _ in GROUPS071], fontsize=10); ax.set(ylim=(0, 48), ylabel="% dei beneficiari", xlabel=f"reddito da pensione al mese, euro lordi, {Y071}")
    ax.text(-0.4, 44, "solo reversibilità", color=INK2, fontsize=11, fontweight="bold"); ax.text(2.6, 44, "con altre pensioni", color=ITALY_C, fontsize=11, fontweight="bold")
    ax.set_title("La reversibilità da sola è piccola", fontsize=12.5); fig.tight_layout(); save(fig, "07_1_reversibilita")


def _cumulo_regions(ip: pd.DataFrame) -> pd.DataFrame:
    v = PEN.cumulo_summary(ip, "vecchiaia", ["regione", "sesso"], cut="regione_sesso", year=Y071).cumulo_pct.unstack("sesso"); sv = PEN.cumulo_summary(ip, "superstiti", "regione", year=Y071)
    t = PEN.cumulo_summary(ip, "vecchiaia", "regione", year=Y071).cumulo_pct
    r = pd.DataFrame({"women_old": v.Femmine, "men_old": v.Maschi, "all_old": t, "survivors": sv.cumulo_pct}); r.index = r.index.map(PEN.region_key); return r[r.index.notna()]


def fig071_regions_old_age(d: dict) -> None:
    """By region, Y071: share of women, of men and of all old-age pensioners who also receive another type (three dots on a line); Mezzogiorno labels in bold (said in the caption)."""
    r = _cumulo_regions(d["ip"]).sort_values("women_old")
    print(f"07.1 regions old age: all {r.all_old.min():.1f} ({r.all_old.idxmin()}) - {r.all_old.max():.1f} ({r.all_old.idxmax()}); women {r.women_old.min():.1f} ({r.women_old.idxmin()}) - {r.women_old.max():.1f} ({r.women_old.idxmax()}); men {r.men_old.min():.1f} ({r.men_old.idxmin()}) - {r.men_old.max():.1f} ({r.men_old.idxmax()})")
    fig, ax = plt.subplots(figsize=(5.4, 6.4)); yy = np.arange(len(r))
    ax.hlines(yy, r.men_old, r.women_old, color="#c9ced6", lw=2.4, zorder=1)
    ax.scatter(r.women_old, yy, s=60, color=ITALY_C, zorder=3); ax.scatter(r.men_old, yy, s=60, color=EU_C, zorder=3); ax.scatter(r.all_old, yy, s=60, color=INK2, zorder=3)
    ax.set_yticks(yy, [_reg(k) for k in r.index], fontsize=10.5)
    for t, k in zip(ax.get_yticklabels(), r.index, strict=True): t.set_fontweight("bold" if k in PEN.SOUTH else "normal")
    ax.set(xlim=(0, 60), xlabel=f"% in cumulo con un altro tipo, {Y071}")
    for col, lab, c in (("men_old", "uomini", EU_C), ("all_old", "tutti", INK2), ("women_old", "donne", ITALY_C)):
        ax.text(r[col].iloc[-1], len(r) - 0.2, lab, color=c, fontsize=11, fontweight="bold", ha="center", va="bottom")
    ax.set_ylim(-0.7, len(r) + 0.9); ax.grid(axis="y", visible=False)
    ax.set_title("% di pensionati di vecchiaia in cumulo\ncon un altro tipo di pensione", fontsize=12.5); fig.tight_layout(); save(fig, "07_1_regioni_vecchiaia")


def fig071_regions_survivors(d: dict) -> None:
    """By region, Y071: share of survivors' pension recipients (women and men) who also receive another type; Mezzogiorno in blue, as in the pensioners-per-employed figure."""
    r = _cumulo_regions(d["ip"]).sort_values("survivors")
    print(f"07.1 regions survivors: {r.survivors.min():.1f} ({r.survivors.idxmin()}) - {r.survivors.max():.1f} ({r.survivors.idxmax()})")
    fig, ax = plt.subplots(figsize=(5.4, 6.2)); yy = np.arange(len(r))
    ax.barh(yy, r.survivors, color=[ITALY_C if k in PEN.SOUTH else PEER_C for k in r.index]); ax.set_yticks(yy, [_reg(k) for k in r.index], fontsize=10.5)
    for y_, v in zip(yy, r.survivors, strict=True): ax.text(float(v) + 0.8, float(y_), f"{_r1(v)}%", va="center", fontsize=9.5, color=INK2)
    ax.set(xlim=(0, 92), xlabel=f"% di chi riceve una reversibilità, {Y071}"); ax.grid(axis="y", visible=False)
    ax.set_title("% di pensionati con una reversibilità\nin cumulo con un altro tipo di pensione", fontsize=12.5); fig.tight_layout(); save(fig, "07_1_regioni_reversibilita")


def fig071_regions_employed(d: dict) -> None:
    """Pensioners (Casellario, residence) per employed person (LFS, NUTS2), Y071, by region; Mezzogiorno in blue."""
    R = PEN.regions(d["ip"], d["e"], Y071).sort_values("pensioners_per_employed"); it = R[["pensioners", "pop65", "employed"]].sum()
    g = R.groupby("south")[["pensioners", "pop65", "employed", "benefits"]].sum(); inc = R.assign(a=R.income_month_eur * R.pensioners).groupby("south").a.sum() / g.pensioners
    print(f"07.1 regions: per 65+ {R.pensioners_per_65.min():.2f} ({R.pensioners_per_65.idxmin()}) - {R.pensioners_per_65.max():.2f} ({R.pensioners_per_65.idxmax()}), Italy {it.pensioners / it.pop65:.2f}; per employed {R.pensioners_per_employed.min():.2f} - {R.pensioners_per_employed.max():.2f}, Italy {it.pensioners / it.employed:.2f}; "
          f"Centre-North/South per 65+ {(g.pensioners / g.pop65).round(2).tolist()}, per employed {(g.pensioners / g.employed).round(2).tolist()}, employed per 65+ {(g.employed / g.pop65).round(2).tolist()}, income a month {inc.round(0).tolist()}")
    print(f"07.1 regions: assistance {R.assistance_pct.min():.2f} ({R.assistance_pct.idxmin()}) - {R.assistance_pct.max():.2f} ({R.assistance_pct.idxmax()}); topped up {R.topped_up_pct.min():.2f} ({R.topped_up_pct.idxmin()}) - {R.topped_up_pct.max():.2f} ({R.topped_up_pct.idxmax()})")
    nxt = d["ip"][d["ip"].year == Y071 + 1]; nxt = nxt.assign(key=nxt.regione.map(PEN.region_key)).dropna(subset=["key"]); k1 = lambda t: nxt[nxt.table == t].groupby("key")["count"].sum()
    tu = (k1("integrate_minimo_regione") / k1("vigenti_serie_regione") * 100).dropna(); assert len(tu) == 20  # the text quotes the latest stock; `PEN.regions` gives the stock at 1 January of Y071
    print(f"07.1 regions: topped up, stock at 1 January {Y071 + 1} (the line above is 1 January {Y071}): {tu.min():.2f} ({tu.idxmin()}) - {tu.max():.2f} ({tu.idxmax()})")
    s = PEN.cumulo_summary(d["ip"], "vecchiaia", "regione", year=Y071); s.index = s.index.map(PEN.region_key); s = s[s.index.notna()]
    sv = PEN.cumulo_summary(d["ip"], "superstiti", "regione", year=Y071); sv.index = sv.index.map(PEN.region_key); sv = sv[sv.index.notna()]
    for lab, x in (("old age", s), ("survivors", sv)):
        gg = x.groupby(x.index.isin(PEN.SOUTH))[["in_cumulo", "recipients"]].sum(); print(f"07.1 regions {lab} in cumulo Centre-North/South:", (gg.in_cumulo / gg.recipients * 100).round(1).tolist())
    fig, ax = plt.subplots(figsize=(5.4, 6.2)); yy = np.arange(len(R))
    ax.barh(yy, R.pensioners_per_employed, color=[ITALY_C if s_ else PEER_C for s_ in R.south]); ax.set_yticks(yy, [_reg(k) for k in R.index], fontsize=10.5)
    for y_, v in zip(yy, R.pensioners_per_employed, strict=True): ax.text(float(v) + 0.012, float(y_), f"{v:.2f}", va="center", fontsize=9.5, color=INK2, bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.0}, zorder=4)
    ax.axvline(it.pensioners / it.employed, color=INK2, lw=0.9, ls=":"); ax.text(it.pensioners / it.employed + 0.01, -1.3, f"Italia {it.pensioners / it.employed:.2f}", fontsize=10, color=INK2)
    ax.set(xlim=(0, 1.08), ylim=(-1.8, len(R) - 0.4), xlabel=f"pensionati per ogni occupato, {Y071}"); ax.grid(axis="y", visible=False)
    ax.set_title("Pensionati per occupato\n(in blu il Mezzogiorno)", fontsize=12.5); fig.tight_layout(); save(fig, "07_1_regioni_occupati")


def cover071(d: dict) -> None:
    """Share/preview image 1200x630: women and men with an old-age pension who also receive another type, Y071."""
    s = PEN.cumulo_summary(d["ip"], "vecchiaia", "sesso", year=Y071); w, m = s.loc["Femmine", "cumulo_pct"], s.loc["Maschi", "cumulo_pct"]; print(f"07.1 cover: women {w:.1f}%, men {m:.1f}%")
    _cover("07_1", "Pensioni: chi ne riceve più d'una", f"Pensionati di vecchiaia che ricevono anche un altro tipo di pensione, {Y071}", [("Donne", w, ITALY_C), ("Uomini", m, EU_C)], lambda v: f"{_r1(v)}%", w)


# --- Post 07.2: pensioners by band of monthly pension income (notebook 47) --------------------------------------------------------------
Y072, Y072_0 = 2025, 2021
SEXI = {"Femmine": "donne", "Maschi": "uomini"}
BAND_IT = {"<750": "meno di\n750", "750-999": "750-\n999", "1000-1499": "1000-\n1499", "1500-1999": "1500-\n1999", "2000-2499": "2000-\n2499", "2000-2999": "2000-\n2999", "2500-2999": "2500-\n2999", "3000+": "3000\ne più"}
BAND_LEG = {"<750": "meno di 750", "750-999": "750-999", "1000-1499": "1000-1499", "1500-1999": "1500-1999", "2000-2499": "2000-2499", "2500-2999": "2500-2999", "3000+": "3000 e più"}


def data072() -> dict:
    """Post 07.2: Casellario pensioners by class of pension income (sex, area, cumulo), age and region (`inps_pensioni.parquet`); Italian HICP for real values."""
    from cifresignificative.core.deflators import italy_deflator
    panel = load_panel(); return {"ip": pd.read_parquet(PEN.INPS), "defl": italy_deflator(2020), "gdp": wide(panel, "gdp_nominal_meur", [ITALY])[ITALY], "comp": wide(panel, "ameco_comp_per_employee_ncu", [ITALY])[ITALY]}


def _benef072(ip: pd.DataFrame, year: int = Y072) -> pd.DataFrame:
    b = ip[(ip.table == "benef_importo") & (ip.year == year)]
    t = PEN.tier_table(b, "sesso", tiers=PEN.TIERS_SPLIT); t.loc["Totale"] = t.sum(); return t


def _regions072(ip: pd.DataFrame) -> pd.DataFrame:
    """Estimated share (%) of the persons of each region below 1000 and from 2500 EUR a month, by sex and both (estimate: area distribution rescaled by the regional mean)."""
    e = PEN.region_tier_estimate(ip, Y072); labs = [t[0] for t in PEN.TIERS_SPLIT]; out = {}
    for sex in ("Femmine", "Maschi", "Totale"):
        g = (e if sex == "Totale" else e.xs(sex, level="sesso", drop_level=False)).groupby("regione")[["n", *labs]].sum()
        out[sex] = pd.DataFrame({"n": g.n, "below1000": (g["<750"] + g["750-999"]) / g.n * 100, "from2500": (g["2500-2999"] + g["3000+"]) / g.n * 100, "n_below1000": g["<750"] + g["750-999"], "n_from2500": g["2500-2999"] + g["3000+"]})
    return pd.concat(out, axis=1)


def checks072(d: dict) -> None:
    """Numbers of the text: persons per band by sex, area, region (estimate), cumulo, real thresholds, ages (notebook 47 prints the same)."""
    ip, defl = d["ip"], d["defl"]; T = _benef072(ip)
    print("07.2 persons per band, millions:", (T / 1e6).round(2).to_dict("index")); print("07.2 shares %:", T.div(T.sum(axis=1), axis=0).mul(100).round(1).to_dict("index"))
    print("07.2 women share of band %:", (T.loc["Femmine"] / T.loc["Totale"] * 100).round(1).to_dict(), "| total", int(T.loc["Totale"].sum()), "women", int(T.loc["Femmine"].sum()))
    b = ip[(ip.table == "benef_importo") & (ip.year == Y072)]; A = PEN.tier_table(b.assign(sesso="Totale"), "sesso", value="amount_meur", tiers=PEN.TIERS_SPLIT).loc["Totale"]; print("07.2 share of total income %:", (A / A.sum() * 100).round(1).to_dict(), "| total bn", round(A.sum() / 1e3, 1))
    for nm, g in (("all", b), ("Femmine", b[b.sesso == "Femmine"]), ("Maschi", b[b.sesso == "Maschi"]), (str(Y072_0), ip[(ip.table == "benef_importo") & (ip.year == Y072_0)])):
        r = PEN.top_income_threshold(g); print(f"07.2 half of the income {nm}: from {r['x']:.0f}, {r['persons'] / 1e6:.2f} m = {r['persons_pct']:.1f}%; bracket {r['lo']:.0f} ({r['lo_income_pct']:.1f}% of income, {r['lo_persons_pct']:.1f}% of persons) - {r['hi']:.0f} ({r['hi_income_pct']:.1f}%, {r['hi_persons_pct']:.1f}%)")
    print(f"07.2 2021 half-income line in euro of {Y072}: {PEN.top_income_threshold(ip[(ip.table == 'benef_importo') & (ip.year == Y072_0)])['x'] * defl.loc[Y072] / defl.loc[Y072_0]:.0f}")
    s = T.loc["Totale"]; print(f"07.2 below 1000: {(s['<750'] + s['750-999']) / 1e6:.2f} m; 2500+: {(s['2500-2999'] + s['3000+']) / 1e6:.2f} m = {(s['2500-2999'] + s['3000+']) / s.sum() * 100:.1f}%; 2500+ women {(T.loc['Femmine', '2500-2999'] + T.loc['Femmine', '3000+']) / 1e6:.2f} men {(T.loc['Maschi', '2500-2999'] + T.loc['Maschi', '3000+']) / 1e6:.2f}; per rata 2500 x 12 / 13 = {2500 * 12 / 13:.0f}")
    ar = ip[(ip.table == "benef_area_importo_sesso") & (ip.year == Y072)]; Z = PEN.tier_table(ar, "zona", tiers=PEN.TIERS_SPLIT); print("07.2 areas, thousands:", (Z / 1e3).round(0).to_dict("index")); print("07.2 areas, % of area:", Z.div(Z.sum(axis=1), axis=0).mul(100).round(1).to_dict("index")); print("07.2 areas, % of band:", Z.div(Z.sum()).mul(100).round(1).to_dict("index"))
    R = _regions072(ip); print("07.2 regions (estimate) both sexes:", R["Totale"][["n", "below1000", "from2500", "n_below1000", "n_from2500"]].round(1).sort_values("below1000").to_dict("index"))
    for k in ("vecchiaia", "superstiti"):
        t = PEN.cumulo(ip, k, "importo", Y072); g = PEN.tier_table(t, "cum", tiers=PEN.TIERS_SPLIT); print(f"07.2 cumulo {k} millions, only/cumulo:", (g / 1e6).round(2).to_dict("index"), "| cumulo %:", (g.loc[True] / g.sum() * 100).round(1).to_dict())
    A_ = PEN.mean_income(ip, "benef_eta", ["eta", "sesso"], year=Y072); a = A_.mean_month.unstack("sesso"); n = A_.pensioners.unstack("sesso")
    print("07.2 age ratio women/men:", (a.Femmine / a.Maschi).round(3).iloc[11:].to_dict(), "| women 85+ share:", round(n.loc[["85 - 89", "90 - 94", "95 ed oltre"], "Femmine"].sum() / n.loc[["85 - 89", "90 - 94", "95 ed oltre"]].sum().sum() * 100, 1))
    print("07.2 HICP % a year:", (defl.pct_change() * 100).loc[Y072_0:Y072].round(1).to_dict(), "| 2021-2025:", round((defl.loc[Y072] / defl.loc[Y072_0] - 1) * 100, 1))
    for lo21, lo25 in PEN.REAL_PAIRS:
        for sx in (None, "Femmine", "Maschi"):
            g = ip[ip.table == "benef_importo"]; g = g if sx is None else g[g.sesso == sx]; lo = g.imp.map(PEN.amount_lower_bound); n21, n25 = g[g.year == Y072_0]["count"].sum(), g[g.year == Y072]["count"].sum()
            a21, a25 = g[(g.year == Y072_0) & (lo >= lo21)]["count"].sum(), g[(g.year == Y072) & (lo >= lo25)]["count"].sum()
            print(f"07.2 real {sx}: {Y072_0} >= {lo21} ({lo21 * defl.loc[Y072] / defl.loc[Y072_0]:.0f} of {Y072}) {a21 / 1e6:.2f} m {a21 / n21 * 100:.1f}% -> {Y072} >= {lo25} {a25 / 1e6:.2f} m {a25 / n25 * 100:.1f}%")
    Tn = PEN.tier_table(ip[ip.table == "benef_importo"].assign(sesso="Totale"), ["year"], tiers=PEN.TIERS_SPLIT); print("07.2 nominal persons per band, millions, by year:", (Tn / 1e6).round(2).to_dict("index"))


def fig072_classes(d: dict) -> None:
    """Millions of pensioners per band of pension income a month (gross yearly / 12), women and men, Y072."""
    T = _benef072(d["ip"]).drop(index="Totale") / 1e6
    fig, ax = plt.subplots(figsize=(5.4, 3.8)); xx = np.arange(len(T.columns))
    for dx, s, col in ((-0.2, "Femmine", ITALY_C), (0.2, "Maschi", EU_C)):
        ax.bar(xx + dx, T.loc[s], 0.4, color=col)
        for x_, v in zip(xx, T.loc[s], strict=True): ax.text(float(x_ + dx), float(v) + 0.04, _r1(v), ha="center", fontsize=8.5, color=col, fontweight="bold")
    ax.set_xticks(xx, [BAND_IT[c] for c in T.columns], fontsize=8.5); ax.set(ylim=(0, 2.35), ylabel="milioni di pensionati", xlabel=f"reddito da pensione al mese, euro lordi, {Y072}")
    ax.text(-0.45, 2.2, "donne", color=ITALY_C, fontsize=11, fontweight="bold"); ax.text(0.55, 2.2, "uomini", color=EU_C, fontsize=11, fontweight="bold")
    ax.axvline(4.5, color=INK2, lw=1, ls=":"); ax.text(4.58, 2.2, "da qui in su\nquasi metà\ndel reddito", fontsize=8.5, color=INK2, va="top", linespacing=1.1)
    ax.set_title("Quanti pensionati per fascia di reddito", fontsize=12.5); fig.tight_layout(); save(fig, "07_2_classi")


def _top_curve072(ip: pd.DataFrame, year: int = Y072) -> pd.DataFrame:
    """Cumulative share of pensioners and of pension income from the top class down, at each INPS class boundary (exact points), `year`."""
    c = ip[(ip.table == "benef_importo") & (ip.year == year)].groupby("imp")[["count", "amount_meur"]].sum().reindex(PEN.AMOUNT_ORDER)
    top = c[::-1].cumsum()[::-1] / c.sum() * 100; top.index = [PEN.amount_lower_bound(i) for i in top.index]; return top.rename(columns={"count": "persons_pct", "amount_meur": "income_pct"})


def flow_groups072(ip: pd.DataFrame, sex: str | None = None, year: int = Y072) -> tuple[pd.DataFrame, float]:
    """Three groups of pensioners (below 1000 EUR a month, from 1000 to the half-income line, from the line up) with their share (%) of persons and of pension income, and the line (EUR a month, an estimate inside one INPS class)."""
    b = ip[(ip.table == "benef_importo") & (ip.year == year)]; b = b if sex is None else b[b.sesso == sex]; r = PEN.top_income_threshold(b); low = b[b.imp.map(PEN.amount_lower_bound) < 1000]
    lp, li = low["count"].sum() / b["count"].sum() * 100, low.amount_meur.sum() / b.amount_meur.sum() * 100
    return pd.DataFrame({"persons": [lp, 100 - lp - r["persons_pct"], r["persons_pct"]], "income": [li, 50 - li, 50.0]}, index=["low", "mid", "top"]), r["x"]


def round100(v: pd.Series) -> pd.Series:
    """Whole numbers that add up to 100 (largest remainder), for shares shown as "out of 100"."""
    f = pd.Series(np.floor(v.to_numpy()).astype(int), index=v.index); up = (v - f).nlargest(100 - int(f.sum())).index; f[up] += 1; return f


def _flow072(ax: Axes, g: pd.DataFrame, line: float, cols: list[str], who: str) -> None:
    """Two stacked columns, 100 pensioners (left) and 100 euro of pension income (right), joined by one ribbon per group of `g`; heights are to scale."""
    lab = {"low": "meno di 1000 euro", "mid": f"da 1000 a circa {round(line, -1):.0f} euro", "top": f"circa {round(line, -1):.0f} euro o più"}; w, gap, t = 0.15, 2.5, np.linspace(0, 1, 60); e = 3 * t**2 - 2 * t**3; l0 = r0 = 0.0; shown = g.apply(round100)
    for k, col in zip(g.index, cols, strict=True):
        p, i = float(g.loc[k, "persons"]), float(g.loc[k, "income"]); ink = INK if k == "low" else "white"
        for x_, y_, v, n in ((0.0, l0, p, shown.loc[k, "persons"]), (1 - w, r0, i, shown.loc[k, "income"])):
            ax.bar(x_, v, w, bottom=y_, align="edge", color=col); ax.text(x_ + w / 2, y_ + v / 2, f"{n}", ha="center", va="center", fontsize=13, fontweight="bold", color=ink)
        lo = l0 + (r0 - l0) * e; ax.fill_between(w + t * (1 - 2 * w), lo, lo + p + (i - p) * e, color=col, alpha=0.3, lw=0)
        ax.text(0.5, (l0 + r0) / 2 + (p + i) / 4, lab[k], ha="center", va="center", fontsize=10.5, color=INK, fontweight="bold" if k == "top" else "normal"); l0 += p + gap; r0 += i + gap
    ax.text(0, l0 + 1, f"su 100 {who}", fontsize=11, color=INK2, va="bottom"); ax.text(1, l0 + 1, "su 100 euro di pensioni", fontsize=11, color=INK2, va="bottom", ha="right")
    ax.set(xlim=(0, 1), ylim=(0, l0 + 9)); ax.axis("off")


def fig072_concentration(d: dict) -> None:
    """Who receives the pension income: flow from 100 pensioners to 100 euro in three groups, Y072 (the 50% line is an estimate inside 2250-2499). Prints the exact cumulative shares of the notes."""
    T = _top_curve072(d["ip"]); print("07.2 concentration, top persons % -> income %:", {k: (round(float(v.persons_pct), 1), round(float(v.income_pct), 1)) for k, v in T.iterrows()})
    g, line = flow_groups072(d["ip"]); print("07.2 flow all:", round(line), g.round(1).to_dict("index"))
    fig, ax = plt.subplots(figsize=(5.4, 4.4)); _flow072(ax, g, line, ["#b3d3e8", "#4a90c4", "#0b3d7a"], "pensionati"); ax.set_title("Un pensionato su quattro riceve\nmetà del reddito da pensione", fontsize=12.5); fig.tight_layout(); save(fig, "07_2_concentrazione")


def fig072_concentration_sex(d: dict) -> None:
    """The flow of `fig072_concentration` for women and for men, each with its own half-income line, Y072."""
    fig, axs = plt.subplots(2, 1, figsize=(5.4, 7.6))
    for ax, sex, who, cols in ((axs[0], "Femmine", "pensionate", ["#c3daf5", "#6ba3e4", "#1a56a8"]), (axs[1], "Maschi", "pensionati uomini", ["#f9d2c1", "#ee8a62", "#b8431a"])):
        g, line = flow_groups072(d["ip"], sex); print(f"07.2 flow {sex}:", round(line), g.round(1).to_dict("index")); _flow072(ax, g, line, cols, who)
        ax.set_title({"Femmine": "Donne", "Maschi": "Uomini"}[sex], fontsize=12.5, color=ITALY_C if sex == "Femmine" else EU_C)
    fig.tight_layout(h_pad=1.5); save(fig, "07_2_concentrazione_sesso")


WAGES_C = "#2f9e8f"  # wages, in every figure of post 07.3


def fig073_cost(d: dict) -> None:
    """Cost of each January indexation 2022-2026 (EUR billion a year, gross): the top quarter (at or above the half-income line) and the rest; the hatched part is what the cuts of 2023-2024 took from the top quarter against the ordinary rule by slices."""
    IC = PEN.indexation_costs(d["ip"]); yrs = list(PEN.INDEX_RULES); tot = np.array([IC.loc[(t, "Totale"), "actual"] for t in yrs]) / 1e3; top = np.array([IC.loc[(t, "Top quarto"), "actual"] for t in yrs]) / 1e3
    ghost = np.array([IC.loc[(t, "Top quarto"), "normal"] - IC.loc[(t, "Top quarto"), "actual"] for t in yrs]) / 1e3; rest = tot - top; gdp = [d["gdp"].loc[min(t, Y072)] / 1e3 for t in yrs]
    print("07.3 indexation cost bn:", dict(zip(yrs, tot.round(2), strict=True)), "top:", top.round(2).tolist(), "cut against the ordinary rule:", ghost.round(2).tolist(), "% GDP:", (tot / np.array(gdp) * 100).round(2).tolist(), "| totals", round(tot.sum(), 1), round(top.sum(), 1))
    ghost = np.where(ghost > 0.01, ghost, np.nan); fig, ax = plt.subplots(figsize=(5.4, 4.0)); xx = np.arange(len(yrs)); ax.bar(xx, rest, 0.6, color="#4a90c4"); ax.bar(xx, top, 0.6, bottom=rest, color=EU_C)
    ax.bar(xx, ghost, 0.6, bottom=tot, fill=False, edgecolor=EU_C, hatch="////", lw=0.8)
    for x_, tt, tp, g_, gd in zip(xx, tot, top, ghost, gdp, strict=True):
        ax.text(float(x_), float(tt + np.nan_to_num(g_)) + 0.5, f"{tt:.1f}" + (f"\n(+{g_:.1f})" if g_ > 1 else ""), ha="center", va="bottom", fontsize=10, fontweight="bold", color=INK, linespacing=1.0); ax.text(float(x_), float(tt - tp) + float(tp) / 2, f"{tp / tt * 100:.0f}%", ha="center", va="center", fontsize=9, color="white", fontweight="bold")
        ax.text(float(x_), -2.0, f"{tt / gd * 100:.1f}% PIL", ha="center", fontsize=11, color=INK2)
    ax.set_xticks(xx, [f"gen. {t}" for t in yrs], fontsize=9.5); ax.tick_params(axis="x", pad=14); ax.set(ylim=(0, 32), ylabel="miliardi di euro lordi all'anno")
    ax.text(2.05, 29.8, "quarto più alto", color=EU_C, fontsize=11, fontweight="bold"); ax.text(2.05, 27.7, "altri tre quarti", color="#4a90c4", fontsize=11, fontweight="bold"); ax.text(2.05, 26.0, "tratteggio: tolto dai\ntagli del 2023-24", fontsize=11, color=EU_C, va="top")
    ax.set_title("Quanto è costato l'adeguamento ogni anno", fontsize=12.5); fig.tight_layout(); save(fig, "07_3_adeguamento")


def fig073_path(d: dict) -> None:
    """Growth of a pension from December 2021 to the instalment after the January 2025 indexation, by its amount in December 2021 (post's measure), against prices, compensation per employee and nominal GDP 2021-2025; dots with the value at five amounts."""
    x0 = np.arange(500, 6001, 1.0); y = x0 * 12 / 13
    for t in (2022, 2023, 2024, 2025): y = PEN.indexed_rata(y, PEN.INDEX_RULES[t])
    l21 = PEN.top_income_threshold(d["ip"][(d["ip"].table == "benef_importo") & (d["ip"].year == Y072_0)])["x"]; g = (y / (x0 * 12 / 13) - 1) * 100; hicp = (d["defl"].loc[Y072] / d["defl"].loc[Y072_0] - 1) * 100; wage = (d["comp"].loc[Y072] / d["comp"].loc[Y072_0] - 1) * 100; full = (np.prod([1 + PEN.INDEX_RULES[t]["rate"] / 100 for t in (2022, 2023, 2024, 2025)]) - 1) * 100
    print(f"07.3 path: 500-2200 {g[0]:.1f}, 2500 {np.interp(2500, x0, g):.1f}, 3000 {np.interp(3000, x0, g):.1f}, 5000 {np.interp(5000, x0, g):.1f}, 6000 {g[-1]:.1f}; prices {hicp:.1f}, comp per employee {wage:.1f}, full {full:.1f}")
    gdp = (d["gdp"].loc[Y072] / d["gdp"].loc[Y072_0] - 1) * 100; print(f"07.3 path: whole indexation up to {x0[g >= g[0] - 0.01].max():.0f} EUR; nominal GDP {gdp:.1f}")
    fig, ax = plt.subplots(figsize=(5.4, 4.1)); ax.axhline(gdp, color=INK2, lw=1.2, ls=":"); ax.text(5990, gdp + 0.35, f"PIL nominale, totale +{gdp:.1f}%", ha="right", fontsize=11, color=INK2); ax.plot(x0, g, color=ITALY_C, lw=2.8); ax.axhline(hicp, color=INK2, lw=1, ls="--"); ax.axhline(wage, color=WAGES_C, lw=1.4, ls="--")
    ax.text(5990, hicp + 0.35, f"prezzi +{hicp:.1f}%", ha="right", fontsize=11, color=INK2); ax.text(5990, wage + 0.35, f"compenso per\ndipendente +{wage:.1f}%", ha="right", va="bottom", fontsize=11, color=WAGES_C, linespacing=1.05)
    for x_, up in ((1500, False), (2500, True), (3000, False), (4000, False), (5000, False)):
        y_ = float(np.interp(x_, x0, g)); ax.plot([x_, x_], [0, y_], color=ITALY_C, lw=1.1, ls=(0, (3, 3)), zorder=1); ax.scatter(x_, y_, s=75, color=ITALY_C, zorder=4); ax.text(x_ + (190 if up else 0), y_ + (0.75 if up else -0.8), f"+{y_:.1f}%", ha="center", va="bottom" if up else "top", fontsize=10.5, color=ITALY_C, fontweight="bold", bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 0.8}, zorder=3)
    ax.axvline(l21, color=EU_C, lw=1.3, ls=":")
    ax.text(l21 + 70, 26.6, "50% reddito di pensione", fontsize=11, color=EU_C, ha="left", va="center")
    ax.set(xlim=(500, 6000), ylim=(0, 28.5), yticks=[0, 5, 10, 15, 20, 25], xlabel="pensione al mese a dicembre 2021, euro lordi", ylabel="crescita fino a gen. 2025, %"); ax.set_xticks([1500, 2500, 3000, 4000, 5000]); ax.tick_params(axis="x", labelcolor=ITALY_C, labelsize=10); ax.grid(axis="x", visible=False); ax.set_title("Quanto è cresciuta una pensione, 2021-2025", fontsize=12.5); fig.tight_layout(); save(fig, "07_3_percorso")


def fig073_wages(d: dict) -> None:
    """Growth by amount in 2021: a pension of that amount to January 2024 and the income of employees at the same position of the distribution in 2021 and 2024 (MEF returns, notebook 47)."""
    from cifresignificative.studies.italy_productivity.analysis import irpef
    lv = np.array([1000, 1500, 2000, 2500, 3000, 4000]); y = lv * 12 / 13
    for t in (2022, 2023, 2024): y = PEN.indexed_rata(y, PEN.INDEX_RULES[t])
    pens = (y / (lv * 12 / 13) - 1) * 100; emp = irpef.growth_at_levels(pd.read_parquet(PROCESSED / "mef_irpef.parquet"), "DIP", (lv * 12).tolist(), 2021, 2024).to_numpy()
    print("07.3 pensions and employees 2021-2024:", dict(zip(lv.tolist(), zip(pens.round(1).tolist(), emp.round(1).tolist(), strict=True), strict=True)))
    fig, ax = plt.subplots(figsize=(5.4, 3.9)); xx = np.arange(len(lv))
    for v, dx, col in ((pens, -0.21, ITALY_C), (emp, 0.21, WAGES_C)):
        ax.bar(xx + dx, v, 0.4, color=col)
        for x_, val in zip(xx, v, strict=True): ax.text(float(x_) + dx, float(val) + 0.3, f"{val:.1f}", ha="center", va="bottom", fontsize=9, color=col)
    ax.text(5.42, 21.3, "pensioni", color=ITALY_C, fontsize=11.5, fontweight="bold", ha="right"); ax.text(5.42, 19.6, "redditi dei dipendenti", color=WAGES_C, fontsize=11.5, fontweight="bold", ha="right")
    ax.set_xticks(xx, [str(v) for v in lv]); ax.grid(axis="x", visible=False); ax.set(ylim=(0, 23.5), xlabel="importo al mese nel 2021, euro lordi", ylabel="crescita 2021-2024, %"); ax.set_title("Pensioni e stipendi, a parità di importo", fontsize=12.5); fig.tight_layout(); save(fig, "07_3_stipendi")


def fig072_areas(d: dict) -> None:
    """Share of each area's pensioners in each band (stacked, Y072), the total of the residents in Italy and those abroad; total in millions at the end of the bar; orange outline on the largest band (all those equal to it once rounded)."""
    ar = d["ip"][(d["ip"].table == "benef_area_importo_sesso") & (d["ip"].year == Y072)]
    Z = PEN.tier_table(ar, "zona", tiers=PEN.TIERS_SPLIT); Z.loc["Italia"] = Z.drop(index="Estero").sum(); order = ["Nord ovest", "Nord est", "Centro", "Sud", "Isole", "Italia", "Estero"]; Z = Z.loc[order]; sh = Z.div(Z.sum(axis=1), axis=0) * 100
    lab = {"Nord ovest": "Nord-ovest", "Nord est": "Nord-est", "Centro": "Centro", "Sud": "Sud", "Isole": "Isole", "Italia": "Italia", "Estero": "Estero"}
    cols = plt.cm.Blues(np.linspace(0.18, 0.95, len(sh.columns))); fig, ax = plt.subplots(figsize=(5.4, 4.5)); yy = np.arange(len(sh))[::-1]
    for y_, z in zip(yy, sh.index, strict=True):
        left = 0.0
        for c, col in zip(sh.columns, cols, strict=True):
            v = sh.loc[z, c]; ax.barh(y_, v, left=left, height=0.62, color=col, edgecolor=SURFACE, lw=0.8)
            if round(v) == round(sh.loc[z].max()): ax.barh(y_, v - 0.6, left=left + 0.3, height=0.62, fill=False, edgecolor=EU_C, lw=2.2, zorder=4)
            if v >= 6: ax.text(left + v / 2, float(y_), f"{v:.0f}%", ha="center", va="center", fontsize=8.5, color="white" if list(sh.columns).index(c) >= 3 else INK, fontweight="bold")
            left += v
        ax.text(101.5, float(y_), f"{Z.loc[z].sum() / 1e6:.1f} mln", va="center", fontsize=9.5, color=INK2)
    ax.set_yticks(yy, [lab[z] for z in sh.index], fontsize=10.5); ax.set(xlim=(0, 118), xlabel="% dei pensionati dell'area"); ax.set_xticks([0, 25, 50, 75, 100]); ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=BAND_LEG[b]) for b, c in zip(sh.columns, cols, strict=True)], loc="upper center", bbox_to_anchor=(0.48, 1.16), ncol=4, fontsize=8, frameon=False, columnspacing=1.0, handlelength=1.1)
    fig.tight_layout(); save(fig, "07_2_aree")


def fig072_cumulo(d: dict) -> None:
    """Share (%) of recipients of old-age or survivors' pensions who also get another type (cumulo), by band of total pension income, Y072."""
    fig, ax = plt.subplots(figsize=(5.4, 3.7)); xx = np.arange(len(PEN.TIERS_SPLIT))
    for dx, k, col, tcol, lab in ((-0.2, "vecchiaia", PEER_C, INK2, "tra chi riceve la vecchiaia"), (0.2, "superstiti", "#0b3d7a", "#0b3d7a", "tra chi riceve la reversibilità")):
        g = PEN.tier_table(PEN.cumulo(d["ip"], k, "importo", Y072), "cum", tiers=PEN.TIERS_SPLIT); v = g.loc[True] / g.sum() * 100
        ax.bar(xx + dx, v, 0.4, color=col, label=lab)
        for x_, y_ in zip(xx, v, strict=True): ax.text(float(x_ + dx), float(y_) + 1.5, f"{y_:.0f}", ha="center", fontsize=9, color=tcol, fontweight="bold")
    ax.set_xticks(xx, [BAND_IT[t[0]] for t in PEN.TIERS_SPLIT], fontsize=9); ax.set(ylim=(0, 118), ylabel="% che riceve anche un altro tipo", xlabel=f"reddito da pensione totale al mese, euro lordi, {Y072}"); ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(loc="upper left", fontsize=9, frameon=False); ax.set_title("Quanti sommano un altro tipo di pensione", fontsize=12.5); fig.tight_layout(); save(fig, "07_2_cumulo")


def fig072_age(d: dict) -> None:
    """Mean pension income a month by age band from 55, women and men, Y072 (INPS publishes no classes by age)."""
    a = PEN.mean_income(d["ip"], "benef_eta", ["eta", "sesso"], year=Y072).mean_month.unstack("sesso").iloc[11:]
    fig, ax = plt.subplots(figsize=(5.4, 3.6)); xx = np.arange(len(a))
    for s, col in (("Femmine", ITALY_C), ("Maschi", EU_C)):
        ax.plot(xx, a[s], color=col, lw=2.6, marker="o", ms=5); ax.text(xx[-1] + 0.25, a[s].iloc[-1], SEXI[s], color=col, fontsize=11, fontweight="bold", va="center")
    ax.set_xticks(xx, [c.replace(" ed oltre", "+").replace(" - ", "-") for c in a.index], rotation=45, fontsize=10)
    ax.set(ylim=(0, 2800), xlim=(-0.4, len(a) + 0.9), ylabel="euro lordi al mese", xlabel=f"età, {Y072}")
    ax.set_title("Il divario si apre con la pensione e resta", fontsize=12.5); fig.tight_layout(); save(fig, "07_2_eta")


def fig072_regions(d: dict) -> None:
    """ESTIMATED share of pensioners below 1000 and from 2500 EUR a month by region (both sexes), Y072; Mezzogiorno labels in bold (said in the caption)."""
    R = _regions072(d["ip"])["Totale"].sort_values("below1000", ascending=False)
    fig, axs = plt.subplots(1, 2, figsize=(5.4, 6.4), sharey=True, gridspec_kw={"wspace": 0.08}); yy = np.arange(len(R))
    for ax, col, c, ttl in ((axs[0], "below1000", "#5b6b7a", "meno di 1000 euro"), (axs[1], "from2500", "#5b6b7a", "2500 euro e più")):
        ax.barh(yy, R[col], color=c, height=0.66); ax.set_title(ttl, fontsize=10.5, loc="center"); ax.grid(axis="y", visible=False); ax.set_xlim(0, 45 if col == "below1000" else 40)
        for y_, v in zip(yy, R[col], strict=True): ax.text(float(v) + 0.8, float(y_), f"{v:.0f}", va="center", fontsize=9, color=c, fontweight="bold")
        ax.set_xlabel("% dei pensionati (stima)", fontsize=9)
    axs[0].set_yticks(yy, [_reg(k) for k in R.index], fontsize=10)
    for t, k in zip(axs[0].get_yticklabels(), R.index, strict=True): t.set_fontweight("bold" if k in PEN.SOUTH else "normal")
    axs[0].invert_yaxis(); fig.tight_layout(); save(fig, "07_2_regioni")


def fig072_real(d: dict) -> None:
    """Share of pensioners at or above a threshold in Y072_0 and the closest INPS class boundary in euro of Y072 (HICP), all pensioners."""
    b = d["ip"][d["ip"].table == "benef_importo"]; fig, ax = plt.subplots(figsize=(5.4, 3.7)); xx = np.arange(len(PEN.REAL_PAIRS))
    sh = {y: [b[(b.year == y) & (b.imp.map(PEN.amount_lower_bound) >= (lo21 if y == Y072_0 else lo25))]["count"].sum() / b[b.year == y]["count"].sum() * 100 for lo21, lo25 in PEN.REAL_PAIRS] for y in (Y072_0, Y072)}
    for dx, y, col in ((-0.2, Y072_0, PEER_C), (0.2, Y072, ITALY_C)):
        ax.bar(xx + dx, sh[y], 0.4, color=col); [ax.text(float(x_ + dx), float(v) + 1, _r1(v), ha="center", fontsize=10, color=INK if y == Y072_0 else col, fontweight="bold") for x_, v in zip(xx, sh[y], strict=True)]
    ax.set_xticks(xx, [f"{lo25} euro\n(= {lo21} nel {Y072_0})" for lo21, lo25 in PEN.REAL_PAIRS], fontsize=9.5)
    ax.text(-0.45, 66, str(Y072_0), color=INK2, fontsize=11, fontweight="bold"); ax.text(0.15, 66, str(Y072), color=ITALY_C, fontsize=11, fontweight="bold")
    ax.set(ylim=(0, 71), ylabel="% dei pensionati", xlabel=f"almeno questo reddito da pensione al mese, euro del {Y072}"); ax.set_title("Quanti hanno almeno\nla stessa cifra, tolta l'inflazione", fontsize=12.5); fig.tight_layout(); save(fig, "07_2_reale")


def cover072(d: dict) -> None:
    """Sharing cover (1200x630, all inside x 360-840 px): pension income split in two equal halves, above one pensioner (orange) and the other three (blue); the share of the top group is 26.3%, drawn as one in four."""
    from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
    b = d["ip"][(d["ip"].table == "benef_importo") & (d["ip"].year == Y072)]; tot = b.amount_meur.sum() / 1e3; r = PEN.top_income_threshold(b); print(f"07.2 cover: total {tot:.1f} bn, half {tot / 2:.1f}, from {r['x']:.0f} EUR, {r['persons_pct']:.1f}% of persons")
    bg, grey = "#14191f", "#9aa3b2"; fig = plt.figure(figsize=(12, 6.3), facecolor=bg); ax = fig.add_axes((0, 0, 1, 1)); ax.set(xlim=(0, 1200), ylim=(630, 0)); ax.axis("off")
    ax.text(600, 66, "Metà delle pensioni va\na uno su quattro", color="white", fontsize=26, fontweight="bold", ha="center", va="center", linespacing=1.15); ax.text(600, 144, f"Miliardi di euro lordi all'anno, {Y072}", color=grey, fontsize=16, ha="center", va="center")
    for x, c in ((360, EU_C), (602, ITALY_C)): ax.add_patch(Rectangle((x, 166), 238, 76, color=c, lw=0)); ax.text(x + 119, 204, f"{tot / 2:.0f} mld", color="white", fontsize=32, fontweight="bold", ha="center", va="center_baseline")
    for k in range(4):
        x, c = 420 + k * 120, EU_C if k == 0 else ITALY_C; ax.add_patch(Circle((x, 310), 33, color=c, lw=0)); ax.add_patch(FancyBboxPatch((x - 27, 377), 54, 105, boxstyle="round,pad=18,rounding_size=30", color=c, lw=0))
    ax.text(375, 541, f"{round(r['x'], -1):.0f}+ euro/mese", color=EU_C, fontsize=28, fontweight="bold", ha="left", va="center"); ax.text(600, 604, "Cifre significative", color=grey, fontsize=12, ha="center", va="center"); fig.canvas.draw()
    for t in ax.texts:
        e = t.get_window_extent().transformed(ax.transData.inverted()); assert e.x0 >= 352 and e.x1 <= 848, f"cover text outside the safe zone: {t.get_text()}"
    fig.savefig(OUT / "07_2_copertina.png", dpi=100, facecolor=bg); plt.close(fig)


# --- Post 07.3: the indexation, its cost and the lowest-of-three rule (notebooks 47 and 48) ----------------------------------------------
def data073() -> dict:
    """Data of post 07.2 plus the three factors: HICP inflation, compensation per employee (AMECO) and real GDP growth, %."""
    panel = load_panel(); one = lambda ind: wide(panel, ind, [ITALY])[ITALY]
    f = PEN.indexation_factors(one("hicp_inflation"), one("ameco_comp_per_employee_ncu").pct_change() * 100, one("gdp_growth"))
    w = f.wages; return {**data072(), "factors": f, "anchors": pd.DataFrame({t: PEN.anchor_rates(r["rate"], w.loc[t - 1], f.gdp.loc[t - 1]) for t, r in PEN.INDEX_RULES.items()}).T}


def fig073_factors(d: dict) -> None:
    """Yearly growth of prices, compensation per employee and real GDP, 2006-Y072."""
    f = d["factors"]; print("07.3 factors: lowest", f.binding.value_counts().to_dict(), "| January rates", d["anchors"].round(2).to_dict("index"))
    fig, ax = plt.subplots(figsize=(5.4, 4.3)); ax.axhline(0, color=INK2, lw=0.9)
    for c, col in (("prices", INK), ("wages", WAGES_C), ("gdp", ITALY_C)): ax.plot(f.index, f[c], color=col, lw=2.4, zorder=3)
    for tx, x_, y_, col in (("prezzi", 2022.3, 8.9, INK), ("PIL reale", 2016.4, 8.3, ITALY_C), ("salari", 2016.9, -4.4, WAGES_C)): ax.text(x_, y_, tx, color=col, fontsize=11.5, fontweight="bold")
    ax.set(xlim=(2005.4, 2026.2), ylim=(-10, 10.5), ylabel="variazione sull'anno prima, %", xticks=[2006, 2010, 2015, 2020, 2025]); ax.set_title("Prezzi, salari e PIL, anno per anno", fontsize=12.5); fig.tight_layout(); save(fig, "07_3_fattori")


ANCHORS073 = {  # anchor: (table header, legend text, colour); the lowest of three at 2000 EUR is the "Regola del più basso": disclosed in the notes of the post
    "lowest": ("il più\nbasso", "il più basso tra prezzi, salari e PIL reale", EU_C), "half": ("1/2 prezzi\n1/2 PIL", "1/2 prezzi e 1/2 PIL reale (Grecia)", ITALY_C),
    "wages": ("solo\nsalari", "solo salari", WAGES_C), "highest": ("il più\nalto", "il più alto tra prezzi, salari e 2.5% (Regno Unito)", "#8a5a9e")}


RULE27_C = "#8c6d1f"  # the bands of the 2027 budget bill applied to every January


def fig073_compare(d: dict) -> None:
    """Sum of the five January indexations 2022-2026 (EUR billion a year, gross) by anchor above the threshold (wages, half prices and half GDP, the lowest of three, the highest of prices, wages and 2.5%) and threshold, against full prices and the rules applied."""
    full = PEN.protected_costs(d["ip"], d["anchors"].prices.to_dict(), 2000).total.sum(); act = PEN.indexation_costs(d["ip"]).xs("Totale", level="row").actual.sum() / 1e3
    anchors = {k: ANCHORS073[k][1:] for k in ("wages", "half", "lowest", "highest")}
    v = {th: {k: float(PEN.protected_costs(d["ip"], d["anchors"][k].to_dict(), th).total.sum()) for k in anchors} for th in (1000, 2000, 3000)}; print(f"07.3 compare bn: full prices {full:.1f}, applied {act:.1f},", {th: {k: round(x, 1) for k, x in r.items()} for th, r in v.items()})
    r27 = PEN.indexation_costs(d["ip"], PEN.RULE_2027_EVERY_YEAR).xs("Totale", level="row").actual.sum() / 1e3; print(f"07.3 compare bn: bands of the 2027 bill in every January {r27:.1f}")
    fig, ax = plt.subplots(figsize=(5.4, 4.9)); fig.subplots_adjust(left=0.18, right=0.97, bottom=0.12, top=0.66)
    fig.text(0.03, 0.965, "Quanto sarebbe costata ogni regola", fontsize=12.5, fontweight="bold", color=INK, va="center"); fig.text(0.03, 0.915, "Sopra la soglia la pensione segue:", fontsize=10.5, color=INK2, va="center")
    for n, (_, tx, col) in enumerate(ANCHORS073.values()): fig.text(0.03, 0.87 - n * 0.042, "●", fontsize=12, color=col, va="center"); fig.text(0.075, 0.87 - n * 0.042, tx, fontsize=10.5, color=INK, va="center")
    for x_, tx, ha, dx in ((full, f"prezzi pieni {full:.1f}", "left", -0.6), (act, f"regole applicate {act:.1f}", "right", 0.6)): ax.axvline(x_, ymax=0.90, color=INK2, lw=1.1, ls=(0, (4, 3)), zorder=1); ax.text(x_ + dx, 2.5, tx, ha=ha, va="bottom", fontsize=10, color=INK2)
    ax.axvline(r27, ymax=0.90, color=RULE27_C, lw=1.4, ls=(0, (1, 1.5)), zorder=1); ax.text(r27 - 0.6, 1.42, f"fasce 2027\nogni anno {r27:.1f}", ha="right", va="center", fontsize=10.5, color=RULE27_C, fontweight="bold", linespacing=1.1)
    for y_, (_, r) in zip((2, 1, 0), v.items(), strict=True):
        ax.plot([min(r.values()), max(r.values())], [y_, y_], color="#c9ced4", lw=3, zorder=1)
        for k, (_, col) in anchors.items():
            ax.scatter(r[k], y_, s=95, color=col, zorder=3); low = k in ("half", "wages"); ax.text(r[k] + {"half": 0.7, "wages": -0.7}.get(k, 0), y_ - 0.15 if low else y_ + 0.13, f"{r[k]:.1f}", ha={"half": "right", "wages": "left"}.get(k, "center"), va="top" if low else "bottom", fontsize=11, fontweight="bold", color=col, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6}, zorder=2)
    ax.set_yticks((2, 1, 0), ["1000 €", "2000 €", "3000 €"], fontsize=11.5); ax.set(xlim=(35, 77), ylim=(-0.5, 2.8), xlabel="miliardi di euro lordi l'anno, somma 2022-2026", ylabel="soglia al mese"); ax.grid(axis="y", visible=False)
    save(fig, "07_3_confronto")


RULES073 = {"prices": ("solo prezzi", INK), "wages": ("solo salari", WAGES_C), "half": ("1/2 prezzi, 1/2 PIL", ITALY_C), "lowest": ("il più basso dei tre", EU_C), "highest": ("il più alto", "#8a5a9e")}  # row label and colour of the tables of post 07.3


def _compact_table(name: str, title: str, corner: str, heads: list[tuple[str, str]], rows: list[tuple[str, str]], cells: list[list[str]], xs: list[float], by_col: bool = False, shade: int | None = None, span: tuple[str, int, int] | None = None) -> None:
    """Compact table saved as an image (Substack has no tables). `heads` and `rows` are (text, colour); a cell takes the colour of its row, or of its column with `by_col`; `xs` are the right edges of the columns in inches of a 5.4-inch width, `shade` a column in bold on a grey band, `span` a header over columns (text, first, last)."""
    row, head, top = 0.29, 0.42, 0.36 + (0.27 if span else 0.0); base = top + head; h = base + row * len(rows)
    fig = plt.figure(figsize=(5.4, h)); ax = fig.add_axes((0, 0, 1, 1)); ax.axis("off"); ax.set(xlim=(0, 5.4), ylim=(h, 0)); ax.text(0.03, 0.13, title, fontsize=12.5, fontweight="bold", color=INK, va="center")
    if shade is not None: ax.fill_between([xs[shade] - 0.92, xs[shade] + 0.07], 0.36, h, color="#e9edf1", lw=0, zorder=0)
    if span: x0, x1 = xs[span[1] - 1] + 0.14, xs[span[2]]; ax.text((x0 + x1) / 2, top - 0.13, span[0], fontsize=11, color=INK2, ha="center", va="center"); ax.plot([x0, x1], [top, top], color="#c9ced4", lw=0.8)
    ax.text(0.03, base - 0.10, corner, fontsize=11, color=INK2, va="baseline", linespacing=1.05)
    for x_, (t, col) in zip(xs, heads, strict=True): ax.text(x_, base - 0.10, t, fontsize=11, color=col, ha="right", va="baseline", linespacing=1.05, fontweight="normal" if col == INK2 else "bold")
    for r, ((label, col), vals) in enumerate(zip(rows, cells, strict=True)):
        y_ = base + row * (r + 0.5); ax.plot([0, 5.4], [base + row * r] * 2, color=INK2 if r == 0 else "#c9ced4", lw=0.8, zorder=1); ax.text(0.03, y_, label, fontsize=11, color=col, va="center_baseline", fontweight="normal" if by_col else "bold")
        for n, (x_, t) in enumerate(zip(xs, vals, strict=True)): ax.text(x_, y_, t, fontsize=11, color=heads[n][1] if by_col else col, ha="right", va="center_baseline", fontweight="bold" if n == shade else "normal")
    save(fig, name)


def fig073_twenty(d: dict) -> None:
    """Table as a figure: twenty years (2005-2025) under each of the five anchors, growth of an amount, its purchasing power against the HICP and what a pension of 1000 EUR a month in 2005 costs in 2006-2025 against the price anchor (%)."""
    f = d["factors"]; H = 1 + pd.DataFrame({y: PEN.anchor_rates(*f.loc[y, ["prices", "wages", "gdp"]]) for y in f.index}).T / 100; assert list(H.index) == list(range(2006, 2026))
    end, paid, hicp = H.prod(), H.cumprod().sum() * 12, (1 + f.prices / 100).prod(); T = pd.DataFrame({"growth": (end - 1) * 100, "power": (end / hicp - 1) * 100, "cost": (paid / paid["prices"] - 1) * 100})
    print("07.3 twenty years:", T.round(1).to_dict("index"), "| paid, EUR thousand", paid.round(1).to_dict(), f"| HICP {(hicp - 1) * 100:.1f}")
    signed = lambda v: f"{v:+.1f}%".replace("-", "−")
    T = T.loc[list(RULES073)]; _compact_table("07_3_ventanni", "Vent'anni con ogni regola, 2005-2025", "", [(h, INK2) for h in ("crescita", "potere\nd'acquisto", "spesa dello\nStato")], list(RULES073.values()), [["riferimento" if k == "prices" and c == "cost" else signed(T.loc[k, c]) for c in T.columns] for k in T.index], [3.05, 4.15, 5.35])


def fig073_rates(d: dict) -> None:
    """Table as a figure: the January rate 2022-2026 under each of the five anchors (%), the one applied above the threshold, and the five compounded."""
    R = d["anchors"]; tot = ((1 + R / 100).prod() - 1) * 100; print("07.3 January rates:", R.round(2).to_dict("list"), "| compounded", tot.round(1).to_dict())
    V = pd.concat([R.T, tot.rename("tot")], axis=1).loc[list(RULES073)]
    _compact_table("07_3_gennaio", "L'aumento di gennaio con ogni regola", "", [(str(t), INK2) for t in R.index] + [("totale", INK2)], list(RULES073.values()), [[f"{v:.1f}%" for v in r] for r in V.to_numpy()], [2.42, 2.98, 3.54, 4.10, 4.66, 5.35])


def fig073_table(d: dict) -> None:
    """Table as a figure: growth (%) of a pension from December 2021 to January 2025 by amount, rules applied the bands of the 2027 bill in every January and the four anchors above 2000 EUR a month."""
    x0 = np.array([1500, 2500, 3000, 5000.0]); four = (2022, 2023, 2024, 2025); a = x0 * 12 / 13; a27 = a.copy()
    for t in four: a, a27 = PEN.indexed_rata(a, PEN.INDEX_RULES[t]), PEN.indexed_rata(a27, PEN.RULE_2027_EVERY_YEAR[t])
    cols = [("regole\napplicate", INK, (a / (x0 * 12 / 13) - 1) * 100), ("fasce\n2027", RULE27_C, (a27 / (x0 * 12 / 13) - 1) * 100)]
    for k, (head, _, col) in ANCHORS073.items():
        b = x0.copy()
        for t in four: b = PEN.protected_income(b, PEN.INDEX_RULES[t]["rate"], d["anchors"].loc[t, k], 2000)
        cols.append((head, col, (b / x0 - 1) * 100))
    print("07.3 table:", {h.replace("\n", " "): v.round(1).tolist() for h, _, v in cols})
    V = np.array([v for _, _, v in cols]).T
    _compact_table("07_3_tabella", "Quanto sarebbe cresciuta una pensione, %", "pensione di\ndic. 2021", [(h, col) for h, col, _ in cols], [(f"{amount:.0f} euro", INK) for amount in x0], [[f"+{v:.1f}" for v in r] for r in V], [1.94, 2.58, 3.20, 4.14, 4.76, 5.33], by_col=True, shade=0, span=("con la soglia a 2000 euro", 2, 5))


def cover073(d: dict) -> None:
    """Share/preview image 1200x630: the indexation of 2022-2026 (EUR billion a year at full effect, estimate) and what the top quarter received."""
    IC = PEN.indexation_costs(d["ip"]).actual; tot, top = (IC.xs(k, level="row").sum() / 1e3 for k in ("Totale", "Top quarto")); print(f"07.3 cover: {tot:.1f} and {top:.1f} bn")
    _cover("07_3", "Pensioni e prezzi: il conto", "Aumenti di gennaio 2022-2026, miliardi di euro lordi l'anno", [("In tutto", tot, ITALY_C), ("Al quarto più alto", top, EU_C)], lambda v: f"{v:.0f} mld", tot)


# --- Post 07.4: work after 55, retirement channels and the reforms (notebook 45) ----------------------------------------------------------
Y074 = 2025


def data074() -> dict:
    """Post 07.4: LFS status 55+ and employment by age (`pensions_esspros.parquet`), INPS pensions awarded and flows (`inps_pensioni.parquet`), exit channels."""
    e = PEN.load_esspros(); return {"e": e, "st": PEN.lfs_status(e), "ip": pd.read_parquet(PEN.INPS), "x": PEN.exit_channels()}


def checks074(d: dict) -> None:
    """Numbers quoted in the post without a figure of their own."""
    F = PEN.exits_by_sex(d["ip"])
    for s in ("Femmine", "Maschi"):
        r = F.loc[(Y074, s)]; print(f"07.4 exits {Y074} {s}: old age {r[('count', 'Vecchiaia')]:,.0f} at {r[('eur', 'Vecchiaia')]:,.0f} EUR, early {r[('count', 'Anticipata')]:,.0f} at {r[('eur', 'Anticipata')]:,.0f} EUR, early {r[('early_pct', '')]:.1f}%")
    q = d["x"].loc[2019:2021]; print(f"07.4 Quota 100: {q.quota100.astype(int).to_dict()}, total {q.quota100.sum():,.0f}; {q.quota100[2019] / (q.quota100[2019] + q.anticipata_senza_quota100[2019]) * 100:.1f}% of early pensions in 2019; Opzione donna {d['x'].opzione_donna.dropna().astype(int).to_dict()}")
    for s in ("F", "M"):
        w = PEN.lfs_wide(d["st"], "emp_pct", s, "Y60-64"); print(f"07.4 employed 60-64 {s}:", {y: (round(w.loc[y, ITALY], 1), round(w.loc[y].drop(ITALY).median(), 1)) for y in (2011, 2019, Y074)})
        for win in ((2015, 2019), (2021, 2025)): print(f"07.4 event 60-64 {s} {win}:", {k: round(v, 2) for k, v in PEN.event_gaps(None, w, win).items()})
        print(f"07.4 profile {Y074} {s}:", PEN.employment_age_profile(d["e"], s, Y074).astype(float).map(lambda v: float(_r1(v))).to_dict("index"))
    w = PEN.lfs_wide(d["st"], "inac_pct", "F", "Y55-64").loc[Y074]; pop = d["st"].query("sex == 'F' and age == 'Y55-64' and iso3 == @ITALY and year == @Y074").POP.iloc[0]
    print(f"07.4 inactive women 55-64: {w[ITALY]:.1f} against {w.drop(ITALY).median():.1f} = {(w[ITALY] - w.drop(ITALY).median()) / 100 * pop:.0f} thousand")


def fig074_employment(d: dict) -> None:
    """Employed 55-64 by sex, Italy and the median of the other 26, 2005-Y074: two panels, men and women."""
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 3.9), sharey=True)
    for ax, s, tt in zip(axes, ("M", "F"), ("Uomini", "Donne"), strict=True):
        w = PEN.lfs_wide(d["st"], "emp_pct", s, "Y55-64").loc[2005:Y074]; it, md = w[ITALY], w.drop(columns=ITALY).median(axis=1); rk = int(w.loc[Y074].rank(ascending=False, method="min")[ITALY])
        print(f"07.4 employed 55-64 {s}: Italy {it[2005]:.1f} -> {it[Y074]:.1f}, median {md[2005]:.1f} -> {md[Y074]:.1f}, rank {rk}/{w.loc[Y074].notna().sum()}")
        ax.plot(md, color=EU_C, lw=2.2); ax.plot(it, color=ITALY_C, lw=2.8); ax.set_title(tt, fontsize=12.5); ax.set_xticks([2005, 2015, 2025]); ax.set_xlim(2004, 2026)
        for v, yr, dx, dy, ha, col in ((md, 2005, -0.3, 5.5, "left", EU_C), (it, 2005, 0.4, -2.5, "left", ITALY_C), (md, Y074, 0.5, 2.5, "right", EU_C), (it, Y074, 0.5, -9.5 if s == "F" else -11, "right", ITALY_C)):
            ax.text(yr + dx, v[yr] + dy, f"{v[yr]:.1f}", color=col, fontsize=11, fontweight="bold", ha=ha, va="bottom" if dy > 0 else "top")
    axes[0].text(2014.5, 34, "Italia", color=ITALY_C, fontsize=11.5, fontweight="bold"); axes[0].text(2004.6, 74, "mediana\naltri 26", color=EU_C, fontsize=11.5, fontweight="bold", va="center", linespacing=1.1)
    axes[0].set(ylim=(10, 82), ylabel="occupati, % delle persone di 55-64 anni"); fig.tight_layout(); save(fig, "07_4_occupati")


def fig074_generation(d: dict) -> None:
    """The women aged 55-59 in Y074, followed every five years since they were 35-39: employment rate in Italy and in the median member."""
    g = PEN.employment_by_age(d["e"], "F"); m = PEN.employment_by_age(d["e"], "M"); h1 = lambda v: float(_r1(v)); print("07.4 generation women:", {y: {"age": r.age, "italy": h1(r.italy), "median": h1(r["median"]), "rank": int(r["rank"]), "n": int(r.n), "gap": h1(r.gap)} for y, r in g.iterrows()}); print("07.4 generation men, gaps:", m.gap.astype(float).map(h1).to_dict())
    x = np.arange(len(g)); fig, ax = plt.subplots(figsize=(5.4, 4.0))
    for c, col, dy, va in (("median", EU_C, 1.3, "bottom"), ("italy", ITALY_C, -1.5, "top")):
        v = g[c].astype(float).to_numpy(); ax.plot(x, v, color=col, lw=2.8 if c == "italy" else 2.2, marker="o", ms=7)
        for i, k in enumerate(v): ax.text(i, k + dy, _r1(k), ha="center", va=va, color=col, fontsize=11, fontweight="bold")
    ax.text(4.3, 86.2, "mediana degli altri 26", color=EU_C, fontsize=11.5, fontweight="bold", ha="right"); ax.text(4.3, 52.6, "Italia", color=ITALY_C, fontsize=11.5, fontweight="bold", ha="right")
    ax.set_xticks(x, [f"{a[1:]}\nnel {y}" for y, a in g.age.items()]); ax.set(ylim=(48, 90), xlim=(-0.4, 4.4), ylabel="donne occupate, %", xlabel="età in quell'anno"); ax.set_title("Le donne che nel 2025 hanno 55-59 anni,\nseguite da quando ne avevano 35-39", fontsize=12.5); fig.tight_layout(); save(fig, "07_4_generazione")


def fig074_age(d: dict) -> None:
    """Mean age at award of INPS old-age and early pensions, 1997-Y074."""
    A = PEN.awarded_by_channel(d["ip"]).loc[:Y074]; print("07.4 mean age:", A.loc[[1997, 2011, 2012, 2019, Y074], ["age_old_age", "age_early"]].to_dict("index"))
    fig, ax = plt.subplots(figsize=(5.4, 4.0)); ax.axvline(2011.95, color=INK2, lw=0.9, ls=":"); ax.text(2012.3, 54.6, "riforma del 2011", fontsize=10.5, color=INK2)
    for c, col, nm, ny in (("age_old_age", EU_C, "pensione di vecchiaia", 65.2), ("age_early", ITALY_C, "pensione anticipata", 59.5)):
        ax.plot(A[c], color=col, lw=2.6); ax.text(1996.7, A[c].iloc[0] + (0.35 if c == "age_old_age" else -1.9), f"{A[c].iloc[0]:.1f}", color=col, fontsize=11.5, fontweight="bold", ha="left", va="bottom"); ax.text(2025.4, A[c].iloc[-1] + 0.6, f"{A[c].iloc[-1]:.1f}", color=col, fontsize=11.5, fontweight="bold", ha="right"); ax.text(1998.5, ny, nm, color=col, fontsize=11.5, fontweight="bold")
    ax.set(ylim=(54, 70), xlim=(1995.6, 2026), xticks=[1997, 2004, 2011, 2018, 2025], ylabel="età media, anni"); ax.set_title("A che età si va in pensione", fontsize=12.5); fig.tight_layout(); save(fig, "07_4_eta")


def fig074_channels(d: dict) -> None:
    """INPS pensions awarded each year, old age and early, thousands, 1997-Y074."""
    A = PEN.awarded_by_channel(d["ip"]).loc[:Y074]; print("07.4 awarded:", A.loc[[2011, 2018, 2019, 2020, 2021, 2022, Y074], ["old_age", "early", "early_per_100_old_age"]].round(0).to_dict("index"))
    fig, ax = plt.subplots(figsize=(5.4, 4.0)); ax.axvspan(2018.6, 2021.4, color="#e8e8e8", zorder=0); ax.text(2020, 372, "Quota 100", fontsize=10.5, color=INK2, ha="center")
    for c, col, nm, xy, dy in (("early", ITALY_C, "anticipate", (2009.6, 232), -24), ("old_age", EU_C, "vecchiaia", (2006.6, 262), 12)):
        s = A[c] / 1e3; ax.plot(s, color=col, lw=2.6); ax.text(*xy, nm, color=col, fontsize=11.5, fontweight="bold"); ax.text(2025.5, s.iloc[-1] + dy, f"{s.iloc[-1]:.0f}", color=col, fontsize=11.5, fontweight="bold", ha="right")
    ax.text(2018.4, A.early[2019] / 1e3, f"{A.early[2019] / 1e3:.0f}", color=ITALY_C, fontsize=11.5, fontweight="bold", ha="right", va="center")
    ax.set(ylim=(0, 395), xlim=(1996.3, 2026), xticks=[1997, 2004, 2011, 2018, 2025], ylabel="migliaia di nuove pensioni"); ax.set_title("Nuove pensioni INPS all'anno", fontsize=12.5); fig.tight_layout(); save(fig, "07_4_canali")


def fig074_reform(d: dict) -> None:
    """Employment 60-64 by sex: Italy's change from 2008-2010 minus the median change of the other members, 2005-Y074."""
    fig, ax = plt.subplots(figsize=(5.4, 4.2)); ax.axhline(0, color=INK2, lw=0.9); ax.axvline(2011.95, color=INK2, lw=0.9, ls=":"); ax.axvspan(2018.6, 2021.4, color="#e8e8e8", zorder=0)
    for s, col, nm, xy in (("M", EU_C, "uomini", (2013.2, 12.4)), ("F", ITALY_C, "donne", (2015.2, 4.6))):
        p = PEN.event_path(None, PEN.lfs_wide(d["st"], "emp_pct", s, "Y60-64")).loc[2005:Y074]; print(f"07.4 path 60-64 {s}:", p.round(1).to_dict())
        ax.plot(p, color=col, lw=2.7); ax.text(*xy, nm, color=col, fontsize=11.5, fontweight="bold"); ax.text(2025.5, p.iloc[-1] + 0.6, f"{p.iloc[-1]:+.1f}", color=col, fontsize=11.5, fontweight="bold", ha="right")
    ax.text(2011.7, -5.6, "riforma\ndel 2011", fontsize=10.5, color=INK2, ha="right", linespacing=1.1); ax.text(2020, -5.6, "Quota 100\ne pandemia", fontsize=10.5, color=INK2, ha="center", linespacing=1.1)
    ax.set(ylim=(-6.2, 15), xlim=(2004.5, 2026), xticks=[2005, 2010, 2015, 2020, 2025], yticks=[-5, 0, 5, 10, 15], ylabel="punti in più degli altri paesi,\nrispetto al 2008-2010"); ax.set_title("Occupati di 60-64 anni:\nquanto è salita l'Italia rispetto agli altri", fontsize=12.5); fig.tight_layout(); save(fig, "07_4_riforma")


def cover074(d: dict) -> None:
    """Share/preview image 1200x630: employed men and women aged 55-64 in Italy, with the median of the other members in the label."""
    v = {s: PEN.lfs_compare(d["st"], "emp_pct", Y074, s, "Y55-64") for s in ("M", "F")}; print("07.4 cover:", {s: (round(x["italy"], 1), round(x["median"], 1)) for s, x in v.items()})
    _cover("07_4", "Lavorare dopo i 55 anni: uomini e donne", f"Occupati di 55-64 anni in Italia, {Y074}; tra parentesi la mediana degli altri 26 paesi UE", [(f"Uomini (altri 26: {v['M']['median']:.1f}%)", v["M"]["italy"], EU_C), (f"Donne (altri 26: {v['F']['median']:.1f}%)", v["F"]["italy"], ITALY_C)], lambda x: f"{x:.1f}%", 100)


# --- Post 07.5: why Italy's pension spending differs from the other members (notebook 49) ---------------------------------------------------
Y075 = 2024
NAMES075 = {**NAMES, "ITA": "Italia", "POL": "Polonia", "BGR": "Bulgaria", "ROU": "Romania", "CZE": "Cechia", "SVK": "Slovacchia", "HUN": "Ungheria", "LTU": "Lituania", "LVA": "Lettonia", "EST": "Estonia", "SVN": "Slovenia", "HRV": "Croazia", "CYP": "Cipro", "MLT": "Malta"}


def data075() -> dict:
    """Post 07.5: ESSPROS, INPS and GIAS tables, OECD public and private spending and contribution rates, and the four tests of notebook 49."""
    e, panel, ip, gias = PEN.load_esspros(), load_panel(), pd.read_parquet(PEN.INPS), pd.read_parquet(PEN.GIAS)
    return {"e": e, "panel": panel, "ip": ip, "gias": gias, "tests": PEN.explanation_tests(e, panel, ip, gias)}


def checks075(d: dict) -> None:
    """Numbers quoted in the post without a figure of their own."""
    a = PEN.assistance_in_pensions(d["ip"], d["gias"], Y075); gdp = wide(d["panel"], "gdp_nominal_meur", [ITALY])[ITALY][Y075]
    print("07.5 assistance, bn:", (a / 1e3).round(2).to_dict(), f"total {a.sum() / 1e3:.2f} = {a.sum() / gdp * 100:.2f}% of GDP"); print("07.5 base:", {k: round(v, 2) for k, v in PEN.vs_others(PEN.pension_ratio(d["e"], d["panel"], Y075).total).items()})
    print("07.5 funded share:", {k: round(v, 2) for k, v in PEN.vs_others(PEN.funded_share(d["e"])).items()})


def fig075_survivors(d: dict) -> None:
    """Survivors' pensions, scatter of the members: recipients per 100 residents 65+ against spending per recipient (% of GDP per head), Y075; dashed medians of the other members."""
    f = PEN.survivors_factors(d["e"], d["panel"], Y075); x, y = f.per_100_65plus, f.per_recipient_pct_gdppc; mx, my = x.drop(ITALY).median(), y.drop(ITALY).median(); print(f"07.5 survivors: Italy {x[ITALY]:.1f}, {y[ITALY]:.1f}; medians {mx:.1f}, {my:.1f}")
    fig, ax = plt.subplots(figsize=(5.4, 4.8)); ax.axvline(mx, color=EU_C, lw=1.2, ls="--"); ax.axhline(my, color=EU_C, lw=1.2, ls="--"); o = f.index != ITALY
    ax.scatter(x[o], y[o], s=42, color=PEER_C); ax.scatter(x[ITALY], y[ITALY], s=95, color=ITALY_C, zorder=5); ax.text(x[ITALY] + 1.3, y[ITALY], "Italia", color=ITALY_C, fontsize=12.5, fontweight="bold", va="center")
    for c, dx, dy, ha in (("ESP", 1.2, 0.3, "left"), ("GRC", -1.2, 0.3, "right"), ("POL", -1.2, 0, "right"), ("LUX", 0, -1.8, "center"), ("LTU", 0, 1.6, "center"), ("SWE", 1.2, -0.6, "left"), ("NLD", -1.2, 0.7, "right"), ("DEU", 1.2, 0.9, "left")):
        ax.text(x[c] + dx, y[c] + dy, NAMES075[c], fontsize=11, color=INK2, ha=ha, va="center")
    ax.text(mx - 0.7, 1.4, "mediane\ndegli altri 26", color=EU_C, fontsize=11, ha="right", va="center", linespacing=1.1); ax.set(xlim=(0, 55), ylim=(0, 42), xlabel="persone con una reversibilità ogni 100 anziani", ylabel="spesa per ciascuna,\n% del PIL per abitante"); ax.set_title("Reversibilità: poche persone in più,\nimporti molto più alti", fontsize=12.5); fig.tight_layout(); save(fig, "07_5_reversibilita")


def fig075_funds(d: dict) -> None:
    """Public and private old-age and survivors' spending (OECD SOCX 2021), 20 members, % of GDP, stacked."""
    w = PEN.public_private().sort_values("total"); md = w.total.drop(ITALY).median(); print("07.5 funds:", w.loc[["NLD", "DNK", "SWE", ITALY]].round(1).to_dict("index"), f"median of the others, total {md:.1f}")
    fig, ax = plt.subplots(figsize=(5.4, 6.4)); y = np.arange(len(w)); it = w.index == ITALY
    ax.barh(y, w.public, color=np.where(it, ITALY_C, PEER_C), height=0.72); ax.barh(y, w.private, left=w.public, color=np.where(it, "#a9c8ee", EU_C), height=0.72)
    for i, (c, r) in enumerate(w.iterrows()): ax.text(r.total + 0.2, i, f"{r.total:.1f}", va="center", fontsize=11, color=ITALY_C if c == ITALY else INK2, fontweight="bold" if c == ITALY else "normal")
    ax.set_yticks(y, [NAMES075[c] for c in w.index]); ax.get_yticklabels()[int(np.flatnonzero(it)[0])].set(color=ITALY_C, fontweight="bold")
    ax.text(12.6, 3.2, "spesa pubblica", color=INK2, fontsize=11.5, fontweight="bold"); ax.text(12.6, 2.2, "spesa privata", color=EU_C, fontsize=11.5, fontweight="bold"); ax.text(12.6, 1.2, "Italia: quasi tutta TFR", color=ITALY_C, fontsize=11.5)
    ax.set(xlim=(0, 20.5), xlabel="% del PIL, 2021"); ax.grid(axis="y", visible=False); ax.set_title("Pensioni pubbliche e private, insieme", fontsize=12.5); fig.tight_layout(); save(fig, "07_5_fondi")


def fig075_tests(d: dict) -> None:
    """The gap from the median of the other members before and after each explanation, points of GDP; the pairs differ by year and sample, so they are never added up."""
    g = d["tests"].gap.unstack()[["before", "after"]]; print("07.5 tests:", g.round(2).to_dict("index"))
    rows = [("assistance", "Senza l'assistenza\nitaliana"), ("survivors", "Senza la reversibilità,\nin tutti i paesi"), ("funds_no_tfr", "Con le pensioni private,\nsenza il TFR italiano"), ("taxes", "Tolte le tasse")]
    fig, ax = plt.subplots(figsize=(5.4, 4.7))
    for i, (k, _) in enumerate(rows):
        yy = len(rows) - 1 - i
        for v, dy, col, w in ((g.before[k], 0.2, PEER_C, "normal"), (g.after[k], -0.2, ITALY_C, "bold")): ax.barh(yy + dy, v, height=0.36, color=col); ax.text(v + 0.1, yy + dy, f"{v:.1f}", va="center", fontsize=11.5, color=INK2 if col == PEER_C else col, fontweight=w)
    ax.text(0.12, len(rows) - 0.8, "prima", va="center", fontsize=11, color=INK); ax.text(0.12, len(rows) - 1.2, "dopo", va="center", fontsize=11, color="white", fontweight="bold")
    ax.set_yticks(range(len(rows)), [n for _, n in rows][::-1]); ax.set(xlim=(0, 7), xlabel="distanza dalla mediana, punti di PIL"); ax.grid(axis="y", visible=False); ax.set_title("Quanto resta della distanza\ndopo ogni spiegazione, una alla volta", fontsize=12.5); fig.tight_layout(); save(fig, "07_5_prove")


def fig075_contributions(d: dict) -> None:
    """Effective mandatory pension contribution rate at the average wage, employee + employer, 22 members in the OECD, 2024."""
    s = PEN.contribution_rates().sort_values(); md = s.drop(ITALY).median(); print("07.5 contributions:", {k: round(v, 2) for k, v in PEN.vs_others(s).items()})
    fig, ax = plt.subplots(figsize=(5.4, 6.8)); y = np.arange(len(s)); it = s.index == ITALY; ax.barh(y, s, color=np.where(it, ITALY_C, PEER_C), height=0.72); ax.axvline(md, color=EU_C, lw=1.4, ls="--")
    for i, (c, v) in enumerate(s.items()): ax.text(v + 0.4, i, f"{v:.1f}", va="center", fontsize=11, color=ITALY_C if c == ITALY else INK2, fontweight="bold" if c == ITALY else "normal", bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 0.6})
    ax.set_yticks(y, [NAMES075[c] for c in s.index]); ax.get_yticklabels()[int(np.flatnonzero(it)[0])].set(color=ITALY_C, fontweight="bold"); ax.text(md + 0.7, 0.4, f"mediana degli\naltri 21: {md:.1f}", color=EU_C, fontsize=11.5, fontweight="bold", va="center")
    ax.set(xlim=(0, 37), xlabel="% dello stipendio lordo, 2024"); ax.grid(axis="y", visible=False); ax.set_title("Contributi obbligatori per la pensione,\nlavoratore più azienda", fontsize=12.5); fig.tight_layout(); save(fig, "07_5_contributi")


def cover075(d: dict) -> None:
    """Share/preview image 1200x630: old-age and survivors' pensions, Italy and the median of the other members."""
    v = PEN.vs_others(PEN.pension_ratio(d["e"], d["panel"], Y075).total); _cover("07_5", "Perché spendiamo di più in pensioni?", f"Vecchiaia e reversibilità nel {Y075}, in percentuale del PIL", [("Italia", v["italy"], ITALY_C), ("Mediana degli altri", v["median"], EU_C)], lambda x: f"{x:.1f}%", 16)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("posts", nargs="*", choices=["00", "01", "02", "03", "04", "05", "06", "07", "07.1", "07.2", "07.3", "07.4", "07.5"])
    parser.add_argument("--lang", choices=["it", "en"], default="it")
    parser.add_argument("--out", type=Path, help="Override the figure output directory")
    args = parser.parse_args()
    if args.lang == "en" and (not args.posts or {"07", "07.1", "07.2", "07.3", "07.4", "07.5"} & set(args.posts)):
        parser.error("English figures currently support posts 00-06: specify them explicitly")
    LANG = args.lang
    OUT = args.out or (OUT.parent / "en/figures" if LANG == "en" else OUT)
    warnings.filterwarnings("ignore")
    apply_style(); apply_mobile_style(); style.FIG_DIR = OUT
    only = set(args.posts)
    if not only or "00" in only:
        panel, lh = load_panel(), load_long()
        fig00_decomposition(panel); fig00_long(lh); fig00_synth(lh); fig00_governments(lh); cover00(panel)
    if not only or "01" in only:
        sec = load_sectors(); sample = _sector_sample(sec); oth = [c for c in sample if c != ITALY]
        print(f"01 sample: {len(sample)} members with all nine sections in {SECT_A} and {SECT_B}; missing: {sorted(set(EU27_ISO3) - set(sample))}")
        fig01_index(sec, oth); fig01_shift(sec, oth); fig01_sectors(sec, oth); fig01_industries(); fig01_myths(); fig01_ict(); fig01_torneria(); fig01_tfp(); cover01(sec, oth)
    if not only or "02" in only:
        size, sec, s64, panel = SC.load_size(), load_sectors(), load_sectors64(), load_panel()
        fig02_micro(size); fig02_sections(size); fig02_classes(size, panel); fig02_example(); fig02_split(size, panel); fig02_coverage(SG.coverage_sensitivity(size, sec, panel)); fig02_time(size, sec)
        fig02_cross(SG.growth_link(size, sec)); fig02_sections_gap(SG.section_link(size, s64)); cover02(size)
    if not only or "03" in only:
        pmr = OR.load_pmr(); d03 = RGL.sector_data(pmr); res03 = RGL.test(d03)
        fig03_position(pmr); fig03_scatter(d03, res03); fig03_italy(RGL.italy_rows(d03)); cover03(pmr)

    if not only or "04" in only:
        panel, lh = load_panel(), load_long()
        fig04_wages(panel, lh); fig04_productivity(lh); cover04(panel, lh)
    if not only or "05" in only:
        d05 = data05()
        fig05_sectors(d05); fig05_groups(d05); fig05_steps(d05); fig05_waiting(d05); fig05_age(d05); fig05_within(d05); fig05_sector_prices(d05); cover05(d05)
    if not only or "06" in only:
        d06 = data06()
        fig06_employment(d06); fig06_gap(d06); fig06_indicators(d06); fig06_paygap(d06); cover06(d06)
        if LANG == "it":
            social06(d06)
    if not only or "07" in only:
        d07 = data07()
        fig07_spending(d07); fig07_per_head(d07); fig07_pensioners(d07); fig07_ratios(d07); checks07_casellario(); fig07_employment(d07); fig07_reform(d07); fig07_projections(d07); cover07(d07)
        if LANG == "it":
            social07(d07)
    if not only or "07.1" in only:
        d071 = data071()
        checks071(d071); fig071_series(d071); fig071_types(d071); fig071_amounts(d071); fig071_survivors(d071); fig071_regions_old_age(d071); fig071_regions_survivors(d071); fig071_regions_employed(d071); cover071(d071)
    if not only or "07.2" in only:
        d072 = data072()
        checks072(d072); fig072_classes(d072); fig072_concentration(d072); fig072_concentration_sex(d072); fig072_areas(d072); fig072_cumulo(d072); fig072_age(d072); fig072_regions(d072); fig072_real(d072); cover072(d072)
    if not only or "07.3" in only:
        d073 = data073()
        fig073_cost(d073); fig073_path(d073); fig073_wages(d073); fig073_factors(d073); fig073_twenty(d073); fig073_rates(d073); fig073_compare(d073); fig073_table(d073); cover073(d073)
    if not only or "07.4" in only:
        d074 = data074()
        checks074(d074); fig074_employment(d074); fig074_generation(d074); fig074_age(d074); fig074_channels(d074); fig074_reform(d074); cover074(d074)
    if not only or "07.5" in only:
        d075 = data075()
        checks075(d075); fig075_survivors(d075); fig075_funds(d075); fig075_tests(d075); fig075_contributions(d075); cover075(d075)
