"""INPS GIAS (Allegato 24): parsing of tables 8A and 13A from the PDF text, wrapped descriptions, group totals and the grand total; data-dependent checks against the report totals."""
from pathlib import Path

import pandas as pd
import pytest

from cifresignificative.core.sources import inps_gias as G

PROCESSED = Path("data/processed/inps_gias.parquet")

PAGES = [
    ("\n2025 Gestione n. 24\nRendiconti Generali – Anno 2025 62\nAllegato 8A\nTRASFERIMENTI DAL BILANCIO DELLO STATO\nDESCRIZIONE\nCONSUNTIVO\n2024 VARIAZIONI\n"
    "CONTRIBUTO DELLO STATO A COPERTURA DI\nONERI PER ASSEGNI SOCIALI\n8.1.2.03.001 5.089.636.666,62 4.913.303.216,07 176.333.450,55\n"
    "CONTRIBUTO DELLO STATO PER IL CLERO 8.1.2.03.002 10.585.589,00 9.083.146,00 1.502.443,00\n"),
    ("\nGestione n. 24 2025\nRendiconti Generali – Anno 2025 109\nAllegato 13A\nSPESE PER PRESTAZIONI ISTITUZIONALI PER EROGAZIONI PENSIONISTICHE\n"
    "1) PRESTAZIONI ASSISTENZIALI\nAI CITTADINI ULTRA\nSESSANTACINQUENNI:\n"
    "- Assegno Sociale 5.131.496.647,41 13.138.246,96 10.610.176,76 5.128.968.577,21 5.009.133.700,14 119.834.877,07\n"
    "- Magg. Sociale Tratt. Minimo, Art.\n38, Lett. A) 1.071.010.086,92 0,00 0,00 1.071.010.086,92 950.517.305,54 120.492.781,3\n"
    "Totale 6.199.978.664,13 0,00 0,00 6.199.978.664,13 5.959.651.005,68 240.327.658,45\n"
    "TOTALE COMPLESSIVO 6.199.978.664,13 0,00 0,00 6.199.978.664,13 5.959.651.005,68 240.327.658,45\n"),
    "\nGestione n. 24 2025\nRendiconti Generali – Anno 2025 120\nAllegato 13B\n- Altro 1,00 0,00 0,00 1,00 1,00 0,00\n",
]


def test_amount_reads_italian_format():
    assert G.amount("5.089.636.666,62") == pytest.approx(5_089_636_666.62) and G.amount("-600.614.377,9") == pytest.approx(-600_614_377.9)


def test_parse_8a_joins_wrapped_descriptions():
    df = G.parse_8a(G.table_lines(PAGES, "8A"), 2025)
    cur = df[df.year == 2025]
    assert cur.item.tolist() == ["8.1.2.03.001 CONTRIBUTO DELLO STATO A COPERTURA DI ONERI PER ASSEGNI SOCIALI", "8.1.2.03.002 CONTRIBUTO DELLO STATO PER IL CLERO"]
    assert df[df.year == 2024].amount_eur.sum() == pytest.approx(4_913_303_216.07 + 9_083_146.00)


def test_parse_13a_groups_items_and_totals():
    df = G.parse_13a(G.table_lines(PAGES, "13A"), 2025)
    assert set(df.report) == {2025} and "Altro" not in set(df.item)  # the next allegato is not read
    cur = df[df.year == 2025]
    g1 = cur[cur.group_no == 1]
    assert g1.group.iloc[0] == "PRESTAZIONI ASSISTENZIALI AI CITTADINI ULTRA SESSANTACINQUENNI"
    assert g1.item.tolist() == ["Assegno Sociale", "Magg. Sociale Tratt. Minimo, Art. 38, Lett. A)", "Totale"]
    assert g1.loc[g1.item == "Assegno Sociale", "amount_eur"].item() == pytest.approx(5_128_968_577.21)  # the economic figure, not the commitments
    assert cur.loc[cur.item == "TOTALE COMPLESSIVO", "group_no"].item() == 0
    assert df[(df.year == 2024) & (df.item == "Totale")].amount_eur.item() == pytest.approx(5_959_651_005.68)


@pytest.mark.skipif(not PROCESSED.exists(), reason="processed data missing")
def test_processed_totals_match_the_report():
    d = pd.read_parquet(PROCESSED)
    for report, transfers, spending in ((2025, 99_315, 71_281), (2024, 97_375, 72_340)):
        r = d[(d.report == report) & (d.year == report)]
        assert round(r.loc[r.table == "8A", "amount_eur"].sum() / 1e6) == transfers  # "per oneri pensionistici", report text
        s = r[r.table == "13A"]
        assert round(s.loc[s.item == "TOTALE COMPLESSIVO", "amount_eur"].item() / 1e6) == spending
        groups = s[s.group_no > 0]
        items = groups[groups.item != "Totale"].groupby("group_no").amount_eur.sum()
        totals = groups[groups.item == "Totale"].set_index("group_no").amount_eur
        assert (items - totals).abs().max() < 1 and abs(totals.sum() - s.loc[s.item == "TOTALE COMPLESSIVO", "amount_eur"].item()) < 1
