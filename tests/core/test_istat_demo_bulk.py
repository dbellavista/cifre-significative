"""Istat demo bulk files: the intercensal reconstruction keeps only all-citizen totals and sums ages 0-100."""
from cifresignificative.core.sources import istat_demo_bulk as d

RIC = """"Ricostruzione della popolazione intercensuaria - Popolazione al 1° gennaio per età"
"Tutte le cittadinanze - Anno: 2016 - Provincia: X"
Territorio/Età;;0;1;2
Codice comune;Comune;Totale
043057;Visso;""" + ";".join(["1"] * 101) + """
;Totale;9
Codice comune;Comune;Maschi
043057;Visso;""" + ";".join(["5"] * 101) + """
"Straniera - Anno: 2016 - Provincia: X"
Codice comune;Comune;Totale
043057;Visso;""" + ";".join(["7"] * 101) + "\n"


def test_parse_ric_keeps_all_citizens_total_only():
    df = d.parse_ric(RIC)
    assert len(df) == 1 and df.loc[0, "population"] == 101 and df.loc[0, "year"] == 2016 and df.loc[0, "istat_code"] == "043057"
