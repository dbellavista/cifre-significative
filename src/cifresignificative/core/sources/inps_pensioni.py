"""INPS Osservatori statistici on pensions: pensioners and pension benefits (Casellario centrale dei pensionati), INPS pensions in force, minimum top-ups, social supplements, calculation regime, retirement flows, civil invalidity.

Source: https://servizi2.inps.it/servizi/osservatoristatistici/ (public navigable tables). The page reads a public JSON API on the same host: `api/getStrutturaOsservatorio/` (fields and their values) and `api/getDatiOsservatorio/` (a pivot of the chosen row dimensions and measures); both take a POST with a JSON body and answer to a plain script (checked 2026-12-08). One request at a time with a pause (`PAUSE`), as for the other public portals; no data request to INPS.

Response: nested blocks `{"row_id", "dimension", "values": [{"value", "rows" | "columns" | "measures"}]}`; numbers in Italian format ("1.234.567", "16.066,5"), totals as a `Totale` value (dropped: we ask for no totals). Amounts in the `*SUM` measures are EUR million rounded to the unit; average measures are as published.

Confidentiality: INPS refuses a cut whose cells would be too small ("non rispetta i criteri previsti dall'art. 4 delle Regole deontologiche"; `RefusedTable`). In the Casellario (413, 416) any territorial cut is refused when the year is a row (even year x region alone), but accepted when the year is a filter (checked 2026-12-08): the tables in `BY_YEAR` are fetched one year at a time, with the year as a filter. Still refused with the year as a filter: beneficiaries by region x benefit mix, region x amount class, region x age, area x benefit mix. Some years are refused even for region alone (2022-2024 on 2026-12-08; only 2025, and 2021 for some cuts, are released): a refused year is skipped and listed in the saved JSON (`refused_years`). The JSON is sometimes malformed (a missing comma between two measures of a total cell, osservatorio 390 by region): `_post` repairs that one case. The server rejects JSON request bodies with spaces.

Tables and their caveats (`TABLES`):
- `benef_*` (osservatorio 413) and `prest_*` (416): Casellario centrale dei pensionati, all pension institutions (not only INPS), at 31 December, 2021-2025 only in the interactive table; `benef` counts persons once (by the mix of benefit types they receive: IVS = invalidity, old age, survivors; indennitarie = work-injury annuities; assistenziali = civil invalidity, social allowance, war pensions), `prest` counts benefits. Region of residence.
- `benef_regione_sesso`, `prest_regione_tipo_sesso`, `benef_area_importo_sesso` (`BY_YEAR`): the Casellario by region of residence (persons; benefits by type) and by area x monthly amount class (persons), 2021-2025.
- `vigenti_*` (390): INPS pensions in force at 1 January, 1998-2026, by management (`tipogest`), category and sex, or by region of the INPS office; public employees only from their entry into INPS (2012, empty before: NaN). Not comparable with the Casellario (INPS only, 1 January).
- `integrate_minimo*` (380), `maggiorazioni*` (504): INPS pensions topped up to the minimum (totally, partially, frozen: `tipoimp`) and with social supplements, 2022-2026, by category and sex or by region of the INPS office.
- `regime` (389): INPS pensions in force by calculation regime (retributivo, misto Dini, misto Fornero, contributivo puro), 2017-2026.
- `flussi` (475): new INPS pensions by quarter of start, 2021-2026 (the last year is partial), category (incl. anticipata), management type.
- `invalidi_serie` (384): civil invalidity benefits (pensions and indemnities), 2002-2026.
- `cumulo_<type>_<cut>` (415 old age, 410 survivors, 414 invalidity, 411 assistance): Casellario pensioners who receive that type, split into "only this type" and "cumulo with other types" (`tiposi`), 2021-2025, by sex, area of residence or monthly amount class (yearly pension income / 12); amounts of this type (`amount_type_meur`), of the other types (`amount_other_meur`) and in total. Area, region and amount class only with the year as a filter (refused as a row; region released for 2025, and for survivors also 2021, region by sex not for survivors); amount class of invalidity and assistance, and age of every type, refused for every year (checked 2026-12-13).
- `liquidate_serie*` (376): INPS pensions awarded (liquidate) in each year, 1997-2025, by sub-category (old age vs early `Anticipate`, invalidity, survivors, social allowances, civil invalidity) with mean age and mean monthly amount; by category and sex (mean age); by category and region of the INPS office. Sub-category by sex or by region is refused (confidentiality, checked 2026-12-13). Year of award, not of start (the flow reports count by start): Quota 100 and other early channels sit inside `Anticipate`.
"""
import json
import re
import time
from pathlib import Path

import pandas as pd
import requests
import truststore

from cifresignificative.core.sources._common import record

truststore.inject_into_ssl()

API = "https://servizi2.inps.it/servizi/osservatoristatistici/api/"
PAGE = "https://servizi2.inps.it/servizi/osservatoristatistici/"
RAW = Path("data/raw/inps_pensioni")
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; cifresignificative-research; public open data, 1 request every few seconds)", "Content-Type": "application/json"}
PAUSE = 3.0
N = "_FREQ_SUM"  # count measure in every table

# name -> (osservatorio id, row dimensions (outer to inner), measures)
TABLES: dict[str, tuple[str, list[str], list[str]]] = {
    "benef_tipo_sesso": ("413", ["anno", "sesso", "tiposi"], [N, "redditoSUM"]),
    "benef_importo": ("413", ["anno", "imp", "sesso"], [N, "redditoSUM"]),
    "benef_eta": ("413", ["anno", "eta", "sesso"], [N, "redditoSUM"]),
    "prest_tipo_sesso": ("416", ["anno", "tipo", "sesso"], [N, "redditoSUM"]),
    "prest_importo": ("416", ["anno", "imp", "sesso"], [N, "redditoSUM"]),
    "benef_regione_sesso": ("413", ["anno", "regio", "sesso"], [N, "redditoSUM"]),
    "prest_regione_tipo_sesso": ("416", ["anno", "regio", "tipo", "sesso"], [N, "redditoSUM"]),
    "benef_area_importo_sesso": ("413", ["anno", "ZONA", "imp", "sesso"], [N, "redditoSUM"]),
    "vigenti_serie": ("390", ["ANNO", "tipogest", "catego", "SESSO"], [N, "Importo medio mensile"]),
    "vigenti_serie_regione": ("390", ["ANNO", "regione"], [N]),
    "integrate_minimo": ("380", ["anno", "catego", "SESSO", "TIPOIMP"], [N, "tot_impSUM", "Importo medio mensile dell'integrazione"]),
    "integrate_minimo_regione": ("380", ["anno", "regione", "TIPOIMP"], [N, "tot_impSUM"]),
    "maggiorazioni": ("504", ["anno", "catego", "SESSO"], [N, "tot_impSUM"]),
    "maggiorazioni_regione": ("504", ["anno", "regione"], [N, "tot_impSUM"]),
    "regime": ("389", ["anno", "regime", "catego", "SESSO"], [N, "tot_impSUM", "Importo medio mensile"]),
    "flussi": ("475", ["annodec", "trimestri", "categ", "SESSO", "tgestio"], [N, "Età media alla decorrenza", "Importo medio alla decorrenza (in euro)"]),
    "invalidi_serie": ("384", ["ANNO", "tipoprest", "regione"], [N, "Importo medio mensile"]),
    **{f"cumulo_{k}_{cut}": (oss, ["anno", dim, "tiposi"], [N, "redtipoSUM", "redaltroSUM", "redditoSUM"])
       for k, oss in (("vecchiaia", "415"), ("superstiti", "410"), ("invalidita", "414"), ("assistenza", "411")) for cut, dim in (("sesso", "sesso"), ("area", "ZONA"), ("importo", "imp"))
       if not (cut == "importo" and k in ("invalidita", "assistenza"))},  # refused for every year, as are the age cuts of old age and survivors (2026-12-13)
    **{f"cumulo_{k}_regione": (oss, ["anno", "regio", "tiposi"], [N, "redtipoSUM", "redaltroSUM", "redditoSUM"]) for k, oss in (("vecchiaia", "415"), ("superstiti", "410"), ("invalidita", "414"), ("assistenza", "411"))},
    **{f"cumulo_{k}_regione_sesso": (oss, ["anno", "regio", "tiposi", "sesso"], [N, "redtipoSUM", "redaltroSUM", "redditoSUM"]) for k, oss in (("vecchiaia", "415"), ("invalidita", "414"), ("assistenza", "411"))},
    "liquidate_serie": ("376", ["ANNO", "sottocateg"], [N, "Età media", "Importo medio mensile"]),
    "liquidate_serie_sesso": ("376", ["ANNO", "catego", "SESSO"], [N, "Età media"]),
    "liquidate_serie_regione": ("376", ["ANNO", "regione", "catego"], [N]),
}
BY_YEAR = {"benef_regione_sesso", "prest_regione_tipo_sesso", "benef_area_importo_sesso",
           *(f"cumulo_{k}_{c}" for k in ("vecchiaia", "superstiti", "invalidita", "assistenza") for c in ("area", "importo", "regione", "regione_sesso"))}  # area and amount as rows are refused for 415 (2026-12-13)  # year as a filter, one request per year (territorial cuts)
MEASURE_NAMES = {N: "count", "redditoSUM": "amount_meur", "tot_impSUM": "amount_meur", "Importo medio mensile": "mean_month_eur",
                 "Importo medio mensile dell'integrazione": "mean_topup_month_eur", "Età media alla decorrenza": "mean_age_start", "Età media": "mean_age",
                 "Importo medio alla decorrenza (in euro)": "mean_month_eur", "redtipoSUM": "amount_type_meur", "redaltroSUM": "amount_other_meur"}


class RefusedTable(RuntimeError):
    """INPS answers without data: the cut is too fine for its confidentiality rules; ask for fewer dimensions."""


def _post(endpoint: str, body: dict, session: requests.Session | None = None) -> dict:
    r = (session or requests).post(API + endpoint, data=json.dumps(body, separators=(",", ":")), headers=HEADERS, timeout=120)  # the server rejects JSON with spaces ("not a valid Base-64 string")
    r.raise_for_status()
    try:
        out = json.loads(r.text)
    except json.JSONDecodeError:
        out = json.loads(r.text.replace('}{"label"', '},{"label"'))  # some "Totale" cells lack the comma between two measures (osservatorio 390 by region)
    if "error" in out:
        raise RuntimeError(f"INPS API {endpoint}: {out['error'][:200]}")
    return out


def structure(oss_id: str, session: requests.Session | None = None) -> dict:
    return _post("getStrutturaOsservatorio/", {"id_osservatorio": oss_id, "language": ""}, session)


def query(oss_id: str, rows: list[str], measures: list[str], session: requests.Session | None = None, year: str | None = None) -> dict:
    filters = [{"id": "Anno-", "label": "Anno-", "values": [year]}] if year else []  # the Casellario names its year filter "Anno-"
    sel = {"rows": [{"id": d, "label": d, "order": i + 1, "aggregate": True, "expand": "", "hide": False} for i, d in enumerate(rows)], "cols": [],
           "measures": [{"id": m, "label": m, "order": i + 1, "statistic": "SUM" if m.endswith("SUM") else ""} for i, m in enumerate(measures)], "filters": filters}
    body = {"id_osservatorio": oss_id, "nome_osservatorio": "", "language": "", "totalRow": False, "totalColumn": False, "subtotalRow": False, "subtotalColumn": False, "selections": sel}
    out = _post("getDatiOsservatorio/", body, session)
    if "values" not in out:  # e.g. a table refused under statistical confidentiality ("non rispetta i criteri previsti dall'art. 4 delle Regole deontologiche")
        raise RefusedTable(f"osservatorio {oss_id} {rows}: {str(out.get('message', out))[:160]}")
    return out


def fetch(force: bool = False, only: list[str] | None = None) -> list[Path]:
    """Save one JSON per table (`{"structure", "data"}`) in `RAW`; skip tables already on disk unless `force`."""
    RAW.mkdir(parents=True, exist_ok=True)
    out = []
    with requests.Session() as s:
        for name, (oss, rows, measures) in TABLES.items():
            if only and name not in only:
                continue
            path = RAW / f"{name}.json"
            if path.exists() and not force:
                out.append(path)
                continue
            st = structure(oss, s)
            time.sleep(PAUSE)
            if name in BY_YEAR:  # {"values": [{"value": year, "rows": [block]}]}: the same shape as a table with the year as the outer row
                years = next(f["distinctValues"] for f in st["definition"]["fields"] if f["id"] == "anno")
                data = {"values": []}
                for y in years:
                    try:
                        data["values"].append({"value": y, "rows": [query(oss, rows[1:], measures, s, year=y)]})
                    except RefusedTable:
                        data.setdefault("refused_years", []).append(y)
                    time.sleep(PAUSE)
            else:
                data = query(oss, rows, measures, s)
                time.sleep(PAUSE)
            path.write_text(json.dumps({"structure": st, "data": data}, ensure_ascii=False))
            record(f"inps_pensioni_{name}", source="inps_osservatori", url=f"{PAGE}{oss}", osservatorio=oss, rows=rows, measures=measures,
                   source_updated=str(st.get("DateAgg")))
            out.append(path)
    return out


def number(s: str | None) -> float:
    """Italian-format number ("1.234.567", "16.066,5", "-", "") -> float (NaN when empty)."""
    if s is None:
        return float("nan")
    s = str(s).strip()
    if not re.search(r"\d", s):  # "-", "", "n.d.", "*"
        return float("nan")
    return float(s.replace(".", "").replace(",", "."))


def _walk(block: dict, dims: list[str], path: dict, out: list[dict]) -> None:
    for v in block.get("values", []):
        label = (v.get("value") or "").strip()
        if label in ("", "Totale"):  # grand total (blank label) and totals
            continue
        here = {**path, dims[len(path)]: label}
        nested = v.get("rows") or v.get("columns")
        if nested:
            for b in nested:
                _walk(b, dims, here, out)
        else:
            out.append({**here, **{m["label"]: m.get("value") for m in v.get("measures", [])}})


def parse(path: Path) -> pd.DataFrame:
    """Flatten one saved table into a wide frame: one column per row dimension (named as in `TABLES`) and per measure (`MEASURE_NAMES`)."""
    name = path.stem
    _, rows, measures = TABLES[name]
    raw = json.loads(path.read_text())["data"]
    out: list[dict] = []
    _walk(raw, rows, {}, out)
    df = pd.DataFrame(out, columns=rows + measures)
    for m in measures:
        df[m] = df[m].map(number)
    df = df.rename(columns=MEASURE_NAMES)
    df.columns = [re.sub(r"\W+", "_", c.lower()).strip("_") for c in df.columns]
    return df


def load(names: list[str] | None = None) -> dict[str, pd.DataFrame]:
    return {n: parse(RAW / f"{n}.json") for n in (names or TABLES) if (RAW / f"{n}.json").exists()}


def load_long() -> pd.DataFrame:
    """All saved tables in one frame: `table`, `year` (int; Casellario = 31 December, INPS in force = 1 January, flows = year of start), the table's dimensions (NaN where a table lacks one) and measures."""
    frames = []
    for name, df in load().items():
        df = df.rename(columns={"annodec": "anno", "regio": "regione"}).assign(table=name)  # Casellario region (residence) and INPS office region share one column
        frames.append(df.assign(year=df.pop("anno").astype(int)))
    return pd.concat(frames, ignore_index=True)
