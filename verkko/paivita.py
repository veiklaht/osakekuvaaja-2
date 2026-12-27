"""Hakee kurssit Yahoo Financesta ja kirjoittaa ne sivun lukemiksi JSON-tiedostoiksi.

Käyttö: python verkko/paivita.py KOHDE [--vanha EDELLINEN_DATA] [--demo]
"""
import argparse
import json
import re
import shutil
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

JUURI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(JUURI))
import laskenta as la

SULKUTUNNIT = {"America": 16, "Europe/Helsinki": 18}
RIVIT = {  # oma nimi: (taulu, Yahoon rivit paremmuusjärjestyksessä)
    "lv": ("tulos", ["Total Revenue", "Operating Revenue"]), "lt": ("tulos", ["Operating Income"]),
    "tulos": ("tulos", ["Net Income Common Stockholders", "Net Income"]), "ebitda": ("tulos", ["EBITDA", "Normalized EBITDA"]),
    "kassa": ("kassa", ["Operating Cash Flow"]), "vapaa": ("kassa", ["Free Cash Flow"]),
    "opo": ("tase", ["Stockholders Equity", "Common Stock Equity"])}
VERSIO = 2  # kasvata, kun tilinpäätösten käsittely muuttuu: silloin kaikki haetaan uudelleen
KENTAT = ["longName", "country", "sector", "industry", "marketCap", "enterpriseValue", "fullTimeEmployees", "currency",
          "previousClose", "dayHigh", "dayLow", "fiftyTwoWeekHigh", "fiftyTwoWeekLow", "forwardEps", "forwardPE",
          "trailingPegRatio", "dividendRate", "dividendYield", "recommendationKey"]
EPOKKI = pd.Timestamp("1970-01-01")


YLEISSANAT = {"bank", "deutsche", "general", "american", "first", "home", "united", "oma", "air", "national", "banco", "summa", "solar", "eagle"}
# Nimi on tavallinen sana tai lehdet käyttävät toista nimeä
HAKUSANAT = {
    "GOOGL": "alphabet|google", "AMD": "amd|advanced micro", "AMAT": "applied materials", "TXN": "texas instruments", "JNJ": "johnson & johnson|j&j",
    "META": "meta", "BATS.L": "british american tobacco", "RIO.L": "rio tinto", "INVE-B.ST": "investor ab", "ORNBV.HE": "orion (oyj|corp|pharma)",
    "EQV1V.HE": "eq (oyj|plc)", "ALMA.HE": "alma media", "LASTIK.HE": "lassila", "LUMO.HE": "lumo (homes|kodit)|kojamo", "WRT1V.HE": "w[äa]rtsil[äa]",
    "METSB.HE": "mets[äa] board", "HUH1V.HE": "huhtam[äa]ki", "OMASP.HE": "oma s[äa][äa]st[öo]pankki|oma savings", "TYRES.HE": "nokian (tyres|renkaat)",
    "VIK1V.HE": "viking line", "FIA1S.HE": "finnair", "OR.PA": "l.or[ée]al", "HM-B.ST": "h&m|hennes", "ENI.MI": "eni", "DHL.DE": "dhl|deutsche post",
    "DB1.DE": "deutsche b(oe|ö)rse", "SAN.MC": "santander", "WMT": "walmart", "NOTE.ST": "note ab", "ORA.PA": "orange sa|orange s.a", "OTIS": "otis (worldwide|elevator)", "CON.DE": "continental ag", "GM": "general motors|gm",
    "SK.PA": "groupe seb", "MMT.PA": "m6|metropole television", "LSEG.L": "lseg|london stock exchange", "ORSTED.CO": "[øo]rsted", "NESN.SW": "nestl[ée]", "KNOW.ST": "knowit",
    "RMS.PA": "herm[èe]s", "NYT": "new york times co", "LHA.DE": "lufthansa", "AF.PA": "air france", "SUMMA.HE": "summa defence", "SFOODS.HE": "solar foods"}
MUU_YHTIO = {"VOLV-B.ST": "volvo cars?|volvo ceo|polestar"}  # sama nimi, eri yhtiö


def koskee(tikkeri: str, nimi: str, otsikko: str) -> bool:
    """Onko yhtiö mainittu otsikossa? Yahoo tarjoaa paljon yleisiä listauksia."""
    sanat = re.sub(r"\(.*?\)", "", nimi).split()
    haku = " ".join(sanat[:2]) if sanat[0].lower() in YLEISSANAT else sanat[0]
    if tikkeri in MUU_YHTIO and re.search(MUU_YHTIO[tikkeri], otsikko, re.I):
        return False
    return bool(re.search(rf"(?<!\w)(?:{HAKUSANAT.get(tikkeri) or re.escape(haku)})(?!\w)", otsikko, re.I))


def uutiset(tikkeri: str, nimi: str, raaka: list, nyt: pd.Timestamp) -> list:
    """[[aika, otsikko, lähde, osoite]] uusin ensin, enintään 5 ja 60 päivän ajalta."""
    ulos, nahty = [], set()
    for x in raaka or []:
        c = x.get("content") or x
        otsikko, osoite = c.get("title"), ((c.get("canonicalUrl") or c.get("clickThroughUrl") or {}).get("url") or "")
        aika = pd.to_datetime(c.get("pubDate"), utc=True, errors="coerce")
        if not otsikko or not osoite.startswith("https://") or pd.isna(aika) or nyt - aika > pd.Timedelta(days=60):
            continue
        if otsikko in nahty or not koskee(tikkeri, nimi, otsikko):
            continue
        nahty.add(otsikko)
        ulos.append([aika.isoformat(), otsikko, (c.get("provider") or {}).get("displayName") or "", osoite])
    return sorted(ulos, reverse=True)[:5]


def vuosiluvut(tulos: dict, tase: dict, kassa: dict) -> list[dict]:
    """Yahoon taulut {päivä: {rivi: arvo}} muotoon [{v, pv, lv, lt, ...}], vanhin ensin."""
    taulut, ulos = {"tulos": tulos, "tase": tase, "kassa": kassa}, []
    for pv in sorted(tulos):
        def luku(t, *nimet):
            return next((x for n in nimet if (x := taulut[t].get(pv, {}).get(n)) is not None and x == x), None)

        r = {k: luku(t, *n) for k, (t, n) in RIVIT.items()}
        if r["ebitda"] is None and (e := luku("tulos", "EBIT")) is not None and (p := luku("tulos", "Reconciled Depreciation")) is not None:
            r["ebitda"] = e + p
        velat, rahat = luku("tase", "Total Debt"), luku("tase", "Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents")
        r["velka"] = velat - (rahat or 0) if velat is not None else -rahat if rahat is not None else None
        if r["tulos"] is None:
            continue
        ulos.append({"v": int(pv[:4]), "pv": pv} | {k: float(f"{x:.5g}") for k, x in r.items() if x is not None})
    return ulos


def liita_12kk(vuodet: list[dict], ttm: list[dict]) -> list[dict]:
    """Viimeisten 12 kuukauden luvut perään, jos ne ovat selvästi tilinpäätöstä tuoreemmat."""
    if not vuodet or not ttm or (pd.Timestamp(ttm[-1]["pv"]) - pd.Timestamp(vuodet[-1]["pv"])).days <= 60:
        return vuodet
    vika, uusi = vuodet[-1], ttm[-1]
    if vika.get("lv") and (uusi.get("lv") or 0) < 0.6 * vika["lv"]:
        return vuodet  # Yahoon summasta puuttuu neljännes
    puuttuu = {k: vika[k] for k in ("kassa", "vapaa", "opo", "velka") if k in vika and k not in uusi}
    return vuodet + [uusi | puuttuu | {"v": "12 kk"} | ({"vanhat": sorted(puuttuu)} if puuttuu else {})]


def hae_tilinpaatos(tikkeri: str, vanha: dict | None) -> dict | None:
    """Haetaan viikon välein. Aiemmin talletetut vuodet säilyvät, joten historia pitenee ajan myötä."""
    import yfinance as yf

    nyt = pd.Timestamp.now(tz="UTC").tz_localize(None)
    if vanha and vanha.get("versio") == VERSIO and (nyt - pd.Timestamp(vanha["haettu"])).days < 7:
        return vanha
    t = yf.Ticker(tikkeri)

    def taulu(nimi):
        try:
            x = getattr(t, nimi)
            return {str(c)[:10]: {i: float(v) for i, v in x[c].items() if v == v and v is not None} for c in x.columns}
        except Exception as e:
            print(f"  {tikkeri}: {nimi} {type(e).__name__}", flush=True)
            return {}

    tase = taulu("balance_sheet")
    vuodet = vuosiluvut(taulu("income_stmt"), tase, taulu("cashflow"))
    if not vuodet:
        return vanha
    # Taseessa ei ole 12 kk:n lukua, vaan viimeisin neljännes. Päivän on oltava sama kuin tuloslaskelmassa.
    ttm = vuosiluvut(taulu("ttm_income_stmt"), taulu("quarterly_balance_sheet"), taulu("ttm_cashflow"))
    uudet = {r["v"] for r in vuodet}
    vuodet = [r for r in (vanha or {}).get("vuodet", []) if r["v"] != "12 kk" and r["v"] not in uudet and r["v"] < min(uudet)] + vuodet
    try:
        valuutta = (t.info or {}).get("financialCurrency") or ""
    except Exception:
        valuutta = (vanha or {}).get("valuutta", "")
    return {"versio": VERSIO, "haettu": str(nyt.date()), "valuutta": valuutta, "vuodet": liita_12kk(vuodet, ttm)}


def demo_tilinpaatos(tikkeri: str) -> dict:
    r = np.random.default_rng(zlib.crc32(tikkeri.encode()))
    lv = r.uniform(5e8, 2e10)
    vuodet = [{"v": 2022 + i, "pv": f"{2022 + i}-12-31", "lv": lv * (1 + .05 * i), "lt": lv * r.uniform(-.02, .15), "tulos": lv * r.uniform(-.02, .1),
               "kassa": lv * r.uniform(.02, .15), "vapaa": lv * .03, "opo": lv * .5, "velka": lv * r.uniform(-.1, .5), "ebitda": lv * .14} for i in range(4)]
    return {"haettu": "2026-12-27", "valuutta": "EUR", "vuodet": vuodet}


def hae_uutiset(tikkeri: str) -> list:
    import yfinance as yf

    try:
        return yf.Ticker(tikkeri).get_news(count=20) or []
    except Exception as e:
        print(f"  {tikkeri}: uutiset {type(e).__name__}", flush=True)
        return []


def tiedosto(tikkeri: str) -> str:
    return re.sub(r"[^A-Z0-9-]", "_", tikkeri.upper()) + ".json"


def pakkaa(s: pd.Series) -> list:
    return [[int(d) for d in (s.index.normalize() - EPOKKI).days], [float(f"{x:.6g}") for x in s]]


def hae_yahoo(tikkeri: str):
    import yfinance as yf

    t = yf.Ticker(tikkeri)
    for yritys in range(3):
        try:
            h = t.history(period="max", interval="1d", auto_adjust=True)
            if h is not None and not h.empty:
                break
        except Exception as e:
            print(f"  {tikkeri}: {type(e).__name__}", flush=True)
        time.sleep(3 * (yritys + 1))
    else:
        return None
    s = h["Close"]
    if s.index.tz is not None:
        s.index = s.index.tz_localize(None)
    meta = t.history_metadata or {}
    vyohyke = meta.get("exchangeTimezoneName") or "America/New_York"
    try:
        info = {k: v for k in KENTAT if isinstance(v := (t.info or {}).get(k), (str, int, float)) and v == v and abs(v if not isinstance(v, str) else 0) != float("inf")}
    except Exception:
        info = {}
    ajat = []
    if not tikkeri.startswith("^"):
        try:
            d = t.get_earnings_dates(limit=20)
            if d is not None and len(d.index):
                i = d.index
                ajat = list(i.tz_convert(vyohyke).tz_localize(None) if i.tz is not None else i)
        except Exception:
            pass
    sulku = next((h for k, h in SULKUTUNNIT.items() if vyohyke.startswith(k)), 17)
    return s, meta.get("currency") or info.get("currency") or "", info, ajat, sulku


def hae_demo(tikkeri: str):
    r = np.random.default_rng(zlib.crc32(tikkeri.encode()))
    pv = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=int(r.integers(600, 7500)))
    ero, e = np.zeros(len(pv)), r.normal(0, 0.014, len(pv))
    for i in range(1, len(pv)):
        ero[i] = 0.998 * ero[i - 1] + e[i]
    s = pd.Series(20 * np.exp(np.arange(len(pv)) / 252 * r.uniform(0, 0.13) + ero), index=pv)
    info = {"longName": "Esimerkki Oyj", "country": "Finland", "sector": "Technology", "industry": "Communication Equipment",
            "marketCap": 28.4e9, "fullTimeEmployees": 75600, "currency": "EUR", "previousClose": 5.05, "forwardPE": 15.5,
            "dividendYield": 2.73, "recommendationKey": "buy"}
    return s, "EUR", info, list(pd.date_range(end=pv[-1], periods=14, freq="91D") + pd.Timedelta(hours=8)), 18


def kokoa(tulos) -> dict | None:
    s, valuutta, info, ajat, sulku = tulos
    s = s.dropna()
    s = s[s > 0]
    if len(s) < 5:
        return None
    r = la.tulosreaktiot(s, ajat, sulku)
    paiva = lambda d: int((d - EPOKKI).days)
    return {"valuutta": valuutta, "viikot": pakkaa(la.viikoiksi(s)), "paivat": pakkaa(s[s.index >= s.index[-1] - pd.Timedelta(days=375)]),
            "tiedot": info, "tulokset": [[paiva(a), paiva(b), round(c, 5)] for a, b, c in r.itertuples(index=False)]}


def yhteenveto(d: dict) -> dict:
    """Etsi-näkymän luvut 10 vuoden trendistä."""
    s = pd.Series(d["viikot"][1], index=EPOKKI + pd.to_timedelta(d["viikot"][0], unit="D"))
    s = la.rajaa(s, 10)
    t = la.trendi(s)
    y = {"vika": d["viikot"][0][-1], "vuosia": round(la.pituus(s), 1)}
    if t:
        y |= {"ero": round(t.ero, 4), "z": round(t.z, 3), "tuotto": round(la.vuosituotto(s), 4)}
    return y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kohde", type=Path)
    p.add_argument("--vanha", type=Path)
    p.add_argument("--demo", action="store_true")
    a = p.parse_args()
    a.kohde.mkdir(parents=True, exist_ok=True)
    lista = pd.read_csv(JUURI / "tikkerit.csv", keep_default_na=False)
    rivit, tuoreita, puuttuu, uut, nyt = [], 0, [], {}, pd.Timestamp.now(tz="UTC")
    for t, nimi, ryhma, kori in zip(lista.tikkeri, lista.nimi, lista.lista, lista.kori):
        f = tiedosto(t)
        try:
            tulos = (hae_demo if a.demo else hae_yahoo)(t)
            d = kokoa(tulos) if tulos else None
        except Exception as e:  # yksi rikkinäinen osake ei saa pysäyttää muita
            print(f"  {t}: {type(e).__name__}: {e}", flush=True)
            d = None
        edellinen = json.loads((a.vanha / f).read_text()) if a.vanha and (a.vanha / f).exists() else {}
        if d:
            tuoreita += 1
            if ryhma not in ("ETF:t", "Indeksit"):
                try:
                    tp = demo_tilinpaatos(t) if a.demo else hae_tilinpaatos(t, edellinen.get("tilinpaatos"))
                except Exception as e:
                    print(f"  {t}: tilinpäätös {type(e).__name__}: {e}", flush=True)
                    tp = edellinen.get("tilinpaatos")
                if tp:
                    d["tilinpaatos"] = tp
                    d["arvio"] = la.arvio(tp["vuodet"], d["tiedot"].get("sector", ""))
        elif a.vanha and (a.vanha / f).exists():
            d = json.loads((a.vanha / f).read_text())
        if not d:
            puuttuu.append(t)
            continue
        (a.kohde / f).write_text(json.dumps(d, separators=(",", ":"), ensure_ascii=False, allow_nan=False))
        rivit.append({"t": t, "n": nimi, "l": ryhma, "f": f} | yhteenveto(d) | ({"k": d["arvio"]["kunnossa"]} if d.get("arvio") else {})
                     | ({"b": kori} if kori else {}))
        if ryhma not in ("ETF:t", "Indeksit"):
            raaka = [{"content": {"title": f"{nimi}: keksitty esimerkkiuutinen", "pubDate": nyt.isoformat(), "provider": {"displayName": "Esimerkki"},
                                  "canonicalUrl": {"url": "https://example.com/"}}}] if a.demo else hae_uutiset(t)
            if u := uutiset(t, nimi, raaka, nyt):
                uut[t] = u
        if not a.demo:
            time.sleep(0.4)
    print(f"Tuoreita {tuoreita}/{len(lista)}, puuttuu: {', '.join(puuttuu) or '-'}")
    if tuoreita < len(lista) * 0.5:
        sys.exit("Alle puolet kursseista saatiin, sivua ei päivitetä.")
    print(f"Kunnossa {sum(r.get('k') is True for r in rivit)}, ei {sum(r.get('k') is False for r in rivit)}, ei arviota {sum(r.get('k') is None for r in rivit)}")
    print(f"Uutisia {sum(map(len, uut.values()))}, yhtiöitä {len(uut)}")
    (a.kohde / "uutiset.json").write_text(json.dumps(uut, separators=(",", ":"), ensure_ascii=False))
    (a.kohde / "lista.json").write_text(json.dumps({
        "paivitetty": pd.Timestamp.now(tz="UTC").isoformat(timespec="minutes"), "demo": a.demo, "puuttuu": puuttuu, "osakkeet": rivit},
        separators=(",", ":"), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
