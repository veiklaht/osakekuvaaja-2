"""Hakee kurssit Yahoo Financesta ja kirjoittaa ne sivun lukemiksi JSON-tiedostoiksi.

Yhtiölista tulee pörsseistä (yhtiolista.py). Kurssit haetaan joka ajolla kaikille erissä. Yhtiön tiedot, tilinpäätökset,
tulospäivät ja uutiset haetaan yksitellen, vanhentuneimmat ensin, kunnes aikaraja täyttyy. Loput jatkuvat seuraavassa ajossa.

Käyttö: python verkko/paivita.py KOHDE [--vanha EDELLINEN_DATA] [--demo]
"""
import argparse
import json
import os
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
import yhtiolista

SULKUTUNNIT = {"America": 16, "Europe/Helsinki": 18}
RIVIT = {  # oma nimi: (taulu, Yahoon rivit paremmuusjärjestyksessä)
    "lv": ("tulos", ["Total Revenue", "Operating Revenue"]), "lt": ("tulos", ["Operating Income"]),
    "tulos": ("tulos", ["Net Income Common Stockholders", "Net Income"]), "ebitda": ("tulos", ["EBITDA", "Normalized EBITDA"]),
    "kassa": ("kassa", ["Operating Cash Flow"]), "vapaa": ("kassa", ["Free Cash Flow"]),
    "opo": ("tase", ["Stockholders Equity", "Common Stock Equity"])}
VERSIO = 3  # kasvata, kun tilinpäätösten käsittely muuttuu: silloin kaikki haetaan uudelleen
KENTAT = ["longName", "country", "sector", "industry", "marketCap", "enterpriseValue", "fullTimeEmployees", "currency", "financialCurrency",
          "previousClose", "dayHigh", "dayLow", "fiftyTwoWeekHigh", "fiftyTwoWeekLow", "forwardEps", "forwardPE",
          "trailingPegRatio", "dividendRate", "dividendYield", "recommendationKey"]
EPOKKI = pd.Timestamp("1970-01-01")


AIKARAJA = int(os.getenv("AIKARAJA_MIN") or 80) * 60  # yksittäisiin hakuihin
YLEISSANAT = {"new", "global", "nordic", "svenska", "norsk", "north", "northern", "south", "southern", "western", "royal", "international", "public", "old", "western", "best", "raute", "savings", "energy", "digital", "green", "smart", "future", "investors", "gold", "silver", "sun", "arch", "target", "block", "gap", "open", "zoom", "progressive", "republic", "union", "standard", "capital", "west", "east", "life", "health", "trade", "dollar", "king", "key", "edison", "public", "atlantic", "texas", "delta", "hyatt", "principal", "travelers", "williams", "ball", "ross", "carrier", "waters", "match", "host", "wise", "next", "games", "legal", "land", "relx", "swiss", "bank", "deutsche", "general", "american", "first", "home", "united", "oma", "air", "national", "banco", "summa", "solar", "eagle"}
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
    if not sanat:
        return False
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


def hae_tilinpaatos(tikkeri: str, vanha: dict | None, valuutta: str | None = None) -> dict | None:
    """Aiemmin talletetut vuodet säilyvät, joten historia pitenee ajan myötä."""
    import yfinance as yf

    nyt = pd.Timestamp.now(tz="UTC").tz_localize(None)
    t = yf.Ticker(tikkeri)

    def taulu(nimi):
        try:
            x = getattr(t, nimi)
            return {str(c)[:10]: {i: float(v) for i, v in x[c].items() if v == v and v is not None} for c in x.columns}
        except Exception as e:
            if "RateLimit" in type(e).__name__:
                raise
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
    valuutta = valuutta or (vanha or {}).get("valuutta", "")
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


def hae_erat(tikkerit: list[str], koko: int = 50) -> dict[str, dict]:
    """Päiväkurssit monelle kerralla: {tikkeri: {"s": osinkokorjattu sarja, päivän ja vuoden ääriluvut}}."""
    import yfinance as yf

    def era(ts, saikeet=4):
        try:
            d = yf.download(ts, period="max", interval="1d", auto_adjust=False, group_by="ticker", progress=False, threads=saikeet)
        except Exception as e:
            print(f"  erä {ts[0]}: {type(e).__name__}", flush=True)
            return
        for t in ts:
            if t not in d.columns.get_level_values(0):
                continue
            x = d[t]
            s = x["Adj Close"].dropna()
            s = s[s > 0]
            if len(s) < 5:
                continue
            if s.index.tz is not None:
                s.index = s.index.tz_localize(None)
                x.index = x.index.tz_localize(None)
            x = x.loc[s.index]
            v = x[x.index >= x.index[-1] - pd.Timedelta(days=365)]
            h = {"previousClose": x["Close"].iloc[-2], "dayHigh": x["High"].iloc[-1], "dayLow": x["Low"].iloc[-1],
                 "fiftyTwoWeekHigh": v["High"].max(), "fiftyTwoWeekLow": v["Low"].min()}
            ulos[t] = {"s": s, "hinta": {k: float(f"{q:.6g}") for k, q in h.items() if q == q}}

    ulos = {}
    for i in range(0, len(tikkerit), koko):
        era(tikkerit[i:i + koko])
        time.sleep(1)
    puuttuu = [t for t in tikkerit if t not in ulos]
    if puuttuu and len(puuttuu) < len(tikkerit) / 2:
        time.sleep(20)
        for i in range(0, len(puuttuu), 10):
            era(puuttuu[i:i + 10], 1)
    return ulos


HINNAT = ("previousClose", "dayHigh", "dayLow", "fiftyTwoWeekHigh", "fiftyTwoWeekLow")


def hae_tiedot(tikkeri: str) -> tuple[dict, list, int, str]:
    """Yhtiön tiedot, tulospäivät pörssin aikaa, pörssin sulkutunti ja toimiala."""
    import yfinance as yf

    t = yf.Ticker(tikkeri)
    raaka = t.info or {}
    vyohyke = raaka.get("exchangeTimezoneName") or "America/New_York"
    info = {k: v for k in KENTAT if k not in HINNAT and isinstance(v := raaka.get(k), (str, int, float)) and v == v and (isinstance(v, str) or abs(v) != float("inf"))}
    ajat = []
    if not tikkeri.startswith("^"):
        try:
            d = t.get_earnings_dates(limit=20)
            if d is not None and len(d.index):
                i = d.index
                ajat = list(i.tz_convert(vyohyke).tz_localize(None) if i.tz is not None else i)
        except Exception as e:
            if "RateLimit" in type(e).__name__:
                raise
    sulku = next((h for k, h in SULKUTUNNIT.items() if vyohyke.startswith(k)), 17)
    return info, ajat, sulku, raaka.get("industry") or ""


def demo_kurssit(tikkeri: str) -> dict:
    r = np.random.default_rng(zlib.crc32(tikkeri.encode()))
    pv = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=int(r.integers(600, 7500)))
    ero, e = np.zeros(len(pv)), r.normal(0, 0.014, len(pv))
    for i in range(1, len(pv)):
        ero[i] = 0.998 * ero[i - 1] + e[i]
    return {"s": pd.Series(20 * np.exp(np.arange(len(pv)) / 252 * r.uniform(0, 0.13) + ero), index=pv), "hinta": {"previousClose": 5.05}}


def demo_tiedot(tikkeri: str):
    info = {"longName": "Esimerkki Oyj", "country": "Finland", "sector": "Technology", "industry": "Communication Equipment",
            "marketCap": 28.4e9, "fullTimeEmployees": 75600, "currency": "EUR", "forwardPE": 15.5, "dividendYield": 2.73, "recommendationKey": "buy"}
    return info, list(pd.date_range(end=pd.Timestamp.now().normalize(), periods=14, freq="91D") + pd.Timedelta(hours=8)), 18, "Communication Equipment"


def kurssiosa(k: dict) -> dict:
    s = k["s"]
    return {"viikot": pakkaa(la.viikoiksi(s)), "paivat": pakkaa(s[s.index >= s.index[-1] - pd.Timedelta(days=375)])}


def reaktiot(s: pd.Series, ajat: list, sulku: int) -> list:
    paiva = lambda d: int((d - EPOKKI).days)
    return [[paiva(a), paiva(b), round(c, 5)] for a, b, c in la.tulosreaktiot(s, ajat, sulku).itertuples(index=False)]


def yhteenveto(d: dict) -> dict:
    """Etsi-näkymän luvut 10 vuoden trendistä."""
    s = pd.Series(d["viikot"][1], index=EPOKKI + pd.to_timedelta(d["viikot"][0], unit="D"))
    s = la.rajaa(s, 10)
    t = la.trendi(s)
    y = {"vika": d["viikot"][0][-1], "vuosia": round(la.pituus(s), 1)}
    if t:
        y |= {"ero": round(t.ero, 4), "z": round(t.z, 3), "tuotto": round(la.vuosituotto(s), 4)}
    return y


def paivita_yhtio(o: dict, d: dict, s: pd.Series, demo: bool, nyt: pd.Timestamp) -> None:
    """Kaikki muu kuin kurssit. d muuttuu paikallaan."""
    info, ajat, sulku, toimiala = (demo_tiedot if demo else hae_tiedot)(o["t"])
    d["tiedot"] = info or d.get("tiedot", {})
    if ajat or not d.get("tulokset"):
        d["tulokset"] = reaktiot(s, ajat, sulku)
    d["toimiala"] = toimiala or d.get("toimiala", "")
    if o["l"] not in ("ETF:t", "Indeksit"):
        if tp := (demo_tilinpaatos(o["t"]) if demo else hae_tilinpaatos(o["t"], d.get("tilinpaatos"), info.get("financialCurrency"))):
            d["tilinpaatos"] = tp
    d["haettu"] = str(nyt.date())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kohde", type=Path)
    p.add_argument("--vanha", type=Path)
    p.add_argument("--demo", action="store_true")
    a = p.parse_args()
    a.kohde.mkdir(parents=True, exist_ok=True)
    alku, nyt = time.time(), pd.Timestamp.now(tz="UTC").tz_localize(None)
    omat = pd.read_csv(JUURI / "tikkerit.csv", keep_default_na=False).to_dict("records")
    vanha_lista = json.loads((a.vanha / "lista.json").read_text())["osakkeet"] if a.vanha and (a.vanha / "lista.json").exists() else []

    raaka = {} if a.demo else yhtiolista.hae_porssit()
    osakkeet = yhtiolista.seulo(raaka, omat, vanha_lista)
    on, tanaan = {o["t"] for o in osakkeet}, (nyt - EPOKKI).days
    # Listalta kadonneet säilyvät, kunnes kurssit ovat kaksi kuukautta vanhoja
    osakkeet += [{"t": v["t"], "n": v["n"], "l": v["l"], "b": "", "valuutta": None} for v in vanha_lista if v["t"] not in on and tanaan - v["vika"] <= 60]
    jarj = {l: i for i, l in enumerate([*yhtiolista.PORSSIT, "ETF:t", "Indeksit"])}
    osakkeet.sort(key=lambda o: jarj.get(o["l"], 99))
    print(f"Osakkeita {len(osakkeet)}", flush=True)

    kurssit = {o["t"]: demo_kurssit(o["t"]) for o in osakkeet} if a.demo else hae_erat([o["t"] for o in osakkeet])
    print(f"Tuoreita {len(kurssit)}/{len(osakkeet)}, {time.time() - alku:.0f} s", flush=True)
    if len(kurssit) < len(osakkeet) * 0.5:
        sys.exit("Alle puolet kursseista saatiin, sivua ei päivitetä.")

    tiedot = {}
    for o in osakkeet:
        f = a.vanha / tiedosto(o["t"]) if a.vanha else None
        d = json.loads(f.read_text()) if f and f.exists() else {}
        if o["t"] in kurssit:
            d |= kurssiosa(kurssit[o["t"]])
        if d.get("viikot"):
            tiedot[o["t"]] = d

    # Käsin valitut ja Helsinki ensin, muuten vanhimmasta hausta alkaen. Tiedot uusitaan viikon välein, uutiset parin päivän välein.
    kasin = {o["tikkeri"] for o in omat}
    jono = sorted((o for o in osakkeet if o["t"] in kurssit), key=lambda o: (tiedot[o["t"]].get("haettu", ""), o["t"] not in kasin, o["l"] != "Helsinki"))
    haettu = uutisia = 0
    raja = lambda pv, paivia: not pv or (nyt - pd.Timestamp(pv)).days >= paivia
    for o in jono:
        d, t = tiedot[o["t"]], o["t"]
        if time.time() - alku > AIKARAJA:
            break
        try:
            if raja(d.get("haettu"), 7) or d.get("versio") != VERSIO:
                paivita_yhtio(o, d, kurssit[t]["s"], a.demo, nyt)
                d["versio"] = VERSIO
                haettu += 1
        except Exception as e:  # yksi rikkinäinen osake ei saa pysäyttää muita
            print(f"  {t}: {type(e).__name__}: {str(e)[:100]}", flush=True)
            if "RateLimit" in type(e).__name__:
                print("Yahoo rajoittaa hakuja, loput jatkuvat seuraavassa ajossa.")
                break
    for o in sorted(jono, key=lambda o: (tiedot[o["t"]].get("uutiset_haettu", ""), o["t"] not in kasin, o["l"] != "Helsinki")):
        d, t = tiedot[o["t"]], o["t"]
        if time.time() - alku > AIKARAJA * 1.25:
            break
        if o["l"] in ("ETF:t", "Indeksit") or not raja(d.get("uutiset_haettu"), 1 if t in kasin or o["l"] == "Helsinki" else 3):
            continue
        d["uutiset"] = uutiset(t, o["n"], [{"title": f"{o['n']}: keksitty esimerkkiuutinen", "pubDate": str(nyt), "canonicalUrl": {"url": "https://example.com/" + t}}] if a.demo else hae_uutiset(t), nyt.tz_localize("UTC"))
        d["uutiset_haettu"] = str(nyt.date())
        uutisia += 1

    rivit = []
    for o in osakkeet:
        t = o["t"]
        if not (d := tiedot.get(t)):
            continue
        d.setdefault("tiedot", {})
        d.setdefault("tulokset", [])
        d["valuutta"] = o["valuutta"] or d["tiedot"].get("currency") or d.get("valuutta") or ""
        d["arvio"] = la.arvio(d["tilinpaatos"]["vuodet"], d["tiedot"].get("sector", "")) if d.get("tilinpaatos") else None
        if t in kurssit:
            d["tiedot"] |= kurssit[t]["hinta"]
        (a.kohde / tiedosto(t)).write_text(json.dumps(d, separators=(",", ":"), ensure_ascii=False, allow_nan=False))
        b = "" if o["l"] in ("ETF:t", "Indeksit") else o["b"] or yhtiolista.kori(t, d.get("toimiala"))
        rivit.append({"t": t, "n": o["n"], "l": o["l"], "f": tiedosto(t)} | yhteenveto(d) | ({"k": d["arvio"]["kunnossa"]} if d["arvio"] else {})
                     | ({"b": b} if b else {}) | ({} if d.get("haettu") else {"o": 1}))
    print(f"Yhtiön tiedot haettu {haettu}, puuttuu vielä {sum('o' in r for r in rivit)}. Uutiset haettu {uutisia}.")
    print(f"Kunnossa {sum(r.get('k') is True for r in rivit)}, ei {sum(r.get('k') is False for r in rivit)}, ei arviota {sum(r.get('k') is None for r in rivit)}")
    print(f"Ilman koria {sum('b' not in r for r in rivit)}. Aikaa kului {time.time() - alku:.0f} s.")
    (a.kohde / "lista.json").write_text(json.dumps({"paivitetty": pd.Timestamp.now(tz="UTC").isoformat(timespec="minutes"), "demo": a.demo, "osakkeet": rivit},
                                                   separators=(",", ":"), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
