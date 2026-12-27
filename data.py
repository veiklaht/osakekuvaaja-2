"""Kurssien haku Yahoo Financesta. API-avainta ei tarvita."""
import os
import zlib

import numpy as np
import pandas as pd
import streamlit as st

from laskenta import viikoiksi

DEMO = os.getenv("OSAKEKUVAAJA_DEMO") == "1"  # keksityt kurssit, vain kehitykseen
KUUSI_TUNTIA = 6 * 3600


class EiDataa(Exception):
    pass


def _demo(tikkeri: str) -> pd.Series:
    r = np.random.default_rng(zlib.crc32(tikkeri.encode()))
    pv = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=int(r.integers(1500, 6500)))
    n = len(pv)
    ero, e = np.zeros(n), r.normal(0, 0.014, n)
    for i in range(1, n):
        ero[i] = 0.998 * ero[i - 1] + e[i]
    return pd.Series(20 * np.exp(np.arange(n) / 252 * r.uniform(0.0, 0.13) + ero), index=pv)


def _paikallinen(s: pd.Series) -> pd.Series:
    if getattr(s.index, "tz", None) is not None:
        s.index = s.index.tz_localize(None)
    s = s.dropna()
    return s[s > 0]


def _siisti(s: pd.Series) -> pd.Series:
    return viikoiksi(_paikallinen(s))


# Virhe heitetään eikä palauteta tyhjää: Streamlit ei talleta virheitä välimuistiin,
# joten yksi epäonnistunut haku ei jää näkyviin tunneiksi.
@st.cache_data(ttl=KUUSI_TUNTIA, max_entries=300, show_spinner=False)
def hae_paivat(tikkeri: str) -> tuple[pd.Series, str]:
    """Koko historia päiväkursseina (osingot ja splitit huomioitu) ja valuutta."""
    if DEMO:
        return _demo(tikkeri), "EUR"
    import yfinance as yf

    try:
        t = yf.Ticker(tikkeri)
        h = t.history(period="max", interval="1d", auto_adjust=True)
    except Exception as e:
        raise EiDataa(f"Yahoo Finance ei vastannut ({type(e).__name__}).") from e
    if h is None or h.empty or "Close" not in h:
        raise EiDataa("Yahoo Finance ei antanut kursseja tälle tikkerille.")
    try:
        valuutta = (t.history_metadata or {}).get("currency") or ""
    except Exception:
        valuutta = ""
    s = _paikallinen(h["Close"])
    if s.empty:
        raise EiDataa("Yahoo Finance ei antanut kursseja tälle tikkerille.")
    return s, valuutta


def hae(tikkeri: str) -> tuple[pd.Series, str]:
    """Sama historia viikkokursseina."""
    s, valuutta = hae_paivat(tikkeri)
    return viikoiksi(s), valuutta


@st.cache_data(ttl=300, max_entries=50, show_spinner=False)
def hae_paivansisainen(tikkeri: str, jakso: str, vali: str) -> pd.Series:
    if DEMO:
        s = _demo(tikkeri).tail(80)
        s.index = pd.date_range(end=pd.Timestamp.now().normalize() + pd.Timedelta(hours=18), periods=len(s), freq=vali.replace("m", "min"))
        return s
    import yfinance as yf

    try:
        h = yf.Ticker(tikkeri).history(period=jakso, interval=vali)
    except Exception as e:
        raise EiDataa(f"Yahoo Finance ei vastannut ({type(e).__name__}).") from e
    if h is None or h.empty or "Close" not in h:
        raise EiDataa("Yahoo Finance ei antanut päivänsisäisiä kursseja.")
    return _paikallinen(h["Close"])


@st.cache_data(ttl=3600, max_entries=100, show_spinner=False)
def hae_tiedot(tikkeri: str) -> dict:
    """Yhtiön perustiedot ja tunnusluvut."""
    if DEMO:
        return {"longName": "Esimerkki Oyj", "country": "Finland", "sector": "Technology", "industry": "Communication Equipment",
                "marketCap": 28.4e9, "enterpriseValue": 26.1e9, "fullTimeEmployees": 75600, "currency": "EUR",
                "currentPrice": 5.12, "previousClose": 5.05, "dayHigh": 5.2, "dayLow": 5.01, "fiftyTwoWeekHigh": 6.1,
                "fiftyTwoWeekLow": 3.9, "forwardEps": 0.33, "forwardPE": 15.5, "dividendRate": 0.14, "dividendYield": 2.73,
                "recommendationKey": "buy"}
    import yfinance as yf

    try:
        d = yf.Ticker(tikkeri).info
    except Exception as e:
        raise EiDataa(f"Yahoo Finance ei vastannut ({type(e).__name__}).") from e
    if not d or len(d) < 5:
        raise EiDataa("Yahoo Finance ei antanut yhtiön tietoja.")
    return dict(d)


SULKUTUNNIT = {"America": 16, "Europe/Helsinki": 18}


@st.cache_data(ttl=KUUSI_TUNTIA, max_entries=100, show_spinner=False)
def hae_tulosajat(tikkeri: str) -> tuple[list[pd.Timestamp], int]:
    """Tulosten julkaisuajat pörssin paikallista aikaa ja pörssin sulkutunti."""
    if DEMO:
        return list(pd.date_range(end=pd.Timestamp.now().normalize(), periods=14, freq="91D") + pd.Timedelta(hours=8)), 18
    import yfinance as yf

    try:
        t = yf.Ticker(tikkeri)
        d = t.get_earnings_dates(limit=20)
        if d is None or len(d.index) == 0:
            return [], 17
        vyohyke = t.get_info().get("exchangeTimezoneName") or "America/New_York"
        i = d.index
        if i.tz is not None:
            i = i.tz_convert(vyohyke).tz_localize(None)
    except Exception as e:
        raise EiDataa(f"Tulospäiviä ei saatu ({type(e).__name__}).") from e
    sulku = next((h for k, h in SULKUTUNNIT.items() if vyohyke.startswith(k)), 17)
    return list(i), sulku


@st.cache_data(ttl=KUUSI_TUNTIA, max_entries=20, show_spinner=False)
def hae_monta(tikkerit: tuple[str, ...], vuodet: int) -> dict[str, pd.Series]:
    """Monta osaketta yhdellä haulla. Puuttuvat jäävät pois tuloksesta."""
    if DEMO:
        return {t: _siisti(_demo(t)) for t in tikkerit}
    import yfinance as yf

    alku = (pd.Timestamp.now() - pd.DateOffset(years=vuodet, days=10)).strftime("%Y-%m-%d")
    try:
        d = yf.download(list(tikkerit), start=alku, interval="1d", auto_adjust=True,
                        group_by="column", progress=False, threads=4)
    except Exception as e:
        raise EiDataa(f"Yahoo Finance ei vastannut ({type(e).__name__}).") from e
    if d is None or d.empty:
        raise EiDataa("Yahoo Finance ei antanut kursseja.")
    c = d["Close"]
    if isinstance(c, pd.Series):
        c = c.to_frame(tikkerit[0])
    ulos = {}
    for t in tikkerit:
        if t in c and not (s := _siisti(c[t].copy())).empty:
            ulos[t] = s
    if not ulos:
        raise EiDataa("Yahoo Finance ei antanut kursseja.")
    return ulos
