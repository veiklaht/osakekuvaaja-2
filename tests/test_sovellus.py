"""Ajaa sovelluksen ilman selainta ja korvaa Yahoon keksityllä vastauksella."""
import sys
import types
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

JUURI = Path(__file__).parents[1]
sys.path.insert(0, str(JUURI))
import data


class Ticker:
    history_metadata = {"currency": "EUR"}

    def __init__(self, t):
        self.t = t

    @property
    def info(self):
        return {**{str(i): i for i in range(9)}, "longName": "Testi", "currency": "EUR", "exchangeTimezoneName": "Europe/Helsinki", "marketCap": 2.5e9}

    def get_info(self):
        return self.info

    def get_earnings_dates(self, limit):
        if self.t.startswith("^"):
            return None
        return pd.DataFrame(index=pd.date_range("2024-01-15 01:00", periods=limit, freq="91D", tz="America/New_York"))

    def history(self, **k):
        if k.get("interval") != "1d":
            i = pd.date_range("2026-12-23 10:00", periods=60, freq="5min", tz="Europe/Helsinki")
            return pd.DataFrame({"Close": range(10, 70)}, index=i)
        if self.t == "RIKKI":
            return pd.DataFrame()
        return pd.DataFrame({"Close": data._demo(self.t).tz_localize("Europe/Helsinki")})


def download(tikkerit, **k):
    d = pd.DataFrame({t: data._demo(t) for t in tikkerit if t != "NOKIA.HE"})
    d["NOKIA.HE"] = float("nan")
    return pd.concat({"Close": d}, axis=1)


@pytest.fixture
def aja(monkeypatch):
    monkeypatch.chdir(JUURI)
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=Ticker, download=download))
    for f in (data.hae_paivat, data.hae_paivansisainen, data.hae_tiedot, data.hae_tulosajat):
        f.clear()
    data.hae_monta.clear()

    def _aja(**q):
        at = AppTest.from_file(str(JUURI / "streamlit_app.py"), default_timeout=60)
        for k, v in q.items():
            at.query_params[k] = v
        at.run()
        assert not at.exception, at.exception
        return at
    return _aja


@pytest.mark.parametrize("jakso", ["1 v", "5 v", "10 v", "20 v", "Kaikki"])
def test_osake_kaikilla_jaksoilla(aja, jakso):
    at = aja(n="Osake", j=jakso, o="SAMPO.HE")
    assert len(at.metric) == 4 and not at.error


def test_tuntematon_osake_ei_kaada(aja):
    assert "RIKKI" in aja(o="RIKKI").error[0].value


def test_vertailu_jatkuu_vaikka_yksi_puuttuu(aja):
    at = aja(n="Vertaa", v="SAMPO.HE,RIKKI,AAPL")
    assert len(at.error) == 1 and len(at.dataframe[0].value) == 2


def test_etsi_kertoo_puuttuvat(aja):
    at = aja(n="Etsi")
    assert any("NOKIA.HE" in c.value for c in at.caption)
    assert at.dataframe[0].value["σ"].is_monotonic_increasing


def test_rikkinainen_osoite(aja):
    aja(n="höpö", j="7 v", v="")


@pytest.mark.parametrize("jakso", ["1pv", "5pv", "1kk", "6kk", "YTD", "1v", "5v"])
def test_yhtio_kaikilla_jaksoilla(aja, jakso):
    at = aja(n="Yhtiö", k=jakso, o="SAMPO.HE")
    assert len(at.dataframe) == 5 and not at.error and not at.warning


def test_yhtio_indeksilla_ei_tuloksia(aja):
    at = aja(n="Yhtiö", o="^GSPC")
    assert len(at.dataframe) == 4 and any("ei ole tulospäiviä" in c.value for c in at.caption)


def test_ruudukko_lisays_poisto_ja_tyhjennys(aja):
    at = aja(n="Ruudukko", r="NOKIA.HE~5 v,RIKKI~1 v")
    assert len(at.error) == 1
    nappi = lambda n: next(b for b in at.button if b.label == n)
    nappi("Lisää kuvaaja").click().run()
    assert len(at.session_state.ruudut) == 3
    nappi("Poista").click().run()
    assert len(at.session_state.ruudut) == 2
    nappi("Tyhjennä kaikki").click().run()
    assert at.session_state.ruudut == [] and at.query_params["r"] in ("-", ["-"]) and not at.exception
