import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import laskenta as la


def sarja(vuosia=10, kasvu=0.10, kohina=0.05, loppu="2026-12-24"):
    i = pd.bdate_range(end=loppu, periods=int(vuosia * 261))
    x = np.asarray((i - i[0]).days) / la.VUOSI
    e = np.random.default_rng(1).normal(0, kohina, len(i))
    return pd.Series(50 * (1 + kasvu) ** x * np.exp(e), index=i)


def test_viikot_kayttavat_oikeita_paivia():
    s = sarja(1)
    v = la.viikoiksi(s)
    assert v.index.isin(s.index).all() and v.index[-1] == s.index[-1]
    assert v.iloc[-1] == s.iloc[-1]


def test_trendi_loytaa_kasvun():
    assert la.trendi(la.viikoiksi(sarja())).kasvu == pytest.approx(0.10, abs=0.005)


def test_ero_trendista_ja_osuus():
    s = la.viikoiksi(sarja(kohina=0.02))
    s.iloc[-1] *= 0.7
    t = la.trendi(s)
    assert t.ero == pytest.approx(-0.30, abs=0.04)
    assert t.z < -2 and t.osuus == pytest.approx(1 / len(s))
    assert la.tila(t.z) == "Selvästi alle trendin"


def test_lyhyt_historia_ei_saa_trendia():
    assert la.trendi(la.viikoiksi(sarja(1))) is None


def test_kolmen_vuoden_raja():
    assert la.trendi(la.rajaa(la.viikoiksi(sarja(10)), 3)) is not None


def test_vuosituotto_ja_pudotus():
    i = pd.to_datetime(["2020-01-01", "2021-01-01", "2022-01-01"])
    s = pd.Series([100.0, 50.0, 121.0], index=i)
    assert la.vuosituotto(s) == pytest.approx(0.10, abs=0.001)
    assert la.pudotus(s).tolist() == [0, -0.5, 0]


def test_indeksi_alkaa_yhteisesta_viikosta():
    t = la.indeksoi({"A": la.viikoiksi(sarja(10)), "B": la.viikoiksi(sarja(4))})
    assert t.iloc[0].tolist() == [100, 100]
    assert la.pituus(t["A"]) == pytest.approx(4, abs=0.1)


def test_tasot():
    t = la.tasot(pd.Series([1.0, 2, 3, 4, 5]))
    assert t.keskiarvo == 3 and t.sigma == pytest.approx(1.5811, abs=1e-4)
    assert t.p == pytest.approx(0.2059, abs=1e-3) and t.sisalla == pytest.approx(0.6)
    assert len(t.rivit()) == 7 and len(la.tasot(pd.Series([2.0, 2, 2])).rivit()) == 1


def test_tulosreaktio_ennen_ja_jalkeen_sulkemisen():
    s = pd.Series([100.0, 110, 99, 99], index=pd.to_datetime(["2026-02-04", "2026-02-05", "2026-02-06", "2026-02-09"]))
    f = lambda a: la.tulosreaktiot(s, [pd.Timestamp(a)], 16)
    assert f("2026-02-05 08:00").Muutos[0] == pytest.approx(0.10)
    assert f("2026-02-05 16:05").Muutos[0] == pytest.approx(-0.10)
    assert f("2026-02-06 17:00").Kurssipäivä[0] == pd.Timestamp("2026-02-09")
    assert f("2026-05-01 08:00").empty


def vuosi(v=2025, **k):
    return {"v": v, "tulos": 10, "lt": 15, "kassa": 20, "velka": 30, "ebitda": 25} | k


def test_arvio_kunnossa_ja_hylkays():
    ok = [vuosi(2022), vuosi(2023), vuosi(2024), vuosi()]
    assert la.arvio(ok)["kunnossa"] is True and la.arvio(ok)["suhde"] == 1.2
    for muutos, kohta in (({"tulos": -1}, "voitto"), ({"lt": 7}, "pysyvyys"), ({"kassa": -1}, "kassa"), ({"velka": 100}, "velka"), ({"ebitda": -5}, "velka")):
        a = la.arvio(ok[:-1] + [vuosi(**muutos)])
        assert a["kunnossa"] is False and a["kohdat"][kohta] is False


def test_arvio_poikkeukset():
    pankki = [{"v": v, "tulos": 10, "velka": 900, "kassa": -50} for v in (2023, 2024, 2025)]
    a = la.arvio(pankki, "Financial Services")
    assert a["kunnossa"] is True and a["kohdat"]["velka"] is None and a["mittari"] == "tulos"
    assert la.arvio([vuosi(2024), vuosi(velka=500)], "Real Estate")["kohdat"]["velka"] is None
    assert la.arvio([vuosi(2024), {"v": 2025, "tulos": 10, "lt": 15}])["kunnossa"] is None
    assert la.arvio([vuosi()]) is None
    assert la.arvio([vuosi(2024), vuosi(velka=-5, ebitda=-1)])["kohdat"]["velka"] is True
