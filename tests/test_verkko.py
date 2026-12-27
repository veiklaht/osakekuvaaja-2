"""Sivun JavaScript laskee samat luvut kuin laskenta.py, ja datatiedostot syntyvät."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

JUURI = Path(__file__).parents[1]
sys.path[:0] = [str(JUURI), str(JUURI / "verkko")]
import laskenta as la
import paivita


@pytest.mark.skipif(not shutil.which("node"), reason="node puuttuu")
@pytest.mark.parametrize("vuodet", [5, 10, None])
def test_js_vastaa_pythonia(vuodet):
    d = paivita.kokoa(paivita.hae_demo("SAMPO.HE"))
    (vd, vy) = d["viikot"]
    js = f"""const l=require({json.dumps(str(JUURI / 'verkko/sivu/laskenta.js'))});
    const s=l.rajaa({json.dumps(dict(d=vd, y=vy))},{vuodet or 0}),t=l.trendi(s),q=l.tasot(s.y);
    console.log(JSON.stringify([s.d.length,t.kasvu,t.ero,t.z,t.osuus,l.vuosituotto(s),Math.min(...l.pudotus(s)),q.z,q.p,q.sisalla]))"""
    tulos = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    s = la.rajaa(pd.Series(vy, index=paivita.EPOKKI + pd.to_timedelta(vd, unit="D")), vuodet)
    t, q = la.trendi(s), la.tasot(s)
    assert tulos == pytest.approx([len(s), t.kasvu, t.ero, t.z, t.osuus, la.vuosituotto(s), la.pudotus(s).min(), q.z, q.p, q.sisalla], abs=1e-6)


def test_tiedostonimet_ovat_yksilollisia():
    t = pd.read_csv(JUURI / "tikkerit.csv", keep_default_na=False).tikkeri
    assert len({paivita.tiedosto(x) for x in t}) == len(t)


def test_uutissuodatin():
    nyt = pd.Timestamp("2026-12-27", tz="UTC")
    u = lambda o, pv="2026-12-20T10:00:00Z", url="https://a.fi/1": {"content": {"title": o, "pubDate": pv, "canonicalUrl": {"url": url}}}
    f = lambda t, n, *x: [r[1] for r in paivita.uutiset(t, n, list(x), nyt)]
    assert f("NOKIA.HE", "Nokia", u("Nokia wins deal"), u("Nokian Tyres falls"), u("3 European Stocks"), u("Nokia old", "2026-01-01T00:00:00Z"), u("Nokia bad", url="javascript:x")) == ["Nokia wins deal"]
    assert f("VOLV-B.ST", "Volvo B", u("Volvo Cars sells plant"), u("Volvo Trucks order")) == ["Volvo Trucks order"]
    assert f("DHL.DE", "Deutsche Post", u("Deutsche Bank rises"), u("Deutsche Post rises"), u("DHL grows")) == ["Deutsche Post rises", "DHL grows"]
    assert f("NOKIA.HE", "Nokia") == [] and paivita.uutiset("NOKIA.HE", "Nokia", None, nyt) == []


def test_tilinpaatos_yahoon_tauluista():
    t = {"2024-12-31": {"Total Revenue": 100.0, "Net Income": 5.0, "EBIT": 8.0, "Reconciled Depreciation": 4.0}, "2023-12-31": {"Total Revenue": 90.0}}
    v = paivita.vuosiluvut(t, {"2024-12-31": {"Total Debt": 30.0, "Cash And Cash Equivalents": 40.0}}, {})
    assert v == [{"v": 2024, "pv": "2024-12-31", "lv": 100, "tulos": 5, "ebitda": 12, "velka": -10}]
    assert [r["v"] for r in paivita.liita_12kk(v, [{"v": 2025, "pv": "2025-09-30", "lv": 105, "tulos": 6}])] == [2024, "12 kk"]
    assert len(paivita.liita_12kk(v, [{"v": 2024, "pv": "2024-12-31", "tulos": 6}])) == 1


def test_12kk_paikkaa_puuttuvan_taseen_ja_hylkaa_vajaan_summan():
    v = [{"v": 2025, "pv": "2025-12-31", "lv": 100, "tulos": 5, "velka": 7, "kassa": 9}]
    r = paivita.liita_12kk(v, [{"v": 2026, "pv": "2026-09-30", "lv": 110, "tulos": 6, "kassa": 8}])[-1]
    assert r["velka"] == 7 and r["kassa"] == 8 and r["vanhat"] == ["velka"]
    assert len(paivita.liita_12kk(v, [{"v": 2026, "pv": "2026-06-30", "lv": 49, "tulos": 6}])) == 1


def test_korit():
    t = pd.read_csv(JUURI / "tikkerit.csv", keep_default_na=False)
    assert (t[t.kori != ""].groupby("kori").size() >= 5).all()
    assert (t[t.lista.isin(["ETF:t", "Indeksit"])].kori == "").all() and t.tikkeri.is_unique
