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
