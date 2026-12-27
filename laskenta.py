"""Pitkän aikavälin laskenta. Ei verkkoa eikä käyttöliittymää, joten helppo testata."""
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

VUOSI = 365.25
MIN_VUODET = 3  # tätä lyhyemmästä historiasta trendiviiva ei kerro mitään


def viikoiksi(s: pd.Series) -> pd.Series:
    """Päiväkurssit viikon viimeisiksi kursseiksi. Päivämäärä on oikea kaupankäyntipäivä."""
    s = s.dropna()
    s = s[s > 0]
    return s.groupby(s.index.to_period("W")).tail(1)


def rajaa(s: pd.Series, vuodet: int | None) -> pd.Series:
    if vuodet is None or s.empty:
        return s
    return s[s.index >= s.index[-1] - pd.DateOffset(years=vuodet)]


def pituus(s: pd.Series) -> float:
    return (s.index[-1] - s.index[0]).days / VUOSI if len(s) > 1 else 0.0


@dataclass
class Trendi:
    taulu: pd.DataFrame  # kurssi, trendi, ala1, yla1, ala2, yla2
    kasvu: float         # trendin vuosikasvu, 0.08 = 8 %
    ero: float           # kurssin ero trendistä nyt, -0.18 = 18 % alle
    z: float             # sama ero keskihajontoina
    osuus: float         # osuus ajasta, jolloin kurssi oli vähintään yhtä kaukana samalla puolella


def trendi(s: pd.Series) -> Trendi | None:
    """Tasaisen prosenttikasvun trendi (suora logaritmisella asteikolla) ja ±1/±2 σ."""
    if len(s) < 50 or pituus(s) < MIN_VUODET - 0.1:
        return None
    x = np.asarray((s.index - s.index[0]).days, dtype=float) / VUOSI
    y = np.log(s.to_numpy(dtype=float))
    k, b = np.polyfit(x, y, 1)
    suora = k * x + b
    jaannos = y - suora
    sigma = float(jaannos.std(ddof=2))
    if sigma < 1e-9:
        return None
    taulu = pd.DataFrame({"kurssi": s.to_numpy(dtype=float), "trendi": np.exp(suora)}, index=s.index)
    for n in (1, 2):
        taulu[f"ala{n}"] = np.exp(suora - n * sigma)
        taulu[f"yla{n}"] = np.exp(suora + n * sigma)
    nyt = jaannos[-1]
    osuus = float((jaannos <= nyt).mean() if nyt < 0 else (jaannos >= nyt).mean())
    return Trendi(taulu, float(np.exp(k) - 1), float(np.exp(nyt) - 1), float(nyt / sigma), osuus)


def vuosituotto(s: pd.Series) -> float:
    v = pituus(s)
    return float((s.iloc[-1] / s.iloc[0]) ** (1 / v) - 1) if v > 0 else float("nan")


def pudotus(s: pd.Series) -> pd.Series:
    """Ero siihenastisesta huipusta, 0 = huipulla."""
    return s / s.cummax() - 1


def indeksoi(sarjat: dict[str, pd.Series]) -> pd.DataFrame:
    """Sarjat samalle alkupäivälle ja arvoon 100. Alku on nuorimman sarjan ensimmäinen viikko."""
    t = pd.DataFrame({n: s.groupby(s.index.to_period("W")).last() for n, s in sarjat.items()})
    t = t.ffill().dropna()
    t.index = t.index.to_timestamp(how="end").normalize()
    return t / t.iloc[0] * 100 if len(t) else t


def tila(z: float) -> str:
    if z <= -2:
        return "Selvästi alle trendin"
    if z <= -1:
        return "Alle trendin"
    if z < 1:
        return "Lähellä trendiä"
    if z < 2:
        return "Yli trendin"
    return "Selvästi yli trendin"


# --- Vanhojen versioiden näkymät: keskiarvo ja ±1/±2/±3 σ, tulosreaktiot ---

@dataclass
class Tasot:
    keskiarvo: float
    sigma: float
    z: float
    p: float         # P(|Z| >= |z|), jos hinnat olisivat normaalijakautuneita
    sisalla: float   # osuus havainnoista ±1 σ sisällä

    def rivit(self) -> list[tuple[str, float]]:
        r = [("Keskiarvo", self.keskiarvo)]
        if self.sigma > 0:
            r += [(f"{m}{n}σ", self.keskiarvo + e * n * self.sigma) for n in (1, 2, 3) for m, e in (("+", 1), ("−", -1))]
        return r


def tasot(s: pd.Series) -> Tasot:
    ka = float(s.mean())
    sd = float(s.std(ddof=1)) if len(s) > 1 else 0.0
    if sd < 1e-12:
        return Tasot(ka, 0.0, 0.0, 1.0, 1.0)
    z = (float(s.iloc[-1]) - ka) / sd
    return Tasot(ka, sd, z, math.erfc(abs(z) / math.sqrt(2)), float(s.between(ka - sd, ka + sd).mean()))


def tulosreaktiot(s: pd.Series, ajat: list[pd.Timestamp], sulkutunti: int, enintaan: int = 12) -> pd.DataFrame:
    """Kurssimuutos päivänä, jolloin markkina ensimmäisen kerran reagoi tulokseen.

    s on päiväkurssit ja ajat pörssin paikallista aikaa. Ennen pörssin sulkeutumista
    julkaistu tulos näkyy samana päivänä, sen jälkeen julkaistu seuraavana.
    """
    rivit = []
    for a in sorted(set(ajat), reverse=True):
        pv = a.normalize()
        i = s.index.searchsorted(pv, side="right" if a.hour >= sulkutunti else "left")
        if i == 0 or i >= len(s) or (s.index[i] - pv).days > 7:
            continue
        rivit.append({"Tulospäivä": pv, "Kurssipäivä": s.index[i], "Muutos": float(s.iloc[i] / s.iloc[i - 1] - 1)})
        if len(rivit) == enintaan:
            break
    return pd.DataFrame(rivit, columns=["Tulospäivä", "Kurssipäivä", "Muutos"])
