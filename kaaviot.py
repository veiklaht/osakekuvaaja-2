"""Kuvaajat (Altair)."""
import altair as alt
import pandas as pd

SININEN = "#2f84e6"
HARMAA = "#808080"
# Kiinteä järjestys: värisokeillekin erottuva, sama tummassa ja vaaleassa teemassa
VARIT = ["#2f84e6", "#ea6b2a", "#00a888", "#d28e05", "#e24d8b"]
KK = "['tammi','helmi','maalis','huhti','touko','kesä','heinä','elo','syys','loka','marras','joulu'][month(datum.value)]"


def _x(vuosia: float):
    if vuosia > 2:
        return alt.X("pvm:T", title=None, axis=alt.Axis(format="%Y", grid=False, tickCount={"interval": "year", "step": max(1, round(vuosia / 5))}))
    return alt.X("pvm:T", title=None, axis=alt.Axis(labelExpr=KK, grid=False, tickCount=5))


def _y(kentta: str, log: bool, muoto: str, raja=None):
    skaala = {"type": "log", "nice": False} if log else {"zero": False}
    if raja:
        skaala["domain"] = raja
    return alt.Y(kentta, title=None, scale=alt.Scale(**skaala),
                 axis=alt.Axis(format=muoto, gridOpacity=0.35, tickCount=5, domain=False, ticks=False))


def _tyyli(k, korkeus):
    return k.properties(height=korkeus).configure_view(strokeWidth=0).configure_axis(labelFontSize=12)


def _osoitin(d, x, y, vihjeet):
    """Pystyviiva ja vihje lähimmän päivän kohdalla: toimii myös sormella."""
    v = alt.selection_point(nearest=True, on="pointerover", fields=["pvm"], empty=False, clear="pointerout")
    pohja = alt.Chart(d).encode(x=x)
    viiva = pohja.mark_rule(color=HARMAA).encode(
        opacity=alt.condition(v, alt.value(0.6), alt.value(0)), tooltip=vihjeet).add_params(v)
    piste = pohja.mark_circle(size=70, color=SININEN).encode(
        y=y, opacity=alt.condition(v, alt.value(1), alt.value(0)))
    return viiva + piste


def kurssikaavio(s: pd.Series, tr, vuosia: float, log: bool):
    d = (tr.taulu if tr else pd.DataFrame({"kurssi": s})).rename_axis("pvm").reset_index()
    x = _x(vuosia)
    muoto = ",.0f" if d.kurssi.min() >= 10 else ",.2f"
    sarakkeet = d.drop(columns="pvm")
    raja = [float(sarakkeet.min().min()) * 0.97, float(sarakkeet.max().max()) * 1.03]
    y = _y("kurssi:Q", log, muoto, raja)
    vihjeet = [alt.Tooltip("pvm:T", title="Päivä", format="%d.%m.%Y"), alt.Tooltip("kurssi:Q", title="Kurssi", format=",.2f")]
    kerrokset = []
    if tr:
        vihjeet.append(alt.Tooltip("trendi:Q", title="Trendi", format=",.2f"))
        for n, o in ((2, 0.12), (1, 0.16)):
            kerrokset.append(alt.Chart(d).mark_area(color=HARMAA, opacity=o).encode(
                x=x, y=_y(f"ala{n}:Q", log, muoto, raja), y2=f"yla{n}:Q"))
        kerrokset.append(alt.Chart(d).mark_line(color=HARMAA, strokeWidth=1.5, strokeDash=[6, 4]).encode(
            x=x, y=_y("trendi:Q", log, muoto, raja)))
    kerrokset.append(alt.Chart(d).mark_line(color=SININEN, strokeWidth=2, strokeJoin="round").encode(x=x, y=y))
    kerrokset.append(_osoitin(d, x, y, vihjeet))
    return _tyyli(alt.layer(*kerrokset), 360)


def pudotuskaavio(p: pd.Series, vuosia: float):
    d = pd.DataFrame({"pudotus": p}).rename_axis("pvm").reset_index()
    x, y = _x(vuosia), _y("pudotus:Q", False, ".0%")
    alue = alt.Chart(d).mark_area(color=SININEN, opacity=0.12, line={"color": SININEN, "strokeWidth": 1.5}).encode(x=x, y=y)
    vihjeet = [alt.Tooltip("pvm:T", title="Päivä", format="%d.%m.%Y"), alt.Tooltip("pudotus:Q", title="Huipusta", format=".0%")]
    return _tyyli(alt.layer(alue, _osoitin(d, x, y, vihjeet)), 170)


def vertailukaavio(t: pd.DataFrame, vuosia: float, log: bool):
    nimet = list(t.columns)
    d = t.rename_axis("pvm").reset_index().melt("pvm", var_name="Osake", value_name="arvo")
    leveä = t.rename_axis("pvm").reset_index()
    leveä.columns = ["pvm"] + [f"s{i}" for i in range(len(nimet))]
    x, y = _x(vuosia), _y("arvo:Q", log, ",.0f")
    viivat = alt.Chart(d).mark_line(strokeWidth=2, strokeJoin="round").encode(
        x=x, y=y, color=alt.Color("Osake:N", sort=nimet, scale=alt.Scale(domain=nimet, range=VARIT[:len(nimet)]),
                                  legend=alt.Legend(title=None, orient="top", columns=2, labelFontSize=13, symbolStrokeWidth=3, labelLimit=170)))
    v = alt.selection_point(nearest=True, on="pointerover", fields=["pvm"], empty=False, clear="pointerout")
    viiva = alt.Chart(leveä).mark_rule(color=HARMAA).encode(
        x=x, opacity=alt.condition(v, alt.value(0.6), alt.value(0)),
        tooltip=[alt.Tooltip("pvm:T", title="Viikko", format="%d.%m.%Y")] +
                [alt.Tooltip(f"s{i}:Q", title=n, format=",.0f") for i, n in enumerate(nimet)]).add_params(v)
    return _tyyli(alt.layer(viivat, viiva), 380)


# --- Vanhojen versioiden kuvaajat ---
TASOVARIT = {"K": HARMAA, "1": "#00a888", "2": "#d28e05", "3": "#e5484d"}


def tasokaavio(s: pd.Series, rivit: list[tuple[str, float]], korkeus: int, paivansisainen: bool = False):
    """Kurssi sekä keskiarvo ja ±1/±2/±3 σ vaakaviivoina."""
    d = s.rename("kurssi").rename_axis("pvm").reset_index()
    paivia = (s.index[-1] - s.index[0]).days
    if paivansisainen:
        x = alt.X("pvm:T", title=None, axis=alt.Axis(format="%H.%M" if paivia < 1 else "%-d.%-m.", grid=False, tickCount=5, labelOverlap=True))
    elif paivia < 100:
        x = alt.X("pvm:T", title=None, axis=alt.Axis(format="%-d.%-m.", grid=False, tickCount=5))
    else:
        x = _x(paivia / 365.25)
    muoto = ",.0f" if max(s.max(), rivit[-2 if len(rivit) > 1 else 0][1]) - min(s.min(), rivit[-1][1]) >= 8 else ",.2f"
    y = _y("kurssi:Q", False, muoto)
    r = pd.DataFrame([{"nimi": n, "arvo": a, "vari": TASOVARIT["K" if n == "Keskiarvo" else n[1]], "teksti": "ka" if n == "Keskiarvo" else n}
                      for n, a in rivit if a > 0])
    vihje = [alt.Tooltip("nimi:N", title="Taso"), alt.Tooltip("arvo:Q", title="Arvo", format=",.2f")]
    viivat = alt.Chart(r).mark_rule(strokeWidth=1.5, strokeDash=[6, 4]).encode(y="arvo:Q", color=alt.Color("vari:N", scale=None), tooltip=vihje)
    nimet = alt.Chart(r).mark_text(align="left", dx=4, fontSize=11, color=HARMAA).encode(x=alt.value("width"), y="arvo:Q", text="teksti:N")
    kurssi = alt.Chart(d).mark_line(color=SININEN, strokeWidth=2, strokeJoin="round").encode(x=x, y=y)
    aika = "%d.%m. %H.%M" if paivansisainen else "%d.%m.%Y"
    osoitin = _osoitin(d, x, y, [alt.Tooltip("pvm:T", title="Aika", format=aika), alt.Tooltip("kurssi:Q", title="Kurssi", format=",.2f")])
    return _tyyli(alt.layer(viivat, nimet, kurssi, osoitin), korkeus).configure(padding={"right": 28, "left": 0, "top": 5, "bottom": 5})


def tuloskaavio(t: pd.DataFrame):
    d = t.iloc[::-1].copy()
    d["pv"] = d["Tulospäivä"].dt.strftime("%-m/%y")
    d["kurssi_pv"] = d["Kurssipäivä"].dt.strftime("%-d.%-m.%Y")
    return _tyyli(alt.Chart(d).mark_bar(size=16, cornerRadiusEnd=4).encode(
        x=alt.X("pv:N", sort=None, title=None, axis=alt.Axis(labelAngle=-45, grid=False)),
        y=_y("Muutos:Q", False, "+.0%"),
        color=alt.condition(alt.datum.Muutos >= 0, alt.value("#0a9c20"), alt.value("#e5484d")),
        tooltip=[alt.Tooltip("kurssi_pv:N", title="Kurssipäivä"), alt.Tooltip("Muutos:Q", format="+.1%")]), 300)
