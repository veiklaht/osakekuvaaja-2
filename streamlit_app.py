"""Osakekuvaaja 3: osakkeet pitkällä aikavälillä."""
import pandas as pd
import streamlit as st

import data
import kaaviot
import laskenta as la

q = st.query_params
# Ruudukko tarvitsee koko näytön leveyden, muut ovat selkeämpiä kapeina
_ruudukko = st.session_state.get("nakyma", q.get("n")) == "Ruudukko"
st.set_page_config(page_title="Osakekuvaaja", page_icon="📈", layout="wide" if _ruudukko else "centered")

JAKSOT = {"1 v": 1, "5 v": 5, "10 v": 10, "20 v": 20, "Kaikki": None}
NAKYMAT = ["Osake", "Vertaa", "Etsi", "Ruudukko", "Yhtiö"]
RUUTUJAKSOT = {"1 kk": 30, "3 kk": 91, "6 kk": 182, "1 v": 365, "5 v": 1826, "10 v": 3652, "15 v": 5479}  # päiviä
YHTIOJAKSOT = {"1pv": ("1d", "5m"), "5pv": ("5d", "30m"), "1kk": 30, "6kk": 182, "YTD": None, "1v": 365, "5v": 1826}
MAX_RUUDUT = 12
MAX_VERTAILU = len(kaaviot.VARIT)

lista = pd.read_csv("tikkerit.csv", keep_default_na=False)
NIMET = dict(zip(lista.tikkeri, lista.nimi))


def nimi(t: str) -> str:
    return NIMET.get(t, t)


def otsikko(t: str) -> str:
    return f"{NIMET[t]} · {t}" if t in NIMET else t


def pros(x: float, etumerkki=True) -> str:
    a = f"{abs(x) * 100:.0f}" if abs(x) >= 0.1 else f"{abs(x) * 100:.1f}".replace(".", ",")
    merkki = "" if a in ("0", "0,0") else "−" if x < 0 else "+" if etumerkki else ""
    return f"{merkki}{a} %"


def luku(x: float) -> str:
    return f"{x:,.2f}".replace(",", " ").replace(".", ",")


def vuoden(v: float) -> str:
    return f"{v:.0f} vuoden" if v >= 2.5 else f"{v:.1f} vuoden".replace(".", ",")


def vuosina(v: float) -> str:
    return f"{v:.0f} vuotta" if v >= 2.5 else f"{v:.1f} vuotta".replace(".", ",")


# --- Tila: valinnat kulkevat osoitteessa, joten näkymän voi tallettaa kirjanmerkiksi ---
if "nakyma" not in st.session_state:
    st.session_state.nakyma = q.get("n") if q.get("n") in NAKYMAT else "Osake"
    st.session_state.jakso = q.get("j") if q.get("j") in JAKSOT else "10 v"
    st.session_state.osake = (q.get("o") or "NOKIA.HE").upper()[:20]
    v = [t.upper()[:20] for t in q.get("v", "NOKIA.HE,SAMPO.HE,^GSPC").split(",") if t]
    st.session_state.vertailu = list(dict.fromkeys(v))[:MAX_VERTAILU]
    st.session_state.yhtiojakso = q.get("k") if q.get("k") in YHTIOJAKSOT else "1kk"
    ruudut = [r.rsplit("~", 1) for r in q.get("r", "NOKIA.HE~5 v,SAMPO.HE~5 v,AAPL~5 v").split(",") if "~" in r]
    st.session_state.ruudut = [(t.upper()[:20], j) for t, j in ruudut if t and j in RUUTUJAKSOT][:MAX_RUUDUT]
# Näkymästä toiseen siirryttäessä Streamlit unohtaisi piilossa olevien kenttien arvot
for avain in ("osake", "vertailu", "jakso", "nakyma", "yhtiojakso"):
    if avain in st.session_state:
        st.session_state[avain] = st.session_state[avain]


def avaa_osake(t: str):
    st.session_state.osake = t
    st.session_state.nakyma = "Osake"


def siisti_osake():
    st.session_state.osake = (st.session_state.osake or "NOKIA.HE").strip().upper()


def siisti_vertailu():
    st.session_state.vertailu = list(dict.fromkeys(t.strip().upper() for t in st.session_state.vertailu if t.strip()))


def lataa(t: str, hae=data.hae, *lisa):
    """Kurssit tai None. Virhe näytetään sen osakkeen kohdalla eikä kaada muuta."""
    try:
        with st.spinner(f"Haetaan {nimi(t)}…"):
            return hae(t, *lisa)
    except data.EiDataa as e:
        st.error(f"**{otsikko(t)}** ei auennut. {e} Tarkista tikkeri tai kokeile hetken päästä uudelleen.")
        return None


st.title("Osakekuvaaja", anchor=False)
if data.DEMO:
    st.warning("Esittelytila: kurssit ovat keksittyjä.", icon="⚠️")

nakyma = st.segmented_control("Näkymä", NAKYMAT, key="nakyma", required=True, label_visibility="collapsed", width="stretch")


def jaksovalinta():
    return st.segmented_control("Aikaväli", list(JAKSOT), key="jakso", required=True, label_visibility="collapsed", width="stretch")


OHJE = "Hae nimellä. Listan ulkopuolisen osakkeen saat Yahoo Financen tikkerillä, esim. AMD."


def osakevalinta() -> str:
    vaihdot = list(NIMET)
    if st.session_state.osake not in NIMET:
        vaihdot.insert(0, st.session_state.osake)
    return st.selectbox("Osake", vaihdot, key="osake", format_func=otsikko, accept_new_options=True, on_change=siisti_osake, help=OHJE)


def nakyma_osake():
    t = osakevalinta()
    jakso = jaksovalinta()
    tulos = lataa(t)
    if not tulos:
        return
    koko, valuutta = tulos
    vuodet = JAKSOT[jakso]
    s = la.rajaa(koko, vuodet)
    v = la.pituus(s)
    if len(s) < 5:
        st.info("Historiaa on liian vähän kuvaajaan.")
        return
    tr = la.trendi(s)

    if tr:
        suunta = "alapuolella" if tr.ero < 0 else "yläpuolella"
        aste = "alhaalla" if tr.ero < 0 else "korkealla"
        st.subheader(f"{la.tila(tr.z)}: {pros(tr.ero)}", anchor=False)
        st.write(f"Kurssi on {pros(abs(tr.ero), False)} oman {vuoden(v)} trendinsä {suunta}. "
                 f"Näin {aste} se on ollut {pros(tr.osuus, False)} ajasta.")
    else:
        st.subheader(f"{pros(s.iloc[-1] / s.iloc[0] - 1)} aikavälillä", anchor=False)
        st.caption("Trendi näytetään, kun aikaväli on vähintään kolme vuotta.")
    if vuodet and v < vuodet - 0.5:
        st.caption(f"Historiaa on vain {vuosina(v)}.")

    log = st.session_state.get("log_pysyva", True)
    st.altair_chart(kaaviot.kurssikaavio(s, tr, v, log), width="stretch")
    if tr:
        st.caption("Sininen: kurssi. Katkoviiva: trendi. Harmaa alue: tavallinen vaihtelu (sisempi ±1σ, ulompi ±2σ).")

    pud = la.pudotus(s)
    with st.container(horizontal=True, gap="large"):
        st.metric(f"Kurssi {s.index[-1]:%-d.%-m.%Y}", f"{luku(s.iloc[-1])} {valuutta}", width="content")
        st.metric("Tuotto vuodessa", pros(la.vuosituotto(s)), width="content", help="Keskimäärin aikavälillä, osingot mukana.")
        st.metric("Syvin pudotus", pros(pud.min()), width="content", help="Suurin lasku huipusta pohjaan viikkokursseilla.")
        st.metric("Huipusta nyt", pros(pud.iloc[-1]), width="content")

    st.markdown("**Pudotus huipusta**")
    st.altair_chart(kaaviot.pudotuskaavio(pud, v), width="stretch")

    st.toggle("Tasaväliset prosentit (log-asteikko)", value=log, key="log",
              on_change=lambda: st.session_state.update(log_pysyva=st.session_state.log),
              help="Sama prosenttimuutos näyttää yhtä suurelta eri vuosina. Pitkällä aikavälillä yleensä selkein.")
    with st.expander("Luvut taulukkona"):
        taulu = (tr.taulu if tr else pd.DataFrame({"kurssi": s})).rename(columns={
            "kurssi": "Kurssi", "trendi": "Trendi", "ala1": "−1σ", "yla1": "+1σ", "ala2": "−2σ", "yla2": "+2σ"})
        taulu = taulu.rename_axis("Päivä").iloc[::-1].round(2)
        taulu.index = taulu.index.date
        st.dataframe(taulu, width="stretch")


def nakyma_vertaa():
    vaihdot = list(NIMET) + [t for t in st.session_state.vertailu if t not in NIMET]
    valitut = st.multiselect(f"Osakkeet (enintään {MAX_VERTAILU})", vaihdot, key="vertailu", format_func=otsikko,
                             max_selections=MAX_VERTAILU, accept_new_options=True, on_change=siisti_vertailu,
                             placeholder="Valitse osakkeita")
    jakso = jaksovalinta()
    if not valitut:
        st.info("Valitse vähintään yksi osake.")
        return
    sarjat = {}
    for t in valitut:
        if tulos := lataa(t):
            sarjat[t] = la.rajaa(tulos[0], JAKSOT[jakso])
    if not sarjat:
        return
    ind = la.indeksoi(sarjat)
    if len(ind) < 5:
        st.info("Näillä osakkeilla ei ole tarpeeksi yhteistä historiaa.")
        return
    v = la.pituus(ind.iloc[:, 0])
    paras = ind.iloc[-1].idxmax()
    st.subheader(f"100 → {ind[paras].iloc[-1]:,.0f}: {nimi(paras)}".replace(",", " "), anchor=False)
    st.write(f"Näin 100 olisi kasvanut {vuoden(v)} aikana, osingot mukana.")
    nuorin = max(sarjat, key=lambda t: sarjat[t].index[0])
    if JAKSOT[jakso] and v < JAKSOT[jakso] - 0.5 or not JAKSOT[jakso] and len(sarjat) > 1:
        st.caption(f"Vertailu alkaa {ind.index[0]:%-m/%Y}, koska {nimi(nuorin)} ei ulotu kauemmas.")
    # Nimet voivat toistua, tikkerit eivät
    nimet = [nimi(t) for t in ind.columns]
    nimet = [n if nimet.count(n) == 1 else f"{n} ({t})" for n, t in zip(nimet, ind.columns)]
    st.altair_chart(kaaviot.vertailukaavio(ind.set_axis(nimet, axis=1), v, True), width="stretch")
    st.dataframe(pd.DataFrame({
        "Osake": nimet,
        "100 → nyt": [round(ind[t].iloc[-1]) for t in ind],
        "Tuotto/v": [la.vuosituotto(ind[t]) * 100 for t in ind],
        "Syvin pudotus": [la.pudotus(ind[t]).min() * 100 for t in ind],
    }).sort_values("100 → nyt", ascending=False), hide_index=True, width="stretch", column_config={
        "Tuotto/v": st.column_config.NumberColumn(format="%.1f %%"),
        "Syvin pudotus": st.column_config.NumberColumn(format="%.0f %%")})
    st.caption("Kukin osake omassa valuutassaan, valuuttakurssien muutoksia ei ole huomioitu.")


def nakyma_etsi():
    st.write("Mitkä osakkeet ovat nyt kauimpana omasta 10 vuoden trendistään?")
    ryhmat = list(dict.fromkeys(lista.lista))
    if "ryhma_pysyva" not in st.session_state:
        st.session_state.ryhma_pysyva = ryhmat[0]
    ryhma = st.selectbox("Markkina", ryhmat, index=ryhmat.index(st.session_state.ryhma_pysyva))
    st.session_state.ryhma_pysyva = ryhma
    osa = lista[lista.lista == ryhma]
    try:
        with st.spinner(f"Haetaan {len(osa)} osaketta, tämä voi kestää hetken…"):
            sarjat = data.hae_monta(tuple(osa.tikkeri), 10)
    except data.EiDataa as e:
        st.error(f"{e} Kokeile hetken päästä uudelleen.")
        return
    rivit, lyhyet, puuttuu = [], [], []
    uusin = max(s.index[-1] for s in sarjat.values())
    for t in osa.tikkeri:
        s = sarjat.get(t)
        if s is None or (uusin - s.index[-1]).days > 21:
            puuttuu.append(t)
            continue
        s = la.rajaa(s, 10)
        tr = la.trendi(s)
        if tr is None:
            lyhyet.append(nimi(t))
            continue
        rivit.append({"tikkeri": t, "Osake": nimi(t), "Trendistä": tr.ero * 100, "σ": tr.z,
                      "Tuotto/v": la.vuosituotto(s) * 100, "Vuosia": round(la.pituus(s))})
    if rivit:
        jarj = st.segmented_control("Järjestys", ["Eniten alle", "Eniten yli"], default="Eniten alle", required=True, label_visibility="collapsed")
        df = pd.DataFrame(rivit).sort_values("σ", ascending=jarj == "Eniten alle").reset_index(drop=True)
        st.caption("Avaa osake valitsemalla rivi.")
        val = st.dataframe(df.drop(columns="tikkeri"), hide_index=True, width="stretch", height=460, on_select="rerun",
                           selection_mode="single-row", key=f"taulu_{ryhma}_{jarj}", column_config={
                               "Osake": st.column_config.TextColumn(pinned=True),
                               "Trendistä": st.column_config.NumberColumn(format="%+.0f %%", help="Kurssin ero omasta trendistä."),
                               "σ": st.column_config.NumberColumn(format="%+.1f", help="Ero suhteessa osakkeen tavalliseen vaihteluun. Alle −2 tai yli +2 on harvinaista."),
                               "Tuotto/v": st.column_config.NumberColumn(format="%.1f %%"),
                               "Vuosia": st.column_config.NumberColumn(help="Kuinka monen vuoden historiasta trendi on laskettu.")})
        if val.selection.rows:
            t = df.tikkeri[val.selection.rows[0]]
            st.button(f"Avaa {nimi(t)}", type="primary", on_click=avaa_osake, args=(t,), width="stretch")
    if lyhyet:
        st.caption(f"Alle {la.MIN_VUODET} vuoden historia: {', '.join(lyhyet)}.")
    if puuttuu:
        st.caption(f"Ei tuoreita kursseja Yahoossa: {', '.join(puuttuu)}.")


def nakyma_ruudukko():
    """Ensimmäisen version näkymä: monta kuvaajaa rinnakkain, kolme rivillä."""
    ruudut = st.session_state.ruudut
    with st.form("lisaa", border=False):
        a, b, c = st.columns([3, 1.3, 1.2], vertical_alignment="bottom")
        t = a.selectbox("Osake", list(NIMET), format_func=otsikko, accept_new_options=True, help=OHJE)
        j = b.selectbox("Aikajakso", list(RUUTUJAKSOT), index=4)
        if c.form_submit_button("Lisää kuvaaja", type="primary", width="stretch", disabled=len(ruudut) >= MAX_RUUDUT) and t:
            uusi_ruutu = (t.strip().upper(), j)
            if uusi_ruutu not in ruudut:
                ruudut.append(uusi_ruutu)
    if not ruudut:
        st.info("Valitse osake ja aikajakso ja paina **Lisää kuvaaja**.")
        return
    for i in range(0, len(ruudut), 3):
        for sarake, (t, j) in zip(st.columns(3, gap="medium"), ruudut[i:i + 3]):
            with sarake:
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.markdown(f"**{nimi(t)}** · {j}")
                    st.button("Poista", key=f"poista_{t}_{j}", type="tertiary", on_click=ruudut.remove, args=((t, j),))
                tulos = lataa(t, data.hae_paivat)
                if not tulos:
                    continue
                s = tulos[0]
                s = s[s.index >= s.index[-1] - pd.Timedelta(days=RUUTUJAKSOT[j])]
                ta = la.tasot(s)
                st.altair_chart(kaaviot.tasokaavio(s, ta.rivit(), 260), width="stretch", key=f"ruutu_{t}_{j}")
                st.caption(f"Nyt {luku(s.iloc[-1])} {tulos[1]}, keskiarvo {luku(ta.keskiarvo)}. "
                           f"z = {luku(ta.z)}, P(|Z| ≥ |z|) = {pros(ta.p, False)}. ±1σ sisällä {pros(ta.sisalla, False)} päivistä.")
    st.button("Tyhjennä kaikki", on_click=ruudut.clear)
    st.caption("P olettaa hintojen olevan normaalijakautuneita. Osakkeilla oletus pitää huonosti, joten lukua kannattaa lukea vain suuntaa antavana.")


SUOSITUKSET = {"strong_buy": "Vahva osta", "buy": "Osta", "hold": "Pidä", "underperform": "Vähennä", "sell": "Myy"}


def iso(x, valuutta: str) -> str:
    if not isinstance(x, (int, float)):
        return "–"
    for raja, nimike in ((1e12, "bilj."), (1e9, "mrd."), (1e6, "milj.")):
        if abs(x) >= raja:
            return f"{x / raja:.1f} {nimike} {valuutta}".replace(".", ",", 1)
    return f"{x:,.0f} {valuutta}".replace(",", " ")


def nakyma_yhtio():
    """Toisen version näkymä: kurssi tasoineen, yhtiön tiedot, tunnusluvut ja tulospäivät."""
    t = osakevalinta()
    j = st.segmented_control("Aikajakso", list(YHTIOJAKSOT), key="yhtiojakso", required=True, label_visibility="collapsed", width="stretch")
    tulos = lataa(t, data.hae_paivat)
    if not tulos:
        return
    paivat, valuutta = tulos
    jakso = YHTIOJAKSOT[j]
    sisainen = isinstance(jakso, tuple)
    if sisainen:
        s = lataa(t, data.hae_paivansisainen, *jakso)
    elif j == "YTD":
        s = paivat[paivat.index.year == paivat.index[-1].year]
    else:
        s = paivat[paivat.index >= paivat.index[-1] - pd.Timedelta(days=jakso)]
    if s is not None and len(s) > 1:
        rivit = la.tasot(s).rivit()
        st.altair_chart(kaaviot.tasokaavio(s, rivit, 320, sisainen), width="stretch")
        st.dataframe(pd.DataFrame([(n, f"{luku(a)} {valuutta}") for n, a in rivit], columns=["Taso", "Arvo"]), hide_index=True, width="stretch")
    elif s is not None:
        st.info("Tältä aikajaksolta on liian vähän kursseja.")

    try:
        with st.spinner("Haetaan yhtiön tietoja…"):
            d = data.hae_tiedot(t)
    except data.EiDataa as e:
        st.warning(f"Yhtiön tietoja ei saatu. {e}")
    else:
        def n(avain, loppu=""):
            x = d.get(avain)
            return f"{luku(x)}{loppu}" if isinstance(x, (int, float)) else "–"

        raha = f" {d.get('currency') or valuutta}"
        iso_raha = "GBP" if raha.strip() == "GBp" else raha.strip()  # Lontoon kurssit ovat penneinä, arvot punnissa
        peg = "pegRatio" if d.get("pegRatio") is not None else "trailingPegRatio"
        hlo = d.get("fullTimeEmployees")
        ryhmat = {
            "Yhtiö": [("Maa", d.get("country") or "–"), ("Sektori", d.get("sector") or "–"), ("Toimiala", d.get("industry") or "–"),
                      ("Markkina-arvo", iso(d.get("marketCap"), iso_raha)), ("Yritysarvo (EV)", iso(d.get("enterpriseValue"), iso_raha)),
                      ("Työntekijöitä", f"{hlo:,}".replace(",", " ") if isinstance(hlo, int) else "–")],
            "Hinta": [("Kurssi", n("currentPrice" if d.get("currentPrice") else "regularMarketPrice", raha)), ("Edellinen päätös", n("previousClose", raha)),
                      ("Päivän ylin", n("dayHigh", raha)), ("Päivän alin", n("dayLow", raha)),
                      ("52 vk ylin", n("fiftyTwoWeekHigh", raha)), ("52 vk alin", n("fiftyTwoWeekLow", raha))],
            "Tunnusluvut": [("EPS (ennuste)", n("forwardEps")), ("P/E (ennuste)", n("forwardPE")), ("PEG", n(peg)), ("Osinko/v", n("dividendRate", raha)),
                            ("Osinkotuotto", n("dividendYield", " %")), ("Analyytikot", SUOSITUKSET.get(d.get("recommendationKey"), "–"))]}
        if d.get("longName"):
            st.subheader(d["longName"], anchor=False)
        for sarake, (otsake, r) in zip(st.columns(3), ryhmat.items()):
            sarake.dataframe(pd.DataFrame(r, columns=[otsake, "Arvo"]), hide_index=True, width="stretch")

    st.markdown("**Kurssin reaktio tuloksiin**")
    try:
        with st.spinner("Haetaan tulospäiviä…"):
            ajat, sulku = data.hae_tulosajat(t)
    except data.EiDataa as e:
        st.warning(str(e))
        return
    r = la.tulosreaktiot(paivat, ajat, sulku)
    if r.empty:
        st.caption("Yahoossa ei ole tulospäiviä tälle kohteelle.")
        return
    st.altair_chart(kaaviot.tuloskaavio(r), width="stretch")
    st.dataframe(r.assign(Muutos=r.Muutos * 100), hide_index=True, width="stretch", column_config={
        "Tulospäivä": st.column_config.DateColumn(format="D.M.YYYY"), "Kurssipäivä": st.column_config.DateColumn(format="D.M.YYYY"),
        "Muutos": st.column_config.NumberColumn(format="%+.1f %%")})


{"Osake": nakyma_osake, "Vertaa": nakyma_vertaa, "Etsi": nakyma_etsi, "Ruudukko": nakyma_ruudukko, "Yhtiö": nakyma_yhtio}[nakyma]()

st.divider()
if nakyma in ("Ruudukko", "Yhtiö"):
    st.caption("Tasot on laskettu toteutuneista kursseista, joten ne eivät ennusta tulevaa. Kurssit: Yahoo Finance, osingot ja splitit huomioitu.")
else:
    st.caption("Trendi on laskettu jälkikäteen toteutuneista kursseista, joten se ei ennusta tulevaa. "
               "Osake voi olla trendinsä alla hyvästä syystä. Kurssit: Yahoo Finance, osingot ja splitit huomioitu, viikkotaso.")

uusi = {"n": nakyma, "j": st.session_state.get("jakso", "10 v"), "o": st.session_state.osake, "v": ",".join(st.session_state.vertailu),
        "k": st.session_state.get("yhtiojakso", "1kk"), "r": ",".join(f"{t}~{j}" for t, j in st.session_state.ruudut) or "-"}
if dict(st.query_params) != uusi:
    st.query_params.from_dict(uusi)
