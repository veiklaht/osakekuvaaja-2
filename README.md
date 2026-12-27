# Osakekuvaaja 3

Osakkeet pitkällä aikavälillä, puhelimella tai tietokoneella. API-avaimia ei tarvita.

- **Osake**: kurssi, pitkän aikavälin trendi ja tavallinen vaihtelu, vuosituotto ja pudotus huipusta
- **Vertaa**: enintään viisi osaketta samasta lähtöarvosta 100
- **Etsi**: markkinan osakkeet järjestettynä sen mukaan, kuinka kaukana ne ovat 10 vuoden trendistään
- **Ruudukko** (versiosta 1): monta kuvaajaa rinnakkain, keskiarvo ja ±1/±2/±3 σ
- **Yhtiö** (versiosta 2): kurssi tasoineen, yhtiön tiedot, tunnusluvut ja kurssin reaktio tuloksiin

Valinnat tallentuvat osoitteeseen, joten näkymän voi lisätä kirjanmerkkeihin.

## Käynnistys

    pip install -r requirements.txt
    streamlit run streamlit_app.py

Streamlit Community Cloudissa päätiedosto on `streamlit_app.py` ja Python 3.12 tai uudempi.

## Tiedostot

| Tiedosto | Sisältö |
|---|---|
| `streamlit_app.py` | käyttöliittymä |
| `laskenta.py` | trendi, tuotto, pudotus |
| `data.py` | haku Yahoo Financesta, välimuisti 6 tuntia |
| `kaaviot.py` | kuvaajat |
| `tikkerit.csv` | osakelista, johon voi lisätä rivejä |

Testit: `pip install pytest && pytest`. Kokeilu keksityillä kursseilla: `OSAKEKUVAAJA_DEMO=1 streamlit run streamlit_app.py`.
