"""Hakee pörssien yhtiölistat Yahoosta. tikkerit.csv täydentää: selkeät nimet, käsin valitut vertailukorit, ETF:t ja indeksit."""
import re
import time

# lista: (alue, pörssit, markkina-arvon alaraja paikallisessa valuutassa)
PORSSIT = {
    "Helsinki": [("fi", ["HEL"], None)],
    "Tukholma": [("se", ["STO"], None)],
    "Norja ja Tanska": [("no", ["OSL"], None), ("dk", ["CPH"], None)],
    "USA": [("us", ["NMS", "NYQ"], 1e10)],
    "Muu Eurooppa": [("de", ["GER"], 5e9), ("fr", ["PAR"], 5e9), ("nl", ["AMS"], 5e9), ("it", ["MIL"], 5e9), ("es", ["MCE"], 5e9),
                     ("gb", ["LSE"], 5e9), ("ch", ["EBS"], 5e9)]}
EI_YHTIO = re.compile(r"\b(BULL|BEAR|ETN|ETF|ETC|UCITS|FRN|Fund|Tracker|Warrant|Certificate|Invest(eringsforening\w*)?\s.*(Akk|KL|Aktier|Obligationer)|Depositary Shares.*Preferred|Preferred|Notes due)\b|%|\bAVA-", re.I)
YHTIOMUOTO = re.compile(r"\b(Oyj|Abp|Oy|AB|ASA|AS|A/S|plc|SE|AG|N\.?V\.?|S\.?A\.?|Ltd|Limited|Corp(oration)?|Inc|Holding|Group)\b", re.I)
SAKSA = re.compile(r"\b(SE|AG|KGaA|GmbH|Aktiengesellschaft)\b", re.I)
LOPUT = re.compile(r"[\s,]*(\((publ|Publ|PUBL|The)\)|\bOyj(\s+Abp)?|\bAbp|\bOy|\bAB|\bASA|\bAS|\bA/S|\b[Pp]lc|\bp\.l\.c\.|\bNV|\bP\.?L\.?C\.?|\bInc\.?|\bIncorporated|\bCorporation|\bCorp\.?|\bCompany|\bCo\.|\bLtd\.?|\bLimited|\bN\.V\.|\bS\.p\.A\.|\bS\.A\.|\bSociété anonyme|\bSE|\bAG|\bAktiengesellschaft|\bSA|\bHoldings?)$")


def siisti_nimi(n: str) -> str:
    n = re.sub(r"\s+", " ", n.replace("(publ)", "")).strip()
    while len(u := LOPUT.sub("", n).strip(" ,&-")) >= 2 and u != n:
        n = u
    return re.sub(r"^The ", "", n)


def avain(n: str) -> str:
    """Sama yhtiö eri pörsseissä tai osakesarjoissa saa saman avaimen."""
    return re.sub(r"[^a-z0-9]", "", siisti_nimi(n).lower())


def kelpaa(x: dict, lista: str) -> bool:
    nimi, t = x.get("longName") or x.get("shortName") or "", x["symbol"]
    if not nimi or x.get("quoteType") != "EQUITY" or EI_YHTIO.search(nimi) or EI_YHTIO.search(t):
        return False
    if not x.get("marketCap") and not (YHTIOMUOTO.search(nimi) and (lista == "Helsinki" or x.get("averageDailyVolume3Month"))):
        return False
    if t.endswith(".DE") and not SAKSA.search(nimi):  # Frankfurtissa noteerataan myös satoja ulkomaisia yhtiöitä
        return False
    if re.search(r"-(BTA|BTU|TO|TR|UR)\b|-BTA-|-P[A-Z]?$", t):  # merkintäoikeudet, optiot ja etuoikeutetut
        return False
    if t.endswith(".L") and (x.get("currency") != "GBp" or t[0].isdigit() or (x.get("marketCap") or 0) < 5e9):  # Yahoon raja on Lontoossa penneinä
        return False
    return True


def seulo(raaka: dict[str, list[dict]], omat: list[dict], vanhat: list[dict]) -> list[dict]:
    """Yksi rivi yhtiötä kohti: {t, n, l, b, valuutta}. Käsin lisätyt ensin, sitten aiemmin valittu listaus, sitten vaihdetuin."""
    tulos, nahty, on = [], set(), {o["tikkeri"] for o in omat}
    pitka = {x["symbol"]: x.get("longName") or x.get("shortName") or "" for v in raaka.values() for x in v}
    valuutat = {x["symbol"]: x.get("currency") for v in raaka.values() for x in v}
    for o in omat:
        tulos.append({"t": o["tikkeri"], "n": o["nimi"], "l": o["lista"], "b": o["kori"], "valuutta": valuutat.get(o["tikkeri"])})
        if o["lista"] not in ("ETF:t", "Indeksit"):
            nahty |= {avain(pitka.get(o["tikkeri"]) or o["nimi"])}
    ennen = {v["t"] for v in vanhat}
    ehdokkaat = [(x, l) for l, v in raaka.items() for x in v if x["symbol"] not in on and kelpaa(x, l)]
    # Ryhmitellään yhtiöittäin, ja kustakin valitaan yksi listaus
    parhaat = {}
    for i, (x, l) in enumerate(ehdokkaat):
        k = avain(x.get("longName") or x.get("shortName"))
        if not k or k in nahty:
            continue
        p = (x["symbol"] in ennen, x.get("averageDailyVolume3Month") or 0)
        if k not in parhaat or p > parhaat[k][0]:
            parhaat[k] = (p, x, l, min(i, parhaat[k][3]) if k in parhaat else i)
    for _, x, l, _i in sorted(parhaat.values(), key=lambda q: q[3]):
        tulos.append({"t": x["symbol"], "n": siisti_nimi(x.get("longName") or x["shortName"]), "l": l, "b": "", "valuutta": x.get("currency")})
    return tulos


def hae_porssit() -> dict[str, list[dict]]:
    """Kaikki pörssit tai vain ne, joiden haku onnistui kokonaan."""
    import yfinance as yf
    from yfinance import EquityQuery as Q

    ulos = {}
    for lista, osat in PORSSIT.items():
        rivit, ehja = [], True
        for alue, porssit, raja in osat:
            ehdot = [Q("eq", ["region", alue]), Q("is-in", ["exchange", *porssit])]
            if raja:
                ehdot.append(Q("gt", ["intradaymarketcap", raja]))
            alku, yht = 0, 1
            while alku < yht:
                for yritys in range(3):
                    try:
                        d = yf.screen(Q("and", ehdot), offset=alku, size=250, sortField="intradaymarketcap", sortAsc=False)
                        break
                    except Exception as e:
                        print(f"  {lista} {alue} {alku}: {type(e).__name__}", flush=True)
                        d = None
                        time.sleep(5 * (yritys + 1))
                if not d or not d.get("quotes"):
                    ehja = False
                    break
                rivit += d["quotes"]
                yht, alku = d.get("total", 0), alku + 250
                time.sleep(0.4)
        print(f"{lista}: {len(rivit)} arvopaperia{'' if ehja else ' (vajaa, käytetään aiempaa listaa)'}", flush=True)
        if ehja:
            ulos[lista] = rivit
    return ulos


# Yahoon toimiala -> vertailukori, kun koria ei ole valittu käsin
KORIT = {
    "Sähköyhtiöt": "Utilities - Diversified|Utilities - Independent Power Producers|Utilities - Regulated Electric|Utilities - Renewable",
    "Kaasu- ja vesiyhtiöt": "Utilities - Regulated Gas|Utilities - Regulated Water",
    "Öljy ja polttoaineet": "Oil & Gas Integrated|Oil & Gas Refining & Marketing|Oil & Gas E&P|Oil & Gas Midstream",
    "Öljynporaus ja -palvelut": "Oil & Gas Drilling|Oil & Gas Equipment & Services", "Kivihiili ja uraani": "Thermal Coal|Uranium|Coking Coal",
    "Kaivokset ja teräs": "Aluminum|Copper|Gold|Other Industrial Metals & Mining|Other Precious Metals & Mining|Silver|Steel|Metal Fabrication",
    "Kemia": "Chemicals|Specialty Chemicals|Agricultural Inputs", "Rakennusmateriaalit": "Building Materials",
    "Metsä ja pakkaukset": "Lumber & Wood Production|Paper & Paper Products|Packaging & Containers",
    "Media": "Advertising Agencies|Broadcasting|Publishing|Entertainment", "Pelit": "Electronic Gaming & Multimedia",
    "Rahapelit": "Gambling|Resorts & Casinos", "Internetpalvelut": "Internet Content & Information", "Verkkokaupat": "Internet Retail", "Teleoperaattorit": "Telecom Services",
    "Vaatteet ja jalkineet": "Apparel Manufacturing|Apparel Retail|Footwear & Accessories|Textile Manufacturing", "Luksus": "Luxury Goods",
    "Autokauppa": "Auto & Truck Dealerships", "Autonvalmistajat": "Auto Manufacturers|Recreational Vehicles", "Autonosat ja renkaat": "Auto Parts",
    "Vähittäiskauppa": "Department Stores|Discount Stores|Grocery Stores|Home Improvement Retail|Specialty Retail|Food Distribution|Pharmaceutical Retailers",
    "Kodin ja vapaa-ajan tuotteet": "Furnishings, Fixtures & Appliances|Leisure", "Asuntorakentajat": "Residential Construction",
    "Matkailu ja ravintolat": "Lodging|Restaurants|Travel Services", "Koulutus ja henkilöpalvelut": "Personal Services|Education & Training Services",
    "Elintarvikkeet ja juomat": "Beverages - Brewers|Beverages - Non-Alcoholic|Beverages - Wineries & Distilleries|Confectioners|Packaged Foods",
    "Alkutuotanto ja kalankasvatus": "Farm Products", "Päivittäiset kulutustavarat": "Household & Personal Products|Tobacco",
    "Varainhoito": "Asset Management|Capital Markets", "Maksaminen ja pörssit": "Credit Services|Financial Data & Stock Exchanges",
    "Sijoitusyhtiöt": "Financial Conglomerates", "Vakuutus": "Insurance - Diversified|Insurance - Life|Insurance - Property & Casualty|Insurance - Reinsurance|Insurance - Specialty|Insurance Brokers",
    "Pienet lääke- ja terveysyhtiöt": "Biotechnology|Drug Manufacturers - Specialty & Generic", "Suuret lääkeyhtiöt": "Drug Manufacturers - General",
    "Terveyspalvelut": "Healthcare Plans|Medical Care Facilities|Medical Distribution",
    "Terveysteknologia": "Medical Devices|Medical Instruments & Supplies|Diagnostics & Research|Health Information Services",
    "Puolustus ja ilmailu": "Aerospace & Defense", "Liikenne ja logistiikka": "Airlines|Airports & Air Services|Integrated Freight & Logistics|Trucking|Railroads",
    "Varustamot": "Marine Shipping", "Hissit ja rakennustekniikka": "Building Products & Equipment", "Monialayhtiöt": "Conglomerates",
    "Yrityspalvelut": "Consulting Services|Security & Protection Services|Specialty Business Services|Staffing & Employment Services|Waste Management|Rental & Leasing Services|Business Equipment & Supplies",
    "Sähkötekniikka": "Electrical Equipment & Parts|Solar", "Rakentaminen ja suunnittelu": "Engineering & Construction|Infrastructure Operations",
    "Konepajat ja työkoneet": "Farm & Heavy Construction Machinery|Specialty Industrial Machinery|Tools & Accessories|Pollution & Treatment Controls",
    "Tukkukauppa": "Industrial Distribution|Electronics & Computer Distribution",
    "Kiinteistöt": "REIT - Diversified|REIT - Healthcare Facilities|REIT - Hotel & Motel|REIT - Industrial|REIT - Mortgage|REIT - Office|REIT - Residential|REIT - Retail|REIT - Specialty|Real Estate Services|Real Estate - Development|Real Estate - Diversified",
    "Verkkolaitteet": "Communication Equipment", "Tietokoneet ja kuluttajaelektroniikka": "Computer Hardware|Consumer Electronics",
    "Elektroniikka ja mittaus": "Electronic Components|Scientific & Technical Instruments", "IT-palvelut": "Information Technology Services",
    "Puolijohteet": "Semiconductor Equipment & Materials|Semiconductors", "Ohjelmistot": "Software - Application|Software - Infrastructure"}
TOIMIALA = {t: k for k, v in KORIT.items() for t in v.split("|")}


def kori(tikkeri: str, toimiala: str | None) -> str:
    if not toimiala:
        return ""
    toimiala = re.sub(r"\s*[—–]\s*", " - ", toimiala)
    if toimiala.startswith("Banks") or toimiala == "Mortgage Finance":
        return "Pohjoismaiset pankit" if tikkeri.endswith((".HE", ".ST", ".CO", ".OL")) else "Kansainväliset suurpankit"
    return TOIMIALA.get(toimiala, "")
