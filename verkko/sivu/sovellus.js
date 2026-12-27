const $ = id => document.getElementById(id), sisus = $("sisus");
const NAKYMAT = ["Osake", "Vertaa", "Etsi", "Ruudukko", "Yhtiö", "Uutiset"];
const JAKSOT = { "1 v": 1, "5 v": 5, "10 v": 10, "20 v": 20, "Kaikki": 0 };
const RUUTUJAKSOT = { "1 kk": 30, "3 kk": 91, "6 kk": 182, "1 v": 365, "5 v": 1826, "10 v": 3652, "15 v": 5479 };
const YHTIOJAKSOT = { "1 kk": 30, "6 kk": 182, "YTD": -1, "1 v": 365, "5 v": 1826 };
const MAX = 5;
let lista = [], mista = new Map(), ajo = 0, etsi = { l: "Helsinki", j: "Eniten alle" }, log = true, ruutujakso = "5 v";
let tila_ = { n: "Osake", j: "10 v", o: "NOKIA.HE", v: ["NOKIA.HE", "SAMPO.HE", "^GSPC"], r: [["NOKIA.HE", "5 v"], ["SAMPO.HE", "5 v"], ["AAPL", "5 v"]], k: "1 kk" };

// --- Tila osoitteessa, viimeisin myös selaimen muistissa ---
function lue(h) {
  const p = new URLSearchParams(h), on = t => mista.has(t), u = { ...tila_ };
  if (NAKYMAT.includes(p.get("n"))) u.n = p.get("n");
  if (p.get("j") in JAKSOT) u.j = p.get("j");
  if (p.get("k") in YHTIOJAKSOT) u.k = p.get("k");
  if (on(p.get("o"))) u.o = p.get("o");
  if (p.has("v")) u.v = [...new Set(p.get("v").split(","))].filter(on).slice(0, MAX);
  if (p.has("r")) u.r = p.get("r").split(",").map(x => x.split("~")).filter(x => on(x[0]) && x[1] in RUUTUJAKSOT).slice(0, 12);
  return u;
}
function osoite() {
  return new URLSearchParams({ n: tila_.n, j: tila_.j, o: tila_.o, v: tila_.v.join(","), r: tila_.r.map(x => x.join("~")).join(","), k: tila_.k }).toString();
}
function aseta(m) {
  const uusiNakyma = m.n && m.n !== tila_.n;
  tila_ = { ...tila_, ...m };
  const h = osoite();
  history[uusiNakyma ? "pushState" : "replaceState"](null, "", "#" + h);
  try { localStorage.setItem("osakekuvaaja", h); } catch {}
  if (uusiNakyma) scrollTo(0, 0);
  piirra();
}
addEventListener("popstate", () => { tila_ = lue(location.hash.slice(1)); piirra(); });

// --- Omat osakkeet: vain tämän selaimen muistissa ---
let omat = [];
function lueOmat() { try { const o = JSON.parse(localStorage.getItem("osakekuvaaja-omat")); if (Array.isArray(o)) omat = [...new Set(o)].filter(t => mista.has(t)); } catch {} }
function vaihdaOma(t) {
  omat = omat.includes(t) ? omat.filter(x => x !== t) : [...omat, t];
  try { localStorage.setItem("osakekuvaaja-omat", JSON.stringify(omat)); } catch {}
  piirra();
}
// Selataan omia, kun niitä on vähintään kaksi, muuten saman markkinan osakkeita
const selattavat = () => omat.length > 1 ? omat : lista.filter(o => o.l === mista.get(tila_.o).l).map(o => o.t);
function naapuri(suunta) {
  const j = selattavat(), i = j.indexOf(tila_.o);
  return i < 0 ? j[suunta > 0 ? 0 : j.length - 1] : j[(i + suunta + j.length) % j.length];
}
{
  let alku = null;
  sisus.addEventListener("touchstart", e => {
    const t = e.touches[0];
    // Kuvaajassa sormi liikuttaa osoitinta, ja näytön reunasta puhelin palaa edelliselle sivulle
    alku = e.touches.length === 1 && ["Osake", "Yhtiö"].includes(tila_.n) && !e.target.closest(".kaavio,.taulu,.valinnat") && t.clientX > 28 && t.clientX < innerWidth - 28 ? t : null;
  }, { passive: true });
  sisus.addEventListener("touchend", e => {
    if (!alku) return;
    const t = e.changedTouches[0], x = t.clientX - alku.clientX, y = t.clientY - alku.clientY; alku = null;
    if (Math.abs(x) > 60 && Math.abs(x) > 2 * Math.abs(y)) aseta({ o: naapuri(x < 0 ? 1 : -1) });
  }, { passive: true });
}

// --- Data ---
const muisti = new Map();
function hae(t) {
  if (!muisti.has(t)) {
    const l = fetch("data/" + mista.get(t).f).then(r => { if (!r.ok) throw Error(r.status); return r.json(); })
      .then(d => ({ ...d, viikot: { d: d.viikot[0], y: d.viikot[1] }, paivat: { d: d.paivat[0], y: d.paivat[1] } }));
    l.catch(() => muisti.delete(t));
    muisti.set(t, l);
  }
  return muisti.get(t);
}
const nimi = t => mista.get(t)?.n ?? t;
const lyhyt = (s, pv) => alkaen(pv <= 366 ? s.paivat : s.viikot, viim(s.paivat.d) - pv);

// --- Apurit ---
const pros = (x, m = true) => { const a = Math.abs(x) * 100, t = nf(a, a >= 10 ? 0 : 1); return `${+t.replace(",", ".") === 0 ? "" : x < 0 ? "−" : m ? "+" : ""}${t} %`; };
const vuotta = (v, m = "vuoden") => `${nf(v, v >= 2.5 ? 0 : 1)} ${m}`;
function el(html) { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstChild; }
function valinnat(arvot, nyt, f, nimio) {
  const r = el(`<div class="valinnat" role="group" aria-label="${nimio}"></div>`);
  for (const a of arvot) { const b = el(`<button aria-pressed="${a === nyt}">${a}</button>`); b.onclick = () => f(a); r.append(b); }
  return r;
}
const taulu = (otsikot, rivit) => el(`<div class="taulu"><table><thead><tr>${otsikot.map(o => `<th>${esc(o)}</th>`).join("")}</tr></thead><tbody>${rivit.map(r => `<tr>${r.map(c => `<td>${esc(c)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`);
function osakenappi() {
  const oma = omat.includes(tila_.o), i = omat.indexOf(tila_.o);
  const r = el(`<div class="osakerivi"><button class="nuoli" aria-label="Edellinen osake">‹</button><button class="osake"><span>${esc(nimi(tila_.o))}<br><small>${esc(tila_.o)}${oma && omat.length > 1 ? ` · omat ${i + 1}/${omat.length}` : ""}</small></span><small aria-hidden="true">▾</small></button><button class="nuoli tahti" aria-pressed="${oma}" aria-label="${oma ? "Poista omista" : "Lisää omiin"}">${oma ? "★" : "☆"}</button><button class="nuoli" aria-label="Seuraava osake">›</button></div>`);
  const [ed, haku, tahti, seur] = r.children;
  ed.onclick = () => aseta({ o: naapuri(-1) }); seur.onclick = () => aseta({ o: naapuri(1) });
  haku.onclick = () => avaaHaku(o => aseta({ o })); tahti.onclick = () => vaihdaOma(tila_.o);
  for (const x of [1, -1]) hae(naapuri(x)).catch(() => {}); // naapurit valmiiksi, jotta selaus on heti nopeaa
  return r;
}
const INDEKSI = { Helsinki: "^OMXH25", USA: "^GSPC" };
function vertailupari(t) {
  const i = INDEKSI[mista.get(t).l] || (t === "^STOXX50E" ? "^GSPC" : "^STOXX50E");
  return [t, i].filter(x => mista.has(x));
}

// --- Haku ---
let hakuvalinta;
function avaaHaku(f) { hakuvalinta = f; $("hakukentta").value = ""; tulokset(); $("haku").showModal(); $("tulokset").scrollTop = 0; $("hakukentta").focus(); }
const pelkka = s => s.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "");
function tulokset() {
  const q = pelkka($("hakukentta").value.trim()), r = $("tulokset"); r.replaceChildren();
  let l = "", n = 0;
  const rivi = o => { const b = el(`<button class="rivi"><span>${omat.includes(o.t) ? "★ " : ""}${esc(o.n)}</span><small>${esc(o.t)}</small></button>`); b.onclick = () => { $("haku").close(); hakuvalinta(o.t); }; return b; };
  if (!q && omat.length) r.append(el("<h4>Omat</h4>"), ...omat.map(t => rivi(mista.get(t))));
  for (const o of lista) {
    if (q && !pelkka(o.n + " " + o.t).includes(q)) continue;
    if (o.l !== l) r.append(el(`<h4>${esc(l = o.l)}</h4>`));
    r.append(rivi(o)); n++;
  }
  if (!n) r.append(el(`<p class="hiljaa" style="margin-top:16px">Ei löytynyt. Uusia osakkeita voi lisätä GitHubissa tiedostoon tikkerit.csv.</p>`));
}
$("hakukentta").oninput = tulokset; $("sulje").onclick = () => $("haku").close();
$("haku").onclick = e => { if (e.target === $("haku")) $("haku").close(); };

// --- Näkymät. Palauttavat elementit; kuvaajat piirretään vasta kun ne ovat sivulla ---
async function osake(ulos, piirto) {
  const o = tila_.o; ulos.append(osakenappi(), valinnat(Object.keys(JAKSOT), tila_.j, j => aseta({ j }), "Aikaväli"));
  const d = await hae(o), s = rajaa(d.viikot, JAKSOT[tila_.j]), v = pituus(s), tr = trendi(s);
  if (tr) ulos.append(el(`<h2>${tila(tr.z)}: ${pros(tr.ero)}</h2>`),
    el(`<p>Kurssi on ${pros(Math.abs(tr.ero), false)} oman ${vuotta(v)} trendinsä ${tr.ero < 0 ? "alapuolella" : "yläpuolella"}. Näin ${tr.ero < 0 ? "alhaalla" : "korkealla"} se on ollut ${pros(tr.osuus, false)} ajasta.</p>`));
  else ulos.append(el(`<h2>${pros(viim(s.y) / s.y[0] - 1)} aikavälillä</h2>`), el(`<p class="hiljaa">Trendi näytetään, kun aikaväli on vähintään kolme vuotta.</p>`));
  if (JAKSOT[tila_.j] && v < JAKSOT[tila_.j] - .5) ulos.append(el(`<p class="hiljaa">Historiaa on vain ${vuotta(v, "vuotta")}.</p>`));
  const k = el("<div></div>"), viivat = [{ y: s.y, vari: "--s1", nimi: "Kurssi" }];
  if (tr) viivat.unshift({ y: tr.taso(0), vari: "--t0", nimi: "Trendi", katko: true });
  ulos.append(k);
  piirto.push(() => kaavio(k, { d: s.d, viivat, alueet: tr ? [[tr.taso(-2), tr.taso(2), .13], [tr.taso(-1), tr.taso(1), .18]] : [], log, h: 340, kuvaus: `${nimi(o)}, kurssi ja trendi` }));
  if (tr) ulos.append(el(`<p class="hiljaa">Katkoviiva on trendi, harmaa alue tavallinen vaihtelu (sisempi ±1σ, ulompi ±2σ).</p>`));
  const p = pudotus(s);
  ulos.append(el(`<dl class="luvut"><div><dt>Kurssi ${pvm(viim(s.d))}</dt><dd>${nf(viim(s.y), 2)} ${esc(d.valuutta)}</dd></div><div><dt>Tuotto vuodessa, osingot mukana</dt><dd>${pros(vuosituotto(s))}</dd></div><div><dt>Syvin pudotus</dt><dd>${pros(Math.min(...p))}</dd></div><div><dt>Huipusta nyt</dt><dd>${pros(viim(p))}</dd></div></dl>`));
  const k2 = el("<div></div>"); ulos.append(el("<h3>Pudotus huipusta</h3>"), k2);
  piirto.push(() => kaavio(k2, { d: s.d, viivat: [{ y: p, vari: "--s1", nimi: "Huipusta", alue: true }], h: 160, nolla: true, muoto: x => `${nf(x * 100)} %`, kuvaus: "Pudotus huipusta" }));
  const b = el(`<button class="linkki">${log ? "Näytä tavallinen asteikko" : "Näytä log-asteikko (tasaväliset prosentit)"}</button>`); b.onclick = () => { log = !log; piirra(); };
  const dt = el("<details><summary>Luvut taulukkona</summary></details>");
  dt.ontoggle = () => { if (dt.children.length > 1) return; const m = tr ? [0, 1, -1, 2, -2].map(tr.taso) : []; const t = taulu(["Päivä", "Kurssi", ...(tr ? ["Trendi", "+1σ", "−1σ", "+2σ", "−2σ"] : [])], s.d.map((x, i) => [pvm(x), nf(s.y[i], 2), ...m.map(y => nf(y[i], 2))]).reverse()); t.classList.add("rulla"); dt.append(t); };
  const vb = el(`<button class="siru">Vertaa: ${esc(vertailupari(o).map(nimi).join(" ja "))}</button>`); vb.onclick = () => aseta({ n: "Vertaa", v: vertailupari(o) });
  ulos.append(el('<div class="sirut"></div>'), b, dt); ulos.querySelector(".sirut").append(vb);
}
async function vertaa(ulos, piirto) {
  const sirut = el('<div class="sirut"></div>');
  tila_.v.forEach((t, i) => { const b = el(`<button class="siru" aria-label="Poista ${esc(nimi(t))}"><i style="background:var(--s${i + 1})"></i>${esc(nimi(t))} ✕</button>`); b.onclick = () => aseta({ v: tila_.v.filter(x => x !== t) }); sirut.append(b); });
  if (tila_.v.length < MAX) { const b = el('<button class="siru paa">Lisää osake</button>'); b.onclick = () => avaaHaku(t => aseta({ v: [...new Set([...tila_.v, t])] })); sirut.append(b); }
  ulos.append(sirut, valinnat(Object.keys(JAKSOT), tila_.j, j => aseta({ j }), "Aikaväli"));
  if (!tila_.v.length) return ulos.append(el("<p>Lisää vähintään yksi osake.</p>"));
  const sarjat = (await Promise.all(tila_.v.map(hae))).map(d => rajaa(d.viikot, JAKSOT[tila_.j])), ind = indeksoi(sarjat);
  if (ind.d.length < 5) return ulos.append(el("<p>Näillä osakkeilla ei ole tarpeeksi yhteistä historiaa.</p>"));
  const ind0 = tila_.v.filter(t => mista.get(t).l === "Indeksit" && t !== "^GDAXI"); // DAX on tuottoindeksi, muut hintaindeksejä
  const v = pituus(ind), rivit = tila_.v.map((t, i) => ({ t, i, y: ind.y[i] })).sort((a, b) => viim(b.y) - viim(a.y));
  ulos.append(el(`<h2>100 → ${nf(viim(rivit[0].y))}: ${esc(nimi(rivit[0].t))}</h2>`), el(`<p>Näin 100 olisi kehittynyt ${vuotta(v)} aikana${ind0.length ? "" : ", osingot mukana"}.</p>`));
  if (ind0.length) ulos.append(el(`<p class="hiljaa">Osakkeissa ovat osingot mukana, mutta ${esc(ind0.map(nimi).join(", "))} on ilman osinkoja. Indeksin todellinen tuotto on siis ollut parempi kuin kuvassa.</p>`));
  const nuorin = sarjat.reduce((a, s, i) => s.d[0] > sarjat[a].d[0] ? i : a, 0);
  if (sarjat.length > 1 && (!JAKSOT[tila_.j] || v < JAKSOT[tila_.j] - .5)) ulos.append(el(`<p class="hiljaa">Vertailu alkaa ${pvm(ind.d[0])}, koska ${esc(nimi(tila_.v[nuorin]))} ei ulotu kauemmas.</p>`));
  const k = el("<div></div>"); ulos.append(k);
  piirto.push(() => kaavio(k, { d: ind.d, viivat: tila_.v.map((t, i) => ({ y: ind.y[i], vari: `--s${i + 1}`, nimi: nimi(t) })), log: true, h: 360, des: 0, kuvaus: "Osakkeiden vertailu, alku 100" }));
  ulos.append(taulu(["Osake", "Nyt", "Tuotto/v", "Syvin pudotus"], rivit.map(r => [nimi(r.t), nf(viim(r.y)), pros(vuosituotto({ d: ind.d, y: r.y })), pros(Math.min(...pudotus(r)))])),
    el('<p class="hiljaa">Kukin osake omassa valuutassaan, valuuttakurssien muutoksia ei ole huomioitu.</p>'));
}
async function etsinakyma(ulos) {
  ulos.append(el("<h2>Kauimpana 10 vuoden trendistä</h2>"));
  const s = el(`<select aria-label="Markkina">${["Omat", ...new Set(lista.map(o => o.l))].map(l => `<option ${l === etsi.l ? "selected" : ""}>${esc(l)}</option>`).join("")}</select>`);
  s.onchange = () => { etsi.l = s.value; try { localStorage.setItem("osakekuvaaja-markkina", etsi.l); } catch {} piirra(); };
  const r = el('<div class="lisays"></div>'); r.append(s);
  ulos.append(r, valinnat(["Eniten alle", "Eniten yli"], etsi.j, j => { etsi.j = j; piirra(); }, "Järjestys"));
  const osa = etsi.l === "Omat" ? omat.map(t => mista.get(t)) : lista.filter(o => o.l === etsi.l);
  if (!osa.length) return ulos.append(el("<p>Omia osakkeita ei ole vielä. Avaa osake ja paina tähteä ☆, niin se tulee tähän listaan.</p>"));
  const uusin = Math.max(...osa.map(o => o.vika)), tuore = osa.filter(o => uusin - o.vika <= 21);
  const k = etsi.j === "Eniten alle" ? 1 : -1, rivit = tuore.filter(o => "z" in o).sort((a, b) => k * (a.z - b.z));
  const t = taulu(["Osake", "Trendistä", "σ", "Tuotto/v"], rivit.map(o => [o.n, pros(o.ero), (o.z < 0 ? "−" : "+") + nf(Math.abs(o.z), 1), pros(o.tuotto)]));
  t.querySelectorAll("tbody tr").forEach((tr, i) => { const b = el(`<button>${esc(rivit[i].n)}</button>`); b.onclick = () => aseta({ n: "Osake", o: rivit[i].t, j: "10 v" }); tr.firstChild.replaceChildren(b); });
  ulos.append(t, el('<p class="hiljaa">σ kertoo eron suhteessa osakkeen tavalliseen vaihteluun. Alle −2 tai yli +2 on harvinaista.</p>'));
  const lyh = rivit.filter(o => o.vuosia < 9.5).map(o => `${o.n} (${nf(o.vuosia)} v)`), ei = tuore.filter(o => !("z" in o)).map(o => o.n), vanha = osa.filter(o => uusin - o.vika > 21).map(o => o.n);
  for (const [n, x] of [["Trendi lyhyemmästä historiasta", lyh], ["Alle 3 vuoden historia, ei mukana", ei], ["Ei tuoreita kursseja", vanha]]) if (x.length) ulos.append(el(`<p class="hiljaa">${n}: ${esc(x.join(", "))}.</p>`));
}
async function ruudukko(ulos, piirto) {
  const r = el('<div class="lisays"></div>'), s = el(`<select aria-label="Aikajakso">${Object.keys(RUUTUJAKSOT).map(j => `<option ${j === ruutujakso ? "selected" : ""}>${j}</option>`).join("")}</select>`);
  s.onchange = () => ruutujakso = s.value;
  const b = el(`<button class="siru paa" ${tila_.r.length >= 12 ? "disabled" : ""}>Lisää kuvaaja</button>`);
  b.onclick = () => avaaHaku(t => { if (!tila_.r.some(x => x[0] === t && x[1] === ruutujakso)) aseta({ r: [...tila_.r, [t, ruutujakso]] }); });
  r.append(s, b);
  if (tila_.r.length) { const p = el('<button class="siru">Tyhjennä kaikki</button>'); p.onclick = () => aseta({ r: [] }); r.append(p); }
  ulos.append(r);
  if (!tila_.r.length) return ulos.append(el("<p>Valitse aikajakso ja lisää ensimmäinen kuvaaja.</p>"));
  const g = el('<div class="ruudukko"></div>'); ulos.append(g);
  const datat = await Promise.all(tila_.r.map(x => hae(x[0]).catch(() => null)));
  tila_.r.forEach(([t, j], i) => {
    const ruutu = el(`<section><div class="otsake"><b>${esc(nimi(t))} · ${j}</b><button aria-label="Poista ${esc(nimi(t))} ${j}">Poista</button></div></section>`), k = el("<div></div>");
    ruutu.querySelector("button").onclick = () => aseta({ r: tila_.r.filter((_, x) => x !== i) }); g.append(ruutu);
    const d = datat[i]; if (!d) return ruutu.append(el("<p>Kurssit eivät latautuneet.</p>"));
    const y = lyhyt(d, RUUTUJAKSOT[j]), ta = tasot(y.y); ruutu.append(k);
    piirto.push(() => kaavio(k, { d: y.d, viivat: [{ y: y.y, vari: "--s1", nimi: "Kurssi" }], tasot: ta.rivit, h: 250, kuvaus: `${nimi(t)} ${j}` }));
    ruutu.append(el(`<p class="hiljaa">Nyt ${nf(viim(y.y), 2)} ${esc(d.valuutta)}, keskiarvo ${nf(ta.ka, 2)}. z = ${nf(ta.z, 2)}, P(|Z| ≥ |z|) = ${pros(ta.p, false)}. ±1σ sisällä ${pros(ta.sisalla, false)} ajasta.</p>`));
  });
  ulos.append(el('<p class="hiljaa" style="margin-top:16px">P olettaa hintojen olevan normaalijakautuneita. Osakkeilla oletus pitää huonosti, joten luku on vain suuntaa antava.</p>'));
}
const SUOSITUS = { strong_buy: "Vahva osta", buy: "Osta", hold: "Pidä", underperform: "Vähennä", sell: "Myy" };
async function yhtio(ulos, piirto) {
  ulos.append(osakenappi(), valinnat(Object.keys(YHTIOJAKSOT), tila_.k, k => aseta({ k }), "Aikajakso"));
  const d = await hae(tila_.o), t = d.tiedot, v = YHTIOJAKSOT[tila_.k], vika = new Date(viim(d.paivat.d) * 864e5);
  const s = v < 0 ? alkaen(d.paivat, Date.UTC(vika.getUTCFullYear(), 0, 1) / 864e5) : lyhyt(d, v), ta = tasot(s.y), k = el("<div></div>"), raha = " " + d.valuutta;
  ulos.append(el(`<h2>${esc(t.longName || nimi(tila_.o))}</h2>`), k); piirto.push(() => kaavio(k, { d: s.d, viivat: [{ y: s.y, vari: "--s1", nimi: "Kurssi" }], tasot: ta.rivit, h: 320, kuvaus: "Kurssi ja σ-tasot" }));
  const n = (a, l = "") => typeof t[a] === "number" ? nf(t[a], 2) + l : "–", iso = a => { const x = t[a]; if (typeof x !== "number") return "–"; const [r, m] = [[1e12, "bilj."], [1e9, "mrd."], [1e6, "milj."], [1, ""]].find(q => Math.abs(x) >= q[0]) || [1, ""]; return `${nf(x / r, r > 1 ? 1 : 0)} ${m} ${d.valuutta === "GBp" ? "GBP" : d.valuutta}`.replace("  ", " "); };
  const g = el('<div class="palstat"></div>');
  g.append(taulu(["Taso", "Arvo"], ta.rivit.map(r => [r[0], nf(r[1], 2) + raha])),
    taulu(["Hinta", ""], [["Kurssi", nf(viim(d.paivat.y), 2) + raha], ["Edellinen päätös", n("previousClose", raha)], ["Päivän ylin", n("dayHigh", raha)], ["Päivän alin", n("dayLow", raha)], ["52 vk ylin", n("fiftyTwoWeekHigh", raha)], ["52 vk alin", n("fiftyTwoWeekLow", raha)]]),
    taulu(["Yhtiö", ""], [["Maa", t.country || "–"], ["Sektori", t.sector || "–"], ["Toimiala", t.industry || "–"], ["Markkina-arvo", iso("marketCap")], ["Yritysarvo (EV)", iso("enterpriseValue")], ["Työntekijöitä", t.fullTimeEmployees ? nf(t.fullTimeEmployees) : "–"]]),
    taulu(["Tunnusluvut", ""], [["EPS (ennuste)", n("forwardEps")], ["P/E (ennuste)", n("forwardPE")], ["PEG", n("trailingPegRatio")], ["Osinko/v", n("dividendRate", raha)], ["Osinkotuotto", n("dividendYield", " %")], ["Analyytikot", SUOSITUS[t.recommendationKey] || "–"]]));
  ulos.append(g, el("<h3>Kurssin reaktio tuloksiin</h3>"));
  if (!d.tulokset.length) return ulos.append(el('<p class="hiljaa">Tulospäiviä ei ole saatavilla.</p>'));
  const p = el("<div></div>"); ulos.append(p, taulu(["Tulospäivä", "Kurssipäivä", "Muutos"], d.tulokset.map(r => [pvm(r[0]), pvm(r[1]), pros(r[2])])));
  piirto.push(() => pylvaat(p, [...d.tulokset].reverse().map(r => { const q = new Date(r[0] * 864e5); return [`${q.getUTCMonth() + 1}/${String(q.getUTCFullYear()).slice(2)}`, r[2], `${pvm(r[1])}: ${pros(r[2])}`]; })));
}

let uutisdata;
function haeUutiset() {
  uutisdata ||= fetch("data/uutiset.json").then(r => { if (!r.ok) throw Error(r.status); return r.json(); });
  uutisdata.catch(() => uutisdata = null);
  return uutisdata;
}
async function uutisnakyma(ulos) {
  ulos.append(el("<h2>Omien osakkeiden uutiset</h2>"));
  const yhtiot = omat.filter(t => !["ETF:t", "Indeksit"].includes(mista.get(t).l));
  if (!yhtiot.length) return ulos.append(el("<p>Lisää ensin omia osakkeita: avaa osake ja paina tähteä ☆. Niiden uutiset kootaan tähän.</p>"));
  const data = await haeUutiset(), rivit = new Map();
  for (const t of yhtiot) for (const [aika, otsikko, lahde, url] of data[t] || []) {
    if (!url.startsWith("https://")) continue;
    if (rivit.has(url)) rivit.get(url).t.push(t); else rivit.set(url, { aika, otsikko, lahde, url, t: [t] });
  }
  const lista_ = [...rivit.values()].sort((a, b) => b.aika.localeCompare(a.aika)).slice(0, 40);
  for (const u of lista_) ulos.append(el(`<a class="uutinen" href="${esc(u.url)}" target="_blank" rel="noopener noreferrer"><small>${esc(u.t.map(nimi).join(", "))}</small><b lang="en">${esc(u.otsikko)}</b><small>${esc(u.lahde)}${u.lahde ? " · " : ""}${new Date(u.aika).toLocaleDateString("fi-FI")}</small></a>`));
  if (!lista_.length) ulos.append(el("<p>Omista osakkeistasi ei ole tuoreita englanninkielisiä otsikoita.</p>"));
  else ulos.append(el('<p class="hiljaa" style="margin-top:12px">Otsikot tulevat Yahoo Financesta ja päivittyvät arki-iltaisin. Mukana ovat vain otsikot, joissa yhtiö mainitaan. Osa on mielipidekirjoituksia.</p>'));
  const s = el('<div class="sirut"></div>');
  for (const t of yhtiot) s.append(el(`<a class="siru" href="https://news.google.com/search?${esc(new URLSearchParams({ q: `"${nimi(t).replace(/\s*\(.*?\)|\s+[ABRKV]$/g, "")}" osake`, hl: "fi", gl: "FI", ceid: "FI:fi" }))}" target="_blank" rel="noopener noreferrer">${esc(nimi(t))} ↗</a>`));
  ulos.append(el("<h3>Suomenkieliset uutiset</h3>"), el('<p class="hiljaa">Avaa yhtiön tuoreet uutiset Google Uutisissa.</p>'), s);
}

async function piirra() {
  const nro = ++ajo, nav = $("nakymat"); nav.replaceChildren();
  for (const n of NAKYMAT) { const b = el(`<button ${n === tila_.n ? 'aria-current="page"' : ""}>${n}</button>`); b.onclick = () => aseta({ n }); nav.append(b); }
  document.body.classList.toggle("levea", tila_.n === "Ruudukko");
  const ulos = document.createDocumentFragment(), piirto = [];
  try { await { Osake: osake, Vertaa: vertaa, Etsi: etsinakyma, Ruudukko: ruudukko, Yhtiö: yhtio, Uutiset: uutisnakyma }[tila_.n](ulos, piirto); }
  catch (e) { console.error(e); ulos.append(el('<p class="huomio">Kurssit eivät latautuneet. Tarkista verkkoyhteys ja kokeile uudelleen.</p>')); }
  if (nro !== ajo) return;
  sisus.replaceChildren(ulos); piirto.forEach(f => f());
  $("alaviite").textContent = "Luvut on laskettu toteutuneista kursseista, eivätkä ne ennusta tulevaa. Kurssit: Yahoo Finance, osingot ja splitit huomioitu. Ei sijoitusneuvontaa.";
}
fetch("data/lista.json").then(r => { if (!r.ok) throw Error(r.status); return r.json(); }).then(d => {
  lista = d.osakkeet; mista = new Map(lista.map(o => [o.t, o]));
  $("paivitetty").textContent = d.demo ? "Esittelytila: keksityt kurssit" : `Kurssit haettu ${new Date(d.paivitetty).toLocaleDateString("fi-FI")}`;
  lueOmat(); try { const m = localStorage.getItem("osakekuvaaja-markkina"); if (m === "Omat" || lista.some(o => o.l === m)) etsi.l = m; } catch {}
  if (!mista.has(tila_.o)) tila_.o = lista[0].t;
  tila_.v = tila_.v.filter(t => mista.has(t)); tila_.r = tila_.r.filter(x => mista.has(x[0]));
  let h = location.hash.slice(1); if (!h) try { h = localStorage.getItem("osakekuvaaja") || ""; } catch {}
  tila_ = lue(h); piirra();
}).catch(e => { console.error(e); sisus.innerHTML = '<p class="huomio">Osakelista ei latautunut. Päivitä sivu hetken päästä.</p>'; });
