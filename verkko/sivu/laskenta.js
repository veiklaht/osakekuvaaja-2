// Samat kaavat kuin laskenta.py:ssä. Sarja on {d: [päiviä 1.1.1970 alkaen], y: [hinta]}.
const VUOSI = 365.25;
const viim = a => a[a.length - 1];
const pituus = s => s.d.length > 1 ? (viim(s.d) - s.d[0]) / VUOSI : 0;
const leikkaa = (s, i) => ({ d: s.d.slice(i), y: s.y.slice(i) });
function alkaen(s, d0) { const i = s.d.findIndex(d => d >= d0); return leikkaa(s, i < 0 ? s.d.length : i); }
function rajaa(s, vuodet) {
  if (!vuodet || !s.d.length) return s;
  const p = new Date(viim(s.d) * 864e5), kk = p.getUTCMonth();
  p.setUTCFullYear(p.getUTCFullYear() - vuodet);
  if (p.getUTCMonth() !== kk) p.setUTCDate(0); // 29.2.
  return alkaen(s, Math.round(p / 864e5));
}
function trendi(s) {
  const n = s.d.length;
  if (n < 50 || pituus(s) < 2.9) return null;
  const x = s.d.map(d => (d - s.d[0]) / VUOSI), l = s.y.map(Math.log);
  const xk = x.reduce((a, b) => a + b) / n, lk = l.reduce((a, b) => a + b) / n;
  let a = 0, b = 0;
  for (let i = 0; i < n; i++) { a += (x[i] - xk) * (l[i] - lk); b += (x[i] - xk) ** 2; }
  const k = a / b, suora = x.map(v => lk + k * (v - xk)), e = l.map((v, i) => v - suora[i]);
  const sigma = Math.sqrt(e.reduce((q, v) => q + v * v, 0) / (n - 2));
  if (sigma < 1e-9) return null;
  const nyt = viim(e);
  return {
    kasvu: Math.exp(k) - 1, ero: Math.exp(nyt) - 1, z: nyt / sigma,
    osuus: e.filter(v => nyt < 0 ? v <= nyt : v >= nyt).length / n,
    taso: m => suora.map(v => Math.exp(v + m * sigma))
  };
}
const vuosituotto = s => { const v = pituus(s); return v > 0 ? (viim(s.y) / s.y[0]) ** (1 / v) - 1 : NaN; };
function pudotus(s) { let h = 0; return s.y.map(v => { h = Math.max(h, v); return v / h - 1; }); }
const viikko = d => Math.floor((d + 3) / 7); // maanantaista sunnuntaihin
function indeksoi(sarjat) {
  const alku = Math.max(...sarjat.map(s => viikko(s.d[0]))), loppu = Math.max(...sarjat.map(s => viikko(viim(s.d))));
  const d = [], y = sarjat.map(() => []), kartat = sarjat.map(s => new Map(s.d.map((v, i) => [viikko(v), s.y[i]])));
  const nyt = sarjat.map((s, i) => { let v = s.y[0]; s.d.forEach((p, j) => { if (viikko(p) <= alku) v = s.y[j]; }); return v; });
  const kanta = [...nyt];
  for (let w = alku; w <= loppu; w++) {
    d.push(w * 7 + 1); // viikon perjantai
    kartat.forEach((m, i) => { if (m.has(w)) nyt[i] = m.get(w); y[i].push(nyt[i] / kanta[i] * 100); });
  }
  return { d, y };
}
// Abramowitz & Stegun 7.1.26, virhe alle 1,5e-7
function erfc(x) {
  const t = 1 / (1 + 0.3275911 * x);
  return ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
}
function tasot(y) {
  const n = y.length, ka = y.reduce((a, b) => a + b) / n;
  const sd = n > 1 ? Math.sqrt(y.reduce((a, v) => a + (v - ka) ** 2, 0) / (n - 1)) : 0;
  const rivit = [["Keskiarvo", ka, 0]];
  if (sd < 1e-12) return { ka, sd: 0, z: 0, p: 1, sisalla: 1, rivit };
  for (const m of [1, 2, 3]) rivit.push([`+${m}σ`, ka + m * sd, m], [`−${m}σ`, ka - m * sd, m]);
  const z = (viim(y) - ka) / sd;
  return { ka, sd, z, p: erfc(Math.abs(z) / Math.SQRT2), sisalla: y.filter(v => Math.abs(v - ka) <= sd).length / n, rivit };
}
const tila = z => z <= -2 ? "Selvästi alle trendin" : z <= -1 ? "Alle trendin" : z < 1 ? "Lähellä trendiä" : z < 2 ? "Yli trendin" : "Selvästi yli trendin";
if (typeof module !== "undefined") module.exports = { rajaa, trendi, vuosituotto, pudotus, indeksoi, tasot, tila };
