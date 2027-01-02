// Pieni SVG-kuvaaja: viivat, alueet, vaakatasot ja sormella liikuteltava osoitin.
const nf = (n, d = 0) => new Intl.NumberFormat("fi-FI", { minimumFractionDigits: d, maximumFractionDigits: d }).format(n);
const pvm = d => { const p = new Date(d * 864e5); return `${p.getUTCDate()}.${p.getUTCMonth() + 1}.${p.getUTCFullYear()}`; };
const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const KK = ["tammi", "helmi", "maalis", "huhti", "touko", "kesä", "heinä", "elo", "syys", "loka", "marras", "joulu"];

function askel(vali, n) {
  const r = vali / n, p = 10 ** Math.floor(Math.log10(r));
  return [1, 2, 5, 10].find(k => k * p >= r) * p;
}
function yMerkit(a, b, log) {
  if (log && b / a > 2.2) {
    for (const k of [[1, 2, 5], [1, 3], [1]]) {
      const m = [];
      for (let p = Math.floor(Math.log10(a)); p <= Math.log10(b); p++) for (const x of k) { const v = x * 10 ** p; if (v >= a && v <= b) m.push(v); }
      if (m.length >= 2 && m.length <= 7) return m;
    }
  }
  const s = askel(b - a, 5), m = [];
  for (let i = Math.ceil(a / s - 1e-9); i * s <= b + s * 1e-9; i++) m.push(i * s);
  return m;
}
function xMerkit(a, b, leveys) {
  const m = [], v = (b - a) / 365.25, A = new Date(a * 864e5), n = Math.max(3, Math.floor(leveys / 62));
  if (v > 2) {
    const s = [1, 2, 5, 10, 20].find(k => v / k <= n) || 20;
    for (let y = Math.ceil(A.getUTCFullYear() / s) * s; ; y += s) { const d = Date.UTC(y, 0, 1) / 864e5; if (d > b) break; if (d >= a) m.push([d, y]); }
  } else if (v > .22) {
    const kk = v * 12, s = [1, 2, 3, 4, 6].find(k => kk / k <= n) || 6;
    for (let i = A.getUTCMonth() + 1; ; i++) { const d = Date.UTC(A.getUTCFullYear(), i, 1) / 864e5; if (d > b) break; if (i % s === 0) m.push([d, KK[i % 12]]); }
  } else {
    const s = Math.max(1, Math.ceil((b - a) / n));
    for (let d = a; d <= b; d += s) { const p = new Date(d * 864e5); m.push([d, `${p.getUTCDate()}.${p.getUTCMonth() + 1}.`]); }
  }
  return m;
}

/* o: {d, viivat:[{y, vari, nimi, katko, alue}], alueet:[[ala, yla, peitto]], tasot:[[nimi, arvo, n]], log, h, muoto, kuvaus} */
function kaavio(el, o) {
  el.className = "kaavio";
  function piirra() {
    const W = el.clientWidth; if (!W) return;
    const H = o.h, d = o.d, kaikki = [...o.viivat.map(v => v.y), ...(o.alueet || []).flatMap(a => [a[0], a[1]])];
    let lo = Infinity, hi = -Infinity;
    for (const y of kaikki) for (const v of y) { if (v < lo) lo = v; if (v > hi) hi = v; }
    const tasot = (o.tasot || []).filter(t => t[1] > 0);
    for (const t of tasot) { lo = Math.min(lo, t[1]); hi = Math.max(hi, t[1]); }
    const log = o.log && lo > 0;
    if (hi === lo) { hi += Math.abs(hi) * .01 || 1; lo -= Math.abs(lo) * .01 || 1; }
    if (log) { lo *= .97; hi *= 1.03; } else if (!o.nolla) { const p = (hi - lo) * .04; lo -= p; hi += p; }
    const my = yMerkit(lo, hi, log), des = my.length > 1 ? Math.max(0, Math.min(3, -Math.floor(Math.log10(Math.min(...my.slice(1).map((v, i) => v - my[i]))) + 1e-9))) : 2;
    const nimio = v => o.muoto ? o.muoto(v) : nf(v, des), ml = Math.max(...my.map(v => nimio(v).length)) * 7 + 10, mr = tasot.length ? 30 : 6;
    const mt = 8, mb = 24, x0 = d[0], x1 = Math.max(viim(d), x0 + 1), f = log ? Math.log : v => v;
    const X = v => ml + (v - x0) / (x1 - x0) * (W - ml - mr), Y = v => mt + (f(hi) - f(v)) / (f(hi) - f(lo)) * (H - mt - mb);
    const polku = y => y.map((v, i) => `${i ? "L" : "M"}${X(d[i]).toFixed(1)} ${Y(v).toFixed(1)}`).join("");
    let s = "";
    for (const v of my) s += `<line x1="${ml}" x2="${W - mr}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--viiva)"/><text x="${ml - 8}" y="${Y(v) + 4}" text-anchor="end">${nimio(v)}</text>`;
    for (const [v, n] of xMerkit(x0, x1, W - ml - mr)) { const x = X(v); if (x > ml + 8 && x < W - 14) s += `<text x="${x}" y="${H - 4}" text-anchor="middle">${n}</text>`; }
    for (const [a, b, p] of o.alueet || []) s += `<path d="${polku(b)}${[...a].map((v, i) => `L${X(d[a.length - 1 - i]).toFixed(1)} ${Y(a[a.length - 1 - i]).toFixed(1)}`).join("")}Z" fill="var(--t0)" opacity="${p}"/>`;
    for (const [n, v, m] of tasot) s += `<line x1="${ml}" x2="${W - mr}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--t${m})" stroke-width="1.5" stroke-dasharray="6 4"/><text x="${W - mr + 4}" y="${Y(v) + 4}">${n === "Keskiarvo" ? "ka" : n}</text>`;
    for (const v of o.viivat) {
      if (v.alue) s += `<path d="${polku(v.y)}L${X(x1)} ${Y(0)}L${X(x0)} ${Y(0)}Z" fill="var(${v.vari})" opacity=".12"/>`;
      s += `<path d="${polku(v.y)}" fill="none" stroke="var(${v.vari})" stroke-width="${v.katko ? 1.5 : 2}" stroke-linejoin="round" ${v.katko ? 'stroke-dasharray="6 4"' : ""}/>`;
    }
    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img" aria-label="${esc(o.kuvaus || "Kuvaaja")}">${s}<g class="os" visibility="hidden"><line y1="${mt}" y2="${H - mb}" stroke="var(--himmea)"/>${o.viivat.map(v => `<circle r="4.5" fill="var(${v.vari})" stroke="var(--tausta)" stroke-width="2"/>`).join("")}</g></svg><div class="vihje" hidden></div>`;
    const svg = el.firstChild, os = svg.querySelector(".os"), vihje = el.lastChild;
    const nayta = e => {
      const px = e.clientX - svg.getBoundingClientRect().left, v = x0 + (px - ml) / (W - ml - mr) * (x1 - x0);
      let a = 0, b = d.length - 1; while (a < b) { const k = (a + b) >> 1; d[k] < v ? a = k + 1 : b = k; }
      if (a && v - d[a - 1] < d[a] - v) a--;
      const x = X(d[a]); os.setAttribute("visibility", "visible"); os.firstChild.setAttribute("x1", x); os.firstChild.setAttribute("x2", x);
      o.viivat.forEach((r, i) => { const c = os.children[i + 1]; c.setAttribute("cx", x); c.setAttribute("cy", Y(r.y[a])); });
      vihje.innerHTML = `${pvm(d[a])}<br>` + o.viivat.map(r => `<i style="background:var(${r.vari})"></i>${esc(r.nimi)} <b>${o.muoto ? o.muoto(r.y[a]) : nf(r.y[a], o.des ?? 2)}</b>`).join("<br>");
      vihje.hidden = false;
      vihje.style.left = `${Math.max(0, x < W / 2 ? Math.min(x + 12, W - vihje.offsetWidth) : x - vihje.offsetWidth - 12)}px`;
    };
    const piilota = () => { os.setAttribute("visibility", "hidden"); vihje.hidden = true; };
    svg.onpointermove = svg.onpointerdown = nayta; svg.onpointerleave = svg.onpointercancel = piilota;
  }
  piirra();
  let w = el.clientWidth;
  new ResizeObserver(() => { if (el.clientWidth !== w) { w = el.clientWidth; piirra(); } }).observe(el);
}
/* Pienet vuosipylväät, luku jokaisen päällä: [[nimi, arvo]], muoto(arvo) */
function vuosipylvaat(el, rivit, muoto, kuvaus) {
  el.className = "kaavio";
  function piirra() {
    const W = el.clientWidth; if (!W) return;
    const H = 150, a = rivit.map(r => r[1]), lo = Math.min(0, ...a), hi = Math.max(0, ...a), v0 = hi - lo || 1, yla = 20, ala = lo < 0 ? 38 : 22;
    const Y = v => yla + (hi - v) / v0 * (H - yla - ala), l = W / rivit.length, w = Math.min(24, l * .5);
    let s = `<line x1="0" x2="${W}" y1="${Y(0)}" y2="${Y(0)}" stroke="var(--himmea)"/>`;
    rivit.forEach(([n, v], i) => {
      const x = l * i + (l - w) / 2, p = Y(0), k = Y(v), r = Math.min(4, Math.abs(p - k)), m = v >= 0 ? 1 : -1;
      s += `<path d="M${x} ${p}V${k + m * r}Q${x} ${k} ${x + r} ${k}H${x + w - r}Q${x + w} ${k} ${x + w} ${k + m * r}V${p}Z" fill="var(--${v < 0 ? "miinus" : "s1"})"/><text x="${x + w / 2}" y="${v >= 0 ? k - 5 : k + 14}" text-anchor="middle" class="arvo">${muoto(v)}</text><text x="${x + w / 2}" y="${H - 4}" text-anchor="middle">${n}</text>`;
    });
    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img" aria-label="${esc(kuvaus + ": " + rivit.map(r => `${r[0]} ${muoto(r[1])}`).join(", "))}">${s}</svg>`;
  }
  piirra(); let w = el.clientWidth;
  new ResizeObserver(() => { if (el.clientWidth !== w) { w = el.clientWidth; piirra(); } }).observe(el);
}
function pylvaat(el, rivit) { // [[nimi, arvo, selite]]
  el.className = "kaavio";
  const W = el.clientWidth, H = 230, lo = Math.min(0, ...rivit.map(r => r[1])), hi = Math.max(0, ...rivit.map(r => r[1]), .01);
  const my = yMerkit(lo, hi, false), ml = 48, Y = v => 10 + (hi - v) / (hi - lo) * (H - 40), l = (W - ml) / rivit.length, w = Math.min(22, l - 3);
  let s = my.map(v => `<line x1="${ml}" x2="${W}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--viiva)"/><text x="${ml - 8}" y="${Y(v) + 4}" text-anchor="end">${nf(v * 100)} %</text>`).join("");
  const joka = Math.ceil(42 / l);
  rivit.forEach(([n, v, t], i) => {
    const x = ml + l * i + (l - w) / 2, a = Y(0), b = Y(v), r = Math.min(4, Math.abs(a - b)), k = v >= 0 ? 1 : -1;
    s += `<path d="M${x} ${a}V${b + k * r}Q${x} ${b} ${x + r} ${b}H${x + w - r}Q${x + w} ${b} ${x + w} ${b + k * r}V${a}Z" fill="var(--${v >= 0 ? "plus" : "miinus"})"><title>${esc(t)}</title></path>`;
    if ((rivit.length - 1 - i) % joka === 0) s += `<text x="${x + w / 2}" y="${H - 6}" text-anchor="middle">${n}</text>`;
  });
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img" aria-label="Kurssimuutos tulospäivinä">${s}</svg>`;
}
