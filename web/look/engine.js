// The engine of the Dashboard: the symbol itself, opened wide. Same caps, same glass, same two wires.
//
//   const e = engine(document.querySelector('.engine'), { read: second => '2 min ago: 391 tokens/s' });
//   e.draw({ state, done, output: [...], prompt: [...], rests: [[index, seconds]], failed: [index] });     // only when something is new, once a second at most
//   e.gone();
//
// The two wires are the picture of the last 300 seconds of work: tokens push them apart, where nothing flows they lie together and cross; what is read
// (the prompt) is a flash on the middle line; the core is this moment. A pause is a short piece of straight wire, the same for every pause, however long it was.
// What it costs is kept small by two layers: steel, glass, glow, the ends of the wires and the core are one finished picture, made once for each state and size;
// over it lies the strip with the last minutes, and only the strip is drawn anew with each second. Nothing runs by itself, except the spark when a model has been loaded.

import { caps, tube } from './symbol-large.js';

const SECONDS = 300, WIDE = 1064, MIDDLE = 660, HALO = 50, PAUSE = 16, BREATH = 1.5;      // px of straight wire for a pause; seconds: what is shorter is no pause
const clamp = (v, a, b) => Math.max(a, Math.min(b, v)), LIGHT = { working: 1, ready: .42 };
const running = state => state === 'unloading' || state === 'loading' || state === 'updating' || state === 'downloading' || state === 'verifying', waves = state => state === 'working' || state === 'ready' || state === 'lost';

export function engine(node, { read = null } = {}) {
  const box = node.querySelector('.engine-drawing') ?? node.insertAdjacentElement('afterbegin', Object.assign(document.createElement('div'), { className: 'engine-drawing' }));
  box.setAttribute('aria-hidden', 'true');
  box.innerHTML = '<div class="engine-ground"><svg></svg><i class="engine-light"></i><canvas class="engine-still"></canvas><svg class="engine-front"></svg></div><canvas class="engine-wires"></canvas><i class="engine-spark" hidden></i><i class="engine-hair" hidden></i><i class="engine-scale" hidden><b></b></i>';
  const [ground, strip, spark, hair, scale] = box.children, [back, , still, front] = ground.children, parts = caps(), haze = [2, 4, 8].map(() => document.createElement('canvas').getContext('2d'));
  let c = still.getContext('2d'), data = null, g = null, flash = null, pointer = null;
  const part = q => node.querySelector(q), text = q => part(q)?.textContent ?? '';

  // ---------------------------------------------------------------- the steel and the glass: once for each size
  let said = '', need = 0, set = {};
  function build() {
    const w = node.clientWidth, h = node.clientHeight, dots = Math.min(2, window.devicePixelRatio || 1), words = text('.engine-state') + '|' + text('.engine-model'); if (!w || !h) return false;
    if (g && g.w === w && g.h === h && g.dots === dots) { if (words !== said) lay(words); return true; }
    const k = h / 278, form = w >= WIDE ? 'wide' : w >= MIDDLE ? 'middle' : 'narrow', cut = form === 'wide' ? 0 : form === 'middle' ? 270 * k - 112 : 270 * k - 54, right = w + cut - 800 * k, X = v => right + v * k;
    node.dataset.form = form;
    // where words and figures stand. With little room they stand above and below the wires, which then have the whole width
    const at = form === 'wide' ? 350 * k : form === 'middle' ? 142 : 62, figures = form === 'wide' ? X(546) - 188 : w - at, now = form === 'wide' ? figures - 62 : form === 'middle' ? w - 172 : w - 92;
    g = { w, h, k, form, band: Math.round(34 * k + 34), cut, right, words: at, figures, now, core: form === 'wide' ? 1 : form === 'middle' ? .8 : .6, up: form === 'wide' ? 70 * k : form === 'middle' ? 27 : 23, y: h / 2, dots };
    const t = tube(parts.id, (172 * k - cut) / k, (w - (800 - 634) * k + cut) / k), put = (x, s) => `<g transform="translate(${x} 0) scale(${k})">${s}</g>`;
    for (const s of [back, front]) { s.setAttribute('viewBox', `0 0 ${w} ${h}`); s.setAttribute('width', w); s.setAttribute('height', h); }
    // the dark body of the glass and of both channels, then the glass itself
    back.innerHTML = `<defs>${parts.defs}${t.defs}</defs><rect x="${Math.max(0, 200 * k - cut)}" y="${29.5 * k}" width="${Math.min(w, X(610)) - Math.max(0, 200 * k - cut)}" height="${220.5 * k}" fill="#0a0604"/><g transform="translate(${-cut} 0) scale(${k})"><path d="M208 29.500H300V250H162Q148 250 152 236L208 92Z" fill="#0a0604"/><path d="M46 232V108Q46 88 80 88H230V236H150L128 262Q70 262 46 232Z" fill="#0a0604"/></g><path transform="translate(${right} 0) scale(${k})" d="M600 90H750Q788 92 788 144T750 201H600Z" fill="#0a0604"/>${put(-cut, parts.backL)}${put(right, parts.backR)}${put(0, t.glass)}`;
    front.innerHTML = '<g></g>' + put(-cut, parts.capL) + put(right, parts.capR);
    size(still, 0, Math.round(h / 2) - g.band, w, 2 * g.band);
    for (const [n, v] of Object.entries({ k, 'at-words': at + 'px', 'at-figures': figures + 'px', 'at-now': now + 'px', 'at-right': right + 'px', cut: cut + 'px' })) node.style.setProperty('--' + n, v);
    lay(words); return true;
  }
  function size(canvas, x, y, w, h) { const { dots } = g; canvas.width = Math.round(w * dots); canvas.height = Math.round(h * dots); Object.assign(canvas.style, { left: x + 'px', top: y + 'px', width: canvas.width / dots + 'px', height: canvas.height / dots + 'px' }); }
  // where the last minutes begin: behind the words, which get their room first. A narrow glass shows fewer seconds, not smaller ones
  function lay(words) {
    said = words; need = Math.max(0, ...['.engine-state', '.engine-model'].map(q => part(q)?.scrollWidth ?? 0));
    const { form, k, words: at, now, y, up, dots } = g, least = 190 + 24 * clamp((k - .8) / .14, 0, 1), whole = v => dots < (window.devicePixelRatio || 1) ? Math.round(v) : Math.round(v * dots) / dots;
    g.from = form === 'narrow' ? 74 : form === 'middle' ? 158 : Math.min(at + Math.max(least, need + 34), now - 60); g.seconds = Math.round(clamp((now - g.from) / 1.15, 90, SECONDS)); g.first = SECONDS - g.seconds;
    // the strip reaches a little over both ends, so that a flash at the edge is whole; the wires themselves are cut at l and r, where the still picture takes over
    Object.assign(g, { l: whole(g.from - 2), r: whole(now + 18), x0: whole(g.from - HALO), y0: whole(y - up - 26) }); size(strip, g.x0, g.y0, whole(now + HALO) - g.x0, whole(2 * up + 52)); g.strip = [strip.width / dots, strip.height / dots]; set = {};
  }

  // ---------------------------------------------------------------- light
  const glow = (x, y, rx, ry, list) => { c.save(); c.translate(x, y); c.scale(rx, ry); const r = c.createRadialGradient(0, 0, 0, 0, 0, 1); for (const [p, k] of list) r.addColorStop(p, k); c.fillStyle = r; c.fillRect(-1, -1, 2, 2); c.restore(); };
  const core = (x, y, s) => glow(x, y, 46 * s, 10 * s, [[0, 'rgb(255 250 232 / .96)'], [.4, 'rgb(255 243 206 / .9)'], [.7, 'rgb(255 216 120 / .7)'], [1, 'rgb(255 176 46 / 0)']]);
  const head = (x, y) => { glow(x, y, 30, 22, [[0, 'rgb(255 214 140 / .8)'], [.4, 'rgb(255 170 60 / .35)'], [1, 'rgb(255 150 40 / 0)']]); glow(x, y, 9, 6, [[0, '#fff'], [.5, 'rgb(255 246 214 / .95)'], [1, 'rgb(255 190 80 / 0)']]); };
  const ends = () => { const { k, cut, right } = g, a1 = 262 * k - cut, b2 = right + 552 * k; return { a0: 190 * k - cut, a1, a2: Math.min(a1 + 112, g.from - 6), b1: Math.max(g.now + 26, b2 - 74), b2, b3: right + 604 * k, apart: 34 * k }; };
  const wires = () => { const { from, now } = g, { a0, a1, b2, b3 } = ends(); return {
    broad: [[a0, 'rgb(255 154 31 / 0)'], [a1, 'rgb(240 142 34 / .9)'], [from, '#c4731c'], [now - 160, '#ffa62e'], [now, '#ffc24a'], [b2, '#ffab2b'], [b3, 'rgb(255 154 31 / 0)']],
    fine: [[a0, 'rgb(255 200 110 / 0)'], [a1, 'rgb(255 208 128 / .9)'], [from, 'rgb(240 176 96 / .75)'], [now - 160, '#ffe3a6'], [now, '#fffbe8'], [b2, '#ffe0a0'], [b3, 'rgb(255 200 110 / 0)']],
    dull: [[a0, 'rgb(168 110 50 / 0)'], [a1, '#a86e32'], [b2, '#a86e32'], [b3, 'rgb(168 110 50 / 0)']], width: g.form === 'narrow' ? [2.6, 1.1] : [3.6, 1.5] }; };
  const where = x => { const { a0, b3 } = ends(); return clamp((x - a0) / (b3 - a0), 0, 1); }, along = list => { const { a0, b3 } = ends(), f = c.createLinearGradient(a0, 0, b3, 0); for (const [x, k] of list) f.addColorStop(where(x), k); return f; };
  const stroke = (p, k, w) => { c.lineWidth = w; c.strokeStyle = k; c.stroke(p); };
  const begin = (to, x, y, w, h) => { c = to; const { dots } = g; c.setTransform(dots, 0, 0, dots, 0, 0); c.clearRect(0, 0, w, h); c.translate(-x, -y); c.lineJoin = c.lineCap = 'round'; };

  // the haze round shining wires is the picture of the wires itself, made eight times smaller and laid under them again: that costs a tenth of wide strokes.
  // It goes down and up in steps of two, because only then it is soft in every browser
  function shimmer(x, y, w, h) {
    let from = c.canvas, a = from.width, b = from.height; const back = [];
    haze.forEach((to, i) => { const n = 2 << i, u = w / n, v = h / n; to.canvas.width = Math.ceil(u); to.canvas.height = Math.ceil(v); to.drawImage(from, 0, 0, a, b, 0, 0, u, v); back.push([u, v]); from = to.canvas; a = u; b = v; });
    for (const i of [1, 0]) { const to = haze[i], [u, v] = back[i]; to.globalCompositeOperation = 'copy'; to.drawImage(from, 0, 0, a, b, 0, 0, u, v); to.globalCompositeOperation = 'source-over'; from = to.canvas; a = u; b = v; }
    c.save(); c.globalCompositeOperation = 'destination-over'; c.globalAlpha = .8; c.drawImage(from, 0, 0, a, b, x, y, w, h); c.restore();
  }

  // ---------------------------------------------------------------- the strip: the last minutes of work
  // the seconds of work in a row, and between them the room for each pause: put in, so that no second of work gives anything up for it. In it the wires come together, lie as one line, and part again.
  // i: the second it belongs to (of a pause: the one behind it), part: where in the pause, 0 to 1
  function row(step) {
    const list = [], out = data.output ?? [], inn = data.prompt ?? [], pauses = new Set((data.rests ?? []).filter(([i, s]) => i > 0 && s >= BREATH).map(([i]) => i)), failed = new Set(data.failed), room = 8 + Math.round(PAUSE / step);
    out.forEach((v, i) => { if (pauses.has(i)) for (let n = 0; n < room; n++) list.push({ i, part: (n + .5) / room, out: 0, inn: 0 }); list.push({ i, out: v ?? 0, inn: inn[i] ?? 0, failed: failed.has(i) }); });
    return list.slice(-SECONDS);
  }
  function minutes() {
    const { y, from, now, up, form, first, x0, y0, l, r, strip: [w, h] } = g, state = data.state, work = state === 'working', step = (now - from) / (g.seconds - 1), at = n => from + (n - first) * step;
    const list = g.list = row(step), out = list.map(x => x.out), n0 = SECONDS - out.length, value = n => n < n0 || n >= SECONDS ? 0 : out[n - n0] ?? 0, most = Math.max(1, ...out), top = [1, 1.5, 2, 3, 4, 5, 6, 8, 10].map(m => m * 10 ** Math.floor(Math.log10(most * 1.04))).find(v => v >= most * 1.04); g.top = top; g.value = value;
    // every second pulls at the wire and none of them bends it hard; each time the wires come together they change sides
    const pull = [.02, .085, .235, .47, .74, .925, 1, .925, .74, .47, .235, .085, .02], sum = pull.reduce((a, b) => a + b), soft = [], side = []; let s = 1, low = false;
    for (let n = 0; n < SECONDS; n++) { let v = 0; for (let j = -6; j <= 6; j++) v += value(clamp(n + j, 0, SECONDS)) * pull[j + 6]; v = v / sum / top; soft.push(v); if (v < .03 && !low) { s = -s; low = true; } if (v > .06) low = false; side.push(s); }
    // where the glass begins in the middle of work, the wires open softly; the pointer still reads the true figures
    for (let n = first; n < first + 9; n++) { const q = (n - first) / 9; soft[n] *= q * q * (3 - 2 * q); }
    // a corner every second second is enough for so soft a curve and halves the work; the same seconds stay corners while the curve moves on
    let k = 0; while (k < 4 && g.last && Array.from({ length: 24 }, (_, i) => out[out.length - 1 - k - i] === g.last[g.last.length - 1 - i]).includes(false)) k++; g.odd = ((g.odd ?? 0) + (k < 4 ? k : 0)) % 2; g.last = [...out];
    const p = new Path2D(), area = new Path2D(), corners = []; for (let n = first + 1 + (first + 1 + g.odd) % 2; n < SECONDS - 1; n += 2) corners.push(n);
    const curve = (p, Y) => corners.forEach((n, i) => { const m = corners[i + 1] ?? SECONDS - 1; p.quadraticCurveTo(at(n), Y(n), (at(n) + at(m)) / 2, (Y(n) + Y(m)) / 2); });
    for (const sign of [1, -1]) { const Y = n => y - soft[n] * up * side[n] * sign; p.moveTo(from - 20, y); p.lineTo(from, y); curve(p, Y); p.quadraticCurveTo(now + 2, y, now + 16, y); p.lineTo(now + 36, y); }      // both wires are one path: half the work
    for (const e of [-1, 1]) { area.moveTo(from, y); curve(area, n => y + e * soft[n] * up); area.quadraticCurveTo(now + 2, y, now + 14, y); area.closePath(); }

    begin(strip.getContext('2d'), x0, y0, w, h);
    const dim = work ? 1 : .3, f = c.createLinearGradient(from, 0, now, 0); f.addColorStop(0, `rgb(214 108 20 / ${.16 * dim})`); f.addColorStop(.6, `rgb(240 134 28 / ${.26 * dim})`); f.addColorStop(1, `rgb(255 176 62 / ${.5 * dim})`); c.fillStyle = f; c.fill(area);
    // what was read: a flash on the middle line, as large as it was long
    const inn = list.map(x => x.inn), m0 = SECONDS - inn.length; for (let n = Math.max(0, first - m0); n < inn.length; n++) if (inn[n] && !inn[n - 1]) { let j = n, all = 0; while (inn[j]) all += inn[j++]; const r = Math.min(20, 4 + Math.sqrt(all) / 9) * (form === 'narrow' ? .7 : 1), a = (work ? 1 : .32) * (.4 + .6 * (n + m0) / SECONDS); glow(at(m0 + (n + j - 1) / 2), y, r * 1.9, r * .8, [[0, `rgb(255 252 236 / ${a})`], [.35, `rgb(255 222 140 / ${.8 * a})`], [1, 'rgb(255 170 50 / 0)']]); }
    // the strokes end where the strip ends, a hair over those of the finished picture beside it; the haze goes on over the end, and there is its other half
    const { broad, fine, dull, width } = wires(); c.save(); c.beginPath(); c.rect(l, y0, r - l, h); c.clip(); if (work) { stroke(p, along(broad), width[0]); stroke(p, along(fine), width[1]); } else stroke(p, along(dull), 1.9); c.restore();
    if (work) { shimmer(x0, y0, w, h); core(now + 4, y, g.core); }
    for (const [i, one] of list.entries()) { if (!one.failed || i + n0 < first) continue; const x = at(i + n0); c.strokeStyle = '#ff6a50'; c.lineWidth = 2.6; c.beginPath(); c.moveTo(x + 4, y - 10); c.lineTo(x - 4, y + 10); c.stroke(); }
  }

  // ---------------------------------------------------------------- what lies still as long as the state is the same
  // round the strip: the wires where they leave the caps, and the light round the core. A part of the finished picture and no canvas, for a canvas would be one more picture to lay over the whole engine with every second
  function round() {
    const { y, now, l, r } = g, { a0, a1, a2, b1, b2, b3, apart } = ends(), work = data.state === 'working', { broad, fine, dull, width } = wires(), id = parts.id + 'w', gold = (n, list) => `<linearGradient id="${id + n}" gradientUnits="userSpaceOnUse" x1="${a0}" x2="${b3}" y1="0" y2="0">${list.map(([x, k]) => `<stop offset="${where(x)}" stop-color="${k}"/>`).join('')}</linearGradient>`;
    const d = [apart, -apart].map(e => `M${a0} ${y - e}H${a1}C${a1 + (a2 - a1) * .4} ${y - e} ${a1 + (a2 - a1) * .55} ${y} ${a2} ${y}H${l + 1.5}M${b3} ${y - e}H${b2}C${b2 - (b2 - b1) * .4} ${y - e} ${b2 - (b2 - b1) * .55} ${y} ${b1} ${y}H${r - 1.5}`).join(''), wire = (n, w) => `<path d="${d}" fill="none" stroke="url(#${id + n})" stroke-width="${w}"/>`;
    const light = (rx, ry, list) => `<radialGradient id="${id}h">${list.map(([o, k]) => `<stop offset="${o}" stop-color="${k}"/>`).join('')}</radialGradient><ellipse cx="${now + 4}" cy="${y}" rx="${rx}" ry="${ry}" fill="url(#${id}h)"/>`;
    return work ? `${gold(1, broad)}${gold(2, fine)}<filter id="${id}s" filterUnits="userSpaceOnUse" x="0" y="${y - apart - 20}" width="${g.w}" height="${2 * apart + 40}" color-interpolation-filters="sRGB"><feGaussianBlur stdDeviation="3.6"/></filter><g filter="url(#${id}s)" opacity=".8">${wire(1, width[0])}${wire(2, width[1])}</g>${wire(1, width[0])}${wire(2, width[1])}${light(104 * g.core, 40 * g.core, [[0, 'rgb(255 226 150 / .62)'], [.35, 'rgb(255 196 92 / .34)'], [1, 'rgb(255 160 46 / 0)']])}`
      : gold(1, dull) + wire(1, 1.9) + (data.state === 'ready' ? light(26, 7, [[0, 'rgb(255 226 176 / .95)'], [.5, 'rgb(255 180 84 / .5)'], [1, 'rgb(255 160 50 / 0)']]) : '');
  }
  function standing() {
    const { k, w, h, y, right, cut, form } = g, state = data.state, wave = waves(state), { a0, a1, a2, b1, b2, b3, apart } = ends(), mid = (a2 + b1) / 2, x0 = Math.max(0, 150 * k - cut), x1 = Math.min(w, right + 650 * k);
    const joints = front.firstChild; still.hidden = wave; if (wave) { joints.innerHTML = round(); return; } if (joints.firstChild) joints.replaceChildren();      // touched only when there is something: whatever changes there paints the steel again
    const top = Math.round(h / 2) - g.band, tall = 2 * g.band; begin(still.getContext('2d'), 0, top, w, tall); c.save(); c.beginPath(); c.rect(x0, 29.5 * k, x1 - x0, 220.5 * k); c.clip();
    const enter = (p, e, end) => { p.moveTo(a0, y - apart * e); p.lineTo(a1, y - apart * e); p.bezierCurveTo(a1 + (a2 - a1) * .4, y - apart * e, a1 + (a2 - a1) * .55, y - end * e, a2, y - end * e); }, leave = (p, e, end) => { p.moveTo(b3, y - apart * e); p.lineTo(b2, y - apart * e); p.bezierCurveTo(b2 - (b2 - b1) * .4, y - apart * e, b2 - (b2 - b1) * .55, y - end * e, b1, y - end * e); };
    // apart: each cap has its wires, they come together and stop short of each other
    const lit = running(state), torn = state === 'failed', print = state === 'none' && node.classList.contains('is-first'), gap = form === 'wide' ? print ? Math.min(w * .125, 172) : 58 : print ? form === 'middle' ? 104 : 62 : form === 'middle' ? 46 : 34, l1 = mid - gap, r1 = mid + gap;      // the wordmark needs its room
    if (print) node.style.setProperty('--at-mid', mid + 'px');
    const half = (e, a) => { const p = new Path2D(), [end, d] = a ? [l1, 1] : [r1, -1]; (a ? enter : leave)(p, e, 5); if (torn) { p.lineTo(end - 46 * d, y - 5 * e); p.bezierCurveTo(end - 18 * d, y - 5 * e, end - 8 * d, y - (e > 0 ? -2 : 9) * d, end + (e > 0 ? 8 : -6) * d, y + (e > 0 ? 15 : -4) * d); } else { p.lineTo(end - 26 * d, y - 5 * e); p.bezierCurveTo(end - 12 * d, y - 5 * e, end - 7 * d, y - 9 * e, end, y - 11 * e); } return p; };
    const steel = [[a0, 'rgb(130 116 106 / 0)'], [a1, '#82746a'], [b2, '#82746a'], [b3, 'rgb(130 116 106 / 0)']], cold = along(torn ? [...steel.slice(0, 2), [l1 - 150, '#82746a'], [l1, '#ff6a50'], [r1, '#ff6a50'], [r1 + 150, '#82746a'], ...steel.slice(2)] : steel);
    if (state === 'paused') { c.strokeStyle = '#f3e2cc'; c.lineWidth = 7; const e = form === 'wide' ? 21 : 14; for (const x of [mid - 11, mid + 11]) { c.beginPath(); c.moveTo(x, y - e); c.lineTo(x, y + e); c.stroke(); } }
    if (lit) {
      // light grows from both caps to the middle: its length is the share that is done
      const done = state === 'unloading' ? 1 - clamp(data.done ?? .5, 0, 1) : clamp(data.done ?? 0, 0, 1), L = a0 + (mid - a0) * done, R = b3 - (b3 - mid) * done, both = [[true, L, a0, 0, L], [false, R, b3, R, w]];
      for (const [a, , from_, clipA, clipB] of both) {
        const p = new Path2D(), fade = (k0, k1) => { const f = c.createLinearGradient(from_, 0, a ? from_ + 60 : from_ - 60, 0); f.addColorStop(0, k0); f.addColorStop(1, k1); return f; }; for (const e of [1, -1]) { (a ? enter : leave)(p, e, 0); p.lineTo(mid, y); }
        c.save(); c.beginPath(); c.rect(clipA, 0, clipB - clipA, h); c.clip(); stroke(p, fade('rgb(255 166 46 / 0)', '#ffa62e'), 3.6); stroke(p, fade('rgb(255 226 160 / 0)', '#ffe6b0'), 1.5); c.restore();
      }
      shimmer(0, top, w, tall);
      if (done > .02 && done < 1) for (const [a, x] of both) if (a ? x < a2 : x > b1) { const q = a ? clamp((x - a1) / (a2 - a1), 0, 1) : clamp((b2 - x) / (b2 - b1), 0, 1), e = apart * (1 - q * q * (3 - 2 * q)); head(x, y - e); head(x, y + e); } else head(x, y);
      if (done >= 1) glow(mid, y, 30, 8, [[0, 'rgb(255 236 196 / .95)'], [.5, 'rgb(255 186 90 / .55)'], [1, 'rgb(255 160 50 / 0)']]);
    }
    const met = lit && state !== 'unloading' && (data.done ?? 0) >= 1; if (!met) for (const a of [true, false]) for (const e of [1, -1]) { const p = half(e, a); c.globalCompositeOperation = 'destination-over'; stroke(p, cold, 2.1); stroke(p, 'rgb(0 0 0 / .5)', 4.5); c.globalCompositeOperation = 'source-over'; }
    if (torn) { for (const [x, yy] of [[l1 + 8, y + 15], [l1 - 6, y - 4], [r1 - 8, y - 15], [r1 + 6, y + 4]]) { glow(x, yy, 16, 16, [[0, 'rgb(255 120 90 / .7)'], [1, 'rgb(255 90 60 / 0)']]); c.fillStyle = '#ff8a70'; c.beginPath(); c.arc(x, yy, 3.4, 0, 7); c.fill(); } }
    if (torn) { c.globalCompositeOperation = 'destination-over'; glow(mid, y, 150, 62, [[0, 'rgb(96 58 42 / .55)'], [.5, 'rgb(60 38 30 / .35)'], [1, 'rgb(30 20 16 / 0)']]); c.globalCompositeOperation = 'source-over'; }
    c.restore();
  }

  // draws what is new, and only that
  function paint() {
    const wave = waves(data.state); if (strip.hidden !== !wave) strip.hidden = !wave;
    const now = { state: data.state, done: running(data.state) ? data.done : null, first: node.classList.contains('is-first') };
    if (Object.keys(now).some(k => now[k] !== set[k])) { standing(); set = now; }
    if (wave) minutes(); else g.value = null;
  }

  // the one strong moment: the wires have met. The light grows and is gone; the browser moves the finished picture of it, nothing is drawn
  function meet() {
    const steps = Array.from({ length: 15 }, (_, i) => ({ opacity: (1 - i / 14) ** 2, transform: `scale(${.7 + 1.5 * Math.sin(Math.min(1, i / 14 * 1.6) * Math.PI / 2)})` }));
    flash?.cancel(); Object.assign(spark.style, { left: g.now + 4 + 'px', top: g.y + 'px' }); spark.hidden = false; flash = spark.animate(steps, 560); flash.onfinish = () => { spark.hidden = true; };
  }
  const calm = () => document.documentElement.hasAttribute('data-still') || matchMedia('(prefers-reduced-motion: reduce)').matches;

  // the light of a state goes on in two steps, as a wire takes on heat, and off in one: each step paints the whole steel, a fade would paint it sixty times a second.
  // While a model loads, the steel takes on light in tenths
  let heat = [0, 0], later = 0;
  function lamp(slowly) {
    const { state, done } = data, to = [state === 'unloading' ? .4 : running(state) ? .2 + .1 * Math.round(6 * clamp(done ?? 0, 0, 1)) : LIGHT[state] ?? 0, state === 'working' ? 1 : state === 'ready' ? .2 : 0], from = heat, steps = slowly && to[0] > from[0] ? 2 : 1;
    clearTimeout(later); if (to.every((v, i) => v === from[i])) return;
    const step = i => { heat = to.map((v, n) => from[n] + (v - from[n]) * i / steps); node.style.setProperty('--lit', heat[0].toFixed(2)); node.style.setProperty('--glow', heat[1].toFixed(2)); if (i < steps) later = setTimeout(step, 70, i + 1); }; step(1);
  }

  // a long figure is written smaller. The words come from the page and may come after the drawing: so they are looked at whenever they change
  function fit() { const n = text('.engine-big').length, long = n > 7 ? '2' : n > 4 ? '1' : null; if (node.getAttribute('data-long') !== long) { if (long) node.setAttribute('data-long', long); else node.removeAttribute('data-long'); } }
  function draw(next) {
    const before = data?.state; data = { ...next };
    if (node.dataset.state !== data.state) node.dataset.state = data.state;
    lamp(before !== data.state && before !== undefined && !calm());
    fit(); if (!build()) return; paint(); show();
    if (running(before) && before !== 'unloading' && (data.state === 'ready' || data.state === 'working') && !calm()) meet();
  }

  // ---------------------------------------------------------------- the pointer reads the figures of a second
  function show() {
    const wave = data && g && ['working', 'ready'].includes(data.state) && g.value, words = part('.engine-read'), on = !!wave && pointer !== null && pointer >= g.from - 6 && pointer <= g.now + 6;
    for (const n of [hair, scale, words]) if (n && n.hidden === on) n.hidden = !on; if (!on) return;
    const n = clamp(g.first + Math.round((pointer - g.from) / (g.now - g.from) * (g.seconds - 1)), g.first, SECONDS - 1), one = g.list[n - (SECONDS - g.list.length)], tokens = one?.out ?? 0, prefill = one?.inn ?? 0;
    hair.style.transform = `translateX(${g.from + (n - g.first) * (g.now - g.from) / (g.seconds - 1)}px)`; scale.style.setProperty('--at-top', g.y - g.up + 'px'); scale.style.setProperty('--at-foot', g.y + g.up + 'px'); scale.style.left = g.from + 'px'; scale.style.width = g.now - g.from + 'px'; scale.firstChild.textContent = Math.round(g.top).toLocaleString('en-US') + ' tokens/s';
    if (words) { const t = one && read ? read({ index: one.i, part: one.part, output: tokens, prompt: prefill }) : ''; if (words.textContent !== t) words.textContent = t; words.style.left = (g.from + g.now) / 2 + 'px'; }
  }
  const move = e => { pointer = e.clientX - node.getBoundingClientRect().left; show(); }, leave = () => { pointer = null; show(); };
  node.addEventListener('pointermove', move); node.addEventListener('pointerleave', leave);
  const again = () => { if (data && build()) { paint(); show(); } }, sized = new ResizeObserver(again); sized.observe(node);
  const spoken = new MutationObserver(() => { fit(); if (data && g && text('.engine-state') + '|' + text('.engine-model') !== said) again(); }); spoken.observe(node, { subtree: true, childList: true, characterData: true });
  document.fonts?.load('400 12px "BFuzed Text"').then(() => { if (data && g) { said = ''; again(); } });

  return { draw, gone() { flash?.cancel(); clearTimeout(later); sized.disconnect(); spoken.disconnect(); node.removeEventListener('pointermove', move); node.removeEventListener('pointerleave', leave); box.innerHTML = ''; } };
}
