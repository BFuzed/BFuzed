// A chart with an axis: columns (stacked) or lines (with a band) over steps of time. It stands still: it is drawn when its data or its width change, and nothing else.
//
//   <div ${use(chart, data)}></div>
//   data = { kind: 'columns' | 'lines',
//            steps: ['19 Dec', ...],                    what stands below the axis; as many as fit are shown, always the last one
//            series: [{ id, name, colour: 1 to 5 or 0 for the rest, values: [n or null for each step], low: [...], high: [...] }],
//            tip: i => ({ title, rows: [{ colour, name, value, note }], foot: ['...'] }),      what is read at this step, by pointer and by the arrow keys
//            marks: [{ at: 3.4, text: 'Updated to 1.3' }],          something changed here; at counts in steps
//            show: n => '100K',                         a figure of the axis; axis: ticks => ['0', '4K', '8K'] instead, when they are to share a unit
//            clock: true,                               the steps are the hours of a day: 00:00, 06:00, 12:00 and not counted from the last one
//            pick: i => {},                             a click on a step, or Enter
//            label: 'Tokens generated, by day' }        for a screen reader
// The dark wire at the bottom is the axis: the same one that lies there as long as there is nothing to show.
import { draw, html, svg, each } from '../../base/html.js';

const TOP = 14, FOOT = 30;                              // room above the highest figure and below the wire
// 0, 50, 100, 150: three to five round figures from a to b
function scale(a, b, many) {
  const wide = (b - a) / many || 1, ten = 10 ** Math.floor(Math.log10(wide)), step = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find(n => n * ten >= wide * .999) * ten, out = [];
  for (let v = Math.floor(a / step + 1e-9) * step; v < b + step * .999; v += step) out.push(+v.toPrecision(12));
  return out;
}
const n = v => Math.round(v * 10) / 10;

export const chart = node => {
  let d = null, W = 0, at = null, said = '', byKey = false;
  node.classList.add('chart-box'); node.tabIndex = 0; node.setAttribute('role', 'group'); node.setAttribute('aria-roledescription', 'chart');

  function look() {
    if (!d || !W) return;
    const H = W < 520 ? 210 : W < 900 ? 250 : 280, count = d.steps.length, lines = d.kind === 'lines', marks = d.marks ?? [];
    node.setAttribute('aria-label', d.label + '. The arrow keys read the figures.');
    const all = lines ? d.series.flatMap(s => d.series.length > 1 ? s.values : [...(s.low ?? s.values), ...(s.high ?? s.values)]).filter(v => v != null) : [Math.max(0, ...d.steps.map((_, i) => d.series.reduce((a, s) => a + (s.values[i] ?? 0), 0)))];
    // a line may begin above 0 when all of it lies far above; columns never
    let low = lines && all.length ? Math.min(...all) : 0, high = all.length ? Math.max(...all) : 1; if (low < high * .45) low = 0; if (high === low) { high += Math.max(1, high * .1); low = Math.max(0, low - Math.max(1, low * .1)); }
    const ticks = scale(low, high || 1, H < 230 ? 3 : 4), from = ticks[0], to = ticks.at(-1), shown = d.axis ? d.axis(ticks) : ticks.map(d.show), left = Math.max(...shown.map(t => t.length)) * 7.4 + 12;
    const named = lines && d.series.length > 1 && W > 760, right = named ? Math.min(210, Math.max(...d.series.map(s => s.name.length)) * 7.2 + 18) : 4, top = TOP + (marks.length ? 22 : 0), base = H - FOOT;
    const step = (W - left - right) / count, x = i => left + step * (i + .5), y = v => base - (v - from) / (to - from) * (base - top);

    // as many words below the axis as have room; the last one always
    const wide = Math.max(...d.steps.map(s => s.length)) * 7.2 + 16, need = Math.ceil(wide / step), skip = d.clock ? [1, 2, 3, 4, 6, 12].find(s => s >= need) ?? count : need, words = d.steps.map((text, i) => ({ text, i })).filter(({ i }) => d.clock ? i % skip === 0 : (count - 1 - i) % skip === 0 && (i === count - 1 || x(i) - wide / 2 > left - 26));
    let last = -1e9; const placed = marks.map(m => { const px = left + step * (m.at + .5), w = m.text.length * 6.9 + 10, flip = px + w > W; const free = px - (flip ? w : 0) > last; if (free) last = flip ? px : px + w; return { ...m, px, flip, free }; });

    node.classList.toggle('is-open', !!d.pick);
    draw(node, html`<svg class="chart" viewBox=${`0 0 ${W} ${H}`} width=${W} height=${H} aria-hidden="true">
      ${ticks.map((v, i) => svg`<g>${v !== from && svg`<path class="chart-grid" d=${`M${left} ${n(y(v))}H${W - right}`}/>`}<text x=${left - 10} y=${n(y(v)) + 4} text-anchor="end">${v === from && !lines ? '0' : shown[i]}</text></g>`)}
      ${at !== null && at < count && svg`<rect class="chart-here" x=${n(left + step * at)} y=${top - 6} width=${n(step)} height=${base - top + 6}/>`}
      ${lines ? band(d, x, y) : columns(d, x, y, base, step)}
      <path class="chart-wire" d=${`M${left} ${base + 1}H${W - right}`}/>
      ${placed.map(m => svg`<g><path class="chart-mark" d=${`M${n(m.px)} ${top - 14}V${base}`}/>${m.free && svg`<text class="chart-word" x=${n(m.px + (m.flip ? -7 : 7))} y=${top - 8} text-anchor=${m.flip ? 'end' : 'start'}>${m.text}</text>`}</g>`)}
      ${lines && paths(d, x, y, at)}
      ${named && ends(d, x, y, W - right + 10)}
      ${words.map(({ text, i }) => svg`<text class="chart-step" x=${n(x(i))} y=${H - 7} text-anchor="middle">${text}</text>`)}</svg>
      ${at !== null && at < count && tip(d.tip(at), x(at))}`);
    // beside the step it speaks of, on the side where there is room
    const t = node.querySelector('.chart-tip'); if (t) { const w = t.offsetWidth, px = +t.dataset.at; t.style.left = (px + 16 + w <= W ? px + 16 : px - 16 - w >= 0 ? px - 16 - w : Math.max(0, (W - w) / 2)) + 'px'; }
  }

  const columns = (d, x, y, base, step) => {
    const w = Math.min(44, Math.max(2, step * (step < 12 ? .8 : .56))), out = [];
    d.steps.forEach((_, i) => {
      let sum = 0; const parts = d.series.map(s => [s, s.values[i] ?? 0]).filter(p => p[1] > 0);
      parts.forEach(([s, v], k) => {
        const a = y(sum), b = y(sum += v), last = k === parts.length - 1, gap = k ? 2 : 0, h = Math.max(last ? 1.5 : 0, a - b - gap), l = n(x(i) - w / 2), r = Math.min(3.5, w / 2, h), y0 = n(a - gap);
        if (h > .3) out.push(svg`<path class=${`chart-column chart-c${s.colour}`} d=${last ? `M${l} ${y0}v${n(r - h)}q0 ${-r} ${r} ${-r}h${n(w - 2 * r)}q${r} 0 ${r} ${r}v${n(h - r)}Z` : `M${l} ${y0}v${n(-h)}h${n(w)}v${n(h)}Z`}/>`);
      });
    });
    return out;
  };
  // the middle half: only where one line stands alone, or on the one that is looked at
  const band = (d, x, y) => d.series.filter(s => s.low && d.series.length === 1).flatMap(s => runs(s.values).filter(r => r.length > 1).map(r => svg`<path class=${`chart-half chart-c${s.colour}`} d=${'M' + r.map(i => `${n(x(i))} ${n(y(s.high[i]))}`).join('L') + 'L' + r.toReversed().map(i => `${n(x(i))} ${n(y(s.low[i]))}`).join('L') + 'Z'}/>`));
  const runs = values => { const out = []; let run = []; values.forEach((v, i) => { if (v != null) run.push(i); else if (run.length) { out.push(run); run = []; } }); if (run.length) out.push(run); return out; };
  // where nothing was measured the line goes on, faint: it is a guess
  const paths = (d, x, y, at) => d.series.map(s => { const r = runs(s.values); return svg`<g class=${`chart-c${s.colour}`}>${r.slice(1).map((b, k) => svg`<path class="chart-guess" d=${`M${n(x(r[k].at(-1)))} ${n(y(s.values[r[k].at(-1)]))}L${n(x(b[0]))} ${n(y(s.values[b[0]]))}`}/>`)}
      ${r.map(r => r.length > 1 ? svg`<path class="chart-path" d=${'M' + r.map(i => `${n(x(i))} ${n(y(s.values[i]))}`).join('L')}/>` : svg`<circle class="chart-point" cx=${n(x(r[0]))} cy=${n(y(s.values[r[0]]))} r="4"/>`)}
      ${at !== null && s.values[at] != null && svg`<circle class="chart-point is-here" cx=${n(x(at))} cy=${n(y(s.values[at]))} r="5"/>`}</g>`; });
  // the name at the end of its line; two that would lie on each other are moved apart, and no further than they must
  const ends = (d, x, y, left) => {
    const list = d.series.map(s => { const i = s.values.findLastIndex(v => v != null); return i < d.steps.length * .82 ? null : { s, y: y(s.values[i]) }; }).filter(Boolean).sort((a, b) => a.y - b.y);
    for (let i = 1; i < list.length; i++) list[i].y = Math.max(list[i].y, list[i - 1].y + 18);
    return each(list, e => e.s.id, e => svg`<text class="chart-name" x=${left} y=${n(e.y + 4)}>${e.s.name}</text>`);
  };
  const tip = ({ title, rows, foot = [] }, px) => {
    return html`<div class="chart-tip" data-at=${n(px)}><b>${title}</b>${rows.length > 0 && html`<table>${rows.map(r => html`<tr><td>${r.colour != null && html`<i class=${`chart-c${r.colour}`}></i>`}${r.name}</td><td>${r.value}</td></tr>`)}</table>`}${foot.filter(Boolean).map(f => html`<p>${f}</p>`)}</div>`;
  };

  const go = (i, keys) => { if (i === at && keys === byKey) return; at = i; byKey = keys; look(); if (keys && i !== null) say(d.tip(i)); };
  const say = t => { const text = [t.title, ...t.rows.map(r => r.name + ' ' + r.value), ...(t.foot ?? [])].filter(Boolean).join(', '); if (text !== said) { said = text; const out = document.getElementById('said'); if (out) out.textContent = text; } };
  const under = e => { const s = node.querySelector('svg'); if (!s || !d) return null; const r = s.getBoundingClientRect(), l = +s.querySelector('.chart-grid')?.getAttribute('d').match(/M([\d.]+)/)[1] || 0, right = +s.querySelector('.chart-wire').getAttribute('d').match(/H([\d.]+)/)[1], px = (e.clientX - r.left) * W / r.width; return px < l || px > right ? null : Math.min(d.steps.length - 1, Math.floor((px - l) / (right - l) * d.steps.length)); };
  node.addEventListener('pointermove', e => { if (e.pointerType === 'mouse') go(under(e), false); });
  node.addEventListener('pointerleave', () => { if (!byKey) go(null, false); });
  let lastPointer = 'mouse';
  node.addEventListener('pointerdown', e => { lastPointer = e.pointerType; if (e.pointerType !== 'mouse') { const i = under(e); go(i === at ? null : i, false); } });
  node.addEventListener('click', e => { const i = under(e); if (i !== null && d.pick && lastPointer === 'mouse') d.pick(i); });
  node.addEventListener('keydown', e => {
    if (e.key === 'Enter' && at !== null && d?.pick) { e.preventDefault(); d.pick(at); return; }
    if (!d) return; const last = d.steps.length - 1, i = at ?? last + 1, to = { ArrowLeft: i - 1, ArrowRight: i + 1, Home: 0, End: last }[e.key];
    if (e.key === 'Escape' && at !== null) { e.preventDefault(); e.stopPropagation(); go(null, true); } else if (to !== undefined) { e.preventDefault(); go(Math.max(0, Math.min(last, to)), true); }
  });
  node.addEventListener('blur', () => { if (byKey) go(null, false); });
  const watch = new ResizeObserver(([e]) => { const w = Math.floor(e.contentRect.width); if (w && w !== W) { W = w; look(); } });
  watch.observe(node);
  return { draw(data) { if (data === d) return; if (d && (d.steps.length !== data.steps.length || d.steps[0] !== data.steps[0])) at = null; d = data; look(); }, gone() { watch.disconnect(); } };
};
