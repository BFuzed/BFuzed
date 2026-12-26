// The last hour as strands: a line for each client, each request a piece on the same axis of time, its prefill bright, its generation calm. Who asked when, and what ran together.
//   <div ${use(strands, { from, to, last, lanes: [{ name, requests: [{ id, begin, prefill, output, end, wrong }] }], open(id), tip: r => 'text' })}></div>       begin: when it came; the rest in seconds
// The words below the axis are times of the day and not "ago", so the picture stays true while nothing happens and nothing is drawn. last: what stands at its end: "now" while something runs.
import { draw, html, svg } from '../../base/html.js';
import { clock } from '../../base/format.js';

const LANE = 30, TOP = 16, FOOT = 26;
const n = v => Math.round(v * 10) / 10;

export const strands = node => {
  let d = null, W = 0, last = '';
  node.classList.add('strands');
  function look() {
    if (!d || !W) return;
    const longest = Math.max(4, ...d.lanes.map(l => l.name.length)), left = W < 560 ? 0 : Math.min(200, longest * 7.4 + 22), lane = W < 560 ? 42 : LANE, H = TOP + d.lanes.length * lane + FOOT, base = H - FOOT + 2, x = t => left + (Math.max(d.from, Math.min(d.to, t)) - d.from) / (d.to - d.from) * (W - left - 5), y = i => TOP + i * lane + (W < 560 ? 16 : 0);
    const all = d.to - d.from, step = (all <= 900 ? [60, 120, 300] : [300, 600, 900, 1200, 1800]).find(s => (W - left) * s / all > 74) ?? all, marks = []; for (let t = Math.ceil(d.from / step) * step; t < d.to; t += step) if (x(t) > left + 16 && x(t) < W - 62) marks.push(t);
    draw(node, html`<svg class="chart" viewBox=${`0 0 ${W} ${H}`} width=${W} height=${H} role="img" aria-label=${d.label}>
      ${marks.map(t => svg`<path class="chart-grid" d=${`M${n(x(t))} ${TOP - 12}V${base}`}/>`)}
      ${d.lanes.map((l, i) => svg`<g><path class="chart-lane" d=${`M${left} ${y(i)}H${W}`}/><text x="0" y=${y(i) + (W < 560 ? -10 : 4.5)} class="strand-name">${l.name.length > 24 ? l.name.slice(0, 23) + '…' : l.name}</text>
        ${l.requests.map(r => { const a = x(r.begin), b = Math.max(a + 2.5, x(r.begin + r.prefill)), c = Math.max(b + 1.5, x(r.begin + r.prefill + r.output)); return svg`<g class=${`strand ${r.wrong ? 'is-bad' : ''}`} data-id=${r.id}>${!r.wrong && svg`<path class="chart-strand is-prompt" d=${`M${n(a)} ${y(i)}H${n(b)}`}/>`}<path class="chart-strand" d=${`M${n(r.wrong ? a : b)} ${y(i)}H${n(r.wrong ? Math.max(a + 3, c) : c)}`}/><rect x=${n(a - 4)} y=${y(i) - 12} width=${n(c - a + 8)} height="24" fill="transparent"/></g>`; })}</g>`)}
      <path class="chart-wire" d=${`M${left} ${base}H${W - 1}`}/>
      ${marks.filter(t => clock(t) !== d.last).map(t => svg`<text class="chart-step" x=${n(x(t))} y=${H - 6} text-anchor="middle">${clock(t)}</text>`)}<text class="chart-step" x=${W} y=${H - 6} text-anchor="end">${d.last}</text></svg>`);
  }
  // one line about the piece under the pointer, and a click opens it below
  const of = e => { const g = e.target.closest?.('.strand'); return g ? d.lanes.flatMap(l => l.requests).find(r => r.id === g.dataset.id) : null; };
  node.addEventListener('pointermove', e => { const r = e.pointerType === 'mouse' ? of(e) : null, id = r?.id ?? ''; if (id === last) return; last = id; tip?.remove(); tip = null; if (r) { tip = document.createElement('div'); tip.className = 'tip strand-tip'; tip.textContent = d.tip(r); node.append(tip); const b = e.target.closest('.strand').getBoundingClientRect(), m = node.getBoundingClientRect(); tip.style.left = Math.max(0, Math.min(m.width - tip.offsetWidth, b.left - m.left)) + 'px'; tip.style.top = b.bottom - m.top + 4 + 'px'; } });
  node.addEventListener('pointerleave', () => { last = ''; tip?.remove(); tip = null; });
  node.addEventListener('click', e => { const r = of(e); if (r) d.open(r.id); });
  let tip = null;
  const watch = new ResizeObserver(([e]) => { const w = Math.floor(e.contentRect.width); if (w && w !== W) { W = w; look(); } });
  watch.observe(node);
  return { draw(data) { if (data === d) return; d = data; look(); }, gone() { watch.disconnect(); } };
};
