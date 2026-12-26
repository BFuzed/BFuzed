// The engine: the logo opened wide (drawn by look/engine.js), with the words, the figures and the keys of this moment over it.
import { html, use } from '../../base/html.js';
import { store } from '../../base/store.js';
import { speeds, freeVram, manages, word as wordOf, state as stateNow } from '../../base/known.js';
import { clock, memoryFigure, speed, tokensAbout, percent, about, span, size, none } from '../../base/format.js';
import { engine } from '../../look/engine.js';
import { redraw } from '../../base/shell.js';
import { menu } from '../../parts/overlay.js';
import { act } from '../../parts/act.js';
import { chooser } from '../../parts/chooser.js';
import { pauseItems, unloadNote, unload } from '../../parts/remote.js';
import { W } from './words.js';

const E = W.engine;

// the drawing lives longer than one picture; it is painted when the state, the size or a second of work is new
const drawing = node => {
  const e = engine(node, { read }); let last = '';
  return {
    draw(d) { const key = [d.state, Math.round((d.done ?? 0) * 200), d.pulse?.until, d.pulse?.output.length].join(); if (key === last) return; last = key; e.draw({ state: d.state, done: d.done, output: d.pulse?.output ?? [], prompt: d.pulse?.prefill ?? [], prefill: d.pulse?.prefill ?? [], rests: d.pulse?.rests ?? [], failed: d.pulse?.failed ?? [] }); },
    gone: () => e.gone(),
  };
};
// the figures of the second under the pointer, with its time by the clock: the glass shows only work, so the rests after it are counted back in. Over a pause (part: where in it) the clock runs through all of it
function read({ index, part, output, prompt }) {
  const p = store.pulse; if (!p) return '';
  const time = p.until - (p.output.length - 1 - index) - p.rests.reduce((a, [i, s]) => i > index ? a + s : a, 0);
  if (part !== undefined) return clock(time - 1 - (1 - part) * (p.rests.find(([i]) => i === index)?.[1] ?? 0), true) + '  ' + E.rested;
  return clock(time, true) + '  ' + ([output > 0 && speed(output) + ' tokens/s', prompt > 0 && speed(prompt) + ' tokens/s prefill'].filter(Boolean).join(', ') || E.nothing);
}

// the first download fills the engine itself with light
// between its last byte and the load there is a moment in which nothing is under way: then it is still being verified, and nothing else appears
let last = null, wait = 0;
export function firstDownload() {
  if (stateNow() === 'lost') return null;                                        // without the server nobody knows how far it is
  // a level that lies here already, never loaded: only a download that is to be loaded comes before it
  const s = store.engine?.state; if (s !== 'none' && !(s === 'unloaded' && store.start)) { last = null; return null; }
  const all = Object.values(store.downloads?.items ?? {}).filter(d => !['done', 'failed'].includes(d.state)), d = all.find(d => d.load_after) ?? (s === 'none' ? all[0] : null);
  if (d) { last = { d, at: performance.now() }; return d; }
  if (!last?.d.load_after || Object.values(store.downloads?.items ?? {}).some(d => d.state === 'failed')) return null;
  const over = 3000 - (performance.now() - last.at); if (over <= 0) { last = null; return null; }
  clearTimeout(wait); wait = setTimeout(redraw, over + 20);
  return { ...last.d, state: 'checking', done: last.d.bytes, left: null, speed: null };
}

export function theEngine(s) {
  const e = store.engine, v = speeds(), d = firstDownload(), l = e?.loading, state = d ? d.state === 'checking' ? 'verifying' : 'downloading' : s;
  const done = d ? d.done / d.bytes : l?.percent != null ? l.percent / 100 : 0, m = d?.model ?? (s === 'none' ? null : e?.model), on = e?.loaded, f = figures(state, v, d, l, done);
  const word = d ? state === 'verifying' ? E.verifying : d.state === 'paused' ? E.halted : d.state === 'waiting' ? E.held : E.downloading : s === 'none' && store.start ? store.start.found?.complete ? wordOf('unloaded') : E.noModel : null;
  return html`<section class="engine ${store.start && s === 'none' && !d && 'is-first'}" aria-label="Engine" ${use(drawing, { state, done, pulse: store.pulse })}>
    <div class="engine-drawing"></div>
    <h2 class="engine-state">${word ?? wordOf(s)}</h2><p class="engine-model">${m?.name}${m && html`<span class="engine-number"> ${m.number}</span>`}</p>${l?.text && s === 'loading' ? html`<p class="engine-step">${l.text}</p>` : d ? html`<p class="engine-step">${size(d.done)} of ${size(d.bytes)}${d.speed ? ', ' + size(d.speed) + '/s' : ''}</p>` : null}
    <p class="engine-read" hidden></p><b class="engine-big">${f.big}</b><span class="engine-unit" aria-label=${/^tokens\/s/.test(f.unit) ? f.unit.replace('tokens/s', E.spoken) : null}>${f.unit.split(', ')[0]}${f.unit.includes(', ') && html`<span class="engine-more">, ${f.unit.split(', ')[1]}</span>`}</span>${f.side && html`<span class="engine-side"><b>${f.side[0]}</b>${f.side[1]}</span>`}
    ${s === 'ready' && store.pulse?.until && html`<span class="engine-until">${E.until(store.pulse.until)}</span>`}
    ${m && html`<p class="engine-stamp" data-tip=${facts(on)}><b>${m.level}</b><small>${on?.context ? E.context(tokensAbout(on.context), m.lossless) : m.lossless ? E.lossless : null}</small>${on?.context && html`<span class="only-read">${facts(on)}</span>`}</p>`}
    <div class="engine-keys">${manages() && keys(s, e, d)}</div></section>`;
}
// the plate has room for a dozen letters; the whole of it is said by the tip
const facts = on => on?.context ? E.stamp(on.context, on.draft, on.vision) : null;

// one large figure, and the second one that belongs to it
function figures(s, v, d, l, done) {
  if (d) return { big: percent(done), unit: E.downloaded, side: d.left ? [about(d.left), E.left] : null };
  if (s === 'loading') return { big: l?.percent == null ? '' : l.percent + ' %', unit: E.loaded, side: l?.left != null ? [about(l.left), E.left] : null };
  if (s === 'updating') return { big: l?.left != null ? about(l.left) : '', unit: l?.left != null ? E.left : '' };
  if (s === 'lost') return none(v.output ?? v.last_output) ? { big: '', unit: '' } : { big: speed(v.output ?? v.last_output), unit: E.at(store.link.since) };
  if (s === 'working') { const only = !v.output && v.prefill; return only ? { big: speed(v.prefill), unit: E.prefill, side: v.last_output ? [speed(v.last_output), E.tokens] : null } : none(v.output ?? v.last_output) ? { big: '', unit: '' } : { big: speed(v.output ?? v.last_output), unit: E.tokens, side: v.prefill ?? v.last_prefill ? [speed(v.prefill ?? v.last_prefill), E.prefill] : null }; }
  if (s === 'ready') return none(v.last_output) ? store.recent && !store.recent.order ? { big: '–', unit: E.none } : { big: '', unit: '' } : { big: speed(v.last_output), unit: E.last, side: none(v.last_prefill) ? null : [speed(v.last_prefill), E.prefill] };
  if (s === 'unloading') return { big: '', unit: E.saving };
  const free = freeVram(); return none(free) ? { big: '', unit: '' } : { big: memoryFigure(free), unit: E.free };
}

// the two arms are the two keys, and they keep their meaning: left another model goes in, right is the one thing to do with this one; the plate below holds the pause
function keys(s, e, d) {
  const put = (text, f, main) => html`<button type="button" class="key engine-put ${main && 'main'}" onclick=${f}>${text}</button>`, take = (text, f, main, tip) => html`<button type="button" class="key engine-take ${main && 'main'}" data-tip=${tip ?? null} onclick=${f}>${text}</button>`;
  const change = () => chooser(), load = () => act('v1/load', { wait: false });
  const pause = html`<button type="button" class="key engine-hold" aria-haspopup="menu" aria-expanded="false" onclick=${ev => menu(ev.currentTarget, () => ({ head: html`<b>${E.pause}</b><p>${unloadNote('pause')}</p>`, items: pauseItems() }), { label: E.pause, align: 'end' })}>${E.pause}</button>`;
  if (d) return html`${d.state === 'paused' ? take(E.resume, () => act('v1/downloads/resume', { id: idOf(d) }), true) : take(E.pauseDownload, () => act('v1/downloads/pause', { id: idOf(d) }))}`;
  switch (s) {
    case 'none': { const some = Object.values(store.library?.models ?? {}).some(m => Object.values(m.levels).some(l => l.state === 'ready')); return store.start ? null : some ? put(E.choose, change, true) : put(E.download, () => { location.hash = '#models'; }, true); }
    case 'unloaded': return html`${put(E.change, change)}${take(E.load, load, true)}${pause}`;
    case 'failed': return html`${put(E.change, change)}${take(E.again, load, !e.failed?.keys?.length)}`;              // a key that solves it comes first
    case 'paused': return html`${put(E.change, change)}${take(E.resume, () => act('v1/resume', {}), true)}`;
    case 'loading': return take(E.stop, () => act('v1/load/stop', {}));
    case 'ready': case 'working': return html`${put(E.change, change)}${take(E.unload, unload, false, unloadNote())}${pause}`;
    default: return null;
  }
}
const idOf = d => Object.entries(store.downloads.items).find(([, x]) => x === d)?.[0];
