// Dashboard: what is it doing, why, what comes next? One look, one answer. The engine, one sentence, the running requests, VRAM; everything else is quiet.
// The same three zones in every state, and the one thing that matters now stands first.

import { html, each } from '../../base/html.js';
import { store } from '../../base/store.js';
import { redraw, style } from '../../base/shell.js';
import { state, cards, manages, kept, keep, worked } from '../../base/known.js';
import { size, memory as ram, memoryFigure, int, none } from '../../base/format.js';
import { key, link } from '../../parts/key.js';
import { sign } from '../../parts/sign.js';
import { menu } from '../../parts/overlay.js';
import { tube, legend, gauge } from '../../parts/bar.js';
import { empty, panelHead } from '../../parts/text.js';
import { way } from '../../parts/way.js';
import { theEngine, firstDownload } from './engine.js';
import { sentence, reasonOf, reasonKey, first as opening } from './say.js';
import { notes } from './notes.js';
import { W } from './words.js';

// parts of other places: they own the rows, this place shows them
const parts = {}, tried = {};
// fetched when it is needed first, and only while the server is there. What has failed is asked for again with the next picture, under another name: a browser remembers that it failed
const need = (name, path, sheet) => {
  if (parts[name] === undefined && store.link.state === 'up') {
    parts[name] = null; const n = tried[name];
    Promise.all([import(`../${path}${n ? '?' + n : ''}`), sheet && style('web/places/' + sheet)]).then(([m]) => { parts[name] = m; redraw(); }).catch(e => { console.warn(e.message); tried[name] = (n ?? 0) + 1; if (tried[name] < 4) { delete parts[name]; setTimeout(redraw, 1000); } });
  }
  return parts[name];
};

const byTime = (o, f) => Object.entries(o ?? {}).sort((a, b) => f(a[1]) - f(b[1]));

export default {
  topics: ['engine', 'work', 'recent', 'pulse', 'memory', 'readings', 'notes', 'server', 'settings', 'library', 'catalog', 'start', 'clients', 'downloads'],
  closed() { beginning = false; },
  view() {
    // until the first load ever the part below the engine shows what to begin with, whether something lies here already or not
    const now = state(), s = store.start && now === 'unloaded' ? 'none' : now, first = s === 'none' && !!store.start, start = first && need('offer', 'models/offer.js', 'models/offer.css'), coming = firstDownload();
    opening.sentence = start?.sentence;
    // once it has begun, the first start stays on the screen as long as the person stays here: the reply to the first question must not vanish with the question
    if (first || (never() && ['ready', 'loading'].includes(s) && manages())) beginning = true; else if (!['ready', 'working', 'loading'].includes(s) || (asked(false) && !asked(true))) beginning = false;
    return html`
      ${theEngine(s)}
      <div class="say"><div class="say-words"><h1>${sentence(s)}</h1>${reason(s, first || coming)}${coming && start?.slow?.(coming)}</div>${s !== 'none' && quick()}</div>
      ${notes()}
      ${beginning ? begin(s) : html`<div class="bench">${requests(s)}${memory(s)}</div>`}`;
  },
};

// why, and what comes next: words of the server, and the one key that belongs to them
const reason = (s, begins) => {
  const e = store.engine, text = begins ? '' : reasonOf(s); return html`${text && html`<p class="reason">${text} ${manages() && reasonKey(s)}</p>`}${s === 'failed' && manages() && e.failed?.keys?.length > 0 && html`<div class="keys reason-keys">${e.failed.keys.map((k, i) => way(k, { main: i === 0 }))}</div>`}
    ${!manages() && store.server && html`<p class="reason elsewhere">${W.elsewhere.managed(store.server.computer)} ${link(W.elsewhere.enter, '#enter')}</p>`}`;
};

// the first start, step by step: the offer; while the model comes, the one useful thing to do; when it is there, one test question
let beginning = false;
// whose requests there are: those of clients (false), the test question of this page (true)
const asked = test => [store.work?.running, store.work?.queued, store.recent?.requests].flatMap(o => Object.values(o ?? {})).some(r => !!r.test === test);
const never = () => { const r = store.recent; return !!r && !worked().length && (r.order ?? 0) <= Object.keys(r.requests ?? {}).length && !Object.keys(store.work?.running ?? {}).length; };
function begin(s) {
  const d = firstDownload(), connect = () => need('connect', 'api/connect.js', 'api/api.css')?.connect({ short: true });
  if (d) return html`<div class="bench"><section class="panel">${panelHead(W.first.connect, W.first.early)}${connect()}</section><section class="panel first-files"><h2>${W.first.files}</h2><div class="rows">${d.files.map(f => html`<div class="row"><b>${f.title}</b><span>${size(f.bytes)}</span><span>${f.state === 'done' ? W.first.verified : f.done ? W.first.done(size(f.done)) : ''}</span></div>`)}</div></section></div>`;
  if (s === 'none') return need('offer', 'models/offer.js', 'models/offer.css')?.offer();
  const clients = asked(false);                             // the first request of a client is what one has connected it for: it stands first, and the recipes have done their work
  return html`<div class="bench"><div class="first-try">${clients && requests(s)}<section class="panel">${panelHead(W.first.ask)}${need('try', 'api/try.js', 'api/api.css')?.tryIt({ main: never() })}</section>${!clients && html`<section class="panel">${panelHead(W.first.clients)}${connect()}</section>`}</div>${memory(s)}</div>`;
}

const quick = () => manages() ? need('quick', 'settings/quick.js')?.quick() : null;

// on a phone the last requests and the readings of the GPU are folded: running requests and VRAM are what one looks for there
const phone = matchMedia('(max-width: 620px)'), unfolded = new Set();
phone.addEventListener('change', redraw);
const flip = name => () => { unfolded.has(name) ? unfolded.delete(name) : unfolded.add(name); redraw(); };

// ---------------------------------------------------------------- requests
const FEW = 8;
function requests(s) {
  if (!store.work && !store.recent) return null;             // nobody has told: nothing is said about them, not even that there are none
  const w = store.work ?? {}, rows = need('request', 'activity/request.js', 'activity/request.css'), running = byTime(w.running, r => r.started), queued = byTime(w.queued, r => r.started), last = Object.entries(store.recent?.requests ?? {}).sort((a, b) => b[1].order - a[1].order).slice(0, 5);
  if (!running.length && !queued.length && !last.length) return html`<section class="panel requests">${empty(W.requests.none, link(W.requests.connect, '#api'))}</section>`;
  const live = [...running, ...queued], say = [running.length > 0 && w.parallel && W.requests.of(running.length, w.parallel), queued.length > 0 && W.requests.queued(queued.length)].filter(Boolean).join(', ');
  const folded = phone.matches && !unfolded.has('last'), fold = text => html`<button type="button" class="fold" aria-expanded=${!folded} onclick=${flip('last')}><h2>${text}</h2>${sign('down')}</button>`;
  return html`<section class="panel requests fits-here" aria-label=${W.requests.title}>
    ${live.length || !phone.matches ? html`<header class="panel-head"><h2>${live.length ? W.requests.title : W.requests.last}</h2>${say && html`<p>${say}</p>`}${live.length > 1 && manages() && rows?.stopAll && html`<div class="keys">${rows.stopAll()}</div>`}</header>` : null}
    ${rows && live.length > 0 && html`<div class="runs">${each(live.slice(0, FEW), ([id]) => id, ([id, r]) => r.phase ? rows.liveRow(id, r) : rows.queuedRow(id, r))}${live.length > FEW && html`<p class="more-runs">${W.requests.more(live.length - FEW)}</p>`}</div>`}
    ${phone.matches && last.length > 0 && fold(W.requests.last)}
    ${rows && last.length > 0 && !folded && html`<table class="table last">${rows.endedHead({ short: true })}<tbody>${each(last, ([id]) => id, ([id, r]) => rows.endedRow(id, r, { short: true }))}</tbody></table>`}
    ${!folded && html`<p class="all">${link(W.requests.all, '#activity/requests')}<a href="#activity/statistics">${W.requests.today(w.today)}</a></p>`}</section>`;
}

// ---------------------------------------------------------------- GPU and memory
function memory(s) {
  const m = store.memory; if (!m) return null;
  const r = store.readings, all = cards(), used = all.filter(c => c.role !== 'unused'), idle = all.filter(c => c.role === 'unused'), open = kept('details', false), up = ['ready', 'working'].includes(s);
  return html`<section class="panel memory" aria-label=${W.memory.title}>
    <header class="panel-head"><h2>${W.memory.title}</h2>${manages() && up && html`<div class="keys">${key(W.memory.free, async () => (await import('../../parts/vram.js')).freeVram(), { small: true })}</div>`}</header>
    ${each(used.length ? used : all, c => c.index, c => {
      const now = r?.cards?.[c.index] ?? {};
      const readings = !phone.matches || unfolded.has('gpu');
      return html`<div class="card"><div class="device"><b>${phone.matches ? html`<button type="button" class="link" aria-expanded=${readings} onclick=${flip('gpu')}>${c.name}</button>` : c.name}</b><span><b>${memoryFigure(c.used)}</b>of ${ram(c.total)} VRAM</span></div>${tube(c.parts, c.total, { label: c.name })}${legend(c.parts, { open: { others: holders(c) } })}
        ${readings && html`<div class="gauges">${gauge(W.memory.load, now.load, '%', now.load / 100)}${gauge(W.memory.temperature, now.temperature, '°C', (now.temperature - 25) / 70, { warn: now.slowed === 'heat' })}${gauge(W.memory.power, none(now.power) ? null : Math.round(now.power), 'W', now.power / (now.power_limit || 600), { of: now.power_limit ? 'of ' + Math.round(now.power_limit) : null })}</div>`}</div>`;
    })}
    ${m.ram && html`<div class="ram"><div class="device"><b>RAM</b><span><b>${memoryFigure(m.ram.total - m.ram.free)}</b>of ${ram(m.ram.total)}</span></div>${tube(m.ram.parts, m.ram.total, { thin: true, label: 'RAM' })}${open && legend(m.ram.parts)}</div>`}
    ${open && details(r, used, m, up)}
    <div class="memory-foot"><button type="button" class="link" aria-expanded=${open} onclick=${() => { keep({ details: !open }); redraw(); }}>${open ? W.memory.less : W.memory.details}</button>${!open && html`<span>${W.memory.about}</span>`}${idle.length > 0 && html`<span>${idle.map(c => c.name).join(', ')}: ${W.memory.unused}</span>`}</div></section>`;
}
// who else holds VRAM: the largest first, the rest together
const holdersOf = c => Object.entries(store.memory?.holders ?? {}).map(([name, h]) => [name, h.cards?.[c.index] ?? (h.card === c.index ? h.bytes : 0)]).filter(([, bytes]) => bytes > 0).sort((a, b) => b[1] - a[1]);
const holders = c => holdersOf(c).length ? e => menu(e.currentTarget, () => {
  const list = holdersOf(c), rest = (cards().find(x => x.index === c.index)?.parts?.others ?? 0) - list.reduce((a, [, bytes]) => a + bytes, 0);
  return { head: html`<b>${W.memory.holders}</b>${[...list, ...(rest > 5e7 ? [[W.memory.rest, rest]] : [])].map(([name, bytes]) => html`<p class="holder">${name}<span>${ram(bytes)}</span></p>`)}`, items: [] };
}, { topics: ['memory'], label: W.memory.holders }) : null;
const row = (name, value, more) => value !== null && html`<div class="detail"><span>${name}</span><b>${value}</b>${more}</div>`;
function details(r, used, m, up) {
  const v = r?.verified, D = W.memory.detail, inRam = m.ram?.parts?.cache, onDisk = m.disk?.cache, cache = [!none(inRam) && `${ram(inRam)} ${D.ram}`, !none(onDisk) && `${size(onDisk)} ${D.drive}`].filter(Boolean).join(', ');
  return html`<div class="details">
    ${used.map(c => { const now = r?.cards?.[c.index] ?? {}, of = used.length > 1 ? c.name + ' ' : ''; return html`${row(of + D.clock, none(now.clock) ? null : int(now.clock) + ' MHz')}${row(of + D.pcie, none(now.pcie_in) ? null : `${size(now.pcie_in)}/s ${D.in}, ${size(now.pcie_out)}/s ${D.out}`)}`; })}
    ${row(D.cpu, none(r?.cpu) ? null : Math.round(r.cpu) + ' %')}
    ${m.disk?.weights > 0 && row(D.disk, size(m.disk.weights))}
    ${row(D.cache, cache || null, manages() && (inRam || onDisk) ? link(D.clear, async () => (await import('../../parts/vram.js')).clearCache()) : null)}
    ${v && up && row(D.verified, !v.on ? D.off : none(v.at) ? D.first : D.passes(v))}</div>`;
}
