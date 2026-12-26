// The first start: one recommended model with everything one has to know, one main key, and quietly beside it the other ways. Drawn on the Dashboard below the engine, from the topic `start`:
// what is offered, what lies here already, what is in the way.
//   offer()      as long as no model was ever here
//   slow(d)      while the first one is on its way and takes long: how long, and the smaller one that would be here much sooner
import { html } from '../../base/html.js';
import { store } from '../../base/store.js';
import { post } from '../../base/api.js';
import { redraw, style } from '../../base/shell.js';
import { size, names, memory } from '../../base/format.js';
import { manages, levels } from '../../base/known.js';
import { key, link, copyKey } from '../../parts/key.js';
import { act } from '../../parts/act.js';
import { sorry, help } from '../../parts/overlay.js';
import { chooser } from '../../parts/chooser.js';
import { fuse, sign } from '../../parts/sign.js';
import { model, whole, folderPath, fitWords, shown, DOCS } from './data.js';
import { speedText } from './level.js';
import { busyLine } from './busy.js';
import { choosePath } from './picker.js';
import { addFolder } from './disk.js';
import * as do_ from './actions.js';
import { W } from './words.js';

const F = W.first, HALF_AN_HOUR = 1800;
let other = null, asked = false;                 // the smaller one was chosen: its plan

await style('web/places/models/offer.css');

// what lies here is the first step when this computer can run it. A level that is too large is none, as long as there is something else to say
function usable(s) {
  const f = s.found, l = f && model(f.level.family).levels.find(x => x.id === f.level.id);
  return f && (l?.fit?.word !== 'too_large' || !(s.offer || s.problem)) ? f : null;
}

export function offer() {
  const s = store.start; if (!s) return null;
  if (!manages()) return null;
  const have = usable(s);
  if (s.problem?.kind === 'nothing_fits' && !s.offer && !have) return html`<div class="offer is-plain"><div class="offer-side">${besides(s)}</div></div>`;       // there is no good next step, and the page does not pretend one
  const stop = !have && !s.offer && s.problem, main = have ? found(have) : stop ? stopped(stop) : theOffer(s);
  return html`<div class="offer"><section class=${stop && !/driver/.test(stop.kind) ? 'offer-stop' : 'panel offer-main'}>${main}</section><aside class="offer-side">${besides(s)}</aside></div>`;
}

// ---- the offer: what it is, what it costs, where it goes, one key
function theOffer(s) {
  const o = other ?? { ...s.offer, id: s.offer.level.id }, l = o.level, ple = o.parts?.find(p => !p.optional && !['model', 'tokenizer'].includes(p.role)), short = typeof o.short === 'string' ? o.short : o.short ? F.space(o.free, 0) : null, p = s.problem, what = ple && model(l.family ?? l.id.split('/')[0]).files.find(f => f.role === ple.role)?.help, elsewhere = async () => { const path = await choosePath({ want: 'folder', start: o.folder, need: o.bytes, take: path => post('v1/library/models_folder', { path }) }); if (path && other) take(o.id); };
  const get = async () => { if (await act('v1/downloads/add', { model: l.id, load_after: true })) other = null; };
  return html`${p && html`<p class="offer-note">${sign(p.kind === 'offline' ? 'network' : 'info')}<span>${p.kind === 'foreign' ? F.foreign(p.count, p.suffix) : p.kind === 'offline' ? F.offline : p.kind === 'blocked' ? F.blocked : p.text}</span>${['offline', 'blocked'].includes(p.kind) && key(F.try, () => act('v1/library/refresh', {}), { small: true })}</p>`}
    ${busyLine(model(l.family ?? l.id.split('/')[0]).levels.find(x => x.id === l.id))}<p class="offer-for">${other ? F.smaller : F.for(o.gpu)}</p><div class="offer-name"><h2>${l.name}</h2>${fuse(l.number, 'available', { size: 'l' })}</div>
    <p class="offer-good">${o.good_at} ${o.fit && html`<span>${fitWords({ text: o.fit })}.</span>`}</p>
    <dl class="offer-facts"><div><dt>${F.download}</dt><dd><b>${size(o.bytes)}</b>${ple && F.with(ple.title, ple.bytes)}</dd></div><div><dt>${F.speed}</dt><dd>${o.speed ? F.onGpu(o.speed) : F.unknown}</dd></div>
      <div><dt>${F.folder}</dt><dd class="is-path">${shown(o.folder)} ${link(F.change, elsewhere)}</dd></div><div><dt>${F.disk}</dt><dd class=${short && 'is-bad'}>${short ?? F.space(o.free, o.after)}</dd></div></dl>
    ${ple && html`<p class="quiet-words offer-why">${F.ple(ple.title)} ${what && help({ title: ple.title, text: [what], docs: DOCS[ple.role] })}</p>`}
    <div class="keys">${short ? key(F.short, elsewhere, { main: true }) : key(F.go, get, { main: true, off: p?.kind === 'offline' ? F.offline : null })}<span class="quiet-words">${!short && F.loads + ' '}${F.license(o.license)} ${o.license_page && link(F.read, o.license_page)}${o.terms && html` ${o.terms_url ? link(o.terms, o.terms_url) : o.terms}`}</span></div>`;
}

// ---- something lies in the models folder already
const lacks = f => F.missing(names(f.missing.map(x => `${x.title} (${size(x.bytes)})`)));
function found(f) {
  const m = model(f.level.family), l = m.levels.find(x => x.id === f.level.id), lack = f.missing?.[0], file = lack && m.files.find(x => x.role === lack.role), coming = Object.values(store.downloads?.items ?? {}).some(d => d.model?.family === m.id && d.state !== 'done'), many = f.missing?.length > 1;
  return html`<p class="offer-for">${F.lies}</p><div class="offer-name"><h2>${f.level.name}</h2>${fuse(f.level.number, f.complete ? 'here' : 'bad', { size: 'l' })}</div>
    <p class="offer-good">${m.good_at}${l?.fit && html` <span>${fitWords(l.fit)}.</span>`}</p>
    <dl class="offer-facts is-one"><div><dt>${F.level}</dt><dd>${size(l?.bytes)} <span class="quiet-words">${l?.file?.path && shown(folderPath(l.file.path))}</span></dd></div>${(f.missing ?? []).map(x => html`<div><dt>${x.title}</dt><dd><span class="is-bad">${W.files.none}</span> <span class="quiet-words">${size(x.bytes)}. ${file?.role === x.role && !whole(file) && file.about}</span></dd></div>`)}</dl>
    <div class="keys">${f.complete ? key(`${F.load} ${f.level.level}`, () => do_.load(f.level), { main: true }) : lack && !coming && many ? html`${key(W.model.parts(f.missing.length, f.missing.reduce((a, x) => a + x.bytes, 0)), () => act('v1/downloads/add', { model: f.level.id, parts: [], load_after: true }), { main: true })}${key(W.model.folder, addFolder)}` : lack && !coming && html`${key(`${F.get(lack.title)}, ${size(lack.bytes)}`, () => act('v1/downloads/add', { model: f.level.id, role: lack.role, load_after: true }), { main: true })}${key(F.file, () => do_.chooseFile(m, lack.role))}`}</div>`;
}

// ---- this computer cannot run any: what was found, what is needed, and "Check again"
const stops = p => p.text ?? (p.kind === 'no_gpu' || p.kind === 'gpu_too_old' ? F.gpu(p.found) : p.kind === 'driver' || p.kind === 'driver_missing' ? F.driver(p.installed, p.needed) : p.kind === 'nothing_fits' ? F.nothing(memory(p.vram), memory(p.ram), p.needs) : F.offline);
const stopped = p => html`${/driver/.test(p.kind) && html`<div class="copy-row"><span>${F.driverPage}</span><code>${shown(F.link)}</code>${copyKey(F.link)}</div>`}
    <div class="keys">${key(F.check, async () => { asked = true; redraw(); await act('v1/hardware/look', {}); asked = false; redraw(); }, { main: true, off: asked })}</div>`;

// the sentence below the engine as long as no model was ever here: what was found, what is in the way; else null, and the Dashboard says its own
export function sentence() {
  const s = store.start; if (!s) return null;
  const f = usable(s); if (f) return `${F.found(`${f.level.name} ${f.level.level}`)}.${f.complete ? '' : ' ' + lacks(f)}`;
  return s.problem && !s.offer ? stops(s.problem) : s.found ? F.start : null;
}

// ---- the quiet ways beside it
async function take(id) {
  try {
    const p = await post('v1/downloads/plan', { model: id }), m = model(id.split('/')[0]), l = m.levels.find(x => x.id === id);
    other = { id, level: p.model, good_at: m.good_at, fit: l?.fit?.text, speed: l?.speed?.value ?? null, bytes: p.to_fetch, folder: p.folder, free: p.drive?.free, after: p.drive?.after, short: p.problems?.[0]?.text ?? null, parts: p.files.filter(f => !f.there), license: m.license?.name, license_page: m.license?.url, terms: m.license?.terms, terms_url: m.license?.terms_url };
    redraw();
  } catch (e) { sorry(e); }
}
function besides(s) {
  const way = (title, text, k) => html`<div class="offer-way"><b>${title}</b><p>${text}</p>${k}</div>`, small = s.smaller, a = s.offer, more = levels().filter(l => l.level.state === 'ready').length - 1;
  return html`${usable(s) ? s.found.complete && more > 0 && way(F.another, F.here(more), key(F.other, () => chooser(), { small: true })) : other ? a && way(F.for(a.gpu), `${a.level.name} ${a.level.number}: ${size(a.bytes)}. ${a.fit}`, key(F.take, () => { other = null; redraw(); }, { small: true }))
      : small && way(F.smaller, `${small.level.name} ${small.level.number}: ${size(small.bytes)}. ${[small.fit, small.speed && speedText({ value: small.speed }) + ' tokens/s'].filter(Boolean).join(', ')}`, key(F.take, () => take(small.level.id), { small: true }))}
    ${way(F.all, F.count(s.models, s.levels), key(F.browse, () => { location.hash = '#models'; }, { small: true }))}
    ${way(F.have, F.show, key(F.choose, addFolder, { small: true }))}`;
}

// ---- the first download takes long: say how long, and what would be here much sooner
export function slow(d) {
  const small = store.start?.smaller, id = small?.level?.id; if (!d?.left || !d.speed || d.left < HALF_AN_HOUR || d.model?.id === id || !small || store.downloads?.items?.[id]) return null;
  const time = small.bytes / d.speed; if (time > d.left / 2) return null;
  return html`<p class="offer-slow">${F.slow(d.left, `${small.level.name} ${small.level.level}`, time)} ${link(F.first, () => act('v1/downloads/add', { model: id, load_after: true, first: true }))}</p>`;
}
