// The tray: everything that is on its way, above the list, only while there is something in it. It says what is being fetched now, and why. All keys of a download are here and nowhere else.
import { html, each } from '../../base/html.js';
import { store } from '../../base/store.js';
import { size, sizeOf } from '../../base/format.js';
import { redraw } from '../../base/shell.js';
import { key, link, copy } from '../../parts/key.js';
import { menu } from '../../parts/overlay.js';
import { thread } from '../../parts/bar.js';
import { sendError } from '../../parts/reports.js';
import { fuse, sign, symbolOf } from '../../parts/sign.js';
import { items, jobs, part, settled } from './data.js';
import * as do_ from './actions.js';
import { W } from './words.js';

const T = W.tray, FEW = 4;
let all = false, seen = new Set();
// Rows keep their places: a key that is pressed never makes its row jump. Folded, those stay in sight that run, that need the person, or that were seen before
const NOW = ['failed', 'running', 'checking'];
function folded(rows) {
  if (all || rows.length <= FEW + 1) return rows;
  const shown = new Set(rows.filter(r => r.j || NOW.includes(r.d.state) || seen.has(r.id)));
  for (const r of [...rows].sort((a, b) => (b.d?.state === 'done') - (a.d?.state === 'done'))) if (shown.size < FEW) shown.add(r);
  return rows.filter(r => shown.has(r));
}

// only: one model, on the phone, where the list with the whole tray is another page
export function tray(only = null) {
  const list = items().filter(d => !settled(d) && (!only || d.model?.family === only.id)), work = jobs().filter(j => !only || j.title.includes(only.title)); if (!list.length && !work.length) { seen.clear(); all = false; return null; }
  const on = list.filter(d => ['running', 'checking'].includes(d.state)), stop = list.filter(d => ['running', 'queued', 'waiting', 'checking'].includes(d.state)), held = list.filter(d => d.state === 'paused'), up = store.link?.state !== 'lost', rows = [...list.map(d => ({ id: d.id, d })), ...work.map(j => ({ id: j.id, j }))], shown = folded(rows), d = store.downloads;
  if (!all) seen = new Set(shown.map(r => r.id));
  return html`<section class="panel models-tray fits-here" id="models-downloads" aria-label=${T.title}>
    <header class="panel-head"><h2>${list.length ? T.title : T.jobs[work[0].kind]}</h2>${list.length > 0 && html`<p>${!up ? '' : on.length ? T.running(on.length, d.speed) : held.length ? T.paused : ''}</p>`}
      ${list.length > 0 && html`<div class="keys">${d.awake && on.length > 0 && up && html`<span class="quiet-words models-tray-awake">${link(T.awake, '#settings/power')}</span>`}${limit(d.limit)}${stop.length ? key(T.pauseAll, () => do_.pause(), { small: true }) : held.length > 1 ? key(T.resumeAll, () => do_.resume(), { small: true }) : null}</div>`}</header>
    <div class="models-rows">${each(shown, r => r.id, r => r.d ? downloadRow(r.d) : jobRow(r.j))}</div>
    ${rows.length > FEW + 1 && (all || shown.length < rows.length) && html`<p class="models-tray-more">${link(all ? T.less : T.more(rows.length - shown.length), () => { all = !all; redraw(); })}</p>`}</section>`;
}

const MB = 1e6, LIMITS = [0, 5, 10, 25, 50];
const limit = now => html`<button type="button" class="key small models-tray-limit" aria-haspopup="menu" aria-expanded="false" onclick=${e => menu(e.currentTarget, () => [
  ...[...new Set([...LIMITS, (store.downloads?.limit ?? 0) / MB])].map(v => ({ text: v ? T.mb(v) : T.off, note: v ? null : T.limitText, tick: v * MB === (store.downloads?.limit ?? 0), do: () => do_.setLimit(v * MB) })), '-', { text: T.custom, do: async () => (await import('./sheets.js')).limitSheet(store.downloads?.limit) }], { label: T.limitTitle, align: 'end', topics: ['downloads'] })}>${T.limit(now)}${sign('down')}</button>`;

// what is being fetched now, and why it is needed
function doing(d) {
  const mine = d.files?.filter(f => !f.by) ?? [], now = mine.find(f => f.state === 'running') ?? mine.find(f => f.state !== 'done'), next = mine.filter(f => f !== now && f.state !== 'done' && f.bytes > d.bytes / 20), shared = now && now.role !== 'model' && store.library?.models?.[d.model?.family]?.files?.[now.role]?.needed;
  if (!d.model || mine.length < 2 || !now) return null;
  return html`<b>${T.now_(now.title, now.bytes, shared ? T.once : null, now.done)}</b>${next.length > 0 && html` ${T.next(next.map(f => `${f.title}, ${size(f.bytes)}`))}`}`;
}

// the download of a new version of the program has no model: one row, not its parts, and what ends it is called "Cancel"
const KIND = { paused: 'is-held', failed: 'is-bad', waiting: 'is-held', queued: 'is-held', checking: 'is-prompt' };
export function downloadRow(d) {
  const name = d.model ? [d.model.name, d.model.level ?? d.files?.[0]?.title].filter(Boolean).join(' ') : d.title, what = t => ({ small: true, label: `${t}, ${name}` });
  const K = {
    pause: () => d.model && key(T.pause, () => do_.pause(d), what(T.pause)), resume: () => key(T.resume, () => do_.resume(d), what(T.resume)), discard: () => d.model ? key(T.discard, () => do_.discard(d), { ...what(T.discard), quiet: true }) : key(T.cancel, () => do_.discard(d), what(T.cancel)),
    try: () => key(T.try, () => do_.resume(d), what(T.try)), again: () => key(T.again, () => do_.resume(d), what(T.again)), now: () => key(T.now, () => do_.first(d), what(T.now)), newest: () => key(T.newest, () => do_.download({ model: d.id, newer: true }, { title: d.model?.level, always: true }), what(T.newest)), copy: () => key(T.copy, () => copy('sudo apt install libcurl4'), { small: true }),
  };
  const keys = {
    running: ['pause', 'discard'], queued: ['now', 'discard'], checking: [], paused: ['resume', 'discard'], offline: ['try', 'discard'], server: ['try', 'discard'], limit: ['try', 'discard'], shared: ['discard'], loading: [], held: ['discard'], full: ['discard'], drive_gone: ['discard'], in_use: ['discard'],
    damaged: ['again', 'discard'], damaged_there: ['again', 'discard'], changed: ['newest', 'discard'], gone: ['again', 'discard'], refused: ['again', 'discard'], certificate: ['again'], proxy: ['again'], no_library: ['copy', 'again'],
  }[d.reason && d.state !== 'paused' ? d.reason : d.state] ?? ['again', 'discard'];
  const told = d.state === 'paused' && /\d/.test(d.text ?? '');                  // "Paused, 18.2 of 29.3 GB": the sentence has the amount already
  const lost = store.link?.state === 'lost', moves = ['running', 'checking'].includes(d.state), number = d.model?.number ?? '';       // without a connection nobody knows what it does now
  const fuseState = d.state === 'done' ? 'here' : moves && !lost ? 'coming' : d.done ? 'held' : 'queued', live = d.state === 'running' && !lost;
  return html`<div class="download is-${d.state} ${d.state === 'failed' && 'is-bad'}" id=${'models-download-' + d.id.replace(/\W/g, '-')}>${number ? fuse(number, fuseState, { size: 'l', done: part(d) }) : html`<i class="models-part">${d.model ? sign('file') : symbolOf('loading', 66, part(d))}</i>`}<b>${d.model?.name ?? d.title}${d.model && !number && html`<small>${d.files?.[0]?.title}</small>`}</b>
    <div class="download-body">${d.state !== 'done' && thread(d.state === 'checking' ? d.checked ?? 1 : part(d), lost && moves ? 'is-held' : KIND[d.state] ?? '')}<p>${live ? doing(d) ?? (d.load_after ? T.then : '') : lost && moves ? '' : d.text}${live && d.load_after && doing(d) && html` ${T.then}`}</p></div>
    <div class="download-figures">${d.state !== 'done' && !told && html`<b>${sizeOf(d.done, d.bytes)}</b><small>${live ? T.rate(d.speed, d.left) : ''}</small>`}</div>
    <div class="keys">${d.state === 'done' ? html`${d.model?.level && key(T.load, () => { do_.put_away(d); do_.load({ id: d.model.id }); }, what(T.load))}<button type="button" class="note-x" aria-label=${T.close} onclick=${() => do_.put_away(d)}>${sign('close')}</button>` : html`${keys.filter(k => k !== 'discard').map(k => K[k]())}${d.state === 'failed' && d.error && sendError(d.error, { quiet: true })}${keys.includes('discard') && K.discard()}`}</div></div>`;
}

// moving and verifying files: the same row, the same place
export function jobRow(j) {
  const end = ['done', 'failed'].includes(j.state), bad = j.state === 'failed' || j.damaged > 0;
  return html`<div class="download is-job"><i class="models-part">${sign(j.kind === 'move' ? 'folder' : bad ? 'error' : 'tick')}</i><b>${j.title}</b>
    <div class="download-body">${!end && thread(j.bytes ? j.done / j.bytes : 0, j.state === 'running' ? '' : 'is-held')}<p class=${bad && 'is-bad'}>${j.text}</p></div>
    <div class="download-figures">${!end && html`<b>${sizeOf(j.done, j.bytes)}</b><small>${T.rate(j.speed, j.left)}</small>`}</div>
    <div class="keys">${end ? html`${j.damaged > 0 && key(T.repair, () => { do_.endJob(j); do_.repairFile(j.path); }, { small: true })}<button type="button" class="note-x" aria-label=${T.close} onclick=${() => do_.endJob(j)}>${sign('close')}</button>` : key(T.cancel, () => do_.endJob(j), { small: true })}</div></div>`;
}
