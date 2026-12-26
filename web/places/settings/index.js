// Settings: how shall it behave? Everything the engine can do can be done here, and nobody has to. Left the subjects, right the rows of one: first what everybody needs, the rest folded.
import { html, each } from '../../base/html.js';
import { store, watch } from '../../base/store.js';
import { redraw } from '../../base/shell.js';
import { address, seek } from '../../base/address.js';
import { kept, keep, manages } from '../../base/known.js';
import { search, toggle } from '../../parts/field.js';
import { link } from '../../parts/key.js';
import { sign } from '../../parts/sign.js';
import { look, topic, book, rowsOf, custom, isCustom, hasAuto, reset, leave } from './data.js';
import { settingRow } from './row.js';
import { found, answersFor, place, slug, addressOf } from './finding.js';
import { modelHead } from './head.js';
import { finds } from './reports.js';
import { GROUPS, SUBJECTS, W, inner } from './words.js';

// subjects with a page of their own, or with something before or after their rows; each is fetched when it is opened for the first time
const PAGES = { lora: 'lora', presets: 'presets', loading: 'rules', memory: 'memory', folders: 'folders', hardware: 'hardware', appearance: 'look', power: 'power', checks: 'checks', keyboard: 'keyboard', backup: 'backup', command: 'command', about: 'about', start: 'studio', games: 'studio', mini: 'studio' };
const pages = {};
const page = id => { const name = PAGES[id]; if (!name) return null; if (!(name in pages)) { pages[name] = null; import(`./${name}.js`).then(m => { pages[name] = m; redraw(); }); } return pages[name]; };

let text = '';                                   // of the search
const isThere = s => s.group !== 'studio' || store.server?.edition === 'studio';
const hasRows = s => s.id !== 'lora' || rowsOf('lora').length > 0;
const subjects = () => SUBJECTS.filter(s => isThere(s) && hasRows(s));

// #settings/generation, #settings/context-length, #settings/custom, #settings?show=waiting -> the subject, and the row that is meant
const LISTS = new Set(['custom', 'waiting']);    // rows of all subjects
function where({ rest: [first, second], query }) {
  if (!first) return { subject: query.show === 'waiting' ? 'waiting' : null };
  if (first === 'custom') return { subject: 'custom' };
  const s = subjects().find(s => s.id === first || slug(s.title) === first); if (s) return { subject: s.id, row: second && place(second)?.key };
  const p = place(first); if (p?.subject === 'api') location.replace(addressOf(p.key, { subject: 'api' }));
  return p && p.subject !== 'api' ? { subject: p.subject, row: p.key } : { subject: null };
}
const last = () => { const id = kept('settings-subject'); return subjects().some(s => s.id === id) ? id : 'generation'; };

export default {
  // the rows are enough to open the place; what single subjects show beside them is asked for with the subject, and drawn when it comes
  topics: ({ query }) => { look(query.model); return ['settings', ...(topic() === 'settings' ? [] : [topic()])]; },
  view(at) {
    if (!manages() || !store.settings) return html`<div class="settings-managed"><h1>${W.title}</h1><p>${W.managed(store.server?.computer ?? '')} ${link(W.enter, '#enter')}</p></div>`;
    const w = where(at), id = w.subject ?? last(), s = subjects().find(s => s.id === id);
    return html`<div class="settings-page ${w.subject && 'has-subject'}">
      <aside class="settings-list">
        ${search(text, t => { text = t; redraw(); }, W.search)}
        <nav class="subjects" aria-label=${W.title}>${each(Object.entries(GROUPS), ([g]) => g, ([g, title]) => { const list = subjects().filter(s => s.group === g); return list.length ? html`<div class="settings-subjects-group"><h3>${title}</h3>${each(list, s => s.id, s => html`<a href=${address('settings', s.id)} aria-current=${s.id === id && !text ? 'page' : null}><span>${s.title}</span>${mark(s.id)}</a>`)}</div>` : null; })}</nav>
        <label class="settings-all">${toggle(kept('settings-all', false), on => { keep({ 'settings-all': on }); redraw(); }, { label: W.all })}<span>${W.all}</span></label>
      </aside>
      <section class="settings-body" aria-live="off">${text ? results() : id === 'custom' ? customs() : id === 'waiting' ? waiting() : subject(s)}</section></div>`;
  },
  target: at => { if (!store.settings) return null; const { row } = where(at); return row ? 'set-' + row : null; },
  opened(at) { if (!manages() || !store.settings) return; const w = where(at); leave(); beside(w.subject ?? last()); if (w.subject && !LISTS.has(w.subject)) { if (kept('settings-subject') !== w.subject) keep({ 'settings-subject': w.subject }); if (w.row) { open(w.subject, w.row); comes('set-' + w.row); } } if (at.rest.length && text) { text = ''; redraw(); } if (w.subject === 'about' && at.query.show) show(at.query.show); },
  closed() { leave(); look(null); stop?.(); stop = null; },                    // rows in other places are those of the loaded model again
};

// the notes about an update lead to its sheet: opened once, and the address is the subject's own again
async function show(what) { history.replaceState(null, '', address('settings', 'about')); const m = await import('./update.js'); let off = watch(['update', 'server'], () => { if (!store.update || !off) return; off(); off = null; m.show(what); }); }

// a row of a subject whose page is still being fetched: the frame has looked for it in vain, so it is looked for once more when it is there
function comes(id) { const from = location.hash; let n = 0; const look = () => { const at = document.getElementById(id); if (at) { if (n) { seek(at); at.querySelector('[role=radio][aria-checked=true]')?.focus({ preventScroll: true }); } } else if (n++ < 40 && location.hash === from) setTimeout(look, 50); }; look(); }

// topics of single subjects. What Auto comes to follows the free memory of the card, and the server looks at that only while somebody asks for `memory`
const BESIDE = { context: ['memory'], speed: ['memory'], memory: ['memory'], loading: ['library'], backup: ['library', 'catalog'], hardware: ['hardware', 'benchmark'], about: ['hardware', 'reports'], power: ['server'], start: ['studio', 'library'], games: ['studio', 'memory'], command: ['engine'] };
let stop = null;
function beside(id) { const old = stop; stop = watch(['update', ...(BESIDE[id] ?? [])], redraw); old?.(); }

// how many rows of a subject are custom; at About the version that is new
function mark(id) {
  const n = rowsOf(id).filter(([, i]) => isCustom(i) && (hasAuto(i) || i.subject === 'loading')).length;
  const u = store.update; if (id === 'about' && ((u?.state === 'available' && !u.skipped && !u.quiet_until) || ['fetching', 'checking', 'waiting', 'ready'].includes(u?.state))) return html`<small class="is-new">${u.version}</small>`;
  return n > 0 && html`<small aria-label=${W.custom(n)}>${n}</small>`;
}

// ---------------------------------------------------------------- one subject
const folds = () => kept('settings-open', {});
const isOpen = name => kept('settings-all', false) || !!folds()[name];
const fold = name => { keep({ 'settings-open': { ...folds(), [name]: !folds()[name] } }); redraw(); };
function open(id, key) { const i = rowsOf(id).find(([k]) => k === key)?.[1], name = i && i.depth !== 'front' && foldName(id, i); if (name && !isOpen(name)) { keep({ 'settings-open': { ...folds(), [name]: true } }); redraw(); } }
const foldName = (id, i) => [id, i.part, i.depth].filter(Boolean).join(':');

function subject(s) {
  const own = page(s.id), model = s.group === 'model';
  return html`${back()}${model && modelHead()}
    <header class="settings-head"><h1>${s.title}</h1>${s.say && html`<p>${s.say}</p>`}${customLink()}</header>
    ${own?.before?.(s.id)}
    ${(!PAGES[s.id] || own) && !own?.whole?.includes(s.id) && rows(s.id, own?.extra?.(s.id), own?.hides?.(s.id))}
    ${own?.after?.(s.id)}
    ${resetLink(s)}`;
}
const back = () => html`<a class="settings-back" href="#settings" aria-label=${W.title}>${sign('right')}<span>${W.back}</span></a>`;
const customLink = () => { const n = custom().length; return n > 0 && html`<a class="link settings-custom" href="#settings/custom">${W.custom(n)}</a>`; };

// the rows of a subject: always seen ones, a fold with the rest, a second fold for the rare ones; then the same for each part with a heading of its own
function rows(id, extra = null, hidden = []) {
  const all = rowsOf(id).filter(([k]) => !hidden.includes(k)), parts = [...new Set(all.map(([, i]) => i.part ?? null))];
  return parts.map(p => {
    const mine = all.filter(([, i]) => (i.part ?? null) === p), of = d => mine.filter(([, i]) => i.depth === d);
    return html`${p && html`<h2 class="settings-part">${p}</h2>`}<div class="setting-rows">${each(of('front'), ([k]) => k, ([k, i]) => settingRow(k, { named: i.title === p }))}${!p && extra}${folded(id, p, 'more', of('more'))}${folded(id, p, 'rare', of('rare'))}</div>`;
  });
}
function folded(id, part, depth, list) {
  if (!list.length) return null;
  const name = [id, part, depth].filter(Boolean).join(':'), on = isOpen(name), n = list.filter(([, i]) => isCustom(i)).length, fixed = kept('settings-all', false);
  return html`<div class="settings-fold ${on && 'is-open'}"><button type="button" class="settings-fold-key" aria-expanded=${on} disabled=${fixed} onclick=${() => fold(name)}>${sign('right')}<b>${depth === 'rare' ? W.rare(n) : W.more(list.length, n)}</b>${!on && html`<span>${list.map(([, i]) => i.title.replace(/^(Dynamic temperature|Smoothing).*/, '$1')).filter((t, k, a) => a.indexOf(t) === k).map(inner).join(', ')}</span>`}</button>
    ${on && html`<div class="settings-fold-rows">${each(list, ([k]) => k, ([k]) => settingRow(k))}</div>`}</div>`;
}
function resetLink(s) {
  const mine = rowsOf(s.id).filter(([k, i]) => isCustom(i) && k !== 'programs'), auto = mine.some(([, i]) => hasAuto(i)), keys = mine.map(([k]) => k);
  return keys.length > 0 && manages() && html`<p class="settings-reset">${link(auto ? W.reset(s.title) : W.resetPlain(s.title), () => reset(keys, auto ? W.isAuto(s.title) : W.isReset(s.title)))}</p>`;
}

// ---------------------------------------------------------------- what is custom, and what was searched for: rows of all subjects, with their controls
const grouped = keys => [...subjects(), { id: 'api', title: W.api }].map(s => ({ s, list: keys.filter(k => book().items[k]?.subject === s.id) })).filter(g => g.list.length);          // some stand in the place API
const groups = keys => each(grouped(keys), g => g.s.id, ({ s, list }) => html`<section class="settings-group"><h2 class="settings-part"><a href=${s.id === 'api' ? address('api', 'more') : address('settings', s.id)}>${s.title}</a></h2><div class="setting-rows">${each(list, k => k, k => settingRow(k))}</div></section>`);

const listed = (title, say, keys, none) => html`${back()}${modelHead()}<header class="settings-head"><h1>${title}</h1>${say && html`<p>${say}</p>`}<a class="link settings-custom" href=${address('settings', last())}>${W.everything}</a></header>
    ${keys.length ? groups(keys) : html`<p class="settings-empty">${none}</p>`}`;
const waiting = () => listed(W.reload.name, null, store.settings.waits?.keys ?? [], W.reload.none);
function customs() {
  const keys = custom().map(([k]) => k);
  return html`${listed(W.customTitle, W.customSay, keys, W.customNone)}
    ${keys.length > 0 && manages() && html`<p class="settings-reset">${link(W.reset('all of them'), () => reset(keys, W.customNone))}</p>`}`;
}
// what is no row but a deed of this place
const doing = text => { const words = text.toLowerCase().split(/\s+/).filter(Boolean); return words.length ? finds().filter(f => words.every(w => `${f.text} ${f.words}`.toLowerCase().includes(w))).map(f => ({ ...f, group: W.title })) : []; };
function results() {
  const { keys, subjects: named, elsewhere: others } = found(text), answers = answersFor(text), elsewhere = [...doing(text), ...others];
  return html`<header class="settings-head"><h1>${W.found(keys.length + named.length + elsewhere.length)}</h1></header>
    ${named.length > 0 && html`<p class="settings-named">${named.map(s => html`<a class="key" href=${address('settings', s.id)}>${s.title}</a>`)}</p>`}
    ${each(answers, a => a.text, a => html`<p class="settings-answer">${a.text}${a.go && html` <a class="link" href=${a.go}>${W.row.open}</a>`}</p>`)}
    ${groups(keys)}
    ${elsewhere.length > 0 && html`<div class="settings-elsewhere">${each(elsewhere, e => e.go ?? e.text, e => html`<a class="row" href=${e.go ?? '#settings/reports'} onclick=${e.do ? x => { x.preventDefault(); e.do(); } : null}><span class="settings-row-words"><b>${e.text}</b>${e.note && html`<small>${e.note}</small>`}</span><span class="settings-row-end">${e.group}</span></a>`)}</div>`}
    ${!keys.length && !named.length && !answers.length && !elsewhere.length && html`<p class="settings-empty">${W.none}</p>`}`;
}
