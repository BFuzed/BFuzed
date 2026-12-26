// Errors: what went wrong, what one can do about it, and a text for a report that holds nothing private. The list on the left, one error on the right.
import { html, each, use } from '../../base/html.js';
import { store } from '../../base/store.js';
import { redraw } from '../../base/shell.js';
import { get, post, getText } from '../../base/api.js';
import { manages, isUp } from '../../base/known.js';
import { address, go } from '../../base/address.js';
import { when, date, clock } from '../../base/format.js';
import { key, link, copy } from '../../parts/key.js';
import { notice, sorry, sheet } from '../../parts/overlay.js';
import { empty, code } from '../../parts/text.js';
import { sendError, sendWrong, sentOf, showError } from '../../parts/reports.js';
import { show } from '../models/actions.js';
import { modelOf } from './request.js';
import { way } from '../../parts/way.js';
import { sentence } from './figures.js';
import { ERRORS as W } from './words.js';

const told = new Map();                                                           // name -> what the server said about it; null while it is asked
const leaving = new Map();                                                        // deleted here, but it can still be undone: name -> its timer
async function ask(name) { told.set(name, null); try { told.set(name, await get('v1/errors/' + encodeURIComponent(name))); } catch (e) { told.set(name, { wrong: e.message }); setTimeout(() => told.delete(name), 4000); } redraw(); }

const list = () => Object.entries(store.errors?.files ?? {}).filter(([name]) => !leaving.has(name)).sort((a, b) => a[1].order - b[1].order);

export const tools = () => list().length > 0 && store.server.local && manages() && store.errors.folder && key(W.folder, () => show(store.errors.folder), { small: true });

export function view({ rest }) {
  const all = list(), name = rest[1] && all.some(([n]) => n === rest[1]) ? rest[1] : null, open = name ?? all[0]?.[0], gone = rest[1] && !name && !leaving.has(rest[1]);
  if (!all.length) return empty(store.errors?.last ? W.since(date(store.errors.last)) : W.none);
  return html`<div class=${'errors ' + (rest[1] ? 'is-open' : '')}><nav class="errors-list" aria-label=${W.list}>${each(all, ([n]) => n, ([n, e]) => html`<a class="shelf-item" href=${address('activity', 'errors', n)} aria-current=${n === open ? 'true' : null}><b>${e.title}</b><small></small><span class="errors-when">${when(e.time)}${e.new && html` <span class="is-new">${W.new}</span>`}${sentOf(n) === 'sent' && html` ${W.sent}`}</span></a>`)}</nav>
    ${gone ? html`<section class="panel errors-one"><p>${W.gone}</p></section>` : one(open, store.errors.files[open])}</div>`;
}
const model = e => e.model?.includes('/') ? modelOf(e.model) : e.model;

// what happened stands in the last of the lines, so the list begins at its end
const atEnd = node => { let of = null; return lines => { if (of !== lines) requestAnimationFrame(() => { node.scrollTop = node.scrollHeight; }); of = lines; }; };
// "Load again" helps nobody while a model runs
const helps = k => !(isUp() && k.path?.endsWith('v1/load'));

function one(name, e) {
  if (!told.has(name)) ask(name);
  const m = told.get(name), t = when(e.time), keys = m?.keys?.filter(helps) ?? [];
  return html`<section class="panel errors-one" id=${'error-' + name}><p class="errors-back">${link(W.back, address('activity', 'errors'))}</p>
    <h2>${e.title}</h2><p class="is-quiet">${[/^\d/.test(t) && t.length < 6 ? 'today ' + clock(e.time, true) : t, model(e), m?.times > 1 && W.times(m.times)].filter(Boolean).join(', ')}</p>
    <div class="errors-say">${e.message && html`<p>${sentence(e.message)}</p>`}${m?.advice && html`<p>${m.advice}</p>`}</div>
    <div class="keys">${keys.map((k, i) => way(k, { main: i === 0, small: false }))}${sendError(name, { small: false, here: true })}${key(W.copy, () => report(name))}${key(W.show, () => showFile(name))}${manages() && key(W.delete, () => remove(name))}</div>${sendWrong(name)}
    <p class="is-quiet">${W.privacy}${store.reports && manages() && html` ${link(W.what, () => showError(name))}`}</p>
    ${m?.wrong && html`<p class="is-wrong">${m.wrong}</p>`}
    ${m?.requests?.length > 0 && html`<h3>${W.running}</h3>${m.requests.map(r => html`<p>${r}</p>`)}`}
    ${m?.settings && html`<h3>${W.settings}</h3><p>${m.settings.length ? m.settings.join(', ') : W.allAuto}</p>`}
    ${m?.lines?.length > 0 && html`<h3>${W.lines}</h3><div class="log errors-lines" tabindex="0" role="log" aria-label=${W.lines} ${use(atEnd, m.lines)}>${m.lines.map(l => html`<p class=${'log-line is-' + l.level}><time>${clock(l.time, true)}</time><b>${l.level === 'warning' || l.level === 'error' ? l.level : ''}</b><span>${l.text}</span></p>`)}</div>`}</section>`;
}

async function report(name) { const m = told.get(name); try { if (await copy(m?.report ?? await getText('v1/logs/file?kind=errors&name=' + encodeURIComponent(name)))) notice(W.copied); } catch (e) { sorry(e); } }
async function showFile(name) { try { const text = await getText('v1/logs/file?kind=errors&name=' + encodeURIComponent(name)); sheet({ title: W.file, say: name, size: 'wide', view: () => code(text, { label: name }), keys: [{ text: W.close }] }); } catch (e) { sorry(e); } }

// The file goes when the notice with its Undo has gone (or the page is left); so nothing has to be asked before
function remove(name) {
  const all = list(), i = all.findIndex(([n]) => n === name), next = all[i + 1]?.[0] ?? all[i - 1]?.[0];
  const really = () => { clearTimeout(leaving.get(name)); post('v1/logs/delete', { kind: 'errors', names: [name] }).catch(sorry).finally(() => { leaving.delete(name); told.delete(name); }); };
  leaving.set(name, setTimeout(really, 10500)); go(...(next && innerWidth > 1000 ? ['activity', 'errors', next] : ['activity', 'errors'])); redraw();
  notice(W.deleted, { key: W.undo, seconds: 10, do: () => { clearTimeout(leaving.get(name)); leaving.delete(name); go('activity', 'errors', name); redraw(); } });
}
addEventListener('pagehide', () => { if (leaving.size) navigator.sendBeacon?.('v1/logs/delete', new Blob([JSON.stringify({ kind: 'errors', names: [...leaving.keys()] })], { type: 'application/json' })); });

// Seen: the number in the header goes when somebody has looked at the list for a moment
let look = 0;
export const opened = () => { clearTimeout(look); if (store.errors?.new && manages()) look = setTimeout(() => post('v1/logs/seen', {}).catch(() => {}), 2500); };
export const closed = () => clearTimeout(look);
