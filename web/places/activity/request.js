// One request, wherever it shows: the row of one that runs or waits, the line of one that has ended, and all its figures when it is opened. Dashboard and Activity draw with the same functions.
//
//   liveRow(id, r), queuedRow(id, r)       a request of store.work
//   endedHead({ short }), endedRow(id, r, { short })       the head and the lines of a table; a click or Enter opens one below its line
//   stopAll()                              the key for all of them, null when fewer than two run
// Never here, because the server never tells it: what was asked and what was answered.
import { html } from '../../base/html.js';
import { store, now } from '../../base/store.js';
import { redraw } from '../../base/shell.js';
import { get, post, Refused } from '../../base/api.js';
import { manages } from '../../base/known.js';
import { int, speed, span, clock, when, percent, none, DASH } from '../../base/format.js';
import { key, link } from '../../parts/key.js';
import { thread } from '../../parts/bar.js';
import { act } from '../../parts/act.js';
import { notice, sorry } from '../../parts/overlay.js';
import { errorWords } from '../../parts/reports.js';
import { way, follow } from '../../parts/way.js';
import { PHASE, QUEUED, END, REFUSED, COLUMNS, TTFT, REQUEST as W, UNNAMED, TRY, SOMEBODY } from './words.js';

// ---- who it is
const shown = name => store.clients?.seen?.[name]?.name || name;                 // a client may have been given a name by the person
// whose it is; a device that may not manage is not told the names
export const clientOf = r => r.test ? r.client || TRY : r.client ? shown(r.client) : manages() ? UNNAMED : SOMEBODY;
const besides = r => [r.device && W.device(r.device), r.asked && W.asked(r.asked)].filter(Boolean).join(', ');
export function modelOf(id) {
  if (!id) return '';
  const [family, level = ''] = id.split('/'), title = store.library?.models?.[family]?.title ?? store.catalog?.models?.[family]?.title ?? (store.engine?.model?.family === family ? store.engine.model.name : null);
  return title ? title + ' ' + level.replace(/^BFuzed/, '') : level;
}

// ---- running and waiting
// said to one request; that it has ended in the very moment of the click is no fault
const tell = (path, id) => post(path, { id }).catch(e => { if (e.status !== 404) sorry(e); });
export function liveRow(id, r) {
  // the thread belongs to the prompt: it fills while that is read. A reply has no end that anybody knows, so there is no scale for it: the thread stays lit as long as it is written
  const reads = r.phase === 'prefill', room = r.most ?? store.engine?.loaded?.context, used = r.most ? r.output : (r.prompt ?? 0) + (r.output ?? 0), done = reads ? r.prompt ? Math.min(1, (r.read ?? 0) / r.prompt) : 0 : 1, alone = reads && Object.values(store.work.running).filter(o => o.phase === 'prefill').length === 1;
  const v = reads ? alone ? store.work.speed?.prefill : null : r.speed, side = besides(r);
  return html`<div class="run ${reads && 'is-prefill'}">
    <b class="run-who">${clientOf(r)}${side && html`<small title=${side}>${side}</small>`}</b>
    <span class="run-state">${PHASE[r.phase] ?? r.phase}${reads && r.read != null ? ' ' + percent(Math.min(done, .99)) : ''}${r.can_answer && manages() && link(W.answer, () => tell('v1/answer_now', id))}</span>
    <span class="run-line" data-tip=${!reads && room ? W.room(int(used), int(room)) : null}>${thread(done, reads ? 'is-prompt' : 'is-live')}</span>
    <span class="run-tokens">${!none(reads ? r.prompt : r.output) && html`<b>${int(reads ? r.prompt : r.output)}</b><small>${reads ? 'prompt tokens' : 'tokens'}</small>`}</span>
    <span class="run-time">${span(Math.max(0, now() - r.started))}</span>
    <span class="run-speed">${!none(v) && html`<b>${speed(v)}</b><small>${reads ? 'tokens/s prefill' : 'tokens/s'}</small>`}</span>
    <span class="keys">${manages() && key(W.stop, () => tell('v1/requests/cancel', id), { small: true, label: W.stop + ': ' + clientOf(r) })}</span></div>`;
}
export function queuedRow(id, r) {
  const side = besides(r);
  return html`<div class="run is-queued">
    <b class="run-who">${clientOf(r)}${side && html`<small title=${side}>${side}</small>`}</b><span class="run-state">${QUEUED[r.reason]?.(store.work.parallel) ?? (r.text ? QUEUED.other(r.text.replace(/\.$/, '')) : W.waits)}</span><span class="run-line">${thread(0, 'is-held')}</span>
    <span class="run-tokens">${!none(r.prompt) && html`<b>${int(r.prompt)}</b><small>prompt tokens</small>`}</span><span class="run-time">${span(Math.max(0, now() - r.started))}</span><span class="run-speed"></span>
    <span class="keys">${manages() && key(W.stop, () => tell('v1/requests/cancel', id), { small: true, label: W.stop + ': ' + clientOf(r) })}</span></div>`;
}
export function stopAll() {
  const n = Object.keys(store.work?.running ?? {}).length + Object.keys(store.work?.queued ?? {}).length;
  if (n < 2 || !manages()) return null;
  return key(W.stopAll, async () => { if (await act('v1/requests/cancel', { all: true })) notice(W.stopped(n), { key: W.pause, do: () => act('v1/pause', { by: 'you', for: 3600 }) }); }, { small: true });
}

// ---- ended
export const endedHead = ({ short, models } = {}) => html`<thead><tr>
  ${!short && html`<th class="is-time">${COLUMNS.time}</th>`}<th class="is-client">${COLUMNS.client}</th>${models && html`<th class="is-model wide-only">${COLUMNS.model}</th>`}<th class="is-state">${COLUMNS.state}</th>
  <th class="num is-prompt">${COLUMNS.prompt}</th><th class="num is-first wide-only"><abbr data-tip=${TTFT} title=${TTFT}>${COLUMNS.first}</abbr></th><th class="num is-output">${COLUMNS.output}</th><th class="num is-speed">${COLUMNS.speed}</th>
  <th class="num is-seconds wide-only">${COLUMNS.seconds}</th>${short && html`<th class="num is-time">${COLUMNS.ended}</th>`}</tr></thead>`;

let open = null;                                                                 // the one that is opened, in whatever place it was clicked
export const openOne = id => { open = id; }, isOpen = id => open === id;
const flip = id => { open = open === id ? null : id; redraw(); };

export function endedRow(id, r, { short, models } = {}) {
  const word = r.end === 'refused' ? END.refused + (REFUSED[r.reason] ? ': ' + REFUSED[r.reason] : '') : END[r.end] ?? r.end, side = besides(r), wrong = r.end === 'failed' || r.end === 'refused', is = open === id, over = short ? when(r.ended) : clock(r.ended, true);
  return html`<tr id=${short ? null : 'request-' + id} class=${'request-row ' + (short ? 'is-dim' : '')} tabindex="0" aria-expanded=${is} onclick=${e => { if (!e.target.closest('a, button')) flip(id); }} onkeydown=${e => { if (e.target === e.currentTarget && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); flip(id); } }}>
      ${!short && html`<td class="is-time" data-as="side">${over}</td>`}<td class="is-client" data-as="name"><b>${clientOf(r)}</b>${side && html`<small title=${side}>${side}</small>`}</td>${models && html`<td class="is-model wide-only">${modelOf(r.model)}</td>`}<td class="is-state ${wrong && 'is-bad'}" data-as="state">${word}${wrong && !short && !is && (r.file || r.keys?.length > 0) && html`<small>${r.keys?.length ? link(r.keys[0].text, () => follow(r.keys[0])) : errorWords(r.file)}</small>`}</td>
      <td class="num is-prompt">${int(r.prompt)}${!!r.cached && r.prompt > 0 && html`<small>${percent(Math.min(.99, r.cached / r.prompt))} ${W.cached}</small>`}</td><td class="num is-first wide-only">${r.first == null ? DASH : span(r.first)}</td>
      <td class="num is-output">${r.output ? int(r.output) : DASH}</td><td class=${'num is-speed ' + (r.speed ? 'has-unit' : '')} data-as="value">${speed(r.speed)}</td><td class="num is-seconds wide-only">${span(r.seconds)}</td>${short && html`<td class="num is-time" data-as="side">${over}</td>`}</tr>
    ${is && html`<tr class="table-more"><td colspan="10">${detail(id, r)}</td></tr>`}`;
}

// ---- one, opened: where its time went, what it ran with and who set it, how it ended
const told = new Map();                                                          // id -> what the server said about it: an ended request does not change any more
async function ask(id) {
  told.set(id, null);
  try { told.set(id, await get('v1/requests/' + encodeURIComponent(id))); }
  catch (e) { told.set(id, { wrong: e instanceof Refused && e.status === 404 ? W.gone : e.message }); setTimeout(() => told.delete(id), 3000); }
  if (told.size > 60) told.delete(told.keys().next().value);
  if (open === id) redraw();
}
export function detail(id, r) {
  if (!told.has(id)) ask(id);
  const more = told.get(id), fresh = (r.prompt ?? 0) - (r.cached ?? 0), parts = [['waited', r.waited], ['prefill', r.prefill_seconds], ['output', r.output_seconds]].filter(p => p[1] > 0), all = parts.reduce((a, p) => a + p[1], 0);
  return html`<div class="request-open">
    <section><h3>${W.time}</h3>
      ${all > 0 && html`<div class="request-life" role="img" aria-label=${parts.map(([k, s]) => k + ' ' + span(s)).join(', ')}>${parts.map(([k, s]) => html`<i class=${'is-' + k} style=${`flex-grow:${(s / all).toFixed(4)}`}></i>`)}</div>`}
      ${r.waited > .1 && html`<p>${W.waited(span(r.waited))}</p>`}
      ${r.output > 0 && (fresh > 0 ? html`<p>${W.prefill(int(fresh), span(r.prefill_seconds), r.prefill ? speed(r.prefill) : null)}</p>` : html`<p>${W.all}</p>`)}${fresh > 0 && r.cached > 0 && html`<p class="is-quiet">${W.fromCache(int(r.cached))}</p>`}
      ${r.first != null && html`<p>${W.first(span(r.first))}</p>`}
      ${r.output > 0 && html`<p>${W.output(int(r.output), r.speed ? speed(r.speed) : null)}</p>`}${r.reasoning > 0 && html`<p class="is-quiet">${W.reasoning(int(r.reasoning))}</p>`}
      ${more?.draft && html`<p class="is-quiet">${W.drafts(more.draft.kept.toFixed(1), more.draft.tried.toFixed(1))}</p>`}</section>
    <section><h3>${W.ran}</h3>
      ${more === null ? html`<p class="is-quiet">${W.reading}</p>` : more?.wrong ? html`<p class="is-quiet">${more.wrong}</p>` : more?.ran?.length ? html`${more.ran.map(v => html`<p>${v.title} ${v.text} <span class="is-quiet">${(W.by[v.by] ?? W.by.auto)(v.from)}</span></p>`)}${manages() && more.ran.some(v => v.by === 'client') && html`<p>${link(W.ignore, '#api/more/client-sampling')}</p>`}` : html`<p class="is-quiet">${DASH}</p>`}</section>
    <section><h3>${W.ended}</h3><p>${r.text ?? END[r.end]}</p>${r.asked && html`<p class="is-quiet">${W.answered(r.asked, modelOf(r.model))}</p>`}${r.device && html`<p class="is-quiet">${W.device(r.device)}</p>`}
      <div class="keys">${more?.keys?.map(k => way(k))}${r.file && errorWords(r.file)}</div></section></div>`;
}
