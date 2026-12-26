// Requests: the last hour as strands, what runs and waits now, and the last 500 that have ended, over restarts, too.
// The newest 50 come by themselves (topic `recent`); older ones are fetched when somebody wants to see them.
import { html, each, use } from '../../base/html.js';
import { store, now } from '../../base/store.js';
import { redraw } from '../../base/shell.js';
import { get } from '../../base/api.js';
import { kept, keep } from '../../base/known.js';
import { stay } from '../../base/address.js';
import { clock, span, int } from '../../base/format.js';
import { key, link } from '../../parts/key.js';
import { pick, segments } from '../../parts/field.js';
import { empty, panelHead } from '../../parts/text.js';
import { sentOf } from '../../parts/reports.js';
import { liveRow, queuedRow, stopAll, endedHead, endedRow, openOne, isOpen, clientOf, modelOf } from './request.js';
import { strands } from './strands.js';
import { REQUEST as W, STATES, UNNAMED } from './words.js';

const PAGE = 100, SPANS = [600, 3600];
let older = { key: null, rows: {}, more: true, asks: false, wrong: null }, shown = PAGE;

const filterOf = q => ({ client: q.client ?? null, end: q.end ?? '', model: q.model ?? null });
const set = (f, more) => { const n = { ...f, ...more }; shown = PAGE; stay('activity', 'requests', { client: n.client, end: n.end, model: n.model }); };
const fits = (r, f) => (f.client === null || (r.client ?? '-') === f.client) && (!f.end || f.end.split(',').includes(r.end)) && (!f.model || r.model === f.model);
const newest = o => Object.entries(o).sort((a, b) => b[1].ended - a[1].ended);

async function fetchOlder(f, k, before) {
  if (older.key !== k) older = { key: k, rows: {}, more: true, asks: false, wrong: null };
  if (older.asks || !older.more) return;
  const me = older; me.asks = true; me.wrong = null;
  const q = new URLSearchParams({ limit: 2 * PAGE }); if (before) q.set('before', before); if (f.client !== null) q.set('client', f.client); if (f.end) q.set('end', f.end); if (f.model) q.set('model', f.model);
  try { const a = await get('v1/requests?' + q); Object.assign(me.rows, a.requests); me.more = a.more ?? Object.keys(a.requests).length >= 2 * PAGE; } catch (e) { me.wrong = e; }
  me.asks = false; if (older === me) redraw();
}
function rows(f) {
  const k = JSON.stringify(f), mine = older.key === k ? older.rows : {}, recent = Object.fromEntries(Object.entries(store.recent?.requests ?? {}).filter(([, r]) => fits(r, f)));
  if (older.key !== k) queueMicrotask(() => fetchOlder(f, k, null));
  return newest({ ...mine, ...recent });
}

export function tools({ query }) {
  const f = filterOf(query), all = Object.values({ ...older.rows, ...store.recent?.requests }), clients = [...new Set([...all.map(r => r.client ?? '-'), ...(f.client !== null ? [f.client] : [])])], models = [...new Set([...all.map(r => r.model), f.model].filter(Boolean))];
  if (!all.length && !f.client && !f.end) return null;
  return html`${models.length > 1 && pick([{ value: null, text: W.models }, ...models.map(m => ({ value: m, text: modelOf(m) }))], f.model, model => set(f, { model }), { label: 'Model' })}
    ${pick([{ value: null, text: W.clients }, ...clients.map(c => ({ value: c, text: c === '-' ? UNNAMED : clientOf({ client: c }) }))], f.client, client => set(f, { client }), { label: 'Client' })}
    ${pick([...Object.entries(STATES).map(([value, text]) => ({ value, text })), ...(f.end in STATES ? [] : [{ value: f.end, text: f.end }])], f.end, end => set(f, { end }), { label: 'State' })}`;
}

// a request that has ended does not change any more: its line is made once, and again only when it is opened or closed or its names are others
const made = new Map();
let named = { of: null, text: '' };                                                // the names a person has given, as one text: the topic itself is a new object with every request
const names = () => { if (named.of !== store.clients) named = { of: store.clients, text: Object.entries(store.clients?.seen ?? {}).filter(([, c]) => c.name).map(([id, c]) => id + '=' + c.name).join() }; return named.text; };
function row(id, r, models) {
  const key = [r.ended, r.file, r.file && sentOf(r.file), r.file && !!store.errors?.files?.[r.file], isOpen(id) ? {} : null, models, names(), store.library, store.catalog], old = made.get(id);
  if (old && !isOpen(id) && old.key.every((k, i) => k === key[i])) return old.view;
  const view = endedRow(id, r, { models }); made.set(id, { key, view }); if (made.size > 1200) made.delete(made.keys().next().value); return view;
}

let picture = { mark: null, data: null };                                         // of the strands: a new one when a request has come or ended, and while one runs every few seconds
function hour(list, f) {
  const chosen = kept('requests-span'), many = list.filter(([, r]) => r.ended > now() - SPANS[0]).length + Object.keys(store.work?.running ?? {}).length, wide = SPANS.includes(chosen) ? chosen : many >= 8 ? SPANS[0] : SPANS[1];
  const live = Object.entries(store.work?.running ?? {}).filter(([, r]) => !f.end && fits(r, f)), mark = [list[0]?.[0], list.length, live.map(l => l[0]).join(), live.length && Math.floor(now() / (wide / 120)), JSON.stringify(f), wide].join('|');
  if (picture.mark === mark) return picture.data;
  const to = now(), from = to - wide, lanes = new Map(), put = (name, r) => { if (!lanes.has(name)) lanes.set(name, []); lanes.get(name).push(r); };
  for (const [id, r] of live) put(clientOf(r), { id, begin: r.started, prefill: Math.min(to - r.started, r.phase === 'prefill' ? 1e9 : .3), output: r.phase === 'prefill' ? 0 : Math.max(0, to - r.started - .3), live: true, r });
  for (const [id, r] of list) if (r.ended > from) { const out = r.output_seconds ?? 0, pre = (r.prefill_seconds ?? 0); put(clientOf(r), { id, begin: r.ended - (r.seconds ?? 0) + (r.waited ?? 0), prefill: pre, output: out || Math.max(0, (r.seconds ?? 0) - pre - (r.waited ?? 0)), wrong: r.end === 'failed' || r.end === 'refused', r }); }
  const all = [...lanes].sort((a, b) => b[1].length - a[1].length), first = all.slice(0, 6), rest = all.slice(6).flatMap(l => l[1]);
  const data = { from, to, wide, last: live.length ? W.now : clock(to), wrong: list.some(([, r]) => r.ended > from && (r.end === 'failed' || r.end === 'refused')), label: W.strands[wide], lanes: [...first.map(([name, requests]) => ({ name, requests })), ...(rest.length ? [{ name: 'others', requests: rest }] : [])], open: id => { openOne(id); redraw(); requestAnimationFrame(() => requestAnimationFrame(() => document.getElementById('request-' + id)?.scrollIntoView({ block: 'center' }))); },
    tip: ({ r, live }) => `${clientOf(r)}, ${clock(live ? r.started : r.ended - r.seconds, true)}` + (live ? '' : `, ${span(r.seconds)}, ${int(r.output)} tokens`) };
  picture = { mark, data };
  return data;
}

export function view({ query }) {
  const f = filterOf(query), list = rows(f), w = store.work ?? {}, running = Object.entries(w.running ?? {}).filter(([, r]) => !f.end && fits(r, f)).sort((a, b) => a[1].started - b[1].started), queued = Object.entries(w.queued ?? {}).filter(([, r]) => !f.end && fits(r, f)).sort((a, b) => a[1].started - b[1].started);
  const filtered = f.client !== null || f.end || f.model, none = !list.length && !running.length && !queued.length;
  if (none && !filtered && !older.asks) return empty(W.none, key(W.connect, () => { location.hash = '#api'; }));
  const part = list.slice(0, shown), models = new Set(part.map(([, r]) => r.model)).size > 1, picture = hour(list, f), more = list.length > shown || (older.more && older.key !== null && list.length < 500);
  return html`<div class="activity-requests">
    ${picture.lanes.length > 0 && html`<section class="panel requests-hour">${panelHead(W.strands[picture.wide], null, html`<span class="chart-key"><span><i class="is-prefill"></i>${W.prefillPart}</span><span><i class="chart-c1"></i>${W.outputPart}</span>${picture.wrong && html`<span><i class="is-bad"></i>${W.wrongPart}</span>`}</span>`, segments(SPANS.map(value => ({ value, text: W.spans[value] })), picture.wide, value => keep({ 'requests-span': value }), { label: W.span }))}<div ${use(strands, picture)}></div></section>`}
    <section class="panel">
      ${running.length + queued.length > 0 && html`<header class="panel-head"><h2>${W.running}</h2><p>${W.parallel(int(running.length), int(w.parallel))}${queued.length > 0 && W.queued(int(queued.length))}</p><div class="keys">${stopAll()}</div></header><div class="fits-here requests-now">${each(running, ([id]) => id, ([id, r]) => liveRow(id, r))}${each(queued, ([id]) => id, ([id, r]) => queuedRow(id, r))}</div>`}
      ${list.length ? html`<div class="fits-here"><table class="table is-stacked has-edges requests-table">${endedHead({ models })}<tbody>${each(part, ([id]) => id, ([id, r]) => row(id, r, models))}</tbody></table></div>` : filtered && !older.asks && html`<div class="requests-none"><p>${W.noneFits}</p>${link(W.showAll, () => set(f, { client: null, end: '', model: null }))}</div>`}
      <footer class="requests-foot">${older.wrong ? html`<p class="is-wrong">${older.wrong.message}</p>` : more ? key(W.more, () => { shown += PAGE; if (list.length < shown) fetchOlder(f, JSON.stringify(f), list.at(-1)?.[1].order); redraw(); }, { small: true, busy: older.asks }) : list.length > 0 && html`<p class="is-quiet">${W.kept}</p>`}</footer></section></div>`;
}
// #activity/requests/<id>: this one, opened
export const opened = ({ rest }) => { if (rest[1]) { openOne(rest[1]); redraw(); } };
export const target = ({ rest }) => rest[1] && 'request-' + rest[1];
export const closed = () => { made.clear(); older = { key: null, rows: {}, more: true, asks: false, wrong: null }; shown = PAGE; picture = { mark: null, data: null }; };
