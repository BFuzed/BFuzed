// Statistics: how much, for whom, is it still as fast as it was? First the answer in words, then the figures, one chart, and who and what in two tables.
// One question to the server brings all of it (GET /v1/statistics); while a newer answer is on its way the old one stays where it is, a little dimmer.
import { html, each, use } from '../../base/html.js';
import { store } from '../../base/store.js';
import { redraw } from '../../base/shell.js';
import { get, download, post } from '../../base/api.js';
import { kept, keep, manages } from '../../base/known.js';
import { address, stay, go } from '../../base/address.js';
import { count } from '../../base/format.js';
import { key, link, dots } from '../../parts/key.js';
import { segments, pick, toggle, field } from '../../parts/field.js';
import { notice, sorry, sheet } from '../../parts/overlay.js';
import { empty } from '../../parts/text.js';
import { act } from '../../parts/act.js';
import { chart } from './chart.js';
import { colours } from './colours.js';
import { modelOf } from './request.js';
import { short, along, round, change, share, int, speed, span, stepOnAxis, stepInFull, dayInFull, dayText } from './figures.js';
import { STATISTICS as W, UNNAMED, TTFT } from './words.js';

const FIRST = { range: '7d', view: 'tokens', split: 'client', speed: 'output' };
const WEEK = { 7: 'sun', 6: 'sat' }[(() => { try { const l = new Intl.Locale(navigator.language); return (l.getWeekInfo?.() ?? l.weekInfo)?.firstDay; } catch { return 1; } })()] ?? 'mon';

// ---- what is looked at: how (remembered) and of whom (only in the address)
const looked = q => { const own = { ...FIRST, ...kept('statistics', {}) }; for (const k of Object.keys(FIRST)) if (q[k]) own[k] = q[k]; return { ...own, from: q.from, to: q.to, client: q.client ?? null, model: q.model ?? null }; };
function set(now, more) {
  const next = { ...now, ...more };
  if (Object.keys(FIRST).some(k => k in more)) keep({ statistics: { range: next.range === 'dates' ? kept('statistics', FIRST).range ?? FIRST.range : next.range, view: next.view, split: next.split, speed: next.speed } });
  stay('activity', 'statistics', where(next));
}
const where = n => ({ range: n.range, from: n.range === 'dates' ? n.from : null, to: n.range === 'dates' ? n.to : null, client: n.client, model: n.model, view: n.view, split: n.split === FIRST.split ? null : n.split, speed: n.speed === FIRST.speed ? null : n.speed });
// a step looked at more closely: a day by the hour, a month by its days. "Back" leads back
const closer = (now, a) => a.by === 'hour' ? null : i => { const s = a.series[i]; if (!s.requests) return; const [y, m, d = 1] = s.at.split('-').map(Number), to = a.by === 'month' ? new Date(y, m, 0) : new Date(y, m - 1, d + (a.by === 'week' ? 6 : 0)), today = new Date(); go('activity', 'statistics', where({ ...now, range: 'dates', from: dayText(new Date(y, m - 1, d)), to: dayText(to > today ? today : to) })); };
const words = (now, split = true) => {
  // twelve months are twelve whole ones, the present one included, and not 365 days with a piece of a thirteenth
  const d = new Date(), year = () => ({ from: dayText(new Date(d.getFullYear(), d.getMonth() - 11, 1)), by: 'month' }), q = new URLSearchParams(now.range === 'dates' ? { from: now.from ?? '', to: now.to ?? '' } : now.range === '365d' ? year() : { range: now.range });
  if (now.client !== null) q.set('client', now.client || '-'); if (now.model) q.set('model', now.model);
  if (split) q.set('split', now.view === 'speed' ? 'model' : now.split); q.set('week', WEEK);
  return q.toString();
};

// ---- the answer
let answer = null, of = null, asked = null, waits = false,                       // `of`: the question that `answer` belongs to
  wrong = null, stop = null, seen = null, later = 0;
const names = { models: new Set(), clients: new Set() };                           // for the filters: everything that was ever in an answer
const learn = a => { for (const m of a.models) names.models.add(m.id); for (const c of a.clients) names.clients.add(c.client ?? ''); };
async function ask(q, now = of?.now, quietly = false) {
  asked = q; wrong = null; stop?.abort(); const me = stop = new AbortController();
  const dim = quietly ? 0 : setTimeout(() => { waits = true; redraw(); }, 160);
  try {
    const a = await get('v1/statistics?' + q, { signal: me.signal }); if (stop !== me) return;
    // by what was generated, as the sentence, the chart and its colours say it
    for (const list of [a.clients, a.models]) list.sort((x, y) => y.output_tokens - x.output_tokens || y.prompt_tokens - x.prompt_tokens);
    answer = a; of = { q, now }; learn(a);
  } catch (e) { if (stop !== me) return; if (e.name !== 'AbortError') wrong = e; }
  clearTimeout(dim); waits = false; redraw();
}
// what is new since then: asked for again when a request has ended, but not at once: five seconds later for a few days, a minute later for a year
function fresh(range) {
  const order = store.recent?.order ?? 0, wait = { today: 5, '7d': 5, '30d': 15 }[range] ?? 60;
  if (seen !== null && order !== seen && !later && asked) later = setTimeout(() => { later = 0; if (asked) ask(asked, undefined, true); }, wait * 1000);
  seen = order;
}
let whole = false;
async function askNames() { if (whole) return; whole = true; try { learn(await get('v1/statistics?range=all')); redraw(); } catch { /* the filters then hold what is known */ } }

const nameOf = (split, id) => split === 'model' ? modelOf(id) : id || UNNAMED;

// ---- the row above everything: of what, and since when
export function tools({ query }) {
  const now = looked(query), ranges = Object.entries(W.ranges).map(([value, text]) => ({ value, text })), choose = range => set(now, { range, ...(range === 'dates' ? { from: answer?.from ?? dayText(new Date(Date.now() - 6 * 864e5)), to: answer?.to ?? dayText(new Date()) } : {}) });
  const range = html`<span class="stats-range">${segments(ranges, now.range, choose, { label: 'Range' })}</span><span class="stats-range-small">${pick(ranges, now.range, choose, { label: 'Range' })}</span>`;
  if (!answer) return waits && range;
  if (!answer.first) return null;
  if (now.client !== null || now.model) askNames();
  const models = [{ value: null, text: W.allModels }, ...[...names.models].map(value => ({ value, text: modelOf(value) }))], clients = [{ value: null, text: W.allClients }, ...[...names.clients].map(c => ({ value: c, text: c || UNNAMED }))];
  const today = dayText(new Date());
  return html`${pick(models, now.model, model => set(now, { model }), { label: W.models })}${pick(clients, now.client, client => set(now, { client }), { label: W.clients })}
    ${range}
    ${now.range === 'dates' && html`<span class="stats-dates"><label>${W.from} <input type="date" class="field" value=${now.from ?? ''} min=${answer.first} max=${today} onchange=${e => e.currentTarget.value && set(now, { from: e.currentTarget.value })}></label><label>${W.to} <input type="date" class="field" value=${now.to ?? ''} min=${answer.first} max=${today} onchange=${e => e.currentTarget.value && set(now, { to: e.currentTarget.value })}></label></span>`}`;
}

// ---- the place
export function view({ query }) {
  const now = looked(query), q = words(now);
  fresh(now.range); if (asked !== q) queueMicrotask(() => { if (asked !== q) ask(q, now); });
  if (!answer) return html`<div class="stats-wait" role="status">${wrong ? html`<p>${wrong.message}</p>${key(W.again, () => ask(q, now))}` : waits && W.reading}</div>`;
  // the controls show what was chosen; words, figures and chart what this answer is about, until the next one is there
  if (of.q === q) of.now = now;
  const a = answer, t = a.total, said = of.now;
  if (!a.first) return a.on ? empty(html`${W.empty}<br><span class="is-quiet">${W.emptyMore}</span>`, key(W.connect, () => { location.hash = '#api'; })) : empty(W.off, manages() && key(W.turnOn, () => turn(true)));
  const none = !t.requests, filtered = said.client !== null || said.model;
  return html`<div class="stats ${waits && 'is-waiting'}" aria-busy=${waits}>
    <header class="stats-say"><h2>${none ? filtered ? W.noneFits : W.none[said.range] ?? W.none.all : line(a, said)}</h2><p>${none ? link(W.everybody, () => set(now, filtered ? { client: null, model: null } : { range: 'all' })) : html`${cached(t)}${filtered && html` ${link(W.everybody, () => set(now, { client: null, model: null }))}`}`}</p>
      ${wrong && html`<p class="is-wrong" role="alert">${wrong.message} ${link(W.again, () => ask(q, now))}</p>`}</header>
    ${!none && html`${figures(a, said)}<section class="panel stats-chart">${chartHead(a, now, said)}${said.view === 'table' ? table(a) : html`<div ${use(chart, chartData(a, said))}></div>`}</section>
      <div class="stats-tables">${byClient(a, now, said)}${byModel(a, now, said)}</div>`}
    <footer class="stats-foot"><p>${W.foot}</p>${!none && link(W.export, () => download('v1/statistics/export?' + words(now, false), `bfuzed-statistics-${a.from}_${a.to}.csv`))}
      ${manages() && html`${link(W.delete, clear)}<label class="stats-keep">${W.keep}${toggle(a.on, turn, { label: W.keep })}</label>`}</footer></div>`;
}

const turn = async on => { if (!await act('v1/settings', { set: { statistics: on } })) return false; answer = { ...answer, on }; redraw(); if (asked) ask(asked, undefined, true); };
async function clear() {
  try { await post('v1/statistics/clear', { from: null, to: null }); } catch (e) { sorry(e); return; }
  names.models.clear(); names.clients.clear(); whole = false; ask(asked, undefined, true);
  notice(W.deleted, { key: W.undo, do: async () => { try { await post('v1/statistics/undo', {}); ask(asked, undefined, true); } catch (e) { sorry(e); } } });
}

// "This week: 412,000 tokens generated, most of them for Claude Code."
function line(a, now) {
  const t = a.total, when = W.when[now.range] ?? (now.range === 'all' ? W.since(dayInFull(a.first)) : W.span(dayInFull(a.from), dayInFull(a.to))), top = a.clients[0], name = top && (top.client ?? W.nameless), part = top ? top.output_tokens / (t.output_tokens || 1) : 0;
  const begin = W.line(when, int(t.output_tokens < 1e5 ? t.output_tokens : round(t.output_tokens))) + (now.model ? W.by(nameOf('model', now.model)) : '');
  return begin + (!top ? '.' : now.client !== null ? W.only(name) : a.clients.length === 1 ? W.all(name) : part > .5 ? W.most(name) : W.ahead(name));
}
const cached = t => t.cached_tokens > t.prompt_tokens / 200 ? W.cache(share(t.cached_tokens, t.prompt_tokens)) + (t.saved_seconds >= 1 ? W.saved(span(t.saved_seconds)) : '') : '';

// the seven figures, each with what it was in the same span before
let allFigures = false;                                                           // on a phone: four, until somebody wants the rest
function figures(a, now) {
  const t = a.total, b = a.before, days = Math.round((Date.parse(a.to) - Date.parse(a.from)) / 864e5) + 1;
  const one = (title, is, was, show, { below, more, tip, late, none } = {}) => { const c = b && change(is, was); return html`<div class=${'stat ' + (late ? 'is-late' : '')}><small data-tip=${tip ?? null}>${title}</small><b>${is == null ? '–' : show(is)}</b><p>${c && html`<span data-tip=${W.before(show(was), days)}>${c}</span>`}${is == null ? none : below}${!c && more}</p>${c && more && html`<p>${more}</p>`}</div>`; };
  const ends = [t.failed && link(W.failed(int(t.failed)), address('activity', 'requests', { end: 'failed', client: now.client })), t.cancelled && link(W.cancelled(int(t.cancelled)), address('activity', 'requests', { end: 'cancelled,gone', client: now.client })), t.refused && link(W.refused(int(t.refused)), address('activity', 'requests', { end: 'refused', client: now.client }))].filter(Boolean);
  const f = W.figures;
  return html`<section class=${'panel stats-figures ' + (allFigures ? 'is-all' : '')} aria-label="Figures">
    ${one(f.requests, t.requests, b?.requests, int, { more: ends.length > 0 && html`<span class="stats-ends">${ends.map((e, i) => html`${i > 0 && ', '}${e}`)}</span>` })}${one(f.prompt, t.prompt_tokens, b?.prompt_tokens, short, { late: true, below: t.cached_tokens > 0 && html` <span>${W.cached(share(t.cached_tokens, t.prompt_tokens))}</span>` })}${one(f.output, t.output_tokens, b?.output_tokens, short)}
    ${one(f.generation, t.output_speed?.typical, b?.output_speed?.typical, speed, { tip: W.median, none: t.output_tokens > 0 && W.shortReplies })}${one(f.prefill, t.prompt_speed?.typical, b?.prompt_speed?.typical, speed, { late: true, tip: W.medianPrompt, none: t.prompt_tokens > 0 && W.shortPrompts })}${one(f.first, t.first_token?.typical, b?.first_token?.typical, span, { tip: TTFT + '. ' + (t.first_token?.slow ? W.slow(span(t.first_token.slow)) : '') })}${one(f.working, t.working_seconds, b?.working_seconds, span, { late: true })}
    <p class="stats-more">${link(allFigures ? W.fewerFigures : W.moreFigures, () => { allFigures = !allFigures; redraw(); })}</p></section>`;
}

// ---- the chart
const KEYS = { output: 'output_speed', prompt: 'prompt_speed', first: 'first_token' };
const list = (a, split) => split === 'model' ? a.models : a.clients.map(c => ({ id: c.client ?? '', ...c }));
const pickSeries = (a, now) => { const split = now.view === 'speed' ? 'model' : now.split, all = list(a, split), mine = colours(split, all.map(x => x.id)); return { split, all, mine }; };

function chartHead(a, now, said) {
  const { split, all, mine } = pickSeries(a, said), many = all.filter(x => mine.has(x.id)), speeds = said.view === 'speed', most = speeds ? 3 : 5, shown = many.slice(0, most), rest = all.length - shown.length;
  return html`<header class="stats-chart-head">${segments(Object.entries(W.views).map(([value, text]) => ({ value, text })), now.view, view => set(now, { view }), { label: 'Chart' })}
    ${said.view !== 'table' && (all.length > 1 || speeds) && html`<div class="chart-key">${each(shown, x => x.id, x => html`<span><i class=${`chart-c${mine.get(x.id)}`}></i>${nameOf(split, x.id)}</span>`)}${!speeds && rest > 0 && html`<span><i class="chart-c0"></i>${W.others}</span>`}</div>`}
    <div class="stats-chart-more">${speeds ? segments(Object.entries(W.speeds).map(([value, text]) => ({ value, text })), now.speed, v => set(now, { speed: v }), { label: 'Speed' }) : said.view !== 'table' && a.models.length + a.clients.length > 2 && pick(Object.entries(W.split).map(([value, text]) => ({ value, text })), now.split, v => set(now, { split: v }), { label: 'Colours' })}</div>
    ${speeds && html`<p class="is-quiet">${W.notes[now.speed]}${rest > 0 && ' ' + W.hidden(rest)}</p>`}</header>`;
}

let made = { a: null, key: '', data: null };                                       // the chart is drawn anew only when something in it is
function chartData(a, now) {
  const mark = [now.view, now.split, now.speed, now.client, now.model, JSON.stringify(kept('colours-client', {})), JSON.stringify(kept('colours-model', {}))].join();
  if (made.a === a && made.key === mark) return made.data;
  const { split, all, mine } = pickSeries(a, now), steps = a.series.map(s => stepOnAxis(s.at, a.by)), full = i => stepInFull(a.series[i].at, a.by), label = W.labels[now.view === 'speed' ? now.speed : now.view] + ', by ' + a.by;
  let data;
  if (now.view === 'speed') {
    const k = KEYS[now.speed], show = now.speed === 'first' ? v => span(v) : speed, own = all.filter(x => mine.has(x.id)).slice(0, 3), get = (s, id, w) => (s.parts?.[id] ?? (all.length === 1 ? s : null))?.[k]?.[w] ?? null;
    data = { kind: 'lines', steps, label, clock: a.by === 'hour', pick: closer(now, a), show: now.speed === 'first' ? v => (v === 0 ? '0' : v < 10 ? +v.toFixed(2) + ' s' : Math.round(v) + ' s') : v => short(v), axis: now.speed === 'first' ? null : along, marks: (a.marks ?? []).filter(m => m.text && (!m.level || own.length < 2)).map(m => ({ at: place(m.at, a), text: m.text })),
      series: own.map(x => ({ id: x.id, name: nameOf('model', x.id), colour: mine.get(x.id), values: a.series.map(s => get(s, x.id, 'typical')), low: a.series.map(s => get(s, x.id, 'low') ?? get(s, x.id, 'typical')), high: a.series.map(s => get(s, x.id, 'high') ?? get(s, x.id, 'typical')) })),
      tip: i => ({ title: full(i), rows: own.map(x => [x, get(a.series[i], x.id, 'typical')]).filter(r => r[1] !== null).map(([x, v]) => ({ colour: mine.get(x.id), name: nameOf('model', x.id), value: show(v) + (now.speed === 'first' ? '' : ' tokens/s') })),
        foot: [own.length === 1 && get(a.series[i], own[0].id, 'low') !== null && W.tip.half(show(get(a.series[i], own[0].id, 'low')), show(get(a.series[i], own[0].id, 'high'))), a.series[i].requests ? count(a.series[i].requests, 'request') : W.tip.none, ...(a.marks ?? []).filter(m => Math.round(place(m.at, a)) === i).map(m => m.text)] }) };
  } else {
    const what = now.view === 'requests' ? 'requests' : 'output_tokens', own = all.filter(x => mine.has(x.id)), get = (s, id) => (s.parts ? s.parts[id]?.[what] : all.length === 1 && all[0].id === id ? s[what] : 0) ?? 0, sum = s => s[what] ?? 0;
    const rest = a.series.map(s => Math.max(0, sum(s) - own.reduce((n, x) => n + get(s, x.id), 0))), some = rest.some(Boolean) && all.length > own.length;
    data = { kind: 'columns', steps, label, clock: a.by === 'hour', pick: closer(now, a), show: short, axis: along, series: [...own.map(x => ({ id: x.id, name: nameOf(split, x.id), colour: mine.get(x.id), values: a.series.map(s => get(s, x.id)) })), ...(some ? [{ id: ' rest', name: W.others, colour: 0, values: rest }] : [])],
      tip: i => { const s = a.series[i], ends = [s.failed && W.failed(int(s.failed)), s.cancelled && W.cancelled(int(s.cancelled)), s.refused && W.refused(int(s.refused))].filter(Boolean).join(', ');
        return { title: now.view === 'requests' ? W.tip.requests(full(i), s.requests ? count(s.requests, 'request') : W.tip.none.toLowerCase()) : s.requests ? W.tip.tokens(full(i), short(sum(s))) : W.tip.requests(full(i), W.tip.none.toLowerCase()), rows: all.length > 1 ? [...own.map(x => ({ colour: mine.get(x.id), name: nameOf(split, x.id), value: get(s, x.id) })), ...(some ? [{ colour: 0, name: W.others, value: rest[i] }] : [])].filter(r => r.value).map(r => ({ ...r, value: short(r.value) })) : [],
          foot: [now.view === 'requests' ? ends : s.prompt_tokens > 0 && W.tip.prompt(short(s.prompt_tokens), share(s.cached_tokens, s.prompt_tokens)), s.requests > 0 && W.tip.closer[a.by]] }; } };
  }
  made = { a, key: mark, data };
  return data;
}
// where a moment lies between the steps, counted in steps from the middle of the first
function place(at, a) {
  const t = Date.parse(at), starts = a.series.map(s => Date.parse(s.at.length === 7 ? s.at + '-01T00:00' : s.at.length === 10 ? s.at + 'T00:00' : s.at)), i = starts.findLastIndex(s => s <= t), wide = (starts[i + 1] ?? starts[i] + (starts[i] - starts[i - 1] || 864e5)) - starts[i];
  return i < 0 ? 0 : i + (t - starts[i]) / wide - .5;
}

// the same as rows, the newest first
const table = a => html`<div class="stats-rows"><table class="table"><thead><tr><th>${W.step[a.by]}</th><th class="num">${W.columns.requests}</th><th class="num wide-only">${W.columns.prompt}</th><th class="num">${W.columns.output}</th><th class="num">${W.columns.speed}</th><th class="num wide-only">${W.figures.prefill}</th><th class="num wide-only"><abbr title=${TTFT}>${W.columns.first}</abbr></th></tr></thead>
  <tbody>${each(a.series.toReversed(), s => s.at, s => html`<tr class=${s.requests ? '' : 'is-dim'}><td>${stepInFull(s.at, a.by)}</td><td class="num">${s.requests ? int(s.requests) : '–'}</td><td class="num wide-only">${short(s.prompt_tokens)}</td><td class="num">${short(s.output_tokens)}</td><td class="num">${speed(s.output_speed?.typical)}</td><td class="num wide-only">${speed(s.prompt_speed?.typical)}</td><td class="num wide-only">${s.first_token ? span(s.first_token.typical) : '–'}</td></tr>`)}</tbody></table></div>`;

// ---- who, and with what
const head = title => html`<thead><tr><th><h3>${title}</h3></th><th class="num wide-only">${W.columns.requests}</th><th class="num wide-only">${W.columns.prompt}</th><th class="num">${W.columns.output}</th><th class="num">${W.columns.speed}</th><th class="num wide-only"><abbr title=${TTFT}>${W.columns.first}</abbr></th></tr></thead>`;
const cells = x => html`<td class="num wide-only">${int(x.requests)}</td><td class="num wide-only">${short(x.prompt_tokens)}${x.cached_tokens > 0 && html`<small>${W.cached(share(x.cached_tokens, x.prompt_tokens))}</small>`}</td><td class="num">${short(x.output_tokens)}</td><td class="num">${speed(x.output_speed?.typical)}</td><td class="num wide-only">${x.first_token ? span(x.first_token.typical) : '–'}</td>`;
const filterRow = (is, choose) => ({ go: e => { if (!e.target.closest('button')) choose(); }, type: e => { if (e.target === e.currentTarget && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); choose(); } }, is });
let allClients = false;
function byClient(a, now, said) {
  const mine = said.view !== 'speed' && said.split === 'client' && said.view !== 'table' ? colours('client', a.clients.map(c => c.client ?? '')) : new Map(), rows = allClients ? a.clients : a.clients.slice(0, 8);
  return html`<section class="panel"><table class="table has-edges">${head(W.clients)}<tbody>${each(rows, c => c.client ?? '', c => {
    const id = c.client ?? '', r = filterRow(now.client === id, () => set(now, { client: now.client === id ? null : id }));
    return html`<tr tabindex="0" aria-pressed=${r.is} onclick=${r.go} onkeydown=${r.type}><td><span class="stats-name">${mine.size > 0 && html`<i class=${`chart-c${mine.get(id) ?? 0}`}></i>`}<b>${id || UNNAMED}</b>${dots(() => [{ text: W.requests, do: () => { location.hash = address('activity', 'requests', { client: id || '-' }); } }, manages() && id && { text: W.rename, do: () => rename(id, c.renamed) }], id || UNNAMED)}</span></td>${cells(c)}</tr>`;
  })}</tbody></table>${a.clients.length > 8 && link(allClients ? 'Show fewer' : `${a.clients.length - 8} more`, () => { allClients = !allClients; redraw(); })}</section>`;
}
function byModel(a, now, said) {
  const mine = said.view !== 'table' && (said.view === 'speed' || said.split === 'model') ? colours('model', a.models.map(m => m.id)) : new Map();
  return html`<section class="panel"><table class="table has-edges">${head(W.models)}<tbody>${each(a.models, m => m.id, m => {
    const id = m.id, r = filterRow(now.model === id, () => set(now, { model: now.model === id ? null : id })), more = [m.loads > 0 && W.loads(m.loads, m.load_seconds ? span(m.load_seconds / m.loads) : null), m.loaded_seconds > 60 && W.inVram(span(m.loaded_seconds))].filter(Boolean).join(', ');
    return html`<tr tabindex="0" aria-pressed=${r.is} onclick=${r.go} onkeydown=${r.type}><td><span class="stats-name">${mine.size > 0 && html`<i class=${`chart-c${mine.get(id) ?? 0}`}></i>`}<b>${nameOf('model', id)}</b></span>${more && html`<small class="stats-loads">${more}</small>`}</td>${cells(m)}</tr>${more && html`<tr class="stats-below"><td colspan="6"><small>${more}</small></td></tr>`}`;
  })}</tbody></table></section>`;
}

function rename(name, renamed) {
  let to = name;
  const save = async (s, value) => { try { await post('v1/clients/rename', { client: name, name: value }); s.close(true); names.clients.delete(name); const now = looked(Object.fromEntries(new URLSearchParams(location.hash.split('?')[1] ?? ''))); if (now.client === name) set(now, { client: value || null }); ask(asked, undefined, true); } catch (e) { sorry(e); } };
  sheet({ title: W.renameTitle(name), size: 'small', say: W.renameText, view: () => html`<input class="field" aria-label="Name" value=${name} maxlength="40" oninput=${e => { to = e.currentTarget.value.trim(); }} autofocus>`,
    keys: s => [{ text: W.save, main: true, do: () => to && to !== name ? save(s, to) : s.close(null) }, renamed && { text: W.ownName, do: () => save(s, null) }, { text: W.cancel }] });
}

export const closed = () => { clearTimeout(later); later = 0; seen = null; stop?.abort(); stop = null; asked = null; waits = false; };
