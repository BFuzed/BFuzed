// The log: every line of this run as it comes, or an earlier one. It follows by itself; whoever scrolls up stays there, and the key below says how many have come meanwhile.
// The lines are thousands, so they are not drawn as a template: they hang in groups of a hundred, and the browser leaves out the groups nobody sees.
import { html, use, draw } from '../../base/html.js';
import { store, watch } from '../../base/store.js';
import { redraw } from '../../base/shell.js';
import { get, download } from '../../base/api.js';
import { manages } from '../../base/known.js';
import { address, stay } from '../../base/address.js';
import { clock, when, date, isToday, int, count } from '../../base/format.js';
import { key, link, copy } from '../../parts/key.js';
import { segments, pick, search } from '../../parts/field.js';
import { notice } from '../../parts/overlay.js';
import { errorWords } from '../../parts/reports.js';
import { show } from '../models/actions.js';
import { LOG as W } from './words.js';

const GROUP = 100, PAGE = 500, ALL = 5000;
// what the engine plans and measures is in the log, too, but only for whoever asks for it
const RANK = { detail: 0, info: 1, warning: 2, error: 3 };
let level = 'info', find = '', files = null;
let old = { run: null, lines: [], first: null, asks: false, wrong: null };        // the earlier run that is looked at
let past = { lines: [], done: false, asks: false };                               // of this run: what is older than the stream brought

const fits = l => (RANK[l.level] ?? 1) >= RANK[level] && (!find || l.text.toLowerCase().includes(find));
const live = () => store.log ?? [];
const all = run => run ? old.lines : past.lines.length ? [...past.lines, ...live()] : live();

// ---- what lies further back
async function fetchPast(most = PAGE) {
  const first = (past.lines[0] ?? live()[0])?.n; if (past.asks || past.done || !first || first <= 1) { past.done ||= first <= 1; return; }
  past.asks = true;
  try { const a = await get(`v1/logs?before=${first}&limit=${most}`); past = { lines: [...a.lines, ...past.lines], done: a.lines.length < most || a.lines[0]?.n <= 1, asks: false }; redraw(); } catch (e) { past.asks = false; notice(e.message, { bad: true, id: 'log' }); }
}
async function fetchRun(run, most = PAGE) {
  if (old.run !== run) old = { run, lines: [], first: null, asks: false, wrong: null };
  const me = old, from = me.lines[0]?.n; if (me.asks || (from && from <= (me.first ?? 1))) return;
  me.asks = true; me.wrong = null;
  try { const a = await get('v1/logs?run=' + encodeURIComponent(run) + `&limit=${most}` + (from ? '&before=' + from : '')); me.lines = [...a.lines, ...me.lines]; me.first = a.first ?? 1; } catch (e) { me.wrong = e; }
  me.asks = false; if (old === me) redraw();
}
const further = (run, most) => run ? fetchRun(run, most) : fetchPast(most), isWhole = run => run ? old.lines.length > 0 && old.lines[0].n <= (old.first ?? 1) : past.done || (live()[0]?.n ?? 1) <= 1;
async function fetchFiles() { try { files = await get('v1/logs/files'); redraw(); } catch { files = { folder: null, runs: [] }; } }

// ---- the lines. What is searched for is marked; the number of a request, "#12" at the beginning, leads to it
const put = (into, text) => { const low = find ? text.toLowerCase() : ''; let at = 0; if (find) for (let i; (i = low.indexOf(find, at)) >= 0; at = i + find.length) { const m = document.createElement('mark'); m.textContent = text.slice(i, i + find.length); into.append(text.slice(at, i), m); } into.append(text.slice(at)); };
const lineOf = (l, now) => {
  const p = document.createElement('p'), t = document.createElement('time'), b = document.createElement('b'), s = document.createElement('span');
  p.className = 'log-line is-' + l.level; t.textContent = clock(l.time, true); if (l.level === 'warning' || l.level === 'error') b.textContent = l.level;
  const file = /\s*\(?errors\/([\w.-]+\.log)\)?/.exec(l.text), text = file ? l.text.replace(file[0], '') : l.text, request = now && /^#(\d+)(?=[ :])/.exec(text);
  if (request) { const a = document.createElement('a'); a.className = 'link'; a.href = address('activity', 'requests', 'r' + request[1]); put(a, request[0]); s.append(a); }
  put(s, request ? text.slice(request[0].length) : text); if (file) { const e = document.createElement('span'); e.className = 'log-error'; e.dataset.error = file[1]; draw(e, errorWords(file[1])); s.append(' ', e); }
  p.append(t, b, s); return p;
};
const dayOf = l => new Date(l.time * 1000).toDateString();
const dayLine = l => { const p = document.createElement('p'); p.className = 'log-day'; p.textContent = date(l.time); return p; };

export const lines = node => {
  let d = null, mark = '', from = 0, to = 0, day = '', follow = true, missed = 0, tail = null, mine = -1;                                  // mine: where this part has put the page itself
  const box = node.querySelector('.log-lines'), more = node.parentNode.querySelector('.log-new');
  const say = () => { more.hidden = follow || !missed; if (!more.hidden) more.firstChild.data = count(missed, W.newLine, W.newLines) + ' '; };
  const toEnd = () => { node.scrollTop = node.scrollHeight; mine = node.scrollTop; };
  const down = () => { toEnd(); follow = true; missed = 0; say(); };
  const add = (l, into) => { const x = dayOf(l); if (x !== day) { if (day || !isToday(l.time)) into.append(dayLine(l)); day = x; } into.append(lineOf(l, !d.run)); };
  function groups(list) { const out = []; for (let i = 0; i < list.length; i += GROUP) { const g = document.createElement('div'); g.className = 'log-group'; for (const l of list.slice(i, i + GROUP)) add(l, g); out.push(g); } return out; }
  function whole(keep) {
    const list = d.lines.filter(fits), high = node.scrollHeight, top = node.scrollTop; day = '';
    box.replaceChildren(...groups(list)); tail = box.lastElementChild; from = d.lines[0]?.n ?? 0; to = d.lines.at(-1)?.n ?? 0;
    if (keep) { node.scrollTop = top + node.scrollHeight - high; } else if (!d.run || follow) down(); else node.scrollTop = node.scrollHeight;
  }
  node.addEventListener('scroll', () => {
    const end = node.scrollHeight - node.scrollTop - node.clientHeight < 30 || (follow && Math.abs(node.scrollTop - mine) < 2);
    if (end !== follow) { follow = end; if (end) missed = 0; say(); }
    if (node.scrollTop < 200 && !isWhole(d.run)) further(d.run);
  }, { passive: true });
  more.addEventListener('click', () => { down(); node.focus({ preventScroll: true }); });
  // as high as the window has room for, whatever stands above it; what lies below it stays in sight
  const fit = () => { const foot = node.parentNode.nextElementSibling, bar = document.getElementById('places'), below = (foot?.offsetHeight ?? 0) + (getComputedStyle(bar).position === 'fixed' ? bar.offsetHeight + 34 : 34), h = Math.max(280, Math.round(innerHeight - node.getBoundingClientRect().top - scrollY - below)); if (Math.abs(h - node.offsetHeight) > 1) node.style.height = h + 'px'; };
  // also the first moment (it is filled before it has a size), and when a group that was only estimated gets its true height
  const size = new ResizeObserver(() => { fit(); if (follow) toEnd(); });
  size.observe(node); size.observe(box); requestAnimationFrame(() => { const foot = node.parentNode?.nextElementSibling; if (foot) size.observe(foot); }); addEventListener('resize', fit);
  const sent = watch(['errors', 'reports'], () => { for (const e of box.querySelectorAll('.log-error')) draw(e, errorWords(e.dataset.error)); });
  return { gone() { sent(); size.disconnect(); removeEventListener('resize', fit); }, draw(data) {
    const m = [data.run, level, find].join('\u0000'), first = data.lines[0]?.n ?? 0, last = data.lines.at(-1)?.n ?? 0; d = data;
    if (m !== mark || last < to) { mark = m; follow = true; whole(false); }
    else if (first < from) whole(true);                                          // older ones were put in front: what one reads stays where it is
    else if (last > to) {
      let i = data.lines.length; while (i > 0 && data.lines[i - 1].n > to) i--;
      let n = 0; for (const l of data.lines.slice(i)) if (fits(l)) { if (!tail || tail.childElementCount >= GROUP) box.append(tail = Object.assign(document.createElement('div'), { className: 'log-group' })); add(l, tail); n++; }
      to = last; while (box.childElementCount > 80) box.firstElementChild.remove();
      if (n) if (follow) toEnd(); else { missed += n; say(); }
    }
  } };
};

export function tools({ query }) {
  const run = query.run ?? null, runs = files?.runs.filter(r => !r.recording) ?? [];
  return html`${search(find, v => { find = v.trim().toLowerCase(); if (find && !isWhole(run)) further(run, ALL); redraw(); }, W.search)}
    ${segments(Object.entries(W.levels).map(([value, text]) => ({ value, text })), level, v => { level = v; if (RANK[v] > 1 && !isWhole(run)) further(run, ALL); redraw(); }, { label: W.level })}
    ${runs.length > 0 && pick([{ value: null, text: W.thisRun(when(store.server.started)) }, ...runs.map(r => ({ value: r.name, text: when(r.began) }))], run, name => stay('activity', 'log', { run: name }), { label: W.run })}`;
}

export function view({ query }) {
  const run = query.run ?? null; if (!files) { files = { folder: null, runs: [] }; queueMicrotask(fetchFiles); }
  if (run && old.run !== run) queueMicrotask(() => { if (old.run !== run) fetchRun(run); });
  const list = run && old.run !== run ? [] : all(run), narrowed = RANK[level] > 1 || find, seen = list.filter(fits).length, off = !run && files.folder && !files.runs.some(r => r.recording);
  const text = () => list.filter(fits).map(l => `${clock(l.time, true)}  ${l.level === 'warning' || l.level === 'error' ? l.level.toUpperCase() + '  ' : ''}${l.text}`).join('\n');
  const nothing = !seen && (old.wrong && run ? old.wrong.message : run && old.asks ? W.reading : !list.length ? W.empty : find ? W.notFound : W.none[level]);
  return html`<div class="log-page"><div class="log-frame"><div class="log" tabindex="0" role="log" aria-live="off" aria-label=${W.label} ${use(lines, { lines: list, run, level, find })}><div class="log-lines"></div>${nothing && html`<p class="log-nothing">${nothing}</p>`}</div>
      <button type="button" class="key small log-new" hidden>new<span aria-hidden="true">↓</span></button></div>
    <footer class="log-foot"><p>${off ? W.off : html`${W.kept(30)}${manages() && html` ${link(W.change, '#settings/log')}`}`}</p><p>${W.privacy}</p>
      <div class="keys"><span class="is-quiet">${narrowed ? W.count(int(seen), count(list.length, 'line')) : ''}</span>${seen > 0 && key(W.copy, async () => { if (await copy(text())) notice(W.copied(count(seen, 'line'))); }, { small: true })}${seen > 0 && key(W.save, () => save(run, text), { small: true })}${files.folder && store.server.local && manages() && key(W.folder, () => show(files.folder), { small: true })}</div></footer></div>`;
}
function save(run, text) {
  const name = run ?? files.runs.find(r => r.recording)?.name;
  if (name && RANK[level] < 2 && !find) { download('v1/logs/file?kind=runs&download=1&name=' + encodeURIComponent(name), name); return; }
  const url = URL.createObjectURL(new Blob([text() + '\n'], { type: 'text/plain' })); download(url, name ?? 'bfuzed.log'); setTimeout(() => URL.revokeObjectURL(url), 10000);
}
export const closed = () => { files = null; find = ''; past = { lines: [], done: false, asks: false }; old = { run: null, lines: [], first: null, asks: false, wrong: null }; };
