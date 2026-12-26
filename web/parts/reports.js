// Reports of the reader's own will: the key beside an error, the text of a report, and the one small question of the first visit.
// What is shown is what goes, byte for byte: the server writes the text, the page only puts it into a box.
import { html, draw } from '../base/html.js';
import { store, watch, changed, soon } from '../base/store.js';
import { post, getText } from '../base/api.js';
import { manages, state } from '../base/known.js';
import { size, date } from '../base/format.js';
import { address, here } from '../base/address.js';
import { style } from '../base/shell.js';
import { sheet, notice, sorry } from './overlay.js';
import { segments } from './field.js';
import { key, link, copyKey } from './key.js';
import { sign } from './sign.js';

export const W = {
  title: 'Help BFuzed run better on your GPU', say: 'It sends only hardware, speeds and errors. Nobody can tell who sent it, not even we.', see: 'See what we get',
  yes: 'Yes, help', later: 'Not now', faults: 'Errors only', never: 'Do not ask again', heard: 'Help BFuzed run better on your GPU: a question at the end of the page.',
  get: {
    title: 'What we get', say: 'Nobody can tell who sent it, not even we.', we: 'We get', not: 'Never',
    yes: ['GPU, processor, RAM, system', 'Speeds, load times, memory', 'Model and compression level', 'Changed settings, never texts', 'Errors and the log of the engine'],
    no: ['Your questions and the answers', 'Files, file names, folders', 'Your name or computer name', 'Your address or location', 'API keys, programs you use'],
    after: 'Passed on to nobody. You can read every report word for word and delete all of them, at any time, in Settings.', show: 'Show a real report',
  },
  thanks: 'Thank you. You can read, stop or delete it at any time.', noMore: 'You will not be asked again.', settings: 'Settings',
  look: 'Show the error', send: 'Send', sending: 'Sending', sent: 'Sent', again: 'Send again', went: 'The report was sent.', key: name => `Send a report of this error: ${name}`, opened: name => `Open the report that was sent: ${name}`,
  before: 'Send this report?', beforeSay: 'This is all of it, word for word.', what: 'What is sent', whatSay: 'As it would go now, word for word.', report: 'Report', reportSay: { sent: (day, size) => `Sent on ${day}, ${size}`, waiting: (day, size) => `Waits for a connection, ${size}`, failed: (day, size) => `Not sent, ${size}` },
  none: 'An example: nothing has gone wrong.', opening: 'Being written', text: 'The text of the report', close: 'Close', copy: 'Copy',
  kinds: { fault: ['Error', 'When something goes wrong, at most five a day.'], summary: ['Summary', 'With "Errors and performance": once a day.'], log: ['Log', 'Now and then, for a GPU that is little known.'] },
};

export const styled = () => style('web/parts/reports.css');                    // fetched when the first thing of it is drawn: most visits need none of it
const quietly = text => { const at = document.getElementById('said'); if (at) at.textContent = text; };        // for a screen reader: heard once, seen by nobody
export const weight = bytes => bytes >= 1000 && bytes < 99950 ? (bytes / 1000).toFixed(1) + ' KB' : size(bytes);
export const dayOf = day => date(new Date(day + 'T12:00').getTime() / 1000);                      // "2026-12-26": a day has no hour
const wrongIs = text => (styled(), html`<p class="reports-wrong" role="alert">${sign('error')}<span>${text}</span></p>`);
const nothingWrong = () => !!store.errors?.files && !Object.values(store.errors.files).some(e => !e.sent);      // the text is then the one of an error that could be

// ---------------------------------------------------------------- a text, as it is
// It comes from the server each time a sheet opens, so nobody reads an old one
function reader(redraw) {
  let path = null, text = null, wrong = null, still = null;      // still: there is nothing to tell yet, which is no failure
  const has = (mine, more) => { if (mine === path) { ({ text = null, wrong = null, still = null } = more); redraw(); } };
  return {
    open(next) { path = next; text = wrong = still = null; redraw(); getText(next).then(text => has(next, { text }), e => has(next, e.code === 'nothing' ? { still: e.message } : { wrong: e.message })); },
    view: () => html`<div class="reports-text" aria-busy=${text === null && !wrong && !still ? 'true' : null}>${wrong ? wrongIs(wrong) : still ? html`<p class="quiet-words" role="status">${still}</p>` : text === null ? html`<p class="quiet-words" role="status">${W.opening}</p>` : html`<div class="code"><pre tabindex="0" aria-label=${W.text}><code>${text}</code></pre></div>`}</div>`,
    ready: () => text !== null, copy: () => text !== null && copyKey(() => text, { text: W.copy, quiet: true }),
  };
}
function textSheet(first, make) {
  let s = null; styled(); const r = reader(() => s?.redraw()); s = sheet({ size: 'wide', side: r.copy, keys: [{ text: W.close, value: null }], view: r.view, ...make(r) }); r.open(first); return s;
}
export function openReport(id) {                  // one of the list, as it went
  const r = store.reports?.sent?.find(r => r.id === id);
  return textSheet('v1/reports/' + encodeURIComponent(id), () => ({ title: W.report, say: r ? (W.reportSay[r.state] ?? W.reportSay.sent)(dayOf(r.day), weight(r.bytes)) : null }));
}
export function showWhatIsSent(kind = 'fault') {  // what would go now, for each kind
  const from = k => 'v1/reports/preview?kind=' + k;
  return textSheet(from(kind), r => ({ title: W.what, say: W.whatSay, topics: ['errors'], view: () => html`<div class="reports-kinds">${segments(Object.entries(W.kinds).map(([value, [text]]) => ({ value, text })), kind, k => { kind = k; r.open(from(k)); }, { label: W.what })}<p class="quiet-words">${kind === 'fault' && nothingWrong() ? W.none : W.kinds[kind][1]}</p></div>${r.view()}` }));
}

// ---------------------------------------------------------------- what we get and what never, at a glance; behind it a report itself
const more = (text, act) => (styled(), html`<button type="button" class="link reports-more" onclick=${act}>${text}</button>`);
const side = (name, mark, lines) => html`<section class=${'is-' + mark}><h3>${name}</h3><ul role="list">${lines.map(t => html`<li>${sign(mark)}<span>${t}</span></li>`)}</ul></section>`;
export function showWhatWeGet() {
  const G = W.get; styled();
  return sheet({ title: G.title, say: G.say, size: 'reports-get', keys: null, view: () => html`<div class="reports-sides">${side(G.we, 'tick', G.yes)}${side(G.not, 'close', G.no)}</div><p class="reports-after">${G.after} ${more(G.show, () => showWhatIsSent())}</p>` });
}
export const seeWhatWeGet = () => more(W.see, showWhatWeGet);

// ---------------------------------------------------------------- the key beside an error
const under = new Map();                         // error -> { busy }, { wrong: sentence } or { done: id of its report }, which holds until the topics say the same
const tell = () => changed('reports');           // whoever draws from the topic draws again
// a key that has become another one, or is gone: whoever stood on it with the keyboard stays in its place
export const stay = (at, on = 'button') => { requestAnimationFrame(() => { if (at?.isConnected && (document.activeElement ?? document.body) === document.body) at.querySelector(on)?.focus({ preventScroll: true }); }); };
const standing = () => document.activeElement?.closest?.('.reports-send');
async function go(id, body) {
  if (under.get(id)?.busy) return false;
  const at = standing(); under.set(id, { busy: true }); tell();
  try { under.set(id, { done: (await post('v1/reports/send', body)).id }); quietly(W.went); return true; }
  catch (e) { under.set(id, { wrong: e.message }); return false; }
  finally { tell(); stay(at); }
}
// nobody has seen yet what such a report holds, or somebody wants to see it once more: the text, then the yes
function before(id) {
  const at = standing(), s = textSheet('v1/reports/preview?kind=fault&fault=' + encodeURIComponent(id), r => ({
    title: W.before, say: W.beforeSay, topics: ['reports'], view: () => html`${r.view()}${under.get(id)?.wrong && wrongIs(under.get(id).wrong)}`,
    keys: () => [{ text: under.get(id)?.busy ? W.sending : W.send, main: true, off: !r.ready() || under.get(id)?.busy, do: async s => { if (await go(id, { fault: id })) s.close(true); } }, { text: W.later, value: null }],
  }));
  s.done.then(() => { if (under.get(id)?.wrong) { under.delete(id); tell(); } stay(at); });
}

// sendKey(id of the error, what the topic `errors` says of it: null or the id of its report): one key, or null where nothing can be sent.
// link: one word more in a line of words. here: the place itself shows why it did not go (sendWrong); everywhere else a notice says it
export function sendKey(id, sent, { quiet = false, name = '', small = true, link: word = false, here = false } = {}) {
  const topic = store.reports; if (!topic || !manages()) return null; styled();
  const { busy, wrong, done } = under.get(id) ?? {}, its = sent ?? done, how = topic.sent?.find(r => r.id === its)?.state, label = name || id, box = inner => html`<span class="reports-send ${word && 'is-word'}" aria-busy=${busy ? 'true' : null}>${inner}</span>`;
  if (sent && done) under.delete(id);
  if (its && !busy && (sent ? !how || how === 'sent' : how !== 'deleted')) return box(link(W.sent, () => openReport(its), { label: W.opened(label) }));
  const words = busy ? W.sending : wrong || how === 'waiting' || how === 'failed' ? W.again : W.send;
  const press = !topic.seen ? () => before(id) : async () => { if (!busy && !await go(id, { fault: id }) && !here && under.get(id)?.wrong) sorry({ message: under.get(id).wrong }); };
  return box(word ? link(words, press, { label: W.key(label) }) : key(words, press, { small, quiet, label: W.key(label) }));
}
export const sendWrong = id => under.get(id)?.wrong ? wrongIs(under.get(id).wrong) : null;
// an error by its file, wherever a place names it: what the topic says of it is looked up here, and one that is not there any more has nothing to send
export const sendError = (id, how = {}) => { const e = store.errors?.files?.[id]; return e ? sendKey(id, e.sent, { name: e.title, ...how }) : null; };
// where a line of words names an error: the way to it and, behind it, the way to send it. One whose file has been deleted has neither
export const errorWords = id => { const all = store.errors?.files; return all && !all[id] ? null : html`${link(W.look, address('activity', 'errors', id))}${sendError(id, { link: true })}`; };
// null (never sent), "sent", "waiting", "failed", "deleted"
export const sentOf = id => { const sent = store.errors?.files?.[id]?.sent; return sent ? store.reports?.sent?.find(r => r.id === sent)?.state ?? 'sent' : null; };
// the text of the report about this error: as it went, or as it would go
export const showError = id => { const how = sentOf(id); if (how && how !== 'deleted') openReport(store.errors.files[id].sent); else before(id); };

// ---------------------------------------------------------------- the question of the first visit: in a corner, it blocks nothing and takes no focus. The server says when (reports.ask); answered in one page it is gone in all
let node = null, answered = false, clock = 0, free = null, over = null;
const wanted = () => !!store.reports?.ask && manages() && store.server?.local === true;
// the log fills the window to its lower edge, and its keys stand there: whoever reads it is asked in the next place
const inTheLog = () => { const { place, rest } = here(); return place === 'activity' && rest[0] === 'log'; };
// it waits for a moment in which it is in nobody's way: eight seconds in the same place, nobody presses or writes anything, nothing is open, nothing loads or has failed
const inTheWay = () => document.hidden || inTheLog() || !['ready', 'working', 'unloaded'].includes(state()) || Object.values(store.notes ?? {}).some(n => n.rank === 'broken')
  || document.querySelector('dialog[open], .menu, .help') || document.activeElement?.closest('input:not([type=checkbox], [type=radio], [type=range]), textarea, [contenteditable]');
// every disturbance begins the eight seconds anew, and while something is in the way nothing runs: what ends it is a disturbance, too (a moment later, for a sheet that closes is still there when the key is let go)
const DISTURBS = ['hashchange', 'visibilitychange', 'pointerup', 'keyup', 'focusin', 'focusout'];
const calm = () => { clearTimeout(clock); clock = setTimeout(() => { clock = inTheWay() ? 0 : setTimeout(() => inTheWay() ? calm() : show(), 7700); }, 300); };
function wait() {
  const heard = { capture: true, passive: true }, stop = watch(['engine', 'notes'], () => { const now = !inTheWay(); if (now !== free) { free = now; calm(); } });
  for (const e of DISTURBS) addEventListener(e, calm, heard); calm();
  return () => { stop(); for (const e of DISTURBS) removeEventListener(e, calm, heard); clearTimeout(clock); clock = 0; free = null; };
}
const rest = () => { over?.(); over = null; };

// Everything can be brought out from under it: while it stands there the place has room at its end, as high as it is and a little more (--room, reports.css). Otherwise the page is as it would be without it:
// one that does not scroll by itself gets no scroll bar for it, which would push everything aside; and when it goes nothing jumps, for room that is in sight stays until it is not
const root = document.documentElement, content = document.getElementById('content'), scroller = 'studio' in root.dataset ? content : document.scrollingElement, FITS = ['hashchange', 'resize', 'scroll', 'keyup'];
let room = 0;
const inSight = () => scroller.scrollTop > 0 && scroller.scrollTop + scroller.clientHeight > scroller.scrollHeight - room + 1;
function fit() {
  if (node) node.hidden = answered || inTheLog();
  const high = node && !node.hidden ? node.offsetHeight ? node.offsetHeight + 30 : room : inSight() ? room : 0;      // (under a sheet it is not drawn and has no height)
  if (high !== room) { room = high; root.style.setProperty('--room', room + 'px'); }
  if (room) root.dataset.room = scroller.scrollHeight - ('room' in root.dataset ? room : 0) > scroller.clientHeight ? 'scrolls' : 'fits';
  else { delete root.dataset.room; if (!node) { sizes.disconnect(); for (const e of FITS) removeEventListener(e, moved, true); } }
}
// what the Tab key has reached and what lies wholly under it is scrolled into free sight, when the key is let go: nobody stands on something that cannot be seen
const covered = a => { const r = a.getBoundingClientRect(), q = node.getBoundingClientRect(); return r.left > q.left - 8 && r.right < q.right + 8 && r.top > q.top - 8 && r.bottom < q.bottom + 8; };
const uncover = a => { for (const block of ['center', 'start']) if (node?.offsetHeight && !node.contains(a) && covered(a)) a.scrollIntoView({ block }); };
const sizes = new ResizeObserver(() => soon(fit)), moved = e => { if (e.type === 'keyup') { if (e.key === 'Tab') uncover(document.activeElement); } else if (e.type !== 'scroll' || room && (!node || node.hidden)) fit(); };

async function answer(choice) {
  if (answered) return; answered = true; const inside = node.contains(document.activeElement); fit(); if (inside) content.focus({ preventScroll: true });
  const settings = { key: W.settings, do: () => { location.hash = '#settings/reports'; }, id: 'reports' };
  try { await post('v1/reports/answer', { choice }); if (choice !== 'later') notice(choice === 'never' ? W.noMore : W.thanks, settings); }
  catch (e) { answered = false; fit(); sorry(e); }
}
async function show() {
  rest(); node = document.createElement('aside'); node.className = 'reports-ask'; node.setAttribute('role', 'region'); node.setAttribute('aria-labelledby', 'reports-ask-title'); const mine = node;
  await styled(); if (mine !== node) return;
  draw(node, html`<h2 id="reports-ask-title">${W.title}</h2><p>${W.say} ${seeWhatWeGet()}</p>
    <div class="keys">${key(W.yes, () => answer('all'), { small: true, main: true })}${key(W.later, () => answer('later'), { small: true })}</div>
    <div class="reports-foot">${link(W.faults, () => answer('faults'))}${link(W.never, () => answer('never'))}</div>`);
  node.addEventListener('keydown', e => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); answer('later'); } });
  document.body.append(node); fit(); sizes.observe(node); sizes.observe(content); for (const e of FITS) addEventListener(e, moved, { capture: true, passive: true }); quietly(W.heard);
}
function asks() {
  if (wanted()) { if (!node) over ??= wait(); return; }
  rest(); if (node) { draw(node, null); node.remove(); node = null; answered = false; fit(); }
}
watch(['reports', 'server'], asks);
