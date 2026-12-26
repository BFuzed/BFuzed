// The one connection to the server: GET /v1/events with the topics that somebody watches (store.js).
// Looking at something else opens a new stream and lets go of the old one as soon as the new one stands. A hidden page keeps only what the title of its tab needs, and
// nothing comes in there while nothing happens. A lost server is asked again with growing pauses. store.link says how it stands: connecting | up | lost | closed.

import { call, readEvents, Refused } from './api.js';
import { store, numbers, take, clock, wantedTopics, onAsked, put, forget, now } from './store.js';

const HIDDEN = ['server', 'glance'];
const PAUSES = [0.3, 0.7, 1.5, 3, 5];            // seconds between two tries; the last one again and again
let current = null, latest = null, run = '', files = null, other = '', closed = true, later = 0, again = 0, tries = 0;

put('link', { state: 'connecting', tries: 0 });

export function connect() { closed = false; open(); }
export function disconnect(state = 'closed') { closed = true; clearTimeout(again); latest = null; current?.stop.abort(); current = null; put('link', { state, tries: 0 }); }
export function tryNow() { if (store.link.state === 'lost') { clearTimeout(again); open(); } }

// From another device a connection can die without a word (the phone slept, the network changed). The server says something every 25 s there; a minute of silence is a lost connection.
// On this computer the system itself tells at once when the server has ended, so no clock runs
const far = !/^(localhost$|127\.|\[::1\]$)/.test(location.hostname);
let silence = 0;
const alive = () => { if (!far) return; clearTimeout(silence); silence = setTimeout(() => current?.stop.abort(), 60000); };

const names = () => document.hidden ? HIDDEN : wantedTopics();
const covers = (have, want) => want.every(t => have.includes(t));

async function open() {
  if (closed) return;
  const me = latest = { names: names(), stop: new AbortController() };
  try {
    const have = me.names.filter(t => numbers[t] !== undefined).map(t => t + ':' + numbers[t]).join(',');
    const answer = await call('v1/events?topics=' + me.names.join(',') + (have && run ? '&have=' + have + '&run=' + encodeURIComponent(run) : ''), { signal: me.stop.signal });
    if (latest !== me) { me.stop.abort(); return; }
    current?.stop.abort(); current = me; tries = 0; alive();
    await readEvents(answer, (event, data) => { if (current === me) try { hear(event, JSON.parse(data)); } catch (e) { console.error(event, e); } }, alive);
  } catch (e) {
    if (e instanceof Refused && e.status === 401) { disconnect('shut'); return; }                // the gate asks for the key and connects again
    if (e.name !== 'AbortError' && !(e instanceof Refused) && !(e instanceof Error)) throw e;
  }
  if (closed || (latest !== me && current !== me)) return;                                       // let go of on purpose
  if (current === me) current = null;
  if (latest !== me) return;
  put('link', { state: 'lost', since: store.link.state === 'lost' ? store.link.since : now(), tries: ++tries, why: store.link.why ?? null });
  again = setTimeout(open, 1000 * PAUSES[Math.min(tries, PAUSES.length) - 1]);
}

// The program behind this page is another one now, with an interface of its own: this one is loaded anew, in the same place. What there is to say after an update lies at the server. A hidden page waits until somebody
// looks at it, so that its notices are still heard. Not twice within a minute for the same files, whatever answers here in turns
function anew() {
  if (!other || document.hidden) return false;
  try {
    const [last, at] = (sessionStorage.getItem('bfuzed-files') ?? '').split(' ');
    if (last === other && Date.now() - at < 60000) return false;
    sessionStorage.setItem('bfuzed-files', other + ' ' + Date.now());
  } catch { /* nothing may be kept here; the first word after the loading brings the new number */ }
  closed = true; location.reload();
  return true;
}

const asked = new Set();
function hear(event, data) {
  if (event === 'hello') {                       // the first word: which life of the server and which files it came with, its time, and the topics this reader may not have
    files ??= data.files ?? null; other = files && data.files && data.files !== files ? data.files : '';
    if (anew()) return;
    if (data.run !== run) { if (run) forget(); run = data.run; asked.clear(); }
    clock(data.now); for (const t of data.refused ?? []) take(t, { all: null });
    if (store.link.state !== 'up') put('link', { state: 'up', tries: 0 });
    return;
  }
  if (event === 'bye') { put('link', { ...store.link, why: data.why }); if (data.to) location.href = data.to + '/' + location.hash; return; }
  if (!take(event, data) && !asked.has(event)) { asked.add(event); delete numbers[event]; open(); }          // once: a server that cannot tell the whole is not asked for ever
}

// other topics are wanted: more of them at once, fewer after a moment (whoever only passes through a place does not make the server run)
onAsked(() => {
  if (closed || document.hidden) return;
  clearTimeout(later);
  const want = wantedTopics(), have = latest?.names ?? [];
  if (!covers(have, want)) queueMicrotask(() => { if (!covers(latest?.names ?? [], wantedTopics())) open(); });
  else if (!covers(want, have)) later = setTimeout(() => { if (!covers(wantedTopics(), latest?.names ?? [])) open(); }, 1500);
});
document.addEventListener('visibilitychange', () => { if (closed || anew()) return; clearTimeout(later); clearTimeout(again); open(); });
addEventListener('online', tryNow);
