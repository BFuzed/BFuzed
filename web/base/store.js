// What is known: the newest picture of each topic the server tells about. Whoever draws something says which topics it is made of: watch(['engine', 'memory'],
// draw). The connection (stream.js) asks the server for exactly the topics somebody watches, and what was drawn from a topic is drawn again when the topic has
// changed, once for each picture of the screen, never while the page is hidden. A picture is replaced as a whole and never written into, so "is it the same object"
// answers "has it changed".

export const store = {};                         // store.engine, store.library, ...: undefined until the server has said the first word about it
export const numbers = {};                       // topic -> the running number of its picture
export const ALWAYS = ['server', 'page', 'engine', 'work', 'downloads', 'errors'];      // the header and the title of the tab need them in every place

const watchers = new Set();
let asked = () => {};
export const onAsked = f => { asked = f; };      // stream.js: the set of topics may have changed

export function watch(topics, draw) {
  const w = { topics, draw };
  watchers.add(w); asked();
  if (topics.some(t => t in store)) soon(draw);
  return () => { if (watchers.delete(w)) asked(); };
}
export const wantedTopics = () => [...new Set([...ALWAYS, ...[...watchers].flatMap(w => w.topics)])].filter(t => t !== 'link');

// topics that only grow bring what is new: they are kept as lists, with a limit, and written into
const GROWS = {
  log: { most: 6000, start: all => [...all.lines], add: (old, items) => { old.push(...items); if (old.length > 6000) old.splice(0, old.length - 6000); return old; } },
  pulse: {
    start: all => ({ output: [...all.output], prefill: [...all.prefill], rests: [...all.rests ?? []], failed: [...all.failed ?? []], until: all.until }),
    add: (p, items) => {
      for (const s of items) {
        if (s.rest) p.rests.push([p.output.length, s.rest]);
        if (s.failed) p.failed.push(p.output.length);
        p.output.push(s.output ?? 0); p.prefill.push(s.prefill ?? 0); p.until = s.at ?? p.until;
      }
      const over = p.output.length - 300;
      if (over > 0) { p.output.splice(0, over); p.prefill.splice(0, over); p.rests = p.rests.map(([i, s]) => [i - over, s]).filter(r => r[0] > 0); p.failed = p.failed.map(i => i - over).filter(i => i >= 0); }
      return p;
    },
  },
};

// one word of the server about a topic. false: something between was lost, ask again for the whole
export function take(topic, { n, all, add }) {
  if (all !== undefined) store[topic] = GROWS[topic] && all ? GROWS[topic].start(all) : all;          // null: nobody knows it yet
  else if (add) { if (!store[topic] || (n !== undefined && numbers[topic] !== undefined && n > numbers[topic] + add.length)) return false; store[topic] = GROWS[topic].add(store[topic], add); }
  if (n !== undefined) numbers[topic] = n;
  changed(topic, add);
  return true;
}
const direct = new Map();
export const atOnce = (topic, f) => { direct.set(topic, f); };      // also while the page is hidden, when nothing is drawn: the title of the tab, notifications
export function changed(topic, add) {
  direct.get(topic)?.(store[topic]);
  const draw = onlyFigures(topic) ? withTheBeat : soon;
  for (const w of watchers) if (w.topics.includes(topic)) { if (add && w.draw.more) w.draw.more(topic, add); else draw(w.draw); }
  if (topic === 'pulse') theBeat();
}
export function put(topic, value) { store[topic] = value; changed(topic); }                    // what the page itself knows: "link"
export function forget() { for (const of of [numbers, was]) for (const t of Object.keys(of)) delete of[t]; }          // another life of the server: its numbers begin anew

// the time of the server: a phone may have a clock of its own
let behind = 0;
export const clock = time => { if (time) behind = time - Date.now() / 1000; };
export const now = () => Date.now() / 1000 + behind;

// ---- drawing: everything that wants to be drawn waits for the next picture of the screen and is drawn once
const waiting = new Set();
let coming = false;
export function soon(draw) { waiting.add(draw); if (!coming) { coming = true; requestAnimationFrame(run); } }
function run() {
  coming = false;
  const list = [...waiting]; waiting.clear(); for (const draw of list) figures.delete(draw);
  for (const draw of list) try { draw(); } catch (e) { console.error(e); }                     // one place that fails must not take the others with it
}

// Figures move together, once a second: with the pulse of the server, or a second later where nobody watches that. A beat the eye can follow, and half the work.
// What happens is drawn at once: another state, a request that comes, goes or begins its reply, a gigabyte that is taken or given back
const happens = {
  pulse: () => '', readings: () => '',
  memory: m => Object.values(m?.cards ?? {}).map(c => Math.round((c.used ?? 0) / 2 ** 30)).join(),
  work: w => [...Object.entries(w?.running ?? {}).map(([id, r]) => id + r.phase), ...Object.keys(w?.queued ?? {})].join(),
}, was = {}, figures = new Set();
let beat = 0;
function onlyFigures(topic) { if (!happens[topic]) return false; const before = was[topic], now = was[topic] = happens[topic](store[topic]); return before === now; }
function withTheBeat(draw) { figures.add(draw); beat ||= setTimeout(theBeat, 1100); }
function theBeat() { clearTimeout(beat); beat = 0; for (const draw of figures) soon(draw); figures.clear(); }
