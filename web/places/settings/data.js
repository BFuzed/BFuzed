// What the server says about settings, and a change with its way back. Only this file knows the form of the topic `settings` and of the answers to it.
import { store, watch } from '../../base/store.js';
import { post, Refused } from '../../base/api.js';
import { redraw } from '../../base/shell.js';
import { notice, sorry } from '../../parts/overlay.js';
import { manages, kept, keep } from '../../base/known.js';
import { W } from './words.js';

// ---- whose settings: those of the loaded or last model, or of another one that was chosen in the head
let family = null;
export const look = f => { family = f && f !== store.settings?.family ? f : null; };
export const topic = () => family ? 'settings:' + family : 'settings';
export const book = () => store[topic()] ?? store.settings ?? null;
export const main = () => store.settings ?? null;                                                    // of the loaded or last model, whatever is looked at
// what this page has sent counts until a newer picture of the server is here: whoever changes a row twice on a slow connection goes on from his own value, not from the one before
const sent = new Map();                          // key: { value, of: the picture it was made from }
export const row = key => { const b = book(), i = b?.items?.[key], s = sent.get(key); return !i ? null : s?.of === b ? { ...i, value: s.value } : i; };
export const titleOf = i => i.full ?? (i.part && !i.title.startsWith(i.part) && i.part !== i.title ? `${i.part}: ${i.title}` : i.title);
const whose = () => family ? { model: family } : {};

export const isCustom = i => i.value != null && !i.of && i.from !== 'command_line';              // (a row about another one's value, `of`, is not one more)
// a value of the engine that BFuzed chooses is called Auto; everything else simply has a value to begin with
export const hasAuto = i => i.scope === 'model' || i.subject === 'memory' || i.kind === 'folder' || (i.subject === 'api' && !!i.option);
export const nowOf = i => i.value ?? i.auto?.value ?? null;
export const byOrder = (a, b) => (a[1].order ?? 0) - (b[1].order ?? 0);
// what belongs to BFuzed Studio is only there with Studio
const isHere = i => i.scope !== 'studio' || store.server?.edition === 'studio';
// a name of one's own for a model is given in Models, to a level; the one that --alias gives to a whole model has a row only as long as there is one
export const isPast = (key, i) => key === 'alias' && i.value == null;
export const rowsOf = (subject, items = book()?.items ?? {}) => Object.entries(items).filter(([k, i]) => i.subject === subject && isHere(i) && !isPast(k, i)).sort(byOrder);
// the place API has a row of its own for these and asks before it changes them: they are found and changed there
export const isTheirs = key => key === 'image-remote-only';
export const custom = () => Object.entries(book()?.items ?? {}).filter(([k, i]) => isCustom(i) && !k.startsWith('mini') && !isTheirs(k));

// ---- what this page knows about a row beside what the server says: { busy, wrong, along: { text, undo, many }, fresh, outside }
const states = new Map();
export const own = key => { let s = states.get(key); if (!s) states.set(key, s = {}); return s; };
let under = 0, last = 0;                         // calls of this page that are under way, and when the last one ended
const mine = () => under > 0 || performance.now() - last < 1500;
export const settle = () => { for (const s of states.values()) { s.along = s.outside = null; } };
export const leave = () => { for (const s of states.values()) { s.along = s.outside = s.wrong = null; } };      // another subject is opened: what was said about a row is over

// drawn again wherever rows stand: the place itself, the sheet with the rules, the Dashboard, the search
const drawers = new Set();
export const alsoDraw = f => { drawers.add(f); return () => drawers.delete(f); };
export const draw = () => { redraw(); for (const f of drawers) f(); };

// The frame knows theme and motion from what the interface remembers, so that already the first moment of a visit is right. They are settings like all others: changed in the terminal, by a restore or on another device, they are carried over here
function carryLook() {
  const of = key => { const i = store.settings?.items[key]; return i?.value ?? i?.auto?.value; }, want = { theme: of('theme') ?? null, still: of('motion') === 'less' || null };
  if (store.page && store.settings && manages() && Object.entries(want).some(([k, v]) => (kept(k) ?? null) !== v)) keep(want);
}
// a value that changes although nobody here has touched it: somebody else is at work, and the row says so
const seen = new Map();
function noticeOthers() {
  const b = store.settings; if (!b) return;
  carryLook();
  const was = seen.get('preset'), same = was === undefined || was === b.preset + b.family; seen.set('preset', b.preset + b.family);
  for (const [key, i] of Object.entries(b.items)) {
    const v = JSON.stringify(i.value ?? null), old = seen.get(key); seen.set(key, v);
    if (old !== undefined && old !== v && same && !mine() && i.scope !== 'studio') { own(key).outside = true; own(key).along = null; }
  }
}
watch(['settings'], noticeOthers); watch(['page'], carryLook);

const flash = key => { const s = own(key); s.fresh = true; clearTimeout(s.timer); s.timer = setTimeout(() => { s.fresh = false; draw(); }, 1100); };

// one call that changes settings. After half a second without an answer the rows say that it is being saved
async function ask(path, body, keys) {
  under++; const late = setTimeout(() => { for (const k of keys) own(k).busy = true; draw(); }, 500);
  try { return await post(path, body); }
  finally { under--; last = performance.now(); clearTimeout(late); for (const k of keys) own(k).busy = false; }
}

// set one or several: await change({ temp: 0.3 }); null means Auto. true when the server has taken it
export async function change(values) {
  const keys = Object.keys(values), set = {}, reset = [];
  for (const [k, v] of Object.entries(values)) if (v === null || v === undefined) reset.push(k); else set[k] = v;
  const before = keys.map(k => [k, sent.get(k)]); settle(); for (const k of keys) { own(k).wrong = null; sent.set(k, { value: values[k] ?? null, of: book() }); }
  try {
    const a = await ask('v1/settings', { ...whose(), set, reset }, keys);
    for (const k of keys) flash(k);
    // what changed along is said where the eye is, at the row that was changed (the other one may lie in a fold); the other one is marked for a moment
    if (a?.along?.length && keys.length) own(keys[0]).along = { text: a.along.map(x => x.text).join(' '), undo: a.undo, many: a.along.length + keys.length > 2 };
    for (const x of a?.along ?? []) { const s = own(x.key); s.moved = true; setTimeout(() => { s.moved = false; }, 1700); flash(x.key); }
    draw(); return true;
  } catch (e) {
    for (const [k, s] of before) if (s) sent.set(k, s); else sent.delete(k);            // refused: what was sent before it holds
    const at = e instanceof Refused && keys.find(k => k === e.param);
    if (at) own(at).wrong = e.message; else sorry(e);
    draw(); return false;
  }
}
// what the server gave as the way back is sent as it is
export async function undo(body, path = 'v1/settings') {
  settle(); try { await ask(path, body, []); draw(); return true; } catch (e) { sorry(e); return false; }
}
export async function reset(keys, text) {
  settle(); for (const k of keys) own(k).wrong = null;
  try { const a = await ask('v1/settings', { ...whose(), set: {}, reset: keys }, keys); notice(text, { key: W.undo, do: () => undo(a.undo), id: 'reset' }); draw(); return true; } catch (e) { sorry(e); return false; }
}
export async function discard() {
  settle(); try { const a = await ask('v1/settings', { discard: true }, []); notice(W.reload.discarded, { key: W.undo, do: () => undo(a.undo), id: 'reload' }); draw(); } catch (e) { sorry(e); }
}

// presets: save, apply, rename, copy, delete, import, revert. The answer, or an Error that the caller understands
export const preset = (what, body = {}) => { settle(); return ask('v1/presets/' + what, { ...whose(), ...body }, []).finally(draw); };

export const PINS = 4;
export const isPinned = key => !!store.settings?.pins?.includes(key);
export async function pin(key) {
  const pins = store.settings?.pins ?? [], on = pins.includes(key);
  if (!on && pins.length >= PINS) { notice(W.row.pinFull, { id: 'pin' }); return; }
  try { await ask('v1/pins', { set: on ? pins.filter(k => k !== key) : [...pins, key] }, []); } catch (e) { sorry(e); }
}

// what may be done with a line of words from the server: the same form as the keys of a note
export async function follow(k, key) {
  if (k.what === 'go') { location.hash = k.to; return; }
  if (k.what === 'folder') { const { chooseFolder } = await import('./fields.js'), p = await chooseFolder(row(key)?.title); if (p) change({ [key]: p }); return; }
  if (k.what === 'copy') { (await import('../../parts/key.js')).copy(k.value); return; }
  if (k.what === 'call') { settle(); try { const a = await ask(k.path.replace(/^\//, ''), k.body ?? {}, []); if (k.path.endsWith('clear') && a) (await import('./memory.js')).cleared(a); draw(); } catch (e) { sorry(e); } }
}
// a lock closes the whole row, unless it is about single choices (these are closed one by one then) or about a figure that is out of its range by now: this one can only be mended in its field
const FIGURES = new Set(['number', 'count', 'steps', 'size']);
export const isBroken = i => FIGURES.has(i.kind) && i.says?.some(s => s.kind === 'lock');
export const locked = i => !manages() || (i.subject === 'power' && store.server?.awake?.possible === false) || (!isBroken(i) && i.says?.some(s => s.kind === 'lock') && !i.choices?.some(c => c.off));
