// What the place Models is drawn from: one tree of models and levels, put together from what is here (topic library), what is known (catalog), what is on its way (downloads) and what is loaded (engine).
import { store, now } from '../../base/store.js';
import { percent } from '../../base/format.js';
import { W } from './words.js';

const byOrder = o => Object.entries(o ?? {}).sort((a, b) => (a[1].order ?? 0) - (b[1].order ?? 0));
const less = (a, b) => (a ?? Infinity) - (b ?? Infinity);
// levels that were new when their model was opened: the server forgets them a moment later, their rows say it as long as the model is looked at
export const recent = new Set();

// [{ id, title, here, runs, ... , levels: [{ id, family, name, number, ... }], files: [{ role, title, ... }] }]: those on this computer first, the loaded one and then the last used on top; the others as the catalogue has them
export function models() {
  const lib = store.library?.models ?? {}, cat = store.catalog?.models ?? {}, all = [...new Set([...Object.keys(cat), ...Object.keys(lib)])].map(id => model(id));
  const rank = m => m.loaded ? -Infinity : -(m.used ?? 0);
  return all.sort((a, b) => (b.here - a.here) || (a.here ? rank(a) - rank(b) : 0) || less(cat[a.id]?.order, cat[b.id]?.order) || less(lib[a.id]?.order, lib[b.id]?.order));
}

export function model(id) {
  const l = store.library?.models?.[id] ?? {}, c = store.catalog?.models?.[id] ?? {}, names = [...new Set([...byOrder(c.levels).map(([n]) => n), ...byOrder(l.levels).map(([n]) => n)])];
  const levels = names.map(name => level(id, name, l, c)).sort((a, b) => b.bits - a.bits);
  // the tokenizer comes with the program: nobody has to know of it, unless it was chosen by hand or something is wrong with it
  const files = byOrder(l.files).map(([role, f]) => ({ role, help: c.files?.[role]?.help ?? null, ...f })).filter(f => f.role !== 'tokenizer' || !whole(f) || f.chosen || ['chosen', 'command_line'].includes(f.by));
  return {
    id, title: l.title ?? c.title ?? id, api: l.api ?? null, here: !!l.here || levels.some(x => x.loaded) || files.some(f => f.path && f.by !== 'program'), runs: l.runs ?? c.runs ?? true, needs: l.runs === false || c.runs === false ? l.needs ?? c.needs : null, bytes: l.bytes ?? 0, text: l.text ?? null, fresh: !!c.fresh, good_at: c.good_at, about: c.about, memory: c.memory, can: c.can ?? [], context: c.context ?? null, maker: c.maker, page: c.page, license: c.license ?? null,
    closeness: c.closeness, how: c.speed_kinds?.[c.main_speed ?? Object.keys(c.speed_kinds)[0]] ?? null, levels, files, loaded: levels.some(l => l.loaded), used: Math.max(0, ...levels.map(l => l.used ?? 0)) || null, recommended: levels.find(l => l.recommended) ?? null, missing: files.filter(f => f.needed && !whole(f)),
  };
}
export const whole = f => f.state === 'here';
// the key of docs/contents.json, "help", for a part of a model
export const DOCS = { ple: 'ple-file', drafter: 'draft-model', tokenizer: 'tokenizer-file' };

function level(family, name, l, c) {
  const a = l.levels?.[name] ?? {}, b = c.levels?.[name] ?? {}, id = `${family}/${name}`, number = a.number ?? b.number ?? name.replace(/^\D+/, ''), e = store.engine, on = e?.model?.id === id;
  if (b.fresh) recent.add(id);
  return {
    id, family, name, number: String(number), bits: parseFloat(number) || 0, title: `${l.title ?? c.title ?? family} ${name}`, bytes: a.file?.bytes ?? a.bytes ?? b.bytes ?? null, api: a.api ?? null, nick: a.nick ?? null, lossless: !!(a.lossless ?? b.lossless), state: a.state ?? (c.runs === false ? 'needs_update' : 'available'), text: a.text ?? '', missing: a.missing ?? [], missing_bytes: a.missing_bytes ?? 0,
    file: a.file ?? null, files: a.files ?? null, fit: a.fit ?? null, used: a.used ?? null, by_request: a.by_request !== false, match: b.match ?? null, speed: b.speed ?? null, recommended: l.recommended ? l.recommended.level === name ? l.recommended.text : null : b.recommended ?? null, about: b.about ?? null, fresh: recent.has(id), needs: a.needs ?? b.needs ?? l.needs ?? c.needs ?? null, loaded: on && !!e.loaded, engine: on ? e : null, download: downloadOf(id),
  };
}

// downloads: those that bring this level; one of a part alone (the PLE) belongs to the model
export const items = () => byOrder(store.downloads?.items).map(([id, d]) => ({ id, ...d }));
// a finished one has nothing more to say as soon as its level was loaded
export const settled = d => { if (d.state !== 'done' || !d.model?.level) return false; const l = store.library?.models?.[d.model.family]?.levels?.[d.model.level]; return store.engine?.model?.id === d.model.id && ['loading', 'ready'].includes(store.engine.state) || (l?.used ?? 0) >= (d.added ?? Infinity); };
export const downloadOf = id => items().find(d => d.model?.id === id && d.state !== 'done') ?? null;
export const partDownload = (family, role) => items().find(d => d.model?.family === family && d.state !== 'done' && d.files?.some(f => f.role === role && !f.by)) ?? null;

export const part = d => d.bytes ? d.done / d.bytes : 0;
export const isUp = l => ['ready', 'part_missing'].includes(l.state);                    // its model file is here and whole
const partTitle = (l, role) => store.library?.models?.[l.family]?.files?.[role]?.title ?? role;

// How a level stands: the small fuse, the words, what is told below them, and the one key that belongs to it (what: a name of actions.js).
// { fuse, done, words, sub, bad, strong, key: { text, what }, why: what failed }
export function standing(l) {
  const L = W.levels, K = L.keys, e = l.engine, d = l.download, now = store.engine, c = now?.change, n = c?.waits_for ?? 0;
  if (e?.state === 'loading') return { fuse: 'loading', done: (e.loading?.percent ?? 0) / 100, words: L.loading(percent((e.loading?.percent ?? 0) / 100)), strong: true, key: { text: K.stop, what: 'stop' } };
  if (e?.state === 'unloading') return { fuse: 'here', words: L.unloading };
  if (l.loaded) return c ? { fuse: 'on', words: L.loaded, strong: true, sub: c.to === 'reload' ? L.reloads(n) : L.leaves(n), key: { text: K.keep, what: 'stay' } } : { fuse: 'on', words: L.loaded, strong: true, key: { text: K.unload, what: 'unload' } };
  if (c?.model?.id === l.id) return { fuse: 'here', words: L.after(n), key: { text: K.cancel, what: 'stay' } };
  if (d && !(l.file?.newer && l.state === 'ready')) {                            // while a newer file comes, the one that is here goes on working
    const done = part(d), p = percent(done);
    if (d.state === 'queued') return { fuse: 'queued', words: L.queued, tray: true };
    if (d.state === 'running') return { fuse: 'coming', done, words: L.coming(p), tray: true };
    if (d.state === 'checking') return { fuse: 'coming', done: 1, words: L.verifying, tray: true };
    if (d.state === 'paused') return { fuse: 'held', done, words: d.text || L.waits(p), tray: true };
    if (d.state === 'failed') return { fuse: 'held', done, words: L.stopped(p), bad: true, tray: true };
    return { fuse: d.done ? 'held' : 'queued', done, words: d.reason === 'shared' ? d.text.replace(/\.$/, '') : L.waits(p), tray: true };
  }
  switch (l.state) {
    case 'available': return { fuse: 'available', words: '', key: { text: K.download, what: 'download' } };
    case 'needs_update': return { fuse: 'off', words: l.needs ? W.shelf.needs(l.needs) : l.text, dim: true, key: { text: K.update, what: 'update' } };
    case 'copying': return { fuse: 'coming', done: l.file?.have / l.file?.bytes, words: l.text };
    case 'ready':
      if (e?.state === 'failed' && e.failed) return { fuse: 'bad', words: L.failed, bad: true, why: e.failed, key: { text: K.load, what: 'load' } };
      if (now?.state === 'paused' && now.back?.id === l.id) return { fuse: 'here', words: L.downloaded, sub: L.back, key: { text: K.back, what: 'comeBack' } };
      return { fuse: 'here', words: L.downloaded, sub: l.used ? L.used(l.used) : null, twice: Object.keys(l.file?.copies ?? {})[0], key: { text: K.load, what: 'load' } };
    case 'part_missing': { const role = l.missing[0], title = role ? partTitle(l, role) : ''; return role && partDownload(l.family, role) ? { fuse: 'here', words: L.awaits(title) } : { fuse: 'bad', words: l.text, bad: true, key: role ? { text: K.part(title), what: 'part', role } : null }; }
    case 'incomplete': return { fuse: 'bad', words: l.text, bad: true, key: { text: K.resume, what: 'resume' } };
    case 'damaged': return { fuse: 'bad', words: l.text, bad: true, key: { text: K.repair, what: 'repair' } };
    default: return { fuse: 'gone', words: l.text, dim: true };
  }
}

// one word at the right of a model in the list: what one would look for first
export function wordOf(m) {
  const S = W.shelf, at = m.levels.map(l => ({ l, s: standing(l) })), first = what => at.find(({ l }) => l.state === what);
  const loading = at.find(({ l }) => l.engine?.state === 'loading'); if (loading) return { text: S.loading(percent(loading.s.done)) };
  if (store.engine?.change?.model?.family === m.id && !m.loaded) return { text: S.waits };
  if (at.some(({ s }) => s.why)) return { text: W.levels.failed, bad: true };
  const coming = items().filter(d => d.model?.family === m.id && d.state !== 'done'), on = coming.filter(d => ['running', 'checking'].includes(d.state));
  if (coming.length) { const sum = f => coming.reduce((a, d) => a + (f(d) ?? 0), 0); if (coming.some(d => d.state === 'failed')) return { text: S.coming(percent(sum(d => d.done) / sum(d => d.bytes))), bad: true }; if (on.length || !m.loaded) return { text: S.coming(percent(sum(d => d.done) / sum(d => d.bytes))) }; }
  if (m.loaded && !m.missing.length) return { text: S.loaded };
  const broken = first('part_missing') ?? first('damaged') ?? first('incomplete'); if (broken) return { text: broken.l.missing.length > 1 ? S.missing(broken.l.missing.length) : broken.l.text.split(':')[0], bad: true };
  if (first('copying')) return { text: S.copying };
  if (m.loaded) return { text: S.loaded };
  if (store.engine?.state === 'paused' && store.engine.back?.family === m.id) return { text: S.paused };
  if (m.needs) return { text: S.needs(m.needs) };
  const away = first('away') ?? first('no_answer') ?? first('no_right'); if (away && !first('ready')) return { text: away.l.text.split(/[.,]/)[0] };
  return m.fresh ? { text: S.fresh, fresh: true } : null;
}

// how long the bars are drawn: the longest level of a model, or the VRAM when it is not much longer. The line is where the weights no longer find room in VRAM
export function scale(levels) {
  const all = levels.map(l => l.fit).filter(Boolean), sum = f => (f.card ?? 0) + (f.second ?? 0) + (f.ram ?? 0) + (f.drive ?? 0); if (!all.length) return null;
  const longest = Math.max(...all.map(sum)), over = all.filter(f => (f.ram ?? 0) + (f.drive ?? 0) > 0), room = store.library?.room?.vram ?? (over.length ? Math.max(...over.map(f => (f.card ?? 0) + (f.second ?? 0))) : null);
  const line = room && room <= longest * 1.35 ? room : null, most = Math.max(longest, (line ?? 0) * 1.02);
  return { line: line && line / most, bar: f => ({ vram: ((f.card ?? 0) + (f.second ?? 0)) / most, ram: (f.ram ?? 0) / most, disk: (f.drive ?? 0) / most, line: line && line / most }) };
}

// the level that a model's main key speaks of: the one that was wanted and did not load, else the one used last, the recommended one, the largest that fits, the smallest
export function best(m) {
  const ready = m.levels.filter(l => l.state === 'ready'), used = ready.filter(l => l.used).sort((a, b) => b.used - a.used)[0];
  return ready.find(l => l.engine?.state === 'failed') ?? used ?? ready.find(l => l.recommended) ?? ready.find(fits) ?? ready.at(-1) ?? null;
}
export const fits = l => l.fit?.word === 'vram';
export const folders = () => byOrder(store.library?.folders).map(([path, f]) => ({ path, ...f }));
export const chosen = () => byOrder(store.library?.chosen).map(([path, f]) => ({ path, ...f }));
export const others = () => byOrder(store.library?.others).map(([path, f]) => ({ path, ...f }));
// one that has ended goes by itself: after a minute when nothing was wrong, and as soon as what it found is mended
const broken = path => Object.values(store.library?.models ?? {}).some(m => [...Object.values(m.levels ?? {}).map(l => l.file), ...Object.values(m.files ?? {})].some(f => f?.path === path && f.state !== 'here'));
export const jobs = () => byOrder(store.library?.jobs).map(([id, j]) => ({ id, ...j })).filter(j => j.state !== 'done' || (j.damaged ? broken(j.path) : now() - (j.ended ?? 0) < 60));
export const modelsFolder = () => folders().find(f => f.models) ?? null;
export const driveOf = path => /^[a-z]:/i.test(path ?? '') ? path.slice(0, 2).toUpperCase() : /^\\\\/.test(path ?? '') ? path.split('\\').slice(0, 4).join('\\') : '/';
export const folderPath = path => (path ?? '').replace(/[\\/][^\\/]*$/, '') || path;
// a level in an answer of the server: "qwen4-35b/BFuzed6.59", also where family and level come apart
export const idOf = l => l.model.includes('/') ? l.model : `${l.model}/${l.level}`;
export const fileName = path => (path ?? '').split(/[\\/]/).pop();
// a figure stays with its unit when a line breaks: "Incomplete:" / "12 MB of 40 MB"
export const together = t => t.replace(/(\d) (?=[KMGT]?B\b)/g, '$1\u00a0').replace(/ of (?=\d)/g, '\u00a0of\u00a0');
// what a level's fit says, with the last words kept together: "... rest in RAM: still fast"
export const fitWords = f => (f?.text ?? '').replace(/: (.+)$/, (_, end) => ': ' + end.replaceAll(' ', '\u00a0'));
// a path as it is shown: it breaks behind a separator, inside a name only when there is no other way
export { shown } from '../../parts/text.js';
