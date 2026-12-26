// What can be done with models, levels and files. Every key and every line of a menu calls one of these; whoever asks a question first opens its sheet (sheets.js) only then.
import { post, get } from '../../base/api.js';
import { store, watch } from '../../base/store.js';
import { go } from '../../base/address.js';
import { state } from '../../base/known.js';
import { inStudio, showInFolder } from '../../base/studio.js';
import { act } from '../../parts/act.js';
import { ask, notice, sorry } from '../../parts/overlay.js';
import { copy } from '../../parts/key.js';
import { choosePath } from './picker.js';
import { folderPath, models, items } from './data.js';
import { W } from './words.js';

const sheets = () => import('./sheets.js');
const N = W.notice, S = W.sheet, AT_ONCE = 3;

// ---- the engine
export async function load(l) { if (await act('v1/load', { model: l.id, wait: false }) && state() === 'paused') notice(N.paused); }
export const unload = () => act('v1/unload', { wait: false });
export const stop = () => act('v1/load/stop', {});
// a change that waits for running requests: not after all, or at once; and what an end of the pause brings back
export const stay = () => act('v1/change/cancel', {});
export const changeNow = () => act('v1/change/now', {});
export const comeBack = () => act('v1/resume', {});
export const loadWith = async l => (await import('../../parts/chooser.js')).chooser(l.id);

// ---- downloads. The plan says whether there is something to know first; if not, it begins at once and can be taken back
export async function download(wanted, { title, always = false } = {}) {
  let plan; try { plan = await post('v1/downloads/plan', wanted); } catch (e) { sorry(e); return false; }
  if (always || plan.ask || plan.problems?.length) return (await sheets()).beforeDownload(wanted, plan, title);
  return begin(wanted, title ?? plan.model?.level ?? plan.files?.[0]?.title, plan.to_fetch);
}
export async function begin(wanted, title, bytes) {
  const a = await act('v1/downloads/add', wanted), id = a?.id ?? wanted.model; if (!a) return false;
  const turn = a.state === 'queued' && items().filter(d => ['running', 'checking'].includes(d.state)).length >= AT_ONCE;       // a moment is not a queue: it stands in one only when so many are running
  notice(turn ? S.queued(title) : S.started(title, bytes), { id: 'download ' + id, key: S.undo, do: async () => { if (await act('v1/downloads/discard', { id })) notice(S.discarded(title), { id: 'download ' + id }); } });
  return true;
}
export const getLevel = l => download({ model: l.id }, { title: l.name, always: l.fit?.word === 'too_large' });       // one that does not run here is not fetched without a word
export const getPart = (family, f) => download({ model: family, role: f.role }, { title: f.title });
export const repair = l => download({ model: l.id, repair: true }, { title: l.name });
export const resumeFile = l => download({ model: l.id, repair: true }, { title: l.name });
export const newer = l => download({ model: l.id, newer: true }, { title: l.name, always: true });
// a file that a check has found damaged: whose it is tells its path
export function repairFile(path) { for (const m of models()) { const l = m.levels.find(l => l.file?.path === path), f = m.files.find(f => f.path === path); if (l) return repair(l); if (f) return download({ model: m.id, role: f.role, repair: true }, { title: f.title }); } }
// looks at once, too: what has come out since the last look is offered there
export const update = () => { post('v1/update/look').catch(() => {}); go('settings', 'about'); };

export const pause = d => act('v1/downloads/pause', d ? { id: d.id } : {});
export const resume = d => act('v1/downloads/resume', d ? { id: d.id } : {});
export const first = d => act('v1/downloads/first', { id: d.id });
export const setLimit = limit => act('v1/downloads/limit', { limit });
export const put_away = d => act('v1/downloads/discard', { id: d.id }, { quiet: true });
export async function discard(d) {
  const title = d.model?.level ?? d.files?.[0]?.title ?? d.title;
  if (d.done > 5e7) { const q = S.discard(title, d.done); if (!await ask({ title: q.title, text: q.text, keys: [{ text: q.yes, danger: true, value: true }, { text: q.no, value: null }] })) return; }
  if (await act('v1/downloads/discard', { id: d.id })) notice(S.discarded(title), { id: 'download ' + d.id });
}

// ---- files and where they lie
export async function chooseFile(m, role, l = null) {
  const path = await choosePath({ want: 'file', role, model: m, level: l, start: l?.file?.path ? folderPath(l.file.path) : null, take: path => post('v1/library/choose', { model: l?.id ?? m.id, role, path }) });
  if (path) notice(N.used);
}
export const usePath = (model, role, path) => act('v1/library/choose', { model, role, path }, { done: N.used });
export const automatic = (model, role) => act('v1/library/auto', { model, role }, { done: N.auto });
// off the list, the file stays. "Undo" puts it back the way it was: chosen by hand, or found in its folder
export async function forget(path) {
  const c = store.library?.chosen?.[path], again = c ? ['v1/library/choose', { model: c.level ? `${c.model}/${c.level}` : c.model, role: c.role, path }] : ['v1/library/add', { path: folderPath(path) }];
  if (await act('v1/library/forget', { path })) notice(W.delete.removed(folderPath(path)), { key: S.undo, do: () => act(...again) });
}
export function show(path) { if (inStudio) showInFolder(path); else act('v1/library/show', { path }); }
export const canShow = () => inStudio || !!store.server?.local;
export async function copyPath(path) { if (await copy(path)) notice(N.path, { id: 'copied' }); }
export async function copyName(name) { if (await copy(name)) notice(N.name, { id: 'copied' }); }
export async function copyCommand(l) { try { const { text } = await get('v1/downloads/command?model=' + encodeURIComponent(l.id)); if (await copy(text)) notice(N.copied, { id: 'copied' }); } catch (e) { sorry(e); } }
export const mayLoad = (l, on) => act('v1/library/requests', { id: l.id, on });
// a name of the user's own for a level; what is wrong with it stands in the answer, for the field
export const setNick = (l, nick) => post('v1/library/level', { level: l.id, nick });
export const nameIt = async l => (await sheets()).nameSheet(l);
// a check stands in the tray, above everything: whoever began it further down hears how it has ended. Damage is said by the row itself
export async function verify(what, title) {
  const a = await act('v1/library/verify', what), id = a?.jobs?.[0] ?? a?.id, note = { id: 'verify ' + title }; if (!a) return;
  notice(W.verify.started(title), note); if (!id) return;
  let seen = false;
  const stop = watch(['library'], () => {
    const j = store.library?.jobs?.[id]; if (j ? !['done', 'failed'].includes(j.state) : !seen) { seen ||= !!j; return; }
    stop(); if (j?.state === 'done' && !j.damaged) notice(W.verify.right(title), note);
  });
  setTimeout(() => { if (!seen) stop(); }, 10000);
}
export const endJob = j => act('v1/library/jobs/cancel', { id: j.id }, { quiet: true });

// the folders answer at once, the catalog comes over the network a moment later: one sentence for both
const known = () => Object.entries(store.catalog?.models ?? {}).flatMap(([family, m]) => Object.keys(m.levels ?? {}).map(level => ({ id: family + '/' + level, family, model: m.title, name: m.title + ' ' + level })));
export async function refresh() {
  const looked = store.catalog?.looked, had = new Set(known().map(l => l.id)), models = new Set(known().map(l => l.family)), a = await act('v1/library/refresh', {}); if (!a) return;
  for (let i = 0; i < 50 && store.catalog?.looked === looked; i++) await new Promise(r => setTimeout(r, 100));
  const fresh = [...new Set(known().filter(l => !had.has(l.id)).map(l => models.has(l.family) ? l.name : l.model))];
  notice([a.text !== W.shelf.same && a.text, fresh.length > 0 && W.shelf.came(fresh)].filter(Boolean).join(' ') || W.shelf.same, { id: 'refresh' });
}
export const remove = async what => (await sheets()).deleteSheet(what);
export const move = async (what, title) => (await sheets()).moveSheet(what, title);
export const showFolders = async () => (await sheets()).foldersSheet();
export const showOthers = async () => (await sheets()).othersSheet();
export const addFromDisk = async () => (await import('./disk.js')).addFromDisk();
export const addFolder = async () => (await import('./disk.js')).addFolder();
