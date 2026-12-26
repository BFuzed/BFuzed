// What the pictures of the server mean, asked in one place: every part of the page that says how the engine stands asks here, so all of them say the same.

import { store, changed } from './store.js';
import { post } from './api.js';
import { STATE } from './words.js';

// none | unloaded | loading | ready | working | unloading | paused | failed | updating | lost
export function state() {
  if (store.link?.state === 'lost' || store.link?.state === 'closed') return 'lost';
  const e = store.engine;
  return steady(!e ? 'lost' : e.state === 'ready' && running() ? 'working' : e.state);
}
// A short pause between two requests is no rest: whoever calls a tool asks again within a moment. So long it goes on as "working", and nothing jumps to and fro
const PAUSE = 1500; let ran = -PAUSE, rests = 0;
export function steady(s) {
  const t = performance.now(), left = ran + PAUSE - t;
  if (s === 'working') ran = t; else if (s !== 'ready') ran = -PAUSE; else if (left > 0) { rests ||= setTimeout(() => { rests = 0; changed('engine'); changed('glance'); }, left + 20); return 'working'; }
  return s;
}
export const word = (s = state()) => STATE[s] ?? s;

const size = o => o ? Object.keys(o).length : 0;
export const running = () => store.work ? size(store.work.running) : store.engine?.running ?? 0;
export const queued = () => store.work ? size(store.work.queued) : store.engine?.queued ?? 0;

// the last requests that the model has worked on, the newest first; one that was refused is none of them
export const worked = () => Object.values(store.recent?.requests ?? {}).filter(r => r.end !== 'refused').sort((a, b) => b.order - a.order);

// tokens a second. output, prefill: of this moment (null: nothing of the kind runs); last_output, last_prefill: of the last request
export const speeds = () => store.work?.speed ?? {};

// "Qwen 4 35B 6.59": the short name everywhere; "BFuzed6.59" stands where only the level is meant
export const shortName = m => m ? m.name + ' ' + m.number : '';
export const isUp = (s = state()) => s === 'ready' || s === 'working';

// may this device change something, or only look and use the API?
export const manages = () => store.server?.may === 'manage';
// what the interface remembers for the person: the theme, folded parts, the last client in the recipes. The server keeps it, because the address of the page changes with the port
export const kept = (key, otherwise = null) => store.page?.[key] ?? otherwise;
export const keep = set => { store.page = { ...store.page, ...set }; changed('page'); post('v1/page', { set }).catch(() => {}); };

// all levels of all models in the order of the list: [{ id, family, name, model, level }]. The catalogue knows them (title, closeness, speed ...), the library says what of them
// is here (state, files, fit); model and level hold both
const byOrder = (a, b) => (a[1].order ?? 99) - (b[1].order ?? 99), both = (a, b) => Object.entries(Object.fromEntries([...Object.keys(a ?? {}), ...Object.keys(b ?? {})].map(k => [k, { ...a?.[k], ...b?.[k] }]))).sort(byOrder);
export function levels() {
  const known = store.catalog?.models ?? {}, here = store.library?.models ?? {}, out = [];
  for (const [family, model] of both(known, here)) for (const [name, level] of both(known[family]?.levels, here[family]?.levels)) out.push({ id: family + '/' + name, family, name, model, level });
  return out;
}
// tokens a second of a level on this computer: measured here, else our own figure for this GPU; null where nobody has measured
export const speedOf = l => l.level.speed?.value ? l.level.speed : null;
export const levelOf = id => levels().find(l => l.id === id) ?? null;

// the cards the engine uses, the main one first
export const cards = () => Object.entries(store.memory?.cards ?? {}).map(([index, c]) => ({ index, ...c })).sort((a, b) => a.order - b.order);
export const freeVram = () => { const c = cards().filter(c => c.role !== 'unused'); return c.length ? c.reduce((a, c) => a + (c.free ?? 0), 0) : store.engine?.free_vram ?? null; };
