// The one remote control: the same entries in the same order as in the tray and on the mini window. On top what, how fast, why; then what can be done in this state.
import { html } from '../base/html.js';
import { store, watch } from '../base/store.js';
import { state, word, shortName, speeds, freeVram, cards, manages } from '../base/known.js';
import { speed, memory, memoryOf, about, when, none } from '../base/format.js';
import { address } from '../base/address.js';
import { stay } from '../base/words.js';
import { menu, notice } from './overlay.js';
import { act } from './act.js';

const W = {
  load: 'Load', again: 'Load again', another: 'Load another model', change: 'Change model', unload: 'Unload', stop: 'Stop loading', keep: 'Keep loaded this time', preset: 'Preset', pause: 'Pause', resume: 'Resume', empty: 'Resume and stay unloaded', error: 'Show the error', download: 'Download a model',
  now: 'Change now', all: 'All models', hour: 'For 1 hour', three: 'For 3 hours', until: 'Until I resume', refused: 'Requests are refused meanwhile.', frees: b => `Frees ${memory(b)}.`, again2: 'The next request loads it again.', never: 'Never for this game',
  unloaded: b => 'Unloaded.' + (b ? ` ${memory(b)} of VRAM are free.` : ''), paused: 'Paused until you resume.', pausedTill: t => `Paused until ${when(t)}.`, stays: 'Stays loaded until you unload it.',
};

// "Frees 27.6 GB. Requests are refused meanwhile."
export function unloadNote(what) {
  const v = store.engine?.loaded?.vram;
  return [v && W.frees(v), what === 'pause' ? W.refused : store.engine?.next?.kind === 'hand' ? null : W.again2].filter(Boolean).join(' ');
}
// On the Dashboard the engine itself shows what happened. Everywhere else a word says it, once it is so
function tellWhen(reached, text) {
  if (location.hash === '' || location.hash.startsWith('#dashboard')) return;
  const late = setTimeout(() => stop(), 40000), stop = watch(['engine'], () => { if (state() !== reached) return; clearTimeout(late); stop(); notice(text(), { id: 'engine' }); });
}
export async function unload() { if (!await act('v1/unload', { wait: false })) return false; tellWhen('unloaded', () => W.unloaded(store.engine.free_vram)); return true; }
async function pause(body) { if (!await act('v1/pause', { by: 'you', ...body })) return false; tellWhen('paused', () => { const until = store.engine.holds?.you?.until; return until ? W.pausedTill(until) : W.paused; }); return true; }
export const keepLoaded = () => act('v1/keep', { on: true }, { done: location.hash === '' || location.hash.startsWith('#dashboard') ? null : W.stays });
// the game that is running now is left alone from now on, and BFuzed comes back at once
async function neverFor(name) { const path = Object.entries(store.studio?.programs ?? {}).find(([, p]) => p.name === name)?.[0]; if (await act('v1/settings', { set: { programs: { [path ?? name]: 'nothing' } } })) act('v1/resume', {}); }
export const pauseItems = () => [{ text: W.hour, do: () => pause({ for: 3600 }) }, { text: W.three, do: () => pause({ for: 10800 }) }, { text: W.until, do: () => pause({}) }];

// the downloaded and complete levels, last used first, a tick at the loaded one
export function modelItems() {
  const all = Object.entries(store.glance?.models ?? {}).sort((a, b) => a[1].order - b[1].order);
  return [...all.map(([id, m]) => ({ text: m.name + ' ' + m.number, hint: m.loaded || !m.seconds ? null : 'about ' + about(m.seconds), tick: !!m.loaded, do: () => m.loaded || act('v1/load', { model: id, wait: false }) })), all.length > 0 && '-', { text: W.all, do: () => { location.hash = '#models'; } }];
}
export const presetItems = () => (store.glance?.presets ?? []).map(name => ({ text: name, tick: name === store.glance.preset && !store.glance.modified, do: async () => (await import('../places/settings/preset_menu.js')).applyPreset(name) }));
const presetName = () => { const g = store.glance; return g?.preset ? g.preset + (g.modified ? ', modified' : '') : null; };

export function headOf(s = state()) {
  const e = store.engine, v = speeds(), c = cards().find(c => c.role === 'main') ?? cards()[0], free = freeVram(), up = s === 'ready' || s === 'working';
  const figure = s === 'working' ? (v.output ? speed(v.output) + ' tokens/s' : v.prefill ? speed(v.prefill) + ' tokens/s prefill' : '') : s === 'loading' && e.loading?.percent != null ? e.loading.percent + ' %' : '';
  return html`<b>${e?.model ? shortName(e.model) : word('none')}</b><span>${word(s)}${figure && ', ' + figure}${up && c ? '  ·  ' + memoryOf(c.used, c.total) : !up && !none(free) && s !== 'loading' ? '  ·  ' + memory(free) + ' VRAM free' : ''}</span>${(e?.why || e?.then) && html`<p>${[e.why, e.then].filter(Boolean).join(' ')}</p>`}`;
}

export function remoteItems(s = state()) {
  const e = store.engine, can = what => e?.can?.includes(what), models = text => ({ text, more: modelItems }), preset = presetName(), presets = preset && { text: W.preset + ': ' + preset, more: presetItems }, hold = { text: W.pause, note: unloadNote('pause'), more: pauseItems };
  if (!manages() || s === 'lost') return [];
  if (e.change) return [{ text: W.now, main: true, do: () => act('v1/change/now', {}) }, { text: stay(e.change.to, e.model?.name), do: () => act('v1/change/cancel', {}) }];
  switch (s) {
    case 'ready': case 'working': return [{ text: W.unload, note: unloadNote(), do: unload }, can('keep') && { text: W.keep, do: keepLoaded }, models(W.change), presets, hold];
    case 'unloaded': return [{ text: W.load, main: true, hint: e.usual_seconds ? about(e.usual_seconds) : null, do: () => act('v1/load', { wait: false }) }, models(W.another), presets, { ...hold, note: W.refused }];
    case 'loading': return [{ text: W.stop, do: () => act('v1/load/stop', {}) }, presets];
    case 'paused': return [{ text: W.resume, main: true, do: () => act('v1/resume', {}) }, { text: W.empty, do: () => act('v1/resume', { load: false }) }, e.holds?.game && { text: W.never, do: () => neverFor(e.holds.game.name) }, models(W.change)];
    case 'failed': return [{ text: W.again, main: true, do: () => act('v1/load', { wait: false }) }, e.failed?.file && { text: W.error, do: () => { location.hash = address('activity', 'errors', e.failed.file); } }, models(W.change)];
    case 'none': return [{ text: W.download, main: true, do: () => { location.hash = '#models'; } }];
    default: return [];
  }
}
export const remote = at => menu(at, () => ({ head: headOf(), items: remoteItems() }), { topics: ['engine', 'work', 'glance', 'memory', ...(state() === 'paused' ? ['studio'] : [])], align: 'end', label: 'Engine' });
