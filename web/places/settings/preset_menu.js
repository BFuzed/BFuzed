// Presets as a menu, for the head of Settings, the Dashboard, the remote control and the chooser; saving one under a name.
import { html } from '../../base/html.js';
import { store } from '../../base/store.js';
import { Refused } from '../../base/api.js';
import { sheet, notice, sorry } from '../../parts/overlay.js';
import { tick } from '../../parts/field.js';
import { sign } from '../../parts/sign.js';
import { preset, undo, rowsOf, isCustom, byOrder } from './data.js';
import { W, inner } from './words.js';

const P = W.presets;
export const presetName = b => b.modified ? P.modified(b.preset ?? P.auto) : b.preset ?? P.auto;
export const presetsOf = () => Object.entries(store.settings?.presets ?? {}).sort(byOrder);

// what an applied preset did: in use, what waits for a reload, and what this model does not know
export function afterPreset(name, a, text) {
  notice([text ?? P.inUse(name, a.reload?.length), a.left_out?.length ? P.leftOut(name, a.left_out) : null].filter(Boolean).join(' '), { key: W.undo, do: () => undo(a.undo), id: 'preset', seconds: a.left_out?.length ? 14 : 8 });
}
export async function applyPreset(name, model) { try { afterPreset(name, await preset('apply', { name, ...(model && { model }) })); return true; } catch (e) { sorry(e); return false; } }

// for parts/overlay.js menu(): Auto, then the person's own, a tick on the one in use
export function presetItems(family) {
  const f = store.settings?.families?.[family ?? store.settings.family], now = f?.preset ?? P.auto, item = (name, holds) => ({ text: name === now && f?.modified ? P.modified(name) : name, note: holds, tick: name === now, do: () => name === now && !f?.modified ? null : applyPreset(name, family) });
  return [item(P.auto, P.autoHolds), ...presetsOf().map(([name, p]) => item(name, p.holds)), '-', { text: P.all, do: () => { location.hash = '#settings/presets'; } }];
}

// ---------------------------------------------------------------- Save as new: a name, and by ticks what goes in
const PARTS = { generation: ['generation'], context: ['context', 'speed', 'vision', 'lora'], memory: ['memory'] };
const holds = part => PARTS[part].flatMap(s => rowsOf(s)).filter(([, i]) => isCustom(i)).map(([, i], n) => i.kind === 'long' ? `${n ? 'a' : 'A'} ${inner(i.title)}` : `${n ? inner(i.title) : i.title} ${i.text}`).join(', ');
export async function saveSheet() {
  let name = '', wrong = null, exists = false; const on = { generation: true, context: true, memory: false };
  const save = async (s, replace = false) => {
    const n = name.trim(); if (!n) { s.node.querySelector('input').focus(); return; }
    try { await preset('save', { name: n, with: Object.keys(on).filter(k => on[k]), replace }); s.close(n); notice(P.saved(n), { id: 'preset' }); }
    catch (e) { if (!(e instanceof Refused)) { sorry(e); return; } exists = e.code === 'exists'; wrong = exists ? P.exists(n) : e.message; s.redraw(); }
  };
  const s = sheet({
    title: P.sheet, view: s => html`<form class="settings-save-preset" onsubmit=${e => { e.preventDefault(); save(s); }}><input class="field" name="name" aria-label=${P.name} placeholder=${P.hint} maxlength="60" autocomplete="off" autofocus aria-invalid=${wrong ? 'true' : null} oninput=${e => { name = e.currentTarget.value; if (wrong) { wrong = null; exists = false; s.redraw(); } }}>
      ${wrong && html`<p class="setting-note settings-note is-bad" role="alert">${sign('error')}<span>${wrong}</span></p>`}</form>
      ${Object.keys(PARTS).map(p => html`<div class="settings-save-part">${tick(P.parts[p], on[p], v => { on[p] = v; s.redraw(); })}<small>${holds(p) || P.empty}${p === 'memory' && html`<br>${P.memory}`}</small></div>`)}<p class="quiet-words">${P.never}</p>`,
    keys: s => [exists ? { text: P.replace, main: true, do: () => save(s, true) } : { text: P.go, main: true, do: () => save(s) }, { text: P.cancel, value: null }],
  });
  return s.done;
}
