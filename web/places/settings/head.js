// Above the rows of a model: whose settings these are, with which preset, and what differs from it.
import { html } from '../../base/html.js';
import { store } from '../../base/store.js';
import { manages } from '../../base/known.js';
import { here, address } from '../../base/address.js';
import { sign } from '../../parts/sign.js';
import { key } from '../../parts/key.js';
import { menu, sorry } from '../../parts/overlay.js';
import { book, preset, byOrder } from './data.js';
import { presetName, presetItems, saveSheet, afterPreset } from './preset_menu.js';
import { W } from './words.js';

export function modelHead() {
  const b = book(), families = Object.entries(b.families ?? {}).sort(byOrder), P = W.presets, name = b.preset ?? P.auto, off = !manages();
  const other = f => { const at = here(); location.hash = address('settings', ...at.rest, { ...at.query, model: f === store.settings.family ? null : f }); };
  return html`<div class="settings-model-head">
    ${families.length > 1 ? html`<label class="settings-head-field"><span>${W.of}</span><button type="button" class="key pick-key" aria-haspopup="menu" aria-expanded="false" onclick=${e => menu(e.currentTarget, () => families.map(([f, x]) => ({ text: x.name, note: presetName(x), tick: f === b.family, do: () => other(f) })), { label: W.of })}><span>${b.name}</span>${sign('down')}</button></label>`
      : html`<p class="settings-head-field"><span>${W.of}</span><b>${b.name}</b></p>`}
    <label class="settings-head-field"><span>${W.preset}</span><button type="button" class="key pick-key" aria-haspopup="menu" aria-expanded="false" disabled=${off} onclick=${e => menu(e.currentTarget, () => presetItems(b.family), { label: W.preset, topics: ['settings'] })}><span>${presetName(b)}</span>${sign('down')}</button></label>
    ${!b.active && html`<p class="settings-head-later">${W.later}</p>`}
    ${b.modified && !off && html`<div class="keys">${name !== P.auto && key(P.save(name), async () => { try { await preset('save', { name, replace: true, with: ['generation', 'context'] }); } catch (e) { sorry(e); } }, { small: true })}
      ${key(P.saveNew, saveSheet, { small: true })}${key(P.revert, async () => { try { afterPreset(name, await preset('revert'), P.reverted(name)); } catch (e) { sorry(e); } }, { small: true, quiet: true })}</div>`}</div>`;
}
