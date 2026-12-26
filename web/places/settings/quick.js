// The quick settings under the engine: the preset, and what the person has pinned. The same fields as in Settings, small.
import './style.js';
import { html, each } from '../../base/html.js';
import { sign } from '../../parts/sign.js';
import { menu } from '../../parts/overlay.js';
import { field } from '../../parts/field.js';
import { change, locked, hasAuto, main } from './data.js';
import { control, kindOf } from './fields.js';
import { presetName, presetItems } from './preset_menu.js';
import { W } from './words.js';

const same = (a, b) => String(a ?? '') === String(b ?? '');
function small(id, i) {
  const off = locked(i), set = v => change({ [id]: v });
  if (i.choices && i.kind !== 'steps') return html`<button type="button" class="key pick-key small" aria-haspopup="menu" aria-expanded="false" disabled=${off} aria-label=${`${i.title}: ${i.text ?? i.auto?.text}`} onclick=${e => menu(e.currentTarget, () => [{ text: W.row.autoIs(i.auto?.text), tick: i.value == null, do: () => set(null) }, ...i.choices.map(c => ({ text: c.title, note: c.text, figure: c.figure, off: c.off, tick: i.value != null && same(c.value, i.value), do: () => set(c.value) }))], { label: i.title, align: 'end' })}><span>${i.text ?? i.auto?.text}</span>${sign('down')}</button>`;
  if (i.kind === 'number') return field({ kind: 'number', value: i.value, min: i.min, max: i.max, step: i.step, empty: i.auto?.text, label: i.title, off, set });
  if (i.kind === 'steps' || i.kind === 'size') return field({ kind: kindOf(i), value: i.value, empty: i.auto?.text, label: i.title, off, set });
  return control(id, i, { off, id: 'quick-' + id });
}
export function quick() {
  const s = main(); if (!s) return null;
  const pins = (s.pins ?? []).filter(k => s.items[k]).slice(0, 4);
  return html`<div class="quick"><label class="quick-field"><span>${W.preset}</span><button type="button" class="key pick-key small" aria-haspopup="menu" aria-expanded="false" onclick=${e => menu(e.currentTarget, () => presetItems(s.family), { label: W.preset, topics: ['settings'], align: 'end' })}><span>${presetName(s)}</span>${sign('down')}</button></label>
    ${each(pins, k => k, (k, n) => html`<label class="quick-field ${n > 0 && 'is-second'}"><a href=${'#settings/' + k} data-tip=${hasAuto(s.items[k]) ? W.row.autoIs(s.items[k].auto?.text) : null}>${s.items[k].title}</a>${small(k, s.items[k])}</label>`)}</div>`;
}
