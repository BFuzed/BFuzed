// Loading and unloading: four rules, and above them what they mean together, as one sentence that changes with every choice. The same rows open as a sheet from the reason line.
import { html, each } from '../../base/html.js';
import { store } from '../../base/store.js';
import { levelOf } from '../../base/known.js';
import { sheet, closeMenu } from '../../parts/overlay.js';
import { link } from '../../parts/key.js';
import { row, rowsOf, nowOf, alsoDraw, main } from './data.js';
import { settingRow } from './row.js';
import { W } from './words.js';

const L = W.loading, val = key => { const i = row(key); return i ? nowOf(i) : null; };
const nameOf = id => { const [level] = String(id).split(':'), l = levelOf(level); return l ? `${l.model.title} ${l.name}` : row('load-at-start')?.text ?? level; };
const lasts = s => s < 3600 ? `${+(s / 60).toFixed(1)} min` : s === 3600 ? '1 hour' : `${+(s / 3600).toFixed(1)} hours`;

// "Nothing is loaded when BFuzed starts. The first request loads a model. It is unloaded after 1 hour without requests."
export function sentence() {
  const start = val('load-at-start') ?? 'nothing', none = start === 'nothing', ask = val('load-on-request') !== false, after = +(val('unload-after') ?? 3600), out = [];
  out.push(none ? L.start.nothing : start === 'last' ? L.start.last : L.start.this(nameOf(start)));
  if (none) out.push(ask ? L.first : L.hand);
  out.push(after === 0 ? L.keep : after <= 10 ? L.each : L.idle(lasts(after)));
  if (after !== 0) { if (!ask) out.push(L.refused); else if (!none) out.push(L.next); }
  return out.join(' ');
}
const say = () => html`<p class="sheet-say settings-rule-say" role="status">${sentence()}</p>`;

export const before = () => say();
export const after = () => html`<p class="settings-reset">${L.tick} ${link(L.models, '#models')}</p>`;

// the game's rule belongs to Studio's subject and is shown here as well: it answers the same question
const game = plain => store.server?.edition === 'studio' && row('on-game') ? settingRow('on-game', { plain, after: link(L.games, '#settings/games') }) : null;
export const extra = () => game(false);

export function rules() {
  closeMenu(); let stop = () => {};
  const s = sheet({ title: 'Loading and unloading', size: 'settings-sheet', topics: ['settings', 'library'], side: L.ends, keys: [{ text: L.close, value: null }],
    view: () => html`${say()}<div class="settings-body">${each(rowsOf('loading', main()?.items).filter(([, i]) => i.depth === 'front'), ([k]) => k, ([k]) => settingRow(k, { plain: true }))}${game(true)}</div>` });
  stop = alsoDraw(s.redraw); s.done.then(() => { stop(); if (location.hash.startsWith('#settings/loading') && !document.querySelector('.settings-page')) history.back(); });
  return s;
}
