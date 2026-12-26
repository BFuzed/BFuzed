// Power: when the computer is kept awake, and whether it is so at this moment.
import { html } from '../../base/html.js';
import { store } from '../../base/store.js';
import { sign } from '../../parts/sign.js';
import { W } from './words.js';

export function after() {
  const a = store.server?.awake; if (!a) return null;
  return html`${a.possible === false && html`<p class="setting-note settings-note is-lock">${sign('info')}<span>${a.why_not}</span></p>`}${a.holding && html`<p class="setting-note settings-note is-fact"><span>${W.power.holding[a.why] ?? a.why}</span></p>`}<p class="settings-reset">${W.power.never}</p>`;
}
