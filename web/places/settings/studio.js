// The three subjects of BFuzed Studio: start and tray, games and the shortcut, the mini window. Plain rows, and what Windows or Studio itself says about them.
import { html } from '../../base/html.js';
import { store } from '../../base/store.js';
import { inStudio, tell } from '../../base/studio.js';
import { key } from '../../parts/key.js';
import { sign } from '../../parts/sign.js';
import { row, nowOf } from './data.js';
import { W } from './words.js';

const S = W.studio;
// what happens at the start with Windows means nothing while BFuzed does not start with it
export const hides = id => id === 'start' && row('autostart') && !nowOf(row('autostart')) ? ['autostart-show', 'autostart-load'] : [];
export function before(id) {
  const s = store.studio;
  return html`${s && s.running === false && html`<p class="setting-note settings-note is-lock">${sign('info')}<span>${S.kept}</span></p>`}
    ${id === 'start' && s?.autostart?.state === 'blocked' && html`<p class="setting-note settings-note is-bad">${sign('error')}<span>${s.autostart.text}</span>${inStudio && html`<span class="keys">${key(S.startup, () => tell('startup'), { small: true })}</span>`}</p>`}`;
}
