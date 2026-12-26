// Keyboard: the keys of the program in one list, and the one shortcut that works from everywhere (it is set under Games and shortcut).
import { html } from '../../base/html.js';
import { store } from '../../base/store.js';
import { link } from '../../parts/key.js';
import { row } from './data.js';
import { W } from './words.js';

const K = W.keyboard, caps = (...keys) => keys.map(k => html`<kbd>${k}</kbd>`), line = (words, keys) => html`<div><span>${words}</span><span>${keys}</span></div>`;
export const whole = ['keyboard'];
export function after() {
  const s = row('shortcut');
  return html`<h2 class="settings-part">${K.here}</h2><div class="settings-key-list">${line(K.find, html`${caps('Ctrl K')} or ${caps('/')}`)}${line(K.places, html`${caps('Alt 1')} to ${caps('Alt 5')}`)}${line(K.chooser, caps('Alt M'))}${line(K.close, caps('Esc'))}${line(K.fields, K.arrow)}</div>
    ${store.server?.edition === 'studio' && s && html`<h2 class="settings-part">${K.everywhere}</h2><div class="settings-key-list">${line(K.pause, html`${s.value ? caps(...s.value.split('+')) : K.none} ${link(s.value ? W.studio.change : K.set, '#settings/shortcut')}`)}</div>`}`;
}
