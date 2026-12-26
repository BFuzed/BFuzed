// The settings of now as a command, for a terminal, a script or a question in a forum. Keys and tokens are left out by the server.
import { html } from '../../base/html.js';
import { store } from '../../base/store.js';
import { get } from '../../base/api.js';
import { redraw } from '../../base/shell.js';
import { kept, keep } from '../../base/known.js';
import { segments } from '../../parts/field.js';
import { code } from '../../parts/text.js';
import { topic } from './data.js';
import { W } from './words.js';

const C = W.command; let text = null, of = '', wrong = null;
export const whole = ['command'];
export function after() {
  const shell = kept('command-shell') ?? (/windows/i.test(store.server?.system ?? '') ? 'powershell' : 'sh'), all = kept('command-all') ? 1 : 0, b = store[topic()], ask = JSON.stringify([shell, all, b?.family, Object.values(b?.items ?? {}).map(i => i.value)]);
  if (of !== ask) { of = ask; get(`v1/command?shell=${shell}&all=${all}&model=${encodeURIComponent(b?.family ?? '')}`).then(a => { if (of === ask) { text = a.text; wrong = null; redraw(); } }, e => { if (of === ask) { wrong = e.message; redraw(); } }); }
  return html`<div class="settings-command"><div class="settings-command-keys">${segments(Object.entries(C.what).map(([v, t]) => ({ value: +v, text: t })), all, v => { keep({ 'command-all': !!v || null }); redraw(); }, { label: C.say })}${segments(Object.entries(C.shells).map(([value, t]) => ({ value, text: t })), shell, v => { keep({ 'command-shell': v }); redraw(); }, { label: 'Shell' })}</div>
    ${wrong ? html`<p class="setting-note settings-note is-bad"><span>${wrong}</span></p>` : text !== null && code(text, { label: C.label })}<p class="settings-reset">${C.never}</p></div>`;
}
