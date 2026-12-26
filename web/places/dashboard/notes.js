// What is wrong, what waits, what is new: at most three, the rest behind "2 more". The words and the keys come from the server, so the tray says the same.
import { html, each } from '../../base/html.js';
import { store } from '../../base/store.js';
import { redraw } from '../../base/shell.js';
import { post } from '../../base/api.js';
import { sign } from '../../parts/sign.js';
import { way } from '../../parts/way.js';
import { sendError } from '../../parts/reports.js';
import { sorry } from '../../parts/overlay.js';
import { W } from './words.js';

const RANK = { broken: 'error', harm: 'warning', slow: 'info', waits: 'clock', news: 'info' }, CLASS = { slow: 'is-plain', waits: 'is-wait' };
let all = false;

export function notes() {
  const list = Object.entries(store.notes ?? {}).sort((a, b) => (Object.keys(RANK).indexOf(a[1].rank) - Object.keys(RANK).indexOf(b[1].rank)) || (a[1].order - b[1].order));
  if (!list.length) return null;
  const shown = all ? list : list.slice(0, 3), rest = list.length - shown.length;
  return html`<div class="notes" role="region" aria-label="Notes">${each(shown, ([id]) => id, ([id, n]) => html`<div class="note ${CLASS[n.rank] ?? 'is-' + n.rank}">${sign(RANK[n.rank] ?? 'info')}<p>${n.text}</p>
    ${(n.keys?.length > 0 || n.error) && html`<div class="keys">${n.keys?.map(k => way(k))}${n.error && sendError(n.error, { quiet: true })}</div>`}${n.can_hide && html`<button type="button" class="note-x" aria-label=${W.notes.hide} onclick=${() => post('v1/notes/hide', { id }).catch(sorry)}>${sign('close')}</button>`}</div>`)}
    ${(rest > 0 || (all && list.length > 3)) && html`<button type="button" class="link more-notes" onclick=${() => { all = !all; redraw(); }}>${all ? W.notes.less : W.notes.more(rest)}</button>`}</div>`;
}
