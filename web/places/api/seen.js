// Has it arrived? Who has asked in the last hour, and who was refused and why, with the key that solves it: this is where most people get stuck.
import { html, each } from '../../base/html.js';
import { store, now } from '../../base/store.js';
import { redraw } from '../../base/shell.js';
import { address } from '../../base/address.js';
import { clock, when, count, int } from '../../base/format.js';
import { link } from '../../parts/key.js';
import { sign } from '../../parts/sign.js';
import { way } from '../../parts/way.js';
import { SEEN as W } from './words.js';

let all = false, later = 0;
// what was only so for a while is over as soon as the same client has been answered; what lies in its requests (too long, a wrong value) stays for the hour
const PASSING = new Set(['not_loaded', 'paused', 'queue_full', 'too_many_tries']);
const refusals = c => Object.entries(c.refused ?? {}).filter(([why, r]) => !(PASSING.has(why) && (c.last ?? 0) > r.last)).sort((a, b) => b[1].last - a[1].last);
const newest = c => Math.max(c.last ?? 0, ...Object.values(c.refused ?? {}).map(r => r.last));

export function seen() {
  const list = Object.entries(store.clients?.seen ?? {}).sort((a, b) => newest(b[1]) - newest(a[1])), shown = all ? list : list.slice(0, 6), t = now();
  // "just now" holds for a minute; then the line is written once more, with the time
  const young = list.map(([, c]) => 60 - (t - newest(c))).filter(s => s > 0); clearTimeout(later); if (young.length) later = setTimeout(() => redraw(), 1000 * Math.min(...young) + 200);
  if (!list.length) return html`<p class="seen-nobody">${W.nobody}</p>`;
  return html`<div class="rows">${each(shown, ([id]) => id, ([id, c]) => {
    const name = c.name || (id.match(/^[\d.:a-f]+$/) && c.device ? c.device : id) || W.nameless, last = newest(c), fresh = t - last < 60, device = c.device && c.device !== name ? c.device : c.device || /^https?:/.test(id) ? '' : W.here;
    return html`<div class="seen-row"><b>${name}</b><span class="seen-device">${device}</span><span class=${'seen-last ' + (fresh ? 'is-now' : '')}>${fresh ? W.now : when(last)}</span><span class="seen-count">${c.requests > 0 && link(count(c.requests, ...W.requests), address('activity', 'requests', { client: c.name || id || '-' }))}</span>
      ${refusals(c).map(([, r]) => html`<div class="seen-refused">${sign('error')}<p><b>${W.refused}</b> ${/[.!?]$/.test(r.text) ? r.text : r.text + '.'}${r.count > 1 && !new RegExp(`\\b${r.count}\\b`).test(r.text) && html` <span class="is-quiet">${W.times(int(r.count), r.first ? clock(r.first) : null)}</span>`}</p><span class="keys">${r.keys?.map(k => way(k))}</span></div>`)}</div>`;
  })}</div>${list.length > 6 && html`<p class="seen-more">${link(all ? W.fewer : W.more(list.length), () => { all = !all; redraw(); })}</p>`}`;
}
export const seenClosed = () => clearTimeout(later);
