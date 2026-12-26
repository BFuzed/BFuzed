// The bar at the lower edge of every place, until it is settled: which settings wait for a reload, what it takes, what the model will need then. Nothing ever reloads by itself.
import './style.js';
import { html } from '../../base/html.js';
import { store } from '../../base/store.js';
import { manages } from '../../base/known.js';
import { memory, about, none } from '../../base/format.js';
import { key } from '../../parts/key.js';
import { act } from '../../parts/act.js';
import { link } from '../../parts/key.js';
import { discard, titleOf, main } from './data.js';
import { addressOf } from './finding.js';
import { W } from './words.js';

const R = W.reload, both = p => [p.vram && R.vram(memory(p.vram)), p.ram && R.ram(memory(p.ram))].filter(Boolean).join(', ');
// memory is spoken of only when it changes
const same = w => w.now && ['vram', 'ram'].every(k => Math.abs((w.with[k] ?? 0) - (w.now[k] ?? 0)) < 1e8);

export function reloadBar() {
  const e = store.engine, s = main(), w = s?.waits, keys = (w?.keys ?? e?.reload ?? []).filter(k => s?.items?.[k]);
  if (!e?.reload?.length || !keys.length || !manages() || !['ready', 'working'].includes(e.state)) return null;
  const title = k => titleOf(s.items[k]), some = keys.slice(0, 3), seconds = w?.seconds ?? e.reload_seconds, plan = w?.with && !none(w.with.vram);
  return html`<div class="reload-bar" role="region" aria-label=${R.name}><p>${some.map((k, n) => html`${n > 0 && ', '}<b>${link(title(k), addressOf(k, s.items[k]))}</b>`)}${keys.length > some.length && html` ${`and ${W.more(keys.length - some.length)}`}`}${R.need(keys, seconds && about(seconds))}
    ${w?.problem ? html`<span class="is-bad"> ${w.problem}</span>` : plan && !same(w) && html`<span class="settings-plan"> ${R.plan(both(w.with), keys.length > 1)} ${w.now && R.now(both(w.now))}</span>`}</p>
    <div class="keys">${key(R.reload, () => act('v1/reload', { wait: false }), { main: true })}${key(R.discard, discard)}</div></div>`;
}
export const view = reloadBar;
