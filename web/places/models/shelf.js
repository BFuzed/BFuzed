// The list on the left: what is on this computer, what can be had, and the files in the folders that cannot be used. One word at each model says what one would look for first.
import { html, each } from '../../base/html.js';
import { store } from '../../base/store.js';
import { date } from '../../base/format.js';
import { address } from '../../base/address.js';
import { redraw } from '../../base/shell.js';
import { inStudio } from '../../base/studio.js';
import { manages } from '../../base/known.js';
import { key, link } from '../../parts/key.js';
import { search } from '../../parts/field.js';
import { fuse, sign } from '../../parts/sign.js';
import { standing, wordOf, others, modelsFolder } from './data.js';
import * as do_ from './actions.js';
import { addFromDisk } from './disk.js';
import { W } from './words.js';

const S = W.shelf;
let text = '';
const MANY = 8;                                  // from so many models on there is a field to search in

const item = (m, open) => { const w = wordOf(m); return html`<a class="shelf-item" href=${address('models', m.id)} aria-current=${m.id === open ? 'true' : null}><b>${m.title}</b><small class="${w?.bad && 'is-bad'} ${w?.fresh && 'is-new'}">${w?.text}</small>${sign('right')}
  <span class="shelf-fuses">${m.levels.map(l => { const s = standing(l); return fuse('', s.fuse, { size: 's', done: s.done ?? 0 }); })}</span></a>`; };

export function shelf(all, open) {
  const lib = store.library, cat = store.catalog, words = text.toLowerCase().split(/\s+/).filter(Boolean), hit = m => words.every(w => `${m.title} ${m.good_at ?? ''} ${m.maker ?? ''} ${m.levels.map(l => l.name).join(' ')}`.toLowerCase().includes(w));
  const shown = all.length >= MANY && words.length ? all.filter(hit) : all, here = shown.filter(m => m.here), rest = shown.filter(m => !m.here), strange = others(), home = modelsFolder(), looking = !lib?.looked;
  return html`<aside class="models-side">
    ${manages() && html`<div class="models-tools">${key(S.add, e => addFromDisk(e.currentTarget), { sign: 'add', menu: inStudio })}${key('', do_.refresh, { sign: 'refresh', label: S.refresh, tip: S.looked(lib?.looked) })}</div>`}
    ${all.length >= MANY && search(text, t => { text = t; redraw(); }, S.search)}
    <nav class="shelf" aria-label=${W.title}>
      <div class="shelf-group"><h2>${S.here}</h2>${here.length ? each(here, m => m.id, m => item(m, open)) : html`<p class="models-none">${looking ? S.looking : words.length ? '' : S.empty}</p>`}</div>
      ${rest.length > 0 && html`<div class="shelf-group"><h2>${S.available}</h2>${each(rest, m => m.id, m => item(m, open))}</div>`}
      ${!shown.length && html`<p class="models-none">${S.none(text)}</p>`}</nav>
    <footer class="models-sum">
      ${strange.length > 0 && html`<p>${link(S.other(strange.length), do_.showOthers)}</p>`}
      ${lib?.levels > 0 && html`<p><b>${S.levels(lib.levels, lib.bytes)}</b></p>`}
      ${home && html`<p>${home.free !== null && home.free !== undefined && S.free(home.free, home.drive ?? home.path.slice(0, 2)) + ' '}${manages() && link(S.folders, do_.showFolders)}</p>`}
      ${cat?.trouble ? html`<p>${S.offline(date(new Date(cat.date).getTime() / 1000))}</p>` : cat?.looked && html`<p>${S.catalog(cat.looked)}</p>`}
      ${cat?.newer_needed > 0 && html`<p>${S.newer(cat.newer_needed)}</p>`}</footer></aside>`;
}
