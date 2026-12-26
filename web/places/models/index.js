// Models: what do I have, what fits, get another one, know that nothing is missing. A list on the left, one model on the right; above both, only while there are any, the downloads.
import { html } from '../../base/html.js';
import { store } from '../../base/store.js';
import { redraw } from '../../base/shell.js';
import { post } from '../../base/api.js';
import { address, stay } from '../../base/address.js';
import { manages } from '../../base/known.js';
import { link } from '../../parts/key.js';
import { sign } from '../../parts/sign.js';
import { tray } from './downloads.js';
import { shelf } from './shelf.js';
import { oneModel } from './model.js';
import { models, recent } from './data.js';
import { W } from './words.js';

const SHEETS = { folders: 'foldersSheet', files: 'othersSheet' }, WORDS = ['downloads', ...Object.keys(SHEETS)];         // addresses that are no model
const narrow = matchMedia('(max-width: 620px)');
narrow.addEventListener('change', redraw);
let last = null;                                 // the model looked at before, for "#models" alone

function which(rest, all) {
  const asked = rest[0] && !WORDS.includes(rest[0]) ? all.find(m => m.id === rest[0]) : null;
  if (asked) return asked;
  return narrow.matches ? null : all.find(m => m.id === last) ?? all.find(m => m.loaded) ?? all.find(m => m.here && m.id === store.engine?.model?.family) ?? all[0] ?? null;
}

export default {
  topics: ['library', 'catalog', 'downloads', 'engine', 'settings'],
  view({ rest }) {
    if (!manages() || !store.library) return html`<div class="models-managed"><h1>${W.title}</h1>${!manages() && html`<p>${W.lost.managed(store.server?.computer ?? '')} ${link(W.lost.enter, '#enter')}</p>`}</div>`;
    const all = models(), m = which(rest, all), list = !narrow.matches || !m;
    last = m?.id ?? last;
    if (m?.fresh) seen(m.id);
    for (const id of recent) if (!id.startsWith(m?.id + '/')) recent.delete(id);
    if (!list) return html`${link(html`${sign('left')}${W.back}`, '#models')}${tray(m)}<div class="models-page is-one">${oneModel(m)}</div>`;
    return html`${tray()}<div class="models-page">${narrow.matches && html`<h1 class="only-read">${W.title}</h1>`}${shelf(all, m?.id)}${m && oneModel(m)}</div>`;
  },
  target: ({ rest }) => rest[0] === 'downloads' ? 'models-downloads' : rest[1] ? document.getElementById('models-level-' + rest[1]) ? 'models-level-' + rest[1] : 'models-file-' + rest[1] : null,
  // when the sheet is closed the address is that of the place again, and the same link opens the sheet once more
  async opened({ rest: [word] }) { if (!SHEETS[word] || !manages()) return; await (await import('./sheets.js'))[SHEETS[word]]().done; if (location.hash === address('models', word)) stay('models'); },
};

// "new" has done its work as soon as the model was opened
const told = new Set();
function seen(id) { if (told.has(id)) return; told.add(id); setTimeout(() => post('v1/catalog/seen', { model: id }).catch(() => {}), 1500); }
