// API: how does my program get to the server, and who may? First the recipe for the client one has, then whether it has arrived, then who can reach it.
import { html } from '../../base/html.js';
import { store } from '../../base/store.js';
import { manages, kept, keep } from '../../base/known.js';
import { address, stay } from '../../base/address.js';
import { key, link } from '../../parts/key.js';
import { panelHead } from '../../parts/text.js';
import { sign } from '../../parts/sign.js';
import { settingRow } from '../settings/row.js';
import { rowsOf } from '../settings/data.js';
import { connect, whereSwitch, showNames } from './connect.js';
import { seen, seenClosed } from './seen.js';
import { tryIt, tryClosed } from './try.js';
import { whoCanReach } from './access.js';
import { portClosed, changedHere } from './port.js';
import { phone } from './phone.js';
import { endpoints } from './endpoints.js';
import { fold, setOpen, lead } from './fold.js';
import { gates } from './gates.js';
import { CONNECT, SEEN, ASK, ACCESS, PATHS, MORE } from './words.js';

const OWN = new Set(['port', 'host', 'api-key', 'listen-on', 'cors-origin', 'image-remote-only']);      // these stand in the column on the right, or are kept by the server (gates.js)
// each with what draws it; the websites stand behind the sizes, the two others at the end
function more() {
  const all = rowsOf('api').map(([id]) => id).filter(id => !OWN.has(id)).map(id => [id, () => settingRow(id)]), [websites, ...others] = gates(), at = all.findIndex(([id]) => id === 'max-payload-mib') + 1;
  return [...all.slice(0, at), websites, ...all.slice(at), ...others];
}

let last = null;                                                                  // the address of the last picture
export default {
  topics: ['clients', 'settings', 'library', 'catalog'],
  view(at) {
    if (at !== last) { last = at; if (at.rest[0] === 'more' || at.rest[0] === 'endpoints') lead(at.rest[0]); }
    const may = manages(), rows = may ? more() : [];
    return html`<h1 class="only-read">API</h1>
      ${!may && html`<div class="note is-plain api-elsewhere">${sign('lock')}<p>${ACCESS.elsewhere(store.server?.computer)} ${ACCESS.there}</p><div class="keys">${key(ACCESS.enter, () => { location.hash = '#enter'; }, { small: true })}</div></div>`}
      <div class=${'api ' + (may ? '' : 'is-alone')}><div class="api-left">
        <section class="panel" id="api-connect">${panelHead(CONNECT.title, null, whereSwitch())}${connect()}</section>
        ${may && html`<section class="panel" id="api-seen">${panelHead(SEEN.title, null, link(SEEN.requestsAll, '#activity/requests'))}${seen()}</section>`}
        <section class="panel" id="api-try">${panelHead(ASK.title)}${tryIt()}</section>
        <section class="panel api-folds">${fold('endpoints', PATHS.title, PATHS.say, endpoints)}${rows.length > 0 && fold('more', MORE.title(rows.length), MORE.say, () => html`<div class="setting-rows">${rows.map(([, draw]) => draw())}</div>`)}</section></div>
        ${whoCanReach()}</div>`;
  },
  // #api/port, network, key, manage, phone, seen, try, endpoints, more/<setting>, connect/<client>, names
  target({ rest: [part, id] }) { return part === 'port' && changedHere() ? null : part === 'more' ? id ? 'set-' + id : null : part === 'endpoints' ? null : part === 'key' ? 'api-network' : part && part !== 'connect' && part !== 'names' ? 'api-' + part : null; },
  opened({ rest: [part, id] }) {
    // a long part is shown from its head on, with the focus there; a single row is looked for by the frame (target)
    if (part === 'more' || part === 'endpoints') { setOpen(part, true); if (!id) requestAnimationFrame(() => requestAnimationFrame(() => { const f = document.getElementById('api-' + part); f?.scrollIntoView(); f?.querySelector('.api-fold-key')?.focus({ preventScroll: true }); })); }
    if (part === 'connect') { if (id && kept('client') !== id) keep({ client: id }); scrollTo(0, 0); }
    if (part === 'phone' && manages() && store.server.network !== 'local') phone();
    if (part === 'names') showNames().then(s => s.done).then(() => { if (location.hash === address('api', 'names')) stay('api'); });
  },
  closed() { seenClosed(); tryClosed(); portClosed(); },
};
