// "On your phone": the address as a code for the camera, with the admin token in it when managing from other devices is on.
// The token stands behind the #: that part of an address is never sent to anybody and is in no log. The frame takes it out of the address at once.
import { html } from '../../base/html.js';
import { store } from '../../base/store.js';
import { sheet } from '../../parts/overlay.js';
import { tick, pick } from '../../parts/field.js';
import { copyKey } from '../../parts/key.js';
import { addresses, secret } from './server.js';
import { qr, qrPath } from './qr.js';
import { ACCESS as W } from './words.js';

export async function phone() {
  // a number and not a name comes first: many phones do not know the names of computers
  const list = addresses(), first = list.find(a => /^http:\/\/[\d.[]/.test(a.url)) ?? list[0], which = store.server.manage_others === 'token' ? 'token' : store.server.network === 'key' ? 'key' : null, value = which && await secret(which).catch(() => null);
  let at = first?.url, holds = !!value; if (!at) return;
  sheet({ title: W.phone, size: 'phone-sheet', keys: null, view: s => {
    const rows = qr(at + (holds ? `/#${which}=${value}` : '/')), n = rows.length + 8;
    return html`<div class="phone"><svg class="phone-code" viewBox=${`0 0 ${n} ${n}`} role="img" aria-label=${'QR code: ' + at} shape-rendering="crispEdges"><path class="phone-ground" d=${`M0 0h${n}v${n}H0z`}/><path class="phone-dark" d=${qrPath(rows)}/></svg>
      <div class="phone-words"><p>${W.scan}</p>${list.length > 1 ? pick(list.map(a => ({ value: a.url, text: a.url.replace('http://', '') + ', ' + a.name })), at, v => { at = v; s.redraw(); }, { label: W.addresses }) : html`<p><code>${at}</code></p>`}
        ${value && tick(which === 'token' ? W.mayManage : W.withKey, holds, v => { holds = v; s.redraw(); })}<p class="is-quiet">${holds ? which === 'token' ? W.holds : W.holdsKey : store.server.network === 'key' ? W.holdsNot : W.holdsOpen}</p>${copyKey(at, { text: W.copyAddress })}</div></div>`;
  } });
}
