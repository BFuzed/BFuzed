// Who can reach the server, and who may manage it. Two secrets with two words: the API key is for using the model, the admin token for managing the server.
import { html, each } from '../../base/html.js';
import { store } from '../../base/store.js';
import { redraw } from '../../base/shell.js';
import { post } from '../../base/api.js';
import { manages } from '../../base/known.js';
import { clock, when, isToday, names } from '../../base/format.js';
import { key, link, dots, copyKey } from '../../parts/key.js';
import { toggle, tick, choices, secret as secretField } from '../../parts/field.js';
import { sign } from '../../parts/sign.js';
import { sheet, ask, notice, sorry, help } from '../../parts/overlay.js';
import { act } from '../../parts/act.js';
import { access, addresses, secret } from './server.js';
import { portRow } from './port.js';
import { phone } from './phone.js';
import { ACCESS as W } from './words.js';

// a choice that could not be written down holds only until the next start: the server says so, and so does the page
const told = answer => { if (answer?.saved === false && answer.text) notice(answer.text, { bad: true, id: 'not-saved' }); return answer; };
const set = async more => told(await act('v1/server/access', more));
// what stands on the command line comes back at the next start, whatever is chosen here
const given = (...what) => { const all = what.map(w => access().given?.[w]).filter(Boolean); return all.length > 0 && html`<p class="access-given">${W.given(all.join(', '))}</p>`; };
const windows = () => /windows/i.test(store.server?.system ?? '');

// Opening the door. Windows asks once, and whoever says Cancel there blocks it for ever: so that is said before
export async function openNetwork(how) {
  if (windows() && !store.server.firewall && store.server.network === 'local'
    && await ask({ title: W.first, text: [W.firstText, html`<p class="is-quiet">${W.firstMore}</p>`], keys: [{ text: W.go, main: true, value: true }, { text: W.cancel }] }) !== true) return false;
  return set({ network: how });
}

async function change(which, how, value) {
  try {
    told(await post('v1/server/secret', { which, do: how, ...(value !== undefined && { value }) }));
    notice(which === 'key' ? W.keyChanged : W.tokenChanged, { key: W.undo, id: which, do: () => post('v1/server/secret', { which, do: 'undo' }).catch(sorry) });
    return true;
  } catch (e) { sorry(e); return false; }
}
function ownKey() {
  let v = '';
  sheet({ title: W.ownTitle, say: W.ownText, size: 'small', view: () => html`<input class="field" aria-label=${W.keyTitle} autocomplete="off" spellcheck="false" autofocus oninput=${e => { v = e.currentTarget.value.trim(); }}>`,
    keys: [{ text: W.save, main: true, do: async s => { if (await change('key', 'set', v)) s.close(true); } }, { text: W.cancel }] });
}

// the programs it concerns are named at once: nobody expects that from a choice about other devices
async function askHere(on) {
  if (!await set({ ask_local: on })) return false;
  const who = Object.entries(store.clients?.seen ?? {}).filter(([, c]) => !c.device && c.requests > 0).map(([id, c]) => c.name || id);
  if (on && who.length) notice(W.needs(names(who.slice(0, 4)), who.length > 1), { id: 'ask-here' });
}
const keyPart = () => html`<span class="access-more"><span class="access-secret">${secretField({ get: () => secret('key'), label: W.keyTitle })}${dots(() => [{ text: W.newKey, do: () => change('key', 'new') }, { text: W.ownKey, do: ownKey }], W.keyTitle)}</span>${tick(W.askHere, access().ask_local, askHere)}</span>`;

let asking = false;                                                                // Windows asks on the screen, and answers when somebody has pressed something there
async function allow() { asking = true; redraw(); await act('v1/server/firewall/allow', {}); asking = false; redraw(); }
function firewall() {
  const f = store.server.firewall; if (!f?.text) return null;
  return html`<div class="access-wall ${f.blocks && 'is-blocked'}">${f.blocks && sign('warning')}<p>${f.text}${f.line && html` <code>${f.line}</code>`}</p>${f.line && copyKey(f.line, { label: W.copyLine + ' ' + f.line })}${(f.can_fix ?? (f.blocks && windows())) && key(W.allowIn, allow, { small: true, busy: asking })}</div>`;
}

let allAddresses = false;
function addressList() {
  const list = addresses(), likely = list.filter(a => a.likely !== false), rest = list.length - likely.length, shown = allAddresses || !likely.length ? list : likely, o = access().outside;
  return html`<div class="access-addresses"><h3>${W.addresses}</h3>
    ${list.length ? html`<div class="rows">${each(shown, a => a.id, a => html`<div class="access-address"><code>${a.url}</code><span>${a.name}</span>${copyKey(a.url, { label: 'Copy ' + a.url })}</div>`)}</div>` : html`<p class="is-quiet">${W.noNetwork}</p>`}
    ${rest > 0 && likely.length > 0 && html`<p class="access-rest">${link(allAddresses ? W.fewer : W.more(rest), () => { allAddresses = !allAddresses; redraw(); })}</p>`}
    <div class="access-last">${list.length > 0 && key(W.phone, () => phone(), { sign: 'phone', id: 'api-phone' })}<p>${o ? W.last(o.name, isToday(o.at) ? 'at ' + clock(o.at) : when(o.at)) : W.nobody}</p></div></div>`;
}

async function askForToken(on) {
  if (on) return set({ manage_others: 'token' });
  const sure = await ask({ title: W.offTitle, text: W.offText, keys: [{ text: W.keepOn, main: true, value: false }, { text: W.turnOff, danger: true, value: true }] });
  return sure === true ? set({ manage_others: 'open' }) : false;
}
function managing() {
  const s = store.server, closed = s.network === 'local', on = s.manage_others !== 'off' && !closed, asks = s.manage_others !== 'open', devices = Object.keys(access().devices ?? {}).length;
  return html`<div class="setting access-manage ${closed && 'is-mute'}" id="api-manage"><div class="setting-name"><label for="manage-others">${W.manage}</label></div><p class="setting-help">${closed ? W.manageLocked : !on ? W.manageOff : asks ? W.manageOn : null}</p>
    <div class="setting-input">${toggle(on, v => set({ manage_others: v ? 'token' : 'off' }), { off: closed ? W.manageLocked : false, id: 'manage-others' })}</div>
    ${on && html`<div class="access-token">${asks && html`<div class="access-secret"><span class="is-quiet">${W.token}</span>${secretField({ get: () => secret('token'), label: W.token })}${dots(() => [{ text: W.newToken, do: () => change('token', 'new') }], W.token)}</div>`}
      ${tick(W.askToken, asks, askForToken)}
      ${asks ? html`<p class="is-quiet">${W.shown(devices)} ${devices > 0 && link(W.devices, showDevices)}</p>` : html`<p class="setting-note is-warn">${sign('warning')}<span>${W.manageOpen}</span></p>`}${given('manage_others', asks && 'token')}</div>`}</div>`;
}
const showDevices = () => sheet({ title: W.devicesTitle, say: W.devicesSay, topics: ['server'], view: () => {
  const list = Object.entries(access().devices ?? {}).sort((a, b) => b[1].last - a[1].last), name = d => d.name || d.address;
  return list.length ? html`<div class="rows">${each(list, ([id]) => id, ([id, d]) => html`<div class="access-device"><b>${name(d)}</b><span class="is-quiet">${[d.name && d.address, d.last && W.lastSeen(when(d.last))].filter(Boolean).join(', ')}</span>${key(W.remove, () => act('v1/server/devices/remove', { id }), { small: true, label: W.remove + ': ' + name(d) })}</div>`)}</div>` : html`<p class="is-quiet">${W.none}</p>`;
}, keys: () => [{ text: W.close }, Object.keys(access().devices ?? {}).length > 1 && { text: W.removeAll, do: () => act('v1/server/devices/remove', {}) }] });

// the whole column; a device that may only use the model does not see it
export function whoCanReach() {
  const s = store.server; if (!manages()) return null;
  const more = { key: s.network === 'key' && keyPart(), open: s.network === 'open' && html`<span class="setting-note is-warn">${sign('warning')}<span>${W.choices.open[1]}</span></span>` };
  return html`<section class="panel access" id="api-access"><header class="panel-head"><h2>${W.title}</h2></header>
    ${portRow()}
    <div class="access-network" id="api-network"><h3>${W.network} ${help({ title: W.network, text: W.networkHelp, option: '--host' })}</h3>
      ${choices(Object.entries(W.choices).map(([value, [text, note]]) => ({ value, text, note: value === 'open' && s.network === 'open' ? null : note, more: more[value] })), s.network, v => v === 'local' ? set({ network: 'local' }) : openNetwork(v), { name: 'network' })}
      ${given('network', s.network === 'key' && 'key', 'ask_local')}${s.network !== 'local' && firewall()}</div>
    ${managing()}
    ${s.network !== 'local' && addressList()}</section>`;
}
