// Three rows of "More" that are no settings of an engine: the server keeps them beside its keys, because they decide who gets in. Which websites may use it, at which of its addresses it listens, whether everybody comes by a proxy.
import { html } from '../../base/html.js';
import { store } from '../../base/store.js';
import { redraw } from '../../base/shell.js';
import { toggle, pick } from '../../parts/field.js';
import { sign } from '../../parts/sign.js';
import { ask, notice, help } from '../../parts/overlay.js';
import { act } from '../../parts/act.js';
import { access, addresses } from './server.js';
import { ACCESS, GATES as W } from './words.js';

const set = async more => { const a = await act('v1/server/access', more); if (a?.saved === false && a.text) notice(a.text, { bad: true, id: 'not-saved' }); return a; };
const note = (kind, text) => html`<p class="setting-note settings-note ${kind}">${kind === 'is-warn' && sign('warning')}<span>${text}</span></p>`;
const given = what => access().given?.[what] && note('is-fact', ACCESS.given(access().given[what]));
const row = (id, w, control, ...notes) => html`<div class="setting settings-row" id=${'set-' + id}>
  <div class="setting-name"><label for=${'in-' + id}>${w.title}</label>${help({ title: w.title, text: w.more, option: w.option, docs: w.docs })}</div><p class="setting-help">${w.help}</p>
  <div class="setting-input">${control}</div><div class="setting-say" role="status">${notes}</div></div>`;

// Other websites: none, any, or those that stand here, one in a line
let listing = false;                                                              // the list is chosen, and nothing stands in it yet
const listed = () => Array.isArray(access().websites) ? access().websites : [];
const which = () => listing || listed().length ? 'list' : access().websites === 'any' ? 'any' : 'own';
async function choose(v) { listing = v === 'list'; redraw(); return v === 'list' ? true : set({ websites: v }); }
async function keep(e) {
  const all = e.currentTarget.value.split(/[\s,;]+/).filter(Boolean);
  if (all.join() !== listed().join() && await set({ websites: all.length ? all : 'own' })) listing = false;
}
const websites = () => row('cors-origin', W.websites, pick(W.websites.choices.map(([value, text]) => ({ value, text })), which(), choose, { id: 'in-cors-origin' }),
  which() === 'any' && note('is-warn', W.websites.any), given('websites'),
  which() === 'list' && html`<textarea class="field gates-list" rows=${Math.min(8, Math.max(2, listed().length + 1))} aria-label=${W.websites.list} placeholder=${W.websites.example} spellcheck="false" value=${listed().join('\n')} onchange=${keep}></textarea>`);

// One address of several. While one is chosen the server names only that one, so those from before are remembered
const known = new Map();
function listen() {
  if (store.server.network === 'local') return null;
  const now = access().listen ?? 'auto';
  if (now === 'auto') known.clear();
  for (const a of addresses()) if (/^[\d.]+$|:/.test(a.id)) known.set(a.id, `${a.name}, ${a.id}`);
  if (now !== 'auto' && now !== '127.0.0.1' && !known.has(now)) known.set(now, now);
  return row('listen-on', W.listen, pick([{ value: 'auto', text: W.listen.all }, ...[...known].map(([value, text]) => ({ value, text })), { value: '127.0.0.1', text: W.listen.proxy }], now, v => set({ listen: v }), { id: 'in-listen-on' }));
}

// It concerns this computer, too, and nobody expects that: said before
async function behind(on) {
  if (on && await ask({ title: W.proxy.title, text: W.proxy.before, keys: [{ text: W.proxy.on, main: true, value: true }, { text: ACCESS.cancel }] }) !== true) return false;
  return set({ behind_proxy: on });
}
const proxy = () => row('image-remote-only', W.proxy, toggle(access().behind_proxy, behind, { id: 'in-image-remote-only' }), given('behind_proxy'));

export const GATE_ROWS = [['cors-origin', websites], ['listen-on', listen], ['image-remote-only', proxy]];
export const gates = () => GATE_ROWS.filter(([id]) => id !== 'listen-on' || store.server.network !== 'local');
