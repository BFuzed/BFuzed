// The recipe of the client somebody has, in the words of that client's own form, with everything filled in. On the API place, and at the first start while the first model is coming.
import { html, each } from '../../base/html.js';
import { store } from '../../base/store.js';
import { redraw } from '../../base/shell.js';
import { get } from '../../base/api.js';
import { kept, keep, manages } from '../../base/known.js';
import { key, link, copyKey } from '../../parts/key.js';
import { segments, pick } from '../../parts/field.js';
import { sheet, help } from '../../parts/overlay.js';
import { act } from '../../parts/act.js';
import { tokens } from '../../base/format.js';
import { inline } from '../docs/draw.js';
import { root, needsKey, secret, isHere, modelName, context, USUAL_CONTEXT, shellOf, knownNames, askNames } from './server.js';
import { openNetwork } from './access.js';
import { CONNECT as W } from './words.js';

let recipes = null, wrong = false;
async function fetchRecipes() { wrong = false; try { recipes = await get('docs/recipes.json'); } catch { wrong = true; } redraw(); }

const DOTS = '••••••••';
const fill = (text, where, k) => text.replace(/\{(root|base|port|key|model|context)\}/g, (_, w) => ({ root: root(where), base: root(where) + '/v1', port: new URL(root(where)).port || '80', key: k, model: modelName(), context: String(context() ?? USUAL_CONTEXT) })[w]);
// what is shown never holds the key; what is copied does
const shownKey = where => !needsKey(where) ? 'bfuzed' : manages() ? DOTS : '<API key>';
const realKey = async where => !needsKey(where) ? 'bfuzed' : manages() ? await secret('key') : '<API key>';
const take = (text, where) => /\{key\}/.test(text) && needsKey(where) ? async () => fill(text, where, await realKey(where)) : fill(text, where, 'bfuzed');

export function connect({ short = false } = {}) {
  if (!recipes) { if (!wrong) queueMicrotask(() => { if (!recipes && !fetchRecipes.asked) { fetchRecipes.asked = true; fetchRecipes(); } }); return html`<div class="connect" aria-busy=${!wrong}>${wrong ? html`<p class="is-quiet">${W.failed} ${link(W.again, fetchRecipes)}</p>` : html`<p class="is-quiet connect-waits">${W.reading}</p>`}</div>`; }
  const ids = recipes.order.filter(id => recipes.clients[id]), id = ids.includes(kept('client')) ? kept('client') : ids[0], where = !isHere() ? 'other' : kept('client-where', 'here'), c = recipes.clients[id], closed = where === 'other' && isHere() && store.server.network === 'local';
  const options = ids.map(value => ({ value, text: recipes.clients[value].name })), set = value => keep({ client: value }), holds = context();
  return html`<div class="connect fits-here">
    <div class="connect-top"><span class="connect-wide">${segments(options, id, set, { label: W.client })}</span><span class="connect-narrow">${pick(options, id, set, { label: W.client })}</span></div>
    ${closed ? html`<p class="connect-closed">${W.closed} ${manages() && key(W.allow, () => openNetwork('key'), { small: true })}</p>` : steps(c, where, short)}
    ${!closed && holds !== null && c.context > holds && html`<p class="connect-room"><span>${W.room(c.name, tokens(c.context), tokens(holds))}</span>${manages() && key(W.setRoom(tokens(c.context)), () => act('v1/settings', { set: { 'max-seq': c.context } }), { small: true })}</p>`}
    ${c.line && !closed && html`<p class="connect-line">${inline(fill(c.line, where, ''))}</p>`}
    ${!short && !closed && !c.steps.some(s => s.fields?.some(f => f[1] === '{model}')) && nameLine()}</div>`;
}
const steps = (c, where, short) => html`<div class="connect-steps">${each(c.steps, (_, i) => i, s => step(s, where, short))}</div>`;
function step(s, where, short) {
  if (s.only && s.only !== (where === 'other' ? 'device' : shellOf() === 'sh' ? 'linux' : 'windows')) return null;
  if (s.say) return html`<p>${inline(fill(s.say, where, shownKey(where)))}</p>`;
  if (s.fields) return html`<div class="connect-fields">${s.fields.map(([name, text]) => { const none = text === '{key}' && !needsKey(where), value = fill(text, where, shownKey(where)); return html`<div class="copy-row"><span>${name}${none && html`<small>${W.anyWord}</small>`}${text === '{model}' && html`<small>${W.nameNote}</small>${!short && allNames()}`}</span><code class=${none ? 'is-quiet' : ''}>${text === '{key}' && !none && !manages() ? W.ofServer(store.server.computer) : value}</code>${(manages() || text !== '{key}' || none) && copyKey(take(text, where), { label: 'Copy ' + name })}</div>`; })}</div>`;
  const shells = typeof s.block === 'object', shell = shells ? s.block[kept('shell')] ? kept('shell') : shellOf() : null, text = shells ? s.block[shell] : s.block;
  return html`<div class="connect-block">${(shells || s.file) && html`<div class="connect-head">${s.file ? html`<code>${s.file}</code>` : segments(Object.keys(s.block).map(value => ({ value, text: W.shells[value] ?? value })), shell, value => keep({ shell: value }), { label: W.shell })}${copyKey(take(text, where), { text: W.copyAll, label: 'Copy the text' })}</div>`}
    <div class="code"><pre tabindex="0" aria-label=${s.file ?? W.shells[shell] ?? 'Example'}><code>${fill(text, where, shownKey(where))}</code></pre>${!shells && !s.file && copyKey(take(text, where), { label: 'Copy the text' })}</div></div>`;
}
function allNames() {
  const names = knownNames(); if (names === null && !allNames.asked) { allNames.asked = true; askNames().then(n => { allNames.asked = false; if (n) redraw(); }); }
  return names?.length > 1 && link(W.names(names.length), showNames);
}
const nameLine = () => html`<p class="connect-name"><span>${W.name}</span> <code>${modelName()}</code> <span class="is-quiet">${W.nameNote}</span> ${allNames()} ${help({ title: W.name, text: W.nameHelp })}</p>`;
export async function showNames() {
  const names = await askNames() ?? [], here = Object.values(store.library?.models ?? {}), is = n => here.some(f => f.api === n.id) ? W.nameNote : here.some(f => Object.values(f.levels).some(l => l.nick === n.id)) ? W.nick : null;
  return sheet({ title: W.namesTitle, say: W.namesSay, view: s => html`<div class="names">${names.map(n => html`<div class="names-row"><span><code>${n.id}</code>${n.title && html`<small>${[n.title, is(n)].filter(Boolean).join(', ')}</small>`}</span>${copyKey(n.id, { label: 'Copy ' + n.id })}</div>`)}</div>${manages() && html`<p>${link(W.namesLink, () => { s.close(); location.hash = '#models'; })}</p>`}`, keys: [{ text: W.close }] });
}
export const whereSwitch = () => isHere() && segments(Object.entries(W.where).map(([value, text]) => ({ value, text })), kept('client-where', 'here'), value => keep({ 'client-where': value }), { label: W.whereLabel });
