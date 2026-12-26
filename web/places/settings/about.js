// About and updates: the logo complete, with the version stamped on it; updates with every step they can be in; documentation, the server itself, what leaves this computer, and how to remove BFuzed.
import { html } from '../../base/html.js';
import { store } from '../../base/store.js';
import { getText } from '../../base/api.js';
import { state, running, manages } from '../../base/known.js';
import { size, percent, when, none } from '../../base/format.js';
import { inStudio, showInFolder, tell } from '../../base/studio.js';
import { key, link, copy } from '../../parts/key.js';
import { act } from '../../parts/act.js';
import { thread } from '../../parts/bar.js';
import { sign, symbolOf } from '../../parts/sign.js';
import { notice, ask, sheet, sorry } from '../../parts/overlay.js';
import { sendError } from '../../parts/reports.js';
import { settingRow } from './row.js';
import { reports, hasReports } from './reports.js';
import { news, getUpdate, applyUpdate, showError, copyReport } from './update.js';
import { W } from './words.js';

const A = W.about;
export const whole = ['about'];

// version, system, cards: what one is asked for first in a forum. No names, no keys, no contents
export function systemText() {
  const s = store.server, h = store.hardware, e = store.engine;
  return [`BFuzed ${s.version} (${s.edition})`, s.system, ...Object.values(h?.cards ?? {}).map(c => `${c.name}, ${Math.round(c.vram / 2 ** 30)} GB VRAM${c.driver ? `, driver ${c.driver}` : ''}${c.pcie ? `, ${c.pcie}` : ''}`), h?.cpu && `${h.cpu.name}, ${Math.round(h.ram.total / 2 ** 30)} GB RAM`, e?.model && `${e.model.name} ${e.model.level}, ${e.state}`, custom()].filter(Boolean).join('\n');
}
const custom = () => { const l = Object.values(store.settings?.items ?? {}).filter(i => i.value != null && !i.of && i.line && i.subject !== 'api' && !Array.isArray(i.value) && !['long', 'folder', 'file', 'state'].includes(i.kind)).map(i => i.line); return l.length ? 'Custom: ' + l.join(' ') : null; };
async function copySystem() { if (await copy(systemText())) notice(A.copied, { id: 'copied' }); }

let asked = null;                                // when the server had looked last, at the moment somebody pressed "Look now": the key works until it has looked again
const later = () => act('v1/update/later', {});
function update() {
  const u = store.update, may = manages(); if (!u) return html`<p>${A.never}</p>`;
  const f = u.failed, keys = (...k) => may && html`<div class="keys">${k}</div>`, done = p => thread((p ?? 0) / 100), share = p => percent((p ?? 0) / 100), now = key(A.now, () => applyUpdate('now'));
  switch (u.state) {
    case 'fetching': return html`<p>${A.fetching(u.version, share(u.percent))}</p>${done(u.percent)}${u.text && html`<p>${u.text}</p>`}${keys(key(A.cancel, () => act('v1/update/cancel', {}), { small: true }))}`;
    case 'checking': return html`<p>${A.checking(u.version, share(u.percent))}</p>${done(u.percent)}`;
    case 'waiting': return html`<p>${u.next && u.next !== u.version ? A.waitsBack(u.next, running()) : A.waits(running())}</p>${keys(now, key(A.notNow, later, { quiet: true }))}`;
    case 'ready': return html`<p>${A.ready(u.next ?? u.version)}</p>${keys(now)}`;
    case 'failed': return html`<p class="setting-note settings-note is-bad">${sign('error')}<span>${f?.message}</span></p>${keys(f?.fault !== 'start' && u.can !== false && key(A.again, getUpdate), f?.detail && link(A.error, showError), f?.error && sendError(f.error, { link: true }), f?.fault === 'start' && key(A.report, copyReport, { quiet: true }))}`;
    case 'available': return html`<p><b>${A.available(u.version)}</b></p>${!u.can && html`<p>${u.why_not}</p>`}${keys(key(A.news, news, { main: true }), !u.skipped && !u.quiet_until && key(A.later, later, { quiet: true }))}`;
    default: return html`<p>${u.trouble ? u.trouble.text : u.looked ? A.newest(store.server.version, when(u.looked)) : A.never}</p>${keys(key(A.look, () => { asked = u.looked ?? 0; act('v1/update/look', {}).then(ok => { if (!ok) asked = null; }); }, { small: true, busy: asked === (u.looked ?? 0) }))}`;
  }
}

export function after() {
  const s = store.server, u = store.update, may = manages(), line = (name, small, end) => html`<div><span><b>${name}</b>${small && html`<small>${small}</small>`}</span>${end}</div>`;
  return html`<div class="settings-about-stamp"><button type="button" data-tip=${A.copySystem} aria-label=${A.copySystem} onclick=${copySystem}>${symbolOf(state(), 280, (store.engine?.loading?.percent ?? 0) / 100)}<span class="settings-about-version">${s.version}</span></button><div class="settings-about-words"><span class="wordmark" role="img" aria-label="BFuzed"></span><div role="status">${update()}</div></div></div>
    <div class="setting-rows">${settingRow('look-for-updates')}</div>
    <div class="settings-about-rows">${u?.previous && !(u.state === 'available' && u.version === u.previous) && may && line(A.back(u.previous), A.backSay, key(A.backGo, async () => { if (await ask({ title: `${A.back(u.previous)}?`, text: A.backSay, keys: [{ text: A.backGo, main: true, value: true }, { text: A.backKeep, value: null }] })) act('v1/update/back', {}); }, { small: true }))}
      ${u?.edited && line(A.edited(u.edited.folder), null, inStudio && key(W.row.open, () => showInFolder(u.edited.folder), { small: true }))}
      ${may && line(A.fromFile, A.yours, key(W.row.choose, installFile, { small: true }))}</div>
    <div class="settings-about-rows settings-about-help">${line(A.documents, A.documentsSay, link(W.row.open, '#docs'))}${line(A.website, 'bfuzed.com', link(W.row.open, 'https://bfuzed.com'))}${line(A.licenses, null, link(W.row.open, licenses))}${line(A.copySystem, null, key(A.copyGo, copySystem, { small: true, label: A.copySystem }))}${line(A.problem, A.problemSay, key(A.problemGo, problem, { small: true }))}</div>
    ${may && html`<h2 class="settings-part">${A.server}</h2><div class="settings-about-rows">${line(A.restart, A.restartSay, key(A.restartGo, () => act('v1/server/restart', {}), { small: true }))}${s.edition !== 'studio' ? line(A.stop, s.edition === 'linux' ? A.stopLinux : A.stopSay, key(A.stopGo, () => act('v1/server/stop', {}), { small: true })) : inStudio && line(A.quit, A.quitSay, key(A.quitGo, () => tell('quit'), { small: true }))}</div>`}
    <h2 class="settings-part">${A.leaves}</h2><p class="settings-leaves-say">${A.leavesSay}</p>${reports()}<table class="table settings-leaves"><thead><tr>${A.leavesHead.map(h => html`<th scope="col">${h}</th>`)}<th></th></tr></thead><tbody>${A.leavesRows.filter((_, n) => n < 3 || hasReports()).map((r, n) => html`<tr>${r.map((c, k) => html`<td>${k ? c : html`<b>${c}</b>`}</td>`)}<td class="num">${n === 0 ? link(A.change, '#settings/look-for-updates') : n === 2 ? link(A.change, '#api/more/image-url-host') : ''}</td></tr>`)}</tbody></table>
    ${may && s.local && html`<h2 class="settings-part">${A.remove}</h2><div class="settings-about-rows"><div><span>${s.edition === 'linux' ? A.removeLinux : A.removeSay}</span>${key(A.removeGo, removeAll, { small: true, danger: true })}</div></div>`}`;
}

async function installFile() { const { chooseFile } = await import('./fields.js'), path = await chooseFile(A.fromFile); if (path) act('v1/update/file', { path }); }
async function licenses() {
  let text = null; const s = sheet({ title: A.licenses, size: 'settings-licenses', keys: [{ text: W.loading.close, value: null }], view: () => text === null ? null : html`<pre class="settings-license-text" tabindex="0">${text}</pre>` });
  try { text = await getText('v1/documents/licenses'); s.redraw(); } catch (e) { s.close(null); sorry(e); }
}
const ISSUES = 'https://github.com/BFuzed/BFuzed/issues/new';
async function problem() { if (await copy(systemText())) { notice(A.copied, { id: 'copied' }); open(ISSUES, '_blank', 'noreferrer'); } }

async function removeAll() {
  const s = store.server, linux = s.edition === 'linux';
  if (!await ask({ title: `${A.remove}?`, text: linux ? A.removeLinux : A.removeSay, keys: [{ text: A.removeGo, main: true, danger: true, value: true }, { text: A.removeKeep, value: null }] })) return;
  const a = await act('v1/remove', {}); if (!a) return;
  const home = a.home ?? s.home, last = sheet({ title: A.removeThen(home), firm: true, view: () => html`<div class="settings-removed">${!none(a.models) && a.models > 0 && html`<p>${A.removeModels(size(a.models))}</p>`}${a.outside?.length > 0 && html`<p>${A.removeOutside(a.outside)}</p>`}${(a.notes ?? []).map(t => html`<p>${t}</p>`)}</div>`, keys: [inStudio && { text: A.openFolder, main: true, do: () => { showInFolder(home); last.close(null); } }, { text: W.loading.close, value: null }].filter(Boolean) });
  await last.done; if (inStudio) tell('quit', { when: 'now' });     // the server has taken everything back and has ended; an open window would hold a file of the folder
}
