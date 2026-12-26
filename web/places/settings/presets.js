// The subject Presets: what there is, what is in it in words, for which model, used last; apply, save, rename, duplicate, export, import, delete.
import { html, each } from '../../base/html.js';
import { Refused, download } from '../../base/api.js';
import { manages } from '../../base/known.js';
import { when } from '../../base/format.js';
import { sheet, notice, sorry } from '../../parts/overlay.js';
import { key, dots } from '../../parts/key.js';
import { sign } from '../../parts/sign.js';
import { book, preset } from './data.js';
import { presetName, presetsOf, applyPreset, saveSheet } from './preset_menu.js';
import { W } from './words.js';

const P = W.presets;
export const whole = ['presets'];

export function after() {
  const b = book(), now = b.preset ?? P.auto, may = manages(), nothing = !b.modified && now === P.auto;
  return html`<table class="table settings-presets"><thead><tr><th scope="col">${P.columns[0]}</th><th scope="col">${P.columns[1]}</th><th scope="col" class="settings-wide-only">${P.columns[2]}</th><th scope="col" class="settings-wide-only">${P.columns[3]}</th><th></th></tr></thead><tbody>
    <tr class="settings-preset-row ${now === P.auto && 'is-used'}"><td><b>${now === P.auto ? presetName(b) : P.auto}</b></td><td class="settings-preset-holds">${P.autoHolds}</td><td class="settings-wide-only">${P.every}</td><td class="settings-wide-only">${now === P.auto ? P.used : ''}</td><td><span class="settings-preset-keys">${now === P.auto && !b.modified ? html`<small>${P.fixed}</small>` : may && key(P.apply, () => applyPreset(P.auto, b.family), { small: true })}</span></td></tr>
    ${each(presetsOf(), ([name]) => name, ([name, p]) => html`<tr class="settings-preset-row ${name === now && 'is-used'}"><td><b>${name === now ? presetName(b) : name}</b></td><td class="settings-preset-holds">${p.holds}</td><td class="settings-wide-only">${p.model ?? P.every}</td><td class="settings-wide-only">${name === now ? P.used : p.used ? when(p.used) : P.never_used}</td>
      <td><span class="settings-preset-keys">${may && html`${name === now && !b.modified ? null : name === now ? key(P.saveChanges, () => keepChanges(name), { small: true }) : key(P.apply, () => applyPreset(name, b.family), { small: true })}${dots(() => [name === now && b.modified && { text: P.revert, do: () => applyPreset(name, b.family) }, { text: P.rename, do: () => rename(name) }, { text: P.copy, do: () => copy(name) }, { text: P.export, do: () => download('v1/presets/export?name=' + encodeURIComponent(name), `BFuzed-preset-${name.replace(/[^\w.-]+/g, '-')}.json`) }, '-', { text: P.delete, danger: true, do: () => remove(name) }], `${name}: ${W.row.open}`)}`}</span></td></tr>`)}</tbody></table>
    ${may && html`<div class="settings-presets-keys">${key(P.saveNow, saveSheet, { off: nothing ? P.empty : null })}${key(P.import, importFile, { quiet: true })}</div>`}`;
}

async function keepChanges(name) { try { await preset('save', { name, replace: true, with: ['generation', 'context'] }); notice(P.saved(name), { id: 'preset' }); } catch (e) { sorry(e); } }
async function copy(name) { try { const a = await preset('copy', { name }); notice(P.copied(a.name), { id: 'preset' }); } catch (e) { sorry(e); } }
async function remove(name) { try { const a = await preset('delete', { name }); notice(P.deleted(name), { key: W.undo, do: () => preset('import', a.undo).catch(sorry), id: 'preset' }); } catch (e) { sorry(e); } }

function rename(name) {
  let to = name, wrong = null;
  const go = async s => { if (to.trim() === name) { s.close(name); return; } try { await preset('rename', { name, to: to.trim() }); s.close(to); } catch (e) { if (!(e instanceof Refused)) { sorry(e); return; } wrong = e.message; s.redraw(); } };
  sheet({ title: P.renameTitle(name), size: 'small', keys: s => [{ text: P.rename, main: true, do: () => go(s) }, { text: P.cancel, value: null }],
    view: s => html`<form onsubmit=${e => { e.preventDefault(); go(s); }}><input class="field" autofocus aria-label=${P.name} maxlength="60" autocomplete="off" value=${to} aria-invalid=${wrong ? 'true' : null} onfocus=${e => e.currentTarget.select()} oninput=${e => { to = e.currentTarget.value; if (wrong) { wrong = null; s.redraw(); } }}></form>${wrong && html`<p class="setting-note settings-note is-bad" role="alert">${sign('error')}<span>${wrong}</span></p>`}` });
}

// a file of the reader's own computer: the browser opens its dialog, the text goes to the server, which says what is in it before anything is taken
export function readFile(accept = '.json,application/json') {
  return new Promise(done => { const input = document.createElement('input'); input.type = 'file'; input.accept = accept; input.onchange = async () => { const f = input.files[0]; try { done(f ? { name: f.name, text: await f.text() } : null); } catch { done(null); notice(W.backup.unreadable, { bad: true }); } }; input.oncancel = () => done(null); input.click(); });
}
async function importFile() {
  const file = await readFile(); if (!file) return;
  let list; try { ({ presets: list } = await preset('import', { text: file.text, look: true })); } catch (e) { sorry(e); return; }
  const take = async (s, same) => { try { const a = await preset('import', { text: file.text, same }); s.close(true); notice(P.imported(a.names), { id: 'preset' }); } catch (e) { sorry(e); } }, twice = list.filter(p => p.exists);
  sheet({ title: P.importTitle, say: P.importSay, view: () => html`<div class="rows">${list.map(p => html`<div class="row"><span class="settings-row-words"><b>${p.name}</b><small>${p.holds}</small></span>${p.exists && html`<span class="settings-row-end">${P.exists(p.name)}</span>`}</div>`)}</div>`,
    keys: s => twice.length ? [{ text: P.importReplace, main: true, do: () => take(s, 'replace') }, { text: P.importKeep, do: () => take(s, 'both') }, { text: P.cancel, value: null }] : [{ text: P.importGo, main: true, do: () => take(s, 'replace') }, { text: P.cancel, value: null }] });
}
