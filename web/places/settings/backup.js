// Backup: one file with everything the person has set up; before anything of it is replaced it says what would change; restore points and "Reset everything" with a way back.
import { html, each } from '../../base/html.js';
import { store } from '../../base/store.js';
import { get, post, download } from '../../base/api.js';
import { redraw } from '../../base/shell.js';
import { levelOf } from '../../base/known.js';
import { size, when, date } from '../../base/format.js';
import { tick } from '../../parts/field.js';
import { key } from '../../parts/key.js';
import { sign } from '../../parts/sign.js';
import { sheet, ask, notice, sorry } from '../../parts/overlay.js';
import { settle } from './data.js';
import { readFile } from './presets.js';
import { W } from './words.js';

const B = W.backup;
export const whole = ['backup'];
let known = null, asked = '';                    // { parts, points }: asked for once each time the subject is opened, and again after something was done here
const fetchPoints = () => get('v1/backup').then(a => { known = a; redraw(); }, sorry);
const fresh = () => { const visit = location.hash + (store.settings?.presets ? '' : '?'); if (asked !== visit) { asked = visit; fetchPoints(); } };
addEventListener('hashchange', () => { asked = ''; });

export function after() {
  fresh(); const points = known?.points;
  return html`<p>${B.move}</p><div class="settings-keys">${key(B.save, saveSheet)}${key(B.restore, restoreFile)}</div>
    <div class="settings-part-head"><h2 class="settings-part">${B.points}</h2><p>${B.pointsSay}</p></div>
    ${points && !points.length ? html`<p class="quiet-words">${B.noPoints}</p>` : html`<div class="rows points">${each(points, p => p.name, p => html`<div class="row"><span class="settings-row-words"><b>${p.text}</b><small>${when(p.created)}, BFuzed ${p.program}</small></span>${key(B.go, () => lookAt({ point: p.name }), { small: true, label: `${B.go}: ${p.text}` })}</div>`)}</div>`}
    <div class="settings-keys reset-all">${key(B.reset, resetAll)}<p>${B.resetSay}</p></div>`;
}

const today = () => { const d = new Date(), two = n => String(n).padStart(2, '0'); return `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())}`; };
function saveSheet() {
  // what is always in it, and what one has to ask for: the server knows its parts; one that is empty needs no question
  const name = `BFuzed-backup-${today()}.json`, all = known?.parts ?? [], asked = p => p.by_choice || p.secret, extra = all.filter(p => asked(p) && !p.empty), on = {};
  sheet({ title: B.save, view: s => html`<div class="settings-backup-part"><span>${tick(B.always, true, () => {}, { off: true })}<small>${store.server?.edition === 'studio' ? B.alwaysSay : B.alwaysPlain}</small></span><span>${B.isAlways}</span></div>
      ${extra.map(p => html`<div class="settings-backup-part"><span>${tick(p.title, !!on[p.key], v => { on[p.key] = v; s.redraw(); })}${p.secret && on[p.key] && html`<p class="setting-note settings-note is-warn">${sign('warning')}<span>${B.accessSay}</span></p>`}</span>${p.bytes && html`<span>${size(p.bytes)}</span>`}</div>`)}<p class="quiet-words">${B.file(name)}</p>`,
    keys: s => [{ text: B.saveGo, main: true, do: () => { const parts = all.filter(p => !asked(p) || on[p.key]); download(`v1/backup/file?parts=${parts.map(p => p.key).join(',')}&secrets=${parts.some(p => p.secret) ? 1 : 0}`, name); s.close(true); } }, { text: B.cancel, value: null }] });
}

async function restoreFile() { const f = await readFile(); if (f) lookAt({ text: f.text }); }
// what is inside, what each part would change, what does not fit here. Nothing happens before "Restore"
async function lookAt(what) {
  let a; try { a = await post('v1/backup/look', what); } catch (e) { sorry(e); return; }
  const parts = a.parts.filter(p => p.known !== false), on = Object.fromEntries(parts.map(p => [p.key, !p.error && !p.secret])), lines = c => c.now === null || c.now === undefined ? html`<b>${c.what}</b>: ${c.then}` : html`<b>${c.what}</b>: ${c.now} → ${c.then}`;
  const odd = [...parts.flatMap(p => [...(p.notes ?? []), ...(p.missing ?? []).map(m => B.missing(m.path))]), ...a.parts.filter(p => p.known === false).map(p => p.error ?? p.title)];
  // levels that were on the other computer and are not on this one: each with the way to it
  const absent = (a.models ?? []).map(id => ({ id, l: levelOf(id) })).filter(({ l }) => !l?.level.file).map(({ id, l }) => ({ id, name: l ? `${l.model.title} ${l.name}` : id.replace('/', ' '), bytes: l?.level.bytes }));
  sheet({ title: B.look, say: B.from(date(a.created), a.program, a.computer), side: B.keep, view: s => html`${parts.map(p => html`<div class="settings-backup-part"><span>${tick(p.title, on[p.key], v => { on[p.key] = v; s.redraw(); }, { off: !!p.error })}${p.error ? html`<small class="is-bad">${p.error}</small>` : p.changes.length > 0 && html`<details class="settings-backup-lines"><summary>${B.lines}</summary><ul>${p.changes.map(c => html`<li>${lines(c)}</li>`)}</ul></details>`}${p.secret && on[p.key] && html`<p class="setting-note settings-note is-warn">${sign('warning')}<span>${B.accessSay}</span></p>`}</span><span>${p.changes.length ? B.changes(p.changes.length) : B.nothing}</span></div>`)}
      ${(odd.length > 0 || absent.length > 0 || a.edited) && html`<div class="settings-backup-odd">${a.edited && html`<p>${B.edited}</p>`}${odd.map(t => html`<p>${t}</p>`)}${absent.map(m => html`<p>${B.was(m.name)} ${m.bytes > 0 && html`<button type="button" class="link" onclick=${() => { s.close(null); location.hash = `#models/${m.id.split('/')[0]}`; }}>${B.download(size(m.bytes))}</button>`}</p>`)}</div>`}`,
    keys: s => [{ text: B.restoreGo, main: true, off: !parts.some(p => on[p.key]), do: async () => { try { const r = await post(what.point ? 'v1/backup/back' : 'v1/backup/restore', { ...what, parts: Object.keys(on).filter(k => on[k]) }); s.close(true); settle(); fetchPoints(); notice(B.restored, { key: W.undo, do: () => back(r.point), id: 'backup' }); } catch (e) { sorry(e); } } }, { text: B.cancel, value: null }] });
}
const back = async point => { try { await post('v1/backup/back', { point }); settle(); fetchPoints(); } catch (e) { sorry(e); } };

async function resetAll() {
  if (await ask({ title: B.resetAsk, text: B.resetSay, keys: [{ text: B.resetGo, main: true, danger: true, value: true }, { text: B.resetKeep, value: null }] })) try { const r = await post('v1/reset', { parts: [] }); settle(); fetchPoints(); notice(B.wasReset, { key: W.undo, do: () => back(r.point), id: 'backup' }); } catch (e) { sorry(e); }
}
