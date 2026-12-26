// Where BFuzed looks for model files, in this order: the models folder, the other folders, files that were chosen one by one. The sheet of the place Models and the subject "Folders and downloads"
// of the settings draw the same function. Taking a folder off the list never deletes a file.
//   folderRows({ again })      topic library; again: draws the surrounding part anew (while a folder is being dragged)
import { html, each } from '../../base/html.js';
import { post } from '../../base/api.js';
import { redraw, style } from '../../base/shell.js';
import { menu, notice } from '../../parts/overlay.js';
import { act } from '../../parts/act.js';
import { key } from '../../parts/key.js';
import { model, folders, chosen, modelsFolder, shown } from './data.js';
import { choosePath } from './picker.js';
import * as do_ from './actions.js';
import { W } from './words.js';

await style('web/places/models/sheets.css');

const F = W.folders;
let from = null, over = null;                    // the folder that is being dragged, and the one it is over

export const setFolders = list => act('v1/library/folders', { set: list });
export async function changeModelsFolder() {
  const old = modelsFolder()?.path, path = await choosePath({ want: 'folder', start: old, take: path => post('v1/library/models_folder', { path }) });
  if (path && path !== old) notice(F.changed(path, old));
}
async function move(list, i, to, focus) {
  if (to < 0 || to >= list.length || to === i) return;
  const next = [...list]; next.splice(to, 0, ...next.splice(i, 1));
  if (await setFolders(next) && focus) requestAnimationFrame(() => [...document.querySelectorAll('.models-folder-grip')].filter(g => g.offsetParent)[to]?.focus());
}
const remove = async (list, path) => { if (await setFolders(list.filter(p => p !== path))) notice(F.removed(path), { key: F.undo, do: () => setFolders(list) }); };

const row = (title, text, keys, more = {}) => html`<div class="row models-folder">${more.grip}<span class="models-folder-text"><b>${shown(title)}</b><small class=${more.bad && 'is-bad'}>${text}</small>${more.note && html`<small>${more.note}</small>`}</span><span class="keys">${keys}</span></div>`;
// the name stands above already: "Does not answer."
const alone = f => { const t = f.text ?? '', rest = t.startsWith(f.path) ? t.slice(f.path.length).trim() : t; return rest && rest[0].toUpperCase() + rest.slice(1); };
const open = f => do_.canShow() && f?.state === 'here' && key(F.open, () => do_.show(f.path), { small: true, label: `${F.open}: ${f.path}` });

export function folderRows({ again = redraw } = {}) {
  const all = folders(), home = all.find(f => f.models), rest = all.filter(f => !f.models), files = chosen(), list = rest.map(f => f.path);
  const grip = (f, i) => html`<button type="button" class="models-folder-grip" draggable="true" aria-label=${`${f.path}: ${F.order}`} aria-haspopup="menu" aria-expanded="false" data-tip=${F.drag}
    onclick=${e => menu(e.currentTarget, () => [i > 0 && { text: F.up, do: () => move(list, i, i - 1, true) }, i < list.length - 1 && { text: F.down, do: () => move(list, i, i + 1, true) }], { label: F.order })} ondragstart=${e => { from = i; e.dataTransfer.effectAllowed = 'move'; e.dataTransfer.setData('text/plain', f.path); }} ondragend=${() => { from = over = null; again(); }}
    onkeydown=${e => { const step = { ArrowUp: -1, ArrowDown: 1 }[e.key]; if (step) { e.preventDefault(); move(list, i, i + step, true); } }}><i></i></button>`;
  return html`<section class="models-places"><h3>${F.models}</h3><div class="rows">${home && row(home.path, home.state === 'here' ? F.here(home.text, home.free) : home.text, html`${open(home)}${!home.fixed && key(F.change, changeModelsFolder, { small: true })}`, { bad: !['here', 'looking'].includes(home.state), note: home.fixed && F.fixed })}</div>
    <h3>${F.others}</h3>${!rest.length && html`<p class="quiet-words">${F.empty}</p>`}
    <div class="rows">${each(rest, f => f.path, (f, i) => html`<div class="models-folder-drop ${over === i && from !== null && from !== i && 'is-over'}" ondragover=${e => { if (from === null) return; e.preventDefault(); if (over !== i) { over = i; again(); } }} ondrop=${e => { e.preventDefault(); const a = from; from = over = null; if (a !== null) move(list, a, i); again(); }}>
      ${row(f.path, alone(f), html`${open(f)}${key(F.remove, () => remove(list, f.path), { small: true, label: `${F.remove}: ${f.path}` })}`, { grip: rest.length > 1 && grip(f, i) })}</div>`)}</div>
    ${files.length > 0 && html`<h3>${F.chosen}</h3><div class="rows">${each(files, f => f.path, f => { const m = model(f.model), l = f.level ? m.levels.find(l => l.name === f.level) : null, id = l?.id ?? m.id;
      return row(f.path, [f.title, f.text?.replace(': ' + f.path, '')].filter(Boolean).join('. '), html`${key(F.change, () => do_.chooseFile(m, f.role, l), { small: true, label: `${F.change}: ${f.title}` })}${key(F.auto, () => do_.automatic(id, f.role), { small: true, label: `${F.auto}: ${f.title}` })}`); })}</div>`}</section>`;
}
