// Choosing a file or a folder. In Studio the dialog of Windows; in a browser a sheet of our own: drives, folders, the files that belong to models, and a field for a path that is typed or pasted.
//   await choosePath({ want: 'file' | 'folder' | 'any', role, model, level, ends, title, say, start, need, take })  ->  the path, or null
// ends: ['safetensors'] files with these ends are listed as well (an adapter, a program); without it only those that belong to models. take(path) may refuse (it throws): then the sheet stays and says why, and the next try is one click away. role 'ple' of model m: only such a file fits, it stands on top. need: so many bytes shall find room there, and the drives that have it come first.
import { html, each } from '../../base/html.js';
import { get } from '../../base/api.js';
import { style } from '../../base/shell.js';
import { size } from '../../base/format.js';
import { inStudio, choose } from '../../base/studio.js';
import { sheet, sorry } from '../../parts/overlay.js';
import { sign } from '../../parts/sign.js';
import { modelsFolder, shown } from './data.js';
import { W } from './words.js';

const P = W.picker;
const titleOf = ({ want, role, model, level, title }) => title ?? (want === 'folder' ? P.folder : want === 'any' || !model ? P.any : role === 'model' ? P.model(level?.title ?? model.title) : P[role]?.(model?.title) ?? P.part(model.files?.find(f => f.role === role)?.title ?? role, model.title));
const clean = path => path.trim().replace(/^"+|"+$/g, '');
// the name of a folder: the last piece of its path, or the drive itself
const nameOf = path => path.replace(/[\\/]+$/, '').split(/[\\/]/).pop() || path;
const bare = path => (path ?? '').replace(/[\\/]+$/, ''), same = (a, b) => !!b && bare(a).toLowerCase() === bare(b).toLowerCase(), above = path => bare(path).replace(/[^\\/]+$/, '');
const finger = matchMedia('(pointer: coarse)');     // there the field would call the keyboard, and that covers the list
const join = (folder, name) => folder.replace(/[\\/]$/, '') + (folder.includes('/') && !folder.includes('\\') ? '/' : '\\') + name;

export async function choosePath(o) {
  if (inStudio) {
    const kinds = [{ name: o.ends ? titleOf(o) : 'BFuzed', ends: o.ends ?? ['bfuzed', 'safetensors', 'model', 'json'] }];
    const paths = await choose({ what: o.want === 'folder' ? 'folder' : 'file', title: titleOf(o), start: o.start ?? modelsFolder()?.path, kinds }), path = paths?.[0] ?? null;
    if (!path) return null;
    try { await o.take?.(path); return path; } catch (e) { sorry(e); return null; }
  }
  return ours(o);
}

async function ours(o) {
  await style('web/places/models/sheets.css');
  const wanted = (o.role ? `&for=${encodeURIComponent(`${o.level?.id ?? o.model.id}:${o.role}`)}` : '') + (o.ends ? `&ends=${encodeURIComponent(o.ends.join(','))}` : '');
  let at = null, picked = null, wrong = null, lost = false, turn = 0, busy = false, slow = false;       // lost: it is the path that is wrong, not the file
  // begins: the folder it should begin in. When that is not there (yet), it is the nearest one above it, and nobody has done anything wrong
  const open = async (path, begins = false) => {
    const mine = ++turn, late = setTimeout(() => { if (mine === turn) { slow = true; s.redraw(); } }, 600); let answer;
    try { answer = await get('v1/files?path=' + encodeURIComponent(path ?? '') + wanted); } catch (e) { answer = { ...at, ok: false, text: e.message }; }
    clearTimeout(late); if (mine !== turn) return; slow = false;
    if (answer.ok === false && begins && path) return open(answer.reason === 'no_answer' ? '' : above(path), true);
    if (answer.ok === false) { wrong = answer.text; lost = true; at = { ...at, drives: answer.drives ?? at?.drives ?? [] }; s.redraw(); return; }
    if (o.ends) { const fits = answer.files.filter(f => f.fits); answer = { ...answer, others: answer.others + answer.files.length - fits.length, files: fits }; }       // an adapter, a program: the model files beside it are only in the way
    at = answer; wrong = null; lost = false; picked = answer.picked ?? null; s.redraw(); requestAnimationFrame(() => s.node.querySelector('.picker-list')?.scrollTo(0, 0));
  };
  const use = async path => {
    if (busy) return; busy = true;
    try { await o.take?.(path); s.close(path); } catch (e) { wrong = e.message; lost = false; s.redraw(); } finally { busy = false; }
  };
  const file = () => picked && at?.path ? join(at.path, picked) : null, folderToo = o.want !== 'file', short = d => !!o.need && !d.away && d.free !== null && d.free < o.need;
  const taken = () => file() ?? (folderToo ? at?.path || null : null);       // what the main key takes. The second Enter behind a typed path does the same
  const drives = () => { const all = at?.drives ?? []; return o.need ? [...all].sort((a, b) => (short(a) || !!a.away) - (short(b) || !!b.away)) : all; };
  const move = e => {
    const step = { ArrowDown: 1, ArrowUp: -1 }[e.key]; if (!step) return;
    const all = [...e.currentTarget.querySelectorAll('button')], to = all[Math.max(0, Math.min(all.length - 1, all.indexOf(document.activeElement) + step))]; e.preventDefault(); to?.focus();
  };
  const s = sheet({
    title: titleOf(o), say: o.say ?? (o.want === 'any' ? P.anySay : null), size: 'wide models-picker',
    view: () => {
      const home = modelsFolder(), here = at?.path ?? '', drive = d => here.toUpperCase().startsWith(d.path.toUpperCase());
      return html`<div class="picker">
        <form class="picker-path" onsubmit=${e => { e.preventDefault(); const p = clean(e.target.path.value); if (p) open(p); }}><input type="text" class="field" name="path" aria-label=${P.path} placeholder=${P.path} spellcheck="false" autocomplete="off" value=${file() ?? here} aria-invalid=${lost ? 'true' : null} onkeydown=${e => { if (e.key === 'Enter' && taken() && same(clean(e.currentTarget.value), taken())) { e.preventDefault(); use(taken()); } }}><button class="key">${P.go}</button></form>
        ${wrong && html`<p class="models-picker-wrong" role="alert">${wrong}</p>`}
        <nav class="picker-drives" aria-label=${P.drives}>
          ${home && html`<button type="button" class="models-picker-drive" aria-current=${here === home.path ? 'true' : null} onclick=${() => open(home.path)}>${sign('folder')}<span>${P.home}</span></button>`}
          ${each(drives(), d => d.path, d => html`<button type="button" class="models-picker-drive" disabled=${!!d.away} aria-current=${drive(d) && here !== home?.path ? 'true' : null} onclick=${() => open(d.path)}>${sign('drive')}<span>${d.name}</span><small>${d.away ? P.away : d.free === null || d.free === undefined ? '' : short(d) ? P.short(d.free) : P.free(d.free)}</small></button>`)}</nav>
        <div class="picker-list" tabindex="-1" autofocus=${finger.matches} aria-busy=${slow ? 'true' : null} onkeydown=${move}>
          ${slow && html`<p class="models-picker-note" role="status">${P.slow}</p>`}
          ${at?.up !== null && at?.up !== undefined && html`<button type="button" class="picker-file is-up" onclick=${() => open(at.up)}>${sign('up')}<span>${P.up} ${at.up ? nameOf(at.up) : P.drives.toLowerCase()}</span></button>`}
          ${each(at?.folders ?? [], f => f, f => html`<button type="button" class="picker-file" onclick=${() => open(join(at.path, f))}>${sign('folder')}<span>${f}</span></button>`)}
          ${each(at?.files ?? [], f => f.name, f => html`<button type="button" class="picker-file ${f.fits ? 'is-ours' : 'is-dim'}" aria-pressed=${picked === f.name} disabled=${o.want === 'folder'} onclick=${() => { picked = f.name; wrong = null; s.redraw(); }} ondblclick=${() => use(join(at.path, f.name))}>${sign('file')}<span>${f.name}<em>${f.text}</em></span><small>${size(f.bytes)}</small></button>`)}
          ${at && !at.path && !at.folders?.length && html`<p class="models-picker-note">${P.start}</p>`}
          ${at?.path && !at.folders.length && !at.files.length && !at.others && html`<p class="models-picker-note">${P.empty}</p>`}
          ${at?.others > 0 && o.want !== 'folder' && html`<p class="models-picker-note">${P.others(at.others, !!o.ends)}</p>`}</div></div>`;
    },
    keys: () => [
      file() ? { text: o.want === 'any' ? P.addFile : P.useFile, main: true, do: () => use(file()) } : folderToo ? { text: o.want === 'any' ? P.addFolder : P.useFolder, main: true, off: !at?.path, do: () => use(at.path) } : { text: P.useFile, main: true, off: true },
      { text: P.cancel, value: null }],
    side: () => shown(file() ?? (folderToo ? at?.path : '')),
  });
  open(o.start ?? modelsFolder()?.path ?? '', true);
  return s.done;
}
