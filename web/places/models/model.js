// One model: what it is good at and its one next step, its levels, its files and where they lie, its names in the API.
import { html, each } from '../../base/html.js';
import { store } from '../../base/store.js';
import { size, tokens } from '../../base/format.js';
import { address } from '../../base/address.js';
import { manages } from '../../base/known.js';
import { key, keyPair, link, dots, copyKey } from '../../parts/key.js';
import { toggle } from '../../parts/field.js';
import { help, menu } from '../../parts/overlay.js';
import { sign } from '../../parts/sign.js';
import { levelTable, newerWords } from './level.js';
import { busyLine } from './busy.js';
import { best, fits, whole, isUp, partDownload, folders, modelsFolder, driveOf, folderPath, shown, DOCS } from './data.js';
import * as do_ from './actions.js';
import { W } from './words.js';

const M = W.model, F = W.files, A = W.api;

export function oneModel(m) {
  const here = m.levels.filter(isUp), missing = m.here && m.missing.length > 0 && here.length > 0;
  return html`<article class="models-one" aria-label=${m.title}>
    <header class="models-head"><div class="models-name"><h1>${m.title}</h1>${m.good_at && html`<p>${m.good_at}</p>`}
      <p class="models-about">${(m.can.length > 0 || m.context) && html`<span>${M.can(m.can, m.context && tokens(m.context))}</span>`}${m.memory && html`<small>${m.memory}</small>`}${here.length > 1 && html`<small>${M.here(here.length, m.bytes)}</small>`}</p></div>${manages() && html`<div class="keys">${mainKey(m)}</div>`}</header>
    ${m.needs && html`<p class="models-needs">${M.needs(m.needs)}</p>`}
    ${missing && lacking(m)}
    ${missing && files(m, true)}
    ${busyLine()}
    <section class="panel models-levels fits-here">${levelTable(m)}</section>
    ${!missing && m.here && m.files.length > 0 && files(m, false)}
    ${m.levels.some(isUp) && api(m)}
    <footer class="models-foot">${m.here && link(M.settings, address('settings', 'generation', { model: m.id }))}${m.page && link(M.page, m.page)}${m.license && html`<span>${M.license('')}${m.license.url ? link(m.license.name, m.license.url) : m.license.name}${m.license.terms && html`. ${m.license.terms_url ? link(m.license.terms, m.license.terms_url) : m.license.terms}`}</span>`}${m.maker && html`<span>${M.maker(m.maker)}</span>`}</footer></article>`;
}

// the one next step, in amber: never more than one, and none when the model is loaded or on its way
function mainKey(m) {
  if (m.needs) return key(M.update, do_.update, { main: true });
  const coming = m.levels.some(l => l.download), loading = m.levels.some(l => ['loading', 'unloading'].includes(l.engine?.state));
  const e = store.engine; if (m.loaded || loading || e?.change?.model?.family === m.id) return null;
  if (e?.state === 'paused' && e.back?.family === m.id) return key(W.levels.keys.back, do_.comeBack, { main: true });
  if (m.missing.length && m.levels.some(isUp)) return null;                     // the banner says what is missing and carries the key
  const l = best(m), ready = m.levels.filter(x => x.state === 'ready');
  if (l) return keyPair(M.load(l.name), () => do_.load(l), at => menu(at, () => [...ready.filter(x => x !== l).map(x => ({ text: M.load(x.name), note: x.fit?.text, do: () => do_.load(x) })), ready.length > 1 && '-', { text: M.with, do: () => do_.loadWith(l) }], { align: 'end', label: M.other }), { main: true, label: M.other });
  if (coming) return null;
  const get = m.recommended ?? m.levels.find(x => x.state === 'available' && fits(x)); if (!get || get.state !== 'available') return null;
  return key(M.download(get.name), () => do_.getLevel(get), { main: true });
}

// a file that every level needs is not here: said first, with the places where it was looked for. Several of them come with one download, or out of one folder
function lacking(m) {
  const n = m.missing.length, one = n === 1, f = m.missing[0], sum = m.missing.reduce((a, f) => a + (f.bytes ?? 0), 0), level = m.levels.find(isUp), places = folders().filter(d => d.state === 'here').map(d => d.path);
  const coming = partDownload(m.id, f.role);
  return html`<div class="models-lack ${coming && 'is-coming'}" role="status">${sign(coming ? 'download' : 'error')}<p><b>${coming ? F.isComing(f.title, coming) : one ? F.missing(f.title, f.bytes) : F.missingMany(n, m.missing.map(x => `${x.title} (${size(x.bytes)})`))}</b> ${F.needs(one || !!coming)}${f.chosen && html` ${f.chosen.text}`} ${!coming && places.length > 0 && html`<span>${F.looked} ${places.map((p, i) => html`${i > 0 && ', '}${shown(p)}`)}</span>`}</p>
    ${manages() && !coming && html`<div class="keys">${one ? html`${key(M.part(f.title, f.bytes), () => do_.getPart(m.id, f), { main: true })}${key(M.choose, () => do_.chooseFile(m, f.role))}` : html`${key(M.parts(n, sum), () => do_.download({ model: level.id }, { title: level.name, always: true }), { main: true })}${key(M.folder, do_.addFolder)}`}</div>`}</div>`;
}

// ---- the files: what is needed, where each one was found, what is missing
function files(m, first) {
  // the model file of a level has a row here only when it lies elsewhere: those in the models folder are told by the table above
  const own = m.levels.filter(l => l.file && (l.file.by !== 'models_folder' || l.file.chosen || Object.keys(l.file.copies ?? {}).length)).map(l => ({ ...l.file, role: 'model', level: l, title: l.name, about: F.this, bytes: l.file.bytes ?? l.bytes }));
  const line = m.missing.length ? m.text : own.every(whole) ? F.complete : null;
  return html`<section class="panel models-files fits-here"><header class="panel-head"><h2>${F.title}</h2>${!first && html`<p>${line}</p>`}</header>
    <div class="rows">${each([...own, ...m.files], f => f.role + (f.level?.name ?? ''), f => fileRow(f, m))}</div></section>`;
}

export function fileRow(f, m) {
  const coming = f.level ? f.level.download : partDownload(m.id, f.role), bad = !whole(f) && (f.level ? ['damaged', 'incomplete'].includes(f.state) : f.needed && f.state !== 'copying'), id = f.level?.id ?? m.id, copies = Object.entries(f.copies ?? {});
  const where = whole(f) ? f.by === 'models_folder' ? F.models : f.by === 'program' ? F.program : shown(folderPath(f.path)) : f.text || F.none;
  const by = whole(f) && f.by === 'chosen' ? F.chosen : f.by === 'command_line' ? F.on_command_line : null;
  return html`<div class="row models-file" id=${'models-file-' + (f.level?.name ?? f.role)}>
    <span class="models-file-name"><b>${f.title}</b>${f.help && help({ title: f.title, text: [f.help], docs: DOCS[f.role] })}<small>${f.about}</small></span>
    <span class="models-file-size num">${size(f.bytes)}</span>
    <span class="models-file-where ${bad && !coming && 'is-bad'}"><span class="models-file-place">${coming && !whole(f) ? F.coming : where}</span>${by && html` <small>${by}</small>`}
      ${f.chosen && html`<small class="models-file-note">${whole(f) ? html`${f.chosen.text} ${f.chosen.found ? html`${F.found(folderPath(f.chosen.found))} ${link(F.use, () => do_.usePath(id, f.role, f.chosen.found))}` : F.meanwhile(f.by === 'models_folder' ? F.copyIn.models_folder : F.copyIn.other(folderPath(f.path)))}` : null}
        ${link(F.again, () => do_.chooseFile(m, f.role, f.level ?? null))} ${link(F.auto, () => do_.automatic(id, f.role))}</small>`}
      ${whole(f) && f.slow && html`<small class="models-file-note">${f.slow}</small>`}${f.newer && !f.level && html`<small class="models-file-note">${newerWords(store.catalog?.models?.[m.id]?.files?.[f.role]?.bytes ?? f.bytes, coming, () => do_.download({ model: m.id, role: f.role, newer: true }, { title: f.title, always: true }))}</small>`}
      ${copies.map(([path, c]) => html`<small class="models-file-note">${F.second(c.folder === modelsFolder()?.path ? F.inModels : driveOf(path) !== driveOf(f.path) ? F.on(driveOf(path)) : F.in(shown(folderPath(path))), size(c.bytes))} ${link(F.use, () => do_.usePath(id, f.role, path))} ${link(F.deleteIt, () => do_.remove({ paths: [path] }))}</small>`)}</span>
    <span class="keys">${!whole(f) && !coming && f.state === 'missing' && !f.needed && html`${key(F.get(f.bytes), () => do_.getPart(m.id, f), { small: true, label: `${F.get(f.bytes)}, ${f.title}` })}`}
      ${f.state === 'damaged' && !f.level && key(F.repair, () => do_.download({ model: m.id, role: f.role, repair: true }, { title: f.title }), { small: true, label: `${F.repair}, ${f.title}` })}${f.state === 'incomplete' && !f.level && key(W.levels.keys.resume, () => do_.download({ model: m.id, role: f.role, repair: true }, { title: f.title }), { small: true })}
      ${dots(() => fileMenu(f, m), F.more(f.title))}</span></div>`;
}
function fileMenu(f, m) {
  const T = W.levels.menu, what = f.level ? { model: f.level.id } : { model: m.id, role: f.role }, id = f.level?.id ?? m.id, here = whole(f);
  const items = [{ text: T.choose, do: () => do_.chooseFile(m, f.role, f.level ?? null) }, (f.by === 'chosen' || f.chosen) && { text: T.auto, do: () => do_.automatic(id, f.role) }, f.newer && { text: T.newer(f.bytes), note: F.newer, do: () => do_.download({ ...what, newer: true }, { title: f.title, always: true }) }, '-',
    here && do_.canShow() && { text: T.show, do: () => do_.show(f.path) }, f.path && { text: T.path, do: () => do_.copyPath(f.path) }, here && { text: T.verify, do: () => do_.verify(what, f.title) }, here && f.by !== 'program' && { text: T.move, do: () => do_.move(what, f.title) },
    (f.chosen?.path ?? f.path) && f.by !== 'models_folder' && f.by !== 'program' && { text: T.forget, do: () => do_.forget(f.chosen?.path ?? f.path) }, here && f.by !== 'program' && '-', here && f.by !== 'program' && { text: T.delete, danger: true, do: () => do_.remove(what) }].filter(Boolean);
  return items.filter((x, i) => x !== '-' || (i && i < items.length - 1 && items[i - 1] !== '-'));
}

// ---- the names under which programs ask for it, and which levels a request may load
function api(m) {
  const ready = m.levels.filter(isUp), presets = store.engine?.model?.family === m.id ? Object.keys(store.settings?.presets ?? {}).filter(p => p !== 'Auto') : [], FEW = 4;
  const means = m.levels.find(l => l.loaded) ?? best(m), all = [{ name: m.api, note: means ? A.means(means.name, means.loaded || means.used ? A.last : means.recommended ? A.recommended : A.fits) : A.last }, ...ready.flatMap(l => [{ name: l.api, note: A.exact }, l.nick && { name: l.nick, note: A.nick(l.name) }].filter(Boolean)), ...presets.map(p => ({ name: `${m.api}:${p}`, note: A.preset(p) }))], shown = Math.min(FEW, 1 + ready.length + ready.filter(l => l.nick).length), one = all.slice(0, all.length - shown < 2 ? all.length : shown), hidden = all.slice(one.length);
  return html`<section class="panel models-api fits-here"><div class="models-api-names"><h2>${A.title}</h2>${each(one, n => n.name, n => html`<div class="models-api-name"><code>${n.name}</code><small>${n.note}</small>${copyKey(n.name, { label: 'Copy ' + n.name })}</div>`)}
      ${hidden.length > 0 && html`<button type="button" class="link" aria-haspopup="menu" aria-expanded="false" onclick=${e => menu(e.currentTarget, () => hidden.map(n => ({ text: n.name, note: n.note, do: () => do_.copyName(n.name) })), { label: A.title })}>${A.all(hidden.length)}</button>`}</div>
    ${manages() && html`<div class="models-api-may"><h2>${A.request}</h2><p class="quiet-words">${A.help}</p><div class="models-api-levels">${each(ready, l => l.name, l => html`<label><span>${l.name}</span>${toggle(l.by_request, on => do_.mayLoad(l, on), { label: `${A.request}: ${l.name}` })}</label>`)}</div></div>`}</section>`;
}
