// The table of levels: which one fits, how close it is to the original, how fast, and the one key that belongs to it. A row is the same everywhere it is shown.
import { html, each } from '../../base/html.js';
import { store } from '../../base/store.js';
import { size, speed, percent, none, DASH } from '../../base/format.js';
import { fitBar } from '../../parts/bar.js';
import { key, link, dots } from '../../parts/key.js';
import { fuse } from '../../parts/sign.js';
import { help } from '../../parts/overlay.js';
import { way } from '../../parts/way.js';
import { errorWords } from '../../parts/reports.js';
import { standing, scale, fitWords, together, part } from './data.js';
import * as do_ from './actions.js';
import { W } from './words.js';

const L = W.levels, M = L.menu;
const DO = { load: do_.load, unload: do_.unload, stop: do_.stop, download: do_.getLevel, update: do_.update, resume: do_.resumeFile, repair: do_.repair, stay: do_.stay, comeBack: do_.comeBack };

// tokens a second: measured here, or ours with a "~"; never a guess
export const speedText = s => !s || none(s.value) ? DASH : (s.measured ? '' : '~') + speed(s.value);
export const speedTip = s => !s || none(s.value) ? null : s.measured ? L.here : L.ours(s.gpu);

export const levelKey = (l, m, s = standing(l), more = {}) => s.key && key(s.key.text, () => s.key.what === 'part' ? do_.getPart(m.id, m.files.find(f => f.role === s.key.role)) : DO[s.key.what](l), { small: true, label: `${s.key.text}, ${l.title}`, ...more });

const LOST = ['away', 'no_answer', 'no_right', 'gone'];                             // chosen, and not to be had at the moment
// what stands behind the three dots
export function levelMenu(l, m) {
  const f = l.file, path = f?.path, here = ['ready', 'part_missing'].includes(l.state), copy = Object.entries(f?.copies ?? {})[0], outside = path && f.by !== 'models_folder', missing = l.missing[0] && m.files.find(x => x.role === l.missing[0]);
  const items = [], change = store.engine?.change;
  if (change && (l.loaded || change.model?.id === l.id)) items.push({ text: M.now, note: M.nowText, do: do_.changeNow });
  if (l.download) items.push({ text: M.show_download, do: () => { location.hash = '#models/downloads'; } });
  if (l.state === 'available') items.push(!l.download && { text: M.command, do: () => do_.copyCommand(l) }, { text: M.choose, do: () => do_.chooseFile(m, 'model', l) });
  if (missing) items.push({ text: M.choose, note: missing.title, do: () => do_.chooseFile(m, missing.role) });
  if (l.state === 'ready' && !change) items.push({ text: M.with, do: () => do_.loadWith(l) });
  if (f?.newer) items.push({ text: M.newer(newerBytes(l, m)), note: L.newer, do: () => do_.newer(l) });
  if (here || l.state === 'damaged' || l.state === 'incomplete') items.push('-', do_.canShow() && { text: M.show, do: () => do_.show(path) }, { text: M.path, do: () => do_.copyPath(path) }, here && { text: M.verify, do: () => do_.verify({ model: l.id }, l.name) }, here && { text: M.name, note: l.nick ?? l.api, do: () => do_.nameIt(l) });
  if (copy) items.push('-', { text: M.use, note: copy[0], do: () => do_.usePath(l.id, 'model', copy[0]) }, { text: M.copy, note: size(copy[1].bytes), danger: true, do: () => do_.remove({ paths: [copy[0]] }) });
  if (here || LOST.includes(l.state)) items.push('-', { text: M.other, do: () => do_.chooseFile(m, 'model', l) }, (f?.by === 'chosen' || f?.chosen) && { text: M.auto, do: () => do_.automatic(l.id, 'model') }, here && { text: M.move, do: () => do_.move({ model: l.id }, l.name) });
  if (outside || LOST.includes(l.state)) items.push({ text: M.forget, do: () => do_.forget(f.chosen?.path ?? path) });
  if (path && !LOST.includes(l.state)) items.push('-', { text: M.delete, danger: true, do: () => do_.remove({ model: l.id }) });
  const clean = items.filter(Boolean); while (clean[0] === '-') clean.shift(); while (clean.at(-1) === '-') clean.pop();
  return clean.filter((x, i) => x !== '-' || clean[i - 1] !== '-');
}

// a newer file of what is here: said where one sees it, not only in the menu
export const newerWords = (bytes, coming, get) => html`<span class="models-newer">${L.newer}. ${coming ? L.coming(percent(part(coming))) : link(M.newer(bytes), get)}</span>`;
const newerBytes = (l, m) => store.catalog?.models?.[m.id]?.levels?.[l.name]?.bytes ?? l.bytes;

export function levelRow(l, m, s) {
  const st = standing(l), items = levelMenu(l, m), copy = st.twice, f = st.why, speed = l.fit?.word === 'too_large' ? null : l.speed;       // a level that does not run here has no speed
  // one line below the row, across all columns: why it did not load, else the name the user has given it, why it is the recommended one, and that there is a newer file
  const more = f ? html`<b class="is-bad">${f.message}</b> ${(f.keys ?? []).map(k => way(k))} ${f.file && errorWords(f.file)}` : l.nick || l.recommended || l.file?.newer ? html`${l.nick && html`<span class="models-nick">${L.nick} <code>${l.nick}</code></span> `}${l.recommended && html`<span>${L.recommended(l.recommended)}</span> `}${l.file?.newer && newerWords(newerBytes(l, m), l.download, () => do_.newer(l))}` : null, fresh = l.fresh && m.levels.some(x => !x.fresh);          // of a new model every level is new: its word in the list says it
  return html`<tr class="models-level ${l.loaded && 'is-loaded'} ${st.dim && 'is-dim'} ${more && 'is-told'}" role="row" id=${'models-level-' + l.name}>
      <td role="cell" class="models-fuse"><span class="only-read">${l.name}</span>${fuse(l.number, st.fuse, { size: 'l', done: st.done ?? 0 })}</td>
      <td role="cell" class="num models-size">${size(l.bytes)}</td><td role="cell" class="num models-match ${(!l.match || l.match === 'lossless') && 'is-lossless'}">${l.match ?? DASH}</td>
      <td role="cell" class="models-fit">${l.fit ? s ? fitBar(s.bar(l.fit), fitWords(l.fit)) : fitWords(l.fit) : html`<span class="quiet-words">${DASH}</span>`}</td>
      <td role="cell" class="num models-speed" data-tip=${speedTip(speed)}><b>${speedText(speed)}</b><small> tokens/s</small></td>
      <td role="cell" class="models-state ${st.bad && 'is-bad'}">${st.words && html`<span class=${st.strong && 'is-strong'} data-tip=${copy ? L.twice(l.file.path, copy) : null}>${together(st.words)}</span>`}${st.sub && html`<small>${st.sub}</small>`}${fresh && html`<small class="is-new">${W.shelf.fresh}</small>`}</td>
      <td role="cell" class="models-keys"><span class="keys">${st.key?.what !== 'part' && levelKey(l, m, st)}${items.length ? dots(() => levelMenu(l, m), L.keys.more(l.name)) : html`<i class="models-nodots"></i>`}</span></td></tr>
    ${more && html`<tr class="models-why" role="row"><td role="cell" colspan="7">${more}</td></tr>`}`;
}

export function levelTable(m) {
  const s = scale(m.levels), line = s?.line;
  return html`<table class="table models-table" role="table" aria-label=${L.title}>
    <thead role="rowgroup"><tr role="row"><th role="columnheader" scope="col" class="models-fuse"><span class="models-help">${L.title} ${help(L.help)}</span></th><th role="columnheader" scope="col" class="num models-size">${L.size}</th><th role="columnheader" scope="col" class="num models-match"><span class="models-help">${L.match} ${help(L.matchHelp(m.closeness))}</span></th>
      <th role="columnheader" scope="col" class="models-fit"><span class="models-fit-head" style=${line ? `--line:${line.toFixed(4)}` : null}><span class="models-help">${L.fit} ${help(L.fitHelp)}</span>${line && html`<span class="fit-mark">${L.line}</span>`}</span></th>
      <th role="columnheader" scope="col" class="num models-speed"><span class="models-help">${L.speed} ${help(L.speedHelp(m.how))}</span></th><th role="columnheader" scope="col" class="models-state">${html`<span class="only-read">${L.state}</span>`}</th><th role="columnheader" scope="col" class="models-keys"></th></tr></thead>
    <tbody role="rowgroup">${each(m.levels, l => l.name, l => levelRow(l, m, s))}</tbody></table>`;
}
