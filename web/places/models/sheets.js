// The sheets of the place Models: before a download, deleting, folders, what "Add from disk" has found, files that cannot be used, moving, a speed limit of one's own.
// Each one says everything that matters before the key is pressed, and stays true while it is open.
import { html, each } from '../../base/html.js';
import { store } from '../../base/store.js';
import { post } from '../../base/api.js';
import { style } from '../../base/shell.js';
import { size, names, count } from '../../base/format.js';
import { sheet, notice, sorry, help } from '../../parts/overlay.js';
import { act } from '../../parts/act.js';
import { key, link, copyKey } from '../../parts/key.js';
import { toggle, field } from '../../parts/field.js';
import { fuse, sign } from '../../parts/sign.js';
import { model, folders, others, modelsFolder, folderPath, fileName, driveOf, isUp, whole, fitWords, shown, idOf, DOCS } from './data.js';
import { choosePath } from './picker.js';
import { folderRows } from './folders.js';
import * as do_ from './actions.js';
import { W } from './words.js';

await style('web/places/models/sheets.css');

const S = W.sheet, D = W.delete, F = W.folders, A = W.added, O = W.other, V = W.move, T = W.tray, N = W.name;
const familyOf = id => model((id ?? '').split('/')[0]);

// parts that belong to all levels, in the words of a sentence: "the PLE and the draft model"
const partNames = files => names(files.map(f => D.part[f.role] ?? 'the ' + f.title));

// ---------------------------------------------------------------- before a download: parts, sum, folder, room. It opens only when there is something to know
export async function beforeDownload(wanted, plan, title) {
  const m = familyOf(wanted.model), full = plan.model?.level ? `${m.title} ${plan.model.level}` : `${title ?? plan.files?.[0]?.title} of ${m.title}`, optional = plan.files.filter(f => f.optional && !f.there), off = new Set();
  const fit = m.levels.find(l => l.name === plan.model?.level)?.fit, tooLarge = fit?.word === 'too_large';
  let folder = plan.folder, after = !tooLarge && store.engine?.state === 'none', busy = false, turn = 0;          // the first model: whoever fetches it wants to use it
  const ask = async () => {
    const mine = ++turn; busy = true; s.redraw();
    try { const next = await post('v1/downloads/plan', body()); if (mine === turn) plan = next; } catch (e) { sorry(e); } finally { if (mine === turn) { busy = false; s.redraw(); } }
  };
  const body = () => ({ ...wanted, ...(optional.length && { parts: optional.filter(f => !off.has(f.role)).map(f => f.role) }), ...(folder !== modelsFolder()?.path && { folder }) });
  const elsewhere = async () => { const path = await choosePath({ want: 'folder', start: folder, need: plan.to_fetch }); if (path) { folder = path; ask(); } };
  const why = f => f.role === 'model' ? f.about ?? S.level : f.there ? S.there : f.by ? S.by : f.optional ? S.optional : f.role === 'ple' ? S.ple : f.about;
  // what was chosen stands first, below it what it needs
  const list = () => plan.files.filter(f => f.role !== 'tokenizer' || !f.there).sort((a, b) => (b.role === 'model') - (a.role === 'model')), helpOf = f => { const text = m.files.find(x => x.role === f.role)?.help; return text && help({ title: f.title, text: [text], docs: DOCS[f.role] }); };
  const s = sheet({
    title: S.get(full), say: tooLarge ? null : fitWords(fit) || null, topics: ['downloads', 'library'], size: 'models-before',
    view: () => {
      const d = plan.drive, bad = plan.problems?.[0], rest = d && d.total ? (d.total - d.free) / d.total : 0, takes = d && d.total ? Math.min(plan.to_fetch / d.total, 1 - rest) : 0, level = plan.model?.level;
      return html`<table class="bill"><tbody>${each(list(), f => f.role + f.title, f => { const on = !off.has(f.role), mine = !f.there && !f.by; return html`<tr class=${!mine && 'is-there'}><td><span class="models-before-name">${f.optional && mine
          ? html`<label class="tick"><input type="checkbox" checked=${on} onchange=${e => { if (e.currentTarget.checked) off.delete(f.role); else off.add(f.role); ask(); }}><span>${f.title}</span></label>` : html`<b>${f.title}</b>`}${helpOf(f)}</span><small>${why(f)}</small></td><td>${mine && (!f.optional || on) ? size(f.bytes - (f.have ?? 0)) : mine ? html`<span class="is-off">${size(f.bytes)}</span>` : sign('tick')}</td></tr>`; })}
          ${plan.files.filter(f => !f.there && !f.by).length > 1 && html`<tr class="is-sum"><td>${S.together}</td><td>${size(plan.to_fetch)}</td></tr>`}</tbody></table>
        <div class="models-before-folder"><div class="device"><b>${S.folder}</b><span>${shown(folder)} ${link(S.change, elsewhere)}</span></div>
          ${d?.total && html`<div class="tube thin" role="img" aria-label=${d.free !== null ? S.free(d.name, d.free, Math.max(0, d.after)) : d.name}><i class="fill fill-others" style="--from:0;--part:${rest.toFixed(4)}"></i>${!bad && html`<i class="fill fill-weights" style="--from:${rest.toFixed(4)};--part:${Math.max(takes, .006).toFixed(4)}"></i>`}</div>`}
          ${bad ? html`<p class="models-before-bad" role="alert">${sign('error')}<span>${bad.text}</span></p>` : d && d.free !== null && html`<p class="quiet-words">${S.free(d.name, d.free, d.after)}</p>`}
          ${tooLarge && html`<p class="models-before-note">${sign('warning')}<span>${S.tooLarge}</span></p>`}
          ${(plan.notes ?? []).map(n => html`<p class="models-before-note">${sign('warning')}<span>${n.text}</span></p>`)}</div>
        ${level && !tooLarge && html`<label class="models-before-load"><span><b>${S.load}</b><small>${S.loadHelp(!!store.engine?.loaded)}</small></span>${toggle(after, on => { after = on; }, { label: S.load })}</label>`}`;
    },
    keys: () => plan.problems?.length ? [{ text: S.elsewhere, main: true, do: elsewhere }, { text: S.cancel, value: null }]
      : [{ text: S.download + ' ' + size(plan.to_fetch), main: true, off: busy, do: async () => { if (await do_.begin({ ...body(), load_after: after }, plan.model?.level ?? title, plan.to_fetch)) s.close(true); } }, { text: S.cancel, value: null }],
    side: () => m.license && html`${S.license} ${link(m.license.name, m.license.url)}${m.license.terms && html`<br>${m.license.terms_url ? link(m.license.terms, m.license.terms_url) : m.license.terms}`}`,
  });
  return !!await s.done;
}

// ---------------------------------------------------------------- deleting: one question with everything in it. The only place where a file goes for good
export async function deleteSheet(what) {
  const get = async b => { try { return await post('v1/library/delete/plan', b); } catch (e) { sorry(e); return null; } };
  const m = what.model ? familyOf(what.model) : null, level = what.model?.includes('/') && !what.role ? m.levels.find(l => l.id === what.model) : null, one = await get(what); if (!one) return;
  if (one.ok === false) { notice(one.text, { bad: true }); return; }
  const everything = level ? await get({ model: m.id }) : null, more = everything && everything.files.length > one.files.length, shared = m ? m.files.filter(f => whole(f) && f.path) : [], last = level && m.levels.filter(isUp).length < 2;
  const copies = Object.keys((level ? level.file : m?.files.find(f => f.role === what.role))?.copies ?? {}).filter(p => !one.files.some(f => f.path === p));
  let all = false;
  const plan = () => all ? everything : one, running = Object.keys(store.work?.running ?? {}).length, outside = one.files.some(f => f.outside), name = level ? level.title : one.files.length === 1 ? (/ of /.test(one.files[0].title) ? 'the ' : '') + one.files[0].title : m?.title ?? fileName(one.files[0]?.path), sharedBytes = shared.reduce((a, f) => a + f.bytes, 0);
  const levels = new Set(everything?.files.filter(f => f.role === 'model').map(f => f.title)).size, rest = everything ? [`${levels} level${levels === 1 ? '' : 's'}`, ...shared.map(f => (D.part[f.role] ?? f.title).replace(/^the /, ''))].join(', ') : '';
  const s = sheet({
    title: D.title(name), topics: ['engine', 'work'],
    view: () => { const p = plan(); return html`${!all && one.files.map(f => html`<p class="models-delete-path">${shown(f.path)}</p>`)}
      ${p.loaded && html`<p class="models-delete-say"><b>${D.loaded}</b> ${D.unloads(running)}</p>`}
      ${!all && one.breaks?.length > 0 && what.role && html`<p class="models-delete-say">${D.breaks(one.breaks.map(b => b.replace(m.title + ' ', '')), m.files.find(f => f.role === what.role)?.title ?? '')}</p>`}
      ${more && html`<div class="models-delete-which" role="radiogroup" aria-label=${D.title(name)}>
        <label class="choice"><input type="radio" name="which" checked=${!all} onchange=${() => { all = false; s.redraw(); }}><span class="choice-text"><b>${D.only}</b>${shared.length > 0 && html`<small>${last ? D.keepsLast(partNames(shared), sharedBytes) : D.keeps(partNames(shared))}</small>`}</span><span class="choice-end">${size(one.bytes ?? one.frees)}</span></label>
        <label class="choice"><input type="radio" name="which" checked=${all} onchange=${() => { all = true; s.redraw(); }}><span class="choice-text"><b>${D.all}</b><small>${rest}</small></span><span class="choice-end">${size(everything.bytes ?? everything.frees)}</span></label></div>`}
      ${outside && !all && html`<p class="models-delete-say">${D.outside}</p>`}${copies.length > 0 && !all && html`<p class="models-delete-say">${D.stays} <span class="quiet-words">${shown(folderPath(copies[0]))}</span></p>`}${p.bytes > 0 && p.frees < p.bytes && html`<p class="models-delete-say">${D.second(p.frees)}</p>`}<p class="quiet-words">${m ? D.forever : D.foreverOther}</p>`; },
    keys: () => [outside && !all && one.files.length === 1 && { text: D.list, main: true, do: async () => { s.close(); do_.forget(one.files[0].path); } }, { text: D.yes(plan().bytes ?? plan().frees), danger: true, do: async () => {
      const p = plan(), a = await act('v1/library/delete', { paths: p.files.map(f => f.path), ...(p.loaded && { when: 'idle' }) }); if (a) { s.close(); notice(D.done(p.frees, a.drive ?? p.drive)); }
    } }, { text: D.keep, value: null }],
  });
}

// ---------------------------------------------------------------- folders: where BFuzed looks, in this order
export function foldersSheet() {
  const add = async want => (await import('./disk.js'))[want === 'file' ? 'addFile' : 'addFolder']();
  return sheet({
    title: F.title, say: F.say, topics: ['library'], size: 'models-folders', view: s => folderRows({ again: () => s.redraw() }),
    keys: () => [{ text: F.add, do: () => add('folder') }, { text: F.file, do: () => add('file') }], side: s => key(F.close, () => s.close()),
  });
}
// ---------------------------------------------------------------- the answer to "Add from disk": what was found, what completes it, what is missing
export function addedSheet(a) {
  const listed = a.listed ?? [], FEW = 4, odd = a.others ?? [], nothing = !a.levels?.length && !a.parts?.length;
  // a folder with nothing but second copies of what is here is not an empty one
  const top = (a.path ?? '').replace(/[\\/]+$/, '').toLowerCase(), inside = p => p.toLowerCase().startsWith(top) && /[\\/]/.test(p[top.length] ?? '');
  const again = () => !nothing || !a.folder || !a.path ? [] : Object.keys(store.library?.models ?? {}).map(id => model(id)).flatMap(m => [...m.levels.map(l => [l.title, l.file]), ...m.files.map(f => [`${m.title} ${f.title}`, f])]).filter(([, f]) => Object.keys(f?.copies ?? {}).some(inside)).map(([name]) => name);
  const wanted = l => l.state === 'ready' && familyOf(l.model)?.recommended?.id === idOf(l), levels = [...(a.levels ?? [])].sort((x, y) => wanted(y) - wanted(x));      // the recommended one stands first: the main key speaks of it
  const undo = async () => { const gone = new Set(listed); if (await act('v1/library/folders', { set: folders().filter(f => !f.models && !gone.has(f.path)).map(f => f.path) })) s.close(); };
  const s = sheet({
    title: () => again().length ? A.title(a.path) : nothing ? A.none_ : a.path ? A.title(a.folder ? a.path : folderPath(a.path)) : W.shelf.add, topics: ['library', 'downloads'], size: 'models-added',
    view: () => {
      const first = levels[0], m = first && familyOf(first.model), now = first && m.levels.find(l => l.id === idOf(first)), others_ = levels.slice(1);
      return html`${a.stopped && html`<p class="models-added-say">${A.stopped}</p>`}${again().length ? html`<p class="models-added-say">${A.again(again())}</p>` : nothing && a.path && html`<p class="models-added-say">${A.nothing} ${shown(a.path)}</p>`}${first && html`<h3 class="models-added-first">${now?.state === 'ready' ? `${now.title} is complete.` : first.text}</h3>
        <div class="rows">${each(first.files.filter(f => f.role !== 'tokenizer'), f => f.role, f => { const real = f.role === 'model' ? now?.file : m.files.find(x => x.role === f.role), is = real ?? f, title = f.role === 'model' ? first.level : f.title, ok = whole(is); return html`<div class="row models-added-file"><b>${title}</b><span class="num">${size(is.bytes ?? f.bytes)}</span><span class=${!ok && f.needed !== false && 'is-bad'}>${ok ? is.by === 'models_folder' ? W.files.models : shown(folderPath(is.path)) : is.text || A.none}${ok && !(first.now ?? []).includes(f.role) && html` <small>${A.was}</small>`}${Object.entries(is.copies ?? {}).map(([path, c]) => html`<small class="models-file-note">${W.files.second(c.folder === modelsFolder()?.path ? W.files.inModels : driveOf(path) !== driveOf(is.path) ? W.files.on(driveOf(path)) : W.files.in(shown(folderPath(path))), size(c.bytes))}</small>`)}</span>
          <span class="keys">${!ok && is.state === 'missing' && f.role !== 'model' && html`${key(A.get(is.bytes), () => do_.getPart(m.id, is), { small: true })}${key(A.choose, () => do_.chooseFile(m, f.role), { small: true })}`}</span></div>`; })}</div>`}
        ${others_.slice(0, FEW).map(l => html`<p class="models-added-more">${fuse(l.level.replace(/^\D+/, ''), l.state === 'ready' ? 'here' : 'bad')}<span>${l.text}</span>${l.state === 'incomplete' && link(A.resume, () => do_.resumeFile({ id: idOf(l), name: l.level }))}</p>`)}${others_.length > FEW && html`<p class="quiet-words">${A.more(others_.length - FEW)}</p>`}
        ${!first && (a.parts ?? []).map(p => html`<p class="models-added-say">${A.spare(p.title)}</p>`)}
        ${odd.length === 1 ? html`<p class="quiet-words">${A.cannot(odd[0].name)} ${odd[0].text}</p>` : odd.length > 1 && html`<p class="quiet-words">${A.cannot(odd.length > FEW ? [...odd.slice(0, FEW - 1).map(o => o.name), A.more(odd.length - FEW + 1)] : odd.map(o => o.name))} ${link(A.why, () => { s.close(); do_.showOthers(); })}</p>`}`;
    },
    keys: () => { const l = levels[0], now = l && familyOf(l.model).levels.find(x => x.id === idOf(l)); return [now?.state === 'ready' && !now.loaded && { text: A.load(l.level), main: true, do: () => { s.close(); do_.load(now); } }, { text: A.close, value: null }]; },
    side: () => listed.length > 0 && html`${listed.length > 1 ? A.listedMany(count(listed.length, 'folder')) : html`${shown(listed[0])} ${A.listed}`} ${link(A.undo, undo)}`,
  });
}

// ---------------------------------------------------------------- files in the folders that cannot be used, each with its reason and its way out
export function othersSheet() {
  const s = sheet({
    title: O.title, say: O.say, topics: ['library'], size: 'models-others',
    view: () => { const list = others(); return html`<div class="rows">${each(list, f => f.path, f => html`<div class="row models-other"><span class="models-folder-text"><b>${f.name}</b><small>${f.text}</small><small class="is-path">${shown(folderPath(f.path))}</small></span><span class="num">${size(f.bytes)}</span><span class="keys">
      ${f.reason === 'needs_update' && key(O.update, () => { s.close(); do_.update(); }, { small: true })}${do_.canShow() && key(F.open, () => do_.show(f.path), { small: true })}${key(O.delete, () => do_.remove({ paths: [f.path] }), { small: true, danger: true })}</span></div>`)}</div>`; },
    keys: [{ text: O.close, value: null }], side: () => others().some(f => f.reason === 'format') && link(O.get, () => { s.close(); location.hash = '#models'; }),
  });
  return s;
}

// ---------------------------------------------------------------- moving a file to another folder: copied, checked, switched over, then the old one is deleted
export async function moveSheet(what, title) {
  const folder = await choosePath({ want: 'folder', title: V.choose, start: modelsFolder()?.path }); if (!folder) return;
  let plan; try { plan = await post('v1/library/move/plan', { ...what, folder }); } catch (e) { sorry(e); return; }
  if (plan.ok === false) { notice(plan.text, { bad: true }); return; }
  sheet({
    title: V.title(title), view: () => html`<table class="bill"><tbody>${plan.files.map(f => html`<tr><td><b>${f.title}</b><small>${shown(folderPath(f.path))}</small></td><td>${size(f.bytes)}</td></tr>`)}<tr><td><b>${V.to}</b><small>${shown(plan.folder)}</small></td><td><span class="quiet-words">${plan.free !== null && plan.free !== undefined && W.picker.free(plan.free)}</span></td></tr></tbody></table><p class="models-delete-say">${V.say(plan.bytes, plan.seconds)}${plan.loaded && ' ' + V.loaded}</p>`,
    keys: s => [{ text: V.yes, main: true, do: async () => { if (await act('v1/library/move', { ...what, folder })) s.close(); } }, { text: V.no, value: null }],
  });
}

// ---------------------------------------------------------------- the names under which programs ask for a level: the official one, and one of the user's own
export function nameSheet(l) {
  let typed = l.nick ?? '', wrong = null, busy = false;
  const send = async nick => {
    if (busy) return; if (nick === (l.nick ?? null)) { s.close(); return; }
    busy = true;
    try { await do_.setNick(l, nick); s.close(); notice(nick ? N.set(l.title, nick) : N.gone(l.nick), { id: 'nick' }); } catch (e) { wrong = e.message; s.redraw(); s.node.querySelector('.field')?.select(); } finally { busy = false; }
  };
  const save = () => send(typed.trim() || null), s = sheet({
    title: N.title, say: l.title, size: 'models-name',
    view: () => html`<div class="copy-row"><span>${N.official}<small>${N.exact}</small></span><code>${l.api}</code>${copyKey(l.api, { label: 'Copy ' + l.api })}</div>
      <div class="copy-row"><span>${N.nick}</span><input class=${'field' + (l.nick ? '' : ' is-alone')} aria-label=${N.nick} value=${typed} maxlength="60" placeholder=${N.none} autocomplete="off" autocapitalize="off" spellcheck="false" autofocus aria-invalid=${wrong ? 'true' : null} aria-describedby="models-name-say" oninput=${e => { typed = e.currentTarget.value; if (wrong) { wrong = null; s.redraw(); } }} onkeydown=${e => { if (e.key === 'Enter') { e.preventDefault(); save(); } }}>${l.nick && copyKey(l.nick, { label: 'Copy ' + l.nick })}</div>
      <div class="models-name-say" id="models-name-say">${wrong ? html`<p class="is-bad" role="alert">${wrong}</p>` : html`<p>${N.say}</p>${!l.by_request && html`<p>${N.not}</p>`}`}</div>`,
    keys: [{ text: N.save, main: true, do: save }, { text: N.cancel, value: null }], side: () => l.nick && link(N.remove, () => send(null)),
  });
  s.node.querySelector('.field').select();
  return s;
}

// ---------------------------------------------------------------- a limit of one's own
export function limitSheet(now) {
  let mb = now ? now / 1e6 : null;
  sheet({
    title: T.limitTitle, say: T.limitText, size: 'small', view: () => html`<div class="models-limit">${field({ value: mb, kind: 'number', unit: T.mbs, min: .1, max: 10000, step: .1, label: T.limits, set: v => { mb = v; } })}</div>`,
    keys: s => [{ text: T.set, main: true, do: async () => { if (mb && await do_.setLimit(Math.round(mb * 1e6))) s.close(); } }, { text: T.cancel, value: null }],
  });
}
