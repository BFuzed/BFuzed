// The control of a row, by the kind of its value. Every control is given what holds now and sets another value through change(); null is Auto.
import { html, use } from '../../base/html.js';
import { int } from '../../base/format.js';
import { store } from '../../base/store.js';
import { toggle, segments, field, slide, path, editor } from '../../parts/field.js';
import { sign } from '../../parts/sign.js';
import { menu } from '../../parts/overlay.js';
import { change, own, draw, nowOf, hasAuto, row } from './data.js';
import { W } from './words.js';

const R = W.row, same = (a, b) => String(a ?? '') === String(b ?? '');
const FEW = 4;                                   // up to so many choices stand side by side, more are a list

// ---------------------------------------------------------------- how values are read and shown. Only their form is judged here; whether a value is too large the server says, in the words of the terminal
const figure = t => { const s = t.replace(/\s/g, ''), n = /^-?\d{1,3}(,\d{3})+$/.test(s) ? +s.replaceAll(',', '') : +s.replace(',', '.'); return s === '' || Number.isNaN(n) ? null : n; };
const SECONDS = { s: 1, sec: 1, second: 1, seconds: 1, m: 60, min: 60, minute: 60, minutes: 60, h: 3600, hour: 3600, hours: 3600, d: 86400, day: 86400, days: 86400 };
const spanOf = s => s < 60 ? s + ' s' : s < 3600 ? +(s / 60).toFixed(1) + ' min' : +(s / 3600).toFixed(1) + ' h';
const titleOf = (i, v) => i.choices?.find(c => same(c.value, v))?.title ?? null;
const byTitle = (i, t) => { const c = i.choices?.find(c => c.title.toLowerCase() === t.trim().toLowerCase() || c.title.toLowerCase().replace(/^(after|from) /, '') === t.trim().toLowerCase()); return c ? { value: c.value } : null; };

// a time ("After 45 min"), a count of tokens ("64K", "from 3 tokens"), a plain number
const KINDS = {
  time: i => ({ show: v => v == null ? '' : titleOf(i, v) ?? (/^After/.test(titleOf(i, i.choices?.at(-1)?.value) ?? '') ? 'After ' : '') + spanOf(+v), read: t => { const m = /^(?:after\s+)?([\d.,]+)\s*([a-z]*)$/i.exec(t.trim()), n = m && figure(m[1]), unit = m && (SECONDS[m[2].toLowerCase()] ?? (m[2] ? null : 60)); return byTitle(i, t) ?? (n == null || !unit ? { wrong: R.time } : { value: Math.round(n * unit) }); } }),
  tokens: i => { const show = n => n >= 1048576 && n % 1048576 === 0 ? n / 1048576 + 'M' : n >= 1024 && n % 1024 === 0 && /K|M/.test(i.choices?.[0]?.title ?? '') ? n / 1024 + 'K' : int(n); return { show: v => v == null ? '' : titleOf(i, v) ?? (/^from/.test(i.choices?.at(-1)?.title ?? '') ? `from ${v} tokens` : show(+v)), read: t => { const m = /^(?:from\s+)?([\d.,\s]+)\s*([km]?)(?:\s*tokens?)?$/i.exec(t.trim()), n = m && figure(m[1]); return byTitle(i, t) ?? (n == null ? { wrong: R.from(show(i.min ?? 0), show(i.max)) } : { value: Math.round(n * { '': 1, k: 1024, m: 1048576 }[m[2].toLowerCase()]) }); } }; },
  // a part of the whole: 70 %
  part: i => ({ show: v => v == null ? '' : `${v} %`, read: t => { const n = figure(t.replace(/%\s*$/, '')); return n === null ? { wrong: R.from(`${i.min} %`, `${i.max} %`) } : { value: n }; } }),
  // memory: 24, 24 GB, 75 %; Off where the server says that it can be off
  size: i => ({ show: v => v == null ? '' : i.zero && same(v, 0) ? i.zero : /%$/.test(v) ? String(v).replace(/\s*%$/, ' %') : `${v} ${i.unit}`, read: t => {
    if (i.zero && (/^(off|none|0)$/i.test(t.trim()) || t.trim().toLowerCase() === i.zero.toLowerCase())) return { value: 0 };
    const m = /^([\d.,]+)\s*(gb|g|mb|m|%)?(?:\/s)?$/i.exec(t.trim()), n = m && figure(m[1]); if (n == null) return { wrong: R.size };
    const u = (m[2] ?? i.unit)[0].toLowerCase(); if (u === '%') return { value: n + '%' };
    return { value: +(i.unit === 'GB' && u === 'm' ? n / 1024 : i.unit === 'MB' && u === 'g' ? n * 1024 : n).toFixed(3) }; } }),
};
export const kindOf = i => i.unit === 'time' ? KINDS.time(i) : i.kind === 'size' ? KINDS.size(i) : i.unit === '%' ? KINDS.part(i) : KINDS.tokens(i);

// ---------------------------------------------------------------- a field with a list of steps behind it: typed or chosen, whichever is quicker
const wrongOf = (id, i) => text => { const s = own(id), say = text ? R.stays(text, i.text ?? i.auto?.text ?? R.none) : null; if (s.wrong !== say) { s.wrong = say; draw(); } };
// what the common editor of fields is told: an empty field is Auto; what is no value stays in it while the sentence about it stands under the row
const typed = (id, i, kind) => ({ value: i.value, kind, empty: i.auto?.text ?? '', set: v => change({ [id]: v }), keeps: () => !!own(id).wrong, wrong: wrongOf(id, i) });
const stepper = (i, kind) => (way, text) => {                                                    // up and down go through the steps of the list
  const list = (i.choices ?? []).map(c => +c.value).filter(n => !Number.isNaN(n)).sort((a, b) => a - b), now = text === null ? +(nowOf(i) ?? i.now ?? list[(list.length - 1) >> 1]) : kind.read(text).value;
  return list.length ? way > 0 ? list.find(n => n > now) : list.filter(n => n < now).at(-1) : null;
};
function combo(id, i, d) {
  const kind = kindOf(i);
  return html`<span class="field-box settings-combo"><input class="field num" id=${d.id} aria-label=${i.title} placeholder=${i.auto?.text ?? null} disabled=${!!d.off} autocomplete="off" spellcheck="false" aria-invalid=${own(id).wrong ? 'true' : null}
      ${use(editor, { ...typed(id, i, kind), step: stepper(i, kind), opens: () => document.getElementById(d.id)?.parentNode.querySelector('.settings-combo-key')?.click() })}>
    ${i.choices?.length > 0 && html`<button type="button" class="settings-combo-key" aria-label=${`${i.title}: ${R.choose}`} aria-haspopup="menu" aria-expanded="false" disabled=${!!d.off} onclick=${e => listOf(e.currentTarget, id)}>${sign('down')}</button>`}</span>`;
}

// ---------------------------------------------------------------- one of many, each with its figure and a few words. Auto is an entry like the others
function listOf(at, id) {
  menu(at, () => {
    const i = row(id); if (!i) return [];
    const items = i.choices.map(c => ({ text: c.title, note: c.text, figure: c.figure, off: c.off, tick: i.value != null && same(c.value, i.value), do: () => change({ [id]: !hasAuto(i) && same(c.value, i.auto?.value) ? null : c.value }) }));
    if (!hasAuto(i)) for (const [n, c] of i.choices.entries()) if (i.value == null && same(c.value, i.auto?.value)) items[n].tick = true;
    const auto = hasAuto(i) && { text: R.autoIs(i.auto?.text ?? R.none), figure: i.choices.find(c => same(c.value, i.auto?.value))?.figure, tick: i.value == null, do: () => change({ [id]: null }) };
    return { items: [auto, ...items], foot: i.foot };
  }, { label: row(id)?.title, align: 'end', topics: ['settings'], wide: row(id)?.choices.some(c => c.figure && c.text) });
}
const pickKey = (id, i, d) => html`<button type="button" class="key pick-key" id=${d.id} aria-haspopup="menu" aria-expanded="false" disabled=${d.off === true} aria-label=${`${i.title}: ${i.text ?? i.auto?.text}`} onclick=${e => listOf(e.currentTarget, id)}><span>${i.value == null && hasAuto(i) ? R.autoIs(i.auto?.text ?? R.none) : i.text ?? i.auto?.text}</span>${sign('down')}</button>`;

const sideBySide = i => i.choices.length <= FEW && !i.choices.some(c => c.text || c.figure), isPart = i => i.unit === '%' && (i.value == null || titleOf(i, i.value) !== null);      // an opacity: one of a few, unless another one was set by hand
function choice(id, i, d) {
  if (!sideBySide(i)) return pickKey(id, i, d);
  const auto = i.with_auto ? [{ value: null, text: R.autoIs(i.auto?.text ?? R.none) }] : [], set = v => change({ [id]: v === null || (!hasAuto(i) && same(v, i.auto?.value)) ? null : v });
  return segments([...auto, ...i.choices.map(c => ({ value: String(c.value), text: c.title, off: d.off ? true : c.off }))], i.value == null ? i.with_auto ? null : String(i.auto?.value) : String(i.value), v => set(v === null ? null : i.choices.find(c => String(c.value) === v).value), { label: i.title });
}

// ---------------------------------------------------------------- which model at the start: nothing, the last one, or this one, with a preset if one likes. "qwen4-35b/BFuzed6.59:Coding"
const cut = v => { const at = String(v ?? '').indexOf(':'); return at < 0 ? [String(v ?? ''), null] : [String(v).slice(0, at), String(v).slice(at + 1)]; };
function level(id, i, d) {
  const now = String(i.value ?? i.auto?.value ?? ''), [level, preset] = cut(now), isLevel = c => String(c.value).includes('/'), set = v => change({ [id]: v === i.auto?.value ? null : v }), chosen = i.choices.find(c => c.value === level);
  const items = () => { const x = row(id); return [...x.choices.filter(c => !isLevel(c)).map(c => ({ text: c.title, tick: c.value === level, do: () => set(c.value) })), { text: W.loading.this[id] ?? W.loading.this['autostart-load'], tick: level.includes('/'), more: () => x.choices.filter(isLevel).map(c => ({ text: c.title, note: c.text, off: c.off, tick: c.value === level, do: () => set(c.value) })) }]; };
  const names = Object.keys(store.settings?.presets ?? {});
  return html`<button type="button" class="key pick-key" id=${d.id} aria-haspopup="menu" aria-expanded="false" disabled=${!!d.off} aria-label=${`${i.title}: ${chosen?.title ?? i.text}`} onclick=${e => menu(e.currentTarget, items, { label: i.title, align: 'end' })}><span>${chosen?.title ?? i.text ?? i.auto?.text}</span>${sign('down')}</button>
    ${level.includes('/') && html`<button type="button" class="key pick-key small" aria-haspopup="menu" aria-expanded="false" disabled=${!!d.off} onclick=${e => menu(e.currentTarget, () => [{ text: W.loading.usedLast, tick: !preset, do: () => set(level) }, ...['Auto', ...names].map(n => ({ text: n, tick: n === preset, do: () => set(`${level}:${n}`) }))], { label: W.preset, align: 'end' })}><span>${preset ? W.loading.preset(preset) : W.loading.lastPreset}</span>${sign('down')}</button>`}`;
}

// ---------------------------------------------------------------- a size with a slider before it: how much of the GPU
const part = (v, i) => Math.max(0, Math.min(1, ((/%$/.test(v ?? '') ? parseFloat(v) / 100 * i.max : +(v ?? i.auto?.value ?? i.min ?? 0)) - (i.min ?? 0)) / ((i.max ?? 1) - (i.min ?? 0))));
const sizeSlide = (id, i, d) => html`<span class="slide"><input type="range" class="slider" min=${i.min ?? 0} max=${i.max} step="0.1" aria-label=${i.title} disabled=${!!d.off} value=${String((i.min ?? 0) + part(i.value, i) * (i.max - (i.min ?? 0)))} style="--at:${part(i.value, i).toFixed(4)}"
    oninput=${e => { const at = e.currentTarget; at.style.setProperty('--at', part(at.value, i)); at.parentNode.querySelector('.field').value = `${(+at.value).toFixed(1)} ${i.unit}`; }}
    onchange=${async e => { const at = e.currentTarget; if (await change({ [id]: +(+at.value).toFixed(1) }) === false) { at.value = String((i.min ?? 0) + part(i.value, i) * (i.max - (i.min ?? 0))); at.style.setProperty('--at', part(i.value, i)); at.parentNode.querySelector('.field').value = kindOf(i).show(i.value); } }}>${combo(id, i, { ...d, id: d.id + '-field' })}</span>`;

// ---------------------------------------------------------------- a long text, or a list with one entry in each line: one line until somebody writes in it
const grows = node => {
  let d = {}, typed = false; const fit = () => { node.style.height = 'auto'; node.style.height = Math.min(320, node.scrollHeight + 2) + 'px'; };
  const set = async () => { if (!typed) return; typed = false; const t = node.value.trim() || null; if (t !== (d.value ?? null) && await d.set(t) === false) typed = true; };
  node.addEventListener('input', () => { typed = true; fit(); }); node.addEventListener('blur', set);
  node.addEventListener('keydown', e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); set(); } else if (e.key === 'Escape' && typed) { e.preventDefault(); e.stopPropagation(); typed = false; node.value = d.value ?? ''; fit(); } });
  return { draw(data) { d = data; if (!typed && node.value !== (d.value ?? '')) node.value = d.value ?? ''; requestAnimationFrame(fit); } };
};

// ---------------------------------------------------------------- a file or a folder
export async function chooseFolder(title, start) { const { choosePath } = await import('../models/picker.js'); return choosePath({ want: 'folder', title, start }); }
export async function chooseFile(title, start, ends) { const { choosePath } = await import('../models/picker.js'); return choosePath({ want: 'file', title, start, ends }); }
export const nameOf = p => String(p ?? '').split(/[\\/]/).pop();
const file = (id, i, d) => html`<button type="button" class="key pick-key" id=${d.id} aria-haspopup="menu" aria-expanded="false" disabled=${!!d.off} onclick=${e => menu(e.currentTarget, () => [
  { text: R.autoIs(i.auto?.text), tick: i.value == null, do: () => change({ [id]: null }) }, ...(i.choices ?? []).map(c => ({ text: c.title, tick: same(c.value, i.value), do: () => change({ [id]: c.value }) })),
  ...(i.value && !titleOf(i, i.value) ? [{ text: nameOf(i.value), note: i.value, tick: true, do: () => {} }] : []), '-', { text: R.another, do: async () => { const p = await chooseFile(i.title, null, ['json']); if (p) change({ [id]: p }); } }], { align: 'end', label: i.title })}><span>${i.value ? titleOf(i, i.value) ?? nameOf(i.value) : i.auto?.text}</span>${sign('down')}</button>`;

// ---------------------------------------------------------------- keys and values of the KV cache each in a form of its own: one value, "int8-64/int4", made of three choices
const PAIRS = { 'bfuzed16/8': ['bfuzed16', 'int8'], 'bfuzed8/4': ['int8', 'int4'] }, SCALED = ['int8', 'int4'];
export function split(value, block) {
  const [k, v = k] = PAIRS[value] ?? String(value).split('/'), of = f => { const m = /^(int[48])(?:-(\d+))?$/.exec(f); return m ? { form: m[1], block: +(m[2] ?? block) } : { form: f, block }; };
  return { k: of(k), v: of(v) };
}
export function join({ k, v }, block) {
  const name = f => SCALED.includes(f.form) && f.block !== block ? `${f.form}-${f.block}` : f.form, a = name(k), b = name(v);
  return Object.entries(PAIRS).find(([, p]) => p[0] === a && p[1] === b)?.[0] ?? (a === b ? a : `${a}/${b}`);
}
function apart(id, i, d) {
  const of = row(i.of); if (!of) return null;
  const usual = i.block, held = () => split(nowOf(row(i.of)) ?? 'bfuzed16', usual), now = held(), set = f => { const v = join({ ...held(), ...f(held()) }, usual); return change({ [i.of]: v === of.auto?.value ? null : v }); }, form = side => pickList(i.forms, now[side].form, v => set(h => ({ [side]: { ...h[side], form: v } })), side === 'k' ? W.apart.keys : W.apart.values, d);
  const scaled = [now.k, now.v].filter(f => SCALED.includes(f.form)), block = scaled[0]?.block ?? usual;
  return html`<span class="settings-apart"><label>${W.apart.keys}${form('k')}</label><label>${W.apart.values}${form('v')}</label>
    <label class=${scaled.length ? null : 'is-off'}>${W.apart.block}${pickList(i.blocks.map(n => ({ value: n, title: String(n) })), block, n => set(h => ({ k: { ...h.k, block: n }, v: { ...h.v, block: n } })), W.apart.block, { off: d.off || !scaled.length })}</label></span>`;
}
const pickList = (options, value, set, label, d) => html`<span class="pick-box"><select class="pick" aria-label=${label} disabled=${!!d.off} value=${String(value)} onchange=${async e => { const at = e.currentTarget, v = options.find(o => String(o.value) === at.value).value; if (await set(v) === false) at.value = String(value); }}>${options.map(o => html`<option value=${String(o.value)}>${o.title}</option>`)}</select></span>`;

// ---------------------------------------------------------------- the one for a row
const plainNumber = i => ({ show: v => v == null ? '' : i.zero && same(v, 0) ? i.zero : /seed/.test(i.option ?? '') ? String(v) : int(+v), read: t => { if (i.zero && t.trim().toLowerCase() === i.zero.toLowerCase()) return { value: i.auto?.value === null ? null : 0 }; const n = figure(t); return n === null || !Number.isInteger(n) ? { wrong: R.from(int(i.min ?? 0), int(i.max)) } : { value: n }; } });
const count = (id, i, d) => html`<span class="field-box settings-whole ${(i.auto?.text ?? '').length > 9 && 'is-long'}"><input class="field num" id=${d.id} aria-label=${i.title} placeholder=${i.auto?.text ?? null} disabled=${!!d.off} autocomplete="off" spellcheck="false" inputmode="numeric" aria-invalid=${own(id).wrong ? 'true' : null}
  ${use(editor, { ...typed(id, i, plainNumber(i)), step: (way, text) => { const n = (text === null ? +(nowOf(i) ?? i.min ?? 0) : figure(text) ?? 0) + way * (i.step ?? 1); return Math.max(i.min ?? 0, Math.min(i.max ?? Infinity, Number.isNaN(n) ? i.min ?? 0 : n)); } })}>${i.unit && (i.value != null || /^[\d,.]+$/.test(i.auto?.text ?? '')) && html`<span class="field-unit">${i.unit}</span>`}</span>`;

export const CONTROLS = {                          // special.js adds lists and combinations of keys
  switch: (id, i, d) => toggle(!!nowOf(i), on => change({ [id]: on === !!i.auto?.value ? null : on }), { label: i.title, off: !!d.off, id: d.id }),
  choice, list: pickKey, steps: (id, i, d) => isPart(i) ? choice(id, i, d) : combo(id, i, d), count,
  size: (id, i, d) => i.slider && i.max ? sizeSlide(id, i, d) : i.unit === 'MB' || i.unit === 'MB/s' ? count(id, i, d) : combo(id, i, d),
  number: (id, i, d) => i.slider ? slide({ value: i.value, auto: i.auto?.value, min: i.min, max: i.max, step: i.step, empty: i.auto?.text, label: i.title, off: !!d.off, wrong: wrongOf(id, i), set: v => change({ [id]: v }) }) : field({ kind: 'number', value: i.value, min: i.min, max: i.max, step: i.step, empty: i.auto?.text, label: i.title, off: !!d.off, wrong: wrongOf(id, i), set: v => change({ [id]: v }) }),
  text: (id, i, d) => field({ value: i.value, empty: i.auto?.text ?? R.none, label: i.title, off: !!d.off, wide: true, id: d.id, set: v => change({ [id]: v }) }),
  long: (id, i, d) => html`<textarea class="field settings-grows" id=${d.id} rows="1" aria-label=${i.title} placeholder=${i.auto?.text ?? R.none} disabled=${!!d.off} ${use(grows, { value: i.value, set: v => change({ [id]: v }) })}></textarea>`,
  folder: (id, i, d) => path({ value: i.value, empty: i.auto?.text, label: i.title, id: d.id, off: d.off, set: v => change({ [id]: v }), choose: () => chooseFolder(i.title, i.value ?? i.auto?.text) }),
  lines: (id, i, d) => html`<textarea class="field settings-grows" id=${d.id} rows="1" aria-label=${i.title} placeholder=${R.each(i.auto?.text ?? R.none)} disabled=${!!d.off} spellcheck="false" ${use(grows, { value: i.value?.join('\n') ?? null, set: t => change({ [id]: t ? t.split('\n').map(l => l.trim()).filter(Boolean) : null }) })}></textarea>`,
  file, apart, level,
  state: (id, i, d) => i.value ? CONTROLS.folder(id, i, d) : null,       // what was found, and the way to choose a folder, stand in the words of the server
};
// has the control one field that a click on the name can lead to?
export const isField = i => (['switch', 'list', 'steps', 'count', 'text', 'long', 'lines', 'folder', 'file', 'level'].includes(i.kind) && !(i.kind === 'steps' && isPart(i))) || (i.kind === 'size' && !(i.slider && i.max)) || (i.kind === 'choice' && !sideBySide(i));
export const control = (id, i, d) => (CONTROLS[i.kind] ?? CONTROLS.text)(id, i, d);
