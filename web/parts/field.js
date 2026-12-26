// Fields: what is chosen and what is written into. All of them take the value that holds and a function that sets another one; set() may give back a promise, and
// when it comes out as false (the server refused), the field goes back to what holds. What a person is typing is never overwritten from outside.
//
//   toggle(on, set, { label, off })                        a switch
//   tick(text, on, set)                                    a tick with its words
//   segments(options, value, set, { label })               one of a few, side by side:  options: [{ value, text, note, off }]
//   pick(options, value, set, { label })                   one of many. With notes or figures: a list of ours, { value, text, note, end, off }; without: the one of the system
//   choices(options, value, set, { name })                 one of a few with words below each: { value, text, note, end, off, more: html`...` }
//   field({ value, set, kind, unit, min, max, step, empty, check, label, wide })      kind: text | number | size | tokens, or { show, read } of your own.
//                                                          null is Auto; empty: what stands there then ("Auto: 32K")
//   slide({ value, set, min, max, step, empty, label })    a slider with its figure beside it
//   secret({ value or get, label }), path({ value, choose, set, label }), search(value, set, label), press({ value, set, label })
import { html, use } from '../base/html.js';
import { tokens, int } from '../base/format.js';
import { sign } from './sign.js';
import { menu } from './overlay.js';
import { key, copyKey } from './key.js';
import { inStudio, tell, hear } from '../base/studio.js';

const why = off => typeof off === 'string' ? off : null;
const same = (a, b) => JSON.stringify(a ?? null) === JSON.stringify(b ?? null);

export const toggle = (on, set, { label, off, id } = {}) => html`<input type="checkbox" role="switch" class="switch" id=${id ?? null} checked=${!!on} disabled=${!!off} aria-label=${label ?? null} data-tip=${why(off)}
  onchange=${async e => { const at = e.currentTarget, want = at.checked; if (await set(want) === false) at.checked = !want; }}>`;

export const tick = (text, on, set, { off } = {}) => html`<label class="tick"><input type="checkbox" checked=${!!on} disabled=${!!off} data-tip=${why(off)} onchange=${async e => { const at = e.currentTarget, want = at.checked; if (await set(want) === false) at.checked = !want; }}><span>${text}</span></label>`;

export function segments(options, value, set, { label } = {}) {
  const choose = async (box, at, o) => {
    const before = box.querySelector('[aria-checked="true"]'); if (before === at) return;
    before?.setAttribute('aria-checked', 'false'); at.setAttribute('aria-checked', 'true'); at.focus();       // the answer under the finger comes at once
    if (await set(o.value) === false) { at.setAttribute('aria-checked', 'false'); before?.setAttribute('aria-checked', 'true'); }
  };
  return html`<div class="segments" role="radiogroup" aria-label=${label ?? null} onkeydown=${e => {
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key]; if (!step) return;
    e.preventDefault(); const all = [...e.currentTarget.children].filter(b => !b.disabled), at = all[(all.indexOf(document.activeElement) + step + all.length) % all.length]; at.click();
  }}>${options.map((o, i) => html`<button type="button" role="radio" aria-checked=${same(o.value, value)} tabindex=${same(o.value, value) || (i === 0 && !options.some(o => same(o.value, value))) ? '0' : '-1'} disabled=${!!o.off} data-tip=${why(o.off) ?? o.note ?? null} onclick=${e => choose(e.currentTarget.parentNode, e.currentTarget, o)}>${o.text}</button>`)}</div>`;
}

export function pick(options, value, set, { label, id, small } = {}) {
  const now = options.find(o => same(o.value, value));
  if (options.some(o => o.note || o.end || o.off))
    return html`<button type="button" id=${id ?? null} class="key pick-key ${small && 'small'}" aria-haspopup="menu" aria-expanded="false" aria-label=${label ? label + ': ' + (now?.text ?? '') : null} onclick=${e => menu(e.currentTarget, () => options.map(o => ({ text: o.text, note: o.note, hint: o.end, off: o.off, tick: same(o.value, value), do: () => set(o.value) })), { label, align: 'end' })}><span>${now?.text ?? 'Choose'}</span>${sign('down')}</button>`;
  return html`<span class="pick-box"><select class="pick" id=${id ?? null} aria-label=${label ?? null} value=${String(options.indexOf(now))} onchange=${async e => { const at = e.currentTarget; if (await set(options[+at.value].value) === false) at.value = String(options.indexOf(now)); }}>
    ${!now && html`<option value="-1" hidden></option>`}${options.map((o, i) => html`<option value=${String(i)}>${o.text}</option>`)}</select></span>`;
}

export const choices = (options, value, set, { name } = {}) => html`<div role="radiogroup">${options.map(o => html`<label class="choice"><input type="radio" name=${name} checked=${same(o.value, value)} disabled=${!!o.off} data-tip=${why(o.off)} onchange=${async e => { if (e.currentTarget.checked && await set(o.value) === false) { const at = e.target.closest('[role=radiogroup]').querySelectorAll('input')[options.findIndex(o => same(o.value, value))]; if (at) at.checked = true; } }}>
  <span class="choice-text"><b>${o.text}</b>${o.note && html`<small>${o.note}</small>`}${o.more}</span>${o.end && html`<span class="choice-end">${o.end}</span>`}</label>`)}</div>`;

// ---------------------------------------------------------------- what is typed: how each kind is read and shown. read() gives { value } or { wrong: 'why' }
const figure = t => { const s = t.replace(/\s/g, ''), n = /^-?\d{1,3}(,\d{3})+$/.test(s) ? +s.replaceAll(',', '') : +s.replace(',', '.'); return s === '' || Number.isNaN(n) ? null : n; };
const range = (n, { min, max, unit = '' }, show = String) => (min != null && n < min) || (max != null && n > max) ? { wrong: (min != null && max != null ? `${show(min)} to ${show(max)}` : min != null ? `At least ${show(min)}` : `At most ${show(max)}`) + (unit ? ' ' + unit : '') + '.' } : { value: n };
const KINDS = {
  text: { show: v => v ?? '', read: t => ({ value: t.trim() || null }) },
  number: {
    show: (v, d) => v == null ? '' : Number.isInteger(v) && Math.abs(v) >= 10000 ? int(v) : String(+v.toFixed(6)), mode: d => Number.isInteger(d.step ?? 1) ? 'numeric' : 'decimal',
    read: (t, d) => { const n = figure(t); return n === null ? { wrong: 'A number.' } : Number.isInteger(d.step ?? 1) && !Number.isInteger(n) && d.whole !== false ? { wrong: 'A whole number.' } : range(n, d, int); },
  },
  // a context length and the like: 32K, 32k, 32768, 1M
  tokens: { show: v => v == null ? '' : tokens(v), read: (t, d) => { const m = /^([\d.,\s]+)\s*([km]?)$/i.exec(t.trim()), n = m && figure(m[1]); return n === null || n === undefined || !m ? { wrong: 'A number, such as 32K or 40,000.' } : range(Math.round(n * { '': 1, k: 1024, m: 1048576 }[m[2].toLowerCase()]), d, tokens); } },
  // memory: 24, 24 GB, 512 MB, 75 %. The server takes it as text
  size: {
    show: v => v == null || v === '' ? '' : /^[\d.]+$/.test(v) ? v + ' GB' : String(v).replace(/^([\d.]+)\s*(GB|MB|%)$/i, (_, n, u) => n + ' ' + u.toUpperCase()),
    read: t => { const m = /^([\d.,]+)\s*(gb|g|mb|m|%)?$/i.exec(t.trim()), n = m && figure(m[1]); if (!m || n === null) return { wrong: 'A size, such as 24 GB or 75 %.' }; const u = (m[2] ?? 'gb')[0].toLowerCase(); return u === '%' ? n > 100 ? { wrong: '100 % at most.' } : { value: n + '%' } : { value: u === 'm' ? n + 'MB' : String(n) }; },
  },
};

const kindOf = d => typeof d.kind === 'object' ? d.kind : KINDS[d.kind ?? 'text'];          // or one of your own: { show: value => text, read: text => ({ value } or { wrong: 'why' }), mode }
const mode = d => { const m = kindOf(d).mode; return typeof m === 'function' ? m(d) : m ?? null; };

// the life of one field: Enter or leaving it sets, Escape takes back, arrows step. For markup of one's own: <input ${use(editor, { value, set, kind, ... })}>
//   step(way, text)    where up (1) and down (-1) lead from what stands there (null: nothing was typed); a value, or null
//   keeps()            true: the server did not take this as a value and says why beside the field; then what was typed stays. Otherwise what could not be done goes back
//   opens()            Alt and Down: the list behind the field, as a select has it
export const editor = node => {
  let d = {}, typed = false, wrong = null, refused = null;                                   // refused: the text that was sent and not taken
  const kind = () => kindOf(d), shown = () => kind().show(d.value, d);
  const say = text => { wrong = text; if (text) node.setAttribute('aria-invalid', 'true'); else node.removeAttribute('aria-invalid'); const at = node.closest('.typed')?.querySelector('.typed-why'); if (d.wrong) d.wrong(text); else if (at) { at.textContent = text ?? ''; at.hidden = !text; } };
  const back = () => { typed = false; refused = null; node.value = shown(); say(null); };
  const set = async again => {
    const t = node.value.trim(); if (!typed || (t === refused && again !== true)) return;      // only Enter asks the same once more
    const r = t === '' && d.empty !== undefined ? { value: null } : kind().read(t, d), no = r.wrong ?? d.check?.(r.value);
    if (no) { say(no); return; }
    typed = false; say(null);
    if (same(r.value, d.value)) { node.value = shown(); return; }
    node.value = kind().show(r.value, d);
    if (await d.set(r.value) === false) { if (d.keeps?.()) { typed = true; refused = t; node.value = t; } else back(); }
  };
  node.addEventListener('input', () => { typed = true; refused = null; if (wrong) say(null); d.typing?.(node.value); });
  node.addEventListener('change', set); node.addEventListener('blur', () => { if (!wrong) set(); });
  node.addEventListener('focus', () => { if (d.kind && d.kind !== 'text') node.select(); });
  node.addEventListener('keydown', e => {
    if (e.key === 'Enter' && node.localName === 'input') { set(true); if (node.form && !e.defaultPrevented) return; e.preventDefault(); }
    else if (e.key === 'Escape' && (typed || wrong)) { e.preventDefault(); e.stopPropagation(); back(); }
    else if (e.altKey && e.key === 'ArrowDown' && d.opens) { e.preventDefault(); d.opens(); }
    else if (d.step instanceof Function && (e.key === 'ArrowUp' || e.key === 'ArrowDown')) { e.preventDefault(); const v = d.step(e.key === 'ArrowUp' ? 1 : -1, typed ? node.value : null); if (v !== null && v !== undefined) { node.value = kind().show(v, d); typed = true; d.typing?.(node.value); } }
    else if (d.kind === 'number' && (e.key === 'ArrowUp' || e.key === 'ArrowDown')) { e.preventDefault(); const step = (d.step ?? 1) * (e.shiftKey ? 10 : 1), n = (figure(node.value) ?? d.value ?? d.min ?? 0) + (e.key === 'ArrowUp' ? step : -step); node.value = KINDS.number.show(Math.min(d.max ?? n, Math.max(d.min ?? n, +n.toFixed(6))), d); typed = true; d.typing?.(node.value); }
  });
  return { draw(data) { const other = !same(data.value, d.value); d = data; if (other && (wrong || refused !== null)) { typed = false; refused = null; say(null); } if (!typed) { const t = shown(); if (node.value !== t) node.value = t; } } };
};

export const field = d => html`<span class="typed ${d.wide && 'is-wide'}">${d.unit
  ? html`<span class="field-box"><input class="field ${d.kind && d.kind !== 'text' && 'num'}" id=${d.id ?? null} aria-label=${d.label ?? null} placeholder=${d.empty ?? d.hint ?? null} disabled=${!!d.off} autocomplete="off" spellcheck="false" inputmode=${mode(d)} ${use(editor, d)}><span class="field-unit">${d.unit}</span></span>`
  : html`<input class="field ${d.kind && d.kind !== 'text' && 'num'}" id=${d.id ?? null} aria-label=${d.label ?? null} placeholder=${d.empty ?? d.hint ?? null} disabled=${!!d.off} autocomplete="off" spellcheck="false" inputmode=${mode(d)} ${use(editor, d)}>`}<small class="typed-why" role="alert" hidden></small></span>`;

// while the handle moves only the figure beside it follows; it is set when the handle is let go
export function slide(d) {
  const part = v => ((v ?? d.auto ?? d.min) - d.min) / (d.max - d.min), kind = { ...d, kind: 'number', whole: false };
  return html`<span class="slide"><input type="range" class="slider" min=${d.min} max=${d.max} step=${d.step ?? 'any'} aria-label=${d.label ?? null} disabled=${!!d.off} value=${String(d.value ?? d.auto ?? d.min)} style="--at:${part(d.value).toFixed(4)}"
      oninput=${e => { const at = e.currentTarget; at.style.setProperty('--at', part(+at.value)); at.parentNode.querySelector('.field').value = KINDS.number.show(+at.value, d); }}
      onchange=${async e => { const at = e.currentTarget; if (await d.set(+at.value) === false) { at.value = String(d.value ?? d.auto ?? d.min); at.style.setProperty('--at', part(d.value)); at.parentNode.querySelector('.field').value = KINDS.number.show(d.value, d); } }}>${field({ ...kind, label: d.label })}</span>`;
}

// a key or a token: dots until somebody wants to see it. get() asks the server for it only then
const opened = new WeakMap();
export const secret = ({ value, get, label, small = true }) => html`<span class="secret"><input type="text" class="field" readonly aria-label=${label ?? null} value="••••••••••••" onfocus=${e => e.currentTarget.select()}>
  ${key('Show', async e => { const at = e.currentTarget, box = at.parentNode.querySelector('.field'), on = !opened.get(box); opened.set(box, on); box.value = on ? value ?? await get() : '••••••••••••'; at.lastChild.previousSibling.data = on ? 'Hide' : 'Show'; }, { small })}${copyKey(async () => value ?? await get(), { small })}</span>`;

export const path = d => html`<span class="path"><input type="text" class="field" id=${d.id ?? null} aria-label=${d.label ?? null} placeholder=${d.empty ?? null} spellcheck="false" autocomplete="off" ${use(editor, { ...d, kind: 'text', set: v => d.set(v?.replace(/^"(.*)"$/, '$1') ?? null) })}>${key(d.word ?? 'Change', async () => { const p = await d.choose(); if (p) d.set(p); })}</span>`;

export const search = (value, set, label = 'Search') => html`<span class="search">${sign('find')}<input type="search" class="field" aria-label=${label} placeholder=${label} autocomplete="off" spellcheck="false" value=${value} oninput=${e => set(e.currentTarget.value)} onkeydown=${e => { if (e.key === 'Escape' && e.currentTarget.value) { e.preventDefault(); e.stopPropagation(); e.currentTarget.value = ''; set(''); } }}></span>`;

// a shortcut, set by pressing it. In Studio Windows is asked whether it is free: set('Ctrl+Alt+F12', free)
const NAMES = { ' ': 'Space', ArrowUp: 'Up', ArrowDown: 'Down', ArrowLeft: 'Left', ArrowRight: 'Right' };
let taking = null;
if (inStudio) hear(d => { if ('pressed' in d && taking) { const f = taking; taking = null; tell('keys', { capture: false }); f(d.pressed, d.free); } });
export const press = ({ value, set, label, empty = 'None' }) => html`<button type="button" class="press" aria-label=${(label ?? 'Shortcut') + ': ' + (value ?? empty)} onclick=${e => { const at = e.currentTarget; at.dataset.waits = ''; if (inStudio) { taking = (keys, free) => { delete at.dataset.waits; set(keys, free); }; tell('keys', { capture: true }); } }} onblur=${e => { delete e.currentTarget.dataset.waits; if (inStudio && taking) { taking = null; tell('keys', { capture: false }); } }}
  onkeydown=${e => {
    const at = e.currentTarget; if (!('waits' in at.dataset) || e.key === 'Tab') return;
    e.preventDefault(); e.stopPropagation();
    if (e.key === 'Escape') { delete at.dataset.waits; return; }
    if (['Control', 'Alt', 'Shift', 'Meta'].includes(e.key) || inStudio) return;
    delete at.dataset.waits; if (e.key === 'Backspace' || e.key === 'Delete') { set(null); return; }
    set([e.ctrlKey && 'Ctrl', e.altKey && 'Alt', e.shiftKey && 'Shift', NAMES[e.key] ?? (/^Key|^Digit/.test(e.code) ? e.code.slice(-1) : e.key)].filter(Boolean).join('+'));
  }}>${value ? value.split('+').map(k => html`<kbd>${k}</kbd>`) : empty}</button>`;
