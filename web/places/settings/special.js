// Rows whose value is a list or a combination of keys: LoRA adapters, logit bias, the programs BFuzed pauses for, the shortcut.
import { html, each } from '../../base/html.js';
import { store } from '../../base/store.js';
import { memory, date, isToday } from '../../base/format.js';
import { inStudio, tell, hear, choose } from '../../base/studio.js';
import { toggle, field } from '../../parts/field.js';
import { key } from '../../parts/key.js';
import { sign } from '../../parts/sign.js';
import { sheet } from '../../parts/overlay.js';
import { change, own, draw, byOrder, row } from './data.js';
import { CONTROLS, chooseFile, nameOf } from './fields.js';
import { W } from './words.js';

const R = W.row;
export const WIDE = new Set(['files', 'pairs', 'programs', 'apart']);      // these take the whole width, below their name
const held = id => row(id)?.value ?? [];              // of a list: what holds at this moment, with what was sent just now
const cross = (label, f, off) => html`<button type="button" class="key quiet round small" aria-label=${label} data-tip=${R.remove} disabled=${!!off} onclick=${f}>${sign('close')}</button>`;

// ---------------------------------------------------------------- LoRA adapters: [{ path, scale, on, text: why it cannot be used }]
// most adapters are called "adapter_model": their folder has the name
const adapterOf = p => /^adapter_model\./.test(nameOf(p)) ? nameOf(p.slice(0, -nameOf(p).length - 1)) || nameOf(p) : nameOf(p);
CONTROLS.files = (id, i, d) => {
  const list = i.value ?? [], set = next => change({ [id]: next.length ? next.map(({ path, scale, on }) => ({ path, scale, on })) : null }), at = (path, more) => set(held(id).map(a => a.path === path ? { ...a, ...more } : a));
  return html`<div class="settings-adapters">${!list.length && html`<p class="quiet-words">${W.lora.none}</p>`}
    ${each(list, a => a.path, a => html`<div class="settings-adapter ${!a.on && 'is-off'}"><span class="settings-adapter-name"><b>${adapterOf(a.path)}</b><small>${a.path}</small>${a.text && html`<small class="is-bad">${a.text}</small>`}</span>
      <label class="settings-adapter-scale"><small>${W.lora.scale}</small>${field({ kind: 'number', value: a.scale, min: 0, max: 2, step: 0.05, whole: false, label: `${adapterOf(a.path)}: ${W.lora.scale}`, off: d.off || !a.on, set: v => at(a.path, { scale: v ?? 1 }) })}</label>
      ${toggle(a.on, on => at(a.path, { on }), { label: `${W.lora.use}: ${adapterOf(a.path)}`, off: !!d.off })}${cross(`${R.remove}: ${adapterOf(a.path)}`, () => set(held(id).filter(x => x.path !== a.path)), d.off)}</div>`)}
    ${key(W.lora.add, async () => { const p = await chooseFile(W.lora.title, null, ['safetensors', 'gguf', 'bfuzed']); if (p && !held(id).some(a => a.path === p)) set([...held(id), { path: p, scale: 1, on: true }]); }, { sign: 'add', small: true, off: !!d.off })}</div>`;
};

// ---------------------------------------------------------------- logit bias: [{ token, value }]
CONTROLS.pairs = (id, i, d) => {
  const list = i.value ?? [], set = next => change({ [id]: next.length ? next : null }), most = 300, least = i.min ?? -100, top = i.max ?? 100;
  const add = e => {
    e.preventDefault(); const f = e.currentTarget, token = f.token.value.trim(), value = +f.bias.value.replace(',', '.');
    if (!/^\d+$/.test(token) || f.bias.value.trim() === '' || Number.isNaN(value) || value < least || value > top) { own(id).wrong = W.pairs.wrong; draw(); return; }
    own(id).wrong = null; f.reset(); f.token.focus(); set([...held(id).filter(p => p.token !== +token), { token: +token, value }]);
  };
  return html`<div class="settings-pairs">${list.length > 0 && html`<table class="table"><thead><tr><th scope="col">${W.pairs.token}</th><th scope="col" class="num">${W.pairs.value}</th><th></th></tr></thead><tbody>${each(list, p => p.token, p => html`<tr><td>${String(p.token)}</td><td class="num">${String(p.value)}</td><td class="num">${cross(`${R.remove}: ${p.token}`, () => set(held(id).filter(x => x.token !== p.token)), d.off)}</td></tr>`)}</tbody></table>`}
    <form class="settings-pair-add" onsubmit=${add}><input class="field num" name="token" inputmode="numeric" autocomplete="off" aria-label=${W.pairs.token} placeholder=${W.pairs.token} disabled=${!!d.off}><input class="field num" name="bias" inputmode="decimal" autocomplete="off" aria-label=${W.pairs.value} placeholder=${W.pairs.value} disabled=${!!d.off}>${key(W.pairs.add, null, { submit: true, small: true, off: d.off || list.length >= most })}</form></div>`;
};

// ---------------------------------------------------------------- programs BFuzed pauses for. The list is Studio's, what is done with each is a setting
const S = W.studio;
const about = p => [S.kind[p.kind], p.running ? S.runs : p.last ? S.ran(isToday(p.last) ? 'today' : date(p.last)) : null, p.vram ? memory(p.vram) + ' of VRAM' : null].filter(Boolean).join(', ');
CONTROLS.programs = (id, i, d) => {
  const list = Object.entries(store.studio?.programs ?? {}).sort(byOrder), set = (p, what) => change({ [id]: { [p]: what } });
  const drop = p => { set(p, null); if (inStudio) tell('drop', { program: p }); };      // a game that Studio has found is on its own list, too. In a browser only a decision can be taken back, so the cross is there where one was made
  return html`<div class="settings-programs">${!list.length && html`<p class="quiet-words">${S.none}</p>`}
    ${each(list, ([p]) => p, ([p, x]) => html`<div class="settings-program"><span class="settings-program-name"><b data-tip=${p}>${x.name}</b><small>${about(x)}</small></span>
      <span class="pick-box"><select class="pick" aria-label=${x.name} disabled=${!!d.off} value=${x.do} onchange=${async e => { const at = e.currentTarget; if (await set(p, at.value) === false) at.value = x.do; }}>${Object.entries(S.do).map(([v, t]) => html`<option value=${v}>${t}</option>`)}</select></span>${(inStudio || (x.decided ?? x.kind === 'added')) && cross(`${R.remove}: ${x.name}`, () => drop(p), d.off)}</div>`)}
    ${key(S.add, () => addProgram(id), { sign: 'add', small: true, off: !!d.off })}</div>`;
};
// what runs now is asked from Studio; in a browser the programs that hold VRAM are known, as far as the server tells their files, and a file can be named
async function addProgram(id) {
  let open = null; const known = store.studio?.programs ?? {}, take = async (path, s) => { if (await change({ [id]: { [path]: 'pause' } })) s.close(path); };
  const s = sheet({ title: S.addTitle, say: S.addSay, view: s => {
    const list = Object.entries(open ?? {}).filter(([p]) => !(p in known));
    if (!inStudio && !list.length) return html`<p>${S.itsFile}</p>`;
    return html`<h3>${S.running}</h3>${open && !list.length && html`<p class="quiet-words">${S.noneOpen}</p>`}<div class="rows">${each(list, ([p]) => p, ([p, x]) => html`<button type="button" class="row" onclick=${() => take(p, s)}><span class="settings-row-words"><b>${x.name}</b><small>${p}</small></span>${x.vram > 0 && html`<span class="settings-row-end">${memory(x.vram)}</span>`}</button>`)}</div>`;
  }, keys: s => [{ text: S.file, do: async () => { const p = inStudio ? (await choose({ what: 'file', title: S.addTitle, kinds: [{ name: 'Programs', ends: ['exe'] }] }))?.[0] : await chooseFile(S.addTitle, null, ['exe']); if (p) take(p, s); } }, { text: W.presets.cancel, value: null }] });
  open = await openPrograms(); s.redraw();
}
let asks = 0;
const openPrograms = () => inStudio ? new Promise(done => { const mine = 'p' + ++asks, late = setTimeout(() => done({}), 1500); hear(d => { if (d.id === mine && d.programs) { clearTimeout(late); done(d.programs); } }); tell('programs', { id: mine }); })
  : Promise.resolve(Object.fromEntries(Object.entries(store.memory?.holders ?? {}).filter(([, h]) => h.path).map(([name, h]) => [h.path, { name, vram: h.bytes }])));

// ---------------------------------------------------------------- the shortcut: off, with a suggestion one click away; set by pressing it
const caps = keys => keys.split('+').map(k => html`<kbd>${k}</kbd>`);
const NAMES = { ' ': 'Space', ArrowUp: 'Up', ArrowDown: 'Down', ArrowLeft: 'Left', ArrowRight: 'Right' };
let taking = false, silent = 0;
if (inStudio) hear(d => { if ('pressed' in d && taking) { stopTaking(); if (d.pressed) change({ shortcut: d.pressed }); } });
function stopTaking() { if (!taking) return; taking = false; clearTimeout(silent); if (inStudio) tell('keys', { capture: false }); draw(); }
function startTaking() { taking = true; own('shortcut').wrong = null; if (inStudio) tell('keys', { capture: true }); draw(); requestAnimationFrame(() => document.querySelector('.press.is-taking')?.focus()); }
function pressed(e) {
  if (e.key === 'Tab') return;
  e.preventDefault(); e.stopPropagation();
  if (e.key === 'Escape') { stopTaking(); return; }
  if (['Control', 'Alt', 'Shift', 'Meta'].includes(e.key)) { clearTimeout(silent); silent = setTimeout(() => { if (taking) { own('shortcut').wrong = S.blocked; draw(); } }, 3000); return; }
  if (inStudio) return;                          // Studio tells which keys they were, also those a page never sees
  const keys = [e.ctrlKey && 'Ctrl', e.altKey && 'Alt', e.shiftKey && 'Shift', NAMES[e.key] ?? (/^Key|^Digit/.test(e.code) ? e.code.slice(-1) : e.key)].filter(Boolean).join('+');
  stopTaking(); change({ shortcut: keys });
}
CONTROLS.keys = (id, i, d) => {
  const s = store.studio?.shortcut, off = !!d.off, free = s?.free;
  if (taking) return html`<div class="settings-shortcut"><button type="button" class="press is-taking" aria-label=${S.pressing} onkeydown=${pressed} onblur=${stopTaking}>${S.pressing}</button></div>`;
  return html`<div class="settings-shortcut">${i.value ? html`<span class="press is-set">${caps(i.value)}</span>` : html`<span class="quiet-words">${S.off}</span>`}
    ${!i.value && free && key(S.use(free.replaceAll('+', ' ')), () => change({ [id]: free }), { off })}${key(i.value ? S.change : S.press, startTaking, { off, quiet: !!i.value })}${i.value && key(S.turnOff, () => change({ [id]: null }), { off, quiet: true })}</div>`;
};
// what Studio says about the keys that are set: another program has them, or they cannot be used
export const alsoSays = (id, i) => {
  const s = store.studio?.shortcut, free = s?.free; if (i.kind !== 'keys' || !i.value || !s || s.ok || s.keys !== i.value) return [];
  return [{ kind: 'failed', text: [s.text, free && S.free(free.replaceAll('+', ' '))].filter(Boolean).join(' '), keys: free ? [{ what: 'call', text: S.use(free.replaceAll('+', ' ')), path: 'v1/settings', body: { set: { [id]: free } } }] : [] }];
};
