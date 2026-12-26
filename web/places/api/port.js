// The port: looked at while one types, changed without a break, and the question when it is taken at the start.
import { html } from '../../base/html.js';
import { store, watch } from '../../base/store.js';
import { redraw } from '../../base/shell.js';
import { get, post } from '../../base/api.js';
import { manages, running } from '../../base/known.js';
import { here, go } from '../../base/address.js';
import { memory } from '../../base/format.js';
import { key, link, copyKey } from '../../parts/key.js';
import { toggle } from '../../parts/field.js';
import { sheet, help, sorry } from '../../parts/overlay.js';
import { shown } from '../../parts/text.js';
import { PORT as W } from './words.js';

const USUAL = 8816;
let typed = null, found = null, late = 0, busy = false, mine = false;                           // what stands in the field while somebody writes, and what the server says about it

const number = t => /^\d{1,6}$/.test(t.trim()) ? +t : NaN, isPort = n => n >= 1 && n <= 65535;
// what is chosen here holds for the next starts, but a command or a file that names a port has the last word again at its own
const given = s => s.port && s.port_given && s.port_given.port !== s.port && W.given(s.port_given);
// asks the server about a number a moment after the last key; answer(f) gets { port, state, text, next, holder }
const lookUp = (t, still, answer) => {
  const n = number(t); clearTimeout(late);
  if (!isPort(n)) { answer(t.trim() === '' ? null : { port: n, state: 'impossible', text: W.not }); return; }
  late = setTimeout(async () => { let f; try { f = await get('v1/port?port=' + n); } catch (e) { f = { port: n, state: 'wrong', text: e.message }; } if (still(n)) answer(f); }, 180);
};
const back = () => { typed = null; found = null; clearTimeout(late); redraw(); };
function type(t) { typed = t; found = null; if (number(t) !== store.server.port) lookUp(t, n => typed !== null && number(typed) === n, f => { found = f; redraw(); }); redraw(); }

async function change(to, undone = false) {
  if (busy) return; busy = true; redraw();
  // the page goes to the new address together with its server, so what has to be said there stands in the address
  mine = true; go('api', 'port', ...(undone ? [] : ['from-' + store.server.port]));
  try { await post('v1/server/port', { port: to, keep: true }); typed = null; found = null; } catch (e) { go('api', 'port'); if (e.body?.port) found = e.body.port; else sorry(e); }
  busy = false; redraw();
}

export function portRow() {
  const s = store.server, f = found, free = f?.state === 'free', value = typed ?? String(s.port ?? ''), at = here().rest, was = at[0] === 'port' && +(/^from-(\d+)$/.exec(at[1] ?? '')?.[1] ?? 0), moved = was > 0 && was !== s.port && typed === null, n = running();
  const words = f ? free ? W.free(f.port) : f.text + (f.next ? W.next(f.next) : '') : typed !== null && typed.trim() && number(typed) !== s.port ? W.looks : s.port === USUAL ? W.usual : W.own, line = given(s);
  return html`<div class="access-port" id="api-port"><div class="setting-name"><label for="port">${W.title}</label>${help({ title: W.title, text: W.help, option: '--port' })}</div>
    <div class="access-port-field"><input id="port" class="field num" inputmode="numeric" autocomplete="off" maxlength="6" value=${value} aria-invalid=${f && !free ? 'true' : null} aria-describedby=${line ? 'port-words port-given' : 'port-words'} oninput=${e => type(e.currentTarget.value)}
        onkeydown=${e => { if (e.key === 'Escape' && typed !== null) { e.preventDefault(); e.stopPropagation(); back(); } else if (e.key === 'Enter') { e.preventDefault(); if (free) change(f.port); } }} onblur=${() => { if (typed !== null && (!typed.trim() || number(typed) === s.port)) back(); }}></div>
    <p id="port-words" class=${'access-port-words ' + (f && !free ? 'is-bad' : '')} role="status">${words}</p>
    ${f && (free || f.next) && html`<div class="access-port-do">${free ? key(W.change, () => change(f.port), { main: true, busy }) : key(W.use(f.next), () => change(f.next), { busy })}</div>`}
    ${line && html`<p id="port-given" class="access-given">${line}</p>`}
    ${moved && html`<div class="access-moved" role="status"><p><b>${W.changed(s.port)}</b> ${W.need}</p><p><code>${s.address + '/v1'}</code></p><div class="keys">${copyKey(s.address + '/v1', { text: W.copy })}${key(W.undo, () => change(was, true), { small: true, busy })}${n > 0 && html`<span class="is-quiet">${W.ends(n)}</span>`}</div></div>`}</div>`;
}
export const changedHere = () => mine;
export const portClosed = () => { mine = false; typed = null; found = null; clearTimeout(late); };

// ---------------------------------------------------------------- taken at the start
// Never a silent other port: the programs that use the server would get no answer, and nobody would know why. So it is asked, in the interface and in Studio alike
let open = null;
export async function portTaken() {
  const was = store.server.port_problem.port;
  const about = await get('v1/port?port=' + was).catch(() => store.server.port_problem);
  // whoever had it has just ended: then nothing has to be asked
  if (about.state === 'free' && await post('v1/server/port', { port: was }).then(() => true, () => false)) return null;
  if (open || !store.server.port_problem) return open;
  // the server says who has it, in the same words as in the terminal; what stands in brackets there stands below here
  const o = about.holder ?? {}, [, title, more] = /^(.*?)(?: \((.+)\))?\.?$/.exec(about.text), theirs = o.bfuzed && o.address, soon = about.state === 'closing';
  let text = String(about.next ?? ''), state = about.next ? { state: 'free' } : null, still = false, keepIt = true, busy = false;
  const start = async (s, port) => { busy = true; s.redraw(); try { await post('v1/server/port', { port, keep: keepIt }); s.close(true); } catch (e) { state = e.body?.port ?? { state: 'wrong', text: e.message }; } busy = false; s.redraw(); };
  const write = (t, s) => { text = t; state = null; still = false; lookUp(t, n => number(text) === n, f => { state = f; s.redraw(); }); s.redraw(); };
  const again = async s => { try { const f = await get('v1/port?port=' + was); if (f.state === 'free') start(s, was); else { still = true; s.redraw(); } } catch (e) { sorry(e); } };
  const free = () => state?.state === 'free' && isPort(number(text));
  open = sheet({ title, firm: true, say: more ? more.includes(' ') && !more.includes('\\') ? more + '.' : more : o.path && shown(o.path),
    view: s => html`<div class="setting"><div class="setting-name"><label for="port-other">${W.field}</label></div><p class="setting-help">${W.fieldNote}</p><div class="setting-input"><input id="port-other" class="field num" inputmode="numeric" maxlength="6" autocomplete="off" value=${text} aria-invalid=${state && state.state !== 'free' ? 'true' : null} oninput=${e => write(e.currentTarget.value, s)} onkeydown=${e => { if (e.key === 'Enter' && free()) start(s, number(text)); }}></div>
        ${(still || state?.text && state.state !== 'free') && html`<p class="setting-note is-bad" role="alert"><span>${still ? W.still(was) : state.text}${!still && state.next && html`${W.next(state.next)} ${link(W.use(state.next), () => write(String(state.next), s))}`}</span></p>`}</div>
      <div class="setting"><div class="setting-name"><label for="port-keep">${W.keep}</label></div><p class="setting-help">${W.keepNote(was)}</p><div class="setting-input">${toggle(keepIt, v => { keepIt = v; }, { id: 'port-keep' })}</div></div>${o.vram > 0 && html`<p class="is-quiet">${W.vram(memory(o.vram))}</p>`}`,
    keys: () => [theirs && { text: W.open, main: true, do: () => { location.href = o.address; } }, { text: W.start(isPort(number(text)) ? number(text) : ''), main: !theirs && !soon, off: !free(), busy, do: s => start(s, number(text)) }, { text: W.again(was), main: soon, do: again }, { text: W.quit, do: () => { post('v1/server/stop', {}).catch(sorry); } }] });
  open.done.then(() => { open = null; });
  return open;
}
// asked for as long as the server has no port of its own; whoever closes the sheet is asked again when the page is loaded anew
let asked = false;
export function watchPort() { watch(['server'], () => { const p = store.server?.port_problem; if (p && !p.using && manages() && !asked) { asked = true; portTaken(); } else if (!p || p.using) { asked = false; open?.close(null); } }); }
