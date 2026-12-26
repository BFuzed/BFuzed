// Keys: what the hand presses.
//   key('Load', () => ..., { main, danger, quiet, small, sign, tip, label, off, busy, done, menu })     off: true, or why not: then the key is locked and says it
//   keyPair('Unload', unload, more, { ... })     two in one: the second half opens a menu
//   link('Show the error', '#activity/errors') or link('Keep loaded', () => ...)
//   dots(() => items)     the three dots
//   copyKey(text or () => text, { text: 'Copy', small })
import { html } from '../base/html.js';
import { sign } from './sign.js';
import { menu, notice } from './overlay.js';

export function key(text, onclick, { main, danger, quiet, small, sign: name, tip, label, off, busy, done = 0, menu: opens, id, submit } = {}) {
  const why = typeof off === 'string' ? off : null;
  return html`<button type=${submit ? 'submit' : 'button'} id=${id ?? null} class="key ${main && 'main'} ${danger && 'danger'} ${quiet && 'quiet'} ${small && 'small'} ${!text && 'round'} ${busy && 'is-busy'}" style=${busy ? '--done:' + done : null}
    disabled=${off === true} aria-disabled=${why ? 'true' : null} aria-label=${label ?? null} aria-haspopup=${opens ? 'menu' : null} data-tip=${why ?? tip ?? (!text ? label : null)} onclick=${e => { if (!why) onclick?.(e); }}>${name && sign(name)}${text}</button>`;
}
export const keyPair = (text, onclick, more, { label = 'More', ...set } = {}) => html`<span class="key-pair">${key(text, onclick, set)}<button type="button" class="key key-more ${set.main && 'main'} ${set.small && 'small'}" aria-label=${label} aria-haspopup="menu" aria-expanded="false" disabled=${set.off === true} onclick=${e => more(e.currentTarget)}>${sign('down')}</button></span>`;
export const link = (text, to, { tip, label } = {}) => typeof to === 'string'
  ? html`<a class="link" href=${to} data-tip=${tip ?? null} aria-label=${label ?? null} target=${/^https?:/.test(to) ? '_blank' : null} rel=${/^https?:/.test(to) ? 'noreferrer' : null}>${text}</a>`
  : html`<button type="button" class="link" data-tip=${tip ?? null} aria-label=${label ?? null} onclick=${to}>${text}</button>`;
export const dots = (items, label = 'More') => html`<button type="button" class="key quiet round small" aria-label=${label} aria-haspopup="menu" aria-expanded="false" onclick=${e => menu(e.currentTarget, items, { align: 'end', label })}>${sign('dots')}</button>`;

// the clipboard; also where the page does not come from this computer and the browser refuses the short way
export async function copy(text) {
  try { await navigator.clipboard.writeText(text); return true; } catch {
    const area = document.createElement('textarea');
    area.value = text; area.style.cssText = 'position:fixed;top:0;opacity:0'; (document.querySelector('dialog[open]') ?? document.body).append(area); area.select();
    let done = false; try { done = document.execCommand('copy'); } catch { /* said below */ }
    area.remove();
    if (!done) notice('The browser does not allow copying. Select the text and copy it by hand.', { bad: true, id: 'copy' });
    return done;
  }
}
// the word on the key is the answer: "Copied", for a moment
export const copyKey = (text, { text: word = 'Copy', small = true, main, label, quiet } = {}) => html`<button type="button" class="key ${small && 'small'} ${main && 'main'} ${quiet && 'quiet'}" aria-label=${label ?? null} onclick=${async e => {
  const at = e.currentTarget; if (!await copy(typeof text === 'function' ? await text() : text)) return;
  const words = [...at.childNodes].find(n => n.nodeType === 3); words.data = 'Copied'; clearTimeout(at.back); at.back = setTimeout(() => { words.data = word; }, 1500);
}}>${word}</button>`;
