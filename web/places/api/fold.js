// A part that is folded away until somebody wants it, with a few words that say what is in it. The server remembers which ones are open.
import { html } from '../../base/html.js';
import { kept, keep } from '../../base/known.js';
import { sign } from '../../parts/sign.js';

// the part an address leads to is open from the first picture on, before it is noted: only then is there something to go to
let ahead = null;
export const lead = id => { ahead = id; };
const isOpen = id => ahead === id || !!kept('open', {})[id];
export const setOpen = (id, on) => { ahead = null; if (!!kept('open', {})[id] !== on) keep({ open: { ...kept('open', {}), [id]: on } }); };
export const fold = (id, title, say, view) => { const on = isOpen(id); return html`<section class="api-fold" id=${'api-' + id}><h2><button type="button" class="api-fold-key" aria-expanded=${on} aria-controls=${'api-fold-' + id} onclick=${() => setOpen(id, !on)}>${sign('right')}<b>${title}</b>${!on && html`<span>${say}</span>`}</button></h2><div class="api-fold-body" id=${'api-fold-' + id} hidden=${!on}>${on && view()}</div></section>`; };
