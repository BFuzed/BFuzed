// What a number draws. Everything goes from 0 to 1; colours and shapes stand in look/parts.css.
import { html, each, use } from '../base/html.js';
import { memory, none, DASH } from '../base/format.js';

const n = v => Math.max(0, Math.min(1, v || 0)).toFixed(4);

// the thin line of light: requests, downloads. kind: is-prompt (prefill), is-live (lit from end to end: it runs, and nobody knows how long), is-held, is-dim, is-bad
export const thread = (done, kind = '') => html`<i class="thread ${kind}" style="--done:${n(done)}"></i>`;

// memory, always in this order and always with its name
export const MEMORY = { weights: 'Weights', kv: 'KV cache', buffers: 'Compute buffers', cache: 'Prompt cache', others: 'Other programs' };
const inOrder = parts => Object.keys(MEMORY).filter(k => parts?.[k] > 0).map(k => ({ what: k, name: MEMORY[k], bytes: parts[k] }));

// "Weights 11.4 GB" stands inside its part of the bar where all of it fits with some air, and in the legend everywhere else. Looked at only when the width of one of the two has changed.
const named = word => {
  let box;
  const sized = new ResizeObserver(() => {
    const fill = word.parentElement;
    if (!box) { box = fill.closest('.tube').parentElement; sized.observe(fill); }
    box.classList.toggle('has-word', fill.offsetWidth - word.offsetLeft - word.offsetWidth >= (box.classList.contains('has-word') ? 5 : 10));      // a little slack: a figure that moves does not make it jump
  });
  sized.observe(word);
  return { gone() { sized.disconnect(); box?.classList.remove('has-word'); } };
};

export function tube(parts, total, { thin, label = '' } = {}) {
  let from = 0;
  const list = total ? inOrder(parts).map(p => { const part = Math.min(p.bytes / total, 1 - from), at = from; from += part; return { ...p, part, at }; }) : [];
  return html`<div class="tube ${thin && 'thin'}" role="img" aria-label=${label + ': ' + list.map(p => p.name + ' ' + memory(p.bytes)).join(', ')}>${each(list, p => p.what, p => html`<i class="fill fill-${p.what}" style="--from:${n(p.at)};--part:${n(p.part)}">${!thin && p.what === 'weights' && html`<em ${use(named)}>${p.name} ${memory(p.bytes)}</em>`}</i>`)}</div>`;
}
// open: { others: () => ... } makes that name a key
export const legend = (parts, { open = {} } = {}) => html`<div class="legend">${each(inOrder(parts), p => p.what, p => html`<span class="of-${p.what}"><i class="fill-${p.what}"></i>${open[p.what] ? html`<button type="button" class="link" onclick=${open[p.what]}>${p.name}</button>` : p.name}<b>${memory(p.bytes)}</b></span>`)}</div>`;

// a reading with a fine line below it: gauge('Power', 468, 'W', 468 / 600, { of: 'of 600' })
export const gauge = (title, figure, unit, at, { of, warn } = {}) => html`<div class="gauge ${warn && 'is-warn'}" style="--at:${n(at)}"><small>${title}</small><b>${none(figure) ? DASH : figure + ' ' + unit}${of && !none(figure) && html`<span>${of}</span>`}</b><i></i></div>`;

// does it fit: vram, ram, disk as parts of the longest bar of the list, line: where your VRAM ends
export const fitBar = ({ vram = 0, ram = 0, disk = 0, line = null }, text) => html`<span class="fit ${line === null && 'no-line'}" style="--vram:${n(vram)};--ram:${n(ram)};--disk:${n(disk)};--line-at:${n(line ?? 1)}"><i class="fit-bar"></i>${text}</span>`;
