// Words, names and text to take along.
import { html } from '../base/html.js';
import { copyKey } from './key.js';

export const head = (title, say, ...keys) => html`<header class="place-head"><h1>${title}</h1>${say && html`<p>${say}</p>`}${keys.some(Boolean) && html`<div class="keys">${keys}</div>`}</header>`;
export const panelHead = (title, say, ...keys) => html`<header class="panel-head"><h2>${title}</h2>${say && html`<p>${say}</p>`}${keys.some(Boolean) && html`<div class="keys">${keys}</div>`}</header>`;
// a value one types into another program: name, value, Copy
export const copyRow = (label, value, { note, shown } = {}) => html`<div class="copy-row"><span>${label}${note && html`<small>${note}</small>`}</span><code>${shown ?? value}</code>${value && copyKey(value, { label: 'Copy ' + label })}</div>`;
export const code = (text, { label = 'Example' } = {}) => html`<div class="code"><pre tabindex="0" aria-label=${label}><code>${text}</code></pre>${copyKey(text)}</div>`;
// nothing here yet: the dark wire, one sentence, one way on
export const empty = (text, way) => html`<div class="empty"><i class="wire"></i><p>${text}</p>${way}</div>`;

// a path as it is shown: it breaks behind a separator, inside a name only when there is no other way
export const shown = path => (path ?? '').match(/[^\\/]*[\\/]*/g).filter(Boolean).map(piece => html`${piece}<wbr>`);
