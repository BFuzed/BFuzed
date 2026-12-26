// The texts of the documents and of the recipes, drawn. A text never becomes markup: read.js takes it apart, and every piece goes into the page as text.
import { html, each } from '../../base/html.js';
import { store } from '../../base/store.js';
import { address } from '../../base/address.js';
import { code } from '../../parts/text.js';
import { blocks, pieces } from './read.js';

// in the documents the server is always http://127.0.0.1:8816; here it is the one that is being read from, so that everything can be copied as it is
const WRITTEN = 'http://127.0.0.1:8816';
const here = text => { const s = store.server, own = s?.local ? s.address : s ? location.origin : null; return own && own !== WRITTEN ? text.replaceAll(WRITTEN, own) : text; };

// `code`, **bold**, [links]. A link to another document: models.md#ple; to a place of the interface: #api/network
export const inline = (text, file = null) => pieces(text).map(p => typeof p === 'string' ? p : p.code !== undefined ? html`<code>${here(p.code)}</code>` : p.strong ? html`<b>${p.strong.map(q => typeof q === 'string' ? q : html`<code>${here(q.code ?? '')}</code>`)}</b>` : linked(p, file));
function linked(p, file) {
  const words = p.link.map(q => typeof q === 'string' ? q : html`<code>${q.code ?? ''}</code>`), m = /^([\w.-]+\.md)?(?:#([\w./-]*))?$/.exec(p.to);
  if (/^https?:/.test(p.to)) return html`<a class="link" href=${p.to} target="_blank" rel="noreferrer">${words}</a>`;
  if (m && !m[1] && m[2] && /^(dashboard|models|api|activity|settings)(\/|$)/.test(m[2])) return html`<a class="link" href=${'#' + m[2]}>${words}</a>`;
  return m ? html`<a class="link" href=${address('docs', ...[(m[1] ?? file ?? '').replace(/\.md$/, ''), m[2]].filter(Boolean))}>${words}</a>` : html`${words}`;
}

export const drawText = (text, file) => each(blocks(text), (_, i) => i, b => block(b, file));
export function block(b, file) {
  if (b.kind === 'heading') return b.level === 1 ? html`<h1>${inline(b.text, file)}</h1>` : b.level === 2 ? html`<h2 id=${'docs-' + b.id}>${inline(b.text, file)}</h2>` : b.level === 3 ? html`<h3 id=${'docs-' + b.id}>${inline(b.text, file)}</h3>` : html`<h4 id=${'docs-' + b.id}>${inline(b.text, file)}</h4>`;
  if (b.kind === 'list') return b.start === null ? html`<ul>${b.items.map(i => html`<li>${inline(i, file)}</li>`)}</ul>` : html`<ol start=${b.start}>${b.items.map(i => html`<li>${inline(i, file)}</li>`)}</ol>`;
  if (b.kind === 'table') return html`<div class="docs-table" tabindex="0" role="region" aria-label="Table"><table class="table"><thead><tr>${b.head.map(c => html`<th>${inline(c, file)}</th>`)}</tr></thead><tbody>${b.rows.map(r => html`<tr>${r.map(c => html`<td class=${c.length < 34 && /^(`[^`]+`|[\d.,~+x×-]+( ?%| \S{1,8})?)$/.test(c) ? 'is-one' : ''}>${inline(c, file)}</td>`)}</tr>`)}</tbody></table></div>`;
  if (b.kind === 'code') return code(here(b.text));
  return html`<p>${inline(b.text, file)}</p>`;
}
