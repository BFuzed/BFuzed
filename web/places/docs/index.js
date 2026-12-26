// The documents that come with the program: read here without the internet, searched as a whole, and led to by every question mark. #docs/models/ple is models.md at its heading "PLE".
// The texts are Markdown files (docs/ of the program); contents.json says which there are, in which order, and what their headings are.
import { html, each } from '../../base/html.js';
import { redraw } from '../../base/shell.js';
import { get, getText } from '../../base/api.js';
import { address } from '../../base/address.js';
import { key, link } from '../../parts/key.js';
import { search } from '../../parts/field.js';
import { blocks, plain } from './read.js';
import { block, inline } from './draw.js';
import { W } from './words.js';

let contents = null, wrong = null, find = '', whole = false, all = false;          // whole: every document has been fetched, for the search
const docs = new Map();                                                          // file -> { blocks, parts } or { wrong }; null while it comes

async function askContents() { try { contents = await get('docs/contents.json'); } catch (e) { wrong = e.message; } redraw(); }
async function ask(file) {
  if (docs.get(file) === null || docs.get(file)?.blocks) return;
  docs.set(file, null);
  try { const b = blocks(await getText('docs/' + file)); docs.set(file, { blocks: b, parts: partsOf(b) }); } catch (e) { docs.set(file, { wrong: e.message }); }
}
// for the search: a document cut at its headings, as plain words
function partsOf(list) {
  const out = []; for (const b of list) {
    if (b.kind === 'heading') out.push({ id: b.level === 1 ? '' : b.id, title: plain(b.text), text: '' });
    else if (out.length) out.at(-1).text += ' ' + (b.kind === 'table' ? [b.head, ...b.rows].flat().map(plain).join('  ') : b.kind === 'list' ? b.items.map(plain).join('  ') : b.kind === 'code' ? b.text : plain(b.text));
  }
  return out;
}
const files = () => contents ? contents.groups.flatMap(g => g.files) : [], nameOf = file => file.replace(/\.md$/, ''), titleOf = file => contents?.files[file]?.title ?? nameOf(file);

// ---- the search: every word has to be there; what stands in a heading comes first
function hits() {
  const words = find.toLowerCase().split(/\s+/).filter(Boolean), out = [];
  for (const file of files()) for (const p of docs.get(file)?.parts ?? (contents.files[file].headings ?? []).map(h => ({ id: h.id, title: h.text, text: '' }))) {
    const title = p.title.toLowerCase(), text = p.text.toLowerCase(); if (!words.every(w => title.includes(w) || text.includes(w))) continue;
    const at = Math.max(0, text.indexOf(words.find(w => text.includes(w)) ?? '')), from = at < 50 ? 0 : p.text.indexOf(' ', at - 50) + 1;
    out.push({ file, id: p.id, title: p.title, rank: words.filter(w => title.includes(w)).length * 10 + (p.id === '' ? 1 : 0), say: (from ? '… ' : '') + p.text.slice(from, from + 150).trim() + (p.text.length > from + 150 ? ' …' : '') });
  }
  return out.sort((a, b) => b.rank - a.rank);
}
const marked = text => { const words = find.split(/\s+/).filter(w => w.length > 1); if (!words.length) return text; const rx = new RegExp('(' + words.map(w => w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|') + ')', 'gi'); return text.split(rx).map((t, i) => i % 2 ? html`<mark>${t}</mark>` : t); };
async function type(v) { find = v.trim(); all = false; redraw(); if (find && !whole) { whole = true; await Promise.all(files().map(ask)); redraw(); } }

// ---- one document
let there = '';                                                                   // which heading was scrolled to, so that it happens once
function article(file, id) {
  const d = docs.get(file); if (!d) return html`<article class="panel docs-text" aria-busy="true"><h1>${titleOf(file)}</h1></article>`;
  if (d.wrong) return html`<article class="panel docs-text"><h1>${W.notHere}</h1><p>${W.missing(file)}</p><p>${link(W.start, '#docs')}</p></article>`;
  const at = file + '#' + (id ?? ''), list = files(), i = list.indexOf(file), next = i >= 0 ? list[i + 1] : null, before = i > 0 ? list[i - 1] : null;
  if (there !== at) { there = at; requestAnimationFrame(() => requestAnimationFrame(() => { const h = id && document.getElementById('docs-' + id); if (h) { h.scrollIntoView(); h.classList.remove('is-sought'); void h.offsetWidth; h.classList.add('is-sought'); } else scrollTo(0, 0); })); }
  return html`<article class="panel docs-text"><p class="docs-back">${link(W.title, '#docs')}</p>${each(d.blocks, (_, i) => file + i, b => block(b, file))}
    ${(before || next) && html`<footer class="docs-next"><span>${before && html`<small>${W.before}</small>${link(titleOf(before), address('docs', nameOf(before)))}`}</span><span>${next && html`<small>${W.next}</small>${link(titleOf(next), address('docs', nameOf(next)))}`}</span></footer>`}</article>`;
}
const onThisPage = file => { const h = (contents?.files[file]?.headings ?? docs.get(file)?.blocks?.filter(b => b.kind === 'heading' && b.level > 1) ?? []).filter(h => h.level === 2 || h.level === 3); return h.length > 2 && html`<nav class="docs-page" aria-label=${W.page}><h2>${W.page}</h2>${h.map(h => html`<a class=${h.level === 3 ? 'is-below' : ''} href=${address('docs', nameOf(file), h.id)}>${plain(h.text)}</a>`)}</nav>`; };

export default {
  alone: true,                                   // somebody may be reading how to help just when the server is gone
  topics: [],
  view({ rest: [name, id] }) {
    const file = name ? name + '.md' : 'README.md'; if (!docs.has(file)) ask(file).then(redraw);        // together with the contents, not behind them
    if (!contents) { if (wrong === null) { wrong = ''; askContents(); } else if (wrong) return html`<div class="docs-text"><h1>${W.title}</h1><p>${wrong}</p>${key(W.again, () => { wrong = null; redraw(); })}</div>`; return html`<h1 class="only-read">${W.title}</h1>`; }
    const found = find && hits(), shown = found && (all ? found : found.slice(0, 30));
    return html`<div class=${'docs ' + (name ? 'is-open' : '') + (find ? ' is-search' : '')}>
      <nav class="docs-list" aria-label=${W.title}>${search(find, type, W.search)}<div class="subjects"><a href="#docs" aria-current=${!name ? 'page' : null}>${W.title}</a>${contents.groups.map(g => html`<h3>${g.title}</h3>${g.files.map(f => html`<a href=${address('docs', nameOf(f))} aria-current=${f === file ? 'page' : null} onclick=${() => { find = ''; }}>${titleOf(f)}</a>`)}`)}</div></nav>
      ${find ? html`<section class="panel docs-found" aria-label=${W.found}><h1>${found.length ? W.results(found.length) : W.nothing}</h1>${each(shown, h => h.file + '#' + h.id, h => html`<a class="docs-hit" href=${address('docs', nameOf(h.file), ...(h.id ? [h.id] : []))} onclick=${() => { find = ''; }}><b>${marked(h.title)}</b><small>${titleOf(h.file)}</small>${h.say && html`<span>${marked(h.say)}</span>`}</a>`)}${found.length > shown.length && link(W.more(found.length - shown.length), () => { all = true; redraw(); })}</section>` : html`${article(file, id)}${onThisPage(file)}`}</div>`;
  },
  closed() { there = ''; find = ''; },
};
export { inline };
