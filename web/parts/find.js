// Ctrl K: settings, models, actions, places, in one list. Each place says itself what can be found in it (places/<name>/find.js); the words of other programs count, too.
import { html, draw } from '../base/html.js';
import { PLACES, THEME } from '../base/words.js';
import { remoteItems, modelItems } from './remote.js';
import { chooser } from './chooser.js';
import { watch } from '../base/store.js';
import { changeTheme, other } from '../base/shell.js';

const W = { label: 'Find a setting, a model, an action', none: 'Nothing is called that. Try what it does, such as "memory" or "length".', actions: 'Actions', places: 'Places', models: 'Models' };
const MOST = 7;                                  // of each group

// [{ text, note, group, words, go, do, keys }]
async function entries(text) {
  const menu = remoteItems().filter(i => i && i !== '-' && !i.off), inside = menu.filter(i => i.more && i.more !== modelItems).flatMap(i => i.more().filter(x => x && x.do && !x.off && !x.tick).map(x => ({ text: i.text.replace(/: .*/, '') + ': ' + x.text, note: i.note, group: W.actions, do: x.do })));
  const own = [
    ...menu.filter(i => i.do).map(i => ({ text: i.text, note: i.note, group: W.actions, do: i.do })), ...inside, { text: THEME[other()], group: W.actions, words: THEME.words, do: changeTheme }, { text: 'Change model', group: W.actions, words: 'load switch', keys: 'Alt M', do: chooser },
    ...modelItems().filter(i => i && i !== '-' && i.tick === false).map(i => ({ text: 'Load ' + i.text, group: W.models, do: i.do })),
    ...Object.entries(PLACES).map(([id, title], i) => ({ text: title, group: W.places, keys: 'Alt ' + (i + 1), go: '#' + id })),
  ];
  const more = await Promise.all(Object.keys(PLACES).map(p => import(`../places/${p}/find.js`).then(m => m.default(text)).catch(() => [])));
  // the last used models stand in both lists: the menu knows them in every place, the place Models knows all of them
  const seen = new Set(); return [...own, ...more.flat()].filter(e => e.group !== W.models || (!seen.has(e.text) && seen.add(e.text)));
}
const score = (e, words) => { const t = e.text.toLowerCase(), all = [e.text, e.note, e.words].join(' ').toLowerCase(); return words.every(w => all.includes(w)) ? (t.startsWith(words[0]) ? 0 : words.every(w => t.includes(w)) ? 1 : 2) : -1; };
const marked = (text, words) => { const w = words.find(w => text.toLowerCase().includes(w)); if (!w) return text; const i = text.toLowerCase().indexOf(w); return html`${text.slice(0, i)}<mark>${text.slice(i, i + w.length)}</mark>${text.slice(i + w.length)}`; };

let open = null;
export function find() {
  if (open) { open.close(); return; }
  const node = document.createElement('dialog'); node.className = 'palette'; node.setAttribute('aria-label', W.label);
  let text = '', at = 0, all = [], shown = [], turn = 0;
  const look = () => {
    const words = text.toLowerCase().split(/\s+/).filter(Boolean), hits = all.map(e => ({ e, s: words.length ? score(e, words) : e.group === W.actions || e.group === W.places ? 0 : -1 })).filter(h => h.s >= 0).sort((a, b) => a.s - b.s), groups = new Map();
    for (const { e } of hits) { const g = groups.get(e.group) ?? groups.set(e.group, []).get(e.group); if (g.length < MOST) g.push(e); }
    shown = [...groups.values()].flat(); at = Math.min(at, Math.max(0, shown.length - 1));
    draw(node, html`<input type="text" role="combobox" aria-expanded="true" aria-controls="found" aria-activedescendant=${shown.length ? 'found-' + at : null} aria-label=${W.label} placeholder=${W.label} autocomplete="off" spellcheck="false" oninput=${e => { text = e.currentTarget.value; at = 0; look(); renew(); }}>
      <div class="palette-list" id="found" role="listbox">${[...groups].map(([name, list]) => html`<div class="palette-group" role="group" aria-label=${name}><h3>${name}</h3>${list.map(e => { const i = shown.indexOf(e);
        return html`<button type="button" class="palette-item" role="option" tabindex="-1" id=${'found-' + i} aria-selected=${i === at} onclick=${() => take(e)}><span><b>${marked(e.text, words)}</b>${e.note && html` <small>${e.note}</small>`}</span>${e.keys && html`<kbd>${e.keys}</kbd>`}</button>`; })}</div>`)}
        ${!shown.length && html`<p class="palette-none">${W.none}</p>`}</div>`);
  };
  const renew = async () => { const mine = ++turn, list = await entries(text); if (mine === turn && open) { all = list; look(); } };
  const take = e => { close(); if (e.go) location.hash = e.go; else e.do?.(); };
  // what can be found hangs on topics that not every place has open
  const stop = watch(['glance', 'engine', 'library', 'catalog', 'settings', 'downloads'], () => renew());
  const close = () => { if (!open) return; open = null; stop?.(); node.close(); node.remove(); };
  node.addEventListener('keydown', e => {
    const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
    if (step && shown.length) { e.preventDefault(); at = (at + step + shown.length) % shown.length; look(); node.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: 'nearest' }); }
    else if (e.key === 'Enter' && shown[at]) { e.preventDefault(); take(shown[at]); }
    else if (e.key === 'k' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); close(); }
  });
  node.addEventListener('cancel', e => { e.preventDefault(); close(); });
  node.addEventListener('click', e => { if (e.target === node) close(); });
  open = { close }; document.body.append(node); look(); node.showModal(); node.querySelector('input').focus(); renew();
}
