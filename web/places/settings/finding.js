// Looking for a setting by its name, its help, its choices, its option, or by the word another program uses for it.
import { store } from '../../base/store.js';
import { redraw } from '../../base/shell.js';
import { book, isTheirs, isPast } from './data.js';
import { SUBJECTS, ANSWERS } from './words.js';

export const slug = title => title.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
const plain = t => String(t ?? '').toLowerCase().replace(/[_-]+/g, ' ').replace(/\s+/g, ' ').trim();

// the row an address means: its key, the slug of its title, or its option
export function place(word) {
  const items = store.settings?.items ?? {}, w = word.replace(/^--/, '');
  const hit = items[w] ? [w, items[w]] : Object.entries(items).find(([, i]) => slug(i.title) === w || i.option === '--' + w) ?? Object.entries(items).find(([, i]) => i.part && (slug(i.part + ' ' + i.title) === w || slug(i.part) === w));
  return hit ? { key: hit[0], subject: hit[1].subject } : null;
}
// a row that stands under API has its address there
export const addressOf = (key, i) => i.subject === 'api' ? '#api/more/' + key : '#settings/' + (Object.values(store.settings?.items ?? {}).filter(x => slug(x.title) === slug(i.title)).length === 1 ? slug(i.title) : key);

// how well a row fits, lowest first; -1: not at all
function rank(key, i, words) {
  const title = plain(i.title), names = [title, plain(key), plain(i.option), ...(i.find ?? []).map(plain)], rest = plain([i.help, i.part, ...(i.choices ?? []).map(c => c.title)].join(' ')), all = names.join(' ') + ' ' + rest, text = words.join(' ');
  if (!words.every(w => all.includes(w))) return -1;
  return title === text ? 0 : names.some(n => n === text) ? 1 : title.startsWith(text) ? 2 : words.every(w => title.includes(w)) ? 3 : words.every(w => names.join(' ').includes(w)) ? 4 : 5;
}
export function hits(text) {
  const words = plain(text).split(' ').filter(Boolean); if (!words.length) return [];
  const ranked = Object.entries(book()?.items ?? {}).filter(([k, i]) => !isTheirs(k) && !isPast(k, i)).map(([k, i]) => ({ k, i, r: rank(k, i, words) })).filter(h => h.r >= 0).sort((a, b) => a.r - b.r);
  // when the words name something exactly, what only mentions them stays away
  return ranked.length && ranked[0].r <= 1 && ranked.length > 6 ? ranked.filter(h => h.r <= 4) : ranked;
}
export function answersFor(text) {
  const t = plain(text); if (t.length < 2) return [];
  const own = ANSWERS.filter(a => a.words.some(w => plain(w) === t || (t.length > 3 && plain(w).startsWith(t)))), others = Object.entries(book()?.others ?? {}).filter(([k, say]) => t.length > 2 && (plain(k).includes(t) || plain(say.split(':')[0]).includes(t))).map(([, text]) => ({ text }));        // "MTP: only with Qwen 4 35B."
  return [...own, ...others.slice(0, 3)];
}

// port, network and keys live under API; its own list says what is there
let api = null;
const elsewhere = text => { if (api === null) { api = []; import('../api/find.js').then(async m => { api = await m.default(text); redraw(); }).catch(() => { /* not there: nothing to find */ }); } const words = plain(text).split(' ').filter(Boolean); const called = e => words.every(w => plain(e.text).includes(w)) ? 0 : 1; return words.length ? api.filter(e => e.go && words.every(w => plain([e.text, e.words, e.note].join(' ')).includes(w))).sort((a, b) => called(a) - called(b)).slice(0, 5) : []; };

export function found(text) {
  const words = plain(text).split(' ').filter(Boolean), there = s => s.group !== 'studio' || store.server?.edition === 'studio';
  return { keys: hits(text).map(h => h.k), subjects: SUBJECTS.filter(s => there(s) && words.length && words.every(w => plain(s.title).includes(w))).slice(0, 4), elsewhere: elsewhere(text) };
}
