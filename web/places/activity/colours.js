// The colour of a client or of a model belongs to it, not to its place in a list: a filter or another week never paints the others anew. Five have one of their own, the rest shares one (0).
// Who has which is kept by the server with everything else the interface remembers.
import { kept, keep } from '../../base/known.js';

const MOST = 5;
// keys: the most used first. -> Map key -> 1 to 5; what is missing in it belongs to the rest
export function colours(kind, keys) {
  const name = 'colours-' + kind, all = kept(name, {}), top = keys.slice(0, MOST), out = new Map(), used = new Set(), news = {};
  for (const k of top) if (all[k] && !used.has(all[k])) { out.set(k, all[k]); used.add(all[k]); }
  for (const k of top) if (!out.has(k)) {
    const free = [1, 2, 3, 4, 5].filter(c => !used.has(c)), nobody = free.find(c => !Object.values(all).includes(c)) ?? free[0];
    out.set(k, nobody); used.add(nobody); news[k] = nobody;
  }
  if (Object.keys(news).length) queueMicrotask(() => keep({ [name]: { ...Object.fromEntries(Object.entries(kept(name, {})).filter(([k, c]) => !top.includes(k) || out.get(k) === c)), ...news } }));
  return out;
}
