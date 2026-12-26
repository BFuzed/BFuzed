// What Ctrl K finds here: every model and level with what can be done with it now, the folders, the downloads, and the words other programs use for the same things.
import { store } from '../../base/store.js';
import { address } from '../../base/address.js';
import { manages } from '../../base/known.js';
import { models, standing, items, settled, best } from './data.js';
import * as do_ from './actions.js';
import { addFromDisk } from './disk.js';
import { W } from './words.js';

const MODELS = 'Models', ACTIONS = 'Actions';
export default async () => {
  if (!manages() || !store.library) return [];
  const all = models(), out = [];
  for (const m of all) {
    out.push({ text: m.title, note: m.good_at, group: MODELS, words: `${m.maker ?? ''} ${m.id} gguf hugging face hub library quant`, go: address('models', m.id) });
    for (const l of m.levels) { const s = standing(l); if (l.state === 'ready' && !l.loaded) out.push({ text: `Load ${m.title} ${l.number}`, note: l.fit?.text, group: MODELS, words: `${l.name} ${l.api ?? ''} ${l.nick ?? ''} level quant start`, do: () => do_.load(l) }); else out.push({ text: `${m.title} ${l.name}`, note: s.words || l.fit?.text, group: MODELS, words: `${l.api ?? ''} ${l.nick ?? ''} download get quant level`, go: address('models', m.id, l.name) }); }
    for (const f of m.files) out.push({ text: `${f.title}, ${m.title}`, note: f.text, group: MODELS, words: f.role === 'ple' ? 'engram n-gram embedding per-layer embeddings' : 'drafter dflash speculative assistant model mtp', go: address('models', m.id, f.role) });
  }
  const named = all.find(m => m.here && best(m)), level = named && (named.levels.find(l => l.loaded) ?? best(named));
  return [...out,
    ...(level ? [{ text: W.name.title, note: level.title, group: ACTIONS, words: 'nickname alias rename served model name id', do: () => do_.nameIt(level) }] : []),
    { text: W.shelf.add, note: W.picker.anySay, group: ACTIONS, words: 'import model file folder path gguf drive', do: () => addFromDisk() },
    { text: W.folders.title, note: W.folders.models, group: ACTIONS, words: 'models folder directory location path move change where', go: '#models/folders' },
    { text: W.shelf.refresh, group: ACTIONS, words: 'refresh rescan reload catalog', do: do_.refresh },
    ...(items().some(d => !settled(d)) ? [{ text: W.tray.title, group: ACTIONS, words: 'pause resume limit speed', go: '#models/downloads' }] : [])];
};
