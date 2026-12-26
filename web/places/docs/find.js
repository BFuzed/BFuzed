// What Ctrl K finds in the documents: every document and every heading.
import { get } from '../../base/api.js';
import { address } from '../../base/address.js';
import { plain } from './read.js';
import { W } from './words.js';

let contents = null;
export default async text => {
  if (!text) return [];
  contents ??= await get('docs/contents.json').catch(() => null); if (!contents) return [];
  return contents.groups.flatMap(g => g.files).flatMap(file => { const d = contents.files[file], name = file.replace(/\.md$/, ''); return [{ text: d.title, note: d.say, group: W.title, words: 'help documentation manual', go: address('docs', name) }, ...(d.headings ?? []).map(h => ({ text: plain(h.text), note: d.title, group: W.title, words: 'help documentation', go: address('docs', name, h.id) }))]; });
};
