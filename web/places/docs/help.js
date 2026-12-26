// Where the documents explain a thing: await docsOf('temp') -> '#docs/settings/temperature'; null when they do not. The words are the keys of the settings and those of docs/contents.json, "help".
import { get } from '../../base/api.js';
import { address } from '../../base/address.js';

let words = null;
export async function docsOf(word) {
  words ??= get('docs/contents.json').then(c => c.help ?? {}, () => ({}));
  const to = (await words)[word]; if (!to) return null;
  const [file, id] = to.split('#'); return address('docs', file.replace(/\.md$/, ''), ...(id ? [id] : []));
}
