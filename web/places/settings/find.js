// What Ctrl K finds in Settings: rows by their name, their words elsewhere and their option; subjects; and an answer where another program has a word and BFuzed needs no setting.
import { store } from '../../base/store.js';
import { hits, answersFor, addressOf } from './finding.js';
import { settingRow } from './row.js';
import { hasAuto, titleOf, main, isTheirs, isPast } from './data.js';
import { SUBJECTS, W } from './words.js';
import { finds } from './reports.js';

const there = s => s.group !== 'studio' || store.server?.edition === 'studio';
export default async function find(text = '') {
  const items = main()?.items ?? {}, words = i => [i.option, i.part, i.help, ...(i.find ?? []), ...(i.choices ?? []).map(c => c.title)].filter(Boolean).join(' ');
  const rows = (text ? hits(text).map(h => [h.k, h.i]) : Object.entries(items).filter(([k, i]) => !isTheirs(k) && !isPast(k, i)))
    .map(([k, i]) => ({ text: titleOf(i), note: i.kind === 'switch' ? i.text ?? i.auto?.text : i.value == null && hasAuto(i) ? W.row.autoIs(i.auto?.text ?? W.row.none) : i.text ?? i.auto?.text ?? null, group: i.subject === 'api' ? W.api : W.title, words: `${words(i)} ${text}`, go: addressOf(k, i), row: () => settingRow(k, { plain: true }) }));
  return [...rows, ...finds().map(f => ({ text: f.text, note: f.note ?? null, group: W.title, words: `${f.words} settings`, ...(f.do ? { do: f.do } : { go: '#settings/reports' }) })), ...SUBJECTS.filter(there).map(s => ({ text: s.title, group: W.title, words: 'settings', go: '#settings/' + s.id })), ...answersFor(text).map(a => ({ text: a.text, group: 'Answers', words: text, ...(a.go ? { go: a.go } : { do() {} }) }))];
}
