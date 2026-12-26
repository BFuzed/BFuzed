// What Ctrl K finds in Activity: its four parts, the requests of each client, and the errors by their title.
import { store } from '../../base/store.js';
import { address } from '../../base/address.js';
import { when } from '../../base/format.js';
import { PARTS, REQUEST, UNNAMED } from './words.js';

const WORDS = { statistics: 'usage tokens a day week month history speed slower ttft time to first token median dashboard analytics export csv', requests: 'history last calls sessions traffic', log: 'logs console output lines run verbose', errors: 'crash failed report bug problem exception' }, ACTIVITY = 'Activity';
export default async () => [
  ...Object.entries(PARTS).map(([id, text]) => ({ text, note: id === 'errors' && store.errors?.new ? store.errors.new + ' new' : null, group: ACTIVITY, words: WORDS[id], go: address('activity', id) })),
  ...Object.entries(store.clients?.seen ?? {}).filter(([, c]) => c.requests > 0).map(([id, c]) => ({ text: `Requests of ${c.name || id || UNNAMED}`, group: ACTIVITY, words: 'client ' + id, go: address('activity', 'requests', { client: c.name || id || '-' }) })),
  { text: REQUEST.strands[3600], group: ACTIVITY, words: 'requests timeline strands', go: '#activity/requests' },
  // of errors with the same title the newest
  ...Object.entries(store.errors?.files ?? {}).sort((a, b) => a[1].order - b[1].order).filter(([, e], i, all) => all.findIndex(o => o[1].title === e.title) === i).slice(0, 5).map(([name, e]) => ({ text: e.title, note: when(e.time), group: ACTIVITY, words: 'error crash ' + (e.message ?? ''), go: address('activity', 'errors', name) })),
];
