// Activity: what has it done? From far to near: Statistics (months), Requests (the last ones), Log (every line), Errors (what went wrong).
import { html } from '../../base/html.js';
import { store } from '../../base/store.js';
import { kept, keep } from '../../base/known.js';
import { address } from '../../base/address.js';
import { PARTS } from './words.js';
import * as statistics from './statistics.js';
import * as requests from './requests.js';
import * as log from './log.js';
import * as errors from './errors.js';

const parts = { statistics, requests, log, errors };
const TOPICS = { statistics: ['recent', 'library', 'catalog'], requests: ['recent', 'library', 'catalog'], log: ['log'], errors: ['library', 'catalog'] };
const partOf = rest => PARTS[rest[0]] ? rest[0] : PARTS[kept('activity')] ? kept('activity') : 'statistics';

export default {
  topics: ({ rest }) => ['errors', 'clients', ...TOPICS[partOf(rest)]],
  view(at) {
    const name = partOf(at.rest), part = parts[name], fresh = store.errors?.new ?? 0;
    return html`<h1 class="only-read">Activity</h1>
      <div class="activity-top"><nav class="tabs" aria-label="Activity">${Object.entries(PARTS).map(([id, title]) => html`<a href=${address('activity', id)} aria-current=${id === name ? 'page' : null}>${title}${id === 'errors' && fresh > 0 && html`<span class="count is-bad">${fresh}</span>`}</a>`)}</nav>
        <div class="activity-tools">${part?.tools?.(at)}</div></div>
      ${part?.view(at)}`;
  },
  target: at => parts[partOf(at.rest)]?.target?.(at),
  opened(at) {
    const name = partOf(at.rest);
    if (PARTS[at.rest[0]] && name !== 'errors' && kept('activity') !== name) keep({ activity: name });           // the last one used comes first the next time; to an error leads its own way
    for (const [other, p] of Object.entries(parts)) if (other !== name) p.closed?.();
    parts[name]?.opened?.(at);
  },
  closed() { for (const p of Object.values(parts)) p.closed?.(); },
};
