// Every path of the server: what it is for, whether it works now, and an example that runs as it is.
import { html } from '../../base/html.js';
import { store } from '../../base/store.js';
import { manages, state, isUp } from '../../base/known.js';
import { copyKey, link } from '../../parts/key.js';
import { act } from '../../parts/act.js';
import { root, needsKey, secret, modelName, shellOf } from './server.js';
import { PATHS as W } from './words.js';

const ASK = { messages: [{ role: 'user', content: 'Name three primes.' }] };
const BODY = {
  '/v1/chat/completions': model => ({ model, ...ASK }), '/v1/responses': model => ({ model, input: 'Name three primes.' }), '/v1/completions': model => ({ model, prompt: 'The first three primes are', max_tokens: 32 }), '/v1/embeddings': model => ({ model, input: 'A sentence' }),
  '/v1/messages': model => ({ model, max_tokens: 1024, ...ASK }), '/v1/messages/count_tokens': model => ({ model, ...ASK }), '/v1/load': model => ({ model }), '/v1/unload': () => ({}), '/v1/pause': () => ({ for: 3600 }), '/v1/resume': () => ({}), '/tokenize': () => ({ content: 'A sentence' }), '/detokenize': () => ({ tokens: [32, 11316] }),
};
async function example(path) {
  const url = root('here') + path, body = BODY[path] && JSON.stringify(BODY[path](modelName())), k = needsKey('here') && path !== '/health' ? manages() ? await secret('key') : '<API key>' : null;
  if (shellOf() === 'powershell') return `Invoke-RestMethod ${url}` + (body ? ' -Method Post -ContentType application/json' : '') + (k ? ` -Headers @{ Authorization = "Bearer ${k}" }` : '') + (body ? ` -Body '${body.replaceAll("'", "''")}'` : '');
  return `curl ${url}` + (k ? ` -H 'Authorization: Bearer ${k}'` : '') + (body ? ` -H 'Content-Type: application/json' -d '${body.replaceAll("'", "'\\''")}'` : '');
}

// what a path would do at this moment: some are requests for the model, some only look at one that is loaded
const ASKS = new Set(['/v1/chat/completions', '/v1/responses', '/v1/completions', '/v1/embeddings', '/v1/messages', '/v1/messages/count_tokens']), LOOKS = new Set(['/tokenize', '/detokenize', '/metrics']);
const usual = p => { const s = state(); return isUp(s) || !(ASKS.has(p) || LOOKS.has(p)) ? W.works : s === 'paused' ? ASKS.has(p) ? W.paused : W.none : ASKS.has(p) && s !== 'none' && store.engine?.next?.kind !== 'hand' ? W.first : W.none; };

export function endpoints() {
  const m = store.settings?.items?.metrics, on = m?.value ?? m?.auto?.value ?? false;
  const now = p => p === '/metrics' && !on ? html`${W.off} ${manages() && link(W.turnOn, () => act('v1/settings', { set: { metrics: true } }))}` : usual(p);
  return html`<div class="paths fits-here">${W.groups.map(([title, list]) => html`<table class="table is-stacked"><caption>${title}</caption><thead><tr><th>${W.path}</th><th class="paths-for">${W.what}</th><th class="paths-now">${W.now}</th><th><span class="only-read">${W.copy}</span></th></tr></thead>
      <tbody>${list.map(([p, what]) => html`<tr><td data-as="name"><code>${p}</code></td><td class="paths-for" data-as="state">${what}</td><td class="paths-now is-quiet">${now(p)}</td><td class="num" data-as="key">${copyKey(() => example(p), { text: W.copy, label: W.copyThis(p) })}</td></tr>`)}</tbody></table>`)}
    <p>${W.noV1} ${link(W.docs, '#docs/api')} ${W.docsSay}.</p></div>`;
}
