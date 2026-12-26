// One question, through the same door as every client: so it proves the way. A test, not a chat: no second message, nothing is kept.
import { html } from '../../base/html.js';
import { store, now } from '../../base/store.js';
import { redraw } from '../../base/shell.js';
import { call, readEvents } from '../../base/api.js';
import { state, shortName, manages } from '../../base/known.js';
import { span, speed, about } from '../../base/format.js';
import { key } from '../../parts/key.js';
import { act } from '../../parts/act.js';
import { errorWords } from '../../parts/reports.js';
import { drawText } from '../docs/draw.js';
import { sentence } from '../activity/figures.js';
import { modelName } from './server.js';
import { ASK as W } from './words.js';

let question = W.question, run = null;                                            // run: { stop, begun, at, first, reasoning, reply, timings, finish, wrong, ended }

async function ask() {
  const text = question.trim(); if (!text) return;
  const me = run = { stop: new AbortController(), begun: performance.now(), at: now(), first: null, reasoning: '', reply: '', timings: null, finish: null, wrong: null, ended: false };
  redraw();
  try {
    const answer = await call('v1/chat/completions', { method: 'POST', signal: me.stop.signal, headers: { 'x-bfuzed-test': '1', 'x-title': 'Try it' }, body: JSON.stringify({ model: modelName(), messages: [{ role: 'user', content: text }], stream: true, max_tokens: 4096 }) });
    await readEvents(answer, (_, data) => {
      if (data === '[DONE]') { me.finish ??= 'stop'; return; }
      const d = JSON.parse(data), part = d.choices?.[0]?.delta ?? {}; if (d.error) throw new Error(d.error.message);
      if (me.first === null && (part.reasoning_content || part.content)) me.first = (performance.now() - me.begun) / 1000;
      me.reasoning += part.reasoning_content ?? ''; me.reply += part.content ?? ''; if (d.timings) me.timings = d.timings; me.finish = d.choices?.[0]?.finish_reason ?? me.finish;
      if (run === me) redraw();
    });
    // a stream that ends without having said so was cut: the engine fell, or the server
    if (!me.finish) me.wrong = W.cut; else if (!me.reply && !me.reasoning) me.wrong = W.nothing;
  } catch (e) { me.wrong = e.name === 'AbortError' ? W.stopped : e instanceof TypeError ? W.cut : sentence(e.message); }
  me.ended = true; if (run === me) redraw();
}

// why nothing can be asked now, and the way out; null when it can
function noWay() {
  const e = store.engine, s = state(), may = manages();
  if (s === 'none') return [W.none, may && key(W.get, () => { location.hash = '#models'; }, { small: true })];
  if (s === 'paused') return [W.paused, may && key(W.resume, () => act('v1/resume', {}), { small: true })];
  if ((s === 'unloaded' || s === 'failed') && e?.next?.kind === 'hand') return [s === 'failed' && e.why || W.unloaded, may && e.model && key(W.load, () => act('v1/load', { model: e.model.id, wait: false }), { small: true })];
  return null;
}
const doing = r => { const e = store.engine; return e?.state === 'loading' ? W.loading(e.loading?.percent) : r.reply ? W.writing : r.reasoning ? W.thinking : W.prefill; };
// the file that was written about it, as soon as it is there
const fileOf = r => r.wrong && r.wrong !== W.stopped && manages() ? Object.entries(store.errors?.files ?? {}).find(([, f]) => f.time >= r.at)?.[0] : null;
const newest = text => text.slice(-150).replace(/\s+/g, ' ').replace(/^\S*\s/, '');

export function tryIt({ main = false } = {}) {
  const r = run, busy = r && !r.ended, file = r && fileOf(r), e = store.engine, no = noWay(), cold = !no && ['unloaded', 'failed'].includes(state()) && e?.model;
  return html`<div class="try"><form class="try-form" onsubmit=${x => { x.preventDefault(); if (busy) r.stop.abort(); else if (!no) ask(); }}>
      <input class="field" aria-label=${W.field} value=${question} maxlength="2000" autocomplete="off" oninput=${x => { question = x.currentTarget.value; }}>${busy ? key(W.stop, null, { submit: true }) : key(W.ask, null, { submit: true, main, off: no ? no[0] : false })}</form>
    ${no ? html`<p class="try-no"><span>${no[0]}</span> ${no[1]}</p>` : cold && !r && html`<p class="is-quiet">${W.loads(shortName(e.model), e.usual_seconds ? about(e.usual_seconds) : null)}</p>`}
    ${r && html`<div class="try-reply">
      ${r.reasoning && html`<details class="try-thought"><summary>${W.reasoning}${busy && !r.reply && html`<span class="try-last">${newest(r.reasoning)}</span>`}</summary><p>${r.reasoning.trim()}</p></details>`}
      ${r.reply && html`<div class="try-text" role="region" aria-label=${W.reply}>${drawText(r.reply)}</div>`}
      <p class=${'try-figures ' + (r.wrong && r.wrong !== W.stopped ? 'is-wrong' : '')} role="status">${busy ? doing(r) : r.wrong ?? W.figures(span(r.first), r.timings ? speed(r.timings.predicted_per_second) : null) + (r.finish === 'length' ? '.' + W.limit : '')}${file && html` ${errorWords(file)}`}</p></div>`}</div>`;
}
export const tryClosed = () => { run?.stop.abort(); run = null; };
