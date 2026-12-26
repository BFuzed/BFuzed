// The sentence: what the engine does, one or two at most. And the one key that belongs to the reason line below it.
import { html } from '../../base/html.js';
import { store } from '../../base/store.js';
import { running as howMany, shortName, manages, worked } from '../../base/known.js';
import { speed, about } from '../../base/format.js';
import { link } from '../../parts/key.js';
import { act } from '../../parts/act.js';
import { errorWords } from '../../parts/reports.js';
import { firstDownload } from './engine.js';
import { LOST, stay } from '../../base/words.js';
import { W } from './words.js';

// the part of the first start (places/models/offer.js) has the sentence for what it shows
export const first = { sentence: null };
const S = W.say, R = W.reason, SOME = 'a client';
const who = r => r.test ? r.client === 'Benchmark' ? S.benchmark : S.test : r.client ?? SOME;

let said = '';                                   // while requests ran: it stays for the moment between two of them
export function sentence(s) {
  const e = store.engine, w = store.work;
  const d = firstDownload(); if (d) return d.state === 'paused' ? S.halted : d.state === 'waiting' ? d.text : d.load_after ? S.coming : S.comes;
  if (e?.change?.text && s !== 'lost') return html`${e.change.text} ${manages() && html`${e.can?.includes('cancel_change') && link(stay(e.change.to, e.model?.name), () => act('v1/change/cancel', {}))}`}`;
  switch (s) {
    case 'working': return said = (w ? working(Object.values(w.running), Object.values(w.queued), w) : howMany() > 0 && S.runs(howMany())) || said;
    case 'ready': { const r = store.recent, last = worked()[0]; return last ? S.rest(last.ended) : !r ? S.quiet : manages() ? S.ready : S.never; }
    case 'loading': { const n = Object.keys(w?.queued ?? {}).length; return n === 1 ? S.wait1 : n ? S.waits(n) : S.waitAny; }
    case 'unloading': return S.unloading;
    case 'updating': return S.updating;
    case 'unloaded': return e.next?.kind === 'hand' || !e.model ? S.hand : S.next(e.model.name, e.usual_seconds ? about(e.usual_seconds) : null);
    case 'paused': { const h = Object.entries(e.holds ?? {}).sort((a, b) => (a[1].order ?? 0) - (b[1].order ?? 0))[0]; if (!h) return e.why; const [by, x] = h; return by === 'game' ? S.pausedFor(x.name, x.since) : x.until ? S.pausedUntil(x.until) : by === 'shortcut' ? S.pausedKey(x.since) : S.pausedYou(x.since); }
    case 'failed': return e.failed?.while === 'loading' ? S.notLoaded + whole(lower(e.failed.message)) : S.ended(e.failed?.at, e.failed?.cut_off);
    case 'none': { const some = Object.values(store.library?.models ?? {}).some(m => Object.values(m.levels).some(l => l.state === 'ready')); return store.start ? first.sentence?.() ?? opening(store.start) : some ? S.chooseModel : store.library ? S.noModel : ''; }
    case 'lost': return LOST.again;
    default: return '';
  }
}
// the first start: one sentence for what the part below it shows
const opening = t => t.found ? S.found(shortName(t.found.level)) : t.offer ? S.first : S.stopped[t.problem?.kind] ?? S.noModel;
const whole = t => /[.!?]$/.test(t) ? t : t + '.', lower = t => t && /^[A-Z][a-z]/.test(t) && !/^(BFuzed|Windows|Linux|Qwen|Muse)/.test(t) ? t[0].toLowerCase() + t.slice(1) : t ?? '';

function working(run, wait, w) {
  const reads = run.filter(r => r.phase === 'prefill'), writes = run.filter(r => r.phase !== 'prefill'), say = [];
  if (writes.length === 1) say.push((S[writes[0].phase] ?? S.generating)(who(writes[0])));
  const each = writes.map(r => r.speed).filter(v => v > 0);                    // the figures of the rows, so that both say the same; the sum still holds those that have just ended
  if (writes.length > 1) say.push(S.share(writes.length, each.length ? speed(each.reduce((a, v) => a + v, 0) / each.length) : null));
  if (reads.length === 1) { const r = reads[0], left = r.left ?? (w.speed?.prefill ? (r.prompt - r.read) / w.speed.prefill : null); say.push(writes.length ? S.another(r.prompt) : S.prefill(r.prompt, who(r), left > 1.5 ? about(left) : null)); }
  if (reads.length > 1) say.push(S.others(reads.length));
  if (wait.length && say.length < 2) { const f = S.queued[wait[0].reason]; if (f) say.push(f(wait.length, w.parallel)); }
  return say.slice(0, 2).join(' ');
}

// below the sentence stands what it does not say yet: why, or what comes next, never the same twice
export function reasonOf(s) {
  const e = store.engine; if (!e) return '';
  return s === 'unloaded' ? e.why : s === 'paused' ? [Object.values(e.holds ?? {}).some(h => h.until) ? e.why : e.then, /refused/i.test(e.then ?? '') ? '' : S.refused].filter(Boolean).join(' ') : s === 'failed' ? e.then : [e.why, e.then].filter(Boolean).join(' ');
}

// the reason line stands still: words of the server. This is the way to change what it says
export function reasonKey(s) {
  const e = store.engine, rules = async () => (await import('../settings/rules.js')).rules();
  if (e.change) return null;
  switch (s) {
    case 'ready': case 'working': return e.next?.kind === 'stays' ? link(R.idle, rules) : e.can?.includes('keep') && !e.keep ? link(R.keep, () => act('v1/keep', { on: true })) : link(R.rule, rules);
    case 'unloaded': return e.cause?.kind === 'idle' || e.next?.kind === 'hand' ? link(R.rule, rules) : null;
    case 'paused': return e.holds?.game ? link(R.games, '#settings/games') : null;
    case 'failed': return e.failed?.file ? errorWords(e.failed.file) : null;
    default: return null;
  }
}
