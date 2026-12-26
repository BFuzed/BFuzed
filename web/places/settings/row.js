// One setting, wherever it stands: Settings, the sheet with the rules of loading, API, the search. Name, one line of help, control, and only when there is something to say: its state.
import './style.js';
import { html } from '../../base/html.js';
import { manages } from '../../base/known.js';
import { sign } from '../../parts/sign.js';
import { key, link, copy } from '../../parts/key.js';
import { help, notice } from '../../parts/overlay.js';
import { row, own, change, undo, pin, isPinned, isCustom, hasAuto, follow, locked, isBroken } from './data.js';
import { control, isField } from './fields.js';
import { WIDE, alsoSays } from './special.js';
import { W } from './words.js';

const PINNED = new Set(['switch', 'choice', 'list', 'number', 'count', 'steps', 'size', 'level']);      // what fits into a small field under the engine
const R = W.row, SIGNS = { lock: 'lock', harm: 'warning', failed: 'error' }, CLASS = { lock: 'is-lock', harm: 'is-warn', failed: 'is-bad', fact: 'is-fact', given: 'is-fact', mute: 'is-fact' };

// the word beside the control: Auto stands dim while it holds, and is the way back when it does not
const autoWord = (id, i, off) => !hasAuto(i) || i.with_auto || ['state', 'apart', 'files', 'pairs', 'file'].includes(i.kind) ? null
  : i.value == null && (i.kind === 'list' || (i.kind === 'choice' && i.choices?.some(c => c.text || c.figure))) ? html`<span class="setting-auto"></span>`      // the list itself says "Auto: ..."
  : isCustom(i) && !off ? html`<button type="button" class="link setting-auto" data-tip=${R.back(i.auto?.text ?? R.none)} aria-label=${`${i.title}: ${R.back(i.auto?.text ?? R.none)}`} onclick=${() => change({ [id]: null })}>${R.auto}</button>` : html`<span class="setting-auto">${i.from === 'command_line' ? '' : R.auto}</span>`;

const says = (s, id) => html`<p class="setting-note settings-note ${CLASS[s.kind]}">${SIGNS[s.kind] && sign(SIGNS[s.kind])}<span>${s.text}${s.keys?.length > 0 && manages() && s.kind === 'fact' && s.keys.map(k => html` ${link(k.text, () => follow(k, id))}`)}</span>${s.keys?.length > 0 && manages() && s.kind !== 'fact' && html`<span class="keys">${s.keys.map(k => key(k.text, () => follow(k, id), { small: true }))}</span>`}</p>`;

// plain: without pin and option; named: the heading above says its name already; after, foot: what a place adds beside the control and below; more: a link behind the line of help
export function settingRow(id, { plain = false, named = false, after = null, foot = null, more: way = null } = {}) {
  const i = row(id); if (!i) return null;
  const s = own(id), off = locked(i), custom = isCustom(i), at = 'in-' + id, more = i.more && { title: i.title, text: i.more.split('\n'), option: i.option, docs: id }, words = [i.state?.good && i.state.text && { kind: 'fact', text: i.state.text }, i.value == null && i.auto?.why && { kind: 'fact', text: `${R.autoIs(i.auto.text)}, ${i.auto.why}.` }, ...(i.says ?? []).map(s => s.kind === 'lock' && isBroken(i) ? { ...s, kind: 'failed' } : s), ...alsoSays(id, i)].filter(Boolean), pinned = isPinned(id);
  return html`<div class="setting settings-row is-${i.kind} ${custom && hasAuto(i) && 'is-custom'} ${i.waits && 'is-wait'} ${words.some(w => w.kind === 'mute') && 'is-mute'} ${s.fresh && 'is-fresh'} ${s.moved && 'is-moved'} ${WIDE.has(i.kind) && 'is-wide'} ${named && 'is-named'}" id=${'set-' + id}>
    <div class="setting-name">${isField(i) ? html`<label for=${at}>${i.title}</label>` : html`<span class="setting-title">${i.title}</span>`}${more && help(more)}
      ${!plain && manages() && PINNED.has(i.kind) && html`<button type="button" class="pin" aria-pressed=${pinned} aria-label=${`${i.title}: ${pinned ? R.unpin : R.pin}`} data-tip=${pinned ? R.unpin : R.pin} onclick=${() => pin(id)}>${sign('pin')}</button>`}
      ${!plain && i.option && html`<button type="button" class="pin settings-copy-option" aria-label=${R.copy(i.line ?? i.option)} data-tip=${R.copy(i.line ?? i.option)} onclick=${async () => { const x = row(id); if (await copy(x.line ?? x.option)) notice(R.copied, { id: 'copied' }); }}>${sign('terminal')}</button>`}</div>
    ${i.help && html`<p class="setting-help">${i.help}${way && html` ${way}`}</p>`}
    <div class="setting-input">${control(id, i, { off, id: at })}${after}${autoWord(id, i, off)}</div>
    <div class="setting-say" role="status">
      ${s.wrong && html`<p class="setting-note settings-note is-bad">${sign('error')}<span>${s.wrong}</span></p>`}
      ${s.busy && html`<p class="setting-note settings-note is-fact"><span>${R.saving}</span></p>`}
      ${s.along && html`<p class="setting-note settings-note is-along"><span>${s.along.text} ${link(s.along.many ? W.undoAll : W.undoBoth, () => undo(s.along.undo))}</span></p>`}
      ${s.outside && html`<p class="setting-note settings-note is-fact"><span>${i.kind === 'long' ? R.outsideText : R.outside(i.text ?? i.auto?.text ?? R.none)}</span></p>`}
      ${i.waits && html`<p class="setting-note settings-note is-waits"><span>${R.waits(i.text ?? R.autoIs(i.auto?.text ?? R.none), i.now_text ?? R.none)}</span></p>`}
      ${words.map(w => says(w, id))}${foot && html`<p class="setting-note settings-note is-fact"><span>${foot}</span></p>`}</div>
  </div>`;
}
