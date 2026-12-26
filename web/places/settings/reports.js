// Reports in the settings, under "What leaves this computer": the choice, what is sent, what was sent, and how all of it is deleted.
import { html, each } from '../../base/html.js';
import { store } from '../../base/store.js';
import { post } from '../../base/api.js';
import { manages } from '../../base/known.js';
import { isToday } from '../../base/format.js';
import { sheet, notice, sorry } from '../../parts/overlay.js';
import { key, link } from '../../parts/key.js';
import { sign } from '../../parts/sign.js';
import { W as R, openReport, showWhatIsSent, seeWhatWeGet, weight, dayOf, stay, styled } from '../../parts/reports.js';
import { row } from './data.js';
import { settingRow } from './row.js';
import { W } from './words.js';

const L = W.reports, all = () => store.reports?.sent ?? [], left = () => all().filter(r => r.state !== 'deleted'), kind = r => R.kinds[r.kind]?.[0] ?? r.kind, near = day => isToday(new Date(day + 'T12:00').getTime() / 1000) ? L.today : dayOf(day);

export const hasReports = () => !!store.reports && !!row('reports');
export function reports() {
  if (!hasReports()) return null; styled();
  const list = all(), line = (name, small, end) => html`<div><span><b>${name}</b><small>${small}</small></span>${end}</div>`;
  return html`<div class="setting-rows">${settingRow('reports', { more: seeWhatWeGet() })}${store.reports.trouble && html`<p class="setting-note settings-note settings-reports-trouble is-fact">${sign('info')}<span>${store.reports.trouble}</span></p>`}</div>
    <div class="settings-about-rows settings-reports">${line(L.what, L.whatSay, key(L.show, () => showWhatIsSent(), { small: true, label: `${L.show}: ${L.what}` }))}
      ${list.length > 0 && line(L.sent, L.some(list.length, near(list[0].day)), key(L.open, sentReports, { small: true, label: `${L.open}: ${L.sent}` }))}
      ${left().length > 0 && manages() && line(L.delete, L.deleteSay, key(L.deleteGo, deleteAll, { small: true, danger: true, label: L.delete }))}</div>`;
}

// ---------------------------------------------------------------- the list, the newest first: a press on a line opens the text over it
async function again(r, at) { try { await post('v1/reports/send', { id: r.id }); } catch (e) { sorry(e); } stay(at, '.row'); }
export function sentReports() {
  sheet({ title: L.sent, say: () => all().length ? L.last : null, size: 'wide', topics: ['reports'], keys: [{ text: R.close, value: null }], view: () => !all().length ? html`<p class="quiet-words">${L.none}</p>`
    : html`<div class="reports-list" role="list" aria-label=${L.sent}>${each(all(), r => r.id, r => { const gone = r.state === 'deleted', words = html`<span>${near(r.day)}</span><span>${kind(r)}</span><span class="num">${weight(r.bytes)}</span>${L.states[r.state] && html`<span class=${'is-' + r.state}>${L.states[r.state]}</span>`}`;
      return html`<div class="reports-line ${gone && 'is-gone'}" role="listitem">${gone ? html`<div class="row">${words}</div>` : html`<button type="button" class="row" onclick=${() => openReport(r.id)}>${words}</button>`}${r.state === 'failed' && manages() && link(R.again, e => again(r, e.currentTarget.closest('.reports-line')), { label: `${R.again}: ${kind(r)}, ${near(r.day)}` })}</div>`; })}</div>` });
}

function deleteAll() {
  let busy = false, wrong = null;
  const go = async s => { if (busy) return; busy = true; wrong = null; s.redraw(); try { await post('v1/reports/delete', {}); s.close(true); notice(L.deleted, { id: 'reports' }); stay(document.querySelector('.settings-reports')); } catch (e) { busy = false; wrong = e.message; s.redraw(); } };
  sheet({ title: L.ask, size: 'small', view: () => html`<p>${L.askSay}</p>${wrong && html`<p class="reports-wrong" role="alert">${sign('error')}<span>${wrong}</span></p>`}`, keys: () => [{ text: L.deleteGo, main: true, danger: true, busy, off: busy, do: go }, { text: L.keep, value: null }] });
}

// for the search and Ctrl K: what stands here beside the row
export const finds = () => !hasReports() ? [] : [{ text: L.what, words: L.words, do: () => showWhatIsSent() }, all().length > 0 && { text: L.sent, note: String(all().length), words: L.words, do: sentReports }, left().length > 0 && manages() && { text: L.delete, words: L.words, do: deleteAll }].filter(Boolean);
