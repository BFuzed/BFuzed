// "What's new": what the next version brings, what it costs, and one yes. Opened from the note on the Dashboard, from the tray and from About.
import { html } from '../../base/html.js';
import { store } from '../../base/store.js';
import { get } from '../../base/api.js';
import { size } from '../../base/format.js';
import { act } from '../../parts/act.js';
import { link, copy } from '../../parts/key.js';
import { sheet, notice } from '../../parts/overlay.js';
import { sendError } from '../../parts/reports.js';
import { W } from './words.js';

const A = W.about;
export const getUpdate = () => act('v1/update/get', {});
export const applyUpdate = when => act('v1/update/apply', { when });

export function news() {
  const u = store.update; if (!u?.version || u.state !== 'available') return versions();
  return sheet({ title: A.version(u.version), topics: ['update'], view: () => html`<ul class="settings-news-list">${(u.news ?? []).slice(0, 5).map(t => html`<li>${t}</li>`)}</ul><p class="quiet-words settings-news-cost">${u.can ? A.get(size(u.bytes)) : u.why_not}</p>`,
    keys: s => [u.can ? { text: A.update, main: true, do: () => { s.close(true); getUpdate(); } } : { text: A.page, main: true, do: () => { open(u.page, '_blank', 'noreferrer'); s.close(true); } }, { text: A.later, do: () => { s.close(null); act('v1/update/later', {}); } }], side: s => link(A.skip, () => { s.close(null); act('v1/update/skip', { version: u.version }); }) });
}
// after an update: what this version and the ones before it brought
async function versions() {
  let list = null; const s = sheet({ title: A.news, keys: [{ text: W.loading.close, value: null }], side: store.update?.page && html`<a class="link" href=${store.update.page} target="_blank" rel="noreferrer">${A.page}</a>`,
    view: () => list === null ? null : !list.length ? html`<p>${A.noNews}</p>` : list.map(v => html`<h3>${A.version(v.version)}</h3><ul class="settings-news-list">${v.news.map(t => html`<li>${t}</li>`)}</ul>`) });
  try { list = (await get('v1/update/news')).versions; s.redraw(); } catch { s.close(null); }
}

// what went wrong, in the words of the program itself: for whoever wants to know, and for a report
const report = async () => { const f = store.update?.failed; return [f?.message, f?.detail, (await import('./about.js')).systemText()].filter(Boolean).join('\n\n'); };
export async function copyReport() { if (await copy(await report())) notice(A.copied, { id: 'copied' }); }
export function showError() {
  const f = store.update?.failed; if (!f) return null;
  return sheet({ title: A.version(f.version ?? store.update.version), say: f.message, topics: ['errors', 'reports'], side: () => f.error && sendError(f.error, { link: true }), view: () => html`<pre class="settings-license-text" tabindex="0">${f.detail}</pre>`, keys: [{ text: A.report, do: copyReport }, { text: W.loading.close, value: null }] });
}
// the notes on the Dashboard and the tray lead to #settings/about?show=news, ?show=error
export const show = what => what === 'news' ? news() : what === 'error' ? showError() : null;
