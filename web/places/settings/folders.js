// Folders and downloads. The folders themselves are drawn by Models, their home; here stand the rules for downloads, and where the prompt cache and the logs lie.
import { html } from '../../base/html.js';
import { store } from '../../base/store.js';
import { redraw } from '../../base/shell.js';
import { manages } from '../../base/known.js';
import { inStudio, showInFolder } from '../../base/studio.js';
import { link } from '../../parts/key.js';
import { act } from '../../parts/act.js';
import { row, rowsOf, nowOf } from './data.js';
import { settingRow } from './row.js';
import { styled } from './style.js';
import { W } from './words.js';

const F = W.folders;
export const whole = ['folders'];
let home;                                        // of Models: undefined not asked yet, null not there
const theirs = () => { if (home === undefined) { home = null; Promise.all([import('../models/folders.js'), styled('web/places/models/models.css')]).then(([m]) => { home = m; redraw(); }).catch(() => { /* the way to Models stands there instead */ }); } return home?.folderRows?.(); };

const open = path => inStudio ? showInFolder(path) : act('v1/library/show', { path });
const place = (id, title) => { const i = row(id), path = i && nowOf(i) || i?.auto?.text; return i && settingRow(id, { foot: path && manages() && (inStudio || store.server?.local) && link(W.row.open, () => open(path), { label: `${W.row.open}: ${title}` }) }); };

export function after() {
  const rows = theirs(), rules = rowsOf('folders').filter(([k]) => ['downloads-at-once', 'downloads-speed'].includes(k));
  return html`<h2 class="settings-part">${F.title}</h2>${rows ?? html`<p>${link(F.all, '#models/folders')}</p>`}
    <h2 class="settings-part">${F.downloads}</h2><div class="setting-rows">${rules.map(([k]) => settingRow(k))}</div>
    <h2 class="settings-part">${F.places}</h2><div class="setting-rows">${place('prompt-cache-dir', 'Prompt cache')}${place('logs-dir', 'Logs')}</div>`;
}
