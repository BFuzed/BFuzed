// Fit and recommendation speak of the computer, not of this minute. When other programs hold so much now that the levels would lie otherwise, one line says so (topic library, room.busy), and who they are is one press away.
import { html } from '../../base/html.js';
import { store } from '../../base/store.js';
import { memory } from '../../base/format.js';
import { style } from '../../base/shell.js';
import { menu } from '../../parts/overlay.js';
import { link } from '../../parts/key.js';
import { sign } from '../../parts/sign.js';
import { W } from './words.js';

await style('web/places/models/sheets.css');

const B = W.busy, REST = 5e7;
function who(e) {
  menu(e.currentTarget, () => {
    const m = store.memory, all = Object.entries(m?.holders ?? {}).sort((a, b) => b[1].bytes - a[1].bytes).map(([name, h]) => [name, h.bytes]), rest = Object.values(m?.cards ?? {}).reduce((a, c) => a + (c.parts?.others ?? 0), 0) - all.reduce((a, [, bytes]) => a + bytes, 0);
    return { head: html`<b>${B.title}</b>${[...all, ...(rest > REST ? [[B.rest, rest]] : [])].map(([name, bytes]) => html`<p class="models-holder">${name}<span>${memory(bytes)}</span></p>`)}`, items: [] };
  }, { topics: ['memory'], label: B.title });
}
// `level`: the one that is spoken of alone. When it lies in the VRAM completely, RAM that others hold changes nothing for it
export function busyLine(level = null) {
  const text = store.library?.room?.busy; if (!text || (level?.fit?.word === 'vram' && !/VRAM/.test(text))) return null;
  return html`<p class="models-busy">${sign('info')}<span>${text} ${/VRAM/.test(text) && link(B.which, who)}</span></p>`;
}
