// "I need my VRAM": every way with what it gives and what it costs. And clearing the prompt cache.
import { html } from '../base/html.js';
import { store } from '../base/store.js';
import { cards } from '../base/known.js';
import { size, memory, memoryOf, about } from '../base/format.js';
import { post } from '../base/api.js';
import { sheet, menu, notice, sorry } from './overlay.js';
import { key, link } from './key.js';
import { pick, tick, toggle } from './field.js';
import { act } from './act.js';
import { pauseItems, unload } from './remote.js';

const W = {
  title: 'Free up VRAM', free: (a, b) => `${memoryOf(a, b)} are free`, unload: 'Unload', pause: 'Pause', less: 'Keep working with less', back: 'Give back', take: 'Take it again', games: 'By itself for games', gives: b => (b ? `Frees ${memory(b)}. ` : ''),
  unloadText: s => `The next request loads the model again${s ? ', about ' + about(s) : ''}.`, pauseText: 'Requests are refused until you resume.', lessText: 'Gives a part back. The model goes on, slower.', self: 'This model gives VRAM back by itself when another program needs it.', kept: b => `${memory(b)} are kept free for other programs.`, gamesText: 'Pauses when a game starts, loads again when it is closed.', settings: 'Games', anywhere: 'From everywhere', anywhereText: 'One key for "I need the GPU now".', use: 'Use it', on: 'Turn on',
};
const way = (title, text, ...keys) => html`<div class="setting"><div class="setting-name"><b>${title}</b></div><p class="setting-help">${text}</p><div class="setting-input">${keys}</div></div>`;

export function freeVram() {
  let amount = 4;
  const s = sheet({
    title: W.title, topics: ['engine', 'memory', 'studio', 'settings'], size: 'way-sheet', keys: null, say: () => { const c = cards().find(c => c.role === 'main') ?? cards()[0]; return c && W.free(c.free, c.total); },
    view: s => {
      const e = store.engine, m = store.memory, c = cards().find(c => c.role === 'main') ?? cards()[0], up = e.state === 'ready', studio = store.studio, reserved = c?.reserved > 0, game = store.settings?.items?.['on-game'], dynamic = store.settings?.items?.['dynamic-vram'];
      return html`${up && way(W.unload, W.gives(e.loaded?.vram) + W.unloadText(e.usual_seconds), key(W.unload, async () => { if (await unload()) s.close(); }, { main: true }))}
        ${up && way(W.pause, W.gives(e.loaded?.vram) + W.pauseText, key(W.pause, ev => menu(ev.currentTarget, () => pauseItems().map(i => ({ ...i, do: () => { i.do(); s.close(); } })), { align: 'end' }), { menu: true }))}
        ${up && (reserved ? way(W.less, W.kept(c.reserved), key(W.take, () => act('v1/vram', { reserve_mib: 0 }))) : m?.can_give_back ? way(W.less, W.lessText, pick([2, 4, 6, 8, 12, 16].filter(g => g * 2 ** 30 < (e.loaded?.vram ?? 0) * .8).map(g => ({ value: g, text: g + ' GB' })), amount, v => { amount = v; s.redraw(); }, { label: W.less }), key(W.back, async () => { if (await act('v1/vram', { reserve_mib: Math.round(c.free / 2 ** 20 + amount * 1024) })) s.close(); })) : way(W.less, m?.why_not ?? W.self, m?.why_not && dynamic && !dynamic.lock && key(W.on, () => act('v1/settings', { set: { 'dynamic-vram': true } }), { small: true })))}
        ${studio && way(W.games, W.gamesText, game ? toggle(game.value === 'pause' || (game.value == null && game.auto?.value === 'pause'), on => act('v1/settings', { set: { 'on-game': on ? 'pause' : 'nothing' } }), { label: W.games }) : link(W.settings, '#settings/games'))}
        ${studio && !studio.shortcut?.keys && studio.shortcut?.free && way(W.anywhere, W.anywhereText, html`<span class="way-keys">${studio.shortcut.free.split('+').map(k => html`<kbd>${k}</kbd>`)}</span>`, key(W.use, () => act('v1/settings', { set: { shortcut: studio.shortcut.free } }), { small: true }))}`;
    },
  });
}

export async function clearCache() {
  const m = store.memory, places = [{ key: 'ram', bytes: m.ram?.parts?.cache, where: 'in RAM' }, { key: 'drive', bytes: m.disk?.cache, where: 'on disk' }].filter(p => p.bytes > 0), on = Object.fromEntries(places.map(p => [p.key, true]));
  const s = sheet({
    title: 'Clear the prompt cache?', size: 'small', view: s => html`<p>Conversations are kept so that their next message does not start from zero. After clearing, each of them is processed once from its start. Nothing in your programs is deleted.</p>${places.map(p => html`<p>${tick(`${p.key === 'ram' ? memory(p.bytes) : size(p.bytes)} ${p.where}`, on[p.key], v => { on[p.key] = v; s.redraw(); })}</p>`)}`,
    keys: () => [{ text: 'Clear', main: true, off: !Object.values(on).some(Boolean), value: true }, { text: 'Cancel', value: null }],
  });
  if (!await s.done) return;
  try { const f = await post('v1/prompt_cache/clear', { ram: false, drive: false, ...on }); notice(`${[f.ram && memory(f.ram) + ' of RAM', f.drive && size(f.drive) + ' on disk'].filter(Boolean).join(' and ')} are free again.`); } catch (e) { sorry(e); }
}
