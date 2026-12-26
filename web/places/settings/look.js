// Appearance and notifications: theme, motion and the switches are plain rows; here stands what only a browser has: to install the page as an app, and its own yes to notifications.
import { html } from '../../base/html.js';
import { redraw } from '../../base/shell.js';
import { inStudio } from '../../base/studio.js';
import { key } from '../../parts/key.js';
import { W } from './words.js';

const L = W.look, line = (title, help, control) => html`<div class="setting settings-row"><div class="setting-name"><span>${title}</span></div>${help && html`<p class="setting-help">${help}</p>`}<div class="setting-input">${control}</div></div>`;

// the browser offers to install the page once, by an event; it is kept until somebody wants it
let offer = null;
addEventListener('beforeinstallprompt', e => { e.preventDefault(); offer = e; redraw(); });
addEventListener('appinstalled', () => { offer = null; redraw(); });
const installed = () => matchMedia('(display-mode: standalone)').matches;

export const extra = () => !inStudio && line(L.install, installed() ? L.installed : offer ? L.installHelp : L.installHow, offer && key(L.installKey, async () => { const o = offer; offer = null; await o.prompt(); redraw(); }));
const allowed = () => 'Notification' in globalThis ? Notification.permission : 'denied';
export function after() {
  const say = inStudio ? L.silent : allowed() === 'denied' ? L.denied : allowed() === 'granted' ? L.browser : L.browser;
  return html`<div class="settings-keys"><p>${say}</p>${!inStudio && allowed() === 'default' && key(L.ask, async () => { await Notification.requestPermission(); redraw(); }, { small: true })}</div>`;
}
