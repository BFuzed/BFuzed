// Checks and log: plain rows; what is never in a log, and the way to it.
import { html } from '../../base/html.js';
import { link } from '../../parts/key.js';
import { W } from './words.js';

export const after = () => html`<p class="settings-reset">${W.checks.errors} ${link(W.checks.open, '#activity/log')}</p>`;
