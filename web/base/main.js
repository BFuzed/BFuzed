import { begin } from './shell.js';
import './tray.js';
begin().then(() => { document.documentElement.dataset.runs = ''; });              // theme.js looks for it: without it the page does not run
