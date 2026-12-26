// Figures, sizes and times as words. What nobody knows (null) is a dash, never 0.

export const DASH = '–';
const whole = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });
export const none = v => v === null || v === undefined || Number.isNaN(v);

// 11,005
export const int = v => none(v) ? DASH : whole.format(v);

// tokens per second: 11,514  391  52  8.3
export const speed = v => none(v) ? DASH : v >= 10 ? whole.format(v) : v.toFixed(1);

// files, downloads, drives: 41.0 GB, 530 MB, 12 KB, 0. GB = 10^9, as on the box of a drive and on the pages of the models
export function size(bytes) {
  if (none(bytes)) return DASH;
  if (bytes >= 99.95e9) return whole.format(bytes / 1e9) + ' GB';
  if (bytes >= 0.95e9) return (bytes / 1e9).toFixed(1) + ' GB';
  if (bytes >= 1e6) return whole.format(bytes / 1e6) + ' MB';
  if (bytes >= 1e3) return whole.format(bytes / 1e3) + ' KB';
  return bytes === 0 ? '0' : whole.format(bytes) + ' bytes';
}
// the figure and its unit apart, where they are set in different type: ['30.9', 'GB']
export const sizeParts = bytes => { const [figure, unit = ''] = size(bytes).split(' '); return [figure, unit]; };
// 30.9 of 34.2 GB; 512 MB of 34.2 GB
export function sizeOf(part, all) { const [a, u] = sizeParts(part), [b, w] = sizeParts(all); return u === w || a === '0' ? `${a} of ${b} ${w}` : `${a} ${u} of ${b} ${w}`; }

// VRAM and RAM: 25.4 GB, 0.8 GB, 128 GB. GB = 2^30, as on the box of a card: a card of 32 GB shows 32 GB
const G = 2 ** 30, g = v => v >= 99.95 ? whole.format(v) : v >= 0.095 || v === 0 ? v.toFixed(1).replace(/\.0$/, v >= 10 || v === 0 ? '' : '.0') : v.toFixed(2);
export const memory = bytes => none(bytes) ? DASH : g(bytes / G) + ' GB';
export const memoryOf = (part, all) => none(part) || none(all) ? DASH : g(part / G) + ' of ' + g(all / G) + ' GB';
export const memoryFigure = bytes => none(bytes) ? DASH : g(bytes / G);

// 0.08 s, 3.4 s, 42 s, 12 min, 1 h 2 min, 3 days
export function span(seconds) {
  if (none(seconds)) return DASH;
  const s = Math.max(0, seconds);
  if (s > 0 && s < 0.995) return s.toFixed(2) + ' s';
  if (s < 9.95) return s.toFixed(1) + ' s';
  if (s < 90) return Math.round(s) + ' s';
  if (s < 3570) return Math.round(s / 60) + ' min';
  if (s < 48 * 3600) { const m = Math.round(s / 60); return Math.floor(m / 60) + ' h' + (m % 60 ? ' ' + m % 60 + ' min' : ''); }
  return Math.floor(s / 86400) + ' days';
}
// a time that is only guessed: whole steps, never "3.4 s left"
export const about = seconds => none(seconds) ? DASH : seconds < 1 ? '1 s' : seconds < 90 ? Math.ceil(seconds) + ' s' : span(seconds);

const two = n => String(n).padStart(2, '0');
const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
const day = d => { const m = new Date(d); m.setHours(0, 0, 0, 0); return m; };
const daysAgo = time => Math.round((day(Date.now()) - day(time * 1000)) / 86400000);

// 14:48, with seconds 14:48:05
export function clock(time, seconds = false) {
  if (none(time)) return DASH;
  const d = new Date(time * 1000);
  return two(d.getHours()) + ':' + two(d.getMinutes()) + (seconds ? ':' + two(d.getSeconds()) : '');
}
// today the clock alone; yesterday 22:10; 23 December 09:12
export function when(time) {
  if (none(time)) return DASH;
  const ago = daysAgo(time);
  return (ago === 0 ? '' : ago === 1 ? 'yesterday ' : date(time) + ' ') + clock(time);
}
// 23 December, 23 December 2025
export function date(time) {
  if (none(time)) return DASH;
  const d = new Date(time * 1000);
  return d.getDate() + ' ' + MONTHS[d.getMonth()] + (d.getFullYear() === new Date().getFullYear() ? '' : ' ' + d.getFullYear());
}
export const isToday = time => daysAgo(time) === 0;

// 1 request, 3 requests
export const count = (n, one, many = one + 's') => int(n) + ' ' + (n === 1 ? one : many);
// Claude Code, Open WebUI and Python
export const names = list => list.length < 2 ? list[0] ?? '' : list.slice(0, -1).join(', ') + ' and ' + list.at(-1);

// a context length as people say it: 32K, 128K, 1M, 40,112
export function tokens(n) {
  if (none(n)) return DASH;
  if (n >= 1048576 && n % 1048576 === 0) return n / 1048576 + 'M';
  return n >= 1024 && n % 1024 === 0 ? n / 1024 + 'K' : whole.format(n);
}
// where a glance is enough: 178,944 as 174K, never more than there is
export const tokensAbout = n => n >= 1048576 ? tokens(Math.floor(n / 1048576) * 1048576) : n >= 1024 ? tokens(Math.floor(n / 1024) * 1024) : tokens(n);
// 0 to 1 as 42 %; what is not finished is never 100 %
export const percent = part => none(part) ? DASH : (part >= 1 ? 100 : Math.min(99, Math.floor(part * 100))) + ' %';
