// Figures as Statistics says them: short where many stand together, in words where one stands alone.
import { int, speed, span, none, DASH } from '../../base/format.js';

// 312  9,812  12K  412K  1.9M  12M
export function short(n) {
  if (none(n)) return DASH;
  if (n < 9999.5) return int(n);
  if (n < 999500) return int(n / 1000) + 'K';
  if (n < 9.95e6) return (n / 1e6).toFixed(1) + 'M';
  return n < 999.5e6 ? int(n / 1e6) + 'M' : (n / 1e9).toFixed(1) + 'B';
}
// the figures along an axis, all in the unit of the largest: 0  4K  8K  12K  16K
export function along(ticks) {
  const top = Math.max(...ticks), [by, unit] = top >= 1e9 ? [1e9, 'B'] : top >= 1e6 ? [1e6, 'M'] : top >= 1e4 ? [1e3, 'K'] : [1, ''];
  return ticks.map(v => unit && v ? +(v / by).toFixed(2) + unit : int(v));
}
// 412,137 -> 412,000: three figures are what one remembers
export const round = n => { const step = 10 ** Math.max(0, Math.floor(Math.log10(Math.max(1, n))) - 2); return Math.round(n / step) * step; };
// +18 %, -5 %; null when there is nothing to compare with
export function change(is, was) {
  if (none(is) || !was) return null;
  const p = Math.round(100 * (is / was - 1));
  return p > 999 ? 'x' + (is / was >= 100 ? int(is / was) : (is / was).toFixed(0)) : (p > 0 ? '+' : p < 0 ? '−' : '±') + Math.abs(p) + ' %';
}
// a part of a whole as a figure of its own: 61 %. Never 0 % of something that is there, never 100 % of something that is not all
export const share = (part, all) => !all ? null : part >= all ? '100 %' : part <= 0 ? '0 %' : Math.min(99, Math.max(1, Math.round(100 * part / all))) + ' %';

const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
const date = at => { const [y, m = 1, d = 1] = at.slice(0, 10).split('-').map(Number); return new Date(y, m - 1, d); };
const today = () => { const d = new Date(); d.setHours(0, 0, 0, 0); return d; };
const isToday = d => +d === +today(), year = d => d.getFullYear() === today().getFullYear() ? '' : ' ' + d.getFullYear();

// a step of the server ("2026-12-25T14:00+02:00", "2026-12-25", "2026-12") on the axis, and in full. The hour is read from the text: it is the clock on the wall of the server
export function stepOnAxis(at, by) {
  if (by === 'hour') return at.slice(11, 16);
  const d = date(at);
  return by === 'month' ? MONTHS[d.getMonth()].slice(0, 3) + (d.getMonth() === 0 ? ' ' + d.getFullYear() : '') : isToday(d) ? 'today' : d.getDate() + ' ' + MONTHS[d.getMonth()].slice(0, 3);
}
export function stepInFull(at, by) {
  const d = date(at), day = d.getDate() + ' ' + MONTHS[d.getMonth()] + year(d);
  if (by === 'hour') { const h = +at.slice(11, 13); return `${isToday(d) ? '' : day + ', '}${at.slice(11, 16)} to ${String((h + 1) % 24).padStart(2, '0')}:00`; }
  if (by === 'week') { const e = new Date(d); e.setDate(e.getDate() + 6); return d.getDate() + (d.getMonth() === e.getMonth() ? '' : ' ' + MONTHS[d.getMonth()]) + ' to ' + e.getDate() + ' ' + MONTHS[e.getMonth()] + year(e); }
  return by === 'month' ? MONTHS[d.getMonth()] + ' ' + d.getFullYear() : isToday(d) ? 'Today' : day;
}
export const dayInFull = at => { const d = date(at); return d.getDate() + ' ' + MONTHS[d.getMonth()] + year(d); };
export const dayText = d => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;

// what a server says is a sentence, also when the words come from deep inside of it
export const sentence = text => text ? text[0].toUpperCase() + text.slice(1) : '';
export { int, speed, span };
