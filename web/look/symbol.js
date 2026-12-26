// The symbol of BFuzed, alive, and its simpler relatives, the levels of a model.
// Three drawings of one thing: large (from 200 px, every edge of the original), small (28 to 200 px), and icons drawn dot by dot for 16 to 24 px.
// paint() puts the shared gradients into the page once; everything else is text for innerHTML.
export { symbolLarge } from './symbol-large.js';

const steel = (l, d) => `light-dark(${l},${d})`;

export function paint(doc = document) {
  if (doc.getElementById('bf-paint')) return;
  const stop = (p, c, a = 1) => `<stop offset="${p}" style="stop-color:${c}"${a < 1 ? ` stop-opacity="${a}"` : ''}/>`, down = (id, ...s) => `<linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1">${s.join('')}</linearGradient>`;
  const capsule = (id, w, h) => `<clipPath id="${id}"><rect width="${w}" height="${h}" rx="${h / 2}"/></clipPath>`;
  doc.body.insertAdjacentHTML('afterbegin', `<svg id="bf-paint" width="0" height="0" style="position:absolute" aria-hidden="true" focusable="false"><defs>
    ${down('bf-steel', stop(0, steel('#ffffff', '#fdf7f2')), stop(.07, steel('#cdbcab', '#a0948d')), stop(.2, steel('#d9cabb', '#8d807a')), stop(.4, steel('#fbf4ed', '#ddd0c6')), stop(.5, steel('#cbb9a8', '#a89a90')), stop(.62, steel('#a08d7d', '#6d605a')), stop(.84, steel('#836f60', '#40332e')), stop(1, steel('#a8937f', '#8a7a73')))}
    ${down('bf-lit', stop(0, '#ffe9bb'), stop(.25, '#ffc45c'), stop(.55, '#ffa62e'), stop(1, '#d57812'))}
    <linearGradient id="bf-run" x1="0" x2="1">${stop(0, '#8a4a10', .5)}${stop(1, '#ffa62e', .9)}</linearGradient><linearGradient id="bf-held" x1="0" x2="1">${stop(0, '#6b4a2c', .45)}${stop(1, '#8a6238', .7)}</linearGradient>
    <radialGradient id="bf-glow">${stop(0, '#ffb43e', .85)}${stop(.45, '#f08c1c', .35)}${stop(1, '#b45c10', 0)}</radialGradient><radialGradient id="bf-spark">${stop(0, '#ffffff')}${stop(.4, '#fff6d8')}${stop(.68, '#ffd36a', .8)}${stop(1, '#ffa62e', 0)}</radialGradient>
    ${capsule('bf-l', 104, 34)}${capsule('bf-m', 78, 26)}${capsule('bf-s', 27, 10)}</defs></svg>`);
}

// ---------------------------------------------------------------- the symbol, small. state: none unloaded loading ready working unloading paused failed updating lost downloading
const CAPS = 'M11 .600C8.600 .800 6.600 2.600 4.400 5C2.200 7.400 .700 10.800 .700 14.400C.800 18 3 21 4.700 23.300V11.700C4.700 9.400 6 8.400 8 8.400H19.500C20.500 6.400 22 4 23 2.700C23.700 1.800 24.300 1.100 25 .600ZM10.300 12.500H25.500L23.200 16.400H16C15.200 16.400 14.900 16.800 14.600 17.500L10.400 27.100C8.800 26.800 7 25.600 5.500 24C6.100 21.800 6.800 19 7.600 16.500L8.700 14C9 13 9.500 12.500 10.300 12.500ZM56.300 .900H70C75 1 79.300 7 79.300 14S75 27.100 70 27.100H56C58 25.800 60 23.200 61.500 20.200H71.300C74.400 20.200 76.200 17.600 76.200 14.400S74.400 8.700 71.300 8.700H61.700C60.400 5.800 59 3.400 57.600 2ZM58.700 12.500H74.700L73.200 15.200C72.900 15.900 72.400 16.200 71.700 16.200L56.500 16.400Z';
const WIRE_A = 'M19 10.500H26.500C31.500 10.500 33.500 14 40 14S48.500 17.500 53.500 17.500H61', WIRE_B = 'M19 17.500H26.500C31.500 17.500 33.500 14 40 14S48.500 10.500 53.500 10.500H61';
const APART = 'M19 10.500H26.500C29 10.500 30.500 11.300 32 12.200M19 17.500H26.500C29 17.500 30.500 16.700 32 15.800M61 10.500H53.500C51 10.500 49.500 11.300 48 12.200M61 17.500H53.500C51 17.500 49.500 16.700 48 15.800';
const TORN = 'M19 10.500H27C30.500 10.500 32 12 33 14.500M19 17.500H26.500C29 17.500 30 18 31.500 19.500M61 10.500H53.500C51 10.500 50 10 48.500 8.500M61 17.500H53C49.500 17.500 48 16 47 13.500';

export function symbol(state, { width = 80, done = 0, title = '' } = {}) {
  const w = (d, c, t, more = '') => `<path d="${d}" stroke="${c}" stroke-width="${t}" ${more}/>`, thick = width < 60 ? 2.6 : 1.9, both = (c, t, more) => w(WIRE_A, c, t, more) + w(WIRE_B, c, t, more);
  const cold = '#9a8c82', run = /loading|updating|downloading/.test(state), part = Math.max(0, Math.min(1, done)) * 50, dash = `pathLength="100" stroke-dasharray="${part} ${100 - 2 * part} ${part}"`;
  const inside = state === 'working' ? `<ellipse cx="40" cy="14" rx="26" ry="13" fill="url(#bf-glow)" stroke="none"/>${both('#ffab30', thick + 1.2)}${both('#fff1c9', thick * .55)}<ellipse cx="40" cy="14" rx="12" ry="4.600" fill="url(#bf-spark)" stroke="none"/>`
    : state === 'ready' ? `<ellipse cx="40" cy="14" rx="18" ry="9" fill="url(#bf-glow)" stroke="none" opacity=".34"/>${both('#d08a35', thick)}<ellipse cx="40" cy="14" rx="4.500" ry="2.400" fill="#ffd596" stroke="none"/>`
    : run ? w(APART, '#5d514a', thick) + both('#ffab30', thick + .6, dash) + both('#fff1c9', thick * .5, dash)
    : state === 'unloading' ? both('#8a5a24', thick)
    : state === 'paused' ? w(APART, cold, thick) + '<path d="M37.300 9.500V18.500M42.700 9.500V18.500" stroke="#f3e2cc" stroke-width="2.600"/>'
    : state === 'failed' ? w(TORN, '#ff6a50', thick + .3) : state === 'lost' ? w(APART, '#6e645d', thick) : w(APART, cold, thick);
  return `<svg class="symbol" width="${width}" height="${Math.round(width * 2.8) / 8}" viewBox="0 0 80 28" ${title ? `role="img" aria-label="${title}"` : 'aria-hidden="true"'} fill="none" stroke-linecap="round" stroke-linejoin="round"><path d="M22 2.900H58L61.500 9V19L56 25.100H15L16 16.400H23L25.500 12.500Z" fill="#0a0604"/><path d="M23.500 3.100H57M15.500 24.900H56.500" stroke="#b9aea6" stroke-opacity=".6" stroke-width="1"/>${inside}<path d="${CAPS}" fill="${state === 'lost' ? '#857b74' : 'url(#bf-steel)'}"/></svg>`;
}

// ---------------------------------------------------------------- a level: capsule with its bits a weight on it
// state: available off queued coming held here loading on bad gone    done: 0 to 1    size: l (104 x 34)  m (78 x 26)  s (27 x 10, without the number)
const SIZE = { l: [104, 34, 27, 16.5], m: [78, 26, 20, 13.5], s: [27, 10, 8, 0] }, LEAN = Math.tan(23 * Math.PI / 180);
export function levelFuse(number, state, done = 0, size = 'l') {
  const [w, h, cap, font] = SIZE[size], d = h * LEAN / 2, y = h / 2, small = size === 's', plates = ['here', 'loading', 'on', 'bad', 'gone'].includes(state), on = state === 'on';
  let inside = '';
  if (on) inside = `<rect width="${w}" height="${h}" fill="url(#bf-lit)"/>`;
  if (state === 'coming' || state === 'held' || state === 'loading') { const from = state === 'loading' ? cap : 0, x = from + Math.max(0, Math.min(1, done)) * (w - 2 * from); inside = `<path d="M${-d} 0H${x + d}L${x - d} ${h}H${-d}Z" fill="url(#bf-${state === 'held' ? 'held' : 'run'})"/><path d="M${x + d} 0L${x - d} ${h}" stroke="${state === 'held' ? '#b78a55' : '#fff0cc'}" stroke-width="${small ? 1.4 : 2}"/>`; }
  const slot = h * .085, wire = on ? '#ffe0a0' : state === 'bad' ? '#ff705c' : '#85786f';
  const steelEnds = !plates ? '' : `<path d="M0 0H${cap + d}L${cap - d} ${h}H0ZM${w} ${h}H${w - cap - d}L${w - cap + d} 0H${w}Z" fill="url(#bf-steel)"/>` + (small ? '' : `<path d="M${h * .32} ${y}H${cap}M${w - cap} ${y}H${w - h * .32}" stroke="#0b0705" stroke-width="${slot * 2}" stroke-linecap="round"/><path d="M${h * .32} ${y}H${cap + (on ? 0 : 8)}M${w - cap - (on ? 0 : 8)} ${y}H${w - h * .32}" stroke="${wire}" stroke-width="1.500"/><path d="M${cap + d} 0L${cap - d} ${h}M${w - cap + d} 0L${w - cap - d} ${h}" stroke="${on ? '#ffe9b8' : '#fff'}" stroke-opacity="${on ? 1 : .34}" stroke-width="1.300"/>`);
  const edge = plates ? `<rect x=".5" y=".5" width="${w - 1}" height="${h - 1}" rx="${y - .5}" fill="none" stroke="${state === 'bad' ? '#ff705c' : '#fff'}" stroke-opacity="${state === 'bad' ? 1 : .2}" stroke-width="${state === 'bad' ? 1.6 : 1}"/>` : '';
  return `<svg class="level is-${state}" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" aria-hidden="true"><rect class="level-body" x=".5" y=".5" width="${w - 1}" height="${h - 1}" rx="${y - .5}"/>${inside || steelEnds ? `<g clip-path="url(#bf-${size})">${inside}${steelEnds}</g>` : ''}${edge}${small ? '' : `<text x="${w / 2}" y="${y + font * .355}" text-anchor="middle" font-size="${font}">${number}</text>`}</svg>`;
}
