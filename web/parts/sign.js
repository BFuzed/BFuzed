// The small signs, the symbol and the small fuses, as pieces for templates: ${sign('folder')}, ${symbolOf('ready', 98)}, ${fuse('6.59', 'here')}
import { drawing } from '../base/html.js';
import { sign as signText } from '../look/signs.js';
import { paint, symbol, symbolLarge, levelFuse } from '../look/symbol.js';

paint();                                         // the metal and the light all of them share, once in the page

const made = new Map();
const once = (key, make) => { let d = made.get(key); if (!d) made.set(key, d = drawing(make())); return d; };
const step = done => Math.round((done ?? 0) * 100) / 100;

export const sign = name => once('sign ' + name, () => signText(name));
// state of the engine, width in px; done 0 to 1 while it is loading
export function symbolOf(state, width = 66, done = 0) {
  const make = width >= 200 && symbolLarge ? symbolLarge : symbol, moves = /loading|updating|downloading/.test(state);
  return moves ? drawing(make(state, { width, done: step(done) })) : once(`symbol ${state} ${width}`, () => make(state, { width }));
}
// a level of a model. state: available off queued coming held here loading on bad gone; size: l m s; done 0 to 1 while light runs in
export const fuse = (number, state = 'available', { size = 'm', done = 0 } = {}) => /coming|held|loading/.test(state) ? drawing(levelFuse(number, state, step(done), size)) : once(`fuse ${number} ${state} ${size}`, () => levelFuse(number, state, 0, size));
