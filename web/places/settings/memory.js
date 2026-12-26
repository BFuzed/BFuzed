// GPU and memory: plain rows; the prompt cache has a heading of its own, and clearing it says how much came free.
import { size } from '../../base/format.js';
import { notice } from '../../parts/overlay.js';
import { W } from './words.js';

export const cleared = a => notice(W.memory.cleared(size((a.ram ?? 0) + (a.drive ?? 0))), { id: 'cache' });
