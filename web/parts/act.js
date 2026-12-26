// Doing something at the server: await act('v1/unload', {}) gives back the server's answer when it is under way, and false when it is not. What the server refuses is said, and when requests are running the person decides.
import { post, Refused } from '../base/api.js';
import { ask, notice, sorry } from './overlay.js';
import { count, names } from '../base/format.js';
import { store } from '../base/store.js';
import { stay } from '../base/words.js';

const BUSY = { idle: 'When they have finished', idle1: 'When it has finished', now: 'Cancel them now', now1: 'Cancel it now' };
// what the call would do, as the end of the sentence, and what it is called where it waits: the third key takes it back
const WHAT = {
  'v1/load': ['The model can be changed', 'load'], 'v1/reload': ['The model can be reloaded', 'reload'], 'v1/unload': ['The model can be unloaded', 'unload'], 'v1/pause': ['BFuzed can be paused', 'pause'],
  'v1/server/restart': ['BFuzed can start again'], 'v1/server/stop': ['The server can be stopped', 'stop'], 'v1/update/apply': ['BFuzed can be updated'], 'v1/benchmark': ['The benchmark can start'], 'v1/library/delete': ['The files can be deleted', 'delete'],
};

export async function act(path, body = {}, { done, quiet } = {}) {
  try { const answer = await post(path, body); if (done) notice(done); return answer ?? true; }
  catch (e) {
    if (!(e instanceof Refused) || e.code !== 'busy') { if (!quiet) sorry(e); return false; }
    const n = e.running ?? 1, one = n === 1, [can, what] = WHAT[path] ?? ['This can be done'];
    const when = await ask({
      title: count(n, 'request is', 'requests are') + ' running', text: (e.clients?.length ? names(e.clients) + '. ' : '') + can + (one ? ' when it has finished.' : ' when they have finished.'),
      keys: [{ text: one ? BUSY.idle1 : BUSY.idle, main: true, value: 'idle' }, { text: one ? BUSY.now1 : BUSY.now, value: 'now' }, { text: stay(what, store.engine?.model?.name), value: null }],
    });
    return when ? act(path, { ...body, when }, { done, quiet }) : false;
  }
}
// something that can be taken back: it is done at once, and the notice says "Undo"
export async function undoable(text, doIt, undoIt) { if (await doIt() !== false) notice(text, { key: 'Undo', do: undoIt }); }
