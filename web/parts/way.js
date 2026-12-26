// A way out as the server names it, as a key: in notes, at a refused client, in an error, at a request, after a load that failed.
//   { what: 'go', text, to: '#api/port' }   { what: 'copy', text, value }   { what: 'call', text, path: '/v1/load', body, done }   { what: 'secret', text, which: 'key' | 'token' }
import { key, copyKey } from './key.js';
import { act } from './act.js';
import { post } from '../base/api.js';

export const follow = k => k.what === 'go' ? location.hash = k.to : act(k.path.replace(/^\//, ''), k.body ?? {}, { done: k.done });
export const way = (k, { main, small = true } = {}) => k.what === 'copy' ? copyKey(k.value, { text: k.text, small, main })
  : k.what === 'secret' ? copyKey(async () => (await post('v1/server/secret', { which: k.which ?? 'key', do: 'show' })).value, { text: k.text, small, main })
  : key(k.text, () => follow(k), { small, main });
