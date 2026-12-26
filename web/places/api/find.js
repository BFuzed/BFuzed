// What Ctrl K finds in API: the parts of the place, the clients with their recipes, and the words other programs use for the same things.
import { store } from '../../base/store.js';
import { get } from '../../base/api.js';
import { manages } from '../../base/known.js';
import { access, modelName } from './server.js';
import { gates } from './gates.js';
import { CONNECT, ASK, PORT, ACCESS, PATHS, GATES } from './words.js';

const API = 'API';
let recipes = null;
export default async () => {
  const may = manages(), s = store.server; recipes ??= await get('docs/recipes.json').catch(() => null);
  return [
    ...(recipes?.order ?? []).map(id => ({ text: `${CONNECT.title}: ${recipes.clients[id].name}`, group: API, words: 'connect recipe base url endpoint api key model name setup configure', go: '#api/connect/' + id })),
    { text: CONNECT.name, note: modelName(), group: API, words: 'model name nickname official name id served alias', go: '#api/names' }, { text: ASK.title, note: ASK.question, group: API, words: 'test question chat ask', go: '#api/try' }, { text: PATHS.title, group: API, words: 'openai anthropic chat completions responses messages embeddings health metrics slots props curl', go: '#api/endpoints' },
    may && { text: PORT.title, note: String(s?.port ?? ''), group: API, words: '--port 8816 address listen', go: '#api/port' }, may && { text: ACCESS.network, note: ACCESS.choices[s?.network]?.[0], group: API, words: '--host 0.0.0.0 lan local network serve bind listen expose wifi firewall other devices', go: '#api/network' },
    may && { text: ACCESS.keyTitle, note: access().key ? null : ACCESS.choices.key[0], group: API, words: '--api-key token bearer password secret authentication', go: '#api/key' }, may && { text: ACCESS.manage, group: API, words: 'admin token remote control phone password', go: '#api/manage' }, may && { text: ACCESS.phone, note: s?.network === 'local' ? ACCESS.manageLocked : null, group: API, words: 'qr code mobile scan camera', go: s?.network === 'local' ? '#api/network' : '#api/phone' },
    ...(may ? gates() : []).map(([id]) => ({ 'cors-origin': [GATES.websites, 'CORS allowed origins web app browser --cors-origins'], 'listen-on': [GATES.listen, 'bind interface network card nginx caddy --host'], 'image-remote-only': [GATES.proxy, 'reverse proxy nginx tunnel --image-remote-only'] })[id].concat(id))
      .map(([w, words, id]) => ({ text: w.title, note: w.help, group: API, words, go: '#api/more/' + id })),
    may && { text: 'Refused clients', group: API, words: 'seen unauthorized 401 403 413 503 not connecting cannot connect wrong key', go: '#api/seen' },
  ].filter(Boolean);
};
