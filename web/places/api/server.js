// What the parts of API know together: the address, the key and the names a program needs, for a program on this computer and for one on another device.
import { store } from '../../base/store.js';
import { get, post } from '../../base/api.js';
import { manages } from '../../base/known.js';

export const access = () => store.server?.access ?? {};
export const isHere = () => !!store.server?.local;                               // the page is looked at on the computer of the server
export const addresses = () => Object.entries(store.server?.addresses ?? {}).map(([id, a]) => ({ id, ...a })).sort((a, b) => a.order - b.order);
const near = () => store.server?.address ?? location.origin;
// where: 'here' | 'other'. A reader on another device has reached the server by an address that works from there
export const root = where => !isHere() ? location.origin : where === 'other' ? addresses()[0]?.url ?? near() : near();
export const needsKey = where => where === 'other' || !isHere() ? store.server?.network === 'key' : !!access().ask_local;
export const secret = async which => (await post('v1/server/secret', { which, do: 'show' })).value;
export const canShow = () => manages();

// the model that a download brings: as long as there is no other one, this is what will answer
const coming = () => { const all = Object.values(store.downloads?.items ?? {}).filter(d => d.model && !['done', 'failed'].includes(d.state)); return (all.find(d => d.load_after) ?? all[0])?.model; };
// The name a program writes for the model; the server makes it. Who may manage has the names of everything that is here (topic library), anybody else that of the model that answers.
const meant = () => store.engine?.model ?? coming() ?? store.start?.offer?.level ?? null, inLibrary = m => m && store.library?.models?.[m.family ?? m.id?.split('/')[0]];
// of the model: its level used last answers
export const modelName = () => { const m = meant(), all = Object.values(store.library?.models ?? {}).sort((a, b) => a.order - b.order); return inLibrary(m)?.api ?? m?.api_family ?? (all.find(f => f.here) ?? all[0])?.api ?? 'default'; };
// what holds after the next load, when something else was set already; null: Auto decides it when a model is loaded, and nobody knows yet
export const context = () => store.settings?.items?.['max-seq']?.value ?? store.engine?.loaded?.context ?? store.settings?.items?.['max-seq']?.auto?.value ?? null;
export const USUAL_CONTEXT = 131072;
let names = null;
export const knownNames = () => names;
// what a program may write: [{ id, title }], the models and their levels, then the nicknames
export async function askNames() { try { names = (await get('v1/models')).data.map(({ id, title }) => ({ id, title })); } catch { names = null; } return names; }

export const shellOf = () => /windows/i.test(isHere() ? store.server?.system ?? '' : navigator.userAgent) ? 'powershell' : 'sh';
