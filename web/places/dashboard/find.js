// What Ctrl K finds here: the actions of the Dashboard that stand in no menu.
import { store } from '../../base/store.js';
import { isUp, manages } from '../../base/known.js';
import { W } from './words.js';

const parts = () => import('../../parts/vram.js'), M = W.memory;
export default () => !manages() ? [] : [
  isUp() && { text: M.free, group: M.actions, words: 'gpu memory give back less unload', do: async () => (await parts()).freeVram() },
  (store.memory?.ram?.parts?.cache > 0 || store.memory?.disk?.cache > 0) && { text: M.clear, group: M.actions, words: 'conversations kv memory disk ram forget', do: async () => (await parts()).clearCache() },
].filter(Boolean);
