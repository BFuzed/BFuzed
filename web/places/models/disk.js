// "Add from disk": a folder or a single file, chosen, typed, pasted or dropped on Studio's window. The answer comes at once, as a sheet: what was found, what completes it, what is missing.
import { post } from '../../base/api.js';
import { inStudio } from '../../base/studio.js';
import { sorry } from '../../parts/overlay.js';
import { menu } from '../../parts/overlay.js';
import { choosePath } from './picker.js';
import { idOf } from './data.js';
import { W } from './words.js';

const answer = async a => (await import('./sheets.js')).addedSheet(a);

async function choose(want) {
  let found = null;
  if (await choosePath({ want, title: want === 'any' ? null : W.picker.any, take: async path => { found = await post('v1/library/add', { path }); } })) answer(found);
}
// Windows has one dialog for files and another one for folders; ours takes both
export const addFromDisk = at => inStudio && at ? menu(at, () => [{ text: W.shelf.folder, note: W.folders.empty, do: () => choose('folder') }, { text: W.shelf.file, do: () => choose('file') }], { label: W.shelf.add }) : choose('any');
export const addFolder = () => choose('folder');
export const addFile = () => choose('file');

// paths that came from outside (dropped on the window): one after the other, one answer for all of them
export async function add(paths) {
  const all = [];
  for (const path of paths) try { all.push(await post('v1/library/add', { path })); } catch (e) { sorry(e); }
  if (all.length) answer(all.length === 1 ? all[0] : { ...all[0], path: null, folder: true, listed: all.flatMap(a => a.listed ?? []), stopped: all.some(a => a.stopped), levels: [...new Map(all.flatMap(a => a.levels ?? []).map(l => [idOf(l), l])).values()], parts: all.flatMap(a => a.parts ?? []), others: all.flatMap(a => a.others ?? []) });
}
