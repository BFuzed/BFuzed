// The only file that knows that this page may run inside BFuzed Studio, a window of Windows. Without it everything here is null or does what a browser can do.
// Page and program talk in small messages: the page says { do: 'show', path }, and what has an id is answered with the same id.

const web = window.chrome?.webview ?? null;
export const inStudio = !!web;

const asked = new Map(), heard = [];
let count = 0;
export const tell = (what, data = {}) => web?.postMessage({ do: what, ...data });
const ask = (what, data) => web ? new Promise(done => { const id = ++count; asked.set(id, done); web.postMessage({ do: what, id, ...data }); }) : Promise.resolve(null);
export const hear = f => { heard.push(f); };                              // everything Studio says by itself: { go }, { keys, maximised, active }, { pressed, free }
web?.addEventListener('message', ({ data }) => {
  if (data?.id && asked.has(data.id)) { asked.get(data.id)(data.paths ?? null); asked.delete(data.id); return; }
  if (data?.go) location.hash = data.go;
  for (const f of heard) f(data ?? {});
});

// the dialogs of Windows: a list of paths, or null when the person changed his mind. what: folder | file | files; kinds: [{ name: 'BFuzed models', ends: ['bfuzed'] }]
export const choose = ({ what = 'file', title, start, kinds }) => ask('pick', { what, title, start, kinds });
export const showInFolder = path => tell('show', { path });
export const openMini = (on = true) => tell('mini', { on });
export const sayTheme = (dark, ground) => tell('theme', { dark, ground });

// files and folders dropped on the window, with their real paths
export function onDrop(f) {
  if (!web) return;
  addEventListener('dragover', e => { if (e.dataTransfer?.types.includes('Files')) { e.preventDefault(); e.dataTransfer.dropEffect = /^(copy|move|copyMove)$/.test(e.dataTransfer.effectAllowed) ? 'copy' : 'link'; } });      // the files stay where they are; some programs let go of them only as a copy
  addEventListener('drop', e => {
    if (!e.dataTransfer?.files.length) return;
    e.preventDefault(); const id = ++count; asked.set(id, paths => paths?.length && f(paths));
    web.postMessageWithAdditionalObjects({ do: 'dropped', id }, [...e.dataTransfer.files]);
  });
}
