// Calls to the server. On this computer none of them needs a key. On another device the person types the API key or the admin token once (shell.js, the gate);
// the server exchanges it for a cookie that no script can read, so this page never keeps a secret.

// the server says no: message is written for the person who reads it. running, clients: requests that are in the way
export class Refused extends Error {
  constructor(status, body) {
    super(body?.error?.message || 'The server answered with an error (' + status + ').');
    this.status = status; this.body = body; this.param = body?.error?.param ?? null; this.code = body?.error?.code ?? null; this.running = body?.running ?? null; this.clients = body?.clients ?? [];
  }
}
export class NoAnswer extends Error { constructor() { super('The server does not answer.'); } }

let whenShut = () => {};
export const onShut = f => { whenShut = f; };    // the server does not let this device in: shell.js shows the gate

export async function call(path, options = {}) {
  const headers = { ...options.headers, ...(options.body && { 'Content-Type': 'application/json' }) };
  let answer;
  try { answer = await fetch(path, { ...options, headers }); }
  catch (e) { if (e.name === 'AbortError') throw e; throw new NoAnswer(); }
  if (answer.ok) return answer;
  const no = new Refused(answer.status, await answer.json().catch(() => null));
  if (no.status === 401 && path !== 'v1/session') whenShut(no.code);
  throw no;
}
export const get = async path => (await call(path)).json();
export const getText = async path => (await call(path)).text();
// a key that was pressed shows that it was heard when the answer takes longer than a moment: a drive that sleeps, a folder in the network, a server far away
async function heard(work) {
  const at = globalThis.document?.activeElement?.closest?.('button'), late = at && setTimeout(() => at.setAttribute('aria-busy', 'true'), 400);
  try { return await work; } finally { clearTimeout(late); at?.removeAttribute('aria-busy'); }
}
export const post = (path, body = {}) => heard(call(path, { method: 'POST', body: JSON.stringify(body) }).then(a => a.json()));

// server-sent events read from a fetch, so that other topics can be asked for and an error can be told from an end: each(event, data). alive() is called whenever something comes in,
// also for the empty lines a server sends to a distant reader so that both know the connection stands
export async function readEvents(answer, each, alive) {
  const reader = answer.body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = '';
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    alive?.(); rest += value;
    let from = 0, end;
    while ((end = rest.indexOf('\n\n', from)) >= 0) {
      let event = 'message', data = '';
      for (const line of rest.slice(from, end).split('\n')) {
        if (line.startsWith('event:')) event = line.slice(6).trim();
        else if (line.startsWith('data:')) data += (data && '\n') + line.slice(line[5] === ' ' ? 6 : 5);
      }
      from = end + 2;
      if (data) each(event, data);
    }
    rest = rest.slice(from);
  }
}

// a file from the server to the computer of the reader
export function download(path, name = '') { const link = document.createElement('a'); link.href = path; link.download = name; link.click(); }
