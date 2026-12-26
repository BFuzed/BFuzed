// The frame: header, the five places, the title and the icon of the tab, the gate for the key, and what is seen when the server is gone.
//
// A place is a folder of its own: places/<name>/index.js and, beside it, <name>.css. It is fetched when it is opened for the first time. What it gives:
//   export default {
//     topics: ['library', 'downloads'],           what it is made of (or a function of the address); it is drawn when all of them are known, and again when one has changed
//     view({ rest, query }) { return html`...` }, the whole place as one picture. rest: the address behind the place, #models/qwen4-35b -> ['qwen4-35b']
//     opened({ rest, query }) {}, closed() {},    if something has to begin or to end
//     alone: true,                                it can be read without the server: it stays on the screen when the connection is lost
//   }
// redraw() draws the open place again after something of its own has changed (a filter, an unfolded part).

import { html, draw, each } from './html.js';
import { store, watch, soon, atOnce, forget, now } from './store.js';
import { connect, disconnect, tryNow } from './stream.js';
import { onShut, post } from './api.js';
import { here, address, go, seek } from './address.js';
import { PLACES, HIDDEN, STATE, LOST, GATE, TOKEN, HEARD, THEME } from './words.js';
import { state, steady, word, shortName, speeds, kept, keep, manages } from './known.js';
import { speed, percent } from './format.js';
import { onKey } from './keys.js';
import { inStudio, tell, hear, openMini, sayTheme } from './studio.js';
import { sign, symbolOf } from '../parts/sign.js';
import { tabIcon } from '../look/tab-icons.js';
import { closeMenu, closeSheets, sheet, notice, takeBack } from '../parts/overlay.js';
import { tick } from '../parts/field.js';

const $ = id => document.getElementById(id), root = document.documentElement;
const content = $('content'), opened = new Map(), scroller = inStudio ? content : document.scrollingElement;      // in Studio the page scrolls below its title bar
let current = null, seen = null, turn = 0,      // seen: the place on the screen; current: where the person wants to be, a moment earlier
     shut = null, gone = false;
let win = {};                                     // the window of Studio: { keys: { over, down }, maximised, active }

export const redraw = () => { if (current) soon(current.draw); };
export const place = () => current?.name ?? null;

let begun = false, painted = false, asksPort = false;
const start = () => { if (!begun) { begun = true; connect(); } };

// ---------------------------------------------------------------- places
// a sheet of a place, once: await style('web/places/models/offer.css'). A place gets its own <name>.css by itself; this is for parts that one place lends to another
const styles = new Map();
export const style = path => styles.get(path) ?? styles.set(path, new Promise(done => { const link = document.createElement('link'); link.rel = 'stylesheet'; link.href = path; link.onload = () => done(); link.onerror = () => { styles.delete(path); link.remove(); done(); }; document.head.append(link); })).get(path);

const tried = new Map();                         // a place whose files could not be fetched is asked for again under another name: a browser remembers that it failed
async function show() {
  if (here().place === 'enter') { history.replaceState(null, '', address(current?.name ?? 'dashboard', ...(current?.at.rest ?? []))); enterToken(); return; }
  const to = here(), name = PLACES[to.place] || HIDDEN[to.place] ? to.place : 'dashboard', mine = ++turn;
  closeMenu(); closeSheets();
  if (shut) return;
  if (current?.name === name && !current.failed) { current.at = to; current.look = false; retopic(current); current.module.opened?.(to); soon(current.draw); return; }

  let p = opened.get(name), wrong = null;
  if (!p) {
    let module = { default: missing }, failed = store.link.state === 'lost';      // without a server there is nothing to fetch; look() comes again when it is back
    if (!failed) try { [module] = await Promise.all([import(`../places/${name}/index.js${tried.has(name) ? '?' + tried.get(name) : ''}`), style(`web/places/${name}/${name}.css`)]); }
    catch (e) { if (mine !== turn) return; console.warn(e.message); wrong = e; failed = true; tried.set(name, (tried.get(name) ?? 0) + 1); }        // one place that does not open leaves the others alone
    p = opened.get(name) ?? { name, module: module.default, node: document.createElement('section'), y: 0, failed };
    if (!opened.has(name)) { if (!failed) opened.set(name, p); p.node.className = 'place place-' + name + (p.module.alone ? ' is-alone' : ''); p.node.hidden = true; content.append(p.node); p.draw = () => drawPlace(p); }
  }
  if (mine !== turn) return;                     // somebody has gone on meanwhile
  p.at = to; p.look = false;
  const before = current;
  if (before) { before.y = scroller.scrollTop; before.stop?.(); before.stop = null; before.module.closed?.(); }
  current = p;
  retopic(p); start();
  await until(() => known(p), before ? 300 : 900);        // the old place stays until the new one has something to show
  if (mine !== turn) return;
  swap(() => {
    if (before) { before.node.hidden = true; if (before.failed) before.node.remove(); }
    p.node.hidden = false; seen = name; drawPlace(p); drawHeader();
    scroller.scrollTop = to.rest.length ? 0 : p.y;
  }, !!before);
  p.module.opened?.(to);
  if (wrong) note(p, wrong);
  if (store.link.state === 'lost') look();
  if (before) { content.focus({ preventScroll: true }); $('said').textContent = PLACES[name] ?? HIDDEN[name]; }
}
const missing = { topics: [], view: () => store.link.state === 'up' && html`<div class="empty"><i class="wire"></i><p>${LOST.place}</p><button type="button" class="key" onclick=${() => location.reload()}>${LOST.reload}</button><a class="link" href="original">${LOST.original}</a>${current?.error && aboutError && html`<p>${aboutError(current.error)}</p>`}</div>` };
// A fault of the page itself is written down by the server like every other one: its kind, and where in our files it was. Not what the browser says about it, for that may quote what stood there
const noted = new Map(); let aboutError = null;
async function note(p, e) {
  if (!manages() || store.link.state !== 'up') return;
  const kind = /^[A-Z][A-Za-z]{2,39}$/.test(e?.name) ? e.name : 'Error', lines = [...String(e?.stack ?? '').matchAll(/\/web\/((?:[a-z0-9_-]+\/){0,4}[a-z0-9_-]+\.js)[^\s:)]*:(\d+)/g)].map(m => m[1] + ':' + m[2]).slice(0, 20);
  if (!lines.length && kind === 'TypeError') return;      // a file that has not arrived
  const places = lines.length ? lines : [`places/${p.name}/index.js:1`], same = kind + places[0];
  if (!noted.has(same)) noted.set(same, post('v1/errors/page', { kind, places }).then(a => a.error, () => null));
  const error = await noted.get(same); if (!error || p.error === error) return;
  aboutError ??= (await import('../parts/reports.js')).errorWords; p.error = error; soon(p.draw);
}
const topicsOf = p => typeof p.module.topics === 'function' ? p.module.topics(p.at) : p.module.topics ?? [];
const known = p => topicsOf(p).every(t => t in store);
function retopic(p) {
  const topics = topicsOf(p), same = p.topics?.join() === topics.join();
  if (same && p.stop) return;
  const old = p.stop; p.topics = topics; p.stop = watch([...topics, 'engine', 'work', 'server', 'page', 'link', 'errors', 'reports'], p.draw); old?.();
  if (!known(p)) setTimeout(settle, 700, p);
}
// a topic nobody brings must not keep a whole place empty: it counts as "not known" (null), and is drawn as soon as it comes after all
function settle(p) {
  if (p !== current || store.link.state !== 'up') return;
  const missing = topicsOf(p).filter(t => !(t in store)); if (!missing.length) return;
  console.warn('not told by the server: ' + missing.join(', ')); for (const t of missing) store[t] = null; soon(p.draw);
}
function until(ready, most) {
  if (ready()) return Promise.resolve();
  return new Promise(done => { const from = performance.now(), look = () => ready() || performance.now() - from > most ? done() : setTimeout(look, 8); look(); });
}

function drawPlace(p) {
  if (p !== current || p.node.hidden || gone || !known(p)) return;
  // a fault in one place says so there and leaves the others alone; what was drawn before stays
  try { draw(p.node, p.module.view(p.at)); p.drawn = true; p.error = null; } catch (e) { console.error(e); if (!p.drawn) draw(p.node, missing.view()); note(p, e); }
  if (!painted) { painted = true; performance.mark('first-picture'); tell('painted'); }
  if (!p.look) { p.look = true; const target = p.module.target?.(p.at); if (target) requestAnimationFrame(() => seek(typeof target === 'string' ? document.getElementById(target) : target)); }
}

// from one place to the other: the engine of the Dashboard and the chip in the header are the same thing, and the browser carries the one into the other
function swap(change, moves) {
  if (!moves || !document.startViewTransition || document.hidden || 'still' in root.dataset || matchMedia('(prefers-reduced-motion: reduce)').matches) { change(); return; }
  document.startViewTransition(change).finished.catch(() => {});
}

// ---------------------------------------------------------------- the header
const USABLE = ['dashboard', 'api'];              // what a device sees that may use the model, but not manage the server
function drawHeader() {
  const s = state(), name = current?.name ?? 'dashboard';
  if (root.dataset.state !== s) root.dataset.state = s;
  document.body.classList.toggle('is-shut', !!shut);
  draw($('places'), each(Object.entries(PLACES).filter(([id]) => manages() || !store.server || USABLE.includes(id)), ([id]) => id, ([id, title]) => html`<a href=${'#' + id} aria-current=${id === name ? 'page' : null}>${sign(id)}<span>${title}</span>${id === 'activity' && store.errors?.new > 0 && html`<span class="count is-bad" aria-label=${store.errors.new + ' new errors'}>${store.errors.new}</span>`}</a>`));
  const d = coming();
  draw($('top-end'), html`
    ${d && !shut && html`<a class="coming" href="#models/downloads" aria-label=${'Downloads: ' + percent(d.done)}><span>${d.count === 1 ? '1 download' : d.count + ' downloads'}</span><i class="thread ${!d.running && 'is-held'}" style="--done:${d.done.toFixed(3)}"></i><b>${percent(d.done)}</b></a>`}
    <button type="button" class="theme-key" aria-label=${THEME[other()]} data-tip=${THEME[other()]} onclick=${changeTheme}>${sign(other() === 'light' ? 'sun' : 'moon')}</button>
    ${!shut && html`<button type="button" class="find-key" aria-label="Find a setting, a model, an action" onclick=${find}>${sign('find')}<kbd>Ctrl K</kbd></button>`}
    ${!shut && (seen ?? name) !== 'dashboard' && chip(s)}
    ${store.server?.computer && html`<span class="host">${store.server.computer}</span>`}`);
  if (inStudio) windowKeys();
  if (!document.hidden) { title(s, d); icon(s); say(s); }          // in the background the summary says it: background()
}

// the engine, small: model, state, speed. It opens the remote control. The mark stands left of the name BFUZED; only where that has no room it stands here (look/base.css)
function chip(s) {
  const e = store.engine, v = speeds(), figure = s === 'working' ? v.output || v.prefill : null, part = e?.loading?.percent;
  const whole = [e?.model && shortName(e.model), (s === 'unloaded' && !e?.model ? STATE.none : word(s)).toLowerCase() + (s === 'loading' && part != null ? ' ' + part + ' percent' : ''), figure && `${speed(figure)} tokens per second${v.output ? '' : ' prefill'}`].filter(Boolean).join(', ');      // also when words have given way
  return html`<button type="button" class="chip ${figure && !v.output && 'is-prefill'}" aria-label=${whole[0].toUpperCase() + whole.slice(1) + '. Remote control'} aria-haspopup="menu" aria-expanded="false" onclick=${remote}>
    <i class="mark" aria-hidden="true"></i><span class="chip-model">${e?.model ? shortName(e.model) : ''}</span>
    <span class="chip-state">${s === 'unloaded' && !e?.model ? STATE.none : word(s)}${s === 'loading' && part != null ? ' ' + part + ' %' : ''}</span>
    <b class="chip-speed">${figure ? speed(figure) : null}</b>${figure && html`<small>tokens/s${v.output ? '' : ' prefill'}</small>`}</button>`;
}

// the four keys of the window. Windows feels the pointer there (snapping, the words for a screen reader), so what lies under it comes as a message
const WINDOW = [['mini', () => 'Mini window', () => 'mini', () => openMini()], ['down', () => 'Minimise', () => 'minimise', () => tell('minimise')], ['size', () => win.maximised ? 'Restore' : 'Maximise', () => win.maximised ? 'restore' : 'maximise', () => tell('maximise')], ['shut', () => 'Close', () => 'close', () => tell('close')]];
function windowKeys() {
  root.classList.toggle('is-behind', win.active === false);
  draw($('window-keys'), WINDOW.map(([name, title, picture, press], i) => html`<button type="button" class="window-key ${name} ${win.keys?.over === i && 'is-over'} ${win.keys?.over === i && win.keys.down && 'is-down'}" aria-label=${title()} tabindex="-1" onclick=${press}>${sign(picture())}</button>`));
}

// all downloads together, for the header and the title: { count, running, done 0..1 }; null when there are none
export function coming() {
  const all = Object.values(store.downloads?.items ?? {}).filter(d => d.state !== 'done');
  if (!all.length) return null;
  const sum = f => all.reduce((a, d) => a + (f(d) ?? 0), 0), bytes = sum(d => d.bytes);
  return { count: all.length, running: all.some(d => d.state === 'running' || d.state === 'checking'), done: bytes ? sum(d => d.done) / bytes : 0 };
}

function title(s, d, part = store.engine?.loading?.percent) {
  const words = shut ? '' : s === 'loading' ? STATE.loading + (part != null ? ' ' + part + ' %' : '') : ['working', 'unloading', 'paused', 'failed', 'updating', 'lost'].includes(s) ? STATE[s] : d?.running ? 'Downloading ' + percent(d.done) : '';
  const text = (words ? words + ' - ' : '') + 'BFuzed';
  if (document.title !== text) document.title = text;
}
let iconOf = null;
function icon(s) { if (iconOf !== s) { iconOf = s; document.querySelector('link[rel=icon]').href = tabIcon(s); } }

// in the background: one small object says what the title, the icon and a notification need
const shown = new Set();
let left = null;                                 // since when nobody looks: what happened before that was to be seen here
document.addEventListener('visibilitychange', () => { if (document.hidden) left = now(); });
function background(g) {
  if (!document.hidden || !g) return;
  const s = steady(g.state); title(s, g.downloads && { running: true, done: g.downloads.percent / 100 }, g.loading?.percent); icon(s);
  if (inStudio || globalThis.Notification?.permission !== 'granted') return;           // Studio has those of Windows. Which ones there are is set at the server, whether this device shows them in its browser
  left ??= now();
  for (const [id, n] of Object.entries(g.notices ?? {})) if (!shown.has(id)) { shown.add(id); if (n.at < left) continue; const note = new Notification('BFuzed', { body: n.text, tag: id, silent: !!n.silent, icon: 'web/img/app-192.png' }); note.onclick = () => { focus(); if (n.to) location.hash = n.to; note.close(); }; }
}

// for a screen reader: a change of the state, but not every change between ready and working
let told = null;
function say(s) {
  const now = s === 'working' ? 'ready' : s;
  if (told !== null && told !== now) $('said').textContent = now === 'failed' ? store.engine?.failed?.message ?? word(now) : HEARD[now]?.(store.engine?.model ? shortName(store.engine.model) : 'The model') ?? word(now);
  told = now;
}

// parts that are fetched when they are needed for the first time; without a server nothing can be done with them, and what fails once a browser does not fetch again
export const remote = async e => { const at = e.currentTarget; if (store.link.state !== 'up') return; (await import('../parts/remote.js')).remote(at); };
export const find = async () => { if (store.link.state === 'up') (await import('../parts/find.js')).find(); };

// ---------------------------------------------------------------- the server is gone, or asks for a key
let slow = 0, waiting = false, computer = '', was = null;
function look() {
  const l = store.link, alone = !!current?.module.alone;
  drawHeader();
  // a restart, another port, an update take some seconds: so long the place stays as it is and only says that there is no connection
  if (l.state === 'lost' && !gone && !waiting && !alone) { waiting = true; slow = setTimeout(() => { waiting = false; if (store.link.state === 'lost' && !current?.module.alone) { gone = true; drawLost(); } }, !current || current.node.hidden || current.failed ? 500 : Math.max(500, 1000 * ((['restart', 'port', 'update'].includes(l.why) ? 60 : 10) - (now() - l.since)))); }
  if (l.state === 'up' || alone) { clearTimeout(slow); waiting = false; computer = store.server?.computer ?? computer; if (gone) { gone = false; lost.remove(); content.hidden = false; if (current) { current.node.hidden = false; soon(current.draw); } else show(); } }
  if (gone) drawLost();
  if (l.state === 'up' && was !== 'up' && current?.failed) show();                     // its files could not be fetched without a server
  was = l.state;
}
const lost = document.createElement('section'); lost.className = 'place place-lost';
function drawLost() {
  const l = store.link, near = inStudio || /^(127\.|localhost|\[::1\])/.test(location.hostname), windows = /windows/i.test(store.server?.system ?? navigator.userAgent), why = l.why === 'restart' ? LOST.restart : l.why === 'update' ? LOST.update : near ? LOST.gone : LOST.away(computer);
  content.hidden = true; if (!lost.isConnected) content.after(lost);
  draw(lost, html`<div class="lost-symbol" key=${l.tries}>${symbolOf('lost', 260)}</div><h1>${why}</h1><p>${near ? LOST.start : LOST.again}</p>${near && !inStudio && html`<p class="quiet-words">${windows ? LOST.windows : ''}<code>bfuzed serve</code></p>`}<button type="button" class="key" onclick=${tryNow}>${LOST.try}</button>`);
  const move = lost.querySelector('.lost-symbol'); if (move.tries !== l.tries) { move.tries = l.tries; move.classList.remove('tries'); void move.offsetWidth; move.classList.add('tries'); }
}

const gate = document.createElement('section'); gate.className = 'place place-gate';
onShut(code => { shut = { wrong: false, code }; content.hidden = true; if (!gate.isConnected) content.after(gate); drawGate(); drawHeader(); });
function drawGate() {
  draw(gate, html`<div class="gate-symbol">${symbolOf('unloaded', 300)}</div><h1>${GATE.title}</h1><p>${GATE.text}</p>
    <form onsubmit=${open}><input type="password" class="field" name="key" aria-label=${GATE.field} placeholder=${GATE.field} autocomplete="current-password" required aria-invalid=${shut.wrong ? 'true' : null} autofocus><button class="key main">${GATE.open}</button>
      <label class="tick"><input type="checkbox" name="remember" checked><span>${GATE.remember}</span></label>${shut.wrong && html`<p class="is-wrong" role="alert">${shut.text}</p>`}</form>`);
  gate.querySelector('input').focus();
}
async function open(e) {
  e.preventDefault(); const f = e.target, secret = f.key.value.trim();
  try { await post('v1/session', { secret, remember: f.remember.checked }); } catch (no) { shut = { ...shut, wrong: true, text: no.status === 401 ? GATE.wrong : no.message }; drawGate(); f.key.select(); return; }
  f.key.value = ''; shut = null; gate.remove(); content.hidden = false; connect(); show();
}

// a device that may use the model, but not manage the server: the token opens the rest (#enter leads here)
function enterToken() {
  let secret = '', remember = true, wrong = null; const name = store.server?.computer;
  if (manages()) return;
  if (store.server?.manage_others === 'off') { notice(TOKEN.off(name), { bad: true, id: 'token' }); return; }
  takeBack('token');
  const take = async s => { try { const a = await post('v1/session', { secret: secret.trim(), remember }); if (a.may && a.may !== 'manage') { wrong = GATE.wrong; s.redraw(); return; } s.close(true); again(); } catch (e) { wrong = e.status === 401 ? GATE.wrong : e.message; s.redraw(); } };
  sheet({
    title: TOKEN.title, say: TOKEN.text(name), size: 'small', keys: s => [{ text: TOKEN.open, main: true, do: () => take(s) }],
    view: s => html`<form class="token" onsubmit=${e => { e.preventDefault(); take(s); }}><input type="password" class="field" aria-label=${TOKEN.field} autocomplete="current-password" autofocus aria-invalid=${wrong ? 'true' : null} oninput=${e => { secret = e.currentTarget.value; }}>${wrong && html`<p class="is-wrong" role="alert">${wrong}</p>`}${tick(GATE.remember, remember, v => { remember = v; })}</form>`,
  });
}
// the rights are other ones now: everything is asked for anew
const again = () => { disconnect(); forget(); for (const t of Object.keys(store)) if (t !== 'link' && store[t] === null) delete store[t]; connect(); };

// http://192.168.1.20:8816/#token=... from the code for the phone: the secret leaves the address at once, before anything else happens
async function fromAddress() {
  const m = /^#(token|key)=(.+)$/.exec(location.hash); if (!m) return;
  history.replaceState(null, '', location.pathname);
  try { await post('v1/session', { secret: decodeURIComponent(m[2]), remember: true }); } catch { /* the gate asks */ }
}

// ---------------------------------------------------------------- begin
export async function begin() {
  await fromAddress();
  watch(['link', 'server', 'page', 'engine', 'work', 'downloads', 'errors'], look);
  watch(['engine', 'settings'], drawLower);
  watch(['page', 'server'], theme); system.addEventListener('change', () => { theme(); drawHeader(); });
  watch(['reports'], () => { if (store.reports?.ask) import('../parts/reports.js').catch(() => {}); });      // the small question of the first visit draws itself
  atOnce('glance', background);
  addEventListener('hashchange', show);
  hear(d => { if (d.keys || 'maximised' in d || 'active' in d) { win = { ...win, ...d }; drawHeader(); } });
  Object.keys(PLACES).forEach((name, i) => onKey('alt ' + (i + 1), () => go(name)));
  if (inStudio) onKey('alt arrowleft', () => history.back(), { sheets: true }), onKey('alt arrowright', () => history.forward(), { sheets: true });        // a browser does it by itself
  onKey('ctrl k', find); onKey('/', find); onKey('alt m', async () => { if (manages() && store.link.state === 'up') (await import('../parts/chooser.js')).chooser(); });
  atOnce('server', s => { if (s?.port_problem && !asksPort) { asksPort = true; import('../places/api/port.js').then(m => m.watchPort()).catch(() => {}); } });      // the port was taken at the start: asked in every place
  drawHeader(); show(); setTimeout(start, 250);          // the place says first what it needs, so that one stream brings everything; but nobody waits for a slow file
}

// what waits for a reload stands at the lower edge of every place until it is settled
let bar = null;
function drawLower() {
  if (!store.engine?.reload?.length) { if (bar) draw($('lower'), null); return; }
  if (bar) { draw($('lower'), store.settings ? bar.reloadBar() : null); return; }
  import('../places/settings/reload.js').then(m => { bar = m; soon(drawLower); }).catch(() => {});
}

// "dark", "light" or "system": what the person has chosen is kept by the server, so that every browser, every port and Studio show the same. The copy here is for the first moment of the next visit (theme.js),
// and it is all there is for a device that may not change the server
let pressed = null;                              // what the key in the header has asked for, until the server says it, too
const saved = () => { try { return JSON.parse(localStorage.getItem('bfuzed-look')) ?? {}; } catch { return {}; } };
const system = matchMedia('(prefers-color-scheme: dark)');
const chosen = () => pressed ?? (store.server && !manages() ? saved().theme : store.page?.theme) ?? 'dark';
const isDark = (theme = chosen()) => theme === 'system' ? system.matches : theme !== 'light';
export const other = () => isDark() ? 'light' : 'dark';
// one press changes between dark and light, here at once. It is the setting "Theme" and is set the way its row sets it, so that the row, other pages and Studio have it a moment later
let presses = 0;
export async function changeTheme() {
  const next = pressed = other(), mine = ++presses; theme(); drawHeader();
  if (!manages() || store.link.state !== 'up') return;      // then this browser remembers it by itself
  let done = false; try { done = await (await import('../places/settings/data.js')).change({ theme: next }); } catch { /* without a server it stays as it was */ }
  if (done && mine === presses && store.page?.theme !== next) keep({ theme: next });
  if (mine === presses) { pressed = null; theme(); drawHeader(); }
}
function theme() {
  const theme = chosen(), still = !!store.page?.still;
  if (theme === 'system') delete root.dataset.theme; else root.dataset.theme = theme === 'light' ? 'light' : 'dark';
  if (still) root.dataset.still = ''; else delete root.dataset.still;
  sayTheme(isDark(theme), getComputedStyle(root).getPropertyValue('--ground').trim());
  try { localStorage.setItem('bfuzed-look', JSON.stringify({ theme, still })); } catch { /* then the first moment is dark */ }
}
export { address };
