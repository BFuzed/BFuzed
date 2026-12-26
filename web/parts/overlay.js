// What comes over the page: menus, sheets, questions, notices, tips, the words behind a question mark.
// All of them live here, because they share one thing: what lies on top, where the focus goes and comes back to, what Escape closes, and how it looks on a phone.

import { html, draw, each } from '../base/html.js';
import { watch, soon } from '../base/store.js';
import { sign } from './sign.js';

const small = matchMedia('(max-width: 620px)');
const sheets = [];                               // the open ones, the topmost last
// a sheet makes everything outside of it dead, so what belongs over it has to hang inside of it
const host = () => sheets.at(-1)?.node ?? document.body;

const lift = node => { host().append(node); if (node.showPopover) { node.popover = 'manual'; node.showPopover(); } };

// beside or below its key, always as a whole on the screen
function put(node, at, { side = 'below', align = 'start', gap = 6 } = {}) {
  const a = at.getBoundingClientRect(), w = node.offsetWidth, h = node.offsetHeight, W = document.documentElement.clientWidth, H = innerHeight;
  let x = align === 'end' ? a.right - w : align === 'middle' ? (a.left + a.right - w) / 2 : a.left, y = a.bottom + gap, up = false;
  if (side === 'beside') { x = a.right + 3; y = a.top - 7; if (x + w > W - 8) x = a.left - w - 3; }
  else if (y + h > H - 8 && a.top - gap - h > 8) { y = a.top - gap - h; up = true; }
  node.style.left = Math.max(8, Math.min(x, W - w - 8)) + 'px'; node.style.top = Math.max(8, Math.min(y, H - h - 8)) + 'px';
  node.style.setProperty('--origin', (up ? 'bottom ' : 'top ') + (align === 'end' ? 'right' : 'left'));
}

// ---------------------------------------------------------------- menus
// menu(key, () => ({ head, items, foot }), { topics, label, align }): opens at its key and stays true while it is open: with topics it is drawn again when one of them changes.
// An item: { text, note (below), figure (a column of its own), hint (right), main, danger, tick: true|false, off: 'why not', do: () => {}, more: () => [items] }, '-' for a line;
// null and false are left out. wide: up to 600 px.
let open = null;
export const closeMenu = () => open?.close();

export function menu(at, make, { topics = [], label = '', align = 'start', side, wide, parent = null } = {}) {
  if (!parent && open?.at === at) { open.close(); return null; }
  if (!parent) open?.close();
  const node = document.createElement('div');
  node.className = 'menu' + (wide ? ' wide' : ''); node.setAttribute('role', 'menu'); node.tabIndex = -1; if (label) node.setAttribute('aria-label', label);
  const me = { at, node, sub: null, parent, stop: null, back: null };

  const look = () => {
    const made = (me.back ?? make)(), { head = null, items = [], foot = null } = Array.isArray(made) ? { items: made } : made;
    draw(node, html`${head && html`<div class="menu-head">${head}</div><hr class="menu-line">`}${items.filter(Boolean).map(item => item === '-' ? html`<hr class="menu-line">` : line(item))}${foot && html`<p class="menu-foot">${foot}</p>`}`);
  };
  const line = item => html`<button type="button" class="menu-item ${item.main && 'main'} ${item.danger && 'danger'}" role=${item.tick === undefined ? 'menuitem' : 'menuitemradio'} aria-checked=${item.tick ?? null}
      aria-disabled=${item.off ? 'true' : null} aria-haspopup=${item.more ? 'menu' : null} data-tip=${item.off || null} tabindex="-1" onclick=${e => pick(item, e.currentTarget)} onpointerenter=${e => over(item, e)}>
    ${item.tick !== undefined && html`<span class="menu-tick">${sign('tick')}</span>`}<span class="menu-text">${item.main ? html`<b>${item.text}</b>` : item.text}${item.note && html`<small>${item.note}</small>`}</span>
    ${item.figure && html`<span class="menu-figure">${item.figure}</span>`}${item.hint && html`<span class="menu-hint">${item.hint}</span>`}${item.more && html`<span class="menu-more">${sign('right')}</span>`}</button>`;

  const pick = (item, row) => {
    if (item.off) return;
    if (item.back) { me.back = null; look(); first(); return; }
    if (item.more) { into(item, row, true); return; }
    top().close(); item.do?.();
  };
  // the next level opens beside its line; on a phone it takes the place of the menu, with a way back
  const into = (item, row, focus) => {
    if (small.matches) { me.back = () => [{ text: 'Back', back: true }, '-', ...item.more()]; look(); first(); return; }
    if (me.sub?.at === row) { if (focus) me.sub.first(); return; }
    me.sub?.close(); me.sub = menu(row, item.more, { side: 'beside', parent: me, topics });
    if (focus) me.sub.first();
  };
  let waits = 0;
  const over = (item, e) => {
    if (e.pointerType !== 'mouse' || small.matches) return;
    clearTimeout(waits); const row = e.currentTarget;
    waits = setTimeout(() => { if (item.more && !item.off) into(item, row, false); else if (me.sub) { me.sub.close(); me.sub = null; } }, 130);
  };

  const rows = () => [...node.querySelectorAll('.menu-item')], first = () => (node.querySelector('.menu-item[aria-checked="true"]') ?? node.querySelector('.menu-item.main') ?? rows()[0])?.focus({ preventScroll: true });
  const top = () => { let m = me; while (m.parent) m = m.parent; return m; };
  let typed = '', forget = 0;
  node.addEventListener('keydown', e => {
    const list = rows(), i = list.indexOf(document.activeElement), to = n => { e.preventDefault(); list[(n + list.length) % list.length]?.focus(); };
    e.stopPropagation();
    if (e.key === 'ArrowDown') to(i + 1); else if (e.key === 'ArrowUp') to(i < 0 ? -1 : i - 1); else if (e.key === 'Home') to(0); else if (e.key === 'End') to(-1);
    else if (e.key === 'ArrowRight') { if (list[i]?.getAttribute('aria-haspopup')) { e.preventDefault(); list[i].click(); } }
    else if (e.key === 'Escape' || (e.key === 'ArrowLeft' && parent)) { e.preventDefault(); parent ? (me.close(), at.focus()) : me.close(); }
    else if (e.key === 'Tab') top().close();
    else if (e.key.length === 1 && e.key !== ' ' && !e.ctrlKey && !e.metaKey && !e.altKey) {
      clearTimeout(forget); typed += e.key.toLowerCase(); forget = setTimeout(() => { typed = ''; }, 700);
      list.find(b => b.textContent.trim().toLowerCase().startsWith(typed))?.focus();
    }
  });

  me.first = first;
  me.close = () => {
    me.sub?.close(); me.stop?.(); clearTimeout(waits);
    const inside = node.contains(document.activeElement);
    node.remove(); at.setAttribute('aria-expanded', 'false');
    if (parent) { if (parent.sub === me) parent.sub = null; } else { if (open === me) open = null; removeEventListener('pointerdown', outside, true); removeEventListener('blur', me.close); removeEventListener('resize', me.close); if (inside) at.focus({ preventScroll: true }); }
  };
  const outside = e => { if (!e.target.closest?.('.menu')) { if (at.contains(e.target)) e.preventDefault(); else me.close(); } };

  look(); lift(node); at.setAttribute('aria-expanded', 'true');
  if (small.matches) node.classList.add('from-below'); else put(node, at, { side: side ?? 'below', align });
  if (!parent) { open = me; addEventListener('pointerdown', outside, true); addEventListener('blur', me.close); addEventListener('resize', me.close); first(); }
  if (topics.length) me.stop = watch(topics, () => { if (!me.back) look(); });
  return me;
}

// ---------------------------------------------------------------- sheets
// sheet({ title, say, view, keys, topics, size }): view: s => html`...`, drawn again when one of its topics changes or s.redraw() is called.
// keys: [{ text, main, danger, off, busy, value, do: s => ... }] or a function; a key without "do" closes the sheet with its value. side: a small text beside the keys.
// Gives back the sheet: await s.done is the value it was closed with, null for the cross, Escape and a click beside it.
export function sheet({ title, say, view, keys = [], topics = [], size = '', side, firm = false, label }) {
  const node = document.createElement('dialog');
  node.className = 'sheet ' + size;
  let end; const s = { node, firm, done: new Promise(f => { end = f; }) };
  const id = 'sheet-' + Math.random().toString(36).slice(2, 8), of = v => typeof v === 'function' ? v(s) : v;
  const look = () => draw(node, html`
    <header class="sheet-head"><h2 id=${id}>${of(title)}</h2>${say && html`<p>${of(say)}</p>`}<button type="button" class="sheet-x" aria-label="Close" onclick=${() => s.close(null)}>${sign('close')}</button></header>
    <div class="sheet-body">${view && view(s)}</div>
    ${keys && html`<footer class="sheet-foot"><div class="keys">${of(keys).filter(Boolean).map(k => html`<button type="button" class="key ${k.main && 'main'} ${k.danger && 'danger'} ${k.busy && 'is-busy'}" disabled=${!!k.off} onclick=${() => k.do ? k.do(s) : s.close(k.value ?? null)}>${k.text}</button>`)}</div>${side && html`<div class="sheet-side">${of(side)}</div>`}</footer>`}`);
  s.redraw = () => soon(look);
  let stop = () => {};
  s.close = value => { if (!sheets.includes(s)) return; stop(); node.close(); sheets.splice(sheets.indexOf(s), 1); bringNotices(); draw(node, null); node.remove(); end(value); };
  node.setAttribute('aria-labelledby', id); if (label) node.setAttribute('aria-label', label);
  node.addEventListener('cancel', e => { e.preventDefault(); if (e.target === node) s.close(null); });
  let pressed = null;                            // a drag that began inside and ends outside is not a click beside the sheet
  node.addEventListener('pointerdown', e => { pressed = e.target; });
  node.addEventListener('click', e => { if (e.target === node && pressed === node && !firm) s.close(null); });
  closeMenu(); hideTip(); look();
  document.body.append(node); node.showModal(); sheets.push(s); bringNotices();
  (node.querySelector('[autofocus]') ?? node.querySelector('.sheet-body :is(.field, input:checked)') ?? node.querySelector('.key.main:enabled') ?? node.querySelector('.sheet-foot .key'))?.focus({ preventScroll: true });
  if (topics.length) stop = watch(topics, look);
  return s;
}

// one question before something is lost: await ask({ title, text, keys: [{ text, main, danger, value }] }) -> the value of the key, null when closed
export const ask = ({ title, text, view, keys, size = 'small', side }) => sheet({ title, size, keys, side, view: view ?? (() => [text].flat().filter(Boolean).map(t => typeof t === 'string' ? html`<p>${t}</p>` : t)) }).done;

export const anySheet = () => sheets.length > 0;
// somewhere else now ("back", a note, the tray of Windows): what lay over the place before goes with it. A firm one has to be answered
export const closeSheets = () => { for (const s of [...sheets].reverse()) if (!s.firm) s.close(null); };

// ---------------------------------------------------------------- notices
// notice('BFuzed7.33 is downloaded.', { key: 'Load', do: load }); { bad: true } stays until it is closed; id: a newer one with the same id takes its place
let notices = [], count = 0;
// more: () => html`...`: words behind the text that may change while it stands there
export function notice(text, { key, do: act, bad = false, id = 'n' + ++count, seconds, more } = {}) {
  const old = notices.find(n => n.id === id); if (old) clearTimeout(old.timer);
  const n = { id, text, key, act, bad, more }, last = seconds ?? (bad ? 0 : key ? 10 : 5);
  notices = [...notices.filter(o => o.id !== id), n].slice(-3);
  n.wait = () => { clearTimeout(n.timer); if (last) n.timer = setTimeout(() => drop(n), last * 1000); };
  n.wait(); drawNotices();
  return () => drop(n);
}
// what the server says when it could not do something. When it was a fault of its own, the notice has the way to that error, too
let aboutError = null;
export function sorry(e) {
  const error = e?.body?.fault; notice(e?.message ?? String(e), { bad: true, id: 'sorry', more: error && (() => aboutError?.(error)) });
  if (error && !aboutError) import('./reports.js').then(m => { aboutError = m.errorWords; watch(['errors', 'reports'], drawNotices); drawNotices(); }).catch(() => {});
}
export const takeBack = id => { const n = notices.find(n => n.id === id); if (n) drop(n); };      // what it said is over
function drop(n) { clearTimeout(n.timer); notices = notices.filter(o => o !== n); drawNotices(); }
const shelf = document.getElementById('notices');
const drawNotices = () => draw(shelf, each(notices, n => n.id, n => html`<div class="notice ${n.bad && 'is-bad'}" onpointerenter=${() => clearTimeout(n.timer)} onpointerleave=${() => n.wait()}><p>${n.text}${n.more && html` ${n.more()}`}</p>
  ${n.key && html`<button type="button" class="link" onclick=${() => { drop(n); n.act?.(); }}>${n.key}</button>`}<button type="button" class="notice-x" aria-label="Close" onclick=${() => drop(n)}>${sign('close')}</button></div>`));
const bringNotices = () => { if (shelf.parentNode !== host()) host().append(shelf); };

// ---------------------------------------------------------------- tips and help
// data-tip="..." on anything: one line for the pointer and the keyboard. Never the only place where something is said.
let tip = null, comes = 0, pressed = null;       // pressed: this key has been used; its words come again when the pointer has left it
const follows = new MutationObserver(() => { const text = tip?.at.dataset.tip; if (text) tip.textContent = text; else hideTip(); });
export function hideTip() { clearTimeout(comes); follows.disconnect(); tip?.remove(); tip = null; }
function showTip(at) {
  hideTip(); const text = at.dataset.tip; if (!text || !at.isConnected) return;
  tip = document.createElement('div'); tip.className = 'tip'; tip.setAttribute('role', 'tooltip'); tip.textContent = text; tip.at = at; follows.observe(at, { attributeFilter: ['data-tip'] });
  lift(tip); put(tip, at, { align: 'middle', gap: 8 });
}
addEventListener('pointerover', e => { const at = e.pointerType === 'mouse' && e.target.closest?.('[data-tip]'); if (tip && tip.at !== at && !e.target.closest?.('.tip')) hideTip(); if (at && at !== pressed && tip?.at !== at) { clearTimeout(comes); comes = setTimeout(showTip, tip ? 60 : 420, at); } });
addEventListener('pointerout', e => { const at = e.target.closest?.('[data-tip]'); if (!at || at.contains(e.relatedTarget)) return; pressed = null; if (!e.relatedTarget?.closest?.('.tip')) hideTip(); });
addEventListener('focusin', e => { const at = e.target.closest?.('[data-tip]'); if (at && at.matches(':focus-visible')) { clearTimeout(comes); comes = setTimeout(showTip, 420, at); } else hideTip(); });
addEventListener('pointerdown', e => { pressed = e.target.closest?.('[data-tip]') ?? null; hideTip(); }, { capture: true, passive: true });
addEventListener('keydown', hideTip, { capture: true, passive: true });
addEventListener('scroll', () => { if (tip) hideTip(); }, { capture: true, passive: true });

// the words behind a question mark: ${help({ title, text: ['...'], option: '--top-p', docs: 'top-p' })}. docs: the thing in the documentation (places/docs/help.js); its heading is one press away
let shown = null;
export const help = words => html`<button type="button" class="help-key" aria-label=${'What is ' + words.title + '?'} aria-expanded="false" onclick=${e => showHelp(e.currentTarget, words)}>?</button>`;
async function showHelp(at, { title, text, option, docs }) {
  const same = shown?.at === at; shown?.close(); if (same) return;
  const node = document.createElement('div');
  node.className = 'help'; node.setAttribute('role', 'note'); node.tabIndex = -1;
  const look = more => draw(node, html`<b>${title}</b>${[text].flat().filter(Boolean).map(t => html`<p>${t}</p>`)}${option && html`<code>${option}</code>`}${more && html`<p><a class="link" href=${more} onclick=${() => close()}>More in the documentation</a></p>`}`);
  look(null);
  const outside = e => { if (!node.contains(e.target) && !at.contains(e.target)) close(); }, keys = e => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close(); at.focus(); } };
  const close = () => { node.remove(); at.setAttribute('aria-expanded', 'false'); shown = null; removeEventListener('pointerdown', outside, true); removeEventListener('keydown', keys, true); removeEventListener('scroll', away, true); };
  const top = at.getBoundingClientRect().top, away = () => { if (Math.abs(at.getBoundingClientRect().top - top) > 6) close(); };      // the page has moved away below it
  lift(node); put(node, at, { align: 'middle', gap: 9 }); at.setAttribute('aria-expanded', 'true'); shown = { at, close };
  addEventListener('pointerdown', outside, true); addEventListener('keydown', keys, true); addEventListener('scroll', away, { capture: true, passive: true });
  if (docs) try { const more = await (await import('../places/docs/help.js')).docsOf(docs); if (more && shown?.at === at) { look(more); put(node, at, { align: 'middle', gap: 9 }); } } catch { /* without the documents the words above are all there is */ }
}
