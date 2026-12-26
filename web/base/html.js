// Templates: HTML with holes.
//
//   draw(node, html`<p class="say">${text}</p>`)      puts it there; drawn again, only the holes whose value has changed are written
//
// So a place is one function from what is known to what is seen, and a figure that changes costs one write into the page.
// What stands in a hole is always text: names, files and messages from outside can never become markup.
//
// A hole can hold
//   between tags      text, a number, another html`...`, a list of them, a node; null, undefined, false, true and '' are nothing
//                     each(items, item => id, item => html`...`): a list whose rows keep their nodes (and the focus in them) while their id stays
//   as a value        class="run ${name}", hidden=${yes}, value=${text}, style="--done:${part}". false, null, undefined take an attribute away;
//                     aria-... writes "true" and "false"
//   as a handler      onclick=${event => ...} (every event: onpointerdown, oninput ...)
//   inside a tag      <canvas ${use(part, data)}>: a living part, see below
//
// A living part is a function that gets its node once and gives back how to draw it: node => ({ draw(data), gone() }), or only node => data => {...}.

const MARK = /\{\{(\d+)\}\}/, MARKS = /\{\{(\d+)\}\}/g;

class View { constructor(strings, values, vector) { this.strings = strings; this.values = values; this.vector = vector; } }
class Each { constructor(items, id, view) { this.items = items; this.id = id; this.view = view; } }
class Use { constructor(part, data) { this.part = part; this.data = data; } }
class Drawing { constructor(text) { this.text = text; } }

export const html = (strings, ...values) => new View(strings, values, false);
export const svg = (strings, ...values) => new View(strings, values, true);       // for pieces inside an <svg>
export const each = (items, id, view) => new Each(items ?? [], id, view);
export const use = (part, data) => new Use(part, data);
export const drawing = text => new Drawing(text);                                 // markup of our own as text (a sign, the symbol): never anything from outside

export function draw(node, view) {
  if (!node.hole) { const end = document.createComment(''); node.replaceChildren(end); node.hole = new Between(end); }
  node.hole.set(view);
}
export const isView = v => v instanceof View;

// ---- a template is read once: which node of it has which holes
const plans = new Map();

function planOf(view) {
  let plan = plans.get(view.strings);
  if (!plan) plans.set(view.strings, plan = read(view.strings, view.vector));
  return plan;
}

function read(strings, vector) {
  let text = '', where = 'text', quote = '';
  strings.forEach((s, i) => {
    if (i === 0) s = s.replace(/^\s*\n\s*/, '');                    // the line breaks of the source at both ends are not part of the text; a space is
    if (i === strings.length - 1) s = s.replace(/\s*\n\s*$/, '');
    for (let k = 0; k < s.length; k++) {
      const c = s[k];
      if (where === 'text') { if (s.startsWith('<!--', k)) where = 'comment'; else if (c === '<' && /[a-z/]/i.test(s[k + 1] ?? '')) where = 'tag'; }
      else if (where === 'comment') { if (s.startsWith('-->', k)) where = 'text'; }
      else if (where === 'tag') { if (c === '>') where = 'text'; else if ((c === '"' || c === "'") && s[k - 1] === '=') { where = 'value'; quote = c; } }
      else if (c === quote) where = 'tag';
    }
    text += s;
    if (i === strings.length - 1) return;
    const mark = `{{${i}}}`;
    if (where === 'text') text += `<!--${mark}-->`;
    else if (where === 'value') text += mark;
    else if (where === 'tag') text += /=$/.test(s) ? `"${mark}"` : ` hole-${i}=""`;
  });

  const template = document.createElement('template');
  template.innerHTML = vector ? `<svg>${text}</svg>` : text;
  if (vector) template.content.replaceChildren(...template.content.firstChild.childNodes);
  const content = template.content, whole = content.childNodes.length === 1 && content.firstChild.nodeType === 1;
  if (!whole) { content.prepend(document.createComment('')); content.append(document.createComment('')); }

  const holes = [], walk = document.createTreeWalker(content, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_COMMENT);
  let found = 0;
  for (let n = 0, node = walk.nextNode(); node; node = walk.nextNode(), n++) {
    if (node.nodeType === 8) { const m = MARK.exec(node.data); if (m) { node.data = ''; holes.push({ n, kind: 'between', i: +m[1] }); found++; } continue; }
    for (const { name, value } of [...node.attributes]) {
      if (name.startsWith('hole-')) { holes.push({ n, kind: 'use', i: +name.slice(5) }); node.removeAttribute(name); found++; continue; }
      if (!MARK.test(value)) continue;
      const pieces = value.split(MARKS).map((p, k) => k % 2 ? +p : p), alone = pieces.length === 3 && !pieces[0] && !pieces[2];
      found += (pieces.length - 1) / 2; node.removeAttribute(name);
      holes.push(name.startsWith('on') ? { n, kind: 'event', name: name.slice(2), i: pieces[1] } : alone ? { n, kind: 'value', name, i: pieces[1] } : { n, kind: 'values', name, pieces });
    }
  }
  // a hole in a comment, a <textarea> or a <style> would be lost without a word
  if (found !== strings.length - 1) throw new Error('A hole stands where none can be: ' + strings.join('${ }').trim().slice(0, 200));
  return { content, whole, holes };
}

// ---- one copy of a template in the page
class Copy {
  constructor(view) {
    const plan = planOf(view), copy = document.importNode(plan.content, true);
    this.strings = view.strings; this.first = copy.firstChild; this.last = copy.lastChild; this.holes = [];
    if (plan.holes.length) {
      const walk = document.createTreeWalker(copy, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_COMMENT);
      let n = 0, node = walk.nextNode();
      for (const h of plan.holes) { while (n < h.n) { node = walk.nextNode(); n++; } this.holes.push([new KINDS[h.kind](node, h.name, h.pieces), h]); }
      // the value of a <select> can only be chosen when its options are there
      this.holes.sort((a, b) => (a[0].late ? 1 : 0) - (b[0].late ? 1 : 0));
    }
    this.fragment = copy;
    this.set(view);
  }
  fits(v) { return v instanceof View && v.strings === this.strings; }
  // the very same view again: nothing in it can have changed. So a long list may keep the html`...` of its rows and costs nothing
  set(view) { if (view === this.view) return; this.view = view; for (const [hole, h] of this.holes) hole.set(h.pieces ? view.values : view.values[h.i]); }
  gone() { for (const [hole] of this.holes) hole.gone?.(); }
}

// a text, a node or a drawing of ours as one of several in a list
class Plain {
  constructor(v) {
    if (v instanceof Drawing) {
      const t = document.createElement('template'); t.innerHTML = v.text;
      this.text = v.text; this.first = document.createComment(''); this.last = document.createComment(''); this.fragment = t.content; t.content.prepend(this.first); t.content.append(this.last);
    } else { this.node = v instanceof Node ? v : null; this.first = this.last = this.fragment = this.node ?? document.createTextNode(v); }
  }
  fits(v) { return v instanceof Drawing ? this.text === v.text : v instanceof Node ? this.node === v : !this.node && this.text === undefined && !(v instanceof View); }
  set(v) { if (!this.node && this.text === undefined && this.first.data !== String(v)) this.first.data = v; }
}

const empty = v => v === null || v === undefined || v === false || v === true || v === '';

// ---- the kinds of holes
class Between {
  constructor(end) { this.end = end; this.rows = new Map(); }
  set(v) {
    if (v === this.was && (typeof v !== 'object' || v === null)) return;          // the same text as before
    this.was = v;
    const rows = new Map(), put = (id, v) => { if (!empty(v)) rows.set(rows.has(id) ? id + '\u0000' + rows.size : id, v); };
    if (v instanceof Each) v.items.forEach((item, i) => put('=' + v.id(item, i), v.view(item, i)));
    else if (Array.isArray(v)) v.forEach((v, i) => put(i, v));
    else put(0, v);

    const now = new Map();
    for (const [id, v] of rows) { const old = this.rows.get(id); if (old?.fits(v)) { now.set(id, old); this.rows.delete(id); } }
    for (const old of this.rows.values()) this.take(old);
    let at = this.end;
    for (const row of now.values()) if (row.first.compareDocumentPosition(at) & Node.DOCUMENT_POSITION_FOLLOWING) at = row.first;      // the first of those that stay
    this.rows = new Map();
    for (const [id, v] of rows) {
      let row = now.get(id);
      if (!row) { row = v instanceof View ? new Copy(v) : new Plain(v); at.before(row.fragment); }
      else { row.set(v); if (row.first === at) at = row.last.nextSibling; else move(row, at); }
      row.fragment = null;
      this.rows.set(id, row);
    }
  }
  take(row) { row.gone?.(); for (let node = row.first, next; node; node = next) { next = node === row.last ? null : node.nextSibling; node.remove(); } }
  gone() { for (const row of this.rows.values()) row.gone?.(); }
}
function move(row, at) {
  const parent = at.parentNode, how = parent.moveBefore ? 'moveBefore' : 'insertBefore';       // moveBefore keeps the focus and what is typed
  for (let node = row.first, next; node; node = next) { next = node === row.last ? null : node.nextSibling; parent[how](node, at); }
}

const PROPERTIES = new Set(['value', 'checked', 'indeterminate', 'selected', 'open']);
function write(node, name, v) {
  if (PROPERTIES.has(name) && name in node && !(name === 'open' && node.localName === 'dialog')) { v = name === 'value' ? v ?? '' : !!v; if (node[name] !== v) node[name] = v; return; }
  if (typeof v === 'boolean' && name.startsWith('aria-')) v = String(v);
  if (v === null || v === undefined || v === false) node.removeAttribute(name); else node.setAttribute(name, v === true ? '' : v);
}
class Value {
  constructor(node, name) { this.node = node; this.name = name; this.late = name === 'value' && node.localName === 'select'; }
  set(v) { if (v !== this.was || (this.late && this.node.value !== String(v ?? ''))) { this.was = v; write(this.node, this.name, v); } }
}
class Values {
  constructor(node, name, pieces) { this.node = node; this.name = name; this.pieces = pieces; }
  set(values) {
    let text = '';
    this.pieces.forEach((p, k) => { if (k % 2 === 0) text += p; else if (!empty(values[p])) text += values[p]; });
    if (this.name === 'class') text = text.trim().replace(/\s+/g, ' ');
    if (text !== this.was) { this.was = text; this.node.setAttribute(this.name, text); }
  }
}
class Event_ {
  constructor(node, name) { this.node = node; node.addEventListener(name, this); }
  set(f) { this.f = f; }
  handleEvent(e) { if (this.f) this.f.call(this.node, e); }
}
class Living {
  constructor(node) { this.node = node; }
  set(v) {
    if (this.part !== v?.part) { if (this.part && String(this.part) === String(v?.part)) console.error('use(): a living part has to be a function of the file, not one that is made anew with every drawing: ' + String(v.part).slice(0, 80)); this.gone(); this.part = v?.part; const made = v?.part(this.node); this.made = typeof made === 'function' ? { draw: made } : made; }
    if (v) this.made?.draw?.(v.data);
  }
  gone() { this.made?.gone?.(); this.made = this.part = undefined; }
}
const KINDS = { between: Between, value: Value, values: Values, event: Event_, use: Living };
