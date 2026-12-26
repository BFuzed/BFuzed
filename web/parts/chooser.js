// Changing the model: left what is downloaded and complete, right how it will be loaded, below the one key and what it means now.
import { html, each } from '../base/html.js';
import { store, watch } from '../base/store.js';
import { levels, state, speedOf } from '../base/known.js';
import { size, memory, tokens, tokensAbout, about, count, speed } from '../base/format.js';
import { address } from '../base/address.js';
import { sheet } from './overlay.js';
import { link } from './key.js';
import { fuse } from './sign.js';
import { pick } from './field.js';
import { act } from './act.js';

const W = {
  title: 'Change model', load: 'Load a model', with: 'Load it with', preset: 'Preset', context: 'Context length', auto: a => 'Auto' + (a?.value ? ': ' + tokensAbout(a.value) : a?.text ? ': ' + a.text : ''), none_of: 'Auto', more: 'More load settings', all: 'All models', key: l => 'Load ' + l, loaded: 'Loaded', again: 'Load again', first: l => `Unloads ${l} first.`, running: n => `${count(n, 'request is', 'requests are')} running: you are asked what happens to ${n === 1 ? 'it' : 'them'}.`,
  paused: 'It is loaded when BFuzed resumes.', about: s => 'about ' + about(s), missing: { ple: 'PLE missing', drafter: 'draft model missing', tokenizer: 'tokenizer missing' }, show: 'Show', none: 'No model is downloaded yet.', get: 'Download a model', here: 'levels',
};
const CONTEXTS = [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];

// "24.0 GB VRAM + 3.9 GB RAM"
export function place(fit) {
  if (!fit) return '';
  const card = (fit.card ?? 0) + (fit.second ?? 0);
  return [card > 0 && memory(card) + ' VRAM', fit.ram > 2e8 && memory(fit.ram) + ' RAM', fit.drive > 2e8 && size(fit.drive) + ' from disk'].filter(Boolean).join(' + ');
}

let open = null;
export function chooser(wanted) {
  if (open) return;
  const e = store.engine, mine = { id: wanted ?? null, preset: undefined, context: undefined };
  let settings = null, stop = null;
  // the settings of the model that is looked at: each model has its own
  const follow = family => { const topic = family === e?.model?.family ? 'settings' : 'settings:' + family; if (settings === topic) return; stop?.(); settings = topic; stop = watch([topic], () => open?.redraw()); };

  open = sheet({
    title: e?.loaded ? W.title : W.load, size: 'wide chooser', topics: ['library', 'catalog', 'engine', 'work', 'settings', 'glance'], keys: null,
    view: s => {
      const now = store.engine, last = store.glance?.models ?? {}, all = levels(), here = all.filter(l => l.level.state === 'ready'), half = all.filter(l => l.level.state === 'part_missing'), used = l => last[l.id]?.last ?? l.level.used ?? 0, best = l => +(l.model.recommended?.level === l.name);
      if (!here.length && !half.length) return html`<div class="empty"><i class="wire"></i><p>${W.none}</p>${link(W.get, '#models')}</div>`;
      mine.id ??= (here.filter(l => !(now?.loaded && now.model?.id === l.id)).sort((a, b) => used(b) - used(a) || best(b) - best(a))[0] ?? here[0])?.id ?? null;    // the one used before this one, else a recommended one
      const chosen = here.find(l => l.id === mine.id), families = [...new Set(here.sort((a, b) => used(b) - used(a)).map(l => l.family))], isLoaded = now?.loaded && now.model?.id === mine.id;
      if (chosen) follow(chosen.family);
      const set = store[settings], context = set?.items?.['max-seq'], own = Object.entries(set?.presets ?? {}).sort((a, b) => (a[1].order ?? 99) - (b[1].order ?? 99)).map(([name]) => name).filter(name => name !== W.none_of), names = own.length ? [W.none_of, ...own] : [], preset = mine.preset ?? set?.preset ?? W.none_of, length = mine.context === undefined ? context?.value ?? null : mine.context, other = mine.context !== undefined && mine.context !== (context?.value ?? null) || (mine.preset !== undefined && mine.preset !== set?.preset);
      const n = Object.keys(store.work?.running ?? {}).length, steps = [...new Set([...CONTEXTS.filter(c => c >= (context?.min ?? 0) && c <= (context?.max ?? Infinity)), ...(length ? [length] : [])])].sort((a, b) => a - b);
      const load = async () => { if (await act('v1/load', { model: mine.id, ...(mine.preset !== undefined && { preset: mine.preset }), ...(mine.context !== undefined && { set: { 'max-seq': mine.context } }), wait: false })) s.close(); };
      return html`<div class="chooser-cols"><div class="chooser-list">
          ${families.map(f => html`<fieldset><legend>${here.find(l => l.family === f).model.title}</legend>${each(here.filter(l => l.family === f).sort((a, b) => a.level.order - b.level.order), l => l.id, l => { const v = speedOf(l), on = now?.loaded && now.model?.id === l.id;
            return html`<label class="choice"><input type="radio" name="level" value=${l.id} checked=${l.id === mine.id} onchange=${() => { mine.id = l.id; mine.preset = mine.context = undefined; s.redraw(); }}><span class="only-read">${l.name}</span>${fuse(l.level.number, on ? 'on' : 'here')}<span class="choice-text">${place(l.level.fit)}${on && html` <b>${W.loaded.toLowerCase()}</b>`}</span><span class="choice-end">${v ? (v.measured ? '' : '~') + speed(v.value) + ' tokens/s' : ''}</span></label>`; })}</fieldset>`)}
          ${half.map(l => html`<p class="chooser-half">${fuse(l.level.number, 'bad')}<span>${l.model.title}</span><span>${(l.level.missing ?? []).map(m => W.missing[m] ?? m).join(', ')}</span>${link(W.show, address('models', l.family))}</p>`)}
          <p class="chooser-all">${link(W.all, '#models')} <span>${all.length} ${W.here}, ${count(here.length, 'downloaded', 'downloaded')}</span></p></div>
        <div class="chooser-how"><h3>${W.with}</h3>
          ${names.length > 0 && html`<div class="chooser-row"><span>${W.preset}</span>${pick(names.map(v => ({ value: v, text: v })), preset, v => { mine.preset = v; s.redraw(); }, { label: W.preset })}</div>`}
          ${context && html`<div class="chooser-row"><span>${W.context}<small>${context.note?.text ?? ''}</small></span>${pick([{ value: null, text: W.auto(context.auto) }, ...steps.map(v => ({ value: v, text: tokens(v) }))], length, v => { mine.context = v; s.redraw(); }, { label: W.context })}</div>`}
          ${chosen && link(W.more, address('settings', 'context'))}
          <div class="keys"><button type="button" class="key main" autofocus disabled=${!chosen || (isLoaded && !other)} onclick=${load}>${!chosen ? W.load : isLoaded ? other ? W.again : W.loaded : W.key(chosen.name)}</button>${chosen && last[mine.id]?.seconds && html`<span class="quiet-words">${W.about(last[mine.id].seconds)}</span>`}</div>
          <p class="quiet-words">${state() === 'paused' ? W.paused : [now?.loaded && !isLoaded && W.first(now.model.level), n && (!isLoaded || other) && W.running(n)].filter(Boolean).join(' ')}</p></div></div>`;
    },
  });
  const me = open; me.done.then(() => { stop?.(); if (open === me) open = null; });
  // a link inside leads away: the sheet goes
  addEventListener('hashchange', () => me.close(null), { once: true });
}
