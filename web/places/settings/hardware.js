// Hardware and benchmark: what is in this computer, found without measuring; a test of the ways between its parts on request; and three requests that say how fast the loaded model is now, beside an earlier run.
import { html } from '../../base/html.js';
import { store } from '../../base/store.js';
import { redraw } from '../../base/shell.js';
import { state, isUp, manages } from '../../base/known.js';
import { memory, size, speed, span, when, date, isToday, none, DASH } from '../../base/format.js';
import { key, copyKey } from '../../parts/key.js';
import { act } from '../../parts/act.js';
import { menu } from '../../parts/overlay.js';
import { thread } from '../../parts/bar.js';
import { sign } from '../../parts/sign.js';
import { follow, byOrder } from './data.js';
import { W } from './words.js';

const H = W.hardware, day = t => isToday(t) ? 'today' : date(t);
export const whole = ['hardware'];
let beside = null;                               // the run the newest one is compared with, when the person chose another than the last

const fact = (kind, name, words, end) => html`<tr><th scope="row">${kind}</th><td><b>${name}</b></td><td>${words}</td><td>${end}</td></tr>`;
const saying = (list, cls) => (list ?? []).map(p => html`<p class="setting-note settings-note ${cls}">${sign('info')}<span>${p.text}</span>${manages() && p.keys?.length > 0 && html`<span class="keys">${p.keys.map(k => key(k.text, () => follow(k), { small: true }))}</span>`}</p>`);

export function after() {
  const h = store.hardware; if (!h) return benchmark();
  const cards = Object.entries(h.cards ?? {}).sort(byOrder), disks = Object.entries(h.disks ?? {}).sort(byOrder), best = Object.entries(h.recommended ?? {}).sort(byOrder), t = h.testing;
  return html`${saying(h.changed, 'is-lock')}
    <table class="settings-facts"><tbody>
      ${cards.map(([, c]) => fact(H.gpu, c.name, [H.vram(memory(c.vram)), c.driver && H.driver(c.driver), c.pcie].filter(Boolean).join(', '), html`${c.text}${c.text && c.speed && html`<br>`}${c.speed && H.speed(size(c.speed.in), size(c.speed.out))}`))}
      ${h.ram && fact(H.ram, memory(h.ram.total), H.free(memory(h.ram.free)), '')}
      ${h.cpu && fact(H.cpu, H.cores(h.cpu.cores), h.cpu.name, '')}
      ${disks.map(([d, x]) => fact(H.disk, d, [x.holds, !none(x.free) && H.free(size(x.free))].filter(Boolean).join(', '), x.reads ? H.reads(size(x.reads), day(x.tested)) : H.notTested))}</tbody></table>
    ${h.others?.length > 0 && html`<p class="quiet-words">${H.others(h.others)}</p>`}
    ${saying(h.problems, 'is-lock')}
    ${manages() && html`<div class="settings-keys">${key(t ? H.testing(t.left) : H.test, () => act('v1/hardware/test', {}), { busy: !!t, done: t ? 1 - t.left / 15 : 0, off: ['working', 'loading', 'unloading'].includes(state()) && !t ? H.busy : null })}<p>${H.about}${h.tested ? `. ${H.last(when(h.tested))}` : ''}</p></div>`}
    ${best.length > 0 && html`<h2 class="settings-part">${H.recommended}</h2><p>${best.map(([f, m], n) => html`${n > 0 && ' '}${m.name}: <a class="link" href=${`#models/${f}`}><b>${m.level}</b></a>.`)}</p>`}
    ${benchmark()}`;
}

const more = (now, was) => { if (none(now) || none(was) || !was) return null; const p = Math.round((now / was - 1) * 100); return html`<small>${p > 0 ? '+' : p < 0 ? '−' : '±'}${Math.abs(p)} %</small>`; };
function benchmark() {
  const b = store.benchmark ?? { runs: {} }, run = b.running, list = Object.entries(b.runs ?? {}).sort((x, y) => y[1].at - x[1].at), now = list[0], old = run ? now : list.find(([id]) => id === beside && id !== now?.[0]) ?? list[1], shown = run ? { rows: run.rows ?? {} } : now?.[1], up = isUp(), name = store.engine?.model ? `${store.engine.model.name} ${store.engine.model.number}` : '';
  return html`<div class="settings-part-head"><h2 class="settings-part">${H.benchmark}</h2><p>${up ? H.now(name) : H.unloaded}</p>${manages() && (run ? html`<div class="keys"><span class="quiet-words">${H.running(run.left)}</span>${key(H.stop, () => act('v1/benchmark/cancel', {}), { small: true })}</div>` : up ? key(H.run, () => { beside = null; act('v1/benchmark', {}); }, { main: true }) : store.engine?.model && key(H.load, () => act('v1/load', { wait: false })))}</div>
    ${shown ? html`<table class="table settings-benchmark"><thead><tr>${H.columns.map((c, n) => html`<th scope="col" class=${n ? 'num' : null}>${c}</th>`)}</tr></thead><tbody>${Object.entries(H.rows).map(([id, title]) => {
      const r = shown.rows[id], o = old?.[1].rows[id], works = !!run && (run.step ?? 'chat') === id;
      return html`<tr class=${run && !r && !works && 'is-coming'}><td>${title}</td><td class="num">${r ? html`<b>${speed(r.prefill)}</b>${more(r.prefill, o?.prefill)}` : works ? thread(.5, 'is-prefill') : DASH}</td><td class="num">${r ? html`<b>${span(r.first)}</b>${more(r.first, o?.first)}` : DASH}</td><td class="num">${r ? html`<b>${speed(r.output)}</b>${more(r.output, o?.output)}` : DASH}</td></tr>`; })}</tbody></table>`
      : html`<p class="quiet-words">${H.none}</p>`}
    ${!run && now && html`<p class="settings-benchmark-foot">${now[1].loaded_seconds && `${H.loaded(span(now[1].loaded_seconds))} `}${now[1].disturbed && `${now[1].disturbed} `}${old ? html`${H.compared(when(old[1].at))}${old[1].disturbed ? `: ${old[1].disturbed}` : old[1].different?.length ? H.different(old[1].different) : H.same} ` : `${H.first} `}
      ${list.length > 2 && html`<button type="button" class="link" aria-haspopup="menu" aria-expanded="false" onclick=${e => menu(e.currentTarget, () => list.slice(1).map(([id, r]) => ({ text: when(r.at), note: r.different?.join(', ') || r.disturbed, hint: `${speed(r.rows.chat?.output)} tokens/s`, tick: id === old?.[0], do: () => { beside = id; redraw(); } })), { label: H.runs })}>${H.other}</button> `}</p>
      <div class="settings-keys">${copyKey(() => asText(name, now[1], old?.[1]), { text: H.copy })}</div>`}`;
}
const asText = (name, r, o) => [`${name}, ${when(r.at)}`, `${(store.hardware?.cards && Object.values(store.hardware.cards).filter(c => c.used).map(c => c.name).join(', ')) || ''}`, H.loaded(span(r.loaded_seconds)), ['', ...H.columns.slice(1)].map((c, n) => n ? c.padStart(22) : 'Request'.padEnd(12)).join(''), ...Object.entries(H.rows).map(([id, t]) => t.padEnd(12) + speed(r.rows[id]?.prefill).padStart(22) + span(r.rows[id]?.first).padStart(22) + speed(r.rows[id]?.output).padStart(22)), o ? `${H.compared(when(o.at))}${o.different?.length ? H.different(o.different) : '.'}` : ''].filter(Boolean).join('\n');
