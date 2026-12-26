// Every thing has an address: #models/qwen4-35b, #settings/context-length, #activity/errors/<file>. Notes, the tray, notifications and the browser's "back" lead there.

const plain = t => { try { return decodeURIComponent(t); } catch { return t; } };

export function here() {
  const [path, query = ''] = location.hash.slice(1).split('?');
  const [place, ...rest] = path.split('/').map(plain);
  return { place, rest, query: Object.fromEntries(new URLSearchParams(query)) };
}
// address('activity', 'requests', { client: 'Open WebUI' }) -> #activity/requests?client=Open+WebUI
export function address(...parts) {
  const query = typeof parts.at(-1) === 'object' ? parts.pop() : null, set = query && Object.entries(query).filter(([, v]) => v !== null && v !== undefined && v !== '');
  return '#' + parts.map(encodeURIComponent).join('/') + (set?.length ? '?' + new URLSearchParams(set) : '');
}
export const go = (...parts) => { location.hash = address(...parts); };
// the same place with another detail, without a step for "back" (a filter, a search)
export const stay = (...parts) => { history.replaceState(null, '', address(...parts)); dispatchEvent(new HashChangeEvent('hashchange')); };

// leads the eye to one row: in the middle of the page, marked for a moment, with the focus in its first field
export function seek(node) {
  if (!node) return false;
  node.scrollIntoView({ block: 'center' });
  node.classList.remove('is-sought'); void node.offsetWidth; node.classList.add('is-sought');
  node.addEventListener('animationend', () => node.classList.remove('is-sought'), { once: true });
  const inside = node.matches('a, button, input, select, textarea, [tabindex]') ? node : node.querySelector('input:not([disabled]), select, textarea, button:not(.pin, .help-key), a, [tabindex]');
  inside?.focus({ preventScroll: true });
  return true;
}
