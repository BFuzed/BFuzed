// The keys that work everywhere: onKey('ctrl k', open). In a field only those with ctrl or alt, and none while a sheet is open (a sheet has its own).

const keys = new Map();
export const onKey = (combo, f, { sheets = false } = {}) => keys.set(combo, { f, sheets });

addEventListener('keydown', e => {
  if (e.defaultPrevented || e.isComposing) return;
  const combo = [(e.ctrlKey || e.metaKey) && 'ctrl', e.altKey && 'alt', e.shiftKey && 'shift', /^Digit\d$/.test(e.code) ? e.code[5] : e.key.toLowerCase()].filter(Boolean).join(' '), key = keys.get(combo);
  if (!key || (!key.sheets && document.querySelector('dialog[open]'))) return;
  if (!e.ctrlKey && !e.metaKey && !e.altKey && e.target.closest?.('input, textarea, select, [contenteditable]')) return;
  e.preventDefault(); key.f(e);
});
