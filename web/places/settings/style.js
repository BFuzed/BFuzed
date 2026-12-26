// Rows of one place are drawn in others, too: quick settings on the Dashboard, rows under API, the bar at the lower edge. Their sheet of styles comes along, before the first of them is painted.
const asked = new Map();
export const styled = path => { if (!asked.has(path)) asked.set(path, new Promise(done => { const link = document.createElement('link'); link.rel = 'stylesheet'; link.href = path; link.onload = link.onerror = done; document.head.append(link); })); return asked.get(path); };
await styled('web/places/settings/settings.css');
