// What a document of docs/ is made of, as plain data: no markup is ever made of a text, whoever draws it puts the texts into nodes.
//   blocks(text) -> [{ kind: 'heading', level, id, text } | { kind: 'text', text } | { kind: 'list', start (null: with dots), items: [text] } | { kind: 'table', head: [text], rows: [[text]] } | { kind: 'code', language, text }]
//   pieces(text) -> ['plain', { code: '...' }, { strong: [pieces] }, { link: [pieces], to: 'models.md#ple' | '#ple' | 'https://...' }]
// The documents use nothing else. Whatever does not fit stays readable as plain text.

export const idOf = text => plain(text).toLowerCase().replace(/[^\p{L}\p{N}\s_-]/gu, '').trim().replace(/\s/g, '-');
export const plain = text => pieces(text).map(function flat(p) { return typeof p === 'string' ? p : p.code ?? (p.strong ?? p.link).map(flat).join(''); }).join('');

export function pieces(text) {
  const out = [], rx = /`([^`]+)`|\*\*((?:`[^`]*`|[^*])+)\*\*|\[((?:`[^`]*`|[^\]])+)\]\(([^)\s]+)\)/g;
  let at = 0;
  for (const m of text.matchAll(rx)) {
    if (m.index > at) out.push(text.slice(at, m.index));
    out.push(m[1] !== undefined ? { code: m[1] } : m[2] !== undefined ? { strong: pieces(m[2]) } : { link: pieces(m[3]), to: m[4] });
    at = m.index + m[0].length;
  }
  if (at < text.length) out.push(text.slice(at));
  return out;
}

const cells = line => {
  const out = [''];
  let code = false;
  for (let i = 0, s = line.trim().replace(/^\||\|$/g, ''); i < s.length; i++) {
    if (s[i] === '`') code = !code;
    if (s[i] === '\\' && s[i + 1] === '|') { out[out.length - 1] += '|'; i++; }
    else if (s[i] === '|' && !code) out.push('');
    else out[out.length - 1] += s[i];
  }
  return out.map(c => c.trim());
};

export function blocks(text) {
  const lines = text.replace(/\r\n/g, '\n').split('\n'), out = [];
  for (let i = 0; i < lines.length;) {
    const l = lines[i];
    let m;
    if (!l.trim()) i++;
    else if ((m = /^```(\S*)$/.exec(l))) {
      const from = ++i;
      while (i < lines.length && lines[i] !== '```') i++;
      out.push({ kind: 'code', language: m[1], text: lines.slice(from, i++).join('\n') });
    } else if ((m = /^(#{1,4}) (.+)$/.exec(l))) { out.push({ kind: 'heading', level: m[1].length, id: idOf(m[2]), text: m[2] }); i++; }
    else if (l.startsWith('|') && /^\|[\s:|-]+\|$/.test(lines[i + 1] ?? '')) {
      const head = cells(l), rows = [];
      for (i += 2; lines[i]?.startsWith('|'); i++) rows.push(cells(lines[i]));
      out.push({ kind: 'table', head, rows });
    } else if ((m = /^(?:-|(\d+)\.) (.*)$/.exec(l))) {
      const start = m[1] ? +m[1] : null, items = [];
      for (let k; i < lines.length && (k = /^(-|\d+\.) (.*)$/.exec(lines[i])) && (k[1] === '-') === (start === null); i++) items.push(k[2]);
      out.push({ kind: 'list', start, items });
    } else {
      const from = i;
      while (i < lines.length && lines[i].trim() && (i === from || !/^(```|#{1,4} |\||- |\d+\. )/.test(lines[i]))) i++;
      out.push({ kind: 'text', text: lines.slice(from, i).join(' ') });
    }
  }
  return out;
}
