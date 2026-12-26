// A QR code (ISO 18004) of a short text: bytes, error correction M, versions 1 to 10 (up to 213 bytes). qr('http://...') -> rows of booleans, true is dark.
// The calculations are those of Project Nayuki's QR Code generator library (MIT license, see THIRD_PARTY_LICENSES.md).
const ECC = [0, 10, 16, 26, 18, 24, 16, 18, 22, 22, 26], BLOCKS = [0, 1, 1, 1, 2, 2, 4, 4, 4, 5, 5];
const raw = v => { let n = (16 * v + 128) * v + 64; if (v > 1) { const a = Math.floor(v / 7) + 2; n -= (25 * a - 10) * a - 55; if (v > 6) n -= 36; } return n; };
const room = v => Math.floor(raw(v) / 8) - ECC[v] * BLOCKS[v];

const times = (x, y) => { let z = 0; for (let i = 7; i >= 0; i--) { z = (z << 1) ^ ((z >>> 7) * 0x11d); z ^= ((y >>> i) & 1) * x; } return z; };
function divisor(n) { const r = Array(n - 1).fill(0).concat(1); let root = 1; for (let i = 0; i < n; i++) { for (let j = 0; j < n; j++) { r[j] = times(r[j], root); if (j + 1 < n) r[j] ^= r[j + 1]; } root = times(root, 2); } return r; }
function remainder(data, by) { const r = by.map(() => 0); for (const b of data) { const f = b ^ r.shift(); r.push(0); by.forEach((c, i) => { r[i] ^= times(c, f); }); } return r; }

export function qr(text) {
  const bytes = [...new TextEncoder().encode(text)]; let v = 1; while (v <= 10 && bytes.length + (v > 9 ? 3 : 2) > room(v)) v++;
  if (v > 10) throw new Error('too long for a code');
  // the data: kind (bytes), length, bytes, end, filling
  const bits = []; const put = (x, n) => { for (let i = n - 1; i >= 0; i--) bits.push((x >>> i) & 1); };
  put(4, 4); put(bytes.length, v > 9 ? 16 : 8); for (const b of bytes) put(b, 8);
  const all = room(v) * 8; put(0, Math.min(4, all - bits.length)); while (bits.length % 8) bits.push(0); for (let pad = 0xec; bits.length < all; pad ^= 0xec ^ 0x11) put(pad, 8);
  const data = []; for (let i = 0; i < bits.length; i += 8) data.push(parseInt(bits.slice(i, i + 8).join(''), 2));
  // in blocks, each with its correction, one after the other
  const n = BLOCKS[v], ecc = ECC[v], total = Math.floor(raw(v) / 8), short = n - total % n, long = Math.floor(total / n), by = divisor(ecc), blocks = [];
  for (let i = 0, k = 0; i < n; i++) { const d = data.slice(k, k += long - ecc + (i < short ? 0 : 1)), e = remainder(d, by); if (i < short) d.push(null); blocks.push(d.concat(e)); }
  const words = []; for (let i = 0; i < blocks[0].length; i++) for (const b of blocks) if (b[i] !== null) words.push(b[i]);

  const size = 17 + 4 * v, dark = Array.from({ length: size }, () => Array(size).fill(false)), fixed = Array.from({ length: size }, () => Array(size).fill(false));
  const set = (x, y, on) => { if (x >= 0 && y >= 0 && x < size && y < size) { dark[y][x] = on; fixed[y][x] = true; } };
  for (let i = 0; i < size; i++) { set(6, i, i % 2 === 0); set(i, 6, i % 2 === 0); }
  for (const [cx, cy] of [[3, 3], [size - 4, 3], [3, size - 4]]) for (let dy = -4; dy <= 4; dy++) for (let dx = -4; dx <= 4; dx++) { const d = Math.max(Math.abs(dx), Math.abs(dy)); set(cx + dx, cy + dy, d !== 2 && d !== 4); }
  const at = []; if (v > 1) { const many = Math.floor(v / 7) + 2, step = Math.ceil((size - 13) / (many * 2 - 2)) * 2; at.push(6); for (let p = size - 7; at.length < many; p -= step) at.splice(1, 0, p); }
  at.forEach((x, i) => at.forEach((y, j) => { if ((i === 0 && j === 0) || (i === 0 && j === at.length - 1) || (i === at.length - 1 && j === 0)) return; for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) set(x + dx, y + dy, Math.max(Math.abs(dx), Math.abs(dy)) !== 1); }));
  const format = mask => {
    let r = mask; for (let i = 0; i < 10; i++) r = (r << 1) ^ ((r >>> 9) * 0x537);
    const b = ((mask << 10) | r) ^ 0x5412, bit = i => ((b >>> i) & 1) === 1;
    for (let i = 0; i <= 5; i++) set(8, i, bit(i)); set(8, 7, bit(6)); set(8, 8, bit(7)); set(7, 8, bit(8)); for (let i = 9; i < 15; i++) set(14 - i, 8, bit(i));
    for (let i = 0; i < 8; i++) set(size - 1 - i, 8, bit(i)); for (let i = 8; i < 15; i++) set(8, size - 15 + i, bit(i)); set(8, size - 8, true);
  };
  format(0);
  if (v > 6) { let r = v; for (let i = 0; i < 12; i++) r = (r << 1) ^ ((r >>> 11) * 0x1f25); const b = (v << 12) | r; for (let i = 0; i < 18; i++) { const on = ((b >>> i) & 1) === 1, x = size - 11 + i % 3, y = Math.floor(i / 3); set(x, y, on); set(y, x, on); } }
  // the words, in a snake from the lower right corner
  let k = 0;
  for (let right = size - 1; right >= 1; right -= 2) { if (right === 6) right = 5; for (let i = 0; i < size; i++) for (let j = 0; j < 2; j++) { const x = right - j, y = ((right + 1) & 2) === 0 ? size - 1 - i : i; if (!fixed[y][x] && k < words.length * 8) { dark[y][x] = ((words[k >>> 3] >>> (7 - (k & 7))) & 1) === 1; k++; } } }
  const MASKS = [(x, y) => (x + y) % 2, (x, y) => y % 2, x => x % 3, (x, y) => (x + y) % 3, (x, y) => (Math.floor(x / 3) + Math.floor(y / 2)) % 2, (x, y) => x * y % 2 + x * y % 3, (x, y) => (x * y % 2 + x * y % 3) % 2, (x, y) => ((x + y) % 2 + x * y % 3) % 2];
  const flip = m => { for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) if (!fixed[y][x] && MASKS[m](x, y) === 0) dark[y][x] = !dark[y][x]; };
  // the mask with the calmest picture is the easiest to read
  const cost = () => {
    let sum = 0, black = 0; const line = f => { let run = 0, last = null; const seen = []; for (let i = 0; i < size; i++) { const c = f(i); seen.push(c ? 1 : 0); if (c === last) { run++; if (run === 5) sum += 3; else if (run > 5) sum++; } else { last = c; run = 1; } } const s = '0000' + seen.join('') + '0000'; for (const p of ['00001011101', '10111010000']) for (let i = s.indexOf(p); i >= 0; i = s.indexOf(p, i + 1)) sum += 40; };
    for (let i = 0; i < size; i++) { line(x => dark[i][x]); line(y => dark[y][i]); }
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) { if (dark[y][x]) black++; if (x && y && dark[y][x] === dark[y - 1][x] && dark[y][x] === dark[y][x - 1] && dark[y][x] === dark[y - 1][x - 1]) sum += 3; }
    return sum + (Math.ceil(Math.abs(black * 20 - size * size * 10) / (size * size)) - 1) * 10;
  };
  let best = 0, least = Infinity; for (let m = 0; m < 8; m++) { flip(m); format(m); const c = cost(); if (c < least) { least = c; best = m; } flip(m); }
  flip(best); format(best);
  return dark;
}
// as one path in a square of n + 8, the quiet edge included
export const qrPath = rows => rows.map((r, y) => r.map((on, x) => on ? `M${x + 4} ${y + 4}h1v1h-1z` : '').join('')).join('');
