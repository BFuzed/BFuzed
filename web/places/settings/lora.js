// LoRA: the list of adapters is a row of its own kind (special.js); here only what belongs to the folder of the merged copies.
import { html } from '../../base/html.js';
import { manages } from '../../base/known.js';
import { size } from '../../base/format.js';
import { key } from '../../parts/key.js';
import { act } from '../../parts/act.js';
import { notice } from '../../parts/overlay.js';
import { row } from './data.js';
import { W } from './words.js';

export const after = () => { const unused = row('lora-cache-dir')?.unused; return manages() && unused > 0 && html`<div class="settings-keys">${key(W.lora.copies, async () => { const a = await act('v1/lora/copies/delete', {}); if (a) notice(`${W.lora.deleted(size(a.bytes ?? unused))}`); }, { small: true })}<small>${size(unused)}</small></div>`; };
