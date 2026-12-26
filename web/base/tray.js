// Files of a model dropped on Studio's window: the same as "Add from disk".
import { onDrop } from './studio.js';
onDrop(async paths => { location.hash = '#models'; (await import('../places/models/disk.js')).add(paths); });
