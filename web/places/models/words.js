// What the server says about a file, a level or a download (their "text") is shown as it comes.
import { html } from '../../base/html.js';
import { size, sizeOf, int, count, names, about, when, isToday, clock } from '../../base/format.js';

// "last used 3 weeks ago": whole steps, no clock
export function ago(time, now = Date.now() / 1000) {
  const day = t => { const d = new Date(t * 1000); d.setHours(0, 0, 0, 0); return d / 86400000; }, days = Math.max(0, Math.round(day(now) - day(time)));
  return days === 0 ? 'today' : days === 1 ? 'yesterday' : days < 14 ? days + ' days ago' : days < 60 ? Math.round(days / 7) + ' weeks ago' : days < 700 ? Math.round(days / 30.4) + ' months ago' : Math.round(days / 365) + ' years ago';
}

export const W = {
  title: 'Models', back: 'Models',
  shelf: {
    add: 'Add from disk', folder: 'Folder', file: 'File', refresh: 'Look at the folders and the catalog again', same: 'Nothing changed.', came: list => `New in the catalog: ${names(list)}.`, looked: t => t ? `Last looked at ${when(t)}` : 'Looks through the folders', search: 'Search models', none: t => `No model is called "${t}".`,
    here: 'On this computer', available: 'Available', other: n => `Other files (${n})`, levels: (n, bytes) => `${count(n, 'level')}, ${size(bytes)}`, empty: 'No model is downloaded yet.', free: (bytes, drive) => `${size(bytes)} free on ${drive}`, folders: 'Folders',
    catalog: t => `Catalog of ${isToday(t) ? 'today ' + clock(t) : when(t)}`, offline: d => `No connection. Catalog of ${d}.`, looking: 'Looking through the folders.', newer: n => `${count(n, 'model needs', 'models need')} a newer BFuzed.`,
    loaded: 'Loaded', loading: p => `Loading ${p}`, coming: p => p, copying: 'Copying', missing: n => `${int(n)} files missing`, waits: 'Waits', paused: 'Paused', fresh: 'new', needs: v => 'Requires BFuzed ' + v,
  },
  model: {
    can: (list, context) => { const words = [...list.map((w, i) => i ? w.toLowerCase() : w), context && `context up to ${context}`].filter(Boolean); return words.join(', '); },
    load: l => 'Load ' + l, download: l => 'Download ' + l, part: (t, bytes) => `Download ${t}, ${size(bytes)}`, parts: (n, bytes) => `Download ${n === 2 ? 'both' : 'all ' + int(n)}, ${size(bytes)}`, choose: 'Choose file', folder: 'Choose folder', other: 'Another level', with: 'Load with ...', update: 'Update', needs: v => `This model requires BFuzed ${v}.`,
    here: (n, bytes) => `${count(n, 'level')} here, ${size(bytes)}`, settings: 'Settings of this model', page: 'Model page', license: l => 'License: ' + l, maker: m => 'By ' + m,
  },
  levels: {
    title: 'Quantization', nick: 'Nickname', size: 'Size', match: 'Top-1 match', fit: 'Fit', line: 'your VRAM', speed: 'tokens/s', state: 'State', recommended: text => 'Recommended: ' + text[0].toLowerCase() + text.slice(1),
    help: { title: 'Quantization', docs: 'quantization', text: ['The number is the average of bits per weight. More bits are closer to the original and larger. BFuzed16 is lossless.'] },
    matchHelp: how => ({ title: 'Top-1 match', docs: 'quantization', text: ['How often this level chooses the same token as the original.', how].filter(Boolean) }),
    speedHelp: how => ({ title: 'tokens/s', text: ['Without a sign: measured on this computer. With ~: measured on another computer with this GPU. A dash: nobody has measured it yet.', how].filter(Boolean) }),
    fitHelp: { title: 'Fit', docs: 'fit', text: ['Filled: this part of the level lies in VRAM. Hatched: it lies in RAM. Dotted: it is read from the disk while the model works.'] },
    ours: gpu => `Measured on another computer with an ${gpu}`, here: 'Measured on this computer',
    downloaded: 'Downloaded', used: t => 'last used ' + ago(t), loaded: 'Loaded', loading: p => `Loading ${p}`, unloading: 'Unloading', failed: 'Failed', after: n => n ? `Waits for ${count(n, 'request')}` : 'Loads next', leaves: n => n ? `unloads after ${count(n, 'request')}` : null, reloads: n => n ? `reloads after ${count(n, 'request')}` : null, back: 'loads at Resume', queued: 'Queued', coming: p => `Downloading ${p}`, waits: p => `Waiting, ${p}`, stopped: p => `Stopped, ${p}`, awaits: t => `Waits for the ${t}`, verifying: 'Verifying', newer: 'Newer file available', twice: (a, b) => `Used: ${a}. The other one: ${b}`,
    keys: { download: 'Download', load: 'Load', unload: 'Unload', stop: 'Stop', keep: 'Keep', cancel: 'Cancel', back: 'Resume', update: 'Update', part: t => 'Download ' + t, resume: 'Resume', repair: 'Repair', more: l => `More for ${l}` },
    menu: { now: 'Change now', nowText: 'Cancels the requests that are running.', command: 'Copy the download command', show: 'Show in folder', path: 'Copy path', verify: 'Verify', name: 'Name in the API', other: 'Choose another file', choose: 'Choose file', move: 'Move to another folder', delete: 'Delete', forget: 'Remove from the list', newer: b => `Download it, ${size(b)}`, use: 'Use the other copy', copy: 'Delete this copy', auto: 'Back to automatic', show_download: 'Show the download', missing: t => `Load it all the same`, with: 'Load with ...' },
  },
  files: {
    title: 'Files', complete: 'Complete.', this: 'The model itself', models: 'Models folder', chosen: 'chosen by you', program: 'comes with BFuzed', none: 'Not found', get: b => `Download ${size(b)}`, choose: 'Choose file', again: 'Choose again', auto: 'Back to automatic', use: 'Use it', meanwhile: where => `${where} is used meanwhile.`, copyIn: { models_folder: 'The copy in the models folder', other: p => `The copy in ${p}` }, found: where => `Found in ${where}.`,
    missing: (title, bytes) => `The ${title} is missing (${size(bytes)}).`, missingMany: (n, list) => `${int(n)} files are missing: ${names(list)}.`, needs: one => `Every level of this model needs ${one ? 'it' : 'them'}, once.`, looked: 'Looked for in:', isComing: (title, d) => `The ${title} is on its way: ${sizeOf(d.done, d.bytes)}.`, second: (where, much) => html`A second copy lies ${where} and takes ${much}.`, inModels: 'in the models folder', on: drive => 'on ' + drive, in: folder => html`in ${folder}`, deleteIt: 'Delete it', newer: 'Newer file available', repair: 'Repair', coming: 'Downloading',
    more: t => 'More for ' + t, on_command_line: 'from the command line',
  },
  name: { title: 'Name in the API', official: 'Official name', exact: 'exactly this level', nick: 'Nickname', none: 'none', say: 'A short name of your own for this level: letters, digits, - _ and . without spaces.', not: 'Requests may not load this level. It answers only while it is loaded.', save: 'Save', cancel: 'Cancel', remove: 'Remove nickname', set: (title, nick) => `A request for "${nick}" gets ${title}.`, gone: nick => `Nickname "${nick}" removed.` },
  api: { title: 'In the API', means: (l, why) => `${why}: ${l}`, last: 'the level used last', loaded: 'the loaded level', recommended: 'the recommended level', fits: 'the level that fits', exact: 'exactly this level', nick: l => `nickname of ${l}`, preset: p => `with the preset ${p}`, request: 'Available on request', help: 'A request that names it may load it. By hand it always loads.', all: n => count(n, 'more name') },
  busy: { which: 'Which ones?', title: 'Other programs in VRAM', rest: 'Windows and others' },
  other: { title: 'Other files', say: 'These files lie in your folders, and BFuzed cannot use them.', get: 'Download a model', update: 'Update', delete: 'Delete', close: 'Close' },

  tray: {
    title: 'Downloads', running: (n, speed) => [n && `${int(n)} running`, speed && size(speed) + '/s'].filter(Boolean).join(', '), paused: 'paused', mb: v => `${+v.toFixed(1)} MB/s`, limit: v => 'Speed limit: ' + (v ? `${+(v / 1e6).toFixed(1)} MB/s` : 'off'), off: 'Off', custom: 'Custom', pauseAll: 'Pause all', resumeAll: 'Resume all', awake: 'The computer stays awake until they are finished.', more: n => `${int(n)} more`, less: 'Fewer',
    pause: 'Pause', resume: 'Resume', discard: 'Discard', now: 'Start now', try: 'Try now', again: 'Try again', newest: 'Download the new one', load: 'Load', copy: 'Copy', close: 'Close', cancel: 'Cancel', repair: 'Repair',
    rate: (speed, left) => [speed && size(speed) + '/s', left && about(left) + ' left'].filter(Boolean).join(', '),
    now_: (title, bytes, why, done) => `${title} ${size(bytes)}${why ? ', ' + why : ''}: ${size(done)} done.`, next: list => 'Next: ' + list.join(', '), once: 'needed once by every level of this model', then: 'It is loaded when it is finished.', limits: 'Limit in MB/s', mbs: 'MB/s', set: 'Set', limitTitle: 'Speed limit', limitText: 'For all downloads together.',
    jobs: { move: 'Moving files', verify: 'Verifying files' }, move: (to) => `Moving to ${to}`, verify: 'Verifying',
  },
  sheet: {
    get: n => 'Download ' + n, level: 'The model itself', ple: 'Needed once by every level of this model. The next level will not need it again.', optional: 'Optional: faster, same output.', there: 'is here already', by: 'comes with another download', together: 'Together', folder: 'Folder', change: 'Change', free: (drive, free, after) => `${drive} has ${size(free)} free, ${size(after)} afterwards`, load: 'Load when finished', loadHelp: loaded => loaded ? 'Unloads the model that is loaded then.' : 'The model is loaded as soon as it is verified.', tooLarge: 'Too large for this computer: it does not run here.', download: 'Download', cancel: 'Cancel', license: 'License:', elsewhere: 'Choose another folder',
    started: (l, bytes) => `The download of ${l} has started, ${size(bytes)}.`, queued: l => `${l} is queued.`, undo: 'Undo', discarded: l => `${l} is discarded.`,
    discard: (l, done) => ({ title: `Discard the download of ${l}?`, text: `${size(done)} are deleted.`, yes: 'Discard', no: 'Keep' }),
  },
  delete: {
    title: n => `Delete ${n}?`, forever: 'Deleted permanently, not moved to the Recycle Bin. To use it again, download it again.', foreverOther: 'Deleted permanently, not moved to the Recycle Bin.', only: 'Only this level', keeps: names_ => `Keeps ${names_} for the other levels`, keepsLast: (names_, bytes) => `Keeps ${names_}, ${size(bytes)}`, all: 'All files of this model', loaded: 'It is loaded.', unloads: n => n ? `It is unloaded first. ${count(n, 'request finishes', 'requests finish')} before that.` : 'It is unloaded first.',
    breaks: (l, t) => `${names(l)} ${l.length === 1 ? 'needs' : 'need'} the ${t}, too.`, yes: b => `Delete, ${size(b)}`, keep: 'Keep', list: 'Remove from the list', outside: 'This file lies outside the models folder.', stays: 'Another copy stays, and is used then:', second: b => b ? `Only ${size(b)} become free: some of it has a second name elsewhere.` : 'Nothing becomes free: the file has a second name elsewhere.', done: (b, drive) => b ? `Deleted. ${size(b)} are free again${drive ? ` on ${drive}` : ''}.` : 'Deleted.', removed: folder => `Removed from the list. The files are still in ${folder}.`, part: { ple: 'the PLE', drafter: 'the draft model' },
  },
  folders: {
    title: 'Folders', say: 'A file you chose yourself is used first. Then the folder of the model file, the models folder, and your other folders from top to bottom.', models: 'Models folder', others: 'Other folders', chosen: 'Files chosen one by one', open: 'Open', change: 'Change', remove: 'Remove', auto: 'Back to automatic', here: (text, free) => [text, 'Downloads go here', free && `${size(free)} free`].filter(Boolean).join('. '), add: 'Add a folder', file: 'Choose a file', close: 'Close', up: 'Up', down: 'Down', order: 'Change the order', drag: 'Drag it, or press for up and down',
    changed: (to, old) => `New downloads go to ${to}. Your files stay in ${old} and stay usable.`, removed: p => `${p} is off the list. Its files stay where they are.`, undo: 'Undo', fixed: 'From the command line, for this run.', empty: 'Model files that lie elsewhere: show BFuzed their folder.',
  },
  added: {
    title: p => 'Found in ' + p, none_: 'No model files', again: l => `${names(l)}: here already. What lies in this folder is a second copy; it is not used.`, nothing: 'What is put there later is recognized by itself:', was: 'was there already', none: 'Not found', cannot: l => `${names([l].flat())} cannot be used.`, why: 'Why', load: l => 'Load ' + l, close: 'Close', listed: 'is on the list of folders now.', listedMany: n => `${n} are on the list now.`, undo: 'Undo', stopped: 'Too much to look through. Choose a folder deeper down.', choose: 'Choose file', get: b => `Download ${size(b)}`, resume: 'Resume the download', more: n => `${int(n)} more`, spare: t => `${t} was found. No level of this model is here yet.`,
  },
  picker: {
    ple: m => `Choose the PLE of ${m}`, drafter: m => `Choose the draft model of ${m}`, model: m => `Choose the file of ${m}`, part: (t, m) => `Choose the ${t} of ${m}`, folder: 'Choose a folder', any: 'Add from disk', anySay: 'A folder with model files, or one file of a model.', path: 'Path', go: 'Go', useFile: 'Use this file', useFolder: 'Use this folder', addFolder: 'Add this folder', addFile: 'Add this file', cancel: 'Cancel', home: 'Models folder', free: b => size(b) + ' free', short: b => size(b) + ' free, not enough', away: 'not connected', others: (n, any) => `${count(n, 'other file is', 'other files are')} not shown${any ? '' : n === 1 ? ': it is not a BFuzed file' : ': they are not BFuzed files'}.`, empty: 'Nothing is in this folder.', up: 'Up to', drives: 'Drives', start: 'Choose a drive.', slow: 'Reading the folder.',
  },
  move: { title: n => `Move ${n}`, to: 'To', say: (bytes, seconds) => bytes ? `${size(bytes)} are copied and verified, then the old file is deleted.${seconds ? ` About ${about(seconds)}.` : ''}` : 'The same drive: it takes a moment.', loaded: 'It is loaded. The old file is deleted when it is unloaded.', yes: 'Move', no: 'Cancel', choose: 'Choose a folder' },
  verify: { started: n => `${n} is being verified.`, right: n => `${n}: no errors.` },
  notice: { copied: 'Copied.', path: 'The path is copied.', name: 'The name is copied.', paused: 'It is loaded when BFuzed resumes.', auto: 'The file is looked for by itself again.', used: 'This file is used now.' },
  lost: { managed: computer => `This server is managed on ${computer}.`, enter: 'Enter the admin token' },

  first: {
    for: gpu => `Recommended for your ${gpu}`, download: 'Download', with: (title, bytes) => `, with the ${title} (${size(bytes)})`, speed: 'Speed', onGpu: (v, gpu) => `~${int(v)} tokens/s on your GPU`, unknown: 'not measured on this GPU', folder: 'Folder', change: 'Change', disk: 'Disk', space: (free, after) => `${size(free)} free, ${size(after)} after it`, ple: t => `The ${t} is needed once by every level of this model. Another level then needs only its own size.`, go: 'Download and start', lies: 'On this computer already', another: 'Another level', here: n => `${int(n)} more ${n === 1 ? 'is' : 'are'} on this computer, too.`, other: 'Choose another', level: 'Model file', driverPage: 'Driver', loads: 'Loads when finished.', license: l => `License: ${l}`, read: 'Read',
    smaller: 'Smaller download', take: 'Choose this one', all: 'All models', browse: 'Browse', count: (m, l) => `${count(m, 'model')}, ${count(l, 'level')}`, have: 'I have model files already', show: 'Show BFuzed the folder, or put them into its models folder.', choose: 'Choose folder', short: 'Choose another folder',
    found: n => `Found: ${n}`, start: 'Download a model to start.', missing: (list) => `Missing: ${list}.`, complete: 'Complete.', load: 'Load', get: t => `Download the ${t}`, file: 'Choose file', foreign: (n, end) => `The files in this folder are not BFuzed models (${int(n)} x ${end}).`, model: 'Download a model',
    gpu: found => `BFuzed needs an NVIDIA GPU of the RTX 30, 40 or 50 series.${found ? ` Found: ${found}.` : ''}`, driver: (has, needs) => has ? `The NVIDIA driver is too old: ${has} is installed, ${needs} or newer is needed.` : `The NVIDIA driver is missing: ${needs} or newer is needed.`, link: 'https://www.nvidia.com/drivers', check: 'Check again', offline: 'No connection to the internet. A model can also be copied from another drive.', blocked: 'huggingface.co cannot be reached. Your network may block it.', try: 'Try again', nothing: (vram, ram, needs) => `No model fits this computer: ${vram} VRAM and ${ram} RAM.${needs ? ` The smallest one needs ${needs.replace(/(\d) /g, '$1 ')}.` : ''}`,
    slow: (left, name, time) => `At this speed ${about(left)}. ${name} takes ${about(time)}.`, first: 'Get that one first',
  },
};
