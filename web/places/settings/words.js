// Names and help of the rows come from the server, because the terminal and the tray say the same.
import { count, int, names } from '../../base/format.js';

// the subjects in their order; scope: whose settings they are. rows: false = the subject has a page of its own and no plain rows
export const GROUPS = { model: 'The model', computer: 'This computer', program: 'BFuzed', studio: 'BFuzed Studio' };
export const SUBJECTS = [
  { id: 'generation', group: 'model', title: 'Generation', say: 'For requests that do not set it themselves. Applies at once.' },
  { id: 'context', group: 'model', title: 'Context and KV cache' },
  { id: 'speed', group: 'model', title: 'Speed' },
  { id: 'vision', group: 'model', title: 'Vision and documents' },
  { id: 'lora', group: 'model', title: 'LoRA', say: 'Merged into the weights when the model is loaded: same speed as without.' },
  { id: 'presets', group: 'model', title: 'Presets', say: 'A preset is a named list of what differs from Auto.' },
  { id: 'loading', group: 'computer', title: 'Loading and unloading' },
  { id: 'memory', group: 'computer', title: 'GPU and memory' },
  { id: 'folders', group: 'computer', title: 'Folders and downloads' },
  { id: 'hardware', group: 'computer', title: 'Hardware and benchmark' },
  { id: 'appearance', group: 'program', title: 'Appearance and notifications' },
  { id: 'power', group: 'program', title: 'Power', say: 'Keeps the computer awake. The screen may turn off.' },
  { id: 'checks', group: 'program', title: 'Checks and log' },
  { id: 'keyboard', group: 'program', title: 'Keyboard' },
  { id: 'backup', group: 'program', title: 'Backup' },
  { id: 'command', group: 'program', title: 'Command line' },
  { id: 'about', group: 'program', title: 'About and updates' },
  { id: 'start', group: 'studio', title: 'Start and tray' },
  { id: 'games', group: 'studio', title: 'Games and shortcut' },
  { id: 'mini', group: 'studio', title: 'Mini window' },
];

const ended = n => n === 1 ? '1 request has finished' : n ? `${int(n)} requests have finished` : 'no request is running';

export const W = {
  title: 'Settings', api: 'API', managed: name => `This server is managed on ${name}.`, enter: 'Enter the admin token', search: 'Search settings', back: 'Settings', all: 'Show all settings', found: n => n ? count(n, 'setting') : 'Nothing found.', none: 'No setting is called that. Try what it does, such as "memory" or "length".',
  of: 'Settings of', preset: 'Preset', later: 'Applies when it is loaded.', custom: n => `${int(n)} custom`, customTitle: 'Custom settings', customSay: 'Everything that differs from Auto, over all subjects.', customNone: 'Everything is on Auto.', everything: 'Back to all settings',
  more: (n, custom) => `${int(n)} more${custom ? `, ${int(custom)} custom` : ''}`, rare: custom => `More samplers${custom ? `, ${int(custom)} custom` : ''}`,
  reset: title => `Reset ${title} to Auto`, isAuto: title => `${title} is on Auto.`, resetPlain: title => `Reset ${title}`, isReset: title => `${title} is as it was in the beginning.`, undo: 'Undo', undoBoth: 'Undo both', undoAll: 'Undo all',
  row: {
    auto: 'Auto', autoIs: text => `Auto: ${text}`, back: text => `Back to Auto: ${text}`, isAuto: 'Auto', custom: 'custom', pin: 'Show on the Dashboard', unpin: 'Shown on the Dashboard', pinFull: 'Four are shown already. Take one off first.', copy: option => `Copy ${option}`, copied: 'Copied.',
    waits: (then, now) => `${then} after a reload, now ${now}.`, stays: (why, text) => `${why} ${text} stays active.`, outside: text => `Changed to ${text} on another device.`, outsideText: 'Changed on another device.', saving: 'Saving', on: 'On', off: 'Off', none: 'none', another: 'Choose a file', each: text => `${text} (one in each line)`, choose: 'Choose', remove: 'Remove', add: 'Add', open: 'Open', folder: 'Choose folder',
    size: 'A size, such as 24 GB or 75 %.', time: 'A time, such as 45 min or 2 h.', from: (a, b) => `${a} to ${b}.`,
  },
  apart: { title: 'Keys and values apart', help: 'For those who want to choose both. Smaller blocks are more exact and larger.', keys: 'Keys', values: 'Values', block: 'Block', more: 'A block of numbers shares one scale: 32 is usual. Only INT8 and INT4 have one.' },
  pairs: { token: 'Token id', value: 'Value', add: 'Add', none: 'No token has a bias.', max: 'At most 300.', wrong: 'A token id, and a value from -100 to 100.' },
  lora: { add: 'Add an adapter', scale: 'Scale', none: 'No adapter.', copies: 'Delete unused copies', deleted: b => `Deleted. ${b} are free again.`, title: 'Choose an adapter', use: 'Use it' },
  reload: {
    need: (list, seconds) => ` ${list.length === 1 ? 'needs' : 'need'} a reload${seconds ? `, about ${seconds}` : ''}.`, many: n => `${int(n)} settings`, plan: (a, b) => `With ${b ? 'them' : 'it'}: ${a}.`, now: text => `Now: ${text}.`, vram: v => `${v} VRAM`, ram: v => `${v} RAM`, reload: 'Reload', discard: 'Discard', discarded: 'The changes are discarded.', name: 'Settings that need a reload', none: 'Nothing waits for a reload.',
  },
  presets: {
    auto: 'Auto', modified: name => `${name}, modified`, save: name => `Save to ${name}`, saveNew: 'Save as new', revert: 'Revert', saved: name => `Saved as ${name}.`, inUse: (name, n) => `${name} is in use.${n ? ` ${count(n, 'setting needs', 'settings need')} a reload.` : ''}`, reverted: name => `${name} is as it was saved.`,
    leftOut: (name, list) => `${count(list.length, 'setting')} of ${name} ${list.length === 1 ? 'does' : 'do'} not exist for this model: ${list.join(', ')}.`,
    sheet: 'Save as a preset', name: 'Name', hint: 'Coding with tools', go: 'Save', exists: name => `${name} exists already.`, replace: 'Replace', cancel: 'Cancel',
    parts: { generation: 'Generation', context: 'Context, speed and vision', memory: 'GPU and memory' }, memory: 'Belongs to this computer', empty: 'Everything is on Auto', never: 'Never in it: keys, tokens, network, folders and the rules for loading.',
    columns: ['Name', 'What is in it', 'For', 'Last used'], every: 'every model', used: 'in use', never_used: 'never', fixed: 'cannot be changed', autoHolds: 'What BFuzed chooses', apply: 'Apply', saveChanges: 'Save changes', saveNow: 'Save the present settings', import: 'Import', rename: 'Rename', copy: 'Duplicate', export: 'Export', delete: 'Delete', deleted: name => `${name} is deleted.`, copied: name => `${name} is the copy.`,
    renameTitle: name => `Rename ${name}`, importTitle: 'Import presets', importSay: 'This is in the file.', importKeep: 'Keep both', importReplace: 'Replace', importGo: 'Import', imported: list => `${names(list)} ${list.length === 1 ? 'is' : 'are'} imported.`, all: 'All presets',
  },
  loading: {
    start: { nothing: 'Nothing is loaded when BFuzed starts.', last: 'The last model is loaded when BFuzed starts.', this: name => `${name} is loaded when BFuzed starts.` },
    first: 'The first request loads a model.', next: 'A request loads it again.', hand: 'You load a model by hand.', refused: 'Requests are refused until you load one.', change: 'A request may change it.', keep: 'It stays loaded until you unload it.', idle: text => `It is unloaded after ${text} without requests.`, each: 'It is unloaded 10 s after the last request.',
    this: { 'load-at-start': 'Load this model', 'autostart-load': 'This model' }, preset: name => `with the preset ${name}`, lastPreset: 'with the preset used last', usedLast: 'The one used last', games: 'Games', ends: 'Changes apply at once.', close: 'Close', tick: 'Which levels requests may load is ticked at each level in Models.', models: 'Models',
  },
  memory: { cache: 'Prompt cache', cleared: b => `Prompt cache cleared, ${b}.` },
  folders: { title: 'Folders', all: 'All folders', downloads: 'Downloads', places: 'Prompt cache and logs' },
  hardware: {
    found: 'Found', gpu: 'GPU', ram: 'RAM', cpu: 'CPU', disk: 'Disk', vram: v => `${v} VRAM`, driver: v => `driver ${v}`, cores: n => `${int(n)} cores`, free: v => `${v} free`, reads: (v, t) => `reads ${v}/s, tested ${t}`, notTested: 'not tested', speed: (a, b) => `${a}/s to it, ${b}/s from it`, others: list => `${names(list)}: BFuzed uses NVIDIA GPUs of the RTX 30, 40 and 50 series.`,
    test: 'Test hardware', testing: s => `Testing, ${s} s left`, about: '15 s: PCIe both ways, disks', busy: 'Runs when no request is running.', last: t => `The last test: ${t}`, recommended: 'Recommended for this computer',
    benchmark: 'Benchmark', now: name => `${name}, the settings of now`, run: 'Run, 20 s', running: s => `Benchmark, ${s} s left`, stop: 'Stop', rows: { chat: 'Chat', code: 'Code', long: 'Long prompt' }, columns: ['', 'Prefill tokens/s', 'TTFT', 'Generation tokens/s'], loaded: s => `Loaded in ${s}.`, unloaded: 'Load a model first: the benchmark measures the loaded one.', load: 'Load', none: 'Three requests: a chat, code, a long prompt. Requests of clients wait meanwhile.',
    compared: t => `Compared with ${t}`, different: list => `: ${list.join(', ')}.`, same: ', with the same settings.', other: 'Compare with another run', copy: 'Copy as text', runs: 'Compare with', first: 'The first run. The next one is compared with it.',
  },
  look: { install: 'Install as an app', installHelp: 'A window of its own, without the bar of the browser.', installKey: 'Install', installed: 'It is installed.', installHow: 'In the menu of your browser: "Install" or "Add to Home Screen".', browser: 'This browser shows them while a page of BFuzed is open.', denied: 'This browser blocks notifications of this page. Allow them in its settings for this address.', ask: 'Allow in this browser', silent: 'None while BFuzed is in front: then the page says it.' },
  power: { holding: { downloading: 'A download keeps the computer awake now.', replying: 'A request keeps the computer awake now.', 'downloading and replying': 'Downloads and requests keep the computer awake now.' }, never: 'Never for a model that is only loaded.' },
  checks: { log: 'Log', errors: 'Error files are kept for 90 days.', open: 'Open the log' },
  keyboard: { find: 'Find a setting, a model, an action', places: 'The five places', chooser: 'Change the model', close: 'Close what is open', pause: 'Pause and resume, from everywhere', set: 'Set it', none: 'not set', here: 'In this window', everywhere: 'Everywhere in Windows', fields: 'In a number: one step, with Shift ten', arrow: 'Up and Down' },
  backup: {
    move: 'Moving to another computer? Copy the whole BFuzed folder.', save: 'Save a backup', restore: 'Restore from a file', points: 'Restore points', pointsSay: 'Made before an update, a restore and "Reset everything". The newest five are kept.', noPoints: 'None yet.', go: 'Go back',
    always: 'Settings, presets, folders and rules', alwaysSay: 'Everything you have set, also of Studio', alwaysPlain: 'Everything you have set', isAlways: 'always', accessSay: 'Whoever has this file can then use and manage your server.', file: name => `Models are not in it. One file: ${name}`, saveGo: 'Save', cancel: 'Cancel',
    look: 'Restore this backup?', from: (t, version, computer) => `From ${t}, BFuzed ${version}${computer ? `, ${computer}` : ''}`, changes: n => n ? `${count(n, 'change')}` : 'nothing changes', lines: 'What changes', nothing: 'as it is now', missing: path => `${path} is not here. Kept, in case it comes back.`, was: name => `${name} was installed there.`, download: size => `Download, ${size}`, edited: 'This file was edited after it was saved.', keep: 'The present state is kept as a restore point.', restoreGo: 'Restore', restored: 'Restored.',
    reset: 'Reset everything', resetSay: 'Models, presets and statistics stay. A restore point is made first.', resetAsk: 'Set everything back to Auto?', resetGo: 'Reset', resetKeep: 'Keep', wasReset: 'Everything is on Auto.', unreadable: 'This file cannot be read.',
  },
  command: { say: 'The settings of now, as a command.', what: { 0: 'Only what is custom', 1: 'Everything' }, shells: { powershell: 'PowerShell', cmd: 'Command Prompt', sh: 'Linux' }, never: 'Keys and tokens are left out.', label: 'Command' },
  about: {
    version: v => `BFuzed ${v}`, look: 'Look now', newest: (v, t) => `BFuzed ${v} is the newest version. Looked at ${t}.`, never: 'Not looked for yet.', available: v => `BFuzed ${v} is available.`, news: "What's new", later: 'Later', skip: 'Skip this version', update: 'Update', get: size => `${size}. Restarts BFuzed when no request is running, about 20 s; the model is loaded again. Your models, settings and presets stay as they are.`,
    fetching: (v, p) => `Downloading BFuzed ${v}, ${p}`, checking: (v, p) => `Verifying BFuzed ${v}, ${p}`, cancel: 'Cancel', waits: n => `The update is ready. BFuzed restarts when ${ended(n)}.`, waitsBack: (v, n) => `BFuzed ${v} takes over when ${ended(n)}.`, ready: v => `BFuzed ${v} is ready. It takes over at the next start.`, now: 'Restart now', notNow: 'Not now', again: 'Try again', noNews: 'What each version brought stands on the download page.', error: 'Show the error', report: 'Copy for a report', page: 'Open the download page',
    back: v => `Go back to ${v}`, backSay: 'With the settings as they were before the update.', backGo: 'Go back', backKeep: 'Stay', edited: folder => `You have changed files of the page. They are in ${folder}.`, fromFile: 'Install from a file', yours: 'Everything of yours is in Models and UserData. An update never touches these two.',
    documents: 'Documentation', documentsSay: 'Works without the internet', website: 'Website', licenses: 'Licenses', copySystem: 'Copy system information', copied: 'Copied. It holds no questions, no answers and no keys.', problem: 'Report a problem', problemSay: 'Copies a report and opens GitHub Issues.', restart: 'Restart the server', restartGo: 'Restart', stopGo: 'Stop', problemGo: 'Copy and open', copyGo: 'Copy', restartSay: 'About 10 s. This page waits and goes on.', stop: 'Stop the server', stopSay: 'To start it again: a double click on bfuzed.exe, or in a terminal: bfuzed serve', stopLinux: 'To start it again, in a terminal: bfuzed serve', quit: 'Quit BFuzed', quitSay: 'Ends the server and BFuzed Studio. Closing the window keeps them running in the tray.', quitGo: 'Quit', server: 'Server',
    leaves: 'What leaves this computer', leavesSay: 'Your questions, answers, names and folders never leave this computer. Reports of errors and speeds go only if you want it.', leavesHead: ['What', 'To', 'When'], leavesRows: [['The catalog and new versions', 'GitHub', 'at the start and once a day'], ['Model files', 'Hugging Face', 'only when you download'], ['Images by address', 'the host a request names', 'when a request names one'], ['Reports', 'reports.bfuzed.com', 'only if you want it']], change: 'Change',
    remove: 'Remove BFuzed', removeSay: 'Turns off the start with Windows, takes back the rule in the Windows firewall, and quits.', removeLinux: 'Quits, and leaves nothing outside its folder.', removeGo: 'Remove', removeKeep: 'Keep', removeThen: folder => `Now delete the folder ${folder}.`, removeModels: size => `Your models (${size}) lie in it.`, removeOutside: list => `Models outside of it stay: ${list.join(', ')}.`, openFolder: 'Open the folder',
  },
  reports: {
    what: 'What is sent', whatSay: 'Word for word, as it would go now', show: 'Show', sent: 'Sent reports', some: (n, day) => `${int(n)}, the last one ${day}`, today: 'today', open: 'Open', last: 'The last 200.', none: 'No report has been sent.', states: { waiting: 'waits for a connection', failed: 'not sent', deleted: 'deleted' },
    delete: 'Delete what I sent', deleteSay: 'Here and where it went', deleteGo: 'Delete', keep: 'Keep', ask: 'Delete all reports that were sent?', askSay: 'They are deleted here at once, and where they went within the hour. Your choice stays as it is.', deleted: 'All reports are deleted.', words: 'reports telemetry analytics privacy phone home crash report diagnostics usage data',
  },
  studio: {
    startup: 'Open', games: 'Programs', do: { pause: 'Pause', nothing: 'Do nothing' }, kind: { game: 'game', added: 'added by you', heavy: 'uses much VRAM' }, ran: t => `ran ${t}`, runs: 'runs now', add: 'Add a program', addTitle: 'Add a program', addSay: 'BFuzed pauses while it runs.', running: 'Runs now', file: 'Choose a file', none: 'Games are found by themselves when they start for the first time.', noneOpen: 'No other program with a window is running.', itsFile: 'Choose the file that starts it (.exe).',
    shortcut: 'Shortcut', off: 'off', use: keys => `Use ${keys}`, press: 'Press your own', pressing: 'Press the keys', change: 'Change', turnOff: 'Turn off', free: keys => `${keys} is free.`, blocked: 'Nothing arrives: another program or Windows uses this one.', only: 'Set it in the window of BFuzed Studio, or type it.', kept: 'BFuzed Studio is not running. It takes this over when it starts.',
  },
};
// a name inside a sentence: "context length", but "KV cache type", "PLE cache", "XTC threshold"
export const inner = t => /^[A-Z][a-z]+(?![A-Z0-9])/.test(t) ? t[0].toLowerCase() + t.slice(1) : t;

// the words of other programs that have no row here: what to know instead
export const ANSWERS = [
  { words: ['flash attention', 'flash_attn', 'flash-attn', 'fa'], text: 'Flash attention is always on.' },
  { words: ['mlock', 'no-mlock', 'keep in memory'], text: 'mlock is not needed: what BFuzed keeps in RAM is never moved to the page file.' },
  { words: ['ngl', 'n_gpu_layers', 'n-gpu-layers', 'num_gpu', 'gpu layers', 'offload'], text: 'BFuzed decides by itself what lies in VRAM. There are no layers to set.' },
  { words: ['num_ctx', 'n_ctx'], text: 'num_ctx in a request has no effect: the context length is set here.' },
  { words: ['keep_alive', 'ttl'], text: 'keep_alive in a request has no effect: the time is set here, for every client.' },
  { words: ['telemetry', 'analytics', 'privacy', 'phone home', 'crash report', 'diagnostics', 'usage data'], text: 'Nothing is sent unless you want it.', go: '#settings/reports' },
];
