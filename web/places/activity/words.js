// Every word of the place Activity.

export const PARTS = { statistics: 'Statistics', requests: 'Requests', log: 'Log', errors: 'Errors' };
export const UNNAMED = 'Unnamed', TRY = 'Try it', SOMEBODY = 'A client';

// ---- requests
export const PHASE = { prefill: 'prefill', reasoning: 'reasoning', generating: 'generating', tool: 'tool call' };
export const QUEUED = {
  parallel: n => n === 1 ? 'queued: 1 is running' : `queued: ${n} are running`, vram: () => 'queued: VRAM', ram: () => 'queued: RAM', loading: () => 'queued: model is loading', unloading: () => 'queued: model is loading',
  change: () => 'queued: another model is at work', alone: () => 'queued: the benchmark is running', other: why => `queued: ${why}`,
};
export const END = { done: 'done', tool: 'tool call', length: 'length limit', context: 'context full', cancelled: 'cancelled', gone: 'cancelled', failed: 'failed', refused: 'refused' };
export const REFUSED = { paused: 'paused', not_loaded: 'no model', not_here: 'model not here', too_long: 'too long', too_large: 'too large', queue_full: 'queue full', vision_off: 'vision is off', no_key: 'no API key', wrong_key: 'wrong API key', website: 'website', picture_host: 'host of the picture', bad_request: 'bad request' };
export const COLUMNS = { time: 'Time', client: 'Client', model: 'Model', state: 'State', prompt: 'Prompt', first: 'TTFT', output: 'Output', speed: 'tokens/s', seconds: 'Duration', ended: 'Finished' };
export const TTFT = 'Time to first token';
export const REQUEST = {
  stop: 'Stop', answer: 'answer now', stopAll: 'Stop all', stopped: n => n === 1 ? '1 request is stopped. New ones are still accepted.' : `${n} requests are stopped. New ones are still accepted.`, pause: 'Pause for 1 hour',
  asked: name => `asked for ${name}`, room: (n, all) => `${n} of ${all} tokens`, device: name => `on ${name}`, cached: 'cached', waits: 'queued',
  time: 'Time', ran: 'Ran with', ended: 'Ended',
  waited: s => `Waited ${s}`, prefill: (n, s, v) => `Prefill ${n} tokens in ${s}` + (v ? ` (${v} tokens/s)` : ''), all: 'The whole prompt came from the prompt cache', fromCache: n => `${n} came from the prompt cache`, first: s => `First token after ${s}`,
  output: (n, v) => `Output ${n} tokens` + (v ? `, ${v} tokens/s` : ''), reasoning: n => `${n} of them reasoning`, drafts: (kept, tried) => `Draft tokens accepted: ${kept} of ${tried}`,
  by: { client: () => 'set by the client', preset: name => `preset ${name}`, you: () => 'set by you', auto: () => 'Auto', ignored: () => 'sent by the client, ignored' }, ignore: 'Ignore what clients send',
  answered: (name, model) => `Asked for ${name}, answered by ${model}`, gone: 'Not kept any more. The last 500 requests are kept.', reading: 'Reading',
  none: 'Requests of your clients show here.', connect: 'Connect a client', noneFits: 'No request fits this filter.', showAll: 'Show all', all: 'All requests', kept: 'The last 500 requests are kept.', more: 'Show more',
  clients: 'All clients', models: 'All models', strands: { 600: 'The last 10 minutes', 3600: 'The last hour' }, spans: { 600: '10 min', 3600: '1 hour' }, span: 'Time shown', prefillPart: 'prefill', outputPart: 'generation', wrongPart: 'failed', now: 'now', running: 'Running', parallel: (n, all) => `${n} of ${all} parallel`, queued: n => `, ${n} queued`,
};
export const STATES = { '': 'All states', failed: 'Failed', 'cancelled,gone': 'Cancelled', refused: 'Refused', 'length,context': 'Length limit' };

// ---- statistics
export const STATISTICS = {
  ranges: { today: 'Today', '7d': '7 days', '30d': '30 days', '365d': '12 months', all: 'All', dates: 'Dates' }, from: 'From', to: 'to',
  // the line in words: when, how much, for whom
  when: { today: 'Today', '7d': 'This week', '30d': 'In 30 days', '365d': 'In 12 months' }, since: day => `Since ${day}`, span: (a, b) => a === b ? a : `${a} to ${b}`,
  line: (when, n) => `${when}: ${n} tokens generated`, most: name => `, most of them for ${name}.`, ahead: name => `, the most for ${name}.`, all: name => `, all of them for ${name}.`, only: name => ` for ${name}.`, by: model => ` by ${model}`, nameless: 'a client without a name',
  cache: part => `${part} of the prompt tokens came from the prompt cache.`, saved: time => ` That saved ${time} of prefill.`,
  figures: { requests: 'Requests', prompt: 'Prompt tokens', output: 'Output tokens', generation: 'Generation tokens/s', prefill: 'Prefill tokens/s', first: 'TTFT', working: 'Working time' },
  cached: part => `${part} cached`, failed: n => `${n} failed`, cancelled: n => `${n} cancelled`, refused: n => `${n} refused`, before: (figure, days) => days === 1 ? `${figure} the day before` : `${figure} in the ${days} days before`, moreFigures: '3 more', fewerFigures: 'Fewer', median: 'The middle value. Replies below 50 tokens are not counted.', medianPrompt: 'The middle value. Prompts with less than 500 new tokens are not counted: they are over before the GPU is at its speed.', shortReplies: 'only short replies', shortPrompts: 'only short prompts', slow: s => `19 of 20 were faster than ${s}.`,
  views: { tokens: 'Tokens', requests: 'Requests', speed: 'Speed', table: 'Table' }, split: { client: 'by client', model: 'by model' }, speeds: { output: 'Generation', prompt: 'Prefill', first: 'TTFT' }, others: 'others',
  notes: { output: 'Generation, tokens/s. Replies below 50 tokens are not counted.', prompt: 'Prefill, tokens/s. Prompts with less than 500 new tokens are not counted.', first: 'Time to first token.' }, hidden: n => n === 1 ? '1 more is not shown.' : `${n} more are not shown.`,
  labels: { tokens: 'Tokens generated', requests: 'Requests', output: 'Generation, tokens per second', prompt: 'Prefill, tokens per second', first: 'Time to first token, seconds' },
  tip: { tokens: (day, n) => `${day}, ${n} tokens generated`, requests: (day, n) => `${day}, ${n}`, prompt: (n, part) => `Prompt ${n}` + (part ? `, ${part} cached` : ''), half: (a, b) => `The middle half: ${a} to ${b}`, none: 'No request', closer: { day: 'A click shows its hours.', week: 'A click shows its days.', month: 'A click shows its days.' } },
  clients: 'By client', models: 'By model', columns: { requests: 'Requests', prompt: 'Prompt', output: 'Output', speed: 'tokens/s', first: 'TTFT' }, step: { hour: 'Hour', day: 'Day', week: 'Week', month: 'Month' },
  loads: (n, s) => (n === 1 ? 'loaded once' : `loaded ${n} times`) + (s ? `, ${s}` : ''), inVram: s => `${s} in VRAM`,
  allModels: 'All models', allClients: 'All clients', everybody: 'Show all', rename: 'Rename', renameTitle: name => `Rename ${name}`, renameText: 'Two clients with the same name are one line.', ownName: 'Use its own name', save: 'Save', cancel: 'Cancel', requests: 'Its requests',
  foot: 'Kept on this computer only. No questions, no answers.', export: 'Export CSV', delete: 'Delete statistics', deleted: 'Statistics are deleted.', undo: 'Undo', keep: 'Keep statistics',
  empty: 'Statistics begin with the first request.', emptyMore: 'They stay on this computer, and hold no questions and no answers.', connect: 'Connect a client', off: 'Statistics are off.', turnOn: 'Turn on', none: { today: 'No requests today.', '7d': 'No requests in these 7 days.', '30d': 'No requests in these 30 days.', '365d': 'No requests in these 12 months.', dates: 'No requests between these dates.', all: 'No requests.' }, noneFits: 'No requests with this filter.', again: 'Try again', reading: 'Reading the statistics',
};

// ---- log
export const LOG = {
  search: 'Search', levels: { detail: 'Details', info: 'Info', warning: 'Warnings', error: 'Errors' }, level: 'Lines shown', run: 'Run', thisRun: time => `This run, since ${time}`, label: 'Lines of the log', newLine: 'new line', newLines: 'new lines',
  copy: 'Copy', copied: lines => `Copied, ${lines}.`, save: 'Save as file', folder: 'Open folder', kept: days => `Kept for ${days} days.`, change: 'Change', off: 'The log is not kept in a file.', privacy: 'Questions and answers are never in a log.',
  count: (n, all) => `${n} of ${all}`, reading: 'Reading', empty: 'Nothing has been said yet.', notFound: 'Not found.', none: { detail: '', info: '', warning: 'No warnings and no errors in this run.', error: 'No errors in this run.' },
};
// ---- errors
export const ERRORS = {
  list: 'Errors', new: 'new', sent: 'sent', none: 'No errors.', since: day => `No errors since ${day}.`, gone: 'This file is not there any more.', back: 'Errors', folder: 'Open folder', times: n => `${n} times`,
  copy: 'Copy for a report', copied: 'The report is copied. It holds no questions, no answers and no keys.', show: 'Show the file', delete: 'Delete', deleted: 'Deleted.', undo: 'Undo', file: 'The file', close: 'Close',
  privacy: 'A report holds no questions, no answers and no keys.', what: 'Show it', running: 'What was running', settings: 'Settings that are not Auto', allAuto: 'All of them are on Auto.', lines: 'Last lines',
};
