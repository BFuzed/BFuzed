import { count, int, none, when, clock } from '../../base/format.js';

export const W = {
  engine: {
    noModel: 'No model yet', choose: 'Choose a model', download: 'Download a model', load: 'Load', again: 'Load again', resume: 'Resume', stop: 'Stop loading', change: 'Change model', unload: 'Unload', pause: 'Pause', pauseDownload: 'Pause',
    free: 'GB VRAM free', loaded: 'loaded', downloaded: 'downloaded', left: 'left', tokens: 'tokens/s', last: 'tokens/s, last request', prefill: 'tokens/s prefill', none: 'no request yet', at: t => 'tokens/s at ' + clock(t), about: 'about', spoken: 'tokens per second',
    saving: 'Saving conversations', lossless: 'lossless', context: (k, lossless) => lossless ? `${k}, lossless` : `${k} context`, stamp: (n, draft, vision) => `Context length ${int(n)} tokens. ${draft ? `Draft model ${draft}.` : 'No draft model.'}${vision ? ' Vision.' : ''}`, until: t => 'until ' + when(t), verifying: 'Verifying', downloading: 'Downloading', halted: 'Download paused', held: 'Download waiting',
    nothing: '0 tokens/s', rested: 'Nothing ran',
  },
  say: {
    test: 'your test question', benchmark: 'the benchmark',
    prefill: (n, who, left) => `Prefill${none(n) ? '' : ` of ${int(n)} tokens`} for ${who}${left ? `, about ${left} left` : ''}.`, reasoning: who => `Reasoning for ${who}.`, generating: who => `Generating for ${who}.`, tool: who => `Writing a tool call for ${who}.`,
    share: (n, each) => `${count(n, 'request')} share the GPU${each ? `, about ${each} tokens/s each` : ''}.`, another: n => `Prefill of another one${none(n) ? '' : `, ${int(n)} tokens`}.`, others: n => `Prefill of ${int(n)} prompts.`, refused: 'Requests are refused until then.',
    queued: { parallel: (n, max) => `${count(n, 'request is', 'requests are')} queued: ${int(max)} run at the same time.`, vram: n => `${count(n, 'request is', 'requests are')} queued until there is room in VRAM.`, ram: n => `${count(n, 'request is', 'requests are')} queued until there is room in RAM.`, change: n => `${count(n, 'request waits', 'requests wait')} for another model.`, alone: n => `${count(n, 'request waits', 'requests wait')} until the benchmark is finished.` },
    rest: t => `Nothing to do since ${when(t)}.`, runs: n => count(n, 'request is', 'requests are') + ' running.', quiet: 'No request is running.', never: 'No request yet.', next: (name, s) => s ? `The next request loads ${name} again, about ${s}.` : `The next request loads ${name}.`, hand: 'It stays unloaded until you load it.', wait1: '1 request waits until the model is loaded.', waits: n => `${int(n)} requests wait until the model is loaded.`, waitAny: 'Requests wait until the model is loaded.',
    pausedFor: (who, t) => `Paused for ${who} since ${when(t)}.`, pausedYou: t => `Paused by you since ${when(t)}.`, pausedUntil: t => `Paused until ${when(t)}.`, pausedKey: t => `Paused with the shortcut since ${when(t)}.`,
    ended: (t, n) => `The engine stopped unexpectedly at ${clock(t)}.${n ? ` ${count(n, 'request was', 'requests were')} cut off.` : ''}`, notLoaded: 'The model did not load: ', unloading: 'The model is being unloaded.', updating: 'BFuzed is being updated.', first: 'Download a model to start.', noModel: 'No model is on this computer.', chooseModel: 'Choose a model to start.', lost: t => `The figures are from ${clock(t)}.`,
    ready: 'BFuzed serves the model to the programs you use. Try it with one question, or connect a client.', coming: 'When it is finished, it is verified and loads by itself. You can close this window.', comes: 'When it is finished, it is verified. Then load it here. You can close this window.', halted: 'The download is paused. What is here already stays, also when BFuzed is closed.', found: name => `Found: ${name}.`,
    stopped: { no_gpu: 'BFuzed needs an NVIDIA GPU.', driver: 'The NVIDIA driver is too old.', nothing_fits: 'No model fits this computer.', offline: 'No connection to the internet.', blocked: 'No connection to the internet.' },
  },
  reason: { keep: 'Keep loaded', idle: 'Unload when idle', rule: 'Change this rule', games: 'Games', now: 'Change now', never: name => 'Never for this game' },
  elsewhere: { managed: name => `This server is managed on ${name || 'its own computer'}.`, enter: 'Enter the admin token' },
  requests: {
    title: 'Requests', last: 'Last requests', client: 'Client', of: (n, max) => `${int(n)} of ${int(max)} parallel`, queued: n => `${int(n)} queued`, more: n => `${int(n)} more`, all: 'All requests', none: 'Requests of your clients show here.', connect: 'Connect a client',
    today: t => !t || !t.requests ? '' : `Today: ${count(t.requests, 'request')}, ${int(t.output)} tokens generated${t.refused ? `, ${int(t.refused)} refused` : ''}`,
  },
  memory: {
    title: 'GPU and memory', actions: 'Actions', clear: 'Clear the prompt cache', load: 'Utilization', temperature: 'Temperature', power: 'Power', free: 'Free up VRAM', details: 'Details', less: 'Fewer details', about: 'clock, PCIe, CPU, prompt cache, verified weights', unused: 'not used', holders: 'Other programs in VRAM', rest: 'Windows and others',
    detail: { clock: 'Clock', pcie: 'PCIe', in: 'to the GPU', out: 'from it', cpu: 'CPU', disk: 'Read from the disk', cache: 'Prompt cache', ram: 'in RAM', drive: 'on disk', clear: 'Clear', verified: 'Weights verified', off: 'off', first: 'the first pass is running', passes: v => count(v.passes, 'pass', 'passes') + (v.damaged ? `, ${int(v.damaged)} not repaired` : v.repaired ? `, ${int(v.repaired)} repaired` : ', no errors') },
  },
  first: { connect: 'Meanwhile, connect your client', early: 'The address stays the same. A request that comes too early is told how far the download is.', clients: 'Connect a client', ask: 'Try it', files: 'Files', verified: 'verified', done: b => b + ' done' },
  notes: { more: n => `${int(n)} more`, less: 'Fewer', hide: 'Hide this note' },
};
