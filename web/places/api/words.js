// Every word of the place API. The recipes themselves are docs/recipes.json, the same file the document "Connect a client" is made of.

export const CONNECT = {
  title: 'Connect a client', where: { here: 'On this computer', other: 'On another device' }, whereLabel: 'For a client', client: 'Client', shells: { powershell: 'PowerShell', cmd: 'Command Prompt', sh: 'Linux' }, shell: 'Terminal',
  closed: 'Other devices cannot reach this server.', allow: 'Allow it', anyWord: 'not needed, any word will do', ofServer: name => `the API key of ${name}`, name: 'Model name', nameNote: 'the level used last', names: n => `All names (${n})`,
  namesTitle: 'Model names', namesSay: 'What a client can send as the model. A name BFuzed does not know gets the loaded model.', nick: 'nickname', namesLink: 'Which of them requests may load', close: 'Close', failed: 'The recipes could not be read.', again: 'Try again', reading: 'Reading the recipes', room: (client, needs, now) => `${client} needs a context length of ${needs} or more, now ${now}.`, setRoom: n => `Set ${n}`, copyAll: 'Copy',
  nameHelp: ['A name BFuzed does not know gets the loaded model.', 'Context length, KV cache and unloading are set here, not by clients.'],
};
export const SEEN = {
  title: 'Seen in the last hour', nobody: 'No client has asked yet.', here: 'this computer', now: 'just now', requests: ['request', 'requests'], refused: 'Refused:', times: (n, since) => since ? `${n}\u00a0times since ${since}` : `${n}\u00a0times`, more: n => `Show all ${n}`, fewer: 'Show fewer', requestsAll: 'All requests', nameless: 'Unnamed',
};
export const ASK = {
  title: 'Try it', question: 'What can you do in one sentence?', field: 'Question', ask: 'Ask', stop: 'Stop', reasoning: 'Reasoning', reply: 'Reply', loads: (name, time) => `Loads ${name} first` + (time ? `, about ${time}.` : '.'), loading: p => p == null ? 'Loading' : `Loading ${p} %`, prefill: 'Prefill', thinking: 'Reasoning', writing: 'Generating',
  figures: (first, speed) => `First token after ${first}` + (speed ? `, ${speed} tokens/s` : ''), limit: ' It was cut off after 4,096 tokens.', cut: 'Cut off before its end.', stopped: 'Stopped.', nothing: 'The reply is empty.',
  none: 'No model yet.', get: 'Download a model', paused: 'Paused. Requests are refused until it resumes.', resume: 'Resume', unloaded: 'No model is loaded, and requests do not load one.', load: 'Load',
};
export const PORT = {
  title: 'Port', usual: 'The usual one.', own: 'Clients use this one.', free: n => `${n} is free. Clients need the new address.`, change: 'Change port', use: n => `Use ${n}`, next: n => ` ${n} is free.`, not: 'Not a port: 1 to 65535.', looks: 'Looking',
  help: ['The number at the end of the address. Programs have to use the same one.', 'When it changes, the running replies end on the old port and new requests go to the new one.', 'The last choice is kept, also one from the terminal: --port 8820, or --port default for the usual one, 8816.'],
  given: g => g.by === 'file' ? `This start came with a configuration file that names port ${g.port}. The same file sets ${g.port} again.` : `This start came with --port ${g.as}. The same command sets ${g.port} again.`,
  changed: n => `BFuzed uses port ${n} now.`, need: 'Clients need the new address:', copy: 'Copy the address', undo: 'Undo', ends: n => n === 1 ? '1 reply ends on the old port.' : `${n} replies end on the old port.`,
  // taken at the start
  field: 'Use this port', fieldNote: 'The next free one. Clients need the new address.', keep: 'Keep it from now on', keepNote: n => `Otherwise the next start tries ${n} again.`, start: n => `Start on port ${n}`, again: n => `Try ${n} again`, quit: 'Quit', open: 'Open that one', still: n => `${n} is still taken.`, vram: gb => `The other BFuzed uses ${gb} of VRAM.`,
};
export const ACCESS = {
  title: 'Who can reach it', network: 'Network access', networkHelp: ['Programs on this computer always reach the server. Here you decide about the other devices in your network, such as a laptop or a phone.', 'What comes through a tunnel or a proxy on this computer counts as another device.'],
  choices: { local: ['This computer only', 'Only programs on this computer reach the server.'], key: ['Local network, with an API key', 'Devices in your network reach it with the key. This computer goes on without it.'], open: ['Local network, without a key', 'Everybody in your network can use this GPU and see the names of your models.'] },
  keyTitle: 'API key', newKey: 'New key', ownKey: 'Set my own', keyChanged: 'New API key. Clients with the old one are refused from now on.', undo: 'Undo', askHere: 'Programs on this computer need it, too', needs: (names, many) => `${names} ${many ? 'need' : 'needs'} the key from now on.`,
  ownTitle: 'Set my own key', ownText: 'At least 8 letters, digits or signs, no spaces.', save: 'Save', cancel: 'Cancel',
  first: 'Let other devices in', firstText: 'Windows will ask now. Choose Allow.', firstMore: 'Whoever chooses Cancel there blocks other devices forever, and Windows does not ask again.', go: 'Go on', allowIn: 'Allow in Windows', copyLine: 'Copy',
  manage: 'Manage from other devices', manageOff: 'Other devices see the state and the API. Loading, settings, downloads and deleting stay on this computer.', manageOn: 'With the admin token they can do everything this page can.', manageOpen: 'Everybody in your network can change settings, download and delete models.', manageLocked: 'Only with access from the network.',
  token: 'Admin token', newToken: 'New token', tokenChanged: 'New admin token. Devices that have shown the old one need the new one.', askToken: 'Ask for the admin token', shown: n => n === 0 ? 'No device has shown it yet.' : n === 1 ? '1 device has shown it.' : `${n} devices have shown it.`, devices: 'Devices',
  offTitle: 'Do not ask for the admin token', offText: 'Everybody in your network can then change settings, download and delete models.', keepOn: 'Keep it on', turnOff: 'Turn off',
  devicesTitle: 'Devices that may manage', devicesSay: 'Each of them has shown the admin token once.', remove: 'Remove', removeAll: 'Remove all', lastSeen: time => `last ${time}`, none: 'No device.', close: 'Close',
  given: what => `From the command line (${what}). A change holds until the next start.`,
  addresses: 'Addresses', more: n => `${n} more`, fewer: 'Fewer', nobody: 'No other device has asked yet.', last: (name, time) => `Last: ${name}, ${time}.`, noNetwork: 'This computer is in no network at the moment.',
  phone: 'On your phone', scan: 'Scan it with the camera. The phone has to be in the same network.', mayManage: 'May manage', withKey: 'With the API key', holds: 'The code holds the admin token: whoever scans it can manage this server.', holdsKey: 'The code holds the API key: whoever scans it can use the model.', holdsNot: 'It opens the state and the API. The phone asks for the API key.', holdsOpen: 'It opens the state and the API.', copyAddress: 'Copy the address',
  elsewhere: name => `This server is managed on ${name || 'its own computer'}.`, there: 'Models, settings, port and network are changed there.', enter: 'Enter the admin token',
};
export const PATHS = {
  title: 'Endpoints and documentation', say: 'OpenAI, Anthropic, load and unload, health, metrics', path: 'Path', what: 'For', now: 'Now', works: 'works', first: 'loads the model', none: 'no model', paused: 'paused', off: 'off', turnOn: 'Turn on', copy: 'Copy example', copyThis: path => `Copy an example for ${path}`, docs: 'Documentation', docsSay: 'comes with the program and works without the internet', noV1: 'Both APIs answer without /v1, too.',
  groups: [
    ['OpenAI API', [['/v1/chat/completions', 'chat, tools, images, structured output'], ['/v1/responses', 'responses'], ['/v1/completions', 'text'], ['/v1/embeddings', 'embeddings'], ['/v1/models', 'the models requests may name']]],
    ['Anthropic API', [['/v1/messages', 'messages'], ['/v1/messages/count_tokens', 'counting tokens']]],
    ['This server', [['/v1/load', 'loads a model, for scripts'], ['/v1/unload', 'frees the memory'], ['/v1/pause', 'frees the memory and refuses requests'], ['/v1/resume', 'ends the pause'], ['/v1/status', 'what it does now'], ['/health', 'is it there? Never asks for a key'], ['/metrics', 'for Prometheus'], ['/tokenize', 'text to tokens'], ['/detokenize', 'tokens to text']]],
  ],
};
export const GATES = {
  websites: {
    title: 'Allow other websites', help: 'Off: only pages of this computer and browser extensions.', option: '--cors-origins', docs: 'cors-origin',
    more: ['Needed for web apps on other addresses that call the API directly from the browser. Programs do not need it. Other programs call this CORS.', 'An address on the list is also a name of this server: whoever has put it on the internet with a proxy adds its address here.'],
    choices: [['own', 'Off'], ['list', 'Only these'], ['any', 'Any website']], list: 'Addresses of the websites, one a line', example: 'https://chat.example.org', any: 'Every page you open in your browser could then use this model.',
  },
  listen: {
    title: 'Listen on', help: 'For computers in several networks.', option: '--host', docs: 'host', all: 'Auto: every network', proxy: 'Only a proxy on this computer',
    more: ['Other devices reach the server only by this address.', 'Behind nginx or Caddy on this computer: "Only a proxy on this computer". Nothing is open to the network then, and whoever comes by the proxy needs the API key.'],
  },
  proxy: {
    title: 'Behind a proxy', help: 'Treats every client as another device.', option: '--image-remote-only', docs: 'image-remote-only', on: 'Turn it on',
    more: ['For a proxy or a tunnel that does not say for whom it asks: then every request seems to come from this computer.', 'Tunnels and proxies that say so are recognized without it.'],
    before: ['Every client needs the API key then, and managing needs the admin token, on this computer, too. BFuzed makes both if there are none.', 'This browser stays signed in.'],
  },
};
export const MORE = { title: n => `${n} more`, say: 'queue size, max request size, other websites, unknown names, sampling, metrics ...' };
