// Words that stand in more than one place. The words of a place stand in its own words.js.

export const PLACES = { dashboard: 'Dashboard', models: 'Models', api: 'API', activity: 'Activity', settings: 'Settings' };

// the state of the engine
export const STATE = { none: 'No model', unloaded: 'Unloaded', loading: 'Loading', ready: 'Ready', working: 'Working', unloading: 'Unloading', paused: 'Paused', failed: 'Failed', updating: 'Updating', lost: 'No connection' };

// places that have an address but no word in the header
export const HIDDEN = { docs: 'Documentation' };

export const LOST = { gone: 'The server does not answer.', start: 'It may have been stopped. Start it again, and this page connects by itself.', windows: 'Double click on bfuzed.exe, or ', away: name => `The server ${name ? 'on ' + name + ' ' : ''}does not answer.`, again: 'This page tries again by itself and goes on where it was.', try: 'Try now', place: 'This place could not be opened: a file of the interface is missing or damaged.', reload: 'Load the page again', original: 'Use the original files', restart: 'BFuzed starts again.', update: 'BFuzed is being updated.' };

// what takes back a change that waits for running requests: the same words in the question, in the sentence of the Dashboard and in the menu
const STAY = { load: name => 'Stay with ' + (name ?? 'this model'), reload: () => 'Keep it as it is', unload: () => 'Keep it loaded', pause: () => 'Do not pause', stop: () => 'Keep it running', delete: () => 'Keep them' };
export const stay = (what, name) => (STAY[what] ?? (() => 'Not now'))(name);

// the key in the header says what a press brings
export const THEME = { light: 'Switch to light theme', dark: 'Switch to dark theme', words: 'theme dark light night day system colour color appearance' };

export const GATE = {
  title: 'This server asks for a key', manage: 'Enter the admin token', text: 'The API key is for using the model. The admin token is for managing the server, too.',
  field: 'API key or admin token', open: 'Open', remember: 'Remember this device', wrong: 'This is not the key. Try again.',
};
export const TOKEN = { title: 'Enter the admin token', text: name => `It stands on ${name || 'the computer of the server'}, under API, Manage from other devices.`, field: 'Admin token', open: 'Open', off: name => `Managing from other devices is turned off. It is turned on at ${name || 'the server'}, under API.` };
// what a screen reader hears when the state changes
export const HEARD = { none: () => 'No model.', unloaded: () => 'Unloaded.', loading: m => `${m} is loading.`, ready: () => 'Ready.', unloading: m => `${m} is being unloaded.`, paused: () => 'Paused.', updating: () => 'BFuzed is being updated.', lost: () => 'No connection to the server.' };
