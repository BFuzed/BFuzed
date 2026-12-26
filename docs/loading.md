# Loading, unloading, pause

When a model loads, when it frees the VRAM, and what programs see in the meantime. By default, BFuzed needs no help: the first request loads the model, and an hour without requests unloads it.

## In three sentences

A model is loaded by you, by a request, or when BFuzed starts. It stays until you unload it or an hour without requests is over. **Pause** means: unloaded, and it stays so until you resume.

The line below the engine always says why the model is loaded or not, and what comes next: `Loaded for Open WebUI at 14:02 in 6.6 s. Unloads at 15:48 if no request comes.`

## Unload and pause

| | VRAM | The next request | Use it for |
|---|---|---|---|
| **Unload** | free | loads the model again | "I need the memory now" |
| **Pause** | free, and stays free | is refused with `503` | a game, a heavy program, an hour of quiet |

**Pause** lasts for an hour, for three hours, or until you resume. Resuming brings back the model that was loaded before.

If requests are running, BFuzed asks once: when they have finished, now, or not at all. Nothing automatic ever cuts off a running reply.

Conversations are kept: when the model comes back, a client can go on where it was. See [Prompt cache](settings.md#prompt-cache).

## Load

- **Load** loads the level used last. **Change model** offers the others, with the preset and the context length they get.
- From a fast SSD a model is ready 3 to 12 seconds after the click. The disk decides: the whole level is read, 17 to 53 GB. When there is RAM to spare, the next time is quicker, because the file is still there.
- **Stop loading** ends it at any time.
- A model that does not load says what is missing and what helps: another program holds the VRAM, a file is missing, a setting asks for too much. See [Troubleshooting](troubleshooting.md#the-model-does-not-load).

BFuzed does not try the same thing again and again. After a failure it waits until something has changed, or until you press **Load**.

## Requests that load a model

When no model is loaded, a request loads the one it names, or the last one. The request waits until then, and so do all others: many requests, one load.

A request that names another downloaded model gets it as soon as the running replies have finished. A model that is being used is not taken away at once:

- it stays while its client keeps asking, for 30 seconds if somebody else is waiting;
- then the other model has its turn.

So nobody waits longer than 30 seconds plus the replies that run. If two clients take turns with two models, a note on the Dashboard says how often the model changes, because each change costs a load.

A request never waits longer than ten minutes for a model. Then it gets `503`, and most programs try again.

## How long a model stays

After one hour without requests the model is unloaded, whoever loaded it. You can choose never, after each request, or any time from one minute to 24 hours.

- Only work counts. An open page, the tray, a list of models or a metrics reader neither load a model nor keep it.
- **After each request** waits ten seconds, because agents ask again after every tool call.
- A model that you loaded by hand and that nobody has asked yet stays at least 15 minutes.
- Fields such as `keep_alive` or `ttl` in a request are ignored: how long a model stays is your decision.

### Keep loaded

One click beside the time: this model stays until you unload it yourself. The rule stays as it is for the next time.

## Settings

All of them are in the interface under **Settings**, **Loading and unloading**. Above them is the whole rule in one sentence.

### When BFuzed starts

`--load-at-start` · `nothing`, `last`, or a level · Auto: Load nothing · from the next start on

Nothing is loaded, the last model, or a level that you choose, with a preset if you like. Nothing is the usual choice: the first request loads the model. `--model` on the command line wins for this start. When the last start ended in the middle of a load, nothing is loaded this time.

### Load on request

`--load-on-request` · on or off · Auto: on · applies at once

When no model is loaded, a request loads the one it names, or the last one. Off: requests are refused with `503` until you load a model.

### Requests may change the model

`--requests-change-model` · on or off · Auto: on · applies at once

A request that names another downloaded model gets it when the running ones have finished. Off: the loaded model answers, whatever the request names.

### Unload when idle

`--unload-after` · `never`, `request`, or 1 minute to 24 hours (`30m`, `4h`) · Auto: 1 hour · applies at once

The model is unloaded after this time without a request, and the next request loads it again. Its conversations are kept. An unused model that stays loaded holds all of its VRAM and keeps the GPU from resting. `request` unloads after each request, with ten seconds in between.

### Longest wait for a model

`--longest-wait` · 1 minute to 24 hours · Auto: 10 minutes · applies at once

How long a request waits until its model is loaded. Then it gets `503`, and the client can try again.

## What programs get

| Situation | A program gets |
|---|---|
| the model is loading or unloading | its reply, a little later. A stream gets keep-alive comments meanwhile |
| paused | `503` with `Retry-After`: `Paused on this computer.` |
| no model is loaded, and Load on request is off | `503`: `No model is loaded.` |
| it names a level that requests may not load | the loaded model answers |
| the model did not load | `503` with the reason, at once |
| the queue is full | `503` with `Retry-After` |
| the first model is still being downloaded | `503` with `Retry-After`, and how far the download is |

## Free up VRAM

**Free up VRAM** on the Dashboard shows all ways side by side, with how much each of them frees:

- **Unload** or **Pause**, as above.
- **Keep working with less**: the model gives back a part of its VRAM, as much as you say, and goes on, more slowly. With Qwen 4 35B, [Dynamic VRAM](settings.md#dynamic-vram) has to be on when the model loads. Muse Glimmer 1.5 30B frees VRAM automatically when another program needs it.
- **When a game starts** (Studio): BFuzed pauses, and loads the model again afterwards. See [Games](studio.md#games).
- **One key from everywhere** (Studio): [the shortcut](studio.md#the-shortcut).

## From the terminal

```sh
bfuzed status
bfuzed load qwen4-35b:6.59
bfuzed unload
bfuzed pause 3h
bfuzed resume
```

They speak to the BFuzed that runs on this computer. For scripts there are the same calls in the API: [Manage the server](api.md#manage-the-server).
