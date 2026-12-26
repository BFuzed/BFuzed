# Activity: statistics, requests, logs

What BFuzed has done: statistics, the last requests and the log. All of it is under **Activity** in the interface. Nothing here holds a prompt or a reply, and nothing of it leaves this computer unless you want to send a [report](reports.md).

## Statistics

How much you use it, who uses it most, and whether it is still as fast as it was.

- **Range**: today, 7 days, 30 days, 12 months, all, or two dates of your own. **All models** and **All clients** narrow everything on the page.
- **Chart**: tokens, requests or speed. Marks in the speed show where something changed: an update, another KV cache type, another level.
- **By client** and **By model**: requests, tokens, speeds; for models also how long they took to load. A click on a row shows only this one.

| Figure | How it is counted |
|---|---|
| tokens/s | the middle value of all replies with 50 tokens or more, as the client sees it |
| Prefill tokens/s | the same for the prompt, without what came from the prompt cache |
| TTFT | time to first token: from the arrival of the request to its first token |
| Cached | prompt tokens that did not have to be computed again |

**Try it** and the benchmark are not counted. **Rename** gives a client a name of your own. **Export CSV** saves what is shown. **Delete statistics** and the switch **Keep statistics** are at the bottom.

## Requests

The last 500, also from before a restart. The chart on top shows the last hour: who asked when, and what ran together.

A click on a request opens it:

| | |
|---|---|
| Time | prefill, time to first token, reasoning, output, speed, and how many draft tokens were accepted |
| Ran with | every setting with who set it: the client, a preset, you, or Auto |
| Asked for | the model name the client sent, when it was another one |
| Ended | how it ended, in words |

| It ended with | Means |
|---|---|
| Done | the model finished its reply |
| Tool call | the model asked the client to run a tool |
| Length limit | Max tokens was reached; the line says whose limit it was |
| The context is full | prompt and reply together reached the [Context length](settings.md#context-length) |
| The client closed the connection | the program stopped waiting, or somebody pressed stop there |
| Cancelled | you stopped it here |
| Refused | the server was paused, full, or did not allow it |
| Failed | the reason is beside it, with the error file |

## Log

Every line of the server and the engine, live, with a search. `Info` is the usual view; `Details` adds how the engine plans its memory and what it measures, `Warnings` and `Errors` leave the rest out. The current run or an earlier one, chosen by date. Every change of state is in it, with its reason.

Logs are kept for 30 days, at most 200 MB. **Settings**, **Checks and log** changes that or turns the log off. In the terminal, `--log-file <file>` writes one to a place of your own.

## Errors

When a model does not load, a request fails or the engine stops, a file is written with what happened, what was running, and the last lines of the log. The number beside **Activity** shows how many you have not looked at.

Each error says in one sentence what happened and has the button that helps. **Send** sends it to us, if you want to: [Help improve BFuzed](reports.md#send-one-error). **Copy for a report** copies it as text, with version, system, GPU, driver and the settings that are not Auto. It holds no prompts, no replies and no keys.
