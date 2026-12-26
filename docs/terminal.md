# Terminal and configuration file

Commands, options and the configuration file, for servers and scripts. Here the program is written `bfuzed`. In its folder type `.\bfuzed` in PowerShell, `bfuzed` in the Command Prompt, `./bfuzed` on Linux.

## The server

```sh
bfuzed serve
bfuzed serve qwen4-35b:6.59
bfuzed serve muse1.5-30b --port 8820 --unload-after 30m
bfuzed serve --no-ui
bfuzed --open
```

`bfuzed serve` starts the server and prints its address. Name a model behind it, and it is loaded at once; otherwise the first request loads one. `--no-ui` leaves the interface out. `--open` starts the server and opens the interface in your browser, as a double click on the program does.

Settings from the interface count here, too. An option on the command line wins over them for this start. The port goes further: `--port 8820` is kept for the next starts, too, as if you had [chosen it in the interface](network.md#the-port); `--port default` goes back to 8816.

### What it says

```text
BFuzed 1.1.0 listening on http://127.0.0.1:8816 (Ctrl+C to stop)
21:21:04 loading qwen4-35b:6.59
21:21:10 ready in 6.5 s: context 131,072, VRAM 28.0 of 31.8 GB, draft DFlash2
21:21:13 #1 Python: prompt 37, output 1,404 at 508 tok/s, first token 0.07 s, total 2.8 s
21:21:15 #2 Python: prompt 10,574 at 13,693 tok/s, output 537 at 480 tok/s, first token 0.77 s, total 1.9 s
21:21:17 #3 Python: prompt 10,569 (10,240 cached), output 557 at 419 tok/s, first token 0.12 s, total 1.5 s
21:21:18 #4 curl: client disconnected, prompt 30, output 375
stopping, saving conversations (Ctrl+C again: stop now)
stopped
```

Each request gets one line when it has ended: its number and the program that sent it, the tokens of the prompt with the speed of reading them, the tokens of the output with the speed of writing them, the time to the first token and in all. `cached` tokens came from the [prompt cache](settings.md#prompt-cache). Prompts and replies are never shown.

After an hour without requests it says `unloaded qwen4-35b:6.59 (idle 1 h)`, and the next request loads the model again.

`warning:` and `error:` mark what needs a look, and `try:` says what helps. What such a line means in more words: [Troubleshooting](troubleshooting.md#what-the-terminal-says).

`Ctrl C` ends the server in order: conversations are kept, downloads go on at the next start. Replies that are still being written are cut off.

## Commands for a server that runs

| Command | |
|---|---|
| `bfuzed status` | what it does, why, and what comes next; `--json` for scripts |
| `bfuzed load qwen4-35b:6.59` | loads this level; without a name the last one |
| `bfuzed unload` | frees the memory; the next request loads the model again |
| `bfuzed pause 3h` | frees the memory and refuses requests; without a time until `resume` |
| `bfuzed resume` | ends the pause and loads what was loaded before |
| `bfuzed download qwen4-35b:6.59` | downloads this level and what it needs |
| `bfuzed stop` | ends the server in order |
| `bfuzed report 12` | shows the report about this error, and sends it when you say yes: [Help improve BFuzed](reports.md#send-one-error) |

They speak to the server that runs in the same folder. When requests run they ask what to do; `--now` cancels the requests. Only `report` works without a server, too.

## Chat and single replies

```sh
bfuzed run qwen4-35b:6.59
bfuzed run qwen4-35b:6.59 "Write a haiku about GPUs."
bfuzed run -p "Write a haiku about GPUs."
bfuzed run --prompt-file question.txt --max-tokens 500 > answer.txt
```

With a model alone `run` is a chat in the terminal, with a question behind it one reply. Without a name it takes the model that is there. `/reset` starts a new conversation, `exit` leaves. The answer goes to the standard output; reasoning, speed and everything else go to the standard error, so that a file gets the answer alone.

`run` loads a model of its own. While a server runs with a model, there may not be enough VRAM for both.

## Options

What the engine and the server do can be set here as well: each option is listed with its setting in [Settings](settings.md). The interface shows your settings as a command that you can copy: **Settings**, **Command line**.

`bfuzed --help` shows the common options, `--help all` every one, and `--help kv` those that have to do with a word.

`--port 8820` and `--port=8820` are the same. What is on or off is on when the option stands alone, and off with `--no-` in front of its name: `--no-ui`. Sizes are given in GB (`24`), in MB (`512MB`) or as a share (`75%`), times as `90s`, `30m` or `4h`, tokens as `131072` or `128K`. A word that is not known, or a value that makes no sense, ends the program with a line that says what is wrong.

### Names from other programs that work here, too

| Here | The same |
|---|---|
| `-m, --model` | `--model-path` |
| `-c, --ctx-size` | `--context-length`, `--max-model-len`, `--max-context` |
| `-n, --max-tokens` | `--n-predict`, `--predict`, `--max-new-tokens` |
| `--temp` | `--temperature` |
| `--reasoning` | `--thinking` |
| `--reasoning-budget` | `--thinking-budget` |
| `--parallel` | `-np`, `--max-num-seqs`, `--max-running-requests`, `--max-concurrency` |
| `-a, --alias` | `--served-model-name`, `--model-id` |
| `--gpu` | `--device` |
| `--model-draft` | `-md`, `--draft-model`, `--spec-draft-model` |
| `--spec` | `--spec-type` |
| `--draft-max` | `--draft-tokens`, `--spec-draft-n-max` |
| `-b, --batch-size` | `-ub`, `--ubatch-size` |
| `--ui` | `--webui`, `--no-webui` |
| `--cors-origins` | `--allowed-origins` |
| `--lora` | `--lora-scaled` |

The usual values work, too: `--ctx-size 0` and `--parallel -1` are Auto, `--seed -1` is a new one each time.

An option that means something else in another program is not guessed: for `-ngl`, `-ctk` or `--keep-alive`, for example, BFuzed names its own option that does this.

## Options of the terminal alone

### Model

`-m, --model` · a level, a file name or a path

The model to load: `qwen4-35b:6.59`, or only `6.59`; the name of the file and its path work as well. What belongs to the file is looked for beside it and in the known folders. Not needed when there is only one level on the computer.

### Model name

`-a, --alias` · Auto: `qwen4-35b`, `muse1.5-30b` · applies at once

Another name for the loaded model in the API, in place of its official one. A [nickname](models.md#names-in-the-api) of one level is given in the interface.

### Tokenizer

`--tokenizer` · a file · Auto: comes with BFuzed

The file that turns text into tokens. Only for a tokenizer of your own.

### PLE

`--ple` · a file · Auto: found by itself · Qwen 4 35B only

The [PLE](models.md#ple), when it lies where BFuzed does not look.

### DFlash2 draft model

`--model-draft` · a file · Auto: found by itself

The [draft model](models.md#draft-model), when it lies where BFuzed does not look.

### Server

`bfuzed serve`

`bfuzed serve` starts the server with the interface and prints its address. It opens nothing. A model may stand behind it.

### Open the interface

`--open`

Starts the server and opens the interface in your browser. A double click on the program does the same.

### Interface

`--ui` · on or off · Auto: on

`--no-ui` is the same server without the interface: only the API.

### Folder of the user

`--home` · a folder · Auto: the folder of BFuzed

The folder that holds `Models` and `UserData`. For a program folder that cannot be written to, for a service, or for several servers on one computer. The environment variable `BFUZED_HOME` does the same.

### Options from a file

`--config` · a file

Takes options from a [configuration file](#configuration-file). Options on the command line win over it.

### API key file

`--api-key-file` · a file

Takes the API key from the first line of a file, so that it does not show in the list of running programs.

### Admin token

`--admin-token` · 8 to 200 characters, no spaces

Other devices manage the server with this token. Meant for a computer without a screen: it also turns `--manage` to `token`. See [Manage from other devices](network.md#manage-from-other-devices).

### Admin token from a file

`--admin-token-file` · a file

The admin token from the first line of this file, so that it does not show in the list of running programs.

### Chat in the terminal

`bfuzed run`

`bfuzed run` with a model is a chat in the terminal, and so is `bfuzed` without any word. `/reset` starts a new conversation, `exit` leaves.

### Prompt

`-p, --prompt` · text

One prompt, one reply, then the program ends. The reply goes to the standard output, everything else to the standard error. `bfuzed run <model> "<question>"` does the same.

### Prompt file

`-f, --prompt-file` · a file

The same as `--prompt`, with the text of a file.

### System prompt from a file

`--system-prompt-file` · a file

The text of this file becomes the [system prompt](settings.md#system-prompt).

### Raw prompt

`--raw`

The text goes to the model as it is, without the chat template, to be continued.

### Sampling preset

`--sampling` · `thinking`, `nonthinking` or `greedy`

Several values under one name: `thinking` is temperature 1.0, Top-p 0.95 and Top-k 20; `nonthinking` is 0.7, 0.8, 20 and presence penalty 1.5; `greedy` is temperature 0. The other options change single ones.

### Reasoning on or off

`--reasoning` · `on` or `off`

The short form of `--reasoning-effort`: `off`, or `on` for the effort the model has by itself.

### Token ids only

`--tokenize-only`

Prints the token ids of the prompt and ends. The model is not loaded.

### Log of this run

`--log-file` · a file · Auto: none

Writes everything the program says into this file. Without a file name it makes one in the log folder.

### Log level

`--log-level` · `error`, `warning`, `info` or `debug` · Auto: `info`

How much the terminal shows: `error` and `warning` leave the rest out, `debug` is the same as `--verbose`. The [log](activity.md#log) keeps everything, whatever is shown.

### Help

`-h, --help`

Prints the common options, with `all` every one, with a word those that have to do with it.

### Options as JSON

`--help-json`

Prints the same list for scripts: every option with its title, its limits, its values and its other names.

### Version

`--version`

Prints the version.

## Configuration file

For a server that is set up by files. It holds the same options without the dashes:

```json
{
  "port": 8816,
  "unload-after": "30m",
  "models-dir": "/data/models",

  "models": {
    "qwen4-35b": { "ctx-size": 131072, "kv": "bfuzed16/8", "temp": 0.6 },
    "muse1.5-30b": { "ctx-size": 65536 }
  }
}
```

```sh
bfuzed serve --config bfuzed.json
```

- What stands outside of `models` holds for the whole server and for every model that knows the option. What stands at a model holds for all of its levels.
- An option without a value takes `true` or `false`, one that may be repeated takes a list.
- Relative paths begin at the folder of the file. `//` starts a comment.
- An API key is not read from this file. Name a file with it: `"api-key-file": "key.txt"`.
- The file is checked before anything starts. The message names the line that is wrong.

The command line wins over the file, and the file wins over the interface: a row that takes its value from there says so.

## Where things lie

`Models` and `UserData` are beside the program. If it cannot write there, or is in a system folder (`C:\Program Files`, `/usr`, `/opt`), they are in `%LOCALAPPDATA%\BFuzed` on Windows and in `~/.local/share/bfuzed` on Linux. `--home` or `BFUZED_HOME` names another place. **Settings**, **Folders and downloads** shows the one in use.

## Environment variables

| Variable | |
|---|---|
| `BFUZED_HOME` | the folder that holds `Models` and `UserData` |
| `XDG_DATA_HOME` | Linux: instead of `~/.local/share` |
| `HTTPS_PROXY`, `NO_PROXY` | Linux: the proxy for downloads and updates. On Windows the settings of the system count |
| `CUDA_VISIBLE_DEVICES` | hides GPUs from BFuzed, as from every program that uses CUDA |
| `NO_COLOR` | set to anything: `warning:` and `error:` without color |

## Exit codes

| Code | |
|---|---|
| 0 | it ended as it should |
| 1 | it could not go on, and said why |
| 2 | a word on the command line or in the configuration file is wrong |
| 3 | the port is taken, and nobody was there to ask |
