# Troubleshooting

Common problems, sorted by what you see. In most cases BFuzed itself says what happened and has the button that helps; this page is for the rest.

## Starting

### Windows protected your PC

Windows shows this for every program that has no code-signing certificate and that it does not know yet. Press **More info**, then **Run anyway**. How to make sure that your file is the right one: [Check a download](updates.md#check-a-download).

### Windows blocks it without "Run anyway"

Smart App Control of Windows 11 is on. It blocks every unsigned program that Microsoft does not know, and it has no exception for a single one. As long as it is on, BFuzed cannot run. You find it in **Windows Security**, **App & browser control**, **Smart App Control settings**; on an updated Windows 11 it can be turned on again later.

### Nothing happens, or the window closes at once

- The ZIP file was opened, but not unpacked. Unpack the whole folder first.
- A virus scanner has taken a file away. Look into its list, and unpack the package again.
- Start it in a terminal to read what it says: `bfuzed.exe serve`.

### No NVIDIA GPU, or the driver is too old

BFuzed needs a GeForce RTX 30, 40 or 50 and driver 580 or newer. `nvidia-smi` in a terminal shows both. A new driver comes from NVIDIA; restart the computer afterwards. GPUs of other makers do not work.

### The port is taken

Another program uses port 8816. BFuzed names it and offers the next free port. Clients then need the new address. See [The port](network.md#the-port).

### BFuzed is running already

One BFuzed runs from each folder. A second start opens the one that runs, instead of starting another one. To run two, unpack the package into a second folder; they share the GPU.

### The page does not open, or says "No connection"

The server is not running. On Windows the console window of `bfuzed.exe` has to stay open; Studio starts the server automatically. Look whether you typed `http://`, not `https://`. After another port was chosen the address has another number: `bfuzed status` tells it.

### The interface does not start after you have changed it

The interface is made of plain files that you may change: `Program/<version>/web`, with a `README.md` that says what is where. When one of them has an error, a sentence names the file, and **Use the original files** leads back. If you see nothing at all, open `http://127.0.0.1:8816/original` (with your port): it names the files that are not as they came with BFuzed, and puts the original ones back. What you have changed is kept in `UserData/edited`.

## Downloads

### The download does not begin, or stands still

- `huggingface.co cannot be reached`: open that address in your browser. If it does not open there, your network blocks it. You can get the files on another computer: [Download by hand](models.md#download-by-hand).
- A proxy: on Windows BFuzed uses the one in the settings of the system, on Linux the one in `HTTPS_PROXY`.
- The disk is full: BFuzed says how much is missing and goes on when there is room.
- `Arrived damaged twice`: the disk or the RAM of this computer may be at fault. Test the RAM.

A stalled download is never lost. It continues where it was, also after a restart.

### It takes very long

The PLE of Qwen 4 35B has 41 GB, whatever level you choose, but only once. Muse Glimmer 1.5 30B BFuzed4.46 is there soonest, with 17.8 GB in all. A [speed limit](settings.md#speed-limit) may be set.

## Models and files

### My model file does not show up

- It is still being copied: then the interface says so.
- It is not a BFuzed file. GGUF, safetensors of other models and EXL files do not work; they are listed under **Other files** with the reason.
- It is in a folder that BFuzed does not know: **Models**, **Add from disk**.
- Its drive is not connected.

### The PLE is missing

Qwen 4 35B needs it, once for all levels. Press **Download PLE**, or **Choose file** if you have it. It has to be the PLE of this model.

### A file is damaged

**Repair** fetches only the damaged parts. If it happens again, test the disk and the RAM of the computer.

## The model does not load

### VRAM is missing

Another program holds it: the message names the largest one. Close it and load again, or press the button at the message: **Use Auto** takes back settings of yours that ask for too much, and when there are none, a smaller level that you have is offered. A browser and other programs with windows take some VRAM, too. A smaller [Context length](settings.md#context-length) or [KV cache type](settings.md#kv-cache-type) needs less, and so does a smaller level.

### RAM is missing

A smaller level needs less. Close programs that hold much RAM. A [RAM limit](settings.md#ram-limit) that you set yourself may be too small.

`... more RAM than the system lets one program use`: what does not fit in VRAM has to stay in RAM all the time, and Windows allows that only for a part of it, 80% in new versions and half in older ones. A smaller level helps, or a newer Windows.

### It worked yesterday

A setting that you changed asks for too much: `7 custom` in the settings shows what differs from Auto, and the message offers a value that works. After an update you can [go back](updates.md#go-back).

## Speed

### It is slow

Look at the Dashboard first.

- **A part of the model is in RAM or is read from the disk.** The bar for VRAM and the line below the engine say so. Take a smaller level, close other programs that hold VRAM, or shorten the context. Muse Glimmer 1.5 30B becomes much slower as soon as it does not fit. Qwen 4 35B loses less: with 16 GB of VRAM it is about half as fast as with 32.
- **The PLE is on a slow disk.** Move it to an SSD: **Models**, menu of the file, **Move to another folder**.
- **Several requests run at once.** Each gets a part of the speed; together they are faster.
- **Two clients take turns with two models.** Each change costs a load. Let both use the same one, or turn off [Requests may change the model](loading.md#requests-may-change-the-model).
- **There is no draft model.** Download it under **Models**: [Draft model](models.md#draft-model).
- **The GPU is hot** and slows down. A note says so.

The [benchmark](settings.md#hardware-and-benchmark) shows whether it is as fast as it was.

### The first reply takes long

The model was not loaded: the request had to wait for it. Afterwards it stays for an hour. [Unload when idle](loading.md#unload-when-idle) can be longer, or never. A long prompt takes its time as well; the next message of the same conversation begins at once.

## Clients

### The program does not find the server

Compare the base URL letter by letter: `http`, not `https`; port 8816; with `/v1` at the end for the OpenAI API, without it for the Anthropic API. A program in Docker or WSL needs [another address](connect.md#from-another-device). If the program shows up under **API**, **Seen in the last hour**, it has reached BFuzed, and the reason stands there.

### 401, or "wrong API key"

An API key is set, and the program sends none or another one. Copy it from **API**. Behind a tunnel or proxy the key is needed on this computer as well.

### The context is full

Prompt and reply together are longer than the [Context length](settings.md#context-length). Raise it: it needs a reload and takes VRAM only as far as it is used. Coding agents need 128K or more. Tell the program the same number if it has a field for it.

### The answer is empty, or ends in the middle

The limit was reached: `Length limit` in the details of the request, with who set it. Reasoning counts, too. Raise the limit in the program, lower [Reasoning effort](settings.md#reasoning-effort), or set a [Reasoning budget](settings.md#reasoning-budget).

### 503

Not now: BFuzed is paused, no model is loaded, or the queue is full. The message says which. See [What programs get](loading.md#what-programs-get).

### Images are refused

[Vision](settings.md#vision) is off by default. Video also needs FFmpeg.

### My setting does nothing

Most programs send their own temperature and limits, and these win. The details of a request under **Activity** show each value and who set it. See [Why does my setting do nothing?](settings.md#why-does-my-setting-do-nothing)

### The replies look strange

- Temperature too high, or one of [More samplers](settings.md#more-samplers) left on: choose the preset **Auto**.
- A very small [KV cache type](settings.md#kv-cache-type) in a long conversation: go back to Auto.
- The program continues a raw text through `/v1/completions` instead of chatting.
- **Verify** the file, and leave **Verify weights in memory** on.

## Other devices

### They cannot reach BFuzed

1. **Network access** has to be on: [Let other devices in](network.md#let-other-devices-in).
2. The firewall of Windows or Linux has to let them in: [Firewall](network.md#firewall).
3. The device has to be in the same network. Guest networks of a router often keep devices apart.
4. Use the address that the interface shows, not `localhost`.

### 403, "does not know itself by the name"

The computer was asked for by a name that BFuzed does not know. Use its address, or [tell BFuzed the name](network.md#another-name-for-this-computer).

### They see everything, but cannot change anything

That is how it is meant: [Manage from other devices](network.md#manage-from-other-devices).

## While it runs

### The model is gone

Unloaded after an hour without requests, by you, or for a game. The line below the engine says which, and the next request loads it again.

### VRAM is still taken after unloading

Other programs hold it: the bar on the Dashboard names them. Windows itself and every window you see take some.

### The engine stopped unexpectedly

The next request loads the model again. If it happens three times in ten minutes, BFuzed waits for you. **Show the error** has the details. Common causes are a new or damaged graphics driver, an overclocked GPU, and faulty RAM.

### Damaged weights were repaired

BFuzed compares the model in memory with its checksums and found a difference. Once is no harm: it was repaired. If it happens again, test the RAM of the computer and take back any overclocking.

### Conversations have to be read from the start again

The [prompt cache](settings.md#prompt-cache) is full, was cleared, or another level or KV cache type is loaded. Some programs also change the beginning of their prompt with every message; then nothing can be reused.

## What the terminal says

After `error:` comes what happened and why, after `try:` what helps. What some of these lines mean in more words:

| It says | |
|---|---|
| `... not loaded: needs 11.8 GB of VRAM` | Weights that must be on the GPU, working memory and conversations do not fit into what other programs leave free. See [VRAM is missing](#vram-is-missing). |
| `2.1 GB of the model run from RAM` | The context leaves too little VRAM for the whole model, so a part of it is read from RAM for every token. That makes Muse Glimmer 1.5 30B much slower. A shorter `--ctx-size`, `--kv int8` or a smaller level brings it back onto the GPU. |
| `other programs need VRAM that this model cannot give up` | The GPU is full, and the model has given back what it can. Both are slow meanwhile. Close the other program, or load a smaller level. |
| `1.2 GB of VRAM free, 2.0 planned: another program took it` | A program took VRAM while the model was loading. If replies are slow, close it and load again, or set a [VRAM limit](settings.md#vram-limit). |
| `a read error in the model file was corrected` | A part of the file arrived damaged and was read again: what is loaded is right. Once is no harm. If it comes back, test the RAM, then the disk. |
| `the model file is damaged` | It does not match its checksums. **Repair** in the interface fetches only the damaged parts. See [A file is damaged](#a-file-is-damaged). |
| `verifying 24.2 GB` | The file is compared with its checksums as a whole, only at the first start with it. |
| `the last start ended while loading` | BFuzed or the computer went down in the middle of a load. So that this does not happen at every start, nothing is loaded automatically this time. `bfuzed load` tries again. |
| `reply ended early, its grammar allows no further token` | The program asked for a form, such as JSON, and the reply reached a place where this form allows nothing more. What is there fits the form. |
| `... does not mark forwarded requests` | Your proxy does not say for whom it asks. Whatever comes by it counts as another device and needs the API key. See [Tunnels and proxies](network.md#tunnels-and-proxies). |
| `... blocked for a while: wrong keys` | A device has sent several wrong keys and has to wait. See [The API key](network.md#the-api-key). |
| `browsers refuse port 6667` | Browsers never open some ports, because they belong to other services. Programs reach the API there; for the interface choose another port. |
| `no server is running` | `status`, `load` and the other commands speak to the server of the same folder, and there is none. `bfuzed serve` starts it. |
| `internal error` | A fault of BFuzed itself. `bfuzed report 12`, with the number of the error, shows what happened and sends it to us if you want. |

## Report a problem

**Send** beside an error is the quickest way: [Help improve BFuzed](reports.md#send-one-error). It tells us what went wrong and holds nothing of yours, so nobody can answer you either.

For an answer, write to us: **Settings**, **About and updates**, **Report a problem** copies a report and opens the page for it at GitHub. It holds version, system, GPU, driver, the settings that are not Auto, and the last lines of the log, but no prompts, no replies and no keys. Say what you did, what you expected, and what happened. Without an account at GitHub, send it to contact@bfuzed.com.
