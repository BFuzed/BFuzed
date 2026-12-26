# Help improve BFuzed

What you can send us, what it looks like, and how to stop. BFuzed sends nothing by itself until you choose it. What it is for: we see which GPUs and levels run well, and which errors people run into.

Nobody can tell who sent it, not even us, and reports are passed on to nobody. You can read every report word for word and delete all of them, at any time.

## Choose

In the interface: **Settings**, **About and updates**, **Help improve BFuzed**.

| | In a terminal | |
|---|---|---|
| **Off** | `bfuzed --reports off` | the default |
| **Errors only** | `bfuzed --reports faults` | a report when something fails, at most five a day |
| **Errors and performance** | `bfuzed --reports all` | the same, and a summary of each day, which is made from the statistics: none while [Keep statistics](settings.md#keep-statistics) is off. For a GPU that is little known, now and then the clean log of a day |

When you have used BFuzed for the first time, it asks with a small window in the corner of the interface, or, in a terminal, with one line after the first model that is ready. In the window **Yes, help** stands for **Errors and performance**. **Not now**: it asks again after 7 days, then every 30 days. **Do not ask again**: never. The line in the terminal counts like **Not now**; `bfuzed --reports off` answers it for good.

The choice holds until you change it, wherever you have made it; behind `serve` the option counts for that start only. Nothing from before your yes is sent: no earlier error, no earlier day. The first summary tells of the whole day on which you said yes.

A report goes while BFuzed has nothing to do, never while a request runs or a model loads. Without a connection it tries again at the next start or a day later, for a week.

## Send one error

Every error has a button **Send**, also while reports are off. The first time you see the text before it goes. It sends this one error and changes nothing about your choice. **Sent** then opens the text that went.

In a terminal the line behind an error of BFuzed itself holds the call, ready to copy:

```sh
bfuzed report 12
```

It shows the text and asks `Send? [y/N]`; with `--yes` it does not ask. Without a number it lists the newest errors.

## See it, delete it

Under **Settings**, **About and updates**, **What leaves this computer**:

- **What is sent** shows each kind of report as it would go now, word for word.
- **Sent reports** lists the last 200, and opens each. The copies are in `UserData/reports`.
- **Delete what I sent** deletes them here at once, and where they went within the hour. Your choice stays as it is.

Where the reports are kept, for how long, and what is never in them: [What leaves this computer](privacy.md#reports).

## What a report looks like

Every report is a plain text. It begins with the same lines about the computer. The computer in these examples is made up. The rest is from a real day.

### An error

```text
BFuzed report 1
kind: fault
number: 7f3a9c21d04e
version: 1.1.0 windows-studio
system: Windows 11 26100
gpu: RTX 5090, 32 GB, driver 581.57, PCIe 5 x16
gpu: RTX 3060, 12 GB, driver 581.57, PCIe 4 x4
cpu: 16 cores, AVX2
ram: 96 GB
drive: 6.2 GB/s
day: 2026-12-26
fault: out of VRAM
level: qwen4-35b:6.59
state: loading

  Setting: Temperature = 0
  Setting: System prompt = set
  Setting: Context length = 64K
  Setting: VRAM limit = 2 GB

Error: Not enough GPU memory to start: --vram allows 2.0 GB, needs at least 3.3 GB

The last lines before it
+0.0 s  BFuzed 1.1.0 listening on <address>
+0.0 s  port 8892 saved for the next starts (--port default: 8816)
+0.0 s  no model installed: bfuzed download qwen4-35b:6.59, or open the address
... 175 more lines ...
+44.0 s    [memory] the engine holds 3.28 GB of the card by the runtime's count, 3.28 by the system's
+44.0 s  Error: Not enough GPU memory to start: --vram allows 2.0 GB, needs at least 3.3 GB
+44.0 s  Options: a larger --vram | a shorter --ctx-size | --kv int8 | a smaller level
+44.2 s  ERROR    qwen4-35b:6.59 not loaded: needs 3.3 GB of VRAM, --vram allows 2.0 GB
+44.2 s  Not enough GPU memory to start: --vram allows 2.0 GB, needs at least 3.3 GB
```

### The summary of a day

```text
BFuzed report 1
kind: summary
number: 7f3a9c21d04e
version: 1.1.0 windows-studio
system: Windows 11 26100
gpu: RTX 5090, 32 GB, driver 581.57, PCIe 5 x16
gpu: RTX 3060, 12 GB, driver 581.57, PCIe 4 x4
cpu: 16 cores, AVX2
ram: 96 GB
drive: 6.2 GB/s
day: 2026-12-26
level: qwen4-35b:6.59
level: muse1.5-30b:4.46

Worked for a few minutes

qwen4-35b:6.59
  Loads: 1, 5.20 s
  Loads that failed: 1
  Context: 65,536 tokens
  Requests at once: up to 8
  Memory taken: 28.0 GB VRAM, 10.4 GB RAM
  Setting: Temperature = 0
  Setting: System prompt = set
  Setting: Context length = 64K
  Requests: 10
    finished: 9
    refused: 1
  Prompt: middle 60 tokens, one in ten above 11,847 tokens, largest 11,955 tokens
  From the prompt cache: 48 % of the prompt tokens
  Prefill: 14,115 tokens/s
  First token: middle 0.15 s, one in ten above 0.48 s, slowest 0.85 s
  Output of a reply alone: middle 547 tokens/s, one in ten below 352 tokens/s, one in ten above 571 tokens/s, 5 replies
  Output of a reply with 2 to 4 at once: middle 215 tokens/s, one in ten below 187 tokens/s, one in ten above 293 tokens/s, 4 replies
  Drafted tokens that were kept: 73 %

muse1.5-30b:4.46
  Loads: 1, 3.67 s
  Context: 1,048,576 tokens
  Requests at once: up to 64
  Memory taken: 13.2 GB VRAM, 3.0 GB RAM
  Requests: 1
    finished: 1
  Prompt: 174 tokens
  From the prompt cache: 0 % of the prompt tokens
  First token: 0.08 s
  Output of a reply alone: 369 tokens/s, 1 reply
  Drafted tokens that were kept: 26 %

Warnings and errors
  once: ERROR  qwen4-35b:6.59 not loaded: needs 3.3 GB of VRAM, --vram allows 2.0 GB
```

### The clean log of a day

```text
BFuzed report 1
kind: log
number: 7f3a9c21d04e
version: 1.1.0 windows-studio
system: Windows 11 26100
gpu: RTX 5090, 32 GB, driver 581.57, PCIe 5 x16
gpu: RTX 3060, 12 GB, driver 581.57, PCIe 4 x4
cpu: 16 cores, AVX2
ram: 96 GB
drive: 6.2 GB/s
day: 2026-12-26
level: qwen4-35b:6.59
level: muse1.5-30b:4.46

+0.0 s  BFuzed 1.1.0 listening on <address>
+0.0 s  port 8892 saved for the next starts (--port default: 8816)
+0.0 s  no model installed: bfuzed download qwen4-35b:6.59, or open the address
+0.5 s  loading qwen4-35b:6.59
... 87 more lines ...
+5.7 s  Ready in 4.9 s: 25.5 GB in VRAM, context 65,536 tokens, draft model DFlash2.
+5.7 s  ready in 5.2 s: context 65,536, VRAM 28.0 of 31.8 GB, draft DFlash2
+9.4 s  #1: prompt 62, output 2,034 at 571 tok/s, first token 0.08 s, total 3.6 s
+13.6 s  #2: prompt 61, output 2,263 at 547 tok/s, first token 0.08 s, total 4.2 s
+16.2 s  #3: prompt 58, output 1,441 at 569 tok/s, first token 0.07 s, total 2.6 s
+18.6 s  #4: prompt 11,955 at 14,119 tok/s, output 535 at 345 tok/s, first token 0.85 s, total 2.4 s
+20.9 s  #5: prompt 11,948 (11,776 cached), output 803 at 364 tok/s, first token 0.11 s, total 2.3 s
+21.4 s  [batch-draft] t=18 s: rounds of several requests drafted 6 (16.0 rows a round), one row a request 0, drafted cycle 14.60 ms | drafts of 4: 1.015 ms (1) | lookup: no proposal 15, first token differs 1, drafter better 8, taken 0 | slot 0: 6 cycles AL 3.67 acc 6/6 5/6 4/5 | slot 1: 6 cycles AL 3.50 acc 6/6 5/5 3/3 | slot 2: 6 cycles AL 3.67 acc 6/6 4/5 4/4 | slot 3: 6 cycles AL 4.00 acc 6/6 5/5 4/5 |
+25.6 s  [server] request 20 (slot 0): 283 drafted batch cycles, AL 2.91, acceptance by position 1:0.80 2:0.80 3:0.87; prompt lookup 2 of them, 4 of 4 drafts committed (batch rounds drafted 283, one row a request 0)
+25.6 s  #7: prompt 57, output 823 at 181 tok/s, first token 0.15 s, total 4.7 s
+25.9 s  [server] request 21 (slot 1): 298 drafted batch cycles, AL 3.13, acceptance by position 1:0.83 2:0.84 3:0.89; prompt lookup 11 of them, 34 of 48 drafts committed (batch rounds drafted 298, one row a request 0)
+25.9 s  #6: prompt 58, output 934 at 199 tok/s, first token 0.23 s, total 4.9 s
+27.4 s  [server] request 27 (slot 3): 407 drafted batch cycles, AL 3.43, acceptance by position 1:0.80 2:0.84 3:0.86; prompt lookup 16 of them, 70 of 90 drafts committed (batch rounds drafted 407, one row a request 0)
+27.4 s  #9: prompt 60, output 1,395 at 232 tok/s, first token 0.39 s, total 6.4 s
+27.4 s  [server] request 24 is alone: it moved from slot 2 to the primary slot after 1477 tokens and continues with the drafter (4.0 ms, move 1 of 2)
+29.0 s  [server] request 24 after its move to the primary slot: 1007 tokens in 1672 ms (602.2 tok/s), drafted cycles 223, AL 4.50, acceptance by position 1:0.81 2:0.91 3:0.99 4:0.97 5:0.98 6:0.96 7:0.96
+29.0 s  [server] request 24 (slot 0): 407 drafted batch cycles, AL 3.63, acceptance by position 1:0.84 2:0.85 3:0.89; prompt lookup 8 of them, 19 of 36 drafts committed (batch rounds drafted 407, one row a request 0)
+29.0 s  #8: prompt 57, output 2,484 at 320 tok/s, first token 0.31 s, total 8.1 s
+29.0 s  #10: 404, not here
+29.1 s  #11: 400, too long
... 73 more lines ...
```

## The first lines

| Line | |
|---|---|
| `number` | random, drawn anew every month, so that we count one computer once and you can delete what you sent |
| `version` | the version of BFuzed, and Windows, Studio or Linux |
| `system` | Windows and its build, or Linux and its kernel |
| `gpu` | each card with VRAM, driver and the way it is connected |
| `cpu`, `ram`, `drive` | the number of cores and what they can do, the size, how fast the drive of the models reads |
| `day` | the day, never the time |

A setting that is not Auto is told with its value only when that is a figure or one of its own words. A text, a folder, an address, a list or a key is only named: `System prompt = set`.

## The clean log

Beside its log BFuzed writes a second one that holds nothing of yours. Each line is a sentence of the program, and only three kinds of things may be put into it.

- **Figures**: sizes, times, speeds, counts.
- **Words of the program itself**: the name of a level, of a setting, of a GPU.
- **Reasons**: why something failed, in the words of the program. The names in it, of a file or a folder, are replaced by their kind.

In place of everything else only its kind is written: `<folder>`, `<file>`, `<address>` or `<text>`. The names of clients are left out. A line of another program, such as the driver, becomes `<line of another program>`.

In front of each line stand seconds, counted from the start or from the first line of a new day, never the time of day. By itself the log adds three kinds of lines: which version began, a new day (`-- 2026-12-27 --`), and `-- started again --`.

It is in `UserData/logs/clean`, also while reports are off. Then it stays on your computer.

## Every sentence it can hold

This list is made from the source code of this version by a program that stops at a sentence it cannot read, so nothing is missing in it. `#` is a figure, `{word}` and `{text}` are words of the program itself, `[a | b]` is one of these, `{reason}` says why something failed, without the names in it. `<...>` marks a place where something else would stand: the clean log says there only what kind of thing it was.

### Errors

**Server**

```text
Error: {reason}
Error: internal error
{reason}
<...>
No error <...>[; the newest: | .]
cannot listen on the new address ({word}): <...>
##: #, {reason}
Port # cannot be opened again ({word}): <...>
{text}<...>{reason}{text}<...>
{text} failed: {reason}
A file named on the command line cannot be used. <...>
{text}<...>{text}
{word} cannot be started again. {reason}
```

**Program and system**

```text
--firewall expects allow or remove, got '<...>'
{reason}
```

**Requests**

```text
{text} cannot be loaded: <...>
##: 500, {reason}
A request failed ({text}): <...>
```

**Loading and memory**

```text
Error: internal error
A damaged weight in memory could not be repaired: load the model again; if it repeats, test the RAM
A damaged weight in memory could not be repaired ({reason}): load the model again; if it repeats, test the RAM
A damaged weight in the second GPU could not be repaired: load the model again
```

**Calculations on the GPU**

```text
ExpertPool::plan_window: unsupported arguments (T=# layer=# max_installs=# rows=#)
win_combine_peer: T must be 1..8 (got #)
[prefill] attention union scratch too small (# < # words)
dense4_gemv: unsupported cols=# argmax=#
dense4_gemv: T must be 1..8 (got #)
FATAL: BCryptHash(SHA256) failed
[hc-comp] decode scratch too small (# > #)
FATAL: WeightMatrix: no access path for codec # ({reason}) in this build: not available yet
FATAL: WeightMatrix: {reason}: {reason}
win_experts: the window scratch has no EXL3 workspace
win_experts: EXL3 launch failed: {reason}
win_experts: T must be 1..# (got #)
win_experts: unsupported ExpertCodec #
win_gdn_seg: conv1d must be a raw BF16 matrix
win_gdn_seg_window: conv1d must be a raw BF16 matrix
{reason}: T must be 1..# (got #)
gdn window: {reason} must be a raw BF16 matrix (codec #)
win_gdn_outproj: need a [2048, 4096] Dense16, RawOrderBf16 or BFuzedQ matrix (codec #)
win_gemv: unsupported cols=# for a page-order codec
win_gemv: unknown codec #
window op: T must be 1..8 (got #)
win_hc: HcSync allocation failed
win_hc: down/up/inject must share one codec (Hcc13 or RawBf16)
win_hc: T must be 1..# (got #)
win_final_lm: lm_head must be Dense16, RawOrderBf16 or BFuzedQ with # columns
window: default scratch allocation failed
win_shared_gateup: unsupported codec #
launch_gemv_mma: T must be 1..8 (got #)
win_gdn_outproj: T must be 1..8 (got #)
win_shared_gateup: T must be 1..# (got #)
win_router_plan: unsupported arguments (T=# layer=# rows=#)
win_shared_gateup: gate and up must share one codec
win_shared_gateup: unsupported codec (#)
win_combine: T must be 1..# (got #)
win_ple_seg: rows must be 1..# (got #)
win_ple: T must be 1..8 (got #)
win_qsa_seg: the norm vectors must be raw BF16
win_qsa_index_seg: bad window (rows #, segments #, t_max #)
win_qsa_index_seg: unknown KV dtype #
win_qsa_attend_seg: unknown KV dtype #
win_qsa_mtp_index_seg: bad pass (rows #, segments #)
win_qsa: the norm vectors must be raw BF16
win_qsa: unknown KV dtype #
win_qsa: KV dtype # (keys and values in forms of their own) needs the tiered layout
win_qsa: T must be 1..8 (got #)
```

### Warnings

**Server**

```text
{text}: only for {word}, no effect here
<...>
{reason}
<...> blocked for a while: wrong keys
<...> does not mark forwarded requests; its clients count as other devices
--cors-origins: ignored '<...>', expected an address like https://example.com
benchmark not saved: {reason}
The next start is on port # again: {reason}
list of downloads not saved: {reason}
speed limit of downloads not saved: {reason}
download of {text} stopped: {reason}
{text} not loaded ({text}): <...>
The last start ended while loading {text}; it is not loaded automatically this time.
nicknames and use of the levels not saved: {reason}
{word} not [moved | verified]: {text}
{word} is damaged ({text})
{word} is damaged, repairing it
{word} is damaged
{word} has no errors on the drive; if it fails to load again, test the RAM
{word} not verified: {text}
{word} not deleted: {text}
{text} not loaded again ({text}): <...>
browsers refuse port #; the API works, the interface does not
The preset <...> could not be used: {reason}
Statistics not saved, kept in memory: {reason}
state of the updates not saved: {reason}
BFuzed {text} [did not start | not installed], {text} is running again: {reason}
BFuzed {text} not installed: {reason}
update failed: {reason}
no restore point before the update: {reason}
settings of the earlier version not restored: {reason}
```

**Program and system**

```text
{reason}
The log of this run cannot be written any more: its drive is full or gone. It goes on as soon as there is room.
```

**Requests**

```text
No conversations are kept after a restart: {reason}; --prompt-cache-dir names another folder
No API key: anybody who reaches <...> can use the model (--api-key)
```

**Loading and memory**

```text
No answer from the drive with '<...>' (# GB) for 2 minutes; the start ends as soon as it answers
A read error in the model file was corrected; if it repeats, test the RAM
# GB of VRAM free, # planned: another program took it. If replies are slow, lower --vram.
--dynamic-vram is not supported by this GPU or driver
A reply ended early, its grammar allows no further token
A damaged weight in memory was repaired from the model file; if it repeats, test the RAM
Other programs need VRAM that this model cannot give up; replies are slower meanwhile
{reason}
--fast-prefill has no effect with BFuzed16
--fast-decode has no effect with BFuzed16
# GB of the model run from RAM; a shorter --ctx-size or --kv int8 is faster
The second GPU is not used: {reason}
The weights in memory are not checked: {reason}
A damaged weight in the second GPU was repaired from the model file
```

### What it says

**Server**

```text
loading {text}
ready in # s: {text}
{text}
A chat: write a message and press Enter. /reset starts a new conversation, exit leaves.
A new conversation.
try: {text}
<...> [W]ait, stop it [n]ow, or [c]ancel?
<...>
#  <...>  <...><...>
no errors on this computer
newest errors:
to report one: <...>
already sent[nothing | :]<...>
not sent; --yes sends it without asking
This is all that is sent. Send? [y/N]
not sent
sent[nothing | ; a copy:]<...>
nothing is sent, and you are not asked again
thank you: [errors | speeds and errors] are sent from now on (<...>: stop)
{word}
websites that may use the server: <...>
firewall: {reason}
<...> (<...>) signed in with the [admin token | API key]
<...> (<...>) can no longer manage the server
##: preset '<...>' not found, ignored
##: {text}
##: cut off, the engine stopped
listening on port #[nothing | for this network] now
downloaded {text}
{text}<...>{reason}{text}<...>
original files of the interface restored ({text})[nothing | , yours are in]<...>
BFuzed is removed, the folder <...> can be deleted
{text}<...>{text} Use # instead? [Y/n or a number]
{text}<...>{text} Which one instead? [a number, or n]
{word} is running already: <...>
no model loaded: the first request loads {text}
no model loaded: bfuzed load {text}
{text} is not complete: bfuzed download {text}
no model installed: bfuzed download {text}, or open the address
{word} {word} listening on <...>[nothing | (close this window to stop) | (Ctrl+C to stop)]
port # saved for the next starts (--port default: #)
from another computer: <...>
open this address in a browser
{reason}
{text}[(Ctrl+C again: stop now) | nothing]
stopped
updated to BFuzed {text} (was {text})
BFuzed {text} is available, see Settings, About
```

**Requests**

```text
##: [cancelled, | nothing]{text}
Listening on http://<...>:# (OpenAI-compatible, docs/api.md); up to # request[nothing | s] at once. Ctrl+C stops the server.
```

**Loading and memory**

```text
writing a copy of the model with the adapters (first start with them)
copy written: # GB in # s
verifying # GB (first start with this file)
```

### Details

**Server**

```text
{word} {word}: loading {text} ...
Ready in # s: {text}.
The start of the engine was stopped.
{reason}
firewall rule that decides: <...>
Benchmark of {text}: chat # tokens/s, code #, long prompt #; prefill {text} tokens/s with {text} tokens. {text}
The cards are not looked at: {reason}
The download of {text} goes on without '<...>' (<...>): <...>
A half download in '<...>' cannot go on: {reason}
Download of {text}: {word}[nothing | ,]<...>[nothing | :]<...>
<...>
The engine did not end by itself; it was ended by force.
The engine said something that is no report: <...>
the catalog that came with the program was not read: {reason}
{text} (<...>)
verified {word}: {text}
moved {word}: <...>
{text} is checked: a load has found something damaged.
<...>, line {text}
BFuzed Studio has ended. The server ends in # s, unless it is started again.
Report {text} was sent: {word} of {text}, {text} bytes.
A report does not have its form and is not sent: {text}
The engine did not take over the changed settings.
The engine did not say what a start would take ([no plan in its answer | no answer], # bytes): <...>
catalog of {text}: # models
{text}: {reason}
```

**Requests**

```text
[kv] # values of this conversation's cache had no room in the list of their bfuzed16 row and are stored as nearly zero: it is not bf16 bit for bit
[kv-tiers] the Hot-KV pages do not fill whole pool slots: the hot budget shrank without giving slots back
[kv-tiers] # pool slots were to go back after a smaller hot budget, the pool took #
[prefill] no split-K=1 cublasLt algorithm for N=# K=#: using the default heuristic algorithm (chunk-size independence not guaranteed)
[prefill-v2] no verified split-K=1 cublasLt algo for M<=# N=# K=#
[prefill-v2] cublasLtMatmul failed (M=# N=# K=#)
[prefill] [nothing | WARNING:]workspace lease for chunk # (# slots) was refused ({text}); this piece runs with chunk # (# % of it)
[prefill] WARNING: bringing the displaced experts back failed: {reason}
[batch] every request of a batch drafts: one DFlash2 pass for up to # requests (# graphs, # MiB of pass scratch and # slot records, # ms); a slot's drafter window comes from the pool with its request (# MiB)
[batch] every request of a batch drafts: # DFlash2 context[nothing | s] on the shared weights (# MiB)
[batch] the requests of a batch do not draft ({reason}): one row a request
[batch] prompt lookup in the drafted rounds: an index per request (an earlier repeat of at least # tokens)
[batch] a busy secondary slot's state: # pool pages of # MiB (# MiB){text}
[kv] no staging set for the parallel slots ({reason}): every slot keeps its whole KV in VRAM
[kv] slot #: its hot budget grew to # pool slots, # cold KV pages came back into VRAM (# MiB, # ms)[; the rest stays cold beyond its sinks and recency ring | ; none is left in RAM]
[kv] request # on slot #: the pool refused a page and its cold KV has no RAM either: {reason}
[kv] request # on slot #: the pool refused a page: {reason}
[kv] request # on slot #: the pool refused a page; its hot cap is now the # pool slots it holds (was #), it goes on beyond them through cold KV
[kv] slot # keeps its hot budget of # pool slots: {reason}
[kv] the hot shares did not grow: {reason}
[memory] request # waits in the queue for page-locked RAM (nothing runs that could give some back; it is asked again every # ms): {reason}
[kv] request # on slot #: a prefill piece at position # was refused ({reason}); nothing changed, it keeps its prefilled tokens and asks again [while the other requests go on | when the machine has the RAM]
[kv] request # on slot # could not be swapped out ({reason})
[kv] every running request waits for KV room: request # on slot # is swapped out after # tokens: its image (# pages, # MiB[with its state | nothing]) to {reason}, # pool slots back (# of its state) (# ms); it resumes when the pool backs it, no request is admitted until then
[kv] request # on slot # stops: its swapped-out image could not be read back ({reason})
[kv] request # on slot # resumes after its swap (out # ms, back [from the drive | from RAM] in # ms): it goes on where it was
the computer has slept: all weights in memory are as they were (compared in # s)
[kv] request # on slot #: its prefill goes on after # refused pieces
[server] request # (slot #): # drafted batch cycles, AL #, acceptance by position{text}{text} (batch rounds drafted #, one row a request #)
[kv] request # sat out # batch bursts waiting for KV room ([then stopped | then went on])
[server] request # was stopped by an error: {reason}
[server] request # after its move to the primary slot: # tokens in # ms (# tok/s), drafted cycles #, AL #, acceptance by position{text}
[server] request # stays on slot # without drafts: {text}[nothing | :]{reason}
[server] request # is alone: it moved from slot # to the primary slot after # tokens and continues with the drafter (# ms, move # of #)
[kv] the KV side was not packed for request #: {reason}
[MoE] the experts did not all come back into the free slots: {reason}
[server] request # goes on alone: # parked conversations went to the prompt cache (# ms), the KV side packed (# slots of its KV moved, # ms), expert slots # -> #, # experts back in VRAM (# ms)
[kv] request # on slot #: parked conversations gave # pool slots back for its KV
[kv] request # on slot # waits for KV room, the other requests go on ([the pool refused its next pages | a cold-KV slab could not be had; nothing changed])
[kv] every running request waits for KV room: they ask again round after round (up to # s)
[kv] the KV room did not come within # s: request # on slot # stops[(neither RAM nor the drive could take its image) | nothing]
[kv] request # on slot # stops, the other requests go on: {reason}
[kv] the pool cannot back the swapped requests with nothing else running: they ask again (up to # s)
[kv] the KV room did not come within # s: request # on slot # (swapped out) stops
[draft] cannot open draft vocab '<...>'; using the lowest token ids
[server] document: <...> # pages{text}, # as images, # chars of text, #s
document <...>: {reason}
{reason}
[prefix cache] not stored in RAM: {reason}
[prompt cache] RAM is short: gave back # MiB of the RAM tier
[prefix cache] not stored: the disk writer is not keeping up
[prefix cache] not stored: {reason}
[prefix cache] a point was not stored: a segment it needs is no longer on disk (disk budget)
[prefix cache] writing <...> failed
prompt cache at the stop: # points moved to disk (# MB written at the stop, # MB since the start), # points on disk, # s[nothing | (out of time: what is not on disk is lost)]
[prompt cache] RAM is short: gave back # MiB of the RAM tier before any expert
prompt cache: {reason}
```

**Loading and memory**

```text
model file: # of # bytes read[, with a copy of the model | nothing]
the start took # s: {text}
[integrity] read again: {text}{text}
[batch] every request of a batch drafts with MTP: one pass a draft step for up to # requests (# graphs, # ms), one commit pass a batch window (up to # rows); # MiB of contexts and workspace
internal error: the product with a coded #x# matrix needs a #-byte scratch (have #)
internal error: the product with a compressed #x# matrix needs a #-byte scratch (have #)
[memory] {text}[nothing | |]{text}
[memory] {text}
{text}
[batch] windows of up to # rows (# requests x # rows[, every expert in VRAM | , every expert in VRAM while conversations are short]), # MiB beside the 8-row window
spec auto: plain (the draft model does not fit in VRAM)
spec auto: plain (the drafter would take room from the experts and make replies slower)
[kv] --kv {text}: # KB a token; # tokens take # GB: # GB in VRAM, # GB in RAM
[parallel] auto: # slots: every ready request runs in the batch, the others wait in the queue (first come, first served)
{text} (after the load)
[memory] the page-lock room is full: # RAM chunks go back so a cold-KV slab of # MiB can be locked
[memory] the cold KV of the request that moved to the primary slot is not held ({reason}): it is locked as its pages spill
[memory] engine memory beside the expert pool: # GB measured on the host (estimate # GB) + # GB for what comes later = # GB counted in the plan
[memory] warning: the measured host memory (# GB) is far above the estimate (# GB); the plan counts # GB of it (process [private working set | commit] # GB, video memory taken since the start # GB)
[memory] RAM is given back as soon as the PC has less than # GB available and taken again when it is free; available after the load: # GB (reserve # GB + # GB of room for what comes later)
[SSD tier] returned # RAM slots (the coldest experts now stay in the model file)
[dynamic-ram] [gave back | took back] # chunks (# GiB) in # ms stopped (memory unlock # ms, locked in the background # ms, cold KV trim # ms; # experts copied = # GiB, # left in the model file); # of # chunks are out; model-file reads so far #
[dynamic-ram] [giving back | taking back] refused, nothing changed: {reason}
[dynamic-vram] [gave back | took back] # segments (# slots) in # ms; pool now # of # slots
[dynamic-vram] [giving back | taking back] refused, nothing changed: {reason}
[vision] refilling the expert cache failed: {reason}
[memory] the request is refused: its cold KV (# MiB of page-locked RAM) could not be locked in # s: {reason}
[memory] the cold KV of the request (# MiB of page-locked RAM) was locked after waiting # s for RAM
[prefix cache] a stored prefix was not usable: {reason}
[cards] {text} only (the model fits)
[cards] {text}
[peer] second GPU not used: all experts fit on the main GPU
[peer] second GPU (device #) owns # experts and has a copy of # of the main card's; RAM copies for prompts # GiB
[profile] cannot read expert profile '<...>' (using the uniform placement)
[RAM] reclaimable slots trimmed to the memory budget: # -> # GiB (exact class bytes; the protected reserve stays)
[RAM] the exact pool did not fit the memory budget at the estimated size: the RAM tier keeps # experts (pool # GiB of # GiB)
[experts] read # GB in # s, # GB/s; the file {word}
[experts] # in VRAM, # in RAM and room for # more there, # of them copies of experts in VRAM: # GB of page-locked RAM
[SSD tier] model-file reads go [through the OS file cache: free RAM keeps the experts read last | around the OS file cache]
[SSD tier] armed and empty: every expert outside VRAM is in RAM; when RAM is given back to the PC the coldest of them can stay in the model file
[SSD tier] [no read completed for 30 s | no RAM slot was left for a read]{text}: reads posted #, completed #; {text}
[SSD tier] {reason}: a RAM give-back copies experts only
[SSD tier] # experts now stay in the model file (RAM went back to the PC): they are read from the drive when they are used
[SSD tier] every expert is in VRAM or RAM again: the tier is armed and empty
[SSD tier] no reclaimable RAM slot was left for a read: # cold experts gave their slot up (they stay in the model file; the request goes on)
[SSD tier] the lists of cold experts ran dry before the next trim: # other RAM-tier experts gave their slot up (they stay in the model file; the request goes on)
[grammar] # live stacks, [complete | incomplete], [dead end | open]
[lora] writing <...> (# experts to merge, # dense tensors)
[lora] experts # / #, # s
[lora] dense tensors done, # s
BAD {reason}
[lora] <...>: # norm tensors ignored (as usual for such files)
[lora] adapter '<...>'{text}
[lora] # dense tensors are merged while the model loads (# s to read the adapters)
[lora] routed experts # of # blocks adapted: reusing the merged pack <...>
[lora] # routed experts and # dense tensors are adapted: <...>
[lora] merged: # dense tensors, # experts
{reason}
[memory] at least {text} of VRAM: {text}
[memory] about {text} of RAM[nothing | :]{text}; {text} can be locked
[integrity] expert # of layer # does not match its checksum
[integrity] read again: layer #, expert #
[integrity] read again: '{text}'
[lora] merged # dense tensors into the weights in # s{text}
[integrity] '<...>' against its checksums
[integrity] cannot write '<...>': the file will be verified again next load
[integrity] checksums ok (# s){word}
[dynamic-vram] {text} in # ms; {text}
[dynamic-vram] nothing more to give: {reason}
--kv {text}: # values lay too far below the others of their cell and were stored as nearly zero
sampling: temperature #, top-p #, top-k #
prompt cache: {reason}
read # GB in # s, # GB/s; the files {word}
GPU #: layers #-#, # GB in VRAM, # GB in RAM
loaded in # s: # GB in VRAM, # GB in RAM | context # tokens, --kv {text}: # KB a token, room for # | [DFlash2 | no drafter]{text}[| fast prefill | nothing][| fast decode | nothing] | {text}
card: {text}, # of # GB free | RAM: # of # GB available
# tokens a window[, ended by the model | nothing]
the computer has slept: all weights in memory are as they were (compared in # s)
card: {text}
card: {text}, compute capability #.#, # GB
{reason} / the image encoder keeps # MiB of VRAM
context: # tokens (nobody has said how long a conversation may get)
[peer scrub] confirmed damage in expert L# E# (peer slot #)
[peer scrub] layer #, expert #: {reason}
[peer scrub] layer #, expert #: repaired
[peer] prefill rows: off ({reason}); the second card's experts are staged through host memory
[peer] prefill rows: off (the cards' prefill kernels differ: {reason}); the second card's experts are staged
[peer] prefill rows: on (chunks up to # tokens; second card # MiB, pinned # MiB; self-test {text}; links GB/s: main out/in #/#, second card out/in #/#)
[peer] prefill chunk of # tokens: [rows + staged blobs | staged blobs only] (second card owns # experts: # as rows, per layer rows # MB + input # MB, staged blobs # MB)
[peer] blob prestage group #: {text}
[peer] prefill rows of the chunk: # expert-layers computed on the second card, # MB of rows returned (# MB per layer)
[ple] io=direct (unbuffered, # B reads, # in flight, row cache # rows)
[ple] direct open failed ({reason}); falling back to mmap
[ple] io=mmap (row cache # rows)
```
