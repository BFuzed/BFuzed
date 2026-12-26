# Settings

Every setting, what it does, and its name in the terminal. You need none of them to begin with: BFuzed chooses each value for your computer and your model.

## How settings work

- **Auto** is a value like any other: what BFuzed chose, shown with its figure (`Auto: 32K`). A value of your own is marked `custom`. The small word **Auto** beside it, or an empty field, gives the choice back.
- **Everything is kept at once.** There is no button to save. What needs a reload keeps running with the old value until you press **Reload** in the bar below; the bar shows how much memory the new values take.
- **Settings of the model** belong to one model and hold for all of its levels. Settings of this computer exist once.
- **What a request sends wins.** The values under Generation are for requests that say nothing themselves. Which value a request really ran with, and who set it, is in its details under [Activity](activity.md#requests).
- **What cannot work cannot be chosen**, and the row says why. A yellow mark appears only where something can break.
- A value that you set by hand holds. If a model cannot be loaded with it, BFuzed says so and offers one that works. It never takes another one in silence.
- The command line and the [configuration file](terminal.md#configuration-file) win over the interface. A row says when its value comes from there.

**Find a setting**: the search above the list, or `Ctrl K` anywhere. It also knows the names of other programs, such as `n_ctx` or `keep_alive`. `7 custom` beside the search shows only what differs from Auto.

### Why does my setting do nothing?

| When | These have no effect |
|---|---|
| the client sends its own value | the value here. [Sampling sent by clients](#sampling-sent-by-clients) can turn that around |
| Temperature is 0, or Top-k is 1 | all samplers that choose among tokens, and the seed. Penalties and logit bias still count |
| dynamic temperature is on | Temperature |
| no penalty is set | Penalty range |
| Reasoning effort is Off | Reasoning budget and Answer reserve (Qwen 4 35B) |
| Max tokens is above the context length | Max tokens |
| there is no draft model, or speculative decoding is off | Prompt lookup and everything about drafts |
| a RAM limit is set | Dynamic RAM |

## Generation

For requests that do not set it themselves. Applies at once.

### Reasoning effort

`--reasoning-effort` · `off`, `low`, `medium` (Muse Glimmer 1.5 30B only), `high` or `xhigh` · Auto: High (Qwen 4 35B), Extra high (Muse Glimmer 1.5 30B) · applies at once

How much the model thinks before it answers. More effort answers hard questions better and takes longer. With `off`, Qwen 4 35B answers at once. Muse Glimmer 1.5 30B always thinks: with `off`, in the interface Hidden, it thinks as little as it can, and the reasoning is left out of the reply. Requests that say it themselves keep their choice.

### Temperature

`--temp` · 0 to 2 · Auto: 1.0 · applies at once

How freely the next token is drawn. 0 always takes the likeliest token, so the same prompt gives the same reply. Higher values bring more variety and more mistakes. Auto is what the model's makers recommend, 1.0 for both models. Requests that send their own temperature keep it.

### Max tokens

`-n, --max-tokens` · tokens · Auto: no limit · applies at once

The longest reply, reasoning included. A reply ends after this many tokens, finished or not. Auto: when the model ends it or the context is full. With reasoning a part of the limit is kept for the answer (Answer reserve). Requests that send their own limit keep it.

### System prompt

`--system-prompt` · Auto: none · applies at once · `system` in the API

What the model reads before the conversation. Clients that send a system prompt of their own keep it; the terminal uses this one, too. Auto is none.

### Top-p

`--top-p` · 0.01 to 1 · Auto: 0.95 · applies at once

Cuts off the tail of unlikely tokens: with 0.95 the next token comes from the likeliest ones that make up 95% together. Lower is safer and plainer, 1 is off. It works on what Top-k and Min-p have left. Auto is what the model's makers recommend, 0.95.

### Top-k

`--top-k` · 0 to 1,000 · Auto: 20 (Qwen 4 35B), 64 (Muse Glimmer 1.5 30B) · applies at once

The next token is drawn from this many candidates. Lower is safer and plainer, 1 always takes the likeliest one, 0 is off. Auto is what the model's makers recommend: 20 for Qwen 4 35B, 64 for Muse Glimmer. The samplers under More samplers need a value from 1 to 64.

### Min-p

`--min-p` · 0 to 1 · Auto: 0, off · applies at once

Keeps tokens that are at least this share as likely as the best one: at 0.1 and a best token of 60%, everything from 6% up stays. When the model is sure few remain, when it hesitates many. Auto is 0: off.

### Seed

`-s, --seed` · a whole number · Auto: a new one for each reply · applies at once

Auto: a new seed for every request, named in the header X-Seed of its reply. A request can send its own.

### Reasoning budget

`--reasoning-budget` · tokens; -1 is no limit, 0 no reasoning · Auto: no limit · applies at once · `reasoning-budget-tokens` in the API (there 0 is no limit)

After so many tokens reasoning ends and the answer begins. At the limit the server closes the reasoning, and the model writes its answer. Lower answers sooner, sometimes worse. Auto sets no limit of its own; the answer reserve still keeps room for the answer. A request can send its own budget.

### Answer reserve

`--answer-room` · tokens · Auto: a quarter of the longest possible reply, at least 512, at most half · applies at once

Tokens of a limited reply that reasoning cannot use up. Keeps room for the answer, so that reasoning does not fill the whole reply. Auto keeps a quarter of the longest possible reply, at least 512 tokens and at most half of it. 0 keeps nothing: a reply may then end before its answer has begun.

### Presence penalty

`--presence-penalty` · -2 to 2 · Auto: 0, off · applies at once

Lowers every token that already occurs in the reply by the same amount, however often it occurs. Higher brings in new words and topics, negative values favor repeating. Auto is 0: off. The prompt does not count, unless a penalty range is set.

### Frequency penalty

`--frequency-penalty` · -2 to 2 · Auto: 0, off · applies at once

Lowers a token by this amount for every time the reply has already used it. Higher fights repetition, but also hits words that have to be repeated. Auto is 0: off. The prompt does not count, unless a penalty range is set.

### Repetition penalty

`--repeat-penalty` · 0.5 to 2 · Auto: 1, off · applies at once · `repetition-penalty` in the API

Above 1, tokens of prompt and reply become less likely. 1 is off. Lowers the score of every token that occurs in the prompt or the reply. Above 1 fights loops, but names, code and numbers of the prompt become harder to repeat, too; below 1 favors repeating. Auto is 1: off.

### Penalty range

`--repeat-last-n` · 0 to 4,096 tokens · Auto: the whole text · applies at once · `penalty-last-n` in the API

Limits the three penalties to the last tokens of prompt and reply, so that a long conversation is not punished as a whole. Auto: the repetition penalty looks at prompt and reply, the other two at the reply. 0 switches all three off.

### Recommended values from

`--generation-config` · a file · Auto: the model · applies at once

Where the Auto values of temperature, Top-p and Top-k come from: the model, or a file `generation_config.json` as it lies beside many models. `none` uses neither and sets the temperature to 0.

## More samplers

For people who know them from other programs. They work on the list of Top-k, so Top-k has to be 1 to 64 with them; the interface sets it along. With one of them on, the temperature is applied last instead of first.

### Typical-p

`--typical` · 0 to 1 · Auto: 0, off · applies at once

Locally typical sampling: keeps the tokens whose surprise is nearest to what the model expects on average, until they reach this share. Lower is stricter; 0 and 1 are off, Auto is 0. Top-k has to be 1 to 64 with it.

### TFS

`--tfs` · 0 to 1 · Auto: 0, off · applies at once

Tail-free sampling: cuts the tail where the probabilities flatten out. Looks for the point where the probabilities stop falling quickly and drops what comes behind it. Lower cuts more; 0 and 1 are off, Auto is 0. Top-k has to be 1 to 64 with it.

### Top-a

`--top-a` · 0 to 1 · Auto: 0, off · applies at once

Keeps tokens whose probability is at least this value times the square of the best token's: few when the model is sure, many when it hesitates. Higher is stricter, Auto is 0: off. Top-k has to be 1 to 64 with it.

### XTC probability

`--xtc-probability` · 0 to 1 · Auto: 0, off · applies at once

How often the most obvious tokens are skipped. For creative text. With this chance for each token, all tokens at or above the XTC threshold are dropped but the least likely of them, so the model leaves the most obvious path. Higher does so more often, Auto is 0: off. Top-k has to be 1 to 64 with it.

### XTC threshold

`--xtc-threshold` · 0 to 0.5 · Auto: 0.1 · applies at once

From which probability on XTC counts a token as obvious. XTC drops the tokens at or above this probability but the least likely of them. Lower drops more; at 0.5 nothing is ever dropped, because two tokens would need half of the probability each. Auto is 0.1.

### Dynamic temperature, min

`--dynatemp-min` · 0 to 2 · Auto: 0 · applies at once

Dynamic temperature replaces the fixed temperature by one between min and max for every token: near min when the model is sure of the next token, near max when it is undecided. It is on as soon as the two differ; with Auto both are 0. Top-k has to be 1 to 64 with it.

### Dynamic temperature, max

`--dynatemp-max` · 0 to 2 · Auto: 0 · applies at once

The upper end of the dynamic temperature. The more equally likely the next tokens are, the nearer the temperature comes to it. Dynamic temperature is on as soon as min and max differ. Top-k has to be 1 to 64 with it.

### Dynamic temperature, exponent

`--dynatemp-exponent` · 0 to 5 · Auto: 1 · applies at once

How the temperature rises between min and max. Auto is 1, a straight line. Above 1 the temperature stays near min until the model is really undecided, below 1 it rises early.

### Smoothing factor

`--smoothing-factor` · 0 to 10 · Auto: 0, off · applies at once

Quadratic sampling: reshapes the probabilities along a curve below the best token. Close alternatives become more likely, distant ones less. Higher keeps nearer to the best token. It is applied after the temperature. Auto is 0: off. Top-k has to be 1 to 64 with it.

### Smoothing curve

`--smoothing-curve` · 1 to 10 · Auto: 1 · applies at once

How sharply smoothing cuts the tail. Auto is 1, the plain quadratic curve; higher values cut off the unlikely tail more sharply.

### Logit bias

`--logit-bias` · pairs of token id and value · Auto: none · applies at once

Makes single tokens more or less likely, or bans them. Pairs of token id and a value from -100 to 100 that is added to the score of this token at every step; -100 never lets it through. At most 300 pairs. The two models have different token ids, so a list only fits the model it was made for.

## Context and KV cache

### Context length

`-c, --ctx-size` · 1,024 to 1,048,576 tokens · Auto: up to 128K (Qwen 4 35B), what fits, at least 32K (Muse Glimmer 1.5 30B) · needs a reload · `max-seq` in the API

Prompt and reply together. Longer holds longer conversations and documents. Each token takes VRAM as the conversation grows: 17 KB with Qwen 4 35B, 10 KB with Muse Glimmer 1.5 30B; an unused length costs none. Auto is 128K for Qwen 4 35B, or 64K or 32K where the computer has too little RAM for more; for Muse Glimmer 1.5 30B it is what fits beside the model, at least 32K. A request that does not fit is refused with the code `context_length_exceeded`.

### Parallel requests

`--parallel` · 1 to 8 (Qwen 4 35B), 1 to 64 (Muse Glimmer 1.5 30B) · Auto: 8, or as many as fit · needs a reload

Requests that run together share the GPU: each is slower, all together are faster. The others wait in the queue. Auto starts as many as have room in VRAM, up to 8 with Qwen 4 35B and 64 with Muse Glimmer. A request always gets the tokens it would get alone.

### KV cache type

`--kv` · Auto: BFuzed16, lossless · needs a reload

Smaller types fit longer conversations, or leave more VRAM to the model. Auto is BFuzed16: BF16, as PyTorch uses it, stored without loss. Below it a reply can differ now and then, the smaller the type the more; with Muse Glimmer 4-bit types do so noticeably in long conversations.

| Type | In the terminal | Size | |
|---|---|---|---|
| FP16 | `fp16` | 100% | rounds finer than BF16, the most exact |
| **BFuzed16** (Auto) | `bfuzed16` | 78% | BF16, stored without loss |
| FP16 / INT8 | `fp16/int8` | 77% | as close as BFuzed16; Muse Glimmer 1.5 30B only |
| BFuzed16/8 | `bfuzed16/8` | 66% | very close, two thirds of the memory |
| INT8 | `int8` | 53% | half the memory, the fastest prefill |
| BFuzed8/4 | `bfuzed8/4` | 40% | for long conversations with little memory |
| NVFP4 | `nvfp4` | 28% | 4-bit floating point |
| INT4 | `int4` | 27% | the smallest |

Keys and values can have a type each: `--kv int8/int4`. INT8 and INT4 have one scale for 32 numbers; smaller blocks are more exact and a little larger, larger ones the opposite: `int8-16`, `int8-64`, `int4-128`. What a token takes is in the pages of the models: [Qwen 4 35B](qwen-4-35b.md#long-conversations), [Muse Glimmer 1.5 30B](muse-glimmer.md#long-conversations).

## Speed

None of these changes a reply, but for the two 8-bit ones.

### Speculative decoding

`--spec` · `auto`, `dflash2`, `mtp` (Qwen 4 35B) or `none` · Auto: DFlash2 when it helps · needs a reload

The draft model proposes the next tokens, and the model checks them in one step. The reply is the same, token for token; it only comes faster, above all code and lists. Auto uses DFlash2 when its file is there, fits and helps. MTP is Qwen's own prediction head, slower than DFlash2.

### Prompt lookup

`--suffix-draft` · 0, or 2 to 64 repeated tokens · Auto: 3 · needs a reload

When the end of the text repeats at least this many tokens of an earlier part, what followed there becomes the guess. Rewriting a file with a small change gets several times faster. Lower tries more often, 0 is off, Auto is 3. The reply stays the same.

### 8-bit prefill

`--fast-prefill` · `auto`, `on` or `off` · Auto: on for levels below 5 bits · needs a reload · Muse Glimmer 1.5 30B only

About 1.5 times as fast, slightly less exact. The arithmetic of a prompt is done in 8 bits instead of 16; replies are computed as always. Auto does so for levels below 5 bits, where the difference is within chance. With larger levels it is a choice: the prompt sooner, or the reply as close to the model as the file allows.

### 8-bit generation

`--fast-decode` · `auto`, `on` or `off` · Auto: on for levels below 5 bits on RTX 30 · needs a reload · Muse Glimmer 1.5 30B only

Faster on RTX 30, slightly less exact. On an RTX 3090 replies come 10 to 33% sooner, on an RTX 5090 there is hardly a difference. Auto uses it for levels below 5 bits on the RTX 30 series. With larger levels replies become a little less exact.

### Max draft tokens

`--draft-max` · 1 to 7 tokens · Auto: 7 · needs a reload · Qwen 4 35B only

The engine measures while it runs and guesses fewer tokens, or none, where that is faster. This only sets the upper end. Auto is 7, the most there is.

### Draft vocabulary

`--draft-vocab-size` · `32768` or `0` · Auto: the most frequent · needs a reload · Qwen 4 35B only

Auto is the 32,768 most frequent ones. Languages whose words are rarely among them, such as Russian, Arabic or Korean, are guessed better with all words, which take 0.4 GB more VRAM. The reply stays the same either way.

### Prefill batch size

`-b, --batch-size` · 1,024 to 16,384 tokens · Auto: 16,384 · needs a reload · Qwen 4 35B only · `prefill` in the API

Prompt tokens processed at once. Larger steps read long prompts faster and borrow more VRAM from the model for that moment. The reply does not depend on it. Auto is 16,384, the most that helps; on small GPUs the engine takes smaller steps automatically.

### Thread priority

`--host-priority` · `off`, `normal` or `high` · Auto: normal · needs a reload · Qwen 4 35B only · Windows only

The priority of the threads that feed the GPU. Auto is Normal: a little above other programs, and Windows does not slow them down to save power. High helps when other programs keep the CPU busy. Off leaves everything to the system.

## Vision and documents

### Vision

`--vision` · `off`, `dynamic`, `cpu` (Qwen 4 35B), or the place of a second GPU (Qwen 4 35B) · Auto: off · needs a reload

Requests may contain images and video. `dynamic`, in the interface On, takes VRAM only while an image is read: up to 3.4 GB with Qwen 4 35B, 0.7 GB with Muse Glimmer 1.5 30B, and some RAM all the time. With Qwen 4 35B the CPU can read them instead, slowly, or a second GPU: the number is its place in **GPUs**, counted from 0. Documents work without it; a scanned page is an image and needs it.

### Documents

`--pdfium-dir` · a folder · Auto: comes with BFuzed · needs a reload

PDF, Word, Excel, PowerPoint and text files in a request are read without any setting. The library that reads PDF files, PDFium, comes with BFuzed. This option names another folder to look for it.

### Video

`--ffmpeg-dir` · a folder · Auto: looked for beside BFuzed and on the PATH · needs a reload

Video needs FFmpeg, which is not part of BFuzed: the shared libraries of version 6, 7, 8 or 9 (`avformat` and its companions). Without them video is refused; images in JPEG, PNG, BMP and GIF work all the same. Muse Glimmer 1.5 30B reads WebP, AVIF, HEIC and TIFF through them, too.

### Max video tokens

`--video-max-tokens` · 256 to 65,536 tokens · Auto: 12,288 · needs a reload · Qwen 4 35B only

More shows the model more frames of the video. A video is scaled down until it fits. More keeps more detail and takes more of the context. 12,288 is the value the model was made with.

## LoRA

Merged into the weights when the model is loaded: the same speed as without. Details: [LoRA adapters](lora.md).

### LoRA adapters

`--lora` · a file or folder, with a strength behind a colon · Auto: none · needs a reload · Qwen 4 35B only

Trained changes that are merged into the model when it loads. One or several adapters, each with a strength (1 is as trained, 0.5 half of it). They count for every request. Most need BFuzed16, because compressed levels keep the tensors they change compressed. An adapter that changes the experts first writes a merged copy of the model.

### LoRA cache folder

`--lora-cache-dir` · a folder · Auto: `UserData/cache/lora` · needs a reload · Qwen 4 35B only

Where the merged copy of the model is kept. Written once for a set of adapters that change the experts, and used again at every later load. It may be deleted when the adapter is no longer used.

## GPU and memory

### GPUs

`--gpu` · Auto: the fastest one, a second one when it helps · needs a reload

Auto takes the fastest one. A second one joins when the model does not fit on the first and two are faster; with Muse Glimmer also when both are equally fast, which reads long prompts about 1.7 times as fast. At most two are used, of the RTX 30, 40 and 50 series.

### VRAM limit

`--vram` · GB or % · Auto: all that is free but for 1.5 GB · needs a reload

The most BFuzed takes on this GPU. Less leaves room for other programs; more of the model then lies in RAM, and replies are slower. Auto takes what is free when the model is loaded and leaves Windows the part it needs to stay fast. With two GPUs it counts for the main one (Muse Glimmer: for each).

### VRAM limit, second GPU

`--peer-vram` · GB or % · Auto: all that is free there but for 0.6 GB · needs a reload · Qwen 4 35B only

The same as VRAM limit, for the second GPU, which holds and computes a part of the experts. Auto takes what is free there and leaves 0.6 GB.

### Dynamic VRAM

`--dynamic-vram` · on or off · Auto: off (Qwen 4 35B), always on (Muse Glimmer 1.5 30B) · needs a reload

Gives VRAM back when another program needs it, and takes it again. When less than 1.25 GB of VRAM is free, parts of the model move to RAM and come back when there is room. Replies stay the same and are slower for that time. It is also needed for freeing some VRAM by hand while the model goes on working.

### RAM reserve

`--ram-reserve` · GB or % · Auto: 5% of the RAM, 1.5 to 8 GB · needs a reload

Stays free for other programs. The engine leaves it free when the model loads and gives RAM back when less is free. Auto is 5% of the RAM, at least 1.5 and at most 8 GB, and gives way a little when the model does not fit. A value set by hand never gives way: then the load is refused.

### RAM limit

`--ram` · GB or % · Auto: no limit · needs a reload · Qwen 4 35B only

The most RAM the model takes. Turns Dynamic RAM off. In RAM lies what does not fit into VRAM, and copies that make it faster. What fits nowhere is read from the disk, which is much slower. Auto takes what is free but for the RAM reserve. A limit by hand turns Dynamic RAM off. The prompt cache in RAM comes on top.

### Dynamic RAM

`--dynamic-ram` · on or off · Auto: on · needs a reload · Qwen 4 35B only

Gives RAM back when other programs need it. When less than the RAM reserve is free, the engine first drops kept conversations, then parts of the model, which are read from the disk until there is room again. Replies stay the same and get slower meanwhile. On, unless a RAM limit is set by hand.

### PLE cache

`--ple-cache-mb` · MB · Auto: 256 · needs a reload · Qwen 4 35B only

RAM for the PLE. More means fewer reads from the disk. The PLE is a table of 41 GB that stays on the disk; for every token a few rows of it are read. A larger cache reads less, which matters on a slow drive. Auto is 256 MB.

### PLE read mode

`--ple-io` · `auto`, `direct` or `mmap` · Auto: direct · needs a reload · Qwen 4 35B only

Direct reads around the system's file cache and suits an SSD. Memory-mapped reads through it, which can be faster with much free RAM. Auto is direct, and memory-mapped where direct does not work.

## Prompt cache

Keeps conversations that have ended or lost their place, so that the next message does not begin from the first token. It is not the KV cache, which holds the conversations that run. A conversation that was kept gives exactly the reply it would have given anyway.

A conversation is found again only with the same level, KV cache type and LoRA. The files on the disk hold the tokens of your conversations, so whoever can read them can read your conversations. **Clear** deletes them.

### Prompt cache in RAM

`--prompt-cache-ram` · GB or %, 0 is off · Auto: 10% of the RAM, at most 8 GB · needs a reload

Keeps conversations, so that the next message does not start from zero. A conversation that is no longer kept is read again from its first token. Auto takes 10% of the RAM, at most 8 GB, and only what is free above the RAM reserve; it gives RAM back when other programs need it. More keeps more and longer conversations, 0 is off.

### Prompt cache on disk

`--prompt-cache-disk` · GB or % of the free space, 0 is off · Auto: 5% of the free space, at most 5 GB · needs a reload

Keeps the conversations that have no room in RAM, and all of them when the model is unloaded or the computer restarts. Auto takes 5% of the free space, at most 5 GB, and always leaves 4 GB free. 0 is off. The files hold your conversations as token ids: whoever can read the folder can read them.

### Prompt cache folder

`--prompt-cache-dir` · a folder · Auto: in `UserData` · needs a reload

Where conversations are kept on the disk. A fast SSD is best. When a folder chosen by hand cannot be used, loading says so; when it is the usual one, only the disk cache is off.

### Shortest conversation kept in RAM

`--prompt-cache-ram-min-tokens` · 512 tokens or more · Auto: 2,048 · needs a reload

Shorter conversations are not kept in RAM. Reading a short prompt again is quicker than keeping it. Lower keeps short ones, too; higher saves RAM for the long ones. Auto is 2,048, 512 is the least.

### Shortest conversation kept on disk

`--prompt-cache-min-tokens` · 512 tokens or more · Auto: 8,192 · needs a reload

Shorter conversations are not kept on the disk. Lower keeps more conversations across a restart and writes more to the disk; higher writes less. Auto is 8,192, 512 is the least.

## Loading and unloading

When a model is loaded and when it frees the VRAM has its own page: [Loading, unloading, pause](loading.md#settings).

## Folders and downloads

### Models folder

`--models-dir` · a folder · Auto: `Models` beside BFuzed · applies at once

The folder downloads go to, and the first one in which models are looked for, at any depth. In the interface you can add other folders and single files: see [Folders](models.md#folders).

### Speed limit

MB/s · Auto: off · applies at once

For all downloads together, also for those that run already.

### Log folder

`--logs-dir` · a folder · Auto: in `UserData` · applies at once

Where logs and error files are kept.

## API and network

Under **API** in the interface. What they mean together: [Network and keys](network.md).

### Port

`--port` · 1 to 65535, `default` or `auto` · Auto: 8816 · applies at once

The number in the address of the server. Clients have to use the same one. The last choice is kept, whether you make it in the interface or with `--port`. `default`: the usual one, 8816. `auto`: when the port is taken, the next free one, without asking. See [The port](network.md#the-port).

### Network access

`--host` · an address · Auto: this computer only · applies at once

`127.0.0.1` lets only programs on this computer in. `0.0.0.0` lets the devices in your network in: give them an API key then. The address of one network card is possible, too. See [Network and keys](network.md).

### API key

`--api-key` · 8 to 200 characters, no spaces · Auto: none · applies at once

Other devices have to send this key, as `Authorization: Bearer <key>` or as `x-api-key`. Programs on this computer go on without it, unless `--api-key-local on` says otherwise.

### Programs on this computer need the key, too

`--api-key-local` · on or off · Auto: off · applies at once

With an API key set, programs on this computer have to send it as well. The interface on this computer never needs it.

### Manage from other devices

`--manage` · `off`, `token` or `open` · Auto: Off · applies at once

Who may load and unload models, change settings, download and delete from another device: nobody, whoever has the admin token, or everybody who can reach the server. See [Manage from other devices](network.md#manage-from-other-devices).

### Allow other websites

`--cors-origins` · a list of addresses, or `*` · Auto: pages of this computer and browser extensions · applies at once

Web pages that may use the model directly from your browser. Programs do not need it. With `*`, every page you open could use this model; a list such as `https://example.org` is safer. In other programs this is called CORS.

### Unknown model names

`--unknown-models` · `answer` or `refuse` · Auto: answer · applies at once

Many clients send a fixed name, such as `gpt-4o`. The loaded model answers them. `refuse` gives them `404` instead.

### Sampling sent by clients

`--client-sampling` · `use` or `ignore` · Auto: use · applies at once

Many programs send temperature 0 or 0.7 without being asked. With `ignore` the settings here apply to all requests.

### Queue size

`--queue-max` · 1 to 4,096 requests · Auto: 64 · applies at once

One more gets "503, try again". What goes beyond Parallel requests waits, first come, first served. One more than this many is turned away at once with 503, so that its client does not hang. Auto is 64.

### Max request size

`--max-payload-mib` · MB · Auto: 64 MB · applies at once

Images and documents that are sent inside a request are a third larger there than as a file. Auto is 64 MB.

### Images by address

`--image-url-host` · a list of hosts · Auto: none · needs a reload

A request can name an image, video or document by its web address. Programs on this computer may name any; programs on other computers only addresses on these hosts, else they send the file itself. One host a line, such as example.org or example.org:8080.

### Images from folders

`--image-dir` · a list of folders · Auto: none · needs a reload

A request can name an image, video or document by its path on this computer. Programs on this computer may name any file; programs on other computers only files in these folders.

### Behind a proxy

`--image-remote-only` · on or off (the option alone: on) · Auto: off · applies at once

For a server behind a proxy or a tunnel that does not say so itself, where every request seems to come from this computer. With this on every client needs the API key, managing needs the admin token, on this computer too, and images may only be named by the addresses and folders that are allowed. BFuzed makes key and token when there are none, and this browser stays signed in. See [Tunnels and proxies](network.md#tunnels-and-proxies).

### Metrics

`--metrics` · on or off (the option alone: on) · Auto: off · applies at once

For Prometheus, at /metrics. Requests, tokens, speeds, queue and memory for monitoring tools.

### Embedding pooling

`--pooling` · `mean` or `last` · Auto: mean of all tokens · needs a reload · `embd-pooling` in the API

How `/v1/embeddings` makes one vector of a text. Mean of all tokens is the steadier one for search and for comparing texts. The last token's state is nearly as good for texts that end with a whole sentence, and much worse for texts that are cut in the middle of one. Vectors of one collection have to be made the same way, by the same model. Whoever has a collection that was made with the last token keeps that way (`--pooling last`) or makes it anew.

## Power

### Keep the computer awake while requests run

`--awake-replies` · on or off · Auto: on · applies at once

The computer does not go to sleep while a reply is written, and for two minutes afterwards, because agents pause between their steps. The screen may turn off. A model that is only loaded never keeps the computer awake.

### Keep the computer awake during downloads

`--awake-downloads` · on or off · Auto: on · applies at once

Until the last download is finished.

### On battery, too

`--awake-battery` · on or off · Auto: off · applies at once

Both rules above also hold while the computer runs on battery.

## Checks and log

### Verify weights when loading

`--no-checksums` · on or off (the option alone: off) · Auto: on · from the next load on

Compares the model with its checksums while it is read. It costs no time that you would notice. The option `--no-checksums` turns it off, and **Verify weights in memory** with it: a damaged file then gives wrong output without a sign.

### Verify weights in memory

`--scrub` · on or off · Auto: on · needs a reload

Compares the weights in RAM and VRAM with the checksums of the model file, one pass in about a minute, and reads a damaged one from the file again. It finds errors of faulty or overclocked memory that would change replies unnoticed. It rests when no request runs.

### Keep the log

`--keep-log` · on or off · Auto: on · applies at once

Every line with its time: start, memory plan, each request with its speed, each change of state with its reason. Kept for 30 days, at most 200 MB. Error files are written in any case and kept for 90 days. Prompts and replies are never in a log, and keys are masked.

### Details in the terminal

`-v, --verbose` · on or off (the option alone: on) · Auto: off · applies at once

In the window of the server, too: how the engine plans its memory, and what it measures. Activity shows it under Details.

### Keep statistics

`--statistics` · on or off · Auto: on · applies at once

Requests, tokens and speeds, added up by hour, model and client, on this computer only. Never a prompt or a reply. See [Statistics](activity.md#statistics).

### Look for updates

`--look-for-updates` · on or off · Auto: on · applies at once

Asks once a day whether there is a new version of BFuzed, and whether there are new models. Nothing is fetched before you say so. See [Updates](updates.md) and [What leaves this computer](privacy.md).

### Help improve BFuzed

`--reports` · `off`, `faults` or `all` · Auto: Off · applies at once

Errors only: what went wrong and what the engine did just before, at most five a day.
Errors and performance: also one summary a day, with loads, speeds and memory; none while Keep statistics is off. For a GPU that is little known, now and then the log of a day, without names and folders.
Everything that was sent can be read here, and deleted.

## Hardware and benchmark

**Hardware and benchmark** shows what was found in your computer: GPUs with VRAM and driver, RAM, CPU, the disks with your folders, and the level that suits each model best.

- **Test hardware** measures how fast your disks and the way to the GPU are. It takes 15 seconds. It speaks up only when something is far from what it should be and you can do something about it.
- **Benchmark** runs three requests with the loaded model and the current settings: Chat, Code and Long prompt. It takes 20 seconds. Beside each figure is the last run, and what was different then. The newest run is the speed that **Models** shows for this level.

## Appearance and keyboard

**Theme** is Dark, Light or System; the button in the header changes between dark and light. **Motion** set to Less turns off all movement. Notifications have a switch each.

| Key | |
|---|---|
| `Ctrl K` or `/` | find a setting, a model, an action |
| `Alt 1` to `Alt 5` | Dashboard, Models, API, Activity, Settings |
| `Alt M` | change the model |
| `Esc` | close what is open |

## Command line

**Command line** shows the current settings as a command, for PowerShell, Command Prompt or Linux: only what is custom, or everything. Keys and tokens are left out. See [Terminal](terminal.md).
