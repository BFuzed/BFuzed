# Qwen 4 35B

For chat, code, agents and very long conversations, from 10 GB of VRAM. Made by Qwen, Apache License 2.0. It reads text, images, video and documents, reasons, and calls tools, with up to 1,048,576 tokens of context.

About 3 of its 35 billion weights work on each token, chosen anew every time. So it loses much less speed than a dense model when a part of it is in RAM.

## Levels

| Level | File | VRAM for its weights | KLD | Top-1 match |
|---|---|---|---|---|
| BFuzed16, lossless | 52.7 GB | 46.1 GB | lossless | lossless |
| BFuzed8.88 | 40.3 GB | 34.9 GB | 0.0114 | 97.5% |
| BFuzed7.89 | 35.8 GB | 30.8 GB | 0.0155 | 97.1% |
| BFuzed6.59 | 29.9 GB | 25.3 GB | 0.0225 | 96.6% |

Every level also needs the [PLE](models.md#ple), 41.0 GB, once for all of them; the [draft model](models.md#draft-model) has 0.8 GB. KLD (lower is closer) on WikiText and Top-1 match on 201,448 tokens of conversations, both against BFuzed16.

BFuzed16 gives the same logits as the BF16 checkpoint computed in the same engine, bit for bit. Against the same model in exact FP32 math it has a KLD of 0.0080; the BF16 math of PyTorch has 0.0141 (420 places in texts of 4K to 134K tokens).

## Speed

Generation in tokens/s, one request, replies of 600 tokens at temperature 0.6. How much speculative decoding brings depends on the text: code and lists gain most, free prose least.

**Everyday questions**

| GPU | BFuzed16 | BFuzed8.88 | BFuzed7.89 | BFuzed6.59 |
|---|---|---|---|---|
| RTX 5090, Windows, 96 GB RAM | 268 | 281 | 311 | 346 |
| RTX 4090, Linux, 138 GB RAM | 129 | 164 | 184 | 206 |
| 2 x RTX 4090, Linux, 138 GB RAM | 186 | 198 | 208 | 208 |
| RTX 3090, Linux, 130 GB RAM | 115 | 129 | 144 | 140 |

**Questions about code**

| GPU | BFuzed16 | BFuzed8.88 | BFuzed7.89 | BFuzed6.59 |
|---|---|---|---|---|
| RTX 5090, Windows, 96 GB RAM | 298 | 398 | 455 | 548 |
| RTX 4090, Linux, 138 GB RAM | 116 | 194 | 249 | 324 |
| 2 x RTX 4090, Linux, 138 GB RAM | 288 | 320 | 329 | 351 |
| RTX 3090, Linux, 130 GB RAM | 110 | 160 | 190 | 210 |

**Prefill**, a prompt of 32,000 tokens

| GPU | BFuzed16 | BFuzed8.88 | BFuzed7.89 | BFuzed6.59 |
|---|---|---|---|---|
| RTX 5090, Windows, 96 GB RAM | 11,360 | 12,224 | 12,574 | 13,483 |
| RTX 4090, Linux, 138 GB RAM | 6,942 | 7,712 | 8,083 | 9,051 |
| 2 x RTX 4090, Linux, 138 GB RAM | 7,484 | 8,450 | 8,717 | 9,546 |
| RTX 3090, Linux, 130 GB RAM | 4,280 | 4,428 | 4,492 | 4,806 |

Several requests at once, all of them together (RTX 5090, Windows, 96 GB RAM):

| Level | 2 requests | 4 requests | 8 requests |
|---|---|---|---|
| BFuzed16 | 328 | 313 | 313 |
| BFuzed8.88 | 392 | 436 | 448 |
| BFuzed7.89 | 439 | 485 | 546 |
| BFuzed6.59 | 517 | 615 | 738 |

A reply that rewrites a code file with a small change: up to 564 tokens/s with BFuzed16, 828 with BFuzed6.59. [Prompt lookup](settings.md#prompt-lookup) copies what stays the same.

Loading, prefill and the first token (RTX 5090, Windows, 96 GB RAM, model files on a PCIe 4 SSD that reads 6 GB/s):

| | BFuzed16 | BFuzed6.59 |
|---|---|---|
| Ready after the click | 11.5 s | 6.6 s; 5.3 s when the file is still in RAM |
| First token of a short question | 193 ms | 73 ms |
| Prefill tokens/s, prompt of 128,000 tokens | 13,347 | 14,860 |

## Memory

BFuzed divides the model automatically: the parts that are used most go into VRAM, the rest into RAM, and what fits nowhere is read from the model file on the disk.

| | |
|---|---|
| VRAM | 10 GB or more; the more, the faster. On a GPU with 32 GB, all of BFuzed6.59 is in VRAM |
| RAM | 16 GB or more. BFuzed6.59 needs 32 GB with 16 or 24 GB of VRAM and 48 GB with 10 or 12 GB; with less, a part of it is read from the disk, which is very slow. BFuzed16 at full speed: 64 GB |
| Disk | an SSD: a few rows of the PLE are read for every token |

While it runs it gives RAM back when other programs need it, and VRAM too if [Dynamic VRAM](settings.md#dynamic-vram) is on. Replies stay the same and get slower meanwhile.

With a second GPU, a part of the experts is stored and computed there. BFuzed adds it automatically when that is faster.

## Reasoning

| Reasoning effort | |
|---|---|
| Off | answers at once |
| Low | thinks briefly |
| High | what the makers recommend; Auto |
| Extra high | for hard questions |

Clients that ask for `medium` get High, `none` and `minimal` are Off, `max` is Extra high. [Reasoning budget](settings.md#reasoning-budget) and **answer now** end the thinking early.

## Long conversations

Each token of a conversation takes memory. How much, the [KV cache type](settings.md#kv-cache-type) decides:

| KV cache type | Bytes for each token | 32K tokens | 128K tokens | 1M tokens |
|---|---|---|---|---|
| FP16 | 21,760 | 0.7 GB | 2.7 GB | 21.3 GB |
| BFuzed16 (Auto) | 17,280 | 0.5 GB | 2.1 GB | 16.9 GB |
| BFuzed16/8 | 14,720 | 0.4 GB | 1.8 GB | 14.4 GB |
| INT8 | 12,160 | 0.4 GB | 1.5 GB | 11.9 GB |
| BFuzed8/4 | 9,440 | 0.3 GB | 1.2 GB | 9.2 GB |
| NVFP4 | 7,040 | 0.2 GB | 0.9 GB | 6.9 GB |
| INT4 | 6,720 | 0.2 GB | 0.8 GB | 6.6 GB |

The memory is taken as the conversation grows. When VRAM is full, parts of a conversation move to RAM and the reply goes on. The model was trained with NVFP4, so the 4-bit types suit it better than most models.

A prompt of 1,035,915 tokens with BFuzed6.59 and INT8:

| GPU | Prefill tokens/s | Generation tokens/s |
|---|---|---|
| RTX 5080, Linux, 58 GB RAM | 5,041 | 117 |
| 2 x RTX 3090, Linux, 139 GB RAM | 2,317 | 119 |
| RTX 3090, Linux, 139 GB RAM | 2,313 | 102 |

## Images and video

Turn on [Vision](settings.md#vision). An image takes up to 16,384 tokens, by its size. While one is read, up to 3.4 GB of VRAM are borrowed, and other replies pause for that moment. The CPU or a second GPU can read them instead.

A video is read at two frames a second and scaled down until it fits into [Max video tokens](settings.md#max-video-tokens), with the time of each pair of frames beside it.

[Embeddings](api.md#embeddings) have 2,048 numbers for each text.

## Only this model

- **LoRA adapters**, merged into the weights when the model is loaded: [LoRA adapters](lora.md).
- **Fill in the middle**: `/v1/completions` with a `suffix`, for completion in editors.
- **MTP**, the prediction head of the model, as another way of [speculative decoding](settings.md#speculative-decoding). DFlash2 is faster.
