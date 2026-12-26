# Muse Glimmer 1.5 30B

For code and agents, fast when the level fits in VRAM. Made by Meta, Apache License 2.0; [Meta's usage policy](https://huggingface.co/BFuzed/Muse-Glimmer-1.5-30B-BFuzed/blob/main/USAGE_POLICY.md) applies. It reads text, images, video and documents, reasons, and calls tools, with up to 1,048,576 tokens of context.

All of its 30 billion weights work on each token. When a part of them has to come from RAM, it becomes much slower. So choose the largest level that fits.

## Levels

| Level | File | VRAM for its weights | KLD | Top-1 match |
|---|---|---|---|---|
| BFuzed16, lossless | 40.6 GB | 33.6 GB | lossless | lossless |
| BFuzed8.73 | 32.5 GB | 26.1 GB | 0.00007 | 99.8% |
| BFuzed8.19 | 30.5 GB | 24.2 GB | 0.00010 | 99.7% |
| BFuzed7.87 | 29.3 GB | 23.1 GB | 0.00017 | 99.7% |
| BFuzed7.33 | 27.3 GB | 21.2 GB | 0.00025 | 99.6% |
| BFuzed6.42 | 23.9 GB | 18.1 GB | 0.00078 | 99.3% |
| BFuzed4.46 | 16.6 GB | 11.3 GB | 0.0122 | 97.0% |

About 4.2 GB of each file stays in RAM: the token embeddings and the vision encoder. The [draft model](models.md#draft-model) has 1.2 GB. KLD (lower is closer) and Top-1 match against the original weights in exact FP32 math, on 33,482 tokens of agent sessions, code, math and WikiText.

For scale: by the same measure, the original weights in the BF16 math of PyTorch have a KLD of 0.000121 and a Top-1 match of 99.67%. BFuzed16 (0.0000066, 99.95%) is closer, BFuzed8.19 (0.000101, 99.70%) about as close.

## Speed

Generation in tokens/s, one request, replies of 600 tokens at temperature 0.6. How much speculative decoding brings depends on the text: code, lists and repeated phrases gain most, free prose least.

**Everyday questions**

| GPU | BFuzed16 | BFuzed8.73 | BFuzed8.19 | BFuzed7.87 | BFuzed7.33 | BFuzed6.42 | BFuzed4.46 |
|---|---|---|---|---|---|---|---|
| RTX 5090, Windows, 96 GB RAM | 65 | 98 | 114 | 119 | 120 | 137 | 176 |
| 2 x RTX 4090, Linux, 138 GB RAM | 44 | 58 | 65 | 65 | 71 | 82 | 110 |
| 2 x RTX 5080, Linux, 112 GB RAM |  |  | 53 |  |  |  | 116 |
| RTX 4090, Linux, 138 GB RAM |  |  |  |  |  | 82 | 109 |
| RTX 3090, Linux, 130 GB RAM |  |  |  |  |  | 59 | 79 |
| RTX 5080, Linux, 112 GB RAM |  |  |  |  |  |  | 98 |

**Questions about code**

| GPU | BFuzed16 | BFuzed8.73 | BFuzed8.19 | BFuzed7.87 | BFuzed7.33 | BFuzed6.42 | BFuzed4.46 |
|---|---|---|---|---|---|---|---|
| RTX 5090, Windows, 96 GB RAM | 103 | 202 | 208 | 222 | 249 | 262 | 364 |
| 2 x RTX 4090, Linux, 138 GB RAM | 94 | 106 | 122 | 125 | 143 | 158 | 229 |
| 2 x RTX 5080, Linux, 112 GB RAM |  |  | 118 |  |  |  | 225 |
| RTX 4090, Linux, 138 GB RAM |  |  |  |  |  | 158 | 227 |
| RTX 3090, Linux, 130 GB RAM |  |  |  |  |  | 104 | 136 |
| RTX 5080, Linux, 112 GB RAM |  |  |  |  |  |  | 226 |

**More kinds of text** (RTX 5090, Windows, 96 GB RAM)

| | BFuzed16 | BFuzed8.73 | BFuzed8.19 | BFuzed7.87 | BFuzed7.33 | BFuzed6.42 | BFuzed4.46 |
|---|---|---|---|---|---|---|---|
| Prose | 62 | 84 | 92 | 97 | 102 | 115 | 159 |
| Structured output | 107 | 237 | 258 | 276 | 281 | 329 | 433 |
| Rewriting a code file, the first 2,500 tokens, temperature 0 | 226 | 1,389 | 1,621 | 1,711 | 1,701 | 1,609 | 1,995 |

**Prefill**, a prompt of 32,000 tokens

| GPU | BFuzed16 | BFuzed8.73 | BFuzed8.19 | BFuzed7.87 | BFuzed7.33 | BFuzed6.42 | BFuzed4.46 |
|---|---|---|---|---|---|---|---|
| RTX 5090, Windows, 96 GB RAM | 3,685 ¹ | 3,774 | 3,891 | 3,981 | 3,941 | 4,116 | 6,258 |
| 2 x RTX 4090, Linux, 138 GB RAM | 4,886 | 5,462 | 5,726 | 5,755 | 5,766 | 5,612 | 8,489 |
| 2 x RTX 5080, Linux, 112 GB RAM |  |  | 4,525 |  |  |  | 6,922 |
| RTX 4090, Linux, 138 GB RAM |  |  |  |  |  | 3,196 | 4,826 |
| RTX 3090, Linux, 130 GB RAM |  |  |  |  |  | 1,342 | 2,000 |
| RTX 5080, Linux, 112 GB RAM |  |  |  |  |  |  | 3,921 |

¹ With a prompt of 28K tokens.

**Loading and the first token** (RTX 5090, Windows, 96 GB RAM, model files on a PCIe 4 SSD that reads 6 GB/s)

| | BFuzed16 | BFuzed8.19 | BFuzed4.46 |
|---|---|---|---|
| Ready after the click | 7.1 s | 5.7 s | 3.3 s |
| The same when the file is still in RAM | 7.1 s | 4.1 s | 2.7 s |
| First token of a short question | 299 ms | 110 ms | 61 ms |

**Several requests at once**, all of them together (RTX 5090, Windows, 96 GB RAM)

| Requests | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| BFuzed8.19 | 267 | 491 | 804 | 1,195 | 1,484 |
| BFuzed4.46 | 464 | 740 | 1,095 | 1,382 | 1,673 |

BFuzed16 is larger than 32 GB of VRAM: a part of it is read from RAM in every step, and a reply in a conversation is written at 65 tokens/s.

## Memory

The weights come first, the context gets the rest. Auto takes as many tokens as fit, at least 32,768; the Dashboard says how many.

- **A longer context than fits**: a part of the model makes room for the conversation and moves to RAM. Replies are the same and slower.
- **Another program needs VRAM**: conversations that wait move to RAM first, then the newest running one, which comes back when there is room. BFuzed16 moves a further part of the model. It is taken back after half a minute.
- **Two GPUs** divide the layers when one cannot hold the model, or when both are equally fast and the second one is free. Long prompts are then read about 1.7 times as fast, and several requests are answered faster; a single reply runs at the speed of one GPU.

## Long conversations

A conversation takes 0.15 GB, and memory for each token. How much, the [KV cache type](settings.md#kv-cache-type) decides:

| KV cache type | Bytes for each token | Tokens beside BFuzed8.19 on a GPU with 32 GB |
|---|---|---|
| FP16 | 13,312 | 188,000 |
| BFuzed16 (Auto) | 10,400 | 240,000 |
| FP16 / INT8 | 10,192 | 245,000 |
| BFuzed16/8 | 8,736 | 286,000 |
| INT8 | 7,072 | 354,000 |
| BFuzed8/4 | 5,312 | 471,000 |
| NVFP4 | 3,744 | 669,000 |
| INT4 | 3,536 | 708,000 |

BFuzed16/8 stays closest to BFuzed16, then INT8. The 4-bit types change the replies of this model noticeably in long conversations: at 256K tokens the likeliest token is another one in 17 to 29 of 100 places, with INT8 in 6. Take a smaller level before one of them.

## Reasoning

The model always thinks before it answers. How much, Reasoning effort says:

| Reasoning effort | |
|---|---|
| Hidden | thinks as little as it can, and the reasoning is left out of the reply. It still counts as output |
| Low, Medium, High | in steps |
| Extra high | what the makers recommend; Auto |

In requests `off`, `none` and `minimal` mean Hidden, `max` means Extra high. Without an effort, a budget in a request (`thinking.budget_tokens`) chooses it: up to 2,048 tokens Low, up to 8,192 Medium, above that High.

The model was trained to see its own earlier reasoning. If your client keeps it and sends it back (`reasoning_content`, `reasoning` items, `thinking` blocks), it uses it.

## 8-bit prefill and generation

Two ways to be faster and a little less exact. 8-bit prefill is on by default for BFuzed4.46, 8-bit generation for BFuzed4.46 on RTX 30 GPUs. BFuzed16 never uses them. The tables show what changes when they are on.

**8-bit prefill** changes how a prompt is computed, not how a reply is:

| | Prefill, 32K prompt | KLD | Top-1 match |
|---|---|---|---|
| BFuzed4.46 | 52% faster | +0.00004, within chance | the same |
| BFuzed7.33 | 48% faster | +0.00008 | 0.1 points lower |
| BFuzed8.19 | 51% faster | +0.0001 | 0.1 points lower |

Measured on 37,546 tokens that follow a prompt, against BFuzed16.

Behind long documents every small difference grows: after 8K to 32K tokens of news, BFuzed8.19 with 8-bit prefill chooses the same token as the original 2 points less often than without it.

**8-bit generation** on an RTX 3090:

| | BFuzed4.46 | BFuzed6.42 |
|---|---|---|
| Conversation | 22% faster | 10% faster |
| Code | 16% faster | 15% faster |
| Structured text | 33% faster | 23% faster |
| KLD | +0.0004 | +0.0006 |

## Images and video

Turn on [Vision](settings.md#vision). An image takes up to 4,096 tokens; larger ones are scaled down. JPEG, PNG, BMP and GIF always work; WebP, AVIF, HEIC and TIFF need FFmpeg, as video does. A video is read at two frames a second, at most 600 frames. While one is read, up to 0.7 GB of VRAM are borrowed; 2.5 GB of RAM are taken as long as Vision is on.

## Replies

A reply of this model can consist of several messages: reasoning, a word to the user while it goes on working, tool calls, the answer. Each API gets them in the order they were written: Chat Completions as one `content` with blank lines between, Responses and Messages as an item or a block for each.

- **The date** stands in the instructions the model gets. `"chat_template_kwargs": {"current_date": "2026-01-31"}` in a request sets another one.
- **[Embeddings](api.md#embeddings)** have 6,656 numbers for each text.
- The `suffix` of `/v1/completions` does not exist with this model.
