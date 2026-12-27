---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- bfuzed
- muse_glimmer
- dense
- lossless
- speculative-decoding
---

<p align="center">
  <a href="https://bfuzed.com">
    <img class="dark:hidden" src="https://raw.githubusercontent.com/BFuzed/BFuzed/main/docs/img/logo-light.webp" alt="BFuzed" width="420">
    <img class="hidden dark:block" src="https://raw.githubusercontent.com/BFuzed/BFuzed/main/docs/img/logo-dark.webp" alt="BFuzed" width="420">
  </a>
</p>

# Muse-Glimmer-1.5-30B for BFuzed

[Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) in seven levels, from lossless (40.6 GB) down to 16.6 GB. They run in [BFuzed](https://github.com/BFuzed/BFuzed), a free inference engine for NVIDIA GPUs on Windows and Linux.

All 30 billion weights work on every token, so pick the largest level that fits in your VRAM.

## Levels

| Level | File, GB | VRAM, GB | KLD | Top-1 match |
|---|---:|---:|---:|---:|
| BFuzed16 | 40.6 | 33.6 | lossless | lossless |
| BFuzed8.73 | 32.5 | 26.1 | 0.00007 | 99.8% |
| BFuzed8.19 | 30.5 | 24.2 | 0.00010 | 99.7% |
| BFuzed7.87 | 29.3 | 23.1 | 0.00017 | 99.7% |
| BFuzed7.33 | 27.3 | 21.2 | 0.00025 | 99.6% |
| BFuzed6.42 | 23.9 | 18.1 | 0.00078 | 99.3% |
| BFuzed4.46 | 16.6 | 11.3 | 0.0122 | 97.0% |

BFuzed16 holds the original BF16 weights bit for bit, and its result is 0.000007 from exact FP32 math. The number of a smaller level is its average of bits per weight. KLD (lower is closer) and Top-1 match compare these levels with the original in exact FP32 math. [What these figures mean](https://bfuzed.com/research/smaller-levels) VRAM sizes in GiB, as graphics cards count them. File sizes in GB.

For scale: the original itself, in the BF16 math of PyTorch, has a KLD of 0.000121. BFuzed8.19 is as close as that at half the size.

<p>
  <img class="dark:hidden" src="https://raw.githubusercontent.com/BFuzed/BFuzed/main/docs/research/figures/size-distance-muse-light.svg" alt="Size against distance from the exact result for Muse Glimmer 1.5 30B. BFuzed8.19 is as close as the original computed in BF16, at half the size." width="560">
  <img class="hidden dark:block" src="https://raw.githubusercontent.com/BFuzed/BFuzed/main/docs/research/figures/size-distance-muse-dark.svg" alt="Size against distance from the exact result for Muse Glimmer 1.5 30B. BFuzed8.19 is as close as the original computed in BF16, at half the size." width="560">
</p>

| Your VRAM | Suggested level |
|---|---|
| 16 GB | BFuzed4.46 |
| 24 GB | BFuzed6.42 |
| 32 GB | BFuzed8.19 |
| 48 GB (two GPUs) | BFuzed16 |

A level that does not fit runs, too, but much slower, because a part of it has to come from RAM. About 4 GB of every level always stays in RAM.

## Run it

1. [Download BFuzed](https://bfuzed.com/download), unpack it and start it.
2. Press **Download and start**, or choose a level under **Models**.
3. Connect your program to `http://127.0.0.1:8816/v1` with the model name `muse1.5-30b`.

The same in a terminal, while `bfuzed serve` runs in another one. In the folder of BFuzed, type `.\bfuzed` in PowerShell and `./bfuzed` on Linux:

```sh
bfuzed download muse1.5-30b:8.19
bfuzed load muse1.5-30b:8.19
```

BFuzed serves the model through APIs compatible with OpenAI and Anthropic. It has no chat window of its own; there are [settings to copy](https://bfuzed.com/docs/connect) for Claude Code, Codex, Open WebUI, Continue, Cline and OpenCode.

## Speed

| GPU | Level | Conversation | Code | Prefill, 32K prompt |
|---|---|---:|---:|---:|
| RTX 5090 | BFuzed16 | 65 | 128 | 3,800 ¹ |
| RTX 5090 | BFuzed8.19 | 115 | 195 | 4,060 |
| 2 x RTX 4090 | BFuzed16 | 44 | 94 | 4,886 |
| RTX 4090 | BFuzed6.42 | 82 | 158 | 3,196 |
| RTX 3090 | BFuzed6.42 | 59 | 104 | 1,342 |
| RTX 5080 | BFuzed4.46 | 98 | 226 | 3,921 |

Tokens/s, one request, temperature 0.6. ¹ With a prompt of 28K tokens. The highest speed on an RTX 5090 is 2,049 tokens/s in generation (a small change in a code file, at temperature 0) and 6,505 in prefill (a prompt of 32K tokens), both with BFuzed4.46. [All GPUs, levels and tests](https://bfuzed.com/benchmarks)

## How it works

BFuzed16 stores the exponents of the BF16 weights in fewer bits and leaves sign and fraction as they are. The GPU restores every weight bit for bit while it computes. In the smaller levels each matrix has its own number of bits: the more it matters for the output, the more it gets. A draft model proposes tokens and the model checks them, so replies come faster and stay the same, token for token.

[Lossless compression](https://bfuzed.com/research/lossless-compression) · [Smaller levels](https://bfuzed.com/research/smaller-levels) · [Inside the engine](https://bfuzed.com/research/inside-the-engine)

## Files

| File | What it is |
|---|---|
| `Muse-Glimmer-1.5-30B-BFuzed8.19.bfuzed` or another level | the model |
| `Muse-Glimmer-1.5-30B-DFlash2.bfuzed`, 1.2 GB | optional: the draft model |

BFuzed downloads what it needs. By hand, in the folder of BFuzed:

```sh
hf download BFuzed/Muse-Glimmer-1.5-30B-BFuzed --local-dir Models/Muse-Glimmer-1.5-30B-BFuzed --include "*BFuzed8.19*" --include "*DFlash2*" --include "config.json"
```

`SHA256SUMS.txt` lists the checksums. BFuzed also checks the weights when it loads them and while it runs.

## Credits and license

- **Model:** [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) by Meta, Apache License 2.0 ([LICENSE](LICENSE)). Meta's [usage policy](USAGE_POLICY.md) applies. The files here are converted to BFuzed's format, the smaller levels quantized.
- **Draft model:** [Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) by Meta, Apache License 2.0, quantized and repacked for BFuzed.
- **Smaller levels:** the quantized weights use the EXL3 format of [ExLlamaV3](https://github.com/turboderp-org/exllamav3), MIT License.
