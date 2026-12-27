---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- bfuzed
- qwen4_moe
- moe
- lossless
- speculative-decoding
---

<p align="center">
  <a href="https://bfuzed.com">
    <img class="dark:hidden" src="https://raw.githubusercontent.com/BFuzed/BFuzed/main/docs/img/logo-light.webp" alt="BFuzed" width="420">
    <img class="hidden dark:block" src="https://raw.githubusercontent.com/BFuzed/BFuzed/main/docs/img/logo-dark.webp" alt="BFuzed" width="420">
  </a>
</p>

# Qwen4-35B-A3B for BFuzed

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) in four levels, from lossless (52.7 GB) down to 29.9 GB. They run in [BFuzed](https://github.com/BFuzed/BFuzed), a free inference engine for NVIDIA GPUs on Windows and Linux.

A GPU with 10 GB of VRAM is enough. What does not fit in VRAM stays in RAM. The model gets slower then, but much less than a dense one, because about 3 of its 35 billion weights work on each token.

## Levels

Each level needs its own file and the PLE file (41.0 GB), a lossless lookup table that all levels share. The PLE stays on the SSD.

| Level | File, GB | VRAM, GB | KLD | Top-1 match |
|---|---:|---:|---:|---:|
| BFuzed16 | 52.7 | 46.1 | lossless | lossless |
| BFuzed8.88 | 40.3 | 34.9 | 0.0114 | 97.5% |
| BFuzed7.89 | 35.8 | 30.8 | 0.0155 | 97.1% |
| BFuzed6.59 | 29.9 | 25.3 | 0.0225 | 96.6% |

BFuzed16 holds the original BF16 weights bit for bit. The number of a smaller level is its average of bits per weight. These levels are compared with BFuzed16: KLD (lower is closer) on WikiText, Top-1 match on conversations. [What these figures mean](https://bfuzed.com/research/smaller-levels) VRAM sizes in GiB, as graphics cards count them. File sizes in GB.

Compared with other formats, on other texts than in the table (agent sessions, code, math and text), so the KLD is slightly higher:

<p>
  <img class="dark:hidden" src="https://raw.githubusercontent.com/BFuzed/BFuzed/main/docs/research/figures/size-distance-qwen-light.svg" alt="Size against distance from the original for Qwen 4 35B. BFuzed8.88 and 7.89 are closer than UD-Q8_K_XL and the MXFP8 file of Basalt. BFuzed6.59 is level with UD-Q6_K_XL and MXFP8 at a smaller size." width="560">
  <img class="hidden dark:block" src="https://raw.githubusercontent.com/BFuzed/BFuzed/main/docs/research/figures/size-distance-qwen-dark.svg" alt="Size against distance from the original for Qwen 4 35B. BFuzed8.88 and 7.89 are closer than UD-Q8_K_XL and the MXFP8 file of Basalt. BFuzed6.59 is level with UD-Q6_K_XL and MXFP8 at a smaller size." width="560">
</p>

| Your VRAM | Suggested level | Weights in | RAM you need |
|---|---|---|---:|
| 10 or 12 GB | BFuzed6.59 | VRAM and RAM | 48 GB |
| 16 or 24 GB | BFuzed6.59 | VRAM and RAM | 32 GB |
| 32 GB | BFuzed6.59 | VRAM | 16 GB |
| 64 GB (two GPUs) | BFuzed16 | VRAM | 16 GB |

With less RAM, a part of the model is read from the SSD, which is very slow.

The larger levels also run on smaller cards, with more of them in RAM and mostly slower. They are closer to the original and need more RAM: 64 GB for BFuzed16 at full speed.

## Run it

1. [Download BFuzed](https://bfuzed.com/download), unpack it and start it.
2. Press **Download and start**, or choose a level under **Models**.
3. Connect your program to `http://127.0.0.1:8816/v1` with the model name `qwen4-35b`.

The same in a terminal, while `bfuzed serve` runs in another one. In the folder of BFuzed, type `.\bfuzed` in PowerShell and `./bfuzed` on Linux:

```sh
bfuzed download qwen4-35b:6.59
bfuzed load qwen4-35b:6.59
```

BFuzed serves the model through APIs compatible with OpenAI and Anthropic. It has no chat window of its own; there are [settings to copy](https://bfuzed.com/docs/connect) for Claude Code, Codex, Open WebUI, Continue, Cline and OpenCode.

## Speed

| GPU | Level | Conversation | Code | Prefill, 32K prompt |
|---|---|---:|---:|---:|
| RTX 5090 | BFuzed16 | 268 | 298 | 11,360 |
| RTX 5090 | BFuzed6.59 | 346 | 548 | 13,483 |
| RTX 4090 | BFuzed6.59 | 206 | 324 | 9,051 |
| RTX 3090 | BFuzed6.59 | 140 | 210 | 4,806 |

Tokens/s, one request, temperature 0.6. The highest speed on an RTX 5090 is 828 tokens/s in generation (a small change in a code file, at temperature 0) and 14,860 in prefill (a prompt of 128K tokens). [All GPUs, levels and tests](https://bfuzed.com/benchmarks)

## How it works

BFuzed16 stores the exponents of the BF16 weights in fewer bits and leaves sign and fraction as they are. The GPU restores every weight bit for bit while it computes. The smaller levels quantize the experts, and BFuzed6.59 also about half of the other weights. A draft model proposes tokens and the model checks them, so replies come faster and stay the same, token for token.

[Lossless compression](https://bfuzed.com/research/lossless-compression) · [Smaller levels](https://bfuzed.com/research/smaller-levels) · [Inside the engine](https://bfuzed.com/research/inside-the-engine)

## Files

| File | What it is |
|---|---|
| `Qwen4-35B-A3B-BFuzed6.59.bfuzed` or another level | the model |
| `Qwen4-35B-A3B-BFuzed-PLE.bfuzed`, 41.0 GB | the lookup table, needed by every level |
| `Qwen4-35B-A3B-DFlash2.safetensors`, 0.8 GB | optional: the draft model |

BFuzed downloads what it needs. By hand, in the folder of BFuzed:

```sh
hf download BFuzed/Qwen4-35B-A3B-BFuzed --local-dir Models/Qwen4-35B-A3B-BFuzed --include "*BFuzed6.59*" --include "*PLE*" --include "*DFlash2*" --include "config.json"
```

`SHA256SUMS.txt` lists the checksums. BFuzed also checks the weights when it loads them and while it runs.

## Credits and license

- **Model:** [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by Qwen, Apache License 2.0 ([LICENSE](LICENSE)). The files here are converted to BFuzed's format, the smaller levels quantized.
- **Draft model:** [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), Apache License 2.0 ([LICENSE-DFlash2](LICENSE-DFlash2)), unmodified, under another file name.
- **Smaller levels:** the quantized weights use the EXL3 format of [ExLlamaV3](https://github.com/turboderp-org/exllamav3), MIT License.
