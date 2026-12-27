<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/logo-dark.webp">
    <img src="docs/img/logo-light.webp" alt="BFuzed" width="480">
  </picture>
</p>

<h3 align="center">Quality-focused inference for local LLMs</h3>

<p align="center">
  <a href="https://bfuzed.com">Website</a> ·
  <a href="https://github.com/BFuzed/BFuzed/releases/latest">Download</a> ·
  <a href="docs/README.md">Documentation</a> ·
  <a href="https://huggingface.co/BFuzed">Models</a> ·
  <a href="https://bfuzed.com/benchmarks">Benchmarks</a>
</p>

BFuzed is a free inference engine for NVIDIA GeForce GPUs, made to keep the quality of the original model. It runs Qwen 4 35B and Muse Glimmer 1.5 30B, lossless or in smaller, quantized levels, and serves them through OpenAI and Anthropic compatible APIs. You manage it in a web interface or in the desktop app for Windows. There is no account, and your prompts and replies stay on your computer.

<p align="center">
  <img src="docs/img/dashboard-dark.webp" alt="The BFuzed Dashboard with two running requests" width="900">
</p>

- **Lossless compression.** BFuzed16 holds the original BF16 weights bit for bit in a file about 30% smaller. [How it works](docs/research/lossless-compression.md)
- **Precise math.** With BFuzed16, results are closer to exact FP32 than with BF16 math in PyTorch. [Inside the engine](docs/research/inside-the-engine.md)
- **Lossless KV cache.** Conversations take over 20% less memory than in a BF16 cache, with nothing lost.
- **Speculative decoding.** A small draft model proposes tokens and the model checks them. Replies come faster and stay word for word the same.

## Download

| Edition | System | What you get |
|---|---|---|
| **BFuzed Studio** | Windows | Desktop app with tray icon and mini window; frees the GPU for games |
| **BFuzed** | Windows, Linux | Web interface and terminal, also for servers |

Get it from the [latest release](https://github.com/BFuzed/BFuzed/releases/latest), unpack it and start it. Windows shows a warning because BFuzed is a project of one person and has no code-signing certificate: press **More info**, then **Run anyway**. [Check a download](docs/updates.md#check-a-download)

## Quick start

1. Start `BFuzed Studio.exe` or `bfuzed.exe`. On Linux, run `./bfuzed --open`.
2. Press **Download and start**. BFuzed suggests a model and a level for your GPU.
3. Connect your program to `http://127.0.0.1:8816/v1`, or ask from a terminal, here on Linux ([on Windows](docs/connect.md#curl)):

```sh
curl http://127.0.0.1:8816/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Name three primes."}]}'
```

BFuzed has no chat window of its own. There are [settings to copy](docs/connect.md) for Claude Code, Codex, Open WebUI, Continue, Cline and OpenCode.

## Supported

- **Models:** [Qwen 4 35B](https://huggingface.co/BFuzed/Qwen4-35B-A3B-BFuzed) and [Muse Glimmer 1.5 30B](https://huggingface.co/BFuzed/Muse-Glimmer-1.5-30B-BFuzed), in BFuzed's own format, no GGUF.
- **GPUs:** NVIDIA GeForce RTX 30, 40 and 50 series, one or two, driver 580 or newer.
- **Memory:** 10 GB of VRAM for Qwen 4 35B, 16 GB for Muse Glimmer 1.5 30B (8 GB with a part of it in RAM, much slower). 16 GB of RAM, 32 to 48 GB when a part of Qwen stays there.
- **Systems:** Windows 10 (version 1903) or newer. Linux with glibc 2.38 or newer, such as Ubuntu 24.04.
- **APIs:** OpenAI Chat Completions, Responses, Completions and Embeddings. Anthropic Messages.
- **Features:** images, video, documents, tools, JSON schemas, and up to 1,048,576 tokens of context.

## Speed and quality

Tokens/s for one request on an RTX 5090, at temperature 0.6:

| Level | VRAM, GB | File, GB | Top-1 match | Conversation | Code | Highest | Prefill, 32K |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen 4 35B** BFuzed16 | 46.1 | 52.7 | lossless | 268 | 298 | 564 | 11,360 |
| BFuzed6.59 | 25.3 | 29.9 | 96.6% | 346 | 548 | 828 | 13,483 |
| **Muse Glimmer 1.5 30B** BFuzed16 | 33.6 | 40.6 | lossless | 65 | 128 | 230 | 3,800 ¹ |
| BFuzed8.19 | 24.2 | 30.5 | 99.7% | 115 | 195 | 1,849 | 4,060 |
| BFuzed4.46 | 11.3 | 16.6 | 97.0% | 181 | 376 | 2,049 | 6,505 |

Qwen 4 35B also needs one file of 41.0 GB for all levels. The number of a smaller level is its average of bits per weight. Top-1 match says how often it picks the same next token as the original. Highest: a small change in a code file, at temperature 0. ¹ With a prompt of 28K tokens. [All levels and GPUs, and other engines](https://bfuzed.com/benchmarks)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/research/figures/size-distance-muse-dark.svg">
    <img src="docs/research/figures/size-distance-muse-light.svg" alt="Size against distance from the exact result for Muse Glimmer 1.5 30B. BFuzed8.19 is as close as the original computed in BF16, at half the size." width="560">
  </picture>
</p>

<p align="center"><sub>Muse Glimmer 1.5 30B. <a href="docs/research/smaller-levels.md">How the distance is measured</a></sub></p>

## Documentation

- **Use:** [Getting started](docs/start.md) · [Settings](docs/settings.md) · [Terminal](docs/terminal.md) · [API](docs/api.md) · [Linux and servers](docs/linux.md) · [Troubleshooting](docs/troubleshooting.md)
- **Understand:** [Running a local LLM without losing quality](docs/research/local-llm-quality.md) · [Lossless compression](docs/research/lossless-compression.md) · [Smaller levels](docs/research/smaller-levels.md) · [Inside the engine](docs/research/inside-the-engine.md)
- **Ask:** [Issues](https://github.com/BFuzed/BFuzed/issues) · [Report a vulnerability](SECURITY.md)

## Build from source

You need CUDA 13.1, CMake 3.24 or newer, Ninja, and Visual Studio 2022 or GCC 13. Run `build.bat` in an x64 Native Tools Command Prompt, or `./build.sh`.

## License

Free. Source available. The [license](LICENSE.txt) covers personal use, research, education, content you create, and use inside a company. Offering BFuzed to others as a product or a service needs written permission.

Qwen 4 35B is by Qwen and Muse Glimmer 1.5 30B by Meta, both under the Apache License 2.0; Meta's usage policy applies to Muse. Parts of the engine are derived from [Basalt](https://github.com/jesdga95/basalt) and [Strata](https://github.com/Niko1221/Strata), and its grammar code from [llama.cpp](https://github.com/ggml-org/llama.cpp). The smaller levels use the EXL3 format of [ExLlamaV3](https://github.com/turboderp-org/exllamav3). [Third-party licenses](THIRD_PARTY_LICENSES.md)
