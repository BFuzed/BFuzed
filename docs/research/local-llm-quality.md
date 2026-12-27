# Running a local LLM without losing quality

Most models that run at home are changed copies of the original. This page shows where quality gets lost, how much, and which files and engines keep it.

<ul class="brief">
<li>The file matters most. The original BF16 weights lose nothing, 8-bit files lose very little, and 4-bit files lose about a hundred times as much as 8-bit files.</li>
<li>The engine decides the rest: how it rounds between the layers, and how it stores the KV cache.</li>
<li>BFuzed is an inference engine made for quality: lossless weights, math more precise than BF16, and a lossless KV cache. It is free and runs two models on NVIDIA GeForce cards. For other models, llama.cpp with a BF16 or 8-bit file loses little.</li>
</ul>

## How quality is measured

The original model gives every possible next token a probability. A copy that gives the same probabilities is as good as the original. The distance between the two is the [KLD](smaller-levels.md#how-closeness-is-measured): 0 is identical, lower is closer. It shows small losses that a test with questions misses.

## Where quality gets lost

1. **In the file.** Most files for home computers are quantized: each weight has 4 to 8 bits instead of 16. This is the largest loss.
2. **In the math.** Engines built on PyTorch usually round the result of every step to BF16. With Muse Glimmer 1.5 30B, this alone moves the result as far as a good 8-bit file does, even with the original weights.
3. **In the KV cache.** Many engines can store it in 8 or 4 bits to save memory. An error there stays for the rest of the conversation.
4. **In the prompt.** A wrong chat template harms replies, whatever the file. Use the one that comes with the model, and the sampling settings of its maker.

Speculative decoding is not on this list. Done exactly, it makes replies faster and does not change them: [The next token](inside-the-engine.md#4-the-next-token).

## How much each file loses

Muse Glimmer 1.5 30B, compared with the original weights in exact FP32 math. BFuzed 1.1.0, December 2026.

| Weights | VRAM, GB | KLD |
|---|---:|---:|
| **BFuzed16** | 33.6 | lossless |
| **BFuzed8.19** | 24.2 | 0.000101 |
| Q8_K_XL, GGUF | 30.0 | 0.000109 |
| Q8_0, GGUF | 26.2 | 0.000262 |
| UD-Q6_K_XL, GGUF | 23.1 | 0.000698 |
| **BFuzed6.42** | 18.1 | 0.000778 |
| **BFuzed4.46** | 11.3 | 0.012166 |
| UD-Q4_K_XL, GGUF | 13.9 | 0.028208 |

For scale: the rounding of BF16 math in PyTorch alone makes a KLD of 0.000121. At 8 bits the loss is one to two times that, at 6 bits about 6 times, at 4 bits 100 to 230 times. You are unlikely to notice the loss at 8 bits in a chat.

All formats, also for Qwen 4 35B, and how this was measured: [Smaller levels](smaller-levels.md).

## What each engine keeps

| Engine | Weights | Between the layers | KV cache | Made for |
|---|---|---|---|---|
| **BFuzed** | lossless BF16, and smaller levels | FP32 | every bit of BF16, or smaller types | quality on one or two NVIDIA GeForce cards, two models |
| llama.cpp, also inside LM Studio and Ollama | GGUF, from BF16 down to 2 bits | FP32 | FP16, or smaller types | most models on almost any computer |
| vLLM | original BF16, FP8 and other formats | BF16 | BF16, or smaller types | many users on a server |

The defaults for a model with BF16 weights. The first KV cache type is the default, the others can be chosen.

## Which one to take

- **Qwen 4 35B or Muse Glimmer 1.5 30B on an NVIDIA GeForce card, quality first:** [BFuzed](https://bfuzed.com/). Take BFuzed16 if it fits in your VRAM, else the largest level that does. [Which level for your GPU](https://bfuzed.com/models)
- **Another model, an AMD card or a Mac:** llama.cpp, LM Studio or Ollama, with a BF16 or Q8_0 file and the KV cache left at its default.
- **A server for many users:** vLLM with the original weights.
- **Speed first:** compare on your own card. With Qwen 4 35B on an RTX 5090, Basalt was faster than BFuzed: [Benchmarks](https://bfuzed.com/benchmarks#formats).

## Sources

- Measurements: [compare.json](https://github.com/BFuzed/BFuzed/blob/main/bench/compare.json), with the settings of every engine.
- [llama.cpp](https://github.com/ggml-org/llama.cpp), options of its server: type of the KV cache.
- vLLM, [engine arguments](https://docs.vllm.ai/en/latest/configuration/engine_args.html): type of weights, activations and KV cache.
- [LM Studio](https://lmstudio.ai/docs/app) and [Ollama](https://github.com/ollama/ollama#supported-backends): what they run on.
