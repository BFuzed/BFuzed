# Inside the engine

There are five places where an engine can lose what the weights hold. This page shows what BFuzed does at each of them.

<ul class="brief">
<li>Lossless weights are not enough. Math, KV cache, speculative decoding and memory chips can change the result as well.</li>
<li>BFuzed16 comes closer to the exact result than the BF16 computation of PyTorch. Its distance is 18 times smaller with Muse Glimmer 1.5 30B and 1.8 times smaller with Qwen 4 35B.</li>
<li>Speculative decoding and other requests do not change a single token of a reply.</li>
</ul>

<figure>
<picture>
<source media="(prefers-color-scheme: dark)" srcset="figures/five-places-dark.svg">
<img src="figures/five-places-light.svg" width="560" alt="Weights: BFuzed16 restores every bit. Math: FP32 between the layers and in long sums. KV cache: every bit of BF16, over 20% smaller. Next token: only tokens the model chose itself. Memory: checksums while loading and running.">
</picture>
<br>
<figcaption>What can be lost at each place, and what BFuzed does there.</figcaption>
</figure>

## The measure

The exact result is what the original weights give in FP32 math. The usual computation is BF16, as in PyTorch and the servers built on it: the result of every operation is rounded to 8 significant bits. The distance between two results is the [KLD](smaller-levels.md#how-closeness-is-measured), the difference in the probabilities of the next token.

| KLD from the exact result | BF16 as in PyTorch | BFuzed16 |
|---|---:|---:|
| Muse Glimmer 1.5 30B | 0.000121 | 0.0000066 |
| Qwen 4 35B | 0.0141 | 0.0080 |

Muse: the texts of [Smaller levels](smaller-levels.md). Qwen: 420 places in texts of 4K to 134K tokens, where a test program of BFuzed computed both FP32 and BF16 after Qwen's own code.

Qwen 4 35B has a floor. It chooses 8 of 256 experts for each token, and a tiny difference can change that choice. Two FP32 computations that only add in a different order are already up to a third of the BF16 distance apart.

## 1. Weights

BFuzed16 restores the original weights bit for bit: [Lossless compression](lossless-compression.md). The smaller levels lose a measured amount: [Smaller levels](smaller-levels.md).

## 2. Math

Each layer of a model adds its result to a running sum that passes through all layers. In BF16, every one of these results is rounded by up to 0.4%. BFuzed keeps the running sum in FP32, as [llama.cpp](https://github.com/ggml-org/llama.cpp) does, and long sums inside a matrix product as well. Short partial sums of Muse Glimmer 1.5 30B use FP16, which is eight times finer than BF16 and twice as fast on the GPU as FP32.

The order of a sum matters, too. With floating-point numbers, $(a+b)+c$ and $a+(b+c)$ can differ. In many engines the order depends on how many requests run together, so the same prompt can get [another reply on a busy server](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/).

In BFuzed the order depends only on the matrix and on the position in the text. A request gets the same tokens alone or beside others, with drafts or without, and with a part of the model in RAM.

## 3. KV cache

The KV cache holds a key and a value, two rows of numbers, for each earlier token. Later tokens read them again and again, so an error made here stays for the rest of the conversation.

BFuzed rounds keys and values to BF16, as PyTorch does. From there on nothing is lost. For each group of 128 numbers it notes the largest exponent. A number keeps its sign and fraction in 8 bits. A code of 4 bits says how far its exponent lies below the largest. The few that lie further away go to a short list. So 256 numbers take

$$256 + 128 + 16 = 400 \text{ bytes instead of } 512.$$

The list has room for 7 of the 256 numbers. In a text of 256K tokens, 99.99% of the lists held at most two. A number without a place would be stored as nearly zero, and the log would say so. In the tests, every number had its place:

- Muse Glimmer 1.5 30B: the 1.7 billion keys and values of this text were read back. All of them were equal.
- Qwen 4 35B: after a text of 311,611 tokens, the output was the same bit for bit as with a BF16 cache.

| Bytes per token | BF16 | BFuzed16 KV cache |
|---|---:|---:|
| Muse Glimmer 1.5 30B | 13,312 | 10,400 |
| Qwen 4 35B | 21,760 | 17,280 |

Other types can be [chosen in the settings](../settings.md#kv-cache-type). FP16 takes as much memory as BF16 and rounds eight times finer: with it, the KLD of BFuzed16 falls from 0.0000066 to 0.0000013 (Muse Glimmer 1.5 30B). Smaller types such as INT8 and NVFP4 are not lossless.

## 4. The next token

In speculative decoding a small draft model proposes the next tokens, and the model checks all of them in one step. The [usual method](https://arxiv.org/abs/2211.17192) keeps the probabilities, but not the text: with the same seed, a reply with drafts can differ from one without.

BFuzed draws every token with the same random number as without drafts. It keeps a draft only if it is exactly the token that was drawn. The math does not depend on the number of drafts either, as section 2 shows. So the reply is the same word for word, at every temperature.

How much time this saves depends on the text. BFuzed8.19 of Muse Glimmer 1.5 30B on an RTX 5090, tokens/s:

| Without drafts | Conversation | Code | JSON |
|---:|---:|---:|---:|
| 55 | 114 | 208 | 258 |

## 5. Memory

Most desktop computers have no ECC memory, which would find and repair flipped bits. In a [field study at Google](https://research.google/pubs/dram-errors-in-the-wild-a-large-scale-field-study/), more than 8% of the memory modules had errors within a year. One flipped bit in an exponent can make a weight many times too large, and nothing reports it.

Every model file therefore carries checksums (CRC32C) of its weights. BFuzed compares them while it loads the model, and repeatedly while requests run, in RAM and in VRAM. One pass over the GPU takes about a minute. A damaged part is read from the file again. The check pauses while no request runs.

## What BFuzed trades for speed

8-bit prefill reads the prompts of Muse Glimmer 1.5 30B about 1.5 times as fast and is slightly less exact. It is on by default only for BFuzed4.46. There it adds 0.00004 to the KLD, which is within chance. On RTX 30 GPUs this level also generates in 8 bits, 16% to 33% faster and with a KLD of 0.0126 instead of 0.0122. BFuzed16 uses neither.

## Sources

- H. He, [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/), Thinking Machines Lab, 2025.
- Y. Leviathan et al., [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192), ICML 2023.
- B. Schroeder et al., [DRAM Errors in the Wild: A Large-Scale Field Study](https://research.google/pubs/dram-errors-in-the-wild-a-large-scale-field-study/), SIGMETRICS 2009.
