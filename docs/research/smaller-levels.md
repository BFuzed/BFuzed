# Smaller levels, and how close they stay

A smaller level stores the weights in fewer bits. This page shows how the bits are chosen, and how far each level is from the original.

<ul class="brief">
<li>Every matrix gets its own number of bits. Matrices that matter more for the output get more of them, and some stay lossless.</li>
<li>KLD measures how far a level moves the probabilities of the next token. 0 is identical, lower is closer.</li>
<li>BFuzed8.19 is half the size of the original Muse Glimmer 1.5 30B. It is as close to the exact result as the original in the BF16 math of PyTorch.</li>
</ul>

<figure>
<picture>
<source media="(prefers-color-scheme: dark)" srcset="figures/size-distance-muse-dark.svg">
<img src="figures/size-distance-muse-light.svg" width="560" alt="Size against distance for Muse Glimmer 1.5 30B. BFuzed16, 8.73 and 8.19 lie below the line of the original computed in BF16. The GGUF files lie to the right of the BFuzed levels or above them: the same distance at a larger size.">
</picture>
<br>
<figcaption>Muse Glimmer 1.5 30B. Dashed line: the original weights in PyTorch, with every result rounded to BF16. Each step of the scale is a factor of ten.</figcaption>
</figure>

## What a level is

The number of a smaller level is its average of bits per weight, the PLE of Qwen 4 35B not counted. BFuzed16 is named after the 16 bits that it gives back. The bits behind the average differ from matrix to matrix:

<figure>
<picture>
<source media="(prefers-color-scheme: dark)" srcset="figures/bits-by-level-dark.svg">
<img src="figures/bits-by-level-light.svg" width="560" alt="Bits by level. Muse 8.73: 15 percent exact, the rest 8 bits. Muse 4.46: 63 percent in 4 bits, 36 percent in 3 bits. Qwen 8.88 and 7.89: a fifth of the experts exact.">
</picture>
<br>
<figcaption>Share of the weights by bits. "Exact" matrices are stored as in BFuzed16.</figcaption>
</figure>

These parts are lossless as well:

- the token embeddings and the vision encoder, in every level of both models;
- everything but the experts, in BFuzed8.88 and BFuzed7.89 of Qwen 4 35B.

## How the bits are chosen

An error in one matrix can change the next token, while the same error in another goes unnoticed. For a small error $E$ in a matrix, theory gives

$$\mathrm{KLD} \approx \tfrac{1}{2} \mathbb{E}\left[\langle g, E\rangle^2\right],$$

where $g$ is the gradient of the log probability of a token that the model itself would draw. For Muse Glimmer 1.5 30B, one forward and one backward pass through the original give this sensitivity for all matrices. Measurements on groups of matrices then correct it. For Qwen 4 35B, the error of an expert is weighted by the inputs it receives.

One bit more halves the error of a matrix, so its share of the KLD falls to about a quarter. For a given file size, BFuzed takes the mix of bits with the smallest expected sum.

## The format: EXL3

The matrices are quantized with EXL3, the format of [ExLlamaV3](https://github.com/turboderp-org/exllamav3), a variant of [QTIP](https://arxiv.org/abs/2406.11235). It works in three steps:

1. **Mix.** Random signs and Hadamard transforms spread each large value over many weights, so that few outliers remain.
2. **Round in sequence.** Each weight adds $K$ bits to a stream, but its value is read from 16 bits: its own and those of the weights before it. So even a weight of 4 bits can take one of 913 values, depending on its neighbors, instead of one of 16. A search finds the sequence with the smallest error.
3. **Weigh the error.** Calibration texts show which inputs a matrix sees most, and errors there count more.

The GPU rebuilds the weights during the multiplication, as in BFuzed16.

## How closeness is measured

At every place of a text, a model gives each possible next token a probability. Let $P_i$ be the probabilities of the original and $Q_i$ those of the level:

$$\mathrm{KLD} = \sum_i P_i \ln\frac{P_i}{Q_i}$$

The tables show the mean over all places. **Top-1 match** is the share of places where both put the same token first. KLD also sees changes that leave the first token as it is.

**Texts.** Agent sessions with tool calls, code, math and WikiText, each a quarter of the average. The original model wrote the replies in the first three.

**Reference.** The original has to be computed, too, and rounding on the way moves its result. For Muse Glimmer 1.5 30B the reference is therefore the original in FP32 math, the exact result. The original in PyTorch's BF16 math is itself 0.000121 away from it.

For Qwen 4 35B the reference is the original in BF16. This model chooses 8 of 256 experts for each token, and a tiny difference can change that choice. Its KLD is therefore higher in every format and cannot be compared with that of Muse. For scale: the reference is itself 0.0141 away from the exact result, on other texts.

## Muse Glimmer 1.5 30B

| Format | VRAM, GB | File, GB | KLD | Top-1 match |
|---|---:|---:|---:|---:|
| **BFuzed16** | 33.6 | 40.6 | 0.000007 | 99.95% |
| **BFuzed8.73** | 26.1 | 32.5 | 0.000066 | 99.80% |
| **BFuzed8.19** | 24.2 | 30.5 | 0.000101 | 99.70% |
| prithivMLmods Q8_K_XL | 30.0 | 35.0 | 0.000109 | 99.70% |
| BF16 in PyTorch | 49.4 | 59.6 | 0.000121 | 99.67% |
| **BFuzed7.87** | 23.1 | 29.3 | 0.000170 | 99.69% |
| **BFuzed7.33** | 21.2 | 27.3 | 0.000250 | 99.61% |
| Unsloth Q8_0 | 26.2 | 29.6 | 0.000262 | 99.57% |
| Unsloth UD-Q6_K_XL | 23.1 | 26.2 | 0.000698 | 99.35% |
| **BFuzed6.42** | 18.1 | 23.9 | 0.000778 | 99.25% |
| **BFuzed4.46** | 11.3 | 16.6 | 0.012166 | 96.97% |
| Unsloth UD-Q4_K_XL | 13.9 | 15.7 | 0.028208 | 95.24% |

VRAM sizes in GiB, as graphics cards count them. The token embeddings and the vision encoder are left out of them in every row, because they can stay in RAM. For GGUF the vision encoder is a separate file of 1.7 to 3.9 GB, the other files hold it.

The levels are measured as BFuzed computes them. The other formats are computed in exact FP32 math, their best case. Within chance of each other: BFuzed8.19 and Q8_K_XL, BFuzed7.33 and Q8_0, BFuzed6.42 and UD-Q6_K_XL. BFuzed4.46 is closer than UD-Q4_K_XL, beyond chance.

## Qwen 4 35B

| Format | VRAM, GB | File, GB | PLE, GB | KLD | Top-1 match |
|---|---:|---:|---:|---:|---:|
| **BFuzed16** | 46.1 | 52.7 | 41.0 | lossless | lossless |
| **BFuzed8.88** | 34.9 | 40.3 | 41.0 | 0.0147 | 97.35% |
| **BFuzed7.89** | 30.8 | 35.8 | 41.0 | 0.0163 | 96.99% |
| Unsloth UD-Q8_K_XL | 35.6 | 40.5 | 21.8 | 0.0226 | 96.49% |
| **BFuzed6.59** | 25.3 | 29.9 | 41.0 | 0.0244 | 96.46% |
| Unsloth UD-Q6_K_XL | 27.0 | 30.5 | 21.8 | 0.0251 | 96.39% |
| Basalt MXFP8 | 33.3 | 40.1 | 21.8 | 0.0264 | 96.12% |
| Unsloth UD-Q5_K_XL | 24.9 | 27.8 | 15.4 | 0.0278 | 96.21% |
| Unsloth UD-Q4_K_XL | 22.2 | 24.7 | 11.5 | 0.0352 | 95.69% |

<figure>
<picture>
<source media="(prefers-color-scheme: dark)" srcset="figures/size-distance-qwen-dark.svg">
<img src="figures/size-distance-qwen-light.svg" width="560" alt="Size against distance for Qwen 4 35B. BFuzed8.88 and 7.89 are closer than UD-Q8_K_XL and the MXFP8 file of Basalt. BFuzed6.59 is level with UD-Q6_K_XL and MXFP8 at a smaller size.">
</picture>
<br>
<figcaption>Qwen 4 35B, the same figures as in the table.</figcaption>
</figure>

VRAM as above, and without the PLE, a lookup table that stays in RAM or on the SSD. BFuzed keeps the PLE lossless, so its whole download is larger. The others store it in 4.5 to 8.5 bits per weight; Basalt holds it in the same file.

All rows are computed with Qwen's own model code. UD-Q8_K_XL and MXFP8 were rebuilt: the original weights were rounded the way these files store them. In samples of 7 and 16 million weights, the files hold the same values.

BFuzed8.88 and BFuzed7.89 are closer than every file of the others, beyond chance. BFuzed6.59 is within chance of UD-Q8_K_XL, UD-Q6_K_XL, MXFP8 and UD-Q5_K_XL. The [level tables](https://bfuzed.com/models) use other texts, so their figures differ. The speeds of these formats are on the [benchmarks page](https://bfuzed.com/benchmarks#formats).

## Which one to take

**Muse Glimmer 1.5 30B** reads all of its weights for each token. Take the largest level that fits in VRAM together with your context: BFuzed8.19 for 32 GB, BFuzed6.42 for 24 GB, BFuzed4.46 for 16 GB.

**Qwen 4 35B** also runs with a part in RAM. A larger level is closer to the original, a smaller one leaves more of the model in VRAM.

BFuzed suggests a level for your computer before it downloads anything.

## Sources

- A. Tseng et al., [QTIP: Quantization with Trellises and Incoherence Processing](https://arxiv.org/abs/2406.11235), NeurIPS 2024.
- turboderp, [ExLlamaV3](https://github.com/turboderp-org/exllamav3), MIT License.
- GGUF files, the format of [llama.cpp](https://github.com/ggml-org/llama.cpp), by [Unsloth](https://huggingface.co/unsloth) and [prithivMLmods](https://huggingface.co/prithivMLmods).
- The [MXFP8 file](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) of [Basalt](https://github.com/jesdga95/basalt).
- Test texts from Hermes Function Calling, HumanEval, MBPP, GSM8K, NuminaMath and WikiText-2.
