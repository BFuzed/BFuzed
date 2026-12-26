# Lossless compression

BFuzed16 keeps the original BF16 weights bit for bit in a file about 30% smaller.

<ul class="brief">
<li>Half of the bits of a BF16 weight are its exponent, and the exponent carries only 2.6 bits of information.</li>
<li>BFuzed16 writes the exponent as a short code and leaves sign and fraction as they are.</li>
<li>The GPU unpacks the weights while it multiplies. Every bit is restored, and the model stays compressed in VRAM.</li>
</ul>

<figure>
<picture>
<source media="(prefers-color-scheme: dark)" srcset="figures/bf16-code-dark.svg">
<img src="figures/bf16-code-light.svg" width="560" alt="A BF16 weight has 1 sign bit, 8 exponent bits and 7 fraction bits. The exponent carries 2.58 bits of information. BFuzed16 stores 10.9 bits in place of 16.">
</picture>
<br>
<figcaption>Sign and fraction are nearly random, so they stay as they are. The exponent shrinks.</figcaption>
</figure>

## What a BF16 number holds

BF16 stores a number in 16 bits: a sign bit $s$, eight exponent bits $e$ and seven fraction bits $m$.

$$w = (-1)^{s} \cdot 2^{e-127} \cdot \left(1 + \frac{m}{128}\right)$$

The exponent sets the size of the number, the fraction its place between two powers of two. The information in each part is its entropy, where $p(x)$ is how often the value $x$ occurs:

$$H = -\sum_{x} p(x) \log_2 p(x)$$

These are averages over the matrices of both models, each matrix counted separately:

| Bits per weight | Stored in BF16 | Muse Glimmer 1.5 30B | Qwen 4 35B, experts |
|---|---:|---:|---:|
| Sign and fraction | 8 | 7.97 | 7.97 |
| Exponent | 8 | 2.58 | 2.57 |
| Together | 16 | 10.55 | 10.54 |

Most weights of a matrix have a similar size, so a few exponents cover nearly all of them. Sign and fraction show no such pattern. A perfect code would save 0.03 bits there, so BFuzed does not try.

## The code

<figure>
<picture>
<source media="(prefers-color-scheme: dark)" srcset="figures/exponents-dark.svg">
<img src="figures/exponents-light.svg" width="560" alt="The three most frequent exponents of a matrix cover 73 percent of its weights and get 2 bits. The next seven cover 27 percent and get 5 bits. The rest covers 0.4 percent and gets 13 bits.">
</picture>
<br>
<figcaption>Muse Glimmer 1.5 30B, average of all matrices.</figcaption>
</figure>

For Muse Glimmer 1.5 30B, BFuzed sorts the exponents of each matrix by frequency. Two bits name one of the three most frequent exponents or say that more follows. Three more bits name one of the next seven. Any other exponent is written out in full. If $p_k$ is the share of weights whose exponent is not among the $k$ most frequent, a weight takes

$$8 + 2 + 3 p_{3} + 8 p_{10} = 10.86 \text{ bits,}$$

with $p_{3} = 0.2737$ and $p_{10} = 0.00425$. An index and padding bring it to 10.9.

Qwen 4 35B uses a simpler code. Three bits name one of the seven most frequent exponents, which cover 97.0% of the weights. The others are written out, and the experts take 11.4 bits.

## Built for the GPU

Every 1,024 weights form a block that can be unpacked on its own. Inside a block, sign, fraction and the first bits of each code have fixed places. Only the rest varies in length, and each of 32 threads finds its part by adding up the codes of the threads before it.

A Huffman code would save about 0.25 bits more. Its codes have many lengths, though, and a decoder must read one to know where the next begins. BFuzed gives up that quarter of a bit so that unpacking fits inside the multiplication, in the registers and the shared memory of the chip.

Qwen 4 35B has two exceptions. While a prompt is read, a matrix serves many tokens at once, so BFuzed unpacks the matrices in groups into a work buffer. And where that is faster on a GPU, the matrices outside the experts, 5% of the model, are unpacked when it loads.

## What it costs in time

To generate a token, the GPU reads every weight of Muse Glimmer 1.5 30B once. With plain BF16 weights, the memory sets the pace. BFuzed16 reads about a third fewer bytes, which makes up for the work of unpacking.

On an RTX 5090, all matrix products for one token take 27 ms with BFuzed16. At the full memory speed of 1,792 GB/s, reading the plain weights alone would take 30 ms. The 27 ms were measured on 12 of the 52 layers and the output matrix, and scaled to the whole model.

## What it saves

| | Original | BFuzed16 | Smaller by |
|---|---:|---:|---:|
| Muse Glimmer 1.5 30B | 59.6 GB | 40.6 GB | 32% |
| Qwen 4 35B, without the PLE | 72.7 GB | 52.7 GB | 28% |

A few parts of Qwen 4 35B stay plain BF16, among them its token embeddings and the vision encoder.

## The PLE of Qwen 4 35B

Qwen 4 35B also needs a table called PLE (per-layer embeddings): 160 million rows of 128 numbers, 41.0 GB. For each token the model looks up a few rows. BFuzed keeps the table on the SSD and reads only those rows, 256 bytes each. An SSD delivers whole blocks of 512 bytes or more, so a compressed row would arrive no sooner. The table is stored unchanged, once for all levels.

## How it is checked

- After packing, every matrix is unpacked again and compared with the original. The SHA-256 of its original bytes is stored in the file.
- The GPU code is tested against plain BF16 weights. The results must have the same bits.
- Checksums are compared while a model loads and again while it runs: [Inside the engine](inside-the-engine.md#5-memory).

The format is defined in [`planes_codec.hpp`](../../engine/src/dense/planes_codec.hpp) (Muse) and [`dense16_codec.hpp`](../../packer/dense16_codec.hpp) (Qwen).

## Related work

It is known that the exponents of trained weights carry about 2.6 bits. [ZipNN](https://arxiv.org/abs/2411.05239) uses it to shrink models for storage and transfer. [DFloat11](https://arxiv.org/abs/2504.11651) uses it during inference and reaches about the same size as BFuzed16. It writes the exponents as Huffman codes and unpacks each transformer block to BF16 just before its use. BFuzed differs in the unpacking: short codes of a few fixed lengths, read inside the multiplication.

## Sources

- T. Zhang et al., [70% Size, 100% Accuracy: Lossless LLM Compression for Efficient GPU Inference via Dynamic-Length Float](https://arxiv.org/abs/2504.11651), NeurIPS 2025.
- M. Hershcovitch et al., [ZipNN: Lossless Compression for AI Models](https://arxiv.org/abs/2411.05239), 2024.
- Weights: [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) by Meta, [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by Qwen.
