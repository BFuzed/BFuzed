#pragma once
// Prefill GQA attention on tensor cores. K/V are addressed only through the KV functors of kv/paged_kv.hpp.
//   keys of token t (pos = start_pos + t): all of [0, pos] while pos + 1 <= 2048, else the 4-token blocks listed in sel[t][512].
// Neighbouring tokens select mostly the same blocks, so tokens are processed in groups of 8 consecutive POSITIONS (aligned to
// pos / 8): a first pass merges the 8 block lists into their union with a per-block token mask; then one CTA per (group, KV head)
// attends the union with 64 queries (8 tokens x 8 GQA heads), each seeing exactly its own keys.
// Numerics: q (scaled by 1/16) and the softmax probabilities enter the tensor cores as hi + lo 16-bit words, so the products keep
// FP32-level input precision; K/V are the stored values (exact); accumulation is FP32. A token's key set never depends on T; the
// summation order depends on its group, which is fixed by absolute position (prefix-cache resume points are multiples of 512).
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#include "kv/paged_kv.hpp"

namespace bfuzed {
namespace pf {
inline constexpr int kAttnGroup = 8;
inline constexpr int kAttnUnionStride = 1 + kAttnGroup * 512;   // words per group: count, then (block << 8 | token mask)

struct AttnArgs {
    const float* q_rot = nullptr;     // [T][16][256] rotated queries
    const float* q_full = nullptr;    // [T][8192] q projection (gate = q_full[t][h*512 + 256 + d])
    const int32_t* sel = nullptr;     // [T][512] selected blocks (-1 = none); may be null while every pos + 1 <= 2048
    uint16_t* out_bf16 = nullptr;     // [T][4096] gated attention output
    uint32_t* union_ws = nullptr;     // [attn_union_words(start_pos, T)] scratch
    // Scratch for the kernel of pf_attention_pair.cu, which reads a tiered cache in every form but fp16: two areas of words_tokens x 1,024 bytes for rows that are opened, or fetched from RAM, once
    // for the chunk. While start_pos + T <= words_tokens every row fits; a longer context takes them in rounds. Without scratch the caches of one form go to the kernels of pf_attention.cu, and for
    // the others every group of queries reads the rows where they lie. The output is the same.
    uint16_t* k_words = nullptr;
    uint16_t* v_words = nullptr;
    int words_tokens = 0;
    int start_pos = 0;
    int T = 0;
};

inline int attn_groups(int start_pos, int T) { return (start_pos + T - 1) / kAttnGroup - start_pos / kAttnGroup + 1; }
inline size_t attn_union_words(int start_pos, int T) { return static_cast<size_t>(attn_groups(start_pos, T)) * kAttnUnionStride; }

// kv.dtype selects the codec. paged = false -> KvAddrLegacy, true -> KvAddrPaged (or staged VRAM when tiered RAM pages exist).
// layer = QSA layer index (0..9) inside the view.
void launch_attention(const KvView& kv, bool paged, int layer, const AttnArgs& a, cudaStream_t stream);
// Same as launch_attention, optionally reporting how many dynamic sub-tiles were used (for overflow testing).
void launch_attention_ex(const KvView& kv, bool paged, int layer, const AttnArgs& a, cudaStream_t stream, int* out_subtiles);

}  // namespace pf
}  // namespace bfuzed
