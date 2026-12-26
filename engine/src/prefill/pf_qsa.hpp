#pragma once
// One QSA layer of a prefill chunk over a KvView — norm/RoPE + K/V append, indexer key pooling, block scoring and
// top-511 selection, grouped attention. Every KV access (rows and pooled indexer keys) goes through the functors of
// kv/paged_kv.hpp, so the contiguous layout and the paged pool are the same code. Implemented in prefill/pf_indexer.cu (Tensor-Core
// indexer) and prefill/pf_attention.cu.
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#include "kv/paged_kv.hpp"
#include "kv/rope_map.hpp"

namespace bfuzed {
namespace pf {
struct QsaChunk {
    const float* q_full = nullptr;      // [T][8192] q projection
    const float* k_in = nullptr;        // [T][512]
    const float* v_in = nullptr;        // [T][512]
    const float* idx_qk = nullptr;      // [T][640]
    const uint16_t* q_norm = nullptr;
    const uint16_t* k_norm = nullptr;
    const uint16_t* idx_q_norm = nullptr;
    const uint16_t* idx_k_norm = nullptr;
    const float* cos_tab = nullptr;
    const float* sin_tab = nullptr;
    const RopeMap* rope = nullptr;      // rotary positions of the cells (null: the cell index)
    float* idx_tail = nullptr;          // [4][128] of this layer (committed state)
    float* q_rot = nullptr;             // [T][4096] scratch
    float* idx_q_rot = nullptr;         // [T][512] scratch
    int32_t* sel = nullptr;             // [T][512] scratch
    float* scores = nullptr;            // score scratch, also the attention's block unions
    size_t scores_floats = 0;
    uint16_t* out_bf16 = nullptr;       // [T][4096] gated attention output
    uint16_t* k_words = nullptr;        // scratch of the attention (AttnArgs)
    uint16_t* v_words = nullptr;
    int words_tokens = 0;
    int start_pos = 0;
    int T = 0;
};

// The caller guarantees KV storage (pages) for positions [0, start_pos + T).

// Tensor-Core MMA indexer scoring + L2-batched 2-pass radix top-511 selection (prefill/pf_indexer.cu).
enum class IdxPrecision : int {
    Bf16 = 0,   // mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (sm_80+)
    Tf32 = 1,   // mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32  (sm_80+)
    Fp32 = 2,   // exact FP32 CUDA-core fallback
};

IdxPrecision pf_indexer_precision();

// Q/K norm + RoPE + KV append + parallel indexer key pooling + tail update + indexer Q norm/RoPE.
void pf_qsa_append_pool(const KvView& kv, bool paged, int layer, const QsaChunk& c, float eps, cudaStream_t stream);

// Indexer block scoring (TC MMA) + L2-batched 2-pass radix top-511 selection.
// Uses KvAddrPaged::idx_block / KvAddrLegacy::idx_block for the indexer key addresses.
void pf_indexer_score_select(const KvView& kv, bool paged, int layer,
                             const float* idx_q_rot, int32_t* sel_blocks,
                             float* scores_ws, size_t scores_floats,
                             int start_pos, int T, cudaStream_t stream,
                             IdxPrecision prec = pf_indexer_precision());

// Full QSA prefill layer using pf_qsa_append_pool + pf_indexer_score_select + pf::launch_attention.
void launch_qsa_prefill_tc(const KvView& kv, bool paged, int layer, const QsaChunk& c, float eps, cudaStream_t stream);

}  // namespace pf
}  // namespace bfuzed
