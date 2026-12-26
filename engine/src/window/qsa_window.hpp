#pragma once
// QSA full attention of the window engine. The ops are win_qsa_index / win_qsa_attend (below) and qsa_commit_all() of window/window_ops.hpp.
//   Row strides (the contract passes none): qkv [T][8192], k [T][512], v [T][512], idx_qk [T][640], attn_y [T][4096].
//   KvView with page_base != nullptr uses KvAddrPaged, otherwise KvAddrLegacy; kv.dtype (kv/kv_dtype.hpp) picks the kernels: a set for each of the four caches of one
//   form, one set for every pair of forms, which takes them from the tag at run time and needs the tiered layout.
//   I3: the window ops write only the scratch and the KV rows pos0 .. pos0 + T - 1. The committed indexer tail and pooled blocks
//   change only in qsa_commit_all(n_keep), which also reads the window start saved by the window ops.
#include <cuda_runtime.h>
#include <cstdint>

#include "kv/kv_tiers.hpp"
#include "kv/rope_map.hpp"
#include "window/window_ops.hpp"

namespace bfuzed {
// Which index kernels a window graph launches. The window graph is captured once per mode; the engine runs the variant whose mode covers
// the reach of the window (qsa_index_mode_for_reach). The selection is bit-identical in every mode that is valid for the window:
//   Dense : reach <= 2048 tokens, attention is dense, no score / select launch at all
//   Short : every row has <= kQsaShortMaxTokens tokens: score without histogram + one single-block selector per row (grid T, ~8 KB smem)
//   Long  : any length: score with histogram + the 64-slice selector (grid 64 x T, ~45 KB smem). The default.
// Dense is a precondition (rows beyond 2048 would read an unwritten selection); Short is always correct, just slow past ~36K; Long always correct.
enum QsaIndexMode : int { kQsaIndexLong = 0, kQsaIndexShort = 1, kQsaIndexDense = 2 };
constexpr int kQsaDenseMaxTokens = 2048;     // kBudget of qsa_window.cu
constexpr int kQsaShortMaxTokens = 36864;    // 4 * kSmallBlocks
// reach = the largest number of tokens any row of the window can have = (host upper bound of the committed length) + T
inline QsaIndexMode qsa_index_mode_for_reach(long long reach) {
    return reach <= kQsaDenseMaxTokens ? kQsaIndexDense : reach <= kQsaShortMaxTokens ? kQsaIndexShort : kQsaIndexLong;
}

struct QsaWindowScratch {
    // bound by the owner (session)
    const float* rope_cos = nullptr;   // [max_seq][32], the engine's tables
    const float* rope_sin = nullptr;
    const RopeMap* rope_map = nullptr; // rotary positions of the sequence the window runs (null: the cell index)
    float* idx_tail = nullptr;         // committed [10][4][128] (SessionState::idx_tail)
    int max_blocks = 0;                // indexer blocks of the context: (max_seq + 3) / 4
    // window view of every QSA layer: written by the window ops, applied by qsa_commit_all
    float* win_key = nullptr;          // [10][8][128] raw indexer keys of the window rows
    float* win_pool = nullptr;         // [10][2][128] pooled keys of the blocks completed inside the window
    int32_t* win_pos0 = nullptr;       // [10]
    // temporaries of one QSA layer's window ops (QSA layers run one after another)
    float* q_rot = nullptr;            // [8][16][256]
    float* idx_q_rot = nullptr;        // [8][4][128]
    float* idx_scores = nullptr;       // [8][max_blocks]
    int32_t* sel_blocks = nullptr;     // [8][512]
    float* split_ws = nullptr;         // [8][16][64][260]
    // indexer selection (multi-block top-511): histogram + candidate lists; hist / tickets are zero between calls
    uint32_t* sel_hist = nullptr;      // [8][2048]
    uint32_t* sel_tickets = nullptr;   // [8]
    int32_t* sel_cand = nullptr;       // [8][64][slice_cap]
    int32_t* sel_above = nullptr;      // [8][64][512]
    int32_t* sel_counts = nullptr;     // [8][2][64]
    // resolved VRAM 4-tok block pointers [8][512] + decode staging plan
    const uint8_t** sel_ptr = nullptr; // [8][512] (or [1][512] for MTP)
    QsaStagePlan* stage_plan = nullptr;// device staging plan for qsa_resolve_stage
    QsaIndexMode mode = kQsaIndexLong; // read at launch (= graph capture) time
    int slice_cap = 0;                 // ceil(max_blocks / 64)
    int sm_count = 0;
};

// Allocates the window buffers (device memory) and binds the tables. Returns false on allocation failure. `rows` (>= 8): the rows of the widest window
// the temporaries serve (a batch window of several sequences shares them: QsaBatchScratch::tmp); the committed-view buffers are the solo window's 8.
bool qsa_window_scratch_create(QsaWindowScratch& s, int max_seq, const float* rope_cos, const float* rope_sin, float* idx_tail, int rows = kWinMaxT);
// Device bytes of one row of those temporaries at this context (the VRAM plan of a wider batch window).
size_t qsa_window_scratch_row_bytes(int max_seq);
// Lightweight T=1 scratch allocation for MTP drafter (uses shared multi-slice top-511 + sel_ptr attend).
bool qsa_window_scratch_create_mtp(QsaWindowScratch& s, int max_seq, const float* rope_cos, const float* rope_sin, float* idx_tail);
void qsa_window_scratch_destroy(QsaWindowScratch& s);
// The window QSA op is split in two halves, so that the graph can overlap the indexer chain with the Q/K/V projections:
// win_qsa_index needs only idx_qk; win_qsa_attend needs qkv, k, v and must run after win_qsa_index of the same layer.
void win_qsa_index(const QsaWM& w, int qsa_layer, const float* idx_qk, const KvView& kv, QsaWindowScratch* scratch,
                   const int32_t* d_pos0, int T, float eps, cudaStream_t s);
void win_qsa_attend(const QsaWM& w, int qsa_layer, const float* qkv, const float* k, const float* v, const KvView& kv,
                    QsaWindowScratch* scratch, const int32_t* d_pos0, float* attn_y, int T, float eps, cudaStream_t s);

// Shared multi-slice top-511 indexer + sel_ptr tiered attend for MTP (T=1, in-place tail/pool update).
void win_qsa_mtp_index(const QsaWM& w, const KvView& kv, int kv_layer, const float* idx_qk, float* idx_tail,
                       QsaWindowScratch* scratch, const int32_t* d_pos, float eps, cudaStream_t s);
void win_qsa_mtp_attend(const QsaWM& w, const KvView& kv, int kv_layer, const float* qkv, const float* k, const float* v,
                        QsaWindowScratch* scratch, const int32_t* d_pos, float* attn_y, float eps, cudaStream_t s);

}  // namespace bfuzed
