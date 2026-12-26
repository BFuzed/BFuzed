#pragma once
// Segmented QSA attention for windows whose rows belong to several sequences (see kv/kv_batch.hpp for the tables).
// The solo ops win_qsa_index / win_qsa_attend / qsa_commit_all (window/qsa_window.hpp) are not touched; these are their batch twins.
// Per window the host writes the QsaBatchTab (device) once; every layer's calls read it. A row's output is bit for bit what the solo ops
// give that slot's rows alone. Phase 1 uses one row per segment (t_max = 1); t_max is the compile-time row bound of the score kernel
// (1, 2, 4 or 8), the rows of a segment are QsaBatchTab::seg_n.
#include <cuda_runtime.h>
#include <cstdint>

#include "kv/kv_batch.hpp"
#include "window/qsa_window.hpp"

namespace bfuzed {
struct QsaBatchScratch {
    QsaWindowScratch* tmp = nullptr;   // the temporaries (q_rot, idx_q_rot, idx_scores, sel_*, split_ws, sel_ptr, rope tables), shared with the solo scratch:
                                       // only one window runs at a time; made for at least `rows` rows. Its `mode` is NOT used: set QsaBatchScratch::mode.
    float* win_key = nullptr;          // [10][rows][128]      raw indexer keys of the window rows
    float* win_pool = nullptr;         // [10][8 segments][2][128]  pooled keys of the blocks a segment completes (8 rows complete at most 2 blocks)
    int32_t* win_pos0 = nullptr;       // [10][8 segments]
    QsaStagePlanBatch* plan = nullptr;
    QsaIndexMode mode = kQsaIndexLong; // read at launch (= graph capture) time, as QsaWindowScratch::mode
    int rows = 8;                      // rows of the widest window (<= kBatchMaxRows)
};

bool qsa_batch_scratch_create(QsaBatchScratch& s, QsaWindowScratch* tmp, int rows = 8);
void qsa_batch_scratch_destroy(QsaBatchScratch& s);

// win_qsa_index / win_qsa_attend of the solo ops over a segmented window. qkv [R][8192], k [R][512], v [R][512], idx_qk [R][640],
// attn_y [R][4096] (R = ctx.n_rows, row r at base + r * stride).
void win_qsa_index_seg(const QsaWM& w, int qsa_layer, const float* idx_qk, const QsaBatchCtx& ctx, QsaBatchScratch* sc, int t_max,
                       float eps, cudaStream_t s);
void win_qsa_attend_seg(const QsaWM& w, int qsa_layer, const float* qkv, const float* k, const float* v, const QsaBatchCtx& ctx,
                        QsaBatchScratch* sc, float* attn_y, float eps, cudaStream_t s);
// qsa_commit_seg over every segment of all 10 layers; d_n_keep [8] = rows kept per segment (device).
void qsa_commit_seg(const QsaBatchCtx& ctx, const QsaBatchScratch* sc, const int32_t* d_n_keep, cudaStream_t s);

// The MTP drafter's layer (kv layer kMtpKvLayer) for a pass of rows of several sequences, one row a segment (draft/mtp_batch.cu): the solo
// win_qsa_mtp_index (in place: the row's tail, its pooled block when the row completes one, then the score / select / resolve of the row's
// sequence) with the row's slot, position and tail from the tables. tails.tail[slot] = the slot's MTP indexer tail [4][128]; when *d_step == 0
// the tail after this step is copied to tails.snap[slot] and *tails.pend[slot] = 1 (the commit restores it: a draft whose window never ran
// leaves nothing behind). The attention half is win_qsa_attend_seg with layer kMtpKvLayer (its prep writes the row's K / V in place).
struct QsaMtpTails {
    float* tail[kBatchMaxSeg] = {};
    float* snap[kBatchMaxSeg] = {};
    uint32_t* pend[kBatchMaxSeg] = {};
};
void win_qsa_mtp_index_seg(const QsaWM& w, int kv_layer, const float* idx_qk, const QsaBatchCtx& ctx, QsaBatchScratch* sc, const QsaMtpTails& tails,
                           const int32_t* d_step, float eps, cudaStream_t s);

}  // namespace bfuzed
