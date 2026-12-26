#pragma once
// Several sequences in one window: the device tables the segmented QSA kernels read, and the segmented decode staging.
// A window of R <= kBatchMaxRows rows is split into S <= kBatchMaxSeg segments; a segment is the consecutive rows of ONE sequence (slot), at most
// kWinMaxT (8) of them (its anchor and up to 7 drafts: a segment runs the solo window's kernels, whose rows are bounded by 8). Everything a kernel
// needs from the sequence comes from these tables instead of kernel arguments, so one captured graph serves any composition.
//   QsaBatchSlot   one slot's tiered-KV device tables, its Selection-LRU capacity + its committed indexer tail (rewritten between windows
//                  only: when the slot is bound, and when its hot budget changes)
//   QsaBatchTab    the composition of the current window (written by the batch gather kernel, one entry per segment)
//   QsaBatchCtx    what a kernel receives: the KV geometry every slot shares (dtype, page and block counts) + the two device tables
// A row's result is bit for bit what the single-sequence kernels give that slot's rows alone.
#include <cuda_runtime.h>
#include <cstdint>

#include "kv/paged_kv.hpp"
#include "kv/rope_map.hpp"

namespace bfuzed {
inline constexpr int kBatchMaxSeg = 8;
// Rows of one batch window: every slot's whole segment side by side (8 slots x 8 rows). The row kernels run a wider window in tiles of 8 rows
// (kWinMaxT, window/window_ops.hpp), so each row is bitwise what it is alone.
inline constexpr int kBatchMaxRows = 64;

struct QsaBatchSlot {
    uint8_t* const* kv_page_ptr = nullptr;      // KvView::kv_page_ptr of the slot's KvTierManager
    const uint8_t* kv_page_is_ram = nullptr;
    const uint32_t* d_has_ram = nullptr;
    uint8_t* const* idx_slot_base = nullptr;
    uint8_t* const* lru_slot_base = nullptr;    // Policy-2 tables (null for the ring policy)
    uint16_t* d_hot_slot = nullptr;
    int32_t* d_lru_tag = nullptr;
    uint8_t* d_lru_ref = nullptr;
    uint32_t* d_lru_hand = nullptr;
    uint8_t* d_decode_stage = nullptr;          // decode staging buffer (may be shared by every slot: segments use disjoint row ranges)
    unsigned long long* d_tier_stats = nullptr;
    float* idx_tail = nullptr;                  // the slot's committed indexer tail [10][4][128]
    const RopeMap* rope = nullptr;              // the slot's rotary positions (null: the cell index)
    // The slot's Selection-LRU blocks per layer (0: none). Every slot has its own hot budget, so the LRU tables of two slots differ in size:
    // a kernel that indexed a slot's tables with another slot's capacity would read and write outside them.
    int lru_cap_per_layer = 0;
};

struct QsaBatchTab {
    int32_t n_rows = 0, n_seg = 0;
    int32_t row_seg[kBatchMaxRows] = {};        // window row -> segment
    int32_t seg_slot[kBatchMaxSeg] = {};
    int32_t seg_row0[kBatchMaxSeg] = {};        // first window row of the segment
    int32_t seg_n[kBatchMaxSeg] = {};           // rows of the segment
    int32_t seg_pos0[kBatchMaxSeg] = {};        // position of the segment's first row (the slot's committed length)
};

struct QsaBatchCtx {
    KvView geom;                                // dtype, max_pg64, idx_bps, ... : the fields every slot shares (its per-slot fields are ignored)
    const QsaBatchSlot* slots = nullptr;        // device, [kBatchMaxSeg]
    const QsaBatchTab* tab = nullptr;           // device
    int n_rows = 0, n_seg = 0;                  // host copies of the table sizes (launch geometry)
};

#ifdef __CUDACC__
// The solo kernels' KvView of one slot: the shared geometry with the slot's tables and its LRU capacity.
__device__ __forceinline__ KvView qsa_batch_view(const QsaBatchCtx& c, int slot) {
    KvView v = c.geom;
    const QsaBatchSlot& s = c.slots[slot];
    v.kv_page_ptr = s.kv_page_ptr;
    v.page_base = s.kv_page_ptr;
    v.kv_page_is_ram = s.kv_page_is_ram;
    v.d_has_ram = s.d_has_ram;
    v.idx_slot_base = s.idx_slot_base;
    v.lru_slot_base = s.lru_slot_base;
    v.lru_cap_per_layer = s.lru_cap_per_layer;
    v.d_hot_slot = s.d_hot_slot;
    v.d_lru_tag = s.d_lru_tag;
    v.d_lru_ref = s.d_lru_ref;
    v.d_lru_hand = s.d_lru_hand;
    v.d_decode_stage = s.d_decode_stage;
    v.d_tier_stats = s.d_tier_stats;
    return v;
}
#endif

// Decode staging plan of a window of several segments: segment s owns the entries [first[s], first[s] + n_copies[s]) with
// first[s] = row0(s) * 512, so the total never exceeds rows * 512 entries (and the rows * 512 blocks of the decode stage buffer, which the KV
// staging set sizes for the engine's widest batch window: KvTierConfig::decode_stage_rows).
struct QsaStagePlanBatch {
    uint32_t n_copies[kBatchMaxSeg];
    uint32_t first[kBatchMaxSeg];
    const uint8_t* src[kBatchMaxRows * 512];
    uint8_t* dst[kBatchMaxRows * 512];
};

// Segmented decode staging: resolves sel_blocks[row][512] -> sel_ptr[row][512] (100% VRAM) for every segment, deduplicating the RAM
// blocks of each SEGMENT (never across sequences) and copying each once. Same arithmetic and policies as launch_qsa_resolve_stage.
void launch_qsa_resolve_stage_seg(const QsaBatchCtx& ctx, int layer, const int32_t* sel_blocks, const uint8_t** sel_ptr,
                                  QsaStagePlanBatch* plan, bool dense_mode, cudaStream_t stream);

}  // namespace bfuzed
