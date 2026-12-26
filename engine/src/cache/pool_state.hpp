#pragma once
// Private state of the expert planner (cache/expert_pool.hpp). It is part of the device cache blob of ExpertCache
// (DeviceCacheView::pool_state), so the planner needs nothing but the view.
#include <cuda_runtime.h>
#include <cstdint>
#include <string>

#include "cache/expert_pool.hpp"

namespace bfuzed {
inline constexpr int kPoolLayers = 41;                 // 40 LM + 1 MTP expert layer
inline constexpr int kPoolDraftLayer = 40;             // the MTP drafter's expert layer: planned like any other, stats at plan time
inline constexpr int kPoolGids = kPoolLayers * 256;
inline constexpr int kPoolList = 128;                  // victim candidates (K > 1 uses 128; K == 1 uses kPoolListSingle)
inline constexpr int kPoolListSingle = 64;             // single-class candidate list size
inline constexpr int kPoolListLow = 24;                // rescan when fewer are left (a layer consumes <= 8 + the skipped ones)
inline constexpr int kPoolListLowClass = 12;           // several size classes: rescan when a class has fewer candidates left than this

struct PoolCand {
    int32_t slot;
    int32_t gid;      // expert held at scan time (-1 = empty slot)
    int32_t last;     // its last committed use at scan time: a later use disqualifies the entry
    float score;      // the scan key (score + write-back penalty)
    int32_t cls;      // size class of the slot (descending: an expert of class c may only take a slot with cls <= c)
};

inline constexpr int kPoolLogMax = 256;                // unique experts of one layer of a window (its union U: at most the layer's experts)

struct PoolLayerLog {                // union of the uncommitted window at one layer, for commit_stats (P5)
    int32_t n;
    int32_t gid[kPoolLogMax];
    uint64_t mask[kPoolLogMax];      // rows that selected it (bit t = row t of the window, up to kPoolMaxRows)
    uint8_t miss[kPoolLogMax];       // 1: the expert was not resident at plan time (installed or computed in place)
};

struct PoolState {
    int32_t n_active;     // slots [0, n_active) hold experts; [n_active, num_slots) are KV pages (memory/vram_pool)
    int32_t head;         // first candidate that is not taken
    int32_t n_cand;       // valid entries of cand[]
    int32_t n_scans;      // full candidate scans so far (diagnostics)
    int32_t par;          // which pend_gid / pend_ring list the LAST plan wrote (the next one takes the other)
    uint64_t taken[2];    // bit i (word i>>6, bit i&63): cand[i] was consumed or judged unusable (a candidate skipped only for its size class stays free)
    int32_t cls_n[kMaxSlotClasses];   // candidates the last scan listed per size class
    PoolCand cand[kPoolList];
    int32_t pend[kPoolGids];         // > 0: selected by the uncommitted window (never a victim)
    PoolLayerLog log[kPoolLayers];
};

inline constexpr uint64_t kPoolStateBytes = sizeof(PoolState);

#ifdef __CUDACC__
__host__ __device__ inline
#else
inline
#endif
PoolState* pool_state_of(const DeviceCacheView& v) { return static_cast<PoolState*>(v.pool_state); }

// The planner needs a pool of at least 64 slots.
inline bool pool_supported(const DeviceCacheView& v) { return v.num_slots >= 64; }

// Host: (re)initialise the planner state after the device tables were uploaded (device-mode entry) and build the first
// candidate list. Stream-ordered on `s`.
void pool_state_reset(const DeviceCacheView& v, int n_active, cudaStream_t s);
// Full candidate scan (after anything that changes slot ownership: KV pages taken / returned).
void pool_rescan(const DeviceCacheView& v, cudaStream_t s);

// Device buffers of one ExpertGroups (one per window engine; the contents are per layer), for windows of up to `rows` rows
// (1..kPoolMaxRows; the batch engine allocates its window rows).
bool alloc_expert_groups(ExpertGroups& g, std::string& err, int rows = kPoolMaxT);
void free_expert_groups(ExpertGroups& g);

}  // namespace bfuzed
