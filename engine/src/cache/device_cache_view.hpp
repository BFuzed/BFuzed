#pragma once
// Shared device-side cache structs (expert batches, routed-expert selection, the device-resident expert cache view and the
// verify table). Kept apart from the kernels so that cache/, memory/, draft/, runtime/ and the window ops depend
// on a header that holds only data layouts.
#include <cuda_runtime.h>
#include <cstdint>

#include "cache/size_classes.hpp"   // kMaxSlotClasses

namespace bfuzed {
#ifdef __CUDACC__
#define BFUZED_HD __host__ __device__
#else
#define BFUZED_HD
#endif

// Size classes of a pool of slots (the VRAM pool, and by index the RAM pool), ordered largest-first (class 0 = largest stride,
// class n-1 = smallest stride). The slots of class c are the contiguous range [first[c], first[c + 1]); in the VRAM pool they sit
// at byte offset base[c] and are stride[c] bytes apart, with any surplus bytes after class n-1. An expert of class ecls fits in any
// slot of class scls <= ecls (stride[scls] >= stride[ecls]). One class: base[0] = 0, first[0] = 0, stride[0] = the slot size, i.e.
// exactly `pool + slot * stride`.
struct SlotClassGeom {
    int n;                                   // number of classes (>= 1)
    int first[kMaxSlotClasses + 1];
    uint64_t base[kMaxSlotClasses];
    uint64_t stride[kMaxSlotClasses];
};

BFUZED_HD inline int class_of_index(const SlotClassGeom& g, int i) {
    int c = 0;
    for (int k = 1; k < g.n; ++k) c += (i >= g.first[k]) ? 1 : 0;
    return c;
}
BFUZED_HD inline uint8_t* class_slot_ptr(uint8_t* pool, const SlotClassGeom& g, int slot) {
    const int c = class_of_index(g, slot);
    return pool + g.base[c] + static_cast<uint64_t>(slot - g.first[c]) * g.stride[c];
}

// ---------------- Device-resident expert cache (decode path: no CPU round trip) ----------------
struct MoeExpertInfo {          // per global expert id (layer * 256 + expert)
    uint32_t gu_off, dn_off, copy_bytes;
    uint32_t pad;
};
// A read of one expert blob from the model file, posted by the planner for the host (SSD tier).
struct FileReq {
    int32_t gid;
    int32_t slot;               // RAM pool slot the host reads the blob into
};
static constexpr int kFileRing = 256;   // posted requests the host has not finished (a layer posts at most 64)
static constexpr int kSacPerClass = 1024;                // RAM-tier experts per slot class that may give their slot up (DeviceCacheView::sac): the coldest of the class, enough for a whole window of misses
static constexpr int kSacStride = 2 + 2 * kSacPerClass;  // ints per class: entries, next, then (gid, slot) pairs (after the last class: one word, the slots taken)

struct MoeSel {                 // per routed expert k (0..7), written by moe_resolve
    const uint8_t* gu;          // compute pointers (always VRAM slot)
    const uint8_t* dn;
    const uint8_t* src;         // != nullptr -> miss: fill slot from this host alias first
    uint8_t* dst;
    uint8_t* vdst;              // exclusive RAM mode: spare RAM slot that finally receives the victim's bytes (by moe_wb_kernel)
    uint32_t bytes;
    uint32_t vbytes;            // 0 = no victim write-back
    uint32_t ring;              // scratch ring entry that stages the victim between the fill and the write-back
    uint32_t pad;
};
static constexpr int kStatWords = 128;   // words of DeviceCacheView::stats
struct DeviceCacheView {
    uint8_t* pool;
    uint64_t pool_bytes;        // total VRAM pool bytes (all slot classes plus trailing surplus; one class: num_slots * stride)
    uint64_t stride;            // class 0's (the largest class's) slot size: scratch ring entry size, KV page unit
    SlotClassGeom cls;          // slot classes of the pool, largest-first (class 0 = largest .. n-1 = smallest)
    const uint8_t* ecls;        // [41*256] gid -> its size class (largest index whose stride holds it; a slot of class <= it takes it)
    SlotClassGeom ramcls;       // classes of the RAM pool by RAM slot index (first[] only; the strides are cls.stride)
    int num_slots;
    int32_t* e2s;               // [41*256] gid -> slot or -1
    int32_t* slot_gid;          // [num_slots] slot -> gid or -1
    uint8_t* slot_ref;          // [num_slots] CLOCK reference bits
    int32_t* hand;              // [1] CLOCK hand
    const MoeExpertInfo* info;  // [41*256]
    MoeSel* sel;                // [8]
    unsigned long long* stats;  // [kStatWords]: lookups, hits, misses, bytes, -, -, -, misses@layer>=2, ... in the first 16
    int32_t* cur_slot;          // [8] slots used by the layer being processed

    // ---- tiered memory / frequency eviction (decode device path only; the verify path ignores these) ----
    int num_active;             // slots eligible for eviction scans (<= num_slots; the tail may be borrowed)
    int n_spare;                // size of all spare RAM slot FIFOs together (ring k: spare_off[k], spare_cap[k]; one class: the one FIFO)
    int spare_off[kMaxSlotClasses];   // start of the FIFO of RAM slot class k in spare_q
    int spare_cap[kMaxSlotClasses];   // its ring size
    const uint8_t** loc;        // [41*256] gid -> device pointer of the expert's current copy (exclusive: VRAM slot or RAM pool
                                //   alias; full mode: always the pinned RAM alias)
    int32_t* ramix;             // [41*256] exclusive: RAM pool slot index of gid, -1 when VRAM resident
    uint8_t* const* ram_ptr;    // [n_ram] device alias of each RAM pool slot
    int32_t* spare_q;           // [n_spare] FIFOs of free RAM slots, one per RAM slot class (head = next victim destination)
    int32_t* spare_head;        // [kMaxSlotClasses] ring head of each FIFO (relative to its spare_off)
    float* fast;                // [41*256] decayed use counts (fast / slow half-life)
    float* slow;
    int32_t* last;              // [41*256] window of the last use
    int32_t* window;            // [1] decode step counter (incremented by the layer-0 resolve)
    float f_wf, f_ws, f_ifh, f_ish;   // score = wf*fast*2^(-age*ifh) + ws*slow*2^(-age*ish)

    // ---- deferred victim write-back (exclusive mode). The fill kernel copies each victim VRAM slot -> scratch ring entry
    // (device-to-device) while it overwrites the slot; moe_wb_kernel (own stream) later copies the ring entry -> spare RAM slot.
    // A promoted expert whose spare is still being written (victim of the previous layer) is read from its ring entry instead.
    uint8_t* scratch;           // [n_scratch][stride] VRAM ring
    int n_scratch;
    int32_t* ring_head;         // [1]
    int32_t* pend_gid;          // [2][8] victims of the last resolve per layer parity (-1 = none)
    int32_t* pend_ring;         // [2][8] their ring entries
    int32_t* pend_slot;         // [2][8] the RAM slot each of those write-backs is still filling (-1 = none): busy until the plan two layers later
    int busy_mask;              // the slots a plan leaves alone while they are busy: bit 0 = sources of installs, bit 1 = destinations of write-backs (3: both)
    MoeSel* wbsel;             // [2][8] write-back descriptors per layer parity (written by the fill kernel)

    // ---- lazy RAM-slot reuse (exclusive mode). A RAM slot of a promoted expert is not freed: it stays 'stale-valid' in the
    // reclaim FIFO (spare_q), still holding the expert's bytes. If that expert is evicted again before the slot is
    // reclaimed, it simply takes the slot back (no write-back).
    int32_t* holder;            // [pool] gid whose bytes the RAM slot holds (-1 = garbage)
    int32_t* home;              // [41*256] stale-valid RAM slot of a VRAM-resident expert (-1 = none)
    int32_t* qpos;              // [pool] position of a stale slot in spare_q
    int32_t* spare_len;         // [kMaxSlotClasses] number of stale slots of each FIFO (ring of spare_cap[k], from spare_head[k])

    // ---- frequency admission (decode device path, freq eviction): a missed expert whose score does not beat the would-be
    // victim's is not promoted: its experts kernels read it straight from its RAM copy (no fill, eviction or write-back).
    int admit;                  // 1 = admission control on

    // ---- MoE (exclusive tier + frequency eviction): victim candidates prepicked off the critical path
    int v3;                     // 1 = prepicked-victim resolve / prepick in use
    int32_t* n_miss;            // [1] misses of the last resolve (read by the prepick)
    int32_t* cand;              // [16] victim slots, ascending by (score + dirty penalty); refreshed after every resolve
    float* cand_sc;             // [16] their scores (without the penalty)
    float v3_pen;               // score penalty (absolute) for victims whose RAM copy is gone (they need a write-back)

    void* pool_state;           // planner state (cache/pool_state.hpp: PoolState)

    // ---- write-back yields to the fill (PCIe is shared by both directions: a fill that overlaps a posted write-back runs
    // half as long again). fill_busy[0] = 1 from the end of a plan that installs until its fill kernel ends,
    // fill_busy[1] = blocks of the running fill kernel that are done, fill_busy[2] = the gate is on.
    // moe_wb_kernel waits (bounded) on [0] between its 32 KiB tiles. A write-back never waits for a fill that depends on it: plan(L)
    // waits for wb(L-2), so wb(k) only sees the busy flag of fill(k+1).
    int32_t* fill_busy;

    // ---- cache activity seqlock (integrity scrub). One device word, ODD while a plan that has misses rewrites the tables (slot_gid, holder, the reclaim FIFOs,
    // the write-back list) and while the fill kernel copies installs into VRAM slots; every entry into and exit from such a window changes the value.
    // The scrub trusts a read of an expert slot only when the word was even before the read and unchanged after it, and the RAM slot is not listed in pend_slot
    // (a write-back that outlives its window). A RAM slot a file read fills has holder -1 meanwhile. nullptr = off.
    int32_t* act_seq;

    // ---- SSD tier: experts that live only in the model file. Such an expert has loc == nullptr. The planner claims a reclaimable RAM slot for
    // it (ramix / loc point there, holder is -1), posts {gid, slot} in the mapped ring and bumps *req_wr; the host reads the blob into the slot
    // and counts the request in *req_done (in order); the fill kernel waits (bounded) for that and then publishes the slots' holders. A victim
    // that would be written back while its FIFO holds no more reclaimable slots than that FIFO's keep level is dropped instead: the file has it.
    // file_tier != 0: the tier is armed (the ring, the counters and file_live exist). Whether an expert may live only in the file is the word
    // file_live[0], which the host sets at quiescent points: 0 = the armed tier is empty and none of the rules above applies (the planner works
    // exactly as without a tier), 1 = they apply, with the keep level of FIFO k in file_live[1 + k]. A word in memory, not a field of this view:
    // the view is baked into the captured graphs, and the tier fills and empties while they are in use (a RAM give-back, a take-back).
    int file_tier;
    int retain_homes;           // 0: a promoted expert's RAM slot is not kept as its stale-valid copy (zero-copy control); 1: kept as the home
    const int32_t* file_live;   // [1 + kMaxSlotClasses] device words (see above); null when file_tier == 0
    FileReq* req_ring;          // [kFileRing] mapped host memory (device alias)
    uint32_t* req_wr;           // mapped: requests posted so far (written by the planner)
    const uint32_t* req_done;   // mapped: requests the host has finished (written by the host)
    uint32_t* req_pub;          // device: requests whose slot holder is published
    uint32_t* req_posted;       // device: requests posted so far (the planner's own copy of *req_wr, so no kernel reads the mapped word)
    int32_t* file_status;       // mapped: bit 0 = no slot was left for a read (bits 8-15: slot class of that expert + 1, bits 16-23: its layer + 1), bit 1 = few reclaimable slots left, bit 2 = no read completed for 30 s, bit 3 = the lists below ran dry (a trim is due at once)
    // Last resort when a read finds no reclaimable slot: per RAM slot class k, sac[k * kSacStride] = entries, [+1] = next to try, then (gid, slot) pairs of
    // the coldest RAM-tier experts, picked by the host at the last quiescent point. The planner takes the next entry that is still the live copy of its
    // expert (the expert then lives in the model file only, as after a trim) instead of computing from memory that holds nothing. After the last class
    // (sac[kMaxSlotClasses * kSacStride + i]): [0] slots taken, [1] the cursor of pooldev::ram_take_any, [2] slots it took (the lists had run dry). null = none.
    int32_t* sac;

    // ---- second-GPU expert tier: per gid, the slot of the expert on the peer card or -1 (null: no peer). A peer-owned expert is neither a
    // hit nor a miss: the planner never installs or evicts it and the peer computes it (peer/peer_ring.hpp).
    const int32_t* peer_slot;

    // ---- balanced exchange (several size classes). An install returns the RAM place of the incoming expert (class r) and consumes the place
    // of the victim (class d: the FIFO a write-back takes it from, or the class of the clean victim's home). With d >= r every prefix of
    // classes 0..j keeps at least as many free places; with d < r the prefixes d..r-1 each lose one. xchg = 1: the planner takes the first
    // candidate with d >= r (else the first deficit exchange that leaves every prefix sum above the prefix sum of xchg_floor, else the miss
    // is computed in place); 0: the first usable candidate.
    int32_t xchg;
    int32_t xchg_floor[kMaxSlotClasses];   // protected free RAM places per class

};

}  // namespace bfuzed
