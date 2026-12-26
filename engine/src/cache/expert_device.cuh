#pragma once
// Device helpers of the expert planner. router_top8_warp, moe_cold_src, moe_install and fkey32 are the REFERENCE expert
// resolve code, copied verbatim, so the planner's top-8 (P1) and the exclusive-tier bookkeeping are the reference ones. This
// header is the only copy.
#include <cstdint>

#include "cache/device_cache_view.hpp"
#include "cache/ssd_slots.hpp"

namespace bfuzed {
namespace pooldev {
struct MoeInst {
    const uint8_t* src;     // where the promoted expert's bytes come from (RAM pool alias / ring entry)
    uint8_t* vdst;          // spare RAM slot that finally receives the victim's bytes (deferred write-back)
    uint32_t vbytes;
    uint32_t ring;          // scratch ring entry staging the victim
    int old;                // evicted gid with a write-back pending (-1 = none)
    int vslot;              // the RAM slot that write-back fills (-1 = none)
    int outcome;            // what became of the victim's RAM place (EvOutcome, cache/diag_counters.hpp); read by the event trace only
    int place;              // RAM place the victim now lives in (-1 = the file / no victim)
    int reclaimed;          // gid whose home a write-back reclaimed (-1 = none)
};

// Where an expert that is not VRAM resident can be read from right now: its RAM slot, or its scratch ring entry when it is
// the previous layer's victim whose RAM slot is still being written (`par` = layer parity).
__device__ __forceinline__ const uint8_t* moe_cold_src(const DeviceCacheView& v, int gid, int par) {
    const uint8_t* s = v.loc[gid];
    const int pp = (par ^ 1) * 8;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        if (v.pend_gid[pp + p] == gid) s = v.scratch + static_cast<size_t>(v.pend_ring[pp + p]) * v.stride;
    }
    return s;
}

// ---- size classes of the RAM tier -------------------------------------------------------------------------------------------
// The reclaimable RAM slots are kept in one FIFO per RAM slot class (spare_off[k] / spare_cap[k] in spare_q, head / length in
// spare_head[k] / spare_len[k]), ordered largest-first (class 0 = largest stride .. n-1 = smallest). The planner's thread 0 works
// on local copies qh[] / ql[] of the heads and lengths. A RAM slot of class k holds any expert of class >= k (stride[k] >= stride[c]).

// First FIFO of class <= c (smallest fitting stride first: c down to 0) that holds a reclaimable slot, -1 when none.
__device__ __forceinline__ int ring_pick(const DeviceCacheView& v, const int* ql, int c) {
    for (int k = c; k >= 0; --k)
        if (ql[k] > 0) return k;
    return -1;
}
__device__ __forceinline__ int ring_pop(const DeviceCacheView& v, int* qh, int* ql, int k) {
    const int sp = v.spare_q[v.spare_off[k] + qh[k]];
    qh[k] = (qh[k] + 1) % v.spare_cap[k];
    --ql[k];
    return sp;
}
__device__ __forceinline__ void ring_push(const DeviceCacheView& v, int* qh, int* ql, int k, int slot) {
    const int tp = v.spare_off[k] + (qh[k] + ql[k]) % v.spare_cap[k];
    v.spare_q[tp] = slot;
    v.qpos[slot] = tp;
    ++ql[k];
}
// Takes the stale slot at absolute position `pos` out of FIFO k (the youngest entry fills the hole).
__device__ __forceinline__ void ring_remove(const DeviceCacheView& v, int* qh, int* ql, int k, int pos) {
    const int tp = v.spare_off[k] + (qh[k] + ql[k] - 1) % v.spare_cap[k];
    const int t = v.spare_q[tp];
    v.spare_q[pos] = t;
    v.qpos[t] = pos;
    --ql[k];
}
__device__ __forceinline__ int ram_class_of(const DeviceCacheView& v, int ri) { return class_of_index(v.ramcls, ri); }
__device__ __forceinline__ uint8_t* slot_ptr(const DeviceCacheView& v, int slot) { return class_slot_ptr(v.pool, v.cls, slot); }

// The SSD tier's run-time state (DeviceCacheView::file_live): true while an expert may live only in the model file. A kernel reads it once and
// passes it on; an armed tier that is empty reads false, so every rule of the tier below is off and the planner takes the paths it takes without one.
__device__ __forceinline__ bool file_live_on(const DeviceCacheView& v) {
    return v.file_tier != 0 && *reinterpret_cast<const volatile int32_t*>(v.file_live) != 0;
}
// The keep level of FIFO k (only read while file_live_on).
__device__ __forceinline__ int file_keep_of(const DeviceCacheView& v, int k) { return *reinterpret_cast<const volatile int32_t*>(v.file_live + 1 + k); }

// Can the expert `old` (resident in some VRAM slot) leave it right now: its stale-valid RAM copy is intact (clean), or a reclaimable RAM
// slot of a class that holds it exists, or the SSD tier keeps it in the file. Only needed with several classes (one class: the RAM pool
// always has the margin the memory contract reserves). `file_on` = file_live_on(v).
__device__ __forceinline__ bool victim_can_leave(const DeviceCacheView& v, const int* ql, int old, bool file_on) {
    if (old < 0 || v.home[old] >= 0) return true;
    return ring_pick(v, ql, v.cls.n > 1 ? static_cast<int>(v.ecls[old]) : 0) >= 0 || file_on;
}

// The RAM class an eviction of `old` would consume, and whether it can leave at all. -1 = consumes no place: an empty slot, or a victim the
// file keeps. A clean victim takes its home back (class of the home), a dirty one is written into the FIFO ring_pick chooses. Mirrors
// moe_install's cases; `leave` = false: no RAM place for the write-back right now (another install of this plan may return one).
__device__ __forceinline__ int victim_dest_class(const DeviceCacheView& v, const int* ql, int old, bool& leave, bool file_on) {
    leave = true;
    if (old < 0) return -1;
    const int kw = ring_pick(v, ql, v.cls.n > 1 ? static_cast<int>(v.ecls[old]) : 0);
    if (file_on && (kw < 0 || ql[kw] <= file_keep_of(v, kw))) return -1;
    const int h = v.home[old];
    if (h >= 0) return ram_class_of(v, h);
    leave = kw >= 0;
    return kw;
}

// A deficit exchange (consumes class d, returns the larger-index class r > d) takes one place from each prefix d..r-1: allowed while every
// one of them stays at or above the prefix sum of the protected floors.
__device__ __forceinline__ bool xchg_slack_ok(const DeviceCacheView& v, const int* ql, int d, int r) {
    int pre = 0, fl = 0;
    for (int k = 0; k < r; ++k) {
        pre += ql[k];
        fl += v.xchg_floor[k];
        if (k >= d && pre - 1 < fl) return false;
    }
    return true;
}

// The busy-slot rule: a RAM slot has at most one producer in flight (a file read, or the write-back of a victim) and no reader that depends on
// its earlier bytes, so a plan never hands out a slot that is
//   1: the source of an install of this plan (src[0 .. n_src): the fill kernel copies it to VRAM only after the plan and after the file reads),
//   2: the destination of a write-back of this plan or of the previous one (pend_slot: moe_wb_kernel keeps filling it until the plan two
//      layers later waits for it, while the promotion of that expert has already parked the slot in the reclaim FIFO).
// Returns 0 (free to hand out) or the reason. A busy slot goes to the tail of its FIFO and is reclaimable again once the operation is done.
__device__ __forceinline__ int ram_slot_busy(const DeviceCacheView& v, int slot, const int* src, int n_src) {
    if (v.busy_mask & 1) {
        for (int b = 0; b < n_src; ++b)
            if (src[b] == slot) return 1;
    }
    if (v.busy_mask & 2) {
#pragma unroll
        for (int b = 0; b < 16; ++b)
            if (v.pend_slot[b] == slot) return 2;
    }
    return 0;
}

// The cache activity seqlock (DeviceCacheView::act_seq). It is odd (1) while a plan with misses rewrites the cache tables and (2) while the fill kernel copies installs
// into VRAM slots; every entry and exit changes the value. In between (a fill kernel waiting for file reads, the experts computing) no table is half-written and no slot
// that the tables call valid is being written: a RAM slot being read from the file has holder -1, a write-back destination is listed in pend_slot, and a VRAM victim slot
// still holds its old bytes under the new label (which the scrub tells from damage by the size of the difference). One plan / fill pair is in flight at a time (the same
// assumption as fill_busy). activity_enter is idempotent (one volatile load when the word is already odd), so every block of the fill kernel may call it; it is
// called by one thread. Only device-scope fences: the scrub reads the word either inside its own CRC kernel or through a stream-ordered copy, never from the host
// while the kernels run, so nothing waits for the host link.
__device__ __forceinline__ void activity_enter(const DeviceCacheView& v) {
    if (v.act_seq == nullptr) return;
    const int s = *reinterpret_cast<volatile int32_t*>(v.act_seq);
    if (s & 1) return;
    *reinterpret_cast<volatile int32_t*>(v.act_seq) = s + 1;
    __threadfence();   // the odd value is visible before any table or slot change that follows
}
__device__ __forceinline__ void activity_leave(const DeviceCacheView& v) {
    if (v.act_seq == nullptr) return;
    __threadfence();   // every table / slot store of the window is visible before the value turns even
    const int s = *reinterpret_cast<volatile int32_t*>(v.act_seq);
    if (s & 1) *reinterpret_cast<volatile int32_t*>(v.act_seq) = s + 1;
}

// The first reclaimable slot of FIFO k that is not busy (popped), -1 when every one is. Busy slots are rotated to the tail, order otherwise kept.
__device__ __forceinline__ int ring_pop_free(const DeviceCacheView& v, int* qh, int* ql, int k, const int* src, int n_src, int& busy_kind) {
    busy_kind = 0;
    for (int tries = ql[k]; tries > 0; --tries) {
        const int c = ring_pop(v, qh, ql, k);
        const int b = ram_slot_busy(v, c, src, n_src);
        if (b == 0) return c;
        busy_kind = b;
        ring_push(v, qh, ql, k, c);
    }
    return -1;
}

// SSD tier, a read: the first reclaimable slot that is not busy in FIFO c or in a larger class' FIFO (c, c-1 .. 0), popped; -1 when every one of them
// is empty or busy. The first FIFO that is not empty is the one ring_pick picks, so a read takes the slot it took before whenever that FIFO has one
// that is not busy; when every slot in it is busy (a nearly empty FIFO holds little but the sources of this plan's installs, which the installs have
// just parked there), a larger class' FIFO serves the read instead of a cold expert's slot or a failed request.
__device__ __forceinline__ int ring_pop_free_any(const DeviceCacheView& v, int* qh, int* ql, int c, const int* src, int n_src, int& busy_kind) {
    busy_kind = 0;
    for (int k = c; k >= 0; --k) {
        if (ql[k] <= 0) continue;
        int bk = 0;
        const int sp = ring_pop_free(v, qh, ql, k, src, n_src, bk);
        if (bk != 0) busy_kind = bk;
        if (sp >= 0) return sp;
    }
    return -1;
}

// SSD tier, a read found no reclaimable slot (every FIFO that holds the expert is empty or busy): take the RAM slot of a cold RAM-tier expert the host
// listed at the last quiescent point (DeviceCacheView::sac, per slot class, coldest first). Only an entry that is still the live, published copy of its
// expert, not busy, and not an expert this layer routes, is taken; that expert then lives in the model file only (its next use reads it again, exactly
// as after a trim). Returns the slot, or -1 when the list has nothing left (the host refills it at its next quiescent point). SEQUENTIAL: one thread.
__device__ __forceinline__ int sac_take(const DeviceCacheView& v, int ecls, int layer, const int* routed, int n_routed, const int* busy_src, int n_busy_src) {
    if (v.sac == nullptr) return -1;
    for (int k = ecls < kMaxSlotClasses ? ecls : kMaxSlotClasses - 1; k >= 0; --k) {   // a slot of a class <= the expert's holds it
        int g = -1, sp = -1;
        if (ssd_sac_next(v.sac + static_cast<size_t>(k) * kSacStride, v.ramix, v.holder, layer, routed, n_routed,
                         [&](int s) { return ram_slot_busy(v, s, busy_src, n_busy_src) != 0; }, g, sp)) {
            atomicAdd(v.sac + static_cast<size_t>(kMaxSlotClasses) * kSacStride, 1);
            v.ramix[g] = -1;
            v.loc[g] = nullptr;
            v.holder[sp] = -1;
            return sp;
        }
    }
    return -1;
}

// SSD tier, the last resort when the lists ran dry between two quiescent points: any RAM-tier expert in a slot that holds the expert (the RAM slots of
// classes 0 .. ecls, which start at slot 0) gives its slot up under the rules of sac_take (the live, published copy, not busy, not routed by this
// layer); it then lives in the model file only. A cursor after the list words (zeroed at every quiescent point) spreads the takes over the pool, so a
// take looks at a few slots and a full pass happens only when no RAM-tier expert may leave. -1: none may. SEQUENTIAL: one thread.
__device__ __forceinline__ int ram_take_any(const DeviceCacheView& v, int ecls, int layer, const int* routed, int n_routed, const int* busy_src, int n_busy_src) {
    if (v.sac == nullptr) return -1;
    const int c = ecls < kMaxSlotClasses ? ecls : kMaxSlotClasses - 1;
    int32_t* tail = v.sac + static_cast<size_t>(kMaxSlotClasses) * kSacStride;   // [0] slots taken, [1] the cursor, [2] slots taken outside the lists
    int g = -1, sp = -1;
    if (!ssd_scan_next(tail + 1, v.ramcls.first[c + 1], v.ramix, v.holder, layer, routed, n_routed,
                       [&](int s) { return ram_slot_busy(v, s, busy_src, n_busy_src) != 0; }, g, sp))
        return -1;
    atomicAdd(tail, 1);
    atomicAdd(tail + 2, 1);
    v.ramix[g] = -1;
    v.loc[g] = nullptr;
    v.holder[sp] = -1;
    return sp;
}

// Installs `gid` into VRAM slot `victim` (tables only). SEQUENTIAL: one thread, `nB` counts the write-backs of this layer.
// qh[] / ql[]: the caller's copies of the FIFO heads / lengths. `file_on` = file_live_on(v).
__device__ __forceinline__ MoeInst moe_install(const DeviceCacheView& v, int gid, int victim, int* qh, int* ql, int rhead,
                                               int& nB, int par, const int* busy_src, int n_busy_src, bool file_on) {
    MoeInst r;
    r.vdst = nullptr;
    r.vbytes = 0;
    r.ring = 0;
    r.old = -1;
    r.vslot = -1;
    r.outcome = 0;
    r.place = -1;
    r.reclaimed = -1;
    const int old = v.slot_gid[victim];
    if (old >= 0) v.e2s[old] = -1;
    v.slot_gid[victim] = gid;
    v.e2s[gid] = victim;
    r.src = v.loc[gid];
    const int pp = (par ^ 1) * 8;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        if (v.pend_gid[pp + p] == gid) r.src = v.scratch + static_cast<size_t>(v.pend_ring[pp + p]) * v.stride;
    }
    const int rr = v.ramix[gid];
    const int krr = ram_class_of(v, rr);   // the FIFO the promoted expert's RAM slot goes back to
    if (old >= 0) {
        const int h = v.home[old];
        const int kw = ring_pick(v, ql, v.cls.n > 1 ? static_cast<int>(v.ecls[old]) : 0);   // the FIFO a write-back of the victim would take its slot from
        const bool few = file_on && (kw < 0 || ql[kw] <= file_keep_of(v, kw));   // (decided before any pick below changes ql)
        int sp_wb = -1;   // a victim without a stale-valid copy needs a free (not busy) RAM slot of that FIFO
        if (!few && h < 0 && kw >= 0) {
            int bk = 0;
            sp_wb = ring_pop_free(v, qh, ql, kw, busy_src, n_busy_src, bk);
            if (sp_wb < 0 && !file_on) sp_wb = ring_pop(v, qh, ql, kw);   // (never with the full-RAM margin; the SSD tier drops the victim instead)
        }
        if (few || (file_on && h < 0 && sp_wb < 0)) {   // SSD tier, few reclaimable slots: the victim is not kept in RAM, the file has it
            if (h >= 0) { v.home[old] = -1; v.holder[h] = -1; }
            v.ramix[old] = -1;
            v.loc[old] = nullptr;
            ring_push(v, qh, ql, krr, rr);
            r.outcome = 3;
        } else if (h >= 0) {   // clean eviction: the victim takes its stale-valid RAM slot back
            r.outcome = 1;
            r.place = h;
            v.home[old] = -1;
            v.ramix[old] = h;
            v.loc[old] = v.ram_ptr[h];
            const int kh = ram_class_of(v, h);
            if (kh == krr) {   // the promoted expert's RAM slot takes its place in the FIFO
                const int pos = v.qpos[h];
                v.spare_q[pos] = rr;
                v.qpos[rr] = pos;
            } else {
                ring_remove(v, qh, ql, kh, v.qpos[h]);
                ring_push(v, qh, ql, krr, rr);
            }
        } else {        // real write-back: reclaim the oldest stale slot that is not busy
            const int sp = sp_wb;
            const int hh = v.holder[sp];
            r.outcome = 2;
            r.place = sp;
            r.reclaimed = hh;
            if (hh >= 0) v.home[hh] = -1;
            v.holder[sp] = old;
            r.vdst = v.ram_ptr[sp];
            r.vbytes = v.info[old].copy_bytes;
            r.ring = static_cast<uint32_t>((rhead + nB) % v.n_scratch);
            r.old = old;
            r.vslot = sp;
            v.loc[old] = r.vdst;
            v.ramix[old] = sp;
            ring_push(v, qh, ql, krr, rr);
            ++nB;
        }
        v.stats[8] += 1ull;
        if (h < 0 && r.old >= 0) v.stats[9] += 1ull;
    } else {            // empty VRAM slot: nothing to evict, rr just becomes reclaimable
        ring_push(v, qh, ql, krr, rr);
    }
    if (v.retain_homes != 0) {
        v.home[gid] = rr;
    } else {   // zero-copy control: the promoted expert's RAM slot is plain free space from now on
        v.home[gid] = -1;
        if (rr >= 0) v.holder[rr] = -1;
    }
    v.ramix[gid] = -1;
    v.loc[gid] = slot_ptr(v, victim);
    return r;
}

// Router top-8 softmax of one row (one full warp). Writes the 8 normalised weights, returns the lane's expert (lane < 8).
// CG: the logits were written by OTHER blocks of the same kernel (router + plan in one launch): read them through L2 only.
template <bool CG = false>
__device__ __forceinline__ int router_top8_warp(const float* __restrict__ logits, float* __restrict__ d_top_w) {
    const int lane = threadIdx.x & 31;
    float vals[8];
    float mx = -3.402823466e+38f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = CG ? __ldcg(logits + lane + i * 32) : logits[lane + i * 32];
        mx = fmaxf(mx, vals[i]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));

    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = __expf(vals[i] - mx);
        sum += vals[i];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    const float inv_sum = 1.0f / sum;
#pragma unroll
    for (int i = 0; i < 8; ++i) vals[i] *= inv_sum;

    float sel_w[8];
    int sel_id[8];
    float w_sum = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        float best = vals[0];
        int eid = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (vals[i] > best) {
                best = vals[i];
                eid = lane + i * 32;
            }
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float ob = __shfl_xor_sync(0xFFFFFFFFu, best, mask);
            int oe = __shfl_xor_sync(0xFFFFFFFFu, eid, mask);
            if (ob > best || (ob == best && oe < eid)) {
                best = ob;
                eid = oe;
            }
        }
        if ((eid & 31) == lane) {
#pragma unroll
            for (int i = 0; i < 8; ++i) if (i == (eid >> 5)) vals[i] = -3.402823466e+38f;
        }
        sel_id[r] = eid;
        sel_w[r] = best;
        w_sum += best;
    }

    int my_eid = 0;
    float my_w = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (lane == r) { my_eid = sel_id[r]; my_w = sel_w[r]; }
    }
    if (lane < 8) d_top_w[lane] = my_w / w_sum;
    return my_eid;
}

__device__ __forceinline__ uint32_t fkey32(float s) {
    const uint32_t b = __float_as_uint(s);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ float fkey32_inv(uint32_t kb) {
    return __uint_as_float((kb & 0x80000000u) ? (kb & 0x7FFFFFFFu) : ~kb);
}

// The reference decayed-frequency score, with `n` additional uses at step w (the uncommitted window; n = 0: committed score).
__device__ __forceinline__ float pool_score(const DeviceCacheView& v, int gid, int w, int n) {
    const float age = static_cast<float>(w - v.last[gid]);
    const float f = v.fast[gid] * exp2f(-age * v.f_ifh);
    const float s = v.slow[gid] * exp2f(-age * v.f_ish);
    return v.f_wf * (f + static_cast<float>(n)) + v.f_ws * (s + static_cast<float>(n));
}

}  // namespace pooldev
}  // namespace bfuzed
