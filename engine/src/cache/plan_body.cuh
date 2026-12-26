#pragma once
// The expert planner's per-layer body (see cache/expert_pool.hpp for the invariants P1-P6), shared by the standalone
// plan kernel (cache/expert_pool.cu, also the MTP drafter's layer) and the router kernel that plans in its last block
// (window/moe_misc_window.cu). Device code only: include from a .cu file.
#include "cache/expert_pool.hpp"
#include "cache/pool_state.hpp"
#include "cache/expert_device.cuh"
#include "cache/plan_refusals.hpp"
#include "cache/plan_cut.hpp"

namespace bfuzed {
namespace planbody {

using pooldev::fkey32;
using pooldev::fkey32_inv;
using pooldev::MoeInst;

// one row: lane k < 8 holds the blob pointers of its expert (0 = not resident); the whole warp issues the prefetches
__device__ __forceinline__ void prefetch_resident_row(unsigned long long pf_gu, unsigned long long pf_dn) {
    const int lane = threadIdx.x;
    for (int e = 0; e < 8; ++e) {
        const uint8_t* g = reinterpret_cast<const uint8_t*>(__shfl_sync(0xFFFFFFFFu, pf_gu, e));
        const uint8_t* d = reinterpret_cast<const uint8_t*>(__shfl_sync(0xFFFFFFFFu, pf_dn, e));
        if (g == nullptr) continue;
        for (int j = lane; j < 66; j += 32) asm volatile("prefetch.global.L2 [%0];" ::"l"(g + j * 128));
        for (int j = lane; j < 34; j += 32) asm volatile("prefetch.global.L2 [%0];" ::"l"(d + j * 128));
    }
}

// The misses of one plan, in `order` (keys of the per-expert arrays), handled by thread 0: victims from the candidate list, the tier
// bookkeeping (the reference moe_install), the file reads of the SSD tier, the in-place sources. Shared by the plan of <= 8 rows (keys =
// leader entries, BYEID = false, 32-bit row masks) and the wide plan (keys = expert ids, BYEID = true, 64-bit row masks): one code for
// both, so a miss is decided the same way whatever the window. `judged`: warp 1 judged the first 32 candidates (s_cslot / s_cgid /
// s_cscore / s_cok). s_eid[0 .. n_routed): the window's routed experts (sac_take / ram_take_any skip them).
struct PlanTier {   // thread 0: the tier state of the miss path, loaded behind the router math
    int head0 = 0, nc0 = 0, na0 = 0, rh0 = 0;
    int qh[kMaxSlotClasses], ql[kMaxSlotClasses];   // heads / lengths of the reclaimable RAM slot FIFOs (one per RAM slot class)
    unsigned long long taken0 = 0ull, taken1 = 0ull;
    bool file_on = false;                           // an expert may live only in the model file (DeviceCacheView::file_live)
    uint32_t posted0 = 0u, pub0 = 0u;               // SSD tier (armed): reads posted / published before this plan (plan_file_pending)
};

// The SSD tier counters before a plan (thread 0; with the other tier-state loads, behind the router math): only while the tier is armed.
__device__ __forceinline__ void plan_file_counters(const DeviceCacheView& v, uint32_t& posted0, uint32_t& pub0) {
    if (v.file_tier != 0) {
        posted0 = *reinterpret_cast<volatile const uint32_t*>(v.req_posted);
        pub0 = *reinterpret_cast<volatile const uint32_t*>(v.req_pub);
    }
}

// The second word of ExpertGroups::n_installs: 1 when the fill of this plan must wait for model-file reads (the tier is live and a read is pending
// after this plan: one it posted, or one an earlier plan posted that no fill has published yet), else 0. The fill loads the word with its install
// count, so a fill with nothing to wait for reads no tier word. A read posted after this plan belongs to its own plan's fill, which waits for it.
__device__ __forceinline__ int plan_file_pending(bool file_on, uint32_t posted0, uint32_t pub0, int n_reads) {
    return (file_on && (n_reads > 0 || posted0 != pub0)) ? 1 : 0;
}

__device__ __forceinline__ void plan_tier_load(const DeviceCacheView& v, PoolState* ps, PlanTier& t) {
    t.file_on = pooldev::file_live_on(v);
    plan_file_counters(v, t.posted0, t.pub0);
    t.head0 = *static_cast<volatile int32_t*>(&ps->head);
    t.nc0 = *static_cast<volatile int32_t*>(&ps->n_cand);
    t.na0 = *static_cast<volatile int32_t*>(&ps->n_active);
    t.taken0 = *static_cast<volatile uint64_t*>(&ps->taken[0]);
    t.taken1 = *static_cast<volatile uint64_t*>(&ps->taken[1]);
#pragma unroll
    for (int k = 0; k < kMaxSlotClasses; ++k) {
        t.qh[k] = 0;
        t.ql[k] = 0;
        if (k < v.ramcls.n) {
            t.qh[k] = *static_cast<volatile int32_t*>(v.spare_head + k);
            t.ql[k] = *static_cast<volatile int32_t*>(v.spare_len + k);
        }
    }
    t.rh0 = *static_cast<volatile int32_t*>(v.ring_head);
}

__device__ __forceinline__ int mask_popc(uint32_t m) { return __popc(m); }
__device__ __forceinline__ int mask_popc(unsigned long long m) { return __popcll(static_cast<long long>(m)); }
__device__ __forceinline__ int mask_first(uint32_t m) { return __ffs(static_cast<int>(m)) - 1; }
__device__ __forceinline__ int mask_first(unsigned long long m) { return __ffsll(static_cast<long long>(m)) - 1; }

template <typename MaskT, bool BYEID>
__device__ __forceinline__ void plan_misses(const DeviceCacheView& v, PoolState* ps, int layer, int par, int T, const ExpertGroups& o,
                                            int max_installs, int admit, const float* __restrict__ row_p, float min_p, PlanTier& tier,
                                            int* order, int nm, const int* s_eid, int n_routed, const MaskT* s_mask,
                                            const MoeExpertInfo* s_inf, int* s_fslot, const uint8_t** s_src, float* msc, bool judged,
                                            const int* s_cslot, const int* s_cgid, const float* s_cscore, uint32_t s_cok, int& nI,
                                            unsigned long long& hits, unsigned long long& misses, unsigned long long& bytes,
                                            unsigned long long& bypass, int& n_reads) {
    const bool file_on = tier.file_on;
    const int ncls = v.cls.n;
    const int head0 = tier.head0, nc0 = tier.nc0, na0 = tier.na0, rh0 = tier.rh0;
    const unsigned long long taken0 = tier.taken0, taken1 = tier.taken1;
    int* const qh = tier.qh;
    int* const ql = tier.ql;
    auto key_eid = [&](int k) -> int { return BYEID ? k : s_eid[k]; };
    pooldev::activity_enter(v);   // the scrub's seqlock is odd while this plan rewrites the tables (closed below)
    int head = head0, nB = 0;
    // RAM slots that an install of this plan reads its bytes from (the promoted expert's own RAM slot, now parked in the reclaim FIFO
    // as its stale-valid home). The fill kernel copies them to VRAM only after the plan ends and after the file reads it waits for, so
    // a read posted by a later miss of the same plan must not land in one of them.
    int src_rr[8];
    int n_src_rr = 0;
    unsigned long long tk0 = taken0, tk1 = taken1;   // candidates consumed or unusable; a candidate skipped for its size class stays free
    auto is_taken = [&](int idx) -> bool {
        return (((idx < 64 ? tk0 : tk1) >> (idx & 63)) & 1ull) != 0ull;
    };
    auto mark_taken = [&](int idx) {
        if (idx < 64) tk0 |= 1ull << idx;
        else tk1 |= 1ull << (idx - 64);
    };
    const int w = *static_cast<volatile int32_t*>(v.window) + 1;
    if (admit) {   // admission: best-scoring misses first (stable)
        for (int i = 0; i < nm; ++i) {
            const int p = order[i];
            const float sc = pooldev::pool_score(v, layer * 256 + key_eid(p), w, mask_popc(s_mask[p]));
            int j = i;
            for (; j > 0 && msc[order[j - 1]] < sc; --j) order[j] = order[j - 1];
            order[j] = p;
            msc[p] = sc;
        }
    }
    bool open = true;   // false: admission refused a candidate, every later miss scores no higher
    unsigned wr0 = 0;   // SSD tier: requests posted before this plan, and by it
    int nreq = 0;
    if (file_on) wr0 = *reinterpret_cast<volatile uint32_t*>(v.req_posted);
    for (int i = 0; i < nm; ++i) {
        const int p = order[i];
        const int gid = layer * 256 + key_eid(p);
        const int rows = mask_popc(s_mask[p]);
        int vic = -1;
        bool readable = true;
        // Only in the model file: claim a reclaimable RAM slot to read it into. Every row of this miss is before the window's cut point
        // (the cut above dropped every expert asked for only by rows at or after it), so the claim, the read and sac_take serve a row
        // that will be verified; row 0 always gets them.
        if (file_on && v.loc[gid] == nullptr) {
            const int ec = ncls > 1 ? static_cast<int>(v.ecls[gid]) : 0;   // the FIFOs ec .. 0 hold slots that take this expert
            // The claim hands out only a slot that is not busy (pooldev::ram_slot_busy): a read must not land in the source of an install
            // of this plan, nor in a slot a write-back is still filling. A FIFO whose slots are all busy passes on to the larger classes.
            int sp = -1;
            {
                int bk = 0;
                sp = pooldev::ring_pop_free_any(v, qh, ql, ec, src_rr, n_src_rr, bk);
            }
            if (sp < 0) {   // no reclaimable slot left: a cold RAM-tier expert gives its slot up (it stays in the model file), the host trims and refills the list at its next quiescent point
                sp = pooldev::sac_take(v, ec, layer, s_eid, n_routed, src_rr, n_src_rr);
                if (sp < 0) {   // the lists ran dry: any RAM-tier expert that may leave gives its slot up, and the host trims at its next check
                    sp = pooldev::ram_take_any(v, ec, layer, s_eid, n_routed, src_rr, n_src_rr);
                    if (sp >= 0) *reinterpret_cast<volatile int32_t*>(v.file_status) |= 8;
                }
                if (sp >= 0) *reinterpret_cast<volatile int32_t*>(v.file_status) |= 2;
            }
            if (sp >= 0) {
                const int hh = v.holder[sp];
                if (hh >= 0) v.home[hh] = -1;
                v.holder[sp] = -1;   // the bytes are not there yet: the fill kernel publishes the holder once the read is done
                v.ramix[gid] = sp;
                v.loc[gid] = v.ram_ptr[sp];
                v.req_ring[(wr0 + nreq) & (kFileRing - 1)] = FileReq{gid, sp};
                ++nreq;
            } else {
                readable = false;   // no slot left to read into: flagged for the host (with the expert's slot class and layer, for its log), the expert is computed from scratch memory
                *reinterpret_cast<volatile int32_t*>(v.file_status) |= 1 | ((ec + 1) << 8) | ((layer + 1) << 16);
            }
        }
        // rows unlikely to be kept do not install (the first row of an expert is its most likely one)
        const bool likely = T == 1 || row_p == nullptr || min_p <= 0.0f || row_p[mask_first(s_mask[p])] >= min_p;
        // The victim: the first usable candidate (clean first, then by score: the list is in that order) whose slot is of a class
        // that holds the expert. A candidate skipped only for being too small stays free for a smaller expert.
        const int ecls = ncls > 1 ? static_cast<int>(v.ecls[gid]) : 0;
        // Balanced exchange (several classes): the install gives back the RAM place the expert is read from (class rcls) and takes the
        // place of the victim (class dcls). The first candidate that takes a place of at least that class wins; a candidate that would
        // take a larger place (a deficit for the prefixes dcls .. rcls - 1) is only a fallback, and only while those prefixes stay above
        // their floors. A candidate without a RAM place for its write-back right now is skipped, not consumed.
        const bool xch = ncls > 1 && v.xchg != 0;
        const int rcls = (xch && v.ramix[gid] >= 0) ? pooldev::ram_class_of(v, v.ramix[gid]) : 0;
        int vic_ci = -1, fb_ci = -1, fb_slot = -1, n_exam = 0, n_skip = 0;
        for (int ci = head; likely && open && readable && nI < max_installs && ci < nc0; ++ci) {
            if (is_taken(ci)) continue;
            PoolCand c;
            bool usable;
            if (judged && ci - head0 < 32) {   // judged by warp 1 above
                const int k = ci - head0;
                c.slot = s_cslot[k];
                c.gid = s_cgid[k];
                c.score = s_cscore[k];
                c.last = 0;
                c.cls = class_of_index(v.cls, c.slot);
                if (c.cls > ecls) continue;
                usable = (s_cok >> k) & 1u;
            } else {
                c = ps->cand[ci];
                if (c.cls > ecls) continue;
                usable = c.slot < na0 && v.slot_gid[c.slot] == c.gid &&
                         (c.gid < 0 || (ps->pend[c.gid] == 0 && v.last[c.gid] == c.last));
            }
            if (usable && ncls > 1 && !xch && !pooldev::victim_can_leave(v, ql, c.gid, file_on)) { mark_taken(ci); continue; }
            if (!usable) { mark_taken(ci); continue; }
            int dcls = -1;
            if (xch) {
                bool leave = true;
                dcls = pooldev::victim_dest_class(v, ql, c.gid, leave, file_on);
                if (!leave) {   // no RAM place for it now: it stays in the list for a later miss
                    if (++n_skip > PlanSearch::kMaxSkipped) break;
                    continue;
                }
                if (++n_exam > PlanSearch::kMaxExamined) break;
            }
            if (admit && c.gid >= 0 && !(msc[p] > c.score)) {
                if (ncls == 1) open = false;
                break;
            }
            if (xch && dcls >= 0 && dcls < rcls) {   // a deficit exchange: keep the first one the floors allow, look on for a balanced one
                if (fb_ci < 0) {
                    if (pooldev::xchg_slack_ok(v, ql, dcls, rcls)) { fb_ci = ci; fb_slot = c.slot; }
                }
                continue;
            }
            vic = c.slot;
            vic_ci = ci;
            break;
        }
        if (vic < 0 && fb_ci >= 0) {
            vic = fb_slot;
            vic_ci = fb_ci;
        }
        if (vic >= 0) mark_taken(vic_ci);
        while (head < nc0 && is_taken(head)) ++head;
        const MoeExpertInfo inf = s_inf[p];
        bytes += inf.copy_bytes;
        if (vic >= 0) {
            const int rr_src = v.ramix[gid];
            const MoeInst mi = pooldev::moe_install(v, gid, vic, qh, ql, rh0, nB, par, src_rr, n_src_rr, file_on);
            if (rr_src >= 0 && n_src_rr < 8) src_rr[n_src_rr++] = rr_src;
            if (mi.old >= 0) { v.pend_gid[par * 8 + nI] = mi.old; v.pend_ring[par * 8 + nI] = static_cast<int>(mi.ring); v.pend_slot[par * 8 + nI] = mi.vslot; }
            uint8_t* dst = pooldev::slot_ptr(v, vic);
            MoeSel s;
            s.gu = dst + inf.gu_off;
            s.dn = dst + inf.dn_off;
            s.src = mi.src;
            s.dst = dst;
            s.vdst = mi.vdst;
            s.bytes = inf.copy_bytes;
            s.vbytes = mi.vbytes;
            s.ring = mi.ring;
            s.pad = 0;
            o.installs[nI] = s;
            s_fslot[p] = vic;
            ++nI;
            misses += 1;
            hits += rows - 1;
        } else {   // computed in place from the RAM copy (or the previous plan's ring entry), no table change
            s_src[p] = readable ? pooldev::moe_cold_src(v, gid, par) : v.scratch;
            misses += rows;
            bypass += rows;
        }
    }
    n_reads = nreq;
    if (nreq > 0) {
        __threadfence_system();   // the entries are in host memory before the count that announces them
        *reinterpret_cast<volatile uint32_t*>(v.req_wr) = wr0 + static_cast<unsigned>(nreq);
        *reinterpret_cast<volatile uint32_t*>(v.req_posted) = wr0 + static_cast<unsigned>(nreq);
        for (int k = 0; k < ncls; ++k)
            if (ql[k] < pooldev::file_keep_of(v, k)) *reinterpret_cast<volatile int32_t*>(v.file_status) |= 2;
    }
    ps->head = head;
    ps->taken[0] = tk0;
    ps->taken[1] = tk1;
    for (int k = 0; k < ncls; ++k) {
        v.spare_head[k] = qh[k];
        v.spare_len[k] = ql[k];
    }
    v.ring_head[0] = (rh0 + nB) % v.n_scratch;
    atomicAdd(&v.stats[2], misses);
    atomicAdd(&v.stats[3], bytes);
    if (layer >= 2) atomicAdd(&v.stats[7], misses);
    if (bypass) atomicAdd(&v.stats[10], bypass);
}

// Warp 1 (T > 1): the first 32 victim candidates of the scan list judged in parallel, after the union pinned U (cache/plan_body.cuh
// plan_misses reads the verdicts in s_cok). Shared by the narrow and the wide plan.
__device__ __forceinline__ void judge_candidates(const DeviceCacheView& v, PoolState* ps, int lane, int* s_cslot, int* s_cgid, float* s_cscore,
                                                 uint32_t& s_cok) {
    const int hd = *static_cast<volatile int32_t*>(&ps->head);
    const int nc = *static_cast<volatile int32_t*>(&ps->n_cand);
    const int na = *static_cast<volatile int32_t*>(&ps->n_active);
    bool ok = false;
    if (hd + lane < nc) {
        const PoolCand c = ps->cand[hd + lane];
        ok = c.slot < na && v.slot_gid[c.slot] == c.gid && (c.gid < 0 || (ps->pend[c.gid] == 0 && v.last[c.gid] == c.last));
        s_cslot[lane] = c.slot;
        s_cgid[lane] = c.gid;
        s_cscore[lane] = c.score;
    }
    const uint32_t m = __ballot_sync(0xFFFFFFFFu, ok);
    if (lane == 0) s_cok = m;
}

// One warp needs no block barrier. Fused into the router kernel (256 threads, only 32 * T of them plan) the barrier is a named one
// over exactly the planning threads.
template <int T, bool FUSED>
__device__ __forceinline__ void plan_barrier() {
    if (T == 1) __syncwarp();
    else if (FUSED) asm volatile("bar.sync 1, %0;" ::"n"(32 * T) : "memory");
    else __syncthreads();
}

// The planner of one layer for a T-row window (cache/expert_pool.hpp). Executed by threads 0 .. 32 * T - 1 of one block.
template <int T, bool FUSED>
__device__ __forceinline__ void plan_body(const DeviceCacheView& v, int layer, const float* __restrict__ logits, const ExpertGroups& o,
                                          int max_installs, int admit, PlanArgs pa) {
    const float* __restrict__ row_p = pa.row_p;
    const float min_p = pa.min_p;
    constexpr int N = 8 * T;
    __shared__ int s_eid[N], s_lead[N], s_slot[N], s_fslot[N];
    __shared__ uint32_t s_mask[N];
    __shared__ const uint8_t* s_src[N];                        // in-place misses: where the blob is read from
    __shared__ const uint8_t* s_pgu[N];
    __shared__ const uint8_t* s_pdn[N];
    __shared__ int s_n0;
    __shared__ int s_peer[N];                                  // leaders: slot of the expert on the peer card, or -1
    __shared__ uint32_t s_pm[kPoolMaxT];                       // peer-computed (row, slot) bits, one word per row
    __shared__ MoeExpertInfo s_inf[N];                         // leaders: blob offsets, loaded together with e2s
    __shared__ int order[N];                                   // thread 0 only: the misses in install order
    __shared__ float msc[N];                                   // thread 0 only: their scores (admission)
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    // Rows [live, T) were declared dead by an earlier layer of this window (PlanArgs::dead_from): they are not planned
    // (not in U, no pin, no group). Every thread reads it here, before the first barrier; only thread 0 lowers it, after the
    // barrier that follows the union. A window never plans rows it has dropped, so 1 <= live <= T always, and T == 1 has none.
    int live = T;
    if (T > 1 && pa.dead_from != nullptr) {
        live = *reinterpret_cast<const volatile int32_t*>(pa.dead_from);
        live = live < 1 ? 1 : (live > T ? T : live);
    }
    __shared__ int s_live;                                     // rows planned by this layer after the decision (T > 1)
    __shared__ int s_cmarg[kPoolMaxT];                         // thread 0 only: cum_marg_misses of the decision (shared: no local-memory array)
    __shared__ int s_cfile[kPoolMaxT], s_cnow[kPoolMaxT];      // thread 0 only: cum_file_misses, and this layer's file-only ones (SSD tier)
    __shared__ uint8_t s_file[N];                              // leaders (T > 1): 1 = a miss whose expert lives only in the model file
    PoolState* const ps = pool_state_of(v);
    const int par = ps->par ^ 1;   // every thread reads it before the first barrier; thread 0 stores it after

    // Tier state of the miss path, thread 0: volatile so the loads are issued here, behind the router math. Without a miss
    // they are never waited for (the all-hit path writes nothing that depends on a load).
    int head0 = 0, nc0 = 0, na0 = 0, rh0 = 0;
    int qh[kMaxSlotClasses], ql[kMaxSlotClasses];   // heads / lengths of the reclaimable RAM slot FIFOs (one per RAM slot class)
    unsigned long long taken0 = 0ull, taken1 = 0ull;
    bool file_on = false;                           // an expert may live only in the model file (DeviceCacheView::file_live)
    uint32_t posted0 = 0u, pub0 = 0u;               // SSD tier (armed): reads posted / published before this plan (plan_file_pending)
    const int ncls = v.cls.n;                       // size classes of the pool (1: the plain equal-slot pool)
    if (tid == 0) {
        file_on = pooldev::file_live_on(v);
        plan_file_counters(v, posted0, pub0);
        head0 = *static_cast<volatile int32_t*>(&ps->head);
        nc0 = *static_cast<volatile int32_t*>(&ps->n_cand);
        na0 = *static_cast<volatile int32_t*>(&ps->n_active);
        taken0 = *static_cast<volatile uint64_t*>(&ps->taken[0]);
        taken1 = *static_cast<volatile uint64_t*>(&ps->taken[1]);
#pragma unroll
        for (int k = 0; k < kMaxSlotClasses; ++k) {
            qh[k] = 0;
            ql[k] = 0;
            if (k < v.ramcls.n) {
                qh[k] = *static_cast<volatile int32_t*>(v.spare_head + k);
                ql[k] = *static_cast<volatile int32_t*>(v.spare_len + k);
            }
        }
        rh0 = *static_cast<volatile int32_t*>(v.ring_head);
    }
    if (tid < 8) o.installs[tid] = MoeSel{};
    if (tid < kPoolMaxT) s_pm[tid] = 0u;

    const int my_eid = pooldev::router_top8_warp<FUSED>(logits + static_cast<size_t>(warp) * 256, o.top_w + warp * 8);
    if (lane < 8) {
        s_eid[warp * 8 + lane] = my_eid;
        o.top_ids[warp * 8 + lane] = my_eid;
    }
    if (T > 1) plan_barrier<T, FUSED>();   // one row: every lane only needs its own selection

    // ---- union U ----
    // (this plan's ring list is cleared here, not before the router: it waits for the PoolState::par load)
    if (tid < 8) {
        v.pend_gid[par * 8 + tid] = -1;
        v.pend_ring[par * 8 + tid] = 0;
        v.pend_slot[par * 8 + tid] = -1;
    }
    int my_slot = -1;
    MoeExpertInfo my_inf{};
    if (tid < N) {
        const int eid = T == 1 ? my_eid : s_eid[tid];
        int lead = tid;
        uint32_t mask = 1u;
        if (T > 1) {
            mask = 0u;
            if ((tid >> 3) < live) {
                for (int j = live * 8 - 1; j >= 0; --j) {
                    if (s_eid[j] == eid) { lead = j; mask |= 1u << (j >> 3); }
                }
            } else {
                lead = -1;   // a dead row: member of no group, leads nothing
            }
        }
        s_lead[tid] = lead;
        s_mask[tid] = mask;
        if (lead == tid) {
            const int gid = layer * 256 + eid;
            my_slot = v.e2s[gid];
            my_inf = v.info[gid];
            s_slot[tid] = my_slot;
            s_fslot[tid] = my_slot;
            s_inf[tid] = my_inf;
            s_peer[tid] = (my_slot < 0 && v.peer_slot != nullptr) ? v.peer_slot[gid] : -1;
            // the tier of a miss, for the row cut: loaded beside e2s (no dependent load on thread 0), and not at all while no expert lives only in the file
            if (T > 1) s_file[tid] = (pooldev::file_live_on(v) && v.loc[gid] == nullptr && my_slot < 0) ? 1 : 0;
            ps->pend[gid] = __popc(mask);   // pins every member of U, resident or not
        }
    }
    // One row whose 8 experts are all resident (the usual decode step): nothing is order dependent, every lane emits its own.
    if (T == 1 && layer != kPoolDraftLayer && __ballot_sync(0xFFFFFFFFu, tid < 8 && my_slot < 0) == 0u) {
        unsigned long long pf_gu = 0ull, pf_dn = 0ull;
        if (tid < 8) {
            const uint8_t* base = pooldev::slot_ptr(v, my_slot);
            ExpertGroup g{};
            g.gu = base + my_inf.gu_off;
            g.dn = base + my_inf.dn_off;
            g.row_mask = 1;
            g.slot_k[0] = static_cast<uint8_t>(tid);
            o.groups[tid] = g;
            ps->log[layer].gid[tid] = layer * 256 + my_eid;
            ps->log[layer].mask[tid] = 1ull;
            ps->log[layer].miss[tid] = 0;
            pf_gu = reinterpret_cast<unsigned long long>(g.gu);
            pf_dn = reinterpret_cast<unsigned long long>(g.dn);
        }
        if (tid == 0) {
            ps->par = par;
            ps->log[layer].n = 8;
            o.n_groups[0] = 8;
            o.n_groups[1] = 0;
            *reinterpret_cast<int2*>(o.n_installs) = make_int2(0, plan_file_pending(file_on, posted0, pub0, 0));
            v.n_miss[0] = 0;
            atomicAdd(&v.stats[0], 8ull);
            atomicAdd(&v.stats[1], 8ull);
            if (o.n_peer != nullptr) *o.n_peer = 0;
        }
        if (tid < kPoolMaxT && o.peer_mask != nullptr) o.peer_mask[tid] = 0;
        prefetch_resident_row(pf_gu, pf_dn);
        return;
    }
    plan_barrier<T, FUSED>();

    // ---- forward-looking early truncation of the speculative rows (before the counters below exist: register pressure) ----
    __shared__ unsigned long long s_dropped;   // thread 0 only: leaders whose rows were all cut by the dead_from decision (pin released below)
    if (tid == 0 && T > 1) {
        s_live = live;
        s_dropped = 0ull;
        // The forward-looking truncation decision runs in this layer (never in the drafter layer, whose plan has no window).
        if (live > 1 && pa.dead_from != nullptr && pa.lambda > 0.0f && row_p != nullptr && pa.c_miss_us != nullptr &&
            layer != kPoolDraftLayer) {
            // The cut of cache/plan_cut.hpp: every row r >= 1 is charged for the misses it adds (it is the first row of the window that asked
            // for the expert): RAM-resident ones at the miss price, projected over the layers to come; file-only ones (SSD tier) at the read
            // price plus the miss price, this layer's exactly and the later layers' projected. Against that, what the rows >= d are expected to
            // give back (lambda x P(row kept) x token time). It runs before any miss of this plan is handled, so the rows it drops claim no
            // RAM slot, post no read and take no RAM expert's slot in the miss loop below: only rows that will be verified read from the file.
            int32_t* const cum = pa.dead_from + 1;    // WenCtl::cum_marg_misses follows WenCtl::dead_from ...
            int32_t* const cum_f = cum + kPoolMaxT;   // ... and WenCtl::cum_file_misses follows it
            const bool split = file_on;               // an SSD tier with experts in it: file-only misses are counted and priced on their own
            if (!split) {
#pragma unroll 1
                for (int r = 1; r < live; ++r) s_cmarg[r] = *reinterpret_cast<const volatile int32_t*>(cum + r);
            } else {
#pragma unroll 1
                for (int r = 1; r < live; ++r) {
                    s_cmarg[r] = *reinterpret_cast<const volatile int32_t*>(cum + r);
                    s_cfile[r] = *reinterpret_cast<const volatile int32_t*>(cum_f + r);
                    s_cnow[r] = 0;
                }
            }
            cut_count(N, split, s_lead, s_slot, s_peer, s_mask, s_file, s_cmarg, s_cfile, s_cnow);
#pragma unroll 1
            for (int r = 1; r < live; ++r) *reinterpret_cast<volatile int32_t*>(cum + r) = s_cmarg[r];
            if (split) {
#pragma unroll 1
                for (int r = 1; r < live; ++r) *reinterpret_cast<volatile int32_t*>(cum_f + r) = s_cfile[r];
            }
            const float miss_ms = *reinterpret_cast<const volatile float*>(pa.c_miss_us) * 1e-3f;
            const float file_ms = (split && pa.c_file_us != nullptr) ? *reinterpret_cast<const volatile float*>(pa.c_file_us) * 1e-3f : 0.0f;
            const int pick = cut_pick(live, layer, kPoolDraftLayer, split, s_cmarg, s_cfile, s_cnow, row_p, miss_ms, file_ms, pa.lambda,
                                      pa.t_tok_ms);
            if (pick < live) {
                *reinterpret_cast<volatile int32_t*>(pa.dead_from) = pick;
                s_dropped = cut_apply(N, pick, s_lead, s_mask);   // a leader without a row left: not a group, not logged, not counted
                s_live = pick;
            }
        }
    }
    // ---- misses: victims + tier bookkeeping (order dependent: one thread) ----
    int nI = 0, nm = 0, nu = 0, n0 = 0, np = 0, n_reads = 0;             // thread 0
    unsigned long long hits = 0, misses = 0, bytes = 0, bypass = 0;      // thread 0
    // Victim candidates (T > 1): warp 1 judges the first 32 of the scan list in parallel while thread 0 classifies the experts. The
    // judgement of one candidate cannot be changed by the installs of this plan (distinct slots, distinct gids; an installed expert is
    // pinned by the union, so it is never a candidate), so thread 0 only picks the next usable one: the same decisions as the
    // serial chain cand -> slot_gid -> pend / last per candidate, without its three dependent loads per miss.
    __shared__ uint32_t s_cok;
    __shared__ int s_cslot[32], s_cgid[32];
    __shared__ float s_cscore[32];
    if (T > 1 && warp == 1) judge_candidates(v, ps, lane, s_cslot, s_cgid, s_cscore, s_cok);
    if (tid == 0) {
        for (int p = 0; p < N; ++p) {
            if (T > 1 && s_lead[p] != p) continue;
            ++nu;
            if (s_slot[p] >= 0) { ++n0; hits += __popc(s_mask[p]); }
            else if (s_peer[p] >= 0) { ++np; hits += __popc(s_mask[p]); }   // served by the peer card: not a miss
            else order[nm++] = p;
        }
    }
    if (T > 1) plan_barrier<T, FUSED>();
    if (tid == 0) {
        // the pin of a dropped leader was set by the union and nothing will ever clear it (the commit clears only logged gids), so it
        // is released here, after warp 1 judged the victim candidates with the pins as they were (deterministic)
        for (unsigned long long dm = T > 1 ? s_dropped : 0ull; dm != 0ull; dm &= dm - 1ull) ps->pend[layer * 256 + s_eid[__ffsll(static_cast<long long>(dm)) - 1]] = 0;
        if (nm > 0) {
            PlanTier tier_;
            tier_.file_on = file_on; tier_.head0 = head0; tier_.nc0 = nc0; tier_.na0 = na0; tier_.rh0 = rh0; tier_.taken0 = taken0; tier_.taken1 = taken1;
            for (int k = 0; k < kMaxSlotClasses; ++k) { tier_.qh[k] = qh[k]; tier_.ql[k] = ql[k]; }
            plan_misses<uint32_t, false>(v, ps, layer, par, T, o, max_installs, admit, row_p, min_p, tier_, order, nm, s_eid, N, s_mask, s_inf,
                                         s_fslot, s_src, msc, T > 1, s_cslot, s_cgid, s_cscore, s_cok, nI, hits, misses, bytes, bypass,
                                         n_reads);
        }
        ps->par = par;
        atomicAdd(&v.stats[0], static_cast<unsigned long long>(T == 1 ? N : 8 * s_live));   // posted: no read on the critical path
        atomicAdd(&v.stats[1], hits);
        v.n_miss[0] = static_cast<int>(misses);
        *reinterpret_cast<int2*>(o.n_installs) = make_int2(nI, plan_file_pending(file_on, posted0, pub0, n_reads));
        if (v.fill_busy != nullptr) *reinterpret_cast<volatile int32_t*>(v.fill_busy) = nI > 0 ? 1 : 0;   // the write-back of the previous layer yields to this fill
        if (nm > 0) pooldev::activity_leave(v);   // every table change of this plan is stored
        // counts: phase 0 = resident before this plan, phase 1 = installed or in place
        s_n0 = n0;
        o.n_groups[0] = n0;
        o.n_groups[1] = nu - n0 - np;
        if (o.n_peer != nullptr) *o.n_peer = np;
        if (layer != kPoolDraftLayer) ps->log[layer].n = nu;
    }
    plan_barrier<T, FUSED>();

    // ---- groups (phase 0 at [0, n0), phase 1 at [n0, n0 + n1)) + commit log ----
    unsigned long long pf_gu = 0ull, pf_dn = 0ull;   // T == 1: a resident expert's blob pointers, shuffled for the prefetch
    if (tid < N && (T == 1 || s_lead[tid] == tid)) {
        int u = tid, r0 = 0, rp = 0;   // unique experts before this one: hits, peer-owned
        if (T == 1) {
            for (int j = 0; j < tid; ++j) {
                r0 += s_slot[j] >= 0 ? 1 : 0;
                rp += (s_slot[j] < 0 && s_peer[j] >= 0) ? 1 : 0;
            }
        } else {
            u = 0;
            for (int j = 0; j < tid; ++j) {
                if (s_lead[j] != j) continue;
                ++u;
                if (s_slot[j] >= 0) ++r0;
                else if (s_peer[j] >= 0) ++rp;
            }
        }
        const bool is_peer = s_slot[tid] < 0 && s_peer[tid] >= 0;
        const int phase = s_slot[tid] >= 0 ? 0 : 1;
        const int idx = phase == 0 ? r0 : s_n0 + (u - r0 - rp);
        const int eid = s_eid[tid];
        const int gid = layer * 256 + eid;
        const MoeExpertInfo inf = s_inf[tid];
        const int fslot = s_fslot[tid];
        const uint8_t* base = is_peer ? nullptr : (fslot >= 0 ? pooldev::slot_ptr(v, fslot) : s_src[tid]);
        ExpertGroup g;
        g.gu = base + inf.gu_off;
        g.dn = base + inf.dn_off;
        g.row_mask = static_cast<uint8_t>(s_mask[tid]);
        g.phase = static_cast<uint8_t>(phase);
        g.codec = o.codec;   // ExpertCodec (host-configured)
        g.tile = 0;
#pragma unroll
        for (int t = 0; t < kPoolMaxT; ++t) g.slot_k[t] = 0;
        if (T == 1) {
            g.slot_k[0] = static_cast<uint8_t>(tid);
        } else {
            const int lv = s_live;
            for (int j = 0; j < N; ++j) {   // (constant bound: slot_k stays in registers)
                if (s_eid[j] == eid && (j >> 3) < lv) g.slot_k[j >> 3] = static_cast<uint8_t>(j & 7);
            }
        }
        if (is_peer) {
            // the peer card computes it: listed for the ring, not for the expert kernels of this card
            peer::PeerGroupDesc pd;
            pd.slot = s_peer[tid];
            pd.row_mask = s_mask[tid];
            for (int t = 0; t < kPoolMaxT; ++t) pd.slot_k[t] = g.slot_k[t];
            if (o.peer_groups != nullptr) o.peer_groups[rp] = pd;
            for (int t = 0; t < T; ++t)
                if ((s_mask[tid] >> t) & 1u) atomicOr(&s_pm[t], 1u << g.slot_k[t]);
        } else {
            o.groups[idx] = g;
        }
        if (layer != kPoolDraftLayer) {
            ps->log[layer].gid[u] = gid;
            ps->log[layer].mask[u] = s_mask[tid];
            ps->log[layer].miss[u] = (phase == 1 && !is_peer) ? 1 : 0;   // a miss (installed or in place)
        } else {   // drafter: touch now (the reference resolve semantics for a non-first layer), no window pin
            const int w = v.window[0];
            const float age = static_cast<float>(w - v.last[gid]);
            const float more = static_cast<float>(__popc(s_mask[tid]) - 1);
            v.fast[gid] = v.fast[gid] * exp2f(-age * v.f_ifh) + 1.0f + more;
            v.slow[gid] = v.slow[gid] * exp2f(-age * v.f_ish) + 1.0f + more;
            v.last[gid] = w;
            ps->pend[gid] = 0;
        }
        if (phase == 0) {
            if (T == 1) {
                pf_gu = reinterpret_cast<unsigned long long>(g.gu);
                pf_dn = reinterpret_cast<unsigned long long>(g.dn);
            } else {
                s_pgu[idx] = g.gu;
                s_pdn[idx] = g.dn;
            }
        }
    }
    // L2 prefetch of the offset tables of the resident experts (the expert kernels index them at random)
    if (T == 1) {
        __syncwarp();
        if (tid < kPoolMaxT && o.peer_mask != nullptr) o.peer_mask[tid] = static_cast<uint8_t>(s_pm[tid]);
        prefetch_resident_row(pf_gu, pf_dn);
        return;
    }
    plan_barrier<T, FUSED>();
    if (tid < kPoolMaxT && o.peer_mask != nullptr) o.peer_mask[tid] = static_cast<uint8_t>(s_pm[tid]);
    // the prefetches, one flat parallel loop over (expert, line): 66 gate/up lines + 34 down lines per resident expert
    const int n_pf_lines = s_n0 * 100;
    for (int i = tid; i < n_pf_lines; i += 32 * T) {
        const int e = i / 100;
        const int j = i - e * 100;
        if (j < 66) asm volatile("prefetch.global.L2 [%0];" ::"l"(s_pgu[e] + j * 128));
        else asm volatile("prefetch.global.L2 [%0];" ::"l"(s_pdn[e] + (j - 66) * 128));
    }
}

// ---- the wide plan --------------------------------------------------------------------------------------------------------------
// Bytes b of a row mask (the rows of 8-row tile b): bit 8b of the result is set when tile b has a row.
__device__ __forceinline__ unsigned long long tile_bits(unsigned long long rm) {
    unsigned long long t = rm | (rm >> 4);
    t |= t >> 2;
    t |= t >> 1;
    return t & 0x0101010101010101ull;
}
__device__ __forceinline__ int tile_count(unsigned long long rm) { return __popcll(static_cast<long long>(tile_bits(rm))); }
// Tiles of rm below tile b (0 <= b < 8): the rank of tile b's group among the expert's groups.
__device__ __forceinline__ int tile_rank(unsigned long long rm, int b) {
    return __popcll(static_cast<long long>(tile_bits(rm) & ((1ull << (8 * b)) - 1ull)));
}

// The planner of one layer for a window of T = 9..TB rows (TB = 32: 256 entries, one a thread; TB = 64: 512 entries, two a thread),
// executed by all 256 threads of one block (FUSED: the last block of the router kernel). The decisions are the narrow plan's (P1-P6, the
// same miss loop: plan_misses), on per-EXPERT tables instead of the leader scan over the entries (an expert's
// first entry and its rows, the leader order by a scan over the entries in order):
//   router top-8 a warp per row, in a row loop; union = atomicMin of the first live entry and atomicOr of the 64-bit row mask of every
//   expert; one thread an expert for the tier lookups and the pins; an exclusive block scan over the entries orders the leaders (U in the
//   order of the experts' first entries, as the narrow plan) and counts the groups of each phase; thread 0 runs only the misses.
// Groups: one per (expert, 8-row tile) with rows, consecutive for an expert (tiles ascending), phase 0 at [0, n0g) in leader order and
// phase 1 at [n0g, n0g + n1g): a window of <= 8 rows would get exactly the narrow plan's list. The rows past the live word
// (PlanArgs::live_rows, null = every row) are routed (top_w / top_ids) but not planned. No speculative-row cut (a batch window keeps
// every row: dead_from and row_p are not read), no peer card (the window side keeps 8 rows with one): peer_mask cleared, n_peer = 0.
template <int TB, bool FUSED>
__device__ __forceinline__ void plan_body_wide(const DeviceCacheView& v, int layer, const float* __restrict__ logits, const ExpertGroups& o,
                                               int T, int max_installs, int admit, PlanArgs pa) {
    static_assert(TB == 32 || TB == 64, "wide plan buckets: 32 or 64 rows");
    constexpr int kThreads = 256;
    constexpr int kWarps = kThreads / 32;
    constexpr int NB = 8 * TB;           // entries of the bucket
    constexpr int EPT = NB / kThreads;   // consecutive entries a thread (the scan runs in the entries' order)
    constexpr int NE = 256;              // experts of a layer: one thread an expert
    static_assert(NE == kThreads, "one thread an expert");
    const int N = 8 * T;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ int s_eid[NB];                        // entry -> expert (-1: a row outside the live word)
    __shared__ int s_first[NE];                      // expert -> its first live entry (NB: routed by no live row)
    __shared__ unsigned long long s_rows[NE];        // expert -> the live rows that selected it
    __shared__ int s_slot[NE], s_fslot[NE];          // VRAM slot before the plan / the slot the groups read (an install's victim)
    __shared__ const uint8_t* s_src[NE];             // in-place misses: where the blob is read from
    __shared__ MoeExpertInfo s_inf[NE];
    __shared__ int s_u[NE], s_g[NE], s_r[NE];        // rank in U (leader order), first group, rank among the resident ones
    __shared__ int s_ids[NE];                        // U in leader order
    __shared__ int order[NE];                        // thread 0: the misses in leader order
    __shared__ float msc[NE];                        // thread 0: their scores (admission)
    __shared__ __align__(16) uint8_t s_gslot[NB * 8];   // slot_k of every group (at most one group an entry)
    __shared__ const uint8_t* s_pgu[NE];
    __shared__ const uint8_t* s_pdn[NE];
    __shared__ unsigned int s_wsum[2][kWarps];
    __shared__ int s_hits;
    __shared__ uint32_t s_cok;
    __shared__ int s_cslot[32], s_cgid[32];
    __shared__ float s_cscore[32];
    PoolState* const ps = pool_state_of(v);
    const int par = ps->par ^ 1;   // every thread reads it before the first barrier; thread 0 stores it after
    PlanTier tier;
    if (tid == 0) plan_tier_load(v, ps, tier);   // volatile: issued here, behind the router math, waited for only on a miss
    const unsigned long long all = T >= 64 ? ~0ull : ((1ull << T) - 1ull);
    const unsigned long long live =
        pa.live_rows != nullptr ? (*reinterpret_cast<const volatile unsigned long long*>(pa.live_rows) & all) : all;
    if (tid < 8) o.installs[tid] = MoeSel{};
    s_first[tid] = NB;
    s_rows[tid] = 0ull;
    if (tid == 0) s_hits = 0;
#pragma unroll
    for (int j = 0; j < EPT; ++j) reinterpret_cast<uint2*>(s_gslot)[tid * EPT + j] = make_uint2(0u, 0u);

    // ---- router top-8 (P1): a warp per row ----
    for (int r = warp; r < T; r += kWarps) {
        const int e = pooldev::router_top8_warp<FUSED>(logits + static_cast<size_t>(r) * 256, o.top_w + r * 8);
        if (lane < 8) {
            s_eid[r * 8 + lane] = ((live >> r) & 1ull) ? e : -1;
            o.top_ids[r * 8 + lane] = e;
        }
    }
    __syncthreads();

    // ---- union U: every expert's first live entry and its live rows ----
#pragma unroll
    for (int j = 0; j < EPT; ++j) {
        const int p = tid * EPT + j;
        const int e = p < N ? s_eid[p] : -1;
        if (e >= 0) {
            atomicMin(&s_first[e], p);
            atomicOr(&s_rows[e], 1ull << (p >> 3));
        }
    }
    // (this plan's ring list is cleared here, not before the router: it waits for the PoolState::par load)
    if (tid < 8) {
        v.pend_gid[par * 8 + tid] = -1;
        v.pend_ring[par * 8 + tid] = 0;
        v.pend_slot[par * 8 + tid] = -1;
    }
    __syncthreads();

    // ---- per expert (thread e): the tier lookups of every member of U, its pin (P2) ----
    const int e_me = tid;
    const unsigned long long rows_me = s_rows[e_me];
    if (rows_me != 0ull) {
        const int gid = layer * 256 + e_me;
        const int slot = v.e2s[gid];
        s_slot[e_me] = slot;
        s_fslot[e_me] = slot;
        s_inf[e_me] = v.info[gid];
        ps->pend[gid] = __popcll(static_cast<long long>(rows_me));   // pins every member of U, resident or not
        if (slot >= 0) atomicAdd(&s_hits, __popcll(static_cast<long long>(rows_me)));
    }
    __syncthreads();
    if (warp == 1) judge_candidates(v, ps, lane, s_cslot, s_cgid, s_cscore, s_cok);   // with the pins as they are now

    // ---- the leader order: an exclusive scan over the entries (a leader = the first live entry of its expert) ----
    // word a = leaders (bits 0..15) | resident groups (16..31); word b = missed groups (0..15) | misses (16..31): every count <= 512
    unsigned int ea[EPT], eb[EPT];
    unsigned int sa = 0u, sb = 0u;
#pragma unroll
    for (int j = 0; j < EPT; ++j) {
        const int p = tid * EPT + j;
        ea[j] = 0u;
        eb[j] = 0u;
        const int x = p < N ? s_eid[p] : -1;
        if (x >= 0 && s_first[x] == p) {
            const unsigned int nt = static_cast<unsigned int>(tile_count(s_rows[x]));
            if (s_slot[x] >= 0) {
                ea[j] = 1u | (nt << 16);
            } else {
                ea[j] = 1u;
                eb[j] = nt | (1u << 16);
            }
        }
        sa += ea[j];
        sb += eb[j];
    }
    unsigned int ia = sa, ib = sb;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const unsigned int ua = __shfl_up_sync(0xFFFFFFFFu, ia, d);
        const unsigned int ub = __shfl_up_sync(0xFFFFFFFFu, ib, d);
        if (lane >= d) {
            ia += ua;
            ib += ub;
        }
    }
    if (lane == 31) {
        s_wsum[0][warp] = ia;
        s_wsum[1][warp] = ib;
    }
    __syncthreads();
    unsigned int wa = 0u, wb = 0u, ta = 0u, tb = 0u;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        const unsigned int xa = s_wsum[0][w], xb = s_wsum[1][w];
        if (w < warp) {
            wa += xa;
            wb += xb;
        }
        ta += xa;
        tb += xb;
    }
    const int nu = static_cast<int>(ta & 0xFFFFu), n0g = static_cast<int>(ta >> 16);
    const int n1g = static_cast<int>(tb & 0xFFFFu), nm = static_cast<int>(tb >> 16);
    {
        unsigned int xa = wa + ia - sa, xb = wb + ib - sb;   // exclusive prefix at this thread's first entry
#pragma unroll
        for (int j = 0; j < EPT; ++j) {
            if (ea[j] != 0u) {
                const int x = s_eid[tid * EPT + j];
                const int u = static_cast<int>(xa & 0xFFFFu), mrank = static_cast<int>(xb >> 16);
                s_u[x] = u;
                s_ids[u] = x;
                if (eb[j] == 0u) {   // resident: its groups in phase 0
                    s_g[x] = static_cast<int>(xa >> 16);
                    s_r[x] = u - mrank;
                } else {             // a miss: phase 1, after every phase-0 group
                    s_g[x] = n0g + static_cast<int>(xb & 0xFFFFu);
                    order[mrank] = x;
                }
            }
            xa += ea[j];
            xb += eb[j];
        }
    }
    __syncthreads();

    // ---- misses: victims + tier bookkeeping (order dependent: one thread, the narrow plan's code) ----
    if (tid == 0) {
        unsigned long long hits = 0ull, misses = 0ull, bytes = 0ull, bypass = 0ull;
        int nI = 0, n_reads = 0;
        if (nm > 0)
            plan_misses<unsigned long long, true>(v, ps, layer, par, T, o, max_installs, admit, nullptr, 0.0f, tier, order, nm, s_eid, N, s_rows,
                                                  s_inf, s_fslot, s_src, msc, true, s_cslot, s_cgid, s_cscore, s_cok, nI, hits, misses, bytes,
                                                  bypass, n_reads);
        hits += static_cast<unsigned long long>(s_hits);
        ps->par = par;
        atomicAdd(&v.stats[0], 8ull * static_cast<unsigned long long>(__popcll(static_cast<long long>(live))));   // posted: no read on the critical path
        atomicAdd(&v.stats[1], hits);
        v.n_miss[0] = static_cast<int>(misses);
        *reinterpret_cast<int2*>(o.n_installs) = make_int2(nI, plan_file_pending(tier.file_on, tier.posted0, tier.pub0, n_reads));
        if (v.fill_busy != nullptr) *reinterpret_cast<volatile int32_t*>(v.fill_busy) = nI > 0 ? 1 : 0;   // the write-back of the previous layer yields to this fill
        if (nm > 0) pooldev::activity_leave(v);   // every table change of this plan is stored
        o.n_groups[0] = n0g;
        o.n_groups[1] = n1g;
        if (o.n_peer != nullptr) *o.n_peer = 0;
        if (layer != kPoolDraftLayer) ps->log[layer].n = nu;
    }
    // every live entry puts its slot into its group (the group of its expert's tile)
#pragma unroll
    for (int j = 0; j < EPT; ++j) {
        const int p = tid * EPT + j;
        const int x = p < N ? s_eid[p] : -1;
        if (x >= 0) {
            const int b = p >> 6;   // tile of row p >> 3
            s_gslot[(s_g[x] + tile_rank(s_rows[x], b)) * 8 + ((p >> 3) & 7)] = static_cast<uint8_t>(p & 7);
        }
    }
    if (tid < T && o.peer_mask != nullptr) o.peer_mask[tid] = 0;
    __syncthreads();

    // ---- groups (one per expert and tile) + commit log ----
    if (rows_me != 0ull) {
        const int gid = layer * 256 + e_me;
        const int phase = s_slot[e_me] >= 0 ? 0 : 1;
        const MoeExpertInfo inf = s_inf[e_me];
        const int fslot = s_fslot[e_me];
        const uint8_t* base = fslot >= 0 ? pooldev::slot_ptr(v, fslot) : s_src[e_me];
        ExpertGroup g;
        g.gu = base + inf.gu_off;
        g.dn = base + inf.dn_off;
        g.phase = static_cast<uint8_t>(phase);
        g.codec = o.codec;   // ExpertCodec (host-configured)
        int gi = s_g[e_me];
#pragma unroll 1
        for (int b = 0; b < TB / 8; ++b) {
            const uint32_t tm = static_cast<uint32_t>((rows_me >> (8 * b)) & 0xFFull);
            if (tm == 0u) continue;
            g.row_mask = static_cast<uint8_t>(tm);
            g.tile = static_cast<uint8_t>(b);
#pragma unroll
            for (int t = 0; t < kPoolMaxT; ++t) g.slot_k[t] = s_gslot[gi * 8 + t];
            o.groups[gi] = g;
            ++gi;
        }
        if (layer != kPoolDraftLayer) {
            const int u = s_u[e_me];
            ps->log[layer].gid[u] = gid;
            ps->log[layer].mask[u] = rows_me;
            ps->log[layer].miss[u] = static_cast<uint8_t>(phase);   // a miss (installed or in place)
        }
        if (phase == 0) {
            s_pgu[s_r[e_me]] = g.gu;
            s_pdn[s_r[e_me]] = g.dn;
        }
    }
    __syncthreads();
    // L2 prefetch of the offset tables of the resident experts (the expert kernels index them at random): one flat loop over
    // (expert, line), 66 gate/up lines + 34 down lines per resident expert
    const int n_pf_lines = (nu - nm) * 100;
    for (int i = tid; i < n_pf_lines; i += kThreads) {
        const int q = i / 100;
        const int j = i - q * 100;
        if (j < 66) asm volatile("prefetch.global.L2 [%0];" ::"l"(s_pgu[q] + j * 128));
        else asm volatile("prefetch.global.L2 [%0];" ::"l"(s_pdn[q] + (j - 66) * 128));
    }
}

}  // namespace planbody
}  // namespace bfuzed
