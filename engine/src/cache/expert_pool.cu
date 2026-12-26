// ONE expert-residency planner for every window size (cache/expert_pool.hpp, invariants P1-P6).
//
// plan_window_kernel<T>: one block of 32*T threads, one launch per layer (T <= 8; a wider window: plan_window_wide_kernel, 256 threads).
//   warp t       router top-8 of row t (the reference top-8 code, P1)
//   thread p<8T  union of the selections (leader = first appearance), pins every member of U (pend)
//   thread 0     sequential: victims for the misses from the candidate list, tier bookkeeping (the reference moe_install)
//   thread p<8T  emits the ExpertGroups / install descriptors / commit log
// The pend_gid / pend_ring lists alternate per PLAN (PoolState::par), not per layer index, so "the other list" is always the
// immediately preceding plan, also when drafter plans (layer 40) sit between two verify windows. The host-side
// layer_parity of launch_fill / launch_writeback only has to alternate between consecutive plans of one graph.
// The drafter layer (40) is a normal planner layer except that its use statistics are applied in the plan itself: draft
// work is never speculative, and it may run several times per window and concurrently with the commit of the LM layers.
// Victim rule (P2/P3/P4): the victim slot's expert has pend == 0 (selected by no row of no layer of the uncommitted window)
// and has not been used since the candidate scan. So no member of U, nothing installed for this or an earlier layer of the
// window (fills, write-back ring) and nothing used since the scan can be taken.
#include "cache/expert_pool.hpp"
#include "cache/pool_state.hpp"
#include "cache/expert_device.cuh"

#include <cstdio>
#include <cstdlib>
#include <string>

#include "cache/plan_body.cuh"

namespace bfuzed {
namespace {
using pooldev::fkey32;
using pooldev::fkey32_inv;

template <int T>
__global__ void __maxnreg__(96) plan_window_kernel(DeviceCacheView v, int layer, const float* __restrict__ logits,
                                                             ExpertGroups o, int max_installs, int admit, PlanArgs pa) {
    planbody::plan_body<T, false>(v, layer, logits, o, max_installs, admit, pa);
}

// A window of 9..TB rows (cache/plan_body.cuh plan_body_wide): one block of 256 threads.
template <int TB>
__global__ void __launch_bounds__(256) plan_window_wide_kernel(DeviceCacheView v, int layer, const float* __restrict__ logits, ExpertGroups o,
                                                               int T, int max_installs, int admit, PlanArgs pa) {
    planbody::plan_body_wide<TB, false>(v, layer, logits, o, T, max_installs, admit, pa);
}

// ---- candidate scan: the lowest keys among the evictable slots, ascending. Exact selection by an 8-bit radix walk over the
// 48-bit key (fkey32(score + write-back penalty) << 16 | slot). Side stream, off the critical path.
// Size classes: the list keeps the kPoolList / K lowest keys of EACH class (one radix walk per class, run side by side), so a miss of
// any class always finds slots of a class that holds it; with one class it is the plain lowest-64 list. ----
constexpr int kScanThreads = 256;

template <int MAXJ>
__global__ void __launch_bounds__(kScanThreads) pool_scan_kernel(DeviceCacheView v, int only_if_low) {
    __shared__ int s_hist[kMaxSlotClasses][256];
    __shared__ int s_go, s_na, s_nsel;
    __shared__ int s_cnt[kMaxSlotClasses], s_digit[kMaxSlotClasses], s_below[kMaxSlotClasses], s_rank[kMaxSlotClasses], s_want[kMaxSlotClasses];
    __shared__ unsigned long long s_thr[kMaxSlotClasses];
    __shared__ unsigned long long s_sel[kPoolList];
    const int tid = threadIdx.x;
    const int K = v.cls.n;
    PoolState* const ps = pool_state_of(v);
    if (tid == 0) {
        int go = 1;
        if (only_if_low) {
            const int nc = ps->n_cand;
            const unsigned long long live0 = nc >= 64 ? ~0ull : (nc > 0 ? ((1ull << nc) - 1ull) : 0ull);
            const unsigned long long live1 = nc >= 128 ? ~0ull : (nc > 64 ? ((1ull << (nc - 64)) - 1ull) : 0ull);
            const unsigned long long tk0 = ps->taken[0];
            const unsigned long long tk1 = ps->taken[1];
            const int n_taken = __popcll(tk0 & live0) + __popcll(tk1 & live1);
            go = (nc - n_taken) < kPoolListLow ? 1 : 0;   // one class: taken is the prefix [0, head), so this is n_cand - head
            if (!go && K > 1) {
                int rem[kMaxSlotClasses] = {};
                for (int i = 0; i < nc; ++i) {
                    const unsigned long long tk = (i < 64) ? tk0 : tk1;
                    if (!((tk >> (i & 63)) & 1ull)) ++rem[ps->cand[i].cls];
                }
                for (int k = 0; k < K; ++k)
                    if (rem[k] < (ps->cls_n[k] < kPoolListLowClass ? ps->cls_n[k] : kPoolListLowClass)) go = 1;
            }
        }
        s_go = go;
        s_na = ps->n_active;
        s_nsel = 0;
    }
    if (tid < kMaxSlotClasses) {
        s_cnt[tid] = 0;
        s_thr[tid] = 0;
    }
    __syncthreads();
    if (!s_go) return;
    const int na = s_na;
    const int w = v.window[0] + 1;
    constexpr unsigned long long kNone = ~0ull;
    unsigned long long key[MAXJ];
    int kc[MAXJ];
    int valid = 0;
#pragma unroll
    for (int j = 0; j < MAXJ; ++j) {
        const int s = tid + j * kScanThreads;
        key[j] = kNone;
        kc[j] = 0;
        if (s >= na) continue;
        const int g = v.slot_gid[s];
        float sc = -1.0f;   // empty slot
        if (g >= 0) {
            if (ps->pend[g] != 0) continue;
            sc = pooldev::pool_score(v, g, w, 0);
            if (v.home[g] < 0) sc += v.v3_pen;   // clean victims (stale-valid RAM copy) preferred
        }
        key[j] = (static_cast<unsigned long long>(fkey32(sc)) << 16) | static_cast<unsigned>(s);
        if (K > 1) {
            kc[j] = class_of_index(v.cls, s);
            atomicAdd(&s_cnt[kc[j]], 1);
        } else {
            ++valid;
        }
    }
    if (K == 1 && valid) atomicAdd(&s_cnt[0], valid);
    __syncthreads();
    if (tid == 0) {
        if (K == 1) {
            const int want = s_cnt[0] < kPoolListSingle ? s_cnt[0] : kPoolListSingle;
            s_want[0] = want;
            s_rank[0] = want;
        } else {
            int rem_budget = kPoolList;
            int active = 0;
            for (int k = 0; k < K; ++k) { s_want[k] = 0; if (s_cnt[k] > 0) ++active; }
            while (rem_budget > 0 && active > 0) {
                const int share = rem_budget / active;
                int extra = rem_budget - share * active;
                int next_active = 0;
                int gave = 0;
                for (int k = 0; k < K; ++k) {
                    const int room = s_cnt[k] - s_want[k];
                    if (room <= 0) continue;
                    int add = share + (extra > 0 ? 1 : 0);
                    if (extra > 0) --extra;
                    if (add > room) add = room;
                    s_want[k] += add;
                    gave += add;
                    if (s_cnt[k] > s_want[k]) ++next_active;
                }
                if (gave == 0) break;
                rem_budget -= gave;
                active = next_active;
            }
            for (int k = 0; k < K; ++k) s_rank[k] = s_want[k];
        }
    }
    __syncthreads();
    for (int d = 5; d >= 0; --d) {
        const int shift = d * 8;
        for (int i = tid; i < K * 256; i += kScanThreads) s_hist[i >> 8][i & 255] = 0;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < MAXJ; ++j) {
            if (key[j] != kNone && s_want[kc[j]] > 0 && (key[j] >> (shift + 8)) == (s_thr[kc[j]] >> (shift + 8)))
                atomicAdd(&s_hist[kc[j]][(key[j] >> shift) & 255], 1);
        }
        __syncthreads();
        {   // one warp per class, side by side: the first bin whose cumulative count reaches the rank (8 bins per lane + a warp scan)
            const int wp = tid >> 5, lane = tid & 31;
            if (wp < K && s_want[wp] > 0) {
                int hv[8];
                int t = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) { hv[i] = s_hist[wp][lane * 8 + i]; t += hv[i]; }
                int incl = t;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int n = __shfl_up_sync(0xFFFFFFFFu, incl, o);
                    if (lane >= o) incl += n;
                }
                const int excl = incl - t, rank = s_rank[wp];
                if (excl < rank && rank <= incl) {   // exactly one lane holds the bin
                    int acc = excl;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (acc + hv[i] >= rank) { s_digit[wp] = lane * 8 + i; s_below[wp] = acc; break; }
                        acc += hv[i];
                    }
                }
            }
        }
        __syncthreads();
        if (tid < K && s_want[tid] > 0) {
            s_thr[tid] |= static_cast<unsigned long long>(s_digit[tid]) << shift;
            s_rank[tid] -= s_below[tid];
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < MAXJ; ++j) {
        if (key[j] != kNone && s_want[kc[j]] > 0 && key[j] <= s_thr[kc[j]]) s_sel[atomicAdd(&s_nsel, 1)] = key[j];
    }
    __syncthreads();
    const int n = s_nsel;   // == the sum of the wanted counts (keys are unique)
    if (tid < n) {
        const unsigned long long k = s_sel[tid];
        int r = 0;
        for (int j = 0; j < n; ++j) r += (s_sel[j] < k) ? 1 : 0;
        PoolCand c;
        c.slot = static_cast<int>(k & 0xFFFFu);
        c.gid = v.slot_gid[c.slot];
        c.last = c.gid >= 0 ? v.last[c.gid] : 0;
        c.score = fkey32_inv(static_cast<uint32_t>(k >> 16));
        c.cls = K > 1 ? class_of_index(v.cls, c.slot) : 0;
        ps->cand[r] = c;
    }
    __syncthreads();
    if (tid == 0) {
        ps->head = 0;
        ps->taken[0] = 0ull;
        ps->taken[1] = 0ull;
        ps->n_cand = n;
        ps->n_scans += 1;
        for (int k = 0; k < K; ++k) ps->cls_n[k] = s_want[k];
    }
}

// ---- commit: expert use statistics of rows < n_keep (P5), same update as the reference resolve at step window + t + 1 ----
__global__ void __launch_bounds__(256) pool_commit_kernel(DeviceCacheView v, const int32_t* __restrict__ d_n_keep) {
    PoolState* const ps = pool_state_of(v);
    const int tid = threadIdx.x;
    const int nk = d_n_keep[0];
    const unsigned long long keep = nk >= 64 ? ~0ull : ((1ull << nk) - 1ull);
    const int w0 = v.window[0];
    // a warp a layer at a time, a lane an expert of its union (the entries are distinct experts: no two lanes touch one gid)
    for (int L = tid >> 5; L < kPoolDraftLayer; L += 8) {
        const int n = ps->log[L].n;
        for (int u = tid & 31; u < n; u += 32) {
            const int gid = ps->log[L].gid[u];
            const unsigned long long lm = ps->log[L].mask[u];
            unsigned long long m = lm & keep;
            ps->pend[gid] = 0;
            if (ps->log[L].miss[u]) {   // diagnostics: misses of the committed windows, and those only rejected rows asked for
                atomicAdd(&v.stats[11], 1ull);
                if (!m) atomicAdd(&v.stats[12], 1ull);
            }
            if (!m) continue;
            float f = v.fast[gid], s = v.slow[gid];
            int last = v.last[gid];
            while (m) {
                const int w = w0 + (__ffsll(static_cast<long long>(m)) - 1) + 1;
                m &= m - 1ull;
                const float age = static_cast<float>(w - last);
                f = f * exp2f(-age * v.f_ifh) + 1.0f;
                s = s * exp2f(-age * v.f_ish) + 1.0f;
                last = w;
            }
            v.fast[gid] = f;
            v.slow[gid] = s;
            v.last[gid] = last;
        }
    }
    __syncthreads();
    if (tid == 0) v.window[0] = w0 + nk;
    if (tid < kPoolDraftLayer) ps->log[tid].n = 0;
}

__global__ void pool_set_active_kernel(DeviceCacheView v, int n_active) { pool_state_of(v)->n_active = n_active; }

void launch_scan(const DeviceCacheView& v, int only_if_low, cudaStream_t s) {
    if (v.num_slots <= kScanThreads * 24) pool_scan_kernel<24><<<1, kScanThreads, 0, s>>>(v, only_if_low);
    else pool_scan_kernel<48><<<1, kScanThreads, 0, s>>>(v, only_if_low);
}

// ---- fill / write-back kernels ----
// Copies miss experts host(alias) -> VRAM slot (+ victim write-back in exclusive mode). Grid: (blocks_per_expert, 8), block 256.
// Exclusive mode: the victim of a miss goes VRAM slot -> scratch ring entry interleaved with the PCIe read per 16 B unit (the
// write-back to the spare RAM slot is moe_wb_kernel's job, off this critical path); the write-back descriptor is published in
// wbsel[par]. Race freedom: unit e of the victim slot is read and unit e of the new expert written by the same thread (same
// lo / stride), loads before stores.
__device__ __forceinline__ void fill_range(const uint4* __restrict__ src, uint4* __restrict__ dst, const uint4* __restrict__ vsrc,
                                           uint4* __restrict__ vdst, uint32_t lo, uint32_t hn, uint32_t hv) {
    const uint32_t hi = hn > hv ? hn : hv;
    const uint32_t G = gridDim.x * blockDim.x;
    uint32_t i = lo + blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < hi; i += 4u * G) {
        uint4 a[4], b[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t j = i + static_cast<uint32_t>(k) * G;
            if (j < hv) a[k] = __ldcg(vsrc + j);
            if (j < hn) b[k] = __ldcg(src + j);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t j = i + static_cast<uint32_t>(k) * G;
            if (j < hv) vdst[j] = a[k];
            if (j < hn) dst[j] = b[k];
        }
    }
}

// ---- right-sized fill ----------------------------------------------------------------------------
// Grid (blocks, 1) instead of (64, 8): the PCIe link saturates with ~64-100 KB of loads in flight (6 blocks x 16 KB); more blocks only
// hold SMs and slow the neighbours. The block loops over the installs sel[0 .. *n_inst) (count written by the planner), so a layer without a miss costs a few
// blocks that return at once. The victim -> ring copy stays interleaved per 16 B unit of the same unit range (fill_range).
__device__ __forceinline__ unsigned long long file_timer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}
constexpr unsigned long long kFileWaitNs = 30000000000ull;   // no read completing for this long is a failure (a drive that stopped), not a slow drive: every completion restarts the clock

// SSD tier: waits until the host has finished every read the planner posted, then publishes the holders of those slots (the RAM scrub
// reads holder, so it only sees a slot once its bytes are complete). The wait never ends while reads keep completing (a busy drive, a machine under
// memory pressure, a long queue of reads behind the prefill's); it fails, with the status word saying so and the window going on, only when the host
// completed nothing for kFileWaitNs (ssd_wait_stalled).
__device__ __forceinline__ void wait_for_file_reads(const DeviceCacheView& v) {
    if (threadIdx.x == 0) {
        const uint32_t target = *reinterpret_cast<volatile const uint32_t*>(v.req_posted);   // device memory: nothing crosses PCIe when no read is pending
        if (static_cast<int>(target - *reinterpret_cast<volatile const uint32_t*>(v.req_pub)) > 0) {
            SsdWait wait;
            ssd_wait_start(wait, *reinterpret_cast<volatile const uint32_t*>(v.req_done), file_timer());
            bool done = true;
            while (static_cast<int>(target - *reinterpret_cast<volatile const uint32_t*>(v.req_done)) > 0) {
                __nanosleep(256);
                if (ssd_wait_stalled(wait, *reinterpret_cast<volatile const uint32_t*>(v.req_done), file_timer(), kFileWaitNs)) { *reinterpret_cast<volatile int32_t*>(v.file_status) |= 4; done = false; break; }   // bit 2: the stall, never a missing slot (bit 0)
            }
            if (blockIdx.x == 0 && done) {
                uint32_t pub = *reinterpret_cast<volatile uint32_t*>(v.req_pub);
                __threadfence_system();
                for (; static_cast<int>(target - pub) > 0; ++pub) {
                    const FileReq r = v.req_ring[pub & (kFileRing - 1)];
                    v.holder[r.slot] = r.gid;
                }
                *reinterpret_cast<volatile uint32_t*>(v.req_pub) = pub;
            }
        }
    }
    __syncthreads();
}

__global__ void __launch_bounds__(256) moe_fill_flat_kernel(DeviceCacheView v, const MoeSel* __restrict__ sel, const int32_t* __restrict__ n_inst,
                                                            int par) {
    // The plan's word (cache/plan_body.cuh plan_file_pending): [0] its installs, [1] a model-file read is pending. Only then does the fill look at
    // the SSD tier's counters, so a fill with nothing to wait for reads no tier word (every thread of the block reads the same word).
    const int2 w = *reinterpret_cast<const int2*>(n_inst);
    if (w.y != 0) wait_for_file_reads(v);
    const int n = w.x;
    if (n > 0) {   // the copies below write VRAM slots: the scrub's seqlock is odd (before any thread of any block writes) until the last block is done
        if (threadIdx.x == 0) pooldev::activity_enter(v);
        __syncthreads();
    }
    if (blockIdx.x == 0 && threadIdx.x < 8) {   // write-back descriptors of this layer parity (zero for an unused entry)
        MoeSel w{};
        if (static_cast<int>(threadIdx.x) < n) {
            const MoeSel s = sel[threadIdx.x];
            if (s.src != nullptr && s.vbytes != 0u) {
                w.src = v.scratch + static_cast<size_t>(s.ring) * v.stride;
                w.vdst = s.vdst;
                w.vbytes = s.vbytes;
            }
        }
        v.wbsel[par * 8 + threadIdx.x] = w;
    }
    for (int e = 0; e < n; ++e) {
        const MoeSel s = sel[e];
        if (s.src == nullptr) continue;
        uint8_t* scr = v.scratch + static_cast<size_t>(s.ring) * v.stride;
        fill_range(reinterpret_cast<const uint4*>(s.src), reinterpret_cast<uint4*>(s.dst), reinterpret_cast<const uint4*>(s.dst),
                   reinterpret_cast<uint4*>(scr), 0u, s.bytes >> 4, s.vbytes != 0u ? (s.vbytes >> 4) : 0u);
    }
    // The last block to finish releases the write-back gate (the plan raised it when it decided to install)
    if (v.fill_busy != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            if (atomicAdd(v.fill_busy + 1, 1) == static_cast<int>(gridDim.x) - 1) {
                *reinterpret_cast<volatile int32_t*>(v.fill_busy + 1) = 0;
                *reinterpret_cast<volatile int32_t*>(v.fill_busy) = 0;
                pooldev::activity_leave(v);   // every install is copied: the scrub may trust the VRAM slots again
            }
        }
    }
}

// Scratch ring entry -> spare RAM slot (PCIe writes) for the victims published by the fill of the same layer parity.
// Own stream; the fill of layer L+2 (which reuses ring entries / this parity's descriptors) waits for it. Grid: (32, 8).
__global__ void __launch_bounds__(256) moe_wb_kernel(const MoeSel* __restrict__ wb, const int32_t* __restrict__ busy,
                                                     unsigned long long* __restrict__ dstats, const int32_t* __restrict__ spare_len) {
    const MoeSel w = wb[blockIdx.y];
    if (w.vbytes == 0u) return;
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(w.src);
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(w.vdst);
    const uint32_t n16 = w.vbytes >> 4;
    const uint32_t G = gridDim.x * blockDim.x;
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    // Gate on = yield to a pending / running fill between tiles (bounded wait: never a deadlock, at worst both run at once)
    const bool gated = busy != nullptr && *reinterpret_cast<const volatile int32_t*>(busy + 2) != 0;
    for (; i + 3u * G < n16; i += 4u * G) {
        if (gated) {
            int spins = 0;
            while (*reinterpret_cast<const volatile int32_t*>(busy) != 0 && ++spins < 4096) __nanosleep(128);
        }
        const uint4 a = __ldcg(src + i);
        const uint4 b = __ldcg(src + i + G);
        const uint4 c = __ldcg(src + i + 2u * G);
        const uint4 d = __ldcg(src + i + 3u * G);
        dst[i] = a;
        dst[i + G] = b;
        dst[i + 2u * G] = c;
        dst[i + 3u * G] = d;
    }
    for (; i < n16; i += G) dst[i] = __ldcg(src + i);
}

}  // namespace

void ExpertPool::plan_window(const DeviceCacheView& cv, int layer, int T, const float* logits, const PlanConfig& pc,
                             ExpertGroups& out, cudaStream_t s) {
    if (T < 1 || T > kPoolMaxRows || T > out.max_rows || pc.max_installs < 0 || pc.max_installs > 8 || layer < 0 || layer >= kPoolLayers ||
        (T > kPoolMaxT && (layer >= kPoolDraftLayer || cv.peer_slot != nullptr)) || !pool_supported(cv)) {
        std::fprintf(stderr, "ExpertPool::plan_window: unsupported arguments (T=%d layer=%d max_installs=%d rows=%d)\n", T,
                     layer, pc.max_installs, out.max_rows);
        std::abort();
    }
    const int admit = pc.admit ? 1 : 0;
    const PlanArgs pa = pc.to_args();
    if (T > kPoolMaxT) {   // one plan for the window's rows in tiles of 8 (cache/plan_body.cuh plan_body_wide)
        if (T <= kPoolSpillRows) plan_window_wide_kernel<kPoolSpillRows><<<1, 256, 0, s>>>(cv, layer, logits, out, T, pc.max_installs, admit, pa);
        else plan_window_wide_kernel<kPoolMaxRows><<<1, 256, 0, s>>>(cv, layer, logits, out, T, pc.max_installs, admit, pa);
        return;
    }
#define PLAN(N) case N: plan_window_kernel<N><<<1, 32 * N, 0, s>>>(cv, layer, logits, out, pc.max_installs, admit, pa); break;
    switch (T) { PLAN(1) PLAN(2) PLAN(3) PLAN(4) PLAN(5) PLAN(6) PLAN(7) PLAN(8) }
#undef PLAN
}

void launch_moe_fill_flat(const DeviceCacheView& v, const MoeSel* sel, const int32_t* n_inst, cudaStream_t stream, int layer_parity, int blocks) {
    moe_fill_flat_kernel<<<blocks, 256, 0, stream>>>(v, sel, n_inst, layer_parity);
}

void launch_moe_wb(const DeviceCacheView& v, cudaStream_t stream, int layer_parity) {
    // few blocks: the posted PCIe writes then yield to the next layer's fill reads (worth about +1% tok/s)
    moe_wb_kernel<<<dim3(2, 8), 256, 0, stream>>>(v.wbsel + layer_parity * 8, v.fill_busy, v.stats, v.spare_len);
}

void ExpertPool::launch_fill(const DeviceCacheView& cv, const ExpertGroups& g, int layer_parity, cudaStream_t s_dma, int blocks) {
    launch_moe_fill_flat(cv, g.installs, g.n_installs, s_dma, layer_parity, blocks);
}

void ExpertPool::launch_writeback(const DeviceCacheView& cv, int layer_parity, cudaStream_t s_wb) {
    launch_moe_wb(cv, s_wb, layer_parity);
}

void ExpertPool::launch_prepick_incremental(const DeviceCacheView& cv, const ExpertGroups&, cudaStream_t s_side) {
    // Installed slots need no re-scoring: their experts are pinned (pend) and their candidate entries are consumed. Only a
    // list that the misses have drained below the low mark is rebuilt.
    launch_scan(cv, 1, s_side);
}

void ExpertPool::commit_stats(const DeviceCacheView& cv, const int32_t* d_n_keep, int, cudaStream_t s) {
    pool_commit_kernel<<<1, 256, 0, s>>>(cv, d_n_keep);
}

void pool_rescan(const DeviceCacheView& v, cudaStream_t s) { launch_scan(v, 0, s); }

void pool_state_reset(const DeviceCacheView& v, int n_active, cudaStream_t s) {
    cudaMemsetAsync(pool_state_of(v), 0, kPoolStateBytes, s);
    pool_set_active_kernel<<<1, 1, 0, s>>>(v, n_active);
    launch_scan(v, 0, s);
}

bool alloc_expert_groups(ExpertGroups& g, std::string& err, int rows) {
    g = {};
    if (rows < 1 || rows > kPoolMaxRows) {
        err = "alloc_expert_groups: rows must be 1.." + std::to_string(kPoolMaxRows);
        return false;
    }
    const int r = rows < kPoolMaxT ? kPoolMaxT : rows;   // a narrow plan always takes its 8-row tables
    const size_t n_groups = static_cast<size_t>(r) * 8;  // at most one group a routed entry (one per expert and 8-row tile)
    const bool ok = cudaMalloc(&g.groups, sizeof(ExpertGroup) * n_groups) == cudaSuccess &&
                    cudaMalloc(&g.n_groups, sizeof(int32_t) * 2) == cudaSuccess &&
                    cudaMalloc(&g.top_w, sizeof(float) * r * 8) == cudaSuccess &&
                    cudaMalloc(&g.top_ids, sizeof(int32_t) * r * 8) == cudaSuccess &&
                    cudaMalloc(&g.installs, sizeof(MoeSel) * 8) == cudaSuccess &&
                    cudaMalloc(&g.n_installs, 2 * sizeof(int32_t)) == cudaSuccess &&
                    cudaMalloc(&g.peer_groups, sizeof(peer::PeerGroupDesc) * kPoolMaxGroups) == cudaSuccess &&
                    cudaMalloc(&g.n_peer, sizeof(int32_t)) == cudaSuccess && cudaMalloc(&g.peer_mask, r) == cudaSuccess;
    if (!ok) {
        err = "alloc_expert_groups: cudaMalloc failed";
        free_expert_groups(g);
        return false;
    }
    g.max_rows = r;
    cudaMemset(g.groups, 0, sizeof(ExpertGroup) * n_groups);
    cudaMemset(g.n_groups, 0, sizeof(int32_t) * 2);
    cudaMemset(g.installs, 0, sizeof(MoeSel) * 8);
    cudaMemset(g.n_installs, 0, 2 * sizeof(int32_t));
    cudaMemset(g.peer_groups, 0, sizeof(peer::PeerGroupDesc) * kPoolMaxGroups);
    cudaMemset(g.n_peer, 0, sizeof(int32_t));
    cudaMemset(g.peer_mask, 0, r);
    return true;
}

int moe_window_max_rows(bool all_resident, bool file_tier) {
    if (all_resident) return kPoolMaxRows;
    return file_tier ? kPoolMaxT : kPoolSpillRows;
}

void free_expert_groups(ExpertGroups& g) {
    cudaFree(g.groups);
    cudaFree(g.n_groups);
    cudaFree(g.top_w);
    cudaFree(g.top_ids);
    cudaFree(g.installs);
    cudaFree(g.n_installs);
    cudaFree(g.peer_groups);
    cudaFree(g.n_peer);
    cudaFree(g.peer_mask);
    g = {};
}

}  // namespace bfuzed
