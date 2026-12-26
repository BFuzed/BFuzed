// Device side of the VRAM page pool.
#include "memory/vram_kernels.hpp"

#include "cache/expert_device.cuh"
#include "cache/pool_state.hpp"

namespace bfuzed {
namespace {
constexpr int kKvThreads = 1024;

__device__ __forceinline__ void copy_blob(const uint8_t* src, uint8_t* dst, uint32_t bytes) {
    const uint4* __restrict__ s = reinterpret_cast<const uint4*>(src);
    uint4* __restrict__ d = reinterpret_cast<uint4*>(dst);
    for (uint32_t i = threadIdx.x; i < (bytes >> 4); i += kKvThreads) d[i] = s[i];
}

__global__ void __launch_bounds__(kKvThreads) kv_take_slot_kernel(DeviceCacheView v, int slot, int limit) {
    __shared__ unsigned long long s_min[kKvThreads / 32];
    __shared__ int s_evict_slot, s_evict_gid, s_move_gid, s_move_to;
    __shared__ uint8_t* s_ram;
    __shared__ int s_hold_sp, s_hold_gid;   // dirty reclaim: RAM slot whose holder is published only AFTER the copy (the scrub reads holder from the host)
    __shared__ int s_can_wb[kMaxSlotClasses];
    __shared__ int s_slot_cls;
    const int tid = threadIdx.x;
    PoolState* const ps = pool_state_of(v);
    const int w = v.window[0] + 1;
    const int gt = v.slot_gid[slot];
    const int cgt = (gt >= 0 && v.cls.n > 1) ? static_cast<int>(v.ecls[gt]) : 0;   // relocation slot must have class <= cgt (stride >= stride[cgt])
    bool file_on = false;   // thread 0: an expert may live only in the model file (DeviceCacheView::file_live)
    if (tid == 0) {
        s_slot_cls = v.cls.n > 1 ? class_of_index(v.cls, slot) : 0;
        file_on = pooldev::file_live_on(v);
        bool any = file_on;
        for (int k = 0; k < kMaxSlotClasses; ++k) {
            if (k < v.ramcls.n && v.spare_len[k] > 0) any = true;
            s_can_wb[k] = any ? 1 : 0;
        }
    }
    __syncthreads();

    // least valuable slot in [0, limit) (the reference key: empty first, then score + write-back penalty)
    const int search_end = limit < slot ? limit : slot;
    unsigned long long best = ~0ull;
    for (int s = tid; s < search_end; s += kKvThreads) {
        if (v.cls.n > 1 && class_of_index(v.cls, s) > cgt) continue;
        const int g = v.slot_gid[s];
        float sc = -1.0f;
        if (g >= 0) {
            if (ps->pend[g] != 0) continue;
            if (v.cls.n > 1 && v.home[g] < 0) {
                // a dirty relocation victim must not need a larger RAM slot than `slot` itself (preserves per-class tail spare guarantees)
                const int eg = static_cast<int>(v.ecls[g]);
                if (eg < s_slot_cls || !s_can_wb[eg]) continue;
            }
            sc = pooldev::pool_score(v, g, w, 0) + (v.home[g] < 0 ? v.v3_pen : 0.0f);
        }
        const unsigned long long k = (static_cast<unsigned long long>(pooldev::fkey32(sc)) << 32) | static_cast<unsigned>(s);
        best = k < best ? k : best;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long o = __shfl_xor_sync(0xFFFFFFFFu, best, off);
        best = o < best ? o : best;
    }
    if ((tid & 31) == 0) s_min[tid >> 5] = best;
    __syncthreads();

    if (tid == 0) {
        for (int i = 1; i < kKvThreads / 32; ++i) best = s_min[i] < best ? s_min[i] : best;
        s_evict_slot = -1; s_evict_gid = -1; s_move_gid = -1; s_move_to = -1; s_ram = nullptr; s_hold_sp = -1; s_hold_gid = -1;
        if (gt >= 0) {
            const float sct = pooldev::pool_score(v, gt, w, ps->pend[gt]) + (v.home[gt] < 0 ? v.v3_pen : 0.0f);
            const bool have = best != ~0ull;
            const int cold = static_cast<int>(best & 0xFFFFFFFFu);
            if (have && pooldev::fkey32_inv(static_cast<uint32_t>(best >> 32)) < sct) {
                s_move_gid = gt;
                s_move_to = cold;
                s_evict_slot = cold;
                s_evict_gid = v.slot_gid[cold];   // -1: empty slot, nothing to evict
            } else {
                s_evict_slot = slot;
                s_evict_gid = gt;
            }
        }
        const int x = s_evict_gid;
        if (x >= 0) {   // to RAM
            int qh[kMaxSlotClasses], ql[kMaxSlotClasses];
            for (int k = 0; k < kMaxSlotClasses; ++k) {
                qh[k] = 0;
                ql[k] = 0;
                if (k < v.ramcls.n) { qh[k] = v.spare_head[k]; ql[k] = v.spare_len[k]; }
            }
            const int h = v.home[x];
            const int kw = pooldev::ring_pick(v, ql, v.cls.n > 1 ? static_cast<int>(v.ecls[x]) : 0);   // FIFO a write-back would take its slot from
            if (file_on && (kw < 0 || ql[kw] <= pooldev::file_keep_of(v, kw))) {   // SSD tier, few reclaimable slots: the expert is not kept in RAM
                if (h >= 0) { v.home[x] = -1; v.holder[h] = -1; }
                v.ramix[x] = -1;
                v.loc[x] = nullptr;
            } else if (h >= 0) {   // clean: take the stale-valid slot out of the reclaim FIFO
                pooldev::ring_remove(v, qh, ql, pooldev::ram_class_of(v, h), v.qpos[h]);
                v.home[x] = -1;
                v.ramix[x] = h;
                v.loc[x] = v.ram_ptr[h];
            } else if (kw < 0) {   // no reclaimable RAM slot holds this expert (host must pre-check): keep the slot intact
                v.stats[13] += 1ull;
                s_evict_slot = -1;
                s_move_gid = -1;
                s_evict_gid = -1;
            } else {        // dirty: reclaim the oldest stale slot, copy the bytes there below
                const int sp = pooldev::ring_pop(v, qh, ql, kw);
                // 3-step order (the RAM scrub thread reads home / holder through mapped memory while the copy below runs):
                //   1. the previous holder gives up the slot (home = -1), 2. holder[sp] = -1 and a system fence BEFORE the bytes change
                //   (a scrub that sees "no holder" skips the slot), 3. after the copy: fence, THEN holder[sp] = x (see below).
                const int hh = v.holder[sp];
                if (hh >= 0) v.home[hh] = -1;
                v.holder[sp] = -1;
                __threadfence_system();
                s_hold_sp = sp;
                s_hold_gid = x;
                v.ramix[x] = sp;
                v.loc[x] = v.ram_ptr[sp];
                s_ram = v.ram_ptr[sp];
                v.stats[9] += 1ull;
            }
            if (s_evict_slot >= 0) {
                v.stats[8] += 1ull;
                for (int k = 0; k < v.ramcls.n; ++k) { v.spare_head[k] = qh[k]; v.spare_len[k] = ql[k]; }
                v.e2s[x] = -1;
                v.slot_gid[s_evict_slot] = -1;
            }
        }
        // between windows no write-back is in flight: no ring redirects may survive a slot change
        for (int i = 0; i < 16; ++i) { v.pend_gid[i] = -1; v.pend_slot[i] = -1; }
        if (gt < 0 || s_evict_slot >= 0) ps->n_active = slot;
    }
    __syncthreads();
    if (s_ram != nullptr) {
        copy_blob(pooldev::slot_ptr(v, s_evict_slot), s_ram, v.info[s_evict_gid].copy_bytes);
        __threadfence_system();   // every copying thread: its bytes are visible to the host before thread 0 publishes holder[]
    }
    __syncthreads();   // the victim's bytes are out before its slot is overwritten
    if (tid == 0 && s_hold_sp >= 0) {   // step 3: the RAM bytes are complete; only now does the slot belong to the evicted expert
        __threadfence_system();
        v.holder[s_hold_sp] = s_hold_gid;
        __threadfence_system();
    }
    if (s_move_gid >= 0) {
        uint8_t* dst = pooldev::slot_ptr(v, s_move_to);
        copy_blob(pooldev::slot_ptr(v, slot), dst, v.info[s_move_gid].copy_bytes);
        if (tid == 0) {
            v.e2s[s_move_gid] = s_move_to;
            v.slot_gid[s_move_to] = s_move_gid;
            v.slot_gid[slot] = -1;
            v.loc[s_move_gid] = dst;
        }
    }
}

__global__ void kv_page_table_kernel(uint8_t** table, int lo, int hi, uint8_t* base, uint64_t stride) {
    const int i = lo + static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < hi) table[i] = base ? base - static_cast<size_t>(i) * stride : nullptr;
}

__global__ void pool_set_active_kv_kernel(DeviceCacheView v, int n_active) { pool_state_of(v)->n_active = n_active; }

}  // namespace

void launch_kv_take_slot(const DeviceCacheView& v, int slot, int limit, cudaStream_t s) {
    kv_take_slot_kernel<<<1, kKvThreads, 0, s>>>(v, slot, limit);
}

void launch_kv_page_table(uint8_t** table, int lo, int hi, uint8_t* base, uint64_t stride, cudaStream_t s) {
    if (hi <= lo) return;
    kv_page_table_kernel<<<(hi - lo + 255) / 256, 256, 0, s>>>(table, lo, hi, base, stride);
}

void launch_pool_set_active(const DeviceCacheView& v, int n_active, cudaStream_t s) {
    pool_set_active_kv_kernel<<<1, 1, 0, s>>>(v, n_active);
}

}  // namespace bfuzed
