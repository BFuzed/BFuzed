// Segmented decode staging (kv/kv_batch.hpp): qsa_resolve_stage for a window whose rows belong to several sequences.
// One block per segment. The body is qsa_resolve_plan_kernel of kv_stage.cu (same dedupe, same Policy-2 CLOCK, same pointers), with the
// segment's KvView, start position and rows taken from the batch table; the hash of unique RAM blocks is per block, so blocks of
// different sequences never merge. Entry u of segment s is plan entry (row0(s) * 512 + u).
#include "kv/kv_batch.hpp"
#include "kv/kv_dtype.cuh"

#include <cstdint>

namespace bfuzed {
namespace {
constexpr int kStageThreads = 512;
constexpr int kCopyBlocks = 12;          // 12-block flat gather (never starves q_proj)
constexpr int kCopyThreads = 256;
constexpr int kHtSize = 8192;            // open-addressed SMEM hash table (> 2x max 4096 unique blocks for T<=8)
constexpr int kHtMask = kHtSize - 1;
constexpr int kMaxWindowBlocks = 8 * 512;
constexpr int kDenseMaxTok = 2048;

__device__ __forceinline__ uint8_t* lru_block_ptr(const KvView& kv, int layer, uint32_t slot, int b_blk) {
    const int global_blk = layer * kv.lru_cap_per_layer + static_cast<int>(slot);
    const int vslot = global_blk / kv.lru_blocks_per_slot;
    const int bi = global_blk % kv.lru_blocks_per_slot;
    return kv.lru_slot_base[vslot] + static_cast<size_t>(bi) * b_blk;
}

// Dynamic shared memory layout for qsa_resolve_plan_kernel:
//   int32_t  s_ht_key[8192]     (32 KiB)
//   uint16_t s_ht_idx[8192]     (16 KiB)
//   int32_t  s_miss_blks[4096]  (16 KiB)
// Total = 64 KiB (fits in 99 KiB SMEM on sm_86 / sm_89 / sm_120).
constexpr size_t kResolveSmemBytes = sizeof(int32_t) * kHtSize + sizeof(uint16_t) * kHtSize + sizeof(int32_t) * kMaxWindowBlocks;

__device__ __forceinline__ uint32_t block_excl_scan_512(uint32_t v, uint32_t* s_warp, uint32_t* total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    uint32_t inc = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
        if (lane >= off) inc += n;
    }
    if (lane == 31) s_warp[warp] = inc;
    __syncthreads();
    uint32_t base = 0u, tot = 0u;
#pragma unroll
    for (int w = 0; w < 16; ++w) {
        const uint32_t x = s_warp[w];
        if (w < warp) base += x;
        tot += x;
    }
    *total = tot;
    __syncthreads();
    return base + inc - v;
}

// PAIR: keys and values each in a form of their own (kv/kv_dtype.hpp); only the bytes of a block differ, and today's kernel stays what it is.
template <bool PAIR>
__global__ void __launch_bounds__(kStageThreads) qsa_resolve_seg_kernel(QsaBatchCtx ctx, int layer,
                                                                        const int32_t* __restrict__ sel_blocks,
                                                                        const uint8_t** __restrict__ sel_ptr,
                                                                        QsaStagePlanBatch* __restrict__ plan, int dense_mode) {
    extern __shared__ __align__(16) uint8_t sm[];
    int32_t* s_ht_key = reinterpret_cast<int32_t*>(sm);
    uint16_t* s_ht_idx = reinterpret_cast<uint16_t*>(s_ht_key + kHtSize);
    int32_t* s_miss_blks = reinterpret_cast<int32_t*>(s_ht_idx + kHtSize);
    __shared__ uint32_t s_n_miss;
    __shared__ uint32_t s_warp[16];
    __shared__ uint32_t s_hand, s_claimed, s_advance;

    const int tid = threadIdx.x;   // 0..511 (one thread per block slot j)
    const int seg = blockIdx.x;
    if (seg >= ctx.tab->n_seg) {   // a launch with more blocks than segments (one graph per row count): idle, nothing to copy
        if (tid == 0) plan->n_copies[seg] = 0u;
        return;
    }
    const int slot = ctx.tab->seg_slot[seg];
    const int row0 = ctx.tab->seg_row0[seg];
    const int T_live = ctx.tab->seg_n[seg];
    const int pos0 = ctx.tab->seg_pos0[seg];
    const KvView kv = qsa_batch_view(ctx, slot);
    const uint32_t base = static_cast<uint32_t>(row0) * 512u;   // this segment's entries of the plan
    if (tid == 0) plan->first[seg] = base;
    if (T_live <= 0) {
        if (tid == 0) plan->n_copies[seg] = 0u;
        return;
    }

    const int b_blk = PAIR ? kv_block_bytes(kv.dtype) : kv_block_bytes_of(kv.dtype);
    const size_t layer_pg_off = static_cast<size_t>(layer) * kv.max_pg64;
    const uint8_t* const* pg_ptrs = kv.kv_page_ptr + layer_pg_off;

    // Fast path: all pages of this layer live in VRAM -> ~1.5 us pure pointer lookup, zero copies!
    const bool any_ram = (kv.d_has_ram != nullptr) && (kv.d_has_ram[layer] != 0u);
    if (!any_ram) {
        for (int t = 0; t < T_live; ++t) {
            const int seq_len = pos0 + t + 1;
            int blk = -1;
            if (dense_mode || seq_len <= kDenseMaxTok) {
                if ((tid << 2) < seq_len) blk = tid;
            } else {
                blk = sel_blocks[(row0 + t) * 512 + tid];
            }
            const uint8_t* ptr = nullptr;
            if (blk >= 0) {
                ptr = pg_ptrs[blk >> 4] + static_cast<size_t>(blk & 15) * b_blk;
            }
            sel_ptr[(row0 + t) * 512 + tid] = ptr;
        }
        if (tid == 0) plan->n_copies[seg] = 0u;
        return;
    }

    // Slow/tiered path: some pages of this layer live in Cold-KV pinned RAM.
    const uint8_t* pg_is_ram = kv.kv_page_is_ram + layer_pg_off;
    const bool use_lru = (kv.lru_cap_per_layer > 0) && (kv.lru_slot_base != nullptr) && (kv.d_hot_slot != nullptr);
    uint16_t* hot_slot = use_lru ? (kv.d_hot_slot + static_cast<size_t>(layer) * kv.max_blocks) : nullptr;
    int32_t* lru_tag = use_lru ? (kv.d_lru_tag + static_cast<size_t>(layer) * kv.lru_cap_per_layer) : nullptr;
    uint8_t* lru_ref = use_lru ? (kv.d_lru_ref + static_cast<size_t>(layer) * kv.lru_cap_per_layer) : nullptr;
    const int frontier_blk = pos0 >> 2;   // active decode window blocks are written in VRAM by prep_kernel

    for (int i = tid; i < kHtSize; i += kStageThreads) s_ht_key[i] = -1;
    if (tid == 0) s_n_miss = 0u;
    __syncthreads();

    // Pass 1: resolve VRAM hits + Policy-2 LRU hits; deduplicate unique RAM misses in SMEM hash table.
    const uint8_t* const kMissSentinel = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(1));
    int my_blk[8];
    for (int t = 0; t < T_live; ++t) {
        const int seq_len = pos0 + t + 1;
        int blk = -1;
        if (dense_mode || seq_len <= kDenseMaxTok) {
            if ((tid << 2) < seq_len) blk = tid;
        } else {
            blk = sel_blocks[(row0 + t) * 512 + tid];
        }
        my_blk[t] = blk;
        if (blk < 0) {
            sel_ptr[(row0 + t) * 512 + tid] = nullptr;
            continue;
        }
        const int pg = blk >> 4;
        const bool is_ram = (pg_is_ram[pg] != 0) && (blk < frontier_blk);
        if (!is_ram) {
            sel_ptr[(row0 + t) * 512 + tid] = pg_ptrs[pg] + static_cast<size_t>(blk & 15) * b_blk;
            continue;
        }
        if (use_lru) {
            const uint16_t hs = hot_slot[blk];
            if (hs != 0xFFFFu) {
                lru_ref[hs] = 2u;   // pin for this window so CLOCK does not evict a live hit
                sel_ptr[(row0 + t) * 512 + tid] = lru_block_ptr(kv, layer, hs, b_blk);
                continue;
            }
        }
        // Insert unique RAM miss into open-addressed SMEM hash table.
        uint32_t h = (static_cast<uint32_t>(blk) * 2654435761u) & kHtMask;
        while (true) {
            const int32_t prev = atomicCAS(&s_ht_key[h], -1, blk);
            if (prev == -1) {
                const uint32_t u = atomicAdd(&s_n_miss, 1u);
                s_ht_idx[h] = static_cast<uint16_t>(u);
                s_miss_blks[u] = blk;
                break;
            }
            if (prev == blk) break;
            h = (h + 1u) & kHtMask;
        }
        sel_ptr[(row0 + t) * 512 + tid] = kMissSentinel;
    }
    __syncthreads();

    const uint32_t n_miss = s_n_miss;
    // Pass 2: assign VRAM destinations for each unique RAM miss.
    if (!use_lru) {
        for (uint32_t u = tid; u < n_miss; u += kStageThreads) {
            const int blk = s_miss_blks[u];
            plan->src[base + u] = pg_ptrs[blk >> 4] + static_cast<size_t>(blk & 15) * b_blk;
            plan->dst[base + u] = kv.d_decode_stage + static_cast<size_t>(base + u) * b_blk;
        }
    } else if (n_miss > 0u) {
        // 512-way parallel batch-CLOCK victim selection (coalesced loads, zero serial global hops).
        const uint32_t cap = static_cast<uint32_t>(kv.lru_cap_per_layer);
        if (tid == 0) {
            uint32_t h = kv.d_lru_hand[layer];
            s_hand = (h >= cap) ? 0u : h;
            s_claimed = 0u;
        }
        __syncthreads();
        const uint32_t batch = (cap < kStageThreads) ? cap : kStageThreads;
        const uint32_t max_sweeps = 2u * ((cap + batch - 1u) / batch) + 2u;
        for (uint32_t sw = 0u; sw < max_sweeps && s_claimed < n_miss; ++sw) {
            const uint32_t hand = s_hand;
            const uint32_t need_now = n_miss - s_claimed;
            const uint32_t vs = (tid < batch) ? ((hand + tid < cap) ? (hand + tid) : (hand + tid - cap)) : 0u;
            const uint8_t r = (tid < batch) ? lru_ref[vs] : 2u;
            const uint32_t is_free = (r == 0u) ? 1u : 0u;
            uint32_t tot = 0u;
            const uint32_t excl = block_excl_scan_512(is_free, s_warp, &tot);
            if (tid == 0) s_advance = batch;
            __syncthreads();
            if (tot >= need_now && is_free && excl == need_now - 1u) {
                s_advance = static_cast<uint32_t>(tid + 1);
            }
            __syncthreads();
            const uint32_t adv = s_advance;
            if (static_cast<uint32_t>(tid) < adv) {
                if (is_free) {
                    const uint32_t u = s_claimed + excl;
                    const int blk = s_miss_blks[u];
                    const int old_blk = lru_tag[vs];
                    if (old_blk >= 0 && old_blk < kv.max_blocks) hot_slot[old_blk] = 0xFFFFu;
                    lru_tag[vs] = blk;
                    hot_slot[blk] = static_cast<uint16_t>(vs);
                    lru_ref[vs] = 2u;   // pin for this window
                    plan->src[base + u] = pg_ptrs[blk >> 4] + static_cast<size_t>(blk & 15) * b_blk;
                    plan->dst[base + u] = lru_block_ptr(kv, layer, vs, b_blk);
                } else if (r == 1u) {
                    lru_ref[vs] = 0u;
                }
            }
            __syncthreads();
            if (tid == 0) {
                s_claimed += (tot < need_now) ? tot : need_now;
                uint32_t nh = hand + adv;
                if (nh >= cap) nh -= cap;
                s_hand = nh;
            }
            __syncthreads();
        }
        // Any remaining overflow (only if LRU cap < unique blocks in window) stages ephemerally.
        for (uint32_t u = s_claimed + tid; u < n_miss; u += kStageThreads) {
            const int blk = s_miss_blks[u];
            plan->src[base + u] = pg_ptrs[blk >> 4] + static_cast<size_t>(blk & 15) * b_blk;
            plan->dst[base + u] = kv.d_decode_stage + static_cast<size_t>(base + u) * b_blk;
        }
        if (tid == 0) kv.d_lru_hand[layer] = s_hand;
    }
    if (tid == 0) {
        plan->n_copies[seg] = n_miss;
        if (kv.d_tier_stats != nullptr) {
            atomicAdd(&kv.d_tier_stats[0], 1ull);
            atomicAdd(&kv.d_tier_stats[1], static_cast<unsigned long long>(n_miss));
        }
    }
    __syncthreads();

    // Pass 3: publish resolved VRAM pointers for all RAM misses & unpin LRU ref (2 -> 1).
    if (n_miss > 0u) {
        for (int t = 0; t < T_live; ++t) {
            if (sel_ptr[(row0 + t) * 512 + tid] == kMissSentinel) {
                const int blk = my_blk[t];
                uint32_t h = (static_cast<uint32_t>(blk) * 2654435761u) & kHtMask;
                while (s_ht_key[h] != blk) h = (h + 1u) & kHtMask;
                const uint32_t u = s_ht_idx[h];
                sel_ptr[(row0 + t) * 512 + tid] = plan->dst[base + u];
            }
        }
    }
    if (use_lru) {
        for (int i = tid; i < kv.lru_cap_per_layer; i += kStageThreads) {
            if (lru_ref[i] == 2u) lru_ref[i] = 1u;
        }
    }
}

// 12-block flat PCIe gather per segment: copies plan->n_copies[seg] unique 4-tok blocks from pinned RAM -> VRAM.
__global__ void __launch_bounds__(kCopyThreads) qsa_stage_copy_seg_kernel(const QsaStagePlanBatch* __restrict__ plan, int b_blk) {
    const int seg = blockIdx.y;
    const uint32_t n = plan->n_copies[seg];
    if (n == 0u) return;
    const uint32_t first = plan->first[seg];
    const int n_vec4 = b_blk >> 4;
    for (uint32_t u = blockIdx.x; u < n; u += gridDim.x) {
        const uint4* __restrict__ src = reinterpret_cast<const uint4*>(plan->src[first + u]);
        uint4* __restrict__ dst = reinterpret_cast<uint4*>(plan->dst[first + u]);
        for (int i = threadIdx.x; i < n_vec4; i += kCopyThreads) {
            dst[i] = src[i];
        }
    }
}

}  // namespace

void launch_qsa_resolve_stage_seg(const QsaBatchCtx& ctx, int layer, const int32_t* sel_blocks, const uint8_t** sel_ptr,
                                  QsaStagePlanBatch* plan, bool dense_mode, cudaStream_t stream) {
    static const bool attr = cudaFuncSetAttribute(qsa_resolve_seg_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kResolveSmemBytes)) == cudaSuccess &&
                             cudaFuncSetAttribute(qsa_resolve_seg_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kResolveSmemBytes)) == cudaSuccess;
    (void)attr;
    if (ctx.n_seg <= 0) return;
    if (kv_is_pair(ctx.geom.dtype)) qsa_resolve_seg_kernel<true><<<ctx.n_seg, kStageThreads, kResolveSmemBytes, stream>>>(ctx, layer, sel_blocks, sel_ptr, plan, dense_mode ? 1 : 0);
    else qsa_resolve_seg_kernel<false><<<ctx.n_seg, kStageThreads, kResolveSmemBytes, stream>>>(ctx, layer, sel_blocks, sel_ptr, plan, dense_mode ? 1 : 0);
    const int b_blk = kv_block_bytes(ctx.geom.dtype);
    qsa_stage_copy_seg_kernel<<<dim3(kCopyBlocks, ctx.n_seg), kCopyThreads, 0, stream>>>(plan, b_blk);
}

}  // namespace bfuzed
