// Sparse VRAM gather kernels for Decode (qsa_resolve_stage) and Prefill (pf_stage_ram_kv).
// - Decode: resolves sel_blocks[T][512] -> sel_ptr[T][512] (100% VRAM), deduplicating and copying each unique
//   4-tok RAM block ONCE using a 12-block flat copy kernel on side[2] (overlapping PCIe gather with q_proj).
//   Supports both Policy 1 (ephemeral decode staging buffer) and Policy 2 (4-tok Selection-LRU CLOCK cache).
//   Skips copy completely when d_has_ram[layer] == 0. Supports optional d_dead_from (rows declared dead by the planner).
// - Prefill: counts exact unique RAM blocks per 64-query tile (8 groups) via 32 KiB SMEM bitset, stages each
//   dynamic sub-tile's unique RAM blocks ONCE into the 48 MiB VRAM staging buffer so pf_attention_kernel reads
//   100% from VRAM (cp.async.cg legal) in exact selection order (0-ULP bitwise identical).
#include "kv/kv_tiers.hpp"
#include "kv/kv_dtype.cuh"

#include <cstdint>

namespace bfuzed {
namespace {
constexpr int kStageThreads = 512;
constexpr int kCopyBlocks = 12;          // 12-block flat gather (matches the expert moe_fill_flat: never starves q_proj)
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
__global__ void __launch_bounds__(kStageThreads) qsa_resolve_plan_kernel(KvView kv, int layer,
                                                                         const int32_t* __restrict__ sel_blocks,
                                                                         const uint8_t** __restrict__ sel_ptr,
                                                                         QsaStagePlan* __restrict__ plan,
                                                                         const int32_t* __restrict__ d_pos0,
                                                                         int T, int dense_mode,
                                                                         const int32_t* __restrict__ d_dead_from) {
    extern __shared__ __align__(16) uint8_t sm[];
    int32_t* s_ht_key = reinterpret_cast<int32_t*>(sm);
    uint16_t* s_ht_idx = reinterpret_cast<uint16_t*>(s_ht_key + kHtSize);
    int32_t* s_miss_blks = reinterpret_cast<int32_t*>(s_ht_idx + kHtSize);
    __shared__ uint32_t s_n_miss;
    __shared__ uint32_t s_warp[16];
    __shared__ uint32_t s_hand, s_claimed, s_advance;

    const int tid = threadIdx.x;   // 0..511 (one thread per block slot j)
    const int pos0 = d_pos0[0];
    int T_live = T;
    if (d_dead_from != nullptr) {
        const int df = d_dead_from[0];
        if (df < T_live) T_live = df;
        // Rows [T_live, T) are dead (dead_from): their pointers are cleared NOW, not left from an earlier cycle (a stale pointer
        // could name a staged / LRU block that has since been recycled, or a page freed by a KV release or resize).
        for (int t = T_live < 0 ? 0 : T_live; t < T; ++t) sel_ptr[t * 512 + tid] = nullptr;
    }
    if (T_live <= 0) {
        if (tid == 0) plan->n_copies = 0u;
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
                blk = sel_blocks[t * 512 + tid];
            }
            const uint8_t* ptr = nullptr;
            if (blk >= 0) {
                ptr = pg_ptrs[blk >> 4] + static_cast<size_t>(blk & 15) * b_blk;
            }
            sel_ptr[t * 512 + tid] = ptr;
        }
        if (tid == 0) plan->n_copies = 0u;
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
            blk = sel_blocks[t * 512 + tid];
        }
        my_blk[t] = blk;
        if (blk < 0) {
            sel_ptr[t * 512 + tid] = nullptr;
            continue;
        }
        const int pg = blk >> 4;
        const bool is_ram = (pg_is_ram[pg] != 0) && (blk < frontier_blk);
        if (!is_ram) {
            sel_ptr[t * 512 + tid] = pg_ptrs[pg] + static_cast<size_t>(blk & 15) * b_blk;
            continue;
        }
        if (use_lru) {
            const uint16_t hs = hot_slot[blk];
            if (hs != 0xFFFFu) {
                lru_ref[hs] = 2u;   // pin for this window so CLOCK does not evict a live hit
                sel_ptr[t * 512 + tid] = lru_block_ptr(kv, layer, hs, b_blk);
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
        sel_ptr[t * 512 + tid] = kMissSentinel;
    }
    __syncthreads();

    const uint32_t n_miss = s_n_miss;
    // Pass 2: assign VRAM destinations for each unique RAM miss.
    if (!use_lru) {
        for (uint32_t u = tid; u < n_miss; u += kStageThreads) {
            const int blk = s_miss_blks[u];
            plan->src[u] = pg_ptrs[blk >> 4] + static_cast<size_t>(blk & 15) * b_blk;
            plan->dst[u] = kv.d_decode_stage + static_cast<size_t>(u) * b_blk;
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
                    plan->src[u] = pg_ptrs[blk >> 4] + static_cast<size_t>(blk & 15) * b_blk;
                    plan->dst[u] = lru_block_ptr(kv, layer, vs, b_blk);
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
            plan->src[u] = pg_ptrs[blk >> 4] + static_cast<size_t>(blk & 15) * b_blk;
            plan->dst[u] = kv.d_decode_stage + static_cast<size_t>(u) * b_blk;
        }
        if (tid == 0) kv.d_lru_hand[layer] = s_hand;
    }
    if (tid == 0) {
        plan->n_copies = n_miss;
        if (kv.d_tier_stats != nullptr) {
            atomicAdd(&kv.d_tier_stats[0], 1ull);
            atomicAdd(&kv.d_tier_stats[1], static_cast<unsigned long long>(n_miss));
        }
    }
    __syncthreads();

    // Pass 3: publish resolved VRAM pointers for all RAM misses & unpin LRU ref (2 -> 1).
    if (n_miss > 0u) {
        for (int t = 0; t < T_live; ++t) {
            if (sel_ptr[t * 512 + tid] == kMissSentinel) {
                const int blk = my_blk[t];
                uint32_t h = (static_cast<uint32_t>(blk) * 2654435761u) & kHtMask;
                while (s_ht_key[h] != blk) h = (h + 1u) & kHtMask;
                const uint32_t u = s_ht_idx[h];
                sel_ptr[t * 512 + tid] = plan->dst[u];
            }
        }
    }
    if (use_lru) {
        for (int i = tid; i < kv.lru_cap_per_layer; i += kStageThreads) {
            if (lru_ref[i] == 2u) lru_ref[i] = 1u;
        }
    }
}

// 12-block flat PCIe gather kernel: copies plan->n_copies unique 4-tok blocks from pinned RAM -> VRAM.
__global__ void __launch_bounds__(kCopyThreads) qsa_stage_copy_kernel(const QsaStagePlan* __restrict__ plan, int b_blk) {
    const uint32_t n = plan->n_copies;
    if (n == 0u) return;
    const int n_vec4 = b_blk >> 4;
    for (uint32_t u = blockIdx.x; u < n; u += gridDim.x) {
        const uint4* __restrict__ src = reinterpret_cast<const uint4*>(plan->src[u]);
        uint4* __restrict__ dst = reinterpret_cast<uint4*>(plan->dst[u]);
        for (int i = threadIdx.x; i < n_vec4; i += kCopyThreads) {
            dst[i] = src[i];
        }
    }
}

// ---------------- Prefill KV-slab sparse VRAM staging ----------------

// Pass 1: mark every RAM-resident block referenced by groups [gb_beg, gb_beg + n_bg) in kv.d_pf_bitset.
__global__ void __launch_bounds__(256) pf_slab_collect_bitset_kernel(KvView kv, int layer,
                                                                     const uint32_t* __restrict__ union_ws,
                                                                     int union_stride, int gb_beg, int n_bg) {
    const uint8_t* pg_is_ram = kv.kv_page_is_ram + static_cast<size_t>(layer) * kv.max_pg64;
    const int tid = threadIdx.x;
    for (int bg = blockIdx.x; bg < n_bg; bg += gridDim.x) {
        const uint32_t* u = union_ws + static_cast<size_t>(gb_beg + bg) * union_stride;
        const int nb = static_cast<int>(u[0]);
        for (int bi = tid; bi < nb; bi += 256) {
            const uint32_t blk = u[1 + bi] >> 8;
            if (pg_is_ram[blk >> 4] != 0) {
                atomicOr(&kv.d_pf_bitset[blk >> 5], 1u << (blk & 31u));
            }
        }
    }
}

// Pass 2: 1 CTA x 512 threads scans kv.d_pf_bitset in ascending order, clears it back to 0, writes sorted
// unique RAM block IDs to kv.d_pf_stg_blks[0..total_ram-1], and partitions them into <= stage_cap slabs.
// Layout of kv.d_pf_slab_meta:
//   [0]                          = n_slabs
//   [1 .. 1 + n_slabs]           = slab_off[0 .. n_slabs]
//   [2 + kMaxPfSlabs .. +n_slabs-1] = slab_hi[0 .. n_slabs - 1]
__global__ void __launch_bounds__(512) pf_slab_partition_kernel(KvView kv, uint32_t stage_cap) {
    __shared__ uint32_t s_warp[16];
    __shared__ uint32_t s_chunk_tot;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_words = (kv.max_blocks + 31) >> 5;

    uint32_t total_ram = 0u;
    for (int w0 = 0; w0 < n_words; w0 += 512) {
        const int w = w0 + tid;
        uint32_t word = 0u;
        if (w < n_words) {
            word = kv.d_pf_bitset[w];
            if (word != 0u) kv.d_pf_bitset[w] = 0u;
        }
        const uint32_t c = __popc(word);
        uint32_t w_inc = c;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t x = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
            if (lane >= off) w_inc += x;
        }
        const uint32_t w_excl = w_inc - c;
        if (lane == 31) s_warp[warp] = w_inc;
        __syncthreads();
        if (warp == 0) {
            const uint32_t wt = (lane < 16) ? s_warp[lane] : 0u;
            uint32_t wi = wt;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const uint32_t x = __shfl_up_sync(0xFFFFFFFFu, wi, off);
                if (lane >= off) wi += x;
            }
            if (lane < 16) s_warp[lane] = wi - wt;
            if (lane == 15) s_chunk_tot = wi;
        }
        __syncthreads();
        if (word != 0u) {
            uint32_t out_idx = total_ram + s_warp[warp] + w_excl;
            const int blk_base = w << 5;
            while (word != 0u) {
                const int b = __ffs(word) - 1;
                word &= (word - 1u);
                kv.d_pf_stg_blks[out_idx++] = blk_base + b;
            }
        }
        total_ram += s_chunk_tot;
        __syncthreads();
    }

    if (tid == 0) {
        uint32_t* meta = kv.d_pf_slab_meta;
        if (total_ram == 0u) {
            meta[0] = 0u;
            meta[1] = 0u;
        } else {
            uint32_t n_slabs = (total_ram + stage_cap - 1u) / stage_cap;
            if (n_slabs > static_cast<uint32_t>(kMaxPfSlabs)) n_slabs = static_cast<uint32_t>(kMaxPfSlabs);
            meta[0] = n_slabs;
            uint32_t* off_arr = meta + 1;
            uint32_t* hi_arr = meta + 2 + kMaxPfSlabs;
            for (uint32_t s = 0u; s < n_slabs; ++s) {
                const uint32_t o0 = s * stage_cap;
                const uint32_t o1 = (s + 1u < n_slabs) ? ((s + 1u) * stage_cap) : total_ram;
                off_arr[s] = o0;
                hi_arr[s] = (s + 1u < n_slabs) ? static_cast<uint32_t>(kv.d_pf_stg_blks[o1]) : 0xFFFFFFFFu;
            }
            off_arr[n_slabs] = total_ram;
        }
    }
}

// Stage slab [off0, off1) of kv.d_pf_stg_blks into kv.d_prefill_stage[0..cnt-1] and set d_pf_blk2stg[blk] = i.
__global__ void __launch_bounds__(256) pf_stage_slab_copy_kernel(KvView kv, int layer, uint32_t off0, uint32_t cnt) {
    const int b_blk = kv_block_bytes_of(kv.dtype);
    const int n_vec4 = b_blk >> 4;
    const uint8_t* const* pg_ptrs = kv.kv_page_ptr + static_cast<size_t>(layer) * kv.max_pg64;
    for (uint32_t i = blockIdx.x; i < cnt; i += gridDim.x) {
        const int blk = kv.d_pf_stg_blks[off0 + i];
        if (threadIdx.x == 0) kv.d_pf_blk2stg[blk] = static_cast<int32_t>(i);
        const uint4* __restrict__ src = reinterpret_cast<const uint4*>(pg_ptrs[blk >> 4] + static_cast<size_t>(blk & 15) * b_blk);
        uint4* __restrict__ dst = reinterpret_cast<uint4*>(kv.d_prefill_stage + static_cast<size_t>(i) * b_blk);
        for (int v = threadIdx.x; v < n_vec4; v += 256) {
            dst[v] = src[v];
        }
    }
}

// Clear d_pf_blk2stg entries for slab [off0, off1) back to -1.
__global__ void __launch_bounds__(256) pf_stage_slab_clear_kernel(KvView kv, uint32_t off0, uint32_t cnt) {
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cnt; i += gridDim.x * 256u) {
        const int blk = kv.d_pf_stg_blks[off0 + i];
        kv.d_pf_blk2stg[blk] = -1;
    }
}

}  // namespace

void launch_qsa_resolve_stage(const KvView& kv, int layer, const int32_t* sel_blocks,
                              const uint8_t** sel_ptr, QsaStagePlan* plan,
                              const int32_t* d_pos0, int T, bool dense_mode,
                              cudaStream_t stream,
                              const int32_t* d_dead_from) {
    static const bool attr = cudaFuncSetAttribute(qsa_resolve_plan_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kResolveSmemBytes)) == cudaSuccess &&
                             cudaFuncSetAttribute(qsa_resolve_plan_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kResolveSmemBytes)) == cudaSuccess;
    (void)attr;
    if (kv_is_pair(kv.dtype))
        qsa_resolve_plan_kernel<true><<<1, kStageThreads, kResolveSmemBytes, stream>>>(kv, layer, sel_blocks, sel_ptr, plan, d_pos0, T, dense_mode ? 1 : 0, d_dead_from);
    else
        qsa_resolve_plan_kernel<false><<<1, kStageThreads, kResolveSmemBytes, stream>>>(kv, layer, sel_blocks, sel_ptr, plan, d_pos0, T, dense_mode ? 1 : 0, d_dead_from);
    const int b_blk = kv_block_bytes(kv.dtype);
    qsa_stage_copy_kernel<<<kCopyBlocks, kCopyThreads, 0, stream>>>(plan, b_blk);
}

void launch_pf_plan_slabs(const KvView& kv, int layer, const uint32_t* union_ws, int union_stride,
                          int gb_beg, int n_bg, uint32_t stage_cap, cudaStream_t stream) {
    if (n_bg <= 0) return;
    const int grid = n_bg < 256 ? n_bg : 256;
    pf_slab_collect_bitset_kernel<<<grid, 256, 0, stream>>>(kv, layer, union_ws, union_stride, gb_beg, n_bg);
    pf_slab_partition_kernel<<<1, 512, 0, stream>>>(kv, stage_cap);
}

void launch_pf_mark_ram(const KvView& kv, int layer, const uint32_t* union_ws, int union_stride, int n_groups, cudaStream_t stream) {
    if (n_groups > 0) pf_slab_collect_bitset_kernel<<<n_groups < 256 ? n_groups : 256, 256, 0, stream>>>(kv, layer, union_ws, union_stride, 0, n_groups);
}

void launch_pf_stage_slab(const KvView& kv, int layer, uint32_t off0, uint32_t off1, cudaStream_t stream) {
    if (off1 <= off0) return;
    const uint32_t cnt = off1 - off0;
    const int grid = cnt < 64u ? static_cast<int>(cnt) : 64;
    pf_stage_slab_copy_kernel<<<grid, 256, 0, stream>>>(kv, layer, off0, cnt);
}

void launch_pf_clear_slab(const KvView& kv, uint32_t off0, uint32_t off1, cudaStream_t stream) {
    if (off1 <= off0) return;
    const uint32_t cnt = off1 - off0;
    const int grid = static_cast<int>((cnt + 255u) / 256u);
    pf_stage_slab_clear_kernel<<<grid < 32 ? grid : 32, 256, 0, stream>>>(kv, off0, cnt);
}

}  // namespace bfuzed
