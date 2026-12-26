#pragma once
// Tensor Core mma.sync.aligned.m16n8k16 routed-expert kernels (gate/up + down)
// unified over CodecTileLoader<C> (weights/codec_tiles.cuh).
//
// Swap-AB orientation (matches window/mma_frag.cuh):
//   A = 16 weight rows x 16 K  (BF16, row-major in XOR-swizzled SMEM, loaded via ldmatrix.x4)
//   B = 8 batch rows x 16 K    (BF16, col-major in MMA = fixed batch slot g in 0..7; inactive rows zero-padded)
//   D = C + A * B              (FP32, 16 output rows x 8 batch rows)
//
// I1 invariance (non-negotiable):
//   - Every active expert group executes the EXACT same arithmetic path regardless of T or popc(row_mask).
//   - Active batch row t always occupies MMA column t; inactive columns carry 0.0f (0x0000). A window of more than 8 rows runs in tiles of
//     8 rows: a group computes one tile (ExpertGroup::tile), its rows 8 * tile + t in column t.
//   - Cross-warp reduction in SMEM sums warps 0..kWarps-1 in fixed ascending order.
//   - Empty groups (row_mask & ((1u << T) - 1u)) == 0 are filtered out before work dispatch (never __trap()).
#include "cache/expert_pool.hpp"
#include "bfuzed_format.hpp"
#include "weights/codec_tiles.cuh"
#include "window/mma_frag.cuh"
#include "window/pdl_mask.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace bfuzed {
namespace expmma {
inline constexpr uint32_t kGuTiles = (kExpertGuRows / 2u) / 8u;   // 64 tiles of (8 gate + 8 up = 16 M rows)
inline constexpr uint32_t kDnTiles = kExpertDnRows / 16u;         // 128 tiles of 16 output rows (8 pages of 2 rows x 512 K)

// 1 CTA per tile, 1 warp per page -> 32 warps/SM (1024 thr/SM, 64 regs cap, 0 spills across sm_86/89/120).
// Unioning s_A and s_red keeps SMEM at 32.8 KB (GU, 2 blk/SM) and 16.4 KB (DN, 4 blk/SM), preserving L1 capacity.
inline constexpr int kGuWarps = 16;
inline constexpr int kGuThreads = kGuWarps * 32;
inline constexpr int kGuMinBlocks = 2;

inline constexpr int kDnWarps = 8;
inline constexpr int kDnThreads = kDnWarps * 32;
inline constexpr int kDnMinBlocks = 4;

static __constant__ uint32_t c_pdl_mask = kPdlDefault;

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Conflict-free 16-byte (uint4) chunk swizzle for both warp-decode writes (c = 4*lane + i) and ldmatrix.x4 reads.
__device__ __forceinline__ uint32_t swiz_chunk(uint32_t r, uint32_t c) {
    return c ^ ((c >> 3) & 3u) ^ (r & 7u);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "r"(addr));
#else
    (void)smem_ptr;
    a0 = a1 = a2 = a3 = 0u;
#endif
}

__device__ __forceinline__ uint32_t pack_bf16x2_fast(float x0, float x1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(x0), "f"(x1));
    return out;
#else
    return mma::pack_bf16x2_rn(x0, x1);
#endif
}

// Warp 0 finds the `target_idx`-th active group for `phase` (filtering out empty row_mask == 0) via hardware __fns.
__device__ __forceinline__ int find_active_group_warp(const ExpertGroup* __restrict__ groups, int n_all, int phase,
                                                      uint32_t valid_mask, uint32_t target_idx, uint32_t lane) {
    const bool a = static_cast<int>(lane) < n_all && __ldg(&groups[lane].phase) == phase &&
                   ((__ldg(&groups[lane].row_mask) & valid_mask) != 0u);
    const bool b = static_cast<int>(lane + 32u) < n_all && __ldg(&groups[lane + 32u].phase) == phase &&
                   ((__ldg(&groups[lane + 32u].row_mask) & valid_mask) != 0u);
    const uint32_t ma = __ballot_sync(0xFFFFFFFFu, a);
    const uint32_t mb = __ballot_sync(0xFFFFFFFFu, b);
    const uint32_t na = __popc(ma);
    if (target_idx < na) {
        return static_cast<int>(__fns(ma, 0u, static_cast<int>(target_idx + 1u)));
    }
    const uint32_t rem = target_idx - na;
    if (rem < static_cast<uint32_t>(__popc(mb))) {
        return 32 + static_cast<int>(__fns(mb, 0u, static_cast<int>(rem + 1u)));
    }
    return -1;
}

// A window of more than 8 rows (the wide plan, cache/plan_body.cuh): the group of CTA `grp_idx` of `phase` read from the plan's layout,
// phase 0 at [0, n_groups[0]) and phase 1 after it (g = blockIdx.y), and the window rows of its 8-row tile
// (row_base = 8 x the group's tile, valid_mask = the tile's rows < T). -1: no group to compute. (A window of <= 8 rows keeps the ballot
// search of find_active_group_warp: the kernels' narrow instances are the code they always were.)
__device__ __forceinline__ int wide_group(const ExpertGroup* __restrict__ groups, const int32_t* __restrict__ n_groups, int phase, int T,
                                          uint32_t grp_idx, uint32_t& valid_mask, uint32_t& row_base) {
    const int g_id = (phase != 0 ? n_groups[0] : 0) + static_cast<int>(grp_idx);
    const ExpertGroup* const g = groups + g_id;
    row_base = static_cast<uint32_t>(__ldg(&g->tile)) * 8u;
    const int rest = T - static_cast<int>(row_base);
    valid_mask = rest >= 8 ? 0xFFu : (rest > 0 ? ((1u << rest) - 1u) : 0u);
    return (__ldg(&g->phase) == phase && (__ldg(&g->row_mask) & valid_mask) != 0u) ? g_id : -1;
}
// Offsets of a tile's rows in the activations ([T][2048]), the gate/up -> down intermediate ([T][8][512]) and the parts ([T][8][2048]).
inline constexpr uint32_t kRowX = kExpertGuCols, kRowMid = 8u * 512u, kRowParts = 8u * 2048u;

// ------------------------------------------------------------------------------------------------
// Gate/Up + SiLU MMA kernel (1 CTA = 1 tile: 8 gate + 8 up rows, K = 2048 = 2 halves of 1024)
// ------------------------------------------------------------------------------------------------
union SharedGu {
    uint4 A[16][128];          // 32,768 B: 16 rows x 1024 BF16 (swizzled uint4 chunks)
    float4 red[kGuWarps][32];  //  8,192 B: cross-warp FP32 accumulator reduction
};
union SharedDn {
    uint4 A[16][64];           // 16,384 B: 16 rows x 512 BF16 (swizzled uint4 chunks)
    float4 red[kDnWarps][32];  //  4,096 B: cross-warp FP32 accumulator reduction
};

// The work of one gate/up CTA on a Dict3B-paged matrix: everything after the group lookup, up to and including the epilogue. `gu` = the gate_up blob
// (Dict3B page layout) of the group `gptr`. Used by gu_mma_kernel and by the lossless-matrix branch of the quantized-level kernel (expert_q.cuh).
template <TileCodec C, bool SplitBf16x2>
__device__ __forceinline__ void gu_mma_tile(SharedGu& smem, const ExpertGroup* __restrict__ gptr, const void* __restrict__ gu, uint32_t tile_m,
                                            uint32_t valid_mask, const float* __restrict__ x, uint16_t* __restrict__ mid_hi,
                                            uint16_t* __restrict__ mid_lo) {
    using Loader = CodecTileLoader<C>;
    static_assert(Loader::kTileK == 1024 && Loader::kWords == 16, "gu_mma_kernel expects 1024-elem page tile codec");
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    // Half 0 (K = 0..1023): load + decode -> smem.A, barrier, then preload Half 1 into `regs` while 4 Half-0 MMAs run
    typename Loader::Regs regs;
    {
        const uint32_t row_in_gu = (warp < 8u) ? (tile_m * 8u + warp) : (512u + tile_m * 8u + (warp - 8u));
        const typename Loader::Blob b = Loader::parse(gu, kExpertGuRows, kExpertGuCols);
        Loader::load(b, row_in_gu << 1, lane, regs);
        uint32_t w[Loader::kWords];
        Loader::decode_bf16x2_tile(b, regs, lane, w);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t c = (lane << 2) + static_cast<uint32_t>(i);
            smem.A[warp][swiz_chunk(warp, c)] = make_uint4(w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]);
        }
        __syncthreads();
        Loader::load(b, (row_in_gu << 1) | 1u, lane, regs);
    }

    const uint32_t rmask = static_cast<uint32_t>(__ldg(&gptr->row_mask)) & valid_mask;
    const uint32_t g = lane >> 2;
    const uint32_t q = lane & 3u;
    const uint32_t m_row = lane & 15u;
    const uint32_t k_half_bit = lane >> 4;
    const bool g_active = ((rmask >> g) & 1u) != 0u;
    const uint32_t k16_base = warp * 4u;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    {
        const float* const x_row_g = x + static_cast<size_t>(g) * kExpertGuCols;
#pragma unroll
        for (uint32_t s = 0; s < 4u; ++s) {
            const uint32_t k16 = k16_base + s;
            const uint32_t c = (k16 << 1) | k_half_bit;
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &smem.A[m_row][swiz_chunk(m_row, c)]);

            uint32_t b0_hi = 0u, b1_hi = 0u, b0_lo = 0u, b1_lo = 0u;
            if (g_active) {
                const uint32_t k0 = (k16 << 4) + (q << 1);
                const float2 v0 = __ldg(reinterpret_cast<const float2*>(x_row_g + k0));
                const float2 v1 = __ldg(reinterpret_cast<const float2*>(x_row_g + k0 + 8u));
                if constexpr (SplitBf16x2) {
                    mma::pack_split_bf16x2(v0.x, v0.y, b0_hi, b0_lo);
                    mma::pack_split_bf16x2(v1.x, v1.y, b1_hi, b1_lo);
                } else {
                    b0_hi = pack_bf16x2_fast(v0.x, v0.y);
                    b1_hi = pack_bf16x2_fast(v1.x, v1.y);
                }
            }
            mma::m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_hi, b1_hi, d0, d1, d2, d3);
            if constexpr (SplitBf16x2) {
                mma::m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_lo, b1_lo, d0, d1, d2, d3);
            }
        }
    }
    __syncthreads();

    // Half 1 (K = 1024..2047): decode preloaded `regs` -> smem.A (`regs` is now dead!), run 4 MMAs
    {
        const typename Loader::Blob b = Loader::parse(gu, kExpertGuRows, kExpertGuCols);
        uint32_t w[Loader::kWords];
        Loader::decode_bf16x2_tile(b, regs, lane, w);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t c = (lane << 2) + static_cast<uint32_t>(i);
            smem.A[warp][swiz_chunk(warp, c)] = make_uint4(w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]);
        }
    }
    __syncthreads();

    {
        const float* const x_row_g = x + static_cast<size_t>(g) * kExpertGuCols + 1024u;
#pragma unroll
        for (uint32_t s = 0; s < 4u; ++s) {
            const uint32_t k16 = k16_base + s;
            const uint32_t c = (k16 << 1) | k_half_bit;
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &smem.A[m_row][swiz_chunk(m_row, c)]);

            uint32_t b0_hi = 0u, b1_hi = 0u, b0_lo = 0u, b1_lo = 0u;
            if (g_active) {
                const uint32_t k0 = (k16 << 4) + (q << 1);
                const float2 v0 = __ldg(reinterpret_cast<const float2*>(x_row_g + k0));
                const float2 v1 = __ldg(reinterpret_cast<const float2*>(x_row_g + k0 + 8u));
                if constexpr (SplitBf16x2) {
                    mma::pack_split_bf16x2(v0.x, v0.y, b0_hi, b0_lo);
                    mma::pack_split_bf16x2(v1.x, v1.y, b1_hi, b1_lo);
                } else {
                    b0_hi = pack_bf16x2_fast(v0.x, v0.y);
                    b1_hi = pack_bf16x2_fast(v1.x, v1.y);
                }
            }
            mma::m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_hi, b1_hi, d0, d1, d2, d3);
            if constexpr (SplitBf16x2) {
                mma::m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_lo, b1_lo, d0, d1, d2, d3);
            }
        }
    }
    __syncthreads();

    smem.red[warp][lane] = make_float4(d0, d1, d2, d3);
    __syncthreads();

    if (warp == 0u) {
        float sg0 = 0.0f, sg1 = 0.0f, su0 = 0.0f, su1 = 0.0f;
#pragma unroll 4
        for (int w = 0; w < kGuWarps; ++w) {
            const float4 v = smem.red[w][lane];
            sg0 += v.x;
            sg1 += v.y;
            su0 += v.z;
            su1 += v.w;
        }
        const uint32_t inter_row = tile_m * 8u + g;
        const uint32_t col0 = q << 1;
        const uint32_t col1 = col0 | 1u;
        if ((rmask >> col0) & 1u) {
            const float val = (sg0 / (1.0f + __expf(-sg0))) * su0;
            const uint32_t out_off = (col0 * 8u + static_cast<uint32_t>(__ldg(&gptr->slot_k[col0]))) * 512u + inter_row;
            if constexpr (SplitBf16x2) {
                uint16_t hi, lo;
                mma::split_fp32_to_bf16x2(val, hi, lo);
                mid_hi[out_off] = hi;
                mid_lo[out_off] = lo;
            } else {
                mid_hi[out_off] = __bfloat16_as_ushort(__float2bfloat16_rn(val));
            }
        }
        if ((rmask >> col1) & 1u) {
            const float val = (sg1 / (1.0f + __expf(-sg1))) * su1;
            const uint32_t out_off = (col1 * 8u + static_cast<uint32_t>(__ldg(&gptr->slot_k[col1]))) * 512u + inter_row;
            if constexpr (SplitBf16x2) {
                uint16_t hi, lo;
                mma::split_fp32_to_bf16x2(val, hi, lo);
                mid_hi[out_off] = hi;
                mid_lo[out_off] = lo;
            } else {
                mid_hi[out_off] = __bfloat16_as_ushort(__float2bfloat16_rn(val));
            }
        }
    }
}

template <TileCodec C, bool SplitBf16x2, bool WIDE = false>
__global__ void __launch_bounds__(kGuThreads, kGuMinBlocks)
gu_mma_kernel(const ExpertGroup* __restrict__ groups, const int32_t* __restrict__ n_groups, int phase, int T,
              const float* __restrict__ x, uint16_t* __restrict__ mid_hi, uint16_t* __restrict__ mid_lo) {
    __shared__ SharedGu smem;
    __shared__ int s_grp;

    pdl_wait();   // planner (win_router_plan) has finalized groups & n_groups
    const bool late_trig = (c_pdl_mask & kPdlGuLateTrig) != 0u;
    if (!late_trig) pdl_trigger();

    const int ng_p = n_groups[phase];
    if constexpr (WIDE) {   // a window of more than 8 rows: a loop over (group, tile) items, each one 8-row tile of one group, the work of a narrow CTA
        const uint32_t n_work = ng_p > 0 ? static_cast<uint32_t>(ng_p) * kGuTiles : 0u;
        for (uint32_t w = blockIdx.x; w < n_work; w += gridDim.x) {
            uint32_t valid_mask = 0u, row_base = 0u;
            const int g_id = wide_group(groups, n_groups, phase, T, w / kGuTiles, valid_mask, row_base);
            if (g_id >= 0) {
                const ExpertGroup* const gptr = groups + g_id;
                gu_mma_tile<C, SplitBf16x2>(smem, gptr, gptr->gu, w & (kGuTiles - 1u), valid_mask, x + row_base * kRowX,
                                            mid_hi + row_base * kRowMid, SplitBf16x2 ? mid_lo + row_base * kRowMid : nullptr);
            }
            __syncthreads();   // the shared tile (A and red share it) is the next item's
        }
        if (late_trig) pdl_trigger();
        return;
    }
    const uint32_t grp_idx = blockIdx.x / kGuTiles;
    if (ng_p <= 0 || grp_idx >= static_cast<uint32_t>(ng_p)) {
        if (late_trig) pdl_trigger();
        return;
    }

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t valid_mask = (1u << static_cast<uint32_t>(T)) - 1u;

    if (warp == 0u) {
        const int gid = find_active_group_warp(groups, n_groups[0] + n_groups[1], phase, valid_mask, grp_idx, lane);
        if (lane == 0u) s_grp = gid;
    }
    __syncthreads();

    const int g_id = s_grp;
    if (g_id < 0) {
        if (late_trig) pdl_trigger();
        return;
    }

    const ExpertGroup* const gptr = groups + g_id;
    gu_mma_tile<C, SplitBf16x2>(smem, gptr, gptr->gu, blockIdx.x & (kGuTiles - 1u), valid_mask, x, mid_hi, mid_lo);

    if (late_trig) pdl_trigger();
}

// ------------------------------------------------------------------------------------------------
// Down Projection MMA kernel (1 CTA = 1 tile: 16 output rows x 512 K = 8 pages, 1 warp per page)
//   Entire load + decode into smem.A happens BEFORE pdl_wait() (100% independent of gate/up `mid`).
// ------------------------------------------------------------------------------------------------
// The work of one down CTA on a Dict3B-paged matrix: everything after the group lookup, up to and including the epilogue (the page decode runs
// BEFORE pdl_wait, the pdl_wait itself is inside). `dn` = the down blob of the group `gptr`.
template <TileCodec C, bool SplitBf16x2>
__device__ __forceinline__ void dn_mma_tile(SharedDn& smem, const ExpertGroup* __restrict__ gptr, const void* __restrict__ dn, uint32_t tile_m,
                                            uint32_t valid_mask, float* __restrict__ parts, const uint16_t* __restrict__ mid_hi,
                                            const uint16_t* __restrict__ mid_lo) {
    using Loader = CodecTileLoader<C>;
    static_assert(Loader::kTileK == 1024 && Loader::kWords == 16, "dn_mma_kernel expects 1024-elem page tile codec");
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    // Load + decode all 8 pages into smem.A BEFORE pdl_wait() (zero dependency on gate/up `mid`!)
    {
        const typename Loader::Blob b = Loader::parse(dn, kExpertDnRows, kExpertDnCols);
        typename Loader::Regs regs;
        Loader::load(b, tile_m * 8u + warp, lane, regs);
        uint32_t w[Loader::kWords];
        Loader::decode_bf16x2_tile(b, regs, lane, w);
        const uint32_t r = (warp << 1) | (lane >> 4);
        const uint32_t l16 = lane & 15u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t c = (l16 << 2) + static_cast<uint32_t>(i);
            smem.A[r][swiz_chunk(r, c)] = make_uint4(w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]);
        }
    }
    __syncthreads();

    pdl_wait();   // gate/up has completed writing mid_hi / mid_lo

    const uint32_t rmask = static_cast<uint32_t>(__ldg(&gptr->row_mask)) & valid_mask;
    const uint32_t g = lane >> 2;
    const uint32_t q = lane & 3u;
    const uint32_t m_row = lane & 15u;
    const uint32_t k_half_bit = lane >> 4;
    const bool g_active = ((rmask >> g) & 1u) != 0u;
    const uint32_t slot_off_pairs = g_active ? ((g * 8u + static_cast<uint32_t>(__ldg(&gptr->slot_k[g]))) * 256u) : 0u;
    const uint32_t* const mg_hi = reinterpret_cast<const uint32_t*>(mid_hi) + slot_off_pairs;
    const uint32_t* const mg_lo = SplitBf16x2 ? (reinterpret_cast<const uint32_t*>(mid_lo) + slot_off_pairs) : nullptr;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    // 32 MMA steps over K=512 split across 8 warps -> 4 contiguous K16 steps per warp
    const uint32_t k16_base = warp * 4u;
#pragma unroll
    for (uint32_t s = 0; s < 4u; ++s) {
        const uint32_t k16 = k16_base + s;
        const uint32_t c = (k16 << 1) | k_half_bit;
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, &smem.A[m_row][swiz_chunk(m_row, c)]);

        uint32_t b0_hi = 0u, b1_hi = 0u, b0_lo = 0u, b1_lo = 0u;
        if (g_active) {
            const uint32_t idx = (k16 << 3) + q;
            b0_hi = __ldg(mg_hi + idx);
            b1_hi = __ldg(mg_hi + idx + 4u);
            if constexpr (SplitBf16x2) {
                b0_lo = __ldg(mg_lo + idx);
                b1_lo = __ldg(mg_lo + idx + 4u);
            }
        }
        mma::m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_hi, b1_hi, d0, d1, d2, d3);
        if constexpr (SplitBf16x2) {
            mma::m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_lo, b1_lo, d0, d1, d2, d3);
        }
    }
    __syncthreads();

    smem.red[warp][lane] = make_float4(d0, d1, d2, d3);
    __syncthreads();

    if (warp == 0u) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int w = 0; w < kDnWarps; ++w) {
            const float4 v = smem.red[w][lane];
            s0 += v.x;
            s1 += v.y;
            s2 += v.z;
            s3 += v.w;
        }
        const uint32_t row0 = tile_m * 16u + g;
        const uint32_t col0 = q << 1;
        const uint32_t col1 = col0 | 1u;
        if ((rmask >> col0) & 1u) {
            const uint32_t base0 = (col0 * 8u + static_cast<uint32_t>(__ldg(&gptr->slot_k[col0]))) * 2048u + row0;
            parts[base0] = s0;
            parts[base0 + 8u] = s2;
        }
        if ((rmask >> col1) & 1u) {
            const uint32_t base1 = (col1 * 8u + static_cast<uint32_t>(__ldg(&gptr->slot_k[col1]))) * 2048u + row0;
            parts[base1] = s1;
            parts[base1 + 8u] = s3;
        }
    }
}

template <TileCodec C, bool SplitBf16x2, bool WIDE = false>
__global__ void __launch_bounds__(kDnThreads, kDnMinBlocks)
dn_mma_kernel(const ExpertGroup* __restrict__ groups, const int32_t* __restrict__ n_groups, int phase, int T,
              float* __restrict__ parts, const uint16_t* __restrict__ mid_hi, const uint16_t* __restrict__ mid_lo) {
    __shared__ SharedDn smem;
    __shared__ int s_grp;

    const int ng_p = n_groups[phase];
    if constexpr (WIDE) {   // a window of more than 8 rows: a loop over (group, tile) items (the decode of each runs before its pdl_wait: a no-op after the first)
        const uint32_t n_work = ng_p > 0 ? static_cast<uint32_t>(ng_p) * kDnTiles : 0u;
        for (uint32_t w = blockIdx.x; w < n_work; w += gridDim.x) {
            uint32_t valid_mask = 0u, row_base = 0u;
            const int g_id = wide_group(groups, n_groups, phase, T, w / kDnTiles, valid_mask, row_base);
            if (g_id >= 0) {
                const ExpertGroup* const gptr = groups + g_id;
                dn_mma_tile<C, SplitBf16x2>(smem, gptr, gptr->dn, w & (kDnTiles - 1u), valid_mask, parts + row_base * kRowParts,
                                            mid_hi + row_base * kRowMid, SplitBf16x2 ? mid_lo + row_base * kRowMid : nullptr);
            }
            __syncthreads();
        }
        pdl_wait();
        return;
    }
    const uint32_t grp_idx = blockIdx.x / kDnTiles;
    if (ng_p <= 0 || grp_idx >= static_cast<uint32_t>(ng_p)) {
        pdl_wait();
        return;
    }

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t valid_mask = (1u << static_cast<uint32_t>(T)) - 1u;

    if (warp == 0u) {
        const int gid = find_active_group_warp(groups, n_groups[0] + n_groups[1], phase, valid_mask, grp_idx, lane);
        if (lane == 0u) s_grp = gid;
    }
    __syncthreads();

    const int g_id = s_grp;
    if (g_id < 0) {
        pdl_wait();
        return;
    }

    const ExpertGroup* const gptr = groups + g_id;
    dn_mma_tile<C, SplitBf16x2>(smem, gptr, gptr->dn, blockIdx.x & (kDnTiles - 1u), valid_mask, parts, mid_hi, mid_lo);
}

}  // namespace expmma
}  // namespace bfuzed
