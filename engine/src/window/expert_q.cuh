#pragma once
// Routed-expert kernels of the quantized levels (file codec 5): the Tensor-Core kernels of expert_mma.cuh with ONE change - the page decode ->
// shared-memory write -> ldmatrix path is replaced by a decode straight into the mma.m16n8k16 A-fragment registers (expert_q_loader.cuh).
// CTA tiling, warp -> k16 assignment, PDL, epilogue and the per-output accumulation order are those of gu_mma_kernel / dn_mma_kernel, so every
// output keeps its summation order (the arithmetic of the expert role).
//
// A matrix whose blob header says mode 2 (lossless Dict3B matrix of a quantized-level file, the Dict3B blob at byte 272) takes a per-matrix
// (CTA-uniform) branch into the unchanged Dict3B staged path of expert_mma.cuh, kept __noinline__ so it does not raise the register pressure of
// the register-direct path.
#include "window/expert_mma.cuh"
#include "window/expert_q_loader.cuh"

namespace bfuzed {
namespace expq {
using namespace expmma;

// Lossless (mode 2) matrices: the Dict3B staged path on the blob that follows the 272-byte header.
static __device__ __noinline__ void gu_lossless_tile(const ExpertGroup* __restrict__ gptr, const uint8_t* __restrict__ gu, uint32_t tile_m,
                                                     uint32_t valid_mask, const float* __restrict__ x, uint16_t* __restrict__ mid_hi) {
    __shared__ SharedGu smem;
    gu_mma_tile<TileCodec::Dict3B, false>(smem, gptr, gu + kBlobHeaderBytes, tile_m, valid_mask, x, mid_hi, nullptr);
}
static __device__ __noinline__ void dn_lossless_tile(const ExpertGroup* __restrict__ gptr, const uint8_t* __restrict__ dn, uint32_t tile_m,
                                                     uint32_t valid_mask, float* __restrict__ parts, const uint16_t* __restrict__ mid_hi) {
    __shared__ SharedDn smem;
    dn_mma_tile<TileCodec::Dict3B, false>(smem, gptr, dn + kBlobHeaderBytes, tile_m, valid_mask, parts, mid_hi, nullptr);
}

// ------------------------------------------------------------------------------------------------
// Gate/Up + SiLU (1 CTA = 1 tile: 8 gate + 8 up rows, K = 2048 = 2 units of 64 columns per warp: columns 64 w and 1024 + 64 w)
// ------------------------------------------------------------------------------------------------
// The work of one gate/up CTA: tile `tile_m` of the group gptr, rows of x / mid_hi as given (a wide window passes its tile's rows).
__device__ __forceinline__ void gu_q_item(float4 (&red)[kGuWarps][32], const ExpertGroup* __restrict__ gptr, uint32_t tile_m, uint32_t valid_mask,
                                          const float* __restrict__ x, uint16_t* __restrict__ mid_hi) {
    using Loader = QGuLoader;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gu_mode = blob_mode(gptr->gu);
    if (gu_mode == 3u) return;   // EXL3 role (CTA-uniform): the kernels of window/x2_exl3.cuh compute it
    if (gu_mode == 2u) {         // lossless matrix (CTA-uniform)
        gu_lossless_tile(gptr, gptr->gu, tile_m, valid_mask, x, mid_hi);
        return;
    }

    const uint32_t g = lane >> 2;
    const uint32_t q = lane & 3u;
    const typename Loader::Blob b = Loader::parse(gptr->gu);

    typename Loader::Regs cur, nxt;
    Loader::load(b, (tile_m << 5) | (warp << 1), lane, cur);
    Loader::load(b, (tile_m << 5) | (warp << 1) | 1u, lane, nxt);

    const float rs = __ldg(Loader::rowstep(b) + tile_m * 8u + g);   // the gate row g and the up row g + 8 of the tile share rowstep[row % 512]
    const float4* const fs4 = Loader::fast_scale4(b);

    const uint32_t rmask = static_cast<uint32_t>(__ldg(&gptr->row_mask)) & valid_mask;
    const bool g_active = ((rmask >> g) & 1u) != 0u;
    const float* const x_row_g = x + static_cast<size_t>(g) * kExpertGuCols;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll 1
    for (uint32_t h = 0; h < 2u; ++h) {
        const uint32_t col0 = (h << 10) + (warp << 6);
        const float4* const sp = fs4 + 4u * (col0 >> 4) + q;
        auto st = [&](int s, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
            uint32_t b0_hi = 0u, b1_hi = 0u;
            if (g_active) {
                const uint32_t k0 = col0 + (static_cast<uint32_t>(s) << 4) + (q << 1);
                const float2 v0 = __ldg(reinterpret_cast<const float2*>(x_row_g + k0));
                const float2 v1 = __ldg(reinterpret_cast<const float2*>(x_row_g + k0 + 8u));
                b0_hi = pack_bf16x2_fast(v0.x, v0.y);
                b1_hi = pack_bf16x2_fast(v1.x, v1.y);
            }
            mma::m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_hi, b1_hi, d0, d1, d2, d3);
        };
        Loader::decode_unit(b, cur, lane, col0, rs, sp, st);
        cur = nxt;
    }

    red[warp][lane] = make_float4(d0, d1, d2, d3);
    __syncthreads();

    if (warp == 0u) {
        float sg0 = 0.0f, sg1 = 0.0f, su0 = 0.0f, su1 = 0.0f;
#pragma unroll 4
        for (int w = 0; w < kGuWarps; ++w) {
            const float4 v = red[w][lane];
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
            mid_hi[out_off] = __bfloat16_as_ushort(__float2bfloat16_rn(val));
        }
        if ((rmask >> col1) & 1u) {
            const float val = (sg1 / (1.0f + __expf(-sg1))) * su1;
            const uint32_t out_off = (col1 * 8u + static_cast<uint32_t>(__ldg(&gptr->slot_k[col1]))) * 512u + inter_row;
            mid_hi[out_off] = __bfloat16_as_ushort(__float2bfloat16_rn(val));
        }
    }

}

template <bool WIDE = false>   // WIDE: a window of more than 8 rows, a loop over (group, 8-row tile) items (window/expert_mma.cuh wide_group)
__global__ void __launch_bounds__(kGuThreads, kGuMinBlocks)
gu_q_kernel(const ExpertGroup* __restrict__ groups, const int32_t* __restrict__ n_groups, int phase, int T,
            const float* __restrict__ x, uint16_t* __restrict__ mid_hi, uint16_t* __restrict__ /*mid_lo*/) {
    __shared__ float4 red[kGuWarps][32];
    __shared__ int s_grp;

    pdl_wait();
    const bool late_trig = (c_pdl_mask & kPdlGuLateTrig) != 0u;
    if (!late_trig) pdl_trigger();

    const int ng_p = n_groups[phase];
    if constexpr (WIDE) {
        const uint32_t n_work = ng_p > 0 ? static_cast<uint32_t>(ng_p) * kGuTiles : 0u;
        for (uint32_t w = blockIdx.x; w < n_work; w += gridDim.x) {
            uint32_t valid_mask = 0u, row_base = 0u;
            const int g_id = wide_group(groups, n_groups, phase, T, w / kGuTiles, valid_mask, row_base);
            if (g_id >= 0) gu_q_item(red, groups + g_id, w & (kGuTiles - 1u), valid_mask, x + row_base * kRowX, mid_hi + row_base * kRowMid);
            __syncthreads();   // red is the next item's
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
    gu_q_item(red, groups + g_id, blockIdx.x & (kGuTiles - 1u), valid_mask, x, mid_hi);

    if (late_trig) pdl_trigger();
}

// ------------------------------------------------------------------------------------------------
// Down projection (1 CTA = 16 output rows x 512 K = 8 units of 64 columns, one per warp); decode before pdl_wait as the engine kernel does
// ------------------------------------------------------------------------------------------------
// The work of one down CTA: tile `tile_m` of the group gptr (its decode before pdl_wait), rows of parts / mid_hi as given.
__device__ __forceinline__ void dn_q_item(float4 (&red)[kDnWarps][32], const ExpertGroup* __restrict__ gptr, uint32_t tile_m, uint32_t valid_mask,
                                          float* __restrict__ parts, const uint16_t* __restrict__ mid_hi) {
    using Loader = QDnLoader;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t dn_mode = blob_mode(gptr->dn);
    if (dn_mode == 3u) {   // EXL3 role (CTA-uniform): the kernels of window/x2_exl3.cuh compute it
        pdl_wait();
        return;
    }
    if (dn_mode == 2u) {   // lossless matrix (CTA-uniform)
        dn_lossless_tile(gptr, gptr->dn, tile_m, valid_mask, parts, mid_hi);
        return;
    }

    const uint32_t g = lane >> 2;
    const uint32_t q = lane & 3u;

    uint32_t A[16];
    {
        const typename Loader::Blob b = Loader::parse(gptr->dn);
        typename Loader::Regs r;
        Loader::load(b, (tile_m << 3) | warp, lane, r);
        const uint32_t col0 = warp << 6;
        const float4* const sp = Loader::fast_scale4(b) + 4u * (col0 >> 4) + q;
        auto st = [&](int s, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
            A[4 * s] = a0; A[4 * s + 1] = a1; A[4 * s + 2] = a2; A[4 * s + 3] = a3;
        };
        const float rs0 = __ldg(Loader::rowstep(b));   // rowstep[0]: only the generic path of an inexact unit uses it
        Loader::decode_unit(b, r, lane, col0, rs0, sp, st);
    }

    pdl_wait();

    const uint32_t rmask = static_cast<uint32_t>(__ldg(&gptr->row_mask)) & valid_mask;
    const bool g_active = ((rmask >> g) & 1u) != 0u;
    const uint32_t slot_off_pairs = g_active ? ((g * 8u + static_cast<uint32_t>(__ldg(&gptr->slot_k[g]))) * 256u) : 0u;
    const uint32_t* const mg_hi = reinterpret_cast<const uint32_t*>(mid_hi) + slot_off_pairs;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint32_t k16_base = warp * 4u;
#pragma unroll
    for (uint32_t s = 0; s < 4u; ++s) {
        const uint32_t k16 = k16_base + s;
        uint32_t b0_hi = 0u, b1_hi = 0u;
        if (g_active) {
            const uint32_t idx = (k16 << 3) + q;
            b0_hi = __ldg(mg_hi + idx);
            b1_hi = __ldg(mg_hi + idx + 4u);
        }
        mma::m16n8k16_bf16(d0, d1, d2, d3, A[4 * s], A[4 * s + 1], A[4 * s + 2], A[4 * s + 3], b0_hi, b1_hi, d0, d1, d2, d3);
    }

    red[warp][lane] = make_float4(d0, d1, d2, d3);
    __syncthreads();

    if (warp == 0u) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int w = 0; w < kDnWarps; ++w) {
            const float4 v = red[w][lane];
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

template <bool WIDE = false>   // WIDE: a window of more than 8 rows, a loop over (group, 8-row tile) items (window/expert_mma.cuh wide_group)
__global__ void __launch_bounds__(kDnThreads, kDnMinBlocks)
dn_q_kernel(const ExpertGroup* __restrict__ groups, const int32_t* __restrict__ n_groups, int phase, int T,
            float* __restrict__ parts, const uint16_t* __restrict__ mid_hi, const uint16_t* __restrict__ /*mid_lo*/) {
    __shared__ float4 red[kDnWarps][32];
    __shared__ int s_grp;

    const int ng_p = n_groups[phase];
    if constexpr (WIDE) {
        const uint32_t n_work = ng_p > 0 ? static_cast<uint32_t>(ng_p) * kDnTiles : 0u;
        for (uint32_t w = blockIdx.x; w < n_work; w += gridDim.x) {
            uint32_t valid_mask = 0u, row_base = 0u;
            const int g_id = wide_group(groups, n_groups, phase, T, w / kDnTiles, valid_mask, row_base);
            if (g_id >= 0) dn_q_item(red, groups + g_id, w & (kDnTiles - 1u), valid_mask, parts + row_base * kRowParts, mid_hi + row_base * kRowMid);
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
    dn_q_item(red, groups + g_id, blockIdx.x & (kDnTiles - 1u), valid_mask, parts, mid_hi);
}

}  // namespace expq
}  // namespace bfuzed
