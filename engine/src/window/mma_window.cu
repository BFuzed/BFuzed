// Tensor Core mma.sync.aligned.m16n8k16 dense/window GEMV, GDN out-proj, and shared gate/up.
//
// Swap-AB orientation (M=16 weight rows x N=8 batch rows, rows t >= T zero-padded, FP32 accumulate):
//   - I1 batch invariance: fixed grid, block, K-split, and warp-reduction order independent of T (T in 1..8).
//   - ONE arithmetic per op role, independent of the weight codec (section 2): the canonical K assignment / chain / tree is defined by the
//     register-direct raw kernel and shared through canon_mma; register-direct codecs (RawBf16, RawOrderBf16, Hcc13) decode their fragments
//     with CodecTileLoader<C>::decode_row_k16, page codecs (Dense16) stage a swizzled SMEM tile from the warp-collective page decode.
//   - Direct L1 activation loads for win_gemv and win_shared_gateup (0 bytes x SMEM).
//   - Interleaved M=8(gate)+8(up) tile for win_shared_gateup -> SiLU(gate)*up directly in registers.
//   - Clean fused RMSNorm*sigmoid(z) + MMA for win_gdn_outproj.
// Dispatch policy (dispatch_win_gemv): the dense GEMV of Dense16 / RawOrderBf16 stays on the SIMT page-order kernels (see there).
#include "window/mma_window.hpp"
#include "window/mma_frag.cuh"
#include "window/pdl_mask.hpp"
#include "weights/codec_tiles.cuh"
#include "weights/bq_dense4.cuh"
#include "model_loader.hpp"
#include "kv/kv_batch.hpp"

#include <cstdio>
#include <cstdlib>
#include "window/pdl.hpp"

namespace bfuzed {
namespace winmma {
namespace {
__constant__ uint32_t c_pdl_mask = kPdlDefault;

__device__ __forceinline__ void pdl_dep_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t ldv32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint2 ldv64(const void* p) {
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ uint4 ldv128(const void* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

// Non-blocking unconditional Dense16 page body load (no branch on r.nx -> zero stall before MMA!).
__device__ __forceinline__ void d16_load_body(const codec_tile::DictBlob& b, uint32_t tile, uint32_t lane,
                                              codec_tile::DictRegs& r) {
    const uint8_t* pg = b.base + b.off[tile];
    r.pg = pg;
    const uint2 hh = codec_tile::ld64(pg);
    r.h = hh.x;
    r.nx = hh.y & 0xFFFFu;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint2 v = codec_tile::ld64(pg + 8u + 32u * lane + 8u * i);
        r.sm[2 * i] = v.x;
        r.sm[2 * i + 1] = v.y;
    }
    const uint8_t* ip = pg + 1032u + 12u * lane;
    r.idw[0] = codec_tile::ld32(ip);
    r.idw[1] = codec_tile::ld32(ip + 4);
    r.idw[2] = codec_tile::ld32(ip + 8);
}

// Non-sinkable .cg variant of CodecTileLoader<Dense16>::load for PDL prologues (pre_loads_before_ACQBULK).
__device__ __forceinline__ void d16_load_v(const codec_tile::DictBlob& b, uint32_t tile, uint32_t lane,
                                           codec_tile::DictRegs& r) {
    const uint8_t* pg = b.base + ldv32(b.off + tile);
    r.pg = pg;
    const uint2 hh = ldv64(pg);
    r.h = hh.x;
    r.nx = hh.y & 0xFFFFu;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint2 v = ldv64(pg + 8u + 32u * lane + 8u * i);
        r.sm[2 * i] = v.x;
        r.sm[2 * i + 1] = v.y;
    }
    const uint8_t* ip = pg + 1032u + 12u * lane;
    r.idw[0] = ldv32(ip);
    r.idw[1] = ldv32(ip + 4);
    r.idw[2] = ldv32(ip + 8);
}

// Fixed-order 8-warp reduction of [8 warps][16 rows][8 cols] partials -> y[0..T-1][row0..row0+15].
// `writer` = this warp is one of the 8 canonical MMA warps (the 16-warp Dense16 kernels decode with 16 warps but run the MMA chains on
// warps 0..7 only, so the cross-warp tree is the one of the raw kernels). Every thread of the block must call it (it syncs).
__device__ __forceinline__ void reduce_8warps_store(float* s_red, uint32_t tid, uint32_t warp, uint32_t g, uint32_t q,
                                                    float d0, float d1, float d2, float d3,
                                                    float* __restrict__ y, int y_stride, uint32_t row0, int T, bool writer = true,
                                                    uint32_t nrows = 16u) {
    float* my_red = s_red + warp * 128u;
    if (writer) {
        my_red[g * 8u + 2u * q] = d0;
        my_red[g * 8u + 2u * q + 1u] = d1;
        my_red[(g + 8u) * 8u + 2u * q] = d2;
        my_red[(g + 8u) * 8u + 2u * q + 1u] = d3;
    }
    __syncthreads();

    if (tid < 128u) {
        const uint32_t m = tid >> 3;
        const uint32_t t = tid & 7u;
        if (static_cast<int>(t) < T && m < nrows) {
            const float s01 = s_red[0 * 128u + tid] + s_red[1 * 128u + tid];
            const float s23 = s_red[2 * 128u + tid] + s_red[3 * 128u + tid];
            const float s45 = s_red[4 * 128u + tid] + s_red[5 * 128u + tid];
            const float s67 = s_red[6 * 128u + tid] + s_red[7 * 128u + tid];
            y[static_cast<size_t>(t) * y_stride + row0 + m] = (s01 + s23) + (s45 + s67);
        }
    }
}

// Fixed-order 8-warp reduction for interleaved M=8(gate)+8(up) -> mid[t][row0+m] = silu(gate) * up.
__device__ __forceinline__ void reduce_8warps_gateup_store(float* s_red, uint32_t tid, uint32_t warp, uint32_t g, uint32_t q,
                                                           float d0, float d1, float d2, float d3,
                                                           float* __restrict__ mid, int mid_stride, uint32_t row0, int T,
                                                           bool writer = true) {
    float* my_red = s_red + warp * 128u;
    if (writer) {
        my_red[g * 8u + 2u * q] = d0;
        my_red[g * 8u + 2u * q + 1u] = d1;
        my_red[(g + 8u) * 8u + 2u * q] = d2;
        my_red[(g + 8u) * 8u + 2u * q + 1u] = d3;
    }
    __syncthreads();

    if (tid < 64u) {
        const uint32_t m = tid >> 3;   // 0..7
        const uint32_t t = tid & 7u;   // 0..7
        if (static_cast<int>(t) < T) {
            const uint32_t ig = tid;
            const uint32_t iu = tid + 64u;
            const float g01 = s_red[0 * 128u + ig] + s_red[1 * 128u + ig];
            const float g23 = s_red[2 * 128u + ig] + s_red[3 * 128u + ig];
            const float g45 = s_red[4 * 128u + ig] + s_red[5 * 128u + ig];
            const float g67 = s_red[6 * 128u + ig] + s_red[7 * 128u + ig];
            const float gate_v = (g01 + g23) + (g45 + g67);

            const float u01 = s_red[0 * 128u + iu] + s_red[1 * 128u + iu];
            const float u23 = s_red[2 * 128u + iu] + s_red[3 * 128u + iu];
            const float u45 = s_red[4 * 128u + iu] + s_red[5 * 128u + iu];
            const float u67 = s_red[6 * 128u + iu] + s_red[7 * 128u + iu];
            const float up_v = (u01 + u23) + (u45 + u67);

            mid[static_cast<size_t>(t) * mid_stride + row0 + m] = silu_f(gate_v) * up_v;
        }
    }
}

template <class K>
inline void launch_with_pdl(K kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t s, auto&&... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = s;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = bfuzed::pdl_supported() ? 1 : 0;
    cudaLaunchKernelEx(&cfg, kernel, args...);
}

// ============================================================================================================
// 1. Pre-pack helper (shared with the expert path)
// ============================================================================================================
template <bool SPLIT>
__global__ void __launch_bounds__(256)
prepack_x_bf16_kernel(const float* __restrict__ x, int T, int K, uint16_t* __restrict__ dst_hi,
                      uint16_t* __restrict__ dst_lo) {
    const int row = blockIdx.y;
    const int idx = (blockIdx.x * 256 + threadIdx.x) * 2;
    if (idx + 1 >= K) return;
    uint32_t hi = 0u, lo = 0u;
    if (row < T) {
        const float* xr = x + static_cast<size_t>(row) * K;
        if constexpr (SPLIT) {
            mma::pack_split_bf16x2(xr[idx], xr[idx + 1], hi, lo);
        } else {
            hi = mma::pack_bf16x2_rn(xr[idx], xr[idx + 1]);
        }
    }
    *reinterpret_cast<uint32_t*>(dst_hi + static_cast<size_t>(row) * K + idx) = hi;
    if constexpr (SPLIT) {
        *reinterpret_cast<uint32_t*>(dst_lo + static_cast<size_t>(row) * K + idx) = lo;
    }
}

// ============================================================================================================
// 2. THE canonical MMA arithmetic (one per op, independent of the weight codec) + the staged-tile supply for page codecs
// ============================================================================================================
// Canonical order of the dense GEMV (and shared gate/up), defined by the register-direct raw kernel:
//   * 16 weight rows (M) x 8 batch rows (N), FP32 accumulate, 8 MMA warps, warp w owns the 64-element chunks 64 w + 512 i (i ascending),
//   * in a chunk the thread (g = lane / 4, q = lane % 4) holds the 16 elements [chunk + 16 q, +16) of rows g and g + 8, and MMA step s
//     (0..3) consumes the K slots {16 q + 4 s + 0..3 : q = 0..3}: a0 = w0[2 s], a1 = w8[2 s], a2 = w0[2 s + 1], a3 = w8[2 s + 1],
//   * per-warp chain over chunks, then the fixed tree ((w0 + w1) + (w2 + w3)) + ((w4 + w5) + (w6 + w7)).
// A codec only decides HOW w0[8] / w8[8] reach the thread (decode_row_k16 straight from global memory for Raw* / Hcc13, or the page
// decode through a staged SMEM tile for Dense16); the MMA below is the single piece of arithmetic every kernel calls.
template <bool SPLIT>
__device__ __forceinline__ void canon_mma(float& d0, float& d1, float& d2, float& d3, const uint32_t (&w0)[8], const uint32_t (&w8)[8],
                                          int s, uint32_t bh0, uint32_t bh1, uint32_t bl0, uint32_t bl1) {
    mma::m16n8k16_bf16(d0, d1, d2, d3, w0[2 * s], w8[2 * s], w0[2 * s + 1], w8[2 * s + 1], bh0, bh1, d0, d1, d2, d3);
    if constexpr (SPLIT) {
        mma::m16n8k16_bf16(d0, d1, d2, d3, w0[2 * s], w8[2 * s], w0[2 * s + 1], w8[2 * s + 1], bl0, bl1, d0, d1, d2, d3);
    }
}

// One 64-element chunk of the GEMV: the 4 MMA steps with the activations of batch row g read straight from global memory
// (xr4 = &x[g][chunk + 16 q], null when row g >= T: its B operand is zero).
template <bool SPLIT>
__device__ __forceinline__ void canon_chunk_x(float& d0, float& d1, float& d2, float& d3, const uint32_t (&w0)[8], const uint32_t (&w8)[8],
                                              const float4* xr4, bool active_x) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint32_t bh0 = 0u, bh1 = 0u, bl0 = 0u, bl1 = 0u;
        if (active_x) {
            const float4 fv = __ldg(xr4 + s);
            if constexpr (SPLIT) {
                mma::pack_split_bf16x2(fv.x, fv.y, bh0, bl0);
                mma::pack_split_bf16x2(fv.z, fv.w, bh1, bl1);
            } else {
                bh0 = mma::pack_bf16x2_rn(fv.x, fv.y);
                bh1 = mma::pack_bf16x2_rn(fv.z, fv.w);
            }
        }
        canon_mma<SPLIT>(d0, d1, d2, d3, w0, w8, s, bh0, bh1, bl0, bl1);
    }
}

// Staged weight tile of the page codecs: 16 rows x 1024 elements = 128 chunks of 16 B per row. Chunk c of row r lives at slot
// (c & ~7) | ((c ^ (c >> 3) ^ r) & 7): conflict-free for the warp-wide page writes (lane l stores chunks 4 l .. 4 l + 3) and for the
// 16 B fragment reads (a quarter warp reads rows g, g + 1 at chunks base + 2 q).
__device__ __forceinline__ uint32_t tile_slot(uint32_t row, uint32_t c) { return row * 128u + ((c & ~7u) | ((c ^ (c >> 3) ^ row) & 7u)); }

// The 16 elements [off + 16 q, +16) of tile row `row` as the words w[0..7] (element order), `off` = the chunk's element offset in the page.
__device__ __forceinline__ void tile_fetch16(const uint4* s_w, uint32_t row, uint32_t off, uint32_t q, uint32_t (&w)[8]) {
    const uint32_t c0 = (off >> 3) + 2u * q;
    const uint4 a = s_w[tile_slot(row, c0)];
    const uint4 b = s_w[tile_slot(row, c0 + 1u)];
    w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w;
    w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
}

// Decode one page (one warp, warp-collective) from `cur` and store this lane's 32 elements as 4 chunks of row `row`, chunk base `c0`.
template <class L>
__device__ __forceinline__ void tile_store_page(uint4* s_w, const typename L::Blob& b, typename L::Regs& cur, uint32_t lane,
                                                uint32_t row, uint32_t c0) {
    cur.exw = (4u * lane < cur.nx) ? codec_tile::ld32(cur.pg + 1416u + 4u * lane) : 0u;
    uint32_t wd[16];
    L::decode_bf16x2_tile(b, cur, lane, wd);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        s_w[tile_slot(row, c0 + static_cast<uint32_t>(j))] = make_uint4(wd[4 * j], wd[4 * j + 1], wd[4 * j + 2], wd[4 * j + 3]);
    }
}

// Decode one page of a loader without the Dense16 exception-word prefetch (the codec-5 page source loads its own words).
template <class L>
__device__ __forceinline__ void tile_store_page_q(uint4* s_w, const typename L::Blob& b, const typename L::Regs& cur, uint32_t lane,
                                                  uint32_t row, uint32_t c0) {
    uint32_t wd[16];
    L::decode_bf16x2_tile(b, cur, lane, wd);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        s_w[tile_slot(row, c0 + static_cast<uint32_t>(j))] = make_uint4(wd[4 * j], wd[4 * j + 1], wd[4 * j + 2], wd[4 * j + 3]);
    }
}

// ============================================================================================================
// 3. Dense16 GEMV in the canonical order, 8 weight rows per block (the MMA tile is M = 16, rows 8..15 are zero: every output element of
//    an MMA is its own dot product, so the M tile height / the block's row count is NOT part of the numerics; only the K assignment,
//    the chain and the tree are). 8 warps: warp w decodes the page of row w (warp-collective CodecTileLoader<Dense16> decode into the
//    staged tile), then ALL 8 warps run the canonical chains (warp w: chunks 64 w + 512 i). COLS in {256, 512, 1024, 2048, 4096, 8192}.
// ============================================================================================================
template <int COLS, bool SPLIT>
__global__ void __launch_bounds__(256, 4)
d16_canon_kernel(const uint8_t* __restrict__ blob, const float* __restrict__ x, int x_stride, float* __restrict__ y, int y_stride,
                 int rows, int T) {
    constexpr int P = COLS >= 1024 ? COLS / 1024 : 1;          // pages per row
    constexpr int RPP = COLS >= 1024 ? 1 : 1024 / COLS;        // rows per page (cols 512 -> 2, 256 -> 4)
    constexpr uint32_t kLanesRow = 32u / RPP;                  // lanes per row of a page
    __shared__ __align__(16) uint4 s_w[8 * 128];               // 16 KB; reused as the 4 KB reduction buffer at the end
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;                            // 0..7
    const uint32_t g = lane >> 2;
    const uint32_t q = lane & 3u;
    const uint32_t row0 = blockIdx.x * 8u;
    const bool active_x = (static_cast<int>(g) < T);
    const float* xr = active_x ? (x + static_cast<size_t>(g) * x_stride) : nullptr;

    using L = CodecTileLoader<TileCodec::Dense16>;
    const L::Blob b = L::parse(blob, static_cast<uint32_t>(rows), static_cast<uint32_t>(COLS));
    const bool dec = (RPP == 1) || (warp < 8u / RPP);          // warps that decode a page
    uint32_t tile0 = 0u;
    if constexpr (RPP == 1) tile0 = (row0 + warp) * static_cast<uint32_t>(P);
    else tile0 = row0 / RPP + warp;

    // PDL consumer: the weight loads of page 0 are issued BEFORE griddepcontrol.wait, the activations are read only after.
    const bool pre = (c_pdl_mask & 16u) != 0u;
    if (!pre) pdl_dep_wait();
    L::Regs cur;
    if (dec) d16_load_v(b, tile0, lane, cur);
    pdl_dep_wait();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    uint32_t st_row = warp, st_c0 = 4u * lane;                 // smem row / chunk base of this lane's decoded elements
    if constexpr (RPP > 1) {
        st_row = warp * RPP + lane / kLanesRow;
        st_c0 = 4u * (lane & (kLanesRow - 1u));
    }
    const uint32_t w_zero[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};   // MMA rows 8..15 (no weights)

#pragma unroll 1
    for (int p = 0; p < P; ++p) {
        if (dec) tile_store_page<L>(s_w, b, cur, lane, st_row, st_c0);
        __syncthreads();
        // `cur` is dead: prefetch page p + 1 (unconditional body loads) while the MMA runs page p.
        if (dec && p + 1 < P) d16_load_body(b, tile0 + static_cast<uint32_t>(p + 1), lane, cur);

#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t off = warp * 64u + static_cast<uint32_t>(i) * 512u;   // chunk offset inside the page
            const uint32_t gc = static_cast<uint32_t>(p) * 1024u + off;          // chunk offset inside the row
            if (gc < static_cast<uint32_t>(COLS)) {
                uint32_t w0[8];
                tile_fetch16(s_w, g, off, q, w0);
                canon_chunk_x<SPLIT>(d0, d1, d2, d3, w0, w_zero, active_x ? reinterpret_cast<const float4*>(xr + gc + (q << 4)) : nullptr,
                                     active_x);
            }
        }
        if (p + 1 < P) __syncthreads();   // the next decode overwrites the tile
    }

    __syncthreads();
    reduce_8warps_store(reinterpret_cast<float*>(s_w), tid, warp, g, q, d0, d1, d2, d3, y, y_stride, row0, T, true, 8u);
}

// ============================================================================================================
// 3b. Dense16 shared gate/up [512, 2048] in the canonical order: a block = 8 intermediate rows, 16 warps decode (8 gate pages, 8 up
//     pages), warps 0..7 run the 8 chains with MMA rows g (gate) / g + 8 (up), epilogue silu(gate) * up. Not hit by the shipped file
//     (shared gate/up stored raw); kept for repacked files.
// ============================================================================================================
template <bool SPLIT>
__global__ void __launch_bounds__(512, 2)
d16_gateup_kernel(const uint8_t* __restrict__ blob_g, const uint8_t* __restrict__ blob_u, const float* __restrict__ x,
                  float* __restrict__ mid, int T) {
    constexpr int COLS = kHidden;
    constexpr int P = COLS / 1024;
    __shared__ __align__(16) uint4 s_w[16 * 128];              // 32 KB; reused as the 4 KB reduction buffer at the end
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;                            // 0..15: 0..7 gate rows, 8..15 up rows
    const uint32_t g = lane >> 2;
    const uint32_t q = lane & 3u;
    const uint32_t row0 = blockIdx.x * 8u;
    const bool active_x = (static_cast<int>(g) < T);
    const float* xr = active_x ? (x + static_cast<size_t>(g) * kHidden) : nullptr;

    using L = CodecTileLoader<TileCodec::Dense16>;
    const L::Blob b = L::parse(warp >= 8u ? blob_u : blob_g, static_cast<uint32_t>(kMoeInter), static_cast<uint32_t>(COLS));
    const uint32_t tile0 = (row0 + (warp & 7u)) * static_cast<uint32_t>(P);
    L::Regs cur;
    d16_load_body(b, tile0, lane, cur);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll 1
    for (int p = 0; p < P; ++p) {
        tile_store_page<L>(s_w, b, cur, lane, warp, 4u * lane);
        __syncthreads();
        if (p + 1 < P) d16_load_body(b, tile0 + static_cast<uint32_t>(p + 1), lane, cur);
        if (warp < 8u) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t off = warp * 64u + static_cast<uint32_t>(i) * 512u;
                const uint32_t gc = static_cast<uint32_t>(p) * 1024u + off;
                uint32_t w0[8], w8[8];
                tile_fetch16(s_w, g, off, q, w0);
                tile_fetch16(s_w, g + 8u, off, q, w8);
                canon_chunk_x<SPLIT>(d0, d1, d2, d3, w0, w8, active_x ? reinterpret_cast<const float4*>(xr + gc + (q << 4)) : nullptr,
                                     active_x);
            }
        }
        if (p + 1 < P) __syncthreads();
    }
    __syncthreads();
    reduce_8warps_gateup_store(reinterpret_cast<float*>(s_w), tid, warp, g, q, d0, d1, d2, d3, mid, kMoeInter, row0, T, warp < 8u);
}

// ============================================================================================================
// 4. Register-Direct K-Permuted MMA GEMV (Zero weight SMEM, Zero x SMEM): RawBf16, RawOrderBf16, Hcc13
// ============================================================================================================
template <TileCodec C, bool SPLIT, bool USE_PDL>
__global__ void __launch_bounds__(256, 2)
regdirect_mma_kernel(const void* __restrict__ blob, const void* meta, const float* __restrict__ x, int x_stride,
                     float* __restrict__ y, int y_stride, int rows, int cols, int T) {
    __shared__ __align__(16) float s_red[8 * 128];  // 4 KB final warp reduction only
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t g = lane >> 2;
    const uint32_t q = lane & 3u;
    const bool active_x = (static_cast<int>(g) < T);
    const float* xr = active_x ? (x + static_cast<size_t>(g) * x_stride) : nullptr;

    using L = CodecTileLoader<C>;
    const typename L::Blob b = L::parse(blob, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), meta);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    int chunk = static_cast<int>(warp) * 64;

    if constexpr (USE_PDL && (C == TileCodec::RawBf16 || C == TileCodec::RawOrderBf16)) {
        const bool pre = (c_pdl_mask & 16u) != 0u;
        if (!pre) pdl_dep_wait();
        uint4 a0_v = {}, a1_v = {}, b0_v = {}, b1_v = {};
        const bool has_first = (chunk < cols);
        if (has_first) {
            const uint32_t k16 = static_cast<uint32_t>(chunk >> 4) + q;
            const uint4* p0 = b.w + ((static_cast<uint64_t>(row0 + g) * b.cols + 16ull * k16) >> 3);
            const uint4* p8 = b.w + ((static_cast<uint64_t>(row0 + g + 8u) * b.cols + 16ull * k16) >> 3);
            a0_v = ldv128(p0);
            a1_v = ldv128(p0 + 1);
            b0_v = ldv128(p8);
            b1_v = ldv128(p8 + 1);
        }
        pdl_dep_wait();
        if (has_first) {
            const uint32_t w0[8] = {a0_v.x, a0_v.y, a0_v.z, a0_v.w, a1_v.x, a1_v.y, a1_v.z, a1_v.w};
            const uint32_t w8[8] = {b0_v.x, b0_v.y, b0_v.z, b0_v.w, b1_v.x, b1_v.y, b1_v.z, b1_v.w};
            const float4* xr4 = active_x ? reinterpret_cast<const float4*>(xr + chunk + (q << 4)) : nullptr;
            canon_chunk_x<SPLIT>(d0, d1, d2, d3, w0, w8, xr4, active_x);
            chunk += 512;
        }
    }

#pragma unroll 1
    for (; chunk < cols; chunk += 512) {
        const uint32_t k16 = static_cast<uint32_t>(chunk >> 4) + q;
        uint32_t w0[8], w8[8];
        L::decode_row_k16(b, row0 + g, k16, w0);
        L::decode_row_k16(b, row0 + g + 8u, k16, w8);
        const float4* xr4 = active_x ? reinterpret_cast<const float4*>(xr + chunk + (q << 4)) : nullptr;
        canon_chunk_x<SPLIT>(d0, d1, d2, d3, w0, w8, xr4, active_x);
    }

    reduce_8warps_store(s_red, tid, warp, g, q, d0, d1, d2, d3, y, y_stride, row0, T);
}

// ============================================================================================================
// 5. Fused GDN Out-Norm + Out-Proj [2048, 4096]. Canonical order (defined by the raw kernel): 8 MMA warps, warp w owns, in every
//    1024-element page p, the chunks 128 w + 64 ci (ci = 0, 1), the chain runs over p then ci, tree = reduce_8warps_store.
//    Raw / RawOrderBf16: weights register-direct (decode_row_k16). Dense16: page decode into the staged tile (see section 2).
// ============================================================================================================
// RMSNorm * sigmoid(z) of page p of every token t < T, packed to BF16 (hi / lo) into the swizzled x tile. tid256 = 0..255 indexes the float4
// of the page; the 256 threads of the block stage up to 8 tokens x 1024 elements per page. The raw float4 of all tokens are loaded in one batch
// (gdn_x_load: independent loads, issued while the previous page's MMA runs), the norm / sigmoid / pack part (gdn_x_stage) runs later.
// Tokens t >= T are not staged: their B columns only feed D columns that are never written.
struct GdnXRegs {
    float4 a[8];
    float4 z[8];
};

__device__ __forceinline__ void gdn_x_load(GdnXRegs& r, const float* __restrict__ o, const float* __restrict__ z, int T, int p, uint32_t tid256) {
    const int src = static_cast<int>(tid256) + 256 * p;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < T) {
            r.a[t] = __ldg(reinterpret_cast<const float4*>(o + static_cast<size_t>(t) * kGdnValDim) + src);
            r.z[t] = __ldg(reinterpret_cast<const float4*>(z + static_cast<size_t>(t) * kGdnValDim) + src);
        }
    }
}

template <bool SPLIT>
__device__ __forceinline__ void gdn_x_stage(const GdnXRegs& r, uint32_t* s_x_hi, uint32_t* s_x_lo, float w0, float w1, float w2, float w3,
                                            float eps, int T, uint32_t tid256) {
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < T) {
            const float4 a = r.a[t];
            const float4 zv = r.z[t];
            const float sq = warp_sum(fmaf(a.w, a.w, fmaf(a.z, a.z, fmaf(a.x, a.x, a.y * a.y))));
            const float inv = rsqrtf(fmaf(sq, 1.0f / 128.0f, eps));
            const float rx = (a.x * inv) * w0 * sigmoid_f(zv.x);
            const float ry = (a.y * inv) * w1 * sigmoid_f(zv.y);
            const float rz = (a.z * inv) * w2 * sigmoid_f(zv.z);
            const float rw = (a.w * inv) * w3 * sigmoid_f(zv.w);
            uint32_t h0, h1, l0 = 0u, l1 = 0u;
            if constexpr (SPLIT) {
                mma::pack_split_bf16x2(rx, ry, h0, l0);
                mma::pack_split_bf16x2(rz, rw, h1, l1);
            } else {
                h0 = mma::pack_bf16x2_rn(rx, ry);
                h1 = mma::pack_bf16x2_rn(rz, rw);
            }
            const uint32_t tu = static_cast<uint32_t>(t);
            const uint32_t base_t = tu * 512u;
            s_x_hi[base_t + ((2u * tid256) ^ tu)] = h0;
            s_x_hi[base_t + ((2u * tid256 + 1u) ^ tu)] = h1;
            if constexpr (SPLIT) {
                s_x_lo[base_t + ((2u * tid256) ^ tu)] = l0;
                s_x_lo[base_t + ((2u * tid256 + 1u) ^ tu)] = l1;
            }
        }
    }
}

// The 4 MMA steps of one 64-element chunk (offset `chunk_in_page` of the page), B operand from the staged x tile of token g.
template <bool SPLIT>
__device__ __forceinline__ void gdn_chunk_mma(float& d0, float& d1, float& d2, float& d3, const uint32_t (&w0)[8], const uint32_t (&w8)[8],
                                              const uint32_t* xh_g, const uint32_t* xl_g, uint32_t chunk_in_page, uint32_t g, uint32_t q) {
    const uint32_t col_base = (chunk_in_page >> 1) + 8u * q;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t c0 = col_base + static_cast<uint32_t>(2 * s);
        const uint32_t bh0 = xh_g[c0 ^ g];
        const uint32_t bh1 = xh_g[(c0 + 1u) ^ g];
        uint32_t bl0 = 0u, bl1 = 0u;
        if constexpr (SPLIT) {
            bl0 = xl_g[c0 ^ g];
            bl1 = xl_g[(c0 + 1u) ^ g];
        }
        canon_mma<SPLIT>(d0, d1, d2, d3, w0, w8, s, bh0, bh1, bl0, bl1);
    }
}

// 8 output rows per block, 256 threads (8 warps, none idle), 256 blocks over the 170 SMs. The canonical arithmetic (warp w owns, in every
// page p, the chunks 128 w + 64 ci; chain over p then ci; tree = reduce_8warps_store) is untouched: the MMA tile keeps M = 16 and its rows
// 8..15 are zero (every D element is its own dot product, so the tile height / the block's row count is not part of the numerics).
// A page codec stages the weight tile (8 rows x 1024) through shared memory: warp w decodes the page of row row0 + w, then runs the chains of
// the 8 canonical MMA warps. A GdnSrc supplies only how a page reaches the staged tile.
struct GdnSrcD16 {
    using L = CodecTileLoader<TileCodec::Dense16>;
    using Blob = L::Blob;
    using Regs = L::Regs;
    static __device__ __forceinline__ Blob parse(const uint8_t* blob, const bq_dense4::Meta&) {
        return L::parse(blob, static_cast<uint32_t>(kHidden), static_cast<uint32_t>(kGdnValDim));
    }
    static __device__ __forceinline__ void load(const Blob& b, uint32_t tile, uint32_t lane, Regs& r) { d16_load_body(b, tile, lane, r); }
    static __device__ __forceinline__ void store(uint4* s_w, const Blob& b, Regs& r, uint32_t lane, uint32_t warp, uint32_t) {
        tile_store_page<L>(s_w, b, r, lane, warp, 4u * lane);
    }
};

// Codec 5, generic form-4 page source (a blob that did not come from the load-time transcoder).
struct GdnSrcQ {
    using L = CodecTileLoader<TileCodec::BFuzedQ>;
    using Blob = L::Blob;
    using Regs = L::Regs;
    static __device__ __forceinline__ Blob parse(const uint8_t* blob, const bq_dense4::Meta&) {
        return L::parse(blob, static_cast<uint32_t>(kHidden), static_cast<uint32_t>(kGdnValDim));
    }
    static __device__ __forceinline__ void load(const Blob& b, uint32_t tile, uint32_t lane, Regs& r) { L::load(b, tile, lane, r); }
    static __device__ __forceinline__ void store(uint4* s_w, const Blob& b, Regs& r, uint32_t lane, uint32_t warp, uint32_t) {
        tile_store_page_q<L>(s_w, b, r, lane, warp, 4u * lane);
    }
};

// Codec 5, dense-envelope form-4 pages made by the load-time transcoder (weights/bq_dense4.cuh).
struct GdnSrcD4 {
    struct Blob {
        const uint8_t* base;
        bq_dense4::Meta meta;
        const uint32_t* pot;
        float rs;
    };
    using Regs = bq_dense4::Regs;
    static __device__ __forceinline__ Blob parse(const uint8_t* blob, const bq_dense4::Meta& meta) {
        Blob b{blob, meta, nullptr, 0.0f};
        bq_dense4::resolve_meta(blob, b.meta);
        b.pot = reinterpret_cast<const uint32_t*>(blob + b.meta.off_po);
        b.rs = __ldg(reinterpret_cast<const float*>(blob + b.meta.off_rs));
        return b;
    }
    static __device__ __forceinline__ void load(const Blob& b, uint32_t tile, uint32_t lane, Regs& r) {
        bq_dense4::load_page_po(b.base, b.meta, tile, __ldg(b.pot + tile), lane, r);
    }
    static __device__ __forceinline__ void store(uint4* s_w, const Blob& b, Regs& r, uint32_t lane, uint32_t warp, uint32_t p) {
        auto st = [&](int m, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
            s_w[tile_slot(warp, 4u * lane + static_cast<uint32_t>(m))] = make_uint4(w0, w1, w2, w3);
        };
        bq_dense4::decode_page_ldg(b.base, b.meta, r, lane, p * 1024u + 32u * lane, b.rs, st);
    }
};

template <bool SPLIT, class Src>
__global__ void __launch_bounds__(256, 2)
gdn_outproj_tile_kernel(const uint8_t* __restrict__ blob, bq_dense4::Meta meta, const float* __restrict__ o, const float* __restrict__ z,
                        const uint16_t* __restrict__ ssm_norm, float* __restrict__ y, int T, float eps) {
    // Dynamic SMEM: staged weight tile [8 rows x 1024] 16 KB + x_hi [8 x 512 words] 16 KB (+ x_lo 16 KB if SPLIT).
    extern __shared__ __align__(16) uint8_t s_dyn[];
    uint4* s_w = reinterpret_cast<uint4*>(s_dyn);
    uint32_t* s_x_hi = reinterpret_cast<uint32_t*>(s_dyn + 16384u);
    uint32_t* s_x_lo = SPLIT ? reinterpret_cast<uint32_t*>(s_dyn + 32768u) : nullptr;

    constexpr int kOutPages = 4;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;      // 0..7
    const uint32_t row0 = blockIdx.x * 8u;
    const uint32_t g = lane >> 2;
    const uint32_t q = lane & 3u;

    const uint2 nw = __ldg(reinterpret_cast<const uint2*>(ssm_norm) + lane);
    const float w0n = __uint_as_float(nw.x << 16), w1n = __uint_as_float(nw.x & 0xFFFF0000u);
    const float w2n = __uint_as_float(nw.y << 16), w3n = __uint_as_float(nw.y & 0xFFFF0000u);

    const typename Src::Blob b = Src::parse(blob, meta);
    typename Src::Regs cur;
    Src::load(b, (row0 + warp) * static_cast<uint32_t>(kOutPages), lane, cur);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint32_t* xh_g = s_x_hi + g * 512u;
    const uint32_t* xl_g = SPLIT ? (s_x_lo + g * 512u) : nullptr;
    const uint32_t w_zero[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};   // MMA rows 8..15 (no weights)

    GdnXRegs xr;
    gdn_x_load(xr, o, z, T, 0, tid);
#pragma unroll 1
    for (int p = 0; p < kOutPages; ++p) {
        gdn_x_stage<SPLIT>(xr, s_x_hi, s_x_lo, w0n, w1n, w2n, w3n, eps, T, tid);
        Src::store(s_w, b, cur, lane, warp, static_cast<uint32_t>(p));
        __syncthreads();
        if (p + 1 < kOutPages) {
            gdn_x_load(xr, o, z, T, p + 1, tid);   // next page's activations travel while this page's MMA runs
            Src::load(b, (row0 + warp) * static_cast<uint32_t>(kOutPages) + static_cast<uint32_t>(p + 1), lane, cur);
        }

#pragma unroll 1
        for (int ci = 0; ci < 2; ++ci) {
            const uint32_t chunk_in_page = warp * 128u + static_cast<uint32_t>(ci) * 64u;
            uint32_t wg0[8];
            tile_fetch16(s_w, g, chunk_in_page, q, wg0);
            gdn_chunk_mma<SPLIT>(d0, d1, d2, d3, wg0, w_zero, xh_g, xl_g, chunk_in_page, g, q);
        }
        if (p + 1 < kOutPages) __syncthreads();
    }

    __syncthreads();
    reduce_8warps_store(reinterpret_cast<float*>(s_w), tid, warp, g, q, d0, d1, d2, d3, y, kHidden, row0, T, true, 8u);
}

// Raw / RawOrderBf16: weights register-direct (decode_row_k16), x staged for 8 rows per block.
template <bool SPLIT>
__global__ void __launch_bounds__(256, 2)
gdn_outproj_raw_mma_kernel(const uint16_t* __restrict__ W, const float* __restrict__ o, const float* __restrict__ z,
                           const uint16_t* __restrict__ ssm_norm, float* __restrict__ y, int T, float eps) {
    // Only s_x in SMEM (16 KB for SPLIT=false, 32 KB for SPLIT=true); W loaded register-direct with K-permutation.
    __shared__ __align__(16) uint32_t s_x_hi[8 * 512];
    __shared__ __align__(16) uint32_t s_x_lo[SPLIT ? (8 * 512) : 1];

    constexpr int kOutPages = 4;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t row0 = blockIdx.x * 8u;
    const uint32_t g = lane >> 2;
    const uint32_t q = lane & 3u;

    const uint2 nw = __ldg(reinterpret_cast<const uint2*>(ssm_norm) + lane);
    const float w0n = __uint_as_float(nw.x << 16), w1n = __uint_as_float(nw.x & 0xFFFF0000u);
    const float w2n = __uint_as_float(nw.y << 16), w3n = __uint_as_float(nw.y & 0xFFFF0000u);

    using L = CodecTileLoader<TileCodec::RawOrderBf16>;
    const L::Blob b = L::parse(W, static_cast<uint32_t>(kHidden), static_cast<uint32_t>(kGdnValDim));

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint32_t* xh_g = s_x_hi + g * 512u;
    const uint32_t* xl_g = SPLIT ? (s_x_lo + g * 512u) : nullptr;
    const uint32_t w_zero[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};   // MMA rows 8..15 (no weights)

    GdnXRegs xr;
    gdn_x_load(xr, o, z, T, 0, tid);
#pragma unroll 1
    for (int p = 0; p < kOutPages; ++p) {
        // Stage normed BF16 activations of page p with swizzle col ^ t (0-conflict for K-permuted reads)
        gdn_x_stage<SPLIT>(xr, s_x_hi, s_x_lo, w0n, w1n, w2n, w3n, eps, T, tid);
        __syncthreads();
        if (p + 1 < kOutPages) gdn_x_load(xr, o, z, T, p + 1, tid);

        // Warp w handles 2 x 64-K chunks inside page p: chunk_in_page = warp*128 + ci*64
#pragma unroll 1
        for (int ci = 0; ci < 2; ++ci) {
            const uint32_t chunk_in_page = warp * 128u + static_cast<uint32_t>(ci) * 64u;
            const uint32_t k16 = ((static_cast<uint32_t>(p) * 1024u + chunk_in_page) >> 4) + q;
            uint32_t wg0[8];
            L::decode_row_k16(b, row0 + g, k16, wg0);
            gdn_chunk_mma<SPLIT>(d0, d1, d2, d3, wg0, w_zero, xh_g, xl_g, chunk_in_page, g, q);
        }
        if (p + 1 < kOutPages) __syncthreads();
    }

    __syncthreads();
    reduce_8warps_store(reinterpret_cast<float*>(s_x_hi), tid, warp, g, q, d0, d1, d2, d3, y, kHidden, row0, T, true, 8u);
}

// ============================================================================================================
// 6. Shared expert gate/up: raw register-direct kernel (gemv canonical order, MMA rows g = gate, g + 8 = up);
//    the Dense16 form is d16_gateup_kernel (section 3b), the same chunk / chain / tree.
// ============================================================================================================
template <TileCodec C, bool SPLIT>
__global__ void __launch_bounds__(256, 2)
shared_gateup_raw_mma_kernel(const uint16_t* __restrict__ Wg, const uint16_t* __restrict__ Wu,
                             const float* __restrict__ x, float* __restrict__ mid, int T) {
    __shared__ __align__(16) float s_red[8 * 128];  // 4 KB final warp reduction only
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t row0 = blockIdx.x * 8u;
    const uint32_t g = lane >> 2;
    const uint32_t q = lane & 3u;
    const bool active_x = (static_cast<int>(g) < T);
    const float* xr = active_x ? (x + static_cast<size_t>(g) * kHidden) : nullptr;

    using L = CodecTileLoader<C>;
    const typename L::Blob bg = L::parse(Wg, static_cast<uint32_t>(kMoeInter), static_cast<uint32_t>(kHidden));
    const typename L::Blob bu = L::parse(Wu, static_cast<uint32_t>(kMoeInter), static_cast<uint32_t>(kHidden));

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

#pragma unroll 1
    for (int chunk = static_cast<int>(warp) * 64; chunk < kHidden; chunk += 512) {
        const uint32_t k16 = static_cast<uint32_t>(chunk >> 4) + q;
        uint32_t wg[8], wu[8];
        L::decode_row_k16(bg, row0 + g, k16, wg);
        L::decode_row_k16(bu, row0 + g, k16, wu);
        const float4* xr4 = active_x ? reinterpret_cast<const float4*>(xr + chunk + (q << 4)) : nullptr;
        canon_chunk_x<SPLIT>(d0, d1, d2, d3, wg, wu, xr4, active_x);   // A rows: g = gate, g + 8 = up
    }

    reduce_8warps_gateup_store(s_red, tid, warp, g, q, d0, d1, d2, d3, mid, kMoeInter, row0, T);
}

// ============================================================================================================
// Host launch helpers
// ============================================================================================================
template <bool SPLIT>
bool launch_dense16_mma_t(const uint8_t* blob, const float* x, int xs, float* y, int ys, int rows, int cols, int T,
                          cudaStream_t s) {
    const dim3 grid(rows / 8);
    const dim3 block(256);
    switch (cols) {
        case 256:  launch_with_pdl(d16_canon_kernel<256, SPLIT>, grid, block, 0, s, blob, x, xs, y, ys, rows, T); return true;
        case 512:  launch_with_pdl(d16_canon_kernel<512, SPLIT>, grid, block, 0, s, blob, x, xs, y, ys, rows, T); return true;
        case 1024: launch_with_pdl(d16_canon_kernel<1024, SPLIT>, grid, block, 0, s, blob, x, xs, y, ys, rows, T); return true;
        case 2048: launch_with_pdl(d16_canon_kernel<2048, SPLIT>, grid, block, 0, s, blob, x, xs, y, ys, rows, T); return true;
        case 4096: launch_with_pdl(d16_canon_kernel<4096, SPLIT>, grid, block, 0, s, blob, x, xs, y, ys, rows, T); return true;
        case 8192: launch_with_pdl(d16_canon_kernel<8192, SPLIT>, grid, block, 0, s, blob, x, xs, y, ys, rows, T); return true;
        default: return false;
    }
}

template <bool SPLIT>
bool launch_gemv_mma_t(const WeightMatrix& W, const float* x, int x_stride, float* y, int y_stride, int T, cudaStream_t s) {
    const int rows = static_cast<int>(W.rows());
    const int cols = static_cast<int>(W.cols());
    if (rows <= 0 || cols <= 0 || (rows & 15) != 0 || (cols & 63) != 0 || (x_stride & 3) != 0) return false;
    const dim3 grid(rows / 16);
    const dim3 block(256);
    switch (W.codec()) {
        case Codec::Dense16:
            return launch_dense16_mma_t<SPLIT>(static_cast<const uint8_t*>(W.blob_for(Codec::Dense16)), x, x_stride, y, y_stride,
                                               rows, cols, T, s);
        case Codec::RawOrderBf16:
            launch_with_pdl(regdirect_mma_kernel<TileCodec::RawOrderBf16, SPLIT, true>, grid, block, 0, s,
                            static_cast<const void*>(W.raw_bf16()), static_cast<const void*>(nullptr), x, x_stride, y, y_stride,
                            rows, cols, T);
            return true;
        case Codec::RawBf16:
            launch_with_pdl(regdirect_mma_kernel<TileCodec::RawBf16, SPLIT, true>, grid, block, 0, s,
                            static_cast<const void*>(W.raw_bf16()), static_cast<const void*>(nullptr), x, x_stride, y, y_stride,
                            rows, cols, T);
            return true;
        case Codec::Hcc13:
            if ((cols & 255) != 0) return false;
            regdirect_mma_kernel<TileCodec::Hcc13, SPLIT, false><<<grid, block, 0, s>>>(
                W.blob_for(Codec::Hcc13), W.meta(), x, x_stride, y, y_stride, rows, cols, T);
            return true;
        default:
            return false;
    }
}

template <bool SPLIT, class Src>
void launch_gdn_tile(const uint8_t* blob, bq_dense4::Meta meta, const float* o, const float* z, const uint16_t* norm, float* y, int T,
                     float eps, cudaStream_t s) {
    constexpr int smem = 16384 + 16384 + (SPLIT ? 16384 : 0);
    auto k = gdn_outproj_tile_kernel<SPLIT, Src>;
    static const bool attr = [&] {
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        return true;
    }();
    (void)attr;
    k<<<kHidden / 8, 256, smem, s>>>(blob, meta, o, z, norm, y, T, eps);
}

template <bool SPLIT>
void launch_gdn_outproj_t(const WeightMatrix& out_proj, const float* o, const float* z, const uint16_t* norm,
                          float* y, int T, float eps, cudaStream_t s) {
    if (out_proj.codec() == Codec::Dense16) {
        launch_gdn_tile<SPLIT, GdnSrcD16>(static_cast<const uint8_t*>(out_proj.blob_for(Codec::Dense16)), bq_dense4::Meta{}, o, z, norm,
                                          y, T, eps, s);
    } else if (out_proj.codec() == Codec::BFuzedQ) {
        const uint8_t* blob = static_cast<const uint8_t*>(out_proj.blob_for(Codec::BFuzedQ));
        if (bq_dense4::is_dense4(blob)) launch_gdn_tile<SPLIT, GdnSrcD4>(blob, bq_dense4::lookup_meta(blob), o, z, norm, y, T, eps, s);
        else launch_gdn_tile<SPLIT, GdnSrcQ>(blob, bq_dense4::Meta{}, o, z, norm, y, T, eps, s);
    } else {
        gdn_outproj_raw_mma_kernel<SPLIT><<<kHidden / 8, 256, 0, s>>>(out_proj.raw_bf16(), o, z, norm, y, T, eps);
    }
}

template <bool SPLIT>
void launch_shared_gateup_t(const WeightMatrix& sh_gate, const WeightMatrix& sh_up, const float* mixed,
                            float* sh_mid, int T, cudaStream_t s) {
    const dim3 grid(kMoeInter / 8);
    const Codec c = sh_gate.codec();
    if (c == Codec::Dense16) {
        d16_gateup_kernel<SPLIT><<<grid, 512, 0, s>>>(
            static_cast<const uint8_t*>(sh_gate.blob_for(Codec::Dense16)),
            static_cast<const uint8_t*>(sh_up.blob_for(Codec::Dense16)), mixed, sh_mid, T);
    } else if (c == Codec::RawOrderBf16) {
        shared_gateup_raw_mma_kernel<TileCodec::RawOrderBf16, SPLIT><<<grid, 256, 0, s>>>(
            sh_gate.raw_bf16(), sh_up.raw_bf16(), mixed, sh_mid, T);
    } else if (c == Codec::RawBf16) {
        shared_gateup_raw_mma_kernel<TileCodec::RawBf16, SPLIT><<<grid, 256, 0, s>>>(
            sh_gate.raw_bf16(), sh_up.raw_bf16(), mixed, sh_mid, T);
    } else {
        std::fprintf(stderr, "win_shared_gateup: unsupported codec %d\n", static_cast<int>(c));
        std::abort();
    }
}

// Keep discrete-decision & sensitive ops on exact FP32 SIMT:
//   - router_gate (256 x 2048), sh_router (1 x 2048), gdn a/b (32 x 2048), HC small ops (rows <= 256)
//   - QSA indexer idx_qk_proj (640 x 2048)
//   - lm_head (248320 x 2048, rows > 32768)
inline bool is_sensitive_fp32_op(int rows, int cols) {
    if (rows <= 256) return true;
    if (rows == 640 && cols == 2048) return true;
    if (rows > 32768) return true;
    return false;
}

}  // namespace

void dispatch_win_gemv(const WeightMatrix& W, const float* x, int x_stride, float* y, int y_stride, int T,
                       cudaStream_t s) {
    const int rows = static_cast<int>(W.rows());
    const int cols = static_cast<int>(W.cols());
    // ARITHMETIC BY OP ROLE, NOT BY CODEC (lossless contract: a compressed model gives the bits of the original BF16 model).
    // The dense GEMVs of the dense-compressed model (qkv / z / q / k / v / o_proj shapes) run the SIMT PAGE-ORDER arithmetic for BOTH
    // storage forms of the same matrix: Dense16 (decoded in registers) and RawOrderBf16 (the raw twin the loader makes of every matrix the
    // pack stores as Dense16; same page / lane partition, FMA order and butterfly). That path sits at the DRAM floor of the compressed
    // bytes at T = 1. Every other matrix (RawBf16, Hcc13 and
    // the shapes the MMA kernels do not take) keeps the codec-independent rule below: MMA unless the op is a sensitive FP32 op.
    // (cols = 8192 has no page-order instantiation (no matrix of the model reaches it); both codecs then take the canonical
    // Tensor-Core order below, which is bit-equal between them, so the rule still never depends on the codec.)
    if ((W.codec() == Codec::Dense16 || W.codec() == Codec::RawOrderBf16 || W.codec() == Codec::BFuzedQ) && cols != 8192) {
        win_gemv_simt(W, x, x_stride, y, y_stride, T, s);
        return;
    }
    if (!is_sensitive_fp32_op(rows, cols)) {
        if (launch_gemv_mma_t<false>(W, x, x_stride, y, y_stride, T, s)) return;
    }
    win_gemv_simt(W, x, x_stride, y, y_stride, T, s);
}

void launch_gdn_outproj(const WeightMatrix& out_proj, const float* o, const float* z, const uint16_t* norm,
                        float* y, int T, float eps, bool split_bf16x2, cudaStream_t s) {
    if (T < 1 || T > 8) {
        std::fprintf(stderr, "win_gdn_outproj: T must be 1..8 (got %d)\n", T);
        std::abort();
    }
    if (split_bf16x2) launch_gdn_outproj_t<true>(out_proj, o, z, norm, y, T, eps, s);
    else launch_gdn_outproj_t<false>(out_proj, o, z, norm, y, T, eps, s);
}

// mixed [T][2048] -> sh_mid [T][512]; a window of more than 8 rows in tiles of 8 rows (each row's dots are its own; the weights from L2 after the first).
void launch_shared_gateup(const WeightMatrix& sh_gate, const WeightMatrix& sh_up, const float* mixed,
                          float* sh_mid, int T, bool split_bf16x2, cudaStream_t s) {
    if (T < 1 || T > kBatchMaxRows) {
        std::fprintf(stderr, "win_shared_gateup: T must be 1..%d (got %d)\n", kBatchMaxRows, T);
        std::abort();
    }
    for (int t0 = 0; t0 < T; t0 += 8) {
        const int n = T - t0 < 8 ? T - t0 : 8;
        const float* x = mixed + static_cast<size_t>(t0) * kHidden;
        float* y = sh_mid + static_cast<size_t>(t0) * kMoeInter;
        if (split_bf16x2) launch_shared_gateup_t<true>(sh_gate, sh_up, x, y, n, s);
        else launch_shared_gateup_t<false>(sh_gate, sh_up, x, y, n, s);
    }
}

}  // namespace winmma
}  // namespace bfuzed
