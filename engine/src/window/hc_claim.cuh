// Hyper-connection read / block-write + read for T rows: a chain of three kernels (four from T = 7), each launched while the one before it still runs and
// waiting for it only once its own weights are on the way (programmatic dependent launch; one after the other on cards without it). The chain is described
// above hc_prep_pdl_kernel.
//
// The arithmetic per row is that of the reference decode kernel, the same expressions in the same order, so every output is bitwise equal to it (I1, I2
// of window/window_ops.hpp).
#include "window/window_ops.hpp"
#include "window/gemv_window.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include "window/pdl.hpp"

namespace bfuzed {
namespace hcc {
constexpr int kStatusHcWait = 4;              // engine status word code: an HC wait timed out

// The chain's exchange of one tile of 8 window rows (a window of more rows runs its tiles side by side: grid.y = tile).
struct HcTile {
    alignas(128) float xn[8 * 8192];         // 256 KB: normalized streams [T][4][2048]
    alignas(128) float part[8 * 260 * 8];    // 65 KB: per-warp down / inject partials [T][260][8]
    alignas(128) float lo[8 * 272];          // 8.7 KB: reduced lo[T][256] (T >= 7)
};
constexpr int kHcMaxTiles = 8;               // 64 rows (kBatchMaxRows)
// Per-instance exchange state (no process-wide device globals; two engines never share it).
struct HcSync {
    // [kHcMaxTiles], of which the instance allocates the tiles of its widest window (hc_sync_create): tile k only exists for k < its tiles.
    HcTile tile[kHcMaxTiles];
};
// Bytes of an instance whose widest window has `rows` rows: ceil(rows / 8) tiles.
inline size_t hc_sync_bytes(int rows) {
    const int tiles = rows <= 8 ? 1 : (rows > 8 * kHcMaxTiles ? kHcMaxTiles : (rows + 7) / 8);
    return offsetof(HcSync, tile) + static_cast<size_t>(tiles) * sizeof(HcTile);
}
// For callers without a state of their own: one zeroed device state per namespace instance, allocated on first use (host call; never in the engine path).
inline HcSync* default_sync() {
    static HcSync* p = nullptr;
    if (p == nullptr) {
        if (cudaMalloc(reinterpret_cast<void**>(&p), sizeof(HcSync)) != cudaSuccess) { std::fprintf(stderr, "win_hc: HcSync allocation failed\n"); std::abort(); }
        cudaMemset(p, 0, sizeof(HcSync));   // every tile
    }
    return p;
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float4 ld_v4f(const float4* p) {
    float4 v;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint4 ld_cg_u4(const uint4* p) { uint4 v; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
__device__ __forceinline__ uint2 ld_cg_u2(const uint2* p) { uint2 v; asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
__device__ __forceinline__ uint32_t ld_cg_u32(const uint8_t* p) { uint32_t v; asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ uint32_t ld_cg_b8(const uint8_t* p) { uint16_t v; asm volatile("ld.global.cg.u8 %0, [%1];" : "=h"(v) : "l"(p)); return v; }
__device__ __forceinline__ void prefetch_l2_range(const void* p, size_t bytes) {   // 16-byte aligned, multiple of 16
    const char* c = static_cast<const char*>(p);
    for (size_t o = 0; o < bytes; o += 65536) {
        const unsigned sz = static_cast<unsigned>(bytes - o < 65536 ? bytes - o : 65536);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900   // bulk prefetch is an sm_90+ hint; sm_86 / sm_89 builds simply skip it (no semantic effect)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(c + o), "r"(sz) : "memory");
#else
        (void)c; (void)sz;
#endif
    }
}

__device__ __forceinline__ void unpack8(const uint4 wv, float (&w)[8]) {
    w[0] = __uint_as_float(wv.x << 16);
    w[1] = __uint_as_float(wv.x & 0xFFFF0000u);
    w[2] = __uint_as_float(wv.y << 16);
    w[3] = __uint_as_float(wv.y & 0xFFFF0000u);
    w[4] = __uint_as_float(wv.z << 16);
    w[5] = __uint_as_float(wv.z & 0xFFFF0000u);
    w[6] = __uint_as_float(wv.w << 16);
    w[7] = __uint_as_float(wv.w & 0xFFFF0000u);
}
__device__ __forceinline__ float dot8_f32(const float (&w)[8], const float4 xa, const float4 xb) {
    float dot = 0.0f;
    dot = fmaf(w[0], xa.x, dot);
    dot = fmaf(w[1], xa.y, dot);
    dot = fmaf(w[2], xa.z, dot);
    dot = fmaf(w[3], xa.w, dot);
    dot = fmaf(w[4], xb.x, dot);
    dot = fmaf(w[5], xb.y, dot);
    dot = fmaf(w[6], xb.z, dot);
    dot = fmaf(w[7], xb.w, dot);
    return dot;
}
template <int T>
__host__ __device__ constexpr int tp2_of() { return T <= 1 ? 1 : (T <= 2 ? 2 : (T <= 4 ? 4 : 8)); }

constexpr int kHccGroupBytes = 416;
__device__ __forceinline__ uint4 hcc_decode(uint2 lo, uint32_t A, uint32_t B, uint32_t hb4, bool zero_sent = false) {
    return codec_tile::hcc_decode_unit(lo, A, B, hb4, zero_sent);
}

// The 32-lane xor butterfly `v += shfl_xor(v, o)` (o = 16, 8, 4, 2, 1) of N values at once (N = 2^k <= 32), 32 - N... fewer shuffles: the first
// log2(N) steps send half of the values to the partner lane and add the other half (each partial is the same pair a + b of the same tree as
// wing::warp_sum), then a plain butterfly finishes the last offsets. Afterwards lane L holds the TOTAL of value m = L >> (5 - log2 N)
// (bitwise equal to wing::warp_sum of that value; lanes sharing m hold the same bits).
template <int N>
__device__ __forceinline__ float warp_sum_n(float (&v)[N], int lane) {
    static_assert(N >= 1 && N <= 32 && (N & (N - 1)) == 0, "N must be a power of two");
#pragma unroll
    for (int o = 16, n = N / 2; n >= 1; o >>= 1, n >>= 1) {
        const bool h = (lane & o) != 0;
#pragma unroll
        for (int j = 0; j < n; ++j) {
            const float keep = h ? v[j + n] : v[j];
            const float send = h ? v[j] : v[j + n];
            v[j] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, o);
        }
    }
    float r = v[0];
    constexpr int kFirst = N == 1 ? 16 : N == 2 ? 8 : N == 4 ? 4 : N == 8 ? 2 : N == 16 ? 1 : 0;
#pragma unroll
    for (int o = kFirst; o >= 1; o >>= 1) r += __shfl_xor_sync(0xFFFFFFFFu, r, o);
    return r;
}
// wing::warp_sum(lane < 8 ? p[lane] : 0) as the explicit tree over the 8 warp partials (the zero additions are exact).
__device__ __forceinline__ float tree8(const float* p0, int stride) {
    const float p_0 = p0[0], p_1 = p0[stride], p_2 = p0[2 * stride], p_3 = p0[3 * stride];
    const float p_4 = p0[4 * stride], p_5 = p0[5 * stride], p_6 = p0[6 * stride], p_7 = p0[7 * stride];
    return ((p_0 + p_4) + (p_2 + p_6)) + ((p_1 + p_5) + (p_3 + p_7));
}

struct HcArgs {
    const uint8_t* d;        // down   [256, 8192]: HCC blob or raw BF16
    const uint8_t* u;        // up     [8192, 256]
    const uint8_t* i;        // inject [4, 8192] (null for the final HC)
    const uint16_t* w_norm;  // [8192] bf16
    uint32_t hb4_d, hb4_u, hb4_i;
    uint32_t bytes_d, bytes_u, bytes_i;   // sizes for the L2 prefetch
    const uint8_t* pn_d;     // the NEXT HC op's weights (null: none): prefetched into L2 by the CTAs that are done (on unless flags bit 2)
    const uint8_t* pn_u;
    const uint8_t* pn_i;
    uint32_t pn_bd, pn_bu, pn_bi;
    HcSync* hs;              // the instance's exchange state (never null)
    uint8_t zmask;           // bit 0: down, bit 1: up, bit 2: inject use zero-sentinel Hcc13z
    int row0;                // PDL chain: the first window row of this launch's tile 0 (a multiple of 8); tile blockIdx.y holds rows row0 + 8 * y ..
};
// PDL chain of a window in tiles of 8 rows: the tile of this CTA (grid.y) and its first window row. Every row's values are the
// same operations whatever its tile.
__device__ __forceinline__ int hc_tile_row0(const HcArgs& ca) { return ca.row0 + 8 * static_cast<int>(blockIdx.y); }
__device__ __forceinline__ HcTile* hs_tile(const HcArgs& ca) { return &ca.hs->tile[(ca.row0 >> 3) + static_cast<int>(blockIdx.y)]; }

// ================================================================================================================= Lock-free PDL HC kernels
// Replaces cross-CTA spin-waiting with PDL-chained sub-kernels (zero spin waits, zero ticket/epoch atomics, zero spills):
//   1. hc_prep_pdl_kernel (4*T CTAs): R' = R + block_out * wc (written back in-place when FW), per-stream RMSNorm -> hs->pdl_xn[T][4][2048].
//   2. hc_down_k8_pdl_kernel (128 [+8] CTAs): 16 down row-groups (+1 inject) x 8 K-segments, stages T * 4 KB of pdl_xn into XOR-swizzled SMEM
//      (32 KB @ T=8, 0 bank conflicts), unpacks BF16 down weights once across T, writes per-warp partials to hs->pdl_part[T][260][8].
//   3. [T >= 7] hc_red_pdl_kernel (T CTAs): exact tree8 reduction -> hs->pdl_lo[T][256] (+ inject_io).
//   4. hc_up_pdl_kernel (128 CTAs, 2 cols/warp): preloads W_up via ld.global.cg before pdl_wait, reduces pdl_part (T <= 6) or loads pdl_lo (T >= 7),
//      unpacks BF16 up weights once across T, computes mixed_out in exact stream order, and prefetches next_hc weights into L2.

template <int T, bool FW>
__global__ void __launch_bounds__(256, 4)
hc_prep_pdl_kernel(HcArgs ca, float* R, const float* __restrict__ block_out, const float* __restrict__ inject_io, float eps) {
    __shared__ float s_sq[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int t = blockIdx.x >> 2;
    const int c = blockIdx.x & 3;
    {   // this CTA's tile of the window (grid.y): its rows and its exchange
        const size_t r0 = static_cast<size_t>(hc_tile_row0(ca));
        R += r0 * 8192;
        if (FW) {
            block_out += r0 * 2048;
            inject_io += r0 * 8;
        }
    }

    uint2 wn[2];
    wn[0] = ld_cg_u2(reinterpret_cast<const uint2*>(ca.w_norm) + c * 512 + tid);
    wn[1] = ld_cg_u2(reinterpret_cast<const uint2*>(ca.w_norm) + c * 512 + tid + 256);

    pdl_wait();
    wing::pdl_release();

    float4 rr[2];
    float4* r_ptr = reinterpret_cast<float4*>(R + static_cast<size_t>(t) * 8192) + c * 512;
    rr[0] = ld_v4f(r_ptr + tid);
    rr[1] = ld_v4f(r_ptr + tid + 256);
    float wc = 1.0f;
    float4 bo4[2];
    if (FW) {
        wc = 2.0f * sigmoid_f(inject_io[static_cast<size_t>(t) * 8 + c] * 0.25f);
        const float4* bo_ptr = reinterpret_cast<const float4*>(block_out + static_cast<size_t>(t) * 2048);
        bo4[0] = ld_v4f(bo_ptr + tid);
        bo4[1] = ld_v4f(bo_ptr + tid + 256);
    }

    float sq = 0.0f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float4 v = rr[h];
        if (FW) {
            v.x = v.x + bo4[h].x * wc;
            v.y = v.y + bo4[h].y * wc;
            v.z = v.z + bo4[h].z * wc;
            v.w = v.w + bo4[h].w * wc;
            r_ptr[tid + 256 * h] = v;
        }
        rr[h] = v;
        sq += v.x * v.x;
        sq += v.y * v.y;
        sq += v.z * v.z;
        sq += v.w * v.w;
    }
    sq = wing::warp_sum(sq);
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    const float tot = tree8(s_sq, 1);
    const float inv = rsqrtf(tot / 2048.0f + eps);
    float4* xn_ptr = reinterpret_cast<float4*>(hs_tile(ca)->xn + (static_cast<size_t>(t) * 4 + c) * 2048);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float4 v = rr[h];
        const uint2 w = wn[h];
        float4 o;
        o.x = v.x * inv * (1.0f + __uint_as_float(w.x << 16));
        o.y = v.y * inv * (1.0f + __uint_as_float(w.x & 0xFFFF0000u));
        o.z = v.z * inv * (1.0f + __uint_as_float(w.y << 16));
        o.w = v.w * inv * (1.0f + __uint_as_float(w.y & 0xFFFF0000u));
        xn_ptr[tid + 256 * h] = o;
    }
}

template <int T, bool COMP>
__global__ void __launch_bounds__(256, 2)
hc_down_k8_pdl_kernel(HcArgs ca) {
    constexpr int kTP2 = tp2_of<T>();
    constexpr int kStr = 32 / kTP2;
    __shared__ float4 s_xn4[T][4][64];   // T * 4 KB (32 KB @ T=8), XOR-swizzled: half*32 + (lane ^ (half*4))
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = blockIdx.x >> 3;
    const int w = blockIdx.x & 7;
    const bool is_inj = g >= 16;
    const int s = 32 * w + lane;
    const int nr = is_inj ? (warp < 4 ? 1 : 0) : 2;
    const int row0 = is_inj ? warp : 16 * g + 2 * warp;
    const int prow0 = is_inj ? 256 + warp : row0;

    uint4 wd[2][4];
    if constexpr (COMP) {
        uint2 cdl[2][4];
        uint32_t cdA[2][4], cdB[2][4];
        const uint8_t* mat = is_inj ? ca.i : ca.d;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (r < nr) {
                    const uint8_t* gp = mat + static_cast<size_t>((row0 + r) * 32 + w + 8 * k) * kHccGroupBytes;
                    cdl[r][k] = ld_cg_u2(reinterpret_cast<const uint2*>(gp) + lane);
                    cdA[r][k] = ld_cg_u32(gp + 256 + 4 * lane);
                    cdB[r][k] = ld_cg_b8(gp + 384 + lane);
                } else {
                    cdl[r][k] = make_uint2(0, 0); cdA[r][k] = 0; cdB[r][k] = 0;
                }
            }
        }
        const uint32_t hb4 = is_inj ? ca.hb4_i : ca.hb4_d;
        const bool zs = (ca.zmask & (is_inj ? 4u : 1u)) != 0u;
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int k = 0; k < 4; ++k) wd[r][k] = hcc_decode(cdl[r][k], cdA[r][k], cdB[r][k], hb4, zs);
    } else {
        const uint16_t* mat = reinterpret_cast<const uint16_t*>(is_inj ? ca.i : ca.d);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint4* base = reinterpret_cast<const uint4*>(mat + static_cast<size_t>(row0 + r) * 8192);
#pragma unroll
            for (int k = 0; k < 4; ++k) wd[r][k] = (r < nr) ? ld_cg_u4(base + k * 256 + s) : make_uint4(0, 0, 0, 0);
        }
    }

    pdl_wait();
    wing::pdl_release();

    HcTile* const tl = hs_tile(ca);
    const float4* xn4 = reinterpret_cast<const float4*>(tl->xn);
#pragma unroll
    for (int it = 0; it < T; ++it) {
        const int idx = it * 256 + tid;
        const int t = idx >> 8;
        const int k = (idx >> 6) & 3;
        const int f = idx & 63;
        const int l = f >> 1, half = f & 1;
        s_xn4[t][k][half * 32 + (l ^ (half * 4))] = xn4[(t * 4 + k) * 512 + 64 * w + f];
    }
    __syncthreads();

    if (nr == 0) return;

    float acc0[kTP2], acc1[kTP2];
#pragma unroll
    for (int t = 0; t < kTP2; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float w0[8], w1[8];
        unpack8(wd[0][k], w0);
        if (nr > 1) unpack8(wd[1][k], w1);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xa = s_xn4[t][k][lane];
            const float4 xb = s_xn4[t][k][32 + (lane ^ 4)];
            acc0[t] += dot8_f32(w0, xa, xb);
            if (nr > 1) acc1[t] += dot8_f32(w1, xa, xb);
        }
    }

    const float r0 = warp_sum_n<kTP2>(acc0, lane);
    const float r1 = (nr > 1) ? warp_sum_n<kTP2>(acc1, lane) : 0.0f;
    if ((lane & (kStr - 1)) == 0) {
        const int t = lane / kStr;
        if (t < T) {
            tl->part[(t * 260 + prow0) * 8 + w] = r0;
            if (nr > 1) tl->part[(t * 260 + prow0 + 1) * 8 + w] = r1;
        }
    }
}

template <int T>
__global__ void __launch_bounds__(256, 4)
hc_red_pdl_kernel(HcArgs ca, float* inject_io, bool has_inj) {
    const int tid = threadIdx.x;
    const int t = blockIdx.x;
    HcTile* const tl = hs_tile(ca);
    if (inject_io != nullptr) inject_io += static_cast<size_t>(hc_tile_row0(ca)) * 8;
    pdl_wait();
    wing::pdl_release();
    const float4* p4 = reinterpret_cast<const float4*>(tl->part + (t * 260) * 8);
    const float4 a = p4[2 * tid];
    const float4 b = p4[2 * tid + 1];
    const float tot = ((a.x + b.x) + (a.z + b.z)) + ((a.y + b.y) + (a.w + b.w));
    tl->lo[t * 272 + tid] = silu_f(tot * 0.25f);
    if (has_inj && tid < 4) {
        const float4 ia = p4[2 * (256 + tid)];
        const float4 ib = p4[2 * (256 + tid) + 1];
        const float itot = ((ia.x + ib.x) + (ia.z + ib.z)) + ((ia.y + ib.y) + (ia.w + ib.w));
        inject_io[static_cast<size_t>(t) * 8 + tid] = itot;
    }
}

template <int T, bool COMP, bool FUSED_RED>
__global__ void __launch_bounds__(256, 2)
hc_up_pdl_kernel(HcArgs ca, const uint16_t* __restrict__ next_norm, float* inject_io, float* __restrict__ mixed_out, bool has_inj, int flags) {
    constexpr int kTP2 = tp2_of<T>();
    constexpr int kStr = 32 / kTP2;
    __shared__ float4 s_lo4[T][64];
    __shared__ float s_xn_own[T][4][16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m = blockIdx.x;
    const int d0 = m * 16 + warp * 2;
    HcTile* const tl = hs_tile(ca);
    {   // this CTA's tile of the window (grid.y)
        const size_t r0 = static_cast<size_t>(hc_tile_row0(ca));
        if (inject_io != nullptr) inject_io += r0 * 8;
        mixed_out += r0 * 2048;
    }

    if (next_norm != nullptr && m == 0 && tid < 128 && blockIdx.y == 0)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(next_norm) + tid * 128));

    uint4 wu[2][4];
    if constexpr (COMP) {
        uint2 cul[2][4];
        uint32_t cuA[2][4], cuB[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint8_t* g = ca.u + static_cast<size_t>(c * 2048 + d0 + j) * kHccGroupBytes;
                cul[j][c] = ld_cg_u2(reinterpret_cast<const uint2*>(g) + lane);
                cuA[j][c] = ld_cg_u32(g + 256 + 4 * lane);
                cuB[j][c] = ld_cg_b8(g + 384 + lane);
            }
        const bool zs = (ca.zmask & 2u) != 0u;
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) wu[j][c] = hcc_decode(cul[j][c], cuA[j][c], cuB[j][c], ca.hb4_u, zs);
    } else {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c)
                wu[j][c] = ld_cg_u4(reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(ca.u) + static_cast<size_t>(c * 2048 + d0 + j) * 256) + lane);
    }

    pdl_wait();
    if (wing::c_pdl_mask & 1u) wing::pdl_release();

    if constexpr (FUSED_RED) {
        float* s_lo_f = reinterpret_cast<float*>(s_lo4);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4* p4 = reinterpret_cast<const float4*>(tl->part + (t * 260) * 8);
            const float4 a = p4[2 * tid];
            const float4 b = p4[2 * tid + 1];
            const float tot = ((a.x + b.x) + (a.z + b.z)) + ((a.y + b.y) + (a.w + b.w));
            const int f = tid >> 2, elem = tid & 3, l = f >> 1, half = f & 1;
            const int sw = half * 32 + (l ^ (half * 4));
            s_lo_f[(t * 64 + sw) * 4 + elem] = silu_f(tot * 0.25f);
        }
        if (has_inj && m == 0 && tid < T * 4) {
            const int t = tid >> 2, r = tid & 3;
            const float4* p4 = reinterpret_cast<const float4*>(tl->part + (t * 260 + 256 + r) * 8);
            const float4 a = p4[0], b = p4[1];
            inject_io[static_cast<size_t>(t) * 8 + r] = ((a.x + b.x) + (a.z + b.z)) + ((a.y + b.y) + (a.w + b.w));
        }
    } else {
        for (int idx = tid; idx < T * 64; idx += 256) {
            const int t = idx >> 6, f = idx & 63;
            const int l = f >> 1, half = f & 1;
            s_lo4[t][half * 32 + (l ^ (half * 4))] = *reinterpret_cast<const float4*>(tl->lo + t * 272 + f * 4);
        }
    }
    if (tid < T * 16) {
        const int t = tid >> 4, c = (tid >> 2) & 3, q = tid & 3;
        const float4 v = reinterpret_cast<const float4*>(tl->xn + (static_cast<size_t>(t) * 4 + c) * 2048)[m * 4 + q];
        *reinterpret_cast<float4*>(&s_xn_own[t][c][q * 4]) = v;
    }
    __syncthreads();

    float mean_acc[2] = {0.0f, 0.0f};
    const bool owner = (lane & (kStr - 1)) == 0;
    const int ot = lane / kStr;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float w0[8], w1[8];
        unpack8(wu[0][c], w0);
        unpack8(wu[1][c], w1);
        float dv0[kTP2], dv1[kTP2];
#pragma unroll
        for (int t = 0; t < kTP2; ++t) {
            if (t < T) {
                const float4 la = s_lo4[t][lane];
                const float4 lb = s_lo4[t][32 + (lane ^ 4)];
                dv0[t] = dot8_f32(w0, la, lb);
                dv1[t] = dot8_f32(w1, la, lb);
            } else {
                dv0[t] = 0.0f;
                dv1[t] = 0.0f;
            }
        }
        const float r0 = warp_sum_n<kTP2>(dv0, lane);
        const float r1 = warp_sum_n<kTP2>(dv1, lane);
        if (owner && ot < T) {
            mean_acc[0] += s_xn_own[ot][c][warp * 2] * sigmoid_f(r0);
            mean_acc[1] += s_xn_own[ot][c][warp * 2 + 1] * sigmoid_f(r1);
        }
    }
    if (owner && ot < T) {
        mixed_out[static_cast<size_t>(ot) * 2048 + d0] = mean_acc[0] * 0.25f;
        mixed_out[static_cast<size_t>(ot) * 2048 + d0 + 1] = mean_acc[1] * 0.25f;
    }

    if (!(flags & 4) && tid == 0 && blockIdx.y == 0) {   // (one tile of a wide window prefetches the next op's weights)
        const struct { const uint8_t* p; uint32_t n; } nx[3] = {{ca.pn_d, ca.pn_bd}, {ca.pn_u, ca.pn_bu}, {ca.pn_i, ca.pn_bi}};
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const size_t n16 = nx[r].p ? nx[r].n / 16 : 0;
            const size_t lo = n16 * static_cast<size_t>(m) / 128, hi = n16 * static_cast<size_t>(m + 1) / 128;
            if (hi > lo) prefetch_l2_range(nx[r].p + lo * 16, (hi - lo) * 16);
        }
    }
}

// `tiles` tiles of T rows side by side (grid.y; tile y holds the rows ca.row0 + 8 y ..: T == 8 whenever tiles > 1).
template <int T, bool FW, bool COMP>
void launch(const HcArgs& ca, float* R, const float* block_out, const uint16_t* next_norm, float* inject, float* mixed, bool inj,
            float eps, int32_t* status, int flags, cudaStream_t s, unsigned tiles = 1) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    const unsigned n_attr = ((flags & 2) || !bfuzed::pdl_supported()) ? 0u : 1u;   // flags bit 1, or a device without PDL: the kernel starts after its predecessor completes
    auto launch_one = [&](auto kernel, unsigned grid, auto... args) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(grid, tiles);
        cfg.blockDim = dim3(256);
        cfg.stream = s;
        cfg.attrs = attr;
        cfg.numAttrs = n_attr;
        cudaLaunchKernelEx(&cfg, kernel, args...);
    };
    launch_one(hc_prep_pdl_kernel<T, FW>, static_cast<unsigned>(4 * T), ca, R, block_out, inject, eps);
    launch_one(hc_down_k8_pdl_kernel<T, COMP>, static_cast<unsigned>(128 + (inj ? 8 : 0)), ca);
    if constexpr (T >= 7) {
        launch_one(hc_red_pdl_kernel<T>, static_cast<unsigned>(T), ca, inject, inj);
        launch_one(hc_up_pdl_kernel<T, COMP, false>, 128u, ca, next_norm, inject, mixed, inj, flags);
    } else {
        launch_one(hc_up_pdl_kernel<T, COMP, true>, 128u, ca, next_norm, inject, mixed, inj, flags);
    }
}

template <bool FW>
void dispatch(float* R, const float* block_out, const HcWM& hc, const WeightMatrix& next_norm, float* mixed, float* inject, int T,
              float eps, cudaStream_t s, int flags = 0, const HcWM* next_hc = nullptr, HcSync* hs = nullptr, int32_t* status = nullptr) {
    const bool inj = hc.inject.valid() && inject != nullptr;
    const Codec codec = hc.down.codec();
    if ((codec != Codec::Hcc13 && codec != Codec::RawBf16) || hc.up.codec() != codec || (inj && hc.inject.codec() != codec)) {
        std::fprintf(stderr, "win_hc: down/up/inject must share one codec (Hcc13 or RawBf16)\n");
        std::abort();
    }
    const bool comp = codec == Codec::Hcc13;
    HcArgs ca = {};
    ca.hs = hs != nullptr ? hs : default_sync();   // callers without an instance share one lazily allocated state
    ca.d = static_cast<const uint8_t*>(hc.down.blob_for(codec));
    ca.u = static_cast<const uint8_t*>(hc.up.blob_for(codec));
    ca.i = inj ? static_cast<const uint8_t*>(hc.inject.blob_for(codec)) : nullptr;
    ca.w_norm = hc.norm.raw_bf16();
    if (comp) {
        auto unpack_meta = [](const WeightMatrix& w, uint32_t& hb4, uint8_t bit, uint8_t& zm) {
            const uint32_t m = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(w.meta()));
            hb4 = (m & 0x7Fu) * 0x01010101u;
            if (m & codec_tile::kHccZeroFlag) zm |= bit;
        };
        unpack_meta(hc.down, ca.hb4_d, 1u, ca.zmask);
        unpack_meta(hc.up, ca.hb4_u, 2u, ca.zmask);
        if (inj) unpack_meta(hc.inject, ca.hb4_i, 4u, ca.zmask);
        ca.bytes_d = 256u * 32u * kHccGroupBytes;
        ca.bytes_u = 8192u * kHccGroupBytes;
        ca.bytes_i = 4u * 32u * kHccGroupBytes;
    } else {
        ca.bytes_d = 256u * 8192u * 2u;
        ca.bytes_u = 8192u * 256u * 2u;
        ca.bytes_i = 4u * 8192u * 2u;
    }
    if (next_hc != nullptr && next_hc->down.codec() == codec && next_hc->up.codec() == codec) {
        ca.pn_d = static_cast<const uint8_t*>(next_hc->down.blob_for(codec));
        ca.pn_u = static_cast<const uint8_t*>(next_hc->up.blob_for(codec));
        ca.pn_bd = ca.bytes_d;
        ca.pn_bu = ca.bytes_u;
        if (next_hc->inject.valid() && next_hc->inject.codec() == codec) {
            ca.pn_i = static_cast<const uint8_t*>(next_hc->inject.blob_for(codec));
            ca.pn_bi = ca.bytes_i;
        }
    }
    const uint16_t* nn = next_norm.valid() ? next_norm.raw_bf16() : nullptr;
    float* inj_io = inj ? inject : nullptr;
    if (T < 1 || T > 8 * kHcMaxTiles) {
        std::fprintf(stderr, "win_hc: T must be 1..%d (got %d)\n", 8 * kHcMaxTiles, T);
        std::abort();
    }
    // A window of more than 8 rows: its whole tiles of 8 rows side by side in one launch chain (grid.y = tile), then the rest
    // (its own tile of T % 8 rows); each tile has its own exchange (HcSync::tile), and every row's values are the same operations as alone.
    const int full = T > 8 ? T / 8 : 0, rest = T > 8 ? T % 8 : T;
    if (full > 0) {
        ca.row0 = 0;
        if (comp) launch<8, FW, true>(ca, R, block_out, nn, inj_io, mixed, inj, eps, status, flags, s, static_cast<unsigned>(full));
        else
            launch<8, FW, false>(ca, R, block_out, nn, inj_io, mixed, inj, eps, status, flags, s, static_cast<unsigned>(full));
    }
    if (rest == 0) return;
    ca.row0 = 8 * full;
    if (comp) {
        WIN_T_SWITCH(rest, (launch<TT, FW, true>(ca, R, block_out, nn, inj_io, mixed, inj, eps, status, flags, s)));
    } else {
        WIN_T_SWITCH(rest, (launch<TT, FW, false>(ca, R, block_out, nn, inj_io, mixed, inj, eps, status, flags, s)));
    }
}

}  // namespace hcc
}  // namespace bfuzed
