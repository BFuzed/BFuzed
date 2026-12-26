#pragma once
// Device code shared by the window dense kernels (win_gemv, win_final_lm, the router / shared-expert kernels, ...).
// Two arithmetic orders exist in the reference decode kernels and both are reproduced exactly (I2), one accumulator per row of the window (I1):
//  * PAGE order (Dense16 / RawOrderBf16, reference kernels_dense16.cu): page = 1024 consecutive row-major elements, lane l owns elements
//    [32 l, 32 l + 32) of every page; per page acc = 0, fmaf chain j = 0..31; per row racc = 0, racc += page_dot (pages in order),
//    warp xor-butterfly, lane 0 stores.
//  * CHAIN order (RawBf16 / Hcc13, reference bf16_gemv_* in kernels_dense.cu): lane l owns the 8-element chunks i = l, l + 32, ... of a
//    row, one fmaf chain over all of them, warp xor-butterfly (rows <= 64: one block per row, 8 warp partials summed in warp 0).
// The weights of a page / chunk are loaded and decoded once and feed T accumulators.
#include <cuda_runtime.h>
#include <cfloat>
#include "per_device.hpp"
#include "weights/codec_tiles.cuh"
#include <cstdint>

namespace bfuzed {
namespace wing {
// PDL helpers + the translation unit's copy of the PdlBit mask (window/pdl_mask.hpp; set by win_pdl_set_mask_<module>).
__constant__ uint32_t c_pdl_mask = 0x37u;   // = kPdlDefault (window/pdl_mask.hpp)
__device__ __forceinline__ void pdl_dep_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_release() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

constexpr uint32_t kXPage = 1152u;  // smem floats per 1024-element page of x: 32 lanes * 36 (bank-conflict free float4 loads)
constexpr int kMaxXSmem = 98304;            // max bytes of staged activations per block (sm_86/89/120: 99 KB per block)

// Volatile .cg loads for PDL prologues: ptxas moves griddepcontrol.wait above .nc / plain loads (kernels_dense.cu:1059); .cg keeps them before it.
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

__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint2 ld64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}
__device__ __forceinline__ uint32_t id3_at(const uint32_t (&w)[3], int j) {
    const int bo = j * 3;
    const int wi = bo >> 5;
    const int sh = bo & 31;
    const uint32_t lo = w[wi];
    const uint32_t hi = (wi + 1 < 3) ? w[wi + 1] : 0u;
    return __funnelshift_r(lo, hi, sh) & 7u;
}
template <int T>
__device__ __forceinline__ void fma4(float w0, float w1, float w2, float w3, const float4* xs, uint32_t tstride4, int g,
                                     float (&acc)[T]) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float4 xv = xs[t * tstride4 + g];
        acc[t] = fmaf(w0, xv.x, acc[t]);
        acc[t] = fmaf(w1, xv.y, acc[t]);
        acc[t] = fmaf(w2, xv.z, acc[t]);
        acc[t] = fmaf(w3, xv.w, acc[t]);
    }
}

// ------------------------------------------------------------------------------------------------ PAGE-order sources
struct D16Src {
    struct Blob {
        const uint32_t* off;
        const uint8_t* base;
        uint32_t t03, t47;
    };
    struct Regs {
        const uint8_t* pg;
        uint2 h;
        uint2 q[4];
        uint32_t idw[3];
        uint32_t exw;
    };
    static __device__ __forceinline__ Blob parse(const uint8_t* blob, uint32_t n_pages) {
        Blob b;
        b.t03 = *reinterpret_cast<const uint32_t*>(blob);
        b.t47 = *reinterpret_cast<const uint32_t*>(blob + 4);
        b.off = reinterpret_cast<const uint32_t*>(blob + 16);
        b.base = blob + ((16u + (n_pages + 1u) * 4u + 15u) & ~15u);
        return b;
    }
    static __device__ __forceinline__ void load(const Blob& b, uint32_t page, uint32_t lane, Regs& r) {
        const uint8_t* pg = b.base + b.off[page];
        r.pg = pg;
        r.h = ld64(pg);
#pragma unroll
        for (int i = 0; i < 4; ++i) r.q[i] = ld64(pg + 8u + 32u * lane + 8u * i);
        const uint8_t* ip = pg + 1032u + 12u * lane;
        r.idw[0] = ld32(ip);
        r.idw[1] = ld32(ip + 4);
        r.idw[2] = ld32(ip + 8);
        r.exw = ld32(pg + 1416u + 4u * lane);  // first 128 exceptions of the page
    }
    static __device__ __forceinline__ void load_v(const Blob& b, uint32_t page, uint32_t lane, Regs& r) {   // same loads, not sinkable below a PDL wait
        const uint8_t* pg = b.base + ldv32(b.off + page);
        r.pg = pg;
        r.h = ldv64(pg);
#pragma unroll
        for (int i = 0; i < 4; ++i) r.q[i] = ldv64(pg + 8u + 32u * lane + 8u * i);
        const uint8_t* ip = pg + 1032u + 12u * lane;
        r.idw[0] = ldv32(ip);
        r.idw[1] = ldv32(ip + 4);
        r.idw[2] = ldv32(ip + 8);
        r.exw = ldv32(pg + 1416u + 4u * lane);
    }
    // acc[t] = dot of this lane's 32 page elements with token t's x chunk (xs[t * tstride4 + 0..7]). Same values and order as
    // d16_dot / d16_dot_fast.
    template <int T>
    static __device__ __forceinline__ void dot(const Regs& r, const Blob& b, uint32_t lane, const float4* xs, uint32_t tstride4,
                                               uint32_t* sh_ex, float (&acc)[T]) {
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0.0f;
        const uint32_t exc_cnt = r.h.y & 0xFFFFu;
        if ((r.h.x & 0xFFu) == 0u) {  // raw-BF16 fallback page
            const uint8_t* rp = r.pg + 8u + 64u * lane;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint2 v = ld64(rp + 8 * i);
                fma4<T>(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xFFFF0000u), __uint_as_float(v.y << 16),
                        __uint_as_float(v.y & 0xFFFF0000u), xs, tstride4, i, acc);
            }
            return;
        }
        const uint32_t sm[8] = {r.q[0].x, r.q[0].y, r.q[1].x, r.q[1].y, r.q[2].x, r.q[2].y, r.q[3].x, r.q[3].y};
        if (exc_cnt > 128u) {  // generic path
            uint32_t cnt = 0u;
#pragma unroll
            for (int j = 0; j < 32; ++j) cnt += (id3_at(r.idw, j) == 7u);
            uint32_t scan = cnt;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const uint32_t t = __shfl_up_sync(0xFFFFFFFFu, scan, o);
                if (lane >= static_cast<uint32_t>(o)) scan += t;
            }
            uint32_t rank = scan - cnt;
            const uint8_t* ex = r.pg + 1416u;
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                float w[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int j = 4 * g + k;
                    const uint32_t id = id3_at(r.idw, j);
                    const uint32_t isx = (id == 7u);
                    const uint32_t dv = __byte_perm(b.t03, b.t47, id) & 0xFFu;
                    const uint32_t ww = __shfl_sync(0xFFFFFFFFu, r.exw, (rank >> 2) & 31u);
                    uint32_t eb = (ww >> ((rank & 3u) * 8u)) & 0xFFu;
                    if (isx && rank >= 128u) eb = static_cast<uint32_t>(ex[rank]);
                    const uint32_t ee = isx ? eb : dv;
                    rank += isx;
                    const uint32_t smb = (sm[j >> 2] >> (8 * (j & 3))) & 0xFFu;
                    const uint32_t bw = (smb & 0x7Fu) | (ee << 7) | ((smb & 0x80u) << 8);
                    w[k] = __uint_as_float(bw << 16);
                }
                fma4<T>(w[0], w[1], w[2], w[3], xs, tstride4, g, acc);
            }
            return;
        }
        // fast path
        const uint32_t w0 = r.idw[0], w1 = r.idw[1], w2 = r.idw[2];
        uint32_t cnt = __popc(w0 & (w0 >> 1) & (w0 >> 2) & 0x09249249u) + __popc(w1 & (w1 >> 1) & (w1 >> 2) & 0x12492492u) +
                       __popc(w2 & (w2 >> 1) & (w2 >> 2) & 0x24924924u) +
                       ((__funnelshift_r(w0, w1, 30) & 7u) == 7u) + ((__funnelshift_r(w1, w2, 31) & 7u) == 7u);
        uint32_t scan = cnt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t t = __shfl_up_sync(0xFFFFFFFFu, scan, o);
            if (lane >= static_cast<uint32_t>(o)) scan += t;
        }
        uint32_t rank = scan - cnt;
        __syncwarp();
        sh_ex[lane] = r.exw;
        __syncwarp();
        const uint8_t* exb = reinterpret_cast<const uint8_t*>(sh_ex);
        const uint32_t t03 = b.t03;
        const uint32_t t47 = b.t47 & 0x00FFFFFFu;
        const uint32_t idw[3] = {w0, w1, w2};
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            float w[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = 4 * g + k;
                const int bo = j * 3;
                const int wi = bo >> 5;
                const int sh = bo & 31;
                const uint32_t raw = (sh <= 29) ? (idw[wi] >> sh) : __funnelshift_r(idw[wi], idw[wi + 1], sh);
                const uint32_t sel = (raw & 7u) | 0x7770u;
                const uint32_t e = __byte_perm(t03, t47, sel);
                const uint32_t m = __byte_perm(sm[j >> 2], 0u, 0x1111u * static_cast<uint32_t>(j & 3)) & 0x807F0000u;
                uint32_t fp = m + (e << 23);
                if (sel == 0x7777u) {
                    fp += static_cast<uint32_t>(exb[rank]) << 23;
                    ++rank;
                }
                w[k] = __uint_as_float(fp);
            }
            fma4<T>(w[0], w[1], w[2], w[3], xs, tstride4, g, acc);
        }
    }
};

// Codec 5 (form 4 pages, or a lossless Dict3B matrix inside a quantized-level file): the page decode is CodecTileLoader<BFuzedQ>'s (warp-collective,
// the lane's 32 consecutive elements as 16 BF16 words); the dot is the page-order chain of D16Src: per group of 4 elements one fma per token in element
// order, so the result is bit-equal to the Dense16 / RawOrderBf16 forms of the same matrix.
struct QPageSrc {
    using L = CodecTileLoader<TileCodec::BFuzedQ>;
    using Blob = L::Blob;
    using Regs = L::Regs;
    static __device__ __forceinline__ Blob parse(const uint8_t* blob, uint32_t) {
        const uint32_t* h = reinterpret_cast<const uint32_t*>(blob);
        return L::parse(blob, __ldg(h + 2), __ldg(h + 3));   // rows, cols of the blob header
    }
    static __device__ __forceinline__ void load(const Blob& b, uint32_t page, uint32_t lane, Regs& r) { L::load(b, page, lane, r); }
    static __device__ __forceinline__ void load_v(const Blob& b, uint32_t page, uint32_t lane, Regs& r) { L::load(b, page, lane, r); }
    template <int T>
    static __device__ __forceinline__ void dot(const Regs& r, const Blob& b, uint32_t lane, const float4* xs, uint32_t tstride4, uint32_t*,
                                               float (&acc)[T]) {
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0.0f;
        uint32_t w[16];
        L::decode_bf16x2_tile(b, r, lane, w);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            fma4<T>(__uint_as_float(w[2 * g] << 16), __uint_as_float(w[2 * g] & 0xFFFF0000u), __uint_as_float(w[2 * g + 1] << 16),
                    __uint_as_float(w[2 * g + 1] & 0xFFFF0000u), xs, tstride4, g, acc);
        }
    }
};

struct RawPageSrc {
    struct Blob {
        const uint4* w;
    };
    struct Regs {
        uint4 v[4];
    };
    static __device__ __forceinline__ Blob parse(const uint8_t* blob, uint32_t) { return Blob{reinterpret_cast<const uint4*>(blob)}; }
    static __device__ __forceinline__ void load(const Blob& b, uint32_t page, uint32_t lane, Regs& r) {
        const uint4* p = b.w + static_cast<size_t>(page) * 128u + lane * 4u;
#pragma unroll
        for (int i = 0; i < 4; ++i) r.v[i] = __ldg(p + i);
    }
    static __device__ __forceinline__ void load_v(const Blob& b, uint32_t page, uint32_t lane, Regs& r) {
        const uint4* p = b.w + static_cast<size_t>(page) * 128u + lane * 4u;
#pragma unroll
        for (int i = 0; i < 4; ++i) r.v[i] = ldv128(p + i);
    }
    template <int T>
    static __device__ __forceinline__ void dot(const Regs& r, const Blob&, uint32_t, const float4* xs, uint32_t tstride4, uint32_t*,
                                               float (&acc)[T]) {
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 wv = r.v[i];
            fma4<T>(__uint_as_float(wv.x << 16), __uint_as_float(wv.x & 0xFFFF0000u), __uint_as_float(wv.y << 16),
                    __uint_as_float(wv.y & 0xFFFF0000u), xs, tstride4, 2 * i, acc);
            fma4<T>(__uint_as_float(wv.z << 16), __uint_as_float(wv.z & 0xFFFF0000u), __uint_as_float(wv.w << 16),
                    __uint_as_float(wv.w & 0xFFFF0000u), xs, tstride4, 2 * i + 1, acc);
        }
    }
};

// Stage T activation vectors (pages [p0, p0 + np) of each) into the padded smem layout [T][np][kXPage].
template <int T>
__device__ __forceinline__ void stage_x(float* s_x, const float* __restrict__ x, int x_stride, int p0, int np) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float4* xt = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * x_stride + p0 * 1024);
        for (int i = threadIdx.x; i < np * 256; i += blockDim.x) {
            const float4 v = xt[i];
            const int e = 4 * i;
            *reinterpret_cast<float4*>(s_x + t * (np * kXPage) + (e >> 10) * kXPage + ((e & 1023) >> 5) * 36 + (e & 31)) = v;
        }
    }
}

// ------------------------------------------------------------------------------------------------ PAGE-order kernel (cols = P * 1024)
// Persistent warps: warp gw computes rows gw, gw + nw, ...; the next page's registers are loaded before the current page is decoded.
// ARGMAX: additionally keeps the per-row-of-window arg-max of y over this block's rows, written to part_val/part_idx[t * gridDim.x + b].
template <int T, int P, class S, bool ARGMAX>
__global__ void __launch_bounds__(256, (T <= 4 ? 2 : 1))
paged_gemv_kernel(const uint8_t* __restrict__ blob, const float* __restrict__ x, int x_stride, float* __restrict__ y, int y_stride,
                  int rows, float* __restrict__ part_val, int* __restrict__ part_idx) {
    extern __shared__ __align__(16) float s_x[];  // [T][P][kXPage]
    __shared__ __align__(16) uint32_t s_ex[8][32];
    __shared__ float s_v[T][8];
    __shared__ int s_i[T][8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t gw = blockIdx.x * 8u + warp;
    const uint32_t nw = gridDim.x * 8u;
    const typename S::Blob b = S::parse(blob, static_cast<uint32_t>(rows) * P);

    // PDL consumer: the first weight page (immutable) is requested before griddepcontrol.wait, x only after it.
    const bool pre = (c_pdl_mask & 16u) != 0u;   // kPdlDenseConsumer
    if (!pre) pdl_dep_wait();
    typename S::Regs cur;
    if (gw < static_cast<uint32_t>(rows)) S::load_v(b, gw * P, lane, cur);
    pdl_dep_wait();
    stage_x<T>(s_x, x, x_stride, 0, P);
    __syncthreads();

    float best[T];
    int best_i[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        best[t] = -FLT_MAX;
        best_i[t] = 0x7FFFFFFF;
    }
    const float4* xl = reinterpret_cast<const float4*>(s_x + lane * 36u);
    constexpr uint32_t kTokStride4 = P * kXPage / 4;
    for (uint32_t row = gw; row < static_cast<uint32_t>(rows); row += nw) {
        float racc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) racc[t] = 0.0f;
#pragma unroll
        for (int pi = 0; pi < P; ++pi) {
            typename S::Regs nxt;
            const uint32_t nrow = (pi == P - 1) ? row + nw : row;
            if (nrow < static_cast<uint32_t>(rows)) S::load(b, nrow * P + ((pi + 1) % P), lane, nxt);
            float a[T];
            S::template dot<T>(cur, b, lane, xl + pi * (kXPage / 4), kTokStride4, s_ex[warp], a);
#pragma unroll
            for (int t = 0; t < T; ++t) racc[t] += a[t];
            cur = nxt;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) racc[t] = warp_sum(racc[t]);
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                y[static_cast<size_t>(t) * y_stride + row] = racc[t];
                if (ARGMAX && racc[t] > best[t]) {
                    best[t] = racc[t];
                    best_i[t] = static_cast<int>(row);
                }
            }
        }
    }
    if (ARGMAX) {
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                s_v[t][warp] = best[t];
                s_i[t][warp] = best_i[t];
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int t = 0; t < T; ++t) {
                float bv = s_v[t][0];
                int bi = s_i[t][0];
                for (int w = 1; w < 8; ++w) {
                    if (s_v[t][w] > bv || (s_v[t][w] == bv && s_i[t][w] < bi)) {
                        bv = s_v[t][w];
                        bi = s_i[t][w];
                    }
                }
                part_val[t * gridDim.x + blockIdx.x] = bv;
                part_idx[t * gridDim.x + blockIdx.x] = bi;
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ host helpers
inline int sm_count() {
    static PerDevice<int> n;
    return n.get([](int dev) {
        int v = 0;
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        return v > 0 ? v : 170;
    });
}
// Raises the dynamic-smem limit of `kernel` once and returns the resident blocks per SM for `smem` bytes (host query only, no sync).
template <class K>
inline int prepare_dyn_smem(K kernel, int smem, int threads) {
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    int occ = 1;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, threads, static_cast<size_t>(smem));
    return occ < 1 ? 1 : occ;
}

}  // namespace wing
}  // namespace bfuzed

// Runtime T (1..8) -> compile-time TT. BODY is a statement using TT.
#define WIN_T_SWITCH(T, BODY) \
    switch (T) { \
        case 1: { constexpr int TT = 1; BODY; } break; \
        case 2: { constexpr int TT = 2; BODY; } break; \
        case 3: { constexpr int TT = 3; BODY; } break; \
        case 4: { constexpr int TT = 4; BODY; } break; \
        case 5: { constexpr int TT = 5; BODY; } break; \
        case 6: { constexpr int TT = 6; BODY; } break; \
        case 7: { constexpr int TT = 7; BODY; } break; \
        case 8: { constexpr int TT = 8; BODY; } break; \
        default: \
            std::fprintf(stderr, "window op: T must be 1..8 (got %d)\n", static_cast<int>(T)); \
            std::abort(); \
    }
