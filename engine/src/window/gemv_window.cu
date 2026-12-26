// win_gemv, the dense projection of every module. y[t] = W x[t] for t < T in ONE launch, weights read
// once. Codec dispatch: Dense16 / RawOrderBf16 -> PAGE order, RawBf16 / Hcc13 -> CHAIN order (see gemv_window.cuh).
// T = 1 keeps the block shape of the reference decode kernel.
#include "window/window_ops.hpp"
#include "window/gemv_window.cuh"
#include "window/mma_window.hpp"
#include "window/pdl_mask.hpp"
#include "weights/bq_dense4_meta.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include "window/pdl.hpp"

namespace bfuzed {
namespace wing {
// ---------------- PAGE order, cols too wide to stage all T vectors: PH pages of x are resident, 2 rows per warp per sweep ----------------
template <int T, int P, int PH, class S>
__global__ void __launch_bounds__(256, 1)
phased_gemv_kernel(const uint8_t* __restrict__ blob, const float* __restrict__ x, int x_stride, float* __restrict__ y, int y_stride,
                   int rows) {
    extern __shared__ __align__(16) float s_x[];  // [T][PH][kXPage]
    __shared__ __align__(16) uint32_t s_ex[8][32];
    constexpr int NR = 2;
    constexpr uint32_t kTokStride4 = PH * kXPage / 4;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t gw = blockIdx.x * 8u + warp;
    const uint32_t nw = gridDim.x * 8u;
    const typename S::Blob b = S::parse(blob, static_cast<uint32_t>(rows) * P);
    const float4* xl = reinterpret_cast<const float4*>(s_x + lane * 36u);
    for (uint32_t base = 0; base < static_cast<uint32_t>(rows); base += nw * NR) {
        float racc[NR][T];
#pragma unroll
        for (int r = 0; r < NR; ++r)
#pragma unroll
            for (int t = 0; t < T; ++t) racc[r][t] = 0.0f;
#pragma unroll 1
        for (int ph = 0; ph < P / PH; ++ph) {
            __syncthreads();
            stage_x<T>(s_x, x, x_stride, ph * PH, PH);
            __syncthreads();
#pragma unroll 1
            for (int r = 0; r < NR; ++r) {
                const uint32_t row = base + gw + static_cast<uint32_t>(r) * nw;
                if (row >= static_cast<uint32_t>(rows)) continue;
                typename S::Regs cur;
                S::load(b, row * P + ph * PH, lane, cur);
#pragma unroll
                for (int pi = 0; pi < PH; ++pi) {
                    typename S::Regs nxt;
                    if (pi + 1 < PH) S::load(b, row * P + ph * PH + pi + 1, lane, nxt);
                    float a[T];
                    S::template dot<T>(cur, b, lane, xl + pi * (kXPage / 4), kTokStride4, s_ex[warp], a);
#pragma unroll
                    for (int t = 0; t < T; ++t) racc[r][t] += a[t];
                    cur = nxt;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const uint32_t row = base + gw + static_cast<uint32_t>(r) * nw;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float v = warp_sum(racc[r][t]);
                if (lane == 0 && row < static_cast<uint32_t>(rows)) y[static_cast<size_t>(t) * y_stride + row] = v;
            }
        }
    }
}

// ---------------- PAGE order, cols < 1024 (cols = 32 * LPR): a page holds 32 / LPR rows, LPR lanes per row ----------------
template <int T, int LPR, class S>
__global__ void __launch_bounds__(256, (T <= 4 ? 2 : 1))
small_gemv_kernel(const uint8_t* __restrict__ blob, const float* __restrict__ x, int x_stride, float* __restrict__ y, int y_stride,
                  int rows) {
    constexpr int RPP = 32 / LPR;
    __shared__ __align__(16) float s_x[T * LPR * 36];
    __shared__ __align__(16) uint32_t s_ex[8][32];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t gw = blockIdx.x * 8u + warp;
    const uint32_t nw = gridDim.x * 8u;
    const uint32_t n_pages = static_cast<uint32_t>(rows) / RPP;
    const typename S::Blob b = S::parse(blob, n_pages);

    typename S::Regs cur;
    if (gw < n_pages) S::load(b, gw, lane, cur);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float4* xt = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * x_stride);
        for (int i = threadIdx.x; i < LPR * 8; i += blockDim.x) {
            const float4 v = xt[i];
            const int e = 4 * i;
            *reinterpret_cast<float4*>(s_x + t * (LPR * 36) + (e >> 5) * 36 + (e & 31)) = v;
        }
    }
    __syncthreads();
    const float4* xl = reinterpret_cast<const float4*>(s_x + (lane & (LPR - 1)) * 36u);
    for (uint32_t pg = gw; pg < n_pages; pg += nw) {
        typename S::Regs nxt;
        if (pg + nw < n_pages) S::load(b, pg + nw, lane, nxt);
        float acc[T];
        S::template dot<T>(cur, b, lane, xl, LPR * 36 / 4, s_ex[warp], acc);
        cur = nxt;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float a = acc[t];
#pragma unroll
            for (int o = 1; o < LPR; o <<= 1) a += __shfl_xor_sync(0xFFFFFFFFu, a, o);
            if ((lane & (LPR - 1)) == 0) y[static_cast<size_t>(t) * y_stride + pg * RPP + lane / LPR] = a;
        }
    }
}

// ---------------- CHAIN-order weight sources: the 8-element chunk i of a row as 4 x bf16x2 words ----------------
struct RawU4Src {
    const uint4* w;
    int vec_per_row;
    __device__ __forceinline__ uint4 get(int row, int i) const { return w[static_cast<size_t>(row) * vec_per_row + i]; }
};
// HCC (kernels_dense.cu): one group = 256 consecutive elements of a row = 32 units of 8: [lo 32 x 8 B][A 32 x 4 B][B 32 x 1 B].
// zero_sentinel (Hcc13z): nibble 0 = exact hi7 == 0 (codec_tile::hcc_decode_unit).
struct HccU4Src {
    const uint8_t* blob;
    int grp_per_row;
    uint32_t hb4;
    bool zero_sentinel;
    __device__ __forceinline__ uint4 get(int row, int i) const {
        const uint8_t* g = blob + (static_cast<size_t>(row) * grp_per_row + (i >> 5)) * 416;
        const uint32_t l = static_cast<uint32_t>(i) & 31u;
        const uint2 lo = reinterpret_cast<const uint2*>(g)[l];
        const uint32_t A = *reinterpret_cast<const uint32_t*>(g + 256 + 4 * l);
        const uint32_t B = g[384 + l];
        return codec_tile::hcc_decode_unit(lo, A, B, hb4, zero_sentinel);
    }
};

__device__ __forceinline__ float chain8(const uint4 wv, const float4 xa, const float4 xb, float acc) {
    acc = fmaf(__uint_as_float(wv.x << 16), xa.x, acc);
    acc = fmaf(__uint_as_float(wv.x & 0xFFFF0000u), xa.y, acc);
    acc = fmaf(__uint_as_float(wv.y << 16), xa.z, acc);
    acc = fmaf(__uint_as_float(wv.y & 0xFFFF0000u), xa.w, acc);
    acc = fmaf(__uint_as_float(wv.z << 16), xb.x, acc);
    acc = fmaf(__uint_as_float(wv.z & 0xFFFF0000u), xb.y, acc);
    acc = fmaf(__uint_as_float(wv.w << 16), xb.z, acc);
    acc = fmaf(__uint_as_float(wv.w & 0xFFFF0000u), xb.w, acc);
    return acc;
}

// RPW rows per warp; SMEM: the T activation vectors are staged in shared memory, else read from global (L1).
template <int T, int RPW, bool SMEM, class Src>
__global__ void chain_gemv_kernel(const Src W, const float* __restrict__ x, int x_stride, float* __restrict__ y, int y_stride, int rows,
                                  int cols) {
    extern __shared__ __align__(16) float4 s_xc[];  // [T][cols / 4]
    const int n_f4 = cols >> 2;
    if constexpr (SMEM) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4* xt = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * x_stride);
            for (int i = threadIdx.x; i < n_f4; i += blockDim.x) s_xc[t * n_f4 + i] = xt[i];
        }
        __syncthreads();
    }
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * (blockDim.x >> 5) + warp_id) * RPW;
    if (row0 >= rows) return;
    const int n_vec8 = cols >> 3;
    float acc[RPW][T];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.0f;
    for (int i = lane; i < n_vec8; i += 32) {
        uint4 wv[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r)
            if (row0 + r < rows) wv[r] = W.get(row0 + r, i);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float4 xa, xb;
            if constexpr (SMEM) {
                xa = s_xc[t * n_f4 + 2 * i];
                xb = s_xc[t * n_f4 + 2 * i + 1];
            } else {
                const float4* xt = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * x_stride);
                xa = xt[2 * i];
                xb = xt[2 * i + 1];
            }
#pragma unroll
            for (int r = 0; r < RPW; ++r)
                if (row0 + r < rows) acc[r][t] = chain8(wv[r], xa, xb, acc[r][t]);
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = warp_sum(acc[r][t]);
            if (lane == 0 && row0 + r < rows) y[static_cast<size_t>(t) * y_stride + row0 + r] = v;
        }
}

// rows <= 64: one block per row (bf16_gemv_smallrow_kernel order).
template <int T, class Src>
__global__ void smallrow_gemv_kernel(const Src W, const float* __restrict__ x, int x_stride, float* __restrict__ y, int y_stride,
                                     int rows, int cols) {
    __shared__ float s_red[T][8];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int n_vec8 = cols >> 3;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    for (int i = threadIdx.x; i < n_vec8; i += blockDim.x) {
        const uint4 wv = W.get(row, i);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4* xt = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * x_stride);
            acc[t] = chain8(wv, xt[2 * i], xt[2 * i + 1], acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = warp_sum(acc[t]);
        if ((threadIdx.x & 31) == 0) s_red[t][threadIdx.x >> 5] = acc[t];
    }
    __syncthreads();
    if (threadIdx.x < 32) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float tot = (threadIdx.x < 8) ? s_red[t][threadIdx.x] : 0.0f;
            tot = warp_sum(tot);
            if (threadIdx.x == 0) y[static_cast<size_t>(t) * y_stride + row] = tot;
        }
    }
}

// ------------------------------------------------------------------------------------------------ launchers
template <int T, int P, class S>
void launch_paged(const uint8_t* blob, const float* x, int xs, float* y, int ys, int rows, cudaStream_t s) {
    constexpr int kPerTokPage = static_cast<int>(kXPage) * 4;
    if constexpr (T * P * kPerTokPage <= kMaxXSmem) {
        constexpr int smem = T * P * kPerTokPage;
        auto k = paged_gemv_kernel<T, P, S, false>;
        static const int occ = prepare_dyn_smem(k, smem, 256);
        int grid = (rows + 7) / 8;
        const int cap = sm_count() * (occ < 2 ? occ : 2);
        if (grid > cap) grid = cap;
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(grid);
        cfg.blockDim = dim3(256);
        cfg.dynamicSmemBytes = smem;
        cfg.stream = s;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = bfuzed::pdl_supported() ? 1 : 0;
        cudaLaunchKernelEx(&cfg, k, blob, x, xs, y, ys, rows, static_cast<float*>(nullptr), static_cast<int*>(nullptr));
    } else {
        constexpr int PH = (T * 4 * kPerTokPage <= kMaxXSmem && P >= 4) ? 4 : (T * 2 * kPerTokPage <= kMaxXSmem ? 2 : 1);
        constexpr int smem = T * PH * kPerTokPage;
        auto k = phased_gemv_kernel<T, P, PH, S>;
        static const int occ = prepare_dyn_smem(k, smem, 256);
        int grid = (rows + 15) / 16;
        const int cap = sm_count() * occ;
        if (grid > cap) grid = cap;
        k<<<grid, 256, smem, s>>>(blob, x, xs, y, ys, rows);
    }
}

template <int T, class S>
void launch_page_order(const void* blob, const float* x, int xs, float* y, int ys, int rows, int cols, cudaStream_t s) {
    const uint8_t* b = static_cast<const uint8_t*>(blob);
    switch (cols) {
        case 1024: launch_paged<T, 1, S>(b, x, xs, y, ys, rows, s); return;
        case 2048: launch_paged<T, 2, S>(b, x, xs, y, ys, rows, s); return;
        case 4096: launch_paged<T, 4, S>(b, x, xs, y, ys, rows, s); return;
        case 512: {
            int grid = (rows / 2 + 7) / 8;
            if (grid > sm_count() * 2) grid = sm_count() * 2;
            small_gemv_kernel<T, 16, S><<<grid, 256, 0, s>>>(b, x, xs, y, ys, rows);
            return;
        }
        case 256: {
            int grid = (rows / 4 + 7) / 8;
            if (grid > sm_count() * 2) grid = sm_count() * 2;
            small_gemv_kernel<T, 8, S><<<grid, 256, 0, s>>>(b, x, xs, y, ys, rows);
            return;
        }
        default: break;
    }
    std::fprintf(stderr, "win_gemv: unsupported cols=%d for a page-order codec\n", cols);
    std::abort();
}

template <int T, int RPW, bool SMEM, class Src>
void launch_chain(const Src& W, const float* x, int xs, float* y, int ys, int rows, int cols, int warps, cudaStream_t s) {
    auto k = chain_gemv_kernel<T, RPW, SMEM, Src>;
    const int smem = SMEM ? T * cols * 4 : 0;
    static const int occ = prepare_dyn_smem(k, SMEM ? kMaxXSmem : 0, 256);   // raises the smem limit once
    (void)occ;
    const int grid = (rows + warps * RPW - 1) / (warps * RPW);
    k<<<grid, warps * 32, smem, s>>>(W, x, xs, y, ys, rows, cols);
}

template <int T, class Src>
void launch_chain_order(const Src& W, const float* x, int xs, float* y, int ys, int rows, int cols, cudaStream_t s) {
    if (rows <= 64) {
        smallrow_gemv_kernel<T, Src><<<rows, 256, 0, s>>>(W, x, xs, y, ys, rows, cols);
        return;
    }
    if (cols > 4096 || T * cols * 4 > kMaxXSmem) {
        launch_chain<T, 1, false, Src>(W, x, xs, y, ys, rows, cols, 8, s);
        return;
    }
    if (cols > 2048 || rows >= 4096) launch_chain<T, 2, true, Src>(W, x, xs, y, ys, rows, cols, 8, s);
    else if (T == 1 && rows <= 512) launch_chain<T, 1, true, Src>(W, x, xs, y, ys, rows, cols, 2, s);
    else launch_chain<T, 1, true, Src>(W, x, xs, y, ys, rows, cols, 8, s);
}

}  // namespace wing

void win_gemv_simt(const WeightMatrix& W, const float* x, int x_stride, float* y, int y_stride, int T, cudaStream_t s) {
    const int rows = static_cast<int>(W.rows()), cols = static_cast<int>(W.cols());
    switch (W.codec()) {
        case Codec::Dense16: {
            const void* blob = W.blob_for(Codec::Dense16);
            WIN_T_SWITCH(T, (wing::launch_page_order<TT, wing::D16Src>(blob, x, x_stride, y, y_stride, rows, cols, s)));
            return;
        }
        case Codec::RawOrderBf16: {
            const void* blob = W.raw_bf16();
            WIN_T_SWITCH(T, (wing::launch_page_order<TT, wing::RawPageSrc>(blob, x, x_stride, y, y_stride, rows, cols, s)));
            return;
        }
        case Codec::BFuzedQ: {
            const void* blob = W.blob_for(Codec::BFuzedQ);
            if (bq_dense4::is_dense4(blob) && (x_stride & 3) == 0 && bq_dense4::dense4_gemv_supported(cols, false)) {
                // load-time transcoded dense matrix (weights/bq_transcode.cu): the dense4 page kernel, the same page-order arithmetic
                bool pre = (kPdlDefault & kPdlDenseConsumer) != 0u;
                bq_dense4::dense4_gemv(blob, x, x_stride, y, y_stride, rows, cols, T, false, nullptr, nullptr, pre, s);
                return;
            }
            WIN_T_SWITCH(T, (wing::launch_page_order<TT, wing::QPageSrc>(blob, x, x_stride, y, y_stride, rows, cols, s)));
            return;
        }
        case Codec::RawBf16: {
            const wing::RawU4Src src{reinterpret_cast<const uint4*>(W.raw_bf16()), cols >> 3};
            WIN_T_SWITCH(T, (wing::launch_chain_order<TT, wing::RawU4Src>(src, x, x_stride, y, y_stride, rows, cols, s)));
            return;
        }
        case Codec::Hcc13: {
            // meta = exponent base (low 7 bits) | codec_tile::kHccZeroFlag for a zero-sentinel matrix
            const uint32_t meta = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(W.meta()));
            const wing::HccU4Src src{static_cast<const uint8_t*>(W.blob_for(Codec::Hcc13)), cols >> 8, (meta & 0x7Fu) * 0x01010101u,
                                     (meta & codec_tile::kHccZeroFlag) != 0u};
            WIN_T_SWITCH(T, (wing::launch_chain_order<TT, wing::HccU4Src>(src, x, x_stride, y, y_stride, rows, cols, s)));
            return;
        }
        default: break;
    }
    std::fprintf(stderr, "win_gemv: unknown codec %d\n", static_cast<int>(W.codec()));
    std::abort();
}

// A window of more than 8 rows runs in tiles of 8 rows (each column its own dots, the weights come from L2
// after the first tile): every row's bits are those of the T <= 8 launch, which are those of T = 1 (I1).
void win_gemv(const WeightMatrix& W, const float* x, int x_stride, float* y, int y_stride, int T, cudaStream_t s) {
    for (int t0 = 0; t0 < T; t0 += kWinMaxT)
        winmma::dispatch_win_gemv(W, x + static_cast<size_t>(t0) * x_stride, x_stride, y + static_cast<size_t>(t0) * y_stride, y_stride,
                                  std::min(kWinMaxT, T - t0), s);
}

}  // namespace bfuzed
