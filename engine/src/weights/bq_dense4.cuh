#pragma once
// Production dense-envelope form-4 (codec 5, form = 4) page loader, decoder, and GEMV kernels.
//
// Arithmetic = the BFuzed16 page-order dense role (gemv_window.cuh D16Src / RawPageSrc):
//   page = 1024 consecutive row-major elements; lane l owns [32 l, 32 l + 32); per page acc = 0, fmaf chain j = 0..31;
//   per row racc = 0, racc += page_dot (pages in order), warp xor-butterfly, lane 0 stores; lowest index wins argmax ties.
// Dense envelope: every page is either
//   * coded (mode 1, 3 <= k <= 6, narrow 1-byte exceptions, <= 128/page, <= 8/lane; bit 7 = exact: 1 -> fast_scale, 0 -> canon), or
//   * raw BF16 (mode 0, byte1 = 2, 8-byte header + 1024 word-interleaved BF16 values, 2056 B).
// Any page outside the envelope traps (guaranteed by bq_transcode.cu / encoder).
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "per_device.hpp"
#include "weights/bq_dense4_meta.hpp"
#include "weights/codec_tiles.cuh"
#include "window/pdl.hpp"

namespace bfuzed {
namespace bq_dense4 {
inline constexpr uint32_t kXPage = 1152u;         // smem floats per 1024-element x page: 32 lanes * 36 (bank-conflict-free LDS.128)
inline constexpr uint32_t kScalePage = 32u * 9u;  // float4 per 1024-column scale page (36 floats per 32 cols)
inline constexpr int kMaxSmem = 98304;            // 99 KB usable per block on SM 12.0

struct Regs {
    uint32_t pgo;
    uint32_t tile;
    uint32_t h0;
    uint32_t idw[4];
    uint32_t rw[6];
    uint32_t exw;
};

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gsrc) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gsrc) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

__device__ __forceinline__ uint32_t ld32_pg(const uint8_t* p) {
    return codec_tile::ld32_page<true>(p);
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}
__device__ __forceinline__ uint32_t prmt_sext(uint32_t a, uint32_t sel) { return prmt(a, 0u, sel); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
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

__device__ __forceinline__ void load_page_po(const uint8_t* base, const Meta& meta, uint32_t tile, uint32_t po, uint32_t lane,
                                             Regs& r) {
    r.pgo = meta.off_pg + po;
    const uint8_t* pg = base + r.pgo;
    r.tile = tile;
    const uint32_t h0 = ld32_pg(pg);
    const uint32_t h1 = ld32_pg(pg + 4);
    const uint8_t* ip = pg + 8u + 4u * lane;
#pragma unroll
    for (int i = 0; i < 4; ++i) r.idw[i] = ld32_pg(ip + 128u * i);
    const bool coded = (h0 & 0x7Fu) != 0u;
    const uint32_t nexc = coded ? (h1 & 0xFFFFu) : 0u;
    const uint32_t k = coded ? ((h0 >> 8) & 15u) : 6u;   // raw BF16 page: words 4..9 of lane travel in rw[0..5]
    const uint32_t wide = (h0 >> 15) & 1u;
    r.h0 = (nexc > 128u) ? (h0 | 0x40u) : h0;
    r.exw = (4u * lane < (nexc << wide)) ? ld32_pg(pg + 520u + 4u * lane) : 0u;
    const uint8_t* rb = pg + 520u + (((nexc << wide) + 3u) & ~3u) + 4u * lane;
#pragma unroll
    for (int i = 0; i < 6; ++i) r.rw[i] = (static_cast<uint32_t>(i) < k) ? ld32_pg(rb + 128u * i) : 0u;
}

template <int K, bool CANON, class ScaleFn, class Store>
__device__ __forceinline__ void coded_body_fn(const Regs& r, uint32_t M, uint32_t xlo, uint32_t xhi, float rs,
                                              ScaleFn& get_scale4, Store& st) {
    uint32_t cprev = 0u;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const uint32_t nib = r.idw[m];
        const uint32_t t1 = nib & (nib >> 1);
        const uint32_t mfm = t1 & (t1 >> 2) & 0x11111111u;
        const uint32_t incl = mfm * 0x11111111u;
        const uint32_t rsel = incl - mfm + cprev * 0x11111111u;
        cprev += __popc(mfm);
        const uint32_t sel2 = 0x32103210u + (mfm << 2);
        const uint32_t lo8 = nib & 0x0F0F0F0Fu;
        const uint32_t hi8 = (nib >> 4) & 0x0F0F0F0Fu;
        uint32_t wq[4];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const uint32_t d4 = prmt(lo8, hi8, hh ? 0x7362u : 0x5140u);
            const uint32_t x4 = prmt(xlo, xhi, hh ? (rsel >> 16) : rsel);
            const uint32_t e4 = prmt(d4, x4, hh ? (sel2 >> 16) : sel2);
            const float4 s4 = get_scale4(2 * m + hh, CANON);
            const float ss[4] = {s4.x, s4.y, s4.z, s4.w};
#pragma unroll
            for (int pr = 0; pr < 2; ++pr) {
                uint32_t bits[2];
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int t = 2 * pr + u;
                    const int e = 8 * m + 4 * hh + t;
                    const uint32_t sidv = prmt_sext(e4, ((0x8u | t) << 12) | ((0x8u | t) << 8) | ((0x8u | t) << 4) | static_cast<uint32_t>(t));
                    const uint32_t y = sidv * (1u << K) + M;
                    constexpr uint32_t mask = (1u << K) - 1u;
                    const int bit = e * K;
                    const int wi = bit >> 5;
                    const int sh = bit & 31;
                    uint32_t a;
                    if (sh + K <= 32) a = (sh == 0) ? r.rw[wi] : (r.rw[wi] >> sh);
                    else a = __funnelshift_r(r.rw[wi], r.rw[wi + 1 < 6 ? wi + 1 : 5], static_cast<uint32_t>(sh));
                    bits[u] = (a & mask) | y;
                }
                if constexpr (CANON) {
                    wq[2 * hh + pr] = codec_tile::bq::dq_canon(static_cast<int32_t>(bits[0] - 0x4B400000u),
                                                               static_cast<int32_t>(bits[1] - 0x4B400000u),
                                                               rs, ss[2 * pr], ss[2 * pr + 1]);
                } else {
                    const float f0 = codec_tile::bq::add_rn(__uint_as_float(bits[0]), -12582912.0f);
                    const float f1 = codec_tile::bq::add_rn(__uint_as_float(bits[1]), -12582912.0f);
                    wq[2 * hh + pr] = codec_tile::bq::pack_bf16x2(codec_tile::bq::mul_rn(f0, ss[2 * pr]),
                                                                  codec_tile::bq::mul_rn(f1, ss[2 * pr + 1]));
                }
            }
        }
        st(m, wq[0], wq[1], wq[2], wq[3]);
    }
}

template <class ScaleFn, class Store>
__device__ __forceinline__ void decode_page_fn(const uint8_t* base, const Regs& r, uint32_t lane, float rs,
                                               ScaleFn& get_scale4, Store& st) {
    const uint32_t h0 = r.h0;
    const uint32_t mode = h0 & 0x7Fu;
    if (mode == 0u) {   // raw BF16 page (mode=0, byte1=2, 2056 B, word-interleaved)
        if (((h0 >> 8) & 0xFFu) != 2u) __trap();
        const uint8_t* pg = base + r.pgo + 8u + 4u * lane;
        const uint32_t w10 = ld32_pg(pg + 128u * 10), w11 = ld32_pg(pg + 128u * 11), w12 = ld32_pg(pg + 128u * 12);
        const uint32_t w13 = ld32_pg(pg + 128u * 13), w14 = ld32_pg(pg + 128u * 14), w15 = ld32_pg(pg + 128u * 15);
        st(0, r.idw[0], r.idw[1], r.idw[2], r.idw[3]);
        st(1, r.rw[0], r.rw[1], r.rw[2], r.rw[3]);
        st(2, r.rw[4], r.rw[5], w10, w11);
        st(3, w12, w13, w14, w15);
        return;
    }
    const uint32_t kb = (h0 >> 8) & 0xFFu;
    uint32_t cnt = 0u;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const uint32_t x = r.idw[m];
        cnt += __popc(x & (x >> 1) & (x >> 2) & (x >> 3) & 0x11111111u);
    }
    if (mode != 1u || kb < 3u || kb > 6u || __any_sync(0xFFFFFFFFu, cnt > 8u)) __trap();
    uint32_t scan = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t t = __shfl_up_sync(0xFFFFFFFFu, scan, o);
        if (lane >= static_cast<uint32_t>(o)) scan += t;
    }
    const uint32_t rank0 = scan - cnt;
    const uint32_t wi = rank0 >> 2;
    const uint32_t sh = (rank0 & 3u) * 8u;
    const uint32_t x0 = __shfl_sync(0xFFFFFFFFu, r.exw, wi);
    const uint32_t x1 = __shfl_sync(0xFFFFFFFFu, r.exw, wi + 1u);
    const uint32_t x2 = __shfl_sync(0xFFFFFFFFu, r.exw, wi + 2u);
    const uint32_t xlo = __funnelshift_r(x0, x1, sh);
    const uint32_t xhi = __funnelshift_r(x1, x2, sh);
    const int32_t base_v = static_cast<int32_t>(h0) >> 16;
    if ((h0 & 0x80u) != 0u) {
        switch (kb) {
            case 3: coded_body_fn<3, false>(r, 0x4B400000u + (static_cast<uint32_t>(base_v) << 3), xlo, xhi, rs, get_scale4, st); break;
            case 4: coded_body_fn<4, false>(r, 0x4B400000u + (static_cast<uint32_t>(base_v) << 4), xlo, xhi, rs, get_scale4, st); break;
            case 5: coded_body_fn<5, false>(r, 0x4B400000u + (static_cast<uint32_t>(base_v) << 5), xlo, xhi, rs, get_scale4, st); break;
            default: coded_body_fn<6, false>(r, 0x4B400000u + (static_cast<uint32_t>(base_v) << 6), xlo, xhi, rs, get_scale4, st); break;
        }
    } else {
        switch (kb) {
            case 3: coded_body_fn<3, true>(r, 0x4B400000u + (static_cast<uint32_t>(base_v) << 3), xlo, xhi, rs, get_scale4, st); break;
            case 4: coded_body_fn<4, true>(r, 0x4B400000u + (static_cast<uint32_t>(base_v) << 4), xlo, xhi, rs, get_scale4, st); break;
            case 5: coded_body_fn<5, true>(r, 0x4B400000u + (static_cast<uint32_t>(base_v) << 5), xlo, xhi, rs, get_scale4, st); break;
            default: coded_body_fn<6, true>(r, 0x4B400000u + (static_cast<uint32_t>(base_v) << 6), xlo, xhi, rs, get_scale4, st); break;
        }
    }
}

// SMEM-staged scale variant (hot dense4 GEMV / lm_head).
template <class Store>
__device__ __forceinline__ void decode_page(const uint8_t* base, const Regs& r, uint32_t lane,
                                            const float4* sp, const float4* spx, float rs, Store& st) {
    auto get_s4 = [sp, spx](int idx, bool canon) -> float4 {
        return canon ? spx[idx] : sp[idx];
    };
    decode_page_fn(base, r, lane, rs, get_s4, st);
}

// Direct L1 (__ldg) scale variant (0 bytes scale SMEM; used by gdn_outproj_q_kernel, decompress, gather, narrow shapes).
template <class Store>
__device__ __forceinline__ void decode_page_ldg(const uint8_t* base, const Meta& meta, const Regs& r, uint32_t lane,
                                                uint32_t col_base, float rs, Store& st) {
    const float4* fs4 = reinterpret_cast<const float4*>(base + meta.off_fs + 4u * col_base);
    const float4* fsx4 = meta.off_fsx ? reinterpret_cast<const float4*>(base + meta.off_fsx + 4u * col_base) : nullptr;
    auto get_s4 = [fs4, fsx4](int idx, bool canon) -> float4 {
        return __ldg((canon ? fsx4 : fs4) + idx);
    };
    decode_page_fn(base, r, lane, rs, get_s4, st);
}

// Single-page decompression helper for wm_bq_decompress_kernel / bq_f4_decompress_dense (warp-collective).
__device__ __forceinline__ void decompress_page_to_bf16(const uint8_t* base, uint32_t cols, uint32_t page, uint32_t lane,
                                                        uint16_t* __restrict__ out_bf16) {
    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(base);
    Meta meta;
    meta.off_rs  = __ldg(hdr + 6);
    meta.off_fs  = __ldg(hdr + 7);
    meta.off_po  = __ldg(hdr + 8);
    meta.off_pg  = __ldg(hdr + 9);
    meta.off_fsx = __ldg(hdr + 13);
    const uint32_t po = __ldg(reinterpret_cast<const uint32_t*>(base + meta.off_po) + page);
    const float rs = __ldg(reinterpret_cast<const float*>(base + meta.off_rs));
    Regs r;
    load_page_po(base, meta, page, po, lane, r);
    uint32_t row, col_base;
    codec_tile::bq::page_coords(cols, page, lane, row, col_base);
    (void)row;
    uint4* const dst = reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(page) * 1024u + 32u * lane);
    auto st = [dst](int m, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
        dst[m] = make_uint4(w0, w1, w2, w3);
    };
    decode_page_ldg(base, meta, r, lane, col_base, rs, st);
}

// Stage pages [p0, p0 + np) of T activation vectors into [T][np][kXPage] via cp.async 16 B.
template <int T>
__device__ __forceinline__ void stage_x(float* s_x, const float* __restrict__ x, int x_stride, int p0, int np) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float* xt = x + static_cast<size_t>(t) * x_stride + p0 * 1024;
        for (int i = threadIdx.x; i < np * 256; i += blockDim.x) {
            const int e = 4 * i;
            cp_async16(s_x + t * (np * kXPage) + (e >> 10) * kXPage + ((e & 1023) >> 5) * 36 + (e & 31), xt + e);
        }
    }
}

__device__ __forceinline__ void resolve_meta(const uint8_t* base, Meta& meta) {
    if (meta.off_pg == 0u) {
        const uint32_t* hdr = reinterpret_cast<const uint32_t*>(base);
        meta.off_rs  = __ldg(hdr + 6);
        meta.off_fs  = __ldg(hdr + 7);
        meta.off_po  = __ldg(hdr + 8);
        meta.off_pg  = __ldg(hdr + 9);
        meta.off_fsx = __ldg(hdr + 13);
    }
}

// ---- STATIC schedule kernel (supports phased x staging when T * P * 4608 + 2 * P * 4608 > kMaxSmem) ----
template <int T, int P, int WPC, int PH, bool ARGMAX>
__global__ void __launch_bounds__(WPC * 32, 1)
dense4_static_kernel(const void* __restrict__ blob, const float* __restrict__ x, int x_stride, float* __restrict__ y,
                     int y_stride, int rows, float* __restrict__ part_val, int* __restrict__ part_idx, Meta meta,
                     bool pdl_pre) {
    static_assert(P % PH == 0);
    constexpr int NPH = P / PH;
    constexpr int NR = (NPH == 1) ? 1 : 2;
    constexpr uint32_t kTok4 = PH * kXPage / 4;
    extern __shared__ __align__(16) float smem[];
    float* const s_x = smem;                                                   // [T][PH][kXPage]
    float4* const s_fs4 = reinterpret_cast<float4*>(smem + T * PH * kXPage);   // [P][kScalePage]
    float4* const s_fsx4 = s_fs4 + P * kScalePage;                             // [P][kScalePage]
    __shared__ float s_v[ARGMAX ? T : 1][WPC];
    __shared__ int s_i[ARGMAX ? T : 1][WPC];

    const uint8_t* const base = static_cast<const uint8_t*>(blob);
    resolve_meta(base, meta);

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t* const pot = reinterpret_cast<const uint32_t*>(base + meta.off_po);
    const float rs = __ldg(reinterpret_cast<const float*>(base + meta.off_rs));
    const uint32_t r0 = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(rows) / gridDim.x);
    const uint32_t r1 = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx.x + 1u) * static_cast<uint64_t>(rows) / gridDim.x);
    const uint32_t n_rows = r1 - r0;
    const uint32_t n_sweeps = (n_rows + WPC * NR - 1u) / (WPC * NR);
    const uint32_t n_items = n_sweeps * NPH * NR * PH;

    auto item_row_page = [&](uint32_t it, uint32_t& row, uint32_t& page) {
        constexpr uint32_t per_sweep = NPH * NR * PH;
        const uint32_t s = it / per_sweep;
        const uint32_t w = it - s * per_sweep;
        const uint32_t ph = w / (NR * PH);
        const uint32_t rr = (w / PH) % NR;
        const uint32_t pi = w % PH;
        row = r0 + warp + (s * NR + rr) * WPC;
        page = ph * PH + pi;
        row = (row < r1 && it < n_items) ? row : 0xFFFFFFFFu;
    };
    auto item_tile = [&](uint32_t it, uint32_t& tile) -> bool {
        uint32_t row, page;
        item_row_page(it, row, page);
        tile = row * P + page;
        return row != 0xFFFFFFFFu;
    };

    if (!pdl_pre) pdl_wait();
    Regs cur;
    uint32_t tile_c, tile_n, po_n;
    const bool v0 = item_tile(0u, tile_c);
    const uint32_t po_c = v0 ? __ldg(pot + tile_c) : 0u;
    const bool v1 = item_tile(1u, tile_n);
    po_n = v1 ? __ldg(pot + tile_n) : 0u;
    {
        const float* const fs = reinterpret_cast<const float*>(base + meta.off_fs);
        for (uint32_t i = threadIdx.x; i < static_cast<uint32_t>(P) * 256u; i += blockDim.x)
            cp_async16(&s_fs4[(i >> 3) * 9 + (i & 7u)], fs + 4u * i);
        if (meta.off_fsx != 0u) {
            const float* const fsx = reinterpret_cast<const float*>(base + meta.off_fsx);
            for (uint32_t i = threadIdx.x; i < static_cast<uint32_t>(P) * 256u; i += blockDim.x)
                cp_async16(&s_fsx4[(i >> 3) * 9 + (i & 7u)], fsx + 4u * i);
        }
    }
    pdl_wait();
    stage_x<T>(s_x, x, x_stride, 0, PH);
    cp_async_commit();
    if (v0) load_page_po(base, meta, tile_c, po_c, lane, cur);
    cp_async_wait_all();
    __syncthreads();

    float best[ARGMAX ? T : 1];
    int best_i[ARGMAX ? T : 1];
    if constexpr (ARGMAX) {
#pragma unroll
        for (int t = 0; t < T; ++t) { best[t] = -FLT_MAX; best_i[t] = 0x7FFFFFFF; }
    }
    const float4* const xl = reinterpret_cast<const float4*>(s_x + lane * 36u);

    float racc[NR][T];
    uint32_t it = 0u;
    for (uint32_t sw = 0; sw < n_sweeps; ++sw) {
#pragma unroll
        for (int r = 0; r < NR; ++r)
#pragma unroll
            for (int t = 0; t < T; ++t) racc[r][t] = 0.0f;
#pragma unroll 1
        for (int ph = 0; ph < NPH; ++ph) {
            if constexpr (NPH > 1) {
                if (ph > 0 || sw > 0) {
                    __syncthreads();
                    stage_x<T>(s_x, x, x_stride, ph * PH, PH);
                    cp_async_commit();
                    cp_async_wait_all();
                    __syncthreads();
                }
            }
#pragma unroll
            for (int rr = 0; rr < NR; ++rr) {
#pragma unroll 1
                for (int pi = 0; pi < PH; ++pi, ++it) {
                    Regs nxt;
                    uint32_t tn, tnn;
                    const bool vn = item_tile(it + 1u, tn);
                    if (vn) load_page_po(base, meta, tn, po_n, lane, nxt);
                    const bool vnn = item_tile(it + 2u, tnn);
                    const uint32_t po_nn = vnn ? __ldg(pot + tnn) : 0u;
                    uint32_t row_i, page_i;
                    item_row_page(it, row_i, page_i);
                    if (row_i != 0xFFFFFFFFu) {
                        float a[T];
#pragma unroll
                        for (int t = 0; t < T; ++t) a[t] = 0.0f;
                        const float4* const xs = xl + pi * (kXPage / 4);
                        auto st = [&](int m, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
                            fma4<T>(__uint_as_float(w0 << 16), __uint_as_float(w0 & 0xFFFF0000u),
                                    __uint_as_float(w1 << 16), __uint_as_float(w1 & 0xFFFF0000u), xs, kTok4, 2 * m, a);
                            fma4<T>(__uint_as_float(w2 << 16), __uint_as_float(w2 & 0xFFFF0000u),
                                    __uint_as_float(w3 << 16), __uint_as_float(w3 & 0xFFFF0000u), xs, kTok4, 2 * m + 1, a);
                        };
                        decode_page(base, cur, lane, s_fs4 + 9u * (page_i * 32u + lane), s_fsx4 + 9u * (page_i * 32u + lane), rs, st);
#pragma unroll
                        for (int t = 0; t < T; ++t) racc[rr][t] += a[t];
                    }
                    cur = nxt;
                    po_n = po_nn;
                }
            }
        }
#pragma unroll
        for (int rr = 0; rr < NR; ++rr) {
            const uint32_t row = r0 + warp + (sw * NR + rr) * WPC;
            if (row < r1) {
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const float v = warp_sum(racc[rr][t]);
                    if (lane == 0u) {
                        y[static_cast<size_t>(t) * y_stride + row] = v;
                        if constexpr (ARGMAX) {
                            if (v > best[t] || (v == best[t] && static_cast<int>(row) < best_i[t])) {
                                best[t] = v;
                                best_i[t] = static_cast<int>(row);
                            }
                        }
                    }
                }
            }
        }
    }
    if constexpr (ARGMAX) {
        if (lane == 0u) {
#pragma unroll
            for (int t = 0; t < T; ++t) { s_v[t][warp] = best[t]; s_i[t][warp] = best_i[t]; }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int t = 0; t < T; ++t) {
                float bv = s_v[t][0];
                int bi = s_i[t][0];
                for (int w = 1; w < WPC; ++w) {
                    if (s_v[t][w] > bv || (s_v[t][w] == bv && s_i[t][w] < bi)) { bv = s_v[t][w]; bi = s_i[t][w]; }
                }
                part_val[t * gridDim.x + blockIdx.x] = bv;
                part_idx[t * gridDim.x + blockIdx.x] = bi;
            }
        }
    }
}

template <int T, int P>
constexpr int default_wpc() {
    return (T >= 7) ? (P >= 4 ? 8 : 12) : (T <= 2 ? 24 : 16);
}

template <int T, int P>
constexpr int default_ph() {
    constexpr int full = (T * P + 2 * P) * 4608;
    if (full <= kMaxSmem) return P;
    return (P >= 4 && (T * 2 + 2 * P) * 4608 <= kMaxSmem) ? 2 : 1;
}

// One launch of the static-schedule dense GEMV: y[t][row] = W[row] . x[t] for t < T (x rows 16 B aligned: x_stride % 4 == 0).
// ARGMAX: also writes the per-block (value, lowest index) maxima of every token to part_val / part_idx[t * grid + block]; returns grid.
template <int T, int P, bool ARGMAX>
inline int launch_gemv(const void* blob, const float* x, int x_stride, float* y, int y_stride, int rows, float* part_val,
                       int* part_idx, bool pdl_pre, cudaStream_t s) {
    constexpr int WPC = default_wpc<T, P>();
    constexpr int PH = default_ph<T, P>();
    constexpr int smem = (T * PH + 2 * P) * 4608;
    auto k_stat = dense4_static_kernel<T, P, WPC, PH, ARGMAX>;
    static const bool attr_set = [&] {
        cudaFuncSetAttribute(k_stat, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        return true;
    }();
    (void)attr_set;

    int grid = device_sm_count();
    constexpr int rpw = WPC * ((P / PH == 1) ? 1 : 2);
    const int need = (rows + rpw - 1) / rpw;
    if (grid > need) grid = need;
    if (grid < 1) grid = 1;

    const Meta meta = lookup_meta(blob);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(WPC * 32);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = s;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = bfuzed::pdl_supported() ? 1 : 0;
    cudaLaunchKernelEx(&cfg, k_stat, blob, x, x_stride, y, y_stride, rows, part_val, part_idx, meta, pdl_pre);
    return ARGMAX ? grid : 0;
}

}  // namespace bq_dense4
}  // namespace bfuzed
