// WeightMatrix access paths. wm_gemv is the T = 1 window GEMV (window/gemv_window.cu) of the tensor's codec, which is
// bit-identical to the reference decode kernels (window invariant I2). wm_gather_rows / wm_decompress give BF16 words of any codec; the
// Dense16 decode (launch_dense16_decompress) runs on CodecTileLoader<Dense16>.
#include "weight_matrix.hpp"

#include "codec_tiles.cuh"
#include "weights/bq_transcode.hpp"
#include "bq_legacy.cuh"
#include "hcc_access.hpp"
#include "weights/dense16.hpp"
#include "window/window_ops.hpp"

#include <cstdio>
#include <cstdlib>

namespace bfuzed {
// The registry (weight_matrix.hpp) and the tile loaders (codec_tiles.cuh) must name the same codecs.
static_assert(kCodecTable[0].tile_codec == static_cast<uint8_t>(TileCodec::RawBf16) &&
                  kCodecTable[1].tile_codec == static_cast<uint8_t>(TileCodec::RawOrderBf16) &&
                  kCodecTable[2].tile_codec == static_cast<uint8_t>(TileCodec::Dense16) &&
                  kCodecTable[3].tile_codec == static_cast<uint8_t>(TileCodec::Hcc13) &&
                  kCodecTable[4].tile_codec == static_cast<uint8_t>(TileCodec::BFuzedQ) &&
                  kExpertCodecTable[0].tile_codec == static_cast<uint8_t>(TileCodec::Dict3B) &&
                  kExpertCodecTable[1].tile_codec == static_cast<uint8_t>(TileCodec::BFuzedQ),
              "codec registry and TileCodec out of sync");

namespace {
[[noreturn]] void wm_unsupported(Codec c) {
    std::fprintf(stderr, "FATAL: WeightMatrix: no access path for codec %d (%s) in this build: not available yet\n", static_cast<int>(c),
                 codec_name(c));
    std::abort();
}

void wm_check(cudaError_t ce, const char* what) {
    if (ce != cudaSuccess) {
        std::fprintf(stderr, "FATAL: WeightMatrix: %s: %s\n", what, cudaGetErrorString(ce));
        std::abort();
    }
}

// One warp decodes one 1024-element TENSOR_DICT_3B page of a selected row and writes the part that belongs to that row.
// cols >= 1024 (multiple of 1024): a row is cols / 1024 whole pages. cols < 1024 (divides 1024): a page holds
// 1024 / cols rows and the warp keeps only the lanes of the wanted one.
__global__ void wm_gather_d16_kernel(const uint8_t* __restrict__ blob, uint32_t n_pages, uint32_t cols,
                                     const int32_t* __restrict__ ids, int n, uint16_t* __restrict__ dst) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t task = blockIdx.x * 8u + (threadIdx.x >> 5);
    const uint32_t ppr = cols >= 1024u ? cols / 1024u : 1u;
    if (task >= static_cast<uint32_t>(n) * ppr) return;
    const uint32_t i = task / ppr, part = task % ppr;
    const uint64_t first = static_cast<uint64_t>(ids[i]) * cols;            // first element of the row
    const uint32_t page = static_cast<uint32_t>(first / 1024u) + part;
    const uint32_t lo = cols >= 1024u ? 0u : static_cast<uint32_t>(first % 1024u);   // row start inside the page
    const uint32_t len = cols >= 1024u ? 1024u : cols;
    uint16_t* out = dst + static_cast<size_t>(i) * cols + static_cast<size_t>(part) * 1024u;

    const uint32_t* off = reinterpret_cast<const uint32_t*>(blob + 16);
    const uint8_t* pg = blob + ((16u + (n_pages + 1u) * 4u + 15u) & ~15u) + off[page];
    const uint32_t e0 = lane * 32u;                       // this lane's elements are [e0, e0 + 32) of the page
    const bool mine = e0 >= lo && e0 < lo + len;          // len and lo are multiples of 32

    if (pg[0] == 0u) {                                    // raw-BF16 fallback page
        if (mine) {
            const uint16_t* rp = reinterpret_cast<const uint16_t*>(pg + 8) + e0;
            for (int j = 0; j < 32; ++j) out[e0 - lo + j] = rp[j];
        }
        return;
    }
    const uint32_t* ip = reinterpret_cast<const uint32_t*>(pg + 1032u + 12u * lane);
    const uint32_t idw[3] = {ip[0], ip[1], ip[2]};
    uint32_t ids3[32];
    uint32_t cnt = 0u;
    for (int j = 0; j < 32; ++j) {
        const int bo = j * 3, wi = bo >> 5, sh = bo & 31;
        const uint32_t hi = (wi < 2) ? idw[wi + 1] : 0u;
        ids3[j] = __funnelshift_r(idw[wi], hi, sh) & 7u;
        cnt += (ids3[j] == 7u);
    }
    uint32_t scan = cnt;                                  // exclusive prefix count of exceptions over the lanes
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t t = __shfl_up_sync(0xFFFFFFFFu, scan, o);
        if (lane >= static_cast<uint32_t>(o)) scan += t;
    }
    uint32_t rank = scan - cnt;
    if (!mine) return;
    for (int j = 0; j < 32; ++j) {
        const uint32_t sm = pg[8u + e0 + j];
        const uint32_t ex = (ids3[j] == 7u) ? pg[1416u + rank++] : blob[ids3[j]];
        out[e0 - lo + j] = static_cast<uint16_t>((sm & 0x7Fu) | (ex << 7) | ((sm & 0x80u) << 8));
    }
}

__global__ void wm_gather_raw_kernel(const uint16_t* __restrict__ W, uint32_t cols, const int32_t* __restrict__ ids, int n,
                                     uint16_t* __restrict__ dst) {
    const size_t total = static_cast<size_t>(n) * cols;
    for (size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; k < total;
         k += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t i = k / cols;
        dst[k] = W[static_cast<size_t>(ids[i]) * cols + (k - i * cols)];
    }
}

// HCC (lossless 13-bit HC codec, weights/hcc_registry.cu): one group = 256 elements = 32 units of 8 elements,
// [32 x 8 B low bytes][32 x 4 B exponent nibbles][32 x 1 B sign bits]; hi byte = sign << 7 | (hb + nibble).
// One thread decodes one unit. ids == nullptr: rows 0..n-1 (full decompression), else the selected rows.
__global__ void wm_hcc_decode_kernel(const uint8_t* __restrict__ src, uint32_t hb4, bool zero_sentinel, uint32_t units_per_row,
                                     const int32_t* __restrict__ ids, int n, uint16_t* __restrict__ dst) {
    const size_t total = static_cast<size_t>(n) * units_per_row;
    for (size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; k < total;
         k += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t i = k / units_per_row;
        const size_t row = ids ? static_cast<size_t>(ids[i]) : i;
        const size_t u = row * units_per_row + (k - i * units_per_row);
        const uint8_t* g = src + (u >> 5) * kHccBytesPerGroup;
        const uint32_t l = static_cast<uint32_t>(u & 31);
        const uint2 lo = reinterpret_cast<const uint2*>(g)[l];
        const uint32_t A = *reinterpret_cast<const uint32_t*>(g + 256 + 4 * l);
        const uint32_t B = g[384 + l];
        reinterpret_cast<uint4*>(dst)[k] = codec_tile::hcc_decode_unit(lo, A, B, hb4, zero_sentinel);
    }
}

void hcc_decode_rows(const WeightMatrix& W, const int32_t* d_ids, int n, uint16_t* dst, cudaStream_t s) {
    const uint32_t units_per_row = W.cols() / 8u;
    // meta = base (low 7 bits) | codec_tile::kHccZeroFlag for a zero-sentinel (Hcc13z) matrix
    const uint32_t meta = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(W.meta()));
    const uint32_t hb4 = (meta & 0x7Fu) * 0x01010101u;
    const bool zero_sentinel = (meta & codec_tile::kHccZeroFlag) != 0u;
    const size_t total = static_cast<size_t>(n) * units_per_row;
    const unsigned grid = static_cast<unsigned>(total / 256 + 1 < 4096 ? total / 256 + 1 : 4096);
    wm_hcc_decode_kernel<<<grid, 256, 0, s>>>(static_cast<const uint8_t*>(W.blob_for(Codec::Hcc13)), hb4, zero_sentinel, units_per_row, d_ids, n, dst);
    wm_check(cudaPeekAtLastError(), "HCC decode launch");
}

// Dense16 -> row-major BF16: one warp per 1024-element page through the Dense16 tile loader (warp-collective decode), 64 contiguous bytes
// per lane written as 32-bit words (the output only has to be 4-byte aligned).
__global__ void __launch_bounds__(256, 2) wm_dense16_decompress_kernel(const void* __restrict__ blob, uint32_t rows, uint32_t cols,
                                                                       uint32_t n_pages, uint16_t* __restrict__ out) {
    using L = CodecTileLoader<TileCodec::Dense16>;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t page = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (page >= n_pages) return;
    const L::Blob b = L::parse(blob, rows, cols);
    L::Regs r;
    L::load(b, page, lane, r);
    uint32_t w[L::kWords];
    L::decode_bf16x2_tile(b, r, lane, w);
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(out + static_cast<size_t>(page) * 1024u + 32u * lane);
#pragma unroll
    for (int i = 0; i < L::kWords; ++i) dst32[i] = w[i];
}

// BFuzedQ (codec 5) -> row-major BF16, ONE kernel for every form (the host cannot read the blob header without a sync): one warp per 1024-element
// work item = a 1024-element page (form 4, and the Dict3B blob of a lossless matrix) or a 16 x 64 unit (form 5). `kind` is uniform per matrix.
// Pages: 64 contiguous bytes per lane. Units: decoded into the A registers, staged in shared memory (row stride 36 words: conflict-free fragment
// writes and 16-byte row reads), then written as 128-byte row segments.
__global__ void __launch_bounds__(256, 2) wm_bq_decompress_kernel(const void* __restrict__ blob, uint32_t rows, uint32_t cols, uint32_t n_items,
                                                                    uint16_t* __restrict__ out) {
    using L = CodecTileLoader<TileCodec::BFuzedQ>;
    __shared__ __align__(16) uint32_t stage[8][16 * 36];
    const uint32_t lane = threadIdx.x & 31u, wp = threadIdx.x >> 5;
    const uint32_t item = blockIdx.x * 8u + wp;
    if (item >= n_items) return;   // uniform per warp; no block barrier follows
    {   // first-generation coded matrix (header form 0, Huffman pages: the dense matrices of the EXL3 level files): its own page decoder
        const uint32_t* const hw = reinterpret_cast<const uint32_t*>(blob);
        if (__ldg(hw + bql::kMode) == 1u && __ldg(hw + bql::kForm) == 0u) {
            bql::bq_legacy_page(static_cast<const uint8_t*>(blob), item, lane, out);
            return;
        }
    }
    const L::Blob b = L::parse(blob, rows, cols);
    if (b.kind != L::kKindFrag) {
        L::Regs r;
        L::load(b, item, lane, r);
        uint32_t w[L::kWords];
        L::decode_bf16x2_tile(b, r, lane, w);
        uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>(item) * 1024u + 32u * lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = make_uint4(w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]);
        return;
    }
    L::UnitRegs r;
    L::load_unit(b, item, lane, r);
    const L::UnitGeom g = L::unit_geom(b, item, lane);
    const float4* sp = L::fast_scale4(b) + 4u * (g.col0 >> 4) + (lane & 3u);
    uint32_t* S = stage[wp];
    const uint32_t gg = lane >> 2, mm = lane & 3u;
    auto st = [&](int s, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
        S[gg * 36u + 8u * s + mm] = a0;
        S[(gg + 8u) * 36u + 8u * s + mm] = a1;
        S[gg * 36u + 8u * s + mm + 4u] = a2;
        S[(gg + 8u) * 36u + 8u * s + mm + 4u] = a3;
    };
    L::decode_unit(b, r, lane, g.col0, g.rs, sp, st);
    __syncwarp();
    const uint32_t row0a = g.row_a - gg, row0b = g.row_b - gg;   // matrix rows of block rows 0 and 8
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t idx = static_cast<uint32_t>(i) * 32u + lane, r16 = idx >> 3, chunk = idx & 7u;
        const uint32_t row = r16 < 8u ? row0a + r16 : row0b + (r16 - 8u);
        *reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * cols + g.col0 + 8u * chunk) = *reinterpret_cast<const uint4*>(&S[r16 * 36u + 4u * chunk]);
    }
}

// BFuzedQ row gather: one warp per (selected row, 64-column part). Pages (form 4 / lossless): the part is the page of the row (cols >= 1024) and
// the warp decodes the whole page, keeping the lanes of the row; parts beyond the row's pages return. Units (form 5): the part is the unit of
// the row's 16-row block that holds columns [64 part, +64) (gate_up: u = 32 tile_m + part), decoded whole, the lanes of the wanted block row write.
__global__ void __launch_bounds__(256, 2) wm_bq_gather_kernel(const void* __restrict__ blob, uint32_t rows, uint32_t cols, const int32_t* __restrict__ ids,
                                                               int n, uint16_t* __restrict__ dst) {
    using L = CodecTileLoader<TileCodec::BFuzedQ>;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t parts = cols >> 6;
    const uint32_t task = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (task >= static_cast<uint32_t>(n) * parts) return;
    const uint32_t i = task / parts, part = task - i * parts;
    const uint32_t row = static_cast<uint32_t>(ids[i]);
    const L::Blob b = L::parse(blob, rows, cols);
    uint16_t* const orow = dst + static_cast<size_t>(i) * cols;
    if (b.kind != L::kKindFrag) {
        const uint32_t ppr = cols >= 1024u ? cols >> 10 : 1u;
        if (part >= ppr) return;
        const uint64_t first = static_cast<uint64_t>(row) * cols;
        const uint32_t page = static_cast<uint32_t>(first >> 10) + part;
        const uint32_t lo = cols >= 1024u ? 0u : static_cast<uint32_t>(first & 1023u), len = cols >= 1024u ? 1024u : cols;
        L::Regs r;
        L::load(b, page, lane, r);
        uint32_t w[L::kWords];
        L::decode_bf16x2_tile(b, r, lane, w);
        const uint32_t e0 = lane * 32u;
        if (e0 >= lo && e0 < lo + len) {
            uint4* o = reinterpret_cast<uint4*>(orow + static_cast<size_t>(part) * 1024u + (e0 - lo));
#pragma unroll
            for (int q = 0; q < 4; ++q) o[q] = make_uint4(w[4 * q], w[4 * q + 1], w[4 * q + 2], w[4 * q + 3]);
        }
        return;
    }
    uint32_t unit, r16, col0;
    if (b.nrs > 1u) {   // gate_up: u = 32 tile_m + 2 w + h, part = 2 w + h
        const uint32_t lo_half = row < 512u ? 0u : 1u;
        unit = 32u * ((row - 512u * lo_half) >> 3) + part;
        r16 = 8u * lo_half + (row & 7u);
        col0 = ((part & 1u) << 10) + ((part >> 1) << 6);
    } else {
        unit = (cols >> 6) * (row >> 4) + part;
        r16 = row & 15u;
        col0 = part << 6;
    }
    L::UnitRegs r;
    L::load_unit(b, unit, lane, r);
    const float4* sp = L::fast_scale4(b) + 4u * (col0 >> 4) + (lane & 3u);
    const uint32_t gg = lane >> 2, mm = lane & 3u;
    const bool hi = r16 >= 8u, mine = gg == (r16 & 7u);
    uint32_t* const o32 = reinterpret_cast<uint32_t*>(orow + col0);
    auto st = [&](int s, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
        if (mine) {
            o32[8 * s + mm] = hi ? a1 : a0;
            o32[8 * s + mm + 4] = hi ? a3 : a2;
        }
    };
    L::decode_unit(b, r, lane, col0, codec_tile::bq::row_step(b.base, b.nrs, row), sp, st);
}

}  // namespace

void launch_dense16_decompress(const void* blob, uint16_t* out_bf16, int rows, int cols, cudaStream_t stream) {
    const uint32_t n_pages = static_cast<uint32_t>((static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols)) / 1024ull);
    if (n_pages == 0) return;
    wm_dense16_decompress_kernel<<<(n_pages + 7u) / 8u, 256, 0, stream>>>(blob, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), n_pages, out_bf16);
}

void wm_gather_rows(const WeightMatrix& W, const int32_t* d_ids, int n, uint16_t* dst_bf16, cudaStream_t s) {
    if (n <= 0) return;
    const uint32_t cols = W.cols();
    if (W.codec() == Codec::Dense16) {
        const uint32_t n_pages = static_cast<uint32_t>(static_cast<uint64_t>(W.rows()) * cols / 1024ull);
        const uint32_t tasks = static_cast<uint32_t>(n) * (cols >= 1024u ? cols / 1024u : 1u);
        wm_gather_d16_kernel<<<(tasks + 7u) / 8u, 256, 0, s>>>(static_cast<const uint8_t*>(W.blob_for(Codec::Dense16)), n_pages,
                                                              cols, d_ids, n, dst_bf16);
    } else if (W.codec() == Codec::Hcc13) {
        hcc_decode_rows(W, d_ids, n, dst_bf16, s);
    } else if (W.codec() == Codec::BFuzedQ && bq_dense4::lookup_meta(W.blob_for(Codec::BFuzedQ)).off_pg != 0u) {   // a load-time form-4 transcode of a form-0 matrix
        bq_f4_gather_dense(W.blob_for(Codec::BFuzedQ), W.rows(), cols, d_ids, n, dst_bf16, s);
    } else if (W.codec() == Codec::BFuzedQ) {
        const uint32_t tasks = static_cast<uint32_t>(n) * (cols >> 6);
        wm_bq_gather_kernel<<<(tasks + 7u) / 8u, 256, 0, s>>>(W.blob_for(Codec::BFuzedQ), W.rows(), cols, d_ids, n, dst_bf16);
    } else {
        const size_t total = static_cast<size_t>(n) * cols;
        const unsigned grid = static_cast<unsigned>(total / 256 + 1 < 4096 ? total / 256 + 1 : 4096);
        wm_gather_raw_kernel<<<grid, 256, 0, s>>>(W.raw_bf16(), cols, d_ids, n, dst_bf16);
    }
    wm_check(cudaPeekAtLastError(), "gather launch");
}

bool wm_expert_kernels_ready(ExpertCodec c) {
    switch (c) {
        case ExpertCodec::Dict3B:
            return true;
        case ExpertCodec::BFuzedQ:
            return true;   // dispatch_gu / dispatch_dn cases in window/expert_window.cu (register-direct kernels, window/expert_q.cuh)
        case ExpertCodec::BFuzedExl3:
        case ExpertCodec::BFuzedExl3Mix:
            return true;   // window/expert_window.cu: the EXL3 chain of window/x2_exl3.cuh (+ the codec-5 kernels for the lossless roles of Mix)
    }
    return false;
}

bool wm_decompress_supported(Codec c) {
    switch (c) {
        case Codec::RawBf16:
        case Codec::RawOrderBf16:
        case Codec::Dense16:
        case Codec::Hcc13:
            return true;
        case Codec::BFuzedQ:
            return true;
    }
    return false;
}

void wm_decompress(const WeightMatrix& W, uint16_t* dst_bf16, cudaStream_t s) {
    switch (W.codec()) {
        case Codec::Dense16:
            launch_dense16_decompress(W.blob_for(Codec::Dense16), dst_bf16, static_cast<int>(W.rows()), static_cast<int>(W.cols()), s);
            return;
        case Codec::RawBf16:
        case Codec::RawOrderBf16:
            wm_check(cudaMemcpyAsync(dst_bf16, W.raw_bf16(), static_cast<size_t>(W.rows()) * W.cols() * 2ull,
                                     cudaMemcpyDeviceToDevice, s), "decompress copy");
            return;
        case Codec::Hcc13:
            hcc_decode_rows(W, nullptr, static_cast<int>(W.rows()), dst_bf16, s);
            return;
        case Codec::BFuzedQ: {
            if (bq_dense4::lookup_meta(W.blob_for(Codec::BFuzedQ)).off_pg != 0u) {   // a load-time form-4 transcode of a form-0 matrix
                bq_f4_decompress_dense(W.blob_for(Codec::BFuzedQ), W.rows(), W.cols(), dst_bf16, s);
                return;
            }
            const uint32_t n_items = static_cast<uint32_t>(static_cast<uint64_t>(W.rows()) * W.cols() / 1024ull);
            if (n_items == 0) return;
            wm_bq_decompress_kernel<<<(n_items + 7u) / 8u, 256, 0, s>>>(W.blob_for(Codec::BFuzedQ), W.rows(), W.cols(), n_items, dst_bf16);
            wm_check(cudaPeekAtLastError(), "BFuzedQ decompress launch");
            return;
        }
    }
    wm_unsupported(W.codec());
}

}  // namespace bfuzed
