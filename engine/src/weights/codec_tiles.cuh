#pragma once
// Unified weight-codec tile loader seam (consumed by the Tensor-Core mma.sync kernels).
//
// One CodecTileLoader<C> per storage codec. Every kernel that reads weights through a tile loader decodes them with the code in
// THIS file, so a Tensor-Core kernel never carries its own copy of a codec. Future codecs (f8hq, f6hq) plug in with exactly three
// edits: a CodecTileLoader<...> specialization here, a registry row + dispatch case in weights/weight_matrix.{hpp,cu}, and the
// format -> codec case in model_loader.cpp.
//
// Addressing (identical for every codec): a weight matrix is a row-major stream of BF16 elements; tile t covers the linear elements
// [t * kTileK, (t + 1) * kTileK). Lane l of a warp owns the kLaneK consecutive elements
// [t * kTileK + l * kLaneK, + kLaneK) of that tile and receives them as kWords = kLaneK / 2 BF16 pairs packed in a uint32_t
// (low half = lower element index, i.e. the bytes of the raw BF16 row-major memory). kTileK is a multiple of 16, so a K16 slice of
// an mma.sync.m16n8k16 operand is always whole words of one lane or an exact lane group.
//   tile index of (row, k0)  = (row * cols + k0) / kTileK          (see tile_of)
//   for cols >= kTileK (multiple of kTileK) a tile lies inside one row; a page codec with cols < 1024 (256 / 512) has tiles that
//   hold 1024 / cols whole rows, lane l's elements then lie in row  (tile * kTileK + l * kLaneK) / cols.
//
// Contract of every specialization (static members, all __device__ __forceinline__):
//   kTileK, kLaneK, kWords           geometry above
//   struct Blob                      parsed per-matrix metadata (pointers, dictionary, exponent base); parse() is the only way to build it
//   Blob parse(blob, rows, cols, meta)   meta = WeightMatrix::meta() (Hcc13: the exponent base as an integer, others: ignored)
//   struct Regs; load(blob, tile, lane, regs)      issue the global loads of this lane for one tile (software-pipelinable)
//   decode_bf16x2_tile(blob, regs, lane, w[kWords]) decode this lane's elements. WARP-COLLECTIVE for the page codecs (Dense16, Dict3B:
//                                    the exception ranks need the whole warp); no lane may skip it. Pure ALU, no memory access
//                                    except the rare > 128 exceptions page and the raw fallback page.
//   decode_row_k16(blob, row, k16, w[8])  ONE thread decodes the 16 elements [16 k16, 16 k16 + 16) of `row` (words 0..7 in
//                                    element order). Bit-identical to the tile decode; costs a prefix walk on page codecs, so it is
//                                    the scalar reference / fragment-builder fallback, not the hot path.
// All decodes are bit-exact: the words equal the BF16 bits the packer started from.
#include <cuda_runtime.h>
#include <cstdint>

#include "bfuzed_format.hpp"

namespace bfuzed {
enum class TileCodec : uint8_t {
    RawBf16 = 0,        // chain-order raw BF16: lane l owns the 8-element chunks l, l + 32, ... (one uint4)
    RawOrderBf16 = 1,   // raw BF16 in the page order of the d16 kernels: lane l owns [32 l, 32 l + 32) of every 1024-element page
    Dense16 = 2,        // TENSOR_DICT_3B page blob (dense weights): [dict 16 B][u32 offsets (n_pages + 1)][pad 16][pages]
    Hcc13 = 3,          // lossless 13-bit hyper-connection codec: 416 B per 256 elements
    Dict3B = 4,         // routed-expert blob (same TENSOR_DICT_3B page layout; gate_up 1024 x 2048, down 2048 x 512 = 2 rows per page)
    BFuzedQ = 5,        // quantized-level matrix blob: dense and routed-expert matrices of the lossy levels
};

template <TileCodec C>
struct CodecTileLoader;

namespace codec_tile {
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint2 ld64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }

// Streaming L2::evict_first loads for one-shot expert weight pages (Dict3B) so dense/HC lines stay resident in L2.
__device__ __forceinline__ uint64_t l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}
template <bool STREAM>
__device__ __forceinline__ uint32_t ld32_page(const uint8_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (STREAM) {
        uint32_t v;
        asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(l2_evict_first_policy()));
        return v;
    }
#endif
    return ld32(p);
}
template <bool STREAM>
__device__ __forceinline__ uint2 ld64_page(const uint8_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (STREAM) {
        uint2 v;
        asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                     : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(l2_evict_first_policy()));
        return v;
    }
#endif
    return ld64(p);
}

// Spread 8 packed 3-bit exponent IDs (24 low bits) into 8 nibbles (32 bits) for SIMD-4 __byte_perm lookup.
__device__ __forceinline__ uint32_t spread3to4(uint32_t x) {
    x = (x & 0x000FFFu) | ((x & 0xFFF000u) << 4);
    x = (x & ~0x0FC00FC0u) | ((x & 0x0FC00FC0u) << 2);
    x = (x & ~0x38383838u) | ((x & 0x38383838u) << 1);
    return x;
}

// 3-bit exponent id j (0..31) of a lane's 96-bit id string.
__device__ __forceinline__ uint32_t id3_at(const uint32_t (&w)[3], int j) {
    const int bo = j * 3, wi = bo >> 5, sh = bo & 31;
    return __funnelshift_r(w[wi], (wi + 1 < 3) ? w[wi + 1] : 0u, sh) & 7u;
}
// Number of exception ids (== 7) among the 32 ids of a lane (word-parallel; ids straddling a word boundary are handled apart).
__device__ __forceinline__ uint32_t exc_in_lane(uint32_t w0, uint32_t w1, uint32_t w2) {
    return __popc(w0 & (w0 >> 1) & (w0 >> 2) & 0x09249249u) + __popc(w1 & (w1 >> 1) & (w1 >> 2) & 0x12492492u) +
           __popc(w2 & (w2 >> 1) & (w2 >> 2) & 0x24924924u) + ((__funnelshift_r(w0, w1, 30) & 7u) == 7u) +
           ((__funnelshift_r(w1, w2, 31) & 7u) == 7u);
}
// BF16 bits from the packed sign|mantissa byte and the 8-bit exponent.
__device__ __forceinline__ uint32_t bf16_bits(uint32_t smb, uint32_t e) { return (smb & 0x7Fu) | ((e & 0xFFu) << 7) | ((smb & 0x80u) << 8); }

// ---------------------------------------------------------------------------------------------------------------- page codec
// TENSOR_DICT_3B page (1024 elements): [hdr 8 B: u8 mode (0 = raw BF16 page), u16 exception count @4][1024 B sign|mantissa]
// [384 B of 3-bit exponent ids, 12 B per lane][exception bytes]; a raw page is [hdr 8 B][2048 B BF16]. Lane l owns elements
// [32 l, 32 l + 32) of the page. Dictionary: 7 exponent bytes at blob[0..6]; id 7 = exception (next byte of the page's list, in
// element order).
struct DictBlob {
    const uint32_t* off;   // page offsets (n_pages + 1), relative to `base`
    const uint8_t* base;   // first page
    uint32_t t03, t47;     // dictionary bytes 0..3 / 4..7
    uint32_t cols;
};
struct DictRegs {
    const uint8_t* pg;
    uint32_t h;            // page header word 0 (mode in the low byte)
    uint32_t nx;           // exception count of the page
    uint32_t sm[8];        // this lane's 32 sign|mantissa bytes
    uint32_t idw[3];       // this lane's 32 x 3-bit ids
    uint32_t exw;          // exception bytes [4 lane, 4 lane + 4) of the page's list (0 when the page has none there)
};

template <TileCodec C>
struct DictLoader {
    static constexpr TileCodec kCodec = C;
    static constexpr int kTileK = 1024;
    static constexpr int kLaneK = 32;
    static constexpr int kWords = 16;
    using Blob = DictBlob;
    using Regs = DictRegs;

    static __device__ __forceinline__ Blob parse(const void* blob, uint32_t rows, uint32_t cols, const void* = nullptr) {
        const uint8_t* b = static_cast<const uint8_t*>(blob);
        const uint32_t n_pages = static_cast<uint32_t>((static_cast<uint64_t>(rows) * cols) / 1024ull);
        Blob r;
        r.t03 = ld32(b);
        r.t47 = ld32(b + 4);
        r.off = reinterpret_cast<const uint32_t*>(b + 16);
        r.base = b + ((16u + (n_pages + 1u) * 4u + 15u) & ~15u);
        r.cols = cols;
        return r;
    }
    static __device__ __forceinline__ uint64_t tile_of(uint32_t row, uint32_t k0, uint32_t cols) {
        return (static_cast<uint64_t>(row) * cols + k0) / 1024ull;
    }

    static __device__ __forceinline__ void load(const Blob& b, uint32_t tile, uint32_t lane, Regs& r) {
        constexpr bool kStream = (C == TileCodec::Dict3B);
        const uint8_t* pg = b.base + b.off[tile];
        r.pg = pg;
        const uint2 hh = ld64_page<kStream>(pg);
        r.h = hh.x;
        r.nx = hh.y & 0xFFFFu;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint2 v = ld64_page<kStream>(pg + 8u + 32u * lane + 8u * i);
            r.sm[2 * i] = v.x;
            r.sm[2 * i + 1] = v.y;
        }
        const uint8_t* ip = pg + 1032u + 12u * lane;
        r.idw[0] = ld32_page<kStream>(ip);
        r.idw[1] = ld32_page<kStream>(ip + 4);
        r.idw[2] = ld32_page<kStream>(ip + 8);
        r.exw = (4u * lane < r.nx) ? ld32_page<kStream>(pg + 1416u + 4u * lane) : 0u;   // the first 128 exception bytes travel with the lane
    }

    // Rare slow path (pages with > 128 exceptions or any lane with > 8 exceptions): kept __noinline__ so its
    // scalar loop never increases fast-path register pressure (preserves the 64-reg / 0-spill budgets of the Tensor-Core kernels).
    struct Words16 { uint32_t w[kWords]; };
    static __device__ __noinline__ Words16 decode_bf16x2_slow(Blob b, Regs r, uint32_t lane, uint32_t cnt) {
        Words16 out;
        uint32_t scan = cnt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t t = __shfl_up_sync(0xFFFFFFFFu, scan, o);
            if (lane >= static_cast<uint32_t>(o)) scan += t;
        }
        uint32_t rank = scan - cnt;
        const uint8_t* ex = r.pg + 1416u;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            uint32_t h2[2];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int j = 2 * k + q;
                const uint32_t id = id3_at(r.idw, j);
                const uint32_t isx = (id == 7u);
                const uint32_t dv = __byte_perm(b.t03, b.t47, id) & 0xFFu;
                const uint32_t e = isx ? static_cast<uint32_t>(ex[rank]) : dv;
                rank += isx;
                h2[q] = bf16_bits((r.sm[j >> 2] >> (8 * (j & 3))) & 0xFFu, e);
            }
            out.w[k] = h2[0] | (h2[1] << 16);
        }
        return out;
    }

    // Warp-collective. All 32 lanes of the warp must call it with the same tile.
    // Fast SIMD-4 path: spread3to4 + 3 __shfl_sync (vs 32 scalar shuffles) + __byte_perm BF16x2 packing.
    static __device__ __forceinline__ void decode_bf16x2_tile(const Blob& b, const Regs& r, uint32_t lane, uint32_t (&w)[kWords]) {
        constexpr bool kStream = (C == TileCodec::Dict3B);
        if ((r.h & 0xFFu) == 0u) {   // raw BF16 fallback page: this lane's 64 bytes verbatim
            const uint8_t* rp = r.pg + 8u + 64u * lane;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint2 v = ld64_page<kStream>(rp + 8 * i);
                w[2 * i] = v.x;
                w[2 * i + 1] = v.y;
            }
            return;
        }
        uint32_t s8[4], mf[4];
        s8[0] = spread3to4(r.idw[0]);
        s8[1] = spread3to4(__funnelshift_r(r.idw[0], r.idw[1], 24));
        s8[2] = spread3to4(__funnelshift_r(r.idw[1], r.idw[2], 16));
        s8[3] = spread3to4(r.idw[2] >> 8);
        if (r.nx == 0u) {   // page without exceptions (warp-uniform): pure SIMD-4 dictionary lookup
#pragma unroll
            for (int q = 0; q < 4; ++q) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t e4 = __byte_perm(b.t03, b.t47, h ? (s8[q] >> 16) : s8[q]);
                    const uint32_t b4 = r.sm[2 * q + h];
                    const uint32_t H4 = (b4 & 0x80808080u) | ((e4 >> 1) & 0x7F7F7F7Fu);
                    const uint32_t L4 = ((e4 << 7) & 0x80808080u) | (b4 & 0x7F7F7F7Fu);
                    w[4 * q + 2 * h] = __byte_perm(L4, H4, 0x5140);
                    w[4 * q + 2 * h + 1] = __byte_perm(L4, H4, 0x7362);
                }
            }
            return;
        }
        uint32_t cnt = 0u;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            mf[q] = ((s8[q] + 0x11111111u) >> 3) & 0x11111111u;
            cnt += __popc(mf[q]);
        }
        if (r.nx > 128u || __any_sync(0xFFFFFFFFu, cnt > 8u)) {
            const Words16 res = decode_bf16x2_slow(b, r, lane, cnt);
#pragma unroll
            for (int k = 0; k < kWords; ++k) w[k] = res.w[k];
            return;
        }
        uint32_t scan = cnt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t t = __shfl_up_sync(0xFFFFFFFFu, scan, o);
            if (lane >= static_cast<uint32_t>(o)) scan += t;
        }
        const uint32_t rank0 = scan - cnt;
        const uint32_t wi = rank0 >> 2;
        const uint32_t sh = (rank0 & 3u) * 8u;
        const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, r.exw, wi);
        const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, r.exw, wi + 1u);
        const uint32_t w2 = __shfl_sync(0xFFFFFFFFu, r.exw, wi + 2u);
        const uint32_t xlo = __funnelshift_r(w0, w1, sh);
        const uint32_t xhi = __funnelshift_r(w1, w2, sh);
        uint32_t rbm = 0u;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t incl = mf[q] * 0x11111111u;
            const uint32_t rsel = incl - mf[q] + rbm;
            rbm += (incl >> 28) * 0x11111111u;
            const uint32_t sel2 = 0x32103210u + (mf[q] << 2);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t d4 = __byte_perm(b.t03, b.t47, h ? (s8[q] >> 16) : s8[q]);
                const uint32_t x4 = __byte_perm(xlo, xhi, h ? (rsel >> 16) : rsel);
                const uint32_t e4 = __byte_perm(d4, x4, h ? (sel2 >> 16) : sel2);
                const uint32_t b4 = r.sm[2 * q + h];
                const uint32_t H4 = (b4 & 0x80808080u) | ((e4 >> 1) & 0x7F7F7F7Fu);
                const uint32_t L4 = ((e4 << 7) & 0x80808080u) | (b4 & 0x7F7F7F7Fu);
                w[4 * q + 2 * h] = __byte_perm(L4, H4, 0x5140);
                w[4 * q + 2 * h + 1] = __byte_perm(L4, H4, 0x7362);
            }
        }
    }

    // Single thread: 16 elements [16 k16, +16) of `row`. Walks the exception counts of the lanes before the element.
    static __device__ __forceinline__ void decode_row_k16(const Blob& b, uint32_t row, uint32_t k16, uint32_t (&w)[8]) {
        const uint64_t e0 = static_cast<uint64_t>(row) * b.cols + 16ull * k16;
        const uint32_t page = static_cast<uint32_t>(e0 >> 10);
        const uint32_t pe = static_cast<uint32_t>(e0 & 1023u);   // element inside the page (multiple of 16)
        const uint8_t* pg = b.base + b.off[page];
        const uint2 hh = ld64(pg);
        if ((hh.x & 0xFFu) == 0u) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint2 v = ld64(pg + 8u + 2u * pe + 8u * i);
                w[2 * i] = v.x;
                w[2 * i + 1] = v.y;
            }
            return;
        }
        const uint32_t lane = pe >> 5, j0 = pe & 31u;   // j0 = 0 or 16
        uint32_t rank = 0;
        for (uint32_t l = 0; l < lane; ++l) {
            const uint8_t* ip = pg + 1032u + 12u * l;
            rank += exc_in_lane(ld32(ip), ld32(ip + 4), ld32(ip + 8));
        }
        const uint8_t* ip = pg + 1032u + 12u * lane;
        const uint32_t idw[3] = {ld32(ip), ld32(ip + 4), ld32(ip + 8)};
        for (uint32_t j = 0; j < j0; ++j) rank += (id3_at(idw, static_cast<int>(j)) == 7u);
        const uint8_t* ex = pg + 1416u;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t h2[2];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const uint32_t j = j0 + 2u * k + q;
                const uint32_t id = id3_at(idw, static_cast<int>(j));
                const uint32_t e = (id == 7u) ? static_cast<uint32_t>(ex[rank++]) : (__byte_perm(b.t03, b.t47, id) & 0xFFu);
                h2[q] = bf16_bits(pg[8u + pe + 2u * k + q], e);
            }
            w[k] = h2[0] | (h2[1] << 16);
        }
    }
};

}  // namespace codec_tile

// ---------------------------------------------------------------------------------------------------------------- Dense16
// Dense weights stored as TENSOR_DICT_3B pages. cols % 1024 == 0, or cols in {256, 512} (a page then holds 1024 / cols rows).
template <>
struct CodecTileLoader<TileCodec::Dense16> : codec_tile::DictLoader<TileCodec::Dense16> {};

// ---------------------------------------------------------------------------------------------------------------- Dict3B
// Routed-expert blob: the same page layout. gate_up is 1024 x 2048 (2 pages per row), down is 2048 x 512 (2 rows per page, the
// "512-element / 2-row page"): the generic (rows, cols) geometry covers both, the helpers below fix the expert shapes.
template <>
struct CodecTileLoader<TileCodec::Dict3B> : codec_tile::DictLoader<TileCodec::Dict3B> {
    using Base = codec_tile::DictLoader<TileCodec::Dict3B>;
};

// ---------------------------------------------------------------------------------------------------------------- RawOrderBf16
// Raw BF16 in the page order of the d16 kernels (bit-identical twin of Dense16): lane l owns [32 l, 32 l + 32) of each page.
template <>
struct CodecTileLoader<TileCodec::RawOrderBf16> {
    static constexpr TileCodec kCodec = TileCodec::RawOrderBf16;
    static constexpr int kTileK = 1024;
    static constexpr int kLaneK = 32;
    static constexpr int kWords = 16;
    struct Blob { const uint4* w; uint32_t cols; };
    struct Regs { uint4 v[4]; };

    static __device__ __forceinline__ Blob parse(const void* blob, uint32_t, uint32_t cols, const void* = nullptr) {
        return Blob{static_cast<const uint4*>(blob), cols};
    }
    static __device__ __forceinline__ uint64_t tile_of(uint32_t row, uint32_t k0, uint32_t cols) {
        return (static_cast<uint64_t>(row) * cols + k0) / 1024ull;
    }
    static __device__ __forceinline__ void load(const Blob& b, uint32_t tile, uint32_t lane, Regs& r) {
        const uint4* p = b.w + static_cast<size_t>(tile) * 128u + lane * 4u;
#pragma unroll
        for (int i = 0; i < 4; ++i) r.v[i] = __ldg(p + i);
    }
    static __device__ __forceinline__ void decode_bf16x2_tile(const Blob&, const Regs& r, uint32_t, uint32_t (&w)[kWords]) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[4 * i] = r.v[i].x;
            w[4 * i + 1] = r.v[i].y;
            w[4 * i + 2] = r.v[i].z;
            w[4 * i + 3] = r.v[i].w;
        }
    }
    static __device__ __forceinline__ void decode_row_k16(const Blob& b, uint32_t row, uint32_t k16, uint32_t (&w)[8]) {
        const uint4* p = b.w + ((static_cast<uint64_t>(row) * b.cols + 16ull * k16) >> 3);
        const uint4 a = __ldg(p), c = __ldg(p + 1);
        w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w;
        w[4] = c.x; w[5] = c.y; w[6] = c.z; w[7] = c.w;
    }
};

// ---------------------------------------------------------------------------------------------------------------- RawBf16
// Raw row-major BF16 in chain order: lane l owns the 8-element chunk l of each 256-element tile (one uint4 = 4 words).
template <>
struct CodecTileLoader<TileCodec::RawBf16> {
    static constexpr TileCodec kCodec = TileCodec::RawBf16;
    static constexpr int kTileK = 256;
    static constexpr int kLaneK = 8;
    static constexpr int kWords = 4;
    struct Blob { const uint4* w; uint32_t cols; };
    struct Regs { uint4 v; };

    static __device__ __forceinline__ Blob parse(const void* blob, uint32_t, uint32_t cols, const void* = nullptr) {
        return Blob{static_cast<const uint4*>(blob), cols};
    }
    static __device__ __forceinline__ uint64_t tile_of(uint32_t row, uint32_t k0, uint32_t cols) {
        return (static_cast<uint64_t>(row) * cols + k0) / 256ull;
    }
    static __device__ __forceinline__ void load(const Blob& b, uint32_t tile, uint32_t lane, Regs& r) {
        r.v = __ldg(b.w + static_cast<size_t>(tile) * 32u + lane);
    }
    static __device__ __forceinline__ void decode_bf16x2_tile(const Blob&, const Regs& r, uint32_t, uint32_t (&w)[kWords]) {
        w[0] = r.v.x; w[1] = r.v.y; w[2] = r.v.z; w[3] = r.v.w;
    }
    static __device__ __forceinline__ void decode_row_k16(const Blob& b, uint32_t row, uint32_t k16, uint32_t (&w)[8]) {
        const uint4* p = b.w + ((static_cast<uint64_t>(row) * b.cols + 16ull * k16) >> 3);
        const uint4 a = __ldg(p), c = __ldg(p + 1);
        w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w;
        w[4] = c.x; w[5] = c.y; w[6] = c.z; w[7] = c.w;
    }
};

// ---------------------------------------------------------------------------------------------------------------- Hcc13
// Lossless 13-bit hyper-connection codec. One group = 256 consecutive elements of a row (cols % 256 == 0) = 32 units of 8:
// [32 x 8 B low bytes][32 x 4 B exponent nibbles (two per byte: low nibble = elements 0..3, high = 4..7)][32 x 1 B sign bits];
// 416 B per group. meta = (base & 0x7F) | (zero_sentinel ? kHccZeroFlag : 0).
// Standard mode (zero_sentinel == false): hi7 = base + nibble.
// Zero-sentinel mode (zero_sentinel == true, Hcc13z): nibble 0 = exact hi7 == 0 (preserving lo byte and sign bit verbatim),
// nibbles 1..15 = base + nibble (where base = lo_nz - 1).
namespace codec_tile {
inline constexpr uint32_t kHccZeroFlag = 0x100u;

__device__ __forceinline__ uint4 hcc_decode_unit(uint2 lo, uint32_t A, uint32_t B, uint32_t hb4, bool zero_sentinel) {
    const uint32_t nibA = A & 0x0F0F0F0Fu;
    const uint32_t nibB = (A >> 4) & 0x0F0F0F0Fu;
    const uint32_t signA = ((B & 0xFu) * 0x10204080u) & 0x80808080u;
    const uint32_t signB = ((B >> 4) * 0x10204080u) & 0x80808080u;
    uint32_t hiA, hiB;
    if (zero_sentinel) {
        const uint32_t zA = (nibA + 0x7F7F7F7Fu) & 0x80808080u;
        const uint32_t mA = zA - (zA >> 7);
        const uint32_t zB = (nibB + 0x7F7F7F7Fu) & 0x80808080u;
        const uint32_t mB = zB - (zB >> 7);
        hiA = ((nibA + hb4) & mA) | signA;
        hiB = ((nibB + hb4) & mB) | signB;
    } else {
        hiA = nibA + hb4 + signA;
        hiB = nibB + hb4 + signB;
    }
    uint4 w;
    w.x = __byte_perm(lo.x, hiA, 0x5140);
    w.y = __byte_perm(lo.x, hiA, 0x7362);
    w.z = __byte_perm(lo.y, hiB, 0x5140);
    w.w = __byte_perm(lo.y, hiB, 0x7362);
    return w;
}
}  // namespace codec_tile

template <>
struct CodecTileLoader<TileCodec::Hcc13> {
    static constexpr TileCodec kCodec = TileCodec::Hcc13;
    static constexpr int kTileK = 256;
    static constexpr int kLaneK = 8;
    static constexpr int kWords = 4;
    static constexpr uint32_t kGroupBytes = 416;
    struct Blob { const uint8_t* base; uint32_t hb4; uint32_t cols; bool zero_sentinel; };
    struct Regs { uint2 lo; uint32_t A, B; };

    static __device__ __forceinline__ Blob parse(const void* blob, uint32_t, uint32_t cols, const void* meta = nullptr) {
        const uint32_t m = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(meta));
        return Blob{static_cast<const uint8_t*>(blob), (m & 0x7Fu) * 0x01010101u, cols, (m & codec_tile::kHccZeroFlag) != 0u};
    }
    static __device__ __forceinline__ uint64_t tile_of(uint32_t row, uint32_t k0, uint32_t cols) {
        return (static_cast<uint64_t>(row) * cols + k0) / 256ull;
    }
    static __device__ __forceinline__ void load(const Blob& b, uint32_t tile, uint32_t lane, Regs& r) {
        const uint8_t* g = b.base + static_cast<size_t>(tile) * kGroupBytes;
        r.lo = reinterpret_cast<const uint2*>(g)[lane];
        r.A = *reinterpret_cast<const uint32_t*>(g + 256 + 4 * lane);
        r.B = g[384 + lane];
    }
    static __device__ __forceinline__ void decode_bf16x2_tile(const Blob& b, const Regs& r, uint32_t, uint32_t (&w)[kWords]) {
        const uint4 u = codec_tile::hcc_decode_unit(r.lo, r.A, r.B, b.hb4, b.zero_sentinel);
        w[0] = u.x;
        w[1] = u.y;
        w[2] = u.z;
        w[3] = u.w;
    }
    // Two consecutive 8-element units (one thread, no warp cooperation).
    static __device__ __forceinline__ void decode_row_k16(const Blob& b, uint32_t row, uint32_t k16, uint32_t (&w)[8]) {
        const uint64_t u0 = (static_cast<uint64_t>(row) * b.cols + 16ull * k16) >> 3;   // unit index; u0 is even, both units share a group
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const uint64_t u = u0 + q;
            Regs r;
            load(b, static_cast<uint32_t>(u >> 5), static_cast<uint32_t>(u & 31u), r);
            uint32_t t[kWords];
            decode_bf16x2_tile(b, r, 0u, t);
#pragma unroll
            for (int i = 0; i < kWords; ++i) w[4 * q + i] = t[i];
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------- BFuzedQ
// Quantized-level matrix blob (codec id 5). One blob per matrix: a 272-byte header, then
//   mode 2 (lossless matrix)           : a TENSOR_DICT_3B blob at byte 272 -> delegated to CodecTileLoader<Dict3B>.
//   mode 1, form 4 (dense matrices)    : PAGE order. Page p = elements [1024 p, 1024 p + 1024) of the row-major matrix, lane l owns the 32
//                                        consecutive elements [32 l, 32 l + 32) of it (the geometry of every page codec, kTileK 1024).
//   mode 1, form 5 (routed experts)    : FRAGMENT order. Unit u = a 16 x 64 block of the matrix, lane (g = l >> 2, m = l & 3) owns the 32 elements
//                                        that are DECODED STRAIGHT INTO the A registers a0..a3 of four mma.m16n8k16 tiles (no staging).
// Both forms store q = ((base + id) << k) + low per element (4-bit id plane + raw low plane + exception list, no serial chain) and dequantize
// with exact IEEE arithmetic (`bf16_rne(fl(fl(q) * s))`, non-FTZ PTX, immune to --use_fast_math).
// A matrix is ONE form; the form is read from the blob header at parse() (`Blob::kind`, warp-uniform):
//   page source   : load / decode_bf16x2_tile            (kind Page and Lossless; the contract of every page codec: tile t = elements
//                                                          [1024 t, 1024 t + 1024), lane l the 32 elements [32 l, 32 l + 32))
//   fragment source: load_unit / decode_unit / unit_geom  (kind Frag only; calling load / decode_bf16x2_tile on a Frag blob traps)
//   scalar        : decode_row_k16 for every kind (the reference; slow on the coded forms: a prefix walk over the lanes' exception counts)
// Slow paths (raw fallback units, wide exceptions, > 8 exceptions in a lane, inexact scales) are __noinline__ and warp-uniform; the fast
// paths are the 0-spill phase-0 bodies. Lane = threadIdx.x & 31 (every engine kernel); the blob must be readable 128 bytes past its end.
namespace codec_tile {
namespace bq {
// u32 word indices of the matrix blob header
constexpr int kHMode = 1, kHCols = 3, kHNRowstep = 5, kHOffRowstep = 6, kHOffFast = 7, kHOffPageoff = 8, kHOffPages = 9, kHForm = 12, kHOffExact = 13;
constexpr uint32_t kHeaderBytes = 272;                                  // mode 2: the TENSOR_DICT_3B blob starts here
constexpr uint32_t kKindPage = 0, kKindFrag = 1, kKindLossless = 2;     // Blob::kind

// Exact non-FTZ IEEE-754 round-to-nearest-even arithmetic (bit-exact under --use_fast_math)
__device__ __forceinline__ float add_rn(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float mul_rn(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float div_rn(float a, float b) { float r; asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
// magic-number int32 -> float32 on the FP32 pipe: exact for |q| <= 2^22, q = 0 -> +0.0f
__device__ __forceinline__ float i2f_magic(int32_t q) { return add_rn(__uint_as_float(0x4B400000u + static_cast<uint32_t>(q)), -12582912.0f); }

// Two elements -> one BF16 pair. fast: bf16(q * [rs *] fast_scale) (page exactness bit = 1); canon: q == 0 ? 0 : bf16(fl(q) * rs / colscale).
__device__ __forceinline__ uint32_t dq_fast(int32_t q0, int32_t q1, float rs, float s0, float s1, bool rowscale) {
    float f0 = i2f_magic(q0), f1 = i2f_magic(q1);
    if (rowscale) { f0 = mul_rn(f0, rs); f1 = mul_rn(f1, rs); }
    return pack_bf16x2(mul_rn(f0, s0), mul_rn(f1, s1));
}
__device__ __forceinline__ uint32_t dq_canon(int32_t q0, int32_t q1, float rs, float c0, float c1) {
    const float p0 = (q0 == 0) ? 0.0f : div_rn(mul_rn(__int2float_rn(q0), rs), c0);
    const float p1 = (q1 == 0) ? 0.0f : div_rn(mul_rn(__int2float_rn(q1), rs), c1);
    return pack_bf16x2(p0, p1);
}

struct Words4 { uint32_t w[4]; };

// exception-nibble mask of 8 packed 4-bit ids (id 15 = exception)
__device__ __forceinline__ uint32_t exc_mask(uint32_t x) { return x & (x >> 1) & (x >> 2) & (x >> 3) & 0x11111111u; }

// raw low bits of element e (0..31) of a lane's k-bit field stream; k compile-time, the words in registers
template <int K, int KR>
__device__ __forceinline__ uint32_t low_bits(const uint32_t (&rw)[KR], int e) {
    if constexpr (K == 0) {
        (void)rw; (void)e;
        return 0u;
    } else {
        const int bit = e * K, wi = bit >> 5, sh = bit & 31;
        constexpr uint32_t mask = (1u << K) - 1u;
        if (sh + K <= 32) return (rw[wi] >> sh) & mask;
        const int wj = (wi + 1 < KR) ? wi + 1 : KR - 1;
        return __funnelshift_r(rw[wi], rw[wj], static_cast<uint32_t>(sh)) & mask;
    }
}
// raw low bits of element j of a lane whose raw plane starts at `rawb` (word i at rawb + 128 i), k run-time (slow / scalar paths)
__device__ __forceinline__ uint32_t low_bits_mem(const uint8_t* rawb, uint32_t k, uint32_t j) {
    if (k == 0u) return 0u;
    const uint32_t bit = j * k, wi = bit >> 5, sh = bit & 31u;
    uint32_t low = ld32(rawb + 128u * wi) >> sh;
    if (sh + k > 32u) low |= ld32(rawb + 128u * (wi + 1u)) << (32u - sh);
    return low & ((1u << k) - 1u);
}
// number of exceptions in lane l of an id plane whose word i of lane l is at idp + 4 (32 i + l)
__device__ __forceinline__ uint32_t lane_exc(const uint8_t* idp, uint32_t l) {
    uint32_t c = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) c += __popc(exc_mask(ld32(idp + 4u * (32u * i + l))));
    return c;
}
__device__ __forceinline__ uint32_t id_at(const uint8_t* idp, uint32_t l, uint32_t j) {
    return (ld32(idp + 4u * (32u * (j >> 3) + l)) >> (4u * (j & 7u))) & 15u;
}
// warp inclusive scan of per-lane counts -> exclusive prefix (the exception rank of the lane's first element)
__device__ __forceinline__ uint32_t warp_excl_scan(uint32_t cnt, uint32_t lane) {
    uint32_t scan = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t t = __shfl_up_sync(0xFFFFFFFFu, scan, o);
        if (lane >= static_cast<uint32_t>(o)) scan += t;
    }
    return scan - cnt;
}

// first element's matrix row / column of lane `lane` of page `tile` (cols is a multiple of 32; a power of two takes the shift path)
__device__ __forceinline__ void page_coords(uint32_t cols, uint32_t tile, uint32_t lane, uint32_t& row, uint32_t& col_base) {
    const uint32_t e0 = (tile << 10) | (lane << 5);
    if ((cols & (cols - 1u)) == 0u) {
        row = e0 >> (__ffs(static_cast<int>(cols)) - 1);
        col_base = e0 & (cols - 1u);
    } else {
        row = e0 / cols;
        col_base = e0 - row * cols;
    }
}

// ============================================================================================================== form 4: page order
template <int KR>
struct PRegs {
    uint32_t pgo;        // page byte offset from the blob start
    uint32_t tile;       // page index
    uint32_t h0;         // page header word 0 (mode_byte | k_byte << 8 | base << 16); mode_byte bit 6 is set at load() when n_exc > 128 -> slow path
    uint32_t idw[4];     // this lane's id words
    uint32_t rw[KR];     // this lane's raw words (0 for i >= k)
    uint32_t exw;        // word `lane` of the exception list (0 when beyond n_exc)
};

// Generic decode of tile m (elements [8 m, 8 m + 8) = output words 4 m .. 4 m + 3) of the lane: any k, wide exceptions, > 8 exceptions in a
// lane, > 128 exceptions, inexact scales, raw fallback page. Warp-collective (warp-uniform decision).
static __device__ __noinline__ Words4 page_slow4(const uint8_t* bbase, uint32_t pgo, uint32_t tile, uint32_t h0, uint32_t m) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint8_t* const pg = bbase + pgo;
    const uint32_t* const hdr = reinterpret_cast<const uint32_t*>(bbase);
    const uint32_t nrs_mask = __ldg(hdr + kHNRowstep) - 1u;
    const bool nrs_gt1 = (nrs_mask != 0u);
    uint32_t row, col_base;
    page_coords(__ldg(hdr + kHCols), tile, lane, row, col_base);
    Words4 out;
    if ((h0 & 0x7Fu) == 0u) {   // raw fallback page: 1024 x int32 at byte 4, canonical (exact) dequantization
        const float rs = __ldg(reinterpret_cast<const float*>(bbase + __ldg(hdr + kHOffRowstep)) + (row & nrs_mask));
        const float2* const cs_ptr = reinterpret_cast<const float2*>(bbase + __ldg(hdr + kHOffExact) + 4u * col_base);
        const int32_t* const qp = reinterpret_cast<const int32_t*>(pg + 4u) + lane * 32u + 8u * m;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 cs2 = __ldg(cs_ptr + 4u * m + p);
            out.w[p] = dq_canon(__ldg(qp + 2 * p), __ldg(qp + 2 * p + 1), rs, cs2.x, cs2.y);
        }
        return out;
    }
    const bool fast_dq = (h0 & 0x80u) != 0u;
    const float rs = (!fast_dq || nrs_gt1) ? __ldg(reinterpret_cast<const float*>(bbase + __ldg(hdr + kHOffRowstep)) + (row & nrs_mask)) : 1.0f;
    const float2* const sc_ptr = reinterpret_cast<const float2*>(bbase + __ldg(hdr + (fast_dq ? kHOffFast : kHOffExact)) + 4u * col_base);
    const uint32_t k = (h0 >> 8) & 15u, wide = (h0 >> 15) & 1u;
    const int32_t base = static_cast<int32_t>(h0) >> 16;
    const uint32_t nexc = ld32(pg + 4) & 0xFFFFu;
    uint32_t idw[4], c[4], tot = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        idw[i] = ld32(pg + 8u + 4u * lane + 128u * i);
        c[i] = __popc(exc_mask(idw[i]));
        tot += c[i];
    }
    uint32_t rank = warp_excl_scan(tot, lane);
    rank += (m > 0u ? c[0] : 0u) + (m > 1u ? c[1] : 0u) + (m > 2u ? c[2] : 0u);
    const uint32_t idm = (m == 0u) ? idw[0] : (m == 1u) ? idw[1] : (m == 2u) ? idw[2] : idw[3];
    const uint8_t* const exl = pg + 520;
    const uint8_t* const rawb = pg + 520 + (((nexc << wide) + 3u) & ~3u) + 4u * lane;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int32_t q[2];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const uint32_t jj = static_cast<uint32_t>(2 * p + t);
            const uint32_t id = (idm >> (4u * jj)) & 15u;
            int32_t rel = static_cast<int32_t>(id);
            if (id == 15u) {
                rel = wide ? static_cast<int32_t>(*reinterpret_cast<const int16_t*>(exl + 2u * rank))
                           : static_cast<int32_t>(*reinterpret_cast<const int8_t*>(exl + rank));
                ++rank;
            }
            q[t] = static_cast<int32_t>((static_cast<uint32_t>(base + rel) << k) + low_bits_mem(rawb, k, 8u * m + jj));
        }
        const float2 sc2 = __ldg(sc_ptr + 4u * m + p);
        out.w[p] = fast_dq ? dq_fast(q[0], q[1], rs, sc2.x, sc2.y, nrs_gt1) : dq_canon(q[0], q[1], rs, sc2.x, sc2.y);
    }
    return out;
}

// Fast-path body for compile-time k and one id word m (8 elements). mf = exception-nibble mask of the word, xlo / xhi = the lane's 8-byte
// exception window, sp = the lane's float4 scales (sp[2 m + hh] = the 4 columns of half hh of the word's 8 elements).
template <int K, bool RS, int KR, class Store>
__device__ __forceinline__ void page_body(const PRegs<KR>& r, uint32_t M, uint32_t xlo, uint32_t xhi, float rs, const float4* sp, Store& st) {
    uint32_t rbm = 0u;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const uint32_t nib = r.idw[m];
        const uint32_t mfm = exc_mask(nib);                  // recomputed: keeps 4 registers free
        const uint32_t incl = mfm * 0x11111111u;             // inclusive nibble prefix counts
        const uint32_t rsel = incl - mfm + rbm;              // exclusive rank (+ exceptions of earlier words) per element
        rbm += (incl >> 28) * 0x11111111u;
        const uint32_t sel2 = 0x32103210u + (mfm << 2);      // nibble t: t (id byte) or 4 + t (exception byte)
        uint32_t wq[4];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const uint32_t nh = hh ? (nib >> 16) : nib;
            const uint32_t t4 = __byte_perm(nh, 0u, 0x1100u);
            const uint32_t d4 = (t4 & 0x000F000Fu) | ((t4 >> 4) & 0x0F000F00u);   // 4 ids as 4 bytes
            const uint32_t x4 = __byte_perm(xlo, xhi, hh ? (rsel >> 16) : rsel);
            const uint32_t e4 = __byte_perm(d4, x4, hh ? (sel2 >> 16) : sel2);
            const float4 s4 = sp[2 * m + hh];
            const float ss[4] = {s4.x, s4.y, s4.z, s4.w};
#pragma unroll
            for (int pr = 0; pr < 2; ++pr) {
                uint32_t bits[2];
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int t = 2 * pr + u;
                    const int e = 8 * m + 4 * hh + t;
                    const int32_t idv = static_cast<int32_t>(e4 << (24 - 8 * t)) >> 24;
                    bits[u] = M + (static_cast<uint32_t>(idv) << K) + low_bits<K, KR>(r.rw, e);
                }
                float f0 = add_rn(__uint_as_float(bits[0]), -12582912.0f);
                float f1 = add_rn(__uint_as_float(bits[1]), -12582912.0f);
                if constexpr (RS) {
                    f0 = mul_rn(f0, rs);
                    f1 = mul_rn(f1, rs);
                }
                wq[2 * hh + pr] = pack_bf16x2(mul_rn(f0, ss[2 * pr]), mul_rn(f1, ss[2 * pr + 1]));
            }
        }
        st(m, wq[0], wq[1], wq[2], wq[3]);   // one 8-element chunk (id word m) complete: the caller stores it right away
    }
}

// KR = raw words held in registers = the largest k of the fast path (the encoder keeps k <= 6 on the fast path of form 4)
template <int KR, bool STREAM>
struct PageForm {
    using Regs = PRegs<KR>;

    // Per lane, fully coalesced (every warp load is 128 contiguous bytes). `tile` is warp-uniform.
    static __device__ __forceinline__ void load(const uint8_t* base, uint32_t tile, uint32_t lane, Regs& r) {
        const uint32_t* h = reinterpret_cast<const uint32_t*>(base);
        const uint32_t off_po = __ldg(h + kHOffPageoff);
        const uint32_t off_pg = __ldg(h + kHOffPages);
        r.pgo = off_pg + __ldg(reinterpret_cast<const uint32_t*>(base + off_po) + tile);
        r.tile = tile;
        const uint8_t* pg = base + r.pgo;
        const uint32_t h0 = ld32_page<STREAM>(pg);
        const uint32_t h1 = ld32_page<STREAM>(pg + 4);
        const uint8_t* ip = pg + 8u + 4u * lane;
#pragma unroll
        for (int i = 0; i < 4; ++i) r.idw[i] = ld32_page<STREAM>(ip + 128u * i);
        const bool coded = (h0 & 0x7Fu) != 0u;
        const uint32_t nexc = coded ? (h1 & 0xFFFFu) : 0u;
        const uint32_t k = coded ? ((h0 >> 8) & 15u) : 0u;
        const uint32_t wide = (h0 >> 15) & 1u;
        r.h0 = (nexc > 128u) ? (h0 | 0x40u) : h0;
        r.exw = (4u * lane < nexc) ? ld32_page<STREAM>(pg + 520u + 4u * lane) : 0u;
        const uint8_t* rb = pg + 520u + (((nexc << wide) + 3u) & ~3u) + 4u * lane;
#pragma unroll
        for (int i = 0; i < KR; ++i) r.rw[i] = (static_cast<uint32_t>(i) < k) ? ld32_page<STREAM>(rb + 128u * i) : 0u;
    }

    // Warp-collective. `sp` = the lane's float4 fast scales (8 per 32 columns; any address space), rs = rowstep of the lane's row (kRS only:
    // gate_up shaped matrices, n_rowstep > 1). st(m, w0, w1, w2, w3) receives the 4 words of elements [8 m, 8 m + 8) as soon as they are complete.
    template <bool kRS, class Store>
    static __device__ __forceinline__ void decode(const uint8_t* base, const Regs& r, uint32_t lane, float rs, const float4* sp, Store& st) {
        const uint32_t h0 = r.h0;
        const uint32_t kb = (h0 >> 8) & 0xFFu;   // includes the wide bit -> > KR
        const bool ok = ((h0 & 0xFFu) == 0x81u) && (kb <= static_cast<uint32_t>(KR));
        uint32_t cnt = 0u;
#pragma unroll
        for (int m = 0; m < 4; ++m) cnt += __popc(exc_mask(r.idw[m]));
        const bool bad = __any_sync(0xFFFFFFFFu, cnt > 8u);
        if (!ok || bad) {
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const Words4 q4 = page_slow4(base, r.pgo, r.tile, r.h0, static_cast<uint32_t>(m));
                st(m, q4.w[0], q4.w[1], q4.w[2], q4.w[3]);
            }
            return;
        }
        const uint32_t rank0 = warp_excl_scan(cnt, lane);
        const uint32_t wi = rank0 >> 2, sh = (rank0 & 3u) * 8u;
        const uint32_t x0 = __shfl_sync(0xFFFFFFFFu, r.exw, wi);
        const uint32_t x1 = __shfl_sync(0xFFFFFFFFu, r.exw, wi + 1u);
        const uint32_t x2 = __shfl_sync(0xFFFFFFFFu, r.exw, wi + 2u);
        const uint32_t xlo = __funnelshift_r(x0, x1, sh);
        const uint32_t xhi = __funnelshift_r(x1, x2, sh);
        const uint32_t sb = static_cast<uint32_t>(static_cast<int32_t>(h0) >> 16);
        switch (kb) {
#define BQ_PAGE_CASE(KK)                                                                                                       \
    case KK:                                                                                                                   \
        if constexpr (KK <= KR) page_body<KK, kRS, KR>(r, 0x4B400000u + (sb << KK), xlo, xhi, rs, sp, st);                     \
        break;
            BQ_PAGE_CASE(0) BQ_PAGE_CASE(1) BQ_PAGE_CASE(2) BQ_PAGE_CASE(3) BQ_PAGE_CASE(4) BQ_PAGE_CASE(5) BQ_PAGE_CASE(6)
#undef BQ_PAGE_CASE
            default: break;
        }
    }
};

// ============================================================================================================== form 5: fragment order
template <int KR>
struct URegs {
    uint32_t pgo;        // byte offset of the unit from the blob start
    uint32_t meta;       // unit table word 1: k 0..3, wide 4, exact 5, fast 6, raw 7, base (i16) 16..31
    uint32_t idw[4];     // this lane's id words (tile s = word s)
    uint32_t rw[KR];     // this lane's raw words (0 for i >= k)
    uint32_t exw;        // word `lane` of the unit's exception list
};

// Generic decode of tile m of a unit that is not on the fast path (any k, wide exceptions, > 8 exceptions in a lane, inexact scales, raw unit).
// Warp-collective (the unit's `fast` flag is warp-uniform).
static __device__ __noinline__ Words4 unit_slow4(const uint8_t* bbase, uint32_t pgo, uint32_t meta, uint32_t m, uint32_t col0, float rs) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t mq = lane & 3u;
    const uint8_t* const pg = bbase + pgo;
    const uint32_t* const hdr = reinterpret_cast<const uint32_t*>(bbase);
    const bool nrs_gt1 = __ldg(hdr + kHNRowstep) > 1u;
    const float* const fsb = reinterpret_cast<const float*>(bbase + __ldg(hdr + kHOffFast));
    const uint32_t off_ex = __ldg(hdr + kHOffExact);
    const float* const csx = off_ex ? reinterpret_cast<const float*>(bbase + off_ex) : nullptr;
    const uint32_t c16 = (col0 >> 4) + m;   // 16-column tile of the unit
    const bool exact = ((meta >> 5) & 1u) != 0u;
    Words4 out;
    int32_t q[8];   // elements 2a + e of the tile (a = register, e = half)
    if ((meta & 0x80u) != 0u) {   // raw unit: 1024 x int32 in lane-major order
        const int32_t* const qp = reinterpret_cast<const int32_t*>(pg) + lane * 32u + 8u * m;
#pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = __ldg(qp + i);
    } else {
        const uint32_t k = meta & 15u, wide = (meta >> 4) & 1u;
        const int32_t base = static_cast<int32_t>(meta) >> 16;
        uint32_t idw[4], c[4], tot = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            idw[i] = ld32(pg + 4u * (32u * i + lane));
            c[i] = __popc(exc_mask(idw[i]));
            tot += c[i];
        }
        uint32_t rank = warp_excl_scan(tot, lane);
        rank += (m > 0u ? c[0] : 0u) + (m > 1u ? c[1] : 0u) + (m > 2u ? c[2] : 0u);
        const uint32_t idm = (m == 0u) ? idw[0] : (m == 1u) ? idw[1] : (m == 2u) ? idw[2] : idw[3];
        const uint8_t* const exl = pg + 512u + 128u * k;
        const uint8_t* const rawb = pg + 512u + 4u * lane;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
            const uint32_t id = (idm >> (4u * jj)) & 15u;
            int32_t rel = static_cast<int32_t>(id);
            if (id == 15u) {
                rel = wide ? static_cast<int32_t>(*reinterpret_cast<const int16_t*>(exl + 2u * rank))
                           : static_cast<int32_t>(exl[rank]) - 128;   // narrow exceptions are stored biased by 128
                ++rank;
            }
            q[jj] = static_cast<int32_t>((static_cast<uint32_t>(base + rel) << k) + low_bits_mem(rawb, k, 8u * m + jj));
        }
    }
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        if (exact) {
            const float2 s2 = *reinterpret_cast<const float2*>(fsb + 16u * c16 + 4u * mq + 2u * (a >> 1));
            out.w[a] = dq_fast(q[2 * a], q[2 * a + 1], rs, s2.x, s2.y, nrs_gt1);
        } else {
            const uint32_t col = 16u * c16 + 2u * mq + 8u * (a >> 1);
            out.w[a] = dq_canon(q[2 * a], q[2 * a + 1], rs, __ldg(csx + col), __ldg(csx + col + 1u));
        }
    }
    return out;
}

// One tile (id word m = 8 elements): decodes straight into the four A registers a0..a3 of the k16 slice.
//   mfm = exception-nibble mask of the word, rbm = running exception count (nibble-broadcast), xlo / xhi = the lane's 8-byte exception window,
//   Cb = 0x4B400000 + ((base - 128) << K) (ids and exceptions are biased by +128), s4 = {s[2m], s[2m+1], s[2m+8], s[2m+9]} of the tile.
template <int K, bool RS, int KR>
__device__ __forceinline__ void unit_tile(const URegs<KR>& r, int m, uint32_t mfm, uint32_t& rbm, uint32_t xlo, uint32_t xhi, uint32_t Cb, float rs,
                                          const float4& s4, uint32_t (&wq)[4]) {
    const uint32_t nib = r.idw[m];
    const uint32_t incl = mfm * 0x11111111u;
    const uint32_t rsel = incl - mfm + rbm;
    rbm += (incl >> 28) * 0x11111111u;
    const uint32_t sel2 = 0x32103210u + (mfm << 2);
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        const uint32_t nh = hh ? (nib >> 16) : nib;
        const uint32_t t4 = __byte_perm(nh, 0u, 0x1100u);
        const uint32_t d4 = ((t4 & 0x000F000Fu) | ((t4 >> 4) & 0x0F000F00u)) | 0x80808080u;   // 4 biased ids as 4 bytes
        const uint32_t x4 = __byte_perm(xlo, xhi, hh ? (rsel >> 16) : rsel);
        const uint32_t e4 = __byte_perm(d4, x4, hh ? (sel2 >> 16) : sel2);                      // biased id or biased exception per byte
        const float sc0 = hh ? s4.z : s4.x;
        const float sc1 = hh ? s4.w : s4.y;
#pragma unroll
        for (int pr = 0; pr < 2; ++pr) {
            uint32_t bits[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int t = 2 * pr + u;
                const int e = 8 * m + 4 * hh + t;
                const uint32_t idb = __byte_perm(e4, 0u, 0x4440u + static_cast<uint32_t>(t));
                bits[u] = Cb + (idb << K) + low_bits<K, KR>(r.rw, e);
            }
            float f0 = add_rn(__uint_as_float(bits[0]), -12582912.0f);
            float f1 = add_rn(__uint_as_float(bits[1]), -12582912.0f);
            if constexpr (RS) {
                f0 = mul_rn(f0, rs);
                f1 = mul_rn(f1, rs);
            }
            wq[2 * hh + pr] = pack_bf16x2(mul_rn(f0, sc0), mul_rn(f1, sc1));
        }
    }
}

// KR = raw words held in registers = the largest k of the fast path (experts 4, dense 6 in the encoder; 6 covers both)
template <int KR, bool STREAM>
struct UnitForm {
    using Regs = URegs<KR>;

    // Per lane, fully coalesced (every warp load is 128 contiguous bytes); the unit table entry is one 8-byte broadcast load.
    static __device__ __forceinline__ void load(const uint8_t* base, uint32_t unit, uint32_t lane, Regs& r) {
        const uint32_t* h = reinterpret_cast<const uint32_t*>(base);
        const uint32_t off_po = __ldg(h + kHOffPageoff);
        const uint32_t off_pg = __ldg(h + kHOffPages);
        const uint2 ent = __ldg(reinterpret_cast<const uint2*>(base + off_po) + unit);
        r.pgo = off_pg + ent.x;
        r.meta = ent.y;
        const uint8_t* pg = base + r.pgo;
        const uint32_t k = ent.y & 15u;
        const uint8_t* ip = pg + 4u * lane;
#pragma unroll
        for (int i = 0; i < 4; ++i) r.idw[i] = ld32_page<STREAM>(ip + 128u * i);
        const uint8_t* rp = pg + 512u + 4u * lane;
#pragma unroll
        for (int i = 0; i < KR; ++i) r.rw[i] = (static_cast<uint32_t>(i) < k) ? ld32_page<STREAM>(rp + 128u * i) : 0u;
        r.exw = ld32_page<STREAM>(pg + 512u + 128u * k + 4u * lane);
    }

    // Warp-collective. sp = fast_scale float4 pointer of the lane's group for tile 0: base + off_colscale + 16 (col0 / 16) + 4 (lane & 3)
    // floats (tile s at sp[4 s]); col0 / rs as in unit_geom (rs = rowstep of the lane's rows: gate_up units use it in the fast path, every unit
    // type in the canonical path). st(s, a0, a1, a2, a3) receives the four A registers of k16 slice s as soon as they are complete.
    template <bool kRS, class Store>
    static __device__ __forceinline__ void decode(const uint8_t* base, const Regs& r, uint32_t lane, uint32_t col0, float rs, const float4* sp, Store& st) {
        const uint32_t meta = r.meta;
        if ((meta & 0x40u) == 0u) {   // slow unit (warp-uniform)
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const Words4 q4 = unit_slow4(base, r.pgo, meta, static_cast<uint32_t>(m), col0, rs);
                st(m, q4.w[0], q4.w[1], q4.w[2], q4.w[3]);
            }
            return;
        }
        uint32_t mf[4], cnt = 0u;
#pragma unroll
        for (int m = 0; m < 4; ++m) { mf[m] = exc_mask(r.idw[m]); cnt += __popc(mf[m]); }
        const uint32_t rank0 = warp_excl_scan(cnt, lane);
        const uint32_t wi = rank0 >> 2, sh = (rank0 & 3u) * 8u;
        const uint32_t x0 = __shfl_sync(0xFFFFFFFFu, r.exw, wi);
        const uint32_t x1 = __shfl_sync(0xFFFFFFFFu, r.exw, wi + 1u);
        const uint32_t x2 = __shfl_sync(0xFFFFFFFFu, r.exw, wi + 2u);
        const uint32_t xlo = __funnelshift_r(x0, x1, sh);
        const uint32_t xhi = __funnelshift_r(x1, x2, sh);
        switch (meta & 15u) {
#define BQ_UNIT_CASE(KK)                                                                                                       \
    case KK:                                                                                                                   \
        if constexpr (KK <= KR) {                                                                                              \
            const uint32_t Cb = 0x4B400000u + (static_cast<uint32_t>((static_cast<int32_t>(meta) >> 16) - 128) << KK);        \
            uint32_t rbm = 0u;                                                                                                 \
            _Pragma("unroll")                                                                                                  \
            for (int m = 0; m < 4; ++m) {                                                                                      \
                uint32_t wq[4];                                                                                                \
                unit_tile<KK, kRS, KR>(r, m, mf[m], rbm, xlo, xhi, Cb, rs, sp[4 * m], wq);                                     \
                st(m, wq[0], wq[1], wq[2], wq[3]);                                                                             \
            }                                                                                                                  \
        }                                                                                                                      \
        break;
            BQ_UNIT_CASE(0) BQ_UNIT_CASE(1) BQ_UNIT_CASE(2) BQ_UNIT_CASE(3) BQ_UNIT_CASE(4) BQ_UNIT_CASE(5) BQ_UNIT_CASE(6)
#undef BQ_UNIT_CASE
            default: break;
        }
    }
};

// ============================================================================================================== scalar reference (any form)
// Matrix row r (mode 1) uses rowstep[r % n_rowstep]; n_rowstep is 1 (dense, down) or 512 (gate_up).
__device__ __forceinline__ float row_step(const uint8_t* base, uint32_t nrs, uint32_t row) {
    return __ldg(reinterpret_cast<const float*>(base + __ldg(reinterpret_cast<const uint32_t*>(base) + kHOffRowstep)) + (row & (nrs - 1u)));
}

// One thread: the 16 elements [16 k16, 16 k16 + 16) of `row` of a form-4 matrix -> words 0..7 (element order).
static __device__ __noinline__ void row16_page(const uint8_t* base, uint32_t cols, uint32_t nrs, uint32_t row, uint32_t k16, uint32_t (&w)[8]) {
    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(base);
    const uint64_t e0 = static_cast<uint64_t>(row) * cols + 16ull * k16;
    const uint32_t page = static_cast<uint32_t>(e0 >> 10), pe = static_cast<uint32_t>(e0 & 1023u), col = 16u * k16;
    const uint8_t* pg = base + hdr[kHOffPages] + reinterpret_cast<const uint32_t*>(base + hdr[kHOffPageoff])[page];
    const uint32_t h0 = ld32(pg), h1 = ld32(pg + 4);
    const float rs = row_step(base, nrs, row);
    int32_t q[16];
    if ((h0 & 0x7Fu) == 0u) {   // raw fallback page
#pragma unroll
        for (int i = 0; i < 16; ++i) q[i] = static_cast<int32_t>(ld32(pg + 4u + 4u * (pe + i)));
    } else {
        const uint32_t lane = pe >> 5, j0 = pe & 31u, k = (h0 >> 8) & 15u, wide = (h0 >> 15) & 1u, nexc = h1 & 0xFFFFu;
        const int32_t sbase = static_cast<int32_t>(h0) >> 16;
        const uint8_t* idp = pg + 8;
        uint32_t rank = 0u;
        for (uint32_t l = 0; l < lane; ++l) rank += lane_exc(idp, l);
        for (uint32_t j = 0; j < j0; ++j) rank += (id_at(idp, lane, j) == 15u);
        const uint8_t* exl = pg + 520;
        const uint8_t* rawb = pg + 520 + (((nexc << wide) + 3u) & ~3u) + 4u * lane;
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t id = id_at(idp, lane, j0 + i);
            int32_t rel = static_cast<int32_t>(id);
            if (id == 15u) {
                rel = wide ? static_cast<int32_t>(*reinterpret_cast<const int16_t*>(exl + 2u * rank))
                           : static_cast<int32_t>(*reinterpret_cast<const int8_t*>(exl + rank));
                ++rank;
            }
            q[i] = static_cast<int32_t>((static_cast<uint32_t>(sbase + rel) << k) + low_bits_mem(rawb, k, j0 + i));
        }
    }
    const bool exact = (h0 & 0x80u) != 0u;
    const float* sc = reinterpret_cast<const float*>(base + hdr[exact ? kHOffFast : kHOffExact]);
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const float2 s2 = *reinterpret_cast<const float2*>(sc + col + 2 * p);
        w[p] = exact ? dq_fast(q[2 * p], q[2 * p + 1], rs, s2.x, s2.y, nrs > 1u) : dq_canon(q[2 * p], q[2 * p + 1], rs, s2.x, s2.y);
    }
}

// The same for a form-5 matrix: the 16 columns [16 k16, +16) of `row` are the A registers {a_(r >> 3), a_(r >> 3) + 2} of k16 slice (k16 & 3) of the
// four lanes (4 g + m, m = 0..3) of one unit; output word kk = lane m = kk & 3, register a = (r >> 3) + 2 (kk >> 2).
static __device__ __noinline__ void row16_frag(const uint8_t* base, uint32_t cols, uint32_t nrs, uint32_t row, uint32_t k16, uint32_t (&w)[8]) {
    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(base);
    const uint32_t c = 16u * k16, s = (c >> 4) & 3u, c16 = c >> 4;
    uint32_t unit, r;   // r = block row 0..15
    if (nrs > 1u) {     // gate_up 1024 x 2048: u = 32 tile_m + 2 w + h
        const uint32_t tm = (row < 512u ? row : row - 512u) >> 3;
        r = (row < 512u ? 0u : 8u) + (row & 7u);
        unit = 32u * tm + 2u * ((c & 1023u) >> 6) + (c >> 10);
    } else {            // dense / down: u = (cols / 64) rb + kb
        r = row & 15u;
        unit = (cols >> 6) * (row >> 4) + (c >> 6);
    }
    const uint2 ent = __ldg(reinterpret_cast<const uint2*>(base + hdr[kHOffPageoff]) + unit);
    const uint8_t* pg = base + hdr[kHOffPages] + ent.x;
    const uint32_t meta = ent.y, g = r & 7u, ah = r >> 3;
    const float rs = row_step(base, nrs, row);
    const bool exact = ((meta >> 5) & 1u) != 0u, raw = (meta & 0x80u) != 0u;
    const uint32_t k = meta & 15u, wide = (meta >> 4) & 1u;
    const int32_t sbase = static_cast<int32_t>(meta) >> 16;
    const float* fsb = reinterpret_cast<const float*>(base + hdr[kHOffFast]);
    const float* csx = hdr[kHOffExact] ? reinterpret_cast<const float*>(base + hdr[kHOffExact]) : nullptr;
    for (uint32_t m = 0; m < 4; ++m) {
        const uint32_t lane = 4u * g + m;
        int32_t q[8];   // elements j = 8 s + i of the lane
        if (raw) {
            for (uint32_t i = 0; i < 8; ++i) q[i] = static_cast<int32_t>(ld32(pg + 4u * (32u * lane + 8u * s + i)));
        } else {
            uint32_t rank = 0u;
            for (uint32_t l = 0; l < lane; ++l) rank += lane_exc(pg, l);
            for (uint32_t j = 0; j < 8u * s; ++j) rank += (id_at(pg, lane, j) == 15u);
            const uint8_t* exl = pg + 512u + 128u * k;
            const uint8_t* rawb = pg + 512u + 4u * lane;
            for (uint32_t i = 0; i < 8; ++i) {
                const uint32_t id = id_at(pg, lane, 8u * s + i);
                int32_t rel = static_cast<int32_t>(id);
                if (id == 15u) {
                    rel = wide ? static_cast<int32_t>(*reinterpret_cast<const int16_t*>(exl + 2u * rank)) : static_cast<int32_t>(exl[rank]) - 128;
                    ++rank;
                }
                q[i] = static_cast<int32_t>((static_cast<uint32_t>(sbase + rel) << k) + low_bits_mem(rawb, k, 8u * s + i));
            }
        }
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const uint32_t a = ah + 2u * b, kk = m + 4u * b;
            if (exact) {
                const float2 s2 = *reinterpret_cast<const float2*>(fsb + 16u * c16 + 4u * m + 2u * b);
                w[kk] = dq_fast(q[2 * a], q[2 * a + 1], rs, s2.x, s2.y, nrs > 1u);
            } else {
                const float2 s2 = *reinterpret_cast<const float2*>(csx + c + 2u * kk);
                w[kk] = dq_canon(q[2 * a], q[2 * a + 1], rs, s2.x, s2.y);
            }
        }
    }
}

}  // namespace bq
}  // namespace codec_tile

// One matrix blob of codec id 5 (see the section comment above). Every member is warp-uniform in `kind`.
template <>
struct CodecTileLoader<TileCodec::BFuzedQ> {
    static constexpr TileCodec kCodec = TileCodec::BFuzedQ;
    static constexpr int kTileK = 1024;
    static constexpr int kLaneK = 32;
    static constexpr int kWords = 16;
    static constexpr uint32_t kKindPage = codec_tile::bq::kKindPage;           // mode 1, form 4
    static constexpr uint32_t kKindFrag = codec_tile::bq::kKindFrag;           // mode 1, form 5
    static constexpr uint32_t kKindLossless = codec_tile::bq::kKindLossless;   // mode 2 (TENSOR_DICT_3B blob at byte 272)

    using PageSrc = codec_tile::bq::PageForm<6, true>;   // form 4 (raw words in registers: k <= 6)
    using FragSrc = codec_tile::bq::UnitForm<6, true>;   // form 5
    using DictSrc = codec_tile::DictLoader<TileCodec::Dict3B>;

    struct Blob {
        const uint8_t* base;   // start of the matrix blob (its 272-byte header)
        uint32_t rows, cols;
        uint32_t kind;         // kKindPage / kKindFrag / kKindLossless
        uint32_t nrs;          // n_rowstep (512 gate_up, 1 down / dense, 0 in mode 2)
    };
    struct Regs {
        PageSrc::Regs p;       // kind Page
        DictSrc::Regs d;       // kind Lossless
    };
    using UnitRegs = FragSrc::Regs;   // kind Frag (load_unit / decode_unit)

    // The header is the only metadata: mode, form, n_rowstep are read here (one cached load each).
    static __device__ __forceinline__ Blob parse(const void* blob, uint32_t rows, uint32_t cols, const void* = nullptr) {
        const uint8_t* b = static_cast<const uint8_t*>(blob);
        const uint32_t* h = reinterpret_cast<const uint32_t*>(b);
        const uint32_t mode = __ldg(h + codec_tile::bq::kHMode), form = __ldg(h + codec_tile::bq::kHForm);
        Blob r;
        r.base = b;
        r.rows = rows;
        r.cols = cols;
        r.kind = (mode == 2u) ? kKindLossless : (form == 5u ? kKindFrag : kKindPage);
        r.nrs = __ldg(h + codec_tile::bq::kHNRowstep);
        return r;
    }
    static __device__ __forceinline__ uint64_t tile_of(uint32_t row, uint32_t k0, uint32_t cols) {
        return (static_cast<uint64_t>(row) * cols + k0) / 1024ull;
    }
    static __device__ __forceinline__ DictSrc::Blob dict_blob(const Blob& b) {   // mode 2: the lossless Dict3B blob
        return DictSrc::parse(b.base + codec_tile::bq::kHeaderBytes, b.rows, b.cols);
    }

    // ---- page source (kind Page and Lossless): the contract of every page codec ----
    static __device__ __forceinline__ void load(const Blob& b, uint32_t tile, uint32_t lane, Regs& r) {
        if (b.kind == kKindLossless) DictSrc::load(dict_blob(b), tile, lane, r.d);
        else if (b.kind == kKindPage) PageSrc::load(b.base, tile, lane, r.p);
        else __trap();   // a fragment-order blob has no page source: use load_unit
    }
    // Warp-collective. Every lane must call it.
    static __device__ __forceinline__ void decode_bf16x2_tile(const Blob& b, const Regs& r, uint32_t lane, uint32_t (&w)[kWords]) {
        if (b.kind == kKindLossless) {
            DictSrc::decode_bf16x2_tile(dict_blob(b), r.d, lane, w);
            return;
        }
        if (b.kind != kKindPage) __trap();
        uint32_t row, col_base;
        codec_tile::bq::page_coords(b.cols, r.p.tile, lane, row, col_base);
        const float4* sp = reinterpret_cast<const float4*>(b.base + __ldg(reinterpret_cast<const uint32_t*>(b.base) + codec_tile::bq::kHOffFast)) + (col_base >> 2);
        auto st = [&](int m, uint32_t a, uint32_t b2, uint32_t c, uint32_t d) {
            w[4 * m] = a; w[4 * m + 1] = b2; w[4 * m + 2] = c; w[4 * m + 3] = d;
        };
        if (b.nrs > 1u) PageSrc::decode<true>(b.base, r.p, lane, codec_tile::bq::row_step(b.base, b.nrs, row), sp, st);
        else PageSrc::decode<false>(b.base, r.p, lane, 1.0f, sp, st);
    }

    // ---- fragment source (kind Frag): a 16 x 64 unit decoded into the A registers of its four k16 tiles ----
    static __device__ __forceinline__ uint32_t n_units(const Blob& b) { return static_cast<uint32_t>((static_cast<uint64_t>(b.rows) * b.cols) >> 10); }
    static __device__ __forceinline__ void load_unit(const Blob& b, uint32_t unit, uint32_t lane, UnitRegs& r) { FragSrc::load(b.base, unit, lane, r); }
    // Where the unit lies in the matrix: row_a = matrix row of block row g = lane >> 2 (registers a0 / a2), row_b = of block row g + 8 (a1 / a3), col0 =
    // first column, rs = rowstep of both rows. gate_up (n_rowstep > 1): u = 32 tile_m + 2 w + h; every other matrix: u = (cols / 64) rb + kb.
    struct UnitGeom { uint32_t row_a, row_b, col0; float rs; };
    static __device__ __forceinline__ UnitGeom unit_geom(const Blob& b, uint32_t unit, uint32_t lane) {
        const uint32_t g = lane >> 2;
        UnitGeom u;
        if (b.nrs > 1u) {
            const uint32_t tm = unit >> 5, w = (unit >> 1) & 15u, h = unit & 1u;
            u.row_a = tm * 8u + g;
            u.row_b = 512u + tm * 8u + g;
            u.col0 = (h << 10) + (w << 6);
        } else {
            const uint32_t nkb = b.cols >> 6, rb = unit / nkb, kb = unit - rb * nkb;
            u.row_a = rb * 16u + g;
            u.row_b = u.row_a + 8u;
            u.col0 = kb << 6;
        }
        u.rs = codec_tile::bq::row_step(b.base, b.nrs, u.row_a);
        return u;
    }
    static __device__ __forceinline__ const float4* fast_scale4(const Blob& b) {
        return reinterpret_cast<const float4*>(b.base + __ldg(reinterpret_cast<const uint32_t*>(b.base) + codec_tile::bq::kHOffFast));
    }
    // Warp-collective. sp = fast_scale4(b) + 4 * (col0 / 16) + (lane & 3); st(s, a0, a1, a2, a3) = the A registers of tile s (columns col0 + 16 s ..).
    template <class Store>
    static __device__ __forceinline__ void decode_unit(const Blob& b, const UnitRegs& r, uint32_t lane, uint32_t col0, float rs, const float4* sp, Store& st) {
        if (b.nrs > 1u) FragSrc::decode<true>(b.base, r, lane, col0, rs, sp, st);
        else FragSrc::decode<false>(b.base, r, lane, col0, rs, sp, st);
    }

    // ---- scalar reference, every kind: ONE thread decodes the 16 elements [16 k16, 16 k16 + 16) of `row` into words 0..7 ----
    static __device__ __forceinline__ void decode_row_k16(const Blob& b, uint32_t row, uint32_t k16, uint32_t (&w)[8]) {
        if (b.kind == kKindLossless) DictSrc::decode_row_k16(dict_blob(b), row, k16, w);
        else if (b.kind == kKindPage) codec_tile::bq::row16_page(b.base, b.cols, b.nrs, row, k16, w);
        else codec_tile::bq::row16_frag(b.base, b.cols, b.nrs, row, k16, w);
    }
};

}  // namespace bfuzed
