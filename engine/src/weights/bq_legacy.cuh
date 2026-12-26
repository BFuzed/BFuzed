#pragma once
// Decode of the first generation of codec-5 matrix blobs (blob header field `form` = 0: Huffman-coded pages with the
// lane-pair streams written forward and backward). The EXL3 level files keep their dense matrices in these blobs, so the engine decodes them at load (wm_decompress); no kernel reads them coded. One warp = one page of 1024 elements, lane l = elements [32 l, 32 l + 32).
//   q = h * 2^k + low        h = Huffman symbol (escape + 16-bit two's complement), low = k raw bits of the lane's raw plane
//   w = bf16_rne( fp32( fp32(q) * rowstep[r % n_rowstep] ) / colscale[c] )   (the canonical formula; q = 0 gives +0)
#include <cuda_bf16.h>
#include <cstdint>

namespace bfuzed {
namespace bql {
// header word offsets (u32 index)
constexpr int kMode = 1, kRows = 2, kCols = 3, kNPages = 4, kNRowstep = 5, kOffRowstep = 6, kOffColscale = 7, kOffPageoff = 8, kOffPages = 9, kMaxCodeLen = 11, kForm = 12;
constexpr uint32_t kOffFirstCode = 132, kOffLim = 158, kOffFirstIndex = 184, kOffSortedSym = 197;

// n (<= 32) bits LSB-first starting at stream bit `start` (may be < 0 or past the end: those bits read as 0) of a u32 word stream of `nwords` words
__device__ __forceinline__ uint32_t bq_bits(const uint32_t* __restrict__ w, int nwords, int start, int n) {
    const int wi = start >> 5;   // arithmetic: floor
    const uint32_t sh = static_cast<uint32_t>(start) & 31u;
    const uint32_t w0 = (wi >= 0 && wi < nwords) ? __ldg(w + wi) : 0u;
    const uint32_t w1 = (wi + 1 >= 0 && wi + 1 < nwords) ? __ldg(w + wi + 1) : 0u;
    const uint64_t v = (static_cast<uint64_t>(w1) << 32 | w0) >> sh;
    return static_cast<uint32_t>(v & ((1ull << n) - 1ull));
}

// One Huffman symbol (a code word, and for the escape the 16-bit payload) at stream position `pos`; forward: positions increase, the first bit is the MSB; backward: positions
// decrease from `pos`. Returns h and advances pos.
template <bool kFwd>
__device__ __forceinline__ int bq_symbol(const uint8_t* __restrict__ blob, const uint32_t* __restrict__ area, int nwords, int& pos, int max_len) {
    uint32_t v;   // 12 bits, the next code bits MSB first
    if (kFwd) v = __brev(bq_bits(area, nwords, pos, 12)) >> 20;
    else v = bq_bits(area, nwords, pos - 11, 12);
    int L = 1;
    for (; L < max_len; ++L) {
        const uint32_t lim = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(blob + kOffLim) + L));
        if (v < lim) break;
    }
    const uint32_t fc = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(blob + kOffFirstCode) + L));
    const uint32_t idx = static_cast<uint32_t>(__ldg(blob + kOffFirstIndex + L)) + ((v >> (12 - L)) - fc);
    const uint32_t s = static_cast<uint32_t>(__ldg(blob + kOffSortedSym + idx));
    if (kFwd) pos += L; else pos -= L;
    if (s < 64u) return static_cast<int>(s) - 32;
    int h;
    if (kFwd) { h = static_cast<int16_t>(static_cast<uint16_t>(__brev(bq_bits(area, nwords, pos, 16)) >> 16)); pos += 16; }
    else { h = static_cast<int16_t>(static_cast<uint16_t>(bq_bits(area, nwords, pos - 15, 16))); pos -= 16; }
    return h;
}

// Page `page` of the blob -> 1024 BF16 at out + 1024 page (the whole warp; lane = threadIdx.x & 31)
__device__ __forceinline__ void bq_legacy_page(const uint8_t* __restrict__ blob, uint32_t page, uint32_t lane, uint16_t* __restrict__ out) {
    const uint32_t* const h = reinterpret_cast<const uint32_t*>(blob);
    const uint32_t cols = __ldg(h + kCols), n_rowstep = __ldg(h + kNRowstep);
    const uint32_t* const pageoff = reinterpret_cast<const uint32_t*>(blob + __ldg(h + kOffPageoff));
    const uint8_t* const pg = blob + __ldg(h + kOffPages) + __ldg(pageoff + page);
    const uint32_t page_bytes = __ldg(pageoff + page + 1) - __ldg(pageoff + page);
    const float* const rowstep = reinterpret_cast<const float*>(blob + __ldg(h + kOffRowstep));
    const float* const colscale = reinterpret_cast<const float*>(blob + __ldg(h + kOffColscale));
    const uint32_t mode = static_cast<uint32_t>(__ldg(pg)) & 0x7Fu;
    uint32_t q[32];
    if (mode == 0u) {   // raw page: 4 bytes of 0, then 1024 int32 q
        const int32_t* const raw = reinterpret_cast<const int32_t*>(pg + 4);
#pragma unroll
        for (int j = 0; j < 32; ++j) q[j] = static_cast<uint32_t>(__ldg(raw + 32 * lane + j));
    } else {
        const uint32_t k = static_cast<uint32_t>(__ldg(pg + 1));
        const uint32_t base = static_cast<uint32_t>(__ldg(pg + 2)) | (static_cast<uint32_t>(__ldg(pg + 3)) << 8);
        const uint32_t p = lane >> 1;
        uint32_t o = 0;   // O_p: the bits of the pairs before
        for (uint32_t i = 0; i < p; ++i) o += base + static_cast<uint32_t>(__ldg(pg + 4 + i));
        const uint32_t len = base + static_cast<uint32_t>(__ldg(pg + 4 + p));
        const uint32_t* const raw = reinterpret_cast<const uint32_t*>(pg + 20 + 4u * k * lane);
        const uint32_t* const area = reinterpret_cast<const uint32_t*>(pg + 20 + 128u * k);
        const int nwords = static_cast<int>((page_bytes - 20u - 128u * k) >> 2);
        const int max_len = static_cast<int>(__ldg(h + kMaxCodeLen));
        int pos = (lane & 1u) ? static_cast<int>(o + len) - 1 : static_cast<int>(o);
        int hv[32];
        if (lane & 1u) {
#pragma unroll 1
            for (int j = 0; j < 32; ++j) hv[j] = bq_symbol<false>(blob, area, nwords, pos, max_len);
        } else {
#pragma unroll 1
            for (int j = 0; j < 32; ++j) hv[j] = bq_symbol<true>(blob, area, nwords, pos, max_len);
        }
        const uint32_t kmask = (1u << k) - 1u;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const uint32_t b0 = static_cast<uint32_t>(j) * k;
            const uint32_t wi = b0 >> 5, sh = b0 & 31u;
            const uint64_t two = static_cast<uint64_t>(wi + 1u < k ? __ldg(raw + wi + 1) : 0u) << 32 | (wi < k ? __ldg(raw + wi) : 0u);
            const uint32_t low = k ? static_cast<uint32_t>(two >> sh) & kmask : 0u;
            q[j] = static_cast<uint32_t>(hv[j] * static_cast<int32_t>(1u << k)) + low;
        }
    }
    uint32_t pk[16];
#pragma unroll
    for (int j = 0; j < 32; j += 2) {
        uint32_t two = 0;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const uint32_t n = 1024u * page + 32u * lane + static_cast<uint32_t>(j + t);
            const uint32_t r = n / cols, c = n - r * cols;
            const int32_t qi = static_cast<int32_t>(q[j + t]);
            uint16_t bits = 0;
            if (qi != 0) {
                const float x = __fdiv_rn(__fmul_rn(static_cast<float>(qi), __ldg(rowstep + (r % n_rowstep))), __ldg(colscale + c));
                bits = __bfloat16_as_ushort(__float2bfloat16_rn(x));
            }
            two |= static_cast<uint32_t>(bits) << (16 * t);
        }
        pk[j >> 1] = two;
    }
    uint4* const dst = reinterpret_cast<uint4*>(out + static_cast<size_t>(page) * 1024u + 32u * lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = make_uint4(pk[4 * i], pk[4 * i + 1], pk[4 * i + 2], pk[4 * i + 3]);
}

}  // namespace bql
}  // namespace bfuzed
