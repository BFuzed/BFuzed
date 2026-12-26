#pragma once
// TENSOR_DICT_3B page codec (shared by the packer and the dense16 microbench).
#include "bfuzed_format.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace d16codec {
using bfuzed::align16;
using bfuzed::kCodecRawBf16;
using bfuzed::kCodecTensorDict3B;
using bfuzed::kPageVals;

[[noreturn]] inline void die(const char* msg) { std::fprintf(stderr, "FATAL: %s\n", msg); std::exit(1); }

inline void compress_tensor_dict_3b(const uint16_t* raw,
                             size_t n_vals,
                             std::vector<uint8_t>& out_blob,
                             uint64_t& d3_pages_cnt,
                             uint64_t& raw_pages_cnt) {
    if (n_vals % kPageVals != 0) die("Matrix elements not divisible by 1024");
    const uint32_t n_pages = (uint32_t)(n_vals / kPageVals);

    // 1. Histogram of 8-bit exponents across this matrix
    std::array<uint32_t, 256> hist{};
    for (size_t i = 0; i < n_vals; ++i) {
        uint8_t e = (uint8_t)((raw[i] >> 7) & 0xFFu);
        hist[e]++;
    }

    std::array<std::pair<uint32_t, uint8_t>, 256> pairs{};
    for (int v = 0; v < 256; ++v) pairs[v] = {hist[v], (uint8_t)v};
    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    uint8_t dict[16]{};
    uint8_t lut[256];
    std::fill(lut, lut + 256, (uint8_t)7u);
    for (int i = 0; i < 7; ++i) {
        dict[i] = pairs[i].second;
        lut[dict[i]] = (uint8_t)i;
    }

    const uint32_t hdr_and_off = 16u + (n_pages + 1u) * 4u;
    const uint32_t pages_base_off = (uint32_t)align16(hdr_and_off);

    // Worst-case allocation: raw fallback is 2064 B per page
    out_blob.resize((size_t)pages_base_off + (size_t)n_pages * 2064ull);
    std::memset(out_blob.data(), 0, pages_base_off);
    std::memcpy(out_blob.data(), dict, 16);

    uint32_t* offsets = reinterpret_cast<uint32_t*>(out_blob.data() + 16);
    uint8_t* pages_base = out_blob.data() + pages_base_off;
    uint32_t cur_off = 0;
    offsets[0] = 0;

    uint8_t q[kPageVals];
    uint8_t ids[kPageVals];
    uint8_t exc[kPageVals];

    for (uint32_t p = 0; p < n_pages; ++p) {
        const uint16_t* wp = raw + (size_t)p * kPageVals;
        uint32_t exc_cnt = 0;
        for (uint32_t i = 0; i < kPageVals; ++i) {
            uint16_t w = wp[i];
            uint8_t e = (uint8_t)((w >> 7) & 0xFFu);
            q[i] = (uint8_t)((w & 0x7Fu) | ((w >> 8) & 0x80u));
            uint8_t id = lut[e];
            ids[i] = id;
            if (id == 7u) exc[exc_cnt++] = e;
        }

        const uint32_t unaligned_d3 = 8u + 1024u + 384u + exc_cnt;
        const uint32_t sz_d3 = (uint32_t)align16(unaligned_d3);
        constexpr uint32_t sz_raw = 2064u;

        uint8_t* pg = pages_base + cur_off;
        if (sz_d3 < sz_raw) {
            d3_pages_cnt++;
            pg[0] = (uint8_t)kCodecTensorDict3B;
            pg[1] = 0;
            pg[2] = 0;
            pg[3] = 0;
            pg[4] = (uint8_t)(exc_cnt & 0xFFu);
            pg[5] = (uint8_t)((exc_cnt >> 8) & 0xFFu);
            pg[6] = (uint8_t)(kPageVals & 0xFFu);
            pg[7] = (uint8_t)((kPageVals >> 8) & 0xFFu);

            std::memcpy(pg + 8, q, kPageVals);

            for (uint32_t g = 0; g < 128u; ++g) {
                const uint8_t* s = ids + g * 8u;
                uint32_t v =
                    ((uint32_t)s[0])       | ((uint32_t)s[1] << 3)  |
                    ((uint32_t)s[2] << 6)  | ((uint32_t)s[3] << 9)  |
                    ((uint32_t)s[4] << 12) | ((uint32_t)s[5] << 15) |
                    ((uint32_t)s[6] << 18) | ((uint32_t)s[7] << 21);
                pg[1032u + g * 3u + 0u] = (uint8_t)(v & 0xFFu);
                pg[1032u + g * 3u + 1u] = (uint8_t)((v >> 8) & 0xFFu);
                pg[1032u + g * 3u + 2u] = (uint8_t)((v >> 16) & 0xFFu);
            }

            if (exc_cnt > 0) {
                std::memcpy(pg + 1416u, exc, exc_cnt);
            }
            if (sz_d3 > unaligned_d3) {
                std::memset(pg + unaligned_d3, 0, sz_d3 - unaligned_d3);
            }
            cur_off += sz_d3;
        } else {
            raw_pages_cnt++;
            pg[0] = (uint8_t)kCodecRawBf16;
            pg[1] = 0;
            pg[2] = 0;
            pg[3] = 0;
            pg[4] = 0;
            pg[5] = 0;
            pg[6] = (uint8_t)(kPageVals & 0xFFu);
            pg[7] = (uint8_t)((kPageVals >> 8) & 0xFFu);
            std::memcpy(pg + 8, wp, kPageVals * 2u);
            std::memset(pg + 8 + kPageVals * 2u, 0, sz_raw - (8u + kPageVals * 2u));
            cur_off += sz_raw;
        }
        offsets[p + 1u] = cur_off;
    }

    out_blob.resize((size_t)pages_base_off + (size_t)cur_off);
}

// Decodes a blob to row-major BF16. Every read is bounds-checked: a damaged blob returns false, it never over-reads.
inline bool decode_tensor_dict_3b(const uint8_t* blob, size_t blob_len, size_t n_vals, uint16_t* out) {
    if (n_vals % kPageVals != 0) return false;
    const uint32_t n_pages = (uint32_t)(n_vals / kPageVals);
    const uint32_t hdr_and_off = 16u + (n_pages + 1u) * 4u;
    const uint32_t pages_base_off = (uint32_t)align16(hdr_and_off);
    if (blob_len < pages_base_off) return false;

    const uint8_t* dict = blob;
    const uint32_t* offsets = reinterpret_cast<const uint32_t*>(blob + 16);
    const uint8_t* pages_base = blob + pages_base_off;
    if ((size_t)pages_base_off + offsets[n_pages] != blob_len) return false;

    for (uint32_t p = 0; p < n_pages; ++p) {
        if (offsets[p] > offsets[p + 1u] || offsets[p + 1u] > offsets[n_pages]) return false;
        const uint8_t* pg = pages_base + offsets[p];
        const uint32_t pg_len = offsets[p + 1u] - offsets[p];
        uint16_t* dst = out + (size_t)p * kPageVals;
        if (pg_len < 8u) return false;

        uint8_t mode = pg[0];
        if (mode == (uint8_t)kCodecRawBf16) {
            if (pg_len < 2056u) return false;
            std::memcpy(dst, pg + 8, 2048u);
        } else if (mode == (uint8_t)kCodecTensorDict3B) {
            if (pg_len < 1416u) return false;
            const uint8_t* qp = pg + 8;
            const uint8_t* idp = pg + 1032;
            const uint8_t* ex = pg + 1416;
            const uint32_t ex_cap = pg_len - 1416u;
            uint32_t ex_i = 0;
            for (uint32_t g = 0; g < 128u; ++g) {
                uint32_t v =
                    ((uint32_t)idp[g * 3u + 0u]) |
                    ((uint32_t)idp[g * 3u + 1u] << 8) |
                    ((uint32_t)idp[g * 3u + 2u] << 16);
                for (uint32_t k = 0; k < 8u; ++k) {
                    uint32_t idx = g * 8u + k;
                    uint32_t id = (v >> (3u * k)) & 7u;
                    uint8_t e;
                    if (id == 7u) {
                        if (ex_i >= ex_cap) return false;
                        e = ex[ex_i++];
                    } else {
                        e = dict[id];
                    }
                    uint8_t sm = qp[idx];
                    dst[idx] = (uint16_t)((sm & 0x7Fu) | ((uint16_t)e << 7) | (((uint16_t)sm & 0x80u) << 8));
                }
            }
            uint16_t stored_exc = (uint16_t)pg[4] | ((uint16_t)pg[5] << 8);
            if (ex_i != stored_exc) return false;
        } else {
            return false;
        }
    }
    return true;
}

inline bool verify_roundtrip_tensor_dict_3b(const uint8_t* blob,
                                      size_t blob_len,
                                      const uint16_t* expected_raw,
                                      size_t n_vals,
                                      std::vector<uint16_t>& scratch) {
    scratch.resize(n_vals);
    if (!decode_tensor_dict_3b(blob, blob_len, n_vals, scratch.data())) return false;
    return std::memcmp(scratch.data(), expected_raw, n_vals * 2ull) == 0;
}

}  // namespace d16codec
