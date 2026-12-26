#pragma once

#include <cstdint>
#include "trellis_codebook.cuh"

namespace bz {
namespace trellis {
// 64-bit funnel shift left: returns bits [63:32] of (((uint64_t)hi << 32) | lo) << (shift & 31).
BZ_TRELLIS_HD uint32_t funnel_shl32(uint32_t lo, uint32_t hi, uint32_t shift) {
#if defined(__CUDA_ARCH__)
    return __funnelshift_l(lo, hi, shift);
#else
    const uint32_t s = shift & 31u;
    const uint64_t combined = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    return static_cast<uint32_t>((combined << s) >> 32);
#endif
}

// 64-bit funnel shift right: returns bits [31:0] of (((uint64_t)hi << 32) | lo) >> (shift & 31).
BZ_TRELLIS_HD uint32_t funnel_shr32(uint32_t lo, uint32_t hi, uint32_t shift) {
#if defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, shift);
#else
    const uint32_t s = shift & 31u;
    const uint64_t combined = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    return static_cast<uint32_t>((combined >> s) & 0xFFFFFFFFull);
#endif
}

// Extract bits [23:8] of a 32-bit word as a zero-extended 16-bit value (single PRMT on GPU).
BZ_TRELLIS_HD uint32_t extract_mid16(uint32_t word) {
#if defined(__CUDA_ARCH__)
    return __byte_perm(word, 0u, 0x7721u);
#else
    return (word >> 8) & 0xFFFFu;
#endif
}

// Per-K tile geometry constants and lane start-bit mapping.
template <int K>
struct TileSpec {
    static_assert(K >= 1 && K <= 8, "EXL3 trellis K must be in [1, 8]");

    static constexpr int kBitsPerWeight    = K;
    static constexpr int kHalfWordsPerTile = 16 * K;
    static constexpr int kWordsPerTile     = 8 * K;
    static constexpr int kRingBits         = 256 * K;
    static constexpr int kLaneSpanBits     = 7 * K + 16;
    static constexpr int kLaneAlignedWords = (kLaneSpanBits + 31) / 32;

    // Ring start bit b(K, lane) in [0, 256*K) for lane in 0..31.
    BZ_TRELLIS_HD static constexpr int lane_start_bit(int lane) {
        const int raw = (256 + 8 * lane + 1) * K - 16;
        return (raw >= kRingBits) ? (raw - kRingBits) : raw;
    }
};

struct ArrayWordReader {
    const uint32_t* ptr;
    BZ_TRELLIS_HD uint32_t operator()(int idx) const {
        return ptr[idx];
    }
};

} // namespace trellis
} // namespace bz
