#pragma once

#include <cstdint>
#include "trellis_codebook.cuh"
#include "trellis_ring.cuh"

namespace bz {
namespace trellis {
// Precomputed per-lane addressing and bit-alignment parameters (computed once outside tile loops).
template <int K>
struct LaneSetup {
    static_assert(K >= 1 && K <= 8, "EXL3 trellis K must be in [1, 8]");

    int start_bit;      // b(K, lane) in [0, 256*K)
    int word0;          // first tile word index in [0, 8*K)
    int word1;          // (word0 + 1) mod (8*K)
    int word2;          // (word0 + 2) mod (8*K)
    uint32_t bit_off;   // start_bit & 31
    uint32_t aux_shift; // K-specific precomputed shift (eliminates loop arithmetic)
};

// Build per-lane setup for lane in [0, 31].
template <int K>
BZ_TRELLIS_HD LaneSetup<K> make_lane_setup(int lane) {
    constexpr int kNW = TileSpec<K>::kWordsPerTile;
    const int sb = TileSpec<K>::lane_start_bit(lane);
    const int w0 = sb >> 5;
    const int w1 = (w0 + 1 == kNW) ? 0 : (w0 + 1);
    const int w2 = (w1 + 1 == kNW) ? 0 : (w1 + 1);
    const uint32_t bo = static_cast<uint32_t>(sb & 31);

    uint32_t aux = bo;
    if constexpr (K == 3) {
        aux = 27u - bo; // in {0, 8, 16, 24}
    } else if constexpr (K == 6) {
        aux = bo - 2u;  // in {4, 20}
    } else if constexpr (K == 7) {
        aux = 31u - bo; // in {0, 8, 16, 24}
    }

    return LaneSetup<K>{sb, w0, w1, w2, bo, aux};
}

// Raw consecutive ring words covering one lane's 8-window span (starting at setup.word0).
struct LaneRawWords {
    uint32_t r0;
    uint32_t r1;
    uint32_t r2;
};

#if defined(__CUDACC__)
#endif

// Extract the eight 16-bit windows win[0..7] (position 8*lane + 0..7) from a lane's raw words.
// Uses K-specialized minimal-instruction bit extraction for K = 1..8 (host + device).
template <int K>
BZ_TRELLIS_HD void extract_lane_windows(const LaneRawWords& raw,
                                        const LaneSetup<K>& setup,
                                        uint32_t win[8]) {
    static_assert(K >= 1 && K <= 8, "EXL3 trellis K must be in [1, 8]");

    if constexpr (K == 1) {
        // Span = 23 bits in u0[31:9].
        const uint32_t u0 = funnel_shl32(raw.r1, raw.r0, setup.bit_off);
        win[0] = u0 >> 16;
        win[1] = (u0 >> 15) & 0xFFFFu;
        win[2] = (u0 >> 14) & 0xFFFFu;
        win[3] = (u0 >> 13) & 0xFFFFu;
        win[4] = (u0 >> 12) & 0xFFFFu;
        win[5] = (u0 >> 11) & 0xFFFFu;
        win[6] = (u0 >> 10) & 0xFFFFu;
        win[7] = (u0 >> 9)  & 0xFFFFu;
    } else if constexpr (K == 2) {
        // Span = 30 bits in u0[31:2]; share 2/4/6-bit shifts to pair byte-aligned extractions.
        // 12 window-extraction instructions total on GPU.
        const uint32_t u0 = funnel_shl32(raw.r1, raw.r0, setup.bit_off);
        const uint32_t u2 = u0 >> 2;
        const uint32_t u4 = u0 >> 4;
        const uint32_t u6 = u0 >> 6;
        win[0] = u0 >> 16;
        win[1] = extract_mid16(u6);
        win[2] = extract_mid16(u4);
        win[3] = extract_mid16(u2);
        win[4] = extract_mid16(u0);
        win[5] = u6 & 0xFFFFu;
        win[6] = u4 & 0xFFFFu;
        win[7] = u2 & 0xFFFFu;
    } else if constexpr (K == 3) {
        // Span = 37 bits: u0 holds [0..31], v1 holds [5..36] (aux_shift = 27 - bit_off).
        // 16 window-extraction instructions total on GPU.
        const uint32_t u0 = funnel_shl32(raw.r1, raw.r0, setup.bit_off);
        const uint32_t v1 = funnel_shr32(raw.r1, raw.r0, setup.aux_shift);
        win[0] = u0 >> 16;
        win[1] = (u0 >> 13) & 0xFFFFu;
        win[2] = (u0 >> 10) & 0xFFFFu;
        win[3] = (u0 >> 7)  & 0xFFFFu;
        win[4] = (u0 >> 4)  & 0xFFFFu;
        win[5] = (u0 >> 1)  & 0xFFFFu;
        win[6] = (v1 >> 3)  & 0xFFFFu;
        win[7] = v1 & 0xFFFFu;
    } else if constexpr (K == 4) {
        // Constant bit_off == 20: u0 holds span [0..31], raw.r1 holds span [12..43].
        // Six windows extract in 1 instruction each (SHR / PRMT / LOP3): 11 instructions total.
        const uint32_t u0 = funnel_shl32(raw.r1, raw.r0, 20u);
        win[0] = u0 >> 16;
        win[1] = (u0 >> 12) & 0xFFFFu;
        win[2] = extract_mid16(u0);
        win[3] = raw.r1 >> 16;
        win[4] = u0 & 0xFFFFu;
        win[5] = extract_mid16(raw.r1);
        win[6] = (raw.r1 >> 4) & 0xFFFFu;
        win[7] = raw.r1 & 0xFFFFu;
    } else if constexpr (K == 5) {
        // Span = 51 bits: u0 holds [0..31], u1 holds [32..50] in top 19 bits.
        // 17 window-extraction instructions total on GPU.
        const uint32_t u0 = funnel_shl32(raw.r1, raw.r0, setup.bit_off);
        const uint32_t u1 = funnel_shl32(raw.r2, raw.r1, setup.bit_off);
        win[0] = u0 >> 16;
        win[1] = (u0 >> 11) & 0xFFFFu;
        win[2] = (u0 >> 6)  & 0xFFFFu;
        win[3] = (u0 >> 1)  & 0xFFFFu;
        win[4] = funnel_shl32(u1, u0, 20u) >> 16;
        win[5] = funnel_shl32(u1, u0, 25u) >> 16;
        win[6] = funnel_shl32(u1, u0, 30u) >> 16;
        win[7] = (u1 >> 13) & 0xFFFFu;
    } else if constexpr (K == 6) {
        // Span = 58 bits shifted by -2 (aux_shift = bit_off - 2 in {4, 20}):
        // u0 holds [-2..29], u1 holds [30..61]. Both win[1] and win[5] take 1 instruction.
        // 16 window-extraction instructions total on GPU.
        const uint32_t u0 = funnel_shl32(raw.r1, raw.r0, setup.aux_shift);
        const uint32_t u1 = funnel_shl32(raw.r2, raw.r1, setup.aux_shift);
        win[0] = (u0 >> 14) & 0xFFFFu;
        win[1] = extract_mid16(u0);
        win[2] = (u0 >> 2)  & 0xFFFFu;
        win[3] = funnel_shl32(u1, u0, 20u) >> 16;
        win[4] = funnel_shl32(u1, u0, 26u) >> 16;
        win[5] = u1 >> 16;
        win[6] = (u1 >> 10) & 0xFFFFu;
        win[7] = (u1 >> 4)  & 0xFFFFu;
    } else if constexpr (K == 7) {
        // Span = 65 bits: u0 holds [0..31], u1 holds [32..63], win[7] directly via aux_shift = 31 - bit_off.
        // Avoids third aligned word u2: 17 window-extraction instructions total on GPU.
        const uint32_t u0 = funnel_shl32(raw.r1, raw.r0, setup.bit_off);
        const uint32_t u1 = funnel_shl32(raw.r2, raw.r1, setup.bit_off);
        win[0] = u0 >> 16;
        win[1] = (u0 >> 9)  & 0xFFFFu;
        win[2] = (u0 >> 2)  & 0xFFFFu;
        win[3] = funnel_shl32(u1, u0, 21u) >> 16;
        win[4] = funnel_shl32(u1, u0, 28u) >> 16;
        win[5] = (u1 >> 13) & 0xFFFFu;
        win[6] = (u1 >> 6)  & 0xFFFFu;
        win[7] = funnel_shr32(raw.r2, raw.r1, setup.aux_shift) & 0xFFFFu;
    } else if constexpr (K == 8) {
        // Constant bit_off == 24: byte-aligned in (r0[7:0], r1, r2), zero alignment shifts.
        // Six windows extract in 1 instruction each: 10 window-extraction instructions total.
        win[0] = funnel_shl32(raw.r1, raw.r0, 24u) >> 16;
        win[1] = raw.r1 >> 16;
        win[2] = extract_mid16(raw.r1);
        win[3] = raw.r1 & 0xFFFFu;
        win[4] = funnel_shl32(raw.r2, raw.r1, 24u) >> 16;
        win[5] = raw.r2 >> 16;
        win[6] = extract_mid16(raw.r2);
        win[7] = raw.r2 & 0xFFFFu;
    }
}

// Per-lane GEMV tile decode into m16n8k16 register order (K = 2..8):
//   a0 = (d(8t+0), d(8t+1)), a1 = (d(8t+4), d(8t+5)),
//   a2 = (d(8t+2), d(8t+3)), a3 = (d(8t+6), d(8t+7)).
template <int K>
BZ_TRELLIS_HD void decode_lane_mma(const LaneRawWords& raw,
                                   const LaneSetup<K>& setup,
                                   uint32_t& a0,
                                   uint32_t& a1,
                                   uint32_t& a2,
                                   uint32_t& a3) {
    static_assert(K >= 2 && K <= 8, "GEMV MMA decode is defined for K in [2, 8]");
    uint32_t win[8];
    extract_lane_windows<K>(raw, setup, win);
    a0 = codebook_eval_pair(win[0], win[1]);
    a1 = codebook_eval_pair(win[4], win[5]);
    a2 = codebook_eval_pair(win[2], win[3]);
    a3 = codebook_eval_pair(win[6], win[7]);
}

// Convenience overload accepting only bit_off (for callers that do not cache aux_shift).
template <int K>
BZ_TRELLIS_HD void decode_lane_mma_from_bit(const LaneRawWords& raw,
                                            uint32_t bit_off,
                                            uint32_t& a0,
                                            uint32_t& a1,
                                            uint32_t& a2,
                                            uint32_t& a3) {
    LaneSetup<K> s{};
    s.bit_off = bit_off;
    if constexpr (K == 3) {
        s.aux_shift = 27u - bit_off;
    } else if constexpr (K == 6) {
        s.aux_shift = bit_off - 2u;
    } else if constexpr (K == 7) {
        s.aux_shift = 31u - bit_off;
    } else {
        s.aux_shift = bit_off;
    }
    decode_lane_mma<K>(raw, s, a0, a1, a2, a3);
}

// Prefill eight-value decode (compile-time K in 1..8).
// Reads tile words through callback get_word(idx) (idx in [0, 8*K)) and outputs
// eight exact fp32 values in stored-position order: out[0..7] = d(8*lane + 0..7).
template <int K, typename WordGetter>
BZ_TRELLIS_HD void decode_lane_fp32(WordGetter&& get_word, int lane, float out[8]) {
    static_assert(K >= 1 && K <= 8, "Prefill decode is defined for K in [1, 8]");
    const LaneSetup<K> setup = make_lane_setup<K>(lane);
    LaneRawWords raw{};
    raw.r0 = get_word(setup.word0);
    raw.r1 = get_word(setup.word1);
    if constexpr (K >= 5) {
        raw.r2 = (setup.bit_off + 7u * K + 15u >= 64u) ? get_word(setup.word2) : 0u;
    } else {
        raw.r2 = 0u;
    }

    uint32_t win[8];
    extract_lane_windows<K>(raw, setup, win);

    unpack_fp16x2_to_fp32(codebook_eval_pair(win[0], win[1]), out[0], out[1]);
    unpack_fp16x2_to_fp32(codebook_eval_pair(win[2], win[3]), out[2], out[3]);
    unpack_fp16x2_to_fp32(codebook_eval_pair(win[4], win[5]), out[4], out[5]);
    unpack_fp16x2_to_fp32(codebook_eval_pair(win[6], win[7]), out[6], out[7]);
}

// Pointer overload of compile-time K prefill decode.
template <int K>
BZ_TRELLIS_HD void decode_lane_fp32(const uint32_t* tile, int lane, float out[8]) {
    decode_lane_fp32<K>(ArrayWordReader{tile}, lane, out);
}

// Prefill eight-value decode for runtime K in [1, 8].
// Compact branchless-over-lane implementation that reads at most 3 words from get_word(idx)
// and outputs out[0..7] = fp32(d(8*lane + 0..7)) in position order.
template <typename WordGetter>
BZ_TRELLIS_HD void decode_lane_fp32_runtime(WordGetter&& get_word, int k, int lane, float out[8]) {
    const int nw   = k << 3;
    const int ring = k << 8;
    int b = (256 + (lane << 3) + 1) * k - 16;
    if (b >= ring) {
        b -= ring;
    }

    const int idx0 = b >> 5;
    const int idx1 = (idx0 + 1 == nw) ? 0 : (idx0 + 1);
    const int idx2 = (idx1 + 1 == nw) ? 0 : (idx1 + 1);
    const uint32_t bit = static_cast<uint32_t>(b & 31);

    const uint32_t r0 = get_word(idx0);
    const uint32_t r1 = get_word(idx1);
    const uint32_t r2 = (static_cast<int>(bit) + 7 * k + 15 >= 64) ? get_word(idx2) : 0u;

    const uint32_t u0 = funnel_shl32(r1, r0, bit);
    const uint32_t u1 = funnel_shl32(r2, r1, bit);
    const uint32_t u2 = r2 << bit;

    uint32_t win[8];
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int j = 0; j < 8; ++j) {
        const int off = j * k;
        if (off < 32) {
            win[j] = funnel_shl32(u1, u0, static_cast<uint32_t>(off)) >> 16;
        } else {
            win[j] = funnel_shl32(u2, u1, static_cast<uint32_t>(off - 32)) >> 16;
        }
    }

    unpack_fp16x2_to_fp32(codebook_eval_pair(win[0], win[1]), out[0], out[1]);
    unpack_fp16x2_to_fp32(codebook_eval_pair(win[2], win[3]), out[2], out[3]);
    unpack_fp16x2_to_fp32(codebook_eval_pair(win[4], win[5]), out[4], out[5]);
    unpack_fp16x2_to_fp32(codebook_eval_pair(win[6], win[7]), out[6], out[7]);
}

// Pointer overload of runtime K prefill decode.
BZ_TRELLIS_HD void decode_lane_fp32_runtime(const uint32_t* tile, int k, int lane, float out[8]) {
    decode_lane_fp32_runtime(ArrayWordReader{tile}, k, lane, out);
}

} // namespace trellis
} // namespace bz
