#pragma once

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#define BZ_TRELLIS_HD __host__ __device__ __forceinline__
#define BZ_TRELLIS_D __device__ __forceinline__
#else
#define BZ_TRELLIS_HD inline
#define BZ_TRELLIS_D inline
#endif

namespace bz {
namespace trellis {
// Format constants for the EXL3 MUL1 codebook.
inline constexpr uint32_t kCodebookMult       = 0x83DCD12Du;
inline constexpr uint32_t kCodebookBias       = 0x6400u;      // fp16 1024.0
inline constexpr uint16_t kCodebookScaleBits  = 0x1EEEu;      // fp16 1774 / 2^18
inline constexpr uint16_t kCodebookOffsetBits = 0xC931u;      // fp16 -1329 / 2^7
inline constexpr uint32_t kCodebookScalePair  = 0x1EEE1EEEu;
inline constexpr uint32_t kCodebookOffsetPair = 0xC931C931u;

namespace detail {
// Exact IEEE-754 binary64 -> binary16 conversion with round-to-nearest-even.
// Used on the host so codebook outputs match device fma.rn.f16x2 bit for bit.
inline uint16_t fp64_to_fp16_rne(double val) {
    uint64_t bits = 0;
    std::memcpy(&bits, &val, sizeof(bits));

    const uint16_t sign = static_cast<uint16_t>((bits >> 48) & 0x8000u);
    const int exp64 = static_cast<int>((bits >> 52) & 0x7FFu);
    const uint64_t frac64 = bits & 0x000FFFFFFFFFFFFFull;

    if (exp64 == 0x7FF) {
        if (frac64 != 0) {
            return static_cast<uint16_t>(sign | 0x7E00u);
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    if (exp64 == 0) {
        return sign;
    }

    // Unbiased exponent: exp = exp64 - 1023; fp16 biased exponent = exp + 15 = exp64 - 1008.
    const int exp16 = exp64 - 1008;
    const uint64_t sig = (1ull << 52) | frac64; // 53-bit significand

    if (exp16 >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    if (exp16 > 0) {
        // Normal fp16: keep top 11 bits (1 implicit + 10 fraction), discard bottom 42 bits.
        uint64_t mant = sig >> 42;
        const uint64_t rem = sig & ((1ull << 42) - 1ull);
        const uint64_t half = 1ull << 41;
        if (rem > half || (rem == half && (mant & 1ull) != 0)) {
            ++mant;
            if (mant == 0x800ull) {
                mant = 0x400ull;
                if (exp16 + 1 >= 31) {
                    return static_cast<uint16_t>(sign | 0x7C00u);
                }
                return static_cast<uint16_t>(sign | static_cast<uint16_t>((exp16 + 1) << 10));
            }
        }
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(exp16 << 10) |
                                     static_cast<uint16_t>(mant & 0x3FFu));
    }

    // Subnormal or underflow to zero.
    const int shift = 43 - exp16;
    if (shift >= 54) {
        return sign;
    }
    uint64_t mant = sig >> shift;
    const uint64_t mask = (1ull << shift) - 1ull;
    const uint64_t rem = sig & mask;
    const uint64_t half = 1ull << (shift - 1);
    if (rem > half || (rem == half && (mant & 1ull) != 0)) {
        ++mant;
    }
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(mant));
}

// Exact IEEE-754 binary16 -> binary32 conversion for host paths.
inline float fp16_to_fp32_host(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;
    uint32_t out_bits = 0;

    if (exp == 0) {
        if (frac == 0) {
            out_bits = sign;
        } else {
            uint32_t f = frac;
            int e = -14;
            while ((f & 0x0400u) == 0) {
                f <<= 1;
                --e;
            }
            f &= 0x03FFu;
            out_bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (f << 13);
        }
    } else if (exp == 31) {
        out_bits = sign | 0x7F800000u | (frac << 13);
    } else {
        out_bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }

    float f = 0.0f;
    std::memcpy(&f, &out_bits, sizeof(f));
    return f;
}

inline uint16_t eval_biased_sum_host(uint32_t biased_sum) {
    // biased_sum = 0x6400 + S represents fp16 integer (1024 + S).
    // (1024 + S) * (1774 / 2^18) - 1329 / 2^7 = (1774 * S - 905216) / 262144 (exact in binary64).
    const int64_t s = static_cast<int64_t>(biased_sum & 0xFFFFu) - static_cast<int64_t>(kCodebookBias);
    const double exact = static_cast<double>(1774ll * s - 905216ll) / 262144.0;
    return fp64_to_fp16_rne(exact);
}

} // namespace detail

// Step 1-2 of MUL1 codebook: returns S + 0x6400 where S is the unsigned byte sum
// of (win * kCodebookMult) mod 2^32. Caller passes 16-bit win (high 16 bits zero).
BZ_TRELLIS_HD uint32_t codebook_biased_sum(uint32_t win) {
    const uint32_t prod = win * kCodebookMult;
#if defined(__CUDA_ARCH__)
    return __dp4a(prod, 0x01010101u, kCodebookBias);
#else
    const uint32_t sum = (prod & 0xFFu) + ((prod >> 8) & 0xFFu) +
                         ((prod >> 16) & 0xFFu) + (prod >> 24);
    return sum + kCodebookBias;
#endif
}

// Step 3 of MUL1 codebook (two-value form): packs two biased sums (high 16 bits zero)
// and evaluates fp16 fused multiply-add h * A + B on both halves independently.
BZ_TRELLIS_HD uint32_t codebook_decode_pair(uint32_t biased_lo, uint32_t biased_hi) {
#if defined(__CUDA_ARCH__)
    const uint32_t h2_bits = __byte_perm(biased_lo, biased_hi, 0x5410u);
    __half2 h2, a2, b2;
    std::memcpy(&h2, &h2_bits, sizeof(h2));
    const uint32_t a_bits = kCodebookScalePair;
    const uint32_t b_bits = kCodebookOffsetPair;
    std::memcpy(&a2, &a_bits, sizeof(a2));
    std::memcpy(&b2, &b_bits, sizeof(b2));
    const __half2 res = __hfma2(h2, a2, b2);
    uint32_t out = 0;
    std::memcpy(&out, &res, sizeof(out));
    return out;
#else
    const uint16_t lo = detail::eval_biased_sum_host(biased_lo);
    const uint16_t hi = detail::eval_biased_sum_host(biased_hi);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#endif
}

// Composed pair evaluation: win_lo -> low fp16, win_hi -> high fp16.
BZ_TRELLIS_HD uint32_t codebook_eval_pair(uint32_t win_lo, uint32_t win_hi) {
    return codebook_decode_pair(codebook_biased_sum(win_lo), codebook_biased_sum(win_hi));
}

// Exact conversion of packed fp16x2 (low half -> out_lo, high half -> out_hi) to fp32.
BZ_TRELLIS_HD void unpack_fp16x2_to_fp32(uint32_t packed, float& out_lo, float& out_hi) {
#if defined(__CUDA_ARCH__)
    __half2 h2;
    std::memcpy(&h2, &packed, sizeof(h2));
    const float2 f2 = __half22float2(h2);
    out_lo = f2.x;
    out_hi = f2.y;
#else
    out_lo = detail::fp16_to_fp32_host(static_cast<uint16_t>(packed & 0xFFFFu));
    out_hi = detail::fp16_to_fp32_host(static_cast<uint16_t>(packed >> 16));
#endif
}

} // namespace trellis
} // namespace bz
