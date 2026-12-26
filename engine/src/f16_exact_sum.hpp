#pragma once
// Order-independent EXACT probability sum, shared by the host sampler (sampler.hpp) and the GPU accept / sample kernels
// (runtime/accept_sample.*). Integer arithmetic only, so the host and the device compute the same bits whatever the order of
// the additions (a parallel / bucketed / thresholded GPU evaluation equals the sequential host loop).
//
// Definition: a probability p in [0, 1] (the unnormalised exp(l/T - l_max/T), p_max = 1) is quantised to the integer
//   q(p) = floor(p * 2^63)                       (exact: a shift of the 53-bit mantissa; p < 2^-63 contributes 0)
// A sum of probabilities is the integer sum of the q's (associative, commutative: no rounding at all). It is stored as two
// limb sums, so that 64-bit integer adds / atomics are enough and no carry has to be tracked:
//   value = (hi * 2^32 + lo) * 2^-63            hi = sum of (q >> 32), lo = sum of (q & 0xFFFFFFFF); up to 2^20 terms (the vocabulary has 248K).
// The double that the sampling logic compares with (top_p target, the draw r = u * sum) is the value rounded ONCE to nearest-even:
//   f16_fix_to_double(F16Fix).  It is monotone in the integer value, so "first index whose running sum reaches a target" is
//   the same index for any exact evaluation of the running sums.
// Size of the error versus the real-number sum: each term loses < 2^-63, so < 248320 * 2^-63 = 2.7e-14 in total, against
// p_max = 1 (the sequential FP64 sum it replaces rounds at every one of the 248K steps, so its error is larger and
// order-dependent).
#include "f16_math.hpp"

namespace bfuzed {
inline constexpr int kF16FixFrac = 63;

struct F16Fix {            // a trivial aggregate (usable in __shared__): zero it with `F16Fix x{};`
    uint64_t hi, lo;
};

// index of the highest set bit (v != 0), portable on host and device
F16_HD int f16_msb64(uint64_t v) {
    int r = 0;
    if (v >> 32) { v >>= 32; r += 32; }
    if (v >> 16) { v >>= 16; r += 16; }
    if (v >> 8) { v >>= 8; r += 8; }
    if (v >> 4) { v >>= 4; r += 4; }
    if (v >> 2) { v >>= 2; r += 2; }
    if (v >> 1) { r += 1; }
    return r;
}

// q(p) = floor(p * 2^63) for p in [0, 1]; 0 for negative / NaN / denormal, 2^63 for p >= 1
F16_HD uint64_t f16_fix_term(double p) {
    const uint64_t b = f16_dbits(p);
    if (b >> 63) return 0ull;
    const int e = static_cast<int>((b >> 52) & 0x7FFu);
    if (e == 0) return 0ull;
    if (e >= 1023) return (e == 2047 && (b << 12) != 0ull) ? 0ull : (1ull << 63);
    const uint64_t mant = (b & 0xFFFFFFFFFFFFFull) | (1ull << 52);   // p = mant * 2^(e - 1075)
    const int sh = e - 1012;                                          // q = mant * 2^sh (floored)
    if (sh >= 0) return mant << sh;
    return sh <= -64 ? 0ull : (mant >> (-sh));
}

F16_HD void f16_fix_add(F16Fix& a, uint64_t q) {
    a.hi += q >> 32;
    a.lo += q & 0xFFFFFFFFull;
}
F16_HD F16Fix f16_fix_plus(const F16Fix& a, const F16Fix& b) {
    F16Fix r;
    r.hi = a.hi + b.hi;
    r.lo = a.lo + b.lo;
    return r;
}

// the value rounded once (to nearest, ties to even) to a double
F16_HD double f16_fix_to_double(const F16Fix& f) {
    const uint64_t lo32 = f.lo & 0xFFFFFFFFull;
    const uint64_t hi = f.hi + (f.lo >> 32);                // V = hi * 2^32 + lo32 (hi < 2^50)
    if (hi < (1ull << 21)) {                                // V < 2^53: exact
        const uint64_t v = (hi << 32) | lo32;
        return f16_dmul(static_cast<double>(v), f16_double_from_bits(static_cast<uint64_t>(1023 - kF16FixFrac) << 52));
    }
    const int sh = f16_msb64(hi) - 20;                      // 1..29: drop `sh` low bits, keep 53
    uint64_t mant = (hi << (32 - sh)) | (lo32 >> sh);
    const uint64_t rem = lo32 & ((1ull << sh) - 1ull), half = 1ull << (sh - 1);
    if (rem > half || (rem == half && (mant & 1ull))) ++mant;
    return f16_dmul(static_cast<double>(mant), f16_double_from_bits(static_cast<uint64_t>(1023 + sh - kF16FixFrac) << 52));
}

}  // namespace bfuzed
