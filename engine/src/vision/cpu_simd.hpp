#pragma once
// Vector helpers shared by the CPU encoder's products and attention (AVX2 + FMA).
#include <immintrin.h>

namespace bfuzed::vision {
/// The fixed reduction of eight partial sums p0..p7 (lane order): ((p0 + p4) + (p2 + p6)) + ((p1 + p5) + (p3 + p7)).
inline float lane_tree8(__m256 a) {
    const __m128 s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));   // p0+p4, p1+p5, p2+p6, p3+p7
    const __m128 t = _mm_add_ps(s, _mm_movehl_ps(s, s));                                   // (p0+p4)+(p2+p6), (p1+p5)+(p3+p7)
    return _mm_cvtss_f32(_mm_add_ss(t, _mm_shuffle_ps(t, t, 1)));
}

/// bf16 round to nearest even of eight floats, kept as floats: add 0x7fff plus the lowest kept bit to the bit pattern, clear the low half.
inline __m256 round_bf16_ps(__m256 v) {
    const __m256i b = _mm256_castps_si256(v);
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(b, 16), _mm256_set1_epi32(1));
    const __m256i r = _mm256_add_epi32(b, _mm256_add_epi32(_mm256_set1_epi32(0x7fff), lsb));
    return _mm256_castsi256_ps(_mm256_and_si256(r, _mm256_set1_epi32((int) 0xffff0000u)));
}

}  // namespace bfuzed::vision
