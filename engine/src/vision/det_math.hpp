#pragma once
// The arithmetic of the CPU encoder, and of the GPU encoder's elementwise kernels: only +, -, *, /, sqrt and fused multiply-add
// (exact by definition on both sides), with the functions below written from those (no libm or device-intrinsic transcendental, whose
// last bits differ between a CPU runtime and CUDA). The sources that use them are compiled without floating-point contraction and
// without fast-math. The GPU's products and attention run on tensor cores (cuBLAS, a fused attention kernel), so the CPU and GPU rows
// agree to rounding (cosine above 0.9998), not bit for bit.
//
// The CPU encoder's dot products (every matrix product) follow one order: 8 partial sums, partial l taking the products at k = l (mod 8) in
// ascending k, each by one fused multiply-add from 0, then the tree ((p0 + p4) + (p2 + p6)) + ((p1 + p5) + (p3 + p7)). K is a
// multiple of 8 for every product of the encoder.
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define FV_HD __host__ __device__ __forceinline__
#else
#define FV_HD inline
#endif
#include <immintrin.h>

namespace bfuzed::vision {
FV_HD float fv_fma(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
    return fmaf(a, b, c);
#else
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)));
#endif
}

FV_HD uint32_t fv_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}
FV_HD float fv_from_bits(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/// float -> bf16 bits, round to nearest even (finite inputs).
FV_HD uint16_t fv_bf16_bits(float f) {
    const uint32_t u = fv_bits(f);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
FV_HD float fv_bf16_to_f32(uint16_t b) { return fv_from_bits((uint32_t) b << 16); }
FV_HD float fv_round_bf16(float f) { return fv_bf16_to_f32(fv_bf16_bits(f)); }

/// exp(x) for x <= 0 (the arguments of the softmax, and of the activation functions' tails): 0 below -87, else 2^k * p(r) with
/// x = k ln2 + r, |r| <= ln2 / 2 and a degree-6 polynomial in r (relative error < 2e-7).
FV_HD float fv_exp(float x) {
    if (!(x > -87.0f)) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    const float kf = (float) (int) (x * 1.44269504088896341f + (x >= 0.0f ? 0.5f : -0.5f));
    // r = x - k ln2 with ln2 split in two floats
    float r = fv_fma(-kf, 0.693145751953125f, x);
    r = fv_fma(-kf, 1.428606765330187e-06f, r);
    float p = 1.0f / 720.0f;
    p = fv_fma(p, r, 1.0f / 120.0f);
    p = fv_fma(p, r, 1.0f / 24.0f);
    p = fv_fma(p, r, 1.0f / 6.0f);
    p = fv_fma(p, r, 0.5f);
    p = fv_fma(p, r, 1.0f);
    p = fv_fma(p, r, 1.0f);
    const int k = (int) kf;
    return p * fv_from_bits((uint32_t) (k + 127) << 23);
}

/// tanh(u) = 1 - 2 / (exp(2u) + 1), for u in [-9, 9] (saturated outside: the error is below 1e-7 there).
FV_HD float fv_tanh(float u) {
    if (u > 9.0f) u = 9.0f;
    if (u < -9.0f) u = -9.0f;
    if (u >= 0.0f) {
        const float e = fv_exp(-2.0f * u);   // exp(-2u) <= 1
        return (1.0f - e) / (1.0f + e);
    }
    const float e = fv_exp(2.0f * u);
    return (e - 1.0f) / (e + 1.0f);
}

/// gelu with the tanh form (PyTorch's gelu_pytorch_tanh).
FV_HD float fv_gelu_tanh(float x) {
    const float u = 0.79788456080286535587989211986876f * (x * (1.0f + (0.044715f * x) * x));
    return (0.5f * x) * (1.0f + fv_tanh(u));
}

/// erf(x) by Abramowitz and Stegun 7.1.26 refined to float accuracy: erf(x) = 1 - t (a1 + t (a2 + ...)) exp(-x^2), t = 1 / (1 + p |x|).
FV_HD float fv_erf(float x) {
    const float ax = x < 0.0f ? -x : x;
    if (ax > 4.0f) return x < 0.0f ? -1.0f : 1.0f;
    const float t = 1.0f / fv_fma(0.3275911f, ax, 1.0f);
    float poly = 1.061405429f;
    poly = fv_fma(poly, t, -1.453152027f);
    poly = fv_fma(poly, t, 1.421413741f);
    poly = fv_fma(poly, t, -0.284496736f);
    poly = fv_fma(poly, t, 0.254829592f);
    const float y = 1.0f - (poly * t) * fv_exp(-(ax * ax));
    return x < 0.0f ? -y : y;
}

/// gelu with the exact (erf) form (nn.GELU()).
FV_HD float fv_gelu_erf(float x) { return (0.5f * x) * (1.0f + fv_erf(x * 0.70710678118654752440f)); }

// ---- the tower's elementwise pieces, written once for both encoders --------------------------------------------------------

/// Source taps along one axis of the 48-entry position table (bilinear, align-corners): the table rows i0, i1 and the weight d of i1.
FV_HD void fv_axis_taps(int out_n, int i, int& i0, int& i1, float& d) {
    constexpr int S = 48;
    float sf = (float) out_n / (float) S;
    if (out_n > 1) sf = (float) (out_n - 1) / (float) (S - 1);
    const float v = (float) i / sf;
    int a = (int) floorf(v), b = a + 1;
    a = a < 0 ? 0 : a > S - 1 ? S - 1 : a;
    b = b < 0 ? 0 : b > S - 1 ? S - 1 : b;
    const float dd = v - (float) a;
    d = dd < 0.0f ? 0.0f : dd > 1.0f ? 1.0f : dd;
    i0 = a;
    i1 = b;
}

/// The patch row and column of merge-order row t on a grid gx patches wide.
FV_HD void fv_patch_pos(int t, int gx, int& py, int& px) {
    const int g = t >> 2, r = t & 3, per = gx >> 1;
    py = (g / per) * 2 + (r >> 1);
    px = (g % per) * 2 + (r & 1);
}

/// The bilinear mix of the four table values around a patch.
FV_HD float fv_pos_mix(float a, float b, float c, float d, float dx, float dy) {
    const float ux = 1.0f - dx, uy = 1.0f - dy;
    const float t0 = (a * ux) * uy, t1 = (b * dx) * uy, t2 = (c * ux) * dy, t3 = (d * dx) * dy;
    return ((t0 + t1) + t2) + t3;
}

}  // namespace bfuzed::vision
