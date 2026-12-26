#pragma once
// Exact scalar math shared by the host sampler (sampler.hpp) and the GPU accept / sample kernels (runtime/accept_sample.*).
// Single IEEE operations only (no contraction, no fast-math effects), so the host and the device compute the same bits.
// f16_exp is e^x from IEEE double operations only: std::exp (UCRT) and CUDA exp differ in the last ulp on some inputs.
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#else
#include <cmath>
#endif

#if defined(__CUDACC__)
#define F16_HD __host__ __device__ __forceinline__
#else
#define F16_HD inline
#endif

namespace bfuzed {
// ---------------------------------------------------------------------------------------------------------------------
// exact scalar primitives
// ---------------------------------------------------------------------------------------------------------------------
F16_HD uint32_t f16_bits(float f) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(f);
#else
    uint32_t u; std::memcpy(&u, &f, 4); return u;
#endif
}
F16_HD float f16_float(uint32_t u) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float f; std::memcpy(&f, &u, 4); return f;
#endif
}
F16_HD double f16_double_from_bits(uint64_t u) {
#if defined(__CUDA_ARCH__)
    return __longlong_as_double(static_cast<long long>(u));
#else
    double d; std::memcpy(&d, &u, 8); return d;
#endif
}
F16_HD uint64_t f16_dbits(double d) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint64_t>(__double_as_longlong(d));
#else
    uint64_t u; std::memcpy(&u, &d, 8); return u;
#endif
}
F16_HD float f16_fmul(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}
F16_HD float f16_fadd(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}
F16_HD float f16_fsub(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
}
F16_HD float f16_fdiv(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}
F16_HD double f16_dadd(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
}
F16_HD double f16_dmul(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}
F16_HD double f16_dfma(double a, double b, double c) {
#if defined(__CUDA_ARCH__)
    return __fma_rn(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

F16_HD double f16_ddiv(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __ddiv_rn(a, b);
#else
    return a / b;
#endif
}
F16_HD double f16_dabs(double a) { return f16_double_from_bits(f16_dbits(a) & 0x7FFFFFFFFFFFFFFFull); }

// e^x in double, IEEE basic operations only (identical bits on host and device). Cody-Waite reduction x = k ln2 + r,
// |r| <= ln2/2, degree-13 Taylor with the reduction error carried as a correction term. Error < 1 ulp.
F16_HD double f16_exp(double x) {
    if (x != x) return x;
    if (x > 709.782712893383973) return f16_double_from_bits(0x7FF0000000000000ull);
    if (x < -745.133219101941108) return 0.0;
    const double t = f16_dadd(f16_dmul(x, 1.44269504088896338700e+00), 0.5);
    int k = static_cast<int>(t);
    if (static_cast<double>(k) > t) --k;                                  // floor
    const double kd = static_cast<double>(k);
    const double hi = f16_dfma(-kd, 6.93147180369123816490e-01, x);       // exact (ln2_hi has 21 trailing zero bits)
    const double r = f16_dfma(-kd, 1.90821492927058770002e-10, hi);
    const double c = f16_dfma(-kd, 1.90821492927058770002e-10, f16_dadd(hi, -r));
    double p = 1.6059043836821614599e-10;                                 // 1/13!
    p = f16_dfma(p, r, 2.0876756987868098979e-09);
    p = f16_dfma(p, r, 2.5052108385441718775e-08);
    p = f16_dfma(p, r, 2.7557319223985890653e-07);
    p = f16_dfma(p, r, 2.7557319223985892511e-06);
    p = f16_dfma(p, r, 2.4801587301587301566e-05);
    p = f16_dfma(p, r, 1.9841269841269841253e-04);
    p = f16_dfma(p, r, 1.3888888888888889419e-03);
    p = f16_dfma(p, r, 8.3333333333333332177e-03);
    p = f16_dfma(p, r, 4.1666666666666664354e-02);
    p = f16_dfma(p, r, 1.6666666666666665741e-01);
    p = f16_dfma(p, r, 0.5);
    const double tail = f16_dfma(f16_dmul(r, r), p, c);
    double y = f16_dadd(1.0, f16_dadd(r, tail));
    if (k > 1023) { y = f16_dmul(y, 2.0); --k; }
    if (k < -1021) {
        y = f16_dmul(y, f16_double_from_bits(static_cast<uint64_t>(1023 + k + 1000) << 52));
        return f16_dmul(y, f16_double_from_bits(static_cast<uint64_t>(1023 - 1000) << 52));
    }
    return f16_dmul(y, f16_double_from_bits(static_cast<uint64_t>(1023 + k) << 52));
}

// ln(x) in double, IEEE basic operations only (identical bits on host and device): x = m 2^e with m in [sqrt(1/2), sqrt(2)),
// ln m = 2 atanh(s), s = (m - 1) / (m + 1), |s| <= 0.1716, the series to s^25 (error < 1 ulp of the result).
F16_HD double f16_log(double x) {
    if (x != x || x < 0.0) return f16_double_from_bits(0x7FF8000000000000ull);
    if (x == 0.0) return f16_double_from_bits(0xFFF0000000000000ull);
    if (x == f16_double_from_bits(0x7FF0000000000000ull)) return x;
    int e = 0;
    uint64_t b = f16_dbits(x);
    if (((b >> 52) & 0x7FFu) == 0u) { b = f16_dbits(f16_dmul(x, 18014398509481984.0)); e = -54; }   // denormal: scale by 2^54
    e += static_cast<int>((b >> 52) & 0x7FFu) - 1023;
    double m = f16_double_from_bits((b & 0xFFFFFFFFFFFFFull) | (1023ull << 52));
    if (m > 1.4142135623730951) { m = f16_dmul(m, 0.5); ++e; }
    const double s = f16_ddiv(f16_dadd(m, -1.0), f16_dadd(m, 1.0));
    const double z = f16_dmul(s, s);
    double p = 1.0 / 25.0;
    for (int k = 11; k >= 0; --k) p = f16_dfma(p, z, 1.0 / static_cast<double>(2 * k + 1));
    const double r = f16_dmul(f16_dmul(2.0, s), p);
    const double ed = static_cast<double>(e);
    return f16_dadd(f16_dmul(ed, 6.93147180369123816490e-01), f16_dfma(ed, 1.90821492927058770002e-10, r));
}

// u in [0, 1) from the top 53 bits of a 64-bit draw (the uniform_real_distribution<double> of one mt19937_64 value).
F16_HD double f16_uniform01(uint64_t x) { return f16_dmul(static_cast<double>(x >> 11), 1.1102230246251565404e-16); }   // 2^-53

// x^y for x >= 0 (0 for x <= 0 unless y == 0), as exp(y ln x) from the two functions above.
F16_HD double f16_pow(double x, double y) {
    if (y == 0.0) return 1.0;
    if (!(x > 0.0)) return 0.0;
    return f16_exp(f16_dmul(y, f16_log(x)));
}

}  // namespace bfuzed
