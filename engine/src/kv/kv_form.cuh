#pragma once
// The forms of the KV cache on the card (kv/kv_form.hpp): eight values at a time, as the 16-bit words the Tensor Cores take. Loading and opening are apart, so that a kernel can load the next
// tile while it computes this one. A form is a value here, not a template argument: with a constant the compiler keeps one branch, with an argument of the kernel one kernel reads every pair.
#include "kv/kv_form.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace bfuzed {
// The two that load take one unit, or N at once and the same place `at` in each, `offset` bytes behind base[n]. For N the form is asked once: a kernel that is told it at run time would else branch
// for every unit again. there[n] = false: nothing is loaded, and the zeros in its place are zeros in every form.
template <int N, class Load>
__device__ __forceinline__ void kv_each(const uint8_t* const (&base)[N], int byte, const bool (&there)[N], uint4 (&w)[N], const Load& load) {
#pragma unroll
    for (int n = 0; n < N; ++n)
        if (there[n]) load(base[n] + byte, w[n]);
}
// The stored bytes of the values at .. at + 7 of a unit (at: a multiple of 8). Words: x .. w. Fp8 and 8 bits: x, y. 4 bits: x. Bfuzed16: x, y the signs and mantissas, z the codes.
template <int N>
__device__ __forceinline__ void kv_fetch8(KvForm f, const uint8_t* const (&base)[N], int offset, const bool (&there)[N], int at, uint4 (&w)[N]) {
    const int in = at & 127, half = offset + (at >> 7) * kv_half_bytes(f);
#pragma unroll
    for (int n = 0; n < N; ++n) w[n] = make_uint4(0u, 0u, 0u, 0u);
    if (f <= KvForm::Fp16) kv_each(base, half + 2 * in, there, w, [](const uint8_t* p, uint4& x) { x = *reinterpret_cast<const uint4*>(p); });
    else if (kv_nibbles(f)) kv_each(base, half + in / 2, there, w, [](const uint8_t* p, uint4& x) { x.x = *reinterpret_cast<const uint32_t*>(p); });
    else {
        kv_each(base, half + in, there, w, [](const uint8_t* p, uint4& x) { const uint2 b = *reinterpret_cast<const uint2*>(p); x.x = b.x, x.y = b.y; });
        if (f == KvForm::Bfuzed16) kv_each(base, half + 128 + in / 2, there, w, [](const uint8_t* p, uint4& x) { x.z = *reinterpret_cast<const uint32_t*>(p); });
    }
}
// What opens these values beside their own bytes: the scale they share, as it is stored, in x; of Bfuzed16 the whole side; nothing for the other forms
template <int N>
__device__ __forceinline__ void kv_side_at(KvForm f, const uint8_t* const (&base)[N], int offset, const bool (&there)[N], int at, uint4 (&s)[N]) {
#pragma unroll
    for (int n = 0; n < N; ++n) s[n] = make_uint4(0u, 0u, 0u, 0u);
    if (kv_group_bits(f)) kv_each(base, offset + 2 * (at >> kv_group_bits(f)), there, s, [](const uint8_t* p, uint4& x) { x.x = *reinterpret_cast<const uint16_t*>(p); });
    else if (f == KvForm::Bfuzed16) kv_each(base, offset, there, s, [](const uint8_t* p, uint4& x) { x = *reinterpret_cast<const uint4*>(p); });
    else if (kv_nibbles(f)) kv_each(base, offset + (at >> kv_nibble_bits(f)), there, s, [](const uint8_t* p, uint4& x) { x.x = *p; });
}
__device__ __forceinline__ uint4 kv_fetch8(KvForm f, const uint8_t* unit, int at) {
    const uint8_t* const units[1] = {unit};
    const bool there[1] = {true};
    uint4 w[1];
    kv_fetch8(f, units, 0, there, at, w);
    return w[0];
}
__device__ __forceinline__ uint4 kv_side_at(KvForm f, const uint8_t* side, int at) {
    const uint8_t* const sides[1] = {side};
    const bool there[1] = {true};
    uint4 s[1];
    kv_side_at(f, sides, 0, there, at, s);
    return s[0];
}
// For kernels that load a side in pieces of 16 bytes: the ones on a multiple of 16 in which p lies, and where in them, in halves, the scale of value `at` stands (the forms of 8 bits; from: where the
// side begins, 0 but for sides of less than 16 bytes)
__device__ __forceinline__ uint4 kv_sixteen(const uint8_t* p) { return *reinterpret_cast<const uint4*>(reinterpret_cast<uintptr_t>(p) & ~static_cast<uintptr_t>(15)); }
__device__ __forceinline__ uint32_t kv_side_word(const uint4& s, int i) { return i & 2 ? (i & 1 ? s.w : s.z) : (i & 1 ? s.y : s.x); }      // selects: a run-time index into (&s.x)[] goes through the stack
__device__ __forceinline__ uint32_t kv_side_half(const uint4& s, int i) { return kv_side_word(s, i >> 1) >> (16 * (i & 1)) & 0xFFFFu; }
__device__ __forceinline__ float kv_half_float(uint32_t h) {
    const uint16_t u = static_cast<uint16_t>(h);
    return __half2float(*reinterpret_cast<const __half*>(&u));
}

// Two values as two words in one register, the first in the low half
struct KvBf16Words {
    static __device__ __forceinline__ uint32_t pack(float a, float b) {
        const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&h);
    }
    static __device__ __forceinline__ uint32_t bf16(uint32_t w) { return w; }
    static __device__ __forceinline__ uint32_t fp16(uint32_t w) { return pack(kv_half_float(w), kv_half_float(w >> 16)); }
};
__device__ __forceinline__ float kv_e4m3(uint32_t b) { return __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3))); }
__device__ __forceinline__ float kv_e2m1(uint32_t n) {        // magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6; bit 3 the sign
    const uint32_t c = n & 7u, e = c >> 1, m = c & 1u;
    return __uint_as_float((e ? (126u + e) << 23 | m << 22 : m ? 0x3F000000u : 0u) | (n & 8u) << 28);
}
__device__ __forceinline__ float kv_int4(uint32_t n) { return static_cast<float>(static_cast<int32_t>(n << 28) >> 28); }

// The values at .. at + 7 of a unit from what kv_fetch8 and kv_side_at gave, as words of kind W. Exact but for the forms of 8 bits, whose product with the scale is rounded once,
// and for a change between BF16 and FP16 words (a BF16 number within FP16's normal range stays what it is). The forms of 8 bits are
// asked for first, then Bfuzed16: the ones in use.
template <class W>
__device__ __forceinline__ uint4 kv_open8(KvForm f, const uint4& w, const uint4& side, int at) {
    uint32_t o[4];
    const auto values = [&](const auto& value) {              // value(k): the value at + k
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = W::pack(value(2 * i), value(2 * i + 1));
    };
    const auto byte = [&](int k) { return (k < 4 ? w.x : w.y) >> (8 * (k & 3)) & 255u; };
    const auto nibble = [&](int k) { return w.x >> (4 * k) & 15u; };
    if (kv_group_bits(f)) {
        const float s = kv_half_float(side.x);
        values([&](int k) { return static_cast<float>(static_cast<int8_t>(byte(k))) * s; });
    } else if (f == KvForm::Bfuzed16) {
        const uint32_t top = side.x >> (at >> 7 << 3) & 255u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t two = (i < 2 ? w.x : w.y) >> (16 * (i & 1)), b = (two & 0xFFu) | (two & 0xFF00u) << 8, n = w.z >> (8 * i);
            o[i] = (b & 0x00800080u) << 8 | (top * 0x00010001u - ((n & 15u) | (n & 0xF0u) << 12)) << 7 | (b & 0x007F007Fu);
        }
        const uint32_t pairs = w.z & w.z >> 1;
        if (pairs & pairs >> 2 & 0x11111111u) {               // a code of 15 among the eight: its word has the exponent top - 15, the true one is less and stands in the list
#pragma unroll 1
            for (int n = 1; n <= kKvListed; ++n) {
                const uint32_t x = kv_side_half(side, n), less = (top - 15u - (x >> 8)) << (7 + 16 * (x & 1u));
                if (x == 0xFFFFu || (x & 0xF8u) != static_cast<uint32_t>(at)) continue;
#pragma unroll
                for (int i = 0; i < 4; ++i) o[i] -= (x >> 1 & 3u) == static_cast<uint32_t>(i) ? less : 0u;
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = W::bf16(o[i]);
    } else if (f <= KvForm::Fp16) {
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = f == KvForm::Bf16 ? W::bf16(kv_side_word(w, i)) : W::fp16(kv_side_word(w, i));
    } else if (f == KvForm::Fp8) {
        values([&](int k) { return kv_e4m3(byte(k)); });
    } else {
        const float s = kv_e4m3(side.x);
        if (f == KvForm::Nvfp4) values([&](int k) { return kv_e2m1(nibble(k)) * s; });
        else values([&](int k) { return kv_int4(nibble(k)) * s; });
    }
    return make_uint4(o[0], o[1], o[2], o[3]);
}

// A Bfuzed16 unit with more than seven values 15 or more exponents below the largest of their half (kv/kv_form.hpp), for all writers. They lay its exponents where the signs and mantissas will stand; one
// thread looks at all of them, as often as it needs to, and writes the side; then everybody finds the code of a value there. Slow, but for one unit of a few million.
// Returns how many values find no room.
__device__ __forceinline__ uint32_t kv_crowded_side(const uint8_t* unit, uint8_t* side) {
    const auto exponent = [&](int i) -> uint32_t { return unit[i + (i >> 7) * (kv_half_bytes(KvForm::Bfuzed16) - 128)]; };
    uint32_t largest = 0, tops = 0;                           // of the first half in the low byte, of the second one above it
    int without = 0;                                          // a code
#pragma unroll 1
    for (int first = 0; first < 256; first += 128) {
        uint32_t t = 0, best = 0;
#pragma unroll 1
        for (int i = first; i < first + 128; ++i) t = max(t, exponent(i));
        largest |= t << (first >> 4);
        int fewest = 129;
#pragma unroll 1
        for (int above = 0; above <= kKvListed && (t >= 15u || fewest > 128);) {                                     // from one exponent that the half has to the next lower one
            uint32_t next = 0;
            int below = 0;
            above = 0;
#pragma unroll 1
            for (int i = first; i < first + 128; ++i) {
                const uint32_t e = exponent(i);
                above += e > t, below += e + 15u <= t;
                if (e < t) next = max(next, e);
            }
            if (above + below < fewest) fewest = above + below, best = t;
            t = next;
        }
        tops |= best << (first >> 4), without += fewest;
    }
    if (without > kKvListed || exponent(255) == 255u) tops = largest;
    uint16_t* const list = reinterpret_cast<uint16_t*>(side) + 1;
    int n = 0;
#pragma unroll 1
    for (int i = 0; i < 256; ++i)
        if (const uint32_t e = exponent(i); (tops >> (i >> 7 << 3) & 255u) - e >= 15u) {                             // or above the top
            if (n < kKvListed) list[n] = static_cast<uint16_t>(i | e << 8);
            ++n;
        }
#pragma unroll 1
    for (int i = n; i < kKvListed; ++i) list[i] = 0xFFFFu;
    list[-1] = static_cast<uint16_t>(tops);
    return static_cast<uint32_t>(max(n - kKvListed, 0));
}
// The code of value d with exponent e in such a unit; 16: it found no room
__device__ __forceinline__ uint32_t kv_crowded_code(const uint8_t* side, int d, uint32_t e) {
    const uint32_t c = side[d >> 7] - e;
    if (c < 15u) return c;
#pragma unroll 1
    for (int n = 1; n <= kKvListed; ++n)
        if (reinterpret_cast<const uint16_t*>(side)[n] == (static_cast<uint32_t>(d) | e << 8)) return 15u;
    return 16u;
}

}  // namespace bfuzed
