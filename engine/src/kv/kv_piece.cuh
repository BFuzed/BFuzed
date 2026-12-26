#pragma once
// A piece of a unit of the KV cache (kv/kv_form.hpp): 32 values in a row, what one thread carries from the cache into the FP16 words that the Tensor Cores read. As it is stored a piece takes at
// most four slots of 16 bytes and two scales; where they wait between the cache and the opening (shared memory, registers) is up to the kernel.
// kv_open_piece gives the words of kv_open8<KvFp16Words> (kv/kv_form.cuh), bit for bit, in a third of its instructions: eight values share one or two registers until they are words, and the
// scale comes in with an FP16 product. That rounds once, and so does the FP32 product with the change to FP16 behind it, which is exact until then (8 bits times 11).
#include "kv/kv_form.cuh"

namespace bfuzed {
inline constexpr int kKvPiece = 32, kKvSlots = 4;

// Where slot n of piece p (0 .. 3) of half h lies in its unit; -1: the form does not use it. Words fill all four slots. The others: 0, 1 the values (4 bits: 0), 2 the codes of Bfuzed16, 3 its side
// (2 half: behind the halves, unless the cache has the sides elsewhere)
__device__ __forceinline__ int kv_slot_at(KvForm f, int h, int p, int n) {
    const int half = kv_half_bytes(f);
    if (f <= KvForm::Fp16) return h * half + p * 64 + n * 16;
    if (n >= 2) return f != KvForm::Bfuzed16 ? -1 : n == 3 ? 2 * half : h * half + 128 + p * 16;
    if (kv_nibbles(f)) return n ? -1 : h * half + p * 16;
    return h * half + p * 32 + n * 16;
}
// The forms with scales: where those of a piece's first and of its second 16 values stand, in bytes from the start of the unit's side, and one as it is stored: FP16 at 8 bits, E4M3 at 4. first: the
// place of the piece's first value in the unit. A scale for 32 values or more is found twice: that costs less than to ask.
struct KvScales { int a = 0, b = 0; };
__device__ __forceinline__ bool kv_scaled(KvForm f) { return (kv_group_bits(f) | kv_nibble_bits(f)) != 0; }
__device__ __forceinline__ KvScales kv_scales_at(KvForm f, int first) {
    const int eight = kv_group_bits(f), bits = eight | kv_nibble_bits(f), log = eight ? 1 : 0;
    return {(first >> bits) << log, ((first + 16) >> bits) << log};
}
__device__ __forceinline__ uint32_t kv_scale_bits(KvForm f, const uint8_t* at) { return kv_group_bits(f) ? *reinterpret_cast<const uint16_t*>(at) : *at; }

// parts of a slot; registers have no index, so a place that is not a constant is a choice
__device__ __forceinline__ uint32_t kv_part(const uint4& w, int i) { return i < 2 ? (i ? w.y : w.x) : (i == 3 ? w.w : w.z); }
__device__ __forceinline__ uint32_t kv_part_byte(const uint4& w, int i) { return kv_part(w, i >> 2) >> (8 * (i & 3)) & 255u; }
__device__ __forceinline__ uint32_t kv_part_half(const uint4& w, int i) { return kv_part(w, i >> 1) >> (16 * (i & 1)) & 0xFFFFu; }
// two FP16 words times a scale that stands in both halves of s
__device__ __forceinline__ uint32_t kv_times(uint32_t two, uint32_t s) {
    const __half2 o = __hmul2(*reinterpret_cast<const __half2*>(&two), *reinterpret_cast<const __half2*>(&s));
    return *reinterpret_cast<const uint32_t*>(&o);
}
__device__ __forceinline__ uint32_t kv_e4m3_pair(uint32_t two) {        // the two E4M3 numbers in bits 0 .. 15 as FP16 words
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(two), __NV_E4M3);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// The piece whose first value has place `first` in its unit, from its slots (kv_slot_at) and its scales as they are stored (kv_scale_bits). at(d), d = 0, 8, 16, 24: where the words of its values
// d .. d + 7 go. Words pass as they are. A window asks for the form in every tile: Bfuzed16 and 8 bits come first, and every form has one way without a further question.
template <class At>
__device__ __forceinline__ void kv_open_piece(KvForm f, const uint4 (&w)[kKvSlots], int first, uint32_t scale0, uint32_t scale1, const At& at) {
    const auto put = [&](int g, uint32_t a, uint32_t b, uint32_t c, uint32_t d) { *reinterpret_cast<uint4*>(at(8 * g)) = make_uint4(a, b, c, d); };
    // whole numbers times a scale, eight values: x, y have c + 128 of the values 0 .. 3 and 4 .. 7. Such a byte under 0x64 is the FP16 number 1024 + 128 + c
    const auto whole = [&](int g, uint32_t x, uint32_t y, uint32_t s) {
        const auto two = [&](uint32_t u, uint32_t pick) {
            const uint32_t h = __byte_perm(u, 0x64646464u, pick), bias = 0x64806480u;
            const __half2 c = __hsub2(*reinterpret_cast<const __half2*>(&h), *reinterpret_cast<const __half2*>(&bias));
            return kv_times(*reinterpret_cast<const uint32_t*>(&c), s);
        };
        put(g, two(x, 0x5140u), two(x, 0x7362u), two(y, 0x5140u), two(y, 0x7362u));
    };
    if (f == KvForm::Bfuzed16) {                              // a value is +-1.m 2^-c, a normal FP16 number for the codes c = 0 .. 14, times 2^(top - 127)
        const uint32_t top = w[3].x >> (8 * (first >> 7)) & 255u;
        const __half scale = __float2half_rn(__uint_as_float(top << 23));
        const uint32_t s = *reinterpret_cast<const uint16_t*>(&scale) * 0x00010001u;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t c = kv_part(w[2], g), even = ~(c << 2) & 0x3C3C3C3Cu, odd = ~(c >> 2) & 0x3C3C3C3Cu;       // exponents 15 - c, where they stand in the high byte of a word
            uint32_t o[4];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t b = kv_part(w[g >> 1], 2 * (g & 1) + i);
                const uint32_t high = (b & 0x80808080u) | (b >> 5 & 0x03030303u) | __byte_perm(even, odd, i ? 0x7362u : 0x5140u), low = b << 3 & 0xF8F8F8F8u;
                o[2 * i] = kv_times(__byte_perm(low, high, 0x5140u), s);
                o[2 * i + 1] = kv_times(__byte_perm(low, high, 0x7362u), s);
            }
            put(g, o[0], o[1], o[2], o[3]);
        }
        const auto exact = [&](int d, uint32_t e) {           // value d with the exponent e
            const uint32_t b = kv_part_byte(d < 16 ? w[0] : w[1], d & 15);
            reinterpret_cast<__half*>(at(d & ~7))[d & 7] = __float2half_rn(__uint_as_float((b & 128u) << 24 | e << 23 | (b & 127u) << 16));
        };
        if (top == 102u)                                      // 2^-25 is no FP16 number, but the largest values of such a half round to 2^-24
#pragma unroll 1
            for (int d = 0; d < kKvPiece; ++d) exact(d, top - (kv_part(w[2], d >> 3) >> (4 * (d & 7)) & 15u));
#pragma unroll 1
        for (int i = 1; i <= kKvListed; ++i) {                // the listed values, over what stands there now; nine units of ten have none
            const uint32_t x = kv_part_half(w[3], i);
            if (x == 0xFFFFu) break;
            const int d = static_cast<int>(x & 255u) - first;
            if (d >= 0 && d < kKvPiece) exact(d, x >> 8);
        }
    } else if (kv_group_bits(f)) {                            // 8 bits
#pragma unroll
        for (int g = 0; g < 4; ++g)
            whole(g, kv_part(w[g >> 1], 2 * (g & 1)) ^ 0x80808080u, kv_part(w[g >> 1], 2 * (g & 1) + 1) ^ 0x80808080u, (g < 2 ? scale0 : scale1) * 0x00010001u);
    } else if (f == KvForm::Nvfp4) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t n = kv_part(w[0], g), s = kv_e4m3_pair((g < 2 ? scale0 : scale1) * 0x0101u);
            uint32_t o[2];                                    // the high bytes of four words: 0, .5, 1, 1.5, 2, 3, 4, 6 with their signs; the low bytes are zero
#pragma unroll
            for (int i = 0; i < 2; ++i)
                o[i] = __byte_perm(0x3E3C3800u, 0x46444240u, (i ? n >> 16 : n) & 0x7777u) | (__byte_perm(n << 4, n, i ? 0xFBEAu : 0xD9C8u) & 0x80808080u);
            put(g, kv_times(__byte_perm(o[0], 0u, 0x1404u), s), kv_times(__byte_perm(o[0], 0u, 0x3424u), s), kv_times(__byte_perm(o[1], 0u, 0x1404u), s), kv_times(__byte_perm(o[1], 0u, 0x3424u), s));
        }
    } else if (kv_nibbles(f)) {                               // Int4: in each half of a byte c + 8, then a byte each
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t n = kv_part(w[0], g) ^ 0x88888888u, even = (n & 0x0F0F0F0Fu) + 0x78787878u, odd = (n >> 4 & 0x0F0F0F0Fu) + 0x78787878u;
            whole(g, __byte_perm(even, odd, 0x5140u), __byte_perm(even, odd, 0x7362u), kv_e4m3_pair((g < 2 ? scale0 : scale1) * 0x0101u));
        }
    } else if (f == KvForm::Fp8) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t x = kv_part(w[g >> 1], 2 * (g & 1)), y = kv_part(w[g >> 1], 2 * (g & 1) + 1);
            put(g, kv_e4m3_pair(x & 0xFFFFu), kv_e4m3_pair(x >> 16), kv_e4m3_pair(y & 0xFFFFu), kv_e4m3_pair(y >> 16));
        }
    } else
#pragma unroll
        for (int g = 0; g < 4; ++g) *reinterpret_cast<uint4*>(at(8 * g)) = w[g];
}
// The same from a unit in memory, its halves from `unit` on, its side at `side`
template <class At>
__device__ __forceinline__ void kv_open_cell(KvForm f, const uint8_t* unit, const uint8_t* side, int first, const At& at) {
    uint4 w[kKvSlots];
#pragma unroll
    for (int n = 0; n < kKvSlots; ++n)
        if (const int slot = kv_slot_at(f, first >> 7, first / kKvPiece % 4, n); slot >= 0) w[n] = *reinterpret_cast<const uint4*>(n == 3 && f == KvForm::Bfuzed16 ? side : unit + slot);
    const KvScales scales = kv_scales_at(f, first);
    const bool scaled = kv_scaled(f);
    kv_open_piece(f, w, first, scaled ? kv_scale_bits(f, side + scales.a) : 0u, scaled ? kv_scale_bits(f, side + scales.b) : 0u, at);
}

}  // namespace bfuzed
