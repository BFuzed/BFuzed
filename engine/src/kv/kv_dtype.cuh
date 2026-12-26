#pragma once
// QSA KV-cache element type helpers. The cache holds 16-bit words that are either BF16 (model dtype, default) or
// FP16. Kernels are templated on BF; the host launcher picks the instantiation from KvView::dtype.
// The caches of one form for both sides (BF16, FP16, FP8, NVFP4) have kernels of their own; the end of this file serves every pair.
#include "kv/kv_dtype.hpp"   // KvDtype, kv_row_bytes_of, kv_smem_is_bf16, kv_layer_bytes
#include "kv/kv_form.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace bfuzed {
template <bool BF>
__device__ __forceinline__ float kv_to_f32(uint16_t u) {
    if (BF) return __uint_as_float(static_cast<uint32_t>(u) << 16);
    __half h;
    memcpy(&h, &u, 2);
    return __half2float(h);
}

// Round-to-nearest-even, applied exactly once when K/V enter the cache.
template <bool BF>
__device__ __forceinline__ uint16_t f32_to_kv(float f) {
    if (BF) {
        uint32_t u = __float_as_uint(f);
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);  // NaN stays NaN
        u += 0x7FFFu + ((u >> 16) & 1u);
        return static_cast<uint16_t>(u >> 16);
    }
    __half h = __float2half_rn(f);
    uint16_t r;
    memcpy(&r, &h, 2);
    return r;
}

template <bool BF>
__device__ __forceinline__ void kv_unpack8(const uint4& u, float (&f)[8]) {
    if (BF) {
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[2 * i] = __uint_as_float(w[i] << 16);
            f[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
        }
    } else {
        const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 t = __half22float2(h[i]);
            f[2 * i] = t.x;
            f[2 * i + 1] = t.y;
        }
    }
}

// ---------------- FP8 / NVFP4 element codecs (bit-exact) ----------------
__device__ __forceinline__ float kv_e4m3_to_f32(uint32_t b) {
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    return __half2float(__half(hr));
}
__device__ __forceinline__ uint32_t kv_f32_to_e4m3(float f) {   // RN, saturating at +-448, NaN -> 0x7F
    return static_cast<uint32_t>(__nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3));
}
// E2M1 nibble (bit3 sign, bits0..2 code) -> float; magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6
__device__ __forceinline__ float kv_e2m1_to_f32(uint32_t n) {
    const uint32_t c = n & 7u, e = c >> 1, m = c & 1u;
    const uint32_t bits = e ? (((126u + e) << 23) | (m << 22)) : (m ? 0x3F000000u : 0u);
    return __uint_as_float(bits | ((n & 8u) << 28));
}
__device__ __forceinline__ float kv_round_bf16(float x) { return kv_to_f32<true>(f32_to_kv<true>(x)); }
// Exact float -> BF16 word for values already representable in BF16.
__device__ __forceinline__ uint32_t kv_bf16_exact(float f) { return __float_as_uint(f) >> 16; }

// Load 8 consecutive elements (chunk c of 32, elements c*8..c*8+7) of row `row` and return them as 8 16-bit words
// (BF16 words for BF16/FP8/NVFP4, FP16 words for FP16) - the layout the shared-memory kernels consume.
template <int KV>
__device__ __forceinline__ uint4 kv_load8(const uint16_t* cache, size_t row, int c) {
    if constexpr (KV <= KV_FP16) {
        return __ldg(reinterpret_cast<const uint4*>(cache + row * 256 + c * 8));
    } else {
        const uint8_t* rp = reinterpret_cast<const uint8_t*>(cache) + row * kv_row_bytes_of(KV);
        float f[8];
        if constexpr (KV == KV_FP8) {
            const uint2 u = __ldg(reinterpret_cast<const uint2*>(rp + c * 8));
            const uint32_t w[2] = {u.x, u.y};
#pragma unroll
            for (int i = 0; i < 8; ++i) f[i] = kv_e4m3_to_f32((w[i >> 2] >> ((i & 3) * 8)) & 0xFFu);
        } else {
            const uint32_t u = __ldg(reinterpret_cast<const uint32_t*>(rp + c * 4));
            const float sc = kv_e4m3_to_f32(static_cast<uint32_t>(__ldg(rp + 128 + (c >> 1))));
#pragma unroll
            for (int i = 0; i < 8; ++i) f[i] = kv_e2m1_to_f32((u >> (4 * i)) & 0xFu) * sc;
        }
        uint4 o;
        o.x = kv_bf16_exact(f[0]) | (kv_bf16_exact(f[1]) << 16);
        o.y = kv_bf16_exact(f[2]) | (kv_bf16_exact(f[3]) << 16);
        o.z = kv_bf16_exact(f[4]) | (kv_bf16_exact(f[5]) << 16);
        o.w = kv_bf16_exact(f[6]) | (kv_bf16_exact(f[7]) << 16);
        return o;
    }
}

// Store element d (thread-per-element) of row `row`. Must be called by all 32 lanes of every participating warp
// (NVFP4 uses 16-lane shuffles) with d = consecutive 0..255. Input is rounded to BF16 first for FP8/NVFP4
// (vLLM quantizes the BF16 K/V). 16-bit formats: single RNE rounding.
template <int KV>
__device__ __forceinline__ void kv_store_elem(uint16_t* cache, size_t row, int d, float x) {
    if constexpr (KV <= KV_FP16) {
        cache[row * 256 + d] = f32_to_kv<kv_smem_is_bf16(KV)>(x);
    } else {
        uint8_t* rp = reinterpret_cast<uint8_t*>(cache) + row * kv_row_bytes_of(KV);
        x = kv_round_bf16(x);
        if constexpr (KV == KV_FP8) {
            rp[d] = static_cast<uint8_t>(kv_f32_to_e4m3(x));
        } else {
            const float ax = fabsf(x);
            float a = (x != x) ? __int_as_float(0x7F800000) : ax;      // NaN lanes count as +inf
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, o));
            const float sc = fminf(fmaxf(__fmul_rn(a, 0.16666667f), 0.001953125f), 448.0f);
            uint32_t sb = kv_f32_to_e4m3(sc);
            const float s = kv_e4m3_to_f32(sb);                          // the ROUNDED scale
            if (a == __int_as_float(0x7F800000)) sb = 0x7Fu;             // non-finite block -> E4M3 NaN scale
            uint32_t code = (ax > 0.25f * s) + (ax >= 0.75f * s) + (ax > 1.25f * s) + (ax >= 1.75f * s)
                          + (ax > 2.5f * s) + (ax >= 3.5f * s) + (ax > 5.0f * s);
            const uint32_t nib = code | ((__float_as_uint(x) >> 31) << 3);
            const uint32_t nxt = __shfl_down_sync(0xFFFFFFFFu, nib, 1);
            if (!(d & 1)) rp[d >> 1] = static_cast<uint8_t>(nib | (nxt << 4));
            if ((d & 15) == 0) rp[128 + (d >> 4)] = static_cast<uint8_t>(sb);
        }
    }
}

// ---------------- KV_PAIR: the forms of keys and of values are known at run time (kv/kv_form.hpp; kv/kv_form.cuh opens them) ----------------
// Division to nearest whatever the compiler's options are (--use_fast_math divides approximately): a scale and a code are bits of the cache, the same from every writer.
__device__ __forceinline__ float kv_div(float a, float b) {
    float y;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
    return y;
}

// One row in form f from the 256 threads of a block, value d from thread d = threadIdx.x; all of them call it with the same f, row (its halves) and side (where that lies: kv/kv_dtype.hpp; Nvfp4 has it behind
// the halves). The bytes are those of kv/kv_form.hpp; Bf16, Fp16, Fp8 and Nvfp4 are what kv_store_elem writes. A Bfuzed16 value that finds no room in the list adds one to *dropped (may be null). The forms of
// 8 bits.
__device__ __forceinline__ void kv_store_row(KvForm f, uint8_t* row, uint8_t* side, int d, float x, unsigned long long* dropped) {
    __shared__ uint32_t s_top[8], s_listed[8];                // by warp: the largest magnitude (its bits, they order as the numbers do) or exponent; how many of its values go to the list
    uint16_t* const words = reinterpret_cast<uint16_t*>(row);
    if (f == KvForm::Bf16) { words[d] = f32_to_kv<true>(x); return; }
    if (f == KvForm::Fp16) { words[d] = f32_to_kv<false>(x); return; }
    if (f == KvForm::Fp8) { kv_store_elem<KV_FP8>(words, 0, d, x); return; }
    if (f == KvForm::Nvfp4) { kv_store_elem<KV_NVFP4>(words, 0, d, x); return; }

    const int warp = d >> 5, lane = d & 31, in = d & 127;
    uint8_t* const p = row + (d >> 7) * kv_half_bytes(f);
    uint16_t* const side16 = reinterpret_cast<uint16_t*>(side);
    const uint32_t w = f32_to_kv<true>(x), e = w >> 7 & 255u;
    // the largest of the 2^bits values around this one: those that share a scale; for Bfuzed16 the half with its largest exponent
    const int bits = f == KvForm::Bfuzed16 ? 7 : kv_nibbles(f) ? kv_nibble_bits(f) : kv_group_bits(f);
    uint32_t top = f == KvForm::Bfuzed16 ? e : __float_as_uint(x) & 0x7FFFFFFFu;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        if (o < 16 || bits > 4) top = max(top, __shfl_xor_sync(0xFFFFFFFFu, top, o));
    if (bits > 5) {                                           // more values than a warp holds
        __syncthreads();                                      // the row before this one is done with the shared words
        if (lane == 0) s_top[warp] = top;
        __syncthreads();
        top = max(top, s_top[warp ^ 1]);
        if (bits > 6) top = max(top, max(s_top[warp ^ 2], s_top[warp ^ 3]));
    }
    if (kv_nibbles(f)) {                                      // int4: Nvfp4 has left
        const float seventh = kv_div(__uint_as_float(top), 7.0f);
        const uint32_t scale = top >= 0x7F800000u ? 0x7Fu : kv_f32_to_e4m3(fmaxf(seventh, 0.001953125f));           // at least E4M3's smallest number; not finite: a NaN, as in NVFP4
        const uint32_t n = static_cast<uint32_t>(min(7, max(-7, __float2int_rn(kv_div(x, kv_e4m3_to_f32(scale)))))) & 15u, next = __shfl_down_sync(0xFFFFFFFFu, n, 1);
        if (!(d & 1)) p[in / 2] = static_cast<uint8_t>(n | next << 4);
        if (!(d & ((1 << bits) - 1))) side[d >> bits] = static_cast<uint8_t>(scale);
        return;
    }
    if (f != KvForm::Bfuzed16) {
        const uint16_t scale = static_cast<uint16_t>(max(static_cast<uint32_t>(f32_to_kv<false>(kv_div(__uint_as_float(top), 127.0f))), 1u));
        p[in] = static_cast<uint8_t>(min(127, max(-127, __float2int_rn(kv_div(x, kv_to_f32<false>(scale))))));      // against the scale as it is stored
        if (!(d & ((1 << bits) - 1))) side16[d >> bits] = scale;
        return;
    }
    uint32_t code = min(top - e, 15u), sm = (w >> 8 & 128u) | (w & 127u);
    const uint32_t mine = __ballot_sync(0xFFFFFFFFu, code == 15u);
    if (lane == 0) s_listed[warp] = __popc(mine);
    __syncthreads();
    int place = __popc(mine & ((1u << lane) - 1u)), all = 0;  // the list is in the order of the values
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        all += s_listed[i];
        if (i < warp) place += s_listed[i];
    }
    if (all <= kKvListed) {
        if (code == 15u) side16[1 + place] = static_cast<uint16_t>(d | e << 8);
        if (d < kKvListed && d >= all) side16[1 + d] = 0xFFFFu;
        if (in == 0) side[d >> 7] = static_cast<uint8_t>(top);
    } else {
        p[in] = static_cast<uint8_t>(e);
        __syncthreads();
        if (d == 0)
            if (const uint32_t lost = kv_crowded_side(row, side); lost && dropped) atomicAdd(dropped, static_cast<unsigned long long>(lost));
        __syncthreads();
        code = kv_crowded_code(side, d, e);
        if (code > 15u) code = 14u, sm &= 128u;
    }
    p[in] = static_cast<uint8_t>(sm);
    const uint32_t next = __shfl_down_sync(0xFFFFFFFFu, code, 1);
    if (!(d & 1)) p[128 + in / 2] = static_cast<uint8_t>(code | next << 4);
}

// H x of the half of a row that value d belongs to, H as in kv/kv_form.hpp: thread d = threadIdx.x of the 256 of a block holds one value. The strides 1 .. 64 in their order, so the bits are those of
// every other writer. The product with kKvTurn or kKvTurnBack is the caller's.
__device__ __forceinline__ float kv_turn(int d, float x) {
    __shared__ float s_x[256];
    const int lane = d & 31, warp = d >> 5;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float y = __shfl_xor_sync(0xFFFFFFFFu, x, o);
        x = lane & o ? __fsub_rn(y, x) : __fadd_rn(x, y);
    }
    __syncthreads();                                          // whoever used the shared values before is done
    s_x[d] = x;
    __syncthreads();
    const float* const h = s_x + (d & 128) + lane;            // the strides 32 and 64: this lane's values of the four warps of the half
    const float a = warp & 1 ? __fsub_rn(h[0], h[32]) : __fadd_rn(h[0], h[32]), b = warp & 1 ? __fsub_rn(h[64], h[96]) : __fadd_rn(h[64], h[96]);
    return warp & 2 ? __fsub_rn(a, b) : __fadd_rn(a, b);
}

// The rows of one token and head of a pair (addr: KvAddrPair), number d of the keys and of the values from thread d = threadIdx.x of the 256 of a block. Dropped values: KvView::d_tier_stats[3].
template <class Addr>
__device__ __forceinline__ void kv_store_pair(const Addr& addr, int layer, int pos, int head, int d, float k, float v) {
    const KvForms f = kv_pair_of(addr.v.dtype);
    uint8_t *const rows[2] = {addr.k_row(layer, pos, head), addr.v_row(layer, pos, head)}, *const sides[2] = {addr.k_side(layer, pos, head), addr.v_side(layer, pos, head)};
    unsigned long long* const dropped = addr.v.d_tier_stats ? addr.v.d_tier_stats + 3 : nullptr;
    if (kv_turned(f.v)) v = __fmul_rn(kv_turn(d, v), kKvTurn);
#pragma unroll 1
    for (int i = 0; i < 2; ++i) kv_store_row(i ? f.v : f.k, i ? rows[1] : rows[0], i ? sides[1] : sides[0], d, i ? v : k, dropped);
}

// What the rotation of a pair's keys starts from: Fp8 and Nvfp4 round the normed key to BF16 first, as their uniform caches do (vLLM); every other form does not, else bfuzed16 would not be bf16.
__device__ __forceinline__ float kv_pair_normed_k(int dtype, float x) {
    const KvForm k = kv_pair_of(dtype).k;
    return k == KvForm::Fp8 || k == KvForm::Nvfp4 ? kv_round_bf16(x) : x;
}

// The values at .. at + 7 of a row (its halves, its side) as BF16 words, loaded and opened at once
__device__ __forceinline__ uint4 kv_row_words(KvForm f, const uint8_t* row, const uint8_t* side, int at) {
    return kv_open8<KvBf16Words>(f, kv_fetch8(f, row, at), kv_side_at(f, side, at), at);
}

// A tile of 32 tokens of one head from resolved blocks of four tokens (bp), as BF16 words: thread tid of 256 takes eight values, from 8 (tid & 31), of the tokens tid / 32 + 8 r, r = 0 .. 3.
// A token that is not ok gives zeros. All is fetched first, then opened, so that the loads run side by side.
__device__ __forceinline__ void kv_pair_stage(int dtype, const uint8_t* const* bp, const uint8_t* ok, int head, int tid, uint4 (&k)[4], uint4 (&v)[4]) {
    const KvForms f = kv_pair_of(dtype);
    const KvPart pk = kv_part_of(f.k), pv = kv_part_of(f.v);
    const int at = (tid & 31) * 8, row = (tid >> 5 & 3) * 2 + head;                                                      // the same row of all four blocks
    const int at_k = pk.row_at(row), at_ks = pk.side_at(row), at_v = pk.bytes + pv.row_at(row), at_vs = pk.bytes + pv.side_at(row);
    const uint8_t* block[4];
    bool there[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int tk = (tid >> 5) + 8 * r;
        block[r] = bp[tk >> 2], there[r] = ok[tk] != 0;
    }
    uint4 wk[4], sk[4], wv[4], sv[4];
    kv_fetch8(f.k, block, at_k, there, at, wk);
    kv_side_at(f.k, block, at_ks, there, at, sk);
    kv_fetch8(f.v, block, at_v, there, at, wv);
    kv_side_at(f.v, block, at_vs, there, at, sv);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        k[r] = kv_open8<KvBf16Words>(f.k, wk[r], sk[r], at);
        v[r] = kv_open8<KvBf16Words>(f.v, wv[r], sv[r], at);
    }
}

}  // namespace bfuzed
