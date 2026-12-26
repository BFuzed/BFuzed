#pragma once
// Decode of kCodecPlanes16x64 (dense/planes_codec.hpp, where the layout is described) on the card: one warp turns a unit of 16 x 64 weights into the registers of
// four Tensor Core products. `LOW` false reads only the high part: the three missing mantissa bits read as their middle value.
//
// The time of a product is this decode, not the memory, so it works on whole words. Four neighbouring weights of a lane (two pairs, one group) take their exponents with one permute, whose sources
// are the three frequent exponents and the exponents of the group's next four codes. The selectors of two groups are computed at once, as nibbles of one word.
#include "dense/planes_codec.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace bfuzed::planes {
struct UnitRegs {            // one lane's loads of one unit
    uint4 m;
    uint2 id, l;
    uint32_t sign, l2;
    uint32_t c0, c1;         // word `lane` and word 32 + lane of the unit's codes
    uint32_t start, words;   // the unit's codes: words [start, start + words) of the code section
};

// The weights are read once: they pass by the L1 cache, which stays free for the activations. In two halves: what decode_unit needs first (the exponents), and the rest.
__device__ __forceinline__ void load_exponents(const Planes& p, uint32_t unit, uint32_t start, uint32_t end, uint32_t lane, UnitRegs& r) {
    r.id = __ldcg(reinterpret_cast<const uint2*>(p.fixed + static_cast<size_t>(unit) * kFixedBytes + kOffIds + 8u * lane));
    r.start = start;
    r.words = end - start;
    r.c0 = __ldcg(p.codes + start + lane);
    if (r.words > 32u) r.c1 = __ldcg(p.codes + start + 32u + lane);
}
template <bool LOW>
__device__ __forceinline__ void load_mantissas(const Planes& p, uint32_t unit, uint32_t lane, UnitRegs& r) {
    const uint8_t* f = p.fixed + static_cast<size_t>(unit) * kFixedBytes;
    r.m = __ldcg(reinterpret_cast<const uint4*>(f + 16u * lane));
    r.sign = __ldcg(reinterpret_cast<const uint32_t*>(f + kOffSign + 4u * lane));
    if constexpr (LOW) {
        const uint8_t* q = p.low + static_cast<size_t>(unit) * kLowBytes;
        r.l = __ldcg(reinterpret_cast<const uint2*>(q + 8u * lane));
        r.l2 = __ldcg(reinterpret_cast<const uint32_t*>(q + kOffLow2 + 4u * lane));
    }
}
template <bool LOW>
__device__ __forceinline__ void load_unit(const Planes& p, uint32_t unit, uint32_t start, uint32_t end, uint32_t lane, UnitRegs& r) {
    load_exponents(p, unit, start, end, lane, r);
    load_mantissas<LOW>(p, unit, lane, r);
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {   // byte i of the result = byte (s >> 4 i) & 7 of b:a
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
__device__ __forceinline__ uint32_t pick(uint32_t mask, uint32_t a, uint32_t b) {   // the bits of a where the mask has ones, those of b elsewhere
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xCA;" : "=r"(r) : "r"(mask), "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ uint32_t from_bit(uint32_t lo, uint32_t hi, uint32_t s) {   // 32 bits of hi:lo from bit s % 64 on
    return static_cast<uint32_t>((static_cast<uint64_t>(hi) << 32 | lo) >> (s & 63u));
}

// Word i (its own i in every lane) of the unit's codes, in a unit of more than 32 words. Warp-collective.
__device__ __forceinline__ uint32_t code_word(const Planes& p, const UnitRegs& r, uint32_t i) {
    uint32_t v = __shfl_sync(0xFFFFFFFFu, r.c0, i & 31u);
    if (r.words > 32u) {
        const uint32_t w = __shfl_sync(0xFFFFFFFFu, r.c1, i & 31u);
        if (i & 32u) v = w;
        if (i >= 64u) v = p.codes[r.start + i];
    }
    return v;
}

// The sum of n over the lanes before this one, and over all of them. Warp-collective.
__device__ __forceinline__ uint32_t scan_exclusive(uint32_t n, uint32_t& total) {
    uint32_t sum = n;
#pragma unroll
    for (uint32_t o = 1u; o < 32u; o <<= 1)
        asm volatile("{ .reg .pred q; .reg .b32 t; shfl.sync.up.b32 t|q, %0, %1, 0, 0xffffffff; @q add.u32 %0, %0, t; }" : "+r"(sum) : "r"(o));
    total = __shfl_sync(0xFFFFFFFFu, sum, 31);
    return sum - n;
}

// Eight codes of 3 bits -> eight nibbles
__device__ __forceinline__ uint32_t nibbles(uint32_t x) {
    x = (x & 0xFFFu) + ((x & 0xFFF000u) << 4);
    x += (x & 0x0FC00FC0u) * 3u;
    return x + (x & 0x38383838u);
}

// Two groups, one in each half of the words. Four weights in the codes' order: A B (a pair) C D (the next one); their nibbles lie in the order A C B D, so that one permute gives a byte each of both
// pairs side by side. t: their ids. Result: selectors into (the frequent exponents : the exponents of the group's next four codes): an id below 3 itself, else 4 + the codes that the group has before it.
// count: how many codes the group takes, in bits 0..2 of its half; above them anything.
__device__ __forceinline__ uint32_t selectors(uint32_t t, uint32_t& count) {
    const uint32_t m = t & (t >> 1) & 0x11111111u, u = m + (m >> 8);                    // u: A + B in nibble 0, C + D in nibble 1 of a half
    count = u + (u >> 4);
    return pick(m * 7u, (u & 0x000F000Fu) * 0x1010u + (((m << 8) & 0x11001100u) | 0x44444444u), t);
}

// The 16 pairs of a lane from its fields; use(s, w) takes registers a0..a3 of product s = 0..3 = pairs 4 s .. 4 s + 3. sel[h]: selectors of the first and the second group of both products of half h;
// ahead[h]: 4 x the codes of the first groups; code[s]: the product's codes as nibbles; hi[s]: the upper half of the table of coded exponents, byte 3 of it the product's raw one, if it has one.
template <bool LOW, class Use>
__device__ __forceinline__ void assemble(const Planes& p, const UnitRegs& r, const uint2 (&sel)[2], const uint32_t (&ahead)[2], const uint32_t (&code)[4], const uint32_t (&hi)[4], Use&& use) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint2 g = sel[s >> 1];
        const uint32_t ea = prmt(p.exp1, prmt(p.exp2_lo, hi[s], code[s]), s & 1 ? g.x >> 16 : g.x);
        const uint32_t eb = prmt(p.exp1, prmt(p.exp2_lo, hi[s], code[s] >> ((s & 1 ? ahead[s >> 1] >> 16 : ahead[s >> 1]) & 31u)), s & 1 ? g.y >> 16 : g.y);
        const uint32_t m = s == 0 ? r.m.x : s == 1 ? r.m.y : s == 2 ? r.m.z : r.m.w, e[4] = {ea << 7, ea >> 1, eb << 7, eb >> 1};      // exponents at bits 7 and 23, anything elsewhere
        uint32_t w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = 4 * s + j;
            const uint32_t x = pick(0x80008000u, r.sign << i, pick(0x7F807F80u, e[j], j ? m >> (4 * j - 3) : m << 3));                    // mantissa bits 6..3; below them anything
            if constexpr (!LOW) w[j] = pick(0x00070007u, p.middle, x);
            else if (i < 15) w[j] = pick(0x00070007u, (i < 5 ? r.l.x : i < 10 ? r.l.y : r.l2) >> (3 * (i % 5)), x);
            else w[j] = (x & 0xFFF8FFF8u) | ((r.l.x >> 15) & 0x00010001u) | ((r.l.y >> 14) & 0x00020002u) | ((r.l2 >> 13) & 0x00040004u);
        }
        use(s, w);
    }
}

// The same for any number of codes and of raw exponents in a lane, pair by pair: `raws` holds the next four raw exponents, raw_at points to all of them.
template <bool LOW, class Read, class Use>
__device__ __forceinline__ void assemble_any(const Planes& p, const UnitRegs& r, uint32_t v0, uint32_t v1, uint32_t v2, const uint8_t* raw_at, uint32_t raws, Read&& read, Use&& use) {
    const uint32_t e3x = 3u * (r.id.x & (r.id.x >> 1) & 0x55555555u), e3y = 3u * (r.id.y & (r.id.y >> 1) & 0x55555555u);
    uint32_t nraw = 0u, w[4];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int j = i & 7, q = 16 * (j >> 2) + 2 * (j & 3);
        const uint32_t id = i < 8 ? r.id.x : r.id.y, e3 = i < 8 ? e3x : e3y;
        uint32_t e[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t t = (e3 >> (q + 8 * h)) & 3u, k = v0 & 7u;                // t: 3 bits of the codes are taken, or none
            e[h] = prmt(p.exp1, 0u, (id >> (q + 8 * h)) & 3u) & 0xFFu;
            if (t) e[h] = k < 7u ? prmt(p.exp2_lo, p.exp2_hi, k) & 0xFFu : nraw < 4u ? (raws >> (8u * nraw)) & 0xFFu : raw_at[nraw];
            nraw += t && k == 7u;
            v0 = __funnelshift_r(v0, v1, t);
            v1 = __funnelshift_r(v1, v2, t);
            v2 >>= t;
        }
        const uint32_t mw = i < 4 ? r.m.x : i < 8 ? r.m.y : i < 12 ? r.m.z : r.m.w;
        uint32_t lo;
        if constexpr (!LOW) lo = 0x00040004u;
        else if (i < 15) lo = ((i < 5 ? r.l.x : i < 10 ? r.l.y : r.l2) >> (3 * (i % 5))) & 0x00070007u;
        else lo = ((r.l.x >> 15) & 0x00010001u) | ((r.l.y >> 14) & 0x00020002u) | ((r.l2 >> 13) & 0x00040004u);
        w[i & 3] = ((r.sign << i) & 0x80008000u) | e[0] << 7 | e[1] << 23 | ((i & 3 ? mw >> (4 * (i & 3) - 3) : mw << 3) & 0x00780078u) | lo;
        if (i == 15) read();
        if ((i & 3) == 3) use(i >> 2, w);
    }
}

struct Nothing { __device__ __forceinline__ void operator()() const {} };

// Warp-collective: every lane calls it, and `use` runs once per product in every lane. A kernel that loads the next unit into the same registers does so when they are free: the exponents' in `read`,
// the mantissas' in use(3, w).
template <bool LOW, class Use, class Read = Nothing>
__device__ __forceinline__ void decode_unit(const Planes& p, const UnitRegs& r, uint32_t lane, Use&& use, Read&& read = Nothing{}) {
    uint2 sel[2];
    uint32_t ahead[2], taken[2];                                               // taken: codes of the two products of a half, in bits 0..3 and 16..19
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint32_t id = h ? r.id.y : r.id.x;
        uint32_t na, nb;
        sel[h].x = selectors(pick(0x03030303u, id, id << 2) & 0x33333333u, na);
        sel[h].y = selectors(pick(0x03030303u, id >> 4, id >> 2) & 0x33333333u, nb);
        ahead[h] = (na << 2) & 0x001C001Cu;
        taken[h] = (na + nb) & 0x000F000Fu;
    }
    const uint32_t n0 = (taken[0] + (taken[0] >> 16)) & 0xFFu, n = n0 + ((taken[1] + (taken[1] >> 16)) & 0xFFu);
    uint32_t total;
    const uint32_t bit = 3u * scan_exclusive(n, total), at = bit >> 5, sh = bit & 31u;
    uint32_t a, b, c;
    if (r.words <= 32u) {                                                      // a word past the end belongs to no code of this lane
        a = __shfl_sync(0xFFFFFFFFu, r.c0, at);
        b = __shfl_sync(0xFFFFFFFFu, r.c0, at + 1u);
        c = __shfl_sync(0xFFFFFFFFu, r.c0, at + 2u);
    } else {
        a = code_word(p, r, at);
        b = code_word(p, r, at + 1u);
        c = code_word(p, r, at + 2u);
    }
    const uint32_t v0 = __funnelshift_r(a, b, sh), v1 = __funnelshift_r(b, c, sh);
    const uint32_t raw_byte = (3u * total + 7u) >> 3;                          // of the unit's first raw exponent

    // the codes of each product, and which of them stand for a raw exponent
    const uint32_t code[4] = {nibbles(v0), nibbles(from_bit(v0, v1, 3u * taken[0])), nibbles(from_bit(v0, v1, 3u * n0)), nibbles(from_bit(v0, v1, 3u * (n0 + taken[1])))};
    uint32_t seven[4], many = 0u, any = 0u;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t own = s & 1 ? taken[s >> 1] >> 16 : taken[s >> 1] & 0xFu;
        seven[s] = __funnelshift_lc(0u, (code[s] + 0x11111111u) & 0x88888888u, 32u - 4u * own);
        many |= seven[s] & (seven[s] - 1u);
        any |= seven[s];
    }
    if (__all_sync(0xFFFFFFFFu, n <= 21u && many == 0u)) {                     // one raw exponent for a product at most
        uint32_t hi[4];
        const uint32_t before = (seven[0] != 0u) + (seven[1] != 0u), mine = before + (seven[2] != 0u) + (seven[3] != 0u);
        if (__all_sync(0xFFFFFFFFu, mine <= 1u)) {                             // one for a lane
            const uint32_t k = raw_byte + __popc(__ballot_sync(0xFFFFFFFFu, any != 0u) & ((1u << lane) - 1u)), x = code_word(p, r, k >> 2);
            hi[0] = hi[1] = hi[2] = hi[3] = (p.exp2_hi & 0x00FFFFFFu) | (((x >> (8u * (k & 3u))) & 0xFFu) << 24);
        } else {
            uint32_t unused;
            const uint32_t k = raw_byte + scan_exclusive(mine, unused), x = code_word(p, r, k >> 2), y = code_word(p, r, (k >> 2) + 1u), raws = __funnelshift_r(x, y, 8u * (k & 3u));
            const uint32_t skip[4] = {0u, seven[0] ? 8u : 0u, 8u * before, 8u * (before + (seven[2] != 0u))};
#pragma unroll
            for (int s = 0; s < 4; ++s) hi[s] = prmt(p.exp2_hi, raws >> skip[s], 0x4210u);
        }
        read();
        assemble<LOW>(p, r, sel, ahead, code, hi, use);
        return;
    }
    // any number of codes and of raw exponents
    const uint32_t d = code_word(p, r, at + 3u), v2 = __funnelshift_r(c, d, sh);
    const auto sevens = [](uint32_t lo, uint32_t hi, uint32_t codes) {         // among the first `codes` <= 21 codes of hi:lo
        const uint64_t v = (static_cast<uint64_t>(hi) << 32 | lo) & (codes < 21u ? (1ull << (3u * codes)) - 1ull : 0x7FFFFFFFFFFFFFFFull);
        return static_cast<uint32_t>(__popcll(v & (v >> 1) & (v >> 2) & 0x1249249249249249ull));
    };
    const uint32_t count = sevens(v0, v1, min(n, 21u)) + (n > 21u ? sevens(__funnelshift_r(v1, v2, 31u), v2 >> 31, n - 21u) : 0u);
    uint32_t unused;
    const uint32_t k = raw_byte + scan_exclusive(count, unused);
    const uint32_t x = code_word(p, r, k >> 2), y = code_word(p, r, (k >> 2) + 1u);
    assemble_any<LOW>(p, r, v0, v1, v2, reinterpret_cast<const uint8_t*>(p.codes + r.start) + k, __funnelshift_r(x, y, 8u * (k & 3u)), read, use);
}

}  // namespace bfuzed::planes
