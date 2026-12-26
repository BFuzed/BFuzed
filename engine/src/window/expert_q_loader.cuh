#pragma once
// Register-direct tile loader of the quantized-level matrices (file codec 5, blob form field 5: "fragment order"), shared by the routed-expert
// kernels (window/expert_q.cuh) and the prefill expert decode (prefill_moe.cu).
//
// A "unit" is 1024 weights = a 16-row x 64-column block stored lane-major in mma.m16n8k16 A-fragment order: lane (g = lane >> 2, m = lane & 3)
// owns 32 elements j = 8 s + 2 a + e (tile s = k16 slice, register a0..a3, half e) that are DECODED STRAIGHT INTO the A registers of tile s
// (no BF16 shared-memory round trip, no ldmatrix, no CTA barrier before the MMAs).
//
// Consumer contract: QFragLoader::load(b, unit, lane, regs) (coalesced, one 8-byte table load), later
//   QFragLoader::decode_unit(b, regs, lane, col0, rs, sp, st)   [warp-collective]
// where st(s, a0, a1, a2, a3) receives the A registers of k16 slice s (columns col0 + 16 s .. +15 of the unit's 16 block rows) as soon as they are
// complete, col0 = first matrix column of the unit, rs = the lane's rowstep for gate_up (rowstep[8 tile_m + g]) and any value otherwise (fast_scale
// then already holds it; only the generic path of an inexact unit reads it, pass rowstep[0]), sp = fast_scale4(b) + 4 * (col0 / 16) + (lane & 3).
//
//   unit  = ids (4 x u32 per lane, word-interleaved) | raw low plane (k x u32 per lane, word-interleaved) | exception list (biased bytes)
//   table = u64 per unit {byte offset, meta}; meta bits 0..3 k, 4 wide, 5 exact, 6 fast, 7 raw fallback unit, 16..31 base (i16)
//   fast_scale is stored per 16-column tile as float4 per lane group m = {s[2m], s[2m+1], s[2m+8], s[2m+9]}: one LDG.128 per lane per tile.
// Every operation is exact IEEE-754 round-to-nearest PTX (non-FTZ), so the decoded bits are those of the reference decoder even under fast math.
#include "weights/codec_tiles.cuh"

#include <cuda_runtime.h>
#include <cstdint>

namespace bfuzed {
namespace expq {
// ------------------------------------------------------------------------------------------------
// Exact non-FTZ IEEE-754 RNE PTX arithmetic (bit-exact even when compiled with --use_fast_math)
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ float fadd_rn_exact(float a, float b) {
    float r;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float fmul_rn_exact(float a, float b) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float fdiv_rn_exact(float a, float b) {
    float r;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
// Low half = lo (element 2p), high half = hi (element 2p + 1), IEEE RNE BF16.
__device__ __forceinline__ uint32_t pack_bf16x2_exact(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
// Magic-number int32 -> float32 on the FP32 pipe (the sm_120 I2F pipe is narrow). Exact for |q| <= 2^22 (q = 0 -> +0.0f).
__device__ __forceinline__ float i2f_magic(int32_t q) {
    return fadd_rn_exact(__uint_as_float(0x4B400000u + static_cast<uint32_t>(q)), -12582912.0f);
}
// Streaming (L2 evict-first) 32-bit load of one-shot expert weights.
__device__ __forceinline__ uint32_t ld32_pg(const uint8_t* p) { return codec_tile::ld32_page<true>(p); }

template <typename T>
__device__ __forceinline__ const T* ptr_bcast(const T* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t lo = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(a), 0);
    const uint32_t hi = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(a >> 32), 0);
    return reinterpret_cast<const T*>((static_cast<uintptr_t>(hi) << 32) | static_cast<uintptr_t>(lo));
}

// First header word offsets (u32 index) of the matrix blob: 0 magic, 1 mode (1 coded, 2 lossless Dict3B at byte 272), 5 n_rowstep,
// 6 off_rowstep, 7 off_colscale (fast scale), 8 off_pageoff (unit table), 9 off_pages, 13 off_colscale_exact.
inline constexpr uint32_t kBlobHeaderBytes = 272u;
__device__ __forceinline__ uint32_t blob_mode(const uint8_t* blob) { return __ldg(reinterpret_cast<const uint32_t*>(blob) + 1); }

__device__ __forceinline__ uint32_t dequant_pair_fast(int32_t q0, int32_t q1, float rs, float s0, float s1, bool nrs_gt1) {
    float f0 = i2f_magic(q0);
    float f1 = i2f_magic(q1);
    if (nrs_gt1) {
        f0 = fmul_rn_exact(f0, rs);
        f1 = fmul_rn_exact(f1, rs);
    }
    return pack_bf16x2_exact(fmul_rn_exact(f0, s0), fmul_rn_exact(f1, s1));
}
__device__ __forceinline__ uint32_t dequant_pair_canon(int32_t q0, int32_t q1, float rs, float c0, float c1) {
    const float p0 = (q0 == 0) ? 0.0f : fdiv_rn_exact(fmul_rn_exact(__int2float_rn(q0), rs), c0);
    const float p1 = (q1 == 0) ? 0.0f : fdiv_rn_exact(fmul_rn_exact(__int2float_rn(q1), rs), c1);
    return pack_bf16x2_exact(p0, p1);
}

struct QBlob {
    const uint8_t* base;   // start of the matrix blob (header at the start); warp-uniform
};

struct Words4 {
    uint32_t w[4];
};

template <int KR>
struct QUnitRegs {
    uint32_t pgo;        // byte offset of the unit from the blob start
    uint32_t meta;
    uint32_t idw[4];     // this lane's id words (tile s = word s)
    uint32_t rw[KR];     // this lane's raw words (0 for i >= k)
    uint32_t exw;        // word `lane` of the unit's exception list
};

// exception-nibble mask of an id word: nibble == 15 -> 1 in that nibble
__device__ __forceinline__ uint32_t exc_nibble_mask(uint32_t x) { return x & (x >> 1) & (x >> 2) & (x >> 3) & 0x11111111u; }

// Generic (slow) decode of tile m of a unit that is not on the fast path (any k, wide exceptions, > 8 exceptions in a lane, inexact scales, raw unit).
// Warp-collective (the unit's slow flag is warp-uniform); __noinline__ so it never raises the register pressure of the fast path.
static __device__ __noinline__ Words4 q_slow4(const uint8_t* bbase, uint32_t pgo, uint32_t meta, uint32_t m, uint32_t col0, float rs) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t mq = lane & 3u;
    const uint8_t* const pg = bbase + pgo;
    const uint32_t* const hdr = reinterpret_cast<const uint32_t*>(bbase);
    const bool nrs_gt1 = __ldg(hdr + 5) > 1u;
    const float* const fsb = reinterpret_cast<const float*>(bbase + __ldg(hdr + 7));
    const uint32_t off_ex = __ldg(hdr + 13);
    const float* const csx = off_ex ? reinterpret_cast<const float*>(bbase + off_ex) : nullptr;
    const uint32_t c16 = (col0 >> 4) + m;   // 16-column tile of the unit
    const bool exact = ((meta >> 5) & 1u) != 0u;
    Words4 out;
    int32_t q[8];   // elements 2a + e of the tile (a = register, e = half)
    if ((meta & 0x80u) != 0u) {   // raw fallback unit: 1024 x int32 in lane-major order
        const int32_t* const qp = reinterpret_cast<const int32_t*>(pg) + lane * 32u + 8u * m;
#pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = __ldg(qp + i);
    } else {
        const uint32_t k = meta & 15u;
        const uint32_t wide = (meta >> 4) & 1u;
        const int32_t base = static_cast<int32_t>(meta) >> 16;
        uint32_t idw[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) idw[i] = ld32_pg(pg + 4u * (32u * i + lane));
        uint32_t c[4];
        uint32_t tot = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) { c[i] = __popc(exc_nibble_mask(idw[i])); tot += c[i]; }
        uint32_t scan = tot;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t t = __shfl_up_sync(0xFFFFFFFFu, scan, o);
            if (lane >= static_cast<uint32_t>(o)) scan += t;
        }
        uint32_t rank = scan - tot;
        rank += (m > 0u ? c[0] : 0u) + (m > 1u ? c[1] : 0u) + (m > 2u ? c[2] : 0u);
        const uint32_t idm = (m == 0u) ? idw[0] : (m == 1u) ? idw[1] : (m == 2u) ? idw[2] : idw[3];
        const uint8_t* const exl = pg + 512u + 128u * k;
        const uint8_t* const rawb = pg + 512u + 4u * lane;
        const uint32_t kmask = (1u << k) - 1u;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
            const uint32_t id = (idm >> (4u * jj)) & 15u;
            int32_t rel;
            if (id == 15u) {
                rel = wide ? static_cast<int32_t>(*reinterpret_cast<const int16_t*>(exl + 2u * rank))
                           : static_cast<int32_t>(exl[rank]) - 128;   // narrow exceptions are stored biased by 128
                ++rank;
            } else {
                rel = static_cast<int32_t>(id);
            }
            uint32_t low = 0u;
            if (k != 0u) {
                const uint32_t bit = (8u * m + jj) * k;
                const uint32_t wi = bit >> 5;
                const uint32_t sh = bit & 31u;
                low = *reinterpret_cast<const uint32_t*>(rawb + 128u * wi) >> sh;
                if (sh + k > 32u) low |= *reinterpret_cast<const uint32_t*>(rawb + 128u * (wi + 1u)) << (32u - sh);
                low &= kmask;
            }
            q[jj] = static_cast<int32_t>((static_cast<uint32_t>(base + rel) << k) + low);
        }
    }
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        const uint32_t cadd = 2u * mq + 8u * (a >> 1);   // column inside the 16-column tile (+ e)
        if (exact) {
            const float s0 = __ldg(fsb + 16u * c16 + 4u * mq + 2u * (a >> 1));
            const float s1 = __ldg(fsb + 16u * c16 + 4u * mq + 2u * (a >> 1) + 1u);
            out.w[a] = dequant_pair_fast(q[2 * a], q[2 * a + 1], rs, s0, s1, nrs_gt1);
        } else {
            const uint32_t col = 16u * c16 + cadd;
            out.w[a] = dequant_pair_canon(q[2 * a], q[2 * a + 1], rs, __ldg(csx + col), __ldg(csx + col + 1u));
        }
    }
    return out;
}

// raw bits of element e (0..31) of the lane's k-bit field stream, k = K compile-time, words in registers
template <int K, int KR>
__device__ __forceinline__ uint32_t q_low(const uint32_t (&rw)[KR], int e) {
    if constexpr (K == 0) {
        (void)rw; (void)e;
        return 0u;
    } else {
        const int bit = e * K;
        const int wi = bit >> 5;
        const int sh = bit & 31;
        constexpr uint32_t mask = (1u << K) - 1u;
        if (sh + K <= 32) return (rw[wi] >> sh) & mask;
        const int wj = (wi + 1 < KR) ? wi + 1 : KR - 1;
        return __funnelshift_r(rw[wi], rw[wj], static_cast<uint32_t>(sh)) & mask;
    }
}

// One tile (8 elements = id word m): decodes straight to the four A registers a0..a3 of the k16 slice.
//   mfm  = exception-nibble mask of id word m, rbm = running exception count (nibble-broadcast), xlo / xhi = the lane's 8-byte exception window,
//   Cb   = 0x4B400000 + ((base - 128) << K) (ids and exceptions are biased by +128), s4 = {s[2m], s[2m+1], s[2m+8], s[2m+9]} of the tile.
template <int K, bool RS, int KR>
__device__ __forceinline__ void q_tile(const QUnitRegs<KR>& r, int m, uint32_t mfm, uint32_t& rbm, uint32_t xlo, uint32_t xhi,
                                       uint32_t Cb, float rs, const float4& s4, uint32_t (&wq)[4]) {
    const uint32_t nib = r.idw[m];
    const uint32_t incl = mfm * 0x11111111u;                 // inclusive nibble prefix counts
    const uint32_t rsel = incl - mfm + rbm;                  // exclusive rank (+ exceptions of earlier tiles) per element
    rbm += (incl >> 28) * 0x11111111u;
    const uint32_t sel2 = 0x32103210u + (mfm << 2);          // nibble t: t (id byte) or 4 + t (exception byte)
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        const uint32_t nh = hh ? (nib >> 16) : nib;
        const uint32_t t4 = __byte_perm(nh, 0u, 0x1100u);
        const uint32_t d4 = ((t4 & 0x000F000Fu) | ((t4 >> 4) & 0x0F000F00u)) | 0x80808080u;   // 4 biased ids as 4 bytes
        const uint32_t x4 = __byte_perm(xlo, xhi, hh ? (rsel >> 16) : rsel);
        const uint32_t e4 = __byte_perm(d4, x4, hh ? (sel2 >> 16) : sel2);                      // biased id or biased exception per byte
        const float sc0 = hh ? s4.z : s4.x;
        const float sc1 = hh ? s4.w : s4.y;
#pragma unroll
        for (int pr = 0; pr < 2; ++pr) {
            uint32_t bits[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int t = 2 * pr + u;
                const int e = 8 * m + 4 * hh + t;
                const uint32_t idb = __byte_perm(e4, 0u, 0x4440u + static_cast<uint32_t>(t));
                bits[u] = Cb + (idb << K) + q_low<K, KR>(r.rw, e);
            }
            float f0 = fadd_rn_exact(__uint_as_float(bits[0]), -12582912.0f);
            float f1 = fadd_rn_exact(__uint_as_float(bits[1]), -12582912.0f);
            if constexpr (RS) {
                f0 = fmul_rn_exact(f0, rs);
                f1 = fmul_rn_exact(f1, rs);
            }
            wq[2 * hh + pr] = pack_bf16x2_exact(fmul_rn_exact(f0, sc0), fmul_rn_exact(f1, sc1));
        }
    }
}

// kRS = true: gate_up (n_rowstep > 1, fast_scale = 1 / colscale, two multiplies); false: down / dense (fast_scale = rowstep / colscale).
// KR = largest k of the register-direct fast path (experts 4, dense 6).
template <bool kRS, int KR>
struct QFragLoader {
    using Blob = QBlob;
    using Regs = QUnitRegs<KR>;

    static __device__ __forceinline__ Blob parse(const void* blob) { return Blob{ptr_bcast(static_cast<const uint8_t*>(blob))}; }

    static __device__ __forceinline__ const float4* fast_scale4(const Blob& b) {
        const uint32_t* h = reinterpret_cast<const uint32_t*>(b.base);
        return reinterpret_cast<const float4*>(b.base + __ldg(h + 7));
    }
    static __device__ __forceinline__ const float* rowstep(const Blob& b) {
        const uint32_t* h = reinterpret_cast<const uint32_t*>(b.base);
        return reinterpret_cast<const float*>(b.base + __ldg(h + 6));
    }

    // Per-lane, fully coalesced (every warp load is 128 contiguous bytes); the unit table entry is one 8-byte broadcast load.
    static __device__ __forceinline__ void load(const Blob& b, uint32_t unit, uint32_t lane, Regs& r) {
        const uint32_t* h = reinterpret_cast<const uint32_t*>(b.base);
        const uint32_t off_po = __ldg(h + 8);
        const uint32_t off_pg = __ldg(h + 9);
        const uint2 ent = __ldg(reinterpret_cast<const uint2*>(b.base + off_po) + unit);
        r.pgo = off_pg + ent.x;
        r.meta = ent.y;
        const uint8_t* pg = b.base + r.pgo;
        const uint32_t k = ent.y & 15u;
        const uint8_t* ip = pg + 4u * lane;
#pragma unroll
        for (int i = 0; i < 4; ++i) r.idw[i] = ld32_pg(ip + 128u * i);
        const uint8_t* rp = pg + 512u + 4u * lane;
#pragma unroll
        for (int i = 0; i < KR; ++i) r.rw[i] = (static_cast<uint32_t>(i) < k) ? ld32_pg(rp + 128u * i) : 0u;
        r.exw = ld32_pg(pg + 512u + 128u * k + 4u * lane);
    }

    // Warp-collective. `sp` = float4 pointer of the lane's group for tile 0 of the unit: fast_scale4 + 4 * (col0 / 16) + (lane & 3); tile s at sp[4 s].
    // st(s, a0, a1, a2, a3) receives the four A registers of tile s as soon as they are complete.
    template <class Store>
    static __device__ __forceinline__ void decode_unit(const Blob& b, const Regs& r, uint32_t lane, uint32_t col0, float rs, const float4* sp, Store& st) {
        const uint32_t meta = r.meta;
        if ((meta & 0x40u) == 0u) {   // slow unit (warp-uniform)
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const Words4 q4 = q_slow4(b.base, r.pgo, meta, static_cast<uint32_t>(m), col0, rs);
                st(m, q4.w[0], q4.w[1], q4.w[2], q4.w[3]);
            }
            return;
        }
        uint32_t mf[4];
        uint32_t cnt = 0u;
#pragma unroll
        for (int m = 0; m < 4; ++m) { mf[m] = exc_nibble_mask(r.idw[m]); cnt += __popc(mf[m]); }
        uint32_t scan = cnt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t t = __shfl_up_sync(0xFFFFFFFFu, scan, o);
            if (lane >= static_cast<uint32_t>(o)) scan += t;
        }
        const uint32_t rank0 = scan - cnt;
        const uint32_t wi = rank0 >> 2;
        const uint32_t sh = (rank0 & 3u) * 8u;
        const uint32_t x0 = __shfl_sync(0xFFFFFFFFu, r.exw, wi);
        const uint32_t x1 = __shfl_sync(0xFFFFFFFFu, r.exw, wi + 1u);
        const uint32_t x2 = __shfl_sync(0xFFFFFFFFu, r.exw, wi + 2u);
        const uint32_t xlo = __funnelshift_r(x0, x1, sh);
        const uint32_t xhi = __funnelshift_r(x1, x2, sh);
        switch (meta & 15u) {
#define BFZ_Q_CASE(KK)                                                                                                     \
    case KK:                                                                                                               \
        if constexpr (KK <= KR) {                                                                                          \
            const uint32_t Cb = 0x4B400000u + (static_cast<uint32_t>((static_cast<int32_t>(meta) >> 16) - 128) << KK);    \
            uint32_t rbm = 0u;                                                                                             \
            _Pragma("unroll")                                                                                              \
            for (int m = 0; m < 4; ++m) {                                                                                  \
                uint32_t wq[4];                                                                                            \
                q_tile<KK, kRS, KR>(r, m, mf[m], rbm, xlo, xhi, Cb, rs, sp[4 * m], wq);                                    \
                st(m, wq[0], wq[1], wq[2], wq[3]);                                                                         \
            }                                                                                                              \
        }                                                                                                                  \
        break;
            BFZ_Q_CASE(0) BFZ_Q_CASE(1) BFZ_Q_CASE(2) BFZ_Q_CASE(3) BFZ_Q_CASE(4) BFZ_Q_CASE(5) BFZ_Q_CASE(6)
#undef BFZ_Q_CASE
            default: break;
        }
    }
};

using QGuLoader = QFragLoader<true, 4>;      // gate_up (n_rowstep = 512), k <= 4 fast
using QDnLoader = QFragLoader<false, 4>;     // down (n_rowstep = 1), k <= 4 fast
using QDenseLoader = QFragLoader<false, 6>;  // qkv-class / lm_head, k <= 6 fast

}  // namespace expq
}  // namespace bfuzed
