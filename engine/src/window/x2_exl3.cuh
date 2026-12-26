// x2_exl3.cuh - static-mapped 2-warp EXL3 routed-expert kernels (default X2_USE_LO=1).
// Geometry: hidden 2048, expert intermediate 512 (gate 512 + up 512, down 512 -> 2048), 256 experts, top-8, windows T = 1..8 (groups
// mode: up to kMaxRowsWide rows, a group computing one 8-row tile of the window),
// mixed K = 2..8 per expert matrix in one launch + lossless (K = 0 / mode != 3) roles skipped.
//
// Architecture (atomic-free 4-kernel PDL pipeline, fence-free):
//   - 4-kernel atomic-free, fence-free PDL pipeline (`gu_exl3_kernel` -> `gu_mid_kernel` -> `dn_exl3_kernel` -> `dn_epi_kernel`;
//     plus 1-CTA `pack_units_ids_kernel` only at T > 1 in ids mode; engine `routed_experts_groups` runs 4 kernels at all T=1..8):
//       1. `gu_exl3_kernel`: 2 warps (64 thr = 2 tj = 32 rows/CTA), S_gu = 8 (256 K = 16 tiles/CTA), 256 CTAs/expert ->
//          2,048 CTAs @ T=1 (0.75 waves, 16 CTAs/SM = 2,720 resident -> preserves full PDL overlap with dn_exl3).
//          - LO=1 (default): branchless `uint4 s_sx[8][32]` (4 KB SMEM, 1 LDS.128/tile, 2x 8-tile phases with L2 prefetch of
//            block 1, separate `ch_hi`/`ch_lo` accumulators per 8-tile block so `lo` is never truncated by `hi` in Tensor Core
//            accumulation), ZERO `ws.x_lo` (-11.1 MB/phase), ZERO `kMaxLoGrid` T=8 cap, ZERO `if (R <= 4)` inner branch!
//          - LO=0: uninterrupted 16-tile pipeline across 2 H128 blocks (`uint2 s_sx[16][32]`, 4 KB SMEM).
//       2. `gu_mid_kernel`: 1 warp (32 thr, 0 barriers), vectorized 4-channel contiguous (`4*lane + j`): pre-wait `uint2` (`LDG.64`)
//          `svg/svu/su_dn` preload, 16 `float4` (`LDG.128`) serial `part_gu` reduction (0..7), `had128_core`, SwiGLU, per-128-block
//          2^ex power-of-2 scale + [-65504, 65504] clamp + hi/lo split (the numerics of `mid_pack_core_coalesced`), SMEM-transposed 1-op
//          coalesced `STG.128`/`STG.64` to `xfd`.
//       3. `dn_exl3_kernel`: 2 warps (64 thr = 2 tj = 32 rows/CTA), S_dn = 4 (128 K = 8 tiles/CTA), 2,048 CTAs @ T=1 (0.75 waves,
//          16 CTAs/SM = 2,720 resident), pre-wait c=0..3 weight preload, separate `ch_hi`/`ch_lo` at LO=1, 0 atomics, 0 MEMBAR.
//       4. `dn_epi_kernel`: 1 warp (32 thr, 0 barriers), vectorized 4-channel contiguous (`4*lane + j`): pre-wait `uint2` `svd`
//          preload, 4 `float4` (`LDG.128`) serial `part_dn` reduction (0..3), `had128_core`, coalesced `float4` (`STG.128`) `parts`.
//   - `K = 5, 6, 7` 2-LDG + 1-SHFL tile loader: loads `(w_i+1, w_i+2)` directly (33% fewer L1TEX loads/sectors, `KRaw = u32[2]`),
//     recovers `w_i` via 1 `SEL` + 1 `SHFL` from `(lane-1)&31` (exact across all 96 lanes, 0 SMEM bank conflicts).
//   - `n_groups[phase]` early exit in all 4 kernels (`GROUPS=true`, preserves arbitrary group order & PDL wait/trigger on empty phases).
//   - Workspace (~4.20 MB for BOTH LO=0 and LO=1): zero atomics, zero counters, ZERO `cudaMemset` ever required; CUDA graph safe.
#pragma once
#include "x2_base.cuh"
#include <algorithm>
#include <type_traits>

#ifndef X2_USE_LO
#define X2_USE_LO 1
#endif

// Blocks of a product kernel that an SM keeps. Below compute capability 9.0 the compiler needs more registers for the same source: with the 64 a thread
// that 16 blocks leave, the gate / up kernel kept 140 bytes of every thread in the card's memory. 12 blocks have 80. The slices of a launch are the same.
#ifndef X2_MINB_GEMV
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define X2_MINB_GEMV 12
#else
#define X2_MINB_GEMV 16
#endif
#endif

#ifndef X2_SEP_LO_ACC
#define X2_SEP_LO_ACC 1
#endif

namespace x2 {
constexpr bool kUseLo = (X2_USE_LO != 0);
constexpr bool kSepLoAcc = (X2_USE_LO != 0) && (X2_SEP_LO_ACC != 0);
constexpr int kHidden = 2048, kInter = 512, kMaxExperts = 256, kMaxTopk = 8, kMaxRows = 8, kMaxEntries = 64;
constexpr int kMaxRowsWide = 64;   // groups mode: rows of a window planned in 8-row tiles (cache/expert_pool.hpp kPoolMaxRows)
constexpr int kMinK = 2, kMaxK = 8;
constexpr int kGuGroups = kInter / 128, kDnGroups = kHidden / 128;   // 4, 16
constexpr int kGuTiles = kHidden / 16, kDnTiles = kInter / 16;       // 128, 32
constexpr int kGuOutTiles = kInter / 16, kDnOutTiles = kHidden / 16; // 32, 128
constexpr int kSGu = 8;                                              // 256 K (2 Hadamard blocks = 16 tiles) per gu CTA
constexpr int kSDn = 4;                                              // 128 K (1 Hadamard block  =  8 tiles) per dn CTA
constexpr int kGemvWarps = 2;                                        // 2 adjacent tj = 32 output rows per CTA
constexpr int kGemvThreads = kGemvWarps * 32;                        // 64 threads/CTA -> 16 CTAs/SM = 32 warps/SM
constexpr int kEpiThreads = 32;                                      // 1 warp/CTA -> 0 barriers, 0 idle warps
constexpr int kGuPairs = kGuOutTiles / kGemvWarps;                   // 16
constexpr int kDnPairs = kDnOutTiles / kGemvWarps;                   // 64
constexpr int kGuBlocksPerExp = kGuPairs * 2 * kSGu;                 // 256 (2,048 CTAs @ T=1 -> 12/13 = 92.3% SM balance)
constexpr int kDnBlocksPerExp = kDnPairs * kSDn;                     // 256 (2,048 CTAs @ T=1 -> 12/13 = 92.3% SM balance)

using XRec = typename std::conditional<kUseLo, uint4, uint2>::type;
constexpr int kXRecBytes = (int)sizeof(XRec);

__device__ __forceinline__ int sx_swizzle_u2(int c) { return (c & 1) | ((c & 6) << 1); }

// One expert as the device table holds it: trellis, suh, svh of gate, up, down, and each K (0 = not EXL3 here).
struct __align__(16) ExpertRec
{
    uint64_t p[9];       // {trellis, suh, svh} x {gate, up, down}
    int32_t k[3];        // bits per weight of gate, up, down (0: not EXL3)
    int32_t pad[3];
};
static_assert(sizeof(ExpertRec) == 96, "expert record");

// Engine blob header (64 B): mode 3 = EXL3 (1 coded, 2 lossless Dict3B).
constexpr uint32_t kBlobMagic = 0x334C5845u;   // "EXL3"
constexpr uint32_t kBlobMode = 3u;
struct Exl3BlobHdr
{
    uint32_t magic;
    uint32_t mode;
    uint32_t K;
    uint32_t nmat;        // 2 (gate, up) or 1 (down)
    uint32_t off_tr[2];
    uint32_t off_su[2];
    uint32_t off_sv[2];
    uint32_t pad[6];
};
static_assert(sizeof(Exl3BlobHdr) == 64, "blob header");

// Planner group matching bfuzed::ExpertGroup (sizeof == 32).
struct GroupIn
{
    const uint8_t* gu;
    const uint8_t* dn;
    uint8_t row_mask;
    uint8_t phase;
    uint8_t codec;
    uint8_t tile;        // rows 8 * tile .. 8 * tile + 7 of the window (0 in a window of <= 8 rows)
    uint8_t slot_k[8];
};
static_assert(sizeof(GroupIn) == 32, "group record");

struct __align__(16) ResolvedUnit
{
    uint64_t p[9];       // {tr, su, sv} x {gate, up, down}
    int32_t k[3];        // active K (0 if masked off or not EXL3)
    int32_t pok, dok;    // true if valid EXL3 before applying masks
    int32_t n;           // R in 1..8 (0 = invalid / inactive unit)
    int32_t ent[8];
    int32_t pad[2];
};
static_assert(sizeof(ResolvedUnit) == 144, "resolved unit");

// Workspace (~4.20 MB for BOTH LO=0 and LO=1; zero atomics, zero counters, zero cudaMemset needed ever).
struct Ws
{
    ResolvedUnit* units = nullptr; // [kMaxEntries] (only written at T>1 in ids mode)
    int32_t* n_units = nullptr;    // [1]
    float* part_gu = nullptr;      // [kMaxEntries][2][kSGu][kInter]    (2.0 MB, L2)
    float* part_dn = nullptr;      // [kMaxEntries][kSDn][kHidden]      (2.0 MB, L2)
    uint8_t* xfd = nullptr;        // [kMaxEntries][32][4][kXRecBytes]  (64/128 KB, L2)
    int32_t* esc_d = nullptr;      // [kMaxEntries][4]                  (1 KB, L2)
    float* hbuf = nullptr;         // [kMaxEntries][512]                (128 KB, optional store_h)
};
constexpr size_t kPartGuFloats = (size_t)kMaxEntries * 2 * kSGu * kInter;
constexpr size_t kPartDnFloats = (size_t)kMaxEntries * kSDn * kHidden;
constexpr size_t kXfdBytes = (size_t)kMaxEntries * kDnTiles * 4 * kXRecBytes;
constexpr size_t kHbufFloats = (size_t)kMaxEntries * kInter;
constexpr int kEscDInts = kMaxEntries * kGuGroups;

// The workspace in chunks of one 8-row tile: entry ent (= row * 8 + slot of the window) lives in chunk ent >> 6 (its row's tile), at entry
// ent & 63 of the 64-entry layout (layout() below); a window of <= 8 rows uses chunk 0 only, the layout it always had. So no address
// depends on the workspace's capacity, and phases 0 and 1 share one workspace (they own disjoint entries).
constexpr size_t ws_align(size_t n) { return (n + 255) & ~size_t(255); }
constexpr size_t kChunkBytes = ws_align(144 * (size_t)kMaxEntries) + ws_align(sizeof(int32_t)) + ws_align(kPartGuFloats * sizeof(float)) +
                               ws_align(kPartDnFloats * sizeof(float)) + ws_align(kXfdBytes) + ws_align(sizeof(int32_t) * kEscDInts) +
                               ws_align(kHbufFloats * sizeof(float));
template <class P>
__device__ __forceinline__ P* ws_ent(P* base, int ent, size_t per_ent)
{
    using B = typename std::conditional<std::is_const<P>::value, const uint8_t, uint8_t>::type;
    return reinterpret_cast<P*>(reinterpret_cast<B*>(base) + (size_t)(ent >> 6) * kChunkBytes) + (size_t)(ent & 63) * per_ent;
}

// ------------------------------------------------------------------------------------------------------------------
// Validation & aligned scale load helpers
// ------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ bool mat_ok(const ExpertRec* __restrict__ row, int p)
{
    const uint64_t t = __ldg(&row->p[p * 3]);
    const uint64_t su = __ldg(&row->p[p * 3 + 1]);
    const uint64_t sv = __ldg(&row->p[p * 3 + 2]);
    return t != 0 && su != 0 && sv != 0 && (t & 15u) == 0 && (su & 1u) == 0 && (sv & 1u) == 0;
}
__device__ __forceinline__ bool pair_ok(const ExpertRec* __restrict__ row)
{
    const int k0 = __ldg(&row->k[0]), k1 = __ldg(&row->k[1]);
    return k0 == k1 && k0 >= kMinK && k0 <= kMaxK && mat_ok(row, 0) && mat_ok(row, 1);
}
__device__ __forceinline__ bool down_ok(const ExpertRec* __restrict__ row)
{
    const int k2 = __ldg(&row->k[2]);
    return k2 >= kMinK && k2 <= kMaxK && mat_ok(row, 2);
}
__device__ __forceinline__ bool blob_ok(const uint8_t* b, uint32_t nmat, uint32_t& K)
{
    if (b == nullptr || (reinterpret_cast<uintptr_t>(b) & 15u) != 0) return false;
    const Exl3BlobHdr* h = reinterpret_cast<const Exl3BlobHdr*>(b);
    const uint4 w = __ldg(reinterpret_cast<const uint4*>(h));
    if (w.x != kBlobMagic || w.y != kBlobMode || w.w != nmat || w.z < (uint32_t)kMinK || w.z > (uint32_t)kMaxK) return false;
    K = w.z;
    return true;
}
__device__ __forceinline__ uint64_t blob_ptr(const uint8_t* b, uint32_t off) { return (uint64_t)(uintptr_t)(b + off); }

__device__ __forceinline__ void load_half4_scaled(const uint16_t* base, int lane, float scale, float (&out)[4])
{
    const uint16_t* p = base + 4 * lane;
    if ((reinterpret_cast<uintptr_t>(base) & 7u) == 0u)
    {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(p));
        out[0] = __fmul_rn(bits_to_float((uint16_t)(raw.x & 0xFFFFu)), scale);
        out[1] = __fmul_rn(bits_to_float((uint16_t)(raw.x >> 16)), scale);
        out[2] = __fmul_rn(bits_to_float((uint16_t)(raw.y & 0xFFFFu)), scale);
        out[3] = __fmul_rn(bits_to_float((uint16_t)(raw.y >> 16)), scale);
    }
    else
    {
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = __fmul_rn(bits_to_float(__ldg(p + j)), scale);
    }
}

// ------------------------------------------------------------------------------------------------------------------
// EXL3 MUL1 tile loaders & decoders:
//   K = 2, 3 : 2 direct LDG.32 (Raw = u32[2]), 0 SHFL
//   K = 4    : 1 coalesced LDG.32 (Raw = u32[1]) + 1 SHFL + 1 fshl
//   K = 5,6,7: 2 direct LDG.32 of (w_i+1, w_i+2) (Raw = u32[2], 33% fewer L1TEX loads, -4 pipe regs) + 1 SEL + 1 SHFL
//   K = 8    : 1 coalesced LDG.64 (Raw = u32[2]) + 1 SHFL + 2 PRMT
// ------------------------------------------------------------------------------------------------------------------
template <int K>
struct KRaw
{
    uint32_t w[(K == 4) ? 1 : 2];
};

template <int K>
struct KSetup
{
    // Packed into ONE 32-bit register: bits [0..5]=w0, [6..11]=w1, [18..22]=o
    uint32_t p;
    __device__ __forceinline__ int widx(int i) const { return (int)((p >> (i * 6)) & 63u); }
    __device__ __forceinline__ unsigned o() const { return (p >> 18) & 31u; }
};

// The lane's words and bit offset (bz::trellis::make_lane_setup) in the packed register. The loader reads the words that are loaded directly:
// K = 2, 3 the two words from the lane's first word, K = 5..7 the second and third word (the first one comes from the neighbouring lane in
// k_decode_raw); K = 4 and 8 read by lane number and need no index.
template <int K>
__device__ __forceinline__ void k_setup(int lane, KSetup<K>& s)
{
    const bz::trellis::LaneSetup<K> ls = bz::trellis::make_lane_setup<K>(lane);
    const uint32_t first = (K <= 3) ? (uint32_t)ls.word0 : (uint32_t)ls.word1;
    const uint32_t second = (K <= 3) ? (uint32_t)ls.word1 : (uint32_t)ls.word2;
    s.p = first | (second << 6) | (ls.bit_off << 18);
}

template <int K>
__device__ __forceinline__ void k_load_raw(const uint32_t* tile, int lane, const KSetup<K>& s, uint64_t pol, KRaw<K>& r)
{
    if constexpr (K == 8)
    {
        const uint2 v = ld_stream_u64(reinterpret_cast<const uint2*>(tile) + lane, pol);
        r.w[0] = v.x;
        r.w[1] = v.y;
    }
    else if constexpr (K == 4)
    {
        r.w[0] = ld_stream_u32(tile + lane, pol);
    }
    else
    {
        r.w[0] = ld_stream_u32(tile + s.widx(0), pol);
        r.w[1] = ld_stream_u32(tile + s.widx(1), pol);
    }
}

// The three consecutive ring words of the lane (bz::trellis::LaneRawWords) from the loaded ones, then the 8 windows -> fp16 pairs in the
// m16n8k16 register order. K = 4 and 8: the first word is the previous lane's last loaded word (the lanes' spans tile the ring in lane
// order); K = 5..7: the previous lane's word that is this lane's first word is its second loaded word when its bit offset carries
// over (offset >= 64 - 8K), else its first loaded word.
template <int K>
__device__ __forceinline__ void k_decode_raw(const KRaw<K>& r, int lane, const KSetup<K>& s, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3)
{
    constexpr uint32_t kFull = 0xFFFFFFFFu;
    bz::trellis::LaneRawWords raw;
    uint32_t bit_off;
    if constexpr (K == 4)
    {
        raw.r1 = r.w[0];
        raw.r0 = __shfl_sync(kFull, raw.r1, (lane - 1) & 31);
        raw.r2 = 0u;
        bit_off = 20u;
    }
    else if constexpr (K == 8)
    {
        raw.r1 = r.w[0];
        raw.r2 = r.w[1];
        raw.r0 = __shfl_sync(kFull, raw.r2, (lane - 1) & 31);
        bit_off = 24u;
    }
    else if constexpr (K <= 3)
    {
        raw.r0 = r.w[0];
        raw.r1 = r.w[1];
        raw.r2 = 0u;
        bit_off = s.o();
    }
    else
    {
        bit_off = s.o();
        raw.r1 = r.w[0];
        raw.r2 = r.w[1];
        const uint32_t send = (bit_off >= (uint32_t)(64 - 8 * K)) ? r.w[1] : r.w[0];
        raw.r0 = __shfl_sync(kFull, send, (lane - 1) & 31);
    }
    bz::trellis::decode_lane_mma_from_bit<K>(raw, bit_off, a0, a1, a2, a3);
}

__device__ __forceinline__ XRec zero_xrec()
{
#if X2_USE_LO
    return make_uint4(0u, 0u, 0u, 0u);
#else
    return make_uint2(0u, 0u);
#endif
}

// ------------------------------------------------------------------------------------------------------------------
// Vectorized contiguous (4*lane + j) mid_pack -> SMEM transpose -> ONE coalesced STG.64 (LO=0) / STG.128 (LO=1)!
// Numerics: per-128-block 2^ex scale, clamp to [-65504, 65504], hi/lo fp16 split; the scale is undone exactly in fp32 at the accumulator.
// ------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void mid_pack_core_coalesced(const float (&su_dn)[4], uint8_t* xfd, int32_t* esc_d, int ent, int grp,
                                                        int lane, const float (&h4)[4], XRec (&s_xfd)[32])
{
    float v[4] = {__fmul_rn(h4[0], su_dn[0]), __fmul_rn(h4[1], su_dn[1]), __fmul_rn(h4[2], su_dn[2]), __fmul_rn(h4[3], su_dn[3])};
    had128_core(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], kInvSqrt128);
    const int ex = block_exp(warp_max(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])))));
    const float sx = pow2f(ex);
    if (lane == 0) ws_ent(esc_d, ent, kGuGroups)[grp] = ex;
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = fminf(fmaxf(__fmul_rn(v[j], sx), -65504.f), 65504.f);

    const __half h0 = __float2half_rn(v[0]), h1 = __float2half_rn(v[1]);
    const __half h2 = __float2half_rn(v[2]), h3 = __float2half_rn(v[3]);
    const int ti_l = lane >> 2;
    const int hs = (lane >> 1) & 1;
    const int m2 = (lane & 1) * 2;
    uint32_t* dst0 = reinterpret_cast<uint32_t*>(&s_xfd[ti_l * 4 + m2]);
    uint32_t* dst1 = reinterpret_cast<uint32_t*>(&s_xfd[ti_l * 4 + m2 + 1]);
    dst0[hs] = pack_halves(h0, h1);
    dst1[hs] = pack_halves(h2, h3);
#if X2_USE_LO
    const __half l0 = __float2half_rn(v[0] - __half2float(h0)), l1 = __float2half_rn(v[1] - __half2float(h1));
    const __half l2 = __float2half_rn(v[2] - __half2float(h2)), l3 = __float2half_rn(v[3] - __half2float(h3));
    dst0[2 + hs] = pack_halves(l0, l1);
    dst1[2 + hs] = pack_halves(l2, l3);
#endif
    __syncwarp();
    XRec* dst = reinterpret_cast<XRec*>(ws_ent(xfd, ent, (size_t)kDnTiles * 4 * kXRecBytes)) + (size_t)grp * 8 * 4;
    dst[lane] = s_xfd[lane];
}

// ------------------------------------------------------------------------------------------------------------------
// Kernel arguments & O(1) unit resolution (0 extra kernel at T=1 & in groups mode; 1-CTA packer at T>1 ids mode)
// ------------------------------------------------------------------------------------------------------------------
struct KernelArgs
{
    const ExpertRec* table;
    const int32_t* ids;
    const GroupIn* groups;
    const int32_t* n_groups;
    const float* x;             // [T][2048] fp32
    float* parts;               // [T*topk][2048] fp32
    uint16_t* mid_hi;           // optional bf16 [T*8][512] for half-EXL3 experts
    float* hout;                // optional fp32 [T*8][512] (store_h)
    ResolvedUnit* units;        // [64] (used only when !GROUPS && use_packed_units)
    int32_t* n_units;           // [1]
    float* part_gu;             // [64][2][8][512]
    float* part_dn;             // [64][4][2048]
    uint8_t* xfd;               // [64][32][4][kXRecBytes]
    int32_t* esc_d;             // [64][4]
    int n_expert, rows, topk, n, phase, total_blocks;
    unsigned pair_mask, down_mask;
    int mid_round, dn_preload, mid_preload, use_packed_units;
};

// 1-CTA unit packer (ONLY launched for ids mode when T > 1 -> builds ws.units[] once in ~0.7 us)
__global__ void __launch_bounds__(64, 1) pack_units_ids_kernel(const __grid_constant__ KernelArgs a)
{
    __shared__ int s_ids[kMaxEntries];
    __shared__ int s_head[kMaxEntries];

    const int tid = (int)threadIdx.x;
    pdl_wait();

    int e = (tid < a.n) ? __ldg(a.ids + tid) : -1;
    if ((uint32_t)e >= (uint32_t)a.n_expert) e = -1;
    s_ids[tid] = e;
    __syncthreads();

    int is_head = 0;
    if (e >= 0)
    {
        int occ = 0;
        for (int j = 0; j < tid; ++j) occ += (s_ids[j] == e) ? 1 : 0;
        is_head = ((occ & 7) == 0) ? 1 : 0;
    }
    s_head[tid] = is_head;
    __syncthreads();

    int ui = 0, nu = 0;
    for (int j = 0; j < a.n; ++j)
    {
        nu += s_head[j];
        ui += (j < tid) ? s_head[j] : 0;
    }
    if (is_head)
    {
        ResolvedUnit* u = a.units + ui;
        int R = 0;
        for (int j = tid; j < a.n && R < kMaxRows; ++j)
            if (s_ids[j] == e) u->ent[R++] = j;
        const int e0 = u->ent[0];
        for (int r = R; r < kMaxRows; ++r) u->ent[r] = e0;
        u->n = R;
        const ExpertRec* row = a.table + e;
        const bool pok = pair_ok(row), dok = down_ok(row);
        const int k0 = pok ? __ldg(&row->k[0]) : 0;
        const int k2 = dok ? __ldg(&row->k[2]) : 0;
        const int kg = (pok && ((a.pair_mask >> k0) & 1u)) ? k0 : 0;
        const int kd = (dok && ((a.down_mask >> k2) & 1u)) ? k2 : 0;
        u->pok = pok ? 1 : 0;
        u->dok = dok ? 1 : 0;
        u->k[0] = kg; u->k[1] = kg; u->k[2] = kd;
#pragma unroll
        for (int i = 0; i < 6; ++i) u->p[i] = kg ? __ldg(&row->p[i]) : 0ull;
#pragma unroll
        for (int i = 6; i < 9; ++i) u->p[i] = dok ? __ldg(&row->p[i]) : 0ull;
    }
    if (tid == 0) *a.n_units = nu;
    __syncthreads();
    pdl_trigger();
}

// Warp 0 O(1) resolver into `s_un`:
template <bool GROUPS>
__device__ __forceinline__ void resolve_unit_warp0(const KernelArgs& a, int u_idx, int lane, ResolvedUnit& s_un)
{
    if constexpr (!GROUPS)
    {
        if (a.use_packed_units)
        {
            const int nu = __ldg(a.n_units);
            if (u_idx >= nu)
            {
                if (lane == 0) { s_un.n = 0; s_un.k[0] = s_un.k[1] = s_un.k[2] = 0; s_un.pok = s_un.dok = 0; }
                return;
            }
            if (lane < 9)
                reinterpret_cast<uint4*>(&s_un)[lane] = __ldg(reinterpret_cast<const uint4*>(a.units + u_idx) + lane);
            return;
        }
        const int n = a.n;
        int e = (lane < n) ? __ldg(a.ids + lane) : -1;
        if ((uint32_t)e >= (uint32_t)a.n_expert) e = -1;
        bool is_head = (e >= 0);
        for (int j = 0; j < n; ++j)
        {
            const int ej = __shfl_sync(0xFFFFFFFFu, e, j);
            if (j < lane && ej == e) is_head = false;
        }
        const uint32_t m = __ballot_sync(0xFFFFFFFFu, is_head);
        const int head_idx = (u_idx < __popc(m)) ? (int)__fns(m, 0u, (unsigned)(u_idx + 1)) : -1;
        if (head_idx < 0)
        {
            if (lane == 0) { s_un.n = 0; s_un.k[0] = s_un.k[1] = s_un.k[2] = 0; s_un.pok = s_un.dok = 0; }
            return;
        }
        const int eid = __shfl_sync(0xFFFFFFFFu, e, head_idx);
        const uint32_t mm = __ballot_sync(0xFFFFFFFFu, lane >= head_idx && lane < n && e == eid);
        if (lane == 0)
        {
            int R = 0;
            uint32_t tm = mm;
            while (tm && R < kMaxRows) { const int b = __ffs(tm) - 1; s_un.ent[R++] = b; tm &= tm - 1u; }
            for (int r = R; r < kMaxRows; ++r) s_un.ent[r] = s_un.ent[0];
            s_un.n = R;
            const ExpertRec* row = a.table + eid;
            const bool pok = pair_ok(row), dok = down_ok(row);
            const int k0 = pok ? __ldg(&row->k[0]) : 0;
            const int k2 = dok ? __ldg(&row->k[2]) : 0;
            const int kg = (pok && ((a.pair_mask >> k0) & 1u)) ? k0 : 0;
            const int kd = (dok && ((a.down_mask >> k2) & 1u)) ? k2 : 0;
            s_un.pok = pok ? 1 : 0;
            s_un.dok = dok ? 1 : 0;
            s_un.k[0] = kg; s_un.k[1] = kg; s_un.k[2] = kd;
#pragma unroll
            for (int i = 0; i < 6; ++i) s_un.p[i] = kg ? __ldg(&row->p[i]) : 0ull;
#pragma unroll
            for (int i = 6; i < 9; ++i) s_un.p[i] = dok ? __ldg(&row->p[i]) : 0ull;
        }
    }
    else
    {
        // Note: caller already early-exited if u_idx >= n_groups[phase] (safe for arbitrary group order!).
        uint32_t vm = 0u;
        int rb = 0;   // first window row of the group's 8-row tile
        int gid = -1;
        if (a.rows <= kMaxRows)
        {
            const int ng = __ldg(a.n_groups) + __ldg(a.n_groups + 1);
            vm = (1u << (unsigned)a.rows) - 1u;
            const bool a_ok = (lane < ng) && (__ldg(&a.groups[lane].phase) == a.phase) &&
                              ((__ldg(&a.groups[lane].row_mask) & vm) != 0u);
            const bool b_ok = (lane + 32 < ng) && (__ldg(&a.groups[lane + 32].phase) == a.phase) &&
                              ((__ldg(&a.groups[lane + 32].row_mask) & vm) != 0u);
            const uint32_t ma = __ballot_sync(0xFFFFFFFFu, a_ok);
            const uint32_t mb = __ballot_sync(0xFFFFFFFFu, b_ok);
            const int na = __popc(ma);
            if (u_idx < na)
                gid = (int)__fns(ma, 0u, (unsigned)(u_idx + 1));
            else
            {
                const int rem = u_idx - na;
                if (rem < __popc(mb)) gid = 32 + (int)__fns(mb, 0u, (unsigned)(rem + 1));
            }
        }
        else
        {
            // a window of more than 8 rows (the wide plan): the plan's layout read directly, phase 0 at [0, n_groups[0]) and phase 1 after
            // it; the group computes the rows 8 * tile .. 8 * tile + 7 of the window
            const int g_id = (a.phase != 0 ? __ldg(a.n_groups) : 0) + u_idx;
            rb = (int)__ldg(&a.groups[g_id].tile) * 8;
            const int rest = a.rows - rb;
            vm = rest >= 8 ? 0xFFu : (rest > 0 ? ((1u << (unsigned)rest) - 1u) : 0u);
            if (__ldg(&a.groups[g_id].phase) == a.phase && (__ldg(&a.groups[g_id].row_mask) & vm) != 0u) gid = g_id;
        }

        if (lane == 0)
        {
            if (gid < 0)
            {
                s_un.n = 0; s_un.k[0] = s_un.k[1] = s_un.k[2] = 0; s_un.pok = s_un.dok = 0;
                return;
            }
            const GroupIn* g = a.groups + gid;
            const uint8_t* gb = g->gu;
            const uint8_t* db = g->dn;
            uint32_t Kg = 0u, Kd = 0u;
            const bool pok = blob_ok(gb, 2u, Kg);
            const bool dok = blob_ok(db, 1u, Kd);
            const int kg = (pok && ((a.pair_mask >> Kg) & 1u)) ? (int)Kg : 0;
            const int kd = (dok && ((a.down_mask >> Kd) & 1u)) ? (int)Kd : 0;
            s_un.pok = pok ? 1 : 0;
            s_un.dok = dok ? 1 : 0;
            s_un.k[0] = kg; s_un.k[1] = kg; s_un.k[2] = kd;
#pragma unroll
            for (int i = 0; i < 9; ++i) s_un.p[i] = 0ull;
            if (kg)
            {
                const Exl3BlobHdr* h = reinterpret_cast<const Exl3BlobHdr*>(gb);
#pragma unroll
                for (int m = 0; m < 2; ++m)
                {
                    s_un.p[m * 3 + 0] = blob_ptr(gb, __ldg(&h->off_tr[m]));
                    s_un.p[m * 3 + 1] = blob_ptr(gb, __ldg(&h->off_su[m]));
                    s_un.p[m * 3 + 2] = blob_ptr(gb, __ldg(&h->off_sv[m]));
                }
            }
            if (dok)
            {
                const Exl3BlobHdr* h = reinterpret_cast<const Exl3BlobHdr*>(db);
                s_un.p[6] = blob_ptr(db, __ldg(&h->off_tr[0]));
                s_un.p[7] = blob_ptr(db, __ldg(&h->off_su[0]));
                s_un.p[8] = blob_ptr(db, __ldg(&h->off_sv[0]));
            }
            const uint32_t rm = __ldg(&g->row_mask) & vm;
            int R = 0;
            for (int r = 0; r < kMaxRows; ++r)
                if ((rm >> r) & 1u) s_un.ent[R++] = (rb + r) * kMaxTopk + (int)__ldg(&g->slot_k[r]);
            for (int r = R; r < kMaxRows; ++r) s_un.ent[r] = s_un.ent[0];
            s_un.n = R;
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------
// Kernel 1: Gate/Up 32-row x 256-K slice GEMV (`S_gu = 8`, 2 warps = 2 `tj`, 2,048 CTAs @ T=1 -> 0.75 waves, 2,720 res)
//   - LO=1 (default): `uint4 s_sx[8][32]` (4,096 B, branchless 1x LDS.128, separate ch_hi/ch_lo, ZERO ws.x_lo & ZERO cap!)
//   - LO=0:           `uint2 s_sx[16][32]` (4,096 B, uninterrupted 16-tile ring across both Hadamard blocks!)
// ------------------------------------------------------------------------------------------------------------------
#if !X2_USE_LO
__device__ __forceinline__ void gu_pack_2blks(const KernelArgs& a, const ResolvedUnit& un, int p, int slice,
                                              uint2 (&s_sx)[16][32], float (&s_fs)[2][8], int warp, int lane)
{
    const uint16_t* su = reinterpret_cast<const uint16_t*>((uintptr_t)un.p[p * 3 + 1]);
    const bool topk8 = (a.topk == 8);
    const int R = un.n;
    const int n_jobs = 2 * R;
    const int ti_in_blk = lane >> 2;
    const int sw = sx_swizzle_u2(ti_in_blk);
    const int hs = (lane >> 1) & 1;
    const int m2 = (lane & 1) * 2;

    for (int job = warp; job < n_jobs; job += kGemvWarps)
    {
        const int bi = job & 1;
        const int r = job >> 1;
        const int blk = slice * 2 + bi;
        const int col_base = blk * 128 + lane * 4;

        float su_v[4];
        load_half4_scaled(su + blk * 128, lane, 1.f, su_v);

        const int ent = un.ent[r];
        const int row_i = topk8 ? (ent >> 3) : (ent / a.topk);
        const float4 xv = __ldg(reinterpret_cast<const float4*>(a.x + (size_t)row_i * kHidden + col_base));
        float v[4] = {__fmul_rn(xv.x, su_v[0]), __fmul_rn(xv.y, su_v[1]), __fmul_rn(xv.z, su_v[2]), __fmul_rn(xv.w, su_v[3])};
        had128_core(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], kInvSqrt128);
        const int ex = block_exp(warp_max(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])))));
        const float sx_sc = pow2f(ex);
        if (lane == 0) s_fs[bi][r] = pow2f(-ex);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = fminf(fmaxf(__fmul_rn(v[j], sx_sc), -65504.f), 65504.f);
        const __half h0 = __float2half_rn(v[0]), h1 = __float2half_rn(v[1]);
        const __half h2 = __float2half_rn(v[2]), h3 = __float2half_rn(v[3]);
        const int ti_l = bi * 8 + ti_in_blk;
        const int base_idx = r * 4 + m2;
        uint32_t* dst0 = reinterpret_cast<uint32_t*>(&s_sx[ti_l][base_idx ^ sw]);
        uint32_t* dst1 = reinterpret_cast<uint32_t*>(&s_sx[ti_l][(base_idx + 1) ^ sw]);
        dst0[hs] = pack_halves(h0, h1);
        dst1[hs] = pack_halves(h2, h3);
    }
}

template <int K>
__device__ __forceinline__ void gu_slice_mma_k(const uint32_t* trellis, int ti_base, int tj, int R,
                                               const uint2 (&s_sx)[16][32], const float (&s_fs)[2][8],
                                               float (&acc)[4], int lane, int mm)
{
    constexpr int NW = bz::trellis::TileSpec<K>::kWordsPerTile;
    constexpr size_t kTileStride = (size_t)kGuOutTiles * NW;
    constexpr int kP = 4;
    constexpr int kQ = 16 / kP;
    constexpr int kQHalf = 8 / kP;
    const uint64_t pol = evict_first_policy();
    const int col = lane >> 2;
    KSetup<K> ks;
    k_setup<K>(lane, ks);

    const uint32_t* tile0 = trellis + ((size_t)ti_base * kGuOutTiles + (size_t)tj) * NW;
    KRaw<K> pipe[kP];
#pragma unroll
    for (int u = 0; u < kP; ++u)
        k_load_raw<K>(tile0 + (size_t)u * kTileStride, lane, ks, pol, pipe[u]);

    acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
    float ch[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int q = 0; q < kQ; ++q)
    {
        const int base = q * kP;
#pragma unroll
        for (int u = 0; u < kP; ++u)
        {
            const int c = base + u;
            uint32_t a0, a1, a2, a3;
            k_decode_raw<K>(pipe[u], lane, ks, a0, a1, a2, a3);
            if (q < kQ - 1) k_load_raw<K>(tile0 + (size_t)(c + kP) * kTileStride, lane, ks, pol, pipe[u]);
            const int sw = sx_swizzle_u2(c & 7);
            const uint2 xh = (col < R) ? s_sx[c][lane ^ sw] : make_uint2(0u, 0u);
            mma_16816(ch, a0, a1, a2, a3, xh.x, xh.y);
        }
        if (q == kQHalf - 1 || q == kQ - 1)
        {
            const int bi = (q == kQ - 1) ? 1 : 0;
            const float fs0 = (2 * mm < R) ? s_fs[bi][2 * mm] : 1.f;
            const float fs1 = (2 * mm + 1 < R) ? s_fs[bi][2 * mm + 1] : 1.f;
            acc[0] = __fadd_rn(acc[0], __fmul_rn(ch[0], fs0));
            acc[1] = __fadd_rn(acc[1], __fmul_rn(ch[1], fs1));
            acc[2] = __fadd_rn(acc[2], __fmul_rn(ch[2], fs0));
            acc[3] = __fadd_rn(acc[3], __fmul_rn(ch[3], fs1));
            ch[0] = ch[1] = ch[2] = ch[3] = 0.f;
        }
    }
}
#else
__device__ __forceinline__ void gu_pack_1blk_lo(const KernelArgs& a, const ResolvedUnit& un, int p, int blk,
                                                uint4 (&s_sx)[8][32], float (&s_fs)[8], int warp, int lane)
{
    const uint16_t* su = reinterpret_cast<const uint16_t*>((uintptr_t)un.p[p * 3 + 1]);
    const bool topk8 = (a.topk == 8);
    const int R = un.n;
    const int ti_in_blk = lane >> 2;
    const int sw = sx_swizzle_u2(ti_in_blk);
    const int hs = (lane >> 1) & 1;
    const int m2 = (lane & 1) * 2;
    const int col_base = blk * 128 + lane * 4;

    if (warp < R)
    {
        float su_v[4];
        load_half4_scaled(su + blk * 128, lane, 1.f, su_v);
        for (int r = warp; r < R; r += kGemvWarps)
        {
            const int ent = un.ent[r];
            const int row_i = topk8 ? (ent >> 3) : (ent / a.topk);
            const float4 xv = __ldg(reinterpret_cast<const float4*>(a.x + (size_t)row_i * kHidden + col_base));
            float v[4] = {__fmul_rn(xv.x, su_v[0]), __fmul_rn(xv.y, su_v[1]), __fmul_rn(xv.z, su_v[2]), __fmul_rn(xv.w, su_v[3])};
            had128_core(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], kInvSqrt128);
            const int ex = block_exp(warp_max(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])))));
            const float sx_sc = pow2f(ex);
            if (lane == 0) s_fs[r] = pow2f(-ex);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = fminf(fmaxf(__fmul_rn(v[j], sx_sc), -65504.f), 65504.f);
            const __half h0 = __float2half_rn(v[0]), h1 = __float2half_rn(v[1]);
            const __half h2 = __float2half_rn(v[2]), h3 = __float2half_rn(v[3]);
            const __half l0 = __float2half_rn(v[0] - __half2float(h0)), l1 = __float2half_rn(v[1] - __half2float(h1));
            const __half l2 = __float2half_rn(v[2] - __half2float(h2)), l3 = __float2half_rn(v[3] - __half2float(h3));
            const int base_idx = r * 4 + m2;
            uint32_t* dst0 = reinterpret_cast<uint32_t*>(&s_sx[ti_in_blk][base_idx ^ sw]);
            uint32_t* dst1 = reinterpret_cast<uint32_t*>(&s_sx[ti_in_blk][(base_idx + 1) ^ sw]);
            dst0[hs] = pack_halves(h0, h1);
            dst1[hs] = pack_halves(h2, h3);
            dst0[2 + hs] = pack_halves(l0, l1);
            dst1[2 + hs] = pack_halves(l2, l3);
        }
    }
}

template <int K>
__device__ __forceinline__ void gu_blk8_mma_k_lo(const uint32_t* trellis, int ti_base, int tj, int R,
                                                 const uint4 (&s_sx)[8][32], const float (&s_fs)[8],
                                                 float (&acc)[4], int lane, int mm)
{
    constexpr int NW = bz::trellis::TileSpec<K>::kWordsPerTile;
    constexpr size_t kTileStride = (size_t)kGuOutTiles * NW;
    constexpr int kP = 4;
    constexpr int kQ = 8 / kP;
    const uint64_t pol = evict_first_policy();
    const int col = lane >> 2;
    KSetup<K> ks;
    k_setup<K>(lane, ks);

    const uint32_t* tile0 = trellis + ((size_t)ti_base * kGuOutTiles + (size_t)tj) * NW;
    KRaw<K> pipe[kP];
#pragma unroll
    for (int u = 0; u < kP; ++u)
        k_load_raw<K>(tile0 + (size_t)u * kTileStride, lane, ks, pol, pipe[u]);

    float ch_hi[4] = {0.f, 0.f, 0.f, 0.f};
#if X2_SEP_LO_ACC
    float ch_lo[4] = {0.f, 0.f, 0.f, 0.f};
#endif
#pragma unroll 1
    for (int q = 0; q < kQ; ++q)
    {
        const int base = q * kP;
#pragma unroll
        for (int u = 0; u < kP; ++u)
        {
            const int c = base + u;
            uint32_t a0, a1, a2, a3;
            k_decode_raw<K>(pipe[u], lane, ks, a0, a1, a2, a3);
            if (q < kQ - 1) k_load_raw<K>(tile0 + (size_t)(c + kP) * kTileStride, lane, ks, pol, pipe[u]);
            const int sw = sx_swizzle_u2(c);
            const uint4 xv = (col < R) ? s_sx[c][lane ^ sw] : make_uint4(0u, 0u, 0u, 0u);
            mma_16816(ch_hi, a0, a1, a2, a3, xv.x, xv.y);
#if X2_SEP_LO_ACC
            mma_16816(ch_lo, a0, a1, a2, a3, xv.z, xv.w);
#else
            mma_16816(ch_hi, a0, a1, a2, a3, xv.z, xv.w);
#endif
        }
    }
    const float fs0 = (2 * mm < R) ? s_fs[2 * mm] : 1.f;
    const float fs1 = (2 * mm + 1 < R) ? s_fs[2 * mm + 1] : 1.f;
#if X2_SEP_LO_ACC
    const float s0 = __fadd_rn(ch_hi[0], ch_lo[0]);
    const float s1 = __fadd_rn(ch_hi[1], ch_lo[1]);
    const float s2 = __fadd_rn(ch_hi[2], ch_lo[2]);
    const float s3 = __fadd_rn(ch_hi[3], ch_lo[3]);
#else
    const float s0 = ch_hi[0], s1 = ch_hi[1], s2 = ch_hi[2], s3 = ch_hi[3];
#endif
    acc[0] = __fadd_rn(acc[0], __fmul_rn(s0, fs0));
    acc[1] = __fadd_rn(acc[1], __fmul_rn(s1, fs1));
    acc[2] = __fadd_rn(acc[2], __fmul_rn(s2, fs0));
    acc[3] = __fadd_rn(acc[3], __fmul_rn(s3, fs1));
}
#endif

template <bool GROUPS>
__global__ void __launch_bounds__(kGemvThreads, X2_MINB_GEMV) gu_exl3_kernel(const __grid_constant__ KernelArgs a)
{
#if !X2_USE_LO
    __shared__ __align__(128) uint2 s_sx[16][32];  // 4,096 B -> 16 CTAs/SM = 2,720 resident!
    __shared__ float s_fs[2][8];                   // 64 B
#else
    __shared__ __align__(128) uint4 s_sx[8][32];   // 4,096 B -> 16 CTAs/SM = 2,720 resident! (ZERO ws.x_lo!)
    __shared__ float s_fs[8];                      // 32 B
#endif
    __shared__ __align__(16) ResolvedUnit s_un;    // 144 B

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, mm = lane & 3;

    pdl_wait();
    pdl_trigger();

    for (int bid = (int)blockIdx.x; bid < a.total_blocks; bid += (int)gridDim.x)
    {
        const int u_idx = bid >> 8;             // 256 blocks per expert
        if constexpr (GROUPS)
        {
            if (u_idx >= __ldg(a.n_groups + a.phase)) continue;
        }
        if (warp == 0) resolve_unit_warp0<GROUPS>(a, u_idx, lane, s_un);
        __syncthreads();

        const int K = s_un.k[0];
        const int R = s_un.n;
        if (R == 0 || K == 0)
        {
            if (bid + (int)gridDim.x < a.total_blocks) __syncthreads();
            continue;
        }

#if !X2_USE_LO
        const int rem = bid & 255;
        const int pair_idx = rem >> 4;
        const int p = (rem >> 3) & 1;
        const int slice = rem & 7;
        const int tj = pair_idx * kGemvWarps + warp;
        const int ti_base = slice * 16;
        const uint32_t* trellis = reinterpret_cast<const uint32_t*>((uintptr_t)s_un.p[p * 3]);

        if (lane < 4)
        {
            const uint32_t* pf = trellis + ((size_t)(ti_base + lane) * kGuOutTiles + (size_t)tj) * (size_t)(8 * K);
            asm volatile("prefetch.global.L2 [%0];" ::"l"(pf));
            if (K >= 5) asm volatile("prefetch.global.L2 [%0];" ::"l"(reinterpret_cast<const uint8_t*>(pf) + 128));
        }

        gu_pack_2blks(a, s_un, p, slice, s_sx, s_fs, warp, lane);
        __syncthreads();

        float acc[4];
        switch (K)
        {
            case 2: gu_slice_mma_k<2>(trellis, ti_base, tj, R, s_sx, s_fs, acc, lane, mm); break;
            case 3: gu_slice_mma_k<3>(trellis, ti_base, tj, R, s_sx, s_fs, acc, lane, mm); break;
            case 4: gu_slice_mma_k<4>(trellis, ti_base, tj, R, s_sx, s_fs, acc, lane, mm); break;
            case 5: gu_slice_mma_k<5>(trellis, ti_base, tj, R, s_sx, s_fs, acc, lane, mm); break;
            case 6: gu_slice_mma_k<6>(trellis, ti_base, tj, R, s_sx, s_fs, acc, lane, mm); break;
            case 7: gu_slice_mma_k<7>(trellis, ti_base, tj, R, s_sx, s_fs, acc, lane, mm); break;
            case 8: gu_slice_mma_k<8>(trellis, ti_base, tj, R, s_sx, s_fs, acc, lane, mm); break;
            default: acc[0] = acc[1] = acc[2] = acc[3] = 0.f; break;
        }
#else
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int bi = 0; bi < 2; ++bi)
        {
            const int rem_b = bid & 255;
            const int p_b = (rem_b >> 3) & 1;
            const int sl_b = rem_b & 7;
            const int tj_b = (rem_b >> 4) * kGemvWarps + warp;
            const int ti_b = sl_b * 16 + bi * 8;
            const int K_b = s_un.k[0];
            const int R_b = s_un.n;
            const uint32_t* tr_b = reinterpret_cast<const uint32_t*>((uintptr_t)s_un.p[p_b * 3]);
            if (lane < 4)
            {
                const uint32_t* pf = tr_b + ((size_t)(ti_b + lane) * kGuOutTiles + (size_t)tj_b) * (size_t)(8 * K_b);
                asm volatile("prefetch.global.L2 [%0];" ::"l"(pf));
                if (K_b >= 5) asm volatile("prefetch.global.L2 [%0];" ::"l"(reinterpret_cast<const uint8_t*>(pf) + 128));
            }
            if (bi > 0) __syncthreads();
            gu_pack_1blk_lo(a, s_un, p_b, sl_b * 2 + bi, s_sx, s_fs, warp, lane);
            __syncthreads();
            switch (K_b)
            {
                case 2: gu_blk8_mma_k_lo<2>(tr_b, ti_b, tj_b, R_b, s_sx, s_fs, acc, lane, mm); break;
                case 3: gu_blk8_mma_k_lo<3>(tr_b, ti_b, tj_b, R_b, s_sx, s_fs, acc, lane, mm); break;
                case 4: gu_blk8_mma_k_lo<4>(tr_b, ti_b, tj_b, R_b, s_sx, s_fs, acc, lane, mm); break;
                case 5: gu_blk8_mma_k_lo<5>(tr_b, ti_b, tj_b, R_b, s_sx, s_fs, acc, lane, mm); break;
                case 6: gu_blk8_mma_k_lo<6>(tr_b, ti_b, tj_b, R_b, s_sx, s_fs, acc, lane, mm); break;
                case 7: gu_blk8_mma_k_lo<7>(tr_b, ti_b, tj_b, R_b, s_sx, s_fs, acc, lane, mm); break;
                case 8: gu_blk8_mma_k_lo<8>(tr_b, ti_b, tj_b, R_b, s_sx, s_fs, acc, lane, mm); break;
                default: break;
            }
        }
#endif

        const int rem2 = bid & 255;
        const int p2 = (rem2 >> 3) & 1;
        const int slice2 = rem2 & 7;
        const int tj2 = (rem2 >> 4) * kGemvWarps + warp;
        const int R2 = s_un.n;
        const size_t row_off = (size_t)slice2 * kInter + (size_t)tj2 * 16 + (size_t)g;
        if (2 * mm < R2)
        {
            const int ent0 = s_un.ent[2 * mm];
            float* dst0 = ws_ent(a.part_gu, ent0, (size_t)2 * kSGu * kInter) + (size_t)p2 * ((size_t)kSGu * kInter) + row_off;
            dst0[0] = acc[0];
            dst0[8] = acc[2];
        }
        if (2 * mm + 1 < R2)
        {
            const int ent1 = s_un.ent[2 * mm + 1];
            float* dst1 = ws_ent(a.part_gu, ent1, (size_t)2 * kSGu * kInter) + (size_t)p2 * ((size_t)kSGu * kInter) + row_off;
            dst1[0] = acc[1];
            dst1[8] = acc[3];
        }
        if (bid + (int)gridDim.x < a.total_blocks) __syncthreads();
    }
}

// ------------------------------------------------------------------------------------------------------------------
// Kernel 2: Vectorized 1-warp (32-thread) Gate/Up L2 reduce (`float4` LDG.128) + `had128_core` + SwiGLU + coalesced `xfd`
// ------------------------------------------------------------------------------------------------------------------
template <bool GROUPS>
__global__ void __launch_bounds__(kEpiThreads, 16) gu_mid_kernel(const __grid_constant__ KernelArgs a)
{
    __shared__ __align__(16) ResolvedUnit s_un;
    __shared__ __align__(16) XRec s_xfd[32];
    const int lane = (int)threadIdx.x;
    bool waited = false;

    if (a.mid_preload) pdl_trigger();   // allow dn_exl3 to start preloading down weights immediately!

    for (int bid = (int)blockIdx.x; bid < a.total_blocks; bid += (int)gridDim.x)
    {
        const int u_idx = bid >> 2;
        const int grp = bid & 3;

        if (!waited && !a.mid_preload)
        {
            pdl_wait();
            pdl_trigger();
            waited = true;
        }
        if constexpr (GROUPS)
        {
            if (u_idx >= __ldg(a.n_groups + a.phase)) continue;
        }

        resolve_unit_warp0<GROUPS>(a, u_idx, lane, s_un);
        __syncwarp();

        const int R = s_un.n;
        const int kg = s_un.k[0];
        const int kd = s_un.k[2];
        const bool do_gu = (R > 0 && kg != 0);
        const bool do_half_pack = (R > 0 && !s_un.pok && kd != 0 && a.mid_hi != nullptr);
        if (!do_gu && !do_half_pack) continue;

        const size_t col0 = (size_t)grp * 128;
        float svg_v[4], svu_v[4], sud_v[4];
        if (do_gu)
        {
            load_half4_scaled(reinterpret_cast<const uint16_t*>((uintptr_t)s_un.p[2]) + col0, lane, kInvSqrt128, svg_v);
            load_half4_scaled(reinterpret_cast<const uint16_t*>((uintptr_t)s_un.p[5]) + col0, lane, kInvSqrt128, svu_v);
        }
        if (s_un.p[7] != 0ull)
        {
            load_half4_scaled(reinterpret_cast<const uint16_t*>((uintptr_t)s_un.p[7]) + col0, lane, 1.f, sud_v);
        }

        if (!waited)
        {
            pdl_wait();
            waited = true;
        }

        const bool mid_al8 = ((reinterpret_cast<uintptr_t>(a.mid_hi) & 7u) == 0u);
        const bool hout_al16 = ((reinterpret_cast<uintptr_t>(a.hout) & 15u) == 0u);
#pragma unroll 1
        for (int r = 0; r < R; ++r)
        {
            const int ent = s_un.ent[r];
            float h4[4];
            if (do_gu)
            {
                const float* pe = ws_ent(a.part_gu, ent, (size_t)2 * kSGu * kInter);
                const float4* pg4 = reinterpret_cast<const float4*>(pe + col0) + lane;
                const float4* pu4 = reinterpret_cast<const float4*>(pe + (size_t)kSGu * kInter + col0) + lane;
                float gt[4] = {0.f, 0.f, 0.f, 0.f};
                float up[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int s = 0; s < kSGu; ++s)
                {
                    const float4 gv = __ldg(pg4 + (size_t)s * (kInter / 4));
                    const float4 uv = __ldg(pu4 + (size_t)s * (kInter / 4));
                    gt[0] = __fadd_rn(gt[0], gv.x); gt[1] = __fadd_rn(gt[1], gv.y);
                    gt[2] = __fadd_rn(gt[2], gv.z); gt[3] = __fadd_rn(gt[3], gv.w);
                    up[0] = __fadd_rn(up[0], uv.x); up[1] = __fadd_rn(up[1], uv.y);
                    up[2] = __fadd_rn(up[2], uv.z); up[3] = __fadd_rn(up[3], uv.w);
                }
                had128_core(gt, lane);
                had128_core(up, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const float gv = __fmul_rn(gt[j], svg_v[j]);
                    const float uv = __fmul_rn(up[j], svu_v[j]);
                    float h = gv / (1.f + expf(-gv)) * uv;
                    if (a.mid_round) h = __bfloat162float(__float2bfloat16_rn(h));
                    h4[j] = h;
                }
                if (a.hout)
                {
                    float* ho = ws_ent(a.hout, ent, (size_t)kInter) + col0 + 4 * lane;
                    if (hout_al16) *reinterpret_cast<float4*>(ho) = make_float4(h4[0], h4[1], h4[2], h4[3]);
                    else { ho[0] = h4[0]; ho[1] = h4[1]; ho[2] = h4[2]; ho[3] = h4[3]; }
                }
                if (s_un.p[7] == 0ull)
                {
                    if (a.mid_hi)
                    {
                        uint16_t* mo = a.mid_hi + (size_t)ent * kInter + col0 + 4 * lane;
                        const uint16_t b0 = __bfloat16_as_ushort(__float2bfloat16_rn(h4[0]));
                        const uint16_t b1 = __bfloat16_as_ushort(__float2bfloat16_rn(h4[1]));
                        const uint16_t b2 = __bfloat16_as_ushort(__float2bfloat16_rn(h4[2]));
                        const uint16_t b3 = __bfloat16_as_ushort(__float2bfloat16_rn(h4[3]));
                        if (mid_al8) *reinterpret_cast<uint2*>(mo) = make_uint2((uint32_t)b0 | ((uint32_t)b1 << 16), (uint32_t)b2 | ((uint32_t)b3 << 16));
                        else { mo[0] = b0; mo[1] = b1; mo[2] = b2; mo[3] = b3; }
                    }
                }
                else
                {
                    mid_pack_core_coalesced(sud_v, a.xfd, a.esc_d, ent, grp, lane, h4, s_xfd);
                }
            }
            else
            {
                const uint16_t* mi = a.mid_hi + (size_t)ent * kInter + col0 + 4 * lane;
                if (mid_al8)
                {
                    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(mi));
                    h4[0] = __uint_as_float((raw.x & 0xFFFFu) << 16);
                    h4[1] = __uint_as_float(raw.x & 0xFFFF0000u);
                    h4[2] = __uint_as_float((raw.y & 0xFFFFu) << 16);
                    h4[3] = __uint_as_float(raw.y & 0xFFFF0000u);
                }
                else
                {
#pragma unroll
                    for (int j = 0; j < 4; ++j) h4[j] = __uint_as_float((uint32_t)__ldg(mi + j) << 16);
                }
                mid_pack_core_coalesced(sud_v, a.xfd, a.esc_d, ent, grp, lane, h4, s_xfd);
            }
        }
    }
    if (!waited)
    {
        pdl_wait();
        if (!a.mid_preload) pdl_trigger();
    }
}

// ------------------------------------------------------------------------------------------------------------------
// Kernel 3: Atomic-free 2-warp Down 32-row x 128-K slice GEMV (`S_dn = 4`, 2,048 CTAs @ T=1 -> 0.75 waves, 2,720 res)
//   Preloads tiles c = 0..3 BEFORE pdl_wait(); separate `ch_hi`/`ch_lo` at LO=1; K=5..7 2-LDG + 1-SHFL; 0 atomics / 0 MEMBAR!
// ------------------------------------------------------------------------------------------------------------------
template <int K>
__device__ __forceinline__ void dn_slice_mma_k(const KernelArgs& a, const ResolvedUnit& un, int tj, int slice,
                                               float (&acc)[4], int lane, int mm, bool& waited)
{
    constexpr int NW = bz::trellis::TileSpec<K>::kWordsPerTile;
    constexpr size_t kTileStride = (size_t)kDnOutTiles * NW;
    constexpr int kP = 4;
    constexpr int kQ = 8 / kP;
    const uint64_t pol = evict_first_policy();
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>((uintptr_t)un.p[6]);
    const int ti_base = slice * 8;

    KSetup<K> ks;
    k_setup<K>(lane, ks);

    const uint32_t* tile0 = trellis + ((size_t)ti_base * kDnOutTiles + (size_t)tj) * NW;
    KRaw<K> pipe[kP];

    if (!waited && !a.dn_preload)
    {
        pdl_wait();
        pdl_trigger();
        waited = true;
    }

#pragma unroll
    for (int u = 0; u < kP; ++u)
        k_load_raw<K>(tile0 + (size_t)u * kTileStride, lane, ks, pol, pipe[u]);

    if (!waited)
    {
        pdl_wait();
        pdl_trigger();
        waited = true;
    }

    float ch_hi[4] = {0.f, 0.f, 0.f, 0.f};
#if X2_USE_LO && X2_SEP_LO_ACC
    float ch_lo[4] = {0.f, 0.f, 0.f, 0.f};
#endif
    const int R = un.n;
    const int col = lane >> 2, m2 = lane & 3;
    const XRec* xfd_ent = (col < R) ? (reinterpret_cast<const XRec*>(ws_ent(a.xfd, un.ent[col], (size_t)kDnTiles * 4 * kXRecBytes)) + (size_t)ti_base * 4 + m2)
                                    : nullptr;
#pragma unroll 1
    for (int q = 0; q < kQ; ++q)
    {
        const int base = q * kP;
#pragma unroll
        for (int u = 0; u < kP; ++u)
        {
            const int c = base + u;
            uint32_t a0, a1, a2, a3;
            k_decode_raw<K>(pipe[u], lane, ks, a0, a1, a2, a3);
            if (q < kQ - 1) k_load_raw<K>(tile0 + (size_t)(c + kP) * kTileStride, lane, ks, pol, pipe[u]);
            const XRec xv = xfd_ent ? __ldg(xfd_ent + (size_t)c * 4) : zero_xrec();
            mma_16816(ch_hi, a0, a1, a2, a3, xv.x, xv.y);
#if X2_USE_LO && X2_SEP_LO_ACC
            mma_16816(ch_lo, a0, a1, a2, a3, xv.z, xv.w);
#elif X2_USE_LO
            mma_16816(ch_hi, a0, a1, a2, a3, xv.z, xv.w);
#endif
        }
    }

    const float fs0 = (2 * mm < R) ? pow2f(-__ldg(ws_ent(a.esc_d, un.ent[2 * mm], kGuGroups) + slice)) : 1.f;
    const float fs1 = (2 * mm + 1 < R) ? pow2f(-__ldg(ws_ent(a.esc_d, un.ent[2 * mm + 1], kGuGroups) + slice)) : 1.f;
#if X2_USE_LO && X2_SEP_LO_ACC
    acc[0] = __fmul_rn(__fadd_rn(ch_hi[0], ch_lo[0]), fs0);
    acc[1] = __fmul_rn(__fadd_rn(ch_hi[1], ch_lo[1]), fs1);
    acc[2] = __fmul_rn(__fadd_rn(ch_hi[2], ch_lo[2]), fs0);
    acc[3] = __fmul_rn(__fadd_rn(ch_hi[3], ch_lo[3]), fs1);
#else
    acc[0] = __fmul_rn(ch_hi[0], fs0);
    acc[1] = __fmul_rn(ch_hi[1], fs1);
    acc[2] = __fmul_rn(ch_hi[2], fs0);
    acc[3] = __fmul_rn(ch_hi[3], fs1);
#endif
}

template <bool GROUPS>
__global__ void __launch_bounds__(kGemvThreads, X2_MINB_GEMV) dn_exl3_kernel(const __grid_constant__ KernelArgs a)
{
    __shared__ __align__(16) ResolvedUnit s_un;  // 144 B SMEM -> 16 CTAs/SM = 2,720 resident!

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, mm = lane & 3;
    bool waited = false;

    if (!a.dn_preload)
    {
        pdl_wait();
        pdl_trigger();
        waited = true;
    }

    for (int bid = (int)blockIdx.x; bid < a.total_blocks; bid += (int)gridDim.x)
    {
        const int u_idx = bid >> 8;             // 256 blocks per expert
        if constexpr (GROUPS)
        {
            if (u_idx >= __ldg(a.n_groups + a.phase)) continue;
        }
        const int rem = bid & 255;
        const int pair_idx = rem >> 2;          // 0..63 (each pair = 2 adjacent tj)
        const int slice = rem & 3;              // 0..3

        if (warp == 0) resolve_unit_warp0<GROUPS>(a, u_idx, lane, s_un);
        __syncthreads();

        const int K = s_un.k[2];
        const int R = s_un.n;
        const bool no_prod = (a.pair_mask != 0u && a.mid_hi == nullptr && s_un.k[0] == 0);
        if (R == 0 || K == 0 || no_prod)
        {
            if (bid + (int)gridDim.x < a.total_blocks) __syncthreads();
            continue;
        }

        const int tj = pair_idx * kGemvWarps + warp;
        float acc[4];
        switch (K)
        {
            case 2: dn_slice_mma_k<2>(a, s_un, tj, slice, acc, lane, mm, waited); break;
            case 3: dn_slice_mma_k<3>(a, s_un, tj, slice, acc, lane, mm, waited); break;
            case 4: dn_slice_mma_k<4>(a, s_un, tj, slice, acc, lane, mm, waited); break;
            case 5: dn_slice_mma_k<5>(a, s_un, tj, slice, acc, lane, mm, waited); break;
            case 6: dn_slice_mma_k<6>(a, s_un, tj, slice, acc, lane, mm, waited); break;
            case 7: dn_slice_mma_k<7>(a, s_un, tj, slice, acc, lane, mm, waited); break;
            case 8: dn_slice_mma_k<8>(a, s_un, tj, slice, acc, lane, mm, waited); break;
            default: acc[0] = acc[1] = acc[2] = acc[3] = 0.f; break;
        }

        const int rem2 = bid & 255;
        const int slice2 = rem2 & 3;
        const int tj2 = (rem2 >> 2) * kGemvWarps + warp;
        const int R2 = s_un.n;
        const size_t row_off = (size_t)slice2 * kHidden + (size_t)tj2 * 16 + (size_t)g;
        if (2 * mm < R2)
        {
            const int ent0 = s_un.ent[2 * mm];
            float* dst0 = ws_ent(a.part_dn, ent0, (size_t)kSDn * kHidden) + row_off;
            dst0[0] = acc[0];
            dst0[8] = acc[2];
        }
        if (2 * mm + 1 < R2)
        {
            const int ent1 = s_un.ent[2 * mm + 1];
            float* dst1 = ws_ent(a.part_dn, ent1, (size_t)kSDn * kHidden) + row_off;
            dst1[0] = acc[1];
            dst1[8] = acc[3];
        }
        if (bid + (int)gridDim.x < a.total_blocks) __syncthreads();
    }
    if (!waited)
    {
        pdl_wait();
        pdl_trigger();
    }
}

// ------------------------------------------------------------------------------------------------------------------
// Kernel 4: Vectorized 1-warp (32-thread) Down L2 reduce (`float4` LDG.128, serial 0..3) + `had128_core` + `svd` -> `float4` `parts`
// ------------------------------------------------------------------------------------------------------------------
template <bool GROUPS>
__global__ void __launch_bounds__(kEpiThreads, 16) dn_epi_kernel(const __grid_constant__ KernelArgs a)
{
    __shared__ __align__(16) ResolvedUnit s_un;
    const int lane = (int)threadIdx.x;
    bool waited = false;

    for (int bid = (int)blockIdx.x; bid < a.total_blocks; bid += (int)gridDim.x)
    {
        const int u_idx = bid >> 4;
        const int grp = bid & 15;

        if constexpr (GROUPS)
        {
            if (u_idx >= __ldg(a.n_groups + a.phase)) continue;
        }

        resolve_unit_warp0<GROUPS>(a, u_idx, lane, s_un);
        __syncwarp();

        const int R = s_un.n;
        const int kd = s_un.k[2];
        const bool no_prod = (a.pair_mask != 0u && a.mid_hi == nullptr && s_un.k[0] == 0);
        if (R == 0 || kd == 0 || no_prod) continue;

        const size_t col0 = (size_t)grp * 128;
        float sv[4];
        load_half4_scaled(reinterpret_cast<const uint16_t*>((uintptr_t)s_un.p[8]) + col0, lane, kInvSqrt128, sv);

        if (!waited)
        {
            pdl_wait();
            pdl_trigger();
            waited = true;
        }

        const bool parts_al16 = ((reinterpret_cast<uintptr_t>(a.parts) & 15u) == 0u);
#pragma unroll 1
        for (int r = 0; r < R; ++r)
        {
            const int ent = s_un.ent[r];
            const float4* pd4 = reinterpret_cast<const float4*>(ws_ent(a.part_dn, ent, (size_t)kSDn * kHidden) + col0) + lane;
            float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int s = 0; s < kSDn; ++s)
            {
                const float4 p4 = __ldg(pd4 + (size_t)s * (kHidden / 4));
                v[0] = __fadd_rn(v[0], p4.x); v[1] = __fadd_rn(v[1], p4.y);
                v[2] = __fadd_rn(v[2], p4.z); v[3] = __fadd_rn(v[3], p4.w);
            }
            had128_core(v, lane);
            float* yb = a.parts + (size_t)ent * kHidden + col0 + 4 * lane;
            const float o0 = __fmul_rn(v[0], sv[0]), o1 = __fmul_rn(v[1], sv[1]);
            const float o2 = __fmul_rn(v[2], sv[2]), o3 = __fmul_rn(v[3], sv[3]);
            if (parts_al16) *reinterpret_cast<float4*>(yb) = make_float4(o0, o1, o2, o3);
            else { yb[0] = o0; yb[1] = o1; yb[2] = o2; yb[3] = o3; }
        }
    }
    if (!waited)
    {
        pdl_wait();
        pdl_trigger();
    }
}

// ------------------------------------------------------------------------------------------------------------------
// Host API (used by the engine's window expert dispatch)
// ------------------------------------------------------------------------------------------------------------------
struct Params
{
    int S_gu = kSGu, S_dn = kSDn; // compile-time K-slice constants (fixed across T for draft == plain)
    bool pdl = true;
    int mid_round = 0;            // 0: fp32 h -> mid_pack; 1: round h to bf16 first (parity with other codecs)
    bool store_h = false;         // also write fp32 h to Ws::hbuf
    uint16_t* mid_hi = nullptr;   // engine expert_mid hi plane (bf16 [row*8+slot][512]) for half-EXL3 experts
    // Schedule-only knobs (never change a bit of output):
    int max_grid = 0;             // 0 = full static grid; >0 caps grid via grid-stride loop
    bool dn_preload = true;       // true = preload dn weights before pdl_wait(); false = after
    bool fused = true;            // kept for CLI compat
    int ctp_gu = 0, st_gu = 0, ctp_dn = 0, st_dn = 0;
};

constexpr size_t align256(size_t n) { return (n + 255) & ~size_t(255); }
struct Layout { size_t units, n_units, part_gu, part_dn, xfd, esc_d, hbuf, total; };
constexpr Layout layout()
{
    Layout l{};
    size_t o = 0;
    l.units = o;   o += align256(sizeof(ResolvedUnit) * kMaxEntries);
    l.n_units = o; o += align256(sizeof(int32_t));
    l.part_gu = o; o += align256(kPartGuFloats * sizeof(float));
    l.part_dn = o; o += align256(kPartDnFloats * sizeof(float));
    l.xfd = o;     o += align256(kXfdBytes);
    l.esc_d = o;   o += align256(sizeof(int32_t) * kEscDInts);
    l.hbuf = o;    o += align256(kHbufFloats * sizeof(float));
    l.total = o;
    return l;
}
static_assert(sizeof(ResolvedUnit) == 144, "kChunkBytes counts the resolved units at 144 bytes");
static_assert(layout().total == kChunkBytes, "one chunk of the workspace = the 64-entry layout");
// Bytes of one 8-row tile's chunk (a window of <= 8 rows: the whole workspace).
inline size_t workspace_bytes() { return layout().total; }
// The groups-mode workspace of windows of up to `rows` rows (both phases): one chunk an 8-row tile.
inline size_t workspace_bytes_rows(int rows) { return (size_t)((rows + 7) / 8) * kChunkBytes; }
inline Ws workspace_ptrs(void* ws)
{
    const Layout l = layout();
    uint8_t* b = static_cast<uint8_t*>(ws);
    Ws w;
    w.units = reinterpret_cast<ResolvedUnit*>(b + l.units);
    w.n_units = reinterpret_cast<int32_t*>(b + l.n_units);
    w.part_gu = reinterpret_cast<float*>(b + l.part_gu);
    w.part_dn = reinterpret_cast<float*>(b + l.part_dn);
    w.xfd = b + l.xfd;
    w.esc_d = reinterpret_cast<int32_t*>(b + l.esc_d);
    w.hbuf = reinterpret_cast<float*>(b + l.hbuf);
    return w;
}

template <typename KernelFn>
inline int resident_of(KernelFn fn, int block_threads)
{
    int dev = 0, nb = 0, sms = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fn, block_threads, 0);
    return (nb < 1 ? 1 : nb) * sms;
}

template <typename KernelFn>
inline cudaError_t launch_pdl(KernelFn fn, KernelArgs a, int block_threads, int total_blocks, int max_grid, bool pdl,
                              cudaStream_t s)
{
    a.total_blocks = total_blocks;
    int grid = std::max(1, total_blocks);
    if (max_grid > 0) grid = std::min(grid, max_grid);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(block_threads);
    cfg.stream = s;
    cudaLaunchAttribute at;
    at.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &at;
    cfg.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, fn, a);
}

template <bool GROUPS>
inline cudaError_t launch_chain(KernelArgs base, int max_units, const Params& pr_in, cudaStream_t s,
                                int* resident_gu, int* resident_dn)
{
    static int res_gu_cache = 0, res_dn_cache = 0, res_epi_cache = 0;
    if (!res_gu_cache) res_gu_cache = resident_of(gu_exl3_kernel<GROUPS>, kGemvThreads);
    if (!res_dn_cache) res_dn_cache = resident_of(dn_exl3_kernel<GROUPS>, kGemvThreads);
    if (!res_epi_cache) res_epi_cache = resident_of(dn_epi_kernel<GROUPS>, kEpiThreads);
    if (resident_gu) *resident_gu = res_gu_cache;
    if (resident_dn) *resident_dn = res_dn_cache;
    // A window of more than 8 rows: every kernel loops over its units on two waves of resident CTAs (the units past n_groups[phase] cost a
    // load each instead of a CTA each). Schedule only: every unit's arithmetic is the same whatever CTA runs it.
    Params pr = pr_in;
    if (base.rows > kMaxRows && pr.max_grid == 0) pr.max_grid = 2 * std::max(std::max(res_gu_cache, res_dn_cache), res_epi_cache);

    cudaError_t e = cudaSuccess;
    if constexpr (!GROUPS)
    {
        if (base.use_packed_units)
        {
            e = launch_pdl(pack_units_ids_kernel, base, 64, 1, 0, pr.pdl, s);
            if (e != cudaSuccess) return e;
        }
    }
    if (base.pair_mask)
    {
        e = launch_pdl(gu_exl3_kernel<GROUPS>, base, kGemvThreads, max_units * kGuBlocksPerExp, pr.max_grid, pr.pdl, s);
        if (e != cudaSuccess) return e;
        base.mid_preload = 1;
        e = launch_pdl(gu_mid_kernel<GROUPS>, base, kEpiThreads, max_units * kGuGroups, pr.max_grid, pr.pdl, s);
        if (e != cudaSuccess) return e;
    }
    else if (base.down_mask && base.mid_hi != nullptr)
    {
        base.mid_preload = base.use_packed_units ? 0 : 1;
        e = launch_pdl(gu_mid_kernel<GROUPS>, base, kEpiThreads, max_units * kGuGroups, pr.max_grid, pr.pdl, s);
        if (e != cudaSuccess) return e;
    }
    if (base.down_mask)
    {
        if (!base.pair_mask && base.mid_hi == nullptr && base.use_packed_units) base.dn_preload = 0;
        e = launch_pdl(dn_exl3_kernel<GROUPS>, base, kGemvThreads, max_units * kDnBlocksPerExp, pr.max_grid, pr.pdl, s);
        if (e != cudaSuccess) return e;
        e = launch_pdl(dn_epi_kernel<GROUPS>, base, kEpiThreads, max_units * kDnGroups, pr.max_grid, pr.pdl, s);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

inline cudaError_t routed_experts_groups(const GroupIn* groups, const int32_t* n_groups, int phase, int T, const float* x,
                                         float* parts, const Ws& w, unsigned pair_mask, unsigned down_mask, const Params& pr,
                                         cudaStream_t s, int* resident_gu = nullptr, int* resident_dn = nullptr)
{
    if (T < 1 || T > kMaxRowsWide) return cudaErrorInvalidValue;
    if (!pair_mask && !down_mask) return cudaSuccess;
    const int n = T * kMaxTopk;   // at most one group an entry (one per expert and 8-row tile)
    KernelArgs a{};
    a.groups = groups; a.n_groups = n_groups; a.x = x; a.parts = parts;
    a.mid_hi = pr.mid_hi; a.hout = pr.store_h ? w.hbuf : nullptr;
    a.units = w.units; a.n_units = w.n_units;
    a.part_gu = w.part_gu; a.part_dn = w.part_dn; a.xfd = w.xfd; a.esc_d = w.esc_d;
    a.rows = T; a.topk = kMaxTopk; a.n = n; a.phase = phase;
    a.pair_mask = pair_mask; a.down_mask = down_mask;
    a.mid_round = pr.mid_round; a.dn_preload = pr.dn_preload ? 1 : 0;
    a.use_packed_units = 0;
    return launch_chain<true>(a, n, pr, s, resident_gu, resident_dn);
}

}  // namespace x2
