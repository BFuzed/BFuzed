// The attention of a prompt chunk (models/muse/attention.hpp): the key and value tiles pass through a ring of stages in shared
// memory, and every warp computes one position for the 16 query heads of a key/value head. The tiles lie on a fixed grid of positions, so a row's result does not depend on the chunk. How they get
// into the ring depends on the card (struct Ring), what is computed with them never.
// Keys and values each take one of two ways to the Tensor Cores, by the form of their cells:
//   words     FP16. Bf16 and Fp16 cells are words. Bfuzed16 cells and those of 4 bits or in FP8 are opened into words first, once a chunk and into memory of the caller's: every block sweeps all
//             keys, so on their way into its tiles they would be opened some hundred times. If they do not fit, the chunk goes over the keys in rounds, and what its rows have summed up waits in that
//             memory between two of them. The scores have FP32 sums (beside values in codes: see `scores`). The values are summed 16 keys at a time in FP16, rounded once, and these sums in FP32: products with FP16 sums take half the
//             time, and what the rounding costs is far below what BF16 cells cost.
//   codes     The cells of 8 bits are not opened: their codes c go into integer products, which take twice the values in half the time of a product with FP32 sums. A cell is a code times the scale s
//             that its group of 16 to 128 dims shares, so
//               score(key) = t sum over the groups:  s(key) sum_d n_d c_d       n_d = q_d / t, whole numbers up to 32,512: t follows from the largest of the query
//               values, a tile's part:  2^r sum_key n_key c_key                 n_key = p(key) s(key), whole numbers up to 65,504: the exponentials p are taken against a whole r that makes them so
//             A whole number of 16 bits goes in as two of 8, n = 256 h + l, and the sums of products are exact: finer than FP16 on both sides. Keys go the other way, opened, if their groups are
//             shorter than the 32 dims of a product, or others than the values' groups: one kernel less for each such pair.
// Where the cache holds the values turned (kv/kv_form.hpp), a row's sums are turned back at the end, before the gate.
// Beside a product a conversion costs nothing and an integer instruction little, but an FP32 addition 2/3 of a cycle: it takes the products' own pipe. So few of these stand in the loop.
#include "kv/kv_piece.cuh"
#include "models/muse/kernels/attn_device.cuh"

#include <cuda.h>

#include <algorithm>
#include <cstring>

namespace bfuzed::muse {
namespace {
constexpr int kGroup = kHeads / kKvHeads, kWarps = 8;         // query heads a kv head serves: the 16 rows of a fragment
static_assert(kGroup == 16);
constexpr int kBarriers = 128, kBlockShared = 99 * 1024;      // bytes of shared memory: of the barriers (a tensor copy goes to a multiple of 128), of a block (one an SM)
__host__ __device__ constexpr int groups_of(KvForm f) { return kv_group(f) ? kHeadDim / kv_group(f) : 0; }         // of a head's dims with a scale each, in the forms of 8 bits; else 0

// Keys of a tile: integer products take 32 at a time, and what stands beside them pays once a tile. For words alone 48, so that four tiles fit, and the ring of a window layer's cells is whole tiles.
template <int GK, int GV>
inline constexpr int kTile = GK || GV ? 64 : kPromptKeyTile;
// One head's keys, or values, in a stage: codes, then the 16 bytes of each cell that hold their scales; or words.
__host__ __device__ constexpr int part_bytes(int keys, int groups) { return keys * (groups ? kHeadDim + 16 : 2 * kHeadDim); }

// Element (row, column) of a tile of words: two [KEYS][64] halves of the columns, each in the 128-byte swizzle of the tensor copies (a row's 16-byte pieces in the order index xor row mod 8), so
// that the ldmatrix reads of eight rows find eight banks. Codes lie in one such half, [KEYS][128 bytes]: code_at gives the byte of a row's piece of 16 dims.
template <int KEYS>
__device__ __forceinline__ int word_at(int r, int c) { return (c >> 6) * KEYS * 64 + r * 64 + ((((c & 63) >> 3) ^ (r & 7)) << 3) + (c & 7); }
__device__ __forceinline__ int code_at(int r, int piece) { return r * 128 + ((piece ^ (r & 7)) << 4); }

struct alignas(64) TensorMap { unsigned long long w[16]; };   // a CUtensorMap as a kernel argument
static_assert(sizeof(TensorMap) == sizeof(CUtensorMap));

struct Cells {                                                // the keys, or the values, as they go into the tiles: words, or codes with their scales
    const uint8_t* at;                                        // of the positions base .. base + there - 1: position p in cell (p - base) % ring. Behind the last one there may be no memory
    int64_t stride;                                           // bytes from a cell to the next
    int base, there, ring;
    int scales, slot, scale;                                  // codes: bytes from a cell to the 16 that hold its first head's scales, and on to the second head's; where in them the first scale stands
};
struct Side : Cells { TensorMap map, scale_map; };            // for tensor copies. Words: FP16 [cells][2][128], boxes of 64 columns; codes: bytes, boxes of 128; the scales: bytes, boxes of 16
constexpr int kState = 70;                                    // what a thread has summed up for its two heads of a row: the 64 sums of the values, and two each of l, ref, highest
constexpr size_t kStateBytes = kKvHeads * 32 * kState * sizeof(float);                // of a row
struct PromptArgs {
    const float* q;
    const float* gate;
    int64_t gate_stride, pos0;
    float* out;
    Side side[2];                                             // keys, values
    float* state;                                             // [rows][kv heads][kState][32 lanes], if there is more than one round
    int from, end;                                            // the tiles of this round
    bool first, last;                                         // the first round, the last one
    bool global, turned;                                      // turned: the values
    int rows, stages;                                         // stages: tiles in the ring of a block
    // The blocks, kv heads alternating: the first `big` take kWarps positions each from the chunk's end down, the rest `small` positions each from row `split` down
    int big, small, split;
};
struct Turn {                                                 // a tile, its stage, and whether the stage was used an odd number of times before
    int i = 0, s = 0;
    unsigned phase = 0;
    __device__ __forceinline__ void next(int stages) { if (++i, ++s == stages) s = 0, phase ^= 1u; }
};

// The ring of a block: `tiles` tiles from tile t0 of the grid on, tile i in stage i % stages: the keys' part, then the values'. A ring of cells is whole tiles, so a tile is consecutive cells; cells
// that are not there come in as zeros.
//   start()    once, by every warp; false: this warp is done
//   wait(x)    tile x.i is there; asked for in order
//   leave(..)  this warp reads tile x.i no more; before: the turn before x
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void bar_init(uint64_t* b, unsigned n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(shared_u32(b)), "r"(n)); }
__device__ __forceinline__ void bar_expect(uint64_t* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(shared_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(shared_u32(b)) : "memory"); }
__device__ __forceinline__ void bar_wait(uint64_t* b, unsigned parity) {
    asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}\n" ::"r"(shared_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void reads_done() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }    // before a tensor copy may fill what was read

// a box of the map at (dim, head, cell), or at (byte, cell), into shared memory, its bytes counted on b
__device__ __forceinline__ void tensor_copy(void* dst, const void* map, int dim, int head, int cell, uint64_t* b) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n" ::"r"(shared_u32(dst)), "l"(map), "r"(dim),
                 "r"(head), "r"(cell), "r"(shared_u32(b)) : "memory");
}
__device__ __forceinline__ void tensor_copy(void* dst, const void* map, int byte, int cell, uint64_t* b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(shared_u32(dst)), "l"(map), "r"(byte),
                 "r"(cell), "r"(shared_u32(b)) : "memory");
}

// Tensor copies bring the tiles, a barrier a stage says "full" and one says "free", and no warp waits for another but through them. The warps take turns to call for a tile.
template <int GK, int GV>
struct Ring {
    static constexpr int kKeys = kTile<GK, GV>, kValuesAt = part_bytes(kKeys, GK), kStage = kValuesAt + part_bytes(kKeys, GV);
    const PromptArgs& a;
    uint8_t* const sm;
    const int h, t0, tiles, active, lane, warp;               // active: warps with rows
    int duty = warp;                                          // the next turn in which this warp calls for a tile
    __device__ __forceinline__ uint64_t* full(int s) const { return reinterpret_cast<uint64_t*>(sm + a.stages * kStage) + s; }
    __device__ __forceinline__ uint64_t* free(int s) const { return full(a.stages + s); }

    __device__ __forceinline__ bool start() {
        if (warp == 0 && lane == 0) {
            for (int s = 0; s < a.stages; ++s) bar_init(full(s), 1), bar_init(free(s), active);
            asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        }
        __syncthreads();
        if (warp >= active) return false;
        for (int i = warp; i < a.stages; i += active) bring(i, i);
        if (duty == 0) duty = active;                         // a tile can be called for from the second turn on
        return true;
    }
    __device__ __forceinline__ void wait(const Turn& x) const { bar_wait(full(x.s), x.phase); }
    __device__ __forceinline__ void leave(const Turn& x, const Turn& before) {
        reads_done();
        __syncwarp();
        if (lane == 0) bar_arrive(free(x.s));
        if (x.i != duty) return;                              // a tile for the stage before this one, which the other warps have mostly left by now
        duty += active;
        if (lane == 0) bar_wait(free(before.s), before.phase);
        bring(before.i + a.stages, before.s);
    }

private:
    __device__ __forceinline__ void bring(int i, int s) const {                                                      // tile i into stage s
        if (lane || i >= tiles) return;
        bar_expect(full(s), kStage);
#pragma unroll
        for (int kind = 0; kind < 2; ++kind) {
            const Side& side = a.side[kind];
            const int cell = static_cast<int>(static_cast<unsigned>((t0 + i) * kKeys - side.base) % static_cast<unsigned>(side.ring));
            uint8_t* const to = sm + s * kStage + kind * kValuesAt;
            if (kind ? GV : GK) {
                tensor_copy(to, &side.map, h * kHeadDim, cell, full(s));
                tensor_copy(to + kKeys * kHeadDim, &side.scale_map, h * side.slot, cell, full(s));
            } else {
                tensor_copy(to, &side.map, 0, h, cell, full(s));
                tensor_copy(to + kKeys * 128, &side.map, 64, h, cell, full(s));
            }
        }
    }
};
#else
// Cards without tensor copies: all warps bring a tile together (cp.async), those without rows too, in three stages. At the block barrier in front of tile i every warp has left tile i - 1, whose stage
// takes tile i + 2 then.
template <int GK, int GV>
struct Ring {
    static constexpr int kKeys = kTile<GK, GV>, kValuesAt = part_bytes(kKeys, GK), kStage = kValuesAt + part_bytes(kKeys, GV);
    const Cells keys, values;                                 // copies: with a reference to the kernel's arguments in here nvcc 13.1 breaks off when it compiles for 8.6 ("PHI node has multiple entries")
    uint8_t* const sm;
    const int h, t0, tiles, lane, warp;

    __device__ __forceinline__ Ring(const PromptArgs& a, uint8_t* sm, int h, int t0, int tiles, int, int lane, int warp)
        : keys(a.side[0]), values(a.side[1]), sm(sm), h(h), t0(t0), tiles(tiles), lane(lane), warp(warp) {}
    __device__ __forceinline__ bool start() const {
#pragma unroll
        for (int i = 0; i < 3; ++i) bring(i, i);
        return true;
    }
    __device__ __forceinline__ void wait(const Turn& x) const {
        if (x.i) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        else asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        if (x.i) bring(x.i + 2, x.s ? x.s - 1 : 2);
    }
    __device__ __forceinline__ void leave(const Turn&, const Turn&) const {}

private:
    __device__ __forceinline__ void bring(int i, int s) const {
        if (i < tiles)
#pragma unroll
            for (int kind = 0; kind < 2; ++kind) {
                const Cells& side = kind ? values : keys;
                const bool codes = kind ? GV : GK;
                const int of = codes ? 8 : 16, whole = kKeys * of;                                                   // pieces of 16 bytes: of a row, of all rows, and behind them the rows' scales
                const int cell = static_cast<int>(static_cast<unsigned>((t0 + i) * kKeys - side.base) % static_cast<unsigned>(side.ring));
                uint8_t* const to = sm + s * kStage + kind * kValuesAt;
#pragma unroll
                for (int x = lane + warp * 32; x < whole + (codes ? kKeys : 0); x += kWarps * 32) {
                    const bool scales = x >= whole;
                    const int row = scales ? x - whole : x / of, p = x % of;
                    copy16(scales ? to + x * 16 : codes ? to + code_at(row, p) : reinterpret_cast<uint8_t*>(reinterpret_cast<__half*>(to) + word_at<kKeys>(row, 8 * p)),
                           side.at + (cell + row) * side.stride + (scales ? side.scales + h * side.slot : (h * of + p) * 16), cell + row < side.there);
                }
            }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
};
#endif

// ---- products
// a[16 x 16] b[16 x 8], FP16, every sum of 16 products rounded once to FP16. c: heads g and g + 8, two columns each
__device__ __forceinline__ void mma_fp16_once(unsigned (&c)[2], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%8};\n"
                 : "=r"(c[0]), "=r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0u));
}
// c[16 x 8] += a[16 x 32] b[32 x 8], a signed or not, b signed, INT32 sums
__device__ __forceinline__ void mma_s8(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_u8(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float sum_of(int high, int low) { return __int2float_rn(high * 256 + low); }              // of 128 dims or 64 keys at most: below 2^30
// the larger ones of the two halves of a and b, whole numbers
__device__ __forceinline__ unsigned max_halves(unsigned a, unsigned b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned c;
    asm("max.u16x2 %0, %1, %2;" : "=r"(c) : "r"(a), "r"(b));
    return c;
#else
    return max(a & 0xFFFF0000u, b & 0xFFFF0000u) | max(a & 0xFFFFu, b & 0xFFFFu);
#endif
}

// GK, GV: groups_of the forms of the keys and of the values; 0: that side comes as words
template <int GK, int GV>
__global__ void __launch_bounds__(kWarps * 32, 1) prompt_kernel(const __grid_constant__ PromptArgs a) {
    using Tiles = Ring<GK, GV>;
    static constexpr int kKeys = Tiles::kKeys, kOctets = kKeys / 8, kMine = kKeys / 4;                               // a thread has the keys 2 t, 2 t + 1 of every eight
    extern __shared__ __align__(1024) uint8_t sm[];           // the swizzle follows the address
    wait_ahead();
    let_next_start();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const bool big = static_cast<int>(blockIdx.x) < a.big;
    const int j = (big ? blockIdx.x : blockIdx.x - a.big) / kKvHeads, h = blockIdx.x % kKvHeads, end = big ? a.rows : a.split, per = big ? kWarps : a.small;
    const int last = end - 1 - j * per, first = max(0, end - (j + 1) * per), active = last - first + 1, pos0 = static_cast<int>(a.pos0);
    const int kmin = a.global ? 0 : max(0, pos0 + first - kWindow + 1), t0 = max(kmin / kKeys, a.from), count = max(min((pos0 + last) / kKeys + 1, a.end) - t0, 0);
    Tiles tiles{a, sm, h, t0, count, active, lane, warp};
    if (!tiles.start()) return;
    const bool works = warp < active;
    const int row = works ? first + warp : first, pos = pos0 + row, lo = a.global ? 0 : pos - kWindow + 1;

    // The queries of heads g and g + 8, times log2(e). Words: FP16, eight steps of 16 dims. Codes: whole numbers of 16 bits, their high bytes in q[0 .. 3], the low ones in q[4 .. 7], four steps of
    // 32 dims, and what one stands for in unit[head].
    unsigned q[8][4];
    float unit[2];
    const float* const query = a.q + static_cast<size_t>(row) * kQDim + (h * kGroup + g) * kHeadDim;
    if constexpr (GK != 0) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float x[4][8], most = 1e-20f;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const float4 v = *reinterpret_cast<const float4*>(query + e * 8 * kHeadDim + b * 16 + 4 * t);
                x[b >> 1][4 * (b & 1)] = v.x, x[b >> 1][4 * (b & 1) + 1] = v.y, x[b >> 1][4 * (b & 1) + 2] = v.z, x[b >> 1][4 * (b & 1) + 3] = v.w;
                most = fmaxf(most, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
            most = quad_max(most);
            const float whole = __fdiv_rn(32512.0f, most);
            unit[e] = __fmul_rn(__fdiv_rn(most, 32512.0f), kLog2e);
#pragma unroll
            for (int k = 0; k < 4; ++k)
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    unsigned high = 0, low = 0;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int n = static_cast<int>(rintf(__fmul_rn(x[k][4 * b + c], whole)));                      // -32,512 .. 32,512: the high byte stays within -127 .. 127
                        high |= (static_cast<unsigned>((n + 128) >> 8) & 255u) << (8 * c), low |= (static_cast<unsigned>(n) & 255u) << (8 * c);
                    }
                    q[k][e + 2 * b] = high, q[4 + k][e + 2 * b] = low;
                }
        }
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float2 v = *reinterpret_cast<const float2*>(query + (r & 1) * 8 * kHeadDim + k * 16 + (r >> 1) * 8 + 2 * t);
                q[k][r] = halves(__fmul_rn(v.x, kLog2e), __fmul_rn(v.y, kLog2e));
            }
    }
    // the scales 2 pair and 2 pair + 1 of a cell's head, FP16; if there is one alone, that. A side of 32 bytes has a slot for each head
    const int first_k = a.side[0].scale + (GK == 8 ? 0 : h * GK), first_v = a.side[1].scale + (GV == 8 ? 0 : h * GV);
    const auto scales = [&](const uint8_t* part, bool value, int key, int pair) -> unsigned {
        const uint16_t* const at = reinterpret_cast<const uint16_t*>(part + kKeys * kHeadDim + key * 16) + (value ? first_v : first_k) + 2 * pair;
        return (value ? GV : GK) == 1 ? *at : *reinterpret_cast<const unsigned*>(at);
    };
    const auto scale_in = [](unsigned two, int which) {
        const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&two));
        return which ? v.y : v.x;
    };

    // The scores of a tile's keys in base 2, of codes over unit: [8 keys][heads g, g + 8 x keys 2 t, 2 t + 1]
    const auto scores = [&](const uint8_t* part, float (&s)[kOctets][4]) {
        if constexpr (GK == 0) {
            constexpr bool kOnce = GV != 0;                   // beside codes a product of 16 dims is rounded once to FP16 and added in FP32. Beside words that brings nothing: the card's power is the limit
            if (!kOnce)
#pragma unroll
                for (int n = 0; n < kOctets; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
            for (int b = 0; b < kOctets / 2; ++b)
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    unsigned f[4];
                    ldmatrix(f, reinterpret_cast<const __half*>(part) + word_at<kKeys>(b * 16 + (lane & 7) + (lane >> 4) * 8, k * 16 + ((lane >> 3) & 1) * 8));
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        if constexpr (!kOnce) {
                            mma_fp16(s[2 * b + n], q[k], f[2 * n], f[2 * n + 1]);
                            continue;
                        }
                        unsigned x[2];
                        mma_fp16_once(x, q[k], f[2 * n], f[2 * n + 1]);
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&x[i]));
                            float* const at = &s[2 * b + n][2 * i];
                            at[0] = k ? __fadd_rn(at[0], v.x) : v.x, at[1] = k ? __fadd_rn(at[1], v.y) : v.y;
                        }
                    }
                }
        } else {
            constexpr int kSteps = 4 / GK;
#pragma unroll
            for (int b = 0; b < kOctets / 2; ++b) {
                unsigned two[4][(GK + 1) / 2];                // of the keys 2 t, 2 t + 1 of two eights
#pragma unroll
                for (int n = 0; n < 4; ++n)
#pragma unroll
                    for (int pair = 0; pair < (GK + 1) / 2; ++pair) two[n][pair] = scales(part, false, b * 16 + (n >> 1) * 8 + 2 * t + (n & 1), pair);
#pragma unroll
                for (int i = 0; i < GK; ++i) {
                    int high[2][4] = {}, low[2][4] = {};
#pragma unroll
                    for (int k = i * kSteps; k < (i + 1) * kSteps; ++k) {
                        unsigned f[4];
                        ldmatrix(f, part + code_at(b * 16 + (lane & 7) + (lane >> 4) * 8, 2 * k + ((lane >> 3) & 1)));
#pragma unroll
                        for (int n = 0; n < 2; ++n) mma_s8(high[n], q[k], f[2 * n], f[2 * n + 1]), mma_s8(low[n], q[4 + k], f[2 * n], f[2 * n + 1]);
                    }
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        const float scale = scale_in(two[n][i >> 1], i & 1);
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int c = 2 * e + (n & 1);
                            const float x = sum_of(high[n >> 1][c], low[n >> 1][c]);
                            s[2 * b + (n >> 1)][c] = i ? __fmaf_rn(x, scale, s[2 * b + (n >> 1)][c]) : __fmul_rn(x, scale);
                        }
                    }
                }
            }
        }
    };

    // The online softmax. What a row has summed so far, l of the exponentials and o of the values, counts in units of 2^ref with ref a whole number, so a new ref multiplies them by a power of two,
    // `keep`, and rounds nothing. Weights of words: ref is the least above all scores so far, the exponentials stay within 1. Weights of codes: every tile has its own ref, the one with which its
    // largest weight takes the 16 bits; far below the highest ref so far a tile counts for nothing, and ref stops there.
    // o: of words the dims 8 d + 2 t and the next one, of codes 8 d + 4 t and 4 t + 2 (d even), the odd dims beside them in d + 1.
    constexpr float kFar = -1e20f, kDeep = 60.f;
    float ref[2], highest[2], l[2], o[kHeadDim / 8][4];
    float* const held = a.state + (static_cast<size_t>(row) * kKvHeads + h) * kState * 32 + lane;
    const auto each = [&](const auto& f) {                    // f(a number of the state, where it waits between two rounds)
#pragma unroll
        for (int i = 0; i < kHeadDim / 2; ++i) f(o[i / 4][i % 4], held + i * 32);
#pragma unroll
        for (int e = 0; e < 2; ++e) f(l[e], held + (64 + e) * 32), f(ref[e], held + (66 + e) * 32), f(highest[e], held + (68 + e) * 32);
    };
    if (a.first) {
        l[0] = l[1] = 0.f, ref[0] = ref[1] = highest[0] = highest[1] = kFar;
#pragma unroll
        for (int d = 0; d < kHeadDim / 8; ++d) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.f;
    } else each([](float& x, const float* at) { x = *at; });
    // of 8 groups the scales of the values are read twice, else kept from the first time: registers are few
    constexpr bool kTwice = GV == 8;
    constexpr int kPairs = (GV + 1) / 2;
    const auto sums = [&](const uint8_t* part, const unsigned (&size)[kMine][2], const float (&p)[2][kMine], const float (&keep)[2]) {
        if constexpr (GV == 0) {
#pragma unroll
            for (int b = 0; b < kOctets / 2; ++b) {
                unsigned w[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) w[r] = halves(p[r & 1][4 * b + (r & 2)], p[r & 1][4 * b + (r & 2) + 1]);
#pragma unroll
                for (int d = 0; d < kHeadDim / 8; d += 2) {
                    unsigned f[4], sixteen[2][2];
                    ldmatrix_t(f, reinterpret_cast<const __half*>(part) + word_at<kKeys>(b * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, d * 8 + (lane >> 4) * 8));
                    mma_fp16_once(sixteen[0], w, f[0], f[1]);
                    mma_fp16_once(sixteen[1], w, f[2], f[3]);
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&sixteen[n >> 1][n & 1]));
                        float* const sum = &o[d + (n >> 1)][2 * (n & 1)];
                        sum[0] = b ? __fadd_rn(sum[0], v.x) : __fmaf_rn(sum[0], keep[n & 1], v.x);
                        sum[1] = b ? __fadd_rn(sum[1], v.y) : __fmaf_rn(sum[1], keep[n & 1], v.y);
                    }
                }
            }
        } else {
            constexpr int kBlocks = kHeadDim / 16 / GV;       // of 16 dims in a group
#pragma unroll
            for (int i = 0; i < GV; ++i) {
                // the weights as whole numbers, in the order in which the transposed codes come: an A fragment has the keys 2 t, 2 t + 1 of two eights
                unsigned high[2][4], low[2][4];               // [32 keys]
#pragma unroll
                for (int b = 0; b < kOctets / 2; ++b) {
                    float scale[4];
#pragma unroll
                    for (int n = 0; n < 4; ++n) scale[n] = scale_in(kTwice ? scales(part, true, b * 16 + (n >> 1) * 8 + 2 * t + (n & 1), i >> 1) : size[4 * b + n][kTwice ? 0 : i >> 1], i & 1);
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        unsigned two[2];                      // to nearest: the low bits of 2^23 + n
#pragma unroll
                        for (int n = 0; n < 2; ++n)
                            two[n] = __byte_perm(__float_as_uint(__fmaf_rn(p[e][4 * b + 2 * n], scale[2 * n], 8388608.0f)),
                                                 __float_as_uint(__fmaf_rn(p[e][4 * b + 2 * n + 1], scale[2 * n + 1], 8388608.0f)), 0x5410u);
                        low[b >> 1][e + 2 * (b & 1)] = __byte_perm(two[0], two[1], 0x6420u);
                        high[b >> 1][e + 2 * (b & 1)] = __byte_perm(two[0], two[1], 0x7531u);
                    }
                }
#pragma unroll
                for (int d = i * kBlocks; d < (i + 1) * kBlocks; ++d) {
                    int up[2][4] = {}, down[2][4] = {};       // the sums with the high and the low bytes, for the even dims 4 t, 4 t + 2 of the sixteen and for the odd ones behind them
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        unsigned f[4];
                        ldmatrix_t(f, part + code_at(k * 32 + lane, d));                                             // four eights of keys, each thread the dims 2 g, 2 g + 1 of the keys 2 t, 2 t + 1
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            const unsigned b0 = __byte_perm(f[0], f[1], n ? 0x7531u : 0x6420u), b1 = __byte_perm(f[2], f[3], n ? 0x7531u : 0x6420u);
                            mma_u8(up[n], high[k], b0, b1);
                            mma_u8(down[n], low[k], b0, b1);
                        }
                    }
#pragma unroll
                    for (int n = 0; n < 2; ++n)
#pragma unroll
                        for (int c = 0; c < 4; ++c) o[2 * d + n][c] = __fmaf_rn(o[2 * d + n][c], keep[c >> 1], sum_of(up[n][c], down[n][c]));
                }
            }
        }
    };

    Turn x, before;
    for (; x.i < count; before = x, x.next(a.stages)) {
        tiles.wait(x);
        if (works) {
            const uint8_t* const keys = sm + x.s * Tiles::kStage;
            const uint8_t* const values = keys + Tiles::kValuesAt;
            const int from = (t0 + x.i) * kKeys;
            float s[kOctets][4];
            scores(keys, s);
            if (from < lo || from + kKeys - 1 > pos)          // keys that this row does not see: only at the ends
#pragma unroll
                for (int n = 0; n < kMine; ++n) {
                    const int key = from + (n >> 1) * 8 + 2 * t + (n & 1);
                    if (key < lo || key > pos) s[n >> 1][n & 1] = s[n >> 1][2 + (n & 1)] = kNoKey;
                }
            // Codes: the scales of the values, and what the exponent of the largest leaves of 16 bits: an FP16 number is below 2047 / 1024 times its power of two, so no weight comes above 65,504.
            unsigned size[kMine][2];
            float room = 0.f;
            if constexpr (GV != 0) {
                unsigned top = 0;
#pragma unroll
                for (int n = 0; n < kMine; ++n)
#pragma unroll
                    for (int pair = 0; pair < kPairs; ++pair) {
                        const unsigned two = scales(values, true, (n >> 1) * 8 + 2 * t + (n & 1), pair);
                        if constexpr (!kTwice) size[n][pair] = two;
                        top = max_halves(top, two);
                    }
                if (from + kKeys - 1 > pos) {                 // the row's own tile: without the keys behind the row, for which of them are there already depends on where the prompt is cut
                    top = 0;
#pragma unroll 1
                    for (int n = 0; n < kMine; ++n) {
                        const int key = (n >> 1) * 8 + 2 * t + (n & 1);
                        if (from + key > pos) break;
#pragma unroll
                        for (int pair = 0; pair < kPairs; ++pair) top = max_halves(top, scales(values, true, key, pair));
                    }
                }
                top = max_halves(top, __shfl_xor_sync(0xFFFFFFFFu, top, 1));
                top = max_halves(top, __shfl_xor_sync(0xFFFFFFFFu, top, 2));
                room = __int2float_rn(30 - static_cast<int>(max(top >> 16, top & 0xFFFFu) >> 10));
            }
            float p[2][kMine], keep[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float top = kNoKey, sum = 0.f;
#pragma unroll
                for (int n = 0; n < kMine; ++n) top = fmaxf(top, s[n >> 1][2 * e + (n & 1)]);
                top = quad_max(top);
                if constexpr (GK != 0) top = __fmul_rn(top, unit[e]);
                const float now = GV ? fmaxf(__fsub_rn(ceilf(top), room), __fsub_rn(highest[e], kDeep)) : fmaxf(ceilf(top), highest[e]);
                keep[e] = exp2_fast(__fsub_rn(ref[e], now));
                ref[e] = now, highest[e] = fmaxf(highest[e], now);
#pragma unroll
                for (int n = 0; n < kMine; ++n) {
                    const float score = s[n >> 1][2 * e + (n & 1)];
                    p[e][n] = exp2_fast(GK ? __fmaf_rn(score, unit[e], -now) : __fsub_rn(score, now));
                    sum = __fadd_rn(sum, p[e][n]);
                }
                l[e] = __fmaf_rn(l[e], keep[e], sum);
            }
            sums(values, size, p, keep);
        }
        tiles.leave(x, before);
    }
    if (!works) return;
    if (!a.last) {
        each([](const float& x, float* at) { *at = x; });
        return;
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float scale = 1.0f / quad_sum(l[e]);
        const int head = h * kGroup + g + 8 * e;
        float* const out = a.out + static_cast<size_t>(row) * kQDim + head * kHeadDim;
        const float* const gate = a.gate + static_cast<size_t>(row) * a.gate_stride + head * kHeadDim;
        // the thread's dims of the head in their order, kNear of them side by side: of codes 16 b + 4 t + 0 .. 3, of words 8 d + 2 t + 0, 1
        constexpr int kMineDims = kHeadDim / 4, kNear = GV ? 4 : 2;
        float y[kMineDims];
#pragma unroll
        for (int i = 0; i < kMineDims; ++i) y[i] = __fmul_rn(GV ? o[2 * (i >> 2) + (i & 1)][2 * e + (i >> 1 & 1)] : o[i >> 1][2 * e + (i & 1)], scale);
        if (a.turned) {                                       // the strides 1, 2, 4 .. 64: between two places of y, or between two threads
            const auto within = [&](int k) {
#pragma unroll
                for (int i = 0; i < kMineDims; ++i)
                    if (!(i & k)) { const float sum = __fadd_rn(y[i], y[i | k]), less = __fsub_rn(y[i], y[i | k]); y[i] = sum, y[i | k] = less; }
            };
            const auto across = [&](int k) {
#pragma unroll
                for (int i = 0; i < kMineDims; ++i) y[i] = __fmaf_rn(y[i], t & k ? -1.f : 1.f, __shfl_xor_sync(0xFFFFFFFFu, y[i], k));
            };
#pragma unroll
            for (int k = 1; k < kNear; k <<= 1) within(k);
            across(1), across(2);
#pragma unroll
            for (int k = kNear; k < kMineDims; k <<= 1) within(k);
#pragma unroll
            for (int i = 0; i < kMineDims; ++i) y[i] = __fmul_rn(y[i], kKvTurnBack);
        }
#pragma unroll
        for (int i = 0; i < kMineDims; i += 2) {
            const int dim = i / kNear * kNear * 4 + kNear * t + i % kNear;
            const float2 z = *reinterpret_cast<const float2*>(gate + dim);
            *reinterpret_cast<float2*>(out + dim) = make_float2(__fmul_rn(y[i], sigmoid(z.x)), __fmul_rn(y[i + 1], sigmoid(z.y)));
        }
    }
}

using Encode = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                            CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
bool tensor_map(TensorMap& out, CUtensorMapDataType type, int rank, const void* base, const cuuint64_t* dim, const cuuint64_t* strides, const cuuint32_t* box, CUtensorMapSwizzle swizzle) {
    static const Encode encode = [] {
        void* f = nullptr;
        cudaDriverEntryPointQueryResult r{};
        const bool ok = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &f, 12000, cudaEnableDefault, &r) == cudaSuccess && r == cudaDriverEntryPointSuccess;
        return ok ? reinterpret_cast<Encode>(f) : nullptr;
    }();
    const cuuint32_t step[3] = {1, 1, 1};
    CUtensorMap m;
    if (!encode || encode(&m, type, static_cast<cuuint32_t>(rank), const_cast<void*>(base), dim, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                          CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) return false;
    std::memcpy(&out, &m, sizeof(out));
    return true;
}
bool maps_of(Side& side, int keys, bool codes) {              // the tensor maps for tiles of `keys` cells
    const cuuint64_t there = static_cast<cuuint64_t>(side.there), stride = static_cast<cuuint64_t>(side.stride);
    const cuuint32_t tile = static_cast<cuuint32_t>(keys);
    if (!codes) {
        const cuuint32_t box[3] = {64, 1, tile};
        const cuuint64_t dim[3] = {kHeadDim, kKvHeads, there}, strides[2] = {kHeadDim * 2, stride};
        return tensor_map(side.map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, side.at, dim, strides, box, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    const cuuint32_t box[2] = {128, tile}, scale_box[2] = {16, tile};
    const cuuint64_t dim[2] = {kKvDim, there}, scale_dim[2] = {static_cast<cuuint64_t>(16 + side.slot), there};
    return tensor_map(side.map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, side.at, dim, &stride, box, CU_TENSOR_MAP_SWIZZLE_128B) &&
           tensor_map(side.scale_map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, side.at + side.scales, scale_dim, &stride, scale_box, CU_TENSOR_MAP_SWIZZLE_NONE);
}

// Cells first .. first + n - 1 of a cache, opened: their keys, their values (null: not these) as FP16 words [cell][256]. A thread opens 32 values.
constexpr int kOpenThreads = 256, kOpenedBytes = 2 * kKvDim;
__global__ void open_kernel(const __grid_constant__ LayerKv kv, int first, int n, __half* keys, __half* values) {
    let_next_start();
    wait_ahead();
    const int i = blockIdx.x * kOpenThreads + threadIdx.x, piece = i % 8, cell = i / 8;
    const bool value = blockIdx.y ? true : !keys;
    if (cell >= n) return;
    const KvForm f = value ? kv.form.v : kv.form.k;
    const uint8_t* const unit = value ? static_cast<const uint8_t*>(kv.v) + (first + cell) * kv.v_stride : static_cast<const uint8_t*>(kv.k) + (first + cell) * kv.k_stride;
    __half* const to = (value ? values : keys) + static_cast<size_t>(i) * kKvPiece;
    kv_open_cell(f, unit, unit + kv.side(value), piece * kKvPiece, [&](int d) { return to + d; });
}

int sms_here() {                                              // of the current card
    int device = 0, sms = 1;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    return sms;
}
template <int GK, int GV>
bool run_prompt(const AttnPrompt& a, int rows, cudaStream_t s) {
    constexpr int kKeys = kTile<GK, GV>, kStage = part_bytes(kKeys, GK) + part_bytes(kKeys, GV);
    const KvForms& form = a.kv.form;
    if (!a.global && (a.kv.cells % kKeys || !form.words())) return false;
    const int keys = static_cast<int>(a.pos0 + rows), tiles = (keys + kKeys - 1) / kKeys;                            // positions, of which a window layer's cache holds the last ones
    const bool open[2] = {!GK && form.k > KvForm::Fp16, !GV && form.v > KvForm::Fp16};
    // Rounds: as many tiles at a time as find room when they are opened, beside the state of the rows if one round does not do
    const size_t tile = static_cast<size_t>(kKeys * kOpenedBytes) * (open[0] + open[1]), state = tile * tiles > a.scratch_bytes ? (rows * kStateBytes + 127) / 128 * 128 : 0;
    const int most = !tile || !state ? tiles : a.scratch_bytes < state ? 0 : static_cast<int>(std::min<size_t>((a.scratch_bytes - state) / tile, tiles));
    if (!most) return false;
    PromptArgs p{};
    p.q = a.q, p.gate = a.gate, p.gate_stride = a.gate_stride, p.pos0 = a.pos0, p.out = a.out, p.global = a.global, p.turned = kv_turned(form.v), p.rows = rows;
    p.state = state ? static_cast<float*>(a.scratch) : nullptr;
    const bool copies = pdl_supported();                      // the same cards have tensor copies
    p.stages = copies ? std::min(5, (kBlockShared - kBarriers) / kStage) : 3;
    // Whole blocks as long as they fill whole waves of the card's SMs (one block an SM), then what is left in one wave of smaller blocks, so that no SM idles in the last one.
    const int sms = sms_here();
    p.big = kKvHeads * ((rows + kWarps - 1) / kWarps) / sms * sms / kKvHeads * kKvHeads;
    p.split = rows - std::min(rows, p.big / kKvHeads * kWarps);
    int blocks = p.big;
    if (p.split) {
        p.small = std::min(kWarps, (p.split * kKvHeads + sms - 1) / sms);
        blocks += kKvHeads * ((p.split + p.small - 1) / p.small);
    }
    const size_t shared = static_cast<size_t>(p.stages * kStage + (copies ? kBarriers : 0));
    if (cudaFuncSetAttribute(prompt_kernel<GK, GV>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared)) != cudaSuccess) return false;          // of the current card
    for (p.from = 0; p.from < tiles; p.from = p.end) {
        p.end = std::min(p.from + most, tiles), p.first = p.from == 0, p.last = p.end == tiles;
        const int first = p.from * kKeys, n = std::min(p.end * kKeys, keys) - first;
        __half* words[2] = {};
        for (int kind = 0; kind < 2; ++kind) {
            Side& side = p.side[kind];
            const int groups = kind ? GV : GK, scales = a.kv.side(kind);
            if (open[kind]) {
                words[kind] = reinterpret_cast<__half*>(static_cast<uint8_t*>(a.scratch) + state + (kind && open[0] ? static_cast<size_t>(most) * kKeys * kOpenedBytes : 0));
                side.at = reinterpret_cast<const uint8_t*>(words[kind]), side.stride = kOpenedBytes, side.base = first, side.there = n, side.ring = most * kKeys;
            } else {
                side.at = static_cast<const uint8_t*>(kind ? a.kv.v : a.kv.k), side.stride = kind ? a.kv.v_stride : a.kv.k_stride, side.base = 0;
                side.there = static_cast<int>(std::min<int64_t>(a.kv.cells, keys)), side.ring = static_cast<int>(a.kv.cells);
                side.scales = scales & ~15, side.slot = groups == 8 ? 16 : 0, side.scale = groups == 8 ? 0 : (scales & 15) / 2;
            }
            if (copies && !maps_of(side, kKeys, groups != 0)) return false;
        }
        if (tile) launch(open_kernel, dim3(static_cast<unsigned>((n * 8 + kOpenThreads - 1) / kOpenThreads), open[0] && open[1] ? 2 : 1), kOpenThreads, 0, s, a.kv, first, n, words[0], words[1]);
        launch(prompt_kernel<GK, GV>, dim3(static_cast<unsigned>(blocks)), kWarps * 32, shared, s, p);
    }
    return true;
}

}  // namespace

bool attn_prompt(const AttnPrompt& a, int rows, cudaStream_t s) {
    if (rows <= 0) return true;
    const int k = groups_of(a.kv.form.k), v = groups_of(a.kv.form.v);
    if (k == v && k == 4) return run_prompt<4, 4>(a, rows, s);
    if (k == v && k == 2) return run_prompt<2, 2>(a, rows, s);
    if (k == v && k == 1) return run_prompt<1, 1>(a, rows, s);
    if (k == 4 && !v) return run_prompt<4, 0>(a, rows, s);
    switch (v) {                                              // the keys come as words
        case 1: return run_prompt<0, 1>(a, rows, s);
        case 2: return run_prompt<0, 2>(a, rows, s);
        case 4: return run_prompt<0, 4>(a, rows, s);
        case 8: return run_prompt<0, 8>(a, rows, s);
        default: return run_prompt<0, 0>(a, rows, s);
    }
}

int attn_prompt_rows(int most) {
    const int wave = sms_here() * kWarps / kKvHeads, whole = most / wave * wave;
    return most - whole <= most / 16 ? whole : most;
}

}  // namespace bfuzed::muse
