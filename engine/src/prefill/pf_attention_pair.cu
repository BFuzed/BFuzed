// The prompt's attention over a cache whose keys and values are each in a form of their own (kv/kv_form.hpp). The groups of 8 tokens, their merged block lists, the tiles in ascending order and
// the online softmax are those of pf_attention.cu. One kernel serves every pair, each side goes one of two ways:
//   8 bits (kv_group): the stored codes go to the INT8 tensor cores as they are, at four times the rate of 16-bit words, and the sums are exact. The other factor becomes a code of 16 bits,
//     n = 256 h + l, in two products. For the keys that is the query, against its row's largest value; for the values probability x scale of the cell, against the largest one among the cells
//     that the row sees in the tile, so no other row and no cell that it does not see has a part in it. A cell is code x scale here; it is not rounded to a word first. The cells of the values
//     are turned (kv/kv_form.hpp), and so is their weighted sum: every row of the output is turned back once, behind the last tile. How many values share a scale is a number here, 16 to 128.
//     A product takes 32 dims of the keys at once: keys with a scale for 16 get two, each with zeros in the place of the other half's codes.
//   every other form: BF16 words and the products of pf_attention.cu. With words on both sides the output is that of its kernel over a BF16 cache with the same words, bit for bit; where the values
//     are stored turned (int4) it is turned back at the end here too.
// A side that has to be opened is opened before, once for the chunk, into scratch the caller lends (AttnArgs), and rows in RAM are fetched there in the same pass. If the chunk reads more than
// the scratch takes, its blocks come in rounds and the sums of the rows wait in the scratch in between. A tile that still needs a row of an earlier round reads it where it lies, and without
// scratch every row is read like that. None of this changes a bit of the output.
//
// To sweep a cache of 8 bits on the INT8 cores, with the probabilities and the cells' scales in one code, is the design of Infernix (Apache-2.0, THIRD_PARTY_LICENSES.md).
#include "pf_attention_pair.hpp"
#include "pf_mma.cuh"
#include "kv/kv_tiers.hpp"

#include <algorithm>
#include <cfloat>
#include <type_traits>
#include <vector>

namespace bfuzed {
namespace pf {
namespace {
constexpr int kG = kAttnGroup, kQ = kG * 8, kDim = 256;                       // tokens of a group, its queries of one KV head

struct Side {                         // the keys or the values of the cache
    KvForm form;
    bool as_stored;                   // the kernel reads the rows as the cache has them: 8 bits, or BF16 words
    KvPart part, ready;               // a block's 8 rows in the cache, and when they were made ready: as stored, or 256 words each
};
Side side_of(KvForm f) {
    const bool as_stored = kv_group(f) || f == KvForm::Bf16;
    return {f, as_stored, kv_part_of(f), kv_part_of(as_stored ? f : KvForm::Bf16)};
}
struct PairRows {                     // where the kernel finds the rows of a layer
    Side side[2];                     // keys, values
    uint8_t* const* page;             // [block / 16]
    const uint8_t* in_ram;            // [block / 16]
    uint8_t* ready[2];                // keys, values: the rows that were made ready, [place][4 tokens][2 heads]; null: none
    int32_t* place;                   // [block] its place there, -1: it has none. null: the place is the block's number
    size_t sums;                      // between two rounds the sums of head h wait here behind ready[h]
};

// ---------------- rows made ready ----------------
// The n blocks of `list`, or without one the blocks 0 .. n - 1; `wanted`: a bit for a block in RAM that the chunk reads, the others in RAM stay out.
__global__ void __launch_bounds__(256) pf_ready_rows_kernel(PairRows rows, const int32_t* __restrict__ list, int n, const uint32_t* __restrict__ wanted) {
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        const int blk = list ? list[i] : i;
        const bool far = rows.in_ram[blk >> 4] != 0;
        if (wanted && far && !(wanted[blk >> 5] >> (blk & 31) & 1u)) continue;
        if (list && threadIdx.x == 0) rows.place[blk] = i;
        const uint8_t* const block = rows.page[blk >> 4] + static_cast<size_t>(blk & 15) * (rows.side[0].part.bytes + rows.side[1].part.bytes);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const Side& x = rows.side[s];
            const uint8_t* const from = block + (s ? rows.side[0].part.bytes : 0);
            uint8_t* const to = rows.ready[s] + static_cast<size_t>(i) * x.ready.bytes;
            if (x.as_stored) {
                for (int c = threadIdx.x; far && c < x.part.bytes / 16; c += 256) reinterpret_cast<uint4*>(to)[c] = reinterpret_cast<const uint4*>(from)[c];
            } else {
                const int row = threadIdx.x >> 5, at = (threadIdx.x & 31) * 8;
                *reinterpret_cast<uint4*>(to + x.ready.row_at(row) + 2 * at) = kv_row_words(x.form, from + x.part.row_at(row), from + x.part.side_at(row), at);
            }
        }
    }
}

// ---------------- the attention ----------------
// The card has room for one block of this size on each of its processors (their shared memory), so nothing outside of a block hides its waits. Therefore 12 warps, three on each scheduler: 16 queries
// belong to two warps that compute, each with half of the keys' products and half of the values' (128 dims), and one more fetches. While step n is computed the fetching warps bring the rows of
// step n + 1 and look up where the next ones are; all meet at the end of every step. The computing warps never wait for memory.
constexpr int kSets = kQ / 16, kWorkers = kSets * 2 * 32, kFetchers = 128;                      // 16 queries are a set. Threads that compute, threads that fetch
constexpr size_t kSumsBytes = 17 * kWorkers * sizeof(float4);                                    // the sums of a block between two rounds

// Tiles, and the shared memory of a block (at most 99 KB). A turn is one of two places that are filled and read in turns. K8: keys in 8 bits; VG: the values that share a scale, 0: values in words.
// A table of scales is [dims / what a scale serves][lane & 3][the lane's 8 keys], FP32, or FP16 where 16 values share one: beside keys in words there is no room for 16 numbers a row in FP32. Keys have a
// scale for every 32 dims there, for a product takes as many, or for 16.
__host__ __device__ constexpr int scales_of_row(int group) { return group ? kDim / group : 0; }
template <bool K8, int VG>
struct Shape {
    static constexpr int kKeys = K8 || VG ? 32 : 16;          // keys of a tile: INT8 products take 32 at a time; without them the tile of the BF16 kernel, on which its bits depend
    static constexpr int kStep = K8 ? 32 : 16;                // keys fetched at a time: beside queries in words there is no room for two times 32 rows of words
    static constexpr int kParts = kKeys / kStep;
    static constexpr int kKRow = K8 ? kDim : 2 * kDim, kVRow = VG ? kDim : 2 * kDim;
    static constexpr int kKTable = K8 * scales_of_row(32) * kKeys * 4;                      // twice as many of half the size take the same
    static constexpr int kVTable = scales_of_row(VG) * kKeys * (VG == 16 ? 2 : 4);
    static constexpr int kKAt = 2 * kQ * kKRow;               // behind the queries: their high halves, then the low ones
    static constexpr int kVAt = kKAt + 2 * kStep * kKRow;
    static constexpr int kKScaleAt = kVAt + 2 * kKeys * kVRow;
    static constexpr int kVScaleAt = kKScaleAt + 2 * kKTable;
    static constexpr int kBytes = kVScaleAt + 2 * kVTable;
    static_assert(kSets * (kKeys / 8) * 32 * 16 <= kStep * kKRow, "the scores of a tile change hands in the place of its keys");
};
constexpr int kWhereItLies = 16;      // a block's row is not ready: opened, or fetched from RAM, by the kernel itself

__device__ __forceinline__ int piece_at(int row_bytes, int row, int piece) { return row * row_bytes + ((piece ^ (row & 7)) << 4); }     // 16 bytes; swizzled for the matrix loads
template <int kId, int kCount>
__device__ __forceinline__ void meet() { asm volatile("bar.sync %0, %1;" ::"n"(kId), "n"(kCount) : "memory"); }      // a barrier for the threads that compute, or for those that fetch, alone

// the first tile whose last block is not below key
template <int kBlocks>
__device__ __forceinline__ int first_tile(const uint32_t* u, int nb, int n_tiles, uint32_t key) {
    int lo = 0, hi = n_tiles;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (u[1 + min(mid * kBlocks + kBlocks - 1, nb - 1)] >> 8 < key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

template <int N>
__device__ __forceinline__ float largest(const float (&x)[N]) {      // as a tree: no step waits for the one before
    static_assert(N == 4 || N == 8);
    const float a = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));
    if constexpr (N == 4) return a;
    else return fmaxf(a, fmaxf(fmaxf(x[4], x[5]), fmaxf(x[6], x[7])));
}
__device__ __forceinline__ void sum_and_difference(float& a, float& b) {
    const float s = __fadd_rn(a, b);
    b = __fsub_rn(a, b);
    a = s;
}
// H y of 128 numbers (kv/kv_form.hpp), the strides 1 .. 64 in their order. A lane has them in runs of kRun: y[kRun b + k] is number 4 kRun b + kRun (lane & 3) + k, so only two strides cross lanes, kRun and 2 kRun
template <int kRun>
__device__ __forceinline__ void turn_back(float (&y)[32], int lane) {
#pragma unroll
    for (int o = 1; o < kRun; o <<= 1)
#pragma unroll
        for (int i = 0; i < 32; ++i)
            if (!(i & o)) sum_and_difference(y[i], y[i + o]);
#pragma unroll
    for (int o = 1; o < 4; o <<= 1)
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float other = __shfl_xor_sync(0xFFFFFFFFu, y[i], o);
            y[i] = lane & o ? __fsub_rn(other, y[i]) : __fadd_rn(y[i], other);
        }
#pragma unroll
    for (int o = kRun; o < 32; o <<= 1)
#pragma unroll
        for (int i = 0; i < 32; ++i)
            if (!(i & o)) sum_and_difference(y[i], y[i + o]);
}
__device__ __forceinline__ float quad_max(float x) {
    x = fmaxf(x, __shfl_xor_sync(0xFFFFFFFFu, x, 1));
    return fmaxf(x, __shfl_xor_sync(0xFFFFFFFFu, x, 2));
}
__device__ __forceinline__ float quad_sum(float x) {
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 1);
    return x + __shfl_xor_sync(0xFFFFFFFFu, x, 2);
}

// The tiles whose last block lies in [b_lo, b_hi), for the groups group_offset .. of a chunk; a block of threads per group and KV head.
template <bool K8, int VG>
__global__ void __launch_bounds__(kWorkers + kFetchers) pf_attention_pair_kernel(PairRows rows, const float* __restrict__ q_rot, const float* __restrict__ q_full,
                                                                                const uint32_t* __restrict__ uni, uint16_t* __restrict__ out, int start_pos, int T, int group_offset,
                                                                                uint32_t b_lo, uint32_t b_hi) {
    using S = Shape<K8, VG>;
    constexpr bool V8 = VG != 0;
    constexpr int kStepBlocks = S::kStep / 4, kTileBlocks = S::kKeys / 4, kN8 = S::kKeys / 8;
    extern __shared__ __align__(16) uint8_t sm[];
    __shared__ const uint8_t* s_row[2][2][kStepBlocks];       // [turn][keys, values]: the first row of a block for this head
    __shared__ __align__(8) uint8_t s_way[2][2][kStepBlocks]; // how many of its tokens the chunk has, kWhereItLies
    __shared__ uint32_t s_ent[4][kTileBlocks];                // [tile & 3]: (block << 8) | tokens of the group that selected it, 0: no block
    __shared__ float s_unit[K8 ? kQ : 1];                     // what a query's code of 1 stands for
    __shared__ int s_tiles[2];

    const int g = blockIdx.x, bg = blockIdx.y, grp = group_offset + bg;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t4 = lane & 3;
    const int p_base = (start_pos / kG + grp) * kG;           // position of the group's token 0 (may lie before start_pos)
    const uint32_t* const u = uni + static_cast<size_t>(grp) * kAttnUnionStride;
    const int n_blocks = static_cast<int>(u[0]), n_tiles = (n_blocks + kTileBlocks - 1) / kTileBlocks;
    if (tid == 0) {
        s_tiles[0] = b_lo == 0u ? 0 : first_tile<kTileBlocks>(u, n_blocks, n_tiles, b_lo);
        s_tiles[1] = b_hi == 0xFFFFFFFFu ? n_tiles : first_tile<kTileBlocks>(u, n_blocks, n_tiles, b_hi);
    }
    __syncthreads();
    const int ti_beg = s_tiles[0], ti_end = s_tiles[1];
    if (ti_beg >= ti_end) return;
    const int k_bits = K8 ? kv_group_bits(rows.side[0].form) : 0;                              // 2^k_bits dims of a key share a scale

    // ---- the warps that fetch. Step n: S::kStep keys with their values ----
    if (tid >= kWorkers) {
        const int me = tid - kWorkers;
        const auto v_row = [](int n) { return (n / S::kParts & 1) * S::kKeys + n % S::kParts * S::kStep; };      // the values of a step stand behind those of the other steps of its tile
        // Where the rows of a step are, a thread a block, in three parts a step apart, so that each finds what the one before has asked the memory for: the list's entry, the block's page, the rows
        struct Page { uint32_t ent; const uint8_t* at; int place; bool far; };
        const auto entry = [&](int n) { return me < kStepBlocks && n * kStepBlocks + me < n_blocks ? u[1 + n * kStepBlocks + me] : 0u; };
        const auto look_up = [&](uint32_t ent) {
            Page pg{ent, nullptr, -1, false};
            const uint32_t blk = ent >> 8;
            if (ent) {
                pg.at = rows.page[blk >> 4];
                pg.far = rows.in_ram[blk >> 4] != 0;
                if (rows.ready[0]) pg.place = rows.place ? rows.place[blk] : static_cast<int>(blk);
            }
            return pg;
        };
        const auto point = [&](int n, const Page& pg) {
            if (me >= kStepBlocks) return;
            const int blk = static_cast<int>(pg.ent >> 8);
            s_ent[n / S::kParts & 3][n % S::kParts * kStepBlocks + me] = pg.ent;
            const uint8_t* const block = pg.at + static_cast<size_t>(blk & 15) * (rows.side[0].part.bytes + rows.side[1].part.bytes);
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const Side& x = rows.side[s];
                const bool can_read = x.as_stored && !pg.far, ready = !can_read && pg.place >= 0;
                s_row[n & 1][s][me] = ready ? rows.ready[s] + static_cast<size_t>(pg.place) * x.ready.bytes + x.ready.row_at(g) : block + (s ? rows.side[0].part.bytes : 0) + x.part.row_at(g);
                s_way[n & 1][s][me] = static_cast<uint8_t>((pg.ent ? min(4, start_pos + T - 4 * blk) : 0) | (can_read || ready ? 0 : kWhereItLies));
            }
        };
        // A thread brings 16 bytes of scales of a row: threads 0 .. 31 of the keys, 32 .. 63 of the values. Where a side has 32 bytes these are its first half's, and 96 .. 127 and 64 .. 95 bring the second's
        uint4 scales[2];                                      // of the step that is on its way, keys and values
        const int second[2] = {k_bits == 4 && me >= 96 ? 1 : 0, VG == 16 && me >= 64 ? 1 : 0}, of_row[2] = {me - 96 * second[0], me - 32 - 32 * second[1]};
        const auto load_side = [&](int n, int s, auto eight, uint8_t* to) {
            constexpr bool kEight = decltype(eight)::value;
            constexpr int kRow = kEight ? kDim : 2 * kDim, kPieces = kRow / 16;
            const Side& x = rows.side[s];
            const uint8_t* const* const base = s_row[n & 1][s];
            const uint8_t* const ways = s_way[n & 1][s];
            const int next = kEight ? x.part.row_at(2) : 2 * kRow;                             // from a token's row to the next one's, when it is ready; words as stored are as long
            const auto side = [&](int r) { return base[r >> 2] + (x.part.side_at(2 * (r & 3) + g) - x.part.row_at(g)); };       // of row r of the step, as stored
#pragma unroll
            for (int i = 0; i < S::kStep * kPieces / kFetchers; ++i) {
                const int c = me + i * kFetchers, r = c / kPieces, part = c % kPieces, way = ways[r >> 2];
                if (!(way & kWhereItLies)) cp_async16(smem_addr(to + piece_at(kRow, r, part)), base[r >> 2] + (r & 3) * next + 16 * part, (r & 3) < way);
            }
            if constexpr (kEight) {
                const int r = of_row[s];
                scales[s] = make_uint4(0u, 0u, 0u, 0u);
                if (r >= 0 && r < S::kStep && (r & 3) < (ways[r >> 2] & 7)) scales[s] = kv_sixteen(side(r) + 16 * second[s]);
            }
            uint32_t some = reinterpret_cast<const uint32_t*>(ways)[0];
            if constexpr (kStepBlocks == 8) some |= reinterpret_cast<const uint32_t*>(ways)[1];
            if (some & 0x01010101u * kWhereItLies) {
#pragma unroll 1
                for (int c = me; c < S::kStep * kPieces; c += kFetchers) {
                    const int r = c / kPieces, part = c % kPieces, way = ways[r >> 2];
                    if (!(way & kWhereItLies)) continue;
                    uint4 w = make_uint4(0u, 0u, 0u, 0u);
                    if ((r & 3) < (way & 7)) {
                        const uint8_t* const row = base[r >> 2] + x.part.row_at(2 * (r & 3));
                        if constexpr (kEight) w = *reinterpret_cast<const uint4*>(row + 16 * part);
                        else w = kv_row_words(x.form, row, side(r), 8 * part);
                    }
                    *reinterpret_cast<uint4*>(to + piece_at(kRow, r, part)) = w;
                }
            }
        };
        const auto load = [&](int n) {
            load_side(n, 0, std::bool_constant<K8>{}, sm + S::kKAt + (n & 1) * S::kStep * S::kKRow);
            load_side(n, 1, std::bool_constant<V8>{}, sm + S::kVAt + v_row(n) * S::kVRow);
            cp_async_commit();
        };
        const auto arrive = [&](int n) {                      // the rows are there; the scales go where the lanes that need them read them at once
            cp_async_wait<0>();
            // from: which of the 16 bytes' halves is the row's first scale. group: what a scale in the table serves
            const auto spread = [&](int s, int first, auto group, int from, int at) {
                constexpr int kGroup = decltype(group)::value, kEach = kGroup > 32 ? kDim / kGroup : 8;
                const int key = first + of_row[s], place = 8 * (key >> 1 & 3) + 2 * (key >> 3) + (key & 1);
#pragma unroll
                for (int i = 0; i < kEach; ++i) {
                    const uint32_t scale = kv_side_half(scales[s], from + i);
                    if constexpr (kGroup == 16) reinterpret_cast<uint16_t*>(sm + at)[32 * (8 * second[s] + i) + place] = static_cast<uint16_t>(scale);
                    else reinterpret_cast<float*>(sm + at)[32 * i + place] = kv_half_float(scale);
                }
            };
            const auto from = [&](int s) { return (rows.side[s].part.side_at(2 * (of_row[s] & 3) + g) & 15) / 2; };             // blocks lie on multiples of 16 bytes
            if constexpr (K8) if (of_row[0] < S::kStep) {
                const int at = S::kKScaleAt + (n & 1) * S::kKTable;
                if (k_bits > 5) {                             // a scale serves two or four times 32 dims: as many times it goes into the table
                    uint32_t two[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) two[i] = kv_side_half(scales[0], from(0) + (64 * i >> k_bits)) * 0x00010001u;
                    scales[0] = make_uint4(two[0], two[1], two[2], two[3]);
                }
                if (k_bits == 4) spread(0, 0, std::integral_constant<int, 16>{}, 0, at);
                else spread(0, 0, std::integral_constant<int, 32>{}, 0, at);
            }
            if constexpr (V8) if (of_row[1] >= 0 && of_row[1] < S::kStep)
                spread(1, n % S::kParts * S::kStep, std::integral_constant<int, VG>{}, VG > 32 ? from(1) : 0, S::kVScaleAt + (n / S::kParts & 1) * S::kVTable);
        };
        const int n_beg = ti_beg * S::kParts, n_end = ti_end * S::kParts;
        point(n_beg, look_up(entry(n_beg)));
        meet<2, kFetchers>();
        load(n_beg);
        Page pg = look_up(entry(n_beg + 1));
        uint32_t ent = entry(n_beg + 2);
        arrive(n_beg);
        point(n_beg + 1, pg);
        __syncthreads();
        for (int n = n_beg; n < n_end; ++n) {
            if (n + 1 < n_end) {
                load(n + 1);
                pg = look_up(ent);                            // of step n + 2
                ent = entry(n + 3);
                arrive(n + 1);
                point(n + 2, pg);
            }
            __syncthreads();
        }
        return;
    }

    // ---- the queries of the group, x 1/16 (zero rows for positions outside this call) ----
    const int set = warp & 3, half = warp >> 2;               // the two warps of a set run on the same scheduler
    if constexpr (K8) {
#pragma unroll 1
        for (int q = set * 16 + half * 8; q < set * 16 + half * 8 + 8; ++q) {                // eight rows a warp, eight values a lane
            const int t = p_base + (q >> 3) - start_pos;
            float v[8] = {};
            if (t >= 0 && t < T) {
                const float4* const qp = reinterpret_cast<const float4*>(q_rot + static_cast<size_t>(t) * 4096 + (g * 8 + (q & 7)) * kDim + lane * 8);
                const float4 a = qp[0], b = qp[1];
                v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
            }
            float top = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) top = fmaxf(top, fabsf(v[i]));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, o));
            const float inv = top > 1e-30f ? kv_div(32512.0f, top) : 0.0f;                   // h and l both fit in a signed byte: |n| <= 127 x 256
            uint32_t h[2] = {0u, 0u}, l[2] = {0u, 0u};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t n = __float_as_uint(fmaf(v[i], inv, 12582912.0f));            // 1.5 x 2^23 + the rounded number: its low 16 bits are n
                l[i >> 2] |= (n & 255u) << (8 * (i & 3));
                h[i >> 2] |= (n + 128u >> 8 & 255u) << (8 * (i & 3));                        // l is signed
            }
            uint8_t* const to = sm + piece_at(kDim, q, lane >> 1) + 8 * (lane & 1);
            *reinterpret_cast<uint2*>(to) = make_uint2(h[0], h[1]);
            *reinterpret_cast<uint2*>(to + kQ * kDim) = make_uint2(l[0], l[1]);
            if (lane == 0) s_unit[q] = kv_div(top * 0.0625f, 32512.0f);
        }
    } else {
        for (int c = tid; c < kQ * 32; c += kWorkers) {
            const int q = c >> 5, part = c & 31, t = p_base + (q >> 3) - start_pos;
            uint4 h = make_uint4(0, 0, 0, 0), l = h;
            if (t >= 0 && t < T) {
                const float4* const qp = reinterpret_cast<const float4*>(q_rot + static_cast<size_t>(t) * 4096 + (g * 8 + (q & 7)) * kDim + part * 8);
                const float4 a = qp[0], b = qp[1];
                const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                uint16_t hw[8], lw[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) split_hi_lo<true>(v[i] * 0.0625f, hw[i], lw[i]);
                h = make_uint4(pack16(hw[0], hw[1]), pack16(hw[2], hw[3]), pack16(hw[4], hw[5]), pack16(hw[6], hw[7]));
                l = make_uint4(pack16(lw[0], lw[1]), pack16(lw[2], lw[3]), pack16(lw[4], lw[5]), pack16(lw[6], lw[7]));
            }
            *reinterpret_cast<uint4*>(sm + piece_at(2 * kDim, q, part)) = h;
            *reinterpret_cast<uint4*>(sm + kQ * 2 * kDim + piece_at(2 * kDim, q, part)) = l;
        }
    }

    // the two queries this lane holds in the 16 x 8 fragments, and the row it names for the loads of the 16 queries
    const int row0 = set * 16 + (lane >> 2), row1 = row0 + 8, arow = set * 16 + (lane & 7) + (lane >> 3 & 1) * 8;
    const int tk0 = row0 >> 3, tk1 = row1 >> 3, pos0 = p_base + tk0, pos1 = p_base + tk1;

    float mx0 = -FLT_MAX, mx1 = -FLT_MAX, ls0 = 0.0f, ls1 = 0.0f;
    // The output, 16 queries x this half's 128 dims (from d0). Values in words: acc[n] = {row0, row1} x dims d0 + 8 n + 2 t4, + 1. In 8 bits: acc[2 b + r] = row r, dims d0 + 16 b + 4 t4 .. + 3.
    const int d0 = 128 * half;
    float acc[16][4];
    const auto sums = [&]() { return reinterpret_cast<float4*>((g ? rows.ready[1] : rows.ready[0]) + rows.sums) + static_cast<size_t>(bg) * 17 * kWorkers + tid; };      // between two rounds
    if (ti_beg == 0) {
#pragma unroll
        for (int i = 0; i < 16; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    } else {
        const float4 *const from = sums(), m = from[16 * kWorkers];
        mx0 = m.x; ls0 = m.y; mx1 = m.z; ls1 = m.w;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float4 v = from[i * kWorkers];
            acc[i][0] = v.x; acc[i][1] = v.y; acc[i][2] = v.z; acc[i][3] = v.w;
        }
    }
    __syncthreads();
    const float unit0 = K8 ? s_unit[row0] : 1.0f, unit1 = K8 ? s_unit[row1] : 1.0f;

    for (int ti = ti_beg; ti < ti_end; ++ti) {
        // ---- scores = Q K^T for the set's 16 queries; this half of a step's keys: [j][0, 1] = row0 with the keys 8 j + 2 t4, + 1; [j][2, 3] = row1 ----
        constexpr int kOwn = kN8 / 2;                         // j: of every step the half's own ones
        float own[kOwn][4];
#pragma unroll
        for (int j = 0; j < kOwn; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) own[j][i] = 0.0f;
#pragma unroll
        for (int part = 0; part < S::kParts; ++part) {
            const int n = ti * S::kParts + part;
            const uint8_t* const k_at = sm + S::kKAt + (n & 1) * S::kStep * S::kKRow;
            if constexpr (K8) {
                const uint8_t* const k_scale = sm + S::kKScaleAt + (n & 1) * S::kKTable;
                const int brow = 16 * half + (lane & 7) + (lane >> 4) * 8, own_4 = 8 * t4 + 4 * half;      // of 32 keys in a row of the table: this lane's
                const auto products = [&](auto twice) {
                    constexpr int kScales = decltype(twice)::value ? 2 : 1;                     // of the 32 dims of a step. b[2 j] holds the codes of the first 16 of them, b[2 j + 1] the others
#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        uint32_t qh[4], ql[4], b[4];
                        ldsm_x4(smem_addr(sm + piece_at(kDim, arow, 2 * d + (lane >> 4))), qh);
                        ldsm_x4(smem_addr(sm + kQ * kDim + piece_at(kDim, arow, 2 * d + (lane >> 4))), ql);
                        ldsm_x4(smem_addr(k_at + piece_at(kDim, brow, 2 * d + (lane >> 3 & 1))), b);
#pragma unroll
                        for (int z = 0; z < kScales; ++z) {
                            float ks[4];
                            if constexpr (kScales == 1) {
                                const float4 s4 = *reinterpret_cast<const float4*>(k_scale + 4 * (32 * d + own_4));
                                ks[0] = s4.x, ks[1] = s4.y, ks[2] = s4.z, ks[3] = s4.w;
                            } else {
                                const uint2 s4 = *reinterpret_cast<const uint2*>(k_scale + 2 * (32 * (2 * d + z) + own_4));
                                ks[0] = kv_half_float(s4.x), ks[1] = kv_half_float(s4.x >> 16), ks[2] = kv_half_float(s4.y), ks[3] = kv_half_float(s4.y >> 16);
                            }
#pragma unroll
                            for (int j = 0; j < 2; ++j) {
                                const uint32_t b0 = z == 0 ? b[2 * j] : 0u, b1 = z == kScales - 1 ? b[2 * j + 1] : 0u;
                                int h[4] = {0, 0, 0, 0}, l[4] = {0, 0, 0, 0};
                                mma16832<false>(h, qh, b0, b1);
                                mma16832<false>(l, ql, b0, b1);
#pragma unroll
                                for (int i = 0; i < 4; ++i) own[j][i] += ks[2 * j + (i & 1)] * static_cast<float>((h[i] << 8) + l[i]);
                            }
                        }
                    }
                };
                if (k_bits == 4) products(std::true_type{});
                else products(std::false_type{});
            } else {
#pragma unroll
                for (int ks = 0; ks < 16; ks += 2) {
                    uint32_t b[4];
                    ldsm_x4(smem_addr(k_at + piece_at(2 * kDim, 8 * half + (lane & 7), 2 * ks + (lane >> 3))), b);
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        uint32_t qh[4], ql[4];
                        ldsm_x4(smem_addr(sm + piece_at(2 * kDim, arow, 2 * (ks + k) + (lane >> 4))), qh);
                        ldsm_x4(smem_addr(sm + kQ * 2 * kDim + piece_at(2 * kDim, arow, 2 * (ks + k) + (lane >> 4))), ql);
                        mma16816<true>(own[part], qh, b[2 * k], b[2 * k + 1]);
                        mma16816<true>(own[part], ql, b[2 * k], b[2 * k + 1]);
                    }
                }
            }
            if (part + 1 < S::kParts) __syncthreads();        // the next step is there, this turn of keys may be filled again
        }
        // ---- what a row may see. Then the scores change hands, for both halves need all of the tile: in the place of the last keys, which nobody needs any more ----
        float sc[kN8][4], best[2][2 * kN8];
        {
            float4* const at = reinterpret_cast<float4*>(sm + S::kKAt + ((ti + 1) * S::kParts - 1 & 1) * S::kStep * S::kKRow) + (set * kN8) * 32 + lane;
            const auto where = [&](int j) { return K8 ? 2 * half + j : 2 * j + half; };        // the place in the tile of this half's number j
#pragma unroll
            for (int j = 0; j < kOwn; ++j) {
                const uint32_t ent = s_ent[ti & 3][2 * where(j) + (t4 >> 1)];
                const int pos = static_cast<int>(ent >> 8) * 4 + (2 * t4 & 3);
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    own[j][e] = (ent >> tk0 & 1u) && pos + e <= pos0 ? (K8 ? own[j][e] * unit0 : own[j][e]) : -FLT_MAX;
                    own[j][2 + e] = (ent >> tk1 & 1u) && pos + e <= pos1 ? (K8 ? own[j][2 + e] * unit1 : own[j][2 + e]) : -FLT_MAX;
                }
            }
            meet<1, kWorkers>();
#pragma unroll
            for (int j = 0; j < kOwn; ++j) at[32 * where(j)] = make_float4(own[j][0], own[j][1], own[j][2], own[j][3]);
            meet<1, kWorkers>();
#pragma unroll
            for (int j = 0; j < kN8; ++j) {
                const float4 x = at[32 * j];
                best[0][2 * j] = sc[j][0] = x.x; best[0][2 * j + 1] = sc[j][1] = x.y;
                best[1][2 * j] = sc[j][2] = x.z; best[1][2 * j + 1] = sc[j][3] = x.w;
            }
        }

        // ---- the largest score of a row, its probabilities ----
        const float nm0 = fmaxf(mx0, quad_max(largest(best[0]))), nm1 = fmaxf(mx1, quad_max(largest(best[1])));
        const float sc0 = ls0 > 0.0f ? __expf(mx0 - nm0) : 0.0f, sc1 = ls1 > 0.0f ? __expf(mx1 - nm1) : 0.0f;
        float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
        for (int j = 0; j < kN8; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) sc[j][i] = sc[j][i] > -FLT_MAX ? __expf(sc[j][i] - (i < 2 ? nm0 : nm1)) : 0.0f;
            ps0 += sc[j][0] + sc[j][1];
            ps1 += sc[j][2] + sc[j][3];
        }
        ls0 = ls0 * sc0 + quad_sum(ps0);
        ls1 = ls1 * sc1 + quad_sum(ps1);
        mx0 = nm0;
        mx1 = nm1;

        // ---- output = output x scale + P V: the scale is 1 but for the few tiles that bring a row a new largest score. The probabilities lie in the registers as the products take them ----
        if (__any_sync(0xFFFFFFFFu, sc0 != 1.0f || sc1 != 1.0f)) {
#pragma unroll
            for (int i = 0; i < 16; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] *= (V8 ? i & 1 : j >> 1) ? sc1 : sc0;
        }
        const uint8_t* const v_at = sm + S::kVAt + (ti & 1) * S::kKeys * S::kVRow;
        if constexpr (V8) {
            constexpr int kGroups = 128 / VG, kAtOnce = kGroups > 1 ? 2 : 1;                    // dims that share a scale share the codes: those of two such groups, then the products of their dims
            const uint8_t* const v_scale = sm + S::kVScaleAt + (ti & 1) * S::kVTable;
#pragma unroll
            for (int first = 0; first < kGroups; first += kAtOnce) {
                uint32_t h[kAtOnce][4], l[kAtOnce][4];        // [group][0], [1]: row0 and row1 with the keys 2 t4, + 1, 8 + 2 t4, + 1; [2], [3]: with those 16 further
                float w_unit[kAtOnce][2];
#pragma unroll
                for (int d = 0; d < kAtOnce; ++d) {
                    const int at = 32 * (kGroups * half + first + d) + 8 * t4;                  // of the lane's 8 scales in the table
                    float vs[8];
                    if constexpr (VG == 16) {
                        const uint4 s = *reinterpret_cast<const uint4*>(v_scale + 2 * at);
#pragma unroll
                        for (int i = 0; i < 8; ++i) vs[i] = kv_half_float(kv_side_half(s, i));
                    } else {
                        const float4 s01 = *reinterpret_cast<const float4*>(v_scale + 4 * at), s23 = *reinterpret_cast<const float4*>(v_scale + 4 * at + 16);
                        vs[0] = s01.x, vs[1] = s01.y, vs[2] = s01.z, vs[3] = s01.w, vs[4] = s23.x, vs[5] = s23.y, vs[6] = s23.z, vs[7] = s23.w;
                    }
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        float w[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) w[i] = sc[i >> 1][2 * r + (i & 1)] * vs[i];
                        // 2^e <= top < 2^(e + 1): codes w x 2^(15 - e) x (1 - 2^-16), below 65,535.5, and back with 2^(e - 15) x (1 + 2^-16), from the exponent's bits alone
                        const uint32_t e = max(__float_as_uint(quad_max(largest(w))) & 0x7F800000u, 32u << 23);
                        const float inv = __uint_as_float(0x867FFF00u - e);
                        w_unit[d][r] = __uint_as_float(e - (15u << 23) + 128u);
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            uint32_t c[4];
#pragma unroll
                            for (int k = 0; k < 4; ++k) c[k] = __float_as_uint(fmaf(w[4 * i + k], inv, 12582912.0f));
                            const uint32_t a = __byte_perm(c[0], c[1], 0x5140u), b = __byte_perm(c[2], c[3], 0x5140u);
                            l[d][2 * i + r] = __byte_perm(a, b, 0x5410u);
                            h[d][2 * i + r] = __byte_perm(a, b, 0x7632u);
                        }
                    }
                }
#pragma unroll
                for (int b = first * VG / 16; b < (first + kAtOnce) * VG / 16; ++b) {           // 16 dims: a turned load gives two neighbouring dims of two keys in a register; even and odd dims become a product each
                    const int d = b * 16 / VG - first;
                    uint32_t m[4];
                    ldsm_x4_trans(smem_addr(v_at + piece_at(kDim, lane, 8 * half + b)), m);
#pragma unroll
                    for (int odd = 0; odd < 2; ++odd) {
                        const uint32_t pick = odd ? 0x7531u : 0x6420u, b0 = __byte_perm(m[0], m[1], pick), b1 = __byte_perm(m[2], m[3], pick);
                        int x[4] = {0, 0, 0, 0}, y[4] = {0, 0, 0, 0};
                        mma16832<true>(x, h[d], b0, b1);
                        mma16832<true>(y, l[d], b0, b1);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float& o = acc[2 * b + (i >> 1)][2 * (i & 1) + odd];
                            o += w_unit[d][i >> 1] * static_cast<float>((x[i] << 8) + y[i]);
                        }
                    }
                }
            }
        } else {
            uint32_t ph[kN8 / 2][4], pl[kN8 / 2][4];
#pragma unroll
            for (int j = 0; j < kN8; ++j)
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    uint16_t h0, h1, l0, l1;
                    split_hi_lo<true>(sc[j][2 * r], h0, l0);
                    split_hi_lo<true>(sc[j][2 * r + 1], h1, l1);
                    ph[j >> 1][2 * (j & 1) + r] = pack16(h0, h1);
                    pl[j >> 1][2 * (j & 1) + r] = pack16(l0, l1);
                }
#pragma unroll
            for (int kk = 0; kk < kN8 / 2; ++kk)              // 16 keys
#pragma unroll
                for (int b = 0; b < 8; ++b) {                 // 16 dims: two fragments per turned load
                    uint32_t m[4];
                    ldsm_x4_trans(smem_addr(v_at + piece_at(2 * kDim, 16 * kk + (lane >> 3 & 1) * 8 + (lane & 7), 2 * (8 * half + b) + (lane >> 4))), m);
                    mma16816<true>(acc[2 * b], ph[kk], m[0], m[1]);
                    mma16816<true>(acc[2 * b], pl[kk], m[0], m[1]);
                    mma16816<true>(acc[2 * b + 1], ph[kk], m[2], m[3]);
                    mma16816<true>(acc[2 * b + 1], pl[kk], m[2], m[3]);
                }
        }
        __syncthreads();                                      // the next step is there, the tile's turns may be filled again
    }

    if (ti_end < n_tiles) {                                   // the next round goes on from here
        float4* const to = sums();
        to[16 * kWorkers] = make_float4(mx0, ls0, mx1, ls1);
#pragma unroll
        for (int i = 0; i < 16; ++i) to[i * kWorkers] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
        return;
    }

    // ---- normalize, gate, store (only tokens of this call) ----
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = r ? row1 : row0, t = p_base + (row >> 3) - start_pos;
        if (t < 0 || t >= T) continue;
        const int h = g * 8 + (row & 7);
        const float inv = 1.0f / (r ? ls1 : ls0);
        const float* const gate = q_full + static_cast<size_t>(t) * 8192 + h * 512 + 256 + d0;
        uint16_t* const o = out + static_cast<size_t>(t) * 4096 + h * kDim + d0;
        const auto word = [&](float x, float times, float y) { return static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(x * times * (1.0f / (1.0f + __expf(-y)))))); };
        if constexpr (V8) {
            float x[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) x[i] = acc[2 * (i >> 2) + r][i & 3] * inv;
            turn_back<4>(x, lane);
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const int d = b * 16 + 4 * t4;
                const float4 y = *reinterpret_cast<const float4*>(gate + d);
                *reinterpret_cast<uint2*>(o + d) = make_uint2(word(x[4 * b], kKvTurnBack, y.x) | word(x[4 * b + 1], kKvTurnBack, y.y) << 16, word(x[4 * b + 2], kKvTurnBack, y.z) | word(x[4 * b + 3], kKvTurnBack, y.w) << 16);
            }
        } else {
            float x[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) x[i] = acc[i >> 1][2 * r + (i & 1)] * inv;
            if (kv_turned(rows.side[1].form)) {
                turn_back<2>(x, lane);
#pragma unroll
                for (int i = 0; i < 32; ++i) x[i] *= kKvTurnBack;
            }
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                const int d = n * 8 + 2 * t4;
                const float2 y = *reinterpret_cast<const float2*>(gate + d);
                *reinterpret_cast<uint32_t*>(o + d) = word(x[2 * n], 1.0f, y.x) | word(x[2 * n + 1], 1.0f, y.y) << 16;
            }
        }
    }
}

template <bool K8, int VG>
void attend_t(const PairRows& rows, const AttnArgs& a, int first_group, int n, uint32_t b_lo, uint32_t b_hi, cudaStream_t stream) {
    constexpr int kBytes = Shape<K8, VG>::kBytes;
    static const bool attr = cudaFuncSetAttribute(pf_attention_pair_kernel<K8, VG>, cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes) == cudaSuccess;
    (void)attr;
    pf_attention_pair_kernel<K8, VG><<<dim3(2, static_cast<unsigned>(n)), kWorkers + kFetchers, kBytes, stream>>>(rows, a.q_rot, a.q_full, a.union_ws, a.out_bf16, a.start_pos, a.T, first_group, b_lo, b_hi);
}
template <bool K8>
constexpr decltype(&attend_t<K8, 0>) attend_with(int group) {      // the values' group
    return group == 0 ? attend_t<K8, 0> : group == 16 ? attend_t<K8, 16> : group == 32 ? attend_t<K8, 32> : group == 64 ? attend_t<K8, 64> : attend_t<K8, 128>;
}

}  // namespace

int launch_attention_pair(const KvView& kv, bool some_in_ram, int layer, const AttnArgs& a, cudaStream_t stream) {
    constexpr uint32_t kAll = 0xFFFFFFFFu;
    const int n_groups = attn_groups(a.start_pos, a.T), n_blocks = (a.start_pos + a.T + kKvBlockTokens - 1) / kKvBlockTokens;
    PairRows rows{};
    const KvForms f = kv_pair_of(kv.dtype);
    rows.side[0] = side_of(f.k), rows.side[1] = side_of(f.v);
    rows.page = kv.kv_page_ptr + static_cast<size_t>(layer) * kv.max_pg64;
    rows.in_ram = kv.kv_page_is_ram + static_cast<size_t>(layer) * kv.max_pg64;
    const auto instance = kv_group(f.k) ? attend_with<true>(kv_group(f.v)) : attend_with<false>(kv_group(f.v));
    const auto attend = [&](int first_group, int n, uint32_t b_lo, uint32_t b_hi) { instance(rows, a, first_group, n, b_lo, b_hi, stream); };

    // What a block takes on its side of the scratch when it is made ready. A side that the kernel reads as it is stored needs that only for rows in RAM.
    const bool open_any = !rows.side[0].as_stored || !rows.side[1].as_stored;
    size_t need = 0;
    for (const Side& x : rows.side)
        if (some_in_ram || !x.as_stored) need = std::max(need, static_cast<size_t>(x.ready.bytes));
    const size_t area = static_cast<size_t>(a.words_tokens) * 1024;      // of k_words and of v_words
    if (!need || !area) {
        attend(0, n_groups, 0u, kAll);
        return 1;
    }
    rows.ready[0] = reinterpret_cast<uint8_t*>(a.k_words);
    rows.ready[1] = reinterpret_cast<uint8_t*>(a.v_words);
    if (n_blocks * need <= area) {                            // every block has its place
        if (some_in_ram) launch_pf_mark_ram(kv, layer, a.union_ws, kAttnUnionStride, n_groups, stream);
        pf_ready_rows_kernel<<<std::min(n_blocks, 4096), 256, 0, stream>>>(rows, nullptr, n_blocks, some_in_ram ? kv.d_pf_bitset : nullptr);
        if (some_in_ram) cudaMemsetAsync(kv.d_pf_bitset, 0, static_cast<size_t>((kv.max_blocks + 31) / 32) * sizeof(uint32_t), stream);
        attend(0, n_groups, 0u, kAll);
        return 1;
    }

    // More than that: the planner of the RAM tier lists the blocks to be made ready that the chunk reads, in rounds. Its tables stand at the end of the scratch of the values, in front of them on
    // both sides the rows' sums, and the blocks have the rest.
    const auto padded = [](size_t bytes) { return (bytes + 255) & ~size_t{255}; };
    const size_t bits_bytes = static_cast<size_t>((n_blocks + 31) / 32) * sizeof(uint32_t), list_bytes = static_cast<size_t>(n_blocks) * sizeof(int32_t), meta_bytes = static_cast<size_t>(2 + 2 * kMaxPfSlabs) * sizeof(uint32_t),
                 pages_bytes = static_cast<size_t>(n_blocks / kKvBlocksPerPage + 1), tables = padded(bits_bytes) + 2 * padded(list_bytes) + padded(meta_bytes) + padded(pages_bytes);
    const size_t room = tables < area ? area - tables : 0;
    const int per_batch = static_cast<int>(std::min<size_t>(n_groups, room * 3 / 4 / kSumsBytes));                     // groups whose sums have a place
    rows.sums = (room - per_batch * kSumsBytes) & ~size_t{255};
    // Blocks a round: at least a third of the sums' bytes are left for them, 5 for each group, and a group reads at most 4,096. So the rounds of a batch stay below the planner's kMaxPfSlabs.
    const uint32_t cap = static_cast<uint32_t>(rows.sums / need);
    static_assert(kSumsBytes / 3 / (8 * 2 * kDim) * kMaxPfSlabs > static_cast<size_t>(kAttnUnionStride));
    if (per_batch < 1) {                                      // no scratch worth the name
        rows.ready[0] = rows.ready[1] = nullptr;
        attend(0, n_groups, 0u, kAll);
        return 1;
    }
    KvView plan = kv;
    uint8_t* at = rows.ready[1] + room;
    const auto table = [&](size_t bytes, int fill) {
        uint8_t* const t = at;
        cudaMemsetAsync(t, fill, bytes, stream);
        at += padded(bytes);
        return t;
    };
    plan.max_blocks = n_blocks;
    plan.d_pf_bitset = reinterpret_cast<uint32_t*>(table(bits_bytes, 0));
    plan.d_pf_stg_blks = reinterpret_cast<int32_t*>(table(list_bytes, 0));
    plan.d_pf_blk2stg = rows.place = reinterpret_cast<int32_t*>(table(list_bytes, 0xFF));
    plan.d_pf_slab_meta = reinterpret_cast<uint32_t*>(table(meta_bytes, 0));
    plan.kv_page_is_ram = open_any ? table(pages_bytes, 1) : rows.in_ram;                                              // which pages it looks at: with a side to open all of them
    std::vector<uint32_t> meta(meta_bytes / sizeof(uint32_t));
    int rounds = 0;
    for (int first = 0; first < n_groups; first += per_batch) {
        const int n = std::min(per_batch, n_groups - first);
        launch_pf_plan_slabs(plan, 0, a.union_ws, kAttnUnionStride, first, n, cap, stream);
        cudaMemcpyAsync(meta.data(), plan.d_pf_slab_meta, meta_bytes, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        const uint32_t n_slabs = meta[0], *const off = &meta[1], *const hi = &meta[2 + kMaxPfSlabs];
        if (!n_slabs) attend(first, n, 0u, kAll), ++rounds;
        for (uint32_t s = 0; s < n_slabs; ++s, ++rounds) {
            const int count = static_cast<int>(off[s + 1] - off[s]);
            pf_ready_rows_kernel<<<std::min(count, 4096), 256, 0, stream>>>(rows, plan.d_pf_stg_blks + off[s], count, nullptr);
            attend(first, n, s ? hi[s - 1] : 0u, s + 1 < n_slabs ? hi[s] : kAll);
            launch_pf_clear_slab(plan, off[s], off[s + 1], stream);
        }
    }
    return rounds;
}

}  // namespace pf
}  // namespace bfuzed
