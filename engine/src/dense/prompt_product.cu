// The kernel of a prompt chunk's products (dense/prompt_product.hpp).
//
// An item = 128 outputs (an output Hadamard group; warp w its outputs 16 w .. 16 w + 15) x up to 256 rows of the chunk, all inputs: no sum is split. A block walks through the inputs in stages
// of 64, which lie in a ring in shared memory and are copied there ahead of their use: the rows for all warps, and to every warp its own weights.
//
// The Tensor Cores of a GeForce card do twice as many products with FP16 sums as with FP32 sums, and what bounds them in a prompt is the card's power: every conversion and addition on the lanes
// costs a tenth of a product. So the four products of a stage are chained in FP16 for every 8 rows, and their end is added in FP32: two instructions a product instead of eight. The Tensor
// Core adds 16 products and the start value exactly and rounds once; the chains make the error of a result 1.9 times that of the rounding of its inputs alone. No sum may leave FP16's range:
//   * lossless: weights times 2^6 (exact from 2^-20 on; what lies below stays below) and rows times 2^-6 (kPlainRowsScale; FP16's full precision down to 2^-8). The largest sum over 64 inputs
//     that the model can form for any text, by Cauchy-Schwarz over all outputs of all layers, is 26,810 (down; 262 elsewhere).
//   * EXL3: the codebook's values, 3.4531 at most, times 2^-6 and rows times 32 (kPromptRowsScale): the same bounds give 11,200 (down; 170 elsewhere) in the 26.0 GB file.
//
// A product with 8 rows keeps a Tensor Core busy for 16 cycles, and two warps share one. Beside its products a warp decodes, in small pieces, the weights of the next stage straight into registers
// of operand A (tiles of an EXL3 matrix; a lossless unit as FP16 numbers). A decoded tile serves 256 rows. The weights of a stage are ready before the barrier that opens it. So the Tensor Cores
// hardly wait for a decode, not even when a warp is the last one at work in a stage.
//
// One block lives on an SM. All blocks compute the same number of whole items, then one smaller item each of what is left (launch_shared), so all of them end together. An MLP's item is
// computed for the gate, whose sums are parked, and then for up.
//
// EXL3 matrices with rows in INT8 (RowForm::Int8) go through a kernel of their own, with the same items and the same ring, at half the energy of a product: the Tensor Cores add whole numbers, twice as many a
// cycle. A weight is (1024 + S) U + V, S the sum of its index's four bytes; w = S >> 2, 0 .. 255, stands for 4 w U + (1025.5 U + V), at most 1.5 U off. So a stage has 128 inputs, those that share a
// row's scale; its four products of 32 are chained in INT32, exactly, and end in one multiply-add with the scale. What the constant adds to a sum is the same for all outputs of a row: the sum of
// scale x sum of codes, which a thread adds up on the way for one row.
#include "dense/prompt_product.hpp"

#include "dense/exl3_window.cuh"
#include "dense/planes_tile.cuh"

#include <algorithm>
#include <type_traits>

namespace bfuzed::dense {
namespace {
using exl3::cp_commit;
using exl3::cp_wait;

constexpr int kWarps = 8, kThreads = 32 * kWarps, kOutputs = 16 * kWarps, kRows = 256;       // outputs and the most rows of an item
constexpr int kUnitRows = 8, kUnits = kRows / kUnitRows, kQuarter = kUnits / 4;               // rows of one product, products for an item; an item has 1 to 4 quarters of them
constexpr int kInputs = 64, kHalf = kRows * 32 * 2, kRowBytes = 2 * kHalf;                // of a stage; the bytes of 32 inputs of an item's rows, and of all
constexpr int kAtLow = planes::kFixedBytes, kAtCodes = kAtLow + planes::kLowBytes, kUnitBytes = kAtCodes + 32 * 16;       // of a lossless unit, with up to 125 words of codes
constexpr int kStageExl3 = kRowBytes + kWarps * 4 * 256, kStagePlanes = kRowBytes + kWarps * kUnitBytes;                  // four tiles of up to 8 bits a warp; a unit a warp
constexpr int kTurned = 128, kTurnedStride = 132, kTurnedBytes = kTurned * kTurnedStride * 4;  // rows of 128 outputs turned at a time at an item's end; no two lanes of a warp hit the same bank
constexpr int kShared = std::max({2 * kStageExl3, 2 * kStagePlanes, kTurnedBytes}) + 128;      // behind a matrix's last unit a warp opens the one before it once more and throws it away: its reads may end behind its place
constexpr int kExl3Down = 6, kPlainUp = 6;                    // the powers of two of the weights: 2^-6, 2^6
constexpr float kUndoExl3 = (1 << kExl3Down) / kPromptRowsScale, kUndoPlanes = 1.0f / (kPlainRowsScale * (1 << kPlainUp));
// Rows in INT8: a stage has 128 inputs, as many bytes of a row, and eight tiles a warp. Behind the two stages lie the rows' scales of three: the last sums of a stage end while the next one is at work and
// the scales of the one after it arrive. All together what a block can have.
constexpr int kStageInt8 = kRowBytes + kWarps * 8 * 256, kAtScales = 2 * kStageInt8, kSharedInt8 = kAtScales + 3 * kRows * 4;
static_assert(kSharedInt8 == 99 << 10 && kShared <= kSharedInt8);
constexpr float kInt8Step = 4 * 1774.f / 262144, kInt8Base = 1025.5f * 1774 / 262144 - 1329.f / 128;          // 4 U and 1025.5 U + V, both exact

struct Mat {
    planes::Planes planes;
    uint32_t exp1, exp2_lo, exp2_hi;                          // the exponent tables of `planes` for the weights as FP16 numbers (short_exponent)
    const uint8_t* trellis;
    const uint16_t *sv, *x;
    float* y;
    int64_t stride;
    int bits;                                                 // 0: lossless
    int outputs, groups_end;                                  // of kOutputs outputs, counted over the matrices of a launch
    bool int8;                                                // the rows' form
};
struct Args {
    Mat m[kPromptTerms];
    int cols, rows;
    int groups, per, whole;                                   // units of rows in a group, whole items in a group (its last one may be short)
    int rounds;                                               // every block computes so many whole items, block b the items b, b + blocks, .. of all groups in a row
    int tail_group, tail_unit, part;                          // what is left begins here; it is cut into one item of `part` units a block
    bool mlp;                                                 // m[0] is a gate, m[1] its up
    Target next;
    uint16_t* low;
    uint32_t none;                                            // 0, but no compiler knows it: Item::after
};

template <int I, int N, class F>
__device__ __forceinline__ void repeat(F&& f) {               // f(I .. N - 1), as constants
    if constexpr (I < N) {
        f(std::integral_constant<int, I>{});
        repeat<I + 1, N>(f);
    }
}

// A half stage holds 64 bytes a row in four pieces, which the row permutes: the eight rows of an ldmatrix lie in different banks.
__host__ __device__ constexpr int place(int row, int piece) { return row * 64 + ((piece ^ ((row >> 1) & 3)) << 4); }

__device__ __forceinline__ uint32_t shared(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void ldmatrix(uint32_t (&r)[4], const uint8_t* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(shared(p)));
}
__device__ __forceinline__ void cp16_if(bool on, void* to, const void* from) {
    asm volatile("{.reg .pred p; setp.ne.b32 p, %2, 0; @p cp.async.cg.shared.global [%0], [%1], 16;}" ::"r"(shared(to)), "l"(from), "r"(static_cast<int>(on)) : "memory");
}
// d = c + the sums of 16 products each, rounded once, to FP16: d[0] and d[1] hold the outputs lane / 4 and lane / 4 + 8 of two rows
__device__ __forceinline__ void mma(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t c0, uint32_t c1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};"
                 : "=r"(d[0]), "=r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c0), "r"(c1));
}
__device__ __forceinline__ void add(float (&sum)[4], const uint32_t (&d)[2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&d[i]));
        sum[2 * i] = __fadd_rn(sum[2 * i], v.x);
        sum[2 * i + 1] = __fadd_rn(sum[2 * i + 1], v.y);
    }
}

struct Sums {                                                 // of a warp's 16 outputs
    static constexpr int kTogether = 4, kEndsFrom = 2;        // products of 8 rows side by side, chains of four; of their 8 pairs of products the first one that has the end of an older chain behind it
    float of[kUnits][4];
    uint32_t late[2][4][2];                                   // the chains of the last two times 32 rows: those of one are added while the Tensor Core is at work on the other's
    template <bool GOES_ON>
    __device__ __forceinline__ static void chain(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) { mma(d, a, b0, b1, GOES_ON ? d[0] : 0u, GOES_ON ? d[1] : 0u); }
    template <bool BEFORE>                                    // a chain of the stage before
    __device__ __forceinline__ void end(int unit, const uint32_t (&d)[2]) { add(of[unit], d); }
};
struct Int8Sums {                                             // the same with chains in INT32: d[0 .. 1] of output lane / 4 and two rows, d[2 .. 3] of output lane / 4 + 8
    static constexpr int kTogether = 2, kEndsFrom = 1;        // two side by side: a sum in whole numbers takes twice the registers, and there are no more
    float of[kUnits][4];
    int late[2][2][4];
    const float* scales[2];                                   // of the rows, for the stage before and the present one: the lane's two of the first eight
    template <bool GOES_ON>
    __device__ __forceinline__ static void chain(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {        // weights 0 .. 255, codes -127 .. 127: 128 products stay below 2^22
#pragma unroll
        for (int i = 0; i < 4; ++i) d[i] = GOES_ON ? d[i] : 0;
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
    template <bool BEFORE>
    __device__ __forceinline__ void end(int unit, const int (&d)[4]) {
        const float2 scale = *reinterpret_cast<const float2*>(scales[BEFORE ? 0 : 1] + unit * kUnitRows);
#pragma unroll
        for (int i = 0; i < 4; ++i) of[unit][i] = __fmaf_rn(static_cast<float>(d[i]), i & 1 ? scale.y : scale.x, of[unit][i]);
    }
};

struct Item {                                                 // as a thread sees it
    const uint16_t* from;                                     // the thread copies one of the 4 pieces of 8 inputs of four rows, 64 rows apart; the first of them
    int64_t apart;
    int row, to, live;                                        // the row of it, its place in a half stage; the rows of the item that there are
    int at[2];                                                // the lane's place in the first and the second 16 inputs of a half
    int group, warp, lane, units;                             // units: of rows, 1..32
    uint32_t none;
    uint8_t* smem;
    const uint2* pairs;                                       // rows in INT8: scale and sum of the first 128 inputs of the thread's row, which is another one than `row`

    __device__ __forceinline__ const uint8_t* rows(const uint8_t* stage, int step) const { return stage + (step >> 1) * kHalf + at[step & 1]; }   // of a quarter of a stage's inputs, the first 16 rows
    template <int Q>
    __device__ __forceinline__ void copy_rows(uint8_t* stage, int n, bool more) const {        // of stage n, the rows 64 Q .. 64 Q + 63. A row that is not there stays what it was: nobody reads its sums
        const bool on = more && row + Q * 64 < live;
        const uint16_t* const p = from + Q * apart + n * kInputs;
        uint8_t* const q = stage + to + Q * place(64, 0);
        cp16_if(on, q, p);
        cp16_if(on, q + kHalf, p + 32);
    }
    // x as it is, but known only once `value` is. The compiler moves work freely between products, in one lump to where it saves registers or time by its own book, and the Tensor Core
    // waits there. So a piece of work begins with what was just loaded, and a product behind it waits for its result.
    __device__ __forceinline__ uint32_t after(uint32_t value, uint32_t x) const { return x | (value & none); }
    // The warp's 16 outputs of a stage: for 32 rows after 32 the products of its four times 16 inputs, a chain in FP16 for every 8 rows; with rows in INT8 for 16 after 16 those of its four times 32
    // inputs, in chains of whole numbers. `x`: the first quarter of the inputs of the first 16 rows.
    // between(k, since), k = 0..63: the other work of a stage in 64 pieces, spread evenly over the products of an item with WIDE quarters of rows (1, 2, or 4 for 3 and 4). A piece may begin with
    // `since`, and the third product behind it waits for the value it returns.
    template <int WIDE, class S, class Between>
    __device__ __forceinline__ void multiply(S& sum, const uint32_t (&w)[4][4], uint32_t (&x)[4], const uint8_t* stage, Between&& between) const {
        uint32_t other[4], value = 0u;
        const auto two = [&](auto slot) {                     // products: 16 rows (in FP16 the first or the second of 32) x a quarter of the stage's inputs
            constexpr int N = S::kTogether, T = decltype(slot)::value, J = T / (2 * N), Q = T % (2 * N) / (N / 2), H = N == 4 ? T & 1 : 0, kEach = 4 / WIDE, kNext = T + 1, kBefore = (J ? J : 8 * WIDE / N) - 1;
            uint32_t (&b)[4] = T & 1 ? other : x, (&ahead)[4] = T & 1 ? x : other;
            auto &d = sum.late[J & 1], &done = sum.late[~J & 1];
            if constexpr (kNext < 16 * WIDE && N == 2) ldmatrix(ahead, rows(stage, kNext % 4) + kNext / 4 * 1024);
            else if constexpr (kNext < 16 * WIDE) ldmatrix(ahead, rows(stage, kNext % 8 / 2) + (kNext / 8 * 2 + (kNext & 1)) * 1024);
            else ahead[0] = 0u;
            S::template chain<(Q > 0)>(d[2 * H], w[Q], after(value, b[0]), b[1]);
            value = 0u;
            repeat<T * kEach, (T + 1) * kEach>([&](auto k) { value = after(value, between(k, ahead[0])); });
            S::template chain<(Q > 0)>(d[2 * H + 1], w[Q], b[2], b[3]);
            // before the first 32 rows: the last ones of the stage before. An item with three quarters has added them already, to their own sums
            if constexpr (constexpr int kEnds = T % (2 * N) - S::kEndsFrom; kEnds >= 0 && kEnds < N) sum.template end<(J == 0)>(N * kBefore + kEnds, done[kEnds]);
        };
        repeat<0, WIDE == 4 ? 48 : 16 * WIDE>(two);
        if constexpr (WIDE == 4) {
            if (units > 3 * kQuarter) repeat<48, 64>(two);     // jumped over: a product that is only predicated off keeps the Tensor Core just as long
            else {
                repeat<48, 64>([&](auto k) { between(k, 0u); });
                add_late<24 - S::kTogether>(sum);
            }
        }
    }
    template <int U, bool BEFORE = false, class S>
    __device__ __forceinline__ void add_late(S& sum) const {                                    // the last chains, units U ..
#pragma unroll
        for (int i = 0; i < S::kTogether; ++i) sum.template end<BEFORE>(U + i, sum.late[1][i]);
    }
};
static_assert(place(64, 0) == 4096 && kHalf == 4 * place(64, 0));

// ---------------------------------------------------------------------------------------------------------------- EXL3

template <int K>
struct TileParts {                                            // exl3::decode in six pieces
    static constexpr int N = exl3::Tile<K>::kLane;
    uint32_t u[N + 1], n[N];
    template <int P>
    __device__ __forceinline__ uint32_t piece(const uint8_t* tile, const exl3::LaneAt<K>& at, uint32_t (&a)[4]) {
        if constexpr (P == 0) {
#pragma unroll
            for (int i = 0; i <= N; ++i) u[i] = reinterpret_cast<const uint32_t*>(tile)[at.word[i]];
            return u[N];
        } else if constexpr (P == 1) {
#pragma unroll
            for (int i = 0; i < N; ++i) n[i] = __funnelshift_l(u[i + 1], u[i], at.shift);
            return n[N - 1];
        } else {
            constexpr int Q = P - 2, R = Q == 1 ? 2 : Q == 2 ? 1 : Q;   // the windows come in the order of registers 0, 2, 1, 3
            return a[R] = exl3::codebook<kExl3Down>(exl3::window<2 * Q * K>(n), exl3::window<(2 * Q + 1) * K>(n));
        }
    }
};
// What is done in the pieces of a stage from kArrived on, when the next one has arrived: its four tiles, nine pieces each
constexpr int kArrived = 24;
__host__ __device__ constexpr int tile_of(int k) { return (k - kArrived - 1) / 9; }
__host__ __device__ constexpr int tile_piece(int k) {
    const int at = (k - kArrived - 1) % 9;
    return k <= kArrived || tile_of(k) > 3 ? -1 : at == 0 ? 0 : at == 2 ? 1 : at == 3 ? 2 : at == 4 ? 3 : at == 6 ? 4 : at == 7 ? 5 : -1;
}

template <int K, int WIDE>
__device__ __forceinline__ void add_up_exl3(Sums& sum, const Item& it, const Mat& m, int cols) {
    constexpr int kTile = 32 * K, kLine = kTile / 16;         // bytes of a tile, 16-byte pieces of one
    const int stages = cols / kInputs, own = kRowBytes + it.warp * (4 * kTile);                // where the warp's four tiles lie in a stage
    const int64_t across = static_cast<int64_t>(m.outputs >> 4) * kTile;                       // from a tile to the one of the next 16 inputs
    const uint8_t* const tiles = m.trellis + (static_cast<int64_t>(it.group) * kWarps + it.warp) * kTile;
    const uint8_t* const from[2] = {tiles + (it.lane / kLine) * across + (it.lane % kLine) * 16, tiles + ((it.lane + 32) / kLine) * across + ((it.lane + 32) % kLine) * 16};
    const auto copy = [&](auto piece, uint8_t* stage, int n, bool more) {
        constexpr int P = decltype(piece)::value;
        if constexpr (P < 4) it.template copy_rows<P>(stage, n, more);
        else {
#pragma unroll
            for (int h = 0; h < 2; ++h) cp16_if(more && it.lane + h * 32 < 4 * kLine, stage + own + (it.lane + h * 32) * 16, from[h] + n * (4 * across));
            cp_commit();
        }
    };
    uint8_t *now = it.smem, *after = it.smem + kStageExl3;
    repeat<0, 5>([&](auto p) { copy(p, now, 0, true); });
    cp_wait<0>();
    __syncthreads();
    const exl3::LaneAt<K> lane_at(it.lane);
    TileParts<K> part;
    uint32_t w[4][4], next[4][4], x[4];                       // the weights of the present stage and those of the next one
    repeat<0, 4>([&](auto t) { repeat<0, 6>([&](auto p) { part.template piece<decltype(p)::value>(now + own + decltype(t)::value * kTile, lane_at, w[decltype(t)::value]); }); });
    for (int n = 0; n < stages; ++n) {
        const bool more = n + 1 < stages;
        ldmatrix(x, it.rows(now, 0));
        it.template multiply<WIDE>(sum, w, x, now, [&](auto k, uint32_t) {
            constexpr int P = decltype(k)::value;
            if constexpr (P >= 1 && P <= 5) copy(std::integral_constant<int, P - 1>{}, after, n + 1, more);
            if constexpr (P == kArrived) {
                cp_wait<0>();
                __syncwarp();                                 // the next stage's tiles, which the warp has copied itself, are there
            }
            if constexpr (tile_piece(P) >= 0) return part.template piece<tile_piece(P)>(after + own + tile_of(P) * kTile, lane_at, next[tile_of(P)]);
            else return 0u;
        });
        __syncthreads();                                      // the next stage's rows are there, and nobody reads this stage any more
        uint8_t* const done = now;
        now = after, after = done;
#pragma unroll
        for (int i = 0; i < 16; ++i) w[i >> 2][i & 3] = next[i >> 2][i & 3];
    }
}

// ------------------------------------------------------------------------------------------------- EXL3, rows in INT8

// The eight indices of a lane in a tile (exl3_tile.cuh), 16 bits each, in as few instructions as K allows
template <int K, bool ALIKE = K % 4 == 0>
struct Indices {                                              // the lanes' bits lie differently in their words: they are aligned
    static constexpr int kNeeds = (16 + 7 * K + 31 + 24 + (257 * K - 16) % 8) / 32, N = exl3::Tile<K>::kLane;    // words with the lane's bits for the largest of the four shifts; aligned ones
    exl3::LaneAt<K> at;
    uint32_t u[N + 1], n[N];
    __device__ __forceinline__ explicit Indices(int lane) : at(lane) {}
    __device__ __forceinline__ void load(const uint8_t* tile) {
#pragma unroll
        for (int i = 0; i <= N; ++i) u[i] = i < kNeeds ? reinterpret_cast<const uint32_t*>(tile)[at.word[i]] : 0u;
    }
    __device__ __forceinline__ void align() {
#pragma unroll
        for (int i = 0; i < N; ++i) n[i] = __funnelshift_l(u[i + 1], u[i], at.shift);
    }
    template <int I>
    __device__ __forceinline__ uint32_t index() const { return exl3::window<I * K>(n); }
};
template <int K>
struct Indices<K, true> {                                     // K = 4 and 8: a lane has whole words of its own, index I ends at their bit (I + 1) K; the first ones begin in the word before them
    static constexpr int N = K / 4;
    int own, before;                                          // bytes from the tile's start
    uint32_t u[N + 1], v[N], last;                            // u: as loaded, for the tile before is still being opened then; last: 16 bits of the word before, zeros above them
    __device__ __forceinline__ explicit Indices(int lane) : own(K * lane), before((K * lane - 4) & (32 * K - 1)) {}
    __device__ __forceinline__ void load(const uint8_t* tile) {
        u[N] = *reinterpret_cast<const uint16_t*>(tile + before);
        if constexpr (N == 2) {
            const uint2 two = *reinterpret_cast<const uint2*>(tile + own);
            u[0] = two.x, u[1] = two.y;
        } else u[0] = *reinterpret_cast<const uint32_t*>(tile + own);
    }
    __device__ __forceinline__ void align() {
        last = u[N];
#pragma unroll
        for (int i = 0; i < N; ++i) v[i] = u[i];
    }
    template <int I>
    __device__ __forceinline__ uint32_t index() const {
        constexpr int J = ((I + 1) * K - 1) / 32, kRight = 32 * (J + 1) - (I + 1) * K;                               // the word it ends in, the bits behind it there
        if constexpr (kRight == 16) return v[J] >> 16;
        else if constexpr (kRight == 8) return __byte_perm(v[J], 0u, 0x4421u);
        else if constexpr (kRight < 16) return (v[J] >> kRight) & 0xFFFFu;
        else if constexpr (J > 0) return __funnelshift_r(v[J], v[J - 1], kRight) & 0xFFFFu;
        else if constexpr (kRight == 24) return __byte_perm(last, v[0], 0x3207u);
        else return __funnelshift_r(v[0], last, kRight) & 0xFFFFu;
    }
};

// A stage's eight tiles as bytes, in pieces: tile T is loaded in piece 4 T, aligned in the next one, and opened two weights at a time in the four behind that. Two tiles make the four registers of
// operand A for 32 inputs. The sum of an index's four bytes, times 64, has w = S >> 2 in its second byte.
template <int K>
struct ByteParts {
    static constexpr int kPieces = 34;
    Indices<K> of;
    uint32_t first;
    __device__ __forceinline__ explicit ByteParts(int lane) : of(lane) {}
    template <int I>
    __device__ __forceinline__ uint32_t weight() const { return __dp4a(of.template index<I>() * 0x83DCD12Du, 0x40404040u, 0u); }
    template <int P>
    __device__ __forceinline__ uint32_t piece(const uint8_t* tiles, uint32_t (&w)[4][4]) {      // returns what a product behind it waits for (Item::after)
        uint32_t two = 0u;
        if constexpr (P >= 2) {
            constexpr int T = (P - 2) / 4, Q = (P - 2) % 4;
            two = __byte_perm(weight<2 * Q>(), weight<2 * Q + 1>(), 0x0051u);
            if constexpr (Q & 1) two = w[T >> 1][2 * (T & 1) + (Q >> 1)] = __byte_perm(first, two, 0x5410u);
            else first = two;
        }
        if constexpr (P < 32 && P % 4 == 0) of.load(tiles + P / 4 * (32 * K));
        if constexpr (P < 32 && P % 4 == 1) of.align();
        return two;
    }
};

// `offset`: what the constant part of the weights adds to all outputs of the thread's row
template <int K, int WIDE>
__device__ __forceinline__ void add_up_int8(Sums& all, float& offset, const Item& it, const Mat& m, int cols) {
    constexpr int kTile = 32 * K, kLine = kTile / 16;         // bytes of a tile, 16-byte pieces of one
    const int stages = cols / 128, lane = it.lane, own = kRowBytes + it.warp * (8 * kTile), tid = it.warp * 32 + lane;           // own: where the warp's eight tiles lie in a stage

    // What a thread copies of a stage and from where. The pointers move on from stage to stage: there are no registers left for the parts of an address.
    // Rows: two pieces of 16 codes, 64 apart, of four rows. The codes of 128 inputs lie where their FP16 values would, in the first half of 256 bytes.
    const uint8_t* rows = reinterpret_cast<const uint8_t*>(it.from);
    const auto copy_rows = [&](auto quarter, uint8_t* stage, bool more) {
        constexpr int Q = decltype(quarter)::value;
        const bool on = more && it.row + Q * 64 < it.live;
        cp16_if(on, stage + it.to + Q * place(64, 0), rows + Q * (2 * it.apart));
        cp16_if(on, stage + it.to + Q * place(64, 0) + kHalf, rows + Q * (2 * it.apart) + 64);
    };
    // Tiles: of the first or the second four of the warp's eight a piece in the first 128 bytes and the one 128 bytes on
    const int64_t across = static_cast<int64_t>(m.outputs >> 4) * kTile, four = 4 * across;    // from a tile to the one of the next 16 inputs, to that of the next 64
    const uint8_t* tiles = m.trellis + (static_cast<int64_t>(it.group) * kWarps + it.warp) * kTile + (lane >> 3) * across + (lane & 7) * 16;
    const int tiles_into = own + (lane >> 3) * kTile + (lane & 7) * 16;
    const auto copy_tiles = [&](int half, uint8_t* stage, bool more) {
        cp16_if(more && (lane & 7) < kLine, stage + tiles_into + half * (4 * kTile), tiles);
        if constexpr (kLine > 8) cp16_if(more && (lane & 7) + 8 < kLine, stage + tiles_into + half * (4 * kTile) + 128, tiles + 128);
        tiles += four;
    };
    const auto call_tiles = [&](bool there) {                 // the eight behind those, both lines of each, from the card's memory into the L2 cache: they are copied a stage later
        if (!there) return;
        call_l2(tiles + (lane & 1) * 128);
        call_l2(tiles + four + (lane & 1) * 128);
    };
    // The scale of the thread's row for a stage, and its sum of codes; both zero for a row that is not there
    const uint2* pairs = it.pairs;
    const auto next_pair = [&](bool more) {
        const uint2 p = more && tid < it.live ? __ldcg(pairs) : make_uint2(0u, 0u);
        pairs += 256 / sizeof(uint2);
        return p;
    };
    float* scales[3];                                         // of the stage before, the present and the next one
#pragma unroll
    for (int i = 0; i < 3; ++i) scales[i] = reinterpret_cast<float*>(it.smem + kAtScales) + (i + 2) % 3 * kRows;
    float base = 0.f;
    const auto take = [&](const uint2& pair, float* to) {
        const float scale = __uint_as_float(pair.x);
        to[tid] = scale;
        base = __fmaf_rn(static_cast<float>(static_cast<int>(pair.y)), scale, base);
    };

    uint8_t *now = it.smem, *after = it.smem + kStageInt8;
    copy_tiles(0, now, true), copy_tiles(1, now, true);
    call_tiles(stages > 1);
    repeat<0, 4>([&](auto quarter) { copy_rows(quarter, now, true); });
    cp_commit();
    rows += 256;
    uint2 pair = next_pair(true);
    take(pair, scales[1]);
    scales[0][tid] = 0.f;                                     // the first stage ends chains of zeros
    cp_wait<0>();
    __syncthreads();
    ByteParts<K> part(lane);
    Int8Sums sum;                                             // of its own: sums that a struct refers to do not stay in registers
#pragma unroll
    for (int i = 0; i < 4 * kUnits; ++i) sum.of[i >> 2][i & 3] = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) sum.late[i >> 3][(i >> 2) & 1][i & 3] = 0;
    uint32_t w[4][4], next[4][4], x[4];                       // the weights of the present stage and those of the next one
    repeat<0, ByteParts<K>::kPieces>([&](auto p) { part.template piece<decltype(p)::value>(now + own, w); });
    for (int n = 0; n < stages; ++n) {
        const bool more = n + 1 < stages;
        sum.scales[0] = scales[0] + 2 * (lane & 3), sum.scales[1] = scales[1] + 2 * (lane & 3);
        ldmatrix(x, it.rows(now, 0));
        it.template multiply<WIDE>(sum, w, x, now, [&](auto k, uint32_t) {
            // Two groups of copies: the next stage's tiles, which have to be opened in this one, then its rows, which have the whole stage to arrive
            constexpr int P = decltype(k)::value;
            if constexpr (P == 0) pair = next_pair(more);
            if constexpr (P == 1 || P == 2) copy_tiles(P - 1, after, more);
            if constexpr (P == 3) call_tiles(n + 2 < stages);
            if constexpr (P >= 4 && P <= 13 && P % 3 == 1) copy_rows(std::integral_constant<int, (P - 4) / 3>{}, after, more);
            if constexpr (P == 2 || P == 13) cp_commit();
            if constexpr (P == 14) rows += 256;
            if constexpr (P == kArrived) {
                cp_wait<1>();
                __syncwarp();                                 // the tiles, which the warp has copied itself, are there
            }
            if constexpr (P == 62) take(pair, scales[2]);
            if constexpr (P > kArrived && P <= kArrived + ByteParts<K>::kPieces) return part.template piece<P - kArrived - 1>(after + own, next);
            else return 0u;
        });
        cp_wait<0>();
        __syncthreads();                                      // the next stage's rows and scales are there, and nobody reads this stage any more
        uint8_t* const done = now;
        now = after, after = done;
        float* const old = scales[0];
        scales[0] = scales[1], scales[1] = scales[2], scales[2] = old;
#pragma unroll
        for (int i = 0; i < 16; ++i) w[i >> 2][i & 3] = next[i >> 2][i & 3];
    }
    sum.scales[0] = scales[0] + 2 * (lane & 3);
    it.template add_late<8 * WIDE - Int8Sums::kTogether, true>(sum);
#pragma unroll
    for (int i = 0; i < 4 * kUnits; ++i) all.of[i >> 2][i & 3] = sum.of[i >> 2][i & 3];
    offset = __fmul_rn(base, kInt8Base);
}

// ------------------------------------------------------------------------------------------------------------ lossless

// Two BF16 weights times 2^6 as FP16 numbers
__device__ __forceinline__ uint32_t scaled_fp16(uint32_t two) {
    const uint32_t t = two + (kPlainUp << 7) * 0x00010001u;   // both exponents + 6; a zero becomes 2^-121, which rounds back to zero
    const __half2 h = __floats2half2_rn(__uint_as_float(t << 16), __uint_as_float(t & 0xFFFF0000u));
    return *reinterpret_cast<const uint32_t*>(&h);
}
// The same without FP32 between: a BF16 exponent e in 107..136 becomes e - 106 in 5 bits, kept at bits 2..6 of a table's byte; one below becomes 0, FP16's numbers under 2^-14: a weight below 2^-20
// stays one. Above 136 there is no place: a weight of 1,024 or more (the largest one of the layers is 0.6).
constexpr uint32_t kNoExponent = 127 - 15 - kPlainUp;
__host__ __device__ constexpr uint32_t short_exponent(uint32_t e) { return (e > kNoExponent ? (e - kNoExponent) & 31u : 0u) << 2; }
__device__ __forceinline__ uint32_t short_exponents(uint32_t e) {                              // four of them at once
    const uint32_t t = e + (128u - kNoExponent) * 0x01010101u;                                 // bit 7: at least kNoExponent
    return (t & planes::prmt(t, 0u, 0xBA98u) & 0x1F1F1F1Fu) << 2;                              // the permute spreads it over the byte
}

// A lossless unit in shared memory as numbers of that form, in pieces: head<0..11> finds the codes and the raw exponents of the lane; fields<S>, exponents<S> and weights<S, 0..3>, S in order, give the
// registers of operand A for product S. By whole words, as planes::decode_unit: two pairs (a group) take their exponents with one permute. But any code of a group may stand for a raw exponent:
// every fourth unit has a lane with several. `fast`: false if a lane has more than 21 codes or 4 raw exponents (one unit in a thousand); then nothing of it is used.
struct UnitParts {
    uint2 sel[2];                                             // planes::selectors of the first and the second group of both products of a half
    uint32_t lengths[2], code[4], raws;                       // 4 x the codes of a half's groups, a byte each; the products' codes as nibbles; the raw exponents left
    bool fast;
    uint2 id;                                                 // on the way
    uint32_t taken[2], n0, n, sum, total, bit, a, b, c, sevens, k;
    uint32_t mant, sign, low[3], ea, eb;                      // of one product

    __device__ __forceinline__ void add_from(uint32_t lanes) { asm volatile("{.reg .pred q; .reg .b32 t; shfl.sync.up.b32 t|q, %0, %1, 0, 0xffffffff; @q add.u32 %0, %0, t;}" : "+r"(sum) : "r"(lanes)); }
    template <int P>
    __device__ __forceinline__ uint32_t head(const uint8_t* unit, const uint32_t* codes, bool fits, uint32_t lane) {
        if constexpr (P == 0) {
            id = *reinterpret_cast<const uint2*>(unit + planes::kOffIds + 8u * lane);
            return id.x;
        } else if constexpr (P <= 2) {                        // the two halves; taken: the codes of its two products, in bits 0..3 and 16..19
            constexpr int H = P - 1;
            const uint32_t i = H ? id.y : id.x;
            uint32_t na, nb;
            sel[H].x = planes::selectors(planes::pick(0x03030303u, i, i << 2) & 0x33333333u, na);
            sel[H].y = planes::selectors(planes::pick(0x03030303u, i >> 4, i >> 2) & 0x33333333u, nb);
            lengths[H] = planes::pick(0x001C001Cu, na << 2, (nb << 10) & 0x1C001C00u);
            return taken[H] = (na + nb) & 0x000F000Fu;
        } else if constexpr (P == 3) {                        // the codes of the lanes before this one
            n0 = (taken[0] + (taken[0] >> 16)) & 0xFFu;
            sum = n = n0 + ((taken[1] + (taken[1] >> 16)) & 0xFFu);
            add_from(1u), add_from(2u);
            return sum;
        } else if constexpr (P == 4) {
            add_from(4u), add_from(8u);
            return sum;
        } else if constexpr (P == 5) {
            add_from(16u);
            return total = __shfl_sync(0xFFFFFFFFu, sum, 31);
        } else if constexpr (P == 6) {
            bit = 3u * (sum - n);
            const uint32_t* const at = codes + (bit >> 5);    // a word past the end belongs to no code of this lane
            a = at[0], b = at[1], c = at[2];
            return c;
        } else if constexpr (P == 7) {
            const uint32_t v0 = __funnelshift_r(a, b, bit), v1 = __funnelshift_r(b, c, bit);
            a = v0, b = v1;
            code[0] = planes::nibbles(a), code[1] = planes::nibbles(planes::from_bit(a, b, 3u * taken[0]));
            return code[1];
        } else if constexpr (P == 8) {
            code[2] = planes::nibbles(planes::from_bit(a, b, 3u * n0)), code[3] = planes::nibbles(planes::from_bit(a, b, 3u * (n0 + taken[1])));
            return code[3];
        } else if constexpr (P == 9) {
            const uint64_t v = (static_cast<uint64_t>(b) << 32 | a) & (n < 21u ? (1ull << (3u * n)) - 1ull : 0x7FFFFFFFFFFFFFFFull);
            return sevens = __popcll(v & (v >> 1) & (v >> 2) & 0x1249249249249249ull);
        } else if constexpr (P == 10) {                       // the raw exponents lie behind all codes, those of the lanes before this one first
            const uint32_t lower = (1u << lane) - 1u;
            k = (3u * total + 7u) >> 3;
#pragma unroll
            for (int i = 0; i < 3; ++i) k += __popc(__ballot_sync(0xFFFFFFFFu, (sevens >> i) & 1u) & lower) << i;
            a = codes[k >> 2], b = codes[(k >> 2) + 1u];
            return b;
        } else {
            const uint32_t e = __funnelshift_r(a, b, 8u * (k & 3u));
            fast = __all_sync(0xFFFFFFFFu, n <= 21u && sevens <= 4u) && fits;
            return raws = short_exponents(e);
        }
    }
    template <int S>
    __device__ __forceinline__ void fields(const uint8_t* unit, uint32_t lane) {
        mant = reinterpret_cast<const uint32_t*>(unit)[4u * lane + S];
        sign = reinterpret_cast<const uint32_t*>(unit + planes::kOffSign)[lane];
        const auto word = [&](int i) { return i < 2 ? reinterpret_cast<const uint32_t*>(unit + kAtLow)[2u * lane + i] : reinterpret_cast<const uint32_t*>(unit + kAtLow + planes::kOffLow2)[lane]; };
        if constexpr (S < 2 || S == 3) low[0] = word(0);      // pairs 0..4, 5..9 and 10..14 have a word each, pair 15 a bit of each
        if constexpr (S > 0) low[1] = word(1);
        if constexpr (S > 1) low[2] = word(2);
    }
    // The exponents behind a group's next four codes, a byte each; for code 7 the lane's next raw one. The group takes the first own / 4 codes.
    __device__ __forceinline__ uint32_t coded(const Mat& m, uint32_t codes, uint32_t own) {
        const uint32_t seven = ((codes + 0x1111u) >> 3) & 0x1111u;                             // a 1 in the nibble of every code 7; times 0x1110: how many there are before each nibble
        const uint32_t e = planes::prmt(planes::prmt(m.exp2_lo, m.exp2_hi, codes), raws, planes::pick(seven * 15u, seven * 0x1110u + 0x4444u, 0x3210u));
        raws = __funnelshift_rc(raws, 0u, 8u * __popc(seven & ((1u << own) - 1u)));
        return e;
    }
    template <int S>
    __device__ __forceinline__ uint32_t exponents(const Mat& m, uint32_t since, uint32_t none) {
        constexpr int H = S >> 1, kUpper = S & 1 ? 16 : 0;
        const uint32_t codes = code[S] | (since & none), first = (lengths[H] >> kUpper) & 31u;                        // Item::after
        ea = planes::prmt(m.exp1, coded(m, codes, first), sel[H].x >> kUpper);
        eb = planes::prmt(m.exp1, coded(m, codes >> first, (lengths[H] >> (kUpper + 8)) & 31u), sel[H].y >> kUpper);
        return eb;
    }
    template <int S, int J>
    __device__ __forceinline__ uint32_t weights() const {
        constexpr int I = 4 * S + J, L = I % 5;
        const uint32_t e = J == 0 ? ea << 8 : J == 1 ? ea : J == 2 ? eb << 8 : eb;                                    // at bits 10..14 of both halves, anything elsewhere
        const uint32_t high = J < 2 ? mant << (J < 2 ? 6 - 4 * J : 0) : mant >> (J < 2 ? 0 : 4 * J - 6);              // mantissa bits 6..3 at 9..6; below them anything
        const uint32_t x = planes::pick(0x80008000u, sign << I, planes::pick(0x7C007C00u, e, high));
        uint32_t lo;                                                                                                  // bits 2..0 at 5..3
        if constexpr (I < 15) lo = (L == 0 ? low[I / 5] << 3 : low[I / 5] >> (L ? 3 * L - 3 : 0)) & 0x00380038u;
        else lo = ((low[0] >> 12) & 0x00080008u) | ((low[1] >> 11) & 0x00100010u) | ((low[2] >> 10) & 0x00200020u);
        return planes::pick(0xFFC0FFC0u, x, lo);
    }
};

template <int WIDE>
__device__ __forceinline__ void add_up_planes(Sums& sum, const Item& it, const Mat& m, int cols) {
    const int units = cols / kInputs, own = kRowBytes + it.warp * kUnitBytes;                   // where the warp's unit lies in a stage
    const uint32_t lane = it.lane;
    const int64_t first = (static_cast<int64_t>(it.group) * kWarps + it.warp) * units;
    const uint32_t* const index = m.planes.index + first;
    const uint8_t *const fixed = m.planes.fixed + first * planes::kFixedBytes + 16 * lane, *const low = m.planes.low + first * planes::kLowBytes + 16 * lane;
    const uint8_t* const codes = reinterpret_cast<const uint8_t*>(m.planes.codes) + 16 * lane;
    // unit u, its codes at words from .. to: they start anywhere in a piece of four words
    const auto copy = [&](auto piece, uint8_t* stage, int u, uint32_t from, uint32_t to, bool more) {
        constexpr int P = decltype(piece)::value;
        uint8_t* const at = stage + own + 16 * lane;
        if constexpr (P < 4) it.template copy_rows<P>(stage, u, more);
        else if constexpr (P == 4) {
            cp16_if(more, at, fixed + static_cast<int64_t>(u) * planes::kFixedBytes);
            cp16_if(more && lane < 24u, at + planes::kOffIds, fixed + static_cast<int64_t>(u) * planes::kFixedBytes + planes::kOffIds);
        } else {
            cp16_if(more && lane < 24u, at + kAtLow, low + static_cast<int64_t>(u) * planes::kLowBytes);
            cp16_if(more && lane * 4u < (from & 3u) + (to - from), at + kAtCodes, codes + static_cast<uint64_t>(from & ~3u) * 4u);
            cp_commit();
        }
    };
    const auto codes_at = [&](const uint8_t* stage, uint32_t from) { return reinterpret_cast<const uint32_t*>(stage + own + kAtCodes) + (from & 3u); };
    const auto fits = [&](uint32_t from, uint32_t to) { return (from & 3u) + (to - from) <= 128u; };

    // Where the units' codes start: 32 of them in the lanes, the next 32 on their way long before they are needed, so that no stage waits for a load. Past the end of the index lies the rest of
    // the matrix.
    uint32_t starts = __ldcg(index + lane), coming = __ldcg(index + 32 + lane);
    const auto start_of = [&](int u) {
        if (u && !(u & 31)) starts = coming;
        if ((u & 31) == 1) coming = __ldcg(index + u + 31 + lane);
        return __shfl_sync(0xFFFFFFFFu, starts, u & 31);
    };
    uint32_t from = start_of(0), to = start_of(1), then = start_of(2), last = 0u;                // of this unit, of the next ones
    uint8_t *now = it.smem, *after = it.smem + kStagePlanes;
    repeat<0, 6>([&](auto p) { copy(p, now, 0, from, to, true); });
    cp_wait<0>();
    __syncthreads();
    UnitParts part;
    uint32_t w[4][4], next[4][4], x[4];                       // the weights of the present stage and those of the next one
    // pieces 0 .. 35 open a unit: the lane's codes, then for each 16 inputs its fields, their exponents and four registers
    const auto open = [&](auto piece, const uint8_t* stage, uint32_t from, uint32_t to, uint32_t (&v)[4][4], uint32_t since) {
        constexpr int P = decltype(piece)::value;
        if constexpr (P < 12) return part.head<P>(stage + own, codes_at(stage, from), fits(from, to), lane);
        else {
            constexpr int S = (P - 12) / 6, Q = (P - 12) % 6;
            if constexpr (Q == 0) part.fields<S>(stage + own, lane);
            if constexpr (Q == 1) return part.exponents<S>(m, since, it.none);
            if constexpr (Q >= 2) return v[S][Q - 2] = part.weights<S, Q - 2>();
            return 0u;
        }
    };
    const auto open_slowly = [&](const uint8_t* stage, uint32_t from, uint32_t to, uint32_t (&v)[4][4]) {       // any unit, through BF16
        const uint8_t* const unit = stage + own;
        const uint32_t* const c = codes_at(stage, from);
        planes::UnitRegs r;
        r.m = reinterpret_cast<const uint4*>(unit)[lane];
        r.id = reinterpret_cast<const uint2*>(unit + planes::kOffIds)[lane];
        r.sign = reinterpret_cast<const uint32_t*>(unit + planes::kOffSign)[lane];
        r.l = reinterpret_cast<const uint2*>(unit + kAtLow)[lane];
        r.l2 = reinterpret_cast<const uint32_t*>(unit + kAtLow + planes::kOffLow2)[lane];
        r.c0 = c[lane], r.c1 = c[32u + lane];
        r.start = from, r.words = to - from;
        planes::decode_unit<true>(m.planes, r, lane, [&](int s, const uint32_t (&bf)[4]) {
#pragma unroll
            for (int i = 0; i < 4; ++i) v[s][i] = scaled_fp16(bf[i]);
        });
    };
    repeat<0, 36>([&](auto p) { open(p, now, from, to, w, 0u); });
    if (!part.fast) open_slowly(now, from, to, w);
    for (int u = 0; u < units; ++u) {
        const bool more = u + 1 < units;
        ldmatrix(x, it.rows(now, 0));
        it.template multiply<WIDE>(sum, w, x, now, [&](auto k, uint32_t since) {
            constexpr int P = decltype(k)::value;
            if constexpr (P >= 1 && P <= 6) copy(std::integral_constant<int, P - 1>{}, after, u + 1, to, then, more);
            if constexpr (P == 9) return last = start_of(u + 3);
            if constexpr (P == kArrived) {
                cp_wait<0>();
                __syncwarp();                                 // the next unit, which the warp has copied itself, is there
            }
            if constexpr (P > kArrived && P <= kArrived + 36) return open(std::integral_constant<int, P - kArrived - 1>{}, after, to, then, next, since);
            return 0u;
        });
        if (more && !part.fast) open_slowly(after, to, then, next);
        from = to, to = then, then = last;
        __syncthreads();                                      // the next stage's rows are there, and nobody reads this stage any more
        uint8_t* const done = now;
        now = after, after = done;
#pragma unroll
        for (int i = 0; i < 16; ++i) w[i >> 2][i & 3] = next[i >> 2][i & 3];
    }
}

// -------------------------------------------------------------------------------------------------------------- kernel

template <int WIDE>
__device__ __forceinline__ void add_up_lossless(Sums& sum, const Item& it, const Mat& m, int cols) {
    add_up_planes<WIDE>(sum, it, m, cols);
    it.add_late<8 * WIDE - 4>(sum);
}
template <int WIDE, int K = 3>
__device__ __forceinline__ void add_up(Sums& sum, const Item& it, const Mat& m, int cols) {     // no lambda: the compiler has to keep the sums in registers
    if constexpr (K == 3)
        if (!m.bits) return add_up_lossless<WIDE>(sum, it, m, cols);
    if (K == 8 || m.bits == K) {
        add_up_exl3<K, WIDE>(sum, it, m, cols);
        it.add_late<8 * WIDE - 4>(sum);
    } else if constexpr (K < 8) add_up<WIDE, K + 1>(sum, it, m, cols);
}
// The same with the EXL3 matrices' rows in INT8
template <int WIDE, int K = 3>
__device__ __forceinline__ void add_up_fast(Sums& sum, float& offset, const Item& it, const Mat& m, int cols) {
    if constexpr (K == 3)
        if (!m.int8) return add_up_lossless<WIDE>(sum, it, m, cols);
    if (K == 8 || m.bits == K) add_up_int8<K, WIDE>(sum, offset, it, m, cols);
    else if constexpr (K < 8) add_up_fast<WIDE, K + 1>(sum, offset, it, m, cols);
}

// Four FP32 values as their high and their low 16 bits
__device__ __forceinline__ void park(const float (&v)[4], uint16_t* high, uint16_t* low) {
    const uint32_t a = __float_as_uint(v[0]), b = __float_as_uint(v[1]), c = __float_as_uint(v[2]), d = __float_as_uint(v[3]);
    *reinterpret_cast<uint2*>(high) = make_uint2(a >> 16 | (b & 0xFFFF0000u), c >> 16 | (d & 0xFFFF0000u));
    *reinterpret_cast<uint2*>(low) = make_uint2((a & 0xFFFFu) | b << 16, (c & 0xFFFFu) | d << 16);
}
__device__ __forceinline__ void fetch(float (&v)[4], const uint16_t* high, const uint16_t* low) {
    const uint2 h = __ldcg(reinterpret_cast<const uint2*>(high)), l = __ldcg(reinterpret_cast<const uint2*>(low));
    v[0] = __uint_as_float(h.x << 16 | (l.x & 0xFFFFu));
    v[1] = __uint_as_float((h.x & 0xFFFF0000u) | l.x >> 16);
    v[2] = __uint_as_float(h.y << 16 | (l.y & 0xFFFFu));
    v[3] = __uint_as_float((h.y & 0xFFFF0000u) | l.y >> 16);
}

// had128 and store_rows (dense/operand.cuh) for two rows side by side: a row waits for a shuffle at every step, and the other one fills the time.
__device__ __forceinline__ void had128_sums(float (&v)[2][4], int lane) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float a0 = __fadd_rn(v[i][0], v[i][1]), a1 = __fsub_rn(v[i][0], v[i][1]), a2 = __fadd_rn(v[i][2], v[i][3]), a3 = __fsub_rn(v[i][2], v[i][3]);
        v[i][0] = __fadd_rn(a0, a2);
        v[i][1] = __fadd_rn(a1, a3);
        v[i][2] = __fsub_rn(a0, a2);
        v[i][3] = __fsub_rn(a1, a3);
    }
#pragma unroll
    for (int k = 1; k < 32; k <<= 1)
#pragma unroll
        for (int i = 0; i < 2; ++i) had_stage(v[i], lane, k);
}
__device__ __forceinline__ void had128(float (&v)[2][4], int lane, float times = 1.f) {
    had128_sums(v, lane);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j >> 2][j & 3] = __fmul_rn(v[j >> 2][j & 3], 0.08838834764831845f * times);
}
__device__ __forceinline__ void store_rows(const Target& t, float (&v)[2][4], int lane, const int64_t (&at)[2], int col, bool second) {       // at: of the rows' first values
    if (t.su) {
        scale_fp16(v[0], t.su + col), scale_fp16(v[1], t.su + col);
        had128(v, lane, kPromptRowsScale);
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j >> 2][j & 3] = __fmul_rn(v[j >> 2][j & 3], kPlainRowsScale);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
        if (!i || second) *reinterpret_cast<uint2*>(static_cast<uint16_t*>(t.operand) + at[i] + col) = make_uint2(pair_fp16(v[i][0], v[i][1]), pair_fp16(v[i][2], v[i][3]));
}
__device__ __forceinline__ void store_int8(const Target& t, float (&v)[2][4], int lane, const int64_t (&at)[2], int col, bool second) {       // the same bits as store_int8's of one row
    scale_fp16(v[0], t.su + col), scale_fp16(v[1], t.su + col);
    had128_sums(v, lane);
#pragma unroll
    for (int i = 0; i < 2; ++i)
        if (!i || second) put_int8(reinterpret_cast<uint8_t*>(static_cast<uint16_t*>(t.operand) + at[i] + col - 4 * lane), int8_group(v[i]), lane);
}

// FAST: a launch with rows in INT8, of its EXL3 matrices or of the matrix behind an MLP; its lossless matrices take the way they always take.
template <bool FAST>
__global__ void __launch_bounds__(kThreads, 1) prompt_kernel(const __grid_constant__ Args a) {
    extern __shared__ __align__(128) uint8_t smem[];
    pdl_next();
    pdl_wait();
    // INT8 fills the registers, and what the compiler cannot keep it computes again in every stage, down from the thread's number, for which a special register is read, very slowly. So that comes from a
    // shuffle, which cannot be done again.
    const int tid = static_cast<int>(FAST ? __shfl_sync(0xFFFFFFFFu, threadIdx.x, threadIdx.x & 31) : threadIdx.x), lane = tid & 31, warp = tid >> 5, side = (lane >> 3) & 1, mine = (lane & 7) + (lane >> 4) * 8;
    for (int round = 0, block = static_cast<int>(blockIdx.x); round <= a.rounds; ++round) {
        int in_all, first, n = kUnits;                    // the group, counted over all matrices, and the item's units there
        if (round < a.rounds) {
            const int i = round * static_cast<int>(gridDim.x) + block;
            in_all = i / a.whole, first = (i - in_all * a.whole) * kUnits;
        } else {
            const int here = (a.per - a.tail_unit + a.part - 1) / a.part, each = (a.per + a.part - 1) / a.part, i = block - here;
            in_all = i < 0 ? a.tail_group : a.tail_group + 1 + i / each;
            first = i < 0 ? a.tail_unit + block * a.part : i % each * a.part;
            n = a.part;
            if (in_all >= a.groups) return;
        }
        n = min(n, a.per - first);
        const int row0 = first * kUnitRows, live = min(a.rows - row0, n * kUnitRows);
        for (int set = 0; set < (a.mlp ? 2 : 1); ++set) {
            int mi = set, group = in_all;
            if (!a.mlp) {
                while (in_all >= a.m[mi].groups_end) ++mi;
                if (mi) group -= a.m[mi - 1].groups_end;
            }
            const Mat& m = a.m[mi];
            Item it;
            it.group = group;
            it.warp = warp;
            it.lane = lane;
            it.units = n;
            it.none = a.none;
            it.smem = smem;
            it.at[0] = place(mine, side);
            it.at[1] = place(mine, 2 + side);
            it.row = tid >> 2;
            it.live = live;
            it.from = m.x + static_cast<size_t>(row0 + it.row) * a.cols + (tid & 3) * 8;
            it.apart = static_cast<int64_t>(a.cols) * 64;
            it.to = place(it.row, tid & 3);
            if constexpr (FAST) it.pairs = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(m.x + static_cast<size_t>(row0 + tid) * a.cols) + int8_pair_at(0));
            Sums sum;
#pragma unroll
            for (int o = 0; o < kUnits; ++o)
#pragma unroll
                for (int k = 0; k < 4; ++k) sum.of[o][k] = 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) sum.late[i >> 3][(i >> 1) & 3][i & 1] = 0u;
            __syncthreads();                              // the turned rows of the item before have been read
            float* const turned = reinterpret_cast<float*>(smem);
            if constexpr (FAST) {
                float offset = 0.f;
                if (n > 2 * kQuarter) add_up_fast<4>(sum, offset, it, m, a.cols);
                else if (n > kQuarter) add_up_fast<2>(sum, offset, it, m, a.cols);
                else add_up_fast<1>(sum, offset, it, m, a.cols);
                turned[kTurnedBytes / 4 + tid] = offset;      // behind the turned rows
            } else {
                if (n > 2 * kQuarter) add_up<4>(sum, it, m, a.cols);
                else if (n > kQuarter) add_up<2>(sum, it, m, a.cols);
                else add_up<1>(sum, it, m, a.cols);
            }

            // the warps hold 16 outputs of every row; turned in the ring's place into a warp a row and 128 outputs
            const int col = group * kOutputs + 4 * lane;
            const float undo = m.bits ? kUndoExl3 : kUndoPlanes;
            for (int base = 0; base < live; base += kTurned) {
                if (base) __syncthreads();
#pragma unroll
                for (int o = 0; o < kTurned / 8; ++o)
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        turned[(o * 8 + 2 * (lane & 3) + (k & 1)) * kTurnedStride + warp * 16 + (lane >> 2) + 8 * (k >> 1)] = base ? sum.of[kTurned / 8 + o][k] : sum.of[o][k];
                __syncthreads();
                for (int r = warp; r < kTurned && base + r < live; r += 2 * kWarps) {          // two rows at a time
                    const bool second = base + r + kWarps < live;
                    const int64_t row = row0 + base + r;
                    float v[2][4];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float4 q = *reinterpret_cast<const float4*>(turned + (r + i * kWarps) * kTurnedStride + 4 * lane);
                        if (FAST && m.int8) {
                            const float offset = turned[kTurnedBytes / 4 + base + r + i * kWarps];
                            v[i][0] = __fmaf_rn(q.x, kInt8Step, offset), v[i][1] = __fmaf_rn(q.y, kInt8Step, offset), v[i][2] = __fmaf_rn(q.z, kInt8Step, offset), v[i][3] = __fmaf_rn(q.w, kInt8Step, offset);
                            continue;
                        }
                        v[i][0] = __fmul_rn(q.x, undo), v[i][1] = __fmul_rn(q.y, undo), v[i][2] = __fmul_rn(q.z, undo), v[i][3] = __fmul_rn(q.w, undo);
                    }
                    if (m.bits) {
                        had128(v, lane);
                        scale_fp16(v[0], m.sv + col), scale_fp16(v[1], m.sv + col);
                    }
                    if (!a.mlp) {
#pragma unroll
                        for (int i = 0; i < 2; ++i)
                            if (!i || second) *reinterpret_cast<float4*>(m.y + (row + i * kWarps) * m.stride + col) = make_float4(v[i][0], v[i][1], v[i][2], v[i][3]);
                        continue;
                    }
                    const int64_t at[2] = {row * m.outputs, (second ? row + kWarps : row) * m.outputs};
                    uint16_t *const high = static_cast<uint16_t*>(a.next.operand) + col, *const low = a.low + col;
                    if (set == 0) {                       // the same thread fetches them
                        park(v[0], high + at[0], low + at[0]);
                        if (second) park(v[1], high + at[1], low + at[1]);
                    } else {
                        float gate[2][4], h[2][4];
                        fetch(gate[0], high + at[0], low + at[0]), fetch(gate[1], high + at[1], low + at[1]);
                        silu_times(gate[0], v[0], h[0]), silu_times(gate[1], v[1], h[1]);
                        if (FAST && a.next.rows == RowForm::Int8) store_int8(a.next, h, lane, at, col, second);
                        else store_rows(a.next, h, lane, at, col, second);
                    }
                }
            }
        }
    }
}

void need(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("dense prompt product: ") + what);
}
Mat mat_of(const PromptTerm& t) {
    need(t.w && t.x && t.w->rows && t.w->rows % kOutputs == 0 && t.w->cols % 128 == 0, "a term without a matrix or an input, or a shape without a kernel");
    const bool exl3 = t.w->codec == Codec::Exl3;
    need(exl3 ? t.w->bits >= 3 && t.w->bits <= 8 : t.w->planes.low != nullptr, "a bit count without a kernel, or low parts that are not on the card");
    Mat m{};
    m.planes = t.w->planes;
    const auto table = [](uint32_t from, int entries) {
        uint32_t to = 0;
        for (int i = 0; i < entries; ++i) to |= short_exponent((from >> (8 * i)) & 0xFFu) << (8 * i);
        return to;
    };
    m.exp1 = table(m.planes.exp1, 3), m.exp2_lo = table(m.planes.exp2_lo, 4), m.exp2_hi = table(m.planes.exp2_hi, 3);
    m.trellis = reinterpret_cast<const uint8_t*>(t.w->trellis);
    m.sv = t.w->sv;
    m.x = t.x;
    m.y = t.y;
    m.stride = t.stride;
    m.bits = exl3 ? static_cast<int>(t.w->bits) : 0;
    m.outputs = static_cast<int>(t.w->rows);
    m.int8 = t.form == RowForm::Int8;
    need(t.form != RowForm::Records && (exl3 || !m.int8), "rows in records, or in INT8 for a lossless matrix");
    return m;
}

// Whole items for all blocks as long as they last, then the smallest items (in quarters) that take what is left in one round.
void launch_shared(const char* what, Args& a, int mats, int groups, cudaStream_t s) {
    bool fast = a.next.rows == RowForm::Int8, both = false;
    for (int i = 0; i < mats; ++i) fast |= a.m[i].int8;
    for (int i = 0; i < mats; ++i) both |= fast && a.m[i].bits && !a.m[i].int8;
    need(!both, "EXL3 matrices with rows in FP16 beside rows in INT8");
    const auto kernel = fast ? prompt_kernel<true> : prompt_kernel<false>;
    const int shared = fast ? kSharedInt8 : kShared, blocks = resident_blocks(kernel, kThreads, shared);
    a.groups = groups;
    a.per = (a.rows + kUnitRows - 1) / kUnitRows;
    a.whole = (a.per + kUnits - 1) / kUnits;
    a.rounds = groups * a.whole / blocks;
    a.tail_group = a.rounds * blocks / a.whole;
    a.tail_unit = (a.rounds * blocks - a.tail_group * a.whole) * kUnits;
    const auto items = [&](int part) { return (a.per - a.tail_unit + part - 1) / part + (groups - a.tail_group - 1) * ((a.per + part - 1) / part); };
    for (a.part = kQuarter; a.part < kUnits && items(a.part) > blocks;) a.part += kQuarter;
    launch(what, kernel, dim3(static_cast<unsigned>(blocks)), kThreads, shared, s, a);
}

}  // namespace

void prompt_products(const PromptTerm* t, int n, int rows, cudaStream_t s) {
    if (rows <= 0) return;
    need(n > 0 && n <= kPromptTerms, "1 to 4 terms");
    Args a{};
    a.cols = static_cast<int>(t[0].w->cols);
    a.rows = rows;
    for (int i = 0; i < n; ++i) {
        a.m[i] = mat_of(t[i]);
        need(t[i].y && static_cast<int>(t[i].w->cols) == a.cols, "terms with other inputs, or without their rows");
    }
    std::stable_partition(a.m, a.m + n, [](const Mat& m) { return m.int8; });                  // the others take twice as long: they come last, where the items are small
    int groups = 0;
    for (int i = 0; i < n; ++i) a.m[i].groups_end = groups += a.m[i].outputs / kOutputs;
    launch_shared("prompt product", a, n, groups, s);
}

void prompt_swiglu(const PromptTerm& gate, const PromptTerm& up, const Target& next, uint16_t* low, int rows, cudaStream_t s) {
    if (rows <= 0) return;
    Args a{};
    a.m[0] = mat_of(gate);
    a.m[1] = mat_of(up);
    need(gate.w->rows == up.w->rows && gate.w->cols == up.w->cols && next.operand && next.rows != RowForm::Records && low, "swiglu: shapes, the next input, the parking place");
    a.cols = static_cast<int>(gate.w->cols);
    a.rows = rows;
    a.mlp = true;
    a.next = next;
    a.low = low;
    launch_shared("prompt swiglu", a, 2, a.m[0].outputs / kOutputs, s);
}

}  // namespace bfuzed::dense
