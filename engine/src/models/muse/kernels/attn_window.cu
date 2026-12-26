// The attention of a decode window (models/muse/attention.hpp), two launches for all its rows:
//   chunks: a block takes one chunk of the keys (attn_device.cuh) for the 16 query heads of one key/value head and up to eight consecutive rows of one conversation. A warp computes one row; the cells
//           are staged once for all of them. Result: the chunk's sums, not normalized, with the power of two they are counted in, and the sum of the weights.
//   merge:  a warp takes one head of one row: the chunks added in chunk order, turned back if the cache holds the values turned (kv/kv_form.hpp), times sigmoid(gate), written as the operand of the o
//           product.
// A row's chunks, their tiles and the order of every sum follow from the row's position alone: its bits are the same in blocks of any number of rows and warps.
// In a tree of drafts (draft_tree.hpp) the rows share every tile that ends before the anchor. Behind it each has keys of its own, but they lie in the cells of the window's rows, few and side by side:
// these are staged like all others, and a warp picks the ones on its row's way.
//
// How the cells come to the Tensor Cores: words go straight into the stages in shared memory (cp.async). Cells in any other pair of forms are opened into words on the way, and the kernel learns the
// pair when it runs: the stored bytes come into shared memory, and every thread opens its piece of the next turn. So no thread waits for the cache, and nothing on the way lies in registers, which the
// queries and the sums fill.
//
// What is rounded: a product of the Tensor Cores with FP16 sums takes half the time of one with FP32 sums. So 32 dims of a score are one partial sum in FP16, rounded behind each product of 16, and so
// are the values of two tiles, 32 keys; the partial sums are added in FP32. Over BF16 cells that adds 2 % to the error of the attention's output, over all shorter ones less. FP16 cells on both sides
// (the window layers' rings, --kv fp16) are finer than that: there every sum is in FP32, and a query has a second part, what the first one leaves of its FP32 numbers.
#include "kv/kv_piece.cuh"
#include "models/muse/kernels/attn_device.cuh"

#include "dense/operand.cuh"
#include "dense/product.hpp"

namespace bfuzed::muse {
namespace {
constexpr int kGroup = kHeads / kKvHeads;                     // query heads a kv head serves: the 16 rows of a fragment
constexpr int kPadded = kHeadDim + 8;                         // words of a stage's row: eight rows lie in eight banks
constexpr int64_t kWordCell = 512;                            // bytes of a cell of words
constexpr int kStored = 3;                                    // turns whose stored bytes are in shared memory at a time
constexpr int kWarps = 8;                                     // of a block, for the rows of one conversation; in a window of several (KvTable), where the runs are short, kRunRows or one
constexpr int kShare = 4;                                     // warps that share a row where a window has two rows at most

enum Way { kFine, kWords, kOpened };                          // the cells: FP16 words on both sides; words; any others
// A block goes over its cells in turns of one tile, or of two if it has eight warps. Stages: turns of words in shared memory, keys, then values. The rows of a tree have their own keys in the cells from
// the start of a turn to kTreeRows - 1 behind the anchor: these are all there at the last turn.
__host__ __device__ constexpr int turn_keys(int warps) { return warps > kRunRows ? 2 * kTileKeys : kTileKeys; }
__host__ __device__ constexpr int stages(int way, int turn) { return way == kOpened && turn > kTileKeys ? 2 : 3; }
__host__ __device__ constexpr int stage_bytes(int turn) { return 2 * turn * kPadded * 2; }
// Of a row's keys, or values, as they are stored: one head's half of the cell, then the 16 bytes around the side. Never a multiple of 32, so that rows spread over the banks
__host__ __device__ constexpr int stored_row(KvForm f, bool ahead) { return kv_half_bytes(ahead ? KvForm::Fp16 : f) + 16; }

struct ChunkArgs {
    const float* q;
    const int32_t* pos;
    float* part;                                              // [row][head][slot][128]
    float2* sums;                                             // [row][head][slot]: r, the sums count in units of 2^r; the sum of the weights
    KvRows kv;
    int rows;
    bool global;
    KvAhead ahead;
};
struct RowGroup { LayerKv kv; int row, n; };                  // consecutive rows of one conversation
__device__ __forceinline__ RowGroup group_of(const ChunkArgs& a, int i, int rows) {
    const KvTable* const t = a.kv.table;
    if (!t) return {a.kv.kv, i * rows, min(rows, a.rows - i * rows)};
    if (i >= t->runs) return {a.kv.kv, 0, 0};
    const KvTable::Run run = t->run[i];
    return {kv_at(a.kv.kv, t->base[a.global][run.row]), run.row, run.n};
}

// W warps a block, S of them a row: each computes all its scores and the values' sums of one S-th of the dims. AHEAD: the latest positions lie in cells of their own (KvAhead).
template <int W, int S, int WAY, bool AHEAD>
__global__ void __launch_bounds__(W * 32, W > kRunRows ? 1 : 2) chunk_kernel(const __grid_constant__ ChunkArgs a) {
    constexpr bool ANY = WAY == kOpened, FINE = WAY == kFine;
    constexpr int kRows = W / S, kDims = kHeadDim / S, T = turn_keys(W), kTiles = T / kTileKeys, kHeld = stages(WAY, T), kValues = T * kPadded;                         // kValues: where in a stage they begin
    static_assert(kHeld * T >= T + kTreeRows);
    extern __shared__ __align__(128) uint8_t shared[];        // the stages, behind them the stored bytes
    const auto stage = [&](int turn) { return reinterpret_cast<uint16_t*>(shared + static_cast<unsigned>(turn) % kHeld * stage_bytes(T)); };
    wait_ahead();
    let_next_start();
    const RowGroup rg = group_of(a, blockIdx.x / kKvHeads, kRows);
    if (!rg.n) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, h = blockIdx.x % kKvHeads, row = rg.row + warp / S, share = warp % S;
    // Chunk blockIdx.y, counted from the first one of the block's earliest position: the keys kmin .. kmax of its rows, mine_lo .. mine_hi of this one, and the last cell in which they lie. pos0: of the
    // anchor, before all rows of its tree; INT_MAX for a conversation without one
    const RowWay* const ways = a.kv.way;
    const int pos0 = ways ? ways[rg.row].pos0 : INT_MAX, c = split_of(min(pos0, a.pos[rg.row]), a.global).first + blockIdx.y;
    int kmin = INT_MAX, kmax = -1, last = -1, mine_lo = 0, mine_hi = -1, slot = 0;
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
        if (j >= rg.n) break;
        const int pos = a.pos[rg.row + j];
        const Split sp = split_of(pos, a.global);
        if (c < sp.first || c >= sp.first + sp.chunks) continue;
        const int lo = max(sp.lo, c * sp.len), hi = min(pos, (c + 1) * sp.len - 1);
        kmin = min(kmin, lo), kmax = max(kmax, hi), last = max(last, hi < pos0 ? hi : cell_position(ways[rg.row + j], hi));
        if (j == warp / S) mine_lo = lo, mine_hi = hi, slot = c - sp.first;
    }
    if (kmax < 0) return;
    const int first = kmin / T * T, turns = (last - first) / T + 1;                                                  // turn i: the cells of the positions first + i T ..
    const int own = kmax >= pos0 ? pos0 / T * T : INT_MAX;                                                           // from this key on the rows differ, or may
    const bool works = mine_hi >= 0;
    const int from = AHEAD ? *a.ahead.from : INT_MAX;

    // ---- words: turn after turn into the stages
    const uint32_t cells = static_cast<uint32_t>(rg.kv.cells);
    uint32_t next = ANY ? 0u : static_cast<uint32_t>(first) % cells;                                                 // the cell where the next turn begins
    const auto bring_words = [&](int turn) {
        if (turn < turns) {
            const int start = first + turn * T;
            uint16_t* const to = stage(turn);
#pragma unroll
            for (int i = tid; i < 2 * T * 16; i += W * 32) {
                const int piece = i & 15, j = (i >> 4) & (T - 1), value = i / (16 * T);
                const uint32_t in = next + j < cells ? next + j : next + j - cells;
                const uint8_t* cell = static_cast<const uint8_t*>(value ? rg.kv.v : rg.kv.k) + static_cast<uint64_t>(in) * static_cast<uint32_t>(value ? rg.kv.v_stride : rg.kv.k_stride);
                if (AHEAD && start + j >= from) cell = static_cast<const uint8_t*>(value ? a.ahead.v : a.ahead.k) + ((start + j) & (a.ahead.cells - 1)) * kWordCell;
                copy16(to + value * kValues + j * kPadded + piece * 8, cell + (h * 16 + piece) * 16, start + j <= last);
            }
            next = next + T < cells ? next + T : next + T - cells;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    // ---- cells in other forms. Only a global layer has them, and that has one for every position: no ring
    struct Place { const uint8_t* unit; KvForm form; };
    const auto place_of = [&](int position, bool value) -> Place {
        if constexpr (AHEAD)
            if (position >= from) return {static_cast<const uint8_t*>(value ? a.ahead.v : a.ahead.k) + (position & (a.ahead.cells - 1)) * kWordCell, KvForm::Fp16};
        if (value) return {static_cast<const uint8_t*>(rg.kv.v) + position * rg.kv.v_stride, rg.kv.form.v};
        return {static_cast<const uint8_t*>(rg.kv.k) + position * rg.kv.k_stride, rg.kv.form.k};
    };
    // What a thread brings and opens is the same piece of every row it has, all of them keys or all of them values. Where half of the warps or more compute nothing, the last half opens all: two rows a
    // thread, kHalf apart.
    constexpr int kThreads = W * 32, kHalf = T / 2;
    const bool spare = rg.n * S <= W / 2;
    const int id = spare ? tid - kThreads / 2 : tid, mine = !spare ? 1 : id >= 0 ? 2 : 0;                            // mine: rows a turn
    const bool value = spare ? id >= kThreads / 4 : id >= kThreads / 2;
    const int piece = id & 3, line = (id >> 2) & (spare ? kHalf - 1 : T - 1);
    const KvForms& form = rg.kv.form;
    const int row_k = stored_row(form.k, AHEAD), row_v = stored_row(form.v, AHEAD), turn_size = T * (row_k + row_v);
    // What a turn has to know of a form is found once. at: where the piece's slots lie in the stored bytes of a row (of a side of 32 bytes those of the head); -1: the form does not use the slot. In the
    // cell they lie `skip` further. last: the fourth slot or, once a row, the 16 bytes around the side; last_in_cell -1: nothing to bring
    struct Slots { int at[kKvSlots], skip, last, last_in_cell; KvForm form; };
    const auto slots_of = [&](KvForm f) {
        const int half = kv_half_bytes(f), side = kv_side_bytes(f);
        Slots x;
#pragma unroll
        for (int n = 0; n < kKvSlots; ++n) x.at[n] = min(kv_slot_at(f, 0, piece, n), half);
        x.skip = h * half, x.form = f;
        if (f <= KvForm::Fp16) x.last = x.at[3], x.last_in_cell = x.at[3] + x.skip;
        else x.last = half, x.last_in_cell = side && !piece ? (rg.kv.side(value) & ~15) + (side == 32 ? 16 * h : 0) : -1;
        return x;
    };
    const Slots usual = slots_of(value ? form.v : form.k);
    const KvScales scales = kv_scales_at(usual.form, h * kHeadDim + piece * kKvPiece);
    const int beside = kv_half_bytes(usual.form) + (rg.kv.side(value) & 15) - (kv_side_bytes(usual.form) == 32 ? 16 * h : 0);                         // from a row's stored bytes to the start of its side
    const int scale_a = beside + scales.a, scale_b = beside + scales.b;
    // f(position, the place of the row's stored bytes, the row in the turn) for this thread's rows of a turn
    const auto rows = [&](int turn, const auto& f) {
        uint8_t* const at = shared + kHeld * stage_bytes(T) + turn % kStored * turn_size;
#pragma unroll 1
        for (int n = turn < turns ? mine : 0, j = line; n > 0; --n, j += kHalf) f(first + turn * T + j, at + (value ? T * row_k + j * row_v : j * row_k), j);
    };
    const auto bring = [&](int turn) {                        // as it is stored
        rows(turn, [&](int position, uint8_t* to, int) {
            const Place p = place_of(position, value);
            const Slots x = AHEAD && p.form != usual.form ? slots_of(p.form) : usual;
            const bool ok = position <= last;
#pragma unroll
            for (int n = 0; n < kKvSlots - 1; ++n)
                if (x.at[n] >= 0) copy16(to + x.at[n], p.unit + x.at[n] + x.skip, ok);
            if (x.last_in_cell >= 0) copy16(to + x.last, p.unit + x.last_in_cell, ok);
        });
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    const auto open = [&](int turn) {                         // into words
        rows(turn, [&](int position, const uint8_t* from, int j) {
            const KvForm f = AHEAD ? place_of(position, value).form : usual.form;
            const Slots x = AHEAD && f != usual.form ? slots_of(f) : usual;
            uint4 w[kKvSlots];
#pragma unroll
            for (int n = 0; n < kKvSlots; ++n)
                if (x.at[n] >= 0) w[n] = *reinterpret_cast<const uint4*>(from + x.at[n]);
            uint32_t s0 = 0, s1 = 0;
            if (kv_scaled(f)) s0 = kv_scale_bits(f, from + scale_a), s1 = kv_scale_bits(f, from + scale_b);
            uint16_t* const to = stage(turn) + value * kValues + j * kPadded + piece * kKvPiece;
            kv_open_piece(f, w, h * kHeadDim + piece * kKvPiece, s0, s1, [&](int d) { return reinterpret_cast<__half*>(to + d); });
        });
    };
    // Sent for in turn i, when every warp has left the stage of the turn before it
    const auto fetch = [&](int i) {
        if constexpr (ANY) {
            if (i >= 0) open(i + 1);
            bring(i + 3);
        } else if (i + 2 >= 0) bring_words(i + 2);
        else asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
#pragma unroll
    for (int i = -3; i < 0; ++i) fetch(i);

    // ---- the queries, times log2(e), as A fragments
    unsigned q[kHeadDim / 16][4], q_low[kHeadDim / 16][4];    // q_low: what the first part leaves of the FP32 numbers
    if (works)
#pragma unroll
        for (int k = 0; k < kHeadDim / 16; ++k)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float2 v = *reinterpret_cast<const float2*>(a.q + static_cast<size_t>(row) * kQDim + (h * kGroup + g + 8 * (r & 1)) * kHeadDim + k * 16 + 2 * t + 8 * (r >> 1));
                const float x = __fmul_rn(v.x, kLog2e), y = __fmul_rn(v.y, kLog2e);
                q[k][r] = halves(x, y);
                const float2 near = floats(q[k][r]);
                if (FINE) q_low[k][r] = halves(__fsub_rn(x, near.x), __fsub_rn(y, near.y));
            }
    // ---- the online softmax. What a row has summed so far, l of the weights and o of the values, counts in units of 2^ref, ref the least whole number above all scores so far: a new one multiplies the
    // sums by a power of two and rounds nothing
    float ref[2] = {-1e20f, -1e20f}, l[2] = {}, o[kDims / 8][4];
#pragma unroll
    for (int d = 0; d < kDims / 8; ++d) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.f;
    // A thread's row of a tile's keys, and of its values, and the first column of these, as their products take them
    const int key_row = (lane & 7) + (lane >> 4) * 8, value_row = (lane & 7) + ((lane >> 3) & 1) * 8, value_column = share * kDims + (lane >> 4) * 8;
    // The scores of a tile in base 2, [8 keys][heads g, g + 8 x keys 2 t, 2 t + 1]. r: the row of `keys` that the thread reads
    const auto scores = [&](const uint16_t* keys, int r, float (&s)[2][4]) {
        unsigned part[2][2] = {};                             // in FP16: two products, or the sums of the low part, which is 2^-11 of the scores
        if (FINE)
#pragma unroll
            for (int n = 0; n < 2; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
        const auto add = [&](int n, bool begin) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float2 v = floats(part[n][i]);
                s[n][2 * i] = begin ? v.x : __fadd_rn(s[n][2 * i], v.x), s[n][2 * i + 1] = begin ? v.y : __fadd_rn(s[n][2 * i + 1], v.y);
            }
        };
#pragma unroll
        for (int k = 0; k < kHeadDim / 16; ++k) {
            unsigned f[4];
            ldmatrix(f, keys + r * kPadded + k * 16 + ((lane >> 3) & 1) * 8);
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                if (FINE) mma_fp16(s[n], q[k], f[2 * n], f[2 * n + 1]), mma_fp16_on(part[n], q_low[k], f[2 * n], f[2 * n + 1]);
                else if (k % 2 == 0) mma_fp16_once(part[n], q[k], f[2 * n], f[2 * n + 1]);
                else mma_fp16_on(part[n], q[k], f[2 * n], f[2 * n + 1]), add(n, k == 1);
            }
        }
        if (FINE) add(0, false), add(1, false);
    };
    // Their weights as an A fragment. keep: what the sums before this tile are multiplied by
    const auto weigh = [&](const float (&s)[2][4], unsigned (&p)[4], float (&keep)[2]) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float now = fmaxf(ceilf(quad_max(fmaxf(fmaxf(s[0][2 * e], s[0][2 * e + 1]), fmaxf(s[1][2 * e], s[1][2 * e + 1])))), ref[e]);
            keep[e] = exp2_fast(__fsub_rn(ref[e], now)), ref[e] = now;
            float sum = 0.f;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                p[e + 2 * n] = halves(exp2_fast(__fsub_rn(s[n][2 * e], now)), exp2_fast(__fsub_rn(s[n][2 * e + 1], now)));
                const float2 v = floats(p[e + 2 * n]);        // the weights that the values get
                sum = __fadd_rn(sum, __fadd_rn(v.x, v.y));
            }
            l[e] = __fmaf_rn(l[e], keep[e], sum);
        }
    };
    // The values. Two tiles that begin on a multiple of 32 keys are one partial sum: x = x of the even tile times keep, plus the odd tile
    const auto times = [](unsigned two, float by) {
        const __half2 x = __hmul2(*reinterpret_cast<const __half2*>(&two), __floats2half2_rn(by, by));
        return *reinterpret_cast<const unsigned*>(&x);
    };
    const auto add = [&](int d, const unsigned (&x)[2], const float (&keep)[2]) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float2 v = floats(x[i]);
            o[d][2 * i] = __fmaf_rn(o[d][2 * i], keep[i], v.x), o[d][2 * i + 1] = __fmaf_rn(o[d][2 * i + 1], keep[i], v.y);
        }
    };
    const auto sums_fine = [&](const uint16_t* values, int r, const unsigned (&p)[4], const float (&keep)[2]) {      // a tile, FP32 sums
#pragma unroll
        for (int d = 0; d < kDims / 8; d += 2) {
            unsigned f[4];
            ldmatrix_t(f, values + r * kPadded + d * 8 + value_column);
#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
                for (int i = 0; i < 4; ++i) o[d + n][i] = __fmul_rn(o[d + n][i], keep[i >> 1]);
                mma_fp16(o[d + n], p, f[2 * n], f[2 * n + 1]);
            }
        }
    };
    const auto sums_of_two = [&](const uint16_t* const (&values)[2], const int (&r)[2], const float (&s)[2][2][4]) {
        unsigned p[2][4];
        float keep[2][2];
        if constexpr (FINE) {
#pragma unroll
            for (int b = 0; b < 2; ++b) weigh(s[b], p[b], keep[b]), sums_fine(values[b], r[b], p[b], keep[b]);
        } else {
            weigh(s[0], p[0], keep[0]), weigh(s[1], p[1], keep[1]);
            const float both[2] = {__fmul_rn(keep[0][0], keep[1][0]), __fmul_rn(keep[0][1], keep[1][1])};
#pragma unroll
            for (int d = 0; d < kDims / 8; d += 2) {
                unsigned f[4], x[2][2];
                ldmatrix_t(f, values[0] + r[0] * kPadded + d * 8 + value_column);
#pragma unroll
                for (int n = 0; n < 2; ++n) mma_fp16_once(x[n], p[0], f[2 * n], f[2 * n + 1]), x[n][0] = times(x[n][0], keep[1][0]), x[n][1] = times(x[n][1], keep[1][1]);
                ldmatrix_t(f, values[1] + r[1] * kPadded + d * 8 + value_column);
#pragma unroll
                for (int n = 0; n < 2; ++n) mma_fp16_on(x[n], p[1], f[2 * n], f[2 * n + 1]), add(d + n, x[n], both);
            }
        }
    };
    // The same a tile at a time: what the even one gives waits in registers for the odd one
    constexpr int kWaits = kTiles == 1 && !FINE ? kDims / 8 : 1;
    unsigned even[kWaits][2] = {};
    float due[2] = {1.f, 1.f};
    bool waits = false;
    const auto sums_of_one = [&](const uint16_t* values, int r, const float (&s)[2][4], bool odd) {
        unsigned p[4];
        float keep[2];
        weigh(s, p, keep);
        if constexpr (FINE) sums_fine(values, r, p, keep);
        else {
            due[0] = __fmul_rn(due[0], keep[0]), due[1] = __fmul_rn(due[1], keep[1]);
#pragma unroll
            for (int d = 0; d < kWaits; d += 2) {
                unsigned f[4];
                ldmatrix_t(f, values + r * kPadded + d * 8 + value_column);
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    unsigned(&x)[2] = even[(d + n) % kWaits];
                    if (odd) x[0] = times(x[0], keep[0]), x[1] = times(x[1], keep[1]), mma_fp16_on(x, p, f[2 * n], f[2 * n + 1]), add(d + n, x, due);
                    else mma_fp16_once(x, p, f[2 * n], f[2 * n + 1]);
                }
            }
            if (odd) due[0] = due[1] = 1.f;
            waits = !odd;
        }
    };

    // Where the row finds a key: the stage, and in r the row in it. A key that it does not see gets the next one it sees, and no weight later
    const auto seat = [&](int key, int& r) -> const uint16_t* {
        key = min(max(key, mine_lo), mine_hi);
        const int u = (ways ? cell_position(ways[row], key) : key) - first;
        r = u % T;
        return stage(u / T);
    };
    const auto compute = [&](int i) {
        const int start = first + i * T;
        if (start + T <= own && mine_lo <= start && start + T - 1 <= mine_hi) {
            const uint16_t* const keys = stage(i);
            float s[kTiles][2][4];
#pragma unroll
            for (int b = 0; b < kTiles; ++b) scores(keys, b * kTileKeys + key_row, s[b]);
            if constexpr (kTiles == 2) sums_of_two({keys + kValues, keys + kValues}, {value_row, kTileKeys + value_row}, s);
            else if (start & kTileKeys) sums_of_one(keys + kValues, value_row, s[0], true);
            else sums_of_one(keys + kValues, value_row, s[0], false);
            return;
        }
        // keys of which the row sees a part, or where it has some of its own: these wait for the last turn
        const bool end = i + 1 == turns;
        const int until = end ? kmax + 1 : min(start + T, own);
#pragma unroll 1
        for (int at = end ? min(start, own) : start; at < until; at += T) {
            if (at > mine_hi || at + T <= mine_lo) continue;
            float s[kTiles][2][4];
            const uint16_t* values[kTiles];
            int r[kTiles];
#pragma unroll
            for (int b = 0; b < kTiles; ++b) {
                const int tile = at + b * kTileKeys;
                int k;
                const uint16_t* const keys = seat(tile + key_row, k);
                scores(keys, k, s[b]);
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int key = tile + (n >> 1) * 8 + 2 * t + (n & 1);
                    if (key < mine_lo || key > mine_hi) s[b][n >> 1][n & 1] = s[b][n >> 1][2 + (n & 1)] = kNoKey;
                }
                values[b] = seat(tile + value_row, r[b]) + kValues;
            }
            if constexpr (kTiles == 2) sums_of_two(values, r, s);
            else if (at & kTileKeys) sums_of_one(values[0], r[0], s[0], true);
            else sums_of_one(values[0], r[0], s[0], false);
        }
    };

    if constexpr (ANY) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        open(0);
    }
    // Two warps of eight share a Tensor Core. One of them sends for the next cells before its products, the other one behind them: so the products of the one hide what the other waits for
    const bool late = works && warp >= kRunRows;
#pragma unroll 1
    for (int i = 0; i < turns; ++i) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();                                      // the turn is there, and every warp has left the one before it
        if (!late) fetch(i);
        if (works) compute(i);
        if (late) fetch(i);
    }
    if (!works) return;
    if constexpr (kWaits > 1)
        if (waits)
#pragma unroll
            for (int d = 0; d < kWaits; ++d) add(d, even[d], due);
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float all = quad_sum(l[e]);
        const size_t at = (static_cast<size_t>(row) * kHeads + h * kGroup + g + 8 * e) * kChunkSlots + slot;
        if (t == 0 && share == 0) a.sums[at] = make_float2(ref[e], all);
#pragma unroll
        for (int d = 0; d < kDims / 8; ++d) *reinterpret_cast<float2*>(a.part + at * kHeadDim + share * kDims + d * 8 + 2 * t) = make_float2(o[d][2 * e], o[d][2 * e + 1]);
    }
}

struct MergeArgs {
    const float* gate;
    int64_t gate_stride;
    const int32_t* pos;
    const float* part;
    const float2* sums;
    dense::Target out;
    bool global;
};

constexpr int kMergeWarps = 4;
template <bool TURNED>
__global__ void __launch_bounds__(kMergeWarps * 32) merge_kernel(const __grid_constant__ MergeArgs a) {
    let_next_start();
    wait_ahead();
    constexpr int kEach = (kChunkSlots + 31) / 32, kAhead = kFewChunks;                                              // kEach: chunks of a lane, l, l + 32 ..; kAhead: loads in flight
    __shared__ float weight[kMergeWarps][kEach * 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, item = blockIdx.x * kMergeWarps + warp, row = item / kHeads, head = item % kHeads;
    const int chunks = split_of(a.pos[row], a.global).chunks;
    const size_t at = static_cast<size_t>(item) * kChunkSlots;
    const float4* const part = reinterpret_cast<const float4*>(a.part + at * kHeadDim) + lane;                       // of chunk c: part[32 c]
    float4 v[kAhead];
#pragma unroll
    for (int i = 0; i < kAhead; ++i) v[i] = i < chunks ? part[i * 32] : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 gate = *reinterpret_cast<const float4*>(a.gate + row * a.gate_stride + head * kHeadDim + 4 * lane);
    float2 s[kEach];
    float top = kNoKey, all = 0.f;
#pragma unroll
    for (int i = 0; i < kEach; ++i) {
        s[i] = lane + 32 * i < chunks ? a.sums[at + lane + 32 * i] : make_float2(kNoKey, 0.f);
        top = fmaxf(top, s[i].x);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, o));
#pragma unroll
    for (int i = 0; i < kEach; ++i) {
        const float w = exp2_fast(__fsub_rn(s[i].x, top));    // a power of two; 0 where there is no chunk
        weight[warp][lane + 32 * i] = w;
        all = __fmaf_rn(s[i].y, w, all);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) all = __fadd_rn(all, __shfl_xor_sync(0xFFFFFFFFu, all, o));
    __syncwarp();
    float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int c = 0; c < kChunkSlots; ++c) {
        if (c % kAhead == 0 && c >= chunks) break;
        const float4 y = v[c % kAhead];
        if (c + kAhead < kChunkSlots) v[c % kAhead] = c + kAhead < chunks ? part[(c + kAhead) * 32] : make_float4(0.f, 0.f, 0.f, 0.f);
        const float w = weight[warp][c];
        x.x = __fmaf_rn(y.x, w, x.x);
        x.y = __fmaf_rn(y.y, w, x.y);
        x.z = __fmaf_rn(y.z, w, x.z);
        x.w = __fmaf_rn(y.w, w, x.w);
    }
    const float scale = 1.0f / all;
    float sum[4] = {__fmul_rn(x.x, scale), __fmul_rn(x.y, scale), __fmul_rn(x.z, scale), __fmul_rn(x.w, scale)};
    if constexpr (TURNED) {
        dense::had128_sums(sum, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[j] = __fmul_rn(sum[j], kKvTurnBack);
    }
    const float o[4] = {__fmul_rn(sum[0], sigmoid(gate.x)), __fmul_rn(sum[1], sigmoid(gate.y)), __fmul_rn(sum[2], sigmoid(gate.z)), __fmul_rn(sum[3], sigmoid(gate.w))};
    dense::store_operand(a.out, o, lane, row, head * kHeadDim, kQDim);
}

template <int W, int S>
auto chunks(int way) { return way == kOpened ? chunk_kernel<W, S, kOpened, false> : way == kFine ? chunk_kernel<W, S, kFine, false> : chunk_kernel<W, S, kWords, false>; }

}  // namespace

size_t attn_scratch_bytes(int rows) { return static_cast<size_t>(rows) * kHeads * kChunkSlots * (kHeadDim * sizeof(float) + sizeof(float2)); }

void attn_window(const AttnWindow& a, int rows, cudaStream_t s) {
    if (rows <= 0) return;
    const KvForms& form = a.kv.kv.form;
    const bool table = a.kv.table != nullptr, ahead = a.ahead.k != nullptr;                                          // ahead: drafts' rows, they need no finer sums
    const int way = !form.words() ? kOpened : form.k == KvForm::Fp16 && form.v == KvForm::Fp16 && !ahead ? kFine : kWords;
    const int warps = !table ? kWarps : a.kv.run_rows == 1 && way != kOpened ? 1 : kRunRows, share = !table && !ahead && rows <= kWarps / kShare ? kShare : 1, per = warps / share;
    const auto kernel = ahead ? (way == kOpened ? chunk_kernel<kWarps, 1, kOpened, true> : chunk_kernel<kWarps, 1, kWords, true>) : share > 1 ? chunks<kWarps, kShare>(way)
                        : warps == kWarps ? chunks<kWarps, 1>(way) : warps == kRunRows ? chunks<kRunRows, 1>(way) : way == kFine ? chunk_kernel<1, 1, kFine, false> : chunk_kernel<1, 1, kWords, false>;
    const int turn = turn_keys(warps), stored = way == kOpened ? kStored * turn * (stored_row(form.k, ahead) + stored_row(form.v, ahead)) : 0;
    const size_t shared = static_cast<size_t>(stages(way, turn) * stage_bytes(turn) + stored);
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared));             // of the current card
    // The blocks of one chunk run side by side: so a cell comes from the card's memory once for all rows
    ChunkArgs c{a.q, a.pos, static_cast<float*>(a.scratch), nullptr, a.kv, rows, a.global, a.ahead};
    c.sums = reinterpret_cast<float2*>(c.part + static_cast<size_t>(rows) * kHeads * kChunkSlots * kHeadDim);
    const int runs = table ? a.kv.max_runs : (rows + per - 1) / per;
    launch(kernel, dim3(static_cast<unsigned>(runs * kKvHeads), static_cast<unsigned>(a.global ? most_chunks(a.max_keys) : kWindowChunks)), static_cast<unsigned>(warps * 32), shared, s, c);
    const MergeArgs m{a.gate, a.gate_stride, a.pos, c.part, c.sums, a.out, a.global};
    launch(kv_turned(form.v) ? merge_kernel<true> : merge_kernel<false>, dim3(static_cast<unsigned>(rows * kHeads / kMergeWarps)), kMergeWarps * 32, 0, s, m);
}

}  // namespace bfuzed::muse
