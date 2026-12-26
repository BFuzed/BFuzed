#pragma once
// y = W x for a window of 1..64 token rows, W a lossless BF16 matrix of a dense model (kCodecPlanes16x64), the input in two BF16 parts (dense/matrix.hpp), sums FP32. The weights are read
// once, whatever the number of rows: up to 16 rows the memory sets the pace, at 64 the Tensor Cores do.
//
// One launch computes all matrices of a step. A warp owns 16 output rows and one slice of the columns and runs through its units in column order, the next unit's loads
// already on the way; the 8 warps of a block work on the same slice, so the operands come from the L1 cache for 7 of them. Nothing lies in shared memory and no warp waits for
// another: as many as the registers allow stay resident. The slices of a row block are added in slice order by the warp that ends last. The number of slices depends on
// the matrix's shape alone and a token is a Tensor Core column of its own, so a token's result never depends on the window.
#include "dense/launch.cuh"
#include "dense/planes_tile.cuh"
#include "window/mma_frag.cuh"

#include <cuda_runtime.h>
#include <cstdint>

namespace bfuzed::planes {
inline constexpr int kThreads = 256;
inline constexpr uint32_t kMaxMats = 10u, kIndexed = 32u;       // units of 64 columns whose place a warp knows from one load of the index
inline constexpr uint32_t kUncut = 65536u;                     // outputs from which a matrix (the head) has row blocks enough to fill the card: its rows are not cut into slices
inline constexpr uint32_t kSmall = 1024u, kShort = 4u;         // up to so many outputs (k, v) a matrix is cut into short slices, whose units are all on their way at once: see short_kernel
// Slices of the columns. The items of a step should fill the card's places (three blocks on each of some 170 SMs) once or a few times over: a card half full works at half speed. The units of a slice
// that are fastest for each shape: 13 for an MLP's gate and up, 17 for its down, 4 for the attention's output, 8 for its inputs.
inline constexpr uint32_t slices_of(uint32_t rows, uint32_t cols) {
    const uint32_t units = cols / kCols;
    if (rows <= kSmall) return (units + kShort - 1u) / kShort;
    const uint32_t slice = rows >= kUncut ? units : rows > 16384u ? 13u : cols > 8192u ? 17u : cols <= 4096u ? 4u : 8u;
    return units > slice ? units / slice : 1u;
}
static_assert(slices_of(19968u, 6656u) == 8u && slices_of(6656u, 19968u) == 18u && slices_of(6656u, 4096u) == 16u && slices_of(4096u, 6656u) == 13u && slices_of(256u, 6656u) == 26u);
inline constexpr uint32_t groups_of(uint32_t T) { return T <= 32u ? (T + 7u) / 8u : (T + 15u) / 16u * 2u; }   // the kernel's groups of eight rows

// plain BF16; both planes; the high part alone; the high part times the input's first BF16 part alone, whose rounding is no larger than what the low planes hold
enum class Source : int { Raw = 0, Exact = 1, High = 2, Rough = 3 };

struct WindowMat {
    Planes w;
    const uint16_t* raw = nullptr;                             // Source::Raw: row-major BF16
    const uint4* x = nullptr;                                  // operand
    float* y = nullptr;                                        // row r at y + r * stride
    int64_t stride = 0;
    uint32_t rows = 0, cols = 0;
    uint32_t slices = 0, items_end = 0, tickets_at = 0;        // set by plan(), slices unless they are there already; an item = 8 row blocks x one slice
    uint64_t part_at = 0;
};
struct WindowArgs {
    WindowMat m[kMaxMats];
    uint32_t mats = 0, T = 0, items = 0;
    float4* part = nullptr;                                    // partial sums, tickets: scratch of plan()'s sizes, the tickets zero before the first launch
    uint32_t* tickets = nullptr;
};
struct WindowPlan { uint32_t items = 0, tickets = 0; uint64_t part = 0; };

inline WindowPlan plan(WindowArgs& a) {
    WindowPlan p;
    const uint32_t tg = groups_of(a.T);
    for (uint32_t i = 0; i < a.mats; ++i) {
        WindowMat& m = a.m[i];
        const uint32_t blocks = m.rows / kRows;
        if (!m.slices) m.slices = slices_of(m.rows, m.cols);
        p.items += (blocks + 7u) / 8u * m.slices;
        m.items_end = p.items;
        m.tickets_at = p.tickets;
        m.part_at = p.part;
        p.tickets += blocks;
        p.part += m.slices > 1u ? static_cast<uint64_t>(blocks) * m.slices * tg * 32u : 0u;
    }
    a.items = p.items;
    return p;
}

template <Source SRC>
__device__ __forceinline__ uint4 operand(const uint4* x) {     // a lane's record: eight rows of two inputs, its first BF16 part in x and y
    if constexpr (SRC != Source::Rough) return *x;
    const uint2 first = *reinterpret_cast<const uint2*>(x);
    return make_uint4(first.x, first.y, 0u, 0u);
}

struct Place { uint32_t mat, slice, block, c0, n, u0; };      // a warp's part of an item: its row block, the slice's first unit and their number, the first unit in the matrix

__device__ __forceinline__ Place place_of(const WindowArgs& a, uint32_t item, uint32_t warp) {
    Place p;
    p.mat = 0u;
    while (item >= a.m[p.mat].items_end) ++p.mat;
    const WindowMat& m = a.m[p.mat];
    const uint32_t at = item - (p.mat ? a.m[p.mat - 1u].items_end : 0u), nc = m.cols / kCols;
    p.slice = at % m.slices;
    p.block = at / m.slices * 8u + warp;
    p.c0 = p.slice * nc / m.slices;
    p.n = (p.slice + 1u) * nc / m.slices - p.c0;
    p.u0 = p.block * nc + p.c0;
    return p;
}

// A warp's 16 rows of a slice are added up: the warp that ends its row block last adds the slices in their order and stores the rows.
template <int TG>
__device__ __forceinline__ void end_slice(const WindowArgs& a, const Place& p, uint32_t lane, float (&acc)[TG][4]) {
    const WindowMat& m = a.m[p.mat];
    if (m.slices > 1u) {
        float4* const part = a.part + m.part_at + static_cast<size_t>(p.block) * m.slices * TG * 32u;
#pragma unroll
        for (int t = 0; t < TG; ++t) part[(p.slice * TG + t) * 32u + lane] = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        __threadfence();
        __syncwarp();
        uint32_t last = 0u;
        if (lane == 0u) {
            uint32_t* const ticket = a.tickets + m.tickets_at + p.block;
            last = atomicAdd(ticket, 1u) == m.slices - 1u;
            if (last) *ticket = 0u;
        }
        if (!__shfl_sync(0xFFFFFFFFu, last, 0)) return;
        __threadfence();
        constexpr uint32_t kTogether = TG <= 4 ? 8 / TG : 1;   // slices whose loads are on their way together: a round trip each would cost more than the sums
        for (uint32_t s = 0; s < m.slices; s += kTogether) {
            float4 v[kTogether][TG];
#pragma unroll
            for (uint32_t i = 0; i < kTogether; ++i)
#pragma unroll
                for (int t = 0; t < TG; ++t) v[i][t] = s + i < m.slices ? __ldcg(part + ((s + i) * TG + t) * 32u + lane) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (uint32_t i = 0; i < kTogether; ++i)
#pragma unroll
                for (int t = 0; t < TG; ++t) {
                    const float w[4] = {v[i][t].x, v[i][t].y, v[i][t].z, v[i][t].w};
#pragma unroll
                    for (int k = 0; k < 4; ++k) acc[t][k] = s + i == 0u ? w[k] : s + i < m.slices ? __fadd_rn(acc[t][k], w[k]) : acc[t][k];
                }
        }
    }
#pragma unroll
    for (int t = 0; t < TG; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t token = t * 8u + 2u * (lane & 3u) + (i & 1), row = p.block * kRows + (lane >> 2) + 8u * (i >> 1);
            if (token < a.T) m.y[static_cast<int64_t>(token) * m.stride + row] = acc[t][i];
        }
}

template <Source SRC, int TG>
__global__ void __launch_bounds__(kThreads, TG <= 2 ? 3 : TG <= 4 ? 2 : 1) window_kernel(const __grid_constant__ WindowArgs a) {
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    bool waited = false;
    for (uint32_t item = blockIdx.x; item < a.items; item += gridDim.x) {
        const Place p = place_of(a, item, warp);
        const WindowMat& m = a.m[p.mat];
        if (p.block * kRows >= m.rows) continue;               // the last group of the head has four row blocks
        const uint32_t rb = p.block, c0 = p.c0, n = p.n, u0 = p.u0;
        uint32_t ix = 0u, ix_next = 0u, at = 0u;               // lane l: where the codes of unit first + l start, for the 31 units from `first` on and for the 31 behind them; at: the unit's place
        UnitRegs unit;
        if constexpr (SRC != Source::Raw) {
            ix = __ldcg(m.w.index + u0 + min(lane, n));
            if (n >= kIndexed) ix_next = __ldcg(m.w.index + u0 + min(lane + kIndexed - 1u, n));
            load_unit<SRC == Source::Exact>(m.w, u0, __shfl_sync(0xFFFFFFFFu, ix, 0), __shfl_sync(0xFFFFFFFFu, ix, 1), lane, unit);
        }
        if (!waited) {                                         // the first units are on their way
            dense::pdl_wait();
            dense::pdl_next();
            waited = true;
        }
        // the operand of group t at step k of the unit: x[t][32 k]; the records of a step lie 512 bytes behind those of the one before
        const uint4* x[TG];
        uint4 b[TG];
        float acc[TG][4], ch[TG][4];
#pragma unroll
        for (int t = 0; t < TG; ++t) {
            const bool on = TG <= 2 || t * 8u < a.T;           // a window may end before the kernel's last group: then the first one again, its sums are not kept
            x[t] = m.x + (static_cast<size_t>(on ? t : 0) * (m.cols / 16u) + c0 * 4u) * 32u + lane;
            b[t] = operand<SRC>(x[t]);
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[t][i] = ch[t][i] = 0.f;
        }
        for (uint32_t j = 0; j < n; ++j) {
            const auto multiply = [&](int s, const uint32_t (&w)[4]) {   // then the next step's operand into the same registers: a decode lies between the load and its use
                const auto add = [&](int t, uint32_t b0, uint32_t b1) {
                    mma::m16n8k16_bf16(ch[t][0], ch[t][1], ch[t][2], ch[t][3], w[0], w[1], w[2], w[3], b0, b1, ch[t][0], ch[t][1], ch[t][2], ch[t][3]);
                };
#pragma unroll
                for (int t = 0; t < TG; ++t) add(t, b[t].x, b[t].y);
                if constexpr (SRC != Source::Rough)
#pragma unroll
                    for (int t = 0; t < TG; ++t) add(t, b[t].z, b[t].w);
#pragma unroll
                for (int t = 0; t < TG; ++t) {
                    if (s < 3) b[t] = operand<SRC>(x[t] + (s + 1) * 32);
                    else if (j + 1u < n) b[t] = operand<SRC>(x[t] += 128);
                }
            };
            if constexpr (SRC == Source::Raw) {
                const uint16_t* base = m.raw + static_cast<size_t>(rb) * kRows * m.cols + (c0 + j) * kCols;
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    uint32_t w[4];
#pragma unroll
                    for (uint32_t r = 0; r < 4u; ++r) w[r] = *reinterpret_cast<const uint32_t*>(base + static_cast<size_t>((lane >> 2) + 8u * (r & 1u)) * m.cols + 16u * s + 2u * (lane & 3u) + 8u * (r >> 1));
                    multiply(s, w);
                }
            } else {
                const bool more = j + 1u < n;
                decode_unit<SRC == Source::Exact>(m.w, unit, lane, [&](int s, const uint32_t (&w)[4]) {
                    if (s == 3 && more) load_mantissas<SRC == Source::Exact>(m.w, u0 + j + 1u, lane, unit);
                    multiply(s, w);
                }, [&] {
                    if (!more) return;
                    if (++at == kIndexed - 1u) {
                        ix = ix_next, at = 0u;
                        ix_next = __ldcg(m.w.index + u0 + min(lane + j + kIndexed, n));
                    }
                    load_exponents(m.w, u0 + j + 1u, __shfl_sync(0xFFFFFFFFu, ix, at), __shfl_sync(0xFFFFFFFFu, ix, at + 1u), lane, unit);
                });
            }
            // the Tensor Core adds with truncation: every 128 columns go to a fresh sum that is added with an ordinary FP32 add
            if ((j & 1u) || j + 1u == n)
#pragma unroll
                for (int t = 0; t < TG; ++t)
#pragma unroll
                    for (int i = 0; i < 4; ++i) { acc[t][i] = __fadd_rn(acc[t][i], ch[t][i]); ch[t][i] = 0.f; }
        }

        end_slice<TG>(a, p, lane, acc);
    }
    if (!waited) dense::pdl_wait();                            // on every path
}

// A launch of small matrices alone (k and v beside compressed ones): an item a block, its units all loaded before the wait, so it takes little more than its products do. The
// same sums as window_kernel's.
template <Source SRC, int TG>
__global__ void __launch_bounds__(kThreads, 1) short_kernel(const __grid_constant__ WindowArgs a) {
    constexpr bool kLow = SRC == Source::Exact;
    const uint32_t lane = threadIdx.x & 31u;
    const Place p = place_of(a, blockIdx.x, threadIdx.x >> 5);
    const WindowMat& m = a.m[p.mat];
    UnitRegs units[kShort];
    const uint32_t ix = __ldcg(m.w.index + p.u0 + min(lane, p.n));
#pragma unroll
    for (uint32_t j = 0; j < kShort; ++j)
        if (j < p.n) load_unit<kLow>(m.w, p.u0 + j, __shfl_sync(0xFFFFFFFFu, ix, j), __shfl_sync(0xFFFFFFFFu, ix, j + 1u), lane, units[j]);
    dense::pdl_wait();
    dense::pdl_next();
    const size_t group = static_cast<size_t>(m.cols / 16u) * 32u;
    const uint4* const xs = m.x + static_cast<size_t>(p.c0) * 128u + lane;
    float acc[TG][4], fresh[TG][4];
#pragma unroll
    for (int t = 0; t < TG; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[t][i] = fresh[t][i] = 0.f;
#pragma unroll
    for (uint32_t j = 0; j < kShort; ++j) {
        if (j >= p.n) break;
        uint4 b[4][TG];                                        // the unit's operands
#pragma unroll
        for (int s = 0; s < 4; ++s)
#pragma unroll
            for (int t = 0; t < TG; ++t) b[s][t] = operand<SRC>(xs + ((TG <= 2 || t * 8u < a.T) ? t : 0) * group + (4u * j + s) * 32u);   // as in window_kernel
        decode_unit<kLow>(m.w, units[j], lane, [&](int s, const uint32_t (&w)[4]) {
            const auto add = [&](int t, uint32_t b0, uint32_t b1) {
                mma::m16n8k16_bf16(fresh[t][0], fresh[t][1], fresh[t][2], fresh[t][3], w[0], w[1], w[2], w[3], b0, b1, fresh[t][0], fresh[t][1], fresh[t][2], fresh[t][3]);
            };
#pragma unroll
            for (int t = 0; t < TG; ++t) add(t, b[s][t].x, b[s][t].y);
            if constexpr (SRC != Source::Rough)
#pragma unroll
                for (int t = 0; t < TG; ++t) add(t, b[s][t].z, b[s][t].w);
        });
        if ((j & 1u) || j + 1u == p.n)
#pragma unroll
            for (int t = 0; t < TG; ++t)
#pragma unroll
                for (int i = 0; i < 4; ++i) { acc[t][i] = __fadd_rn(acc[t][i], fresh[t][i]); fresh[t][i] = 0.f; }
    }
    end_slice<TG>(a, p, lane, acc);
}

template <Source SRC, int TG>
void launch_shape(const WindowArgs& a, bool small, cudaStream_t s) {
    if constexpr (SRC != Source::Raw)
        if (small && a.items <= static_cast<uint32_t>(dense::resident_blocks(short_kernel<SRC, TG>, kThreads, 0))) return dense::launch("lossless product", short_kernel<SRC, TG>, dim3(a.items), kThreads, 0, s, a);
    const uint32_t resident = static_cast<uint32_t>(dense::resident_blocks(window_kernel<SRC, TG>, kThreads, 0)), waves = (a.items + resident - 1u) / resident;
    dense::launch("lossless product", window_kernel<SRC, TG>, dim3((a.items + waves - 1u) / waves), kThreads, 0, s, a);   // every block about as many items: no short last wave
}
template <Source SRC>
void launch_window(WindowArgs& a, uint64_t part_room, cudaStream_t s) {
    if (plan(a).part * sizeof(float4) > part_room) throw std::runtime_error("dense product: scratch too small");
    bool small = true;
    for (uint32_t i = 0; i < a.mats; ++i) small &= a.m[i].rows <= kSmall && a.m[i].rows % (8u * kRows) == 0u;
    switch (groups_of(a.T)) {
        case 1u: return launch_shape<SRC, 1>(a, small, s);
        case 2u: return launch_shape<SRC, 2>(a, small, s);
        case 3u: return launch_shape<SRC, 3>(a, small, s);
        case 4u: return launch_shape<SRC, 4>(a, small, s);
        case 6u: return launch_shape<SRC, 6>(a, small, s);
        default: return launch_shape<SRC, 8>(a, small, s);
    }
}

}  // namespace bfuzed::planes
