#pragma once
// y = W x for a window of 1..64 token rows, W an EXL3 matrix (dense/matrix.hpp).
//
//   * An item = one group of 128 outputs (an output Hadamard block; warp w of the block's 8 owns its rows 16 w .. 16 w + 15) x one slice of the columns of one matrix; in an
//     MLP of gate first and then of up. One persistent launch holds the items of all matrices of a step, of any shape and bits. A block's first item is its number, the others
//     it claims from a counter: a block that finds its SM taken by the launch ahead starts late and does less.
//   * A stage = 4 or 8 tile rows (64 or 128 columns) of the item's weights and of the operands, copied into a ring in shared memory that keeps flowing from item to item. The
//     first weights are on their way before the launch waits for the kernel ahead of it. Two or three blocks share an SM: while one waits for its copies the others keep the Tensor
//     Cores busy.
//   * A warp adds up its 16 rows with FP32 Tensor Core products of the operand's FP16 values. The Tensor Core cuts off what does not fit an FP32 sum: 3e-6 of a result, a
//     seventieth of what the rounding of the operands costs.
//     In INT8 (WindowArgs::bytes) the operands are codes of 8 bits with a scale for every 128 of a token, the weights bytes, the sums whole numbers: four products for 128 inputs of eight tokens instead of
//     eight, and no FP16 number made of a weight. That is what a window waits for where a card's arithmetic holds it back and not its memory.
//   * The sums of an item leave the registers as soon as its matrix is done, for the L2 cache. The block that ends a group's last item (a ticket a group) adds the slices in their
//     order, does the output Hadamard and scale, then stores rows or, at the end of an MLP, silu(gate) * up as the next product's operand.
// The slices are a function of the matrix's shape and a token is a Tensor Core column of its own: a row's bits do not depend on the window, on the matrices beside it, on who
// computes an item, or on the card.
#include "dense/exl3_tile.cuh"
#include "dense/launch.cuh"
#include "dense/operand.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace bfuzed::dense::exl3 {
inline constexpr int kThreads = 256, kMaxMats = 10, kUnit = 128;

// Slices of the columns: as many as give the matrix up to 480 items, which is what a large card keeps resident, in slices that are equal, or long enough (16 units of 128
// columns) that one unit more does not matter; at least 4 units each.
constexpr int slices(uint32_t rows, uint32_t cols) {
    const int groups = static_cast<int>(rows / kUnit), units = static_cast<int>(cols / kUnit);
    int s = groups < 480 ? 480 / groups : 1;
    s = s < units / 4 ? s : units / 4 > 1 ? units / 4 : 1;
    while (s > 1 && units % s && units / s < 16) --s;
    return s;
}

struct Mat {
    const uint8_t* w;                                         // trellis
    const uint8_t* x;                                         // operand
    const uint16_t* sv;
    float* y;                                                 // its rows (not in an MLP)
    int64_t stride;
    int bits, rows, cols;
    int slices, items_end, tickets_at;                        // set by plan()
    size_t part_at;
};
struct WindowArgs {
    Mat m[kMaxMats];
    int mats, T, items;
    int weights, place;                                       // bytes of a stage's weights in the ring, for the largest K of the launch, and with the operands
    bool bytes;                                               // all of its matrices compute in INT8 (Matrix::bytes)
    bool ready;                                               // the operands are complete when the launch starts: it waits for the kernel ahead only before it writes
    uint32_t* tickets;                                        // zero before the first launch, zero after every launch
    uint32_t* counter;                                        // of the claims: zero before the launch and after it, another one than that of a launch that may overlap
    float4* part;
    // The end of an MLP, when next.operand is set: m[0] is the gate and m[1] the up, or m[0] is one of them and `other` the rows of its partner, [T][rows].
    Target next;
    const float* other;
    bool other_is_gate;
    float* h;                                                 // silu(gate) * up also as rows
    int64_t h_stride;
};

__device__ __forceinline__ void cp16(void* to, const void* from) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(to))), "l"(from) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

__device__ __forceinline__ void mma_fp16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_int8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// x, but known only here: what depends on it is computed here and not once for all numbers of bits ahead of the loops, where it would fill the registers
__device__ __forceinline__ int here(int x) {
    asm volatile("" : "+r"(x));
    return x;
}

// f(std::integral_constant<int, K>), K = bits
template <int K = 3, class F>
__device__ __forceinline__ void with_bits(int bits, F&& f) {
    if constexpr (K == 8) f(std::integral_constant<int, 8>{});
    else if (bits == K) f(std::integral_constant<int, K>{});
    else with_bits<K + 1>(bits, f);
}

// Shared memory of a block: the ring, 32 of the 33 KB that are a third of what an SM has. When an item ends, the place of its last stage is free until the next copy: there the
// group's sums are turned from 16 rows a warp into a token a warp, a token every 132 floats, so that no two lanes of a warp hit the same bank.
inline constexpr int kBlockBytes = 32 << 10;
// Blocks an SM keeps. Below compute capability 9.0 the compiler needs more registers for the same source: with the 80 a thread that three blocks leave, it puts 200 to 360 bytes of every thread into
// the card's memory, and a window's products take a sixth to a half longer than with two blocks and 128 registers. It is the registers: two blocks with 80 are as slow as three.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
inline constexpr int kBlocks = 2;
#else
inline constexpr int kBlocks = 3;
#endif
inline constexpr int kRowStride = 132, kLeastPlace = 8 * kRowStride * 4;
constexpr int step_of(int bits, int TG) { return bits <= 6 && bits + TG <= 8 ? 8 : 4; }     // tile rows a stage: 8, half the barriers and address sums, where two stages fit
constexpr int place_of(int bits, int TG) { return (bits + TG) * 256 * step_of(bits, TG); }  // bytes of a stage
constexpr int deepest(int bits, int TG) { return kBlockBytes / place_of(bits, TG); }        // stages of the ring
static_assert(place_of(8, 1) >= kLeastPlace && place_of(3, 1) >= kLeastPlace && place_of(3, 6) >= kLeastPlace);

struct Item { int mat, group, slice, row0, stages; };         // of one matrix: its first tile row, its stages

template <int kStep>
__device__ __forceinline__ Item item_of(const WindowArgs& a, int id) {
    Item it;
    it.mat = 0;
    while (id >= a.m[it.mat].items_end) ++it.mat;
    const Mat& m = a.m[it.mat];
    const int at = id - (it.mat ? a.m[it.mat - 1].items_end : 0), units = m.cols / kUnit, groups = m.rows / kUnit;
    it.slice = at / groups;
    it.group = at - it.slice * groups;
    const int u0 = it.slice * units / m.slices, u1 = (it.slice + 1) * units / m.slices;
    it.row0 = u0 * 8;
    it.stages = (u1 - u0) * (8 / kStep);
    return it;
}

// Stage `stage` of an item into the ring; in an MLP the stages of up follow those of gate.
template <int kStep>
__device__ __forceinline__ void copy_weights(const WindowArgs& a, const Item& it, int stage, uint8_t* place, int tid) {
    const int second = stage >= it.stages, row = it.row0 + (stage - (second ? it.stages : 0)) * kStep;
    const Mat& m = a.m[it.mat + second];
    with_bits(m.bits, [&](auto k) {
        constexpr int K = decltype(k)::value, kRow = 16 * K;                      // 16-byte pieces of the group's eight tiles of a tile row
        const size_t across = static_cast<size_t>(m.rows >> 4) * (32 * K);        // bytes of a whole tile row
        const uint8_t* const from = m.w + static_cast<size_t>(row) * across + static_cast<size_t>(it.group * 8) * (32 * K);
#pragma unroll
        for (int i = tid; i < kStep * kRow; i += kThreads) {
            const int r = i / kRow;
            cp16(place + i * 16, from + static_cast<size_t>(r) * across + static_cast<size_t>(i - r * kRow) * 16);
        }
    });
}
template <int TG, int kStep, bool BYTES>
__device__ __forceinline__ void copy_operands(const WindowArgs& a, const Item& it, int stage, uint8_t* place, int tid) {
    static_assert(!BYTES || kStep == 8);
    constexpr int kEight = BYTES ? kWindowGroup / 16 : kStep * 16;                     // 16-byte pieces of eight tokens: their codes and pairs; 32 records a tile row
    constexpr int kUnits = BYTES ? 8 : 1;                     // tile rows from one piece of the operand to the next
    constexpr size_t kApart = BYTES ? kWindowApart : 32 * kExl3Record;
    const int second = stage >= it.stages, row = it.row0 + (stage - (second ? it.stages : 0)) * kStep;
    const Mat& m = a.m[it.mat + second];
#pragma unroll
    for (int i = tid; i < TG * kEight; i += kThreads)         // eight tokens after eight
        cp16(place + a.weights + i * 16, m.x + static_cast<size_t>(i / kEight * (m.cols / (16 * kUnits)) + row / kUnits) * kApart + static_cast<size_t>(i % kEight) * 16);
}

template <int TG, int kRing, int kStep, bool BYTES>
__global__ void __launch_bounds__(kThreads, kBlocks) window_kernel(const __grid_constant__ WindowArgs a) {
    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ uint32_t s_last;
    __shared__ int s_next[2];                                 // the claimed item; two places, a slow warp may still read the one before
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, blocks = static_cast<int>(gridDim.x);
    const int column = 2 * (lane & 3);                        // the lane holds the tokens column and column + 1 of every eight

    const bool mlp = a.next.operand != nullptr;
    const int sides = mlp && a.mats == 2 ? 2 : 1;             // matrices of an item

    // The copies run ahead of the products by the ring's length, less than an item: `item`, `id` and `stage` are theirs.
    int id = static_cast<int>(blockIdx.x), stage = 0, turn = 0;
    Item item = item_of<kStep>(a, id);
    uint32_t claimed = 0u;
    bool published = false;
    const auto claim = [&] {                                  // the item after this one, while there is time
        published = false;
        turn ^= 1;
        if (tid == 0) claimed = atomicAdd(a.counter, 1u);
    };
    const auto publish = [&] {                                // ahead of a barrier. Every block's last claim fails, the launch's last one closes the counter
        if (published) return;
        published = true;
        if (tid != 0) return;
        s_next[turn] = static_cast<int>(claimed) + blocks;
        if (claimed == static_cast<uint32_t>(a.items - 1)) *a.counter = 0u;
    };
    claim();
#pragma unroll
    for (int s = 0; s < kRing - 1; ++s) copy_weights<kStep>(a, item, s, smem + s * a.place, tid);
    if (!a.ready) pdl_wait();
    pdl_next();
#pragma unroll
    for (int s = 0; s < kRing - 1; ++s) {
        copy_operands<TG, kStep, BYTES>(a, item, s, smem + s * a.place, tid);
        cp_commit();
    }
    stage = kRing - 1;

    int fill = kRing - 1, use = 0;                            // places of the ring
    while (id < a.items) {
        const Item it = item;                                 // the item to compute
        const Mat& m = a.m[it.mat];
        if (tid < 6) {                                        // the scales of the group's end, for the block that ends it: two lines each
            const uint16_t* const q = tid < 2 ? m.sv : tid < 4 ? a.next.su : sides == 2 ? a.m[1].sv : nullptr;
            if (q) call_l1(q + it.group * kUnit + 64 * (tid & 1));
        }
        const bool cut = m.slices > 1 || sides == 2;          // the sums go through the L2 cache
        const size_t kept = static_cast<size_t>(m.slices * TG * 256);                      // float4 of a group's partial sums, a matrix: [slice][TG][8 warps][32 lanes]
        float4* const parts = a.part + m.part_at + static_cast<size_t>(it.group * sides) * kept;
        const auto part = [&](int side, int slice, int t) { return parts + side * kept + ((slice * TG + t) * 8 + warp) * 32 + lane; };
        float acc[TG][4];
#pragma unroll
        for (int t = 0; t < TG; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
#pragma unroll 1
        for (int side = 0; side < sides; ++side) {
            const int bits = a.m[it.mat + side].bits;
            for (int st = 0; st < it.stages; ++st) {
                publish();
                cp_wait<kRing - 2>();
                __syncthreads();
                if (stage == item.stages * sides) {
                    id = s_next[turn];
                    stage = 0;
                    if (id < a.items) {
                        item = item_of<kStep>(a, id);
                        claim();
                    }
                }
                if (id < a.items) {                           // the place of the stage before is free
                    copy_weights<kStep>(a, item, stage, smem + fill * a.place, tid);
                    copy_operands<TG, kStep, BYTES>(a, item, stage, smem + fill * a.place, tid);
                    ++stage;
                }
                cp_commit();
                fill = fill + 1 == kRing ? 0 : fill + 1;
                const uint8_t* const place = smem + use * a.place;
                use = use + 1 == kRing ? 0 : use + 1;
                const uint2* const x = reinterpret_cast<const uint2*>(place + a.weights) + lane;
                if constexpr (BYTES) with_bits(bits, [&](auto k) {
                    constexpr int K = decltype(k)::value;
                    const LaneAt<K> at(here(lane));
                    const uint32_t* const tiles = reinterpret_cast<const uint32_t*>(place) + warp * Tile<K>::kWords;
                    int d[TG][4];
#pragma unroll
                    for (int t = 0; t < TG; ++t) d[t][0] = d[t][1] = d[t][2] = d[t][3] = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint32_t w[4];
                        decode_bytes<K>(tiles + 2 * j * 8 * Tile<K>::kWords, tiles + (2 * j + 1) * 8 * Tile<K>::kWords, at, w);
#pragma unroll
                        for (int t = 0; t < TG; ++t) {
                            const uint2 b = x[t * (kWindowGroup / 8) + j * 32];
                            mma_int8(d[t], w, b.x, b.y);
                        }
                    }
#pragma unroll
                    for (int t = 0; t < TG; ++t) {            // whole numbers up to here; a token's scale for these 128 inputs, and what the constant part of the weights adds
                        const float4 p = *reinterpret_cast<const float4*>(place + a.weights + t * kWindowGroup + kWindowCodes + column * 8);
#pragma unroll
                        for (int i = 0; i < 4; ++i) acc[t][i] = __fmaf_rn(static_cast<float>(d[t][i]), i & 1 ? p.z : p.x, __fadd_rn(acc[t][i], i & 1 ? p.w : p.y));
                    }
                });
                else with_bits(bits, [&](auto k) {
                    constexpr int K = decltype(k)::value;
                    const LaneAt<K> at(lane);
#pragma unroll 2
                    for (int r = 0; r < kStep; ++r) {
                        uint32_t w[4];
                        decode<K>(reinterpret_cast<const uint32_t*>(place) + (r * 8 + warp) * Tile<K>::kWords, at, w);
#pragma unroll
                        for (int t = 0; t < TG; ++t) {
                            const uint2 b = x[(t * kStep + r) * 32];
                            mma_fp16(acc[t], w, b.x, b.y);
                        }
                    }
                });
            }
            if (!cut) break;
            if (a.ready) pdl_wait();
#pragma unroll
            for (int t = 0; t < TG; ++t) {
                if (t * 8 + column < a.T) *part(side, it.slice, t) = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
                acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
            }
        }
        if (cut) {
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                uint32_t* const ticket = a.tickets + m.tickets_at + it.group;
                s_last = atomicAdd(ticket, 1u) == static_cast<uint32_t>(m.slices - 1);
                if (s_last) *ticket = 0u;
            }
            __syncthreads();
            if (!s_last) continue;
            __threadfence();
        } else {
            if (a.ready) pdl_wait();
            __syncthreads();                                  // all have read the last stage: its place is free
        }

        float* const turned = reinterpret_cast<float*>(smem + fill * a.place);
        const int first = it.group * kUnit;
        for (int t = 0; t < TG && t * 8 < a.T; ++t) {         // eight tokens after eight
            const int token = t * 8 + warp;
            float v[2][4];                                    // of the group's matrix, or of gate and up
            const auto add_up = [&](auto both) {              // the slices in their order, the loads of eight sums on their way together
                constexpr int kSides = decltype(both)::value, kTogether = 8 / kSides;
                const bool used = t * 8 + column < a.T;
                for (int s = 0; s < m.slices; s += kTogether) {
                    float4 q[kTogether][kSides];
#pragma unroll
                    for (int i = 0; i < kTogether; ++i)
#pragma unroll
                        for (int side = 0; side < kSides; ++side) q[i][side] = used && s + i < m.slices ? __ldcg(part(side, s + i, t)) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                    for (int i = 0; i < kTogether; ++i)
#pragma unroll
                        for (int side = 0; side < kSides; ++side) {
                            const float w[4] = {q[i][side].x, q[i][side].y, q[i][side].z, q[i][side].w};
#pragma unroll
                            for (int j = 0; j < 4; ++j) v[side][j] = s + i == 0 ? w[j] : s + i < m.slices ? __fadd_rn(v[side][j], w[j]) : v[side][j];
                        }
                }
            };
            if (sides == 2) add_up(std::integral_constant<int, 2>{});
            else if (cut) add_up(std::integral_constant<int, 1>{});
            else
#pragma unroll
                for (int u = 0; u < TG; ++u)
                    if (u == t) v[0][0] = acc[u][0], v[0][1] = acc[u][1], v[0][2] = acc[u][2], v[0][3] = acc[u][3];
#pragma unroll
            for (int side = 0; side < 2; ++side) {
                if (side >= sides) break;
#pragma unroll
                for (int i = 0; i < 4; ++i) turned[(column + (i & 1)) * kRowStride + warp * 16 + (lane >> 2) + 8 * (i >> 1)] = v[side][i];
                __syncthreads();
                const float4 q = *reinterpret_cast<const float4*>(turned + warp * kRowStride + 4 * lane);
                __syncthreads();                              // the place is written again
                v[side][0] = q.x;
                v[side][1] = q.y;
                v[side][2] = q.z;
                v[side][3] = q.w;
                had128(v[side], lane, 1.f / kRowsScale);
                scale_fp16(v[side], a.m[it.mat + side].sv + first + 4 * lane);
            }
            if (token >= a.T) continue;
            if (!mlp) {
                *reinterpret_cast<float4*>(m.y + static_cast<int64_t>(token) * m.stride + first + 4 * lane) = make_float4(v[0][0], v[0][1], v[0][2], v[0][3]);
                continue;
            }
            if (sides == 1) {
                const float4 q = __ldcg(reinterpret_cast<const float4*>(a.other + static_cast<int64_t>(token) * m.rows + first + 4 * lane));
                const float o[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v[1][j] = a.other_is_gate ? v[0][j] : o[j];
                    v[0][j] = a.other_is_gate ? o[j] : v[0][j];
                }
            }
            float h[4];
            silu_times(v[0], v[1], h);
            if (a.h) *reinterpret_cast<float4*>(a.h + static_cast<int64_t>(token) * a.h_stride + first + 4 * lane) = make_float4(h[0], h[1], h[2], h[3]);
            Target next = a.next;
            if (!BYTES) next.rows = RowForm::Records;         // (launch_window): nothing for the other form in these kernels
            store_operand(next, h, lane, token, first, m.rows);
        }
    }
    cp_wait<0>();
}

// ---------------------------------------------------------------------------------------------------------------- host

struct Plan { int items = 0; size_t part = 0; };              // work of a launch, float4 of its partial sums

constexpr int groups_of_eight(int T) { return T <= 32 ? (T + 7) / 8 : T <= 48 ? 6 : 8; }

inline Plan plan(WindowArgs& a) {
    const int sides = a.next.operand && a.mats == 2 ? 2 : 1;  // matrices of an item
    Plan p;
    int tickets = 0;
    for (int i = 0; i < a.mats; i += sides) {
        Mat& m = a.m[i];
        const int groups = m.rows / kUnit;
        m.slices = slices(static_cast<uint32_t>(m.rows), static_cast<uint32_t>(m.cols));
        m.items_end = p.items += groups * m.slices;
        m.tickets_at = tickets;
        tickets += groups;
        m.part_at = p.part;
        if (m.slices > 1 || sides == 2) p.part += static_cast<size_t>(groups * m.slices * sides) * (groups_of_eight(a.T) * 8 * 32);
    }
    a.items = p.items;
    return p;
}

// The ring of a launch, by the largest number of bits in it. Two blocks an SM are fastest with two short stages: what more of them hold only waits longer for the card's memory.
struct Ring { int step, stages; };
constexpr Ring ring_of(int bits, int TG, bool two_blocks, bool bytes) {
    if (!bytes) return two_blocks ? Ring{bits == 3 ? 8 : 4, 2} : Ring{step_of(bits, TG), deepest(bits, TG)};
    const int n = kBlockBytes / (bits * 2048 + TG * kWindowGroup);
    return {8, two_blocks || n < 2 ? 2 : n > 4 ? 4 : n};
}
static_assert(5 * 256 * 4 >= kLeastPlace && 2 * (3 + 8) * 256 * 8 <= 48 << 10 && 2 * (8 + 8) * 256 * 4 <= 48 << 10);

// The kernels exist for the rings and stages that some number of bits asks for.
template <int TG, int RING, int STEP, bool BYTES>
constexpr bool wanted() {
    for (int bits = 3; bits <= 8; ++bits)
        for (const bool two : {false, true})
            if (const Ring r = ring_of(bits, TG, two, BYTES); r.step == STEP && r.stages == RING) return true;
    return false;
}
template <int TG, int STEP, bool BYTES, int RING = 2>
void launch_shape(const WindowArgs& a, int ring, cudaStream_t s) {
    if (ring > RING) {
        if constexpr (RING < 4) launch_shape<TG, STEP, BYTES, RING + 1>(a, ring, s);
        return;
    }
    if constexpr (wanted<TG, RING, STEP, BYTES>()) {
        const auto kernel = window_kernel<TG, RING, STEP, BYTES>;
        const size_t smem = static_cast<size_t>(RING * a.place);
        const int resident = resident_blocks(kernel, kThreads, smem);
        launch("exl3 product", kernel, dim3(static_cast<unsigned>(a.items < resident ? a.items : resident)), kThreads, smem, s, a);
    }
}
template <int TG, bool BYTES>
void launch_bits(WindowArgs& a, int bits, cudaStream_t s) {
    static_assert(deepest(3, TG) <= 4 && deepest(8, TG) >= 2);
    const Ring r = ring_of(bits, TG, !pdl_supported(), BYTES);                         // the cards of kBlocks = 2
    a.weights = bits * 256 * r.step;
    a.place = a.weights + TG * (BYTES ? kWindowGroup : 256 * r.step);
    r.step == 8 ? launch_shape<TG, 8, BYTES>(a, r.stages, s) : launch_shape<TG, 4, BYTES>(a, r.stages, s);
}
template <int TG>
void launch_rows(WindowArgs& a, int bits, cudaStream_t s) { a.bytes ? launch_bits<TG, true>(a, bits, s) : launch_bits<TG, false>(a, bits, s); }
inline void launch_window(WindowArgs& a, size_t part_room, cudaStream_t s) {
    if (plan(a).part * sizeof(float4) > part_room) throw std::runtime_error("dense product: scratch too small");
    if (a.next.operand && a.next.rows == RowForm::Bytes && !a.bytes) throw std::invalid_argument("dense product: an MLP of two forms");
    int bits = 3;
    for (int i = 0; i < a.mats; ++i) bits = std::max(bits, a.m[i].bits);
    switch (groups_of_eight(a.T)) {
        case 1: return launch_rows<1>(a, bits, s);
        case 2: return launch_rows<2>(a, bits, s);
        case 3: return launch_rows<3>(a, bits, s);
        case 4: return launch_rows<4>(a, bits, s);
        case 6: return launch_rows<6>(a, bits, s);
        default: return launch_rows<8>(a, bits, s);
    }
}

}  // namespace bfuzed::dense::exl3
