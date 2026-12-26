// The kernels between the products of the drafter's layers and of its context (draft_kernels.hpp). A convolution reaches one row back, so it reads its rows from the card's
// memory. Wherever a sum over a row is needed a block holds the row, a thread eight of its values in registers. What no kernel writes (norms, convolution weights) is loaded before
// the wait. The attention is the window attention's Tensor Core step (attn_device.cuh) with the rows of the block as the rows of a fragment, sixteen at most: a warp takes one head.
#include "models/muse/kernels/attn_device.cuh"
#include "models/muse/kernels/draft_kernels.hpp"

#include "dense/launch.cuh"
#include "dense/operand.cuh"

namespace bfuzed::muse {
namespace {
using dense::early;
using dense::pdl_next;
using dense::pdl_wait;
using dense::store_operand;
using dense::Target;

// ---- a row in a block: warp w holds the columns 256 w .. 256 w + 255, lane l the values 4 l + {0..3} of each of its two groups of 128
constexpr int kRowWarps = kWidth / 256, kRowThreads = kRowWarps * 32;

__device__ __forceinline__ void load4(float (&v)[4], const float* p) {
    const float4 q = *reinterpret_cast<const float4*>(p);
    v[0] = q.x, v[1] = q.y, v[2] = q.z, v[3] = q.w;
}
__device__ __forceinline__ void store4(float* p, const float (&v)[4]) { *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]); }
__device__ __forceinline__ float4 early4(const float* p) { return early(reinterpret_cast<const float4*>(p)); }
__device__ __forceinline__ const DraftSeat& seat_of(const DraftSeats& who, int i) { return who.seat[who.of[i]]; }     // after the wait

// xn = rms(x) w of the block's row, kept as a row (xn not null) and as the input of n products
__device__ __forceinline__ void norm_row(const float (&x)[2][4], const float4 (&w)[2], float* part, int first, int lane, int row, float* xn, const Target* t, int n) {
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = __fmaf_rn(x[i >> 2][i & 3], x[i >> 2][i & 3], ss);
#pragma unroll
    for (int o = 16; o; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xFFFFFFFFu, ss, o));
    if (lane == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    ss = part[0];
#pragma unroll
    for (int i = 1; i < kRowWarps; ++i) ss = __fadd_rn(ss, part[i]);
    const float f = 1.f / sqrtf(__fmaf_rn(ss, 1.f / kWidth, kEps));
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const float v[4] = {x[g][0] * f * w[g].x, x[g][1] * f * w[g].y, x[g][2] * f * w[g].z, x[g][3] * f * w[g].w};
        if (xn) store4(xn + row * kWidth + first + 128 * g + 4 * lane, v);
        for (int i = 0; i < n; ++i) store_operand(t[i], v, lane, row, first + 128 * g, kWidth);
    }
}

__global__ void __launch_bounds__(kRowThreads, 1) begin_kernel(const __grid_constant__ DraftBegin a) {
    __shared__ float part[kRowWarps];
    const int lane = threadIdx.x & 31, first = 256 * (threadIdx.x >> 5), row = blockIdx.x;
    const bool anchor = row % a.who.block == 0;
    float4 w[2];
    uint2 e[2] = {};
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        w[g] = early4(a.w + first + 128 * g + 4 * lane);
        if (!anchor) e[g] = early(reinterpret_cast<const uint2*>(a.mask_row + first + 128 * g) + lane);
    }
    pdl_next();
    pdl_wait();
    if (anchor) {
        const size_t token = static_cast<size_t>(*seat_of(a.who, row / a.who.block).anchor);
#pragma unroll
        for (int g = 0; g < 2; ++g) e[g] = reinterpret_cast<const uint2*>(a.table + token * kWidth + first + 128 * g)[lane];
    }
    float x[2][4];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        x[g][0] = __uint_as_float(e[g].x << 16), x[g][1] = __uint_as_float(e[g].x & 0xFFFF0000u);
        x[g][2] = __uint_as_float(e[g].y << 16), x[g][3] = __uint_as_float(e[g].y & 0xFFFF0000u);
        store4(a.x + row * kWidth + first + 128 * g + 4 * lane, x[g]);
    }
    norm_row(x, w, part, first, lane, row, a.xn, &a.conv, 1);
}

// The convolution of row `row` at four neighbouring columns: they share their group's computed weight. b0, b1: the base weights for the row itself and for the row before it, which the
// `first` one of a block has not.
__device__ __forceinline__ void conv4(float (&h)[4], const float* rows, const float* dyn, const float4& b0, const float4& b1, int row, bool first, int col) {
    const float d0 = dyn[col / kConvGroup], d1 = dyn[kConvGroups + col / kConvGroup];
    float y[4], z[4] = {};
    load4(y, rows + row * kWidth + col);
    if (!first) load4(z, rows + (row - 1) * kWidth + col);
    h[0] = (b0.x + d0) * y[0] + (b1.x + d1) * z[0];
    h[1] = (b0.y + d0) * y[1] + (b1.y + d1) * z[1];
    h[2] = (b0.z + d0) * y[2] + (b1.z + d1) * z[2];
    h[3] = (b0.w + d0) * y[3] + (b1.w + d1) * z[3];
}

__global__ void __launch_bounds__(128) conv_kernel(const __grid_constant__ DraftConv a) {
    const int lane = threadIdx.x & 31, first = 128 * (4 * blockIdx.x + (threadIdx.x >> 5)), row = blockIdx.y, col = first + 4 * lane;
    const float4 b0 = early4(a.base + col), b1 = early4(a.base + kWidth + col);
    pdl_next();
    pdl_wait();
    float h[4];
    conv4(h, a.xn, a.dyn + row * kConvDim, b0, b1, row, row % a.block == 0, col);
    for (int i = 0; i < a.n; ++i) store_operand(a.t[i], h, lane, row, first, kWidth);
}

__global__ void __launch_bounds__(kRowThreads, 1) finish_kernel(const __grid_constant__ DraftFinish a) {
    __shared__ float part[kRowWarps];
    const int lane = threadIdx.x & 31, first = 256 * (threadIdx.x >> 5), row = blockIdx.x;
    float4 w[2], b0[2], b1[2];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int col = first + 128 * g + 4 * lane;
        w[g] = early4(a.w + col), b0[g] = early4(a.base + col), b1[g] = early4(a.base + kWidth + col);
    }
    pdl_next();
    pdl_wait();
    float x[2][4];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int col = first + 128 * g + 4 * lane;
        float h[4];
        conv4(h, a.y, a.dyn + row * kConvDim + 2 * kConvGroups, b0[g], b1[g], row, row % a.block == 0, col);
        load4(x[g], a.x + row * kWidth + col);
#pragma unroll
        for (int j = 0; j < 4; ++j) x[g][j] += h[j];
        store4(a.x + row * kWidth + col, x[g]);
    }
    const int t = row % a.block - a.row0;
    if (t >= 0) norm_row(x, w, part, first, lane, row / a.block * (a.block - a.row0) + t, a.xn, a.t, a.n);
}

// ---- heads: a warp holds one head of one row, lane l the dims 4 l .. 4 l + 3, so dim i and its rotary partner i + 64 lie in lanes l and l + 16
__device__ __forceinline__ void norm_head(float (&x)[4], const float4& w) {
    float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
#pragma unroll
    for (int o = 16; o; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xFFFFFFFFu, ss, o));
    const float f = 1.f / sqrtf(__fmaf_rn(ss, 1.f / kHeadDim, kEps));
    x[0] *= f * w.x, x[1] *= f * w.y, x[2] *= f * w.z, x[3] *= f * w.w;
}
__device__ __forceinline__ void rotate_head(float (&x)[4], const RopeTables& rope, int pos, int lane) {
    const size_t pair = static_cast<size_t>((lane & 15) * 4);
    const float2* const lo = reinterpret_cast<const float2*>(rope.lo) + static_cast<size_t>(pos & 255) * (kHeadDim / 2) + pair;
    const float2* const hi = reinterpret_cast<const float2*>(rope.hi) + static_cast<size_t>(pos >> 8) * (kHeadDim / 2) + pair;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 p = hi[i], q = lo[i];
        const float c = p.x * q.x - p.y * q.y, s = p.y * q.x + p.x * q.y, other = __shfl_xor_sync(0xFFFFFFFFu, x[i], 16);
        x[i] = lane < 16 ? x[i] * c - other * s : x[i] * c + other * s;
    }
}
// the 128 values of a kv head at a position, kind 0 the keys, 1 the values
__device__ __forceinline__ uint8_t* ring_at(uint8_t* ring, int layer, int kind, int head, int pos) {
    return ring + static_cast<size_t>(pos % kRingCells) * kDraftCell + static_cast<size_t>(((layer * 2 + kind) * kDraftKvHeads + head) * kHeadDim * 2);
}
__device__ __forceinline__ void store_ring(uint8_t* at, int lane, const float (&x)[4]) { reinterpret_cast<uint2*>(at)[lane] = make_uint2(halves(x[0], x[1]), halves(x[2], x[3])); }

constexpr size_t kQWords = static_cast<size_t>(kBlock) * kQDim / 2;                    // of a block's fragments, however short it is
__global__ void __launch_bounds__(128) prep_kernel(const __grid_constant__ DraftPrep a) {
    const int lane = threadIdx.x & 31, item = 4 * blockIdx.x + (threadIdx.x >> 5), row = blockIdx.y;             // the heads of q, then of k, then of v
    const int kind = item < kHeads ? 0 : item < kHeads + kDraftKvHeads ? 1 : 2, head = kind ? (item - kHeads) % kDraftKvHeads : item;
    float4 w = {};
    if (kind < 2) w = early4((kind ? a.k_norm : a.q_norm) + 4 * lane);
    pdl_next();
    pdl_wait();
    const int t = row % a.who.block;
    const DraftSeat& seat = seat_of(a.who, row / a.who.block);
    const int pos = *seat.pos + t;
    if (t == a.who.block - 1 && blockIdx.x == 0 && threadIdx.x == 0) seat.context->high = max(seat.context->high, pos + 1);
    float x[4];
    load4(x, (kind == 0 ? a.q + row * kQDim : (kind == 1 ? a.k : a.v) + row * kDraftKvDim) + head * kHeadDim + 4 * lane);
    if (kind < 2) {
        norm_head(x, w);
        rotate_head(x, a.rope, pos, lane);
    }
    if (kind) {
        store_ring(ring_at(seat.ring, a.layer, kind - 1, head, pos), lane, x);
        return;
    }
    // the fragment of head `head` and dims 16 k ..: lane 4 (row % 8) + c / 2 of eight holds dims c, c + 1 (c < 8) of the rows row % 8 and + 8, then the same dims + 8
    const int k = lane >> 2, c0 = 4 * (lane & 3);
    uint32_t* const q_out = a.q_out + static_cast<size_t>(row / a.who.block) * kQWords;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c = c0 + 2 * j;
        q_out[((head * 8 + k) * 32 + (t & 7) * 4 + ((c & 7) >> 1)) * 4 + (t >> 3) + 2 * (c >> 3)] = halves(x[2 * j] * 0.08838834764831845f, x[2 * j + 1] * 0.08838834764831845f);
    }
}

// ---- the attention: a block takes one chunk of positions for the four query heads of one kv head, a warp one of them for all rows; then the chunks are added up
constexpr int kChunkTiles = 8, kChunkLen = kChunkTiles * kTileKeys;                    // a chunk's keys, on a fixed grid of positions
constexpr int kAttendChunks = (kWindow - 1 + kBlock - 1 + kChunkLen - 1) / kChunkLen + 1;                         // the most that a block touches
constexpr int kHeadsPerKv = kHeads / kDraftKvHeads;
constexpr int kPadded = kHeadDim + 8;                         // a key's row in shared memory: eight rows lie in eight banks
constexpr size_t kAttendShared = static_cast<size_t>(kChunkTiles) * 2 * kTileKeys * kPadded * sizeof(uint16_t);
constexpr size_t kRowParts = static_cast<size_t>(kHeads) * kAttendChunks;              // the scratch: [row of the pass][head][chunk][128], then [row][head][chunk] (top, sum)

struct Keys { int lo, hi; };                                  // positions the first row of a block of `rows` sees
__device__ __forceinline__ Keys keys_of(const DraftContext* context, int pos, int rows) {
    const DraftContext c = *context;
    int lo = max(0, pos - kWindow + 1);
    lo = max(lo, c.end < pos ? pos : c.from);                 // rows are missing before the anchor: the block sees itself only
    lo = max(lo, c.high - kRingCells);
    return {min(lo, pos), pos + rows - 1};
}
__device__ __forceinline__ void copy16(void* dst, const void* src, bool ok) {          // zeros when not ok
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(shared_u32(dst)), "l"(src), "r"(ok ? 16 : 0));
}

__global__ void __launch_bounds__(kHeadsPerKv * 32) attend_kernel(const __grid_constant__ DraftAttend a) {
    extern __shared__ __align__(16) uint16_t sm[];            // [tile][keys, then values][16][kPadded]
    pdl_wait();
    pdl_next();
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3, kv = blockIdx.y, head = kv * kHeadsPerKv + (tid >> 5);
    const DraftSeat& seat = seat_of(a.who, blockIdx.z);
    const int pos = *seat.pos;
    const Keys seen = keys_of(seat.context, pos, a.who.block);
    const int chunk = blockIdx.x, key0 = (seen.lo / kChunkLen + chunk) * kChunkLen;
    if (key0 > seen.hi) return;
#pragma unroll
    for (int i = tid; i < kChunkTiles * 2 * kTileKeys * 16; i += kHeadsPerKv * 32) {
        const int piece = i & 15, j = (i >> 4) & 15, value = (i >> 8) & 1, tile = i >> 9, key = key0 + tile * kTileKeys + j;
        copy16(sm + ((tile * 2 + value) * kTileKeys + j) * kPadded + piece * 8, ring_at(seat.ring, a.layer, value, kv, key) + piece * 16, key >= seen.lo && key <= seen.hi);
    }
    unsigned q[kHeadDim / 16][4];
#pragma unroll
    for (int k = 0; k < kHeadDim / 16; ++k) {
        const uint4 v = reinterpret_cast<const uint4*>(a.q + blockIdx.z * kQWords)[(head * 8 + k) * 32 + lane];
        q[k][0] = v.x, q[k][1] = v.y, q[k][2] = v.z, q[k][3] = v.w;
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    __syncthreads();
    Softmax sum;
    sum.init();
    const int first[2] = {max(seen.lo, pos + g - kWindow + 1), max(seen.lo, pos + g + 8 - kWindow + 1)};             // of the rows g and g + 8
    for (int tile = 0; tile < kChunkTiles; ++tile) {
        const int k0 = key0 + tile * kTileKeys;
        if (k0 + kTileKeys <= seen.lo || k0 > seen.hi) continue;
        const uint16_t* const keys = sm + tile * 2 * kTileKeys * kPadded;
        const uint16_t* const values = keys + kTileKeys * kPadded;
        float score[2][4] = {};
#pragma unroll
        for (int k = 0; k < kHeadDim / 16; ++k) {
            unsigned b[4];
            ldmatrix(b, keys + ((lane & 7) + (lane >> 4) * 8) * kPadded + k * 16 + ((lane >> 3) & 1) * 8);
            mma_fp16(score[0], q[k], b[0], b[1]);
            mma_fp16(score[1], q[k], b[2], b[3]);
        }
        unsigned p[1][4];
        sum.tile<2>(score, t, [&](int e, int j) { return k0 + j >= first[e] && k0 + j <= seen.hi; }, p);
#pragma unroll
        for (int d = 0; d < kHeadDim / 8; d += 2) {
            unsigned b[4];
            ldmatrix_t(b, values + ((lane & 7) + ((lane >> 3) & 1) * 8) * kPadded + d * 8 + (lane >> 4) * 8);
            mma_fp16(sum.o[d], p[0], b[0], b[1]);
            mma_fp16(sum.o[d + 1], p[0], b[2], b[3]);
        }
    }
    float* const part = static_cast<float*>(a.scratch);
    float2* const tops = reinterpret_cast<float2*>(part + gridDim.z * a.who.block * kRowParts * kHeadDim);
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float l = quad_sum(sum.l[e]);
        if (g + 8 * e >= a.who.block) continue;               // a shorter block has fewer rows than the fragment
        const size_t at = (static_cast<size_t>(blockIdx.z * a.who.block + g + 8 * e) * kHeads + head) * kAttendChunks + chunk;
        if (t == 0) tops[at] = make_float2(sum.m[e], l);
#pragma unroll
        for (int d = 0; d < kHeadDim / 8; ++d) *reinterpret_cast<float2*>(part + at * kHeadDim + d * 8 + 2 * t) = make_float2(sum.o[d][2 * e], sum.o[d][2 * e + 1]);
    }
}

__global__ void __launch_bounds__(128) attend_merge_kernel(const __grid_constant__ DraftAttend a) {
    pdl_next();
    pdl_wait();
    const int lane = threadIdx.x & 31, item = 4 * blockIdx.x + (threadIdx.x >> 5);    // of a block: [row][head]
    const DraftSeat& seat = seat_of(a.who, blockIdx.y);
    const Keys seen = keys_of(seat.context, *seat.pos, a.who.block);
    const int chunks = seen.hi / kChunkLen - seen.lo / kChunkLen + 1;
    const float* const part = static_cast<const float*>(a.scratch);
    const float2* const tops = reinterpret_cast<const float2*>(part + gridDim.y * a.who.block * kRowParts * kHeadDim);
    const size_t at = static_cast<size_t>(blockIdx.y * a.who.block * kHeads + item) * kAttendChunks;
    float4 v[kAttendChunks];
#pragma unroll
    for (int c = 0; c < kAttendChunks; ++c) v[c] = c < chunks ? reinterpret_cast<const float4*>(part + (at + c) * kHeadDim)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
    const float2 mine = lane < chunks ? tops[at + lane] : make_float2(kNoKey, 0.f);    // chunk `lane`
    float top = mine.x;
#pragma unroll
    for (int o = 16; o; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, o));
    const float weight = lane < chunks ? exp2_fast(mine.x - top) : 0.f;
    float all = mine.y * weight;
#pragma unroll
    for (int o = 16; o; o >>= 1) all = __fadd_rn(all, __shfl_xor_sync(0xFFFFFFFFu, all, o));
    float x[4] = {};
#pragma unroll
    for (int c = 0; c < kAttendChunks; ++c) {
        const float f = __shfl_sync(0xFFFFFFFFu, weight, c);
        x[0] = __fmaf_rn(v[c].x, f, x[0]);
        x[1] = __fmaf_rn(v[c].y, f, x[1]);
        x[2] = __fmaf_rn(v[c].z, f, x[2]);
        x[3] = __fmaf_rn(v[c].w, f, x[3]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) x[j] /= all;
    store_operand(a.out, x, lane, blockIdx.y * a.who.block + item / kHeads, (item % kHeads) * kHeadDim, kQDim);
}

// ---- the context
struct ContextNorm {
    const float *c, *w;
    Target t[kContextTargets];
};
__global__ void __launch_bounds__(kRowThreads, 1) context_norm_kernel(const __grid_constant__ ContextNorm a) {
    __shared__ float part[kRowWarps];
    const int lane = threadIdx.x & 31, first = 256 * (threadIdx.x >> 5), row = blockIdx.x;
    const float4 w[2] = {early4(a.w + first + 4 * lane), early4(a.w + first + 128 + 4 * lane)};
    pdl_next();
    pdl_wait();
    float x[2][4];
    load4(x[0], a.c + row * kWidth + first + 4 * lane);
    load4(x[1], a.c + row * kWidth + first + 128 + 4 * lane);
    norm_row(x, w, part, first, lane, row, nullptr, a.t, kContextTargets);
}

__global__ void __launch_bounds__(128) context_store_kernel(const __grid_constant__ DraftStore a, int rows) {
    const int lane = threadIdx.x & 31, item = 4 * blockIdx.x + (threadIdx.x >> 5), row = blockIdx.y;              // [layer][k, then v][head]
    const int layer = item / (2 * kDraftKvHeads), head = item % kDraftKvHeads;
    const bool key = item % (2 * kDraftKvHeads) < kDraftKvHeads;
    float4 w = {};
    if (key) w = early4(a.k_norm[layer] + 4 * lane);
    pdl_next();
    pdl_wait();
    const int slot = a.who.of[row];
    if (slot < 0) return;
    const DraftSeat& seat = a.who.seat[slot];
    const int pos = a.pos[row];
    float x[4];
    load4(x, (key ? a.k : a.v)[layer] + row * kDraftKvDim + head * kHeadDim + 4 * lane);
    if (key) {
        norm_head(x, w);
        rotate_head(x, a.rope, pos, lane);
    }
    store_ring(ring_at(seat.ring, layer, !key, head, pos), lane, x);
    if (blockIdx.x == 0 && threadIdx.x == 0 && (row == 0 || a.who.of[row - 1] != slot)) {                            // its conversation's first row
        int n = 1;
        while (row + n < rows && a.who.of[row + n] == slot) ++n;
        DraftContext c = *seat.context;
        const bool fresh = pos > c.end || pos < c.from || pos == 0;                    // rows after a gap, before the first one or from the start on: nothing older belongs to them
        if (fresh) c.from = pos;
        c.end = pos + n;
        c.high = fresh ? c.end : max(c.high, c.end);
        *seat.context = c;
    }
}

}  // namespace

void draft_begin(const DraftBegin& a, int blocks, cudaStream_t s) { dense::launch("draft begin", begin_kernel, dim3(blocks * a.who.block), kRowThreads, 0, s, a); }
void draft_conv(const DraftConv& a, int blocks, cudaStream_t s) { dense::launch("draft convolution", conv_kernel, dim3(kWidth / 512, blocks * a.block), 128, 0, s, a); }
void draft_finish(const DraftFinish& a, int blocks, cudaStream_t s) { dense::launch("draft residual", finish_kernel, dim3(blocks * a.block), kRowThreads, 0, s, a); }

size_t draft_q_bytes(int blocks) { return static_cast<size_t>(blocks) * kQWords * sizeof(uint32_t); }
void draft_prep(const DraftPrep& a, int blocks, cudaStream_t s) { dense::launch("draft heads", prep_kernel, dim3((kHeads + 2 * kDraftKvHeads) / 4, blocks * a.who.block), 128, 0, s, a); }

size_t draft_attend_bytes(int rows) { return static_cast<size_t>(rows) * kRowParts * (kHeadDim * sizeof(float) + sizeof(float2)); }
void draft_attend(const DraftAttend& a, int blocks, cudaStream_t s) {
    dense::resident_blocks(attend_kernel, kHeadsPerKv * 32, kAttendShared);           // lets the kernel have its shared memory on this card
    dense::launch("draft attention", attend_kernel, dim3(kAttendChunks, kDraftKvHeads, blocks), kHeadsPerKv * 32, kAttendShared, s, a);
    dense::launch("draft attention", attend_merge_kernel, dim3(a.who.block * kHeads / 4, blocks), 128, 0, s, a);
}

void draft_context_norm(const float* c, const float* w, const Target (&t)[kContextTargets], int rows, cudaStream_t s) {
    ContextNorm a{c, w, {}};
    for (int i = 0; i < kContextTargets; ++i) a.t[i] = t[i];
    dense::launch("draft context", context_norm_kernel, dim3(rows), kRowThreads, 0, s, a);
}
void draft_context_store(const DraftStore& a, int rows, cudaStream_t s) {
    dense::launch("draft context", context_store_kernel, dim3(kDraftLayers * 2 * kDraftKvHeads / 4, rows), 128, 0, s, a, rows);
}

}  // namespace bfuzed::muse
