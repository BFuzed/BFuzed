#pragma once
// What the attention kernels of Muse Glimmer share: the launch chain, the cells of a cache, the split of a row's keys into chunks, the FP16 Tensor Core fragments.
// The fragment use (the scores' accumulators become the probabilities' A fragments, keys and values come through ldmatrix) follows FlashAttention-2 as llama.cpp lays it
// out (MIT, THIRD_PARTY_LICENSES.md).
#include "models/muse/attention.hpp"
#include "window/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

namespace bfuzed::muse {
// ---- the chain: a kernel may start while the one ahead of it still runs and reads what that one wrote only after wait_ahead(). Every block waits before it ends, so a kernel
// has ended only when every kernel before it has.
__device__ __forceinline__ void wait_ahead() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void let_next_start() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
template <class... P, class... A>
inline void launch(void (*kernel)(P...), dim3 grid, unsigned threads, size_t smem, cudaStream_t s, const A&... args) {
    cudaLaunchAttribute chained;
    chained.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    chained.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = s;
    cfg.attrs = &chained;
    cfg.numAttrs = pdl_supported() ? 1 : 0;
    cudaLaunchKernelEx(&cfg, kernel, args...);                // an error stays the thread's CUDA error, as after a plain launch
}

// ---- a row's keys in chunks: chunk c holds the positions [c len, (c + 1) len) that the row sees. The length follows from the row's own key count alone; the chunks lie on a fixed grid of positions, so
// the rows of a window read the same cells. A chunk costs a block's start and the partial sums it leaves, a few microseconds a layer all together, which count in short contexts: there 28 of them are 168
// blocks for 24 rows (a block has eight rows and one of the two kv heads), one on each of 170 SMs. In long contexts three times as many: they fill the SMs with 16 rows too.
inline constexpr int kTileKeys = 16;                          // keys a Tensor Core step takes
inline constexpr int kChunkKeys = 96;                         // the shortest chunk; all lengths are multiples of two tiles
inline constexpr int kFewChunks = 28, kMaxChunks = 84;        // of a row with up to kFewUntil keys, and with more
inline constexpr int kFewUntil = 98304;
inline constexpr int kChunkSlots = kMaxChunks;

struct Split {
    int lo, len, first, chunks;                               // the first key, a chunk's length, the first chunk's number, their count
};
__host__ __device__ __forceinline__ Split split_of(int pos, bool global) {
    Split s;
    s.lo = global || pos < kWindow ? 0 : pos - kWindow + 1;
    const int n = pos - s.lo + 1, even = n <= kFewUntil ? (n + kFewChunks - 1) / kFewChunks : (n + kMaxChunks - 1) / kMaxChunks, two = 2 * kTileKeys;
    s.len = even <= kChunkKeys ? kChunkKeys : (even + two - 1) / two * two;
    s.first = s.lo / s.len;
    s.chunks = pos / s.len - s.first + 1;
    return s;
}
inline int most_chunks(int64_t keys) { return static_cast<int>(std::min<int64_t>(keys <= kFewUntil ? kFewChunks : kMaxChunks, (keys + kChunkKeys - 1) / kChunkKeys)); }                        // of a global layer
inline constexpr int kWindowChunks = (kWindow + kTreeWay - 2) / kChunkKeys + 2;        // the most that the rows of a run touch together in a window layer, also of a tree: its rows
static_assert(kWindowChunks <= kMaxChunks && 2 * kRunRows <= kTreeWay);                // lie within kTreeWay positions

// ---- the cache of a layer at `base`, the cells of one conversation, when kv holds offsets (KvRows)
__device__ __forceinline__ LayerKv kv_at(const LayerKv& kv, uint8_t* base) {
    LayerKv at = kv;
    at.k = base + reinterpret_cast<size_t>(kv.k);
    at.v = base + reinterpret_cast<size_t>(kv.v);
    return at;
}

// 16 bytes into shared memory while the thread goes on; zeros when not ok, then nothing is read
__device__ __forceinline__ void copy16(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))), "l"(src), "r"(ok ? 16 : 0));
}

// ---- a tree of drafts: the position whose cell holds the key at position `key` for the row with this record
__device__ __forceinline__ int cell_position(const RowWay& w, int key) { return key < w.pos0 ? key : w.pos0 + w.cell[min(key - w.pos0, kTreeWay - 1)]; }

// ---- Tensor Core
__device__ __forceinline__ unsigned shared_u32(const void* p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void ldmatrix(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(shared_u32(p)));
}
__device__ __forceinline__ void ldmatrix_t(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(shared_u32(p)));
}
// c[16 x 8] += a[16 x 16] b[16 x 8], FP16 inputs, FP32 sums
__device__ __forceinline__ void mma_fp16(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// a[16 x 16] b[16 x 8], FP16, every sum of 16 products rounded once to FP16; c: rows g and g + 8, two columns each. `on`: added to c in FP16
__device__ __forceinline__ void mma_fp16_once(unsigned (&c)[2], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%8};\n"
                 : "=r"(c[0]), "=r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0u));
}
__device__ __forceinline__ void mma_fp16_on(unsigned (&c)[2], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float2 floats(unsigned two) { return __half22float2(*reinterpret_cast<const __half2*>(&two)); }        // of two FP16 numbers in a register, and back
__device__ __forceinline__ unsigned halves(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ float exp2_fast(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
}
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }

inline constexpr float kLog2e = 1.4426950408889634f;
inline constexpr float kNoKey = -1e30f;                       // the score of a key the row does not see: no real score comes near it

// The online softmax of two query rows (e = 0, 1: rows g and g + 8 of the warp's 16) over tiles of 8 * NK keys, in base 2: m the largest score so far, l the sum of the
// exponentials against it, o the values' sums (fragments of 16 rows x 128 dims). s: a tile's scores, seen(e, key in the tile) the mask. Returns the tile's probabilities
// against the new m as FP16 A fragments [NK / 2].
struct Softmax {
    float m[2], l[2];
    float o[kHeadDim / 8][4];
    __device__ __forceinline__ void init() {
        m[0] = m[1] = kNoKey;
        l[0] = l[1] = 0.f;
#pragma unroll
        for (int d = 0; d < kHeadDim / 8; ++d) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.f;
    }
    template <int NK, class Seen>
    __device__ __forceinline__ void tile(const float (&s)[NK][4], int t, const Seen& seen, unsigned (&pa)[NK / 2][4]) {
        float p[2][NK][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float top = kNoKey;
#pragma unroll
            for (int n = 0; n < NK; ++n)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    p[e][n][c] = seen(e, n * 8 + 2 * t + c) ? __fmul_rn(s[n][2 * e + c], kLog2e) : kNoKey;
                    top = fmaxf(top, p[e][n][c]);
                }
            top = fmaxf(m[e], quad_max(top));
            const float keep = exp2_fast(__fsub_rn(m[e], top));
            float sum = 0.f;
#pragma unroll
            for (int n = 0; n < NK; ++n)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    p[e][n][c] = p[e][n][c] == kNoKey ? 0.f : exp2_fast(__fsub_rn(p[e][n][c], top));
                    sum = __fadd_rn(sum, p[e][n][c]);
                }
            l[e] = __fmaf_rn(l[e], keep, sum);
            m[e] = top;
#pragma unroll
            for (int d = 0; d < kHeadDim / 8; ++d) {
                o[d][2 * e] = __fmul_rn(o[d][2 * e], keep);
                o[d][2 * e + 1] = __fmul_rn(o[d][2 * e + 1], keep);
            }
        }
#pragma unroll
        for (int b = 0; b < NK / 2; ++b)
#pragma unroll
            for (int r = 0; r < 4; ++r) pa[b][r] = halves(p[r & 1][2 * b + (r >> 1)][0], p[r & 1][2 * b + (r >> 1)][1]);
    }
};

}  // namespace bfuzed::muse
