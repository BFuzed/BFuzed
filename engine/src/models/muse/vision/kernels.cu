// See kernels.hpp. The flash attention over a table of spans, the reading of the position table, the merge.
#include "models/muse/vision/kernels.hpp"

#include "dense/planes_tile.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace bfuzed::muse::tower {
namespace {
constexpr int kThreads = 128;
constexpr float kNormEps = 1e-5f;

unsigned blocks(size_t n, unsigned b) { return static_cast<unsigned>((n + b - 1) / b); }

__device__ __forceinline__ float bf(uint16_t v) { return __uint_as_float(static_cast<uint32_t>(v) << 16); }
__device__ __forceinline__ uint16_t fp16(float v) { return __half_as_ushort(__float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f))); }
__device__ __forceinline__ uint32_t two_fp16(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void store_parts(float v, uint16_t* h, uint16_t* lo) {   // lo may be null
    v = fminf(fmaxf(v, -65504.f), 65504.f);
    const __half a = __float2half_rn(v);
    *h = __half_as_ushort(a);
    if (lo) *lo = __half_as_ushort(__float2half_rn(v - __half2float(a)));
}
__device__ __forceinline__ float gelu(float x) { return 0.5f * x * erfcf(-0.70710678118654752440f * x); }

__device__ __forceinline__ float block_sum(float v, float* sh) {                  // over kThreads threads
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < kThreads / 32; ++i) t += sh[i];
    return t;
}

constexpr int kMine = kWide / kThreads;                                           // values of a row a thread holds: columns threadIdx.x + kThreads * i

__device__ __forceinline__ void layer_norm(float (&v)[kMine], const uint16_t* w, const uint16_t* b, float* sh) {
    float sum = 0.f, sq = 0.f;
#pragma unroll
    for (int i = 0; i < kMine; ++i) sum += v[i];
    const float mean = block_sum(sum, sh) / kWide;
#pragma unroll
    for (int i = 0; i < kMine; ++i) { v[i] -= mean; sq += v[i] * v[i]; }
    const float inv = 1.f / sqrtf(block_sum(sq, sh) / kWide + kNormEps);
#pragma unroll
    for (int i = 0; i < kMine; ++i) { const int c = threadIdx.x + kThreads * i; v[i] = v[i] * inv * bf(w[c]) + bf(b[c]); }
}

// ---------------------------------------------------------------- weights

__global__ void decode_k(planes::Planes w, uint32_t rows, uint32_t cols, float scale, uint16_t* out) {
    const uint32_t lane = threadIdx.x & 31u, u = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), nc = cols / planes::kCols;
    if (u >= rows / planes::kRows * nc) return;
    planes::UnitRegs r;
    planes::load_unit<true>(w, u, w.index[u], w.index[u + 1u], lane, r);
    uint16_t* const base = out + static_cast<size_t>(u / nc) * planes::kRows * cols + (u % nc) * planes::kCols;
    planes::decode_unit<true>(w, r, lane, [&](int s, const uint32_t (&v)[4]) {
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i)
            *reinterpret_cast<uint32_t*>(base + static_cast<size_t>((lane >> 2) + 8u * (i & 1u)) * cols + 16u * s + 2u * (lane & 3u) + 8u * (i >> 1)) =
                two_fp16(__uint_as_float(v[i] << 16) * scale, __uint_as_float(v[i] & 0xFFFF0000u) * scale);
    });
}

__global__ void widen_k(const uint16_t* in, size_t count, float scale, uint16_t* out) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) out[i] = fp16(bf(in[i]) * scale);
}

// ---------------------------------------------------------------- into the tower

__global__ void patch_rows_k(const uint8_t* a, const uint8_t* b, int gw, uint16_t* rows) {
    const int r = blockIdx.x, py = r / gw, px = r % gw, w = gw * 14;
    for (int i = threadIdx.x; i < kPatchValues; i += blockDim.x) {
        const int t = i / 588, c = i % 588 / 196, y = i / 14 % 14, x = i % 14;
        const int v = (t ? b : a)[(static_cast<size_t>(py * 14 + y) * w + px * 14 + x) * 3 + c];
        rows[static_cast<size_t>(r) * kPatchValues + i] = fp16(static_cast<float>(2 * v - 255));
    }
}

// The two entries of one axis of the table around patch i of `size`, and their weights (half-pixel centers; an entry outside the table counts nothing).
__device__ __forceinline__ void taps(int i, int size, int (&t)[2], float (&w)[2]) {
    const float at = (i + 0.5f) * kTable / size - 0.5f, low = floorf(at);
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        const int e = static_cast<int>(low) + o;
        w[o] = e >= 0 && e < kTable ? fmaxf(1.f - fabsf(at - low - o), 0.f) : 0.f;
        t[o] = min(max(e, 0), kTable - 1);
    }
}

__global__ void embed_k(const float* e, const int32_t* order, const uint16_t* table, float unscale, const uint16_t* w, const uint16_t* b, float* x, int gh, int gw) {
    __shared__ float sh[kThreads / 32];
    const int i = blockIdx.x, r = order[i];
    int ty[2], tx[2];
    float wy[2], wx[2];
    taps(r / gw, gh, ty, wy);
    taps(r % gw, gw, tx, wx);
    float v[kMine];
#pragma unroll
    for (int j = 0; j < kMine; ++j) {
        const int c = threadIdx.x + kThreads * j;
        float p = 0.f;
#pragma unroll
        for (int u = 0; u < 4; ++u)
            p += __half2float(__ushort_as_half(table[static_cast<size_t>(ty[u >> 1] * kTable + tx[u & 1]) * kWide + c])) * (wy[u >> 1] * wx[u & 1]);
        v[j] = e[static_cast<size_t>(r) * kWide + c] + p * unscale;
    }
    layer_norm(v, w, b, sh);
#pragma unroll
    for (int j = 0; j < kMine; ++j) x[static_cast<size_t>(i) * kWide + threadIdx.x + kThreads * j] = v[j];
}

// ---------------------------------------------------------------- a layer's glue

template <bool ADD>
__global__ void norm_rows_k(float* x, const float* add, const uint16_t* bias, const uint16_t* w, const uint16_t* b, uint16_t* h, uint16_t* lo) {
    __shared__ float sh[kThreads / 32];
    const size_t at = static_cast<size_t>(blockIdx.x) * kWide + threadIdx.x;
    float v[kMine];
#pragma unroll
    for (int j = 0; j < kMine; ++j) {
        v[j] = x[at + kThreads * j];
        if constexpr (ADD) {
            v[j] += add[at + kThreads * j] + bf(bias[threadIdx.x + kThreads * j]);
            x[at + kThreads * j] = v[j];
        }
    }
    layer_norm(v, w, b, sh);
#pragma unroll
    for (int j = 0; j < kMine; ++j) store_parts(v[j], h + at + kThreads * j, lo ? lo + at + kThreads * j : nullptr);
}

__global__ void add_rows_k(float* x, const float* add, const uint16_t* bias) {
    const size_t at = static_cast<size_t>(blockIdx.x) * kWide;
    for (int c = threadIdx.x; c < kWide; c += blockDim.x) x[at + c] += add[at + c] + bf(bias[c]);
}

__global__ void split_qkv_k(const float* g, const uint16_t* bq, const uint16_t* bk, const uint16_t* bv, const int32_t* order, const float2* turns, int gw, int r0, int n,
                            uint16_t* qkv) {
    const size_t part = static_cast<size_t>(n) * kWide;                           // q, k, v, then what the rounding of q and of k left over
    const int t = blockIdx.x, i = r0 + t, r = order[i], row = r / gw, col = r % gw;
    const float* const y = g + static_cast<size_t>(t) * 3 * kWide;
    for (int j = threadIdx.x; j < kWide; j += blockDim.x) {                       // pairs of q, then pairs of k
        const int m = j / (kWide / 2), h = j % (kWide / 2) / kPairsV, p = j % kPairsV, c = h * kHeadV + p;
        const uint16_t* const b = m ? bk : bq;
        const float2 cs = turns[static_cast<size_t>(p < 24 ? col : row) * 24 + p % 24];
        const float lo = y[m * kWide + c] + bf(b[c]), hi = y[m * kWide + c + kPairsV] + bf(b[c + kPairsV]);
        uint16_t* const d = qkv + m * part + (static_cast<size_t>(h) * n + i) * kHeadV + p;
        store_parts(lo * cs.x - hi * cs.y, d, d + 3 * part);
        store_parts(hi * cs.x + lo * cs.y, d + kPairsV, d + 3 * part + kPairsV);
    }
    for (int c = threadIdx.x; c < kWide; c += blockDim.x)
        qkv[2 * part + (static_cast<size_t>(c / kHeadV) * n + i) * kHeadV + c % kHeadV] = fp16(y[2 * kWide + c] + bf(bv[c]));
}

__global__ void gelu_rows_k(const float* g, const uint16_t* bias, int cols, uint16_t* h, uint16_t* lo) {
    const size_t at = static_cast<size_t>(blockIdx.x) * cols;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) store_parts(gelu(g[at + c] + (bias ? bf(bias[c]) : 0.f)), h + at + c, lo ? lo + at + c : nullptr);
}

// ---------------------------------------------------------------- attention

__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// One head, one span: 64 queries (a warp has 16) over the span's keys, 64 at a time, softmax by a running maximum, sums FP32, probabilities FP16. The scores take q and k in two
// parts (the product of both second parts is under FP32's last bit): an error of a score is an error of a probability's exponent.
__global__ void __launch_bounds__(kThreads) attention_k(const uint16_t* __restrict__ qkv, const Span* __restrict__ spans, int n, uint16_t* __restrict__ out, uint16_t* __restrict__ lo) {
    constexpr int kKeys = 64, kPitch = kHeadV + 8, kSteps = kHeadV / 16, kTiles = kHeadV / 8, kPieces = kHeadV / 8;
    constexpr float kScaleLog2 = 1.4426950408889634f / 9.797958971132712f;        // log2(e) / sqrt(96): exponentials are taken in base 2
    __shared__ __align__(16) uint16_t sk[kKeys * kPitch], sl[kKeys * kPitch], sv[kKeys * kPitch];
    const Span e = spans[blockIdx.x];
    const int h = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, m = lane & 3;
    const size_t part = static_cast<size_t>(n) * kWide;
    const uint16_t* const Q = qkv + static_cast<size_t>(h) * n * kHeadV;          // of this head; keys, values and the second parts lie `part` values apart
    const uint4 none = make_uint4(0, 0, 0, 0);
    const int ra = e.q0 + warp * 16 + g, rb = ra + 8;
    uint32_t qa[kSteps][4], ql[kSteps][4];
#pragma unroll
    for (int s = 0; s < kSteps; ++s)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = i & 1 ? rb : ra;
            const uint16_t* const at = Q + static_cast<size_t>(r) * kHeadV + s * 16 + m * 2 + (i >> 1) * 8;
            qa[s][i] = r < e.q1 ? *reinterpret_cast<const uint32_t*>(at) : 0u;
            ql[s][i] = r < e.q1 ? *reinterpret_cast<const uint32_t*>(at + 3 * part) : 0u;
        }
    float o[kTiles][4];
#pragma unroll
    for (int i = 0; i < kTiles; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    for (int k0 = e.k0; k0 < e.k1; k0 += kKeys) {
        __syncthreads();
        for (int i = tid; i < kKeys * kPieces; i += kThreads) {
            const int r = i / kPieces, c = i % kPieces * 8;
            const uint16_t* const at = Q + static_cast<size_t>(k0 + r) * kHeadV + c;
            const bool in = k0 + r < e.k1;
            *reinterpret_cast<uint4*>(&sk[r * kPitch + c]) = in ? *reinterpret_cast<const uint4*>(at + part) : none;
            *reinterpret_cast<uint4*>(&sl[r * kPitch + c]) = in ? *reinterpret_cast<const uint4*>(at + 4 * part) : none;
            *reinterpret_cast<uint4*>(&sv[r * kPitch + c]) = in ? *reinterpret_cast<const uint4*>(at + 2 * part) : none;
        }
        __syncthreads();
        float s[8][4];
        float x0 = -INFINITY, x1 = -INFINITY;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            s[t][0] = s[t][1] = s[t][2] = s[t][3] = 0.f;
            const uint16_t *const kr = &sk[(t * 8 + g) * kPitch + m * 2], *const lr = &sl[(t * 8 + g) * kPitch + m * 2];
#pragma unroll
            for (int i = 0; i < kSteps; ++i) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(kr + i * 16), b1 = *reinterpret_cast<const uint32_t*>(kr + i * 16 + 8);
                mma(s[t], qa[i], b0, b1);
                mma(s[t], ql[i], b0, b1);
                mma(s[t], qa[i], *reinterpret_cast<const uint32_t*>(lr + i * 16), *reinterpret_cast<const uint32_t*>(lr + i * 16 + 8));
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s[t][i] = k0 + t * 8 + m * 2 + (i & 1) < e.k1 ? s[t][i] * kScaleLog2 : -INFINITY;
                if (i < 2) x0 = fmaxf(x0, s[t][i]); else x1 = fmaxf(x1, s[t][i]);
            }
        }
#pragma unroll
        for (int i = 1; i <= 2; i <<= 1) {
            x0 = fmaxf(x0, __shfl_xor_sync(0xFFFFFFFFu, x0, i));
            x1 = fmaxf(x1, __shfl_xor_sync(0xFFFFFFFFu, x1, i));
        }
        x0 = fmaxf(x0, m0);
        x1 = fmaxf(x1, m1);
        const float d0 = exp2f(m0 - x0), d1 = exp2f(m1 - x1);                     // what the earlier sums lose against the new maximum
        m0 = x0;
        m1 = x1;
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            s[t][0] = exp2f(s[t][0] - x0);
            s[t][1] = exp2f(s[t][1] - x0);
            s[t][2] = exp2f(s[t][2] - x1);
            s[t][3] = exp2f(s[t][3] - x1);
            sum0 += s[t][0] + s[t][1];
            sum1 += s[t][2] + s[t][3];
        }
        l0 = l0 * d0 + sum0;
        l1 = l1 * d1 + sum1;
#pragma unroll
        for (int t = 0; t < kTiles; ++t) { o[t][0] *= d0; o[t][1] *= d0; o[t][2] *= d1; o[t][3] *= d1; }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t a[4] = {two_fp16(s[2 * i][0], s[2 * i][1]), two_fp16(s[2 * i][2], s[2 * i][3]), two_fp16(s[2 * i + 1][0], s[2 * i + 1][1]),
                                   two_fp16(s[2 * i + 1][2], s[2 * i + 1][3])};
#pragma unroll
            for (int t = 0; t < kTiles; ++t) {
                uint32_t b0, b1;
                const uint32_t at = static_cast<uint32_t>(__cvta_generic_to_shared(&sv[(i * 16 + (lane & 15)) * kPitch + t * 8]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(at));
                mma(o[t], a, b0, b1);
            }
        }
    }
#pragma unroll
    for (int i = 1; i <= 2; i <<= 1) {
        l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, i);
        l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, i);
    }
    const float i0 = 1.f / l0, i1 = 1.f / l1;
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
        const int c = h * kHeadV + t * 8 + m * 2;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const size_t at = static_cast<size_t>(i < 2 ? ra : rb) * kWide + c + (i & 1);
            if ((i < 2 ? ra : rb) < e.q1) store_parts(o[t][i] * (i < 2 ? i0 : i1), out + at, lo ? lo + at : nullptr);
        }
    }
}

// ---------------------------------------------------------------- out of the tower

__global__ void merge_rows_k(const float* x, const int32_t* at, const uint16_t* w, const uint16_t* b, int gw, int pool, uint16_t* y) {
    __shared__ float sh[kThreads / 32];
    const int pw = gw / pool, pr = blockIdx.x / pw, pc = blockIdx.x % pw;         // one patch of the (averaged) grid
    float sum[kMine];
    for (int i = 0; i < pool * pool; ++i) {
        const float* const row = x + static_cast<size_t>(at[(pr * pool + i / pool) * gw + pc * pool + i % pool]) * kWide + threadIdx.x;
        float v[kMine];
#pragma unroll
        for (int j = 0; j < kMine; ++j) v[j] = row[kThreads * j];
        layer_norm(v, w, b, sh);
#pragma unroll
        for (int j = 0; j < kMine; ++j) sum[j] = i ? sum[j] + v[j] : v[j];
    }
    const float mean = 1.f / static_cast<float>(pool * pool);
    uint16_t* const d = y + static_cast<size_t>((pr / 2) * (pw / 2) + pc / 2) * 4 * kWide + (pr % 2) * 2 + pc % 2;
#pragma unroll
    for (int j = 0; j < kMine; ++j) d[static_cast<size_t>(threadIdx.x + kThreads * j) * 4] = fp16(sum[j] * mean);
}

__global__ void unit_rows_k(float* y, int cols, float eps) {
    __shared__ float sh[kThreads / 32];
    float* const r = y + static_cast<size_t>(blockIdx.x) * cols;
    float s = 0.f;
    for (int c = threadIdx.x; c < cols; c += kThreads) s += r[c] * r[c];
    const float inv = 1.f / sqrtf(block_sum(s, sh) / static_cast<float>(cols) + eps);
    for (int c = threadIdx.x; c < cols; c += kThreads) r[c] *= inv;
}

}  // namespace

void decode_fp16(const planes::Planes& w, uint32_t rows, uint32_t cols, float scale, uint16_t* out, cudaStream_t s) {
    decode_k<<<blocks(static_cast<size_t>(rows / planes::kRows) * (cols / planes::kCols), 8), 256, 0, s>>>(w, rows, cols, scale, out);
}
void widen_fp16(const uint16_t* in, size_t count, float scale, uint16_t* out, cudaStream_t s) { widen_k<<<blocks(count, 256), 256, 0, s>>>(in, count, scale, out); }
void patch_rows(const uint8_t* a, const uint8_t* b, int gw, int n, uint16_t* rows, cudaStream_t s) { patch_rows_k<<<n, 256, 0, s>>>(a, b, gw, rows); }
void embed(const float* e, const int32_t* order, const uint16_t* table, float table_scale, const uint16_t* w, const uint16_t* b, float* x, int n, int gh, int gw, cudaStream_t s) {
    embed_k<<<n, kThreads, 0, s>>>(e, order, table, 1.f / table_scale, w, b, x, gh, gw);
}
void norm_rows(float* x, const float* add, const uint16_t* bias, const uint16_t* w, const uint16_t* b, uint16_t* h, uint16_t* lo, int rows, cudaStream_t s) {
    if (add) norm_rows_k<true><<<rows, kThreads, 0, s>>>(x, add, bias, w, b, h, lo);
    else norm_rows_k<false><<<rows, kThreads, 0, s>>>(x, add, bias, w, b, h, lo);
}
void add_rows(float* x, const float* add, const uint16_t* bias, int rows, cudaStream_t s) { add_rows_k<<<rows, 256, 0, s>>>(x, add, bias); }
void split_qkv(const float* g, const uint16_t* const bias[3], const int32_t* order, const float2* turns, int gw, int r0, int rows, int n, uint16_t* qkv, cudaStream_t s) {
    split_qkv_k<<<rows, 256, 0, s>>>(g, bias[0], bias[1], bias[2], order, turns, gw, r0, n, qkv);
}
void attention(const uint16_t* qkv, const Span* spans, int count, int n, uint16_t* out, uint16_t* lo, cudaStream_t s) {
    attention_k<<<dim3(static_cast<unsigned>(count), kHeadsV), kThreads, 0, s>>>(qkv, spans, n, out, lo);
}
void gelu_rows(const float* g, const uint16_t* bias, int rows, int cols, uint16_t* h, uint16_t* lo, cudaStream_t s) { gelu_rows_k<<<rows, 256, 0, s>>>(g, bias, cols, h, lo); }
void merge_rows(const float* x, const int32_t* at, const uint16_t* w, const uint16_t* b, int gh, int gw, int pool, uint16_t* y, cudaStream_t s) {
    merge_rows_k<<<(gh / pool) * (gw / pool), kThreads, 0, s>>>(x, at, w, b, gw, pool, y);
}
void unit_rows(float* y, int rows, int cols, float eps, cudaStream_t s) { unit_rows_k<<<rows, kThreads, 0, s>>>(y, cols, eps); }

}  // namespace bfuzed::muse::tower
