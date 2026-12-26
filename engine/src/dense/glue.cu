// The steps between the products (dense/product.hpp): norms, the residual, the next operands. A block holds a whole row wherever a sum over the row is needed, a thread its
// values in registers; weights are read before the wait; the order of a sum is a function of the row's width.
#include "dense/glue.hpp"
#include "dense/launch.cuh"
#include "dense/operand.cuh"

#include <algorithm>

namespace bfuzed::dense {
namespace {
// The sum over the block's threads (every thread gets it), pairwise: the lanes of a warp, then the warps, 32 places with zeros where there is none. `part`: shared memory for 32
// floats, used once.
__device__ __forceinline__ float block_sum(float v, float* part) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    if ((threadIdx.x & 31u) == 0u) part[threadIdx.x >> 5] = v;
    __syncthreads();
    float p[32];
#pragma unroll
    for (uint32_t w = 0; w < 32u; w += 4u) {
        const float4 q = *reinterpret_cast<const float4*>(part + w);
        const uint32_t warps = blockDim.x >> 5;
        p[w] = w < warps ? q.x : 0.f, p[w + 1u] = w + 1u < warps ? q.y : 0.f, p[w + 2u] = w + 2u < warps ? q.z : 0.f, p[w + 3u] = w + 3u < warps ? q.w : 0.f;
    }
#pragma unroll
    for (uint32_t n = 16u; n; n >>= 1)
#pragma unroll
        for (uint32_t w = 0; w < n; ++w) p[w] = __fadd_rn(p[w], p[w + n]);
    return p[0];
}
__device__ __forceinline__ float inv_rms(float squares, int width, float eps) {
    return __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(squares, static_cast<float>(width)), eps)));
}
__device__ __forceinline__ void load4(float (&v)[4], const float* p) {
    const float4 q = *reinterpret_cast<const float4*>(p);
    v[0] = q.x, v[1] = q.y, v[2] = q.z, v[3] = q.w;
}
__device__ __forceinline__ void store4(float* p, const float (&v)[4]) { *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]); }
// FAST: a kernel of its own for targets of which some are a prompt's rows in INT8, so that the others carry nothing for them.
template <bool FAST>
__device__ __forceinline__ void store_target(const Target& t, const float (&v)[4], int lane, int row, int first, int cols) {
    if (FAST && t.rows == RowForm::Int8) store_int8(t, v, lane, row, first, cols);
    else if (t.rows == RowForm::Fp16) store_rows(t, v, lane, row, first, cols);
    else store_operand(t, v, lane, row, first, cols);
}
bool any_int8(const Target* t, int n) { return std::any_of(t, t + n, [](const Target& x) { return x.rows == RowForm::Int8; }); }

// The scales of the targets for the warp's groups of 128 columns, two lines each, called ahead of their use: a round trip to the card's memory each would be most of a kernel's time.
template <class Call>
__device__ __forceinline__ void call_scales(const Target* t, int n, int first, int groups, int lane, Call&& call) {
    const int g = (lane >> 1) & 1, k = lane >> 2;
    if (k < n && g < groups && t[k].su) call(t[k].su + first + 128 * g + 64 * (lane & 1));
}

// A block a row: warp w holds the columns 256 w .. 256 w + 255, lane l the values 4 l + {0..3} of each of its two groups of 128.
template <bool FAST>
__global__ void __launch_bounds__(1024, 1) residual_kernel(const __grid_constant__ Residual r, int width) {
    __shared__ __align__(16) float part[2][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, row = blockIdx.x, first = 256 * warp;
    const int n = first + 256 <= width ? 2 : 1;
    const int64_t at = static_cast<int64_t>(row) * width + first + 4 * lane;
    float4 post[2], next[2];
#pragma unroll
    for (int g = 0; g < 2; ++g)
        if (g < n) {
            if (r.y) post[g] = early(reinterpret_cast<const float4*>(r.w_post + first + 128 * g) + lane);
            if (r.w_next) next[g] = early(reinterpret_cast<const float4*>(r.w_next + first + 128 * g) + lane);
        }
    call_scales(r.target, r.n, first, n, lane, [](const void* p) { call_l2(p); });
    pdl_next();
    pdl_wait();
    call_scales(r.target, r.n, first, n, lane, [](const void* p) { call_l1(p); });
    float x[2][4], y[2][4];
#pragma unroll
    for (int g = 0; g < 2; ++g)
        if (g < n) {
            load4(x[g], r.x + at + 128 * g);
            if (r.y) load4(y[g], r.y + at + 128 * g);
        }
    if (r.y) {
        float ss = 0.f;
#pragma unroll
        for (int g = 0; g < 2; ++g)
            if (g < n)
#pragma unroll
                for (int j = 0; j < 4; ++j) ss = __fmaf_rn(y[g][j], y[g][j], ss);
        const float inv = inv_rms(block_sum(ss, part[0]), width, r.eps_post);
#pragma unroll
        for (int g = 0; g < 2; ++g)
            if (g < n) {
                const float w[4] = {post[g].x, post[g].y, post[g].z, post[g].w};
#pragma unroll
                for (int j = 0; j < 4; ++j) x[g][j] = __fmaf_rn(__fmul_rn(y[g][j], inv), w[j], x[g][j]);
                store4(r.x + at + 128 * g, x[g]);
            }
    }
    if (r.copy)
#pragma unroll
        for (int g = 0; g < 2; ++g)
            if (g < n) store4(r.copy + static_cast<int64_t>(row) * r.copy_stride + first + 4 * lane + 128 * g, x[g]);
    if (!r.w_next) return;
    float ss = 0.f;
#pragma unroll
    for (int g = 0; g < 2; ++g)
        if (g < n)
#pragma unroll
            for (int j = 0; j < 4; ++j) ss = __fmaf_rn(x[g][j], x[g][j], ss);
    const float inv = inv_rms(block_sum(ss, part[1]), width, r.eps_next);
    for (int g = 0; g < n; ++g) {
        const float w[4] = {next[g].x, next[g].y, next[g].z, next[g].w};
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(__fmul_rn(x[g][j], inv), w[j]);
        if (r.xn) store4(r.xn + at + 128 * g, v);
        for (int t = 0; t < r.n; ++t) store_target<FAST>(r.target[t], v, lane, row, first + 128 * g, width);
    }
}

// A warp holds 128 columns of a row: x as it is, or silu(x) * up.
struct PackArgs {
    const float* x = nullptr;
    const float* up = nullptr;
    int64_t stride = 0;                                       // of both
    int width = 0, n = 0;
    Target target[kMaxTargets];
    float* h = nullptr;                                       // the packed values also as rows
    int64_t h_stride = 0;
};
template <bool FAST>
__global__ void __launch_bounds__(256) pack_kernel(const __grid_constant__ PackArgs a) {
    const int lane = threadIdx.x & 31, first = 128 * (8 * blockIdx.x + (threadIdx.x >> 5)), row = blockIdx.y;
    if (first < a.width) call_scales(a.target, a.n, first, 1, lane, [](const void* p) { call_l2(p); });
    pdl_next();
    pdl_wait();
    if (first >= a.width) return;
    call_scales(a.target, a.n, first, 1, lane, [](const void* p) { call_l1(p); });
    const int64_t at = static_cast<int64_t>(row) * a.stride + first + 4 * lane;
    float v[4];
    load4(v, a.x + at);
    if (a.up) {
        const float gate[4] = {v[0], v[1], v[2], v[3]};
        float up[4];
        load4(up, a.up + at);
        silu_times(gate, up, v);
    }
    if (a.h) store4(a.h + static_cast<int64_t>(row) * a.h_stride + first + 4 * lane, v);
    for (int t = 0; t < a.n; ++t) store_target<FAST>(a.target[t], v, lane, row, first, a.width);
}
void launch_pack(const PackArgs& a, int rows, cudaStream_t s) { launch("pack", any_int8(a.target, a.n) ? pack_kernel<true> : pack_kernel<false>, dim3((a.width / 128 + 7) / 8, rows), 256, 0, s, a); }

// A block a row, a thread eight neighbouring values: one load each, all on their way together (the table may lie in RAM).
__global__ void __launch_bounds__(1024) embed_kernel(const uint16_t* table, const int32_t* tokens, int width, float eps, bool norm, float* out) {
    pdl_next();
    pdl_wait();
    __shared__ __align__(16) float part[32];
    const int row = blockIdx.x, at = 8 * threadIdx.x;
    const uint4 q = *reinterpret_cast<const uint4*>(table + static_cast<int64_t>(tokens[row]) * width + at);
    const uint32_t w[4] = {q.x, q.y, q.z, q.w};
    float v[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[2 * i] = __uint_as_float(w[i] << 16), v[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
    if (norm) {
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) ss = __fmaf_rn(v[i], v[i], ss);
        const float inv = inv_rms(block_sum(ss, part), width, eps);
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = __fmul_rn(v[i], inv);
    }
    float4* const to = reinterpret_cast<float4*>(out + static_cast<int64_t>(row) * width + at);
    to[0] = make_float4(v[0], v[1], v[2], v[3]);
    to[1] = make_float4(v[4], v[5], v[6], v[7]);
}

// The compiler's tanhf is a 11-bit approximation under fast math. A minimax polynomial up to 0.5625, 1 - 2 / (exp(2 x) + 1) above: 2e-7 at the worst.
__device__ __forceinline__ float tanh24(float x) {
    const float a = fabsf(x), s = __fmul_rn(a, a);
    float r;
    if (a < 0.5625f) {
        r = __fmaf_rn(-0.006531508173793554f, s, 0.021267123520374298f);
        r = __fmaf_rn(r, s, -0.05390250310301781f);
        r = __fmaf_rn(r, s, 0.1333307921886444f);
        r = __fmaf_rn(r, s, -0.3333333134651184f);
        r = __fmaf_rn(__fmul_rn(r, s), a, a);
    } else r = __fsub_rn(1.f, __fmul_rn(2.f, __frcp_rn(__fadd_rn(expf(__fmul_rn(2.f, a)), 1.f))));
    return copysignf(r, x);
}
__global__ void softcap_kernel(const float* in, int64_t in_stride, int64_t n, float mult, float cap, float* out) {
    pdl_next();
    pdl_wait();
    const float* const from = in + blockIdx.y * in_stride;
    float* const to = out + blockIdx.y * n;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x)
        to[i] = __fmul_rn(cap, tanh24(__fmul_rn(from[i], mult)));
}

void need(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("dense ") + what);
}

}  // namespace

void residual(const Residual& r, int rows, int width, cudaStream_t s) {
    need(width > 0 && width % 128 == 0 && width <= 8192, "residual: the width is a multiple of 128, 8192 at most");
    need(r.x && (r.y || r.w_next || r.copy) && r.n >= 0 && r.n <= kMaxTargets, "residual: arguments");
    if (rows > 0) launch("residual", any_int8(r.target, r.n) ? residual_kernel<true> : residual_kernel<false>, dim3(rows), (width / 128 + 1) / 2 * 32, 0, s, r, width);
}

void pack(const float* x, int64_t stride, int rows, int width, const Target* t, int n, cudaStream_t s) {
    need(width > 0 && width % 128 == 0 && n > 0 && n <= kMaxTargets, "pack: the width is a multiple of 128, 1 to 4 targets");
    PackArgs a;
    a.x = x;
    a.stride = stride;
    a.width = width;
    a.n = n;
    for (int i = 0; i < n; ++i) a.target[i] = t[i];
    if (rows > 0) launch_pack(a, rows, s);
}

void swiglu_rows(const float* gate, const float* up, int64_t stride, int rows, int width, const Target& next, float* h, int64_t h_stride, cudaStream_t s) {
    PackArgs a;
    a.x = gate;
    a.up = up;
    a.stride = stride;
    a.width = width;
    a.n = 1;
    a.target[0] = next;
    a.h = h;
    a.h_stride = h_stride;
    launch_pack(a, rows, s);
}

void embed_rows(const uint16_t* table, const int32_t* tokens, int rows, int width, float eps, bool norm, float* out, cudaStream_t s) {
    need(width > 0 && width % 256 == 0 && width <= 8192, "embed_rows: the width is a multiple of 256, 8192 at most");
    if (rows > 0) launch("embed_rows", embed_kernel, dim3(rows), width / 8, 0, s, table, tokens, width, eps, norm, out);
}

void softcap_rows(const float* in, int64_t in_stride, int rows, int64_t n, float mult, float cap, float* out, cudaStream_t s) {
    if (rows > 0 && n > 0) launch("softcap_rows", softcap_kernel, dim3(static_cast<unsigned>(n < 65536 ? (n + 255) / 256 : 256), rows), 256, 0, s, in, in_stride, n, static_cast<float>(static_cast<double>(mult) / cap), cap, out);
}

}  // namespace bfuzed::dense
