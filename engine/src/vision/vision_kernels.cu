// vision_kernels.cu - the GPU encoder's kernels.
// This file must be compiled with: -fmad=false -prec-div=true -prec-sqrt=true -ftz=false (on top of the project's -O3 --use_fast_math).
#include <cuda_fp16.h>

#include "det_math.hpp"
#include "vision_kernels.cuh"

namespace bfuzed::vision::kern {
namespace {
constexpr int E = 1152;
constexpr float EPS = 1e-6f;

// ---- x += bpatch + position mix ---------------------------------------------------------------------------------------------

__global__ void embed_finish_kernel(float* x, const float* bpatch, const float* pos, int gx, int gy) {
    const int t = blockIdx.x;
    int py, px, x0, x1, y0, y1;
    float dx, dy;
    fv_patch_pos(t, gx, py, px);
    fv_axis_taps(gx, px, x0, x1, dx);
    fv_axis_taps(gy, py, y0, y1, dy);
    const float* p00 = pos + ((size_t) y0 * 48 + x0) * E;
    const float* p01 = pos + ((size_t) y0 * 48 + x1) * E;
    const float* p10 = pos + ((size_t) y1 * 48 + x0) * E;
    const float* p11 = pos + ((size_t) y1 * 48 + x1) * E;
    float* xr = x + (size_t) t * E;
    for (int c = threadIdx.x; c < E; c += blockDim.x) {
        const float pe = fv_pos_mix(p00[c], p01[c], p10[c], p11[c], dx, dy);
        const float add = bpatch[c] + pe;
        xr[c] = xr[c] + add;
    }
}

// ---- LayerNorm: a warp per row, lane l takes l, l + 32, ... -------------------------------------------------------------------

__global__ void layer_norm_kernel(const float* x, const float* w, const float* b, uint16_t* out, int n) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= n) return;
    const float* xr = x + (size_t) row * E;
    float s = 0.0f;
    for (int i = 0; i < E / 32; ++i) s = s + xr[lane + 32 * i];
    for (int o = 16; o >= 1; o >>= 1) s = s + __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s / 1152.0f;
    float q = 0.0f;
    for (int i = 0; i < E / 32; ++i) {
        const float d = xr[lane + 32 * i] - mean;
        const float dd = d * d;
        q = q + dd;
    }
    for (int o = 16; o >= 1; o >>= 1) q = q + __shfl_xor_sync(0xffffffffu, q, o);
    const float inv = 1.0f / sqrtf(q / 1152.0f + EPS);
    uint16_t* orow = out + (size_t) row * E;
    for (int i = lane; i < E; i += 32) {
        const float t = (xr[i] - mean) * inv;
        const float t2 = t * w[i];
        const float r = t2 + b[i];
        orow[i] = fv_bf16_bits(r);
    }
}

// ---- q, k, v: bias, rotation, fp16, head-major with 80 columns -------------------------------------------------------------------

__global__ void qkv_epilogue_kernel(const float* g, const float* bqkv, const float* rope_y, const float* rope_x, int n, int gx, __half* q, __half* k, __half* v) {
    const int t = blockIdx.x;
    int py, px;
    fv_patch_pos(t, gx, py, px);
    const float* gr = g + (size_t) t * (3 * E);
    for (int idx = threadIdx.x; idx < 2 * 16 * 36; idx += blockDim.x) {
        const int part = idx / (16 * 36), rem = idx % (16 * 36);
        const int hd = rem / 36, j = rem % 36;
        const int base = part * E + hd * 72;
        const float a = gr[base + j] + bqkv[base + j];
        const float b = gr[base + j + 36] + bqkv[base + j + 36];
        float cs0, cs1;
        if (j < 18) {
            cs0 = rope_y[((size_t) py * 18 + j) * 2];
            cs1 = rope_y[((size_t) py * 18 + j) * 2 + 1];
        } else {
            cs0 = rope_x[((size_t) px * 18 + (j - 18)) * 2];
            cs1 = rope_x[((size_t) px * 18 + (j - 18)) * 2 + 1];
        }
        const float a0 = a * cs0, b1 = b * cs1;
        const float lo = a0 - b1;
        const float a1 = a * cs1, b0 = b * cs0;
        const float hi = a1 + b0;
        __half* dst = (part == 0 ? q : k) + ((size_t) hd * n + t) * 80;
        dst[j] = __float2half_rn(lo);
        dst[j + 36] = __float2half_rn(hi);
    }
    for (int idx = threadIdx.x; idx < E; idx += blockDim.x) {
        const int hd = idx / 72, d = idx % 72;
        const float val = gr[2 * E + idx] + bqkv[2 * E + idx];
        v[((size_t) hd * n + t) * 80 + d] = __float2half_rn(val);
    }
}

// ---- fused attention -------------------------------------------------------------------------------------------------------------
//
// One CTA = 4 warps = 64 query rows of one head; a warp owns 16 query rows. Keys come in blocks of 64 (ascending), held in shared memory
// with a row pitch of 88 halves. Scores and the P.V product use the m16n8k16 half-input, float-accumulate tensor-core instruction, with the
// operands laid out per the PTX fragment tables (g = lane / 4, tg = lane % 4).

__device__ __forceinline__ float neg_inf() { return __int_as_float((int) 0xff800000u); }

constexpr int KB = 64;       // keys per block
constexpr int PITCH = 88;    // halves per shared-memory row

__device__ __forceinline__ void mma_16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t pack_halves(uint16_t lo, uint16_t hi) { return (uint32_t) lo | ((uint32_t) hi << 16); }

__global__ void __launch_bounds__(128) attention_kernel(const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v, int n,
                                                         float scale_log2, uint16_t* __restrict__ out) {
    __shared__ __align__(16) __half sK[KB * PITCH];
    __shared__ __align__(16) __half sV[KB * PITCH];
    const int head = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, tg = lane & 3;
    const size_t head_base = (size_t) head * n * 80;
    const int row_lo = blockIdx.x * 64 + warp * 16 + g, row_hi = row_lo + 8;

    // this warp's 16 query rows as A fragments of the five 16-column slices (rows past the end are zero)
    uint32_t qa[5][4];
    for (int s = 0; s < 5; ++s) {
        const int c = 16 * s + 2 * tg;
        qa[s][0] = row_lo < n ? *reinterpret_cast<const uint32_t*>(q + head_base + (size_t) row_lo * 80 + c) : 0u;
        qa[s][1] = row_hi < n ? *reinterpret_cast<const uint32_t*>(q + head_base + (size_t) row_hi * 80 + c) : 0u;
        qa[s][2] = row_lo < n ? *reinterpret_cast<const uint32_t*>(q + head_base + (size_t) row_lo * 80 + c + 8) : 0u;
        qa[s][3] = row_hi < n ? *reinterpret_cast<const uint32_t*>(q + head_base + (size_t) row_hi * 80 + c + 8) : 0u;
    }

    float o[9][4];
    for (int d = 0; d < 9; ++d)
        for (int i = 0; i < 4; ++i) o[d][i] = 0.0f;
    float m_lo = neg_inf(), m_hi = neg_inf(), l_lo = 0.0f, l_hi = 0.0f;

    for (int kb = 0; kb < n; kb += KB) {
        __syncthreads();
        // keys and values of this block to shared memory, 16 bytes at a time; rows past the end are zero
        for (int i = threadIdx.x; i < KB * 10; i += blockDim.x) {
            const int r = i / 10, c8 = i % 10;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kb + r < n) {
                kv = *reinterpret_cast<const uint4*>(k + head_base + (size_t) (kb + r) * 80 + c8 * 8);
                vv = *reinterpret_cast<const uint4*>(v + head_base + (size_t) (kb + r) * 80 + c8 * 8);
            }
            *reinterpret_cast<uint4*>(&sK[r * PITCH + c8 * 8]) = kv;
            *reinterpret_cast<uint4*>(&sV[r * PITCH + c8 * 8]) = vv;
        }
        __syncthreads();

        // scores: eight tiles of 8 keys, five slices each
        float s[8][4];
        for (int jt = 0; jt < 8; ++jt) {
            for (int i = 0; i < 4; ++i) s[jt][i] = 0.0f;
            const __half* krow = &sK[(jt * 8 + g) * PITCH];
            for (int sl = 0; sl < 5; ++sl) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + 16 * sl + 2 * tg);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + 16 * sl + 2 * tg + 8);
                mma_16816(s[jt], qa[sl], b0, b1);
            }
        }
        // scale; keys past the end drop out
        float mx_lo = neg_inf(), mx_hi = neg_inf();
        for (int jt = 0; jt < 8; ++jt) {
            const int key = kb + jt * 8 + 2 * tg;
            for (int i = 0; i < 4; ++i) {
                float val = s[jt][i] * scale_log2;
                if (key + (i & 1) >= n) val = neg_inf();
                s[jt][i] = val;
            }
            mx_lo = fmaxf(mx_lo, fmaxf(s[jt][0], s[jt][1]));
            mx_hi = fmaxf(mx_hi, fmaxf(s[jt][2], s[jt][3]));
        }
        mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, 1));
        mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, 2));
        mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, 1));
        mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, 2));
        const float mn_lo = fmaxf(m_lo, mx_lo), mn_hi = fmaxf(m_hi, mx_hi);
        const float al_lo = exp2f(m_lo - mn_lo), al_hi = exp2f(m_hi - mn_hi);
        float sum_lo = 0.0f, sum_hi = 0.0f;
        for (int jt = 0; jt < 8; ++jt) {
            s[jt][0] = exp2f(s[jt][0] - mn_lo);
            s[jt][1] = exp2f(s[jt][1] - mn_lo);
            s[jt][2] = exp2f(s[jt][2] - mn_hi);
            s[jt][3] = exp2f(s[jt][3] - mn_hi);
            const float pair_lo = s[jt][0] + s[jt][1];
            sum_lo = sum_lo + pair_lo;
            const float pair_hi = s[jt][2] + s[jt][3];
            sum_hi = sum_hi + pair_hi;
        }
        const float lal_lo = l_lo * al_lo, lal_hi = l_hi * al_hi;
        l_lo = lal_lo + sum_lo;
        l_hi = lal_hi + sum_hi;
        m_lo = mn_lo;
        m_hi = mn_hi;
        for (int d = 0; d < 9; ++d) {
            o[d][0] = o[d][0] * al_lo;
            o[d][1] = o[d][1] * al_lo;
            o[d][2] = o[d][2] * al_hi;
            o[d][3] = o[d][3] * al_hi;
        }
        // O += P . V over four slices of 16 keys, nine tiles of 8 value columns
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t pa[4];
            pa[0] = pack_half2(s[2 * ks][0], s[2 * ks][1]);
            pa[1] = pack_half2(s[2 * ks][2], s[2 * ks][3]);
            pa[2] = pack_half2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
            pa[3] = pack_half2(s[2 * ks + 1][2], s[2 * ks + 1][3]);
            const uint16_t* vbase = reinterpret_cast<const uint16_t*>(sV) + (16 * ks + 2 * tg) * PITCH + g;
            for (int dt = 0; dt < 9; ++dt) {
                const uint16_t* vp = vbase + 8 * dt;
                const uint32_t b0 = pack_halves(vp[0], vp[PITCH]);
                const uint32_t b1 = pack_halves(vp[8 * PITCH], vp[9 * PITCH]);
                mma_16816(o[dt], pa, b0, b1);
            }
        }
    }
    // the four lanes of a quad hold partial row sums
    l_lo = l_lo + __shfl_xor_sync(0xffffffffu, l_lo, 1);
    l_lo = l_lo + __shfl_xor_sync(0xffffffffu, l_lo, 2);
    l_hi = l_hi + __shfl_xor_sync(0xffffffffu, l_hi, 1);
    l_hi = l_hi + __shfl_xor_sync(0xffffffffu, l_hi, 2);
    const float inv_lo = 1.0f / l_lo, inv_hi = 1.0f / l_hi;
    for (int dt = 0; dt < 9; ++dt) {
        const int col = head * 72 + dt * 8 + 2 * tg;
        if (row_lo < n) {
            out[(size_t) row_lo * E + col] = fv_bf16_bits(o[dt][0] * inv_lo);
            out[(size_t) row_lo * E + col + 1] = fv_bf16_bits(o[dt][1] * inv_lo);
        }
        if (row_hi < n) {
            out[(size_t) row_hi * E + col] = fv_bf16_bits(o[dt][2] * inv_hi);
            out[(size_t) row_hi * E + col + 1] = fv_bf16_bits(o[dt][3] * inv_hi);
        }
    }
}

// ---- elementwise epilogues ---------------------------------------------------------------------------------------------------------

__global__ void bias_residual_kernel(float* x, const float* g, const float* bias) {
    float* xr = x + (size_t) blockIdx.x * E;
    const float* gr = g + (size_t) blockIdx.x * E;
    for (int c = threadIdx.x; c < E; c += blockDim.x) {
        const float add = gr[c] + bias[c];
        xr[c] = xr[c] + add;
    }
}

template <bool ERF>
__global__ void bias_gelu_kernel(const float* g, const float* bias, uint16_t* out, int width) {
    const size_t base = (size_t) blockIdx.x * width;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        const float val = g[base + c] + bias[c];
        out[base + c] = fv_bf16_bits(ERF ? fv_gelu_erf(val) : fv_gelu_tanh(val));
    }
}

__global__ void bias_out_kernel(const float* g, const float* bias, float* out32, uint16_t* out16, int width) {
    const size_t base = (size_t) blockIdx.x * width;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        const float y = g[base + c] + bias[c];
        out32[base + c] = y;
        out16[base + c] = fv_bf16_bits(y);
    }
}

__global__ void probe_kernel() {}

}  // namespace

void embed_finish(float* x, const float* bpatch, const float* pos, int n, int gx, int gy, cudaStream_t s) {
    embed_finish_kernel<<<n, 256, 0, s>>>(x, bpatch, pos, gx, gy);
}

void layer_norm(const float* x, const float* w, const float* b, uint16_t* out, int n, cudaStream_t s) {
    layer_norm_kernel<<<(n + 3) / 4, 128, 0, s>>>(x, w, b, out, n);
}

void qkv_epilogue(const float* g, const float* bqkv, const float* rope_y, const float* rope_x, int n, int gx, uint16_t* q, uint16_t* k, uint16_t* v, cudaStream_t s) {
    qkv_epilogue_kernel<<<n, 256, 0, s>>>(g, bqkv, rope_y, rope_x, n, gx, reinterpret_cast<__half*>(q), reinterpret_cast<__half*>(k), reinterpret_cast<__half*>(v));
}

void attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, int n, float scale_log2, uint16_t* out, cudaStream_t s) {
    const dim3 grid((unsigned) ((n + 63) / 64), 16);
    attention_kernel<<<grid, 128, 0, s>>>(reinterpret_cast<const __half*>(q), reinterpret_cast<const __half*>(k), reinterpret_cast<const __half*>(v), n, scale_log2, out);
}

void bias_residual(float* x, const float* g, const float* bias, int n, cudaStream_t s) { bias_residual_kernel<<<n, 256, 0, s>>>(x, g, bias); }

void bias_gelu(const float* g, const float* bias, uint16_t* out, int rows, int width, bool erf_form, cudaStream_t s) {
    if (erf_form) bias_gelu_kernel<true><<<rows, 256, 0, s>>>(g, bias, out, width);
    else bias_gelu_kernel<false><<<rows, 256, 0, s>>>(g, bias, out, width);
}

void bias_out(const float* g, const float* bias, float* out32, uint16_t* out16, int rows, int width, cudaStream_t s) {
    bias_out_kernel<<<rows, 256, 0, s>>>(g, bias, out32, out16, width);
}

void probe(cudaStream_t s) { probe_kernel<<<1, 1, 0, s>>>(); }

}  // namespace bfuzed::vision::kern
