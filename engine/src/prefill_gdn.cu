// Prefill chunked gated delta rule (WY form) for the GDN layers, on tensor cores.
//
// Sequential reference (per v-head h, state S[k=128][v=128], q/k of k-head h>>1, q pre-scaled):
//   S <- exp(g_t) S ;  d = beta_t (v_t - S^T k_t) ;  S += k_t d^T ;  o_t = S^T q_t
// Chunks of C = 64 tokens (G_s = inclusive cumulative log decay in the chunk, gam_s = exp(G_s), Kg = diag(gam) K, G_C = G_63):
//   A_sr = beta_s e^{G_s-G_r} k_s.k_r (r < s),  X = (I + A)^-1,  M_sr = e^{G_s-G_r} q_s.k_r (r <= s),  P = M X diag(beta)
//   Kw   = diag(beta) X^T diag(e^{G_C-G}) K                       (everything above depends only on the chunk, not on S)
//   W    = Kg S0 ;  Vn = V - W ;  O = diag(gam) (Q S0) + P Vn ;  S1 = e^{G_C} S0 + Kw^T Vn
// Phase 1 (gdn_p1t_kernel, one CTA per chunk and k-head, tensor cores) writes the chunk operands as fp16 "blocked B"
// mma fragments; the chain (gdn_chain_kernel) runs the 512-step recurrence per (v-head, 32 value columns) with the state
// in registers.  Operands are FP16 (11 significand bits, like TF32), accumulation and the state are FP32.
// Chunks are aligned to the start of the prefill call, so the result does not depend on how the prompt is split into prefill
// chunks as long as the split points are multiples of 64.  Everything is deterministic (fixed summation orders).
#include "prefill_gdn.hpp"
#include "prefill/pf_mma.cuh"

#include <algorithm>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace bfuzed {
namespace tc {
constexpr int kC = 64;
constexpr int kHv = 32;
constexpr int kQkvStride = 8192;

__device__ __forceinline__ uint32_t h2(float a, float b) {
    const __half2 v = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool take) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    const int sz = take ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(sz));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void bar_group(int id) { asm volatile("bar.sync %0, 128;\n" ::"r"(id) : "memory"); }
__device__ __forceinline__ void mma16(float (&c)[4], const uint4& a, uint32_t b0, uint32_t b1) {
    const uint32_t aa[4] = {a.x, a.y, a.z, a.w};
    pf::mma16816<false>(c, aa, b0, b1);
}

// ---- operand storage: "blocked B" fragments -------------------------------------------------------------------------
// A matrix Bm[N][K] (fp16, k contiguous) used as the mma B operand (col layout) is stored as uint4 per (n8 tile nb, k32 block kp, lane):
//   {b0(kb=2kp), b1(kb=2kp), b0(kb=2kp+1), b1(kb=2kp+1)}, b0 = Bm[8nb+g][16kb+2t .. +1], b1 = Bm[8nb+g][16kb+2t+8 .. +9],
// index ((nb * (K/32) + kp) * 32 + lane), g = lane/4, t = lane%4.  A warp loads 512 contiguous bytes per instruction.
// Per chunk-head (cb = c * 32 + h) the chain reads (uint4 counts):  KgB[1024] (N=64 s, K=128 i)  QB[1024] (per k-head)
// KwB[1024] (N=128 ko, K=64 s)  PB[512] (N=64 s', K=64 r), and gam[64] (fp32).
constexpr int kBlockChunks = 8;
constexpr size_t kKgU = 1024, kQU = 1024, kKwU = 1024, kPU = 512, kGamF = 64;

constexpr int kVStride = 20;   // floats per row of the staged V tile (16 value columns + 4 pad: bank-conflict-free)
constexpr int kSxU4 = 2 * 4 * 2 * 32;   // A-frag exchange of S:  [m][kq][q][lane]
constexpr int kVxU4 = 2 * 4 * 32;       // A-frag exchange of Vn: [m][kq][lane]
constexpr size_t kChainSmem = (kSxU4 + kVxU4) * 16 + 2 * 2 * 64 * kVStride * 4;

__global__ void __launch_bounds__(256, 1)
gdn_chain_kernel(float* __restrict__ state, const float* __restrict__ qkv, const uint4* __restrict__ KgB, const uint4* __restrict__ QB,
                 const uint4* __restrict__ KwB, const uint4* __restrict__ PB, const float* __restrict__ gamb,
                 float* __restrict__ o_out, int tok0, int T, int nchunks) {
    extern __shared__ __align__(16) unsigned char smraw[];
    uint4* Sx = reinterpret_cast<uint4*>(smraw);
    uint4* Vx = Sx + kSxU4;
    float* vst = reinterpret_cast<float*>(smraw + (kSxU4 + kVxU4) * 16);   // [m][buf][64][kVStride]

    const int vs = blockIdx.x, h = blockIdx.y, hk = h >> 1;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int m = w & 1, kq = w >> 1;
    const int g = lane >> 2, t4 = lane & 3;
    const int v0 = vs * 32 + m * 16;          // first value column of this warp's m-tile
    float* vm = vst + m * 2 * 64 * kVStride;
    const int gi = kq * 32 + lane;            // thread index inside the m group (4 warps)

    float S[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int k0 = kq * 32 + j * 8 + 2 * t4;
        S[j][0] = state[static_cast<size_t>(k0) * 4096 + h * 128 + v0 + g];
        S[j][1] = state[static_cast<size_t>(k0 + 1) * 4096 + h * 128 + v0 + g];
        S[j][2] = state[static_cast<size_t>(k0) * 4096 + h * 128 + v0 + g + 8];
        S[j][3] = state[static_cast<size_t>(k0 + 1) * 4096 + h * 128 + v0 + g + 8];
    }

    auto stage_v = [&](int c, int b) {   // 64 rows x 16 floats of V for this m group's value columns
        const int tb = tok0 + c * kC;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int idx = gi + n * 128;
            const int s = idx >> 2, q = idx & 3;
            const int t = tb + s;
            const bool ok = t < T;
            const float* src = qkv + static_cast<size_t>(ok ? t : 0) * kQkvStride + 4096 + h * 128 + v0 + q * 4;
            cp_async16(vm + (b * 64 + s) * kVStride + q * 4, src, ok);
        }
        cp_async_commit();
    };

    if (nchunks > 0) stage_v(0, 0);
    for (int c = 0; c < nchunks; ++c) {
        const int tb = tok0 + c * kC;
        const size_t cb = static_cast<size_t>(c) * kHv + h;
        const uint4* kgp = KgB + cb * kKgU;
        const uint4* qp = QB + (static_cast<size_t>(c) * 16 + hk) * kQU;
        const uint4* kwp = KwB + cb * kKwU;
        const uint4* pp = PB + cb * kPU;
        const float* gm = gamb + cb * kGamF;

        // operands for phase A: rows of this warp's two s tiles (nb = 2kq, 2kq+1), all 8 k16 steps
        uint4 bk[2][4], bq[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
            for (int kp = 0; kp < 4; ++kp) {
                bk[u][kp] = kgp[((2 * kq + u) * 4 + kp) * 32 + lane];
                bq[u][kp] = qp[((2 * kq + u) * 4 + kp) * 32 + lane];
            }

        // S -> fp16 A fragments (this warp's two k16 steps), exchanged inside the m group
        {
            uint4 f0, f1;
            f0.x = h2(S[0][0], S[0][1]); f0.y = h2(S[0][2], S[0][3]); f0.z = h2(S[1][0], S[1][1]); f0.w = h2(S[1][2], S[1][3]);
            f1.x = h2(S[2][0], S[2][1]); f1.y = h2(S[2][2], S[2][3]); f1.z = h2(S[3][0], S[3][1]); f1.w = h2(S[3][2], S[3][3]);
            Sx[((m * 4 + kq) * 2 + 0) * 32 + lane] = f0;
            Sx[((m * 4 + kq) * 2 + 1) * 32 + lane] = f1;
        }
        cp_async_wait0();   // this chunk's V (staged one step ahead)
        bar_group(1 + m);

        // ---- phase A: W = Kg S0 and Z = Q S0 for this warp's two s tiles (full contraction over the 128 keys) ----
        float Wc[2][4], Zc[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
            for (int r = 0; r < 4; ++r) { Wc[u][r] = 0.0f; Zc[u][r] = 0.0f; }
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            const uint4 af = Sx[((m * 4 + (kb >> 1)) * 2 + (kb & 1)) * 32 + lane];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint4 xk = bk[u][kb >> 1], xq = bq[u][kb >> 1];
                mma16(Wc[u], af, (kb & 1) ? xk.z : xk.x, (kb & 1) ? xk.w : xk.y);
                mma16(Zc[u], af, (kb & 1) ? xq.z : xq.x, (kb & 1) ? xq.w : xq.y);
            }
        }
        // ---- Vn = V - W, as fp16 A fragments for the s axis ----
        const float* vb = vm + (c & 1) * 64 * kVStride;
        float Vn[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int s0 = (2 * kq + u) * 8 + 2 * t4;
            Vn[u][0] = vb[s0 * kVStride + g] - Wc[u][0];
            Vn[u][1] = vb[(s0 + 1) * kVStride + g] - Wc[u][1];
            Vn[u][2] = vb[s0 * kVStride + g + 8] - Wc[u][2];
            Vn[u][3] = vb[(s0 + 1) * kVStride + g + 8] - Wc[u][3];
        }
        {
            uint4 f;
            f.x = h2(Vn[0][0], Vn[0][1]); f.y = h2(Vn[0][2], Vn[0][3]); f.z = h2(Vn[1][0], Vn[1][1]); f.w = h2(Vn[1][2], Vn[1][3]);
            Vx[(m * 4 + kq) * 32 + lane] = f;
        }
        if (c + 1 < nchunks) stage_v(c + 1, (c + 1) & 1);   // the other buffer was last read one step ago (passed the barrier)
        // operands for the update / output products, requested before the barrier
        uint4 bw[4][2];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int kp = 0; kp < 2; ++kp) bw[j][kp] = kwp[((4 * kq + j) * 2 + kp) * 32 + lane];
        uint4 bp[2][2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            bp[u][0] = pp[((2 * kq + u) * 2 + 0) * 32 + lane];
            bp[u][1] = kq >= 2 ? pp[((2 * kq + u) * 2 + 1) * 32 + lane] : make_uint4(0, 0, 0, 0);
        }
        const float gC = gm[63];
        bar_group(1 + m);
        uint4 av[4];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) av[ks] = Vx[(m * 4 + ks) * 32 + lane];

        // ---- update: S1 = gam_C S0 + Kw^T Vn  (this warp's key quarter) ----
        float Sn[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) Sn[j][r] = gC * S[j][r];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 x = bw[j][ks >> 1];
                mma16(Sn[j], av[ks], (ks & 1) ? x.z : x.x, (ks & 1) ? x.w : x.y);
            }
        // ---- outputs for s tiles 2kq, 2kq+1: O = gam Z + P Vn ----
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int nb = 2 * kq + u;
            const int sc = nb * 8 + 2 * t4;
            const float g0 = gm[sc], g1 = gm[sc + 1];
            float O[4] = {g0 * Zc[u][0], g1 * Zc[u][1], g0 * Zc[u][2], g1 * Zc[u][3]};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                if (ks <= kq) {
                    const uint4 x = bp[u][ks >> 1];
                    mma16(O, av[ks], (ks & 1) ? x.z : x.x, (ks & 1) ? x.w : x.y);
                }
            }
            const int tk = tb + sc;
            float* o0 = o_out + static_cast<size_t>(tk) * 4096 + h * 128 + v0 + g;
            if (tk < T) { o0[0] = O[0]; o0[8] = O[2]; }
            if (tk + 1 < T) { o0[4096] = O[1]; o0[4096 + 8] = O[3]; }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) S[j][r] = Sn[j][r];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int k0 = kq * 32 + j * 8 + 2 * t4;
        state[static_cast<size_t>(k0) * 4096 + h * 128 + v0 + g] = S[j][0];
        state[static_cast<size_t>(k0 + 1) * 4096 + h * 128 + v0 + g] = S[j][1];
        state[static_cast<size_t>(k0) * 4096 + h * 128 + v0 + g + 8] = S[j][2];
        state[static_cast<size_t>(k0 + 1) * 4096 + h * 128 + v0 + g + 8] = S[j][3];
    }
}

// ---- phase 1 (tensor cores): per (chunk, k-head) CTA, both v-heads of the k-head ----
constexpr int kKS = 136;   // halves per row of the K / Q tiles (conflict-free ldmatrix)
constexpr int kMS = 72;    // halves per row of the 64x64 fp16 tiles
constexpr int kAS = 68;    // floats per row of the fp32 triangular tile (16-byte rows: float4 broadcast loads)
constexpr size_t kP1Smem = 64 * kKS * 2 * 2 + 3 * 64 * kMS * 2 + 1280;

__global__ void __launch_bounds__(256, 1)
gdn_p1t_kernel(const float* __restrict__ qkv, const float* __restrict__ gate, const float* __restrict__ beta, int tok0, int T,
               uint4* __restrict__ KgB, uint4* __restrict__ QB, uint4* __restrict__ KwB, uint4* __restrict__ PB,
               float* __restrict__ gamb) {
    extern __shared__ __align__(16) unsigned char smraw[];
    __half* Kh = reinterpret_cast<__half*>(smraw);                         // [64][kKS]
    __half* Qh = Kh + 64 * kKS;                                            // [64][kKS]; reused as Af after the Gram stage
    float* Af = reinterpret_cast<float*>(Qh);                              // [64][kAS] fp32 strictly lower A
    __half* M16 = reinterpret_cast<__half*>(smraw + 2 * 64 * kKS * 2);   // [64][kMS]
    __half* XT16 = M16 + 64 * kMS;                                         // [c'][r] = X[r][c']
    __half* XD16 = XT16 + 64 * kMS;                                        // [s][r]  = X[r][s] * exp(G_C - G_r)
    float* gc = reinterpret_cast<float*>(XD16 + 64 * kMS);                 // [64] inclusive cumulative log decay
    float* bt = gc + 68;                                                   // [64] beta (gc[64] = warp-0 scan total)
    float* dec = bt + 64;                                                  // [64] exp(G_C - G_r)
    float* gmS = dec + 64;                                                 // [64] gam (kept for Kg)

    const int c = blockIdx.x, hk = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int g = lane >> 2, t4 = lane & 3;
    const int tb = tok0 + c * kC;

    // ---- K and Q tiles -> fp16 ----
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int idx = tid + n * 256;
        const int s = idx >> 5, d4 = idx & 31;
        const int t = tb + s;
        float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), qv = kv;
        if (t < T) {
            kv = *reinterpret_cast<const float4*>(qkv + static_cast<size_t>(t) * kQkvStride + 2048 + hk * 128 + d4 * 4);
            qv = *reinterpret_cast<const float4*>(qkv + static_cast<size_t>(t) * kQkvStride + hk * 128 + d4 * 4);
        }
        *reinterpret_cast<uint2*>(Kh + s * kKS + d4 * 4) = make_uint2(h2(kv.x, kv.y), h2(kv.z, kv.w));
        *reinterpret_cast<uint2*>(Qh + s * kKS + d4 * 4) = make_uint2(h2(qv.x, qv.y), h2(qv.z, qv.w));
    }
    __syncthreads();

    // ---- Gram: KK = K K^T and QK = Q K^T (64 x 64, contraction 128); warp: m tile w&3, n tiles 4(w>>2)..+3 ----
    const int mt = w & 3, nh = w >> 2;
    float CK[4][4], CQ[4][4];
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int r = 0; r < 4; ++r) { CK[n][r] = 0.f; CQ[n][r] = 0.f; }
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        uint32_t ak[4], aq[4];
        pf::ldsm_x4(pf::smem_addr(Kh + (16 * mt + (lane & 15)) * kKS + 16 * ks + (lane >> 4) * 8), ak);
        pf::ldsm_x4(pf::smem_addr(Qh + (16 * mt + (lane & 15)) * kKS + 16 * ks + (lane >> 4) * 8), aq);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            uint32_t b[4];
            pf::ldsm_x4(pf::smem_addr(Kh + (8 * (4 * nh + 2 * p) + (lane >> 4) * 8 + (lane & 7)) * kKS + 16 * ks + ((lane >> 3) & 1) * 8), b);
            pf::mma16816<false>(CK[2 * p], ak, b[0], b[1]);
            pf::mma16816<false>(CK[2 * p + 1], ak, b[2], b[3]);
            pf::mma16816<false>(CQ[2 * p], aq, b[0], b[1]);
            pf::mma16816<false>(CQ[2 * p + 1], aq, b[2], b[3]);
        }
    }
    // Q operand of the chain (once per k-head): blocked B (N = 64 s', K = 128 i) straight from the fp16 tile
    {
        uint4* dst = QB + (static_cast<size_t>(c) * 16 + hk) * kQU;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int idx = tid + n * 256;   // 1024 = 8 nb x 4 kp x 32 lanes
            const int ln = idx & 31, kp = (idx >> 5) & 3, nb = idx >> 7;
            const int gg = ln >> 2, tt = ln & 3;
            const __half* row = Qh + (nb * 8 + gg) * kKS + 32 * kp + 2 * tt;
            uint4 o;
            o.x = *reinterpret_cast<const uint32_t*>(row);
            o.y = *reinterpret_cast<const uint32_t*>(row + 8);
            o.z = *reinterpret_cast<const uint32_t*>(row + 16);
            o.w = *reinterpret_cast<const uint32_t*>(row + 24);
            dst[idx] = o;
        }
    }
    __syncthreads();   // Qh is dead: Af aliases it

    for (int hh = 0; hh < 2; ++hh) {
        const int h = 2 * hk + hh;
        const size_t cb = static_cast<size_t>(c) * kHv + h;
        // ---- gate / beta / cumulative decay (fp32 warp scan: |G| differences are only ever used through exp) ----
        {
            float gv = 0.0f;
            if (tid < 64) {
                const int t = tb + tid;
                const bool v = t < T;
                gv = v ? gate[static_cast<size_t>(t) * kHv + h] : 0.0f;
                bt[tid] = v ? beta[static_cast<size_t>(t) * kHv + h] : 0.0f;
                for (int off = 1; off < 32; off <<= 1) {
                    const float n = __shfl_up_sync(0xffffffffu, gv, off);
                    if (lane >= off) gv += n;
                }
                if (tid == 31) gc[64 + 0] = gv;   // warp-0 total, read by warp 1 (gc has 64 + 1 slots)
            }
            __syncthreads();
            if (tid < 64) {
                if (tid >= 32) gv += gc[64];
                gc[tid] = gv;
            }
            __syncthreads();
            if (tid < 64) {
                const float gm = __expf(gc[tid]);
                gmS[tid] = gm;
                gamb[cb * kGamF + tid] = gm;
                dec[tid] = __expf(gc[63] - gc[tid]);
            }
        }
        // ---- A (fp32, strictly lower) and M (fp16, lower incl. diagonal) from the Gram tiles ----
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int s = 16 * mt + g + ((r & 2) ? 8 : 0);
                const int rr = 8 * (4 * nh + n) + 2 * t4 + (r & 1);
                float a = 0.f, mm = 0.f;
                if (rr <= s) {
                    const float dg = __expf(gc[s] - gc[rr]);
                    mm = dg * CQ[n][r];
                    if (rr < s) a = bt[s] * dg * CK[n][r];
                }
                Af[s * kAS + rr] = a;
                M16[s * kMS + rr] = __float2half_rn(mm);
            }
        __syncthreads();
        // ---- X = (I + A)^-1 (unit lower triangular), one column per thread; writes the fp16 operands directly ----
        if (tid < 64) {   // column cc of X = (I + A)^-1: x[s] = [s == cc] - sum_{r < s} A[s][r] x[r]  (x[r] = 0 for r < cc)
            const int cc = tid;
            float x[64];
#pragma unroll
            for (int sidx = 0; sidx < 64; ++sidx) {
                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
                for (int r0 = 0; r0 < sidx; r0 += 4) {
                    const float4 av = *reinterpret_cast<const float4*>(Af + sidx * kAS + r0);
                    a0 = fmaf(av.x, x[r0], a0);
                    if (r0 + 1 < sidx) a1 = fmaf(av.y, x[r0 + 1], a1);
                    if (r0 + 2 < sidx) a2 = fmaf(av.z, x[r0 + 2], a2);
                    if (r0 + 3 < sidx) a3 = fmaf(av.w, x[r0 + 3], a3);
                }
                x[sidx] = (sidx == cc ? 1.0f : 0.0f) - ((a0 + a1) + (a2 + a3));
            }
#pragma unroll
            for (int sidx = 0; sidx < 64; sidx += 2) {
                *reinterpret_cast<uint32_t*>(XT16 + cc * kMS + sidx) = h2(x[sidx], x[sidx + 1]);
                *reinterpret_cast<uint32_t*>(XD16 + cc * kMS + sidx) = h2(x[sidx] * dec[sidx], x[sidx + 1] * dec[sidx + 1]);
            }
        }
        __syncthreads();
        // ---- P = M X diag(beta): rows s (m tile mt), columns c' (n tiles 4nh..+3); contraction r <= s ----
        {
            float CP[4][4];
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int r = 0; r < 4; ++r) CP[n][r] = 0.f;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                if (ks <= mt) {
                    uint32_t a[4];
                    pf::ldsm_x4(pf::smem_addr(M16 + (16 * mt + (lane & 15)) * kMS + 16 * ks + (lane >> 4) * 8), a);
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        uint32_t b[4];
                        pf::ldsm_x4(pf::smem_addr(XT16 + (8 * (4 * nh + 2 * p) + (lane >> 4) * 8 + (lane & 7)) * kMS + 16 * ks + ((lane >> 3) & 1) * 8), b);
                        pf::mma16816<false>(CP[2 * p], a, b[0], b[1]);
                        pf::mma16816<false>(CP[2 * p + 1], a, b[2], b[3]);
                    }
                }
            }
            // blocked B store: rows nb = 2mt (c0,c1) / 2mt+1 (c2,c3); k = c' -> kp = nh
            float bb[4][2];
#pragma unroll
            for (int n = 0; n < 4; ++n) { bb[n][0] = bt[8 * (4 * nh + n) + 2 * t4]; bb[n][1] = bt[8 * (4 * nh + n) + 2 * t4 + 1]; }
            uint4 o0, o1;
            o0.x = h2(CP[0][0] * bb[0][0], CP[0][1] * bb[0][1]); o0.y = h2(CP[1][0] * bb[1][0], CP[1][1] * bb[1][1]);
            o0.z = h2(CP[2][0] * bb[2][0], CP[2][1] * bb[2][1]); o0.w = h2(CP[3][0] * bb[3][0], CP[3][1] * bb[3][1]);
            o1.x = h2(CP[0][2] * bb[0][0], CP[0][3] * bb[0][1]); o1.y = h2(CP[1][2] * bb[1][0], CP[1][3] * bb[1][1]);
            o1.z = h2(CP[2][2] * bb[2][0], CP[2][3] * bb[2][1]); o1.w = h2(CP[3][2] * bb[3][0], CP[3][3] * bb[3][1]);
            uint4* pd = PB + cb * kPU;
            pd[((2 * mt) * 2 + nh) * 32 + lane] = o0;
            pd[((2 * mt + 1) * 2 + nh) * 32 + lane] = o1;
        }
        // ---- Kw^T[i][s] = beta_s sum_r K[r][i] XD[s][r]: rows i (m tile w), all 8 s tiles; contraction r over 4 k16 steps ----
        {
            float CW[8][4];
#pragma unroll
            for (int n = 0; n < 8; ++n)
#pragma unroll
                for (int r = 0; r < 4; ++r) CW[n][r] = 0.f;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t a[4];
                pf::ldsm_x4_trans(pf::smem_addr(Kh + (16 * ks + (lane >> 4) * 8 + (lane & 7)) * kKS + 16 * w + ((lane >> 3) & 1) * 8), a);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t b[4];
                    pf::ldsm_x4(pf::smem_addr(XD16 + (8 * (2 * p) + (lane >> 4) * 8 + (lane & 7)) * kMS + 16 * ks + ((lane >> 3) & 1) * 8), b);
                    pf::mma16816<false>(CW[2 * p], a, b[0], b[1]);
                    pf::mma16816<false>(CW[2 * p + 1], a, b[2], b[3]);
                }
            }
            uint4* wd = KwB + cb * kKwU;
#pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                float sc[4][2];
#pragma unroll
                for (int n = 0; n < 4; ++n) { sc[n][0] = bt[8 * (4 * kp + n) + 2 * t4]; sc[n][1] = bt[8 * (4 * kp + n) + 2 * t4 + 1]; }
                uint4 o0, o1;
                o0.x = h2(CW[4 * kp + 0][0] * sc[0][0], CW[4 * kp + 0][1] * sc[0][1]); o0.y = h2(CW[4 * kp + 1][0] * sc[1][0], CW[4 * kp + 1][1] * sc[1][1]);
                o0.z = h2(CW[4 * kp + 2][0] * sc[2][0], CW[4 * kp + 2][1] * sc[2][1]); o0.w = h2(CW[4 * kp + 3][0] * sc[3][0], CW[4 * kp + 3][1] * sc[3][1]);
                o1.x = h2(CW[4 * kp + 0][2] * sc[0][0], CW[4 * kp + 0][3] * sc[0][1]); o1.y = h2(CW[4 * kp + 1][2] * sc[1][0], CW[4 * kp + 1][3] * sc[1][1]);
                o1.z = h2(CW[4 * kp + 2][2] * sc[2][0], CW[4 * kp + 2][3] * sc[2][1]); o1.w = h2(CW[4 * kp + 3][2] * sc[3][0], CW[4 * kp + 3][3] * sc[3][1]);
                wd[((2 * w) * 2 + kp) * 32 + lane] = o0;
                wd[((2 * w + 1) * 2 + kp) * 32 + lane] = o1;
            }
        }
        // ---- Kg = gam_s K (blocked B: N = 64 s, K = 128 i), from the fp32 source ----
        {
            uint4* kd = KgB + cb * kKgU;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int idx = tid + n * 256;
                const int ln = idx & 31, kp = (idx >> 5) & 3, nb = idx >> 7;
                const int gg = ln >> 2, tt = ln & 3;
                const int s = nb * 8 + gg, t = tb + s;
                const float gs = gmS[s];
                const float* row = qkv + static_cast<size_t>(t) * kQkvStride + 2048 + hk * 128 + 32 * kp + 2 * tt;
                float2 e0 = make_float2(0.f, 0.f), e1 = e0, e2 = e0, e3 = e0;
                if (t < T) {
                    e0 = *reinterpret_cast<const float2*>(row);
                    e1 = *reinterpret_cast<const float2*>(row + 8);
                    e2 = *reinterpret_cast<const float2*>(row + 16);
                    e3 = *reinterpret_cast<const float2*>(row + 24);
                }
                uint4 o;
                o.x = h2(gs * e0.x, gs * e0.y); o.y = h2(gs * e1.x, gs * e1.y); o.z = h2(gs * e2.x, gs * e2.y); o.w = h2(gs * e3.x, gs * e3.y);
                kd[idx] = o;
            }
        }
        __syncthreads();   // the next v-head reuses Af / Xc / M16 / XT16 / XD16 / gc / bt
    }
}

}  // namespace tc

void launch_gdn_chunked(float* state, const float* qkv_act, const float* gate, const float* beta, float* o_out, int T, float* scratch,
                        cudaStream_t stream) {
    const float* qkv = qkv_act;
    using namespace tc;
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(gdn_chain_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kChainSmem));
        cudaFuncSetAttribute(gdn_p1t_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kP1Smem));
        attr = true;
    }
    uint4* KgB = reinterpret_cast<uint4*>(scratch);
    uint4* KwB = KgB + static_cast<size_t>(kBlockChunks) * kHv * kKgU;
    uint4* PB = KwB + static_cast<size_t>(kBlockChunks) * kHv * kKwU;
    uint4* QB = PB + static_cast<size_t>(kBlockChunks) * kHv * kPU;
    float* gam = reinterpret_cast<float*>(QB + static_cast<size_t>(kBlockChunks) * 16 * kQU);
    for (int tok0 = 0; tok0 < T; tok0 += kBlockChunks * kC) {
        const int nch = std::min(kBlockChunks, (T - tok0 + kC - 1) / kC);
        gdn_p1t_kernel<<<dim3(nch, 16), 256, kP1Smem, stream>>>(qkv, gate, beta, tok0, T, KgB, QB, KwB, PB, gam);
        gdn_chain_kernel<<<dim3(4, kHv), 256, kChainSmem, stream>>>(state, qkv, KgB, QB, KwB, PB, gam, o_out, tok0, T, nch);
    }
}
size_t gdn_chunked_scratch_floats() {
    using namespace tc;
    return (static_cast<size_t>(kBlockChunks) * (kHv * (kKgU + kKwU + kPU) + 16 * kQU) * 4) + static_cast<size_t>(kBlockChunks) * kHv * kGamF;
}

}  // namespace bfuzed
