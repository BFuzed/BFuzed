// Prefill GQA attention on tensor cores, grouped over 8 query tokens. See pf_attention.hpp.
//
// Union pass (one CTA per group): the 8 sorted block lists are sorted together and merged into (block, token mask) entries.
// Attention CTA (group, KV head), 4 warps; warp w owns queries 16w..16w+15 (q = token * 8 + head):
//   Q [64][256] hi and lo words in shared memory; two stages of K, V tiles [16 keys][256] (16 B chunks swizzled by row & 7).
//   QK^T: S[16 q][16 k] = Q x K^T;  online softmax per query (keys a token did not select are masked);
//   PV:   O[16 q][256]  = P x V  (P hi + lo, V via ldmatrix.trans); O stays in registers across tiles.
#include "pf_attention.hpp"
#include "pf_attention_pair.hpp"
#include "pf_mma.cuh"
#include "config/engine_config.hpp"
#include "kv/kv_tiers.hpp"
#include "memory/vram_budget.hpp"

#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <utility>
#include <vector>

namespace bfuzed {
namespace pf {
namespace {
constexpr int kG = kAttnGroup;
constexpr int kTile = 16;              // keys per tile (4 blocks); the CTA limit of 99 KB leaves no room for 32
constexpr int kDim = 256;
constexpr int kQ = kG * 8;             // queries per CTA
constexpr int kThreads = 128;
constexpr int kDense = 2048;           // pos + 1 <= kDense: attend every key
constexpr int kEntries = kG * 512;

__device__ __forceinline__ int swz(int row, int chunk) { return row * kDim + ((chunk ^ (row & 7)) << 3); }   // 256-wide rows

// ---------------- union of the group's block lists ----------------
__global__ void __launch_bounds__(256) pf_attn_union_kernel(const int32_t* __restrict__ sel, uint32_t* __restrict__ uni,
                                                            int start_pos, int T) {
    __shared__ uint32_t s_e[kEntries];
    const int g0 = start_pos / kG + blockIdx.x;
    const int tid = threadIdx.x;
    uint32_t* out = uni + static_cast<size_t>(blockIdx.x) * kAttnUnionStride;
    const int p_lo = g0 * kG;
    const int t_lo = p_lo - start_pos > 0 ? p_lo - start_pos : 0;
    const int t_hi = (g0 + 1) * kG - start_pos < T ? (g0 + 1) * kG - start_pos : T;   // exclusive
    const int last_pos = start_pos + t_hi - 1;
    if (last_pos + 1 <= kDense) {   // dense group: every block up to the last position, visible to every token (causality by key)
        const int nb = (last_pos >> 2) + 1;
        if (tid == 0) out[0] = static_cast<uint32_t>(nb);
        for (int b = tid; b < nb; b += 256) out[1 + b] = (static_cast<uint32_t>(b) << 8) | 0xFFu;
        return;
    }
    // entry = block * 8 + token-in-group; invalid = all ones (sorts last)
    for (int i = tid; i < kEntries; i += 256) {
        const int tk = i >> 9, j = i & 511;
        const int t = p_lo + tk - start_pos;
        uint32_t e = 0xFFFFFFFFu;
        if (t >= t_lo && t < t_hi) {
            const int blk = sel[static_cast<size_t>(t) * 512 + j];
            if (blk >= 0) e = static_cast<uint32_t>(blk) * 8u + static_cast<uint32_t>(tk);
        }
        s_e[i] = e;
    }
    __syncthreads();
    // bitonic sort of kEntries (a power of two), ascending
    for (int k = 2; k <= kEntries; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < kEntries / 2; i += 256) {
                const int a = 2 * j * (i / j) + (i % j);
                const int b = a + j;
                const bool up = ((a / k) & 1) == 0;
                const uint32_t x = s_e[a], y = s_e[b];
                if ((x > y) == up) { s_e[a] = y; s_e[b] = x; }
            }
            __syncthreads();
        }
    }
    if (tid == 0) {
        int n = 0;
        uint32_t cur = 0xFFFFFFFFu, mask = 0;
        for (int i = 0; i < kEntries; ++i) {
            const uint32_t e = s_e[i];
            if (e == 0xFFFFFFFFu) break;
            const uint32_t blk = e >> 3;
            if (blk != cur) {
                if (cur != 0xFFFFFFFFu) out[1 + n++] = (cur << 8) | mask;
                cur = blk;
                mask = 0;
            }
            mask |= 1u << (e & 7u);
        }
        if (cur != 0xFFFFFFFFu) out[1 + n++] = (cur << 8) | mask;
        out[0] = static_cast<uint32_t>(n);
    }
}

// 8 consecutive elements (chunk c of 32) of one KV row, as 8 16-bit tensor-core words (exact for every format).
template <int KV>
__device__ __forceinline__ uint4 row_load8(const uint8_t* rp, int c) {
    float f[8];
    if constexpr (KV == KV_FP8) {
        const uint2 u = __ldg(reinterpret_cast<const uint2*>(rp + c * 8));
        const uint32_t w[2] = {u.x, u.y};
#pragma unroll
        for (int i = 0; i < 8; ++i) f[i] = kv_e4m3_to_f32((w[i >> 2] >> ((i & 3) * 8)) & 0xFFu);
    } else {
        const uint32_t u = __ldg(reinterpret_cast<const uint32_t*>(rp + c * 4));
        const float sc = kv_e4m3_to_f32(static_cast<uint32_t>(__ldg(rp + 128 + (c >> 1))));
#pragma unroll
        for (int i = 0; i < 8; ++i) f[i] = kv_e2m1_to_f32((u >> (4 * i)) & 0xFu) * sc;
    }
    uint4 o;
    o.x = kv_bf16_exact(f[0]) | (kv_bf16_exact(f[1]) << 16);
    o.y = kv_bf16_exact(f[2]) | (kv_bf16_exact(f[3]) << 16);
    o.z = kv_bf16_exact(f[4]) | (kv_bf16_exact(f[5]) << 16);
    o.w = kv_bf16_exact(f[6]) | (kv_bf16_exact(f[7]) << 16);
    return o;
}

// Tiered prefill address functor: reads RAM-resident blocks from kv.d_prefill_stage (VRAM!) via d_pf_blk2stg[blk],
// and Hot-KV blocks directly from kv.kv_page_ptr (VRAM!). Guarantees 100% VRAM reads (cp.async.cg legal) in exact selection order.
struct KvAddrPrefillStaged {
    KvView v;
    __device__ __forceinline__ const uint8_t* block_ptr(int layer, int block) const {
        const int pg = block >> 4;
        const int b_blk = kv_block_bytes_of(v.dtype);
        if (v.kv_page_is_ram[static_cast<size_t>(layer) * v.max_pg64 + pg] != 0) {
            const int st_idx = v.d_pf_blk2stg[block];
            return v.d_prefill_stage + static_cast<size_t>(st_idx) * b_blk;
        }
        return v.kv_page_ptr[static_cast<size_t>(layer) * v.max_pg64 + pg]
             + static_cast<size_t>(block & 15) * b_blk;
    }
    __device__ __forceinline__ const uint8_t* k_row(int layer, int pos, int head) const {
        return kv_block_k_row(block_ptr(layer, pos >> 2), v.dtype, pos & 3, head);
    }
    __device__ __forceinline__ const uint8_t* v_row(int layer, int pos, int head) const {
        return kv_block_v_row(block_ptr(layer, pos >> 2), v.dtype, pos & 3, head);
    }
};

// shared memory: Q hi + lo (64 KB) and two stages of K/V tiles (2 x 16 KB), 96 KB of the 99 KB a CTA may have
constexpr size_t kSmemBytes = sizeof(uint16_t) * (2 * kQ * kDim + 2 * 2 * kTile * kDim);

template <int KV, class Addr>
__global__ void __launch_bounds__(kThreads) pf_attention_kernel(Addr kv, int layer, const float* __restrict__ q_rot,
                                                                const float* __restrict__ q_full,
                                                                const uint32_t* __restrict__ uni,
                                                                uint16_t* __restrict__ out, int start_pos, int T,
                                                                int group_offset) {
    constexpr bool BF = kv_smem_is_bf16(KV);
    extern __shared__ __align__(16) uint16_t sm[];
    uint16_t* s_qh = sm;
    uint16_t* s_ql = s_qh + kQ * kDim;
    uint16_t* s_kv = s_ql + kQ * kDim;          // [stage][K | V][kTile][kDim]
    __shared__ const uint8_t* s_kp[2][kTile];
    __shared__ const uint8_t* s_vp[2][kTile];
    __shared__ int s_pos[2][kTile];             // key position (INT_MAX: no key)
    __shared__ uint32_t s_msk[2][kTile];        // tokens of the group that selected the key

    const int g = blockIdx.x;
    const int grp_idx = group_offset + static_cast<int>(blockIdx.y);
    const int g0 = start_pos / kG + grp_idx;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int p_base = g0 * kG;        // position of token 0 of the group (may lie before start_pos)
    const uint32_t* u = uni + static_cast<size_t>(grp_idx) * kAttnUnionStride;
    const int n_blocks = static_cast<int>(u[0]);

    // ---- queries of the group (zero rows for positions outside this call) ----
    for (int c = tid; c < kQ * 32; c += kThreads) {
        const int q = c >> 5, part = c & 31;
        const int t = p_base + (q >> 3) - start_pos;
        uint4 h = make_uint4(0, 0, 0, 0), l = h;
        if (t >= 0 && t < T) {
            const float* qp = q_rot + static_cast<size_t>(t) * 4096 + (g * 8 + (q & 7)) * kDim + part * 8;
            const float4 a = *reinterpret_cast<const float4*>(qp);
            const float4 b = *reinterpret_cast<const float4*>(qp + 4);
            const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            uint16_t hw[8], lw[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) split_hi_lo<BF>(v[i] * 0.0625f, hw[i], lw[i]);
            h = make_uint4(pack16(hw[0], hw[1]), pack16(hw[2], hw[3]), pack16(hw[4], hw[5]), pack16(hw[6], hw[7]));
            l = make_uint4(pack16(lw[0], lw[1]), pack16(lw[2], lw[3]), pack16(lw[4], lw[5]), pack16(lw[6], lw[7]));
        }
        *reinterpret_cast<uint4*>(s_qh + swz(q, part)) = h;
        *reinterpret_cast<uint4*>(s_ql + swz(q, part)) = l;
    }

    // key list of tile ti into stage st (written by 16 threads), then the K/V rows of that stage
    auto keys_of = [&](int ti, int st) {
        if (tid >= kTile) return;
        const int bi = ti * (kTile / 4) + (tid >> 2);
        int pos = 0x7FFFFFFF;
        uint32_t m = 0;
        if (bi < n_blocks) {
            const uint32_t e = u[1 + bi];
            pos = static_cast<int>(e >> 8) * 4 + (tid & 3);
            m = e & 0xFFu;
            if (pos >= start_pos + T) { pos = 0x7FFFFFFF; m = 0; }
        }
        const bool ok = pos != 0x7FFFFFFF;
        s_pos[st][tid] = pos;
        s_msk[st][tid] = m;
        s_kp[st][tid] = ok ? kv.k_row(layer, pos, g) : nullptr;
        s_vp[st][tid] = ok ? kv.v_row(layer, pos, g) : nullptr;
    };
    auto load_rows = [&](int st) {
        uint16_t* s_k = s_kv + st * 2 * kTile * kDim;
        uint16_t* s_v = s_k + kTile * kDim;
#pragma unroll
        for (int i = 0; i < (kTile * 32) / kThreads; ++i) {
            const int c = tid + i * kThreads;
            const int r = c >> 5, part = c & 31;
            const uint8_t* kp = s_kp[st][r];
            const uint8_t* vp = s_vp[st][r];
            if constexpr (KV <= KV_FP16) {
                cp_async16(smem_addr(s_k + swz(r, part)), kp + part * 16, kp != nullptr);
                cp_async16(smem_addr(s_v + swz(r, part)), vp + part * 16, vp != nullptr);
            } else {
                uint4 kk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
                if (kp) { kk = row_load8<KV>(kp, part); vv = row_load8<KV>(vp, part); }
                *reinterpret_cast<uint4*>(s_k + swz(r, part)) = kk;
                *reinterpret_cast<uint4*>(s_v + swz(r, part)) = vv;
            }
        }
        if constexpr (KV <= KV_FP16) cp_async_commit();
    };

    // the two queries this lane holds in the m16 fragments
    const int row0 = warp * 16 + (lane >> 2), row1 = row0 + 8;
    const int tk0 = row0 >> 3, tk1 = row1 >> 3;
    const int pos0 = p_base + tk0, pos1 = p_base + tk1;
    const int t4 = lane & 3;
    float mx0 = -FLT_MAX, mx1 = -FLT_MAX, ls0 = 0.0f, ls1 = 0.0f;
    float acc[32][4];   // O fragments: 16 queries x 256 dims
#pragma unroll
    for (int i = 0; i < 32; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    const int n_tiles = (n_blocks + kTile / 4 - 1) / (kTile / 4);
    keys_of(0, 0);
    __syncthreads();
    load_rows(0);
    for (int ti = 0; ti < n_tiles; ++ti) {
        const int st = ti & 1;
        const bool more = ti + 1 < n_tiles;
        if (more) {                       // prefetch the next tile while this one is computed
            keys_of(ti + 1, st ^ 1);
            __syncthreads();
            load_rows(st ^ 1);
        }
        if constexpr (KV <= KV_FP16) {
            if (more) cp_async_wait<1>();
            else cp_async_wait<0>();
        }
        __syncthreads();
        const uint16_t* s_k = s_kv + st * 2 * kTile * kDim;
        const uint16_t* s_v = s_k + kTile * kDim;

        // ---- S = Q K^T for this warp's 16 queries and the 16 keys ----
        float sc[2][4];
#pragma unroll
        for (int nf = 0; nf < 2; ++nf)
#pragma unroll
            for (int j = 0; j < 4; ++j) sc[nf][j] = 0.0f;
        {
            const int arow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            const int brow = (lane & 7) + (lane >> 4) * 8;
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                uint32_t qh[4], ql[4], b0[4];
                ldsm_x4(smem_addr(s_qh + swz(arow, ks * 2 + (lane >> 4))), qh);
                ldsm_x4(smem_addr(s_ql + swz(arow, ks * 2 + (lane >> 4))), ql);
                ldsm_x4(smem_addr(s_k + swz(brow, ks * 2 + ((lane >> 3) & 1))), b0);
                mma16816<BF>(sc[0], qh, b0[0], b0[1]);
                mma16816<BF>(sc[0], ql, b0[0], b0[1]);
                mma16816<BF>(sc[1], qh, b0[2], b0[3]);
                mma16816<BF>(sc[1], ql, b0[2], b0[3]);
            }
        }
        // ---- masks, per-query max, probabilities ----
        // sc[nf][0], [1] = query row0, keys 8nf + 2 t4, +1; sc[nf][2], [3] = query row1, same keys.
        // This is exactly the A-operand fragment layout of P (queries x keys), so P never touches shared memory.
        float m0 = -FLT_MAX, m1 = -FLT_MAX;
#pragma unroll
        for (int nf = 0; nf < 2; ++nf) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int key = nf * 8 + 2 * t4 + e;
                const int kp = s_pos[st][key];
                const uint32_t km = s_msk[st][key];
                const bool ok0 = ((km >> tk0) & 1u) && kp <= pos0;
                const bool ok1 = ((km >> tk1) & 1u) && kp <= pos1;
                sc[nf][e] = ok0 ? sc[nf][e] : -FLT_MAX;
                sc[nf][2 + e] = ok1 ? sc[nf][2 + e] : -FLT_MAX;
                m0 = fmaxf(m0, sc[nf][e]);
                m1 = fmaxf(m1, sc[nf][2 + e]);
            }
        }
        m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 2));
        m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 2));
        const float nm0 = fmaxf(mx0, m0), nm1 = fmaxf(mx1, m1);
        const float sc0 = (ls0 > 0.0f) ? __expf(mx0 - nm0) : 0.0f;
        const float sc1 = (ls1 > 0.0f) ? __expf(mx1 - nm1) : 0.0f;
        float ps0 = 0.0f, ps1 = 0.0f;
        uint32_t ph[4], pl[4];   // a0 = (row0, keys 0-7), a1 = (row1, 0-7), a2 = (row0, keys 8-15), a3 = (row1, 8-15)
#pragma unroll
        for (int nf = 0; nf < 2; ++nf) {
            const float p00 = (sc[nf][0] > -FLT_MAX) ? __expf(sc[nf][0] - nm0) : 0.0f;
            const float p01 = (sc[nf][1] > -FLT_MAX) ? __expf(sc[nf][1] - nm0) : 0.0f;
            const float p10 = (sc[nf][2] > -FLT_MAX) ? __expf(sc[nf][2] - nm1) : 0.0f;
            const float p11 = (sc[nf][3] > -FLT_MAX) ? __expf(sc[nf][3] - nm1) : 0.0f;
            ps0 += p00 + p01;
            ps1 += p10 + p11;
            uint16_t h0, h1, l0, l1;
            split_hi_lo<BF>(p00, h0, l0);
            split_hi_lo<BF>(p01, h1, l1);
            ph[nf * 2] = pack16(h0, h1);
            pl[nf * 2] = pack16(l0, l1);
            split_hi_lo<BF>(p10, h0, l0);
            split_hi_lo<BF>(p11, h1, l1);
            ph[nf * 2 + 1] = pack16(h0, h1);
            pl[nf * 2 + 1] = pack16(l0, l1);
        }
        ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1);
        ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);
        ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1);
        ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);
        ls0 = ls0 * sc0 + ps0;
        ls1 = ls1 * sc1 + ps1;
        mx0 = nm0;
        mx1 = nm1;

        // ---- O = O * scale + P V ----
#pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            acc[dt][0] *= sc0; acc[dt][1] *= sc0;
            acc[dt][2] *= sc1; acc[dt][3] *= sc1;
        }
        {
            const int vrow = ((lane >> 3) & 1) * 8 + (lane & 7);
#pragma unroll
            for (int dp = 0; dp < 16; ++dp) {   // two n-fragments (16 dims) per transposed load
                uint32_t b[4];
                ldsm_x4_trans(smem_addr(s_v + swz(vrow, dp * 2 + (lane >> 4))), b);
                mma16816<BF>(acc[2 * dp], ph, b[0], b[1]);
                mma16816<BF>(acc[2 * dp], pl, b[0], b[1]);
                mma16816<BF>(acc[2 * dp + 1], ph, b[2], b[3]);
                mma16816<BF>(acc[2 * dp + 1], pl, b[2], b[3]);
            }
        }
        __syncthreads();                    // this stage may now be refilled
    }

    // ---- normalize, gate, store (only tokens of this call) ----
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = r ? row1 : row0;
        const int t = p_base + (row >> 3) - start_pos;
        if (t < 0 || t >= T) continue;
        const int h = g * 8 + (row & 7);
        const float inv = 1.0f / (r ? ls1 : ls0);
        const float* gate = q_full + static_cast<size_t>(t) * 8192 + h * 512 + 256;
        uint16_t* o = out + static_cast<size_t>(t) * 4096 + h * kDim;
#pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            const int d = dt * 8 + 2 * t4;
            const float v0 = acc[dt][2 * r] * inv;
            const float v1 = acc[dt][2 * r + 1] * inv;
            const float2 gv = *reinterpret_cast<const float2*>(gate + d);
            const uint32_t w0 = __bfloat16_as_ushort(__float2bfloat16_rn(v0 * (1.0f / (1.0f + __expf(-gv.x)))));
            const uint32_t w1 = __bfloat16_as_ushort(__float2bfloat16_rn(v1 * (1.0f / (1.0f + __expf(-gv.y)))));
            *reinterpret_cast<uint32_t*>(o + d) = w0 | (w1 << 16);
        }
    }
}

template <int KV, class Addr>
void launch_t(const KvView& kv, int layer, const AttnArgs& a, int group_offset, int n_groups, cudaStream_t stream) {
    Addr ad;
    ad.v = kv;
    const dim3 grid(2, static_cast<unsigned>(n_groups));
    static const bool attr = cudaFuncSetAttribute(pf_attention_kernel<KV, Addr>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                  static_cast<int>(kSmemBytes)) == cudaSuccess;
    (void)attr;
    pf_attention_kernel<KV, Addr><<<grid, kThreads, kSmemBytes, stream>>>(ad, layer, a.q_rot, a.q_full, a.union_ws, a.out_bf16,
                                                                          a.start_pos, a.T, group_offset);
}

template <class Addr>
void launch_a(const KvView& kv, int layer, const AttnArgs& a, int group_offset, int n_groups, cudaStream_t stream) {
    switch (kv.dtype) {
        case KV_BF16: launch_t<KV_BF16, Addr>(kv, layer, a, group_offset, n_groups, stream); break;
        case KV_FP16: launch_t<KV_FP16, Addr>(kv, layer, a, group_offset, n_groups, stream); break;
        case KV_FP8: launch_t<KV_FP8, Addr>(kv, layer, a, group_offset, n_groups, stream); break;
        default: launch_t<KV_NVFP4, Addr>(kv, layer, a, group_offset, n_groups, stream); break;
    }
}

__device__ __forceinline__ int pf_tile_lower_bound(const uint32_t* __restrict__ u, int nb, int n_tiles, uint32_t key) {
    int lo = 0, hi = n_tiles;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        const int last_bi = (mid * 4 + 3 < nb) ? (mid * 4 + 3) : (nb - 1);
        const uint32_t last_blk = u[1 + last_bi] >> 8;
        if (last_blk < key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// Multi-slab tiered prefill attention kernel: processes tiles whose last block lies in [b_lo, b_hi)
// in exact ascending tile order, checkpointing FP32 (mx, ls, acc) in coalesced register layout across slabs.
// Staged/Hot-KV VRAM blocks use cp.async.cg; the <=3 straddling blocks at a slab boundary fall back to plain uint4
// loads (100% legal on mapped pinned RAM). Guarantees 0-ULP bitwise identity with all-VRAM pf_attention_kernel.
template <int KV>
__global__ void __launch_bounds__(kThreads) pf_attention_slab_kernel(KvView kv, int layer, const float* __restrict__ q_rot,
                                                                     const float* __restrict__ q_full,
                                                                     const uint32_t* __restrict__ uni,
                                                                     uint16_t* __restrict__ out, int start_pos, int T,
                                                                     int group_offset, uint32_t b_lo, uint32_t b_hi) {
    constexpr bool BF = kv_smem_is_bf16(KV);
    extern __shared__ __align__(16) uint16_t sm[];
    uint16_t* s_qh = sm;
    uint16_t* s_ql = s_qh + kQ * kDim;
    uint16_t* s_kv = s_ql + kQ * kDim;          // [stage][K | V][kTile][kDim]
    __shared__ const uint8_t* s_kp[2][kTile];
    __shared__ const uint8_t* s_vp[2][kTile];
    __shared__ int s_pos[2][kTile];
    __shared__ uint32_t s_msk[2][kTile];
    __shared__ uint8_t s_ram_direct[2][kTile];
    __shared__ int s_ti_beg, s_ti_end;

    const int g = blockIdx.x;
    const int bg = static_cast<int>(blockIdx.y);
    const int grp_idx = group_offset + bg;
    const int g0 = start_pos / kG + grp_idx;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int p_base = g0 * kG;
    const uint32_t* u = uni + static_cast<size_t>(grp_idx) * kAttnUnionStride;
    const int n_blocks = static_cast<int>(u[0]);
    const int n_tiles = (n_blocks + kTile / 4 - 1) / (kTile / 4);

    if (tid == 0) {
        s_ti_beg = (b_lo == 0u) ? 0 : pf_tile_lower_bound(u, n_blocks, n_tiles, b_lo);
        s_ti_end = (b_hi == 0xFFFFFFFFu) ? n_tiles : pf_tile_lower_bound(u, n_blocks, n_tiles, b_hi);
    }
    __syncthreads();
    const int ti_beg = s_ti_beg;
    const int ti_end = s_ti_end;
    if (ti_beg >= ti_end) return;

    // ---- queries of the group ----
    for (int c = tid; c < kQ * 32; c += kThreads) {
        const int q = c >> 5, part = c & 31;
        const int t = p_base + (q >> 3) - start_pos;
        uint4 h = make_uint4(0, 0, 0, 0), l = h;
        if (t >= 0 && t < T) {
            const float* qp = q_rot + static_cast<size_t>(t) * 4096 + (g * 8 + (q & 7)) * kDim + part * 8;
            const float4 a = *reinterpret_cast<const float4*>(qp);
            const float4 b = *reinterpret_cast<const float4*>(qp + 4);
            const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            uint16_t hw[8], lw[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) split_hi_lo<BF>(v[i] * 0.0625f, hw[i], lw[i]);
            h = make_uint4(pack16(hw[0], hw[1]), pack16(hw[2], hw[3]), pack16(hw[4], hw[5]), pack16(hw[6], hw[7]));
            l = make_uint4(pack16(lw[0], lw[1]), pack16(lw[2], lw[3]), pack16(lw[4], lw[5]), pack16(lw[6], lw[7]));
        }
        *reinterpret_cast<uint4*>(s_qh + swz(q, part)) = h;
        *reinterpret_cast<uint4*>(s_ql + swz(q, part)) = l;
    }

    const int b_blk = kv_block_bytes_of(KV);
    const uint8_t* pg_is_ram = kv.kv_page_is_ram + static_cast<size_t>(layer) * kv.max_pg64;
    const uint8_t* const* pg_ptrs = kv.kv_page_ptr + static_cast<size_t>(layer) * kv.max_pg64;

    auto keys_of = [&](int ti, int st) {
        if (tid >= kTile) return;
        const int bi = ti * (kTile / 4) + (tid >> 2);
        int pos = 0x7FFFFFFF;
        uint32_t m = 0;
        if (bi < n_blocks) {
            const uint32_t e = u[1 + bi];
            pos = static_cast<int>(e >> 8) * 4 + (tid & 3);
            m = e & 0xFFu;
            if (pos >= start_pos + T) { pos = 0x7FFFFFFF; m = 0; }
        }
        const bool ok = pos != 0x7FFFFFFF;
        s_pos[st][tid] = pos;
        s_msk[st][tid] = m;
        if (ok) {
            const int blk = pos >> 2;
            const int pg = blk >> 4;
            const uint8_t* bp = nullptr;
            uint8_t is_direct = 0;
            if (pg_is_ram[pg] != 0) {
                const int st_idx = kv.d_pf_blk2stg[blk];
                if (st_idx >= 0) {
                    bp = kv.d_prefill_stage + static_cast<size_t>(st_idx) * b_blk;
                } else {
                    bp = pg_ptrs[pg] + static_cast<size_t>(blk & 15) * b_blk;
                    is_direct = 1;
                }
            } else {
                bp = pg_ptrs[pg] + static_cast<size_t>(blk & 15) * b_blk;
            }
            s_kp[st][tid] = kv_block_k_row(bp, KV, pos & 3, g);
            s_vp[st][tid] = kv_block_v_row(bp, KV, pos & 3, g);
            s_ram_direct[st][tid] = is_direct;
        } else {
            s_kp[st][tid] = nullptr;
            s_vp[st][tid] = nullptr;
            s_ram_direct[st][tid] = 0;
        }
    };
    auto load_rows = [&](int st) {
        uint16_t* s_k = s_kv + st * 2 * kTile * kDim;
        uint16_t* s_v = s_k + kTile * kDim;
#pragma unroll
        for (int i = 0; i < (kTile * 32) / kThreads; ++i) {
            const int c = tid + i * kThreads;
            const int r = c >> 5, part = c & 31;
            const uint8_t* kp = s_kp[st][r];
            const uint8_t* vp = s_vp[st][r];
            if constexpr (KV <= KV_FP16) {
                if (kp != nullptr && s_ram_direct[st][r] != 0) {
                    *reinterpret_cast<uint4*>(s_k + swz(r, part)) = *reinterpret_cast<const uint4*>(kp + part * 16);
                    *reinterpret_cast<uint4*>(s_v + swz(r, part)) = *reinterpret_cast<const uint4*>(vp + part * 16);
                } else {
                    cp_async16(smem_addr(s_k + swz(r, part)), kp + part * 16, kp != nullptr);
                    cp_async16(smem_addr(s_v + swz(r, part)), vp + part * 16, vp != nullptr);
                }
            } else {
                uint4 kk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
                if (kp) { kk = row_load8<KV>(kp, part); vv = row_load8<KV>(vp, part); }
                *reinterpret_cast<uint4*>(s_k + swz(r, part)) = kk;
                *reinterpret_cast<uint4*>(s_v + swz(r, part)) = vv;
            }
        }
        if constexpr (KV <= KV_FP16) cp_async_commit();
    };

    const int row0 = warp * 16 + (lane >> 2), row1 = row0 + 8;
    const int tk0 = row0 >> 3, tk1 = row1 >> 3;
    const int pos0 = p_base + tk0, pos1 = p_base + tk1;
    const int t4 = lane & 3;

    const size_t cta_slot = static_cast<size_t>(bg) * 2ull + static_cast<size_t>(g);
    float4* acc_base = reinterpret_cast<float4*>(kv.d_pf_acc) + cta_slot * (32ull * kThreads);
    float4* ml_base = reinterpret_cast<float4*>(kv.d_pf_ml) + cta_slot * kThreads;

    float mx0, mx1, ls0, ls1;
    float acc[32][4];
    if (ti_beg == 0) {
        mx0 = -FLT_MAX; mx1 = -FLT_MAX; ls0 = 0.0f; ls1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    } else {
        const float4 ml = ml_base[tid];
        mx0 = ml.x; ls0 = ml.y; mx1 = ml.z; ls1 = ml.w;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float4 v = acc_base[static_cast<size_t>(i) * kThreads + tid];
            acc[i][0] = v.x; acc[i][1] = v.y; acc[i][2] = v.z; acc[i][3] = v.w;
        }
    }

    keys_of(ti_beg, 0);
    __syncthreads();
    load_rows(0);
    for (int ti = ti_beg; ti < ti_end; ++ti) {
        const int st = (ti - ti_beg) & 1;
        const bool more = ti + 1 < ti_end;
        if (more) {
            keys_of(ti + 1, st ^ 1);
            __syncthreads();
            load_rows(st ^ 1);
        }
        if constexpr (KV <= KV_FP16) {
            if (more) cp_async_wait<1>();
            else cp_async_wait<0>();
        }
        __syncthreads();
        const uint16_t* s_k = s_kv + st * 2 * kTile * kDim;
        const uint16_t* s_v = s_k + kTile * kDim;

        float sc[2][4];
#pragma unroll
        for (int nf = 0; nf < 2; ++nf)
#pragma unroll
            for (int j = 0; j < 4; ++j) sc[nf][j] = 0.0f;
        {
            const int arow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            const int brow = (lane & 7) + (lane >> 4) * 8;
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                uint32_t qh[4], ql[4], b0[4];
                ldsm_x4(smem_addr(s_qh + swz(arow, ks * 2 + (lane >> 4))), qh);
                ldsm_x4(smem_addr(s_ql + swz(arow, ks * 2 + (lane >> 4))), ql);
                ldsm_x4(smem_addr(s_k + swz(brow, ks * 2 + ((lane >> 3) & 1))), b0);
                mma16816<BF>(sc[0], qh, b0[0], b0[1]);
                mma16816<BF>(sc[0], ql, b0[0], b0[1]);
                mma16816<BF>(sc[1], qh, b0[2], b0[3]);
                mma16816<BF>(sc[1], ql, b0[2], b0[3]);
            }
        }
        float m0 = -FLT_MAX, m1 = -FLT_MAX;
#pragma unroll
        for (int nf = 0; nf < 2; ++nf) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int key = nf * 8 + 2 * t4 + e;
                const int kp = s_pos[st][key];
                const uint32_t km = s_msk[st][key];
                const bool ok0 = ((km >> tk0) & 1u) && kp <= pos0;
                const bool ok1 = ((km >> tk1) & 1u) && kp <= pos1;
                sc[nf][e] = ok0 ? sc[nf][e] : -FLT_MAX;
                sc[nf][2 + e] = ok1 ? sc[nf][2 + e] : -FLT_MAX;
                m0 = fmaxf(m0, sc[nf][e]);
                m1 = fmaxf(m1, sc[nf][2 + e]);
            }
        }
        m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 2));
        m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 2));
        const float nm0 = fmaxf(mx0, m0), nm1 = fmaxf(mx1, m1);
        const float sc0 = (ls0 > 0.0f) ? __expf(mx0 - nm0) : 0.0f;
        const float sc1 = (ls1 > 0.0f) ? __expf(mx1 - nm1) : 0.0f;
        float ps0 = 0.0f, ps1 = 0.0f;
        uint32_t ph[4], pl[4];
#pragma unroll
        for (int nf = 0; nf < 2; ++nf) {
            const float p00 = (sc[nf][0] > -FLT_MAX) ? __expf(sc[nf][0] - nm0) : 0.0f;
            const float p01 = (sc[nf][1] > -FLT_MAX) ? __expf(sc[nf][1] - nm0) : 0.0f;
            const float p10 = (sc[nf][2] > -FLT_MAX) ? __expf(sc[nf][2] - nm1) : 0.0f;
            const float p11 = (sc[nf][3] > -FLT_MAX) ? __expf(sc[nf][3] - nm1) : 0.0f;
            ps0 += p00 + p01;
            ps1 += p10 + p11;
            uint16_t h0, h1, l0, l1;
            split_hi_lo<BF>(p00, h0, l0);
            split_hi_lo<BF>(p01, h1, l1);
            ph[nf * 2] = pack16(h0, h1);
            pl[nf * 2] = pack16(l0, l1);
            split_hi_lo<BF>(p10, h0, l0);
            split_hi_lo<BF>(p11, h1, l1);
            ph[nf * 2 + 1] = pack16(h0, h1);
            pl[nf * 2 + 1] = pack16(l0, l1);
        }
        ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1);
        ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);
        ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1);
        ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);
        ls0 = ls0 * sc0 + ps0;
        ls1 = ls1 * sc1 + ps1;
        mx0 = nm0;
        mx1 = nm1;

#pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            acc[dt][0] *= sc0; acc[dt][1] *= sc0;
            acc[dt][2] *= sc1; acc[dt][3] *= sc1;
        }
        {
            const int vrow = ((lane >> 3) & 1) * 8 + (lane & 7);
#pragma unroll
            for (int dp = 0; dp < 16; ++dp) {
                uint32_t b[4];
                ldsm_x4_trans(smem_addr(s_v + swz(vrow, dp * 2 + (lane >> 4))), b);
                mma16816<BF>(acc[2 * dp], ph, b[0], b[1]);
                mma16816<BF>(acc[2 * dp], pl, b[0], b[1]);
                mma16816<BF>(acc[2 * dp + 1], ph, b[2], b[3]);
                mma16816<BF>(acc[2 * dp + 1], pl, b[2], b[3]);
            }
        }
        __syncthreads();
    }

    if (ti_end < n_tiles) {
        ml_base[tid] = make_float4(mx0, ls0, mx1, ls1);
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            acc_base[static_cast<size_t>(i) * kThreads + tid] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
        }
        return;
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = r ? row1 : row0;
        const int t = p_base + (row >> 3) - start_pos;
        if (t < 0 || t >= T) continue;
        const int h = g * 8 + (row & 7);
        const float inv = 1.0f / (r ? ls1 : ls0);
        const float* gate = q_full + static_cast<size_t>(t) * 8192 + h * 512 + 256;
        uint16_t* o = out + static_cast<size_t>(t) * 4096 + h * kDim;
#pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            const int d = dt * 8 + 2 * t4;
            const float v0 = acc[dt][2 * r] * inv;
            const float v1 = acc[dt][2 * r + 1] * inv;
            const float2 gv = *reinterpret_cast<const float2*>(gate + d);
            const uint32_t w0 = __bfloat16_as_ushort(__float2bfloat16_rn(v0 * (1.0f / (1.0f + __expf(-gv.x)))));
            const uint32_t w1 = __bfloat16_as_ushort(__float2bfloat16_rn(v1 * (1.0f / (1.0f + __expf(-gv.y)))));
            *reinterpret_cast<uint32_t*>(o + d) = w0 | (w1 << 16);
        }
    }
}

template <int KV>
void launch_slab_t(const KvView& kv, int layer, const AttnArgs& a, int group_offset, int n_bg,
                   uint32_t b_lo, uint32_t b_hi, cudaStream_t stream) {
    const dim3 grid(2, static_cast<unsigned>(n_bg));
    static const bool attr = cudaFuncSetAttribute(pf_attention_slab_kernel<KV>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                  static_cast<int>(kSmemBytes)) == cudaSuccess;
    (void)attr;
    pf_attention_slab_kernel<KV><<<grid, kThreads, kSmemBytes, stream>>>(
        kv, layer, a.q_rot, a.q_full, a.union_ws, a.out_bf16, a.start_pos, a.T, group_offset, b_lo, b_hi);
}

void launch_slab_a(const KvView& kv, int layer, const AttnArgs& a, int group_offset, int n_bg,
                   uint32_t b_lo, uint32_t b_hi, cudaStream_t stream) {
    switch (kv.dtype) {
        case KV_BF16: launch_slab_t<KV_BF16>(kv, layer, a, group_offset, n_bg, b_lo, b_hi, stream); break;
        case KV_FP16: launch_slab_t<KV_FP16>(kv, layer, a, group_offset, n_bg, b_lo, b_hi, stream); break;
        case KV_FP8: launch_slab_t<KV_FP8>(kv, layer, a, group_offset, n_bg, b_lo, b_hi, stream); break;
        default: launch_slab_t<KV_NVFP4>(kv, layer, a, group_offset, n_bg, b_lo, b_hi, stream); break;
    }
}

}  // namespace

void launch_attention_ex(const KvView& kv, bool paged, int layer, const AttnArgs& a, cudaStream_t stream, int* out_subtiles) {
    if (out_subtiles) *out_subtiles = 0;
    if (a.T <= 0) return;
    const int n_groups = attn_groups(a.start_pos, a.T);
    pf_attn_union_kernel<<<n_groups, 256, 0, stream>>>(a.sel, a.union_ws, a.start_pos, a.T);

    const bool tiered_ram = paged && kv.is_tiered() && kv.d_prefill_stage != nullptr &&
                            (kv.host_has_ram == nullptr || *kv.host_has_ram);
    // Keys and values each in a form of their own have their own kernel. It reads bf16, fp8 and nvfp4 on both sides as well, with the same bits and faster; the kernels here serve callers
    // that lend no scratch.
    if (kv_is_pair(kv.dtype) || (paged && kv.is_tiered() && kv.dtype != KV_FP16 && a.words_tokens > 0)) {
        const int rounds = launch_attention_pair(kv, tiered_ram, layer, a, stream);
        if (out_subtiles) *out_subtiles = rounds;
        return;
    }
    if (!tiered_ram) {
        if (paged) launch_a<KvAddrPaged>(kv, layer, a, 0, n_groups, stream);
        else launch_a<KvAddrLegacy>(kv, layer, a, 0, n_groups, stream);
        if (out_subtiles) *out_subtiles = 1;
        return;
    }

    // Tiered RAM path (KV-slab tiling): process groups in large macro-batches (pf_acc_groups = 512..1024 -> 1024..2048 CTAs),
    // staging each unique RAM block ONCE per batch in ascending block-ID slabs of <= stage_cap blocks (48 MiB).
    const uint64_t b_blk = static_cast<uint64_t>(kv_block_bytes_layer_host(kv.dtype));
    const uint32_t stage_cap = static_cast<uint32_t>(kv.prefill_stage_bytes / b_blk);
    const int max_bg = kv.pf_acc_groups > 0 ? kv.pf_acc_groups : 64;
    const size_t meta_bytes = static_cast<size_t>(2 + 2 * kMaxPfSlabs) * sizeof(uint32_t);

    int total_slabs = 0;

    for (int gb_beg = 0; gb_beg < n_groups; gb_beg += max_bg) {
        const int n_bg = std::min(max_bg, n_groups - gb_beg);
        launch_pf_plan_slabs(kv, layer, a.union_ws, kAttnUnionStride, gb_beg, n_bg, stage_cap, stream);
        cudaMemcpyAsync(kv.h_pf_slab_meta, kv.d_pf_slab_meta, meta_bytes, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        const uint32_t n_slabs = kv.h_pf_slab_meta[0];
        const uint32_t* off_arr = kv.h_pf_slab_meta + 1;
        const uint32_t* hi_arr = kv.h_pf_slab_meta + 2 + kMaxPfSlabs;

        if (n_slabs == 0u) {
            launch_a<KvAddrPaged>(kv, layer, a, gb_beg, n_bg, stream);
            ++total_slabs;
        } else if (n_slabs == 1u) {
            const uint32_t o0 = off_arr[0], o1 = off_arr[1];
            launch_pf_stage_slab(kv, layer, o0, o1, stream);
            launch_a<KvAddrPrefillStaged>(kv, layer, a, gb_beg, n_bg, stream);
            launch_pf_clear_slab(kv, o0, o1, stream);
            ++total_slabs;
        } else {
            for (uint32_t s = 0u; s < n_slabs; ++s) {
                const uint32_t o0 = off_arr[s], o1 = off_arr[s + 1];
                const uint32_t b_lo = (s == 0u) ? 0u : hi_arr[s - 1];
                const uint32_t b_hi = (s + 1u < n_slabs) ? hi_arr[s] : 0xFFFFFFFFu;
                launch_pf_stage_slab(kv, layer, o0, o1, stream);
                launch_slab_a(kv, layer, a, gb_beg, n_bg, b_lo, b_hi, stream);
                launch_pf_clear_slab(kv, o0, o1, stream);
                ++total_slabs;
            }
        }
    }
    if (out_subtiles) *out_subtiles = total_slabs;
}

void launch_attention(const KvView& kv, bool paged, int layer, const AttnArgs& a, cudaStream_t stream) {
    launch_attention_ex(kv, paged, layer, a, stream, nullptr);
}

}  // namespace pf
}  // namespace bfuzed
