#include "prefill_moe.hpp"
#include "window/expert_q_loader.cuh"
#include "window/x2_base.cuh"   // the trellis decode (bz::trellis: tile layout, bit windows, MUL1 codebook) of the EXL3 blobs

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace bfuzed {
namespace {
constexpr int kE = 256;
constexpr uint32_t kPageVals = 1024u;
constexpr uint32_t kGuPages = (1024u * 2048u) / 1024u;
constexpr uint32_t kDnPages = (2048u * 512u) / 1024u;

// ---- routing: per-expert counts / scan / deterministic compaction (token-ascending within expert) ----
__global__ void __launch_bounds__(256) pfm_count_kernel(const int32_t* __restrict__ top_ids, int P,
                                                        int32_t* __restrict__ counts) {
    const int e = blockIdx.x;
    int c = 0;
    for (int i = threadIdx.x; i < P; i += 256) c += (top_ids[i] == e);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) c += __shfl_down_sync(0xFFFFFFFFu, c, o);
    __shared__ int s[8];
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = c;
    __syncthreads();
    if (threadIdx.x == 0) {
        int t = 0;
        for (int w = 0; w < 8; ++w) t += s[w];
        counts[e] = t;
    }
}

__global__ void pfm_scan_kernel(const int32_t* __restrict__ counts, int32_t* __restrict__ offsets) {
    __shared__ int s[kE];
    const int t = threadIdx.x;
    s[t] = counts[t];
    __syncthreads();
    if (t == 0) {
        int a = 0;
        for (int e = 0; e < kE; ++e) { const int c = s[e]; s[e] = a; a += c; }
        offsets[kE] = a;
    }
    __syncthreads();
    offsets[t] = s[t];
}

__global__ void __launch_bounds__(256) pfm_compact_kernel(const int32_t* __restrict__ top_ids,
                                                          const float* __restrict__ top_w, int P,
                                                          const int32_t* __restrict__ offsets,
                                                          int32_t* __restrict__ row_tok,
                                                          float* __restrict__ row_w,
                                                          int32_t* __restrict__ slot_of) {
    const int e = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    __shared__ int wcnt[8];
    int base = offsets[e];
    for (int i0 = 0; i0 < P; i0 += 256) {
        const int i = i0 + threadIdx.x;
        const bool f = (i < P) && (top_ids[i] == e);
        const unsigned m = __ballot_sync(0xFFFFFFFFu, f);
        if (lane == 0) wcnt[warp] = __popc(m);
        __syncthreads();
        int pre = 0, tot = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int c = wcnt[w];
            if (w < warp) pre += c;
            tot += c;
        }
        if (f) {
            const int r = base + pre + __popc(m & ((1u << lane) - 1u));
            row_tok[r] = i >> 3;
            row_w[r] = top_w[i];
            slot_of[i] = r;
        }
        base += tot;
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) pfm_gather_kernel(const uint16_t* __restrict__ x,
                                                         const int32_t* __restrict__ row_tok, int r0,
                                                         uint16_t* __restrict__ xg) {
    const int r = r0 + blockIdx.x;
    const int t = row_tok[r];
    const uint4* s = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * 2048);
    uint4* d = reinterpret_cast<uint4*>(xg + static_cast<size_t>(blockIdx.x) * 2048);
    d[threadIdx.x] = s[threadIdx.x];
}

__global__ void __launch_bounds__(256) pfm_silu_kernel(const float* __restrict__ gu, uint16_t* __restrict__ mid,
                                                       int rows) {
    // one block per row, 256 threads x 2 outputs
    const int r = blockIdx.x;
    const float* g = gu + static_cast<size_t>(r) * 1024;
    uint16_t* o = mid + static_cast<size_t>(r) * 512;
    const int c = threadIdx.x * 2;
    const float2 gv = *reinterpret_cast<const float2*>(g + c);
    const float2 uv = *reinterpret_cast<const float2*>(g + 512 + c);
    const float a = gv.x / (1.0f + __expf(-gv.x)) * uv.x;
    const float b = gv.y / (1.0f + __expf(-gv.y)) * uv.y;
    const uint32_t ra = __bfloat16_as_ushort(__float2bfloat16_rn(a));
    const uint32_t rb = __bfloat16_as_ushort(__float2bfloat16_rn(b));
    *reinterpret_cast<uint32_t*>(o + c) = ra | (rb << 16);
}

// ---- TENSOR_DICT_3B page decode (same format/logic as bfuzed_decompress_kernel) ----
__device__ __forceinline__ uint32_t bf16_word(uint32_t sm, uint32_t e) {
    return (sm & 0x7Fu) | ((e & 0xFFu) << 7) | ((sm & 0x80u) << 8);
}
__device__ __forceinline__ uint32_t ld32_u8(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint2 ld64_u8(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }
__device__ __forceinline__ uint32_t id3_at(const uint32_t (&w)[3], int j) {
    const int bo = j * 3;
    const int wi = bo >> 5;
    const int sh = bo & 31;
    const uint32_t lo = w[wi];
    const uint32_t hi = (wi + 1 < 3) ? w[wi + 1] : 0u;
    return __funnelshift_r(lo, hi, sh) & 7u;
}

__device__ __forceinline__ void decode_page(const uint8_t* __restrict__ blob, uint32_t n_pages, uint32_t page,
                                            uint16_t* __restrict__ out_bf16, uint32_t lane) {
    const uint32_t top0_3 = *reinterpret_cast<const uint32_t*>(blob + 0);
    const uint32_t top4_7 = *reinterpret_cast<const uint32_t*>(blob + 4);
    const uint32_t* offsets = reinterpret_cast<const uint32_t*>(blob + 16);
    const uint32_t hdr_and_off = 16u + (n_pages + 1u) * 4u;
    const uint8_t* pages_base = blob + ((hdr_and_off + 15u) & ~15u);
    const uint8_t* pg = pages_base + offsets[page];
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(out_bf16 + static_cast<size_t>(page) * kPageVals + 32u * lane);

    uint4* dst128 = reinterpret_cast<uint4*>(dst32);   // 4 stores of 16 B per lane: 4x fewer transactions than 16 words
    if (pg[0] == 0u) {
        const uint8_t* rp = pg + 8u + 64u * lane;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint2 a = ld64_u8(rp + 16 * i), b = ld64_u8(rp + 16 * i + 8);
            dst128[i] = make_uint4(a.x, a.y, b.x, b.y);
        }
        return;
    }
    uint32_t sm[8];
    const uint8_t* qp = pg + 8u + 32u * lane;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint2 v = ld64_u8(qp + 8 * i);
        sm[2 * i] = v.x;
        sm[2 * i + 1] = v.y;
    }
    uint32_t idw[3];
    const uint8_t* ip = pg + 1032u + 12u * lane;
    idw[0] = ld32_u8(ip);
    idw[1] = ld32_u8(ip + 4);
    idw[2] = ld32_u8(ip + 8);
    uint32_t cnt = 0u;
#pragma unroll
    for (int j = 0; j < 32; ++j) cnt += (id3_at(idw, j) == 7u);
    uint32_t scan = cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t t = __shfl_up_sync(0xFFFFFFFFu, scan, off);
        if (lane >= static_cast<uint32_t>(off)) scan += t;
    }
    uint32_t rank = scan - cnt;
    const uint8_t* ex = pg + 1416u;
    uint32_t out_w[16];
#pragma unroll
    for (int j = 0; j < 32; j += 2) {
        uint32_t pair = 0u;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t id = id3_at(idw, j + h);
            const uint32_t ee = (id == 7u) ? static_cast<uint32_t>(ex[rank++]) : (__byte_perm(top0_3, top4_7, id) & 0xFFu);
            const uint32_t smb = (sm[(j + h) >> 2] >> (8 * ((j + h) & 3))) & 0xFFu;
            pair |= bf16_word(smb, ee) << (16 * h);
        }
        out_w[j >> 1] = pair;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) dst128[i] = make_uint4(out_w[4 * i], out_w[4 * i + 1], out_w[4 * i + 2], out_w[4 * i + 3]);
}

// grid (256, n, 2): z=0 gate_up (2048 pages), z=1 down (1024 pages); 8 pages (warps) per block
__launch_bounds__(256, 2)
__global__ void pfm_decode_kernel(PfmDecodeJob job, uint16_t* __restrict__ out_gu, uint16_t* __restrict__ out_dn) {
    const int j = blockIdx.y;
    const bool dn = (blockIdx.z != 0);
    const uint32_t n_pages = dn ? kDnPages : kGuPages;
    const uint32_t page = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (page >= n_pages) return;
    const uint8_t* blob = dn ? job.dn[j] : job.gu[j];
    uint16_t* out = dn ? (out_dn + static_cast<size_t>(j) * (2048u * 512u))
                       : (out_gu + static_cast<size_t>(j) * (1024u * 2048u));
    decode_page(blob, n_pages, page, out, threadIdx.x & 31u);
}

// ---- quantized-level experts (file codec 5): one warp = one 1024-weight unit (16 rows x 64 columns) -> row-major BF16 through the SAME decode as the
// expert kernels (window/expert_q_loader.cuh); a lossless (mode 2) matrix is a Dict3B blob after the 272-byte header -> decode_page.
constexpr uint32_t kQRowWords = 36u;   // staged row stride in words (conflict-free fragment stores: 4 * row + word covers all 32 banks)

// grid (256, n, 2): z=0 gate_up (2048 units), z=1 down (1024 units); 8 units (warps) per block
__launch_bounds__(256, 2)
__global__ void pfm_decode_q_kernel(PfmDecodeJob job, uint16_t* __restrict__ out_gu, uint16_t* __restrict__ out_dn) {
    __shared__ __align__(16) uint32_t stage[8][16 * kQRowWords];
    const int j = blockIdx.y;
    const bool dn = (blockIdx.z != 0);
    const uint32_t n_units = dn ? kDnPages : kGuPages;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t u = blockIdx.x * 8u + warp;
    if (u >= n_units) return;
    const uint8_t* const blob = dn ? job.dn[j] : job.gu[j];
    uint16_t* const out = dn ? (out_dn + static_cast<size_t>(j) * (2048u * 512u)) : (out_gu + static_cast<size_t>(j) * (1024u * 2048u));
    const uint32_t mode = expq::blob_mode(blob);
    if (mode == 3u) return;   // EXL3 role: pfm_decode_exl3_kernel
    if (mode == 2u) {   // lossless matrix: Dict3B pages, the page index is the unit index
        decode_page(blob + expq::kBlobHeaderBytes, n_units, u, out, lane);
        return;
    }
    const uint32_t cols = dn ? 512u : 2048u;
    const uint32_t g = lane >> 2;
    const uint32_t q = lane & 3u;
    uint32_t row0, col0, rowb;   // matrix row of block row 0 and of block row 8, first column
    if (!dn) {   // u = 32 tile_m + 2 w + h
        const uint32_t tm = u >> 5, w = (u >> 1) & 15u, h = u & 1u;
        row0 = tm * 8u;
        rowb = 512u + tm * 8u;
        col0 = (h << 10) + (w << 6);
    } else {   // u = 8 tile_m + w
        const uint32_t tm = u >> 3, w = u & 7u;
        row0 = tm * 16u;
        rowb = row0 + 8u;
        col0 = w << 6;
    }
    uint32_t* const stg = stage[warp];
    auto put = [&](uint32_t s, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
        const uint32_t wc = 8u * s + q;   // word of the 64-column row segment holding columns 16 s + 2 q (+ 8 for a2 / a3)
        stg[g * kQRowWords + wc] = a0;
        stg[(g + 8u) * kQRowWords + wc] = a1;
        stg[g * kQRowWords + wc + 4u] = a2;
        stg[(g + 8u) * kQRowWords + wc + 4u] = a3;
    };
    if (!dn) {
        using L = expq::QGuLoader;
        const auto b = L::parse(blob);
        L::Regs r;
        L::load(b, u, lane, r);
        const float rs = __ldg(L::rowstep(b) + row0 + g);
        const float4* const sp = L::fast_scale4(b) + 4u * (col0 >> 4) + q;
        L::decode_unit(b, r, lane, col0, rs, sp, put);
    } else {
        using L = expq::QDnLoader;
        const auto b = L::parse(blob);
        L::Regs r;
        L::load(b, u, lane, r);
        const float rs = __ldg(L::rowstep(b));
        const float4* const sp = L::fast_scale4(b) + 4u * (col0 >> 4) + q;
        L::decode_unit(b, r, lane, col0, rs, sp, put);
    }
    __syncwarp();
    // 16 block rows x 128 B (64 columns), coalesced 16 B stores: lane -> (row 4 i + lane / 8, chunk lane % 8)
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t br = 4u * i + (lane >> 3);
        const uint32_t ch = lane & 7u;
        const uint4 v = *reinterpret_cast<const uint4*>(stg + br * kQRowWords + 4u * ch);
        const uint32_t mrow = (br < 8u) ? (row0 + br) : (rowb + (br - 8u));
        *reinterpret_cast<uint4*>(out + static_cast<size_t>(mrow) * cols + col0 + 8u * ch) = v;
    }
}

// ---- EXL3 experts (mode-3 role blobs): the original-domain weights W = diag(suh) H W_hat H diag(svh) / 128 (exllamav3 get_weight_tensor) as BF16 [out][in] of
// the engine's expert tensors, so the BF16 prefill GEMMs run unchanged. One CTA = one 128 x 128 block of a matrix [n_in][n_out], 256 threads (8 warps), 48 KB
// static SMEM (2 CTAs/SM on SM 12.0, zero cudaFuncSetAttribute): coalesced trellis preload into 16 KB swizzled SMEM, codebook pair decode, exact-order FP32
// warp-shuffle 128-point Hadamard along input (il) then output (ol) via a 32 KB XOR-swizzled half-tile transpose (symmetric 32-reg hi[] save for il=64..127),
// exact scale order (x * (svh / 128)) * suh, ONE rounding to BF16, and coalesced 128-byte uint4 global stores. Bitwise identical (0-bit diff) across all K=1..8.
struct Exl3Hdr {
    uint32_t magic, mode, K, nmat;
    uint32_t off_tr[2], off_su[2], off_sv[2];
};

union PfmExl3Smem {
    float f[64 * 128];   // 32,768 B: half-tile [64 il][128 ol] XOR-swizzled
    uint4 u[128 * 8];    // 16,384 B: BF16 output staging [128 ol][8 uint4] XOR-swizzled
};

__device__ __forceinline__ int pfm_swz_r(int r) {
    return ((r >> 1) & 3) | ((r & 16) >> 2) | ((r & 32) >> 1);
}

// Exact-order 128-point Hadamard along il (hs = 1, 2, 4, 8, 16, 32, 64).
// il = ((lane >> 2) << 4) | ((reg_idx >> 1) << 3) | ((lane & 3) << 1) | (reg_idx & 1).
__device__ __forceinline__ void pfm_had128_il(float (&v)[4], int lane) {
    {
        const float a = v[0], b = v[1], c = v[2], d = v[3];
        v[0] = a + b; v[1] = a - b;
        v[2] = c + d; v[3] = c - d;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, v[j], 1);
        v[j] = (lane & 1) ? (o - v[j]) : (v[j] + o);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, v[j], 2);
        v[j] = (lane & 2) ? (o - v[j]) : (v[j] + o);
    }
    {
        const float a = v[0], b = v[1], c = v[2], d = v[3];
        v[0] = a + c; v[2] = a - c;
        v[1] = b + d; v[3] = b - d;
    }
#pragma unroll
    for (int off = 4; off < 32; off <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v[j], off);
            v[j] = (lane & off) ? (o - v[j]) : (v[j] + o);
        }
    }
}

// Exact-order 128-point Hadamard along ol (hs = 1, 2, 4, 8, 16, 32, 64). ol = lane + 32 * k.
__device__ __forceinline__ void pfm_had128_ol(float (&v)[4], int lane) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v[k], off);
            v[k] = (lane & off) ? (o - v[k]) : (v[k] + o);
        }
    }
    {
        const float a = v[0], b = v[1], c = v[2], d = v[3];
        v[0] = a + b; v[1] = a - b;
        v[2] = c + d; v[3] = c - d;
    }
    {
        const float a = v[0], b = v[1], c = v[2], d = v[3];
        v[0] = a + c; v[2] = a - c;
        v[1] = b + d; v[3] = b - d;
    }
}

// The eight weights of one tile lane (positions 8 t .. 8 t + 7 of the tile starting at word tile_base of the swizzled SMEM row): va = positions
// 8 t .. 8 t + 3, vb = 8 t + 4 .. 8 t + 7, as exact fp32 values of the fp16 codebook output.
__device__ __forceinline__ void pfm_exl3_decode8(const uint32_t* const s_row, const int tile_base, const int swz, const int K, const int t,
                                                 float (&va)[4], float (&vb)[4]) {
    float v[8];
    bz::trellis::decode_lane_fp32_runtime([=](int word) { return s_row[(tile_base + word) ^ swz]; }, K, t, v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        va[i] = v[i];
        vb[i] = v[4 + i];
    }
}

__device__ __forceinline__ void pfm_exl3_finish_half(PfmExl3Smem& sm, int w, int lane, int i0, int o0, int half_off, int cols,
                                                     const uint16_t* __restrict__ suh, const float (&s_o)[4], uint16_t* __restrict__ out) {
    uint32_t pk[4][4];
#pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
        const int r = (w << 3) | rr;
        const int s = pfm_swz_r(r);
        const float* const row_p = sm.f + (r << 7);
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = row_p[(lane + (k << 5)) ^ s];
        pfm_had128_ol(v, lane);
        const float s_i = __half2float(__ushort_as_half(__ldg(suh + i0 + half_off + r)));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t bf = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn((v[k] * s_o[k]) * s_i)));
            if ((rr & 1) == 0) pk[k][rr >> 1] = bf;
            else pk[k][rr >> 1] |= (bf << 16);
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int ol = lane + (k << 5);
        sm.u[(ol << 3) | (w ^ (ol & 7))] = make_uint4(pk[k][0], pk[k][1], pk[k][2], pk[k][3]);
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int ol = (w << 4) | (it << 2) | (lane >> 3);
        const int col128 = lane & 7;
        const uint4 v128 = sm.u[(ol << 3) | (col128 ^ (ol & 7))];
        *reinterpret_cast<uint4*>(out + static_cast<size_t>(o0 + ol) * cols + i0 + half_off + (col128 << 3)) = v128;
    }
}

// grid (64, n, 3): z = 0 gate, 1 up (gate_up blob: [2048 in][512 out], 16 x 4 blocks), 2 down (down blob: [512 in][2048 out], 4 x 16 blocks)
__launch_bounds__(256, 2)
__global__ void pfm_decode_exl3_kernel(PfmDecodeJob job, uint16_t* __restrict__ out_gu, uint16_t* __restrict__ out_dn) {
    __shared__ __align__(16) PfmExl3Smem sm;          // 32,768 B
    __shared__ __align__(16) uint32_t sm_trel[4096];  // 16,384 B (total 49,152 B = 48 KB static SMEM -> 2 CTAs/SM)
    const int j = blockIdx.y;
    const int z = blockIdx.z;
    const uint8_t* const blob = (z == 2) ? job.dn[j] : job.gu[j];
    const Exl3Hdr* const h = reinterpret_cast<const Exl3Hdr*>(blob);
    if (h->mode != 3u) return;   // a lossless / coded role: pfm_decode_q_kernel
    const int K = static_cast<int>(h->K);
    const int m = (z == 2) ? 0 : z;
    const int n_out = (z == 2) ? 2048 : 512;
    const int ob_n = n_out >> 7;
    const int ib = static_cast<int>(blockIdx.x) / ob_n, ob = static_cast<int>(blockIdx.x) % ob_n;
    const int i0 = ib << 7, o0 = ob << 7;
    const uint32_t* const trel = reinterpret_cast<const uint32_t*>(blob + h->off_tr[m]);
    const uint16_t* const suh = reinterpret_cast<const uint16_t*>(blob + h->off_su[m]);
    const uint16_t* const svh = reinterpret_cast<const uint16_t*>(blob + h->off_sv[m]);

    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    // 1. Coalesced preload of the 8 x 8 tiles into bank-conflict-free swizzled SMEM (warp w loads tile-row w = 64 * K u32s)
    const int row_words = K << 6;
    const uint32_t* const g_row = trel + (static_cast<size_t>((ib << 3) + w) * static_cast<size_t>(n_out >> 4) + static_cast<size_t>(ob << 3)) * static_cast<size_t>(K << 3);
    uint32_t* const s_row = sm_trel + w * row_words;
    if ((reinterpret_cast<uintptr_t>(g_row) & 15u) == 0u) {
        const uint4* const g4 = reinterpret_cast<const uint4*>(g_row);
        uint4* const s4 = reinterpret_cast<uint4*>(s_row);
        const int row_v4 = K << 4;
        for (int q = lane; q < row_v4; q += 32) s4[q ^ w] = __ldg(g4 + q);
    } else {
        const int swz_w = w << 2;
        for (int idx = lane; idx < row_words; idx += 32) s_row[idx ^ swz_w] = __ldg(g_row + idx);
    }
    __syncthreads();

    // 2. Trellis decode + exact-order il-H128; store il=0..63 to XOR-swizzled SMEM and keep il=64..127 symmetrically in hi[8][4]
    const int ti_l = lane >> 2;
    const int lr = lane & 3;
    const int r_base = (((lane & 15) >> 2) << 4) | (lr << 1);
    const uint32_t* const s_row_ti = sm_trel + ti_l * row_words;
    const int tile_base = w * (K << 3);
    const int swz_ti = ti_l << 2;

    float hi[8][4];
#pragma unroll
    for (int c_it = 0; c_it < 8; ++c_it) {
        float va[4], vb[4];
        pfm_exl3_decode8(s_row_ti, tile_base, swz_ti, K, (c_it << 2) | lr, va, vb);
        pfm_had128_il(va, lane);
        pfm_had128_il(vb, lane);
        float vb_s[4];
#pragma unroll
        for (int idx = 0; idx < 4; ++idx) vb_s[idx] = __shfl_xor_sync(0xFFFFFFFFu, vb[idx], 16);
        const int ol_w = (w << 4) | ((lane & 16) >> 1) | c_it;
#pragma unroll
        for (int idx = 0; idx < 4; ++idx) {
            const int r_j = r_base | ((idx & 2) << 2) | (idx & 1);
            sm.f[(r_j << 7) | (ol_w ^ pfm_swz_r(r_j))] = (lane < 16) ? va[idx] : vb_s[idx];
            hi[c_it][idx] = (lane < 16) ? vb_s[idx] : va[idx];
        }
    }
    __syncthreads();

    // 3. Exact-order ol-H128 + scale + BF16 pack + coalesced 128-B stores for il=0..63, then il=64..127
    float s_o[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        s_o[k] = __half2float(__ushort_as_half(__ldg(svh + o0 + lane + (k << 5)))) * (1.0f / 128.0f);
    }
    uint16_t* const out = (z == 2) ? out_dn + static_cast<size_t>(j) * (2048u * 512u)
                                   : out_gu + static_cast<size_t>(j) * (1024u * 2048u) + static_cast<size_t>(m) * 512u * 2048u;
    const int cols = (z == 2) ? 512 : 2048;

    pfm_exl3_finish_half(sm, w, lane, i0, o0, 0, cols, suh, s_o, out);
    __syncthreads();

#pragma unroll
    for (int c_it = 0; c_it < 8; ++c_it) {
        const int ol_hi = (w << 4) | (((lane ^ 16) & 16) >> 1) | c_it;
#pragma unroll
        for (int idx = 0; idx < 4; ++idx) {
            const int r_j = r_base | ((idx & 2) << 2) | (idx & 1);
            sm.f[(r_j << 7) | (ol_hi ^ pfm_swz_r(r_j))] = hi[c_it][idx];
        }
    }
    __syncthreads();

    pfm_exl3_finish_half(sm, w, lane, i0, o0, 64, cols, suh, s_o, out);
}

}  // namespace

void launch_pfm_count(const int32_t* top_ids, int P, int32_t* counts, cudaStream_t stream) {
    pfm_count_kernel<<<kE, 256, 0, stream>>>(top_ids, P, counts);
}
void launch_pfm_scan(const int32_t* counts, int32_t* offsets, cudaStream_t stream) {
    pfm_scan_kernel<<<1, kE, 0, stream>>>(counts, offsets);
}
void launch_pfm_compact(const int32_t* top_ids, const float* top_w, int P, const int32_t* offsets,
                        int32_t* row_tok, float* row_w, int32_t* slot_of, cudaStream_t stream) {
    pfm_compact_kernel<<<kE, 256, 0, stream>>>(top_ids, top_w, P, offsets, row_tok, row_w, slot_of);
}
void launch_pfm_decode(const PfmDecodeJob& job, uint16_t* out_gu, uint16_t* out_dn, cudaStream_t stream) {
    dim3 g(kGuPages / 8u, static_cast<unsigned>(job.n), 2u);
    // codec: 0 Dict3B pages, 1 codec-5 coded / lossless roles, 2 every role EXL3, 3 EXL3 roles and lossless roles (ExpertCodec)
    if (job.codec == 0u) pfm_decode_kernel<<<g, 256, 0, stream>>>(job, out_gu, out_dn);
    else if (job.codec != 2u) pfm_decode_q_kernel<<<g, 256, 0, stream>>>(job, out_gu, out_dn);   // skips the mode-3 roles
    if (job.codec >= 2u) {
        pfm_decode_exl3_kernel<<<dim3(64, static_cast<unsigned>(job.n), 3u), 256, 0, stream>>>(job, out_gu, out_dn);
    }
}
void launch_pfm_silu(const float* gu, uint16_t* mid, int rows, cudaStream_t stream) {
    if (rows > 0) pfm_silu_kernel<<<rows, 256, 0, stream>>>(gu, mid, rows);
}
}  // namespace bfuzed
