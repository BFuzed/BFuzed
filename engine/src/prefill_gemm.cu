// Prefill: grouped expert GEMMs (BF16 x BF16 -> FP32 accumulate, mma.sync m16n8k16).
// One launch covers every (expert, row tile, column tile) of a decode group. Each output element is the sequential
// k16-step accumulation of a single warp (no split-K, no cross-warp reduction), the same order the split-K=1 cuBLASLt
// kernels use, so a row's result does not depend on how many rows the expert has / on the chunk size.
//   gate_up: rows gathered from the layer's mixed activations, gate/up columns interleaved per warp so the SiLU*up
//            epilogue stays in registers (output = bf16 mid, [rows, 512]).
//   down:    mid rows (contiguous) x W_dn^T -> FP32 [rows, 2048].
#include "prefill_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace bfuzed {
namespace {
constexpr int kBN = 128;
constexpr int kBK = 32;
constexpr int kStages = 3;
constexpr int kThreads = 256;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred) {
    const int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// smem tile rows are 32 bf16 = 64 B = 4 chunks of 16 B; chunk index swizzled by (row >> 1) & 3.
__device__ __forceinline__ int swz(int row, int chunk) { return row * 32 + ((chunk ^ ((row >> 1) & 3)) << 3); }

// MODE 0: gate_up (K = 2048, A gathered via row_tok, B rows interleaved gate/up, bf16 mid out)
// MODE 1: down    (K = 512,  A = mid rows,           B rows = W_dn rows,          fp32 out)
template <int BM, int MODE>
__global__ void __launch_bounds__(kThreads, 2) pfg_kernel(PfgGroup grp, const uint16_t* __restrict__ x,
                                                          const int32_t* __restrict__ row_tok,
                                                          const uint16_t* __restrict__ mid_in,
                                                          uint16_t* __restrict__ mid_out, float* __restrict__ out) {
    constexpr int K = (MODE == 0) ? 2048 : 512;
    constexpr int WM = BM / 2;          // rows per warp (2 warps along M)
    constexpr int MF = WM / 16;         // m fragments per warp
    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint16_t* sA = reinterpret_cast<uint16_t*>(smem_raw);                      // [stage][BM][32]
    uint16_t* sB = sA + kStages * BM * kBK;                                    // [stage][128][32]

    // which expert / row tile: blockIdx.y indexes the concatenated m-tiles of the group
    int e = 0;
    const int mt = blockIdx.y;
#pragma unroll 1
    while (e + 1 < grp.n_exp && mt >= grp.mt_off[e + 1]) ++e;
    const int row_base = grp.row_off[e] + (mt - grp.mt_off[e]) * BM;   // first row (group-relative)
    const int rows_left = grp.row_off[e + 1] - row_base;               // valid rows in this tile (>0)
    const uint16_t* W = grp.w[e];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp >> 2;   // 0..1
    const int wn = warp & 3;    // 0..3
    const int n0 = (MODE == 0) ? blockIdx.x * 64 : blockIdx.x * 128;

    // ---- per-thread load assignments (16 B chunks) ----
    constexpr int A_CHUNKS = BM * 4;
    constexpr int A_PER = A_CHUNKS / kThreads;
    const uint16_t* a_src[A_PER];
    int a_dst[A_PER];
    bool a_ok[A_PER];
#pragma unroll
    for (int i = 0; i < A_PER; ++i) {
        const int c = tid + i * kThreads;
        const int r = c >> 2, ch = c & 3;
        a_ok[i] = r < rows_left;
        const int gr = row_base + (a_ok[i] ? r : 0);
        if (MODE == 0) a_src[i] = x + static_cast<size_t>(row_tok[gr]) * K + ch * 8;
        else a_src[i] = mid_in + static_cast<size_t>(gr) * K + ch * 8;
        a_dst[i] = swz(r, ch);
    }
    const uint16_t* b_src[2];
    int b_dst[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = tid + i * kThreads;
        const int r = c >> 2, ch = c & 3;
        int wrow;
        if (MODE == 0) {
            const int w4 = r >> 5, wi = r & 31;
            wrow = (wi < 16) ? (n0 + w4 * 16 + wi) : (512 + n0 + w4 * 16 + (wi - 16));
        } else {
            wrow = n0 + r;
        }
        b_src[i] = W + static_cast<size_t>(wrow) * K + ch * 8;
        b_dst[i] = swz(r, ch);
    }

    auto load_stage = [&](int stage, int kt) {
        const int k0 = kt * kBK;
        uint16_t* a_s = sA + stage * BM * kBK;
        uint16_t* b_s = sB + stage * kBN * kBK;
#pragma unroll
        for (int i = 0; i < A_PER; ++i) cp_async16(smem_u32(a_s + a_dst[i]), a_src[i] + k0, a_ok[i]);
#pragma unroll
        for (int i = 0; i < 2; ++i) cp_async16(smem_u32(b_s + b_dst[i]), b_src[i] + k0, true);
    };

    float acc[MF][4][4];
#pragma unroll
    for (int i = 0; i < MF; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

    constexpr int KT = K / kBK;
#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        load_stage(s, s);
        cp_async_commit();
    }

    for (int kt = 0; kt < KT; ++kt) {
        cp_async_wait<kStages - 2>();
        __syncthreads();
        {   // prefetch stage kt + kStages - 1 (its slot was consumed in iteration kt - 1)
            const int nk = kt + kStages - 1;
            if (nk < KT) load_stage(nk % kStages, nk);
            cp_async_commit();
        }
        const uint16_t* a_s = sA + (kt % kStages) * BM * kBK;
        const uint16_t* b_s = sB + (kt % kStages) * kBN * kBK;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {   // two k16 steps per BK = 32
            uint32_t af[MF][4];
#pragma unroll
            for (int i = 0; i < MF; ++i) {
                const int row = wm * WM + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int ch = kk * 2 + (lane >> 4);
                ldsm_x4(smem_u32(a_s + swz(row, ch)), af[i][0], af[i][1], af[i][2], af[i][3]);
            }
            uint32_t bf[4][2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {   // two x4 loads cover 4 n-fragments (32 columns of this warp)
                const int row = wn * 32 + j * 16 + (lane & 7) + (lane >> 4) * 8;
                const int ch = kk * 2 + ((lane >> 3) & 1);
                ldsm_x4(smem_u32(b_s + swz(row, ch)), bf[2 * j][0], bf[2 * j][1], bf[2 * j + 1][0], bf[2 * j + 1][1]);
            }
#pragma unroll
            for (int i = 0; i < MF; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) mma16816(acc[i][j], af[i], bf[j][0], bf[j][1]);
        }
    }
    cp_async_wait<0>();

    // ---- epilogue ----
    const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
    for (int i = 0; i < MF; ++i) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int r = wm * WM + i * 16 + g + hh * 8;
            if (r >= rows_left) continue;
            const size_t grow = static_cast<size_t>(row_base + r);
            if (MODE == 0) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {   // gate fragment j pairs with up fragment j + 2 (same columns)
                    const float g0 = acc[i][j][hh * 2], g1 = acc[i][j][hh * 2 + 1];
                    const float u0 = acc[i][j + 2][hh * 2], u1 = acc[i][j + 2][hh * 2 + 1];
                    const float a = g0 / (1.0f + __expf(-g0)) * u0;
                    const float b = g1 / (1.0f + __expf(-g1)) * u1;
                    const uint32_t ra = __bfloat16_as_ushort(__float2bfloat16_rn(a));
                    const uint32_t rb = __bfloat16_as_ushort(__float2bfloat16_rn(b));
                    const int col = n0 + wn * 16 + j * 8 + t4 * 2;
                    *reinterpret_cast<uint32_t*>(mid_out + grow * 512 + col) = ra | (rb << 16);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = n0 + wn * 32 + j * 8 + t4 * 2;
                    *reinterpret_cast<float2*>(out + grow * 2048 + col) =
                        make_float2(acc[i][j][hh * 2], acc[i][j][hh * 2 + 1]);
                }
            }
        }
    }
}

template <int BM, int MODE>
void launch(const PfgGroup& g, const uint16_t* x, const int32_t* row_tok, const uint16_t* mid_in, uint16_t* mid_out,
            float* out, cudaStream_t stream) {
    const int m_tiles = g.mt_off[g.n_exp];
    if (m_tiles <= 0) return;
    const size_t smem = static_cast<size_t>(kStages) * (BM + kBN) * kBK * sizeof(uint16_t);
    static bool attr_done[16] = {};   // the attribute belongs to a device: every card that launches the kernel sets it once
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) dev = 0;
    if (!attr_done[dev]) {
        cudaFuncSetAttribute(pfg_kernel<BM, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
        attr_done[dev] = true;
    }
    dim3 grid(MODE == 0 ? 8 : 16, m_tiles);
    pfg_kernel<BM, MODE><<<grid, kThreads, smem, stream>>>(g, x, row_tok, mid_in, mid_out, out);
}

}  // namespace

void pfg_build_group(PfgGroup& g, int n_exp, const int* counts, const uint16_t* const* w, int bm) {
    g.n_exp = n_exp;
    g.bm = bm;
    int r = 0, t = 0;
    for (int e = 0; e < n_exp; ++e) {
        g.row_off[e] = r;
        g.mt_off[e] = t;
        g.w[e] = w[e];
        r += counts[e];
        t += (counts[e] + bm - 1) / bm;
    }
    g.row_off[n_exp] = r;
    g.mt_off[n_exp] = t;
}

void launch_pfg_gate_up(const PfgGroup& g, const uint16_t* x_bf16, const int32_t* row_tok_r0, uint16_t* mid_out,
                        cudaStream_t stream) {
    if (g.bm == 64) launch<64, 0>(g, x_bf16, row_tok_r0, nullptr, mid_out, nullptr, stream);
    else launch<128, 0>(g, x_bf16, row_tok_r0, nullptr, mid_out, nullptr, stream);
}

void launch_pfg_down(const PfgGroup& g, const uint16_t* mid_in, float* out, cudaStream_t stream) {
    if (g.bm == 64) launch<64, 1>(g, nullptr, nullptr, mid_in, nullptr, out, stream);
    else launch<128, 1>(g, nullptr, nullptr, mid_in, nullptr, out, stream);
}

}  // namespace bfuzed
