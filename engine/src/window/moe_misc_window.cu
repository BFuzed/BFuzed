// Router + shared router + shared expert, and the MoE combine, for T rows (the router and the combine up to kPoolMaxRows: a wider window
// runs the router rows in tiles of 8, every row with the arithmetic it has alone).
//
// Three launches, each for all T rows with every weight read once:
//   win_router_plan   router rows + shared router + the expert planner in one launch. It is on the critical path, so gate/up is a launch of its own.
//   win_shared_gateup mid = SiLU(gate x) * (up x), one warp per intermediate row (shared_gate_up_silu_kernel)
//   win_shared_down   the sh_down GEMV (win_gemv)
// The weights are RawBf16; the activations are then read from global memory (each lane's 8-element chunks are coalesced).
#include "window/window_ops.hpp"
#include "window/mma_window.hpp"
#include "window/gemv_window.cuh"
#include "window/moe_misc_window.hpp"
#include "window/pdl_mask.hpp"
#include "cache/plan_body.cuh"

#include <cstdio>
#include <cstdlib>
#include "window/pdl.hpp"

namespace bfuzed {
namespace winmoe {
constexpr int kRouterBlocks = kNumExperts / 8;

__constant__ uint32_t c_pdl_mask = kPdlDefault;   // PdlBit mask (window/pdl_mask.hpp)

// Programmatic dependent launch (scheduling only; no-ops below sm_90 and when the launch carries no programmatic dependency).
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint4 ld_nc_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
// .cg (not .nc): ptxas moves griddepcontrol.wait above .nc loads, which would defeat the weights-before-wait prologue (kernels_dense.cu:1059).
__device__ __forceinline__ uint4 ld_cg_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ float chain8(const uint4 wv, const float4 xa, const float4 xb, float acc) {
    acc = fmaf(__uint_as_float(wv.x << 16), xa.x, acc);
    acc = fmaf(__uint_as_float(wv.x & 0xFFFF0000u), xa.y, acc);
    acc = fmaf(__uint_as_float(wv.y << 16), xa.z, acc);
    acc = fmaf(__uint_as_float(wv.y & 0xFFFF0000u), xa.w, acc);
    acc = fmaf(__uint_as_float(wv.z << 16), xb.x, acc);
    acc = fmaf(__uint_as_float(wv.z & 0xFFFF0000u), xb.y, acc);
    acc = fmaf(__uint_as_float(wv.w << 16), xb.z, acc);
    acc = fmaf(__uint_as_float(wv.w & 0xFFFF0000u), xb.w, acc);
    return acc;
}

// blocks 0..31: 8 router rows each (one warp per row, CHAIN order); block 32: shared router (smallrow order: 8 warp partials of
// 32 chunks, summed in warp 0).
template <int T>
__device__ __forceinline__ void router_blocks(const uint16_t* __restrict__ Wr, const uint16_t* __restrict__ Ws, const float* __restrict__ x,
                                              float* __restrict__ logits, float* __restrict__ sh_r) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t pm = c_pdl_mask;
    if (!(pm & kPdlRouterWeightsFirst)) pdl_wait();
    if (blockIdx.x < kRouterBlocks) {
        const int row = blockIdx.x * 8 + warp;
        const uint4* w = reinterpret_cast<const uint4*>(Wr + static_cast<size_t>(row) * kHidden);
        uint4 wv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) wv[i] = ld_cg_u4(w + lane + 32 * i);
        pdl_wait();   // the router weights are immutable: they were requested above, before the producer (HC write) finished; x is read below
        if (pm & kPdlRouterTrig) pdl_trigger();
        float acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * kHidden);
                const int u = lane + 32 * i;
                acc[t] = chain8(wv[i], x4[2 * u], x4[2 * u + 1], acc[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = wing::warp_sum(acc[t]);
            if (lane == 0) logits[static_cast<size_t>(t) * kNumExperts + row] = v;
        }
    } else {
        __shared__ float s_red[T][8];
        const uint4 wv = ld_cg_u4(reinterpret_cast<const uint4*>(Ws) + tid);
        pdl_wait();
        if (pm & kPdlRouterTrig) pdl_trigger();
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * kHidden);
            const float a = wing::warp_sum(chain8(wv, x4[2 * tid], x4[2 * tid + 1], 0.0f));
            if (lane == 0) s_red[t][warp] = a;
        }
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float tot = (lane < 8) ? s_red[t][lane] : 0.0f;
                tot = wing::warp_sum(tot);
                if (lane == 0) sh_r[t] = tot;
            }
        }
    }
}

// One tile of NT <= 8 rows of a router block: the per-row arithmetic of router_blocks (each row its own chain over i = 0..7, then
// the warp sum), so every row of a wide window is bitwise the row alone.
template <int NT>
__device__ __forceinline__ void router_tile_rows(const uint4 (&wv)[8], const float* __restrict__ x, float* __restrict__ logits, int row,
                                                 int lane) {
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * kHidden);
            const int u = lane + 32 * i;
            acc[t] = chain8(wv[i], x4[2 * u], x4[2 * u + 1], acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float v = wing::warp_sum(acc[t]);
        if (lane == 0) logits[static_cast<size_t>(t) * kNumExperts + row] = v;
    }
}

// router_blocks for a window of more than 8 rows (runtime T): the weights are read once, the rows run in tiles of 8.
__device__ __forceinline__ void router_blocks_wide(const uint16_t* __restrict__ Wr, const uint16_t* __restrict__ Ws, const float* __restrict__ x,
                                                   float* __restrict__ logits, float* __restrict__ sh_r, int T) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t pm = c_pdl_mask;
    if (!(pm & kPdlRouterWeightsFirst)) pdl_wait();
    if (blockIdx.x < kRouterBlocks) {
        const int row = blockIdx.x * 8 + warp;
        const uint4* w = reinterpret_cast<const uint4*>(Wr + static_cast<size_t>(row) * kHidden);
        uint4 wv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) wv[i] = ld_cg_u4(w + lane + 32 * i);
        pdl_wait();   // the router weights are immutable: they were requested above, before the producer (HC write) finished; x is read below
        if (pm & kPdlRouterTrig) pdl_trigger();
        int t0 = 0;
#pragma unroll 1
        for (; t0 + 8 <= T; t0 += 8)
            router_tile_rows<8>(wv, x + static_cast<size_t>(t0) * kHidden, logits + static_cast<size_t>(t0) * kNumExperts, row, lane);
        const float* xr = x + static_cast<size_t>(t0) * kHidden;
        float* lr = logits + static_cast<size_t>(t0) * kNumExperts;
        switch (T - t0) {
            case 1: router_tile_rows<1>(wv, xr, lr, row, lane); break;
            case 2: router_tile_rows<2>(wv, xr, lr, row, lane); break;
            case 3: router_tile_rows<3>(wv, xr, lr, row, lane); break;
            case 4: router_tile_rows<4>(wv, xr, lr, row, lane); break;
            case 5: router_tile_rows<5>(wv, xr, lr, row, lane); break;
            case 6: router_tile_rows<6>(wv, xr, lr, row, lane); break;
            case 7: router_tile_rows<7>(wv, xr, lr, row, lane); break;
            default: break;
        }
    } else {
        __shared__ float s_red[8][8];
        const uint4 wv = ld_cg_u4(reinterpret_cast<const uint4*>(Ws) + tid);
        pdl_wait();
        if (pm & kPdlRouterTrig) pdl_trigger();
#pragma unroll 1
        for (int t0 = 0; t0 < T; t0 += 8) {
            const int nt = T - t0 < 8 ? T - t0 : 8;
#pragma unroll 1
            for (int t = 0; t < nt; ++t) {
                const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + t) * kHidden);
                const float a = wing::warp_sum(chain8(wv, x4[2 * tid], x4[2 * tid + 1], 0.0f));
                if (lane == 0) s_red[t][warp] = a;
            }
            __syncthreads();
            if (warp == 0) {
#pragma unroll 1
                for (int t = 0; t < nt; ++t) {
                    float tot = (lane < 8) ? s_red[t][lane] : 0.0f;
                    tot = wing::warp_sum(tot);
                    if (lane == 0) sh_r[t0 + t] = tot;
                }
            }
            __syncthreads();
        }
    }
}

// Router and expert planner in ONE launch. Every block computes its router rows; the block that finishes last (an atomic
// counter, after a fence) runs the planner of this layer on the complete logits (cache/plan_body.cuh): no kernel boundary and no
// second launch ramp between the router and the planner on the critical path. The planner's threads are the first 32 * T of the
// last block; its barriers are named ones over exactly those threads. The last block also lets the dependent grid (the expert
// gate/up kernel, programmatic dependent launch) start its prologue.
// The arrival counter of the kernel below is the instance's WindowScratch::router_done (one router+plan kernel in flight per instance; the layers run in order).

// Below compute capability 9.0 the planner needs more registers than the compiler gives it by itself (it would keep a part of every thread in the card's memory).
// The launch has 33 blocks: two an SM (128 registers each thread) are enough also for the small cards.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define PLAN_BLOCK_BOUNDS __launch_bounds__(256, 2)
#else
#define PLAN_BLOCK_BOUNDS __launch_bounds__(256)
#endif

template <int T>
__global__ void PLAN_BLOCK_BOUNDS
router_plan_kernel(const uint16_t* __restrict__ Wr, const uint16_t* __restrict__ Ws, const float* __restrict__ x,
                   float* __restrict__ logits, float* __restrict__ sh_r, DeviceCacheView v, int layer, ExpertGroups o, int max_installs,
                   int admit, PlanArgs pa, unsigned int* done) {
    router_blocks<T>(Wr, Ws, x, logits, sh_r);
    __shared__ int s_last;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();   // this block's logits (and shared-router result) are visible before the count
        s_last = atomicAdd(done, 1u) == gridDim.x - 1u;
    }
    __syncthreads();
    if (!s_last) return;
    if (threadIdx.x == 0) *done = 0u;   // every other block has counted: the next launch starts from zero
    __threadfence();
    if (threadIdx.x >= 32 * T) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    planbody::plan_body<T, true>(v, layer, logits, o, max_installs, admit, pa);
}

// Programmatic launch: the router weights are requested before the wait (the previous kernel, the HC write, may still be running when
// this grid is released), x and every other activation only after it.
template <int T>
void launch_router_plan(const uint16_t* Wr, const uint16_t* Ws, const float* x, float* logits, float* sh_r, const DeviceCacheView& v, int layer,
                        const ExpertGroups& o, int max_installs, int admit, PlanArgs pa, cudaStream_t s) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(kRouterBlocks + 1);
    cfg.blockDim = dim3(256);
    cfg.stream = s;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = bfuzed::pdl_supported() ? 1 : 0;
    cudaLaunchKernelEx(&cfg, router_plan_kernel<T>, Wr, Ws, x, logits, sh_r, v, layer, o, max_installs, admit, pa,
                       window_scratch_current().router_done);
}

// The same one launch for a window of 9..TB rows (TB = 32 or 64): the router in tiles of 8 rows, then the wide plan of the window
// (cache/plan_body.cuh plan_body_wide) on every thread of the last block.
template <int TB>
__global__ void __launch_bounds__(256)
router_plan_wide_kernel(const uint16_t* __restrict__ Wr, const uint16_t* __restrict__ Ws, const float* __restrict__ x,
                        float* __restrict__ logits, float* __restrict__ sh_r, DeviceCacheView v, int layer, ExpertGroups o, int T,
                        int max_installs, int admit, PlanArgs pa, unsigned int* done) {
    router_blocks_wide(Wr, Ws, x, logits, sh_r, T);
    __shared__ int s_last;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();   // this block's logits (and shared-router result) are visible before the count
        s_last = atomicAdd(done, 1u) == gridDim.x - 1u;
    }
    __syncthreads();
    if (!s_last) return;
    if (threadIdx.x == 0) *done = 0u;   // every other block has counted: the next launch starts from zero
    __threadfence();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    planbody::plan_body_wide<TB, true>(v, layer, logits, o, T, max_installs, admit, pa);
}

template <int TB>
void launch_router_plan_wide(const uint16_t* Wr, const uint16_t* Ws, const float* x, float* logits, float* sh_r, const DeviceCacheView& v,
                             int layer, const ExpertGroups& o, int T, int max_installs, int admit, PlanArgs pa, cudaStream_t s) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(kRouterBlocks + 1);
    cfg.blockDim = dim3(256);
    cfg.stream = s;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = bfuzed::pdl_supported() ? 1 : 0;
    cudaLaunchKernelEx(&cfg, router_plan_wide_kernel<TB>, Wr, Ws, x, logits, sh_r, v, layer, o, T, max_installs, admit, pa,
                       window_scratch_current().router_done);
}

// 128 blocks of 4 warps, one intermediate row per warp.
template <int T>
__global__ void __launch_bounds__(128)
gateup_chain_kernel(const uint16_t* __restrict__ Wg, const uint16_t* __restrict__ Wu, const float* __restrict__ x,
                    float* __restrict__ mid) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const uint4* wg = reinterpret_cast<const uint4*>(Wg + static_cast<size_t>(row) * kHidden);
    const uint4* wu = reinterpret_cast<const uint4*>(Wu + static_cast<size_t>(row) * kHidden);
    uint4 vg[8], vu[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vg[i] = ld_nc_u4(wg + lane + 32 * i);
        vu[i] = ld_nc_u4(wu + lane + 32 * i);
    }
    float ag[T], au[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        ag[t] = 0.0f;
        au[t] = 0.0f;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * kHidden);
            const int u = lane + 32 * i;
            const float4 xa = x4[2 * u], xb = x4[2 * u + 1];
            ag[t] = chain8(vg[i], xa, xb, ag[t]);
            au[t] = chain8(vu[i], xa, xb, au[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float g = wing::warp_sum(ag[t]);
        const float u = wing::warp_sum(au[t]);
        if (lane == 0) mid[static_cast<size_t>(t) * kMoeInter + row] = silu_f(g) * u;
    }
}

// R[t] += combine(...) exactly as moe_combine_shared_hc_write_kernel; row t of the window in grid.y.
__global__ void combine_kernel(const float* __restrict__ parts, const float* __restrict__ weights, const float* __restrict__ sh_out,
                               const float* __restrict__ sh_gate, const float* __restrict__ inject, float* __restrict__ R) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // the next HC may start streaming its weights now
#endif
    const int n_embd = kHidden;
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    parts += static_cast<size_t>(t) * kTopK * kHidden;
    weights += static_cast<size_t>(t) * kTopK;
    sh_out += static_cast<size_t>(t) * kHidden;
    sh_gate += t;
    inject += static_cast<size_t>(t) * 8;
    R += static_cast<size_t>(t) * kHcDim;
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        acc = fmaf(parts[k * n_embd + d], weights[k], acc);
    }
    const float bo = fmaf(sh_out[d], sigmoid_f(sh_gate[0]), acc);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float w = 2.0f * sigmoid_f(inject[c] * 0.25f);
        R[c * n_embd + d] += bo * w;
    }
}

}  // namespace winmoe

void win_router_plan(const LayerWM& lw, const float* mixed, float* router_logits, float* sh_router, const DeviceCacheView& cv, int layer,
                     int T, const PlanConfig& pc, ExpertGroups& out, cudaStream_t s) {
    if (lw.router_gate.codec() != Codec::RawBf16 || lw.sh_router.codec() != Codec::RawBf16 || T < 1 || T > kPoolMaxRows || T > out.max_rows ||
        layer < 0 || layer >= kPoolLayers || (T > kWinMaxT && (layer >= kPoolDraftLayer || cv.peer_slot != nullptr)) || !pool_supported(cv) || pc.max_installs < 0 ||
        pc.max_installs > 8) {
        std::fprintf(stderr, "win_router_plan: unsupported arguments (T=%d layer=%d rows=%d)\n", T, layer, out.max_rows);
        std::abort();
    }
    const int admit = pc.admit ? 1 : 0;
    const PlanArgs pa = pc.to_args();
    if (T > kWinMaxT) {   // one plan for the whole window (cache/plan_body.cuh plan_body_wide): 256 entries one a thread, 512 two a thread
        if (T <= kPoolSpillRows)
            winmoe::launch_router_plan_wide<kPoolSpillRows>(lw.router_gate.raw_bf16(), lw.sh_router.raw_bf16(), mixed, router_logits, sh_router,
                                                           cv, layer, out, T, pc.max_installs, admit, pa, s);
        else
            winmoe::launch_router_plan_wide<kPoolMaxRows>(lw.router_gate.raw_bf16(), lw.sh_router.raw_bf16(), mixed, router_logits, sh_router,
                                                         cv, layer, out, T, pc.max_installs, admit, pa, s);
        return;
    }
    WIN_T_SWITCH(T, (winmoe::launch_router_plan<TT>(lw.router_gate.raw_bf16(), lw.sh_router.raw_bf16(), mixed, router_logits, sh_router, cv,
                                                    layer, out, pc.max_installs, admit, pa, s)));
}

void win_shared_gateup(const LayerWM& lw, const float* mixed, float* sh_mid, int T, cudaStream_t s) {
    const Codec c = lw.sh_gate.codec();
    if (c != lw.sh_up.codec()) {
        std::fprintf(stderr, "win_shared_gateup: gate and up must share one codec\n");
        std::abort();
    }
    if (c == Codec::RawBf16 || c == Codec::RawOrderBf16 || c == Codec::Dense16) {
        // one canonical Tensor-Core order for every codec (window/mma_window.cu, lossless contract)
        winmma::launch_shared_gateup(lw.sh_gate, lw.sh_up, mixed, sh_mid, T, false, s);
        return;
    }
    std::fprintf(stderr, "win_shared_gateup: unsupported codec (%d)", static_cast<int>(c));
    std::abort();
}

void win_shared_down(const LayerWM& lw, const float* sh_mid, float* sh_out, int T, cudaStream_t s) {
    win_gemv(lw.sh_down, sh_mid, kMoeInter, sh_out, kHidden, T, s);
}

void win_combine(const float* parts, const float* top_w, const float* sh_out, const float* sh_router, const float* inject, float* R,
                 int T, cudaStream_t s) {
    if (T < 1 || T > kPoolMaxRows) {   // one row a block row (grid.y): any width of window
        std::fprintf(stderr, "win_combine: T must be 1..%d (got %d)\n", kPoolMaxRows, T);
        std::abort();
    }
    winmoe::combine_kernel<<<dim3((kHidden + 255) / 256, T), 256, 0, s>>>(parts, top_w, sh_out, sh_router, inject, R);
}

}  // namespace bfuzed

namespace bfuzed {
}  // namespace bfuzed
