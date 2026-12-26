// x2_base.cuh - the device helpers the EXL3 routed-expert kernel (x2_exl3.cuh) shares with the EXL3 window kernels: the work unit,
// the activation block scale / 128-point Hadamard, the cp.async and PDL wrappers, the mma wrapper. The trellis tile decode (tile layout,
// bit windows, MUL1 codebook) is in trellis_decode.cuh (namespace bz::trellis).
#pragma once
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "trellis_decode.cuh"   // EXL3 trellis tile geometry, bit-window extraction and the MUL1 codebook (namespace bz::trellis)

namespace x2 {
constexpr int kThreads = 256;

// ---- one routed-expert work unit: an expert and the window rows that chose it (<= 8) ---------------------------------------
struct __align__(16) Unit
{
    uint64_t p[9];       // {trellis, suh, svh} x {gate, up, down}
    int32_t n;           // rows (entries) sharing this expert, 1..8
    int32_t eid;
    int32_t ent[8];      // entry indices (row * topk + slot)
    int32_t k[3];        // K of gate, up, down
    int32_t pad;
};
static_assert(sizeof(Unit) == 128, "unit record");

// ---- activation block scale / Hadamard --------------------------------------------------------------------------------------
// Fragment values are split into fp16 hi + lo; the lo part of a small value would fall into the fp16 subnormal range, so a
// 128-value block is multiplied by 2^e (largest magnitude in [512, 1024)) before the split. The scale is undone exactly,
// in fp32, when the products of the block are added to the accumulator.
__device__ __forceinline__ int block_exp(float amax)
{
    if (!(amax > 0.f) || !(amax < 3.0e38f)) return 0;
    const int k = (int) ((__float_as_uint(amax) >> 23) & 255u) - 127;
    return min(60, max(-60, 9 - k));
}
__device__ __forceinline__ float pow2f(int e) { return __uint_as_float((unsigned) (127 + e) << 23); }
__device__ __forceinline__ float warp_max(float v)
{
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}
__device__ __forceinline__ void had128_core(float (&v)[4], int lane)   // element 4 * lane + j
{
    {
        const float a = v[0], b = v[1], c = v[2], d = v[3];
        v[0] = __fadd_rn(a, b); v[1] = __fsub_rn(a, b);
        v[2] = __fadd_rn(c, d); v[3] = __fsub_rn(c, d);
    }
    {
        const float a = v[0], b = v[1], c = v[2], d = v[3];
        v[0] = __fadd_rn(a, c); v[2] = __fsub_rn(a, c);
        v[1] = __fadd_rn(b, d); v[3] = __fsub_rn(b, d);
    }
#pragma unroll
    for (int off = 1; off < 32; off <<= 1)
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v[j], off);
            v[j] = (lane & off) ? __fsub_rn(o, v[j]) : __fadd_rn(v[j], o);
        }
}
constexpr float kInvSqrt128 = 0.08838834764831845f;

// ---- async copies, PDL, tensor core -----------------------------------------------------------------------------------------
__device__ __forceinline__ void pdl_wait()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ void cp16(void* smem, const void* gmem)
{
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ uint32_t pack_halves(__half lo, __half hi)
{
    return (uint32_t) __half_as_ushort(lo) | ((uint32_t) __half_as_ushort(hi) << 16);
}
__device__ __forceinline__ void mma_16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float bits_to_float(uint16_t b) { return __half2float(__ushort_as_half(b)); }

// ---- streaming L2::evict_first loads & GPU-scope acquire/release synchronization --------------------------------------------
__device__ __forceinline__ uint64_t evict_first_policy()
{
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
__device__ __forceinline__ uint32_t ld_stream_u32(const uint32_t* p, uint64_t pol)
{
    uint32_t v;
    asm("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
    return v;
}
__device__ __forceinline__ uint2 ld_stream_u64(const uint2* p, uint64_t pol)
{
    uint2 v;
    asm("ld.global.nc.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;" : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
}

}  // namespace x2
