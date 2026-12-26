#pragma once
// How the kernels of a window follow each other: programmatic dependent launch. A kernel may start while the ones before it on the stream still run. It loads what no kernel
// writes (weights, scales), lets its own successor start (`pdl_next`), and then waits (`pdl_wait`) until everything before it is complete and visible. The rules:
//   * every kernel started by `launch` calls pdl_wait on every path, before it reads what another kernel wrote and before it writes anything;
//   * what it loads before the wait goes through `early` or cp.async: the compiler moves ordinary loads behind the wait.
// On cards before compute capability 9.0 the same launches run one after the other.
#include "window/pdl.hpp"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace bfuzed::dense {
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_next() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Loads that stay where they are written. They bypass the L1 cache.
__device__ __forceinline__ float4 early(const float4* p) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint2 early(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
    return v;
}

// The 128 bytes around p on their way into a cache; nothing waits for them. Before pdl_wait only into the L2: the wait empties the L1.
__device__ __forceinline__ void call_l1(const void* p) { asm volatile("prefetch.global.L1 [%0];" ::"l"(p)); }
__device__ __forceinline__ void call_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

inline void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("dense ") + what + ": " + cudaGetErrorString(e));
}

template <class T> struct Same { using type = T; };
template <class... P>
void launch(const char* what, void (*kernel)(P...), dim3 grid, int threads, size_t smem, cudaStream_t s, const typename Same<P>::type&... args) {
    cudaLaunchAttribute at{};
    at.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t c{};
    c.gridDim = grid;
    c.blockDim = dim3(static_cast<unsigned>(threads));
    c.dynamicSmemBytes = smem;
    c.stream = s;
    c.attrs = &at;
    c.numAttrs = pdl_supported() ? 1 : 0;
    check(cudaLaunchKernelEx(&c, kernel, args...), what);
}

// Blocks of a kernel the current card keeps resident with `smem` bytes of dynamic shared memory each (asked once for a kernel, a card and a size).
template <class... P>
int resident_blocks(void (*kernel)(P...), int threads, size_t smem) {
    static std::mutex mu;
    static std::map<std::tuple<const void*, int, size_t>, int> known;
    static std::map<std::pair<const void*, int>, size_t> allowed;
    int dev = 0;
    check(cudaGetDevice(&dev), "device");
    const std::lock_guard<std::mutex> lock(mu);
    const void* const key = reinterpret_cast<const void*>(kernel);
    if (size_t& most = allowed[{key, dev}]; most < smem) {
        check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)), "shared memory");
        most = smem;
    }
    int& n = known[{key, dev, smem}];
    if (!n) {
        int sms = 0, per = 0;
        check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "device");
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kernel, threads, smem), "occupancy");
        n = (per > 1 ? per : 1) * sms;
    }
    return n;
}

}  // namespace bfuzed::dense
