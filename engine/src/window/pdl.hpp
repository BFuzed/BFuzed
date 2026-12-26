#pragma once
// Programmatic dependent launch (PDL) exists from compute capability 9.0. The device code guards its griddepcontrol
// instructions with __CUDA_ARCH__ >= 900; the host sets the launch attribute only where the current device supports it,
// so an RTX 3000 / 4000 card never receives a launch attribute it cannot honour.
#include <cuda_runtime.h>

namespace bfuzed {
inline bool pdl_supported() {
    static int cache[64] = {};   // per device: 0 = unknown, 1 = no, 2 = yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (cache[dev] == 0) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cache[dev] = major >= 9 ? 2 : 1;
    }
    return cache[dev] == 2;
}

}  // namespace bfuzed
