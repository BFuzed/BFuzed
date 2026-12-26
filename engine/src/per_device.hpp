#pragma once
// A value computed once per CUDA device. Function-local statics that cache a device property ("the SM count", "the L2 size") are wrong as
// soon as two devices call them; this keys the cache by the calling thread's current device.
#include <cuda_runtime.h>

#include <mutex>

namespace bfuzed {
inline constexpr int kMaxCudaDevices = 16;
// The card that holds the dense weights, the KV and the main expert tier. With a second card the process narrows the visible devices so
// the main card is always device 0 and the expert-tier card device 1.
inline constexpr int kMainDevice = 0;

template <class T>
class PerDevice {
public:
    // `init(device)` runs once for each device that asks.
    template <class F>
    const T& get(F&& init) {
        int d = 0;
        if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kMaxCudaDevices) d = 0;
        std::call_once(once_[d], [&] { v_[d] = init(d); });
        return v_[d];
    }

private:
    T v_[kMaxCudaDevices]{};
    std::once_flag once_[kMaxCudaDevices];
};

}  // namespace bfuzed
