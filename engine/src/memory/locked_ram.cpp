// RAM that the card reads, for what a start fills itself (memory/locked_ram.hpp).
#include "memory/locked_ram.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <exception>
#include <thread>
#include <vector>

#include "cache/direct_file.hpp"

namespace bfuzed {
void touch_pages(void* at, size_t bytes) {
    constexpr size_t kPage = 4096, kRun = 16u << 20;
    uint8_t* const p = static_cast<uint8_t*>(at);
    std::atomic<size_t> next{0};
    const auto work = [&] {
        for (size_t from; (from = next.fetch_add(kRun)) < bytes;)
            for (size_t i = from, end = std::min(bytes, from + kRun); i < end; i += kPage) std::atomic_ref<uint8_t>(p[i]).fetch_or(0, std::memory_order_relaxed);        // a write that changes nothing
    };
    std::vector<std::thread> t;
    try {
        for (unsigned i = 1, n = std::clamp(std::thread::hardware_concurrency() / 2, 1u, 12u); i < n && i * kRun < bytes; ++i) t.emplace_back(work);
    } catch (const std::exception&) {                         // no more threads: those that there are do it, and this one
    }
    work();
    for (std::thread& x : t) x.join();
}

bool LockedRam::take(size_t bytes) {
    give_back();
    at_ = static_cast<uint8_t*>(DirectFile::alloc_aligned(bytes));
    bytes_ = at_ ? bytes : 0;
    return at_ != nullptr;
}

bool LockedRam::lock(std::string& err) {
    cudaError_t e = cudaHostRegister(at_, bytes_, cudaHostRegisterDefault);
    void* card = nullptr;
    if (e == cudaSuccess && (e = cudaHostGetDevicePointer(&card, at_, 0)) != cudaSuccess) cudaHostUnregister(at_);
    if (e != cudaSuccess) { err = cudaGetErrorString(e); return false; }
    card_ = static_cast<uint8_t*>(card);
    return true;
}

void LockedRam::give_back() {
    if (card_) cudaHostUnregister(at_);
    if (at_) DirectFile::free_aligned(at_);
    at_ = card_ = nullptr;
    bytes_ = 0;
}

}  // namespace bfuzed
