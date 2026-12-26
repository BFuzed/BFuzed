#pragma once
// A small fork-join helper for the CPU encoder: runs fn(item) for every item in [0, count) on up to `threads` threads, each thread
// taking the next unclaimed item. The results of the callers never depend on which thread took which item.
#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

namespace bfuzed::vision {
template <class Fn>
void parallel_items(int threads, long long count, Fn&& fn) {
    if (count <= 0) return;
    const long long nt = std::min<long long>(threads <= 0 ? 1 : threads, count);
    if (nt <= 1) {
        for (long long i = 0; i < count; ++i) fn(i);
        return;
    }
    std::atomic<long long> next{0};
    auto work = [&] {
        for (;;) {
            const long long i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= count) break;
            fn(i);
        }
    };
    std::vector<std::thread> pool;
    pool.reserve((size_t) nt - 1);
    for (long long t = 1; t < nt; ++t) pool.emplace_back(work);
    work();
    for (std::thread& t : pool) t.join();
}

}  // namespace bfuzed::vision
