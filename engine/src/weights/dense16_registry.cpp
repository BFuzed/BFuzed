// Dense16 registry (weights/dense16.hpp): which device pointers hold TENSOR_DICT_3B blobs / raw matrices in the d16 page order.
#include "weights/dense16.hpp"

#include <mutex>
#include <unordered_map>

namespace bfuzed {
namespace {
std::unordered_map<const void*, Dense16Info>& registry() {
    static std::unordered_map<const void*, Dense16Info> r;
    return r;
}
std::mutex& registry_mu() {
    static std::mutex m;
    return m;
}
}  // namespace

void dense16_register(const void* blob, uint32_t rows, uint32_t cols, uint64_t comp_bytes) {
    std::lock_guard<std::mutex> lk(registry_mu());
    registry()[blob] = Dense16Info{rows, cols, comp_bytes};
}
const Dense16Info* dense16_find(const void* blob) {
    std::lock_guard<std::mutex> lk(registry_mu());
    auto& r = registry();
    if (r.empty()) return nullptr;
    auto it = r.find(blob);
    return it == r.end() ? nullptr : &it->second;
}
namespace {
std::unordered_map<const void*, Dense16Info>& raw_registry() {
    static std::unordered_map<const void*, Dense16Info> r;
    return r;
}
}  // namespace
void dense16_register_raworder(const void* w, uint32_t rows, uint32_t cols) {
    std::lock_guard<std::mutex> lk(registry_mu());
    raw_registry()[w] = Dense16Info{rows, cols, static_cast<uint64_t>(rows) * cols * 2ull};
}
const Dense16Info* dense16_find_raworder(const void* w) {
    std::lock_guard<std::mutex> lk(registry_mu());
    auto& r = raw_registry();
    if (r.empty()) return nullptr;
    auto it = r.find(w);
    return it == r.end() ? nullptr : &it->second;
}
void dense16_clear() {
    std::lock_guard<std::mutex> lk(registry_mu());
    registry().clear();
    raw_registry().clear();
}
size_t dense16_count() {
    std::lock_guard<std::mutex> lk(registry_mu());
    return registry().size();
}
size_t dense16_max_raw_bytes(size_t limit) {
    std::lock_guard<std::mutex> lk(registry_mu());
    size_t best = 0;
    for (const auto& kv : registry()) {
        const size_t b = static_cast<size_t>(kv.second.rows) * kv.second.cols * 2ull;
        if (b <= limit && b > best) best = b;
    }
    return best;
}

}  // namespace bfuzed
