#include "runtime/rope_store.hpp"

namespace bfuzed {
bool RopeStore::init(std::string& err) {
    if (d_map_) return true;
    if (cudaMalloc(reinterpret_cast<void**>(&d_map_), sizeof(RopeMap)) != cudaSuccess) {
        d_map_ = nullptr;
        err = "rope positions: allocation failed";
        return false;
    }
    host_ = RopeMap{};
    if (cudaMemcpy(d_map_, &host_, sizeof(RopeMap), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "rope positions: upload failed";
        return false;
    }
    return true;
}

void RopeStore::release() {
    if (d_tab_) cudaFree(d_tab_);
    if (d_map_) cudaFree(d_map_);
    d_tab_ = nullptr;
    d_map_ = nullptr;
    tab_cap_ = 0;
    host_ = RopeMap{};
}

bool RopeStore::set_identity(cudaStream_t s, std::string& err) {
    if (host_.tab_len == 0 && host_.off == 0) return true;
    return set(nullptr, 0, 0, s, err);
}

bool RopeStore::copy_from(const RopeStore& o, cudaStream_t s, std::string& err) {
    if (&o == this) return true;
    if (!d_map_) { err = "rope positions: not initialised"; return false; }
    const int n = o.host_.tab_len;
    if (n > 0 && static_cast<size_t>(n) > tab_cap_) {
        cudaStreamSynchronize(s);   // the old table may still be read by queued work of this sequence's stream
        if (d_tab_) cudaFree(d_tab_);
        d_tab_ = nullptr;
        tab_cap_ = 0;
        const size_t cap = static_cast<size_t>(n) + (static_cast<size_t>(n) >> 2) + 1024;
        if (cudaMalloc(reinterpret_cast<void**>(&d_tab_), cap * 3 * sizeof(int32_t)) != cudaSuccess) {
            d_tab_ = nullptr;
            err = "rope positions: the table does not fit in device memory";
            return false;
        }
        tab_cap_ = cap;
    }
    if (n > 0 && cudaMemcpyAsync(d_tab_, o.d_tab_, static_cast<size_t>(n) * 3 * sizeof(int32_t), cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
        err = "rope positions: copy failed";
        return false;
    }
    RopeMap m;
    m.tab = n > 0 ? d_tab_ : nullptr;
    m.tab_len = n;
    m.off = o.host_.off;
    if (cudaMemcpyAsync(d_map_, &m, sizeof(RopeMap), cudaMemcpyHostToDevice, s) != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess) {
        err = "rope positions: upload failed";
        return false;
    }
    host_ = m;
    return true;
}

bool RopeStore::set(const int32_t* pos, int tab_len, int off, cudaStream_t s, std::string& err) {
    if (!d_map_) { err = "rope positions: not initialised"; return false; }
    if (tab_len > 0 && static_cast<size_t>(tab_len) > tab_cap_) {
        // the old table may still be read by queued work of this sequence's stream
        cudaStreamSynchronize(s);
        if (d_tab_) cudaFree(d_tab_);
        d_tab_ = nullptr;
        tab_cap_ = 0;
        const size_t cap = static_cast<size_t>(tab_len) + (static_cast<size_t>(tab_len) >> 2) + 1024;
        if (cudaMalloc(reinterpret_cast<void**>(&d_tab_), cap * 3 * sizeof(int32_t)) != cudaSuccess) {
            d_tab_ = nullptr;
            err = "rope positions: the table does not fit in device memory";
            return false;
        }
        tab_cap_ = cap;
    }
    if (tab_len > 0 && cudaMemcpyAsync(d_tab_, pos, static_cast<size_t>(tab_len) * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s) != cudaSuccess) {
        err = "rope positions: upload failed";
        return false;
    }
    RopeMap m;
    m.tab = tab_len > 0 ? d_tab_ : nullptr;
    m.tab_len = tab_len;
    m.off = off;
    // pageable source: the copy is staged before the call returns, so `m` may go out of scope
    if (cudaMemcpyAsync(d_map_, &m, sizeof(RopeMap), cudaMemcpyHostToDevice, s) != cudaSuccess) {
        err = "rope positions: upload failed";
        return false;
    }
    host_ = m;
    return true;
}

}  // namespace bfuzed
