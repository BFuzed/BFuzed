#pragma once
// The rotary positions of one sequence on the device (kv/rope_map.hpp): the RopeMap struct kernels read, and the table behind it.
// A sequence owns one. Updates happen between requests, with no kernel of the sequence in flight; they are ordered on `s`.
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

#include "kv/rope_map.hpp"

namespace bfuzed {
class RopeStore {
public:
    RopeStore() = default;
    ~RopeStore() { release(); }
    RopeStore(const RopeStore&) = delete;
    RopeStore& operator=(const RopeStore&) = delete;

    bool init(std::string& err);   // allocates the struct (identity)
    void release();
    // The struct kernels read; stable for the store's lifetime.
    const RopeMap* device() const { return d_map_; }

    // Text only: cell c rotates by c (an empty table and no shift).
    bool set_identity(cudaStream_t s, std::string& err);
    // `pos` = [tab_len][3] (t, h, w) of the prompt's cells; cells from tab_len on rotate by cell + off.
    bool set(const int32_t* pos, int tab_len, int off, cudaStream_t s, std::string& err);

    // The positions of another store (a sequence moves to this store's slot): the table is copied on the device, the struct keeps its address.
    bool copy_from(const RopeStore& o, cudaStream_t s, std::string& err);

    int tab_len() const { return host_.tab_len; }
    int off() const { return host_.off; }

private:
    RopeMap* d_map_ = nullptr;
    int32_t* d_tab_ = nullptr;
    size_t tab_cap_ = 0;   // cells the table holds
    RopeMap host_{};
};

}  // namespace bfuzed
