#pragma once
// The committed state of one sequence slot besides its KV: the GDN recurrent state and conv history of the 30 GDN layers, the indexer tail and
// the PLE history. It is carved from pool slots as a Fixed owner (its addresses are baked into device tables and never change), so a sequence
// slot costs expert slots only while it exists.
// The layout follows the pool's page size (every tail page has the size of the largest expert class, so it differs per model): a page holds
// L = floor(page / (rec + conv bytes of one layer)) GDN layers, at least 1. Page j (0..ceil(30 / L) - 1) holds layers L*j .. L*j + L - 1:
// their recurrent states (2 MiB each) back to back, then their conv histories (96 KiB each). The page(s) after them hold the PLE history
// [8192][9] + the indexer tail [10][4][128]. With L = 2 that is 16 pages: pages 0..14 two layers each, page 15 the history and the tail.
// The accept state (RNG, penalty flags, scratch) of a sequence is owned by the window engine's batch family.
// With `draft_ring` the lease also holds the slot's DFlash2 drafter window (runtime/batch_draft.hpp: 5 layers x K and V of 2048 positions x 256 FP16,
// 1 MiB each), floor(page / 2 MiB) layers a page after the state's pages, so the slot's drafter context comes and goes with its state (a slot's own
// buffers, its drafter rows included, are a fixed region of the pool mapped with its first position).
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "memory/pool_owner.hpp"

namespace bfuzed {
class VramPool;

class SeqStateLease {
public:
    SeqStateLease() = default;
    ~SeqStateLease() { release(nullptr); }
    SeqStateLease(const SeqStateLease&) = delete;
    SeqStateLease& operator=(const SeqStateLease&) = delete;

    // Pool pages one lease takes when a page has `page_bytes` bytes (with the drafter window: `draft_ring`); 0 when a page cannot hold even one
    // layer's state.
    static int pages_needed(uint64_t page_bytes, bool draft_ring = false);

    // Takes pages_needed(pool.page_bytes()) slots from the pool (hole reuse first) and zeroes them. Host, between windows.
    bool create(VramPool& pool, cudaStream_t s, std::string& err, bool draft_ring = false);
    // Returns the slots to the pool. Only after the last cycle that used the state has been polled.
    void release(cudaStream_t s);
    void zero(cudaStream_t s);
    bool valid() const { return pool_ != nullptr; }
    OwnerId owner() const { return owner_; }
    // The lease's bytes as one image: its pool pages in order (every address above is a fixed offset into them, so a lease created again from the
    // same pool takes the image back exactly). Bytes [off, off + n) to host memory `host` or from it. Host, between windows (synchronous).
    uint64_t bytes() const { return static_cast<uint64_t>(slot_.size()) * slot_bytes_; }
    bool copy_part(bool to_host, uint64_t off, uint64_t n, uint8_t* host, cudaStream_t s, std::string& err) const;

    float* rec[30] = {};     // layer l: [128][32][128] fp32
    float* conv[30] = {};    // layer l: [3][8192] fp32
    float* idx_tail = nullptr;   // [10][4][128]
    float* ple_hist = nullptr;   // [8192][9]
    uint16_t* draft_k[5] = {};   // with draft_ring: the drafter window's layer L, K [2048][2][128] FP16 (1 MiB) ...
    uint16_t* draft_v[5] = {};   // ... and V

private:
    VramPool* pool_ = nullptr;
    OwnerId owner_ = 0;
    std::vector<uint8_t*> slot_;
    uint64_t slot_bytes_ = 0;
};

}  // namespace bfuzed
