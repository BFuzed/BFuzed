#include "runtime/seq_state.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "memory/vram_pool.hpp"

namespace bfuzed {
namespace {
constexpr uint64_t kRecBytes = 524288ull * sizeof(float);    // one GDN layer's recurrent state
constexpr uint64_t kConvBytes = 3ull * 8192 * sizeof(float);  // one GDN layer's conv history
constexpr uint64_t kGdnLayers = 30;
constexpr uint64_t kHistBytes = 8192ull * 9 * sizeof(float);
constexpr uint64_t kTailBytes = 10ull * 4 * 128 * sizeof(float);
static_assert(kHistBytes + kTailBytes <= kRecBytes + kConvBytes, "the history and the tail share one page, which holds at least one layer");
constexpr uint64_t kDraftHalfBytes = 2048ull * 256 * 2;     // one drafter layer's K (or V) window: 2048 positions x 2 heads x 128 FP16 (1 MiB)
constexpr int kDraftLayers = 5;
constexpr uint64_t kDraftHalves = 2 * kDraftLayers;         // K0 V0 K1 V1 .. K4 V4
constexpr uint64_t kTailUsed = kHistBytes + kTailBytes;      // the history / tail page's own bytes; the drafter window starts in what is left
static_assert(kDraftHalfBytes <= kRecBytes + kConvBytes, "a page that holds one GDN layer holds one window half");
static_assert(kTailUsed % 256 == 0, "the halves in the tail page stay aligned");
// the halves the history / tail page holds after its own bytes, and the pages the rest takes (floor(page / 1 MiB) halves a page)
uint64_t draft_in_tail(uint64_t page_bytes) { return page_bytes > kTailUsed ? std::min<uint64_t>(kDraftHalves, (page_bytes - kTailUsed) / kDraftHalfBytes) : 0; }
int draft_pages(uint64_t page_bytes) {
    const uint64_t per_page = page_bytes / kDraftHalfBytes, rest = kDraftHalves - draft_in_tail(page_bytes);
    return per_page == 0 ? 0 : static_cast<int>((rest + per_page - 1) / per_page);
}
}  // namespace

int SeqStateLease::pages_needed(uint64_t page_bytes, bool draft_ring) {
    const uint64_t layer = kRecBytes + kConvBytes;
    if (page_bytes < layer) return 0;
    const uint64_t per_page = page_bytes / layer;
    const uint64_t layer_pages = (kGdnLayers + per_page - 1) / per_page;
    // + the page of the PLE history and the indexer tail (a page that holds one layer holds them), + the drafter window's pages
    return static_cast<int>(layer_pages) + 1 + (draft_ring ? draft_pages(page_bytes) : 0);
}

bool SeqStateLease::create(VramPool& pool, cudaStream_t s, std::string& err, bool draft_ring) {
    release(s);
    const uint64_t page = pool.page_bytes();
    const int n_pages = pages_needed(page, draft_ring);
    if (n_pages == 0) {
        err = "SeqStateLease: a pool page of " + std::to_string(page) + " bytes cannot hold the state of one GDN layer (" +
              std::to_string(kRecBytes + kConvBytes) + " bytes)";
        return false;
    }
    const uint64_t per_page = page / (kRecBytes + kConvBytes);
    const int layer_pages = static_cast<int>((kGdnLayers + per_page - 1) / per_page);
    owner_ = pool.create_owner("seq-state", Placement::Fixed);
    std::vector<uint8_t*> ptrs;
    if (!pool.acquire_slots(owner_, n_pages, ptrs, s, err)) {
        pool.destroy_owner(owner_);
        owner_ = 0;
        return false;
    }
    pool_ = &pool;
    slot_bytes_ = page;
    slot_ = std::move(ptrs);
    for (int l = 0; l < kGdnLayers; ++l) {
        uint8_t* base = slot_[static_cast<size_t>(static_cast<uint64_t>(l) / per_page)];
        const uint64_t k = static_cast<uint64_t>(l) % per_page;
        rec[l] = reinterpret_cast<float*>(base + k * kRecBytes);
        conv[l] = reinterpret_cast<float*>(base + per_page * kRecBytes + k * kConvBytes);
    }
    ple_hist = reinterpret_cast<float*>(slot_[static_cast<size_t>(layer_pages)]);
    idx_tail = reinterpret_cast<float*>(slot_[static_cast<size_t>(layer_pages)] + kHistBytes);
    if (draft_ring) {   // the drafter window's halves: first in the history / tail page after its own bytes, then floor(page / 1 MiB) a page after it
        const uint64_t in_tail = draft_in_tail(page), per = page / kDraftHalfBytes;
        for (uint64_t h = 0; h < kDraftHalves; ++h) {
            uint8_t* p = nullptr;
            if (h < in_tail) {
                p = slot_[static_cast<size_t>(layer_pages)] + kTailUsed + h * kDraftHalfBytes;
            } else {
                const uint64_t r = h - in_tail;
                p = slot_[static_cast<size_t>(layer_pages + 1) + static_cast<size_t>(r / per)] + (r % per) * kDraftHalfBytes;
            }
            (h % 2 == 0 ? draft_k : draft_v)[h / 2] = reinterpret_cast<uint16_t*>(p);
        }
    }
    zero(s);
    return true;
}

void SeqStateLease::zero(cudaStream_t s) {
    if (!pool_) return;
    for (uint8_t* p : slot_) cudaMemsetAsync(p, 0, slot_bytes_, s);
}

bool SeqStateLease::copy_part(bool to_host, uint64_t off, uint64_t n, uint8_t* host, cudaStream_t s, std::string& err) const {
    if (!pool_ || off + n > bytes()) { err = "SeqStateLease: the image range is outside the lease"; return false; }
    while (n > 0) {
        const size_t page = static_cast<size_t>(off / slot_bytes_);
        const uint64_t in = off % slot_bytes_, run = std::min<uint64_t>(n, slot_bytes_ - in);
        uint8_t* dev = slot_[page] + in;
        const cudaError_t ce = to_host ? cudaMemcpyAsync(host, dev, static_cast<size_t>(run), cudaMemcpyDeviceToHost, s)
                                       : cudaMemcpyAsync(dev, host, static_cast<size_t>(run), cudaMemcpyHostToDevice, s);
        if (ce != cudaSuccess) { err = std::string("SeqStateLease: image copy: ") + cudaGetErrorString(ce); return false; }
        host += run;
        off += run;
        n -= run;
    }
    const cudaError_t ce = cudaStreamSynchronize(s);
    if (ce != cudaSuccess) { err = std::string("SeqStateLease: image copy: ") + cudaGetErrorString(ce); return false; }
    return true;
}

void SeqStateLease::release(cudaStream_t s) {
    if (!pool_) return;
    pool_->release_owner(owner_, s);
    pool_->destroy_owner(owner_);
    pool_ = nullptr;
    owner_ = 0;
    for (float*& p : rec) p = nullptr;
    for (float*& p : conv) p = nullptr;
    idx_tail = ple_hist = nullptr;
    for (int l = 0; l < kDraftLayers; ++l) draft_k[l] = draft_v[l] = nullptr;
    slot_.clear();
}

}  // namespace bfuzed
