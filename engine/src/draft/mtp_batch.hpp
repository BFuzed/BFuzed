#pragma once
// The MTP drafter of the requests of a batch:
//   * A context per batch slot: the indexer tail of the drafter's layer, its snapshot after the first draft step, the carried residual (the target's
//     residual of the slot's last kept row), anchor and positions, a "draft pending" word. Slot 0's context IS the solo drafter's buffers
//     (MtpDrafter::context()): a request that moves between the solo path and the batch keeps one context. The drafter layer's KV is layer
//     kMtpKvLayer of the slot's own pages, read through the window engine's slot tables (WindowEngine::batch_drafter_tables): whatever the slot's
//     KV manager and hot budget are, a kernel reads the tables of the moment, so one captured graph serves any slot.
//   * A draft step of n slots is ONE pass of n rows (one graph per n; the rows' slots and the step from a device list): the solo draft step's ops
//     over the rows (draft/mtp_graph.cu record_step), each row's attention over its own slot's KV, every weight read once for all rows (the draft
//     head too). A chain of k drafts is k passes; the slots of a round whose chains are longer come first, so a row keeps its index along the chain.
//     Each row is the slot's solo step bit for bit.
//   * The commit of a batch window is ONE pass over every segment's rows (WindowEngine::batch_set_commit_hook): each row's MTP KV and indexer key
//     into its slot, then each slot's carried residual, anchor and positions (the solo commit, MtpDrafter::record_rows, with row 0 always
//     recomputed: a draft whose window never ran leaves nothing behind).
//   * The prompt rows of a secondary slot's prefill go to that slot's context through the same commit pass (one segment of the prompt's rows).
// The drafts are verified by the target: no context and no split changes a token. Engine thread only.
#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <string>

#include "runtime/window_engine.hpp"

namespace bfuzed {
class MtpDrafter;

class MtpBatch final : public BatchCommitHook {
public:
    MtpBatch();
    ~MtpBatch() override;
    MtpBatch(const MtpBatch&) = delete;
    MtpBatch& operator=(const MtpBatch&) = delete;

    // `slots` = --parallel. The solo drafter gives the weights, the draft head, the expert cache and slot 0's context; the window engine its batch
    // tables (batch_init done).
    bool init(MtpDrafter& solo, WindowEngine& we, int slots, std::string& err);
    // The drafts of a round: slots[i] drafts a chain of k[i] (1..7) drafts on `s` (passes of the slots whose chain goes on). The drafts go to
    // d_tokens(slot) / d_conf(slot). Nothing of these slots may be in flight but the windows queued before on `s`.
    void draft(const int* slots, const int* k, int n, cudaStream_t s);
    const int32_t* d_tokens(int slot) const;
    const float* d_conf(int slot) const;
    // BatchCommitHook: every segment's rows of the window into its slot's context.
    void batch_commit(const BatchWindowView& v, cudaStream_t s) override;
    // The prompt rows of a secondary slot (`n` rows at start_pos: their tokens on the host, the target's final residual rows d_R [n][8192]): as
    // MtpDrafter::prefill does for the solo drafter (start_pos == 0 starts a new context).
    bool prefill(int slot, const float* d_R, const int32_t* tokens, int n, int start_pos, cudaStream_t s, std::string& err);
    // The slot's first token `anchor` at position `pos` (MtpDrafter::reset).
    void begin(int slot, int32_t anchor, int pos, cudaStream_t s);
    // Drafts whose window never ran: the slots' indexer tails as before them (the next solo commit of slot 0 does not look at the pending word).
    void settle(const int* slots, int n, cudaStream_t s);
    // Slot `slot`'s context becomes the solo drafter's (its request moves to the primary slot). Stream-ordered.
    void move_to_primary(int slot, cudaStream_t s);
    size_t vram_bytes() const;
    // The mean GPU time of a round's passes with `rows` drafting slots (one round in 16 timed; 0: none yet).
    double pass_ms(int rows, uint64_t* samples = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace bfuzed
