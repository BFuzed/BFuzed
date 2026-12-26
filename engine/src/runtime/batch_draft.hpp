#pragma once
// The drafters of the batch windows: one DFlash2 context per request slot, so every request of a batch drafts.
//   * Slot 0 (the primary) drafts with the solo path's drafter and tap: the batch windows keep its bindings valid (WindowEngine::batch_slot_refs(0): its
//     anchor and kept rows are the solo path's records, the batch gather / advance keep the solo control block's window start and committed length), so a
//     request that moves between the solo path and the batch keeps one context.
//   * Every other slot has a DFlash2 instance on the same weights (DFlash2Gpu::init_shared: its own K / V window of the last 2048 positions, scratch and
//     output record), bound to that slot's anchor, committed length, window start and aux region, wrapped in its own tap (confidences to mapped memory, commit
//     graphs per window size). The prefill of a slot's prompt fills that slot's context (BFuzedEngine::SeqBinding::draft_ctx).
// Every drafted batch window appends the kept rows of EVERY slot of the window (also the slots that verified no draft in it), so the contexts stay whole.
// With the FP8 drafter weights (the default) the drafts of a round are ONE batched pass: the 8-row
// blocks of up to DFlash2Gpu::kPassSlots slots stacked, every weight read once for all of them, each slot's block from its table entry (anchor, committed
// length, context, record); more slots run as several passes. A slot's draft is bitwise its draft alone. A slot 1..7 then holds a context of its own
// (its record and commit scratch, ~0.3 MiB) and its K / V window comes from the pool with its request (bind_ring: the pages of its SeqStateLease, given
// back with them), so an idle slot holds no context. With BF16 drafter weights every slot has a whole instance and the drafts run side by side.
// With the MTP drafter (draft/mtp_batch.hpp) every slot has an MTP context (slot 0's is the solo drafter's),
// a round's drafts are chains of the drafts each slot's next window can verify, step by step, every step ONE pass of the slots whose chain goes on,
// and every batch window's rows go to every slot's context in ONE commit pass (the window engine's commit hook): no per-segment commit.
// The drafts are verified by the target: no context and no split of the rows changes a token. Engine thread only.
#include "runtime/draft_tap.hpp"

#include <cuda_runtime.h>
#include <memory>
#include <string>

namespace bfuzed {
class WindowEngine;
class Drafters;
class SpecRunner;
class SpecController;
class DFlash2Gpu;

class BatchDrafts {
public:
    BatchDrafts();
    ~BatchDrafts();
    BatchDrafts(const BatchDrafts&) = delete;
    BatchDrafts& operator=(const BatchDrafts&) = delete;

    // `slots` = --parallel (1..8). Needs a DFlash2 or MTP run (the drafters and the runner of the SpecStack) and the batch family
    // (WindowEngine::batch_init). False with `err`: nothing is left bound; the batch windows keep one row a request.
    bool init(WindowEngine& we, Drafters& drafters, SpecRunner& runner, int slots, std::string& err);
    bool ready() const { return ready_; }
    bool mtp() const { return ready_ && mtp_; }   // the MTP drafter: chains of drafts, the contexts' commit is the window engine's hook
    DraftTap* tap(int slot) const;           // the slot's drafter (launch_draft / launch_commit, confidences by ticket); null: none
    // The drafter a batch window's segment of `slot` appends its kept rows with (WindowEngine::batch_enqueue*'s commit list): the slot's tap; null
    // with MTP (the commit hook takes every segment in one pass).
    Drafter* committer(int slot) const { return mtp_ ? nullptr : tap(slot); }
    // The drafts of slots[i] (where want[i]) on `s`: one batched pass for up to DFlash2Gpu::kPassSlots of them (FP8 weights), else each on its own
    // stream forked from `s` and joined back into it; MTP: a chain of k[i] drafts each (null: 1), step by step, a pass a step for the slots whose
    // chain goes on. tickets[i]: the draft's ticket on the slot's tap (0: none drafted).
    void launch(const int* slots, const bool* want, int n, cudaStream_t s, uint32_t* tickets, const int* k = nullptr);
    // MTP: the slot's first token at `pos` (its context's anchor); drafts whose window never ran (their contexts as before them); the solo
    // generation's draft whose window never ran (the solo drafter's context as before it).
    void begin(int slot, int32_t anchor, int pos, cudaStream_t s);
    void settle(const int* slots, int n, cudaStream_t s);
    void settle_solo(cudaStream_t s);
    // The rows of each slot's block in the next launches' batched passes (runtime/batch_budget.hpp batch_block: 2..8; the side-by-side
    // drafts keep 8): a block of B rows makes the first B - 1 drafts of the 8-row block (bitwise), and its records say B - 1.
    void set_block(int rows);
    // The batched pass runs: a slot's K / V window comes from the pool with its request (SeqStateLease's drafter pages).
    bool pooled() const;
    // Slot k's window (5 layers' K and V, DFlash2Gpu::kRingLayerBytes each): bound when the slot gets its state, unbound before the state goes back.
    // `keep`: the pages hold the slot's window already (its state lease came back from a swap with its bytes): the context goes on as it was.
    void bind_ring(int slot, uint16_t* const k[5], uint16_t* const v[5], cudaStream_t s, bool keep = false);
    void unbind_ring(int slot, cudaStream_t s);
    // The slot's own DFlash2 context (null for the primary slot, whose context is the solo drafter's): BFuzedEngine::SeqBinding::draft_ctx.
    DFlash2Gpu* context(int slot) const;
    // Slot k's context becomes the primary's (its request moves to the primary slot and drafts on the solo path from there). Stream-ordered.
    void move_to_primary(int slot, cudaStream_t s);
    // The acceptance calibration the batch rounds split their rows by (a copy of the solo path's at init, then taught by the batch cycles).
    SpecController& controller();
    size_t vram_bytes() const { return vram_bytes_; }
    // The mean GPU time of a round's batched passes with `slots` drafting slots (one round in 16 timed; 0: none yet), and how many were timed.
    double pass_ms(int slots, uint64_t* samples = nullptr) const;

private:
    bool init_mtp(WindowEngine& we, Drafters& drafters, SpecRunner& runner, int slots, std::string& err);
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool ready_ = false;
    bool mtp_ = false;
    size_t vram_bytes_ = 0;
};

}  // namespace bfuzed
