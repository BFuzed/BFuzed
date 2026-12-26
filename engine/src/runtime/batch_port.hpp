#pragma once
// The server's engine port over up to 8 concurrent requests (serve/engine_port.hpp), engine thread only.
//
//   * One request on the primary slot: the SOLO path, unchanged (SpecRunner / drafters / queue-ahead). Its generation is paused (GenRequest::pause)
//     when another request arrives.
//   * Two or more requests: BATCH windows (WindowEngine batch family): one row per request per cycle, cycles queued two ahead, results drained at the
//     end of every step. Each request's tokens are bit for bit its solo tokens.
//   * Two or more requests with the DFlash2 or the MTP drafter: every request drafts (runtime/batch_draft.hpp).
//     Each cycle the requests' drafters draft on the device (DFlash2: its block; MTP: a chain of the drafts the request's next window can verify, a
//     batched pass a step), the host reads the drafts' confidences and splits the round's rows (runtime/batch_budget.hpp: up to 8
//     rows a request, the round's rows by batch_round_rows), the drafted window verifies every request's rows with its own accept, and each request's
//     drafter appends its kept rows (MTP: every request's rows in one pass after each window).
//     Every such round drafts, except while experts are read from the model file (then one row a request).
//   * A request left alone on a secondary slot (the primary slot's request ended, nothing waits) moves to the primary slot when the run drafts
//     (runtime/port_rules.hpp promote_lone): its sequence state is copied to the primary's buffers, its KV pages are handed over as they are, and it
//     continues on the solo path with the drafter, whose context is the one the earlier requests left (the drafts are verified: only their acceptance
//     can suffer). At most twice per request. Without the move (or when it cannot be made) it finishes on the batch graph of one row.
//   * Prefill runs to completion in admit() while the other requests wait.
//   * One hot (VRAM) KV budget for every slot, divided by need (kv/kv_tier_plan.hpp kv_hot_division): the primary slot keeps its request's need
//     (the solo path's KV is never demoted); the secondary slots share what is left: each gets its need while the needs fit, else the budget is
//     water-filled. The caps are recomputed when a request is admitted (a cap that shrinks demotes that slot's oldest hot pages to cold KV) and
//     when one ends (the caps grow again). Where a page lives changes no token.
// A step is one scheduling round: a solo slice up to the next arrival, or a burst of batch cycles of about `burst_ms`.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "engine.hpp"
#include "kv/kv_tier_plan.hpp"
#include "kv/kv_tiers.hpp"
#include "memory/after_rest.hpp"
#include "runtime/batch_budget.hpp"
#include "runtime/batch_draft.hpp"
#include "runtime/par_control.hpp"
#include "runtime/port_rules.hpp"
#include "runtime/seq_state.hpp"
#include "runtime/spec_stack.hpp"
#include "serve/admission.hpp"
#include "serve/engine_port.hpp"

namespace bfuzed {
using Clk_t = std::chrono::steady_clock::time_point;

class BatchPort : public EnginePort {
public:
    // parallel = 1..8 sequence slots. With 1 the port behaves like the solo port (no batch graphs are captured).
    BatchPort(BFuzedEngine& engine, SpecStack& decode, int parallel);
    ~BatchPort() override;
    bool init(std::string& err);   // captures the batch graphs when parallel > 1

    int slots() const override { return parallel_; }
    bool can_admit(const GenJob& job) const override { return admit_check(job) == AdmitBlock::None; }
    // A request is admitted when its slot's whole price (state, indexer, Hot-KV pages, Selection-LRU, cold slabs; kv/kv_tier_plan.hpp) fits next to
    // what the running requests are still promised; the slots of parked conversations count as free (admit() gives them back first).
    AdmitBlock admit_check(const GenJob& job) const override;
    bool admit_retryable() const override { return retryable_; }
    bool admit(GenJob job, std::string& err) override;
    bool step(std::vector<JobEnd>& finished) override;
    void cancel(uint64_t id) override;
    bool embed(const std::vector<int32_t>& tokens, EmbedPooling pooling, std::vector<float>& out, std::string& err) override {
        engine_.activity().work();
        return engine_.embed_tokens(tokens, pooling, out, err);
    }
    PortInfo info() const override;
    MemoryRow memory() const override;
    HealthRow health() const override;
    void let_go() override;
    double idle() override;
    void set_wake(std::function<void()> wake) override { engine_.set_wake(std::move(wake)); }
    const std::string& lost() const override { return lost_; }
    void set_progress(std::function<void()> publish) override { progress_ = std::move(publish); }
    void set_stop(std::function<bool()> asked) override { stop_ = std::move(asked); }
    // The server is stopping (no request runs any more): the latest resumable point of every slot goes to the prompt cache. Engine thread only.
    void capture_all();

    // The engine thread asks "is another request waiting?": a running solo generation pauses (and joins the batch) when it says yes.
    void set_arrival_probe(std::function<bool()> probe) { probe_ = std::move(probe); }
    // Every ready request runs: a request is admitted while a slot is free and the admission books let it fit (runtime/par_control.hpp).
    int cap() const { return parallel_; }   // requests that may run at once: every slot
    // Cold KV pages (64-token layer pages) that came back into VRAM when a slot's hot cap grew (a request ended, a move to the primary slot).
    uint64_t pages_back() const { return pages_back_; }
    // Requests that moved from a secondary slot to the primary slot so far.
    int promotions() const { return promotions_; }
    // Prompt lookup in the drafted batch rounds so far: segments that verified the copied tokens instead of their drafter's, their drafts, the drafts
    // committed.
    uint64_t lookup_drafts() const { return bd_lk_drafts_; }
    uint64_t lookup_accepted() const { return bd_lk_acc_; }
    // The last solo slice (a generation on the solo path up to its end or pause): what the log compares a moved request with.
    struct SoloSlice {
        uint64_t job = 0;
        bool promoted = false;   // the request moved to the primary slot before this slice
        int tokens = 0;
        double ms = 0.0;
        GenStats st;
    };

private:
    bool can_go_on();                    // behind a rest, before anything runs: the cards answer, and what lies in memory is what it was; else lost_
    AfterRest rest_;
    std::string lost_;
    enum class Mode { SoloNew, SoloPaused, Batch };
    struct Active {
        GenJob job;
        int slot = 0;
        Mode mode = Mode::SoloNew;
        std::vector<int32_t> hist;       // prompt + emitted tokens
        int emitted = 0;
        int cached = 0;
        struct Taken { int32_t tok; const float* lprec; };
        std::vector<Taken> taken;        // tokens of polled records not yet delivered (take / deliver): not in hist / emitted yet
        int in_flight = 0;               // batch cycles enqueued and not yet polled
        int rows_in_flight = 0;          // their rows (a drafted cycle may emit up to its rows: the budget counts them)
        // drafted batch cycles of the request: cycles that verified drafts, the drafts tested / accepted by position (1..3), tokens they gave
        uint64_t bd_cycles = 0, bd_tokens = 0, bd_att[4] = {}, bd_acc[4] = {};
        uint64_t drafted = 0, kept = 0;  // JobEnd::drafted, kept
        int last_rows = 1;               // rows of its last batch window (a chain drafter drafts what its next one can verify: batch_chain_drafts)
        // prompt lookup in the batch (runtime/prompt_lookup.hpp): its slot's index while it is a batch member (null: none), and its segments that
        // verified the copied tokens, their drafts and the drafts committed
        PromptLookup* lk = nullptr;
        uint64_t lk_cycles = 0, lk_drafts = 0, lk_acc = 0;
        bool ended = false;
        bool hit_stop = false;
        bool host_stop = false;          // the sink / the cancel flag ended it
        bool failed = false;
        std::string err;
        int solo_pos = 0;                // SoloPaused: position of the next anchor
        bool prefilling = false;         // a long prompt prefilled in pieces between the decode bursts of the other requests
        bool retry = false;              // failed for lack of memory before any token was sent: goes back to the queue
        int reserved_slots = 0;          // pool slots its slot takes while the request lives (promised at admission, changed with its hot cap)
        uint64_t reserved_cold = 0;      // pinned RAM of its cold KV (promised at admission, changed with its hot cap)
        int kv_tokens = 0;               // the positions its KV is reserved for: prompt + reply + the decode look-ahead
        int fixed_slots = 0;             // pool slots that do not depend on the hot cap: the indexer (+ the state of a secondary slot)
        int hot_need = 0;                // the hot cap that holds its whole reservation in VRAM
        int hot_cap = 0;                 // its slot's hot cap now (pool slots of Hot-KV pages + Selection-LRU)
        BFuzedEngine::PrefixPrefill pp;
        Clk_t t_prefill{};
        int promotions = 0;              // moves to the primary slot so far
        int room_steps = 0;              // times the others' room went back to the experts while it went on alone (room_to_experts)
        bool promote_blocked = false;    // the last move failed: not tried again until a request comes or goes
        bool kv_wait = false;            // the pool could not back its next window: it sits out the rest of this burst
        int kv_waits = 0;                // bursts it sat out so far
        bool kv_held = false;            // its hot cap became the slots it holds once the pool refused a page (hold_slot_budget)
        bool swap_failed = false;        // a swap out of it could not be made (no RAM for its images), at swap_failed_at
        Clk_t swap_failed_at{};
        int pf_waits = 0;                // prefill pieces refused in a row (refused, nothing changed): it asks again at pf_retry_at
        Clk_t pf_retry_at{};
    };
    // The division of the hot budget among the running requests and, when there is one, a request that asks to start on slot `slot`.
    struct HotPlan {
        bool ok = false;
        std::vector<int> cap;            // one per entry of active_, then the new request
        std::vector<int> reserved;       // the pool slots the books count for each (a secondary slot: what it must back now)
        std::vector<uint64_t> cold;      // the cold KV of each under its cap (a secondary slot: of what it must back now)
        int new_tokens = 0, new_fixed = 0, new_need = 0;
        AdmitBooks books;                // what admit_decision is asked with
        AdmitNeed incoming;              // the new request's price under its cap
    };
    struct Slot {
        bool used = false;
        std::unique_ptr<SeqStateLease> state;      // slots >= 1
        std::unique_ptr<KvTierManager> kv;         // slots >= 1
        BFuzedEngine::PrefixState prefix;         // slots >= 1: what a parked conversation can resume from
        RopeStore rope;                            // slots >= 1: the rotary positions of the slot's prompt
        bool parked = false;                       // slots >= 1: finished conversation whose state stays resident (evictable)
        uint64_t last_used = 0;
        // swap preemption (every slot, the primary's too): the request of the slot is out, its image - the KV pages and indexer keys of every layer
        // (KvTierManager::export_swap_pages), then a secondary slot's state lease (SeqStateLease::copy_part) - is in RAM (`swap`) or, when RAM was
        // short, a swap file of the prompt cache's disk tier (`swap_id`); its KV manager and lease hold no pool slot. The primary slot's state (the
        // engine's own buffers), the rotary positions, the drafter context and the window engine's accept state of the slot stay where they are.
        bool swapped = false;
        std::vector<uint8_t> swap;
        int swap_pages = 0;
        bool swap_on_drive = false;
        uint64_t swap_id = 0;
        uint64_t swap_kv_bytes = 0, swap_lease_bytes = 0;
        Clk_t swapped_t0{};
    };

    Active* find_active(uint64_t id);
    int pick_slot(const GenJob& job, bool others, int& usable) const;   // slot for a new request: prefix affinity, a free slot, an evictable parked one
    // pick_slot's slot, or a secondary one when the request's whole need does not fit on the primary slot; `p` and `verdict`: the division with it
    int choose_slot(const GenJob& job, bool others, int& usable, HotPlan& p, AdmitBlock& verdict) const;
    void release_parked();
    void fill_binding(int slot, BFuzedEngine::SeqBinding& bind);   // slots >= 1
    bool capture_slot(int slot);                                   // lazy capture of the slot's latest resumable point, before it is reset, released or reused (true: the prompt cache took it)
    // The configuration a secondary slot's KV manager is created with: able to spill, with the Selection-LRU tables of the whole budget, when the
    // hot budget is divided (its cap is then set per request); the primary's own configuration when it is not.
    KvTierConfig secondary_kv_config() const;
    // ---- the shared hot budget and the admission accounting ----
    int reservation_tokens(const GenJob& job) const;      // the positions a request's KV is reserved for (the hot shares are divided by these)
    // Admission by pages: the positions a request on a secondary slot must back now - a new one its prompt and first windows, a
    // running one its context and next windows (the decode look-ahead); the books count these, the reply's KV is taken as it grows
    int admit_tokens(const GenJob& job) const;
    int live_tokens(const Active& a) const;
    // Divides the hot budget among the running requests and `job` (null: none) on slot `slot`. `reclaim`: the parked conversations' slots count
    // as room (an admission takes them back; a growth after a request's end does not). False: even the floors do not fit.
    bool plan_hot(const GenJob* job, int slot, bool reclaim, HotPlan& p) const;
    // Gives the running secondary slots the caps of `p` (shrinking ones first: their oldest hot pages go to cold KV and their pool slots back).
    // `grow_only`: only larger caps are applied (after a request ended). False: a cap that had to shrink could not (its cold KV has no RAM).
    bool apply_hot(const HotPlan& p, bool grow_only, std::string& err);
    void regrow_shares();   // the running secondary slots' caps grow into the free pool slots (after a request ended, or an admission failed)
    bool set_slot_budget(int slot, int cap, int need, int keep_tokens, std::string& err);   // one secondary slot's manager + its batch table entry
    // The pool refused a page of running secondary slot `a.slot`: its hot cap becomes the pool slots it holds (KvTierManager::hold_hot_budget,
    // with the pinned RAM of its larger cold KV locked first) and it goes on beyond them through cold KV. False: that cannot help (nothing changed).
    bool hold_slot_budget(Active& a);
    int slot_held(int slot) const;                        // pool slots the slot holds now
    int state_pages() const;                              // pool slots a secondary slot's state takes (its drafter window included when pooled)
    int promised_slots() const;                           // what the running requests will still take
    uint64_t promised_cold() const;                       // cold KV bytes the running requests are promised
    int parked_slots_held(int except) const;              // pool slots of the parked conversations (not `except`)
    void reclaim_parked(int free_wanted, int keep_slot);  // gives parked conversations back (least recently used first) until that many slots are free
    bool capacity_failure(const Active& a, const std::string& err) const;   // not started for lack of memory, others still run: worth offering again
    bool live_others(const Active* except) const;         // a request other than `except` that has not ended
    bool prepare_slot(int slot, std::string& err);   // creates the state and KV of a secondary slot and binds it
    BatchSlotInit slot_init(int slot);               // what the window engine binds for secondary slot `slot` (its lease, rotary positions and KV)
    // Locks the cold-KV slabs of slot `slot` for `bytes` in all, when they go beyond the plan's reserve (`others_bytes`: the cold KV the other
    // requests are promised) or the plan reserved none (every sequence fits in VRAM).
    bool reserve_cold_room(int slot, uint64_t bytes, uint64_t others_bytes, std::string& err);
    // ---- a request that cannot have its memory now: it stays waiting, nothing changed ----
    // The request `id` could not start because the machine has no page-lockable RAM for it now and nothing runs that could give some back: it
    // waits in the server's queue (admit_check says Ram for kRamRetryMs, then it is asked again; other programs or the RAM pool free RAM).
    void note_ram_wait(uint64_t id, const std::string& why);
    bool in_ram_wait(uint64_t id) const;
    // A prefill piece of `p` was refused and nothing changed (BFuzedEngine::prefill_refused_clean): true when it waits and asks again (the next
    // step while others run, every kRamRetryMs when nothing else runs and the RAM may come); false when nothing could give it the room (it ends).
    bool prefill_sits_out(Active& p, const std::string& err);
    void release_slot(int slot);
    // ---- swap preemption ----
    KvTierManager* slot_kv(int slot);                // the KV manager of a slot (the primary's for slot 0)
    bool swapped(const Active& a) const { return slot_[a.slot].swapped; }
    bool any_swapped() const;
    // Every running request waits for KV room: `a` (the newest) goes out, its KV pages and indexer keys to RAM as page images and every pool slot
    // of its KV manager back; what does not grow stays where it is (its state lease, rotary positions, drafter context, the window engine's accept
    // state and control block of its slot). Nothing of it may be in flight. False: it could not go out (no host RAM for the images, the copy
    // failed): nothing changed.
    bool swap_out(Active& a);
    // `a` back when the pool backs its pages and its next window (parked conversations give their slots first); its images are written where the
    // tables now name its pages (placement changes no token). False: it stays out, holding nothing.
    bool swap_in(Active& a);
    void resume_swapped();                           // the swapped requests, oldest first, as the pool backs them (a younger one waits behind)
    bool emit(Active& a, int32_t tok, const float* lprec);   // lprec: the token's log-probability record or null               // false: the request ended with this token
    // emit in two steps (a drafted round enqueues its next window between them): take = the guard observes the token, the stop and the budget
    // are decided (false: the request ends with it); deliver = the taken tokens to the history and the client's stream, in order
    bool take(Active& a, int32_t tok, const float* lprec);
    void deliver(Active& a);
    void deliver_all();
    void finish(Active& a, std::vector<JobEnd>& finished, bool park);
    void fail_all(const std::string& err);
    bool step_solo(Active& a);
    // Moves the lone request `a` from its secondary slot to the primary slot (see the class comment). False: it stays where it is (the reason is logged),
    // or it failed (a.failed).
    bool promote(Active& a);
    // The lone request `a` goes on alone after a batch: the room the others' KV and state took from the experts goes back to them (see the .cpp).
    void room_to_experts(Active& a);
    bool drafts_gain() const;                        // the run drafts with a drafter whose context the solo path keeps
    bool step_batch(double burst_ms);
    bool step_prefill();                             // one piece of the oldest prefilling request
    bool run_prefill_piece(Active& a, int max_tokens, std::string& err);   // binds the slot, runs a piece, unbinds
    bool finish_prefill(Active& a, std::string& err);
    std::vector<SeqView> views() const;               // the port's requests as the rules of runtime/port_rules.hpp see them
    size_t index_of(const Active* a) const;           // position in active_, active_.size() when it is not (yet) there
    void start_waiting(const Active* except);         // samples the first token of every request that finished prefilling and waits (before another prefill writes the logits row)
    bool start_batch_member(Active& a);              // moves a solo request (new or paused) into the batch: first token / begin
    int active_count() const { return static_cast<int>(active_.size()); }
    void publish(bool force);                        // tells the engine loop to refresh the status (at most every 200 ms unless forced)
    bool arrival_waits() const { return probe_ && probe_(); }                   // another request waits

    BFuzedEngine& engine_;
    SpecStack& decode_;
    int parallel_;
    bool batch_ready_ = false;
    std::vector<std::unique_ptr<Active>> active_;
    Slot slot_[kBatchMaxSlots];
    std::function<bool()> probe_;
    std::function<void()> progress_;                 // the engine loop's publisher of the port's state
    mutable PassClock passes_;                       // of the check of the weights
    const Active* reading_ = nullptr;                // the request whose prompt is read at this moment,
    int reading_at_ = 0;                             // and how far
    std::function<bool()> stop_;                     // says yes when the server stops: a running solo generation pauses at once
    std::chrono::steady_clock::time_point last_publish_{};
    double burst_ms_ = 20.0;                         // a batch burst without a prefill in progress
    double interleave_burst_ms_ = 100.0;             // decode time of the other requests between two prefill pieces
    int piece_tokens_ = kBatchPrefillPiece;          // prefill piece (a multiple of 512)
    int interleave_min_tokens_ = kBatchPrefillPiece; // prompts with fewer new tokens are prefilled in one go
    uint64_t tick_ = 0;
    std::vector<JobEnd> ended_;                      // ends produced between steps (a failed admit of the batch, ...)
    std::atomic<double> prefill_tps_{0.0}, decode_tps_{0.0};
    std::atomic<int> n_active_{0};
    bool retryable_ = false;                         // the last admit() failed for lack of memory that running requests hold
    bool divide_ = false;                            // the secondary slots' hot budget is divided (a staging set serves them)
    std::unique_ptr<KvTierManager> staging_;         // the staging set of the secondary slots when the primary has none (every sequence fits in VRAM)
    int swaps_out_ = 0, swaps_in_ = 0;               // swap preemption so far
    int swaps_drive_ = 0, swap_lease_slots_ = 0;     // ... the images on the drive, the lease slots given back
    uint64_t swap_seq_ = 0;                          // swap file ids
    int ram_waits_ = 0, pf_refusals_ = 0;            // requests that waited for RAM in the queue, prefill pieces refused and asked again
    uint64_t pages_back_ = 0;                        // cold KV pages back in VRAM after a cap grew
    std::vector<std::pair<uint64_t, Clk_t>> ram_wait_;   // requests refused for RAM with nothing running, and when (note_ram_wait)
    bool all_wait_ = false;                          // every running request waits for KV room (since all_wait_t0_)
    Clk_t all_wait_t0_{};
    int promotions_ = 0;
    int room_parked_ = 0, room_returns_ = 0;          // room_to_experts: conversations sent to the prompt cache, times it gave room back
    uint64_t room_slots_ = 0, room_experts_ = 0;      //                 slots back to the experts, experts back on the card
    bool room_due_ = false;                          // one request is left of a batch: the others' room is due back to the experts (step)
    SoloSlice last_slice_;
    uint64_t committed_ = 0;                         // tokens committed by every request since the start
    uint64_t ended_n_ = 0;                           // requests that ended since the start
    // ---- drafted batch rounds ----
    std::unique_ptr<BatchDrafts> drafts_;            // one DFlash2 context per slot (null: the batch windows hold one row a request)
    double drafted_cycle_ms_ = 0.0;                  // running mean of a drafted cycle (the burst's end is planned with it)
    uint64_t bd_rounds_ = 0, bd_plain_rounds_ = 0;   // batch cycles of several requests that drafted / that ran one row a request
    uint64_t bd_rows_ = 0;                           // the rows of the drafted ones
    // per slot, since the start: drafted segments, the tokens they gave, drafts tested / accepted by position (1..3); printed every 10 s while batches run
    uint64_t bd_slot_cyc_[kBatchMaxSlots] = {}, bd_slot_tok_[kBatchMaxSlots] = {}, bd_slot_att_[kBatchMaxSlots][4] = {}, bd_slot_acc_[kBatchMaxSlots][4] = {};
    // prompt lookup in the drafted rounds (--suffix-draft: within the rows the split gives a slot, its window may verify
    // the tokens that followed an earlier repeat of its context instead of its drafter's): the index of each secondary slot (the primary slot keeps
    // the solo path's, SpecRunner::lookup), and the segments / drafts / committed drafts so far, in all and per slot
    std::unique_ptr<PromptLookup> lookups_[kBatchMaxSlots];
    PromptLookup* slot_lookup(int slot);
    uint64_t bd_lk_segs_ = 0, bd_lk_drafts_ = 0, bd_lk_acc_ = 0;
    uint64_t bd_lk_why_[PromptLookup::kOutcomes] = {};
    uint64_t bd_slot_lk_[kBatchMaxSlots] = {}, bd_slot_lk_acc_[kBatchMaxSlots] = {}, bd_slot_lk_drafts_[kBatchMaxSlots] = {};
    std::chrono::steady_clock::time_point bd_t0_ = std::chrono::steady_clock::now(), bd_print_{};
    // a batch cycle's end on the GPU timeline (one event per cycle, reused round robin: at most 3 cycles are queued): the rounds' times are
    // completion to completion between two of them, so a host poll that comes late does not shorten a cycle
    static constexpr int kCycleEvents = 16;
    cudaEvent_t cyc_ev_[kCycleEvents] = {};
    int cyc_ev_next_ = 0;
    int record_cycle_event();   // -1: no event
};

}  // namespace bfuzed
