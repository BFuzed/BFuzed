#pragma once
// Several conversations of Muse Glimmer on one stream: slots, and the windows that hold rows of all of them. Who runs with how many rows, and when, is the caller's (batch_port.hpp).
//
// A window goes to the card in two steps: queue() launches its graph, run() names its rows and queues what follows it: the accept stage of every slot in it, the slots' new positions,
// and with a drafter the rows' way into the slots' contexts and the next drafts. The first kernel of the graph waits for the names, so a window whose rows depend on the drafts
// before it stands ready on the card and starts microseconds after the host has read them. Windows whose rows depend on nothing are named ahead, and the card never waits.
//
//   * A slot's tokens are the ones it gets alone: a row's bits depend on the row, and the accept stage, the sampling state and the random stream are the slot's own.
//   * The rows of a reply are its anchor and a path of drafts, or the first rows of a tree of them (draft_tree.hpp); a window takes replies of both kinds and rows of prompts.
//   * Prompts are read by the prompt path, a chunk between two windows, or their rows fill what the replies leave of a window.
//   * A slot stays in windows that were queued before its reply ended; its memory may be used otherwise once it is quiet().
//   * Over several cards windows overlap, as many as there are cards. A window is then under way from queue() to finish(): run() names its rows and leaves what follows it to finish(),
//     and the caller queues another window in between, which the main card computes while the later ones are busy with the first. The windows are finished in their order. A slot is in
//     one of them at most, because its next window starts from what the last one accepted; rows of a prompt depend on nothing and may follow each other. A chunk of a prompt is under
//     way like a window.
#include "models/muse/batch_kernels.hpp"
#include "models/muse/batch_rows.hpp"
#include "models/muse/drafter.hpp"
#include "models/muse/kv_cache.hpp"
#include "models/muse/prompt.hpp"
#include "models/muse/runner.hpp"
#include "models/muse/window.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace bfuzed::muse {
struct Share {                                                // of a window
    int slot = 0, rows = 0;                                   // its anchor and drafts, or
    const int32_t* prompt = nullptr;                          // rows of its prompt: prompt[from .. from + rows)
    int64_t from = 0;
    int keep = 0;                                             // rows the accept stage looks at, at most `rows`; none of a prompt's
    int draft = 0;                                            // the slot's next drafts follow, blocks of so many rows (Drafters::draft), the same in all shares. 0: none. Of a prompt's rows:
                                                              // not 0, they join the slot's context of the drafter
    bool tree = false;                                        // its drafts are those of the tree; the window was queued with `trees`
    const int32_t* given = nullptr;                           // drafts [rows - 1] of the host's in the place of the drafter's; they are read before run() returns
    bool joins = false;                                       // its rows join the slot's context of the drafter although no drafts follow
};

class Batch {
public:
    ~Batch();
    Batch(const Batch&) = delete;
    Batch& operator=(const Batch&) = delete;

    // `slots` conversations of up to `context` tokens; `ring`: cells of a window layer, `kv`: the forms of the global ones (kv_cache.hpp). The window has the rows of all of them and, for a
    // drafter, taps. `trees`: the drafter grows a tree beside every path.
    static std::unique_ptr<Batch> make(std::shared_ptr<Window> w, int slots, int64_t context, int ring, bool trees, std::string& err, KvForms kv = {});
    std::vector<DraftPlace> places() const;                   // of the slots, for a drafter
    void set_drafter(Drafters* d) { d_ = d; }                 // null: no drafts
    void set_prompt_path(PromptPath* p) { path_ = p; }        // null: prompts are read by windows alone

    int slots() const { return static_cast<int>(slot_.size()); }
    int banks() const { return w_->banks(); }                 // the most windows and chunks under way
    KvCache& kv(int slot) { return slot_[static_cast<size_t>(slot)]->kv; }
    const dense::Scratch& scratch() const { return w_->scratch(); }

    // Rows from .. from + rows - 1 of a prompt in one chunk of the prompt path; `taps`: they join the slot's context of the drafter; `pictures`: PromptChunk::picture. As queue(), then run().
    bool chunk(int slot, const int32_t* prompt, int64_t from, int rows, bool taps, const std::vector<PromptRows>& pictures, std::string& err);
    // The vector of a text (PromptPath::embed), read into the cells of a slot that nobody uses. No window is open, and nothing is under way.
    bool embed(int slot, const std::vector<int32_t>& tokens, EmbedPooling pooling, const std::function<bool(int)>& go_on, std::vector<float>& out, std::string& err);
    bool embed(const std::vector<int>& slots, const std::vector<const std::vector<int32_t>*>& texts, EmbedPooling pooling, std::vector<std::vector<float>>& out, std::string& err);         // in one chunk, each in a slot of its own
    // Everything but the prompt's last token is queued: the slot can run. Its first window computes that token's row, with the drafts of first_drafts() if it is to have any.
    bool begin(int slot, const Request& r, std::string& err);
    bool first_drafts(const std::vector<int>& slots, int block, std::string& err);

    // A window: WindowCall; `trees`: replies in it may have trees. None may be open, and fewer than banks() under way.
    bool queue(int rows, int run_rows, bool trees, int64_t last, std::string& err);
    void submit();                                            // before the host waits for something while a window is open. Windows: hands what is queued to the card now
    bool open() const { return open_rows_ > 0; }              // a window is queued and has no names yet
    int open_rows() const { return open_rows_; }
    int64_t open_keys() const { return open_keys_; }          // no row of it may lie at this position or after it
    double open_seconds();                                    // the longest the card can have waited for them: since the window was queued, or since what lies before it was last seen under way
    bool run(const std::vector<Share>& who, std::string& err);                    // names the open window's rows; empty: nobody's. On one card also finish()
    int under_way() const { return static_cast<int>(under_.size()); }             // windows and chunks from their queue() to their finish()
    int windows_under_way() const { return static_cast<int>(std::count_if(under_.begin(), under_.end(), [](const Under& u) { return !u.chunk; })); }
    bool under_way(int slot) const { return slot_[static_cast<size_t>(slot)]->under > 0; }                                // the slot has rows in one of them
    // Queues what follows the oldest of them. False: the card has failed. A slot whose own request cannot go on (its grammar allows no token) has a trouble() then.
    bool finish(std::string& err);
    const std::string& trouble(int slot) const { return slot_[static_cast<size_t>(slot)]->trouble; }

    // Windows and chunks have numbers, from 1 on: how many were queued, how many the cards have finished, and the milliseconds one of the last ones took, as the host saw it.
    uint32_t queued() const { return items_; }
    uint32_t done();
    double milliseconds(uint32_t item) const { return ms_[item % kItems]; }
    uint32_t last(int slot) const { return slot_[static_cast<size_t>(slot)]->last; }                                      // the last one that touches the slot's memory
    bool quiet(int slot) { return last(slot) <= done(); }     // nothing on the cards touches it any more

    struct Record { rt::AcceptOut out; const float* logprobs = nullptr; int rows = 0; };   // of a slot in a window it ran in; logprobs [n_keep][kLogprobStride]. out.tokens: AcceptJoint::keep
    bool next(int slot, Record& r);                           // the slot's next record, in order, if it is there
    void forget_drafts(int slot) { if (d_) d_->reset(slot, w_->stream()); }       // the slot's context starts anew
    int in_flight(int slot) const { return static_cast<int>(slot_[static_cast<size_t>(slot)]->queued - slot_[static_cast<size_t>(slot)]->read); }
    int rows_in_flight(int slot) const;                       // the most tokens they can bring
    // The most rows of a reply of this slot in one window: all of it when its tokens are chosen together with those of others, a path's block when it needs a stage of its own.
    int widest(int slot) const { const Slot& x = *slot_[static_cast<size_t>(slot)]; return x.joins && needs_no_guard(x, rows_in_flight(slot), dense::kMaxRows) ? dense::kMaxRows : kBlock; }
    bool crowded(int slot) const { return in_flight(slot) >= static_cast<int>(kRecords); }                                // one window more would write over a record that is not read
    const DraftOut* drafts(int slot) const;                   // the slot's last drafts, once they are there; else null
    bool in_time(std::string& err) const;                     // no window ran without its names. Asked before records are read, it costs nothing
    bool healthy(std::string& err) const;                     // and the cards work: a question to the driver
    uint64_t refusals() const { return guarded_.refusals(); }
    double mask_seconds() const { return guarded_.mask_seconds(); }

    // The milliseconds of windows and of the drafter's passes with this version of the model. Nobody runs yet; the graphs of all windows are captured on the way.
    bool measure(WindowCosts& c, int most_rows, std::string& err);

private:
    using Clock = std::chrono::steady_clock;
    static constexpr int kRecords = 8;                        // of a slot, a power of two above the windows it can be in at once
    static constexpr uint32_t kItems = 16;                    // windows and chunks between their queue() and their end on the cards, at most
    struct Slot {
        ~Slot();
        KvCache kv;
        SamplingParams sampling;
        TokenGuard* guard = nullptr;
        rt::LpRing lp;
        uint64_t* state = nullptr;                            // of the accept stage, on the card
        size_t state_bytes = 0;
        rt::AcceptOut* ring = nullptr;                        // mapped [kRecords]
        bool joins = false;                                   // its tokens can be chosen together with those of others (accept_joins)
        uint32_t queued = 0, read = 0;                        // records since begin()
        uint32_t drafted = 0;                                 // number of the slot's last drafts (Drafters::host); they never start anew
        uint32_t last = 0;                                    // item that touches its memory
        int rows[kRecords] = {};                              // of record n at (n - 1) % kRecords
        int under = 0;                                        // items under way with rows of it
        std::string trouble;
    };
    struct Board {                                            // in the memory of every card: what the first kernel of a window works on. Of the records a later card has only the caches
        SlotRecord record[kMaxSlots];
        KeptWay kept[kMaxSlots];                              // of the slot's last tree
        Segments segments[dense::kMaxCards];                  // of the window in each bank
        int32_t same[kMaxSlots][dense::kMaxRows];             // the slot's number in all places: for rows that are all of one slot
        int32_t spare[2][dense::kMaxRows];                    // where a later card puts tokens and positions: the real ones come with the rows
        uint32_t turn;                                        // windows so far
        alignas(64) uint8_t scrap[KvCache::kRingRow];         // the cells of rows nobody uses
    };
    struct Under {                                            // a window under way, or a chunk: rows of who[0]
        uint32_t item = 0;
        int rows = 0, run_rows = 0, bank = 0;
        int64_t last = 0;
        bool trees = false;
        std::vector<Share> who;
        bool chunk = false;
    };
    Batch() = default;
    WindowCall call(const Under& u);
    uint32_t number();                                        // of a new item
    void end(uint32_t item, bool main);                       // its last kernel is queued on the main card, or on the later ones
    bool accept(const Share& x, int row, int bank, std::string& err);             // the rows of a reply that chooses its tokens by itself, from `row` of the window on
    // A guard that has nothing to say about the next `keep` rows (serve/token_guard.hpp). While tokens before them are unread a lazy one does not act: the port has named this window only because it could not
    // have to, and what a client has asked for since takes effect in the first window behind all that was read.
    bool needs_no_guard(const Slot& x, int unread, int keep) const;
    void compose(const std::vector<Share>& who);
    void draft(const std::vector<int>& slot, int block);

    std::shared_ptr<Window> w_;
    bool trees_ = false;
    Drafters* d_ = nullptr;
    PromptPath* path_ = nullptr;
    std::vector<std::unique_ptr<Slot>> slot_;
    std::vector<dense::Stage> cards_;                         // the main one first
    std::vector<Board*> board_;                               // [cards]
    uint8_t* seats_ = nullptr;                                // on the main card [slots]: accept_seat; and the joint stage's working memory
    void* joint_ = nullptr;
    std::vector<cudaStream_t> side_;                          // [cards], beside the windows: a new request's sampling state
    Composition* ring_ = nullptr;                             // mapped, every card reads it
    uint32_t* late_ = nullptr;                                // mapped
    std::deque<Under> under_;                                 // the oldest first
    std::vector<cudaEvent_t> end_[kItems];                    // [cards], of item n at n % kItems, as are
    Clock::time_point began_[kItems]{};                       // when it was queued, and
    double ms_[kItems] = {};
    uint32_t items_ = 0, ended_ = 0, done_ = 0;               // numbered; their last kernels queued; done by the cards
    Clock::time_point seen_{}, asked_{};                      // when item done_ was seen done, when the driver was asked last
    Clock::time_point busy_{};                                // when the cards were last seen at work on something before the open window
    bool sent_ = true;                                        // nothing is queued that the card does not have
    rt::GuardedAccept guarded_;
    uint32_t windows_ = 0;
    int open_rows_ = 0;
    int64_t open_keys_ = 0;
};

}  // namespace bfuzed::muse
