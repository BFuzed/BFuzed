#pragma once
// Muse Glimmer behind the engine's port (serve/engine_port.hpp) for 1 to 64 requests at once. A request is a slot of a Batch from its first token to its last; a request alone is a
// window with the rows of one conversation, by the same graphs. Engine thread only.
//
//   * Requests enter first come first served, when a slot is free and their prompt and a reserve fit beside what the running ones are promised (batch_books.hpp).
//   * A prompt is read in chunks between the windows of the others, which get as much time after a chunk as it took, less when more prompts wait than requests answer. Its last tokens
//     (prompt_reuse.hpp) ride in the windows of the others: their rows take the place of the drafts that are least likely to be kept.
//   * The rows of a window are shared by what they are likely to bring (batch_rows.hpp). Where that depends on the drafts just made, the window stands ready on the card until the host
//     has read them; else windows are queued ahead. A reply's drafts are a tree wherever its request allows one (tree_takes). From a dozen requests or so on nobody drafts,
//     and the memory of the drafter's contexts goes to more conversations.
//   * Where a reply repeats what the conversation has said before, a window checks that in the place of the drafter's drafts (repeats.hpp): with several requests in the rows it has anyway,
//     alone in windows as long as the copy is worth. Those are queued one by one, each when the end of the one before it is known, and the drafter rests until the copy breaks off.
//   * A running request that cannot grow is not failed: the newest one goes to RAM and comes back, oldest first, when there is room again; meanwhile nobody new enters.
//   * When another program needs memory of a card (card_room.hpp), conversations that wait for a next turn give theirs. Those that run go on, and new ones enter, as long as the card is not nearly full; then the newest
//     one leaves. The oldest one stays and may grow as if nothing had happened: slower perhaps, but it comes to its end. Once the other program is done, all is as before.
//   * A request that has ended leaves its slot when the windows queued before its end have run. The slot's cells stay as long as nobody needs the memory: a prompt that continues what
//     such a slot holds starts from there. When they are given up, the prompt cache gets them, and a prompt that continues what is stored starts from that (prompt_reuse.hpp, parked.hpp).
//   * A beginning that two conversations share (a system message with tools, a document) goes to the prompt cache when it is read for the second time, or for the first if the second is waiting
//     already: all others start from there.
//   * A text whose vector is asked for is read while no request runs, in an empty slot. If every slot holds a conversation, the one that has waited longest goes to the prompt cache for it.
//     Of a list the texts that one chunk takes are read together, as many as there are empty slots: a chunk takes nearly as long for a few rows as for some hundred.
//   * Over several cards as many windows are under way as there are cards, each with its share of the requests, and every card always has one to compute (batch.hpp). So several
//     requests together get the speed of all cards; one alone waits for itself. Where one card has most of the layers, a window for all of them brings more (windows_for).
#include "models/muse/batch.hpp"
#include "models/muse/batch_books.hpp"
#include "models/muse/batch_rows.hpp"
#include "models/muse/card_room.hpp"
#include "models/muse/parked.hpp"
#include "models/muse/prompt_pictures.hpp"
#include "models/muse/repeats.hpp"
#include "models/muse/scrub.hpp"
#include "serve/engine_port.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace bfuzed::muse {
struct BatchPortConfig {
    int slots = 8;
    int64_t context = 32768;                                  // tokens a conversation may reach
    int prompt_rows = 1024;                                   // the longest chunk of a prompt; 0: windows read prompts
    bool fast_prompt = false;                                 // PromptConfig::fast
    KvForms kv;                                               // of the global layers' cells, in all conversations
    int64_t pieces = 0;                                       // memory for conversations on every card, of KvCache::kPiece; 0: room_on_card, memory/card_free.hpp
    uint64_t spare = 0;                                       // and less this on the main one, for what is borrowed there for a while (the encoder of pictures)
    uint64_t keep = 0;                                        // of what the runtime lets this process take, what stays free whatever the conversations need (--vram)
    std::function<std::unique_ptr<Drafters>(const Batch&, std::string& err)> drafter;   // null: no drafts
    WindowCosts costs;                                        // zeros: measured at the start
    int windows = 0;                                          // over several cards, into how many windows under way the replies are divided; 0: what brings more by those times (windows_for)
    int tree_rows = kTreeRowsByLevel;                         // of a tree of drafts in a window that need not be shared, up to kTreeRows; 0: paths alone
    int copies = 0;                                           // beside a drafter: drafts from the conversation itself behind a repeat of so many tokens at least; 0: none
    int64_t reserve = 256;                                    // tokens a request is promised beyond those it has
    uint64_t ram_floor = 4ull << 30;                          // ParkedConfig
    CardRoom::Script card;                                    // what a card asks for, in the place of the driver; none: the driver
    ScrubOptions scrub{.enabled = false};                     // whether the weights are checked while the engine runs (scrub.hpp)
};

// What conversations may take of a card on which the weights lie and the windows have run, but no prompt yet. `less`: ModelInfo::less, `keep`: BatchPortConfig::keep.
inline uint64_t room_for_conversations(const CardFree& free, ByCount less, uint64_t keep) { return std::min(room_on_card(free, {0, kUntouched / 2}, less), free.own > keep ? free.own - keep : 0); }

class BatchPort : public EnginePort {
public:
    ~BatchPort() override;
    static std::unique_ptr<BatchPort> make(std::shared_ptr<Model> m, const BatchPortConfig& c, std::string& err);

    int slots() const override { return batch_->slots(); }
    bool can_admit(const GenJob& job) const override { return admit_check(job) == AdmitBlock::None; }
    AdmitBlock admit_check(const GenJob& job) const override;
    bool admit(GenJob job, std::string& err) override;
    bool step(std::vector<JobEnd>& finished) override;
    void cancel(uint64_t id) override;
    PortInfo info() const override;
    MemoryRow memory() const override;
    HealthRow health() const override;
    void let_go() override { while (drop_waiting()) {} }
    bool embed_all(const std::vector<std::vector<int32_t>>& texts, EmbedPooling pooling, const std::function<void(std::vector<float>&&)>& take, const std::function<bool(int)>& go_on, std::string& err) override;
    void set_progress(std::function<void()> publish) override { publish_ = std::move(publish); }
    double idle() override;
    void set_wake(std::function<void()> wake) override { waker_.set(std::move(wake)); }
    const std::string& lost() const override { return after_.lost(); }
    Activity& activity() { return activity_; }                // whether requests run; behind rest() nothing of this engine works, on the cards neither

    // The prompt cache, or null; it outlives the port or is taken away first. Its points end at multiples of kPlace positions, so many are a page of page_bytes().
    size_t page_bytes() const { return KvCache::size(batch_->kv(0).rows_of(0, kPlace)); }
    void set_cache(PrefixBacking* b) { parked_->set_cache(b); }
    void keep_all();                                          // the server stops: every conversation that waits for a next turn goes to the cache

    // How many times as often as the drafter says its draft j on a path is kept, or (kTree) the drafts of a tree all together.
    static constexpr int kTree = kDrafts;
    double trust(int draft) const { return (kept_[static_cast<size_t>(draft)] + kTrustFrom) / (likely_[static_cast<size_t>(draft)] + kTrustFrom); }
    int64_t context() const { return c_.context; }
    const WindowCosts& costs() const { return c_.costs; }
    // windows, their rows, those given to a slot, tokens chosen, windows with drafts, windows named late, replies that had a tree in a window; chunks of prompts, rows of prompts in windows;
    // conversations moved to RAM; rows of the drafter's blocks behind windows with drafts, one block a window counted; replies that had copied drafts in a window, such drafts, those kept;
    // over several cards, windows that had all replies
    struct Stats { uint64_t windows = 0, rows = 0, used = 0, tokens = 0, drafted = 0, waits = 0, trees = 0, chunks = 0, riding = 0, moves = 0, block = 0, copies = 0, copied = 0, copies_kept = 0, whole = 0; };
    const Stats& stats() const { return stats_; }

private:
    using Clock = std::chrono::steady_clock;
    struct Live {                                             // a request
        GenJob job;
        std::vector<int32_t> key;                             // the conversation as the caches compare it: the prompt, its pictures by their content, then what has been chosen
        std::unique_ptr<PromptPictures> pictures;             // while the prompt is read
        int slot = 0;
        int64_t n = 0, cached = 0, read = 0;                  // tokens of the prompt, those the slot held already, those whose rows are queued: up to the last one, which runs in a window
        int64_t pos = 0;                                      // of the prompt's last token, then of the last chosen one, by the records read so far
        int64_t reached = 0;                                  // past the last position the slot's windows may have written
        int emitted = 0;
        uint32_t before = 0;                                  // the last item of the request that had the slot before
        PromptShape shape;                                    // of its prompt
        Held::Start start;                                    // where it goes on in its slot, or
        int64_t stored = 0;                                   // at a place of the prompt cache
        enum { Waits, Comes, Settled } cells = Waits;         // Waits: the slot is in use, or what it holds has to be stored first; Comes: what the prompt goes on from is on its way
        int64_t chunks = 0;                                   // up to here its prompt is read in chunks, the rest by windows
        int64_t share = 0;                                    // a place of its prompt up to where another one is the same: it is stored when the reading has come so far
        bool look = false;                                    // a prompt before it does so: its own reading waits for that
        bool running = false;                                 // the whole prompt is queued
        bool tree = false;                                    // its drafts may be a tree
        bool leaving = false;                                 // its memory is needed: it goes to RAM as soon as its queued windows have run
        bool away = false;                                    // its cells are in RAM
        std::vector<uint8_t> image;
        bool ended = false, hit_stop = false, cancelled = false, failed = false;
        std::string err;
        bool fresh = false;                                   // drafts were asked for behind its last window; else what its record holds is worth nothing
        int block = kBlock;                                   // the length of their block
        Chances chances, usual;                               // of its last drafts, drafts number `drafts`; of all its drafts, the later ones count more
        struct Hope { int rows = 0; bool tree = false; std::array<float, kTreeRows - 1> kept{}; int match = 0; std::vector<int32_t> copy; int drafts = 0; };
        std::array<float, kTreeRows - 1> said{};              // the chances as the drafter gives them;
        std::deque<Hope> hopes;                               // for the windows whose records are not read, rows 0 where the drafts in it were not known yet; the copied drafts it had, and
                                                              // the length of the repeat behind them
        std::unique_ptr<Repeats> repeats;                     // null: no copied drafts
        bool copying = false;                                 // alone, and its last window had copied drafts
        int wide = 0;                                         // copied drafts its next window is made for
        uint32_t drafts = 0;
        uint64_t drafted = 0, kept = 0;                       // JobEnd::drafted, kept: Hope::drafts, the rows behind the first one of each of its windows, all branches of a tree included
        std::vector<int32_t> out;                             // chosen, not handed over yet
        std::vector<LogprobRow> lp;
        Clock::time_point since{};                            // when its prompt began
    };
    struct Seat {                                             // a slot
        enum { Free, Closing, Taken } state = Free;           // Closing: its request has ended, windows queued before that still run
        Held held;                                            // the conversation in its cells; of a request that runs there: what it went on from, and its points
        uint64_t turn = 0;                                    // when its request ended: the smaller, the older
        int64_t backed = 0;                                   // positions that have memory, in the cache and in the drafter's context
    };
    BatchPort() = default;
    Pieces pieces_of(int64_t positions) const;                // memory of a conversation
    bool take_texts(std::string& err);                        // nothing runs, and the cards are awake
    bool back_text(size_t slot, int64_t rows, bool drop, std::string& err);       // memory for a text in an empty slot; `drop`: conversations that wait give theirs for it
    bool embed_one(const std::vector<int32_t>& text, EmbedPooling pooling, const std::function<bool(int)>& go_on, std::vector<float>& out, std::string& err);
    int seat_for(const std::vector<int32_t>& prompt, const PromptShape& shape, Held::Start& start) const;            // a slot, and from where the prompt goes on there; < 0: none
    int64_t computed(const Live& l) const { return l.running ? l.pos : l.read; }                                      // positions whose cells are there when nothing of l is queued
    bool here(const Live& l) const { return !l.ended && !l.leaving && !l.away; }
    bool backed(const Live& l, int64_t positions) const { return seat_[static_cast<size_t>(l.slot)].backed >= std::min(positions, c_.context + kSpareCells); }
    bool will_draft(size_t n) const;                          // when n requests with ordinary text run
    std::vector<int> whole(const std::vector<Live*>& run, int most) const;        // rows of these replies that need no choice, because together they are `most` at most; else nothing
    bool weigh_contexts(std::string& err);
    bool draft_anew(const std::vector<Live*>& who, int block, std::string& err);  // drafts for those that have none
    int most_rows(const Live& l) const;                       // of its reply that l can use in the next window; 0: it sits out
    int64_t unread(const Live& l) const;                      // rows of its prompt that can be computed now
    void keep(size_t slot);                                   // the slot gives up the conversation it holds: it goes to the prompt cache
    bool settle(Live& l);                                     // the slot gives up what it held, and gets what l goes on from; false: not yet
    void find_twins(Live& l);
    void mark(Seat& s, const KvCache& kv);                    // a point at the end of its prompt
    void begin_reading(Live& l);
    void divide();                                            // the replies among the windows under way
    std::vector<Live*> ready(int64_t keys);                   // those with rows of their replies in the next window, whose positions stay below `keys`
    bool collect();                                           // reads the records that are there
    void take(Live& l, const Batch::Record& r);
    void deliver();
    bool advance(std::string& err);                           // queues what can be queued
    void drop(size_t slot);                                   // gives a slot's memory back
    bool drop_waiting();                                      // that of the conversation that has waited longest for its next turn; false: none waits
    void mind_cards();                                        // other programs: room_ and what is owed to them
    void make_way();                                          // conversations that wait give what is owed
    bool alone(const Live& l) const;                          // it is the oldest one, and no other one holds memory
    bool grow(Live& l, int64_t positions);                    // memory for its cells; false: there is none now
    bool move(std::string& err);                              // conversations to RAM and back
    bool start(std::string& err);                             // requests whose prompt is queued begin to answer
    RowPlan plan(const std::vector<Live*>& run, int most) const;
    int copies(Live& l, int rows) const;                      // copied drafts for so many rows of a window, if they are worth more than the drafter's; else 0
    int copies_alone(Live& l) const;                          // for a window of its own
    bool read_chunk(Live& l, bool beside, std::string& err);
    std::vector<Share> name(const std::vector<Live*>& run);   // the rows of the open window
    void leave(std::vector<JobEnd>& finished);
    void fail_all(const std::string& err);

    BatchPortConfig c_;
    std::shared_ptr<Model> model_;
    std::vector<dense::Stage> cards_;
    std::unique_ptr<Batch> batch_;                            // the others use its streams and outlive nothing of it
    std::unique_ptr<PromptPath> path_;
    std::unique_ptr<Drafters> drafter_;
    std::unique_ptr<Parked> parked_;
    int ring_ = 0, most_ = 0;                                 // cells of a window layer; the most rows of a window
    int tree_ = 0, block_ = kBlock;                           // the most rows of a tree, 0: no trees; of any reply in a window
    int lead_ = 2 * kBlock;                                   // cells behind a conversation's last token: its next window writes the first `block_`, the drafts after that window reach through the rest
    std::vector<std::unique_ptr<Live>> live_;                 // in the order of their arrival
    Pieces room_{}, whole_room_{};                            // for conversations: now, and when no other program needs any of it
    std::vector<Book> book_;                                  // [slot]
    std::vector<Seat> seat_;                                  // [slot]
    uint64_t turns_ = 0;
    int shares_ = 1;                                          // windows the replies are divided into (divide)
    size_t divided_ = 0;                                      // so many replies, when that was last weighed;
    uint64_t weigh_at_ = 0;                                   // the window when it is weighed again
    RowPlan plan_;                                            // the replies' rows of the open window, or of the last one
    int run_rows_ = 0;                                        // of the open window
    bool ways_ = false;                                       // the open window takes trees
    bool contexts_ = false;                                   // the conversations have contexts for the drafter
    int plain_ = 0;                                           // windows without drafts, one behind the other
    static constexpr double kTrustFrom = 8;                   // drafts that count as kept exactly as often as said, at first
    std::array<double, kDrafts + 1> likely_{}, kept_{};       // of draft j of all paths, of all trees: the sum of the chances the drafter gave, and how often they were kept; older ones fade
    uint32_t drafted_ = 0;                                    // the last item that touches a context
    uint32_t chunk_ = 0;                                      // number of the chunk that has not ended yet
    Clock::time_point rest_until_{};                          // when the others have had as much time as the last chunk took
    Stats stats_;
    uint64_t hits_ = 0;
    uint32_t dropped_ = 0;                                    // check_cells
    double prefill_tps_ = 0, decode_tps_ = 0;
    uint64_t rated_ = 0;                                      // tokens at the start of the span decode_tps_ is measured over, which began at rate_from_
    Clock::time_point published_{}, full_until_{}, rate_from_{}, checked_{};
    std::function<void()> publish_;
    mutable PassClock passes_;                                // of the check of the weights
    struct Card { std::unique_ptr<CardRoom> room; int64_t owed = 0; };                                               // pieces
    std::vector<Card> card_;                                  // [cards]
    Activity activity_;
    Waker waker_;
    BehindRest after_;
    std::unique_ptr<WeightScrub> scrub_;                      // ends first
};

}  // namespace bfuzed::muse
