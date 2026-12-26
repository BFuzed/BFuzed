#pragma once
// Muse Glimmer behind the engine's port (serve/engine_port.hpp): jobs go in, tokens come out through their sinks. One request at a time; the next one starts from the part of its
// prompt the caches still hold. Engine thread only.
//
// When another program needs memory of the card, more low planes of a lossless model go to RAM, between two runs of a reply, two chunks of a prompt, or while nobody asks for anything; later they come back
// (card_room.hpp). The replies are the same.
#include "models/muse/card_room.hpp"
#include "models/muse/parked.hpp"
#include "models/muse/runner.hpp"
#include "models/muse/scrub.hpp"
#include "models/muse/two_clock.hpp"
#include "serve/engine_port.hpp"

#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace bfuzed::muse {
struct PortConfig {
    ModelConfig model;                                        // `beside` is filled in here
    std::string drafter;                                      // its file; empty: plain decoding
    std::optional<std::string> drafter_sums;                  // where its checksums are, as load_drafter takes it
    int64_t context = 0;                                      // tokens; 0: what fits beside the weights, at least kLeastContext even if weights go to RAM for it
    bool two_clocks = true;                                   // a lossless file with its low planes in RAM and a drafter: an exact pass behind a fast window (two_clock.hpp)
    KvForms kv;                                               // of the global layers' cells
    int tree_rows = kTreeRowsByLevel;                         // of a window that checks a tree of drafts (runner.hpp), up to kTreeRows; 0: windows check one path
    int prompt_rows = 2048;                                   // of a prompt's chunks; 0: windows read the prompts, and pictures are refused
    bool fast_prompt = false;                                 // PromptConfig::fast
    uint64_t spare = 0;                                       // of the main card, left free for what is borrowed there for a while (the encoder of pictures)
    uint64_t ram_floor = 4ull << 30;                          // ParkedConfig
    CardRoom::Script card;                                    // what a card asks for, in the place of the driver; none: the driver
    ScrubOptions scrub{.enabled = false};                     // whether the weights are checked while the engine runs (scrub.hpp)
};
inline constexpr int64_t kLeastContext = 32768;
inline constexpr int64_t kLongContext = 131072;               // over several cards, what a conversation should have room for beside the model (SplitConfig::wished)
// Tokens of one conversation that the memory free on every card now has room for, `spare` left on the main one.
int64_t tokens_that_fit(const Model& m, const KvForms& kv, uint64_t spare, uint64_t untouched = kUntouched);
int64_t tokens_in(const CardFree& free, const dense::Stage& layers, const KvForms& kv, uint64_t keep, uint64_t untouched);           // the same of one card with so much free, for its layers

class MusePort : public EnginePort {
public:
    // Loads the model and the drafter and makes one conversation. Null with `err`.
    static std::unique_ptr<MusePort> make(const PortConfig& c, std::string& err);
    // The same around a model that is loaded, with room() for all this beside it, and a drafter's weights or null. `c` as for room().
    static std::unique_ptr<MusePort> make(std::shared_ptr<Model> m, std::shared_ptr<DrafterWeights> d, const PortConfig& c, std::string& err);
    static ModelConfig room(const PortConfig& c, const DrafterWeights* d);        // c.model with what has to fit beside the weights
    static ModelConfig room(const PortConfig& c, uint64_t drafter, bool pages);   // the same by the bytes of a drafter (0: none) and CardFree::pages

    int slots() const override { return 1; }
    bool can_admit(const GenJob&) const override { return !busy_; }
    bool admit(GenJob job, std::string& err) override;
    bool step(std::vector<JobEnd>& finished) override;
    void cancel(uint64_t id) override { if (busy_ && job_.id == id) cancelled_ = true; }
    // The conversation goes to the prompt cache for it.
    bool embed_all(const std::vector<std::vector<int32_t>>& texts, EmbedPooling pooling, const std::function<void(std::vector<float>&&)>& take, const std::function<bool(int)>& go_on, std::string& err) override;
    PortInfo info() const override;
    MemoryRow memory() const override;
    HealthRow health() const override;
    void set_progress(std::function<void()> publish) override { publish_ = std::move(publish); }
    double idle() override;
    void set_wake(std::function<void()> wake) override { waker_.set(std::move(wake)); }
    const std::string& lost() const override { return after_.lost(); }
    Activity& activity() { return activity_; }                // whether a request runs; behind rest() nothing of this engine works, on the cards neither

    // The prompt cache, or null; it outlives the port or is taken away first. Its points end at multiples of kPlace positions, so many are a page of page_bytes().
    size_t page_bytes() const { return KvCache::size(session_->kv().rows_of(0, kPlace)); }
    void set_cache(PrefixBacking* b) { parked_->set_cache(b); }
    void keep_all();                                          // the server stops: the conversation goes there
    void check_weights(ScrubOptions o);                       // while the engine runs (scrub.hpp), from now on, or no more

    const Model& model() const { return *model_; }
    Session& session() { return *session_; }                  // measurements, between two requests: the conversation, and what answers in it
    Decode& decode() { return *runner_; }
    int64_t context() const { return session_->kv().context(); }
    const ReplyStats& stats() const { return stats_; }        // of the last request
    bool two_clocks() const { return fast_ != nullptr; }
    int prompt_rows() const { return prompt_ ? prompt_->chunk_rows() : 0; }       // of a prompt's chunks

private:
    using Clock = std::chrono::steady_clock;
    MusePort() = default;
    void rest() const;                                        // until nothing runs on the cards any more
    bool give(int32_t token, const float* logprobs);
    bool stopping() const { return cancelled_ || (job_.cancel && job_.cancel->load()); }
    // Other programs and the card (card_room.hpp). `reading`: a prompt is being read, between two of its chunks.
    bool card_wants(bool reading = false);                    // `wanted_` is not 0, and there is something to move
    void mind_card(bool reading = false);                     // then it moves, once nothing runs on the card any more

    std::shared_ptr<Model> model_;
    std::unique_ptr<Drafter> drafter_;
    std::unique_ptr<Session> session_;
    std::unique_ptr<PromptPath> prompt_;                      // over several cards on the streams of the session's window
    std::shared_ptr<Window> fast_;                            // of the two clocks: high planes alone, so its graphs outlive every move
    std::unique_ptr<Decode> runner_;
    std::unique_ptr<Parked> parked_;
    std::unique_ptr<CardRoom> card_;                          // null: nothing of this model can move
    int64_t wanted_ = 0;                                      // CardRoom::wants, until it is done
    uint64_t ram_floor_ = 0;

    GenJob job_;
    bool busy_ = false, cancelled_ = false, closed_ = false;  // closed: the sink wants no more
    bool done_ = false;                                       // the reply ended with its first token
    int cached_ = 0, emitted_ = 0;
    Held held_;
    ReplyStats stats_;
    double prefill_tps_ = 0, decode_tps_ = 0;
    uint64_t hits_ = 0;
    uint32_t dropped_ = 0;                                    // check_cells
    Clock::time_point published_{};
    std::function<void()> publish_;
    mutable PassClock passes_;                                // of the check of the weights
    Activity activity_;
    Waker waker_;
    BehindRest after_;
    std::unique_ptr<WeightScrub> scrub_;                      // ends first
};

}  // namespace bfuzed::muse
