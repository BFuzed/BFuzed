#pragma once
// Cells of Muse Glimmer's conversations outside the slots: what lets a prompt go on where the slot alone could not (prompt_reuse.hpp says where).
//
//   * Points. The ring of a window layer holds the last positions only, so a conversation cannot go back to the end of its last prompt once a reply has run on; and there its next turn parts
//     from it whenever the client leaves out the thinking. So the rings' cells before that place go to pinned RAM while the reply begins, and come back from there. The global layers' cells are
//     all in the slot still.
//   * The prompt cache (prefix_backing.hpp). A conversation that gives up its slot goes there as the places its next turn can go on from: the global layers' cells by pages of kPlace
//     positions, and as the state of a place the rings' cells before it.
//
// The copies run beside the windows, on streams of their own. Engine thread only; one for all conversations of a port.
#include "models/muse/kv_cache.hpp"
#include "models/muse/model.hpp"
#include "models/muse/prompt_reuse.hpp"
#include "prefix_backing.hpp"
#include "serve/engine_port.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace bfuzed::muse {
struct RingCells {                                            // pinned
    uint8_t* at = nullptr;
    std::vector<cudaEvent_t> used;                            // on every card, behind the last copy from or to it
    RingCells() = default;
    RingCells(const RingCells&) = delete;
    RingCells& operator=(const RingCells&) = delete;
    ~RingCells();
};

struct ParkedConfig {
    int64_t spare = 0;                                        // of the rings: Held::start
    int conversations = 1;
    uint64_t ram_floor = 4ull << 30;                          // RAM that stays free: below it no more copies of rings
};

// A request has ended: says so if values of lossless cells were not kept (kv/kv_form.hpp) since the last call. told: how many it knew then.
void check_cells(const Model& m, const KvForms& kv, uint32_t& told);

class Parked {
public:
    static constexpr int kPoints = 2;                         // of a conversation: the ends of its last two prompts. A client that asks for something else in between goes back to the first
    static constexpr int kMostPoints = 32;                    // of all: 2.6 GB
    static constexpr int64_t kLeast = 512;                    // tokens: fewer are read again as fast
    static constexpr size_t kBytes = static_cast<size_t>(kWindow * KvCache::kRingRow);                                  // of a point: 82 MB
    static uint64_t most_bytes(int conversations) { return static_cast<uint64_t>(std::min(kPoints * conversations, kMostPoints)) * kBytes; }

    ~Parked();
    // `main`: the stream of the windows on each of the cards.
    static std::unique_ptr<Parked> make(const std::vector<dense::Stage>& cards, const std::vector<cudaStream_t>& main, const ParkedConfig& c, std::string& err);

    // Cells to RAM, one stretch behind the other, or `back` into cells that have memory. Nothing on the cards may use them; returns when it is done.
    bool copy(const std::vector<KvCache::Bytes>& cells, uint8_t* ram, bool back, std::string& err);

    // All chunks of the conversation's prompt are queued: a point at its end, unless it is short. False: there is no RAM for it, until another conversation gives up a point.
    bool mark(Held& h, const KvCache& kv);
    // Rows below that position are about to be queued: waits for the copy of the last point if they take the place of what it reads. It is done long before.
    void before(const Held& h, int64_t position) const { if (!h.points.empty() && position > h.points.back().at + c_.spare) wait(h); }
    // The rings as they were at the last point: behind Held::go_on from a point. Nothing on the cards uses the slot; ready() says when the prompt may be read.
    void restore(const Held& h, const KvCache& kv);
    bool ready(const Held& h) const;
    void wait(const Held& h) const { if (!h.points.empty()) wait(*h.points.back().cells); }                            // until nothing copies from or to the slot

    // The prompt cache, or null; it outlives this or is taken away first.
    void set_cache(PrefixBacking* c) { cache_ = c; }
    const PrefixBacking* cache() const { return cache_; }
    void report(PortInfo& i) const;                           // what the prompt cache says about itself
    int64_t find(const std::vector<int32_t>& prompt, const PromptShape& p) const;                                       // the longest place of the prompt that is stored; 0: none
    void store(const Held& h, const KvCache& kv);             // the conversation leaves its slot, which nothing on the cards uses any more
    // The beginning of a prompt, which another conversation has too. The slot holds it, its rings can go back to that place, and nothing on the cards uses it now.
    void store_shared(const std::vector<int32_t>& prompt, int64_t at, const KvCache& kv);
    // A stored place comes into a slot whose cells have memory; as restore(). False: it is gone.
    bool load(const std::vector<int32_t>& prompt, int64_t place, Held& h, const KvCache& kv);

private:
    static constexpr size_t kStaging = 16u << 20;
    Parked() = default;
    std::shared_ptr<RingCells> room(Held& h);
    void store(const std::vector<int32_t>& tokens, int64_t at, const KvCache& kv, const RingCells* point, StateImage& state);
    void send(const std::vector<KvCache::Bytes>& cells, RingCells& r, bool back);
    void wait(const RingCells& r) const;
    size_t card(int device) const;

    ParkedConfig c_;
    PrefixBacking* cache_ = nullptr;
    std::vector<dense::Stage> cards_;
    std::vector<cudaStream_t> main_, side_;                   // [cards]
    std::vector<cudaEvent_t> read_;                           // [cards]: behind a prompt's chunks
    uint8_t* staging_ = nullptr;                              // pinned [2][kStaging]
    std::vector<std::shared_ptr<RingCells>> pool_;
};

}  // namespace bfuzed::muse
