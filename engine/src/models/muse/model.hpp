#pragma once
// The weights of Muse Glimmer on a card, read from a .bfuzed file: every matrix as the product kernels take it (dense/matrix.hpp), whatever its codec and wherever its parts lie.
// Shared by all conversations.
//
//   * The parts lie on the card; what does not fit lies in pinned RAM and streams through two slots in every window (dense/place.hpp, dense/ring.hpp). Of a lossless file the low planes
//     go first, so that its high planes are a model of their own on the card (two_clock.hpp); beside a very long conversation high planes go as well.
//   * When another program needs memory of the card while the engine runs, more of those low planes go to RAM, and come back later (give_back, take_again).
//   * The four norms of a layer are stored without their 1: here they are the factors the kernels multiply by. The last norm is stored as it is.
//   * The token embedding is decoded to BF16 rows in pinned RAM: a window reads 13 KB a row over the bus.
//   * The picture encoder's tensors stay in the file.
//   * Over several cards every card has a Model of its own with a run of the layers, chained by next(). The first one, on the main card, also has the embedding and the head, the
//     last one the last norm.
#include "bfuzed_format.hpp"
#include "dense/matrix.hpp"
#include "dense/ring.hpp"
#include "dense/split.hpp"
#include "memory/card_free.hpp"
#include "memory/locked_ram.hpp"
#include "models/muse/attention.hpp"
#include "models/muse/checked.hpp"
#include "models/muse/kv_cache.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace bfuzed::muse {
// The calls of a window that read weights, in order: four a layer, then the head, in one call or in pieces.
enum Step : int { kStepAttn = 0, kStepOut = 1, kStepMlp = 2, kStepDown = 3 };    // q k v gate | o | gate up | down
inline constexpr int step_of(int layer, Step s) { return 4 * layer + s; }
inline constexpr int kHeadPieces = 6, kHeadStep = 4 * kLayers, kSteps = kHeadStep + kHeadPieces;

struct Layer {
    dense::Matrix q, k, v, gate, o, mlp_gate, mlp_up, mlp_down;
    const float *w_in = nullptr, *w_post_attn = nullptr, *w_pre_mlp = nullptr, *w_post_mlp = nullptr;   // FP32 [kWidth] on the card
};

struct SplitConfig {                         // the model over several cards (dense/split.hpp)
    std::vector<int> card;                   // the main one first; fewer than two: the current card alone
    std::vector<double> speed, bus;          // of each, GB/s: of a window there (dense::window_speed), of its link to RAM; empty: the speed of its memory, the same link for all
    bool if_needed = false;                  // the cards behind the main one only when it cannot hold everything
    std::vector<int> cut;                    // the first layer of the second, third, ... card instead of the plan; one card may then be named twice
    uint64_t window = 0;                     // the buffers of the windows, on every card
    int64_t context = 0;                     // the caches of so many tokens fit beside the layers,
    int64_t wished = 0;                      // of so many where that costs next to nothing (dense::split_layers)
    KvForms kv;                              // of the global layers' cells
    uint64_t reads = 0;                      // what a cycle reads on the main card beside the model (the drafter)
};
struct ModelConfig {
    std::string file;
    std::string sums;                        // where the checksums are: a .f16sum or the file itself; empty: in the file, else <file>.f16sum
    bool verify = true;
    bool keep = false;                       // the file stays in the memory that the computer has to spare: the next start is quicker (cache/file_walk.hpp)
    std::atomic<bool>* stop = nullptr;       // TensorWalk::stop, for the files that are read beside this one
    uint64_t card_limit = 0;                 // the most the engine may take on the card (0: room_on_card, memory/card_free.hpp)
    ByCount later;                           // what is allocated behind the plan and `beside` does not count: kernels, graphs, the drafter's working memory
    uint64_t beside = 0;                     // what has to fit beside the weights: the conversations, their caches, the drafter; on several cards what the main one holds besides
    std::vector<uint64_t> beside_ram;        // the same when low planes of a lossless file go to RAM and two windows shall run then (two_clock.hpp): the first of these that fits; empty: one
                                             // window whatever lies in RAM
    SplitConfig split;
    int layers = 0;                          // a model that ends after so many layers (then the last norm and the head); 0: all of them
    std::function<bool(uint64_t weights, std::string& why)> room_in_ram;       // is there RAM for so many bytes that find no room on the card? Asked before anything is taken; false with a finished sentence. Empty: nobody asks
};

// ModelConfig::later: what the runtime counts as gone when the weights are there, most of it for the kernels, and what the driver counts, which is less.
inline constexpr ByCount kLater{576ull << 20, 256ull << 20}, kLaterSeveral{576ull << 20, 384ull << 20};
// All of a file on the card with so much less left free than wished is still far better than parts of it in RAM. Replies keep their speed down to 370 MiB by the runtime's count and 950 by the driver's.
inline constexpr ByCount kLess{640ull << 20, 256ull << 20};
// The driver counts memory from its first use on. So behind the load the buffers that no window and no prompt has touched yet still look free: with kLater up to 650 MiB, with two clocks 920.
inline constexpr uint64_t kUntouched = 640ull << 20, kUntouchedTwo = 960ull << 20;

struct CardHas {                             // what a plan has to know of a card
    CardFree free;
    double memory_gbps = 0;                  // of its memory; for several cards alone
};

struct ModelInfo {
    uint32_t level = 0;                      // of the file (bfuzed_format.hpp)
    uint64_t card_bytes = 0, ram_bytes = 0, slot_bytes = 0;   // matrices on the card, in RAM, both slots
    ByCount less;                            // the plan leaves so much less free on this card than wished (kLess, or nothing): who counts its room later has to know
    int two_clocks = 0;                      // n: low planes lie in RAM and nothing else, and the n-th of ModelConfig::beside_ram fits beside the rest. 0: none of them does
    bool high_in_ram = false;                // of a lossless file: high planes, too
    int units = 0;                           // copies a window makes from RAM
    double seconds = 0, read_seconds = 0;    // of the whole load, of the walk over the file
    uint64_t read_bytes = 0;
};

class Model {
public:
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    // On the current card, or on those of c.split: then the main card's part. Null with `err`.
    static std::shared_ptr<Model> load(const ModelConfig& c, std::string& err);

    // What load() would do with cards like these (one, or as many as c.split.card names), by the same rules; no card is touched and of the file its tables alone are read. In the order of the layers.
    struct Planned {
        dense::Stage stage;
        ModelInfo info;
        uint64_t tables = 0;                 // beside the matrices, on the card
    };
    struct Tables;                           // of a file, for whoever asks more than once; made by the first call
    static bool plan(const ModelConfig& c, const std::vector<CardHas>& card, std::vector<Planned>& out, std::string& err, std::shared_ptr<const Tables>* kept = nullptr);

    int layers() const { return layers_; }   // of the whole model
    int device() const { return device_; }
    int first() const { return first_; }     // the layers of this card: [first, last)
    int last() const { return last_; }
    const std::shared_ptr<Model>& next() const { return next_; }                  // the layers that follow, on the next card
    std::vector<dense::Stage> stages() const;                                     // device, first, last of this part and those behind it

    const Layer& layer(int l) const { return layer_[static_cast<size_t>(l)]; }
    const dense::Matrix& head() const { return head_; }                           // whole; where head_pieces() has several, its high planes alone are to be had
    // The head as a window multiplies by it, a piece at step kHeadStep + i: whole, or in runs of its rows. The low planes of a lossless head are as large as those of ten layers' MLPs, and two slots
    // that take them in one piece would cost more of the card than it frees; so for the two clocks they come in pieces.
    const std::vector<dense::Matrix>& head_pieces() const { return head_piece_; }
    const float* norm() const { return norm_; }
    const uint16_t* embedding() const { return reinterpret_cast<const uint16_t*>(embedding_.on_card()); }                  // BF16 [kVocab][kWidth], in RAM: where the card sees it
    const RopeTables& rope() const { return rope_; }                              // for every position of the longest context
    uint32_t* dropped() const { return dropped_; }                                // on the card: AttnPrep::dropped of all calls on it
    uint32_t dropped_values() const;                                              // on all cards, by what has run: 0, but for keys and values such as no text has given yet
    dense::Ring& ring() { return ring_; }
    void set_bytes(bool on);                                                      // the compressed matrices of all cards: their products in a window in INT8 (dense::Matrix::bytes); before a window is made
    const ModelInfo& info() const { return info_; }                               // as it is now

    // Low planes of a lossless model change places while the engine runs. Nothing runs on the card meanwhile, and whoever has graphs with exact windows in them drops them (Window::forget): the
    // matrices of this class then have other addresses. High planes never move, so a fast window goes on with its graphs.
    uint64_t can_give() const;                                                    // bytes of the card that can still go to RAM
    uint64_t given() const;                                                       // bytes that went there
    // At least `bytes` go to RAM as far as there are so many and RAM has `ram_floor` left beside them; at most so many come back. What had moved when something failed has its new place.
    bool give_back(uint64_t bytes, uint64_t ram_floor, std::string& err);
    bool take_again(uint64_t bytes, std::string& err);

    // For the check while the engine runs (scrub.hpp), on a thread of its own.
    const std::vector<Checked>& checked() const { return checked_; }              // everything on this card that windows read, and what of it lies in RAM. Without a checksum file nothing
    std::unique_lock<std::mutex> still() const { return std::unique_lock<std::mutex>(moving_); }                          // no part moves while somebody holds it
    Spot where(int part) const;                                                   // the part itself, not the slot it streams through; under still()

private:
    Model() = default;
    friend struct ModelLoader;
    // Where a part of the placement lies: in the block or in memory of its own on the card, or in RAM: in the block there, or, if it went there later, in memory of its own as well.
    struct Home {
        uint8_t *block = nullptr, *ram = nullptr;
        CardRange own;
        bool given = false;
        std::vector<dense::Matrix*> low_of;                   // whose low planes it is
    };
    const uint8_t* address(size_t part) const;                // on the card
    bool lay_out(std::string& err);                           // units, slots and matrices by the places the parts have now

    int device_ = 0, layers_ = kLayers, first_ = 0, last_ = kLayers;
    std::shared_ptr<Model> next_;
    std::vector<Layer> layer_;
    dense::Matrix head_;
    std::vector<dense::Matrix> head_piece_;
    const float* norm_ = nullptr;
    LockedRam embedding_;
    RopeTables rope_;
    uint32_t* dropped_ = nullptr;
    uint8_t *card_ = nullptr, *slots_ = nullptr;
    LockedRam ram_;
    std::vector<dense::Part> part_;
    std::vector<Home> home_;                                  // [part]
    dense::Placement place_;
    dense::Ring ring_;
    ModelInfo info_;
    std::vector<Checked> checked_;
    mutable std::mutex moving_;
};

}  // namespace bfuzed::muse
