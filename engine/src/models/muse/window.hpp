#pragma once
// The window of Muse Glimmer: up to 64 rows through all layers and the head, captured in CUDA graphs. A Window is the machinery of one stream: the buffers between the calls, the
// graphs. It has no conversation of its own: a call names the caches its rows belong to, and a kernel of the caller's says which tokens and positions the rows are.
//
//   * A graph depends on the number of rows, on the power of two that bounds the keys of the global layers (it sizes their launches, never a result), on whether the head runs, and
//     on what the caller binds (its caches, its stage kernel: WindowCall::bind names them). The first window of a shape runs direct, the second one is captured. A window of several
//     conversations is captured at once: its stage may wait for the host, which could not queue hundreds of kernels behind it.
//   * Everything that changes from one window to the next is read on the card, so windows can be queued one behind the other.
//   * A row's bits depend on the row alone: not on the window's size, the rows beside it, or the place of the weights.
//   * Over several cards (Model::next) a window has buffers, a stream and graphs on each of them, and the rows cross through links (dense/link.hpp): the main card embeds and runs its
//     layers, each later card waits for the rows of the one before it, and the last one hands the final states back to the main card for the head. All graphs are queued at once.
//     Two cards work at the same time only on different windows (begin and end). A card named twice has one stream: then everything runs one after the other.
//   * Windows under way together share all buffers but the ones that live from begin to end, the positions and the taps: every bank has its own.
#include "dense/link.hpp"
#include "dense/product.hpp"
#include "models/muse/attention.hpp"
#include "models/muse/drafter.hpp"
#include "models/muse/kv_cache.hpp"
#include "models/muse/model.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace bfuzed::muse {
struct WindowConfig {
    int rows = dense::kRows;                                  // the most a call computes, up to dense::kMaxRows
    bool taps = false;                                        // keep what a drafter reads
    bool high_only = false;                                   // lossless matrices: their high planes alone, a fast draft of the exact model; nothing streams then
    bool rough = false;                                       // with it: a product's input in one BF16 part instead of two
    int banks = 1;                                            // over several cards: windows that may be under way at once, begun and not ended (on one card there is one)
};

struct WindowCall {
    int rows = 1;
    int bank = 0;
    int64_t last = 0;                                         // at least the position of every row; the cells up to it have memory
    bool head = true;                                         // also logits()
    const KvCache* kv = nullptr;                              // the conversation of all rows; with run_rows: any one of theirs, they are laid out alike
    bool ways = false;                                        // the rows are drafts of a tree, not neighbours (draft_tree.hpp): the stage writes way() as well
    int run_rows = 0;                                         // > 0: the rows belong to several conversations, whose table() the stage writes, in runs of at most 1 or kRunRows rows
    const KvAhead* ahead = nullptr;                           // [kLayers]: the rows run ahead of their cache and keep to cells of their own
    // The first kernels of the window (captured with it): they write the rows' tokens and positions.
    std::function<void(int32_t* tokens, int32_t* pos, cudaStream_t s)> stage;
    // Of several conversations over several cards: the first kernel on each later card (1, 2 ..). It writes the table of that card; the positions come with the rows.
    std::function<void(size_t card, KvTable* table, cudaStream_t s)> table;
    uint64_t bind = 0;                                        // names the cache and the stage: calls with other pointers in them are other graphs
};

// An observer: called between the calls of a window, which then runs direct. step -1: after the embedding; else after everything of the step, x the residual.
struct WindowProbe {
    virtual ~WindowProbe() = default;
    virtual void after(int step, const float* x, int rows, cudaStream_t s) = 0;
};

class Window {
public:
    ~Window();
    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    static std::unique_ptr<Window> make(std::shared_ptr<Model> m, const WindowConfig& c, std::string& err);
    static uint64_t bytes(const WindowConfig& c);             // on the card
    static int64_t keys_of(int64_t last);                     // the bound of the global layers' keys for rows up to position `last`: a power of two

    // Queues a window behind the work on the stream.
    bool run(const WindowCall& c, std::string& err) { return begin(c, err) && end(c, err); }
    // The same in two halves: begin() the layers of all cards, end() the main card's rest: the final states, the head, the taps. Every window that has begun is ended, in the same
    // order and with the same call. The cards overlap when windows of two banks take turns like this: end of the first one (with all that needs its logits), begin of the next one in
    // its bank, then the same for the second. On one card begin() is the whole window.
    bool begin(const WindowCall& c, std::string& err);
    bool end(const WindowCall& c, std::string& err);
    void forget(uint64_t bind);                               // drops the graphs of a binding (its caches go away)
    void forget();                                            // all graphs: matrices have other addresses (Model::give_back)

    cudaStream_t stream() const { return s_; }
    cudaStream_t stream_on(int card) const { return m_->device() == card || !next_ ? s_ : next_->stream_on(card); }   // of this window's part there
    const Model& model() const { return *m_; }
    const int32_t* tokens() const { return tokens_; }         // of the last window's rows, on the card
    int rows() const { return c_.rows; }                      // the most a call computes
    int banks() const { return c_.banks; }
    const int32_t* positions(int bank = 0) const { return pos_[static_cast<size_t>(bank)]; }      // of the rows of the bank's last window, on the card
    RowWay* way() const { return way_; }                      // on the card, [rows]: of a window with `ways`
    // Behind the accept of a window with `ways`: taps and positions of the rows that a tree kept move to the front of its rows, where a plain window of them would have them. The tree is
    // the whole window, or `rows` rows from `row` on.
    void keep(const KeptWay* kept, int bank = 0, int row = 0, int rows = kTreeWay) {
        taps_keep(taps_[static_cast<size_t>(bank)] + static_cast<int64_t>(row) * kTapWidth, pos_[static_cast<size_t>(bank)] + row, kept, s_, rows);
    }
    // And before that their cells in the conversation's cache, on every card: a later one hears from the main card which rows were kept, and has moved them before its next window.
    void keep_cells(const KeptWay* kept, const KvCache& kv, int bank = 0, int row = 0);
    KvTable* table() const { return table_; }                 // on the card: whose rows a window of several conversations holds
    const float* logits() const { return logits_; }           // [rows][kVocab]
    const float* xn() const { return xn_; }                   // [rows][kWidth]: what the head multiplies
    const float* taps(int bank = 0) const { return c_.taps ? taps_[static_cast<size_t>(bank)] : nullptr; }                      // [rows][kTapWidth]
    const dense::Scratch& scratch() const { return scratch_; }   // of the products on this stream
    // Its memory for a chunk of a prompt on the same stream: from the residual to the operands. A window writes all of it before it reads it; what the last one has left there (logits, final states, taps) is
    // lost. On one card.
    uint8_t* lend() const { return reinterpret_cast<uint8_t*>(x_); }
    size_t lend_bytes() const { return static_cast<size_t>(static_cast<uint8_t*>(attn_scratch_) - lend()); }
    static size_t lend_bytes(const WindowConfig& c);
    bool check(std::string& err) const;                       // of the calls made so far
    bool healthy(std::string& err) const;                     // asked while windows run, no wait: every card still works and hands its rows on
    int graphs() const { return static_cast<int>(graph_.size()); }

private:
    Window() = default;
    enum Part : int { kWhole, kFront, kMiddle, kBack };       // what a graph holds: a window on one card; the main card's layers; a later card's; the main card from the final states on
    struct Shape {
        uint64_t bind;
        int64_t keys;
        int rows, run_rows, bank;
        bool head, ways;
        Part part;
        auto operator<=>(const Shape&) const = default;
    };
    struct Inputs { dense::Target target[dense::kMaxTargets]; int n = 0; const void* at[dense::kMaxTargets] = {}; };
    Inputs inputs(std::initializer_list<const dense::Matrix*> w) const;
    static std::unique_ptr<Window> make_part(std::shared_ptr<Model> m, const WindowConfig& c, const Window* main, std::string& err);   // main: the parts before this one, or null
    bool make_links(std::string& err);
    size_t bank(const WindowCall& c) const { return m_->first() ? 0 : static_cast<size_t>(c.bank); }                            // a later card is done with a window when it has sent it on
    Shape shape(Part part, const WindowCall& c, int64_t keys) const { return {c.bind, keys, c.rows, c.run_rows, static_cast<int>(bank(c)), c.head, c.ways, part}; }
    bool returns(const WindowCall& c) const;                  // several cards: something comes back to the main one
    bool streams() const;                                     // parts of the model lie in RAM, on whichever card's layers they are
    bool direct(Part part, const WindowCall& c, int64_t keys, std::string& err);
    bool capture(Part part, const WindowCall& c, int64_t keys, std::string& err);   // unless it is there
    bool start(Part part, const WindowCall& c, int64_t keys, std::string& err);     // with a probe: direct
    void body(Part part, const WindowCall& c, int64_t keys);
    void layers(const WindowCall& c, int64_t keys, bool whole);
    void head(const WindowCall& c, const void* operand, dense::Ring* ring);
    uint64_t lay_out(uint8_t* base);

    WindowConfig c_;
    std::shared_ptr<Model> m_;
    cudaStream_t s_ = nullptr;
    uint8_t* block_ = nullptr;
    int32_t* tokens_ = nullptr;
    std::vector<int32_t*> pos_;                               // [banks]
    std::vector<float*> taps_;                                // [banks]
    KvTable* table_ = nullptr;
    RowWay* way_ = nullptr;
    float *x_ = nullptr, *y_ = nullptr, *xn_ = nullptr, *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *gate_ = nullptr, *qn_ = nullptr, *raw_ = nullptr, *logits_ = nullptr;
    void *op_[dense::kMaxTargets] = {}, *op_o_ = nullptr, *op_down_ = nullptr, *attn_scratch_ = nullptr;
    dense::Scratch scratch_;
    WindowProbe* probe_ = nullptr;
    std::map<Shape, cudaGraphExec_t> graph_;                  // null: the shape has run once, direct

    // Several cards: the part of the next card, whose window belongs to this one; the links by their receiver (`_in`), and where this part sends.
    std::unique_ptr<Window> next_;
    size_t card_ = 0;                                         // of this part in the chain
    std::vector<cudaEvent_t> done_;                           // [banks]: with parts in RAM, this card's layers of the bank's window
    bool own_stream_ = true;
    std::unique_ptr<dense::Link> rows_in_, final_in_, tap_in_[kTaps], kept_in_;
    KeptWay* kept_ = nullptr;                                 // a later card: what the main one sent last, and the position of that tree's anchor
    int32_t* kept_at_ = nullptr;
    const dense::Link *rows_out_ = nullptr, *final_out_ = nullptr, *tap_out_[kTaps] = {};
};

}  // namespace bfuzed::muse
