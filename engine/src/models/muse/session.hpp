#pragma once
// One conversation of Muse Glimmer on the card: its caches, and a record that says what its next window computes: the position of the first row and the tokens, which are the last
// chosen token and a drafter's drafts, or tokens the host gives (a prompt, a text to score). Both are read on the card, by the same graph, so windows can be queued one behind the
// other. Rows that are not kept need no rollback: the next window starts at the first of them and writes the same cells again before it reads them.
#include "models/muse/kv_cache.hpp"
#include "models/muse/step_kernels.hpp"
#include "models/muse/window.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace bfuzed::muse {
class Session {
public:
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    static std::unique_ptr<Session> make(std::shared_ptr<Window> w, int64_t context, std::string& err, KvForms global = {});
    // On the card of these layers, with the whole context in use.
    static uint64_t bytes(int64_t context, int first = 0, int last = kLayers, KvForms global = {}) { return KvCache::bytes(context + kSpareCells, first, last, global) + 4096; }

    // On the card, 15 of them: the tokens after the anchor (a drafter's output), and the same block's tree. Before the first window, for good; without drafts only windows of one row, or of
    // given tokens.
    void set_drafts(const int32_t* tokens, const DraftTree* tree = nullptr) { drafts_ = tokens, tree_ = tree; }
    void set_state(const WindowState& w) { launch_set_state(w, state_, w_->stream()); }   // queued like a window
    // Queues one window of `rows` rows. `last`: at least the position of its last row; its cells have memory (kv().back). head: also logits.
    bool window(int rows, int64_t last, bool head, std::string& err);
    // The same for the anchor and the first drafts of the tree, `rows` rows in all; `last`: the anchor's position + rows - 1.
    bool tree_window(int rows, int64_t last, std::string& err);
    // Behind the accept of a tree_window: the rows it kept move into place, their cells and what the window has of them. From there on it was a plain window.
    void keep(const KeptWay* kept) { w_->keep_cells(kept, kv_), w_->keep(kept); }

    KvCache& kv() { return kv_; }
    Window& w() { return *w_; }
    WindowState* state() const { return state_; }

private:
    Session() = default;
    std::shared_ptr<Window> w_;
    KvCache kv_;
    WindowState* state_ = nullptr;

    const int32_t* drafts_ = nullptr;
    const DraftTree* tree_ = nullptr;
};

}  // namespace bfuzed::muse
