#pragma once
// The DFlash2 drafter of Muse Glimmer on the card: five layers of the model's width that read the model's residual after five of its layers and write 15 tokens ahead in one
// pass. It only proposes: the model checks every draft, so its precision changes the speed and never the output. All calls enqueue work on the stream (capture-safe, no host
// wait): positions and the anchor are read on the card, so drafts and windows can be queued one behind the other.
#include "dense/product.hpp"
#include "models/muse/checked.hpp"
#include "models/muse/draft_tree.hpp"
#include "models/muse/geometry.hpp"

#include <cuda_runtime.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace bfuzed::muse {
inline constexpr int kBlock = 16;                             // the anchor and 15 drafts
inline constexpr int kDrafts = kBlock - 1;
inline constexpr int kTapWidth = kTaps * kWidth;              // a row of taps: the residuals after kTapLayer[0..4], one behind the other, FP32

struct DraftOut {                                             // on the card, and a copy in mapped host memory whose `seq` is written last
    int32_t token[kDrafts];                                   // zeros behind the end of a shorter block,
    float conf[kDrafts];                                      // the drafter's own probability of each draft, too
    uint32_t seq;
    // Of the tree, where there is one, with a number of its own:
    uint32_t tree_seq;
    float chance[kTreeRows - 1];                              // that rows 1 .. are kept, as the drafter sees it; falling
};

// How the drafts of a sampled reply are chosen: from the drafter's own probabilities, by the very random bits with which the model will choose the token of that place (f16_race, sampler.hpp). So a draft
// is right as often as the two distributions overlap, not only where the model happens to draw the likeliest token.
struct DraftDraw {                                            // on the card, written before every draft
    float temperature = 0;                                    // 0: the likeliest path
    float top_p = 1;
    uint64_t bits[kDrafts] = {};
};

class DrafterWeights;                                         // the drafter's file on a card, shared by all conversations
// `sums`: where its checksums are (a .f16sum or the file itself), "" = it is read without a check; not given: in the file, else beside it.
std::string drafter_beside(const std::string& model_file);                             // where its file lies when nobody says so: beside the model file, by its own name or as the only one that ends in "-DFlash2.bfuzed"
std::shared_ptr<DrafterWeights> load_drafter(const std::string& file, std::string& err, const std::optional<std::string>& sums = {});
// The same in two steps: behind the first one its memory is taken and counted, and the file is read by threads of its own while the model is loaded; before anything uses it, the second one waits for the end.
// From a drive that turns it is read before the first step ends. `stop`: TensorWalk::stop, for the files that are read beside it; it has to live until the second step, or as long as the weights.
std::shared_ptr<DrafterWeights> begin_drafter(const std::string& file, std::string& err, const std::optional<std::string>& sums = {}, std::atomic<bool>* stop = nullptr);
bool drafter_there(DrafterWeights& w, std::string& err);      // false without a word: `stop`
size_t drafter_bytes(const DrafterWeights& w);
size_t drafter_bytes(const std::string& file);                // the same from the tables of its file, before it is loaded; 0: it cannot be read
void set_bytes(DrafterWeights& w, bool on);                   // its products in INT8 (dense::Matrix::bytes); before a drafter is made
const std::vector<Checked>& checked_of(const DrafterWeights& w);                       // for the check while the engine runs (scrub.hpp): all of its tensors; without a checksum file nothing
size_t drafter_context_bytes();                               // of one conversation, on the card beside the weights

struct DrafterBind {                                          // of the model beside it, fixed at the first call
    const uint16_t* embedding = nullptr;                      // BF16 rows [vocab][6656] the card can read; the drafter takes them without the model's norm
    const dense::Matrix* head = nullptr;                      // the model's head; candidates are ranked by its plain products
    dense::Scratch scratch;
    bool high_only = false;                                   // a lossless head: its high planes choose the candidates
};

class Drafter {                                               // one conversation: the context of its last 2,048 positions
public:
    virtual ~Drafter() = default;
    static std::unique_ptr<Drafter> make(std::shared_ptr<DrafterWeights> w, const DrafterBind& b, std::string& err);

    // Rows the model has computed join the context: taps [rows][kTapWidth], their positions on the card. Rejected rows may be given too: a position past the anchor is never
    // read before a later call writes it again.
    virtual void append(const float* taps, const int32_t* pos, int rows, cudaStream_t s) = 0;
    // The 15 drafts after *anchor, the token at position *pos.
    virtual void draft(const int32_t* anchor, const int32_t* pos, cudaStream_t s) = 0;
    virtual void reset(cudaStream_t s) = 0;                   // an empty context
    virtual void set_draw(const DraftDraw*) {}                // before the first draft, for good; without it: the likeliest path
    // From the next draft on, beside the path: a tree of `rows` rows, the anchor's among them (2 .. kTreeRows; 0: none, as at first). Its rows come in the order of their chances,
    // so its first n rows are the best tree of n rows.
    virtual void set_tree(int /*rows*/) {}
    virtual const DraftTree* tree() const { return nullptr; } // on the card, from the first draft after set_tree on

    virtual const DraftOut* out() const = 0;                  // on the card
    virtual const DraftOut* host_out() const = 0;             // mapped
    virtual std::shared_ptr<const DrafterWeights> weights() const { return nullptr; }
};

struct DraftPlace {                                           // of a conversation: where its anchor and its position lie on the card, and where its drafts go
    const int32_t *anchor = nullptr, *pos = nullptr;
    DraftOut* out = nullptr;
    const DraftDraw* draw = nullptr;                          // null: the likeliest path
    DraftTree* tree = nullptr;                                // null: no tree. Always of kTreeRows rows; a window takes its first n
};
inline constexpr int kPassRows = 4 * kBlock, kPassBlocks = kPassRows / 2;              // of one pass over several conversations, at most

class Drafters {                                              // several conversations: each has a context of its own, the working memory is shared
public:
    virtual ~Drafters() = default;
    static std::unique_ptr<Drafters> make(std::shared_ptr<DrafterWeights> w, const DrafterBind& b, const std::vector<DraftPlace>& place, std::string& err);

    // Rows join the contexts of the conversations they belong to, row r to conversation of[r], < 0 to none; the rows of a conversation are neighbours at consecutive positions.
    // `again`: calls with these pointers come in every window, they are captured. Else as Drafter::append.
    virtual void append(const float* taps, const int32_t* pos, const int32_t* of, int rows, bool again, cudaStream_t s) = 0;
    // The drafts after the anchors of n conversations, each the ones it would get alone. `block`: 2, 4, 8 or kBlock rows, the anchor and block - 1 drafts; a pass computes kPassRows / block
    // conversations. The rows of a block see each other, so the drafts of a shorter one are others than the first ones of a longer one, about as good.
    virtual void draft(const int* who, int n, int block, cudaStream_t s) = 0;
    virtual void reset(int who, cudaStream_t s) = 0;
    virtual const DraftOut* host(int who) const = 0;          // the conversation's mapped copy; its seq counts its drafts, from the start of the engine on

    // A context takes memory for the positions 0 .. positions - 1 of its conversation, in pieces of KvCache::kPiece.
    virtual int64_t pieces(int64_t positions) const = 0;
    virtual int64_t held(int who) const = 0;
    virtual bool back(int who, int64_t positions, std::string& err) = 0;
    virtual void give_back(int who) = 0;
    virtual std::shared_ptr<const DrafterWeights> weights() const { return nullptr; }
};

}  // namespace bfuzed::muse
