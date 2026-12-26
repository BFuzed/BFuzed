#pragma once
// The drafter's own kernels (models/muse/drafter.hpp): what lies between the products of its layers, its context, and the choice of the drafts. Every call only launches on the
// stream, chained like the products (dense/launch.cuh). The anchor and the positions are read on the card when a kernel runs.
//
// A pass computes `blocks` blocks side by side, each of a conversation of its own and all of the same number of rows, DraftSeats::block: kBlock, or 2, 4, 8 where many conversations share
// a window and have no use for more drafts. Rows block b .. are block b. Whose they are, and where its context lies, the kernels read on the card. A block's bits depend on the block alone.
//
// The order of a kernel's wait and of its signal to the next one: a kernel between two products signals first, so the product after it loads its weights while the one before it
// still ends; the others wait first. Kernels that signal first must not follow each other: with five of them in a row, all under way at once, a captured graph let the last ones read
// what the one before had not written yet.
//
//   a layer:  xn = rms(x) w;  dyn = Wc xn;  h_t = (b00 + dyn00) xn_t + (b01 + dyn01) xn_(t-1);  y = attention(h) or mlp(h);  x_t += (b10 + dyn10) y_t + (b11 + dyn11) y_(t-1)
//   the attention is not causal: a row of the block sees the context's positions of its window and all rows of the block
#include "models/muse/attention.hpp"
#include "models/muse/draft_tree.hpp"
#include "models/muse/drafter.hpp"

namespace bfuzed::muse {
inline constexpr int kDraftLayers = 5;
inline constexpr int kDraftKvHeads = 8, kDraftKvDim = kDraftKvHeads * kHeadDim;       // 32 query heads as the model's, 4 on a kv head
inline constexpr int kConvGroup = 16, kConvGroups = kWidth / kConvGroup;               // the weights that a convolution computes from its input: one a group, tap and side
inline constexpr int kConvDim = 4 * kConvGroups;                                       // [before / after the sublayer][the row itself / the row before it][group]
inline constexpr int kRingCells = kWindow + 64;                                        // a layer's context: position p in cell p % kRingCells. A block and a refused window past the
                                                                                       // anchor never reach the cells of a position that a row still sees
inline constexpr int kTopK = 16, kSelectorRank = 256;
inline constexpr int kContextTargets = 2 * kDraftLayers;

struct DraftContext {                                                                  // on the card: which positions the rings hold. Zero: none
    int32_t from, end;                                                                 // the rows appended: from .. end - 1
    int32_t high;                                                                      // the highest position ever written + 1: positions below high - kRingCells are gone
    int32_t pad;
};
// The cells of a conversation's context: a cell holds the keys and the values of one position in all layers, FP16 [layer][keys, values][kv head][128], keys normed and rotated.
inline constexpr size_t kDraftCell = static_cast<size_t>(kContextTargets) * kDraftKvDim * sizeof(uint16_t);
struct DraftSeat {                                                                     // a conversation as the kernels find it, on the card
    const int32_t *anchor = nullptr, *pos = nullptr;                                   // the last chosen token and its position
    uint8_t* ring = nullptr;                                                           // [kRingCells] cells of kDraftCell bytes
    DraftContext* context = nullptr;
    DraftOut *out = nullptr, *mapped = nullptr;
    const DraftDraw* draw = nullptr;                                                   // null: the likeliest path
    DraftTree* tree = nullptr;                                                         // null: the path alone
    int32_t tree_rows = 0;
    int32_t pad = 0;
};
struct DraftSeats {                                                                    // block b of a pass, or row r of the context's rows, is of seat[of[b]]
    const DraftSeat* seat = nullptr;
    const int32_t* of = nullptr;                                                       // rows only: < 0, nobody's
    int32_t block = kBlock;                                                            // rows of a block of the pass
    int32_t pad = 0;
};

void draft_who(const int32_t (&who)[kPassBlocks], int32_t* of, cudaStream_t s);        // whose blocks the next pass computes

// x = the embedding rows of the anchor and of mask tokens behind it; xn = rms(x) w, also as the input of the first convolution's product.
struct DraftBegin {
    const uint16_t* table = nullptr;                                                   // BF16 [vocab][6656], the card's memory or pinned RAM
    const uint16_t* mask_row = nullptr;                                                // the mask token's row, on the card
    DraftSeats who;
    const float* w = nullptr;
    float *x = nullptr, *xn = nullptr;                                                 // [rows][6656]
    dense::Target conv;
};
void draft_begin(const DraftBegin& a, int blocks, cudaStream_t s);

// h_t = (base[0] + dyn_t[0]) xn_t + (base[1] + dyn_t[1]) xn_(t-1) as the input of n products; base [2][6656], dyn [rows][kConvDim] (its first half).
struct DraftConv {
    const float *xn = nullptr, *dyn = nullptr, *base = nullptr;
    dense::Target t[3];
    int n = 0, block = kBlock;
};
void draft_conv(const DraftConv& a, int blocks, cudaStream_t s);

// x_t += (base[0] + dyn_t[0]) y_t + (base[1] + dyn_t[1]) y_(t-1) with the second half of dyn; then rms(x) w as rows (xn) and as the input of n products: of a block's rows from row0
// on, those of all blocks without a gap.
struct DraftFinish {
    const float *y = nullptr, *dyn = nullptr, *base = nullptr, *w = nullptr;
    float *x = nullptr, *xn = nullptr;                                                 // xn null: not kept
    dense::Target t[2];
    int n = 0, row0 = 0, block = kBlock;
};
void draft_finish(const DraftFinish& a, int blocks, cudaStream_t s);

// q, k and v of a layer: normed and rotated; q as Tensor Core fragments, k and v into the rings at the blocks' positions (the contexts note that these cells are taken).
struct DraftPrep {
    const float *q = nullptr, *k = nullptr, *v = nullptr;                              // [rows][4096], [rows][1024]
    const float *q_norm = nullptr, *k_norm = nullptr;
    DraftSeats who;
    int layer = 0;
    RopeTables rope;
    uint32_t* q_out = nullptr;                                                         // draft_q_bytes()
};
size_t draft_q_bytes(int blocks);
void draft_prep(const DraftPrep& a, int blocks, cudaStream_t s);

// softmax(q k^T / sqrt(128)) v of the blocks' rows, as the input of the o product.
struct DraftAttend {
    const uint32_t* q = nullptr;
    DraftSeats who;
    int layer = 0;
    void* scratch = nullptr;                                                           // draft_attend_bytes()
    dense::Target out;
};
size_t draft_attend_bytes(int rows);                                                   // of the pass
void draft_attend(const DraftAttend& a, int blocks, cudaStream_t s);

// The context: c = rms(c) w as the input of the k and v products of every layer (k of layer l: target 2 l, v: 2 l + 1); then their rows into their conversations' rings at pos[r].
void draft_context_norm(const float* c, const float* w, const dense::Target (&t)[kContextTargets], int rows, cudaStream_t s);
struct DraftStore {
    const float *k[kDraftLayers] = {}, *v[kDraftLayers] = {};                          // [rows][1024]
    const float* k_norm[kDraftLayers] = {};
    const int32_t* pos = nullptr;                                                      // the rows of a conversation: neighbours, at consecutive positions
    DraftSeats who;
    RopeTables rope;
};
void draft_context_store(const DraftStore& a, int rows, cudaStream_t s);

// The drafts: the 16 best tokens of every row of the head's product, then the path through them, the likeliest one or one drawn with the reply's random bits (DraftDraw), with
// score(a, b) = logit(b) + <pred(a) * h, succ(b)>; and the tree of the likeliest ways through them.
// The tree sees the drafter's shares to a power: the one under which what the model chose is most likely, over 118 replies whose tokens are known. Below one, more rows go to the
// alternatives near the anchor and fewer to the end of the likeliest way. The kept drafts change by less than 1 % from 0.5 to 0.8, and neither a power for every depth nor the chance
// that the right token is no candidate keeps more.
inline constexpr float kTreeSharp = 0.7f;
inline constexpr float kTreeSharpDraw = 0.6f;                                          // the same for the arrival times in a sampled reply's race (f16_race)
struct DraftSelect {
    const float* logits = nullptr;                                                     // [all rows but the anchors][kHeadRows], the head's plain product
    const float* h = nullptr;                                                          // [the same][256], the selector's projection
    const uint16_t *pred = nullptr, *succ = nullptr;                                   // BF16 [vocab][256], pinned RAM: the rows a draft needs are read together
    DraftSeats who;
    void* scratch = nullptr;                                                           // draft_select_bytes()
    bool tree = false;                                                                 // some of the conversations want a tree
};
size_t draft_select_bytes(int blocks);
void draft_select(const DraftSelect& a, int blocks, cudaStream_t s);

}  // namespace bfuzed::muse
