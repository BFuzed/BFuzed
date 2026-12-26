#pragma once
// A window that checks a tree of drafts. In a window with one path of drafts every row behind the first wrong draft is lost; in a tree the rows are the likeliest continuations side
// by side. Row 0 is the anchor. Every other row continues its parent, a row before it, and lies depth[r] positions behind the anchor.
//
//   * A row's keys are the conversation's past and the rows on its own way from the anchor. So it computes, bit for bit, what the row at its position computes in a plain window of
//     that way, and a reply is the plain one, token for token, whatever the trees hold.
//   * Every row draws its token with the random bits of its position (its depth), then the accept follows the draws from the anchor on: the child that holds the token drawn, and so on.
//   * While the window runs, the keys and values of row r lie in the cell of position pos[0] + r. Then the kept way moves into place: its row at depth d to the cell of pos[0] + d.
//   * Tree and kept way are data on the card, written by the drafter and by the accept: a captured window serves every tree of its number of rows, and the host never waits for one.
#include <cuda_runtime.h>

#include <cstdint>

namespace bfuzed::muse {
inline constexpr int kTreeRows = 32;                          // of a window, at most
inline constexpr int kTreeWay = 16;                           // rows on a way, the anchor included: as many as the drafter's block
inline constexpr int kTreeRowsByLevel = -1;
// The rows of a window that checks a tree, unless somebody says how many. At 8 bits a weight 24: they bring 3 to 8 % more tokens a cycle than 16 do, and a cycle takes 2.5 % longer. 32 bring 3 to 11 %
// and take 7 % longer. At 4 bits, where a window hardly waits for the memory, 32 rows take a third longer: 16 there. `level`: of the model's file, 819 for 8.19 bits.
inline constexpr int tree_rows_of(int asked, uint32_t level) { return asked != kTreeRowsByLevel ? asked : level >= 700 ? 24 : kTreeWay; }

struct DraftTree {                                            // on the card
    int32_t token[kTreeRows];                                 // [0]: not used, the anchor's token is the conversation's
    int32_t parent[kTreeRows];                                // [0]: -1
    int32_t depth[kTreeRows];                                 // [0]: 0
    int32_t way[kTreeRows][kTreeWay];                         // way[r][d]: the row at depth d on the way to r, for d <= depth[r]; way[r][depth[r]] = r
};

// What the attention needs of it, one record a row, written by the window's first kernel. Without these records every key lies in the cell of its own position. A window may hold trees
// of several conversations.
struct RowWay {                                               // on the card
    int32_t pos0;                                             // the position of the anchor of the row's conversation: keys before it lie at their own positions. INT_MAX: it has no tree
    int32_t cell[kTreeWay];                                   // the key at position pos0 + d lies in the cell of position pos0 + cell[d], for d <= the row's depth; the last of them is
};                                                            // the row's own cell

struct KeptWay {                                              // on the card
    int32_t rows;                                             // 1 .. kTreeWay: the anchor and the drafts that the model drew as well
    int32_t row[kTreeWay];                                    // [d]: the tree's row at depth d; rising, row[0] = 0
};

// Behind the accept, before Drafter::append: the taps of the kept way move to rows 0 .., and pos, the positions of the window's rows, becomes pos[0] + d for d < kTreeWay. So the
// drafter's context takes the kTreeWay rows it takes from a plain window; those past the kept way hold what refused rows hold there. rows: of the tree, if it has fewer: no row behind
// them is touched.
void taps_keep(float* taps, int32_t* pos, const KeptWay* kept, cudaStream_t s, int rows = kTreeWay);

}  // namespace bfuzed::muse
