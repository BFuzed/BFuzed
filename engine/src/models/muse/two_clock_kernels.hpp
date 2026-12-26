#pragma once
// The small kernels between the windows of the two clocks (models/muse/two_clock.hpp). They read and write words on the card, so neither clock waits for the host between its own steps.
// Capture-safe, no host wait.
#include "models/muse/draft_tree.hpp"
#include "models/muse/drafter.hpp"
#include "models/muse/runtime_wide.hpp"
#include "models/muse/two_clock.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace bfuzed::muse {
// How far a clock has come: the last token it chose, which no row has computed yet, and that token's position. One 16-byte word, read and written at once.
struct alignas(16) Front {
    int32_t epoch = 0;                                        // counts how often the fast clock had to start again
    int32_t pos = 0;
    int32_t token = 0;
    uint32_t seq = 0;                                         // in a report to the host: its number, written last
};

struct ClockWords {                                           // on the card
    Front exact;                                              // written by the exact clock's stream alone
    Front fast;                                               // written by the fast clock's stream alone, like all that follows
    int32_t from = 0;                                         // its window takes the cells of earlier positions from the cache, the others from its own rings
    int32_t pad[3] = {};
    int32_t log[TwoClock::kLogCells] = {};                    // the token of position p in cell p % kLogCells: what the fast clock chose; behind its front the drafts of the window it computes
};

inline constexpr int kCloseBlocks = 8;                        // that share a row
struct CloseCall { float best[kDrafts][kCloseBlocks][2]; };   // the two best tokens of each share

// ---- the exact clock
void launch_place(const Front& f, ClockWords* w, cudaStream_t s);                                                        // the host says where it stands
void launch_exact_rows(const ClockWords* w, int rows, int32_t* tokens, int32_t* pos, cudaStream_t s);                    // row 0: its own last token; the others from the log
// Behind the accept of a pass: moves the front past the kept rows. The fast clock's work stands if it chose the same tokens and is at least as far; else a new epoch begins, for which `kept` receives
// the sampling state. `report` (mapped) gets the new front with number `seq`.
void launch_verdict(const rt64::AcceptOut* out, const uint64_t* state, uint64_t* kept, const StateParts& parts, ClockWords* w, uint32_t seq, Front* report, cudaStream_t s);

// ---- the fast clock
void launch_follow(const uint64_t* kept, uint64_t* state, const StateParts& parts, ClockWords* w, cudaStream_t s);       // the first step of a cycle: goes to the exact front if a new epoch began
void launch_fast_rows(ClockWords* w, const int32_t* drafts, int rows, int32_t* tokens, int32_t* pos, uint64_t* staged, cudaStream_t s);   // *staged (mapped) = epoch << 32 | position: its drafts are in the log
// The same with a tree: its first `rows` rows, 16 at most; the log gets the drafter's likeliest path.
void launch_fast_tree(ClockWords* w, const DraftTree* tree, const int32_t* path, int rows, int32_t* tokens, int32_t* pos, RowWay* way, uint64_t* staged, cudaStream_t s);
// Behind its accept: the new front, and which of the chosen tokens another one nearly was: *close (mapped), bit j = the j-th of them won by less than `hair` (logits [rows][kVocab]; with a temperature
// the race of f16_race, whose bits draw->bits still are). kept: the rows of a tree that the reply went through; null: the first ones.
void launch_chosen(const rt64::AcceptOut* out, const float* logits, const KeptWay* kept, const DraftDraw* draw, float hair, CloseCall* scratch, ClockWords* w, uint32_t seq, Front* report, uint32_t* close, cudaStream_t s);

}  // namespace bfuzed::muse
