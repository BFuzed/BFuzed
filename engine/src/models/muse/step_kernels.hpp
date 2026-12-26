#pragma once
// The small steps between the windows of a conversation that drives itself: they read and write records on the card, so the host can queue windows ahead of their results.
// Capture-safe, no host wait.
#include "dense/product.hpp"
#include "models/muse/draft_tree.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace bfuzed::muse {
inline constexpr int kForcedRows = 32;       // of a window whose tokens the host gives, at most

struct WindowState {                         // what the next window computes
    int32_t pos = 0;                         // of its first row
    int32_t anchor = 0;                      // the token there: the last one chosen
    int32_t forced = 0;                      // 1: the tokens are token[], not the anchor and the drafts
    int32_t pad = 0;
    int32_t token[kForcedRows] = {};
};

void launch_set_state(const WindowState& w, WindowState* state, cudaStream_t s);
// tokens and positions of a window's rows
void launch_stage(const WindowState* state, const int32_t* drafts, int rows, int32_t* tokens, int32_t* pos, cudaStream_t s);
// The same for a window that checks a tree of drafts, its first `rows` rows; also what the attention needs of each row.
void launch_stage_tree(const WindowState* state, const DraftTree* tree, int rows, int32_t* tokens, int32_t* pos, RowWay* way, cudaStream_t s);
// after a window whose first *n_keep rows are kept and whose last kept row chose *next
void launch_advance(const int32_t* n_keep, const int32_t* next, WindowState* state, cudaStream_t s);
// sum[i] += x[r][i] for r = 0 .. rows - 1, one after the other
void launch_sum_rows(const float* x, int rows, int width, double* sum, cudaStream_t s);

}  // namespace bfuzed::muse
