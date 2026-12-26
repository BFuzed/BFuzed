#pragma once
// Segmented PLE window ops (see ple_batch.cu and kv/kv_batch.hpp). The solo ops win_ple / ple_commit (window/window_ops.hpp) are not touched.
#include <cuda_runtime.h>
#include <cstdint>

#include "kv/kv_batch.hpp"
#include "window/ple_window.hpp"

namespace bfuzed {
// The window scratch of a batch window of up to `rows` rows: the arrays of the solo PleWindowScratch (window/ple_window.hpp), row-major, as many rows as
// the window (key_raw [rows][8192], value_raw [rows][2048], ng [rows][8192] = the history entry of each row, gate [rows][4]). One device allocation.
struct PleBatchScratch {
    float* key_raw = nullptr;
    float* value_raw = nullptr;
    float* ng = nullptr;
    float* gate = nullptr;
    int rows = 0;
};
bool ple_batch_scratch_create(PleBatchScratch& s, int rows);
void ple_batch_scratch_destroy(PleBatchScratch& s);
size_t ple_batch_scratch_bytes(int rows);

// d_hist_of_slot: device array [kBatchMaxSeg] of the committed PLE history [8192][9] of each slot, by slot index.
// win_ple over a segmented window of n_rows rows (row r of ple_emb [R][2048], R [R][8192]; n_rows <= scratch->rows); the history of a row is its slot's.
void win_ple_seg(const PleWM& w, const float* ple_emb, float* R, float* const* d_hist_of_slot, const QsaBatchTab* d_tab, PleBatchScratch* scratch,
                 int n_rows, float eps, cudaStream_t s);
// ple_commit for every segment: d_n_keep [8] = rows kept per segment.
void ple_commit_seg(float* const* d_hist_of_slot, const QsaBatchTab* d_tab, const PleBatchScratch* scratch, const int32_t* d_n_keep, int n_seg,
                    cudaStream_t s);

}  // namespace bfuzed
