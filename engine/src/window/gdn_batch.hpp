#pragma once
// Segmented GDN window op (see gdn_batch.cu and kv/kv_batch.hpp). The solo ops win_gdn / gdn_commit_all (window/gdn_window.hpp) are not touched.
#include <cuda_runtime.h>
#include <cstdint>

#include "kv/kv_batch.hpp"
#include "weights/weight_matrix.hpp"
#include "window/gdn_window.hpp"

namespace bfuzed {
// One slot's GDN state: the recurrent state and the conv history of every GDN layer (pointer tables: a slot's state is carved from pool
// slots, so its layers need not be contiguous). Device array [kBatchMaxSeg], static after the slot is created.
struct GdnBatchSlot {
    float* rec[kGdnLayers];    // layer l: [128 rows][32 heads][128 cols] fp32 (kGdnRecFloats)
    float* conv[kGdnLayers];   // layer l: [3][8192] fp32 (kGdnConvFloats)
};

struct GdnBatchScratch {
    uint32_t* arrive = nullptr;   // [30 layers][8 segments][16]: in-place conv-history arrival counters (grow by 8 per launch, stay 0 mod 8)
};
bool gdn_batch_scratch_create(GdnBatchScratch& s);
void gdn_batch_scratch_destroy(GdnBatchScratch& s);

// win_gdn(T = 1, in place) for every segment of the window, in ONE launch: row r of qkv [R][8192], gate / beta [R][32], o [R][4096] belongs
// to the segment that owns it (QsaBatchTab::seg_row0, one row per segment). The state of each segment's slot advances by its row.
void win_gdn_seg(const GdnBatchSlot* d_slots, const QsaBatchTab* d_tab, int n_seg, int gdn_layer, const float* qkv, const WeightMatrix& conv1d,
                 const float* gate, const float* beta, float* o, GdnBatchScratch* sc, float eps, cudaStream_t s);

// Drafted segments (several rows of one sequence per segment, at most kGdnSegMaxT: the anchor and 7 drafts): win_gdn(T = n, not in place) of every
// segment in ONE launch. The committed state is only read; the replay inputs of window row r go to row r of `scratch` (the GdnWindowScratch of this
// layer, indexed by the global window row: its rows cover the engine's widest batch window). Segment s of n rows computes exactly what the solo window
// of n rows computes on its slot. n_seg_launch >= the table's segment count (the extra grid rows are idle), so one graph per row count serves any split.
inline constexpr int kGdnSegMaxT = 8;
void win_gdn_seg_window(const GdnBatchSlot* d_slots, const QsaBatchTab* d_tab, int n_seg_launch, int gdn_layer, const float* qkv, const WeightMatrix& conv1d,
                        const float* gate, const float* beta, float* o, GdnWindowScratch* scratch, float eps, cudaStream_t s);
// The deferred commit of those windows, all 30 layers in one launch: segment s replays its rows < d_n_keep[s] into its slot's state and conv
// history (gdn_commit_all of the solo window of seg_n rows). `scratch` = the GdnWindowScratch[30] array (layer l's rows are found from entry 0).
void gdn_commit_seg(const GdnBatchSlot* d_slots, const QsaBatchTab* d_tab, int n_seg_launch, const GdnWindowScratch* scratch, const int32_t* d_n_keep,
                    cudaStream_t s);

}  // namespace bfuzed
