#pragma once
// Host-safe part of the dense form-4 kernels (weights/bq_dense4.cuh): the blob offsets and the registry of load-time transcoded blobs.
#include <cuda_runtime.h>
#include <cstdint>

namespace bfuzed {
namespace bq_dense4 {
// Offsets from blob header (u32 words 6, 7, 8, 9, 13), passed as kernel arguments to eliminate dependent prologue loads.
struct Meta {
    uint32_t off_po = 0;   // header[8]: u32[n_pages + 1] page byte offsets
    uint32_t off_pg = 0;   // header[9]: first page byte offset
    uint32_t off_fs = 0;   // header[7]: f32[cols] fast_scale
    uint32_t off_fsx = 0;  // header[13]: f32[cols] exact colscale (0 iff all coded pages exact)
    uint32_t off_rs = 0;   // header[6]: f32[1] rowstep
};

// Host registry (implemented in bq_transcode.cu): zero-sync O(1) lookup for graph-capture-safe Meta retrieval.
Meta lookup_meta(const void* d_blob);   // Meta{} (all zero: the kernels read the header) when d_blob is not registered
// True when d_blob is a blob made by the load-time transcoder (registered Meta): it is inside the dense envelope, so the dense4 kernels
// may read it. Any other codec-5 blob keeps the generic form-4 kernels.
bool is_dense4(const void* d_blob);
int device_sm_count();

// y[t][row] = W[row] . x[t] (t < T <= 8) of a transcoded blob, the BFuzed16 page-order arithmetic (x rows 16 B aligned: x_stride % 4 == 0).
// cols 2048 or 4096 (4096: no argmax). argmax: also writes the per-block (value, lowest index) maxima of each token to part_val / part_idx
// [t * grid + block] and returns the grid size (the number of partials per token); returns 0 otherwise.
bool dense4_gemv_supported(int cols, bool argmax);
int dense4_gemv(const void* blob, const float* x, int x_stride, float* y, int y_stride, int rows, int cols, int T, bool argmax,
                float* part_val, int* part_idx, bool pdl_pre, cudaStream_t s);

}  // namespace bq_dense4
}  // namespace bfuzed
