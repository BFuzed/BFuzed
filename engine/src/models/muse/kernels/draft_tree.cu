// What moves when a window has checked a tree of drafts (draft_tree.hpp): the taps of its kept way, for the drafter's context.
#include "models/muse/draft_tree.hpp"

#include "dense/launch.cuh"
#include "models/muse/drafter.hpp"

namespace bfuzed::muse {
namespace {
// A thread moves four columns: every row is read before one is written.
__global__ void taps_keep_kernel(float4* __restrict__ taps, int32_t* __restrict__ pos, const KeptWay* __restrict__ kept, int most) {
    dense::pdl_wait();
    dense::pdl_next();
    const int col = blockIdx.x * blockDim.x + threadIdx.x, rows = kept->rows;
    constexpr int kAcross = kTapWidth / 4;
    float4 v[kTreeWay];
#pragma unroll
    for (int d = 1; d < kTreeWay; ++d)
        if (d < rows) v[d] = taps[kept->row[d] * kAcross + col];
#pragma unroll
    for (int d = 1; d < kTreeWay; ++d)
        if (d < rows) taps[d * kAcross + col] = v[d];
    if (col == 0)
        for (int d = 1; d < most; ++d) pos[d] = pos[0] + d;
}

}  // namespace

void taps_keep(float* taps, int32_t* pos, const KeptWay* kept, cudaStream_t s, int rows) {
    dense::launch("taps of the kept way", taps_keep_kernel, dim3(kTapWidth / 4 / 128), 128, 0, s, reinterpret_cast<float4*>(taps), pos, kept, rows < kTreeWay ? rows : kTreeWay);
}

}  // namespace bfuzed::muse
