#include "models/muse/step_kernels.hpp"

namespace bfuzed::muse {
static __global__ void set_state_kernel(const __grid_constant__ WindowState w, WindowState* out) { *out = w; }

static __global__ void stage_kernel(const WindowState* state, const int32_t* drafts, int32_t* tokens, int32_t* pos) {
    const int r = threadIdx.x;
    tokens[r] = state->forced ? state->token[r] : r == 0 ? state->anchor : drafts ? drafts[r - 1] : 0;
    pos[r] = state->pos + r;
}

static __global__ void stage_tree_kernel(const WindowState* state, const DraftTree* tree, int32_t* tokens, int32_t* pos, RowWay* way) {
    const int r = threadIdx.x, pos0 = state->pos, depth = tree->depth[r];
    tokens[r] = r ? tree->token[r] : state->anchor;
    pos[r] = pos0 + depth;
    way[r].pos0 = pos0;
    for (int d = 0; d < kTreeWay; ++d) way[r].cell[d] = d < depth ? tree->way[r][d] : r;
}

static __global__ void advance_kernel(const int32_t* n_keep, const int32_t* next, WindowState* state) {
    state->pos += *n_keep;
    state->anchor = *next;
}

static __global__ void sum_rows_kernel(const float* x, int rows, int width, double* sum) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    double v = sum[i];
    for (int r = 0; r < rows; ++r) v += x[static_cast<int64_t>(r) * width + i];
    sum[i] = v;
}

void launch_set_state(const WindowState& w, WindowState* state, cudaStream_t s) { set_state_kernel<<<1, 1, 0, s>>>(w, state); }

void launch_stage(const WindowState* state, const int32_t* drafts, int rows, int32_t* tokens, int32_t* pos, cudaStream_t s) { stage_kernel<<<1, rows, 0, s>>>(state, drafts, tokens, pos); }

void launch_stage_tree(const WindowState* state, const DraftTree* tree, int rows, int32_t* tokens, int32_t* pos, RowWay* way, cudaStream_t s) {
    stage_tree_kernel<<<1, rows, 0, s>>>(state, tree, tokens, pos, way);
}

void launch_advance(const int32_t* n_keep, const int32_t* next, WindowState* state, cudaStream_t s) { advance_kernel<<<1, 1, 0, s>>>(n_keep, next, state); }

void launch_sum_rows(const float* x, int rows, int width, double* sum, cudaStream_t s) {
    if (rows > 0) sum_rows_kernel<<<(width + 255) / 256, 256, 0, s>>>(x, rows, width, sum);
}

}  // namespace bfuzed::muse
