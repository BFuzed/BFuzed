// Host entry of the dense form-4 GEMV (weights/bq_dense4.cuh). Every (T, P, ARGMAX) instantiation of the kernel lives in THIS translation unit
// only: the per-instantiation `cudaFuncSetAttribute` of launch_gemv must run for the very kernel stub that is launched.
#include "weights/bq_dense4.cuh"

#include <cstdio>
#include <cstdlib>

namespace bfuzed {
namespace bq_dense4 {
namespace {
template <int T, int P, bool ARGMAX>
int launch_tp(const void* blob, const float* x, int x_stride, float* y, int y_stride, int rows, float* pv, int* pi, bool pre, cudaStream_t s) {
    return launch_gemv<T, P, ARGMAX>(blob, x, x_stride, y, y_stride, rows, pv, pi, pre, s);
}

template <int T>
int launch_t(const void* blob, const float* x, int x_stride, float* y, int y_stride, int rows, int cols, bool argmax, float* pv, int* pi,
             bool pre, cudaStream_t s) {
    if (cols == 2048) {
        return argmax ? launch_tp<T, 2, true>(blob, x, x_stride, y, y_stride, rows, pv, pi, pre, s)
                      : launch_tp<T, 2, false>(blob, x, x_stride, y, y_stride, rows, pv, pi, pre, s);
    }
    if (cols == 4096 && !argmax) return launch_tp<T, 4, false>(blob, x, x_stride, y, y_stride, rows, pv, pi, pre, s);
    std::fprintf(stderr, "dense4_gemv: unsupported cols=%d argmax=%d\n", cols, static_cast<int>(argmax));
    std::abort();
}

}  // namespace

bool dense4_gemv_supported(int cols, bool argmax) { return cols == 2048 || (cols == 4096 && !argmax); }

int dense4_gemv(const void* blob, const float* x, int x_stride, float* y, int y_stride, int rows, int cols, int T, bool argmax,
                float* part_val, int* part_idx, bool pdl_pre, cudaStream_t s) {
    switch (T) {
        case 1: return launch_t<1>(blob, x, x_stride, y, y_stride, rows, cols, argmax, part_val, part_idx, pdl_pre, s);
        case 2: return launch_t<2>(blob, x, x_stride, y, y_stride, rows, cols, argmax, part_val, part_idx, pdl_pre, s);
        case 3: return launch_t<3>(blob, x, x_stride, y, y_stride, rows, cols, argmax, part_val, part_idx, pdl_pre, s);
        case 4: return launch_t<4>(blob, x, x_stride, y, y_stride, rows, cols, argmax, part_val, part_idx, pdl_pre, s);
        case 5: return launch_t<5>(blob, x, x_stride, y, y_stride, rows, cols, argmax, part_val, part_idx, pdl_pre, s);
        case 6: return launch_t<6>(blob, x, x_stride, y, y_stride, rows, cols, argmax, part_val, part_idx, pdl_pre, s);
        case 7: return launch_t<7>(blob, x, x_stride, y, y_stride, rows, cols, argmax, part_val, part_idx, pdl_pre, s);
        case 8: return launch_t<8>(blob, x, x_stride, y, y_stride, rows, cols, argmax, part_val, part_idx, pdl_pre, s);
        default: break;
    }
    std::fprintf(stderr, "dense4_gemv: T must be 1..8 (got %d)\n", T);
    std::abort();
}

}  // namespace bq_dense4
}  // namespace bfuzed
