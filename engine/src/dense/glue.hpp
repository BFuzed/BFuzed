#pragma once
// Shared by dense/product.cu and dense/glue.cu.
#include "dense/product.hpp"

namespace bfuzed::dense {
// h = silu(gate) * up of rows on the card [rows][stride] as the input of `next`, and as rows when `h` is not null.
void swiglu_rows(const float* gate, const float* up, int64_t stride, int rows, int width, const Target& next, float* h, int64_t h_stride, cudaStream_t s);

}  // namespace bfuzed::dense
