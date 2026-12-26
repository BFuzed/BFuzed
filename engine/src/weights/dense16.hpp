#pragma once
// Registry of the dense matrices that production stores as TENSOR_DICT_3B pages (lossless compressed, per-matrix dictionary, page = 1024
// consecutive row-major elements). A compressed matrix lives in VRAM as the file blob: [dict 16B][u32 offsets (n_pages+1)][pad to 16][pages].
// The loader registers every compressed matrix by its device pointer (dense16_register) and every raw matrix that the production file stores
// compressed (dense16_register_raworder), and types the WeightMatrix from the lookup; the kernels read the matrices through the codec tile
// loaders of weights/codec_tiles.cuh (wm_gemv / win_gemv), never through this registry.
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace bfuzed {
struct Dense16Info {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint64_t comp_bytes = 0;
};

void dense16_register(const void* blob, uint32_t rows, uint32_t cols, uint64_t comp_bytes);
const Dense16Info* dense16_find(const void* blob);  // nullptr when `blob` is a raw BF16 matrix
void dense16_clear();
size_t dense16_count();
size_t dense16_max_raw_bytes(size_t limit);  // largest rows*cols*2 among registered matrices that is <= limit

// Raw BF16 matrices in the page order of the compressed kernels (RawOrderBf16): same page/lane partition, per-lane FMA order, butterfly and
// epilogue as the compressed form, so a raw matrix registered here gives results bit-identical to its compressed form. Same shape rules
// (cols % 1024 == 0, or cols in {256, 512}).
void dense16_register_raworder(const void* w, uint32_t rows, uint32_t cols);
const Dense16Info* dense16_find_raworder(const void* w);

// Decode a compressed matrix to row-major BF16 (prefill GEMM operands, loader fallback, scrub repair). `out_bf16` must be 4-byte aligned.
// Implemented in weights/weight_matrix.cu on CodecTileLoader<Dense16>.
void launch_dense16_decompress(const void* blob, uint16_t* out_bf16, int rows, int cols, cudaStream_t stream);

}  // namespace bfuzed
