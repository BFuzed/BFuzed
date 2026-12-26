#pragma once
// HCC registry (weights/hcc_registry.cu): lossless 13-bit compressed copies of the hyper-connection matrices. The loader puts the blob and the
// exponent base into the typed WeightMatrix (so no kernel has to look anything up by pointer); the engine builds / drops the copies.
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace bfuzed {
inline constexpr uint32_t kHccElemsPerGroup = 256;
inline constexpr uint32_t kHccBytesPerGroup = 416;   // kHccGroupBytes of hcc_registry.cu

// false when `raw` has no HCC copy.
bool hc_comp_lookup(const uint16_t* raw, const void** blob, int* hb);

// Scrub repair: re-encode the registered HCC blob `blob` IN PLACE from the verified raw BF16 words `raw` (device memory, rows x cols of that matrix).
// Same address, same exponent base; true only when the result decodes back to `raw` exactly. Quiescent point only; synchronises `stream`.
bool hc_comp_rebuild(const void* blob, const uint16_t* raw, cudaStream_t stream);

// HCC lossless compressed HC matrices: build from a raw device matrix (verified round trip; false = left raw), clear at release.
bool hc_comp_build(const uint16_t* raw, int rows, int cols, cudaStream_t stream);
size_t hc_comp_slot_bytes(int rows, int cols);   // allocator bytes one compressed matrix takes
bool hc_comp_reserve(size_t total);               // one exact block for the whole set (call before the builds)
bool hc_comp_fits(const uint16_t* raw, int rows, int cols, cudaStream_t stream);   // build would succeed (exponent range <= 16 values)
void hc_comp_clear();
size_t hc_comp_bytes();
void hc_comp_set_raw_dropped(bool v);   // raw HC matrices were freed: HCC is the only copy
bool hc_comp_raw_dropped();
size_t hc_comp_max_raw_bytes();
// Prefill GEMM operand: with the raw copy dropped, decode the matrix into `scratch` (stream-ordered before the GEMM); otherwise the raw matrix.
const uint16_t* hc_comp_gemm_operand(const uint16_t* W, uint16_t* scratch, size_t scratch_bytes, cudaStream_t s);

}  // namespace bfuzed
