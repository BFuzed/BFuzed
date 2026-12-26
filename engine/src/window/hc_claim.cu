// The launchers of the hyper-connection kernels (window/hc_claim.cuh): win_hc_read / win_hc_write_read.
#include "window/hc_claim.cuh"
#include "window/hc_claim.hpp"
#include "window/pdl_mask.hpp"

namespace bfuzed {
static_assert(hcc::kStatusHcWait == kHcStatusWait, "engine status code of an HC wait timeout");

bool hc_sync_create(HcSync** out, int max_rows) {
    *out = nullptr;
    const size_t bytes = hcc::hc_sync_bytes(max_rows);
    if (cudaMalloc(reinterpret_cast<void**>(out), bytes) != cudaSuccess) { cudaGetLastError(); *out = nullptr; return false; }
    if (cudaMemset(*out, 0, bytes) != cudaSuccess) { cudaFree(*out); *out = nullptr; cudaGetLastError(); return false; }
    return true;
}
void hc_sync_destroy(HcSync* hs) { if (hs) cudaFree(hs); }
size_t hc_sync_bytes_for_rows(int max_rows) { return hcc::hc_sync_bytes(max_rows); }

void win_hc_read_pf(const float* R, const HcWM& hc, const WeightMatrix& next_norm, const HcWM* next_hc, float* mixed, float* inject, int T, float eps,
                    cudaStream_t s, HcSync* hs, int32_t* status) {
    hcc::dispatch<false>(const_cast<float*>(R), nullptr, hc, next_norm, mixed, inject, T, eps, s, 0, next_hc, hs, status);
}

void win_hc_write_read_pf(float* R, const float* block_out, const HcWM& mlp_hc, const WeightMatrix& next_norm, const HcWM* next_hc, float* mixed,
                          float* inject, int T, float eps, cudaStream_t s, HcSync* hs, int32_t* status) {
    hcc::dispatch<true>(R, block_out, mlp_hc, next_norm, mixed, inject, T, eps, s, 0, next_hc, hs, status);
}

void win_hc_read(const float* R, const HcWM& hc, const WeightMatrix& next_norm, float* mixed, float* inject, int T, float eps, cudaStream_t s) {
    win_hc_read_pf(R, hc, next_norm, nullptr, mixed, inject, T, eps, s);
}

void win_hc_write_read(float* R, const float* block_out, const HcWM& mlp_hc, const WeightMatrix& next_norm, float* mixed, float* inject, int T,
                       float eps, cudaStream_t s) {
    win_hc_write_read_pf(R, block_out, mlp_hc, next_norm, nullptr, mixed, inject, T, eps, s);
}

}  // namespace bfuzed
