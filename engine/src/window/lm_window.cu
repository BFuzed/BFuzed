// Final hyper-connection mixer + LM head + per-row arg-max for T rows.
// Launches: the final HC read (win_hc_read), one LM-head GEMV for all T rows with a per-block partial arg-max
// (d16_gemv_kernel<2, true> order, lm_head read once), and the merge of the partials (lowest index wins ties).
// mixed[T][2048] and the partials are the instance's WindowScratch (window_ops.hpp): one win_final_lm in flight per instance.
#include "window/window_ops.hpp"
#include "window/expert_window.hpp"
#include "window/gemv_window.cuh"
#include "window/hc_claim.hpp"
#include "window/pdl_mask.hpp"
#include "weights/bq_dense4_meta.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace bfuzed {
namespace winlm {
constexpr int kMaxParts = 1024;

// block t merges the n_parts partial results of row t of the window
__global__ void lm_argmax_merge_kernel(const float* __restrict__ part_val, const int* __restrict__ part_idx, int n_parts,
                                       int32_t* __restrict__ argmax) {
    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    const int t = blockIdx.x;
    float best = -FLT_MAX;
    int best_i = 0x7FFFFFFF;
    for (int i = threadIdx.x; i < n_parts; i += blockDim.x) {
        const float v = part_val[t * n_parts + i];
        const int id = part_idx[t * n_parts + i];
        if (v > best || (v == best && id < best_i)) { best = v; best_i = id; }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best, mask);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
        if (ov > best || (ov == best && oi < best_i)) { best = ov; best_i = oi; }
    }
    if ((threadIdx.x & 31) == 0) { s_val[threadIdx.x >> 5] = best; s_idx[threadIdx.x >> 5] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = s_val[0];
        int bi = s_idx[0];
        for (int w = 1; w < static_cast<int>(blockDim.x >> 5); ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) { bv = s_val[w]; bi = s_idx[w]; }
        }
        argmax[t] = bi;
    }
}

// returns the number of partial results per row
template <int T, class S>
int launch_lm(const uint8_t* blob, const float* x, float* logits, int rows, float* val, int* idx, cudaStream_t s) {
    constexpr int smem = T * 2 * static_cast<int>(wing::kXPage) * 4;
    auto k = wing::paged_gemv_kernel<T, 2, S, true>;
    static const int occ = wing::prepare_dyn_smem(k, smem, 256);
    int grid = wing::sm_count() * (occ < 2 ? occ : 2);
    if (grid > kMaxParts) grid = kMaxParts;
    k<<<grid, 256, smem, s>>>(blob, x, kHidden, logits, rows, rows, val, idx);
    return grid;
}

}  // namespace winlm

void win_final_lm(const float* R, const HcWM& final_hc, const WeightMatrix& lm_head, float* logits, int32_t* argmax, int T,
                  cudaStream_t s) {
    const Codec c = lm_head.codec();
    if ((c != Codec::Dense16 && c != Codec::RawOrderBf16 && c != Codec::BFuzedQ) || lm_head.cols() != kHidden) {
        // the loader always yields one of the page-order codecs for the LM head
        std::fprintf(stderr, "win_final_lm: lm_head must be Dense16, RawOrderBf16 or BFuzedQ with %d columns\n", kHidden);
        std::abort();
    }
    if (T > kWinMaxT) {   // a wider window in tiles of 8 rows (one after another on `s`: they share this instance's scratch); each row as alone
        const size_t rows_v = static_cast<size_t>(lm_head.rows());
        for (int t0 = 0; t0 < T; t0 += kWinMaxT)
            win_final_lm(R + static_cast<size_t>(t0) * kHcDim, final_hc, lm_head, logits + static_cast<size_t>(t0) * rows_v, argmax + t0,
                         std::min(kWinMaxT, T - t0), s);
        return;
    }
    const WindowScratch& ws = window_scratch_current();
    float* mixed = ws.lm_mixed;
    win_hc_read_pf(R, final_hc, WeightMatrix(), nullptr, mixed, nullptr, T, kRmsEps, s, ws.hc_sync, ws.hc_status);
    const uint8_t* blob = static_cast<const uint8_t*>(lm_head.blob_for(c));
    const int rows = static_cast<int>(lm_head.rows());
    int parts = 0;
    if (c == Codec::Dense16) {
        WIN_T_SWITCH(T, (parts = winlm::launch_lm<TT, wing::D16Src>(blob, mixed, logits, rows, ws.lm_part_val, ws.lm_part_idx, s)));
    } else if (c == Codec::BFuzedQ && bq_dense4::is_dense4(blob)) {   // load-time transcoded LM head (weights/bq_transcode.cu)
        bool pre = (kPdlDefault & kPdlDenseConsumer) != 0u;
        parts = bq_dense4::dense4_gemv(blob, mixed, kHidden, logits, rows, rows, kHidden, T, true, ws.lm_part_val, ws.lm_part_idx, pre, s);
    } else if (c == Codec::BFuzedQ) {
        WIN_T_SWITCH(T, (parts = winlm::launch_lm<TT, wing::QPageSrc>(blob, mixed, logits, rows, ws.lm_part_val, ws.lm_part_idx, s)));
    } else {
        WIN_T_SWITCH(T, (parts = winlm::launch_lm<TT, wing::RawPageSrc>(blob, mixed, logits, rows, ws.lm_part_val, ws.lm_part_idx, s)));
    }
    winlm::lm_argmax_merge_kernel<<<T, 256, 0, s>>>(ws.lm_part_val, ws.lm_part_idx, parts, argmax);
}

// ---------------------------------------------------------------------------------------------------------------------
// WindowScratch management (window_ops.hpp)
// ---------------------------------------------------------------------------------------------------------------------
namespace {
thread_local const WindowScratch* t_scratch = nullptr;
}

bool window_scratch_create(WindowScratch& ws, int max_rows) {
    ws = WindowScratch{};
    max_rows = std::max(max_rows, kWinMaxT);
    auto al = [](size_t n) { return (n + 255) & ~size_t(255); };
    const size_t b_mixed = al(8 * kHidden * sizeof(float)), b_val = al(8 * winlm::kMaxParts * sizeof(float)), b_idx = al(8 * winlm::kMaxParts * sizeof(int));
    const size_t b_mid = al(static_cast<size_t>(max_rows) * 8 * 512 * sizeof(float)), b_sh = al(8 * kMoeInter * sizeof(float)), b_done = 256;
    // the EXL3 expert workspace: one for both phases (they own disjoint entries), one chunk an 8-row tile of the widest window (window/expert_window.hpp)
    const size_t b_x2 = al(win_experts_x2_workspace_bytes(max_rows));
    const size_t total = b_mixed + b_val + b_idx + b_mid + b_sh + b_done + b_x2;
    void* p = nullptr;
    if (cudaMalloc(&p, total) != cudaSuccess) { cudaGetLastError(); return false; }
    if (cudaMemset(p, 0, total) != cudaSuccess) { cudaFree(p); cudaGetLastError(); return false; }
    uint8_t* b = static_cast<uint8_t*>(p);
    ws.arena = p;
    ws.lm_mixed = reinterpret_cast<float*>(b); b += b_mixed;
    ws.lm_part_val = reinterpret_cast<float*>(b); b += b_val;
    ws.lm_part_idx = reinterpret_cast<int*>(b); b += b_idx;
    ws.expert_mid = reinterpret_cast<float*>(b); b += b_mid;
    ws.sh_mid = reinterpret_cast<float*>(b); b += b_sh;
    ws.router_done = reinterpret_cast<unsigned int*>(b); b += b_done;
    ws.x2_ws[0] = b;
    ws.x2_ws[1] = nullptr;   // (not used: x2_ws[0] serves both phases)
    ws.max_rows = max_rows;
    return true;
}

void window_scratch_destroy(WindowScratch& ws) {
    if (ws.arena) cudaFree(ws.arena);
    ws = WindowScratch{};
}

const WindowScratch& window_scratch_current() {
    if (t_scratch) return *t_scratch;
    static const WindowScratch def = [] {   // for launchers called without an engine
        WindowScratch w;
        if (!window_scratch_create(w, kBatchMaxRows)) { std::fprintf(stderr, "window: default scratch allocation failed\n"); std::abort(); }
        return w;
    }();
    return def;
}

WindowScratchScope::WindowScratchScope(const WindowScratch* ws) : prev_(t_scratch) { t_scratch = ws; }
WindowScratchScope::~WindowScratchScope() { t_scratch = prev_; }

}  // namespace bfuzed
