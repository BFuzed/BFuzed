#pragma once
// Window ops: every op processes T = 1..8 rows in ONE launch.
// I1: row t of a T-launch is bitwise equal to the T=1 launch on row t's inputs (stateful ops: state as of row t).
// I2: the T=1 launch is bitwise equal to the reference decode kernel.
// I3: a window writes its scratch and the KV rows from its first position on, nothing else; what is committed changes in the commit alone.
// Weights: only the typed twins of weights/model_weights.hpp (no raw pointers, no global lookups).
// Layout: float activations [T][stride] (row t at base + t*stride). Launchers take a runtime T and dispatch to template<int T>.
// A batch window of more rows (up to kBatchMaxRows, kv/kv_batch.hpp: the rows of several sequences side by side) runs the row ops in tiles of
// kWinMaxT rows (one launch a tile, or the tiles side by side in one launch): win_gemv, win_hc_*, win_gdn_ab_gate_beta, win_gdn_outproj, the shared expert and win_final_lm take T up to kBatchMaxRows, and by I1
// every row of a wide window is bitwise the same row alone. The stateful solo ops (win_gdn, gdn_commit_all, the QSA / PLE solo ops) stay T <= 8.
#include <cuda_runtime.h>
#include <cstdint>

#include "model_loader.hpp"
#include "weights/weight_matrix.hpp"
#include "weights/model_weights.hpp"
#include "kv/paged_kv.hpp"
#include "kv/kv_batch.hpp"
#include "cache/expert_pool.hpp"

namespace bfuzed {
inline constexpr int kWinMaxT = 8;   // rows of one launch (a tile) and of one sequence's window (a segment)

namespace hcc { struct HcSync; }   // window/hc_claim.cuh

// ---------------- per-instance device scratch ----------------
// One WindowScratch per WindowEngine (one allocation). The launchers bake the pointers into the kernels they enqueue, so the engine binds its scratch for the
// duration of a graph capture with a WindowScratchScope; a launcher called with no scope bound uses a lazily allocated process default.
// Each member: one user in flight at a time per instance.
struct WindowScratch {
    float* lm_mixed = nullptr;            // [8][2048]   final HC output feeding the LM head (a wider window's tiles reuse it one after another)
    float* lm_part_val = nullptr;         // [8][1024]   per-block partial arg-max of the LM head
    int* lm_part_idx = nullptr;           // [8][1024]
    float* expert_mid = nullptr;          // [max_rows][8][512] gate/up -> down intermediate of win_experts (row t at t * 8 * 512 floats)
    float* sh_mid = nullptr;              // [8][512]    scratch of the shared-expert gate/up (window/moe_misc_window.hpp)
    unsigned int* router_done = nullptr;  // arrival counter of the fused router+planner kernel (self-resetting; zero at creation)
    void* x2_ws[2] = {nullptr, nullptr};  // [0]: the EXL3 routed-expert workspace of both phases, a chunk an 8-row tile (window/x2_exl3.cuh; zero at
                                          // creation, self-resetting); [1] is not used
    void* arena = nullptr;
    // Borrowed, set by the owner (WindowEngine): the HC kernel's exchange state and the status word its waits report into. Null = a shared one.
    hcc::HcSync* hc_sync = nullptr;
    int32_t* hc_status = nullptr;
    int max_rows = kWinMaxT;              // rows of the widest window this scratch serves (the per-row arrays above that grow with it: expert_mid)
};
size_t win_experts_x2_workspace_bytes();         // window/expert_window.cu: bytes of one EXL3 expert workspace
// One cudaMalloc + zero (host call, init time), for windows of up to max_rows rows (>= 8).
bool window_scratch_create(WindowScratch& ws, int max_rows = kWinMaxT);
void window_scratch_destroy(WindowScratch& ws);
const WindowScratch& window_scratch_current();   // the scope bound on this thread, else the process default (created on first use)
class WindowScratchScope {
public:
    explicit WindowScratchScope(const WindowScratch* ws);
    ~WindowScratchScope();
    WindowScratchScope(const WindowScratchScope&) = delete;
    WindowScratchScope& operator=(const WindowScratchScope&) = delete;
private:
    const WindowScratch* prev_;
};

// ---------------- dense projections ----------------
// y[t][rows] = W x[t] for t < T, with weights read once. Codec dispatch: Dense16 / RawOrderBf16 / RawBf16 / Hcc13.
void win_gemv(const WeightMatrix& W, const float* x, int x_stride, float* y, int y_stride, int T, cudaStream_t s);

// ---------------- hyper-connections ----------------
// Attention-side HC read: R[t][8192] -> mixed[t][2048], inject[t][8] (no global working-buffer spill).
void win_hc_read(const float* R, const HcWM& hc, const WeightMatrix& next_norm, float* mixed, float* inject, int T, float eps,
                 cudaStream_t s);
// Block write + MLP-side HC read: R[t] += block_out[t] (via inject), then -> mixed[t], inject[t].
void win_hc_write_read(float* R, const float* block_out, const HcWM& mlp_hc, const WeightMatrix& next_norm, float* mixed,
                       float* inject, int T, float eps, cudaStream_t s);

// ---------------- MoE side ----------------
// R[t] += combine(parts[t][8][2048], top_w[t][8], sh_out[t], sh_router[t], inject[t]), in the decode slot order.
void win_combine(const float* parts, const float* top_w, const float* sh_out, const float* sh_router, const float* inject, float* R,
                 int T, cudaStream_t s);

// ---------------- routed experts, driven by the planner of cache/expert_pool.hpp ----------------
// phase 0 = resident groups, phase 1 = installed misses (after their fill). parts[t][k][2048] for every (row, slot k) in the plan.
// Templated on ExpertCodec inside. No B<4 fallback. Phase 1 exits at once when the plan has no misses.
void win_experts(const ExpertGroups& groups, int phase, const float* mixed, float* parts, int T, cudaStream_t s);

// ---------------- GDN ----------------
// Reads the committed recurrent + conv state (never writes it when inplace == false), runs rows 0..T-1 in order.
// Writes o[t] and the replay inputs in `scratch` for gdn_commit. inplace == true (T == 1 decode): updates the state directly,
// bitwise equal to window + commit(1).
struct GdnWindowScratch;   // defined in gdn_window.hpp; allocated per T in state/session_state
void win_gdn_ab_gate_beta(const float* mixed, const GdnWM& w, float* gate, float* beta, int T, cudaStream_t s);
void win_gdn(float* rec_state, float* conv_state, const float* qkv, const WeightMatrix& conv1d, const float* gate, const float* beta,
             float* o, GdnWindowScratch* scratch, int T, bool inplace, float eps, cudaStream_t s);
// Applies rows 0..n_keep-1 (n_keep read on the device) to the committed state, for all 30 GDN layers in one launch.
void gdn_commit_all(float* rec_states, float* conv_states, const GdnWindowScratch* scratch, const int32_t* d_n_keep, int T,
                    cudaStream_t s);
// Fused out-norm + out_proj for T rows.
void win_gdn_outproj(const WeightMatrix& out_proj, const float* o, const float* z, const WeightMatrix& norm, float* y, int T, float eps,
                     cudaStream_t s);

// ---------------- QSA full attention ----------------
// Projections via win_gemv. The window QSA ops (qsa_window.hpp) do: indexer (window-local tail/pool view for rows inside the window), q/k norm + rope,
// KV append at pos+t (allowed: beyond the committed length), causal attention for row t over committed KV + window rows <= t.
// Templated on KvDtype (bf16 / fp16 / fp8 / nvfp4, or KV_PAIR: any pair of forms) and on the KV address functor (KvAddrLegacy | KvAddrPaged).
struct QsaWindowScratch;   // per-row indexer tail / pooled-block view for the commit
void qsa_commit_all(const KvView& kv, const QsaWindowScratch* scratch, const int32_t* d_n_keep, int T, cudaStream_t s);

// ---------------- PLE ----------------
struct PleWindowScratch;
void win_ple(const PleWM& w, const float* ple_emb, float* R, const float* ple_hist, PleWindowScratch* scratch, int T,
             float eps, cudaStream_t s);
void ple_commit(float* ple_hist, const PleWindowScratch* scratch, const int32_t* d_n_keep, int T, cudaStream_t s);

// ---------------- final HC + LM head ----------------
// logits[t][V] + per-row argmax (the accept/sample kernel of runtime/ consumes them).
void win_final_lm(const float* R, const HcWM& final_hc, const WeightMatrix& lm_head, float* logits, int32_t* argmax, int T,
                  cudaStream_t s);

}  // namespace bfuzed
