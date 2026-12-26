#pragma once
// DFlash2 drafter fully on the device (runtime/spec_runner.hpp `Drafter`).
//
// Draft graph (launch_draft): reads *d_anchor and *d_ctx_len on the device, runs the 5 drafter layers on the block
// [anchor, mask x7], the proposal head, top-16 and the candidate-selector walk, and writes DFlash2DraftOut to device and
// mapped memory. No host sync, no host input per cycle. Cost does not depend on k (the block is always 8 rows).
// Numerics: BF16 weights as the reference arithmetic, but split-K GEMMs, a shared-K/V attention and win_gemv appends round differently, so
// drafts match the reference arithmetic's in ~98-99% of slots. The drafter only proposes (the target verifies); the gate is acceptance.
//
// Commit (launch_commit, part of the caller's commit graph): projects the aux rows d_aux[0..T) and stores rows
// t < *d_n_keep at positions *d_pos0 + t of the drafter's sliding-window KV. One launch per op for any T in 1..8.
// ORDERING: the append writes KV that the next draft reads. The next launch_draft must be stream-ordered (or event-ordered)
// after launch_commit; only the other commit work may overlap the draft.
#include "runtime/spec_runner.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace bfuzed {
struct DFlash2DraftOut {              // device record + mapped mirror
    int32_t block[8];                 // [0] = the anchor the draft read, [1..7] = proposed tokens (global ids)
    float conf[7];                    // conf[j] = selector probability of block[j + 1]
    uint32_t seq;                     // +1 per executed draft; written last (the PLE feeder polls it in the mapped copy)
};

struct DFlash2GpuConfig {
    std::string weights;                          // the drafter's .safetensors file
    const uint16_t* embed_tokens_host = nullptr;  // [vocab][2048] BF16; registered mapped by the drafter if needed
    const uint16_t* d_head = nullptr;             // [head_rows][2048] BF16 proposal head (when !fp8)
    const uint8_t* d_head_fp8 = nullptr;          // [head_rows][2048] FP8 E4M3 proposal head (when fp8)
    const float* d_head_scale = nullptr;          // [head_rows] per-row FP8 scale (when fp8)
    int head_rows = 0;
    const int32_t* head_ids = nullptr;            // host, [head_rows] local row -> token id; nullptr = identity (full vocab)
    bool fp8 = false;                             // W8A16 FP8 E4M3 weights, zero cuBLAS
};

struct DFlash2GpuBind {                // device pointers read by the graphs (fixed at capture time)
    const int32_t* d_anchor = nullptr;     // anchor token of the next draft (e.g. &AcceptOut::next_anchor)
    const int32_t* d_ctx_len = nullptr;    // committed length = number of rows in the drafter context (SessionState::d_kv_len)
    const uint16_t* d_aux = nullptr;       // [T][5 * 2048] BF16 aux taps of the window rows (written by the verify graph)
    const int32_t* d_pos0 = nullptr;       // window start position of those rows (SessionState::d_pos0)
};

// One sequence of a batched draft pass (DFlash2Gpu::enqueue_draft_batch), a device table entry: what its block reads and where its draft goes.
// The graphs read the entry, not the pointers, so a sequence's context can move (a slot's ring comes from the pool with its request).
struct DFlash2SlotRefs {
    const int32_t* anchor = nullptr;       // its next anchor
    const int32_t* ctx_len = nullptr;      // its committed length
    uint16_t* ring_k[5] = {};              // its context: layer L's K / V window [2048 positions][2 heads][128] FP16 (null: no context bound)
    uint16_t* ring_v[5] = {};
    DFlash2DraftOut* out = nullptr;        // its draft record (device) and the mapped mirror
    DFlash2DraftOut* mapped = nullptr;
};

class DFlash2Gpu final : public Drafter {
public:
    static constexpr int kAuxDim = 5 * 2048;
    static constexpr int kMaxK = 7;
    static constexpr int kMaxT = 8;

    DFlash2Gpu() = default;
    ~DFlash2Gpu() override;
    DFlash2Gpu(const DFlash2Gpu&) = delete;
    DFlash2Gpu& operator=(const DFlash2Gpu&) = delete;

    bool init(const DFlash2GpuConfig& cfg, std::string& err);   // load, allocate (host calls may block here)
    // A drafter for another sequence on the weights of `base`: its own context window (the drafter's K / V of the last kDFlashWindow positions),
    // scratch, output record and handles; the weights, codebooks, proposal head, head ids and the embedding table are base's (no copy). `base` must
    // stay initialised while this one lives. The same arithmetic as base: one sequence's drafts do not depend on which instance makes them.
    bool init_shared(const DFlash2Gpu& base, std::string& err);
    // The context of `other` (another instance on the same weights) becomes this one's: a device copy of its K / V window, stream-ordered.
    void copy_context_from(const DFlash2Gpu& other, cudaStream_t s);
    void bind(const DFlash2GpuBind& b) { bind_ = b; }           // before capture_draft / launch_commit
    void release();
    void reset(cudaStream_t s);                                 // empty the context (stream-ordered)

    bool capture_draft(int max_k, cudaStream_t s) override;
    void launch_draft(int k, cudaStream_t s) override;
    void launch_commit(const int32_t* d_n_keep, int T, cudaStream_t s) override;
    const int32_t* d_draft_tokens() const override { return d_out_->block + 1; }
    const float* d_draft_conf() const override { return d_out_->conf; }

    const DFlash2DraftOut* mapped_out() const { return h_out_; }

    // The draft as plain stream work (capture-safe), for a caller that embeds it in a larger graph. capture_draft warms up.
    void enqueue_draft(cudaStream_t s);
    // Prefill path: append n rows (host-known count/position), same arithmetic as launch_commit. Not part of the cycle.
    void append(const uint16_t* d_aux, int n, int start_pos, cudaStream_t s);

    size_t vram_bytes() const { return vram_bytes_; }

    // ---- The batched pass: the 8-row blocks of up to kPassSlots sequences stacked, every weight
    // read once for all of them; each block's own parts (its anchor and positions, its attention over its context, its candidates and walk) by its
    // table entry. Every row's arithmetic is the solo draft's (the same kernel bodies; the FP8 GEMVs keep one accumulator a row), so a sequence's
    // draft is bitwise its draft alone. FP8 weights only (the cuBLAS GEMMs of the BF16 weights round by their row count).
    static constexpr int kPassSlots = 4;
    // A pass's device list: its slots, then the rows of each of its blocks (B: the round's rows a slot can verify plus the
    // anchor's row, 2..8; a block of B rows gives the first B - 1 drafts of the 8-row block bitwise) and the pass's rows (B * slots).
    static constexpr int kPassListWords = kPassSlots + 2;
    static constexpr size_t kRingLayerBytes = static_cast<size_t>(2048) * 256 * 2;   // one layer's K (or V) window: 2048 positions x 256 FP16
    bool fp8() const { return fp8_; }
    // The pass scratch (one set, on the instance whose weights the passes read); its bytes go to vram_bytes().
    bool init_batch(std::string& err);
    // The blocks of the m (1..kPassSlots) sequences d_list[0..m) of the table d_slots (a pass list of kPassListWords: its block's rows read on the
    // device): their drafts land in their own records (the positions past the block: the anchor, chance 0). Capture-safe.
    void enqueue_draft_batch(const DFlash2SlotRefs* d_slots, const int32_t* d_list, int m, cudaStream_t s);
    // This instance's context and records as a table entry (its bound anchor and committed length).
    DFlash2SlotRefs own_refs() const;
    // A context of its own for a sequence that drafts in batched passes only: the weights are base's, it keeps its record and its commit scratch
    // (~0.3 MiB); its K / V window is bound with bind_ring (pool pages, 5 layers x kRingLayerBytes each for K and V) and its commit reads the ring
    // through `d_refs` (its table entry), so its commit graphs stay valid when the ring moves. No draft graph (launch_draft does nothing).
    bool init_context(const DFlash2Gpu& base, const DFlash2SlotRefs* d_refs, std::string& err);
    // zeroes the window (stream-ordered); `keep`: the pages already hold this context's window (a request back from a swap): nothing is cleared
    void bind_ring(uint16_t* const k[5], uint16_t* const v[5], cudaStream_t s, bool keep = false);
    void unbind_ring();
    bool ring_bound() const { return ring_k_[0] != nullptr; }
    // Stream-ordered writes of a table entry and of a pass's slot list (a pass queued before reads what was there before).
    static void set_slot_refs(DFlash2SlotRefs* d_dst, const DFlash2SlotRefs& value, cudaStream_t s);
    static void set_pass_list(int32_t* d_dst, const int* slots, int m, cudaStream_t s, int block = kMaxT);
    const DFlash2DraftOut* d_out() const { return d_out_; }

private:
    struct Fp8Mat {
        const uint8_t* w = nullptr;
        const float* sc = nullptr;
    };
    struct Layer {
        const uint16_t *input_norm, *post_attn_norm, *q_proj, *k_proj, *v_proj, *o_proj, *q_norm, *k_norm,
            *attn_conv_base, *attn_conv_proj, *mlp_conv_base, *mlp_conv_proj, *gate_proj, *up_proj, *down_proj;
        Fp8Mat qkv_fp8, o_fp8, attn_conv_fp8, mlp_conv_fp8, gate_fp8, up_fp8, down_fp8;
    };

    struct LtGemm {                  // one 8-row BF16 GEMM shape with a fixed cublasLt algorithm
        cublasLtMatmulDesc_t op = nullptr;
        cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
        cublasLtMatmulAlgo_t algo = {};
    };
    static constexpr size_t kLtWorkspace = 4u << 20;

    bool lt_prepare(LtGemm& g, int N, int K, std::string& err);
    bool alloc_scratch(bool own_head_ids, std::string& err);   // the per-instance device arena + mapped output (init and init_shared)
    bool create_handles(std::string& err);                     // BF16 weights: cuBLAS / cuBLASLt handles, side stream, events
    void lt_gemm(const LtGemm& g, const uint16_t* W_nk, const uint16_t* X_tk, uint16_t* Y_tn, cudaStream_t s);
    bool load_weights(const std::string& path, std::string& err);
    bool load_weights_fp8(const std::string& path, std::string& err);
    void enqueue_draft_with(const int32_t* d_anchor, const int32_t* d_ctx_len, cudaStream_t s);
    void enqueue_append(const uint16_t* d_aux, int T, const int32_t* d_pos0, int pos_off, const int32_t* d_n_keep,
                        cudaStream_t s);
    void gemm(const uint16_t* W_nk, const uint16_t* X_tk, void* Y_tn, cudaDataType y_type, int T, int N, int K);
    void gemm_side(const uint16_t* W_nk, const uint16_t* X_tk, uint16_t* Y_tn, int T, int N, int K);
    void fork(cudaStream_t s);
    void join(cudaStream_t s);

    Layer layers_[5] = {};
    const uint16_t *fc_w_ = nullptr, *hidden_norm_w_ = nullptr, *norm_w_ = nullptr, *sel_hid_proj_w_ = nullptr;
    const uint16_t* kv_cat_w_ = nullptr;     // [5 * 512][2048] BF16: k / v projections of the 5 layers (L0k, L0v, L1k, L1v, ...)
    Fp8Mat fc_fp8_{}, kv_cat_fp8_{}, sel_hid_proj_fp8_{};
    const uint16_t* d_head_ = nullptr;
    const uint8_t* d_head_fp8_ = nullptr;
    const float* d_head_scale_ = nullptr;
    int head_rows_ = 0;
    bool fp8_ = false;

    cublasLtHandle_t lt_ = nullptr;
    LtGemm lt_square_, lt_down_;             // q/o [2048, 2048], down [2048, 6144]
    uint8_t* d_lt_ws_ = nullptr;
    cublasHandle_t cublas_ = nullptr, cublas_side_ = nullptr;
    cudaStream_t side_ = nullptr;            // second branch of the graph for independent GEMMs
    cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr;
    void* d_weights_ = nullptr;
    void* d_scratch_ = nullptr;
    size_t vram_bytes_ = 0;

    uint16_t* h_pred_cb_ = nullptr;          // [vocab][256] BF16, pinned + mapped (zero-copy gather)
    uint16_t* h_succ_cb_ = nullptr;
    const uint16_t* embed_mapped_ = nullptr; // device alias of the host embedding table
    void* embed_registered_ = nullptr;       // set when this object registered it

    uint16_t *d_kv_k_ = nullptr, *d_kv_v_ = nullptr, *d_mask_row_ = nullptr;
    uint16_t *d_res_ = nullptr, *d_h_ = nullptr, *d_conv_in_ = nullptr, *d_proj_ = nullptr, *d_d1_ = nullptr,
             *d_q_ = nullptr, *d_k_ = nullptr, *d_v_ = nullptr, *d_attn_ = nullptr, *d_sub_ = nullptr,
             *d_gate_ = nullptr, *d_up_ = nullptr, *d_mid_ = nullptr;
    float *d_logits_ = nullptr, *d_top_tmp_vals_ = nullptr, *d_cand_vals_ = nullptr, *d_proj_h_ = nullptr;
    int32_t *d_top_tmp_ids_ = nullptr, *d_cand_ids_ = nullptr, *d_head_ids_ = nullptr, *d_cand_global_ = nullptr;
    uint16_t *d_cb_succ_ = nullptr, *d_cb_pred_ = nullptr;   // gathered codebook rows [112][256], [97][256]
    int32_t* d_lat_best_ = nullptr;          // [7][16] best candidate per (slot, predecessor)
    float* d_lat_conf_ = nullptr;            // [7][16] its probability
    float2* d_rope_ = nullptr;               // [8][64] cos/sin of the block positions
    double* d_inv_freq_ = nullptr;           // [64] RoPE frequencies
    float4* d_att_acc_ = nullptr;            // attention partials per query and 64-position chunk
    float2* d_att_ml_ = nullptr;
    float* d_ctx_aux_ = nullptr;             // [8][5 * 2048] aux rows widened to FP32 (win_gemv input)
    float *d_ctx_proj_ = nullptr, *d_ctx_hid_ = nullptr, *d_ctx_kv_ = nullptr;   // [8][2048], [8][2048], [8][5 * 512]
    int32_t* d_warm_in_ = nullptr;           // {anchor, ctx_len} used only to warm up cuBLAS before capture

    DFlash2DraftOut* d_out_ = nullptr;
    DFlash2DraftOut* h_out_ = nullptr;       // pinned + mapped mirror
    DFlash2DraftOut* h_out_dev_ = nullptr;   // device alias of h_out_

    DFlash2GpuBind bind_{};
    cudaGraphExec_t draft_graph_ = nullptr;
    int draft_nodes_ = 0;
    bool shared_ = false;                    // init_shared: the weights, codebooks and head ids belong to the base instance
    bool context_only_ = false;              // init_context: no draft scratch, the ring is bound (bind_ring)
    uint16_t* ring_k_[5] = {};               // layer L's K / V window (own arena: d_kv_k_ + L * window; a context: the bound pages)
    uint16_t* ring_v_[5] = {};
    const DFlash2SlotRefs* d_refs_ = nullptr;   // a context's table entry (its commit reads the ring there)

    // the batched pass scratch (init_batch): rows of kPassSlots blocks of 8, per-block parts of the per-sequence kernels
    void* d_batch_ = nullptr;
    size_t batch_bytes_ = 0;
    uint16_t *b_res_ = nullptr, *b_h_ = nullptr, *b_conv_in_ = nullptr, *b_proj_ = nullptr, *b_d1_ = nullptr, *b_q_ = nullptr, *b_k_ = nullptr,
             *b_v_ = nullptr, *b_attn_ = nullptr, *b_sub_ = nullptr, *b_mid_ = nullptr, *b_cb_succ_ = nullptr, *b_cb_pred_ = nullptr;
    float *b_logits_ = nullptr, *b_top_tmp_vals_ = nullptr, *b_cand_vals_ = nullptr, *b_proj_h_ = nullptr, *b_lat_conf_ = nullptr;
    int32_t *b_top_tmp_ids_ = nullptr, *b_cand_ids_ = nullptr, *b_cand_global_ = nullptr, *b_lat_best_ = nullptr;
    float2* b_rope_ = nullptr;
    float4* b_att_acc_ = nullptr;
    float2* b_att_ml_ = nullptr;
};

}  // namespace bfuzed
