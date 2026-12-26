#pragma once
// MTP drafter on the GPU (implements Drafter of runtime/spec_runner.hpp).
//
// Draft: ONE CUDA graph per k, k straight-line steps (no IF nodes: the controller sizes the window, a skipped step would leave a
// stale token in it). No host round trip: anchor, position, previous residual and the MTP KV are device state; the routed experts of the MTP layer
// (expert layer 40) go through the expert planner (resident / installed / read in place), not a pinned copy.
// Commit: one batched pass for the accepted rows (KV + indexer only: the MoE / attention outputs of a catch-up row are
// never used), then last residual / anchor / position advance on the device.
#include <cuda_runtime.h>
#include <cstdint>
#include <functional>
#include <string>

#include "../cache/expert_pool.hpp"
#include "../kv/paged_kv.hpp"
#include "../runtime/spec_runner.hpp"
#include "../weights/model_weights.hpp"
#include "../window/qsa_window.hpp"

namespace bfuzed {
inline constexpr int kMtpMaxK = 7;
inline constexpr int kMtpOutRing = 16;   // mapped records: the host may have this many draft cycles queued

struct MtpDraftOut {          // mapped record of draft cycle c (1-based), at ring index (c - 1) % kMtpOutRing
    uint32_t ready;           // (cycle << 4) | draft steps published so far (tokens[] valid up to there), updated per step
    uint32_t seq;             // cycle number, written when the whole draft graph is done
    int32_t n;                // usable drafts (confidence rule); valid with seq
    int32_t steps;            // draft steps actually executed; valid with seq
    int32_t tokens[8];        // per step; with seq: all k slots exactly as the device buffer (skipped steps keep old values)
    float conf[8];            // top-1 probability of each executed step (draft-vocabulary softmax)
};

struct MtpConfig {
    const MtpWM* weights = nullptr;          // all MTP tensors Codec::RawBf16
    const float* d_rope_cos = nullptr;       // [max_seq][32]
    const float* d_rope_sin = nullptr;
    const RopeMap* d_rope_map = nullptr;     // rotary positions of the sequence (null: the cell index)
    const uint16_t* d_embed = nullptr;       // device-visible [vocab][2048] BF16 (alias of the pinned host table: 4 KB per token)
    const uint16_t* d_head = nullptr;        // draft-only LM head rows [n_head][2048] BF16
    const int32_t* d_head_ids = nullptr;     // their token ids
    int n_head = 0;
    int max_seq = 0;
    // The MTP layer's KV lives in the paged VRAM pool as layer kMtpKvLayer of every page (kv/paged_kv.hpp): K / V rows and the pooled
    // indexer keys. The pool must have been created with kKvLayersWithMtp layers. The page table is the engine's (grown by
    // VramPool::ensure_kv together with the main layers: the drafter writes positions <= the window's, which are always covered);
    // the drafter allocates no per-token memory. kv.page_base must stay valid for the drafter's lifetime.
    KvView kv{};
    // L2 set-aside (bytes) for the tail of the draft head, which is streamed once a draft step. 0 = off, as the engine leaves it: the limit is device-wide
    // (cudaLimitPersistingL2CacheSize) and stays set for the whole process, so it takes from the window graph what it gives the draft.
    size_t l2_persist_bytes = 0;
    DeviceCacheView cache{};                 // device-mode exclusive + freq expert cache with the MTP layer loaded
    // per-cycle inputs
    const float* d_residual = nullptr;       // [8][8192] target residual rows of the decode / verify window
    const int32_t* d_next_anchor = nullptr;  // [1] written by accept/sample
};

class MtpDrafter final : public Drafter {
public:
    MtpDrafter() = default;
    ~MtpDrafter() override;
    MtpDrafter(const MtpDrafter&) = delete;
    MtpDrafter& operator=(const MtpDrafter&) = delete;

    bool init(const MtpConfig& cfg, std::string& err);
    void release();
    // New sequence: `anchor` is the token at position `pos`; KV / indexer must already hold positions < pos (from earlier
    // cycles or prefill()), except pos == 0 where the carried residual and indexer tail are zeroed.
    void reset(int32_t anchor, int pos, cudaStream_t s);
    // The prompt path: append positions start_pos .. start_pos+n-1 to the MTP KV / indexer from their tokens (host) and
    // the target's final residual rows d_R [n][8192], exactly as n plain cycles would. start_pos == 0 starts a new
    // sequence; otherwise the drafter must already hold positions < start_pos. Chunks of a prompt are appended in order.
    // Not a hot path (one batched commit per 8 rows). Follow with reset(first_token, start_pos + n).
    bool prefill(const float* d_R, const int32_t* tokens, int n, int start_pos, cudaStream_t s);

    bool capture_draft(int max_k, cudaStream_t s) override;
    void launch_draft(int k, cudaStream_t s) override;                      // 1 <= k <= max_k
    void launch_commit(const int32_t* d_n_keep, int T, cudaStream_t s) override;
    // The kernels of launch_commit for a cycle with / without a draft (to record into a caller's commit graph).
    void record_commit(const int32_t* d_n_keep, int T, bool drafted, cudaStream_t s);
    const int32_t* d_draft_tokens() const override { return d_tokens_; }
    const float* d_draft_conf() const override { return d_conf_; }
    // a window on other drafts (prompt lookup): the commit re-embeds the window's rows from d_tokens_, so they become the window's drafts
    void set_window_drafts(const int32_t* d_tokens, int n, cudaStream_t s) override {
        if (n > 0) cudaMemcpyAsync(d_tokens_, d_tokens, static_cast<size_t>(n < 8 ? n : 8) * sizeof(int32_t), cudaMemcpyDeviceToDevice, s);
    }

    // The sequence context the batch drafter shares with this drafter (its slot 0, draft/mtp_batch.hpp) and the configuration it drafts with.
    struct Context {
        float* tail;       // [4][128] the drafter layer's committed indexer tail
        float* snap;       // [4][128] its snapshot after the first draft step
        float* last_R;     // [8192] the carried residual
        int32_t* anchor;   // [1]
        int32_t* pos;      // [8] = committed length + s
    };
    Context context() const { return {d_tail_, d_snap_tail_, d_last_R_, d_anchor_, d_pos_}; }
    const MtpConfig& config() const { return cfg_; }
    // A draft queued for a window that never ran (the solo generation paused with it): the indexer tail as before that draft (its snapshot after
    // the first step holds the committed tail and the anchor's key), so the next commit of either path starts from the committed state.
    void restore_tail(cudaStream_t s) { cudaMemcpyAsync(d_tail_, d_snap_tail_, 4 * 128 * sizeof(float), cudaMemcpyDeviceToDevice, s); }

    // record of draft cycle `cycle` (1-based); out() is the record of the last enqueued draft
    const volatile MtpDraftOut* out(uint32_t cycle) const { return h_out_ + (cycle - 1) % kMtpOutRing; }
    const volatile MtpDraftOut* out() const { return out(drafts_ ? drafts_ : 1); }
    const std::string& error() const { return err_; }
    // device memory this drafter allocated itself (state + workspaces; the KV is not in it: it lives in the pool pages)
    size_t device_bytes() const { return device_bytes_; }

private:
    void record_step(int s, int k, cudaStream_t stream);
    // the batched catch-up over rows [drafted ? 1 : 0, T): row 0 = (*tok0, carried residual), row r = (rest[r-1], residual[r-1])
    struct Rows {
        const int32_t *tok0, *rest, *n_keep, *next_anchor;
        const float* residual;
    };
    void record_rows(const Rows& rows, int T, bool drafted, cudaStream_t stream);
    int32_t* d_pf_tok_ = nullptr;      // [max_seq] prompt tokens of prefill()
    int32_t* d_count_ = nullptr;       // [9] = 0..8: n_keep of a prefill chunk
    void mark(const char* name) const { if (mark_) (*mark_)(name); }
    const std::function<void(const char*)>* mark_ = nullptr;

    void set_persist_window(cudaStream_t st, size_t bytes) const;
    MtpConfig cfg_{};
    size_t persist_bytes_ = 0;           // L2 set-aside actually granted (0 = none)
    ExpertPool pool_;
    ExpertGroups groups_{};
    std::string err_;
    int max_blocks_ = 0;
    bool drafted_ = false;
    uint32_t drafts_ = 0;
    int max_k_ = 0;
    cudaStream_t side_ = nullptr;       // second branch of a draft step (capture only: the graph holds the dependencies)
    cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr;
    cudaGraph_t graph_[kMtpMaxK + 1] = {};
    cudaGraphExec_t exec_[kMtpMaxK + 1] = {};
    size_t nodes_[kMtpMaxK + 1] = {};

    // persistent sequence state (the KV and the pooled indexer keys are pool pages, layer kMtpKvLayer)
    size_t device_bytes_ = 0;
    float* d_tail_ = nullptr;
    float* d_snap_tail_ = nullptr;
    float* d_last_R_ = nullptr;
    int32_t* d_anchor_ = nullptr;
    int32_t* d_pos_ = nullptr;      // [8] = pos + s
    void* d_state_ = nullptr;

    // draft outputs
    int32_t* d_tokens_ = nullptr;
    int32_t* d_sub_ = nullptr;
    float* d_conf_ = nullptr;
    MtpDraftOut* h_out_ = nullptr;
    MtpDraftOut* d_out_ = nullptr;

    // step workspace
    float* ws_ = nullptr;
    uint16_t* d_emb_ = nullptr;
    float *d_R_, *d_mixed_, *d_inject_, *d_fc_e_, *d_fc_h_, *d_qkv_, *d_k_, *d_v_, *d_idx_qk_, *d_qrot_,
          *d_idx_qrot_, *d_idx_scores_, *d_split_ws_, *d_attn_y_, *d_block_out_, *d_router_, *d_sh_mid_, *d_sh_out_,
          *d_sh_router_, *d_parts_, *d_logits_;
    float* d_R2_ = nullptr;   // the residual of the odd steps (a step reads the residual of the step before: never the buffer it writes)
    int32_t* d_sel_blocks_ = nullptr;
    void* d_am_scratch_ = nullptr;        // per-instance argmax reduction scratch (replaces g_mtp_am_* device globals)
    QsaWindowScratch qsa_ws_{};           // T=1 multi-slice top-511 selector + sel_ptr tiered attend scratch
    bool qsa_ws_ok_ = false;

    // commit workspace ([8][..] rows)
    float* cws_ = nullptr;
    uint16_t* c_emb_ = nullptr;
    float *c_mixed_, *c_xn_, *c_R_, *c_k_, *c_v_, *c_idx_;
};

}  // namespace bfuzed
