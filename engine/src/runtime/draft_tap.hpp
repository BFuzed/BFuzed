#pragma once
// A Drafter wrapper that mirrors every draft's confidences to mapped memory (the controller's input) and
// samples the GPU time of the draft and of the drafter commit. One small kernel after the draft; no host wait, no sync.
// The record of draft number `ticket` (1-based, counted at launch) is complete once the cycle that used it has published its
// AcceptOut: the tap runs earlier on the same stream.
#include "spec_runner.hpp"

#include <cstdint>
#include <functional>
#include <string>

namespace bfuzed {
inline constexpr int kDraftTapRing = 64;   // more than any number of cycles in flight

struct DraftTapRec {
    int32_t tok[8];
    float conf[8];
    int32_t n;
    uint32_t seq;          // = ticket, written last
};

void launch_draft_tap(const int32_t* d_tokens, const float* d_conf, int n, DraftTapRec* rec_dev, uint32_t ticket, cudaStream_t s);
// The records of the drafts of one batched pass (one launch for its sequences; see DraftTap::note_draft).
struct DraftTapBatch {
    int n = 0;                       // sequences (at most 8)
    int confs = 0;                   // confidences a draft
    const int32_t* tok[8] = {};
    const float* conf[8] = {};
    DraftTapRec* rec[8] = {};
    uint32_t ticket[8] = {};
    int n_conf[8] = {};              // > 0: this sequence's confidences (a chain of its own length), else `confs`
};
void launch_draft_tap_batch(const DraftTapBatch& b, cudaStream_t s);
// Loads the module of the tap kernel now (see warm_accept_sample_module). No kernel is launched.
void warm_draft_tap_module();

class DraftTap final : public Drafter {
public:
    DraftTap() = default;
    ~DraftTap() override { release(); }
    DraftTap(const DraftTap&) = delete;
    DraftTap& operator=(const DraftTap&) = delete;

    // block_confs > 0: the drafter always produces that many confidences (DFlash2: 7, whatever k is);
    // 0: one per drafted token (MTP chain).
    bool init(Drafter* inner, int block_confs, std::string& err);
    void release();
    // Records the drafter's commit as one graph per (window size, with / without a draft): one launch instead of one per
    // kernel. `record` enqueues the commit kernels; d_n_keep is the pointer the window engine passes to launch_commit.
    using CommitRecorder = std::function<void(const int32_t* d_n_keep, int T, bool drafted, cudaStream_t)>;
    // `target` (optional): enqueues the target's commit for window size T; with it, a second set of graphs is captured that holds
    // target commit + drafter commit in ONE linear graph (launch_commit_fused).
    using TargetRecorder = std::function<void(int T, cudaStream_t)>;
    bool capture_commit(const CommitRecorder& record, const int32_t* d_n_keep, cudaStream_t s, std::string& err,
                        const TargetRecorder& target = nullptr);
    void new_sequence() { ahead_ = drafted_ = false; }   // forget a draft queued for a window that never ran
    bool pending() const { return drafted_; }           // a draft ran since the last commit (a chain drafter changed its context in place)

    bool capture_draft(int max_k, cudaStream_t s) override { return inner_->capture_draft(max_k, s); }
    void launch_draft(int k, cudaStream_t s) override;
    void launch_commit(const int32_t* d_n_keep, int T, cudaStream_t s) override;
    bool launch_commit_fused(const int32_t* d_n_keep, int T, cudaStream_t s) override;
    const int32_t* d_draft_tokens() const override { return inner_->d_draft_tokens(); }
    const float* d_draft_conf() const override { return inner_->d_draft_conf(); }
    void set_window_drafts(const int32_t* d_tokens, int n, cudaStream_t s) override { inner_->set_window_drafts(d_tokens, n, s); }

    uint32_t drafts() const { return drafts_; }
    // A draft another launch made (a batched pass wrote the inner drafter's record): the next ticket, counted as a launch_draft is, and where its
    // record goes; the caller records it (launch_draft_tap_batch) behind the pass.
    uint32_t note_draft(DraftTapRec** rec_dev, int* confs);
    // Launch the draft of the next window now (confidence trim). The window engine's launch_draft of that window then does
    // nothing; a window that does not draft (T = 1) drops it at its commit.
    void draft_ahead(int k, cudaStream_t s);
    bool ready(uint32_t ticket) const;      // the record of draft `ticket` has arrived
    // confidences of draft `ticket` into conf[0..7); returns their number (0 if the record is not there)
    int read(uint32_t ticket, float* conf) const;
    // the first draft token of draft `ticket` (-1 if the record is not there or holds no draft)
    int32_t first_token(uint32_t ticket) const;

    // mean sampled GPU milliseconds (0 = no sample yet)
    double draft_ms() const { return t_draft_.mean(); }
    double commit_ms() const { return t_commit_.mean(); }
    void reset_timers() { t_draft_.sum = t_commit_.sum = 0; t_draft_.n = t_commit_.n = 0; }

private:
    struct Timer {                       // one event pair in flight at a time, queried without blocking
        cudaEvent_t a = nullptr, b = nullptr;
        bool pending = false;
        double sum = 0;
        uint64_t n = 0;
        uint64_t calls = 0;
        double mean() const { return n ? sum / double(n) : 0.0; }
        bool begin(cudaStream_t s);
        void end(cudaStream_t s);
    };

    Drafter* inner_ = nullptr;
    int block_confs_ = 0;
    uint32_t drafts_ = 0;
    bool ahead_ = false;                 // a draft launched by draft_ahead() waits for its window
    bool drafted_ = false;               // a draft ran since the last commit (the commit of its window differs)
    cudaGraphExec_t commit_[9][2] = {};  // [T][drafted]
    cudaGraphExec_t fused_[9][2] = {};   // [T][drafted]: target commit + drafter commit, one linear graph
    const int32_t* commit_n_keep_ = nullptr;
    DraftTapRec* h_ring_ = nullptr;
    DraftTapRec* d_ring_ = nullptr;
    Timer t_draft_, t_commit_;
};

}  // namespace bfuzed
