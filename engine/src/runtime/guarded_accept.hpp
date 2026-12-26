#pragma once
// The accept stage of a request that is constrained by a TokenGuard (a grammar) and / or reports log probabilities.
//
// The accept of a window is two steps on the device: the SELECT kernels sample every row's token (pick[row]) without touching the RNG, the
// history or the budget, and the commit kernel decides how many rows are kept and advances all of that. A guarded accept stops between them:
// the host reads the rows the commit would keep, the guard scans them in order, and the first refused row is drawn again under the grammar's
// mask with a number of the redraw stream (list_sampler.hpp grammar_redraw_bits: the row's position in the reply and the attempt), independent
// of the refused pick, so the token follows the masked distribution renormalised. The commit kernel is then launched on the corrected picks, so
// the state that follows is exactly the state of a window that ended at that row: a drafted reply is the plain one.
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <string>

#include "runtime/accept_sample.hpp"
#include "serve/token_guard.hpp"

namespace bfuzed {
// Log probabilities of the emitted tokens: a ring of records (kAccMaxT rows of kLogprobStride floats) indexed by the sequence number of the accept
// record they belong to, in mapped host memory so the host reads a record once the accept record is published.
struct LpRing {
    float* h = nullptr;         // host view
    float* d = nullptr;         // device view
    float* scratch = nullptr;   // device scratch of the kernel
    int top = -1;               // 0..20 candidates per row; -1: off
    int ring = 0;               // records (power of two)
    bool ensure(int top_n, int ring_len, std::string& err);
    void release();
    float* dev_record(uint32_t seq) const;
    const float* host_record(uint32_t seq) const;
};

struct AcceptArgs {
    const float* logits = nullptr;        // [T][vocab]
    const int32_t* argmax = nullptr;      // [T] (lm_head), may be null
    const int32_t* draft = nullptr;       // [T-1]
    int T = 1;
    const SamplingParams* sp = nullptr;
    uint64_t* state = nullptr;            // the request's accept state block
    AcceptOut* d_out = nullptr;
    AcceptOut* mapped_out = nullptr;
    cudaStream_t s = nullptr;
    const unsigned long long* miss_ctr = nullptr;
    const int32_t* dead_from = nullptr;
    uint32_t seq = 0;                     // the sequence number the commit will publish (indexes the log-probability ring)
    LpRing* lp = nullptr;                 // null or lp->top < 0: no log probabilities
};

class GuardedAccept {
public:
    ~GuardedAccept();
    bool init(std::string& err);          // allocates the proposal record, the mask buffers and the row scratch
    using Healthy = std::function<bool(std::string&)>;
    // The accept of `a` under `guard`. Returns when the commit kernel is launched; false with `err` on a device failure, a dead-end grammar
    // (no token is allowed) or a stall.
    bool run(TokenGuard& guard, const AcceptArgs& a, const Healthy& healthy, std::string& err);

    uint64_t refusals() const { return refusals_; }
    double mask_seconds() const { return mask_s_; }

private:
    bool wait_proposal(uint32_t seq, AcceptProposal& out, const Healthy& healthy, std::string& err);

    AcceptProposal* h_prop_ = nullptr;
    AcceptProposal* d_prop_ = nullptr;
    uint8_t* h_allow_ = nullptr;          // pinned
    uint8_t* d_allow_ = nullptr;
    float* d_row_ = nullptr;              // one row of logits: the raw row while it is masked in place
    float* h_row_ = nullptr;              // pinned: the raw row of the last-resort path
    uint32_t prop_seq_ = 0;
    uint64_t refusals_ = 0;
    double mask_s_ = 0.0;
};

// The accept of a window for a request without a guard: the plain accept, plus log probabilities when `a.lp` asks for them.
void accept_plain(const AcceptArgs& a);

}  // namespace bfuzed
