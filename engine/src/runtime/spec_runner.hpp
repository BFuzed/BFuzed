#pragma once
// Speculative-decoding contract: the per-cycle pipeline of the window engine, the accept / sample kernel and the Drafter interface.
// Per cycle, no host wait (no cudaStreamSynchronize / spin on a stream in the hot path):
//   host picks T one cycle ahead (measured-cost controller) ->
//   [draft graph]  reads the device anchor + context, writes draft[T-1] + conf[T-1] to device AND mapped memory ->
//   PLE feeder thread polls the mapped draft tokens, fetches PLE rows, sets the flag the verify graph's PLE-wait node waits on ->
//   [verify graph T] window forward, ends with accept/sample: greedy compare or exact target-only sampling (same RNG stream as
//                    sampler.hpp) -> n_keep, tokens, next anchor to device + mapped output ring ->
//   [commit graph T] + drafter context append, overlapped with the next cycle's draft.
// The host only drains the ring (emit + statistics). outwriter drains output and never blocks the GPU.
// Launch budget: host cudaGraphLaunch time per cycle <= 50 % of that cycle's GPU time. Plain decode = T = 1 of the same graphs with device token feedback.
#include "model_sizes.hpp"
#include "sampler.hpp"   // SamplingParams

#include <cuda_runtime.h>
#include <cstdint>

namespace bfuzed {
struct AcceptOut {                    // device + mapped mirror, one record per cycle
    int32_t n_keep;                   // committed rows (1..T)
    int32_t tokens[kMaxWindowRows];   // the n_keep emitted tokens
    int32_t next_anchor;
    uint32_t seq;                     // cycle sequence number (host polls for it); the LAST store of the record
    uint32_t pad0;                    // T_eff (< T) when the planner dropped the window's rows >= T_eff (dead_from) and the
                                      // window ended there with the draft of the next row still matching: the next position was NEVER
                                      // tested (not a rejection). 0 otherwise. Also keeps cum_misses 8-aligned.
    uint64_t cum_misses;              // expert-cache miss counter (ExpertCache stats[2], plan time, all layers) when the cycle's
                                      // accept ran; 0 without a counter. The controller prices a window row from its delta.
};
static_assert(sizeof(AcceptOut) == 24 + 4 * kMaxWindowRows, "AcceptOut: device / mapped record layout");

// Exact accept. greedy: n_keep = 1 + longest prefix with draft[j] == argmax[j]. sampling: target-only sampling of row
// j with the RNG state advanced exactly as the host sampler would; stop at the first mismatch. Must match sampler.hpp
// bit-for-bit over >= 10K steps.
// d_miss_ctr (optional): device counter whose value is stored in AcceptOut::cum_misses before the record is published.
// d_dead_from (optional): device word; rows >= *d_dead_from were dropped by the planner and are never emitted
// (n_keep <= *d_dead_from). AcceptOut::pad0 then tells whether that truncation cut the window.
void launch_accept_sample(const float* logits, const int32_t* argmax, const int32_t* draft, int T, const SamplingParams* sp,
                          uint64_t* rng_state, AcceptOut* d_out, AcceptOut* mapped_out, cudaStream_t s,
                          const unsigned long long* d_miss_ctr = nullptr, const int32_t* d_dead_from = nullptr);

class Drafter {                       // DFlash2 / MTP drafters
public:
    virtual ~Drafter() = default;
    // Graph that reads the anchor and context on the device and writes draft tokens + confidences (device + mapped).
    virtual bool capture_draft(int max_k, cudaStream_t s) = 0;
    virtual void launch_draft(int k, cudaStream_t s) = 0;
    // Part of the commit graph: append the accepted rows' features (DFlash2 aux / MTP residual) to the drafter context.
    virtual void launch_commit(const int32_t* d_n_keep, int T, cudaStream_t s) = 0;
    // ONE graph launch that holds the TARGET's commit of the window (WindowEngine::record_commit: GDN / QSA / PLE / expert stats /
    // kv_len advance, one linear chain) followed by this drafter's commit: the multi-branch com[T] graph and the drafter's graph
    // boundary (40-60 us per cycle) become one fork-free graph. Returns false (nothing launched, no state consumed) if the drafter has no
    // such graph; the caller then launches the target commit and launch_commit itself. Same semantics as those two together.
    virtual bool launch_commit_fused(const int32_t* /*d_n_keep*/, int /*T*/, cudaStream_t /*s*/) { return false; }
    virtual const int32_t* d_draft_tokens() const = 0;
    virtual const float* d_draft_conf() const = 0;
    // A window whose drafts are not this drafter's (prompt lookup, runtime/prompt_lookup.hpp): d_tokens[0..n) (device) are the window's drafts.
    // A drafter whose commit reads the window's rows from its own draft (MTP re-embeds them) takes them in; one whose commit reads only the
    // target's features (DFlash2) does nothing. Enqueued before the window's commit.
    virtual void set_window_drafts(const int32_t* /*d_tokens*/, int /*n*/, cudaStream_t /*s*/) {}
};

}  // namespace bfuzed
