#pragma once
// The three small kernels of the window cycle that are not window ops (runtime/window_engine.hpp).
#include <cuda_runtime.h>
#include <cstdint>

namespace bfuzed {
// Mapped record of the window that has just been gathered; the PLE feeder polls `cycle`.
struct WenWindowRec {
    int32_t T;
    int32_t prev0, prev1;      // the two committed tokens before row 0 (-1 = none)
    int32_t tok[8];
    int32_t cycle;             // written last
};

struct WenCtl {                // device control block of the cycle
    int32_t cycle;             // cycles gathered so far (the PLE-wait target of the current window)
    int32_t pos0;              // start position of the current window
    int32_t kv_len;            // committed length
    int32_t prev[2];           // the two committed tokens before the next window
    int32_t one;               // constant 1: n_keep of an in-place T == 1 commit
    int32_t tok[8];            // input tokens of the current window (tok[1..] = the drafts the accept kernel compares)
    float rowp[8];             // probability that row t is kept: 1, then the running product of the drafter confidences (planner
                               // policy for rows that are unlikely to be committed); 1 for every row without a drafter
    unsigned long long t_pub;  // %globaltimer (ns) when the gather published the window to the PLE feeder
    // Weights the PLE block reads right after the wait (key / value projection): the wait kernel prefetches them into L2 while it
    // waits for the rows (the HBM is idle then). bytes = 0 switches it off.
    const void* pf_ptr[2];
    unsigned long long pf_bytes[2];
    // Speculative-row early truncation (dead_from, see cache/plan_body.cuh). Reset by the gather of every cycle.
    //   dead_from        rows [dead_from, T) of this window are dead: the planner stops planning them (1 <= dead_from <= T always;
    //                    T == 1 never changes it). The accept kernel and the QSA resolve stage read it.
    //   cum_marg_misses  [r] = misses of layers 0..L that row r was the FIRST row to ask for (must follow dead_from: the planner
    //                    reaches it as PlanArgs::dead_from + 1); with an SSD tier only those whose expert was in RAM
    //   cum_file_misses  [r] = the same for experts that were only in the model file (SSD tier; must follow cum_marg_misses: the planner
    //                    reaches it as PlanArgs::dead_from + 1 + 8)
    //   c_miss_us        exposed cost of one expert miss (us), copied from the host's mapped word at the gather (0 = never set)
    //   c_file_us        exposed cost of one extra read of an expert from the model file (us), copied the same way
    int32_t dead_from;
    int32_t cum_marg_misses[8];
    int32_t cum_file_misses[8];
    float c_miss_us;
    float c_file_us;
};

// What the PLE wait node saw, per window class (index 0: T == 1, 1: T > 1). Written by one thread of the wait kernel
// (cycles are stream-ordered, so no atomics), read back after a drain.
struct WenPleStats {
    unsigned long long n[2];          // wait nodes executed
    unsigned long long blocked[2];    // ... that found the rows not yet staged
    unsigned long long wait_ns[2];    // sum: time the wait loop ran (GPU idle on the PLE rows)
    unsigned long long wait_max_ns[2];
    unsigned long long lat_ns[2];     // sum: gather publish -> rows staged, as far as the wait could see (exact when blocked)
    unsigned long long lay0_ns[2];    // sum: gather publish -> wait node start (= layer 0 + launch gaps, the cover the wait gets)
};

// Start of a cycle. Row 0 = *anchor, row t = draft[t - 1]: R[t][4][2048] = embedding of the row's token (read from the
// host-registered table), ctl->tok / pos0 / cycle, and the mapped record. status: 2 = token out of range.
// `draft_conf` (null = none): confidence of draft[j] (row j + 1); fills ctl->rowp. Also resets ctl->dead_from = T,
// ctl->cum_marg_misses = 0 and ctl->cum_file_misses = 0, and copies *c_miss_src / *c_file_src (host-updatable mapped floats; null = leave
// the value alone) into ctl->c_miss_us / ctl->c_file_us.
void launch_wen_gather(const uint16_t* embed_mapped, const int32_t* anchor, const int32_t* draft, const float* draft_conf, int T, float* R,
                       WenCtl* ctl, WenWindowRec* rec_mapped, int32_t* status_mapped, cudaStream_t s, const float* c_miss_src = nullptr,
                       const float* c_file_src = nullptr);
// Host-side hand-over to the QSA resolve stage (window/qsa_window.cu reads it while a window graph is CAPTURED; the
// window_ops signatures stay as they are). WindowEngine::capture_window sets it to &ctl->dead_from for the duration of the capture
// when the truncation is on, nullptr otherwise.
extern const int32_t* g_wen_dead_from;
// Waits until the host stored ctl->cycle into *flag (the PLE rows of this window are staged), then copies T rows of 2048
// floats from the mapped staging buffer. status: 1 = timed out (rows read as zeros).
void launch_wen_ple_wait(const WenCtl* ctl, const int32_t* flag_mapped, const float* staging_mapped, float* ple_emb, int T,
                         int32_t* status_mapped, WenPleStats* stats, cudaStream_t s);
// End of a cycle: kv_len = pos0 + *n_keep and the two-token history of the kept rows.
void launch_wen_advance(WenCtl* ctl, const int32_t* n_keep, cudaStream_t s);

}  // namespace bfuzed
