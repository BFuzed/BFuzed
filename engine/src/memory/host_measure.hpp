#pragma once
// The engine's own host memory beside the expert pool, as the RAM plan counts it. Pure arithmetic (no OS calls): the engine reads the process
// counters and the card's free memory, this file turns them into one number and bounds it.
//
// Why it is not simply the process' commit: on Windows a device allocation (cudaMalloc, the weights) is charged to the
// process' commit as well, so a commit growth of 23 GB on a 14 GB emulated card was 17.8 GB of video memory and 5 GB of host memory. The
// counters that stay on the host are the private working set (physical pages only the process owns, page-locked ones included) and the commit
// minus what the card gave out since the baseline.
#include <algorithm>
#include <cstdint>

namespace bfuzed {
struct ProcessMemory {
    uint64_t commit = 0;       // private bytes (Windows) / anonymous resident memory (Linux)
    uint64_t private_ws = 0;   // physical pages owned by the process alone; only meaningful when ws_valid
    bool ws_valid = false;
};

// What the engine added on the host since `base`, with `vram_taken` bytes of video memory handed out in the same time. The private working set
// is preferred (it cannot hold video memory); without it the commit growth less the video memory is the answer (0 when the card took more).
inline uint64_t engine_host_growth(const ProcessMemory& now, const ProcessMemory& base, uint64_t vram_taken) {
    if (base.commit == 0 && !base.ws_valid) return 0;   // no baseline: nothing measured
    if (now.ws_valid && base.ws_valid) return now.private_ws > base.private_ws ? now.private_ws - base.private_ws : 0;
    const uint64_t grown = now.commit > base.commit ? now.commit - base.commit : 0;
    return grown > vram_taken ? grown - vram_taken : 0;
}

struct EngineHostBound {
    uint64_t used = 0;       // what the plan counts
    bool far_above = false;  // the raw measurement is above the estimate by more than the slack: the plan did not follow it all the way
};

// The plan counts the larger of the estimate and the measurement, and never more than the estimate plus `slack`: a measurement that is far above
// what the engine can plausibly hold (a load buffer not yet released, a counter that includes something that is not host memory) must not take the
// expert pool away; the caller warns when `far_above`.
inline EngineHostBound bound_engine_host(uint64_t estimate, uint64_t measured, uint64_t slack) {
    EngineHostBound b;
    const uint64_t ceiling = estimate + slack;
    b.far_above = measured > ceiling;
    b.used = std::max(estimate, std::min(measured, ceiling));
    return b;
}

}  // namespace bfuzed
