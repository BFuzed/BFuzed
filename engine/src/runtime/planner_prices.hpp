#pragma once
// The two miss prices of a drafted window before the controller scales them to the planner's units (runtime/controller.hpp): one extra
// expert miss over the host link, and one extra read of an expert from the model file (SSD tier). Pure functions of the rates measured at
// start (memory/machine_rates.hpp), so every machine prices its own link and drive.
#include <algorithm>

#include "memory/machine_rates.hpp"

namespace bfuzed {
// The host -> card rate (GB/s) the miss price uses: the faster of the rate measured at start and the copy timed again before the experts are
// read (`again_gbps`, <= 1 = none), else the fallback link. Other traffic only ever slows a measurement down (a process that just ended still
// unpins its memory while the next one starts), so the faster one is the link.
inline double planner_link_gbps(const MachineRates& r, double again_gbps) {
    const double w = again_gbps > 1.0 ? again_gbps : 0.0;
    if (r.h2d_gbps > 0.0 || w > 0.0) return std::max(r.h2d_gbps, w);
    return kFallbackH2dGbps;
}

// One extra miss over that link (ms): ~1.10 x the raw copy time of the mean expert (the DMA, the victim check, the write-back), never below
// 0.035 ms (the fixed cost of a fill on the fastest links) and with no upper bound: on a narrow or older link (PCIe 4 x8, PCIe 3 x16) a
// BF16 miss really costs 0.38-0.41 ms. 0 when the expert size is not known (the controller's default price stays).
inline double planner_miss_ms(double link_gbps, double expert_bytes) {
    if (!(expert_bytes > 0.0) || !(link_gbps > 0.0)) return 0.0;
    return std::max(1.10 * expert_bytes / (link_gbps * 1e6), 0.035);
}

// One extra read of an expert from the model file (ms): the wait for one record read at depth 1 measured at start, else the fallback drive.
inline double planner_file_ms(const MachineRates& r) { return r.file_qd1_ms > 0.0 ? r.file_qd1_ms : kFallbackFileQd1Ms; }

}  // namespace bfuzed
