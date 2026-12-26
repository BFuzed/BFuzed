#pragma once
// Which programmatic-dependent-launch (PDL) placements are active. PDL is scheduling only (bitwise identical). The mask lives in __constant__ memory of
// each translation unit that has PDL code (read by the kernels at their start, no host sync in the hot path).
#include <cstdint>

namespace bfuzed {
enum PdlBit : uint32_t {
    kPdlHcTrigger = 1u << 0,         // hc_claim: launch_dependents when a CTA has claimed its last (U) item, not at exit
    kPdlRouterWeightsFirst = 1u << 1,  // router_plan: router weights requested BEFORE griddepcontrol.wait
    kPdlRouterTrig = 1u << 2,        // router_plan: every router block releases gu right after its wait (not only the planner's last block)
    kPdlGuLateTrig = 1u << 3,        // gu: trigger at the END of the block (default: right after its wait)
    kPdlDenseConsumer = 1u << 4,     // win_gemv page kernels: first weight page before griddepcontrol.wait
    kPdlExpertL2Hint = 1u << 5,      // expert kernels: evict_first L2 hint on the weight loads
    kPdlAll = 0x3Fu,
    kPdlDefault = kPdlHcTrigger | kPdlRouterWeightsFirst | kPdlRouterTrig | kPdlDenseConsumer | kPdlExpertL2Hint,
};

}  // namespace bfuzed
