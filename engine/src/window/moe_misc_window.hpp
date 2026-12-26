#pragma once
// The router / shared-expert launches, separate so the graph builder can run them concurrently: the router output feeds the
// expert planner (critical path), while the shared expert only has to be ready for win_combine and runs on a side stream next to
// the routed experts. Per-row arithmetic equals the reference decode kernels.
#include "window/window_ops.hpp"
#include "cache/expert_pool.hpp"
#include "cache/pool_state.hpp"

namespace bfuzed {
// Router (+ shared router) and the expert planner of `layer` in ONE launch: router_logits[t][256] and sh_router[t] (one float per row) from mixed[t][2048], `out` as
// ExpertPool::plan_window(cv, layer, T, router_logits, pc, out, s). Bitwise the same results as the two launches.
void win_router_plan(const LayerWM& lw, const float* mixed, float* router_logits, float* sh_router, const DeviceCacheView& cv, int layer,
                     int T, const PlanConfig& pc, ExpertGroups& out, cudaStream_t s);
// sh_mid[t][512] = SiLU(sh_gate x) * (sh_up x).
void win_shared_gateup(const LayerWM& lw, const float* mixed, float* sh_mid, int T, cudaStream_t s);
// sh_out[t][2048] = sh_down @ sh_mid[t][512].
void win_shared_down(const LayerWM& lw, const float* sh_mid, float* sh_out, int T, cudaStream_t s);

}  // namespace bfuzed
