#pragma once
// Routed experts of the window engine. The op itself is win_experts() of window/window_ops.hpp.
//   parts layout: [T][8][2048], i.e. parts[(t * 8 + k) * 2048 + i] for row t, router slot k.
//   mixed layout: [T][2048] (natural).
//   ExpertGroups: T <= 8: valid entries are groups[0 .. n_groups[0] + n_groups[1]), in any order; each phase launch takes the entries
//   with group.phase == phase and non-empty (row_mask & ((1u << T) - 1u)). T = 9..64 (the wide plan): phase 0 at [0, n_groups[0]),
//   phase 1 after it, each group one 8-row tile of the window (rows 8 * tile + t of row_mask).
// The gate/up -> down intermediate ([T][8][512] BF16 hi + optional lo) lives in WindowScratch::expert_mid (rows x 8 x 512 floats):
// no allocation, capturable in a graph. The EXL3 workspace: WindowScratch::x2_ws[0], win_experts_x2_workspace_bytes(rows) (both phases).
// Phase 0 and phase 1 may run concurrently (they own disjoint (row, slot) entries); two windows must not.
#include "window/window_ops.hpp"

namespace bfuzed {
// Phase 0 of win_experts, launched as a programmatic dependent of the planner kernel that is the previous kernel of `s` (the
// router+planner launch, win_router_plan). Same results as win_experts(groups, 0, ...).
void win_experts_after_plan(const ExpertGroups& groups, const float* mixed, float* parts, int T, cudaStream_t s);

// Same two entry points for a layer whose role blobs are known (kExpertRole* bits of LoadedModel::layer_role_mask; 0 = unknown: every kernel family
// is launched): in a mixed file only the kernel families the layer's experts can use are launched; a family without a role to compute returns at its
// first CTA-uniform mode check without writing anything, so the result is bit for bit the same.
void win_experts_layer(const ExpertGroups& groups, uint32_t roles, int phase, const float* mixed, float* parts, int T, cudaStream_t s);
void win_experts_layer_after_plan(const ExpertGroups& groups, uint32_t roles, const float* mixed, float* parts, int T, cudaStream_t s);

// Bytes of the EXL3 expert workspace for windows of up to max_rows rows: one workspace for phase 0 and phase 1 (they own disjoint entries),
// one ~4.2 MB chunk an 8-row tile (window/x2_exl3.cuh kChunkBytes). The window scratch holds it at x2_ws[0].
size_t win_experts_x2_workspace_bytes(int max_rows);

}  // namespace bfuzed
