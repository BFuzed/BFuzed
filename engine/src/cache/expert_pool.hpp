#pragma once
// One expert-residency planner for every window size (T = 1..64: a window of more than 8 rows is planned once for all its rows, its
// groups in tiles of 8 rows). Storage: DeviceCacheView (exclusive VRAM/RAM tiers, lazy RAM reuse, deferred write-back ring with layer parity).
// Invariants:
//  P1 top-8 per row in the decode order: indices and weights bitwise equal to the reference resolve for the same logits.
//  P2 U = union of the T*8 selections. Every resident e in U is pinned for this layer pass.
//  P3 Victims only from slots outside U and not in flight (fill / write-back ring of this or the previous layer). Clean first,
//     then by score. At most max_installs per layer. Remaining misses are computed in place from their RAM copy (zero-copy).
//  P4 An expert evicted (dirty) by this plan is never referenced by this window: guaranteed by P3, not by a later fix-up.
//  P5 Expert use statistics (fast / slow / last / window counter) are NOT updated here. Only commit(n_keep) updates them,
//     for rows < n_keep.
//  P6 The incremental prepick runs off the critical path, only when this layer had misses, and scans only the installed slots.
#include <cuda_runtime.h>
#include <cstdint>

#include "cache/device_cache_view.hpp"   // DeviceCacheView, MoeSel
#include "peer/peer_ring.hpp"            // PeerGroupDesc

namespace bfuzed {
// Right-sized fill of the installs sel[0 .. *n_inst) (grid = `blocks`, the installs are looped on the device).
static constexpr int kFillBlocks = 12;
void launch_moe_fill_flat(const DeviceCacheView& v, const MoeSel* sel, const int32_t* n_inst, cudaStream_t stream, int layer_parity,
                          int blocks = kFillBlocks);
// Exclusive mode: scratch ring -> spare RAM slots for the victims of the fill of the same layer parity.
void launch_moe_wb(const DeviceCacheView& v, cudaStream_t stream, int layer_parity);

// Rows of one 8-row tile: the window of the narrow plan (T <= 8) and the 8 MMA columns of an expert group (every row of a wider window
// is computed in the column of its tile that it would take in a window of its tile's rows, so it is bitwise the same row alone).
inline constexpr int kPoolMaxT = 8;
inline constexpr int kPoolMaxGroups = kPoolMaxT * 8;          // groups of a narrow plan (one per unique expert of <= 8 rows)
// Rows of one window's expert plan: the wide plan takes 9..64 rows (512 entries, two a thread of the planner's 256), its groups one per
// (expert, 8-row tile), so at most one a routed entry.
inline constexpr int kPoolMaxRows = 64;
inline constexpr int kPoolWideMaxGroups = kPoolMaxRows * 8;
// The rows a window plans while experts are spilled to RAM (the device-planned rows, one entry a thread of 256).
inline constexpr int kPoolSpillRows = 32;

// The most rows the window side may put into one window's expert plan:
//   every routed expert resident on the card: kPoolMaxRows (windows up to the batch rows);
//   experts spilled to RAM: kPoolSpillRows (rounds stop at the device-planned rows, each new row brings new misses);
//   experts that live only in the model file (file_tier): kPoolMaxT (a layer posts at most 64 reads into the file-read ring).
int moe_window_max_rows(bool all_resident, bool file_tier = false);

struct ExpertGroup {          // one unique expert of one 8-row tile of the window, computed once for all rows of the tile that selected it
    const uint8_t* gu;        // gate/up blob (VRAM slot, or the RAM alias for an in-place miss)
    const uint8_t* dn;        // down blob
    uint8_t row_mask;         // bit t = row 8 * tile + t of the window selected this expert
    uint8_t phase;            // 0 = resident, 1 = installed miss (computed after its fill)
    uint8_t codec;            // ExpertCodec
    uint8_t tile;             // the window's rows 8 * tile .. 8 * tile + 7 (0 in a window of <= 8 rows); an expert of several tiles has one
                              // group a tile, consecutive in the list (one blob: the later tiles read it from L2)
    uint8_t slot_k[kPoolMaxT];   // for row t in row_mask: its slot k (0..7), i.e. where parts[8 * tile + t][k] goes
};

struct ExpertGroups {         // device-resident output of plan_window, read by win_experts (window_ops.hpp)
    ExpertGroup* groups;      // [8 * max_rows]: phase 0 at [0, n_groups[0]), phase 1 after it (each in the order of the experts' first entries)
    int32_t* n_groups;        // [2] count per phase (device)
    float* top_w;             // [T][8] routing weights (decode order)
    int32_t* top_ids;         // [T][8]
    MoeSel* installs;         // [8] fill descriptors for the DMA stream (src -> dst, victim -> ring -> spare RAM slot)
    int32_t* n_installs;      // [2]: [0] the plan's installs, [1] 1 while a model-file read the fill waits for is pending (one 8-byte word)
    uint8_t codec = 0;        // ExpertCodec (set on host; plan_body writes g.codec = o.codec)
    int max_rows = kPoolMaxT; // rows the buffers were allocated for (alloc_expert_groups)
    // Second-GPU tier (null: none). Experts owned by the peer are not in `groups`: the planner lists them here for the ring.
    // Windows of more than 8 rows have no peer (moe_window_max_rows: the window side keeps 8 rows with a peer card).
    peer::PeerGroupDesc* peer_groups = nullptr;   // [kPoolMaxGroups]
    int32_t* n_peer = nullptr;                    // [1] groups in peer_groups
    uint8_t* peer_mask = nullptr;                 // [max_rows] bit k of row t: slot (t, k) is computed by the peer
};

// Device-passed planner control arguments (keep the launch signatures stable).
struct PlanArgs {
    const float* row_p = nullptr;
    float min_p = 0.0f;
    int32_t* dead_from = nullptr;
    float lambda = 0.0f;
    const float* c_miss_us = nullptr;
    float t_tok_ms = 0.0f;
    const float* c_file_us = nullptr;
    const unsigned long long* live_rows = nullptr;
};

struct PlanConfig {
    int max_installs = 8;
    bool admit = false;       // admission control: in-place compute when the miss does not beat the victim's score
    // Rows that are unlikely to be committed. row_p (device, [kPoolMaxT]) = probability that row t is kept; a missing expert
    // whose first row has row_p < min_install_p is computed in place from its RAM copy: it is not installed, so it evicts nothing
    // and costs no write-back. Residency only: values and results are unchanged. min_install_p = 0 or row_p = null: off.
    const float* row_p = nullptr;
    float min_install_p = 0.0f;
    // Speculative-row early truncation (nullptr or lambda <= 0 = off). dead_from points at WenCtl::dead_from: the per-row miss counts
    // follow it (cache/plan_body.cuh). c_miss_us / c_file_us: the planner's price of one miss / of one extra read from the model file
    // (SSD tier; nullptr: a file-only miss is priced as a RAM one).
    int32_t* dead_from = nullptr;
    float dead_from_lambda = 0.0f;
    const float* c_miss_us = nullptr;
    float t_tok_ms = 0.0f;
    const float* c_file_us = nullptr;
    // Windows of more than 8 rows (the wide plan): bit t of this device word = row t is a row of the window; the others (the padding rows
    // of a graph captured for more rows) are not planned: no expert, no pin, no group. null = every row. row_p and dead_from are not read
    // past 8 rows (a batch window keeps all its rows: its rowp is 1 and its dead_from is off).
    const unsigned long long* live_rows = nullptr;

    PlanArgs to_args() const {
        PlanArgs a{};
        a.row_p = row_p;
        a.min_p = min_install_p;
        a.dead_from = dead_from;
        a.lambda = dead_from_lambda;
        a.c_miss_us = c_miss_us;
        a.t_tok_ms = t_tok_ms;
        a.c_file_us = c_file_us;
        a.live_rows = live_rows;
        return a;
    }
};

class ExpertPool {
public:
    // Plan layer `layer` for a T-row window (T = 1..kPoolMaxRows, at most out.max_rows). One device launch; no host involvement.
    // `logits` = router logits [T][256].
    void plan_window(const DeviceCacheView& cv, int layer, int T, const float* logits, const PlanConfig& pc, ExpertGroups& out,
                     cudaStream_t s);
    // Fill (PCIe zero-copy) + deferred victim write-back for this layer's installs (DMA stream / write-back stream).
    void launch_fill(const DeviceCacheView& cv, const ExpertGroups& g, int layer_parity, cudaStream_t s_dma, int blocks = kFillBlocks);
    void launch_writeback(const DeviceCacheView& cv, int layer_parity, cudaStream_t s_wb);
    // Off the critical path, only when this layer installed anything (P6).
    void launch_prepick_incremental(const DeviceCacheView& cv, const ExpertGroups& g, cudaStream_t s_side);
    // Commit-time statistics for rows < n_keep of every layer of the window (P5). Part of the commit graph.
    void commit_stats(const DeviceCacheView& cv, const int32_t* d_n_keep, int T, cudaStream_t s);
};

}  // namespace bfuzed
