#pragma once
// GDN window kernel + deferred commit (window/window_ops.hpp declares the launchers).
// Design: a window never writes the committed state; it stores the replay inputs, and the commit
// replays the accepted rows into the state for all 30 GDN layers in one launch.
//
// Row layouts (row t at base + t * stride): mixed [T][2048], qkv [T][8192] (q 2048 | k 2048 | v 4096), gate/beta [T][32],
// o / z [T][4096], out-proj y [T][2048].
// Committed state (engine layouts): rec [30][128 rows][32 heads][128 cols] fp32, conv history [30][3][8192] fp32.
#include <string>

#include "window/window_ops.hpp"

namespace bfuzed {
inline constexpr int kGdnLayers = 30;
inline constexpr size_t kGdnRecFloats = static_cast<size_t>(kGdnHeadDim) * kGdnHv * kGdnHeadDim;   // 524288 per layer
inline constexpr size_t kGdnConvFloats = static_cast<size_t>(kGdnConvK - 1) * kGdnQkvDim;          // 24576 per layer

// Replay inputs of one GDN layer's window. The 30 entries made by gdn_ws_alloc are slices of one device allocation with a
// fixed stride per layer (`rows` rows): win_gdn takes `ws + gdn_idx`, gdn_commit_all takes `ws` (entry 0). A batch window's segments use the rows of
// their window rows (up to `rows`: the engine's widest batch window).
struct GdnWindowScratch {
    float* h = nullptr;          // [rows][8192] conv output: q, k L2-normalised, v after SiLU
    float* x = nullptr;          // [rows][8192] the raw conv input rows (the next conv history)
    float* gate = nullptr;       // [rows][32]
    float* beta = nullptr;       // [rows][32]
    uint32_t* arrive = nullptr;  // [16] in-place conv history: blocks of a key head that have read it (stays 0 mod 8)
    int rows = kWinMaxT;         // rows of each layer's slice (the layer stride); >= kWinMaxT
};

// ws[kGdnLayers]; about 15.4 MiB of VRAM for 8 rows (1.93 MiB a row).
bool gdn_ws_alloc(GdnWindowScratch* ws, std::string& err, int rows = kWinMaxT);
void gdn_ws_free(GdnWindowScratch* ws);
size_t gdn_ws_bytes(int rows);

}  // namespace bfuzed
