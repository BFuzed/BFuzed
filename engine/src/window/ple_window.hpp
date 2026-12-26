#pragma once
// Window scratch of win_ple / ple_commit (window_ops.hpp). Lives in DEVICE memory, one instance of sizeof() bytes is
// enough for every T. `ng` holds the per-row inputs of the PLE history: ple_commit(n_keep) appends rows < n_keep of it.
//
// The committed history `ple_hist` keeps the decode layout: [8192][9] floats (9 consecutive entries per channel, oldest first), i.e.
// the engine's d_ple_hist_ buffer.
#include "window/window_ops.hpp"

namespace bfuzed {
struct PleWindowScratch {
    float key_raw[kWinMaxT][kHcDim];     // key_proj @ ple_emb[t]
    float value_raw[kWinMaxT][kHidden];  // value_proj @ ple_emb[t]
    float ng[kWinMaxT][kHcDim];          // normalised gated value of row t (the history entry of row t)
    float gate[kWinMaxT][kHcStreams];    // PLE gate of row t per hyper-connection stream
};

}  // namespace bfuzed
