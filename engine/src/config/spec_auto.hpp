#pragma once
// --spec auto (the default): which drafter a run uses, decided at start-up.
//
// Drafting pays while a window's experts come from the card or from RAM: there the run drafts, and the decode's own controller runs plain steps while
// drafting does not pay. Once part of the routing is read from the model file every drafted row reads its own experts there, and the run can be slower
// than plain decoding: then the step-cost prediction (memory/step_cost.hpp) decides.
//
//   explicit --spec none | mtp | dflash2   what was asked for, nothing printed
//   auto, drafter files missing             plain
//   auto, every expert on the card / RAM    dflash2
//   auto, model file read, priced           dflash2 when predicted faster than plain by kDraftMinGain, else plain
//   auto, model file read, not priced       plain
//   (MTP is never chosen by itself)
#include <cstdio>
#include <string>

#include "config/engine_config.hpp"
#include "memory/step_cost.hpp"

namespace bfuzed::config {
struct SpecAutoInput {
    DraftKind requested = DraftKind::Auto;   // --spec
    bool drafter_files = false;              // the drafter's weights (and the draft vocabulary) are there
    bool ssd_tier = false;                   // the memory plan reads routed experts from the model file (the SSD tier is not empty)
    double ssd_routing_pct = 0.0;            // the share of the routing that lands on those experts (for the start-up line)
    bool priced = false;                     // the step-cost model predicted both modes on this machine
    double ms_draft = 0.0, ms_plain = 0.0;   // ... its predicted ms per token of dflash2 and of plain decoding
};

struct SpecAutoChoice {
    DraftKind kind = DraftKind::None;        // what runs: never Auto
    bool automatic = false;                  // the choice was made here (--spec auto), not asked for
    std::string line;                        // the start-up line of an automatic choice, "" for an explicit mode
};

inline SpecAutoChoice choose_spec(const SpecAutoInput& in) {
    SpecAutoChoice r;
    if (in.requested != DraftKind::Auto) {
        r.kind = in.requested;
        return r;
    }
    r.automatic = true;
    if (!in.drafter_files) {
        r.kind = DraftKind::None;
        r.line = "spec auto: plain (drafter files not found)";
    } else if (!in.ssd_tier) {
        r.kind = DraftKind::DFlash2;
        r.line = "spec auto: dflash2 (every expert is on the card or in RAM)";
    } else if (in.priced) {
        const bool draft = draft_predicted_faster(in.ms_draft, in.ms_plain);
        r.kind = draft ? DraftKind::DFlash2 : DraftKind::None;
        char share[96];
        if (in.ssd_routing_pct > 0.0 && in.ssd_routing_pct < 0.05) std::snprintf(share, sizeof(share), "<0.1 %% of the routing is read from the model file");
        else std::snprintf(share, sizeof(share), "%.1f %% of the routing is read from the model file", in.ssd_routing_pct);
        char buf[220];
        std::snprintf(buf, sizeof(buf), "spec auto: %s (predicted %.2f ms/token drafted vs %.2f plain; %s)", draft ? "dflash2" : "plain", in.ms_draft, in.ms_plain, share);
        r.line = buf;
    } else {
        r.kind = DraftKind::None;
        char buf[160];
        if (in.ssd_routing_pct > 0.0 && in.ssd_routing_pct < 0.05)
            std::snprintf(buf, sizeof(buf), "spec auto: plain (<0.1 %% of the routing is read from the model file; drafting would be slower)");
        else
            std::snprintf(buf, sizeof(buf), "spec auto: plain (%.1f %% of the routing is read from the model file; drafting would be slower)", in.ssd_routing_pct);
        r.line = buf;
    }
    return r;
}

}  // namespace bfuzed::config
