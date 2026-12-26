#pragma once
// When the check of the weights reads (integrity_scrub.hpp, models/muse/scrub.hpp, peer/peer_scrub.hpp).
//
// While requests run, one pass over a kind of memory follows the other. When the last request has ended the pass under way is finished, quickly, since nobody waits for the card any more; then nothing is read until
// requests run again. A pass also begins at rest where requests have run and the last one began a minute ago or longer, so that many short requests are checked, too.
#include "util/activity.hpp"

#include <cstdint>

namespace bfuzed {
inline constexpr double kScrubPassGap = 60.0;                 // seconds from the start of one pass to that of the next, at rest
inline constexpr double kScrubBehind = 2.0;                   // seconds of the first request behind a rest that are its own
inline constexpr double kScrubRestSpeed = 8.0;                // so many times as fast is RAM read at rest
inline constexpr double kScrubLate = 0.02;                    // seconds that a paced check catches up on: no more in a row than that

struct ScrubPass {
    uint64_t work = 0;                                        // the last pass began behind so many beginnings of work (Activity::begun),
    double since = -1e9;                                      // at this time, seconds
    // `under_way`: a part of it has been read.
    bool due(const Activity& a, bool under_way, double now) const { return a.working() || under_way || (work != a.begun() && now - since >= kScrubPassGap); }
    void begin(const Activity& a, double now) { work = a.begun(), since = now; }
};

}  // namespace bfuzed
