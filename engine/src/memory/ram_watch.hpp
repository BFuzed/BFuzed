#pragma once
// Decides when the engine gives host RAM back to the system and when it takes it again (--dynamic-ram). Pure logic: the caller feeds the
// available memory (what can be reused at once, limited by the commit headroom) and the clock, and acts on the answer.
//
// Windows starts paging and the desktop stutters when the available memory runs low, so the watch retires RAM chunks as soon as the
// available memory is under the reserve (shrink_after_ms; 0 = at the first reading), by enough to bring it back above the reserve
// plus what the engine itself needs later (the target).
//
// It takes one chunk back when the available memory is at least the target plus that chunk, so the take-back itself leaves it at or above
// the target, and when that has held for a short calm time. There is no fixed surplus on top: a dip that ends is paid back, chunk by chunk,
// however small it was. Taking back is spaced (one chunk per min_change_gap_ms). The gap between the give-back threshold (the reserve) and
// the take-back threshold (target + chunk) is the hysteresis; the calm time backs off only when the level oscillates: a give-back within
// oscillation_ms of a take-back doubles the calm time (up to calm_max_ms), and it is the base again after calm_reset_ms without a give-back.
#include <cstdint>

namespace bfuzed {
struct RamWatchParams {
    uint64_t chunk_bytes = 576ull << 20;
    uint64_t reserve_bytes = 2ull << 30;         // available memory the machine should keep (the engine passes the reserve the plan resolved)
    uint64_t later_bytes = 3ull << 29;           // what the engine still takes after planning (1.5 GiB)
    uint64_t shrink_after_ms = 0;                // a reading under the reserve is answered at once
    uint64_t calm_ms = 10000;                    // the available memory must stay at target + a chunk this long before a chunk is taken back
    uint64_t calm_max_ms = 300000;               // the calm time doubles per oscillation up to this
    uint64_t oscillation_ms = 60000;             // a give-back this soon after a take-back counts as oscillation
    uint64_t calm_reset_ms = 600000;             // without a give-back this long the calm time is the base again
    uint64_t min_change_gap_ms = 60000;          // between a give-back or a take-back and the next take-back
};

class RamWatch {
public:
    explicit RamWatch(const RamWatchParams& p = RamWatchParams{}) : p_(p), calm_need_ms_(p.calm_ms) {}
    // > 0: retire that many chunks; < 0: take one chunk back; 0: nothing. `retired_chunks` = chunks retired so far.
    int step(uint64_t now_ms, uint64_t available_bytes, int retired_chunks);
    // Chunks were given back for another reason than this watch's reading (the engine gave them to a cold-KV slab that could not be locked): it counts
    // as a give-back for the oscillation rule, so the chunks are not taken back at once only to be given back again.
    void note_give_back(uint64_t now_ms);

private:
    void on_give_back(uint64_t now_ms);
    RamWatchParams p_;
    uint64_t calm_need_ms_;                      // the calm time in force (calm_ms, doubled per oscillation)
    bool low_ = false;
    uint64_t low_since_ms_ = 0;
    bool calm_ = false;
    uint64_t calm_since_ms_ = 0;
    bool shrunk_ = false;
    uint64_t last_shrink_ms_ = 0;
    bool grew_ = false;                          // a take-back happened and no give-back has followed it yet
    uint64_t last_grow_ms_ = 0;
    bool changed_ = false;
    uint64_t last_change_ms_ = 0;
};

}  // namespace bfuzed
