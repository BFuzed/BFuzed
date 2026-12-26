#pragma once
// Decides when the engine gives VRAM back to the driver and when it takes it again (--dynamic-vram). Pure logic: the caller feeds the
// card's free memory and the clock, and acts on the answer.
//
// Windows slows every window down when the card's free memory runs under about 1.2 GiB,
// so the watch gives back as soon as the free memory is under `trigger_bytes`, enough to bring it up to `margin_bytes`. It takes
// memory again only after the free memory stayed a whole segment (plus a slack) above the margin for 30 s, never within 5 minutes of
// a give-back, and at most one segment per minute, so a program that comes and goes does not make the pool swing.
#include <cstdint>

namespace bfuzed {
struct CardWatchParams {
    uint64_t segment_bytes = 256ull << 20;
    uint64_t margin_bytes = 1536ull << 20;       // free memory a give-back restores
    uint64_t trigger_bytes = 1280ull << 20;      // free memory under which a give-back starts
    uint64_t retake_slack_bytes = 256ull << 20;  // free memory above margin + one segment needed before a retake
    uint64_t calm_ms = 30000;                    // the surplus must hold this long
    uint64_t quiet_after_give_ms = 300000;       // no retake this soon after a give-back
    uint64_t min_change_gap_ms = 60000;          // between two retakes
};

class CardWatch {
public:
    explicit CardWatch(const CardWatchParams& p = CardWatchParams{}) : p_(p) {}
    // > 0: give back that many segments now; < 0: take that many segments again; 0: nothing. `lent_segments` = segments given back so far.
    int step(uint64_t now_ms, uint64_t free_bytes, int lent_segments);
    const CardWatchParams& params() const { return p_; }

private:
    CardWatchParams p_;
    uint64_t calm_since_ms_ = 0;
    bool calm_ = false;
    bool gave_ = false;
    uint64_t last_give_ms_ = 0;
    bool changed_ = false;
    uint64_t last_change_ms_ = 0;
};

}  // namespace bfuzed
