// Give-back / retake decisions of --dynamic-vram (memory/card_watch.hpp).
#include "memory/card_watch.hpp"

namespace bfuzed {
int CardWatch::step(uint64_t now_ms, uint64_t free_bytes, int lent_segments) {
    if (free_bytes < p_.trigger_bytes) {
        const uint64_t missing = p_.margin_bytes > free_bytes ? p_.margin_bytes - free_bytes : 0;
        const int count = static_cast<int>((missing + p_.segment_bytes - 1) / p_.segment_bytes);
        calm_ = false;
        gave_ = true;
        last_give_ms_ = now_ms;
        changed_ = true;
        last_change_ms_ = now_ms;
        return count > 0 ? count : 1;
    }
    if (lent_segments > 0 && free_bytes >= p_.margin_bytes + p_.segment_bytes + p_.retake_slack_bytes) {
        if (!calm_) {
            calm_ = true;
            calm_since_ms_ = now_ms;
        }
        const bool calm_long = now_ms - calm_since_ms_ >= p_.calm_ms;
        const bool quiet = !gave_ || now_ms - last_give_ms_ >= p_.quiet_after_give_ms;
        const bool spaced = !changed_ || now_ms - last_change_ms_ >= p_.min_change_gap_ms;
        if (calm_long && quiet && spaced) {
            calm_ = false;
            changed_ = true;
            last_change_ms_ = now_ms;
            return -1;
        }
    } else {
        calm_ = false;
    }
    return 0;
}

}  // namespace bfuzed
