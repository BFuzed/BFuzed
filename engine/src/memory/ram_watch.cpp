// Retire / retake decisions of --dynamic-ram (memory/ram_watch.hpp).
#include "memory/ram_watch.hpp"

#include <algorithm>

namespace bfuzed {
// A give-back of any kind: it spaces the next take-back, and one that follows a take-back closely is the level oscillating around the
// take-back threshold, which the calm time answers by doubling (the first give-back after a take-back is judged once).
void RamWatch::on_give_back(uint64_t now_ms) {
    if (grew_ && now_ms - last_grow_ms_ < p_.oscillation_ms) calm_need_ms_ = std::min(calm_need_ms_ * 2, std::max(p_.calm_max_ms, p_.calm_ms));
    grew_ = false;
    shrunk_ = true;
    last_shrink_ms_ = now_ms;
    changed_ = true;
    last_change_ms_ = now_ms;
    low_ = false;
    calm_ = false;
}

void RamWatch::note_give_back(uint64_t now_ms) { on_give_back(now_ms); }

int RamWatch::step(uint64_t now_ms, uint64_t avail, int retired_chunks) {
    const uint64_t target = p_.reserve_bytes + p_.later_bytes;
    if (shrunk_ && calm_need_ms_ != p_.calm_ms && now_ms - last_shrink_ms_ >= p_.calm_reset_ms) calm_need_ms_ = p_.calm_ms;
    const bool urgent = avail < p_.reserve_bytes / 2;
    if (avail < p_.reserve_bytes) {
        if (!low_) { low_ = true; low_since_ms_ = now_ms; }
        calm_ = false;
        if (urgent || now_ms - low_since_ms_ >= p_.shrink_after_ms) {
            const uint64_t missing = target > avail ? target - avail : 0;
            int n = static_cast<int>((missing + p_.chunk_bytes - 1) / p_.chunk_bytes);
            if (n < 1) n = 1;
            on_give_back(now_ms);
            return n;
        }
        return 0;
    }
    low_ = false;
    // One chunk back is allowed while the memory that would be left is still at the target: a take-back never causes the next give-back by itself.
    if (retired_chunks > 0 && avail >= target + p_.chunk_bytes) {
        if (!calm_) { calm_ = true; calm_since_ms_ = now_ms; }
        const bool calm_long = now_ms - calm_since_ms_ >= calm_need_ms_;
        const bool spaced = !changed_ || now_ms - last_change_ms_ >= p_.min_change_gap_ms;
        if (calm_long && spaced) {
            calm_ = false;
            grew_ = true;
            last_grow_ms_ = now_ms;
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
