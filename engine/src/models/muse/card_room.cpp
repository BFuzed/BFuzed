#include "models/muse/card_room.hpp"

#include "memory/card_free.hpp"
#include "util/activity.hpp"
#include "util/console.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <utility>

namespace bfuzed::muse {
namespace {
uint64_t now_ms() { return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count()); }

constexpr uint64_t kEveryMs = 100, kLaterMs = 5000, kCalmMs = 1000, kLineMs = 60000;

}  // namespace

int64_t CardRoom::wants(uint64_t given) {
    if (script_) {
        const int64_t w = script_(card_, given);
        looked_ = w != 0, free_ = kLeast - w;
        return w;
    }
    looked_ = false;
    const uint64_t now = now_ms();
    if (now - asked_ < kEveryMs || now < until_) return 0;
    asked_ = now;
    say(false);
    CardFree f;
    if (!card_free(f) || !(pages_ = f.pages)) return 0;
    const uint64_t step = watch_.params().segment_bytes;
    looked_ = true, free_ = static_cast<int64_t>(free_by_both(f));
    return watch_.step(now, static_cast<uint64_t>(free_), static_cast<int>((given + step - 1) / step)) * static_cast<int64_t>(step);
}

double CardRoom::again() const {
    if (!pages_) return -1;
    return Activity::look_again(std::max<double>(static_cast<double>(free_) - static_cast<double>(watch_.params().trigger_bytes), 0), Activity::kCardSpeed);
}

void CardRoom::did(int64_t bytes, double ms) {
    (bytes > 0 ? back_ : again_) += bytes > 0 ? bytes : -bytes;
    ms_ += ms;
    changed_ = now_ms();
    if (bytes > 0) told_ = false;
}

void CardRoom::say(bool now) {
    if (!changed_ || (!now && (now_ms() - changed_ < kCalmMs || (said_ && now_ms() - said_ < kLineMs)))) return;
    char line[160];
    std::snprintf(line, sizeof line, back_ && again_ ? "gave back %.2f GB and took %.2f GB again" : back_ ? "gave back %.2f GB" : "took back %.2f GB", static_cast<double>(back_ ? back_ : again_) / 1e9, static_cast<double>(again_) / 1e9);
    console::detail("  [dynamic-vram] %s in %.0f ms; %s\n", console::ours(line), ms_, console::ours(state_()));
    changed_ = 0, back_ = again_ = 0, ms_ = 0;
    said_ = now_ms();
}

void CardRoom::later() { until_ = now_ms() + kLaterMs; }

void CardRoom::cannot(const std::string& why) {
    if (std::exchange(told_, true) || (warned_ && now_ms() - warned_ < kLineMs)) return;
    warned_ = now_ms();
    console::detail("  [dynamic-vram] nothing more to give: %s\n", console::reason(why));
    console::warn("Other programs need VRAM that this model cannot give up; replies are slower meanwhile\n");
}

}  // namespace bfuzed::muse
