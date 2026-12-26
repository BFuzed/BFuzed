#pragma once
// How far the miss planner looks for a victim.
#include <cstdint>

namespace bfuzed {
struct PlanSearch {
    static constexpr int kMaxExamined = 16; // candidates with a RAM place looked at per miss while a balanced exchange is searched
    static constexpr int kMaxSkipped = 32;  // candidates without a RAM place for their write-back passed over per miss
};

}  // namespace bfuzed
