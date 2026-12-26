// The rotary tables of the window layers (models/muse/attention.hpp). The angle of position p and pair i is (p & ~255) f_i + (p & 255) f_i, f_i = base^(-2 i / 128): its
// cos and sin are one product of an entry of each table, both computed in double.
#include "models/muse/attention.hpp"

#include <cmath>

namespace bfuzed::muse {
static constexpr int kPairs = kHeadDim / 2;

size_t rope_bytes(int64_t positions) { return static_cast<size_t>(256 + (positions + 255) / 256) * kPairs * 2 * sizeof(float); }

void rope_tables(int64_t positions, float* lo, float* hi) {
    for (int i = 0; i < kPairs; ++i) {
        const double f = std::pow(kRopeBase, -2.0 * i / kHeadDim);
        for (int64_t b = 0; b < 256; ++b) {
            float* e = lo + (b * kPairs + i) * 2;
            e[0] = static_cast<float>(std::cos(static_cast<double>(b) * f));
            e[1] = static_cast<float>(std::sin(static_cast<double>(b) * f));
        }
        for (int64_t a = 0; a < (positions + 255) / 256; ++a) {
            float* e = hi + (a * kPairs + i) * 2;
            e[0] = static_cast<float>(std::cos(static_cast<double>(a * 256) * f));
            e[1] = static_cast<float>(std::sin(static_cast<double>(a * 256) * f));
        }
    }
}

}  // namespace bfuzed::muse
