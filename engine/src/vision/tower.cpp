// tower.cpp - see tower.hpp.
#include "tower.hpp"

#include <cmath>

namespace bfuzed::vision {
void rope_axis_table(int count, std::vector<float>& out) {
    out.resize((size_t) count * 18 * 2);
    double freq[18];
    for (int j = 0; j < 18; ++j) freq[j] = std::pow(10000.0, -2.0 * j / 36.0);
    for (int p = 0; p < count; ++p)
        for (int j = 0; j < 18; ++j) {
            const double a = (double) p * freq[j];
            out[((size_t) p * 18 + j) * 2] = (float) std::cos(a);
            out[((size_t) p * 18 + j) * 2 + 1] = (float) std::sin(a);
        }
}

}  // namespace bfuzed::vision
