#pragma once
// Host helpers both encoders use: the rotary tables.
#include <vector>

namespace bfuzed::vision {
/// cos and sin of the rotation of pair j (0..17) at position p for p in [0, count): out[(p * 18 + j) * 2 + {0, 1}], the angle
/// p * 10000^(-2 j / 36) in double precision, rounded to float. A patch's 36 pairs are its row's 18 then its column's 18.
void rope_axis_table(int count, std::vector<float>& out);

}  // namespace bfuzed::vision
