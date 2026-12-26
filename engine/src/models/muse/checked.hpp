#pragma once
// What the tensors in memory have to be: noted behind the load by whoever loaded them (model.cpp, drafter.cpp), for the check while the engine runs (scrub.hpp).
//
// Nearly every tensor lies in memory as it does in the file, whole or in two or more stretches, so the file's checksum is its sum. What was made of a tensor (FP32 norms, the decoded embedding) has the
// sum of the bytes made, right behind the load, which has just found the tensor's own checksum right.
#include "bfuzed_format.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace bfuzed::muse {
struct Stretch {                                              // of a tensor's bytes; its stretches, one behind the other, are all of them
    uint64_t bytes = 0;
    int part = -1;                                            // a part of the model's placement: it may move, the model says where it lies (Model::where). < 0: at `at`, for good
    const uint8_t* at = nullptr;                              // null: nowhere, the load alone has read them
    bool ram = false;                                         // `at` lies there, else on the card
    uint32_t reg = 0;                                         // of bytes that lie nowhere: register_of
};
struct Spot { uint8_t* at; bool ram; };

struct Checked {
    std::string name;
    uint32_t sum = 0;                                         // CRC32C
    std::vector<Stretch> stretch;
    std::function<bool(uint8_t* to, std::string& err)> make;  // all the bytes once more, from the file; false: it cannot be read, or does not have its checksum itself
};

// The CRC register that bytes leave behind when it starts at zero: registers of neighbours add up (memory/integrity_scrub.hpp, crcmath).
uint32_t register_of(const void* bytes, size_t n);

// What a walk over a file calls the entries of its table (TensorWalk::name).
inline std::function<std::string(int)> tensor_names(const std::vector<BFuzedDenseEntry>& table) {
    return [&table](int i) { const char* const n = table[static_cast<size_t>(i)].name; return "'" + std::string(n, strnlen(n, sizeof table[0].name)) + "'"; };
}
// A tensor as the file has it; the stretches are the caller's.
Checked as_stored(const std::string& file, const BFuzedDenseEntry& e, uint32_t sum);
// The values of a BF16 tensor plus `plus` as FP32 numbers: `values` in RAM has them now, at `card` they will be checked.
Checked as_floats(const Checked& stored, size_t n, float plus, const float* values, const float* card);
// The rotary tables for so many positions, in the same way.
Checked as_rope(int64_t positions, const float* values, const float* card);

}  // namespace bfuzed::muse
