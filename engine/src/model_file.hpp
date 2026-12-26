#pragma once
// The first page of a model file, for whoever only wants to know what it is. No CUDA, and nothing of the file but its header is read.
#include <cstdint>
#include <string>

#include "bfuzed_format.hpp"

namespace bfuzed {
// False when the file cannot be read or is no model file.
bool read_model_header(const std::string& path, BFuzedHeader& header);

// The level number of a model file (BFuzedHeader::level; 1600 for BFuzed16). False when the file or its header cannot be read.
bool read_model_level(const std::string& path, uint32_t& level);

}  // namespace bfuzed
