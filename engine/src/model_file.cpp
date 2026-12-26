#include "model_file.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>

namespace bfuzed {
bool read_model_header(const std::string& path, BFuzedHeader& header) {
    std::ifstream f(std::filesystem::path(path), std::ios::binary);
    return f && f.read(reinterpret_cast<char*>(&header), sizeof(header)) && std::memcmp(header.magic, "FUSED16\0", 8) == 0;
}

bool read_model_level(const std::string& path, uint32_t& level) {
    BFuzedHeader h{};
    if (!read_model_header(path, h)) return false;
    level = header_level(h.level);
    return true;
}

}  // namespace bfuzed
