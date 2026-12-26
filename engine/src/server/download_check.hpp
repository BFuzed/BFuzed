#pragma once
// Whether a file is right, and where it is not (server/downloads.hpp).
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "platform/disk.hpp"

namespace bfuzed {
// The checksums of the pieces (kPiece) of a file that was once complete and right, kept under the name of its content: with them a damaged one is repaired piece by piece, whatever kind of file it is. And
// which files have been seen to be that content: as long as such a file has not changed since, it need not be read again.
struct KnownSums {
    struct Seen {
        std::string path;
        uint64_t changed = 0;
    };
    uint64_t bytes = 0;
    std::vector<uint32_t> pieces;
    std::vector<Seen> seen;

    static std::string place(const std::string& dir, const std::string& content);             // `content`: SHA-256 or Git's number
    bool load(const std::string& dir, const std::string& content);
    bool save(const std::string& dir, const std::string& content) const;
    void add(const std::string& path, uint64_t changed);
    bool holds(const std::string& path, uint64_t changed) const;
};

// Reads a file from the first byte to the last, in parts that are multiples of a block, and hands them on. Where the drive cannot read, zeros take the place of what is there when `gaps` is given, and the
// place is noted there; without it that is an error. False: an error, or `part` has said no.
bool read_through(const disk::File& f, uint64_t bytes, uint64_t from, const std::function<bool(uint64_t at, const uint8_t* data, size_t n)>& part, disk::Error& e, std::vector<uint64_t>* gaps = nullptr);

// The blocks (kBlock) of a model file in which something does not agree with the checksums that it carries (weights/f16sum.hpp), its own header and tables included. When all of them agree: the blocks with bytes
// that no checksum covers. Empty: it carries none, or it cannot be read.
std::optional<std::vector<uint32_t>> damaged_blocks(const disk::File& f, uint64_t bytes, const std::function<bool(double)>& progress);

}  // namespace bfuzed
