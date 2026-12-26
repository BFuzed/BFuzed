// Reader for zip archives held in memory (PKWARE APPNOTE): stored and deflate entries, central directory, CRC-32 check,
// zip64 sizes / offsets. Written from the public standards (APPNOTE, RFC 1951); no other zip / deflate code is used.
//
// Limits (against zip bombs and damaged archives): at most kMaxEntries entries, an entry larger than Archive::maxEntryBytes
// when unpacked is refused, and a declared size beyond what deflate can produce from the stored bytes is refused before any
// memory is reserved. Encrypted entries and compression methods other than 0 (stored) and 8 (deflate) are refused on read.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace bz::zip {
constexpr size_t kMaxEntries = 1u << 20;                  // central directory entries accepted by open()
constexpr uint64_t kDefaultMaxEntryBytes = 1ull << 30;    // 1 GiB: the largest unpacked entry read() returns by default

struct Entry {
    std::string name;            // as stored in the archive (forward slashes in every office / zip file written to the standard)
    uint16_t flags = 0;          // general purpose bit flags
    uint16_t method = 0;         // 0 stored, 8 deflate
    uint32_t crc = 0;            // CRC-32 of the unpacked bytes
    uint64_t packedSize = 0;
    uint64_t size = 0;           // unpacked size
    uint64_t localOffset = 0;    // offset of the local file header (already shifted for data in front of the archive)
    bool directory = false;      // the name ends in '/'
};

// An opened archive. It refers to the bytes given to open(), it does not copy them: those bytes must stay valid and unchanged for
// as long as read() is called on the archive.
struct Archive {
    const uint8_t* data = nullptr;
    size_t size = 0;
    std::vector<Entry> entries;                         // central directory order
    std::unordered_map<std::string, size_t> index;      // name -> entries (the last entry of a name wins)
    uint64_t maxEntryBytes = kDefaultMaxEntryBytes;     // read() refuses larger entries; may be changed after open()
};

// Parses the central directory. Returns false with a message in `err` when the bytes are not a readable zip archive.
bool open(Archive& archive, const uint8_t* data, size_t n, std::string& err);

// Unpacks the entry called `name` into `out` (replacing its content) and checks its size and CRC-32. A directory entry yields
// an empty `out`. When a name occurs more than once, the last entry with that name is read. Returns false with a message in `err` when the entry is missing, unsupported, damaged or too large.
bool read(const Archive& archive, std::string_view name, std::vector<uint8_t>& out, std::string& err);

// The declared unpacked size of the entry called `name` (from the central directory; read() verifies it). False with a message
// in `err` when there is no such entry.
bool size(const Archive& archive, std::string_view name, uint64_t& uncompressedSize, std::string& err);

// One name per central directory entry, in directory order: directory entries (names ending in '/') and repeated names included.
std::vector<std::string> names(const Archive& archive);

// Raw DEFLATE (RFC 1951) decoder: decodes the stream at [src, src + n) into exactly `outSize` bytes
// (`out` is resized to `outSize`). Fails when the stream is damaged, ends early, or does not produce exactly `outSize` bytes.
// `used`, when given, receives the number of input bytes consumed (the final block rounded up to a whole byte).
bool inflate(const uint8_t* src, size_t n, size_t outSize, std::vector<uint8_t>& out, std::string& err, size_t* used = nullptr);

}  // namespace bz::zip
