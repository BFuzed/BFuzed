#pragma once
// Text of Word (.docx), PowerPoint (.pptx) and Excel (.xlsx) files, read from the zip archive's XML parts (Office Open XML).
#include <cstddef>
#include <cstdint>
#include <string>

namespace bfuzed {
enum class OfficeKind { None, Docx, Pptx, Xlsx };

struct OfficeLimits {
    uint64_t max_part_bytes = 64ull << 20;     // one XML part, unpacked
    uint64_t max_total_bytes = 64ull << 20;    // all parts of one file, unpacked
    size_t max_entries = 10000;                // entries of the archive
    size_t max_parts = 1000;                   // XML parts read for one file (a slide listed twice is read twice)
};

// Which kind of Office file `data` is. None (success) when it is no zip archive or none of the three main parts is in it.
// False with a message in `err` only when the archive has more than limits.max_entries entries.
bool detect_office(const uint8_t* data, size_t n, const OfficeLimits& limits, OfficeKind& kind, std::string& err);

// Reads the text of a file of the given kind. `name` is the document's name for the messages. On success `body` is the text and
// `count_attr` the attribute for the document frame (slides="N", sheets="N", empty for Word). On failure `err` is the whole message
// for the client.
bool read_office(const uint8_t* data, size_t n, OfficeKind kind, const std::string& name, const OfficeLimits& limits, std::string& body,
                 std::string& count_attr, std::string& err);

// Resolves a relationship target against a base folder (Open Packaging Conventions): "" when it leaves the archive.
std::string resolve_office_target(const std::string& base, const std::string& target);

}  // namespace bfuzed
