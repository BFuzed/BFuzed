#include "prefill/media_prompt.hpp"

#include <algorithm>

namespace bfuzed {
namespace {
inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27; x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}
}  // namespace

bool MediaPrompt::check(const std::vector<int32_t>& tokens, const std::vector<int32_t>& pad_ids, std::string& err) const {
    int64_t end = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
        const MediaPart& m = parts[i];
        if (m.rows <= 0 || m.nx <= 0 || m.ny <= 0 || static_cast<int64_t>(m.nx) * m.ny != m.rows) {
            err = "image " + std::to_string(i + 1) + " has an invalid grid";
            return false;
        }
        if (m.start < end || static_cast<int64_t>(m.start) + m.rows > static_cast<int64_t>(tokens.size())) {
            err = "image " + std::to_string(i + 1) + " does not fit the prompt";
            return false;
        }
        for (int j = 0; j < m.rows; ++j) {
            const int32_t t = tokens[static_cast<size_t>(m.start) + j];
            if (std::find(pad_ids.begin(), pad_ids.end(), t) == pad_ids.end()) {
                err = "image " + std::to_string(i + 1) + " has " + std::to_string(m.rows) + " rows but fewer pad tokens";
                return false;
            }
        }
        end = static_cast<int64_t>(m.start) + m.rows;
    }
    if (end > 0 && end == static_cast<int64_t>(tokens.size())) {
        err = "the prompt cannot end in an image";
        return false;
    }
    return true;
}

std::vector<int32_t> MediaPrompt::key(const std::vector<int32_t>& tokens) const {
    std::vector<int32_t> k = tokens;
    for (const MediaPart& m : parts)
        for (int j = 0; j < m.rows; ++j) {
            const uint64_t h = mix64(m.hash ^ mix64(static_cast<uint64_t>(j) + 0x9e3779b97f4a7c15ull));
            k[static_cast<size_t>(m.start) + j] = static_cast<int32_t>(0x80000000u | static_cast<uint32_t>(h & 0x7fffffffu));
        }
    return k;
}

bool MediaPrompt::resolve_from(int from, std::string& err) {
    bool ok = true;
    for (size_t i = 0; i < parts.size() && ok; ++i) {
        MediaPart& m = parts[i];
        if (m.start + m.rows <= from || m.bf16) continue;
        if (!resolve) {
            err = "the image's rows are not available";
            ok = false;
        } else if (!resolve(static_cast<int>(i), m.bf16, err)) {
            ok = false;
        } else if (!m.bf16 || m.bf16->size() != static_cast<size_t>(m.rows) * kMediaHidden) {
            err = "the encoder returned the wrong number of rows";
            ok = false;
        }
    }
    if (finish) finish();
    return ok;
}

const uint16_t* MediaPrompt::row(int cell) const {
    auto it = std::upper_bound(parts.begin(), parts.end(), cell, [](int c, const MediaPart& m) { return c < m.start; });
    if (it == parts.begin()) return nullptr;
    const MediaPart& m = *(it - 1);
    if (cell >= m.start + m.rows || !m.bf16) return nullptr;
    return m.bf16->data() + static_cast<size_t>(cell - m.start) * kMediaHidden;
}

bool MediaPrompt::in_part(int cell) const {
    auto it = std::upper_bound(parts.begin(), parts.end(), cell, [](int c, const MediaPart& m) { return c < m.start; });
    return it != parts.begin() && cell < (it - 1)->start + (it - 1)->rows;
}

void MediaPrompt::positions(int n, std::vector<int32_t>& pos, int& off) const {
    pos.assign(static_cast<size_t>(n) * 3, 0);
    int64_t p = 0;
    int cell = 0;
    auto put = [&](int c, int64_t t, int64_t h, int64_t w) {
        pos[static_cast<size_t>(c) * 3] = static_cast<int32_t>(t);
        pos[static_cast<size_t>(c) * 3 + 1] = static_cast<int32_t>(h);
        pos[static_cast<size_t>(c) * 3 + 2] = static_cast<int32_t>(w);
    };
    for (const MediaPart& m : parts) {
        for (; cell < m.start && cell < n; ++cell, ++p) put(cell, p, p, p);
        for (int j = 0; j < m.rows && cell < n; ++j, ++cell) put(cell, p, p + j / m.nx, p + j % m.nx);
        p += std::max(m.nx, m.ny);
    }
    for (; cell < n; ++cell, ++p) put(cell, p, p, p);
    off = static_cast<int>(p - n);
}

}  // namespace bfuzed
