#include "server/download_check.hpp"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <set>

#include "bfuzed_format.hpp"
#include "chat_format.hpp"
#include "server/download_part.hpp"
#include "server/download_sum.hpp"
#include "util/folders.hpp"
#include "weights/f16sum.hpp"

namespace bfuzed {
// ---------------------------------------------------------------------------------------------------------------------
// What is known of finished files
// ---------------------------------------------------------------------------------------------------------------------

std::string KnownSums::place(const std::string& dir, const std::string& content) { return disk::join(disk::join(dir, "sums"), content + ".json"); }

bool KnownSums::load(const std::string& dir, const std::string& content) {
    *this = {};
    std::string text, err;
    disk::Error e;
    Json j;
    if (dir.empty() || content.empty() || !disk::load(place(dir, content), 16u << 20, text, e) || !json_parse(text, j, err)) return false;
    const Json *b = j.get("bytes"), *p = j.get("pieces"), *s = j.get("seen");
    if (!b || !p || !p->is_str()) return false;
    std::from_chars(b->s.data(), b->s.data() + b->s.size(), bytes);
    std::vector<uint8_t> raw(p->s.size() / 2);
    if (raw.size() % 4 || raw.size() / 4 != (bytes + kPiece - 1) / kPiece || !from_hex(p->s, raw.data(), raw.size())) return *this = {}, false;
    for (size_t i = 0; i < raw.size(); i += 4) pieces.push_back(static_cast<uint32_t>(raw[i]) << 24 | static_cast<uint32_t>(raw[i + 1]) << 16 | static_cast<uint32_t>(raw[i + 2]) << 8 | raw[i + 3]);
    if (s)
        for (const Json& x : s->a) {
            const Json *path = x.get("path"), *changed = x.get("changed");
            Seen one;
            if (!path || !path->is_str() || !changed) continue;
            one.path = folders::from_saved(path->s);
            std::from_chars(changed->s.data(), changed->s.data() + changed->s.size(), one.changed);
            seen.push_back(std::move(one));
        }
    return true;
}

bool KnownSums::save(const std::string& dir, const std::string& content) const {
    disk::Error e;
    if (dir.empty() || !disk::make_folder(disk::join(dir, "sums"), e)) return false;
    std::string s = "{\"what\":\"BFuzed checksums of a finished file\",\"version\":1,\"bytes\":" + std::to_string(bytes) + ",\"piece\":" + std::to_string(kPiece) + ",\"pieces\":\"";
    for (const uint32_t crc : pieces) {
        char b[16];
        std::snprintf(b, sizeof(b), "%08x", crc);
        s += b;
    }
    s += "\",\"seen\":[";
    for (size_t i = 0; i < seen.size(); ++i) s += (i ? "," : "") + std::string("{\"path\":") + json_quote(folders::to_saved(seen[i].path)) + ",\"changed\":" + std::to_string(seen[i].changed) + "}";
    return disk::save(place(dir, content), s + "]}\n", e);
}

void KnownSums::add(const std::string& path, uint64_t changed) {
    std::erase_if(seen, [&](const Seen& x) { return x.path == path; });
    seen.push_back({path, changed});
    if (seen.size() > 8) seen.erase(seen.begin());
}

bool KnownSums::holds(const std::string& path, uint64_t changed) const {
    return std::any_of(seen.begin(), seen.end(), [&](const Seen& x) { return x.path == path && x.changed == changed; });
}

// ---------------------------------------------------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------------------------------------------------

namespace {
constexpr size_t kAtOnce = 16 * kBlock;
size_t whole_pages(uint64_t n) { return static_cast<size_t>((n + disk::kPage - 1) / disk::kPage * disk::kPage); }
}  // namespace

bool read_through(const disk::File& f, uint64_t bytes, uint64_t from, const std::function<bool(uint64_t, const uint8_t*, size_t)>& part, disk::Error& e, std::vector<uint64_t>* gaps) {
    const disk::Pages memory = disk::pages(kAtOnce);
    if (!memory) {
        e.trouble = disk::Trouble::Other, e.detail = "no memory";
        return false;
    }
    for (uint64_t at = from; at < bytes;) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(kAtOnce, bytes - at));
        size_t got = 0;
        if (!f.read(at, memory.get(), whole_pages(n), got, e) || got < n) {
            if (!gaps || e.trouble == disk::Trouble::DriveGone) {
                if (!e) e.trouble = disk::Trouble::Other, e.detail = "the file ends too early";
                return false;
            }
            for (size_t k = 0; k < n; k += disk::kPage) {     // page by page: what can be read of it
                size_t one = 0;
                e = {};
                if (f.read(at + k, memory.get() + k, disk::kPage, one, e) && one >= std::min(n - k, disk::kPage)) continue;
                std::memset(memory.get() + k, 0, disk::kPage);
                if (gaps->empty() || gaps->back() != (at + k) / kBlock) gaps->push_back((at + k) / kBlock);
            }
            e = {};
        }
        if (!part(at, memory.get(), n)) return false;
        at += n;
    }
    return true;
}

namespace {
// Bytes from any place.
bool read_any(const disk::File& f, uint64_t at, void* to, size_t n) {
    const uint64_t begin = at / disk::kPage * disk::kPage;
    const size_t span = whole_pages(at + n - begin);
    const disk::Pages memory = disk::pages(std::max<size_t>(span, disk::kPage));
    size_t got = 0;
    disk::Error e;
    if (!memory || !f.read(begin, memory.get(), span, got, e) || got < at + n - begin) return false;
    std::memcpy(to, memory.get() + (at - begin), n);
    return true;
}

struct Range {
    uint64_t from = 0, to = 0;
    uint32_t want = 0, crc = 0;
};

void add_blocks(std::set<uint32_t>& s, uint64_t from, uint64_t to) {
    for (uint64_t b = from / kBlock; b * kBlock < to; ++b) s.insert(static_cast<uint32_t>(b));
}

}  // namespace

std::optional<std::vector<uint32_t>> damaged_blocks(const disk::File& f, uint64_t bytes, const std::function<bool(double)>& progress) {
    constexpr uint64_t kMostTables = 256u << 20;
    BFuzedHeader h;
    if (bytes < sizeof(h) || !read_any(f, 0, &h, sizeof(h)) || std::memcmp(h.magic, "FUSED16\0", 8) != 0) return std::nullopt;
    if (!h.sums_offset || h.sums_offset >= bytes || h.sums_bytes != bytes - h.sums_offset || h.sums_bytes < sizeof(F16SumHeader) + 32 || h.sums_bytes > kMostTables) return std::nullopt;
    std::set<uint32_t> bad;
    const auto list = [&] { return std::vector<uint32_t>(bad.begin(), bad.end()); };

    // the checksums themselves
    std::vector<uint8_t> block(static_cast<size_t>(h.sums_bytes));
    if (!read_any(f, h.sums_offset, block.data(), block.size())) return std::nullopt;
    uint8_t hash[32];
    sha256(block.data(), block.size() - 32, hash);
    F16SumHeader s;
    std::memcpy(&s, block.data(), sizeof(s));
    const uint64_t sums = sizeof(s) + (static_cast<uint64_t>(s.n_dense) + s.n_experts) * 4;
    if (std::memcmp(hash, block.data() + block.size() - 32, 32) != 0 || std::memcmp(s.magic, "F16SUM01", 8) != 0 || sums + 32 > block.size()) {
        add_blocks(bad, h.sums_offset, bytes);
        return list();
    }
    std::vector<uint32_t> crcs(static_cast<size_t>(s.n_dense) + s.n_experts);
    std::memcpy(crcs.data(), block.data() + sizeof(s), crcs.size() * 4);

    // the header and the tables
    if (crc32c(&h, sizeof(h)) != s.header_crc) {
        add_blocks(bad, 0, sizeof(h));
        return list();
    }
    std::vector<BFuzedDenseEntry> dense(s.n_dense);
    std::vector<BFuzedExpertEntry> experts(s.n_experts);
    const uint64_t dense_bytes = dense.size() * sizeof(BFuzedDenseEntry), expert_bytes = experts.size() * sizeof(BFuzedExpertEntry);
    if (h.dense_table_offset + dense_bytes > bytes || h.expert_table_offset + expert_bytes > bytes || dense_bytes > kMostTables || expert_bytes > kMostTables) return std::nullopt;
    if (dense_bytes && (!read_any(f, h.dense_table_offset, dense.data(), static_cast<size_t>(dense_bytes)) || crc32c(dense.data(), static_cast<size_t>(dense_bytes)) != s.dense_table_crc)) add_blocks(bad, h.dense_table_offset, h.dense_table_offset + dense_bytes);
    if (expert_bytes && (!read_any(f, h.expert_table_offset, experts.data(), static_cast<size_t>(expert_bytes)) || crc32c(experts.data(), static_cast<size_t>(expert_bytes)) != s.expert_table_crc)) add_blocks(bad, h.expert_table_offset, h.expert_table_offset + expert_bytes);
    if (!bad.empty()) return list();                          // what they say about the rest is worth nothing yet

    // the weights: one walk through the file
    std::vector<Range> ranges;
    for (size_t i = 0; i < dense.size(); ++i) ranges.push_back({dense[i].file_offset, dense[i].file_offset + dense[i].byte_len, crcs[i], 0});
    for (size_t i = 0; i < experts.size(); ++i) ranges.push_back({experts[i].file_offset, experts[i].file_offset + experts[i].total_bytes, crcs[dense.size() + i], 0});
    std::erase_if(ranges, [&](const Range& r) { return r.from == r.to; });
    std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) { return a.from < b.from; });
    for (size_t i = 0; i < ranges.size(); ++i)
        if (ranges[i].to > bytes || ranges[i].to < ranges[i].from || (i && ranges[i].from < ranges[i - 1].to)) return std::nullopt;
    size_t now = 0;
    disk::Error e;
    std::vector<uint64_t> gaps;
    const bool all = read_through(f, bytes, 0, [&](uint64_t at, const uint8_t* data, size_t n) {
        for (size_t i = now; i < ranges.size() && ranges[i].from < at + n; ++i) {
            Range& r = ranges[i];
            const uint64_t a = std::max(r.from, at), b = std::min(r.to, at + n);
            r.crc = crc32c(data + (a - at), static_cast<size_t>(b - a), r.crc);
            if (r.to <= at + n) {
                if (r.crc != r.want) add_blocks(bad, r.from, r.to);
                now = i + 1;
            }
        }
        return !progress || progress(static_cast<double>(at + n) / static_cast<double>(bytes));
    }, e, &gaps);
    if (!all) return std::nullopt;
    for (const uint64_t b : gaps) bad.insert(static_cast<uint32_t>(b));
    if (!bad.empty()) return list();

    // every checksum agrees: then it is in a byte that none of them covers
    std::vector<Range> known = {{0, sizeof(h), 0, 0}, {h.dense_table_offset, h.dense_table_offset + dense_bytes, 0, 0}, {h.expert_table_offset, h.expert_table_offset + expert_bytes, 0, 0}, {h.sums_offset, bytes, 0, 0}};
    known.insert(known.end(), ranges.begin(), ranges.end());
    std::sort(known.begin(), known.end(), [](const Range& a, const Range& b) { return a.from < b.from; });
    uint64_t at = 0;
    for (const Range& r : known) {
        if (r.from > at) add_blocks(bad, at, r.from);
        at = std::max(at, r.to);
    }
    if (at < bytes) add_blocks(bad, at, bytes);
    return list();
}

}  // namespace bfuzed
