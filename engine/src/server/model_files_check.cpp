// Reads a whole file of a model and compares it (server/model_files.hpp).
//
// Two answers from one reading. The SHA-256 of the catalogue says whether the file is, to the last bit, the one that was given out. The checksums that a model file carries for every tensor and every expert say where
// it is wrong when it is, so that a repair has to fetch a few megabytes and not all of it.
#include <algorithm>
#include <cstring>

#include "bfuzed_format.hpp"
#include "platform/file_facts.hpp"
#include "server/download_sum.hpp"
#include "server/model_files.hpp"
#include "server/read_ahead.hpp"
#include "weights/f16sum.hpp"

namespace bfuzed {
namespace {
struct Checked {                                              // a stretch of the file with a checksum of its own
    uint64_t at = 0, bytes = 0;
    uint32_t want = 0, crc = 0;
    bool bad = false;
};

// The stretches of a model file that have a checksum in its own block; empty when it carries none, or when the block itself cannot be believed.
std::vector<Checked> own_checksums(const std::string& path, uint64_t bytes, bool& carries) {
    std::vector<Checked> all;
    files::Reader r;
    BFuzedHeader h;
    carries = false;
    if (r.open(path) != files::Trouble::None || !r.read(0, &h, sizeof h) || std::memcmp(h.magic, "FUSED16\0", 8) != 0 || !h.sums_offset) return all;
    carries = true;
    const uint64_t experts = uint64_t{h.n_expert_layers} * h.n_experts_per_layer;
    if (h.sums_offset + h.sums_bytes != bytes || h.sums_bytes < sizeof(F16SumHeader) + 32 || h.sums_bytes > (64u << 20) || experts > (1u << 20) || h.n_dense_tensors > (1u << 20)) return all;
    std::vector<uint8_t> block(static_cast<size_t>(h.sums_bytes));
    std::vector<BFuzedExpertEntry> e(static_cast<size_t>(experts));
    std::vector<BFuzedDenseEntry> t(h.n_dense_tensors);
    if (!r.read(h.sums_offset, block.data(), block.size())) return all;
    uint8_t digest[32];
    sha256(block.data(), block.size() - 32, digest);
    F16SumHeader s;
    std::memcpy(&s, block.data(), sizeof s);
    if (std::memcmp(digest, block.data() + block.size() - 32, 32) != 0 || std::memcmp(s.magic, "F16SUM01", 8) != 0 || s.n_dense != t.size() || s.n_experts != e.size() || sizeof s + (t.size() + e.size()) * 4 + 32 > block.size()) return all;
    all.push_back({0, sizeof h, s.header_crc});
    all.push_back({h.dense_table_offset, t.size() * sizeof(BFuzedDenseEntry), s.dense_table_crc});
    if (!e.empty()) all.push_back({h.expert_table_offset, e.size() * sizeof(BFuzedExpertEntry), s.expert_table_crc});
    // The tables say where everything lies: when they are wrong nothing can be looked up in them. They are what a repair has to fetch then; most of the time nothing else is wrong.
    if (!r.read(h.dense_table_offset, t.data(), t.size() * sizeof t[0]) || (!e.empty() && !r.read(h.expert_table_offset, e.data(), e.size() * sizeof e[0]))) return all;
    if (crc32c(&h, sizeof h) != s.header_crc || crc32c(t.data(), t.size() * sizeof t[0]) != s.dense_table_crc || (!e.empty() && crc32c(e.data(), e.size() * sizeof e[0]) != s.expert_table_crc)) return all;
    const auto sum = [&](size_t i) {
        uint32_t v = 0;
        std::memcpy(&v, block.data() + sizeof s + i * 4, 4);
        return v;
    };
    for (size_t i = 0; i < t.size(); ++i) all.push_back({t[i].file_offset, t[i].byte_len, sum(i)});
    for (size_t i = 0; i < e.size(); ++i) all.push_back({e[i].file_offset, e[i].total_bytes, sum(t.size() + i)});
    all.push_back({h.sums_offset, h.sums_bytes, crc32c(block.data(), block.size())});
    std::erase_if(all, [](const Checked& c) { return !c.bytes; });
    std::stable_sort(all.begin(), all.end(), [](const Checked& a, const Checked& b) { return a.at < b.at; });
    if (std::any_of(all.begin(), all.end(), [&](const Checked& c) { return c.at > bytes || c.bytes > bytes - c.at; })) return {};
    return all;
}

void add(std::vector<Stretch>& all, uint64_t at, uint64_t end) {                            // in order; what touches grows together
    if (at >= end) return;
    if (!all.empty() && at <= all.back().at + all.back().bytes) all.back().bytes = std::max(all.back().at + all.back().bytes, end) - all.back().at;
    else all.push_back({at, end - at});
}

}  // namespace

ContentCheck check_content(const std::string& path, const std::string& sha, const std::function<bool(uint64_t)>& progress) {
    ContentCheck c;
    files::Facts f;
    files::RawFile file;
    if (files::facts(path, f) != files::Trouble::None || file.open(path) != files::Trouble::None) {
        c.result = ContentCheck::Unreadable;
        c.detail = files::last_words();
        return c;
    }
    bool carries = false;
    std::vector<Checked> own = own_checksums(path, f.bytes, carries);

    // a PLE carries the SHA-256 of its table: enough when the catalogue does not know the file
    BFuzedPleHeader ple{};
    std::string want = sha;
    uint64_t from = 0;
    {
        files::Reader r;
        if (want.empty() && f.bytes > sizeof ple && r.open(path) == files::Trouble::None && r.read(0, &ple, sizeof ple) && std::memcmp(ple.magic, "F16PLE01", 8) == 0 && ple.table_offset == sizeof ple && ple.table_offset + ple.table_bytes == f.bytes)
            want = to_hex(ple.sha256_table, 32), from = ple.table_offset;
    }
    if (want.empty() && own.empty() && !carries) return c;    // nothing to compare it with

    ReadAhead pieces(file, 0, f.bytes);
    if (!pieces.ok()) {
        c.result = ContentCheck::Unreadable;
        c.detail = "not enough memory";
        return c;
    }
    Sha256 whole;
    std::vector<Stretch> dead;                                // what the drive does not give any more
    size_t first = 0;                                         // of `own`: all before it are done
    for (uint64_t at = 0; at < f.bytes;) {
        if (progress && !progress(at)) {
            c.result = ContentCheck::Stopped;
            return c;
        }
        const ReadAhead::Piece& p = pieces.next();
        if (p.unreadable) add(dead, p.at, p.at + p.bytes), c.detail = p.words;
        if (!want.empty() && p.at + p.bytes > from) {
            const size_t skip = static_cast<size_t>(p.at < from ? from - p.at : 0);
            whole.add(p.data + skip, p.bytes - skip);
        }
        const uint64_t end = p.at + p.bytes;
        for (size_t i = first; i < own.size() && own[i].at < end; ++i) {
            Checked& x = own[i];
            const uint64_t a = std::max(x.at, p.at), b = std::min(x.at + x.bytes, end);
            if (a >= b) continue;
            x.crc = crc32c(p.data + (a - p.at), static_cast<size_t>(b - a), x.crc);
            if (b == x.at + x.bytes) x.bad = x.crc != x.want;
        }
        while (first < own.size() && own[first].at + own[first].bytes <= end) ++first;
        at = end;
        pieces.done();
    }
    if (progress) progress(f.bytes);

    const bool same = !want.empty() && whole.hex() == want && dead.empty();
    const bool sound = !own.empty() && dead.empty() && std::none_of(own.begin(), own.end(), [](const Checked& x) { return x.bad; });
    if (same || (want.empty() && sound)) {
        c.result = ContentCheck::Good;
        return c;
    }
    c.result = ContentCheck::Damaged;
    // Everything that is not proven to be right: the tensors that are wrong, and, when the file is not the one of the catalogue although all of them are right, what lies between them.
    if (!own.empty()) {
        const bool some = std::any_of(own.begin(), own.end(), [](const Checked& x) { return x.bad; }) || !dead.empty();
        uint64_t at = 0;
        std::vector<Stretch> wrong;
        for (const Checked& x : own) {
            if (!some) add(wrong, at, x.at);
            if (x.bad) add(wrong, x.at, x.at + x.bytes);
            at = std::max(at, x.at + x.bytes);
        }
        if (!some) add(wrong, at, f.bytes);
        wrong.insert(wrong.end(), dead.begin(), dead.end());
        std::sort(wrong.begin(), wrong.end(), [](const Stretch& a, const Stretch& b) { return a.at < b.at; });
        for (const Stretch& s : wrong) add(c.damaged, s.at, s.at + s.bytes);
    }
    if (c.damaged.empty()) c.damaged = {{0, f.bytes}};
    for (const Stretch& s : c.damaged) c.bytes += s.bytes;
    return c;
}

}  // namespace bfuzed
