// Puts the entries of a model file where they belong (cache/tensor_walk.hpp).
#include "cache/tensor_walk.hpp"

#include <algorithm>
#include <cstring>
#include <exception>
#include <mutex>

#include "cache/card_lanes.hpp"
#include "cache/load_progress.hpp"
#include "memory/integrity_scrub.hpp"
#include "util/console.hpp"
#include "weights/f16sum.hpp"

namespace bfuzed {
namespace {
struct Coming {                                               // an entry whose pieces come in any order: where each lay, and its checksum
    struct Piece { uint64_t at, bytes; uint32_t crc; };
    uint64_t left = 0;
    bool wrong = false;
    std::vector<Piece> piece;

    uint32_t sum() {
        std::sort(piece.begin(), piece.end(), [](const Piece& a, const Piece& b) { return a.at < b.at; });
        uint32_t crc = 0;
        for (const Piece& p : piece) crc = crcmath::shift(crc, p.bytes) ^ p.crc;
        return crc;
    }
};

}  // namespace

bool TensorWalk::walk(const std::vector<TensorPlace>& place, bool kept, int first, const std::function<void(int)>& there, std::vector<int>& wrong, std::string& err) const {
    std::vector<TensorPlace> all = place;                     // in the order of the file
    std::stable_sort(all.begin(), all.end(), [](const TensorPlace& a, const TensorPlace& b) { return a.at < b.at; });
    int entries = 0;
    for (const TensorPlace& p : all) entries = std::max(entries, p.entry + 1);
    std::vector<Coming> coming(static_cast<size_t>(entries));
    std::vector<FileStretch> stretch;
    for (const bool now : {true, false}) {
        bool begin = true;                                    // of a stretch: never over what comes in the other round
        for (const TensorPlace& p : all) {
            if ((p.entry == first) != now) { begin = true; continue; }
            coming[static_cast<size_t>(p.entry)].left += p.bytes;
            if (begin || p.at > stretch.back().at + stretch.back().bytes + (1u << 20)) stretch.push_back({p.at, p.bytes});
            else stretch.back().bytes = p.at + p.bytes - stretch.back().at;                        // over what little lies between them
            begin = false;
        }
    }

    std::mutex mu;
    CardLanes lanes;
    const auto take = [&](const FilePiece& p, std::string& why) {
        if (stop && *stop) { why = "the start was stopped"; return false; }
        constexpr uint64_t kNear = 128u << 10;                // summed and copied while it is in the processor's cache
        const uint64_t end = p.at + p.bytes;
        for (auto s = std::upper_bound(all.begin(), all.end(), p.at, [](uint64_t at, const TensorPlace& s) { return at < s.at + s.bytes; }); s != all.end() && s->at < end; ++s) {
            const uint64_t a = std::max(s->at, p.at), n = std::min(s->at + s->bytes, end) - a;
            const uint8_t* const from = p.data + (a - p.at);
            uint32_t crc = 0;
            if (s->card) lanes.send(p.thread, s->card + (a - s->at), from, n);
            for (uint64_t at = 0; at < n; at += kNear) {
                const uint64_t k = std::min(kNear, n - at);
                if (sums) crc = crc32c(from + at, k, crc);
                if (s->ram) std::memcpy(s->ram + (a - s->at) + at, from + at, k);
            }
            Coming& x = coming[static_cast<size_t>(s->entry)];
            bool whole;
            {
                const std::lock_guard<std::mutex> lock(mu);
                x.piece.push_back({a, n, crc});
                whole = !(x.left -= n);
            }
            if (!whole) continue;
            x.wrong = sums && x.sum() != sums[s->entry];
            if (!x.wrong && there) there(s->entry);
        }
        return true;
    };
    const int n = lanes.open(threads, err);
    if (!n || !walk_file(file, kept, stretch, n, {[&](int thread, std::string& why) { return lanes.room(thread, why); }, take}, err) || !lanes.finish(err)) return false;
    wrong.clear();
    for (size_t i = 0; i < coming.size(); ++i)
        if (coming[i].wrong) wrong.push_back(static_cast<int>(i));
    return true;
}

bool TensorWalk::run(const std::vector<TensorPlace>& place, std::string& err, int first, const std::function<void(int)>& there) const {
    std::vector<int> wrong;
    const auto failed = [&](const std::string& why) {
        const bool others = stop && stop->exchange(true);
        err = others ? "" : load_progress::given_up() ? "the start was stopped" : why;
        return false;
    };
    const auto in_file = [&] { return failed("the model file '" + file + "': " + err); };
    try {
        if (!walk(place, keep, first, there, wrong, err)) return in_file();
        if (wrong.empty()) return true;
        const size_t n = wrong.size();
        std::vector<TensorPlace> again;
        for (const TensorPlace& p : place)
            if (std::binary_search(wrong.begin(), wrong.end(), p.entry)) again.push_back(p);
        if (!walk(again, false, -1, there, wrong, err)) return in_file();
        if (!wrong.empty()) return failed("the model file '" + file + "' is damaged: " + name(wrong[0]) + " does not match its checksum. Download the file again.");
        console::detail("  [integrity] read again: %s%s\n", console::ours(name(again[0].entry)), console::ours(n > 1 ? (" and " + std::to_string(n - 1) + " more").c_str() : ""));
        console::warn("A read error in the model file was corrected; if it repeats, test the RAM\n");
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return in_file();
    }
}

}  // namespace bfuzed
