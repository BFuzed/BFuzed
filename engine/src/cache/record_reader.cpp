// Record reads straight into page-aligned memory (around the OS file cache, or through it).
//
#include "cache/record_reader.hpp"

#include <algorithm>
#include <array>
#include <utility>

namespace bfuzed {
RecordReader::RecordReader(std::vector<std::string> paths, int depth, bool cached)
    : paths_(std::move(paths)), files_(paths_.size()), depth_(std::max(1, std::min(depth, 64))), cached_(cached) {}

RecordReader::~RecordReader() = default;   // closing a file drains its reads

bool RecordReader::ensure(int file, std::string& err) {
    if (file < 0 || (size_t) file >= files_.size()) {
        err = "record reader: no file " + std::to_string(file);
        return false;
    }
    if (files_[(size_t) file]) return true;
    auto f = std::make_unique<DirectFile>();
    std::string why;
    // preferred mode first (cached: through the file cache; else around it); a file system that refuses it is read the other way, same alignment rules
    if (!f->open(paths_[(size_t) file], why, 0, cached_, true)) {
        if (!f->open(paths_[(size_t) file], err, 0, !cached_, true)) {
            err = "record reader: cannot open '" + paths_[(size_t) file] + "': " + err;
            return false;
        }
    }
    files_[(size_t) file] = std::move(f);
    return true;
}

bool RecordReader::unbuffered(int i) const {
    return i >= 0 && (size_t) i < files_.size() && files_[(size_t) i] && files_[(size_t) i]->bypasses_cache();
}

bool RecordReader::read(const Job* jobs, size_t n, const std::atomic<bool>* stop, std::string& err) {
    if (n == 0) return true;
    const double t0 = now_us();
    std::vector<char> done(n, 0);
    size_t next = 0, landed = 0, oldest = 0;
    // closing a file drains its reads: nothing lands in a place after read() returns false
    const auto fail = [&](const std::string& why) {
        for (size_t i = oldest; i < next; ++i)
            if (!done[i]) files_[(size_t) jobs[i].file].reset();
        err = why;
        return false;
    };
    double progress_at = t0;
    while (landed < n) {
        const size_t landed_before = landed;
        while (next < n && (int) (next - landed) < depth_ && !(stop && stop->load(std::memory_order_relaxed))) {
            const Job& j = jobs[next];
            if (!ensure(j.file, err)) return fail(err);
            const uint64_t at = j.offset & ~(uint64_t) 4095;
            if (!files_[(size_t) j.file]->submit(at, j.dst, span(j.offset, j.bytes), (uint64_t) next, err))
                return fail("record reader: submit at " + std::to_string(at) + ": " + err);
            ++next;
        }
        if (landed == next) return fail("stopped");   // asked to stop, nothing in flight
        while (done[oldest]) ++oldest;
        // the oldest job's file first, then a poll of the others that have reads in flight
        std::array<Completion, 64> c;
        int got = files_[(size_t) jobs[oldest].file]->wait(c.data(), (int) std::min<size_t>(c.size(), (size_t) depth_), 1);
        if (got < 0) return fail("record reader: a read could not be waited for");
        for (int k = 0; k < got; ++k) {
            const size_t i = (size_t) c[(size_t) k].tag;
            if (i >= next || done[i]) return fail("record reader: an unexpected completion");
            const Job& j = jobs[i];
            if (!c[(size_t) k].ok || c[(size_t) k].bytes < (j.offset & 4095) + j.bytes)
                return fail("record reader: '" + paths_[(size_t) j.file] + "' at " + std::to_string(j.offset) + ": " +
                            std::to_string(c[(size_t) k].bytes) + " of " + std::to_string((j.offset & 4095) + j.bytes) +
                            " bytes, OS error " + std::to_string(c[(size_t) k].os_error));
            done[i] = 1;
            ++landed;
        }
        for (size_t f = 0; f < files_.size(); ++f) {   // other files' completions
            if (!files_[f] || (int) f == jobs[oldest].file) continue;
            bool pending = false;
            for (size_t i = oldest; i < next && !pending; ++i) pending = !done[i] && (size_t) jobs[i].file == f;
            if (!pending) continue;
            got = files_[f]->wait(c.data(), (int) std::min<size_t>(c.size(), (size_t) depth_), 0);
            if (got < 0) return fail("record reader: a read could not be waited for");
            for (int k = 0; k < got; ++k) {
                const size_t i = (size_t) c[(size_t) k].tag;
                if (i >= next || done[i]) return fail("record reader: an unexpected completion");
                const Job& j = jobs[i];
                if (!c[(size_t) k].ok || c[(size_t) k].bytes < (j.offset & 4095) + j.bytes)
                    return fail("record reader: '" + paths_[f] + "' at " + std::to_string(j.offset) + ": short read, OS error " +
                                std::to_string(c[(size_t) k].os_error));
                done[i] = 1;
                ++landed;
            }
        }
        if (landed > landed_before) progress_at = now_us();
        else if (now_us() - progress_at > 120e6)
            return fail("record reader: no read completed for 120 s: " + files_[(size_t) jobs[oldest].file]->pending_report());
    }
    stats_.reads += n;
    for (size_t i = 0; i < n; ++i) stats_.bytes += span(jobs[i].offset, jobs[i].bytes);
    stats_.us += now_us() - t0;
    return true;
}

}  // namespace bfuzed
