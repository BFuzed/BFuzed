// Reads of any byte range of a file around the OS file cache (cache/range_reader.hpp).
#include "cache/range_reader.hpp"

#include <algorithm>
#include <cstring>

namespace bfuzed {
namespace {
constexpr uint64_t kPage = 4096;
// A read at least this long goes through the window (a large tensor), and so does one that starts at most kWalkGap after the end of the
// previous read (the next tensor of a load that walks the file); any other read costs only its own pages.
constexpr size_t kStreamMin = 256u << 10;
constexpr uint64_t kWalkGap = 1u << 20;
size_t pages_of(uint64_t offset, size_t len) { return static_cast<size_t>(((offset & (kPage - 1)) + len + kPage - 1) / kPage * kPage); }
}  // namespace

RangeReader::RangeReader(uint32_t chunk_bytes, int chunks)
    : chunk_bytes_(std::max<uint32_t>(static_cast<uint32_t>(kPage), chunk_bytes / static_cast<uint32_t>(kPage) * static_cast<uint32_t>(kPage))),
      n_chunks_(std::clamp(chunks, 1, 64)) {}

RangeReader::~RangeReader() { close(); }

bool RangeReader::open(const std::string& path, std::string& err) {
    close();
    path_ = path;
    file_ = std::make_unique<DirectFile>();
    std::string why;
    // around the file cache; a file system that refuses that is read through it (same alignment rules)
    if (!file_->open(path, why, 0, false, true) && !file_->open(path, why, 0, true, true)) {
        err = why;
        file_.reset();
        return false;
    }
    unbuffered_ = file_->bypasses_cache();
    size_ = file_->size();
    single_ = std::make_unique<RecordReader>(std::vector<std::string>{path}, 32, !unbuffered_);
    chunks_.clear();
    next_at_ = 0;
    last_end_ = ~0ull;
    st_ = Stats{};
    return true;
}

void RangeReader::close() {
    if (file_) {
        std::string ignored;
        drain(ignored);
        file_->close();
        file_.reset();
    }
    single_.reset();
    chunks_.clear();
    free_bufs_.clear();
    if (window_) { DirectFile::free_aligned(window_); window_ = nullptr; }
    if (scratch_) { DirectFile::free_aligned(scratch_); scratch_ = nullptr; }
    scratch_bytes_ = 0;
    size_ = 0;
}

bool RangeReader::read(uint64_t offset, void* dst, size_t len, std::string& err) {
    if (len == 0) return true;
    if (!file_) {
        err = "range reader: not open";
        return false;
    }
    if (offset > size_ || len > size_ - offset) {
        err = "range reader: " + std::to_string(len) + " bytes at " + std::to_string(offset) + " are past the end of '" + path_ + "'";
        return false;
    }
    const bool in_window = !chunks_.empty() && offset >= chunks_.front().at && offset < next_at_ + chunk_bytes_;
    const bool walk = last_end_ != ~0ull && offset >= last_end_ && offset - last_end_ <= kWalkGap;
    const bool ok = (in_window || walk || len >= kStreamMin) ? stream(offset, dst, len, err) : read_single(offset, dst, len, err);
    last_end_ = offset + len;
    return ok;
}

bool RangeReader::read_single(uint64_t offset, void* dst, size_t len, std::string& err) {
    const size_t span = pages_of(offset, len);
    if (span > scratch_bytes_) {
        if (scratch_) DirectFile::free_aligned(scratch_);
        scratch_ = static_cast<uint8_t*>(DirectFile::alloc_aligned(span));
        scratch_bytes_ = scratch_ ? span : 0;
        if (!scratch_) {
            err = "range reader: out of memory for a read of " + std::to_string(len) + " bytes";
            return false;
        }
    }
    const RecordReader::Job j{0, offset, static_cast<uint32_t>(len), scratch_};
    if (!single_->read(&j, 1, nullptr, err)) return false;
    std::memcpy(dst, scratch_ + (offset & (kPage - 1)), len);
    ++st_.single_reads;
    return true;
}

bool RangeReader::read_many(const Piece* pieces, size_t n, std::string& err) {
    if (!file_) {
        err = "range reader: not open";
        return false;
    }
    constexpr size_t kBatch = 256;   // pieces per round (the reader keeps 32 of their reads in flight)
    std::vector<RecordReader::Job> jobs;
    std::vector<size_t> at;   // each piece's place in the scratch
    for (size_t b = 0; b < n; b += kBatch) {
        const size_t e = std::min(n, b + kBatch);
        size_t need = 0;
        for (size_t i = b; i < e; ++i) {
            const Piece& p = pieces[i];
            if (p.len == 0) continue;
            if (p.offset > size_ || p.len > size_ - p.offset) {
                err = "range reader: " + std::to_string(p.len) + " bytes at " + std::to_string(p.offset) + " are past the end of '" + path_ + "'";
                return false;
            }
            need += pages_of(p.offset, p.len);
        }
        if (need == 0) continue;
        if (need > scratch_bytes_) {
            if (scratch_) DirectFile::free_aligned(scratch_);
            scratch_ = static_cast<uint8_t*>(DirectFile::alloc_aligned(need));
            scratch_bytes_ = scratch_ ? need : 0;
            if (!scratch_) {
                err = "range reader: out of memory for scattered reads";
                return false;
            }
        }
        jobs.clear();
        at.assign(e - b, 0);
        size_t off = 0;
        for (size_t i = b; i < e; ++i) {
            const Piece& p = pieces[i];
            if (p.len == 0) continue;
            at[i - b] = off;
            jobs.push_back(RecordReader::Job{0, p.offset, p.len, scratch_ + off});
            off += pages_of(p.offset, p.len);
        }
        if (!single_->read(jobs.data(), jobs.size(), nullptr, err)) return false;
        for (size_t i = b; i < e; ++i) {
            const Piece& p = pieces[i];
            if (p.len) std::memcpy(p.dst, scratch_ + at[i - b] + (p.offset & (kPage - 1)), p.len);
        }
        st_.single_reads += jobs.size();
    }
    return true;
}

bool RangeReader::wait_chunk(size_t i, std::string& err) {
    double since = now_us();
    while (!chunks_[i].landed) {
        Completion c[64];
        const int got = file_->wait(c, 64, 1000);
        if (got < 0) {
            err = "range reader: a read could not be waited for";
            return false;
        }
        if (got == 0) {
            if (now_us() - since > 120e6) {
                err = "range reader: no read of '" + path_ + "' completed for 120 s: " + file_->pending_report();
                return false;
            }
            continue;
        }
        since = now_us();
        for (int k = 0; k < got; ++k) {
            if (c[k].tag == DirectFile::WAKE_TAG) continue;
            const int buf = static_cast<int>(c[k].tag & 0xFF);
            if ((c[k].tag >> 8) != gen_) continue;   // (a window that was drained has no read left in flight: not expected)
            for (Chunk& ch : chunks_) {
                if (ch.buf != buf || ch.landed) continue;
                if (!c[k].ok) {
                    err = "range reader: the read of '" + path_ + "' at " + std::to_string(ch.at) + " failed, OS error " + std::to_string(c[k].os_error);
                    return false;
                }
                ch.landed = true;
                ch.got = c[k].bytes;
                st_.streamed_bytes += c[k].bytes;
                break;
            }
        }
    }
    return true;
}

bool RangeReader::drain(std::string& err) {
    bool ok = true;
    for (size_t i = 0; i < chunks_.size(); ++i)
        if (!chunks_[i].landed && !wait_chunk(i, err)) ok = false;
    return ok;
}

bool RangeReader::reset(uint64_t at, std::string& err) {
    if (!chunks_.empty()) ++st_.resets;
    if (!drain(err)) return false;
    for (const Chunk& c : chunks_) free_bufs_.push_back(c.buf);
    chunks_.clear();
    ++gen_;
    next_at_ = at;
    ahead_ = 1;
    return true;
}

bool RangeReader::fill(std::string& err) {
    while (static_cast<int>(chunks_.size()) < ahead_ && next_at_ < size_ && !free_bufs_.empty()) {
        const int buf = free_bufs_.back();
        free_bufs_.pop_back();
        // a read that reaches past the end of the file completes short: the chunk then holds the file's last bytes
        if (!file_->submit(next_at_, window_ + static_cast<size_t>(buf) * chunk_bytes_, chunk_bytes_, (gen_ << 8) | static_cast<uint64_t>(buf), err)) {
            free_bufs_.push_back(buf);
            err = "range reader: a read of '" + path_ + "' could not be started: " + err;
            return false;
        }
        chunks_.push_back(Chunk{next_at_, 0, buf, false});
        next_at_ += chunk_bytes_;
    }
    return true;
}

bool RangeReader::stream(uint64_t offset, void* dst, size_t len, std::string& err) {
    if (!window_) {
        window_ = static_cast<uint8_t*>(DirectFile::alloc_aligned(static_cast<size_t>(n_chunks_) * chunk_bytes_));
        if (!window_) {
            err = "range reader: out of memory for the read-ahead window";
            return false;
        }
        free_bufs_.clear();
        for (int b = n_chunks_ - 1; b >= 0; --b) free_bufs_.push_back(b);
    }
    // the window must hold `offset` or reach it within a chunk: else it starts again there
    if (chunks_.empty() || offset < chunks_.front().at || offset >= next_at_ + chunk_bytes_) {
        if (!reset(offset / chunk_bytes_ * chunk_bytes_, err)) return false;
    }
    uint8_t* out = static_cast<uint8_t*>(dst);
    uint64_t pos = offset;
    const uint64_t end = offset + len;
    while (pos < end) {
        // chunks wholly before `pos` are used up (the reads go forward): their buffers take the next chunks
        while (!chunks_.empty() && chunks_.front().at + chunk_bytes_ <= pos) {
            if (!chunks_.front().landed && !wait_chunk(0, err)) return false;   // a buffer is read into again only once its read has landed
            free_bufs_.push_back(chunks_.front().buf);
            chunks_.pop_front();
            ahead_ = std::min(n_chunks_, 2 * ahead_);   // the walk goes on: read further ahead
        }
        if (chunks_.empty()) next_at_ = pos / chunk_bytes_ * chunk_bytes_;
        if (!fill(err)) return false;
        if (chunks_.empty()) {
            err = "range reader: nothing to read at " + std::to_string(pos) + " of '" + path_ + "'";
            return false;
        }
        const size_t i = static_cast<size_t>((pos - chunks_.front().at) / chunk_bytes_);
        if (i >= chunks_.size()) {
            err = "range reader: the window does not reach " + std::to_string(pos);
            return false;
        }
        if (!wait_chunk(i, err)) return false;
        const Chunk& c = chunks_[i];
        const uint64_t c_end = c.at + c.got;
        if (pos >= c_end) {
            err = "range reader: short read of '" + path_ + "' at " + std::to_string(pos);
            return false;
        }
        const size_t n = static_cast<size_t>(std::min(end, c_end) - pos);
        std::memcpy(out, window_ + static_cast<size_t>(c.buf) * chunk_bytes_ + (pos - c.at), n);
        out += n;
        pos += n;
    }
    return true;
}

}  // namespace bfuzed
