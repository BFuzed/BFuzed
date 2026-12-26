#include "serve/prefix_tiered.hpp"

#include <algorithm>

namespace bfuzed {
PrefixTiered::PrefixTiered(PrefixRamStore* ram, PrefixStore* disk) : ram_(ram), disk_(disk) {
    if (ram_ && disk_) {
        PrefixStore* d = disk_;
        ram_->set_demote([d](const int32_t* tokens, int pos, const StateImage& state, const PrefixStore::ViewPages& view, std::chrono::milliseconds wait) -> int {
            if (d->has_point(tokens, pos)) return 2;
            return d->store_views(tokens, pos, state, view, wait) ? 1 : 0;
        });
    }
}

PrefixTiered::~PrefixTiered() {
    if (ram_) ram_->set_demote(nullptr);
}

int PrefixTiered::min_tokens() const {
    if (ram_ && disk_) return std::min(ram_->min_tokens(), disk_->min_tokens());
    return ram_ ? ram_->min_tokens() : disk_ ? disk_->min_tokens() : 0;
}

int PrefixTiered::find(const int32_t* tokens, size_t n) {
    const int r = ram_ ? ram_->find(tokens, n) : 0;
    const int d = disk_ ? disk_->find(tokens, n) : 0;
    return std::max(r, d);
}

bool PrefixTiered::load(const int32_t* tokens, int pos, StateImage& state, const PutPages& put, std::string& err) {
    if (ram_ && ram_->has_point(tokens, pos)) {
        bool handed_out = false;
        const PutPages counted = [&](int page0, int page1, const uint8_t* images, std::string& e) {
            handed_out = true;
            return put(page0, page1, images, e);
        };
        if (ram_->load(tokens, pos, state, counted, err)) return true;
        if (handed_out || !disk_) return false;   // the sequence was already written to: the caller starts over
    }
    if (disk_) return disk_->load(tokens, pos, state, put, err);
    if (err.empty()) err = "the stored point is gone";
    return false;
}

void PrefixTiered::store(const int32_t* tokens, int pos, const StateImage& state, const GetPages& get) {
    if (pos <= 0) return;
    // a point a tier holds already is only touched (a conversation restored from a tier and not extended is captured again by the engine's marker, not here)
    if (ram_ && ram_->has_point(tokens, pos)) { ram_->store_point(tokens, pos, state, get); return; }
    if (disk_ && disk_->has_point(tokens, pos)) { disk_->store(tokens, pos, state, get); return; }
    bool held = ram_ && ram_->store_point(tokens, pos, state, get);   // makes room by demoting the least recently used points to disk
    if (!held && disk_) {   // no room in RAM (or no RAM tier): straight to disk
        const PrefixStore::ViewPages no_view = [](int, int) -> PrefixStore::Buf { return nullptr; };
        held = disk_->store_views(tokens, pos, state, no_view, wait_left(std::chrono::seconds(180)), &get);
        if (held && ram_) ram_->drop_older(prefix_hashes(tokens, static_cast<size_t>(pos), static_cast<size_t>(ram_->boundary())), state.older_than(pos));
    }
    if (held) ++captured_;
    else ++refused_;
}

std::chrono::milliseconds PrefixTiered::wait_left(std::chrono::milliseconds most) const {
    const std::chrono::steady_clock::time_point deadline{std::chrono::steady_clock::duration(deadline_ticks_.load())};
    const auto now = std::chrono::steady_clock::now();
    if (deadline <= now) return std::chrono::milliseconds(0);
    return std::min(most, std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now));
}

void PrefixTiered::stopping(std::chrono::steady_clock::time_point deadline) {
    deadline_ticks_ = deadline.time_since_epoch().count();
    if (ram_) ram_->set_deadline(deadline);
}

bool PrefixTiered::flush(std::chrono::milliseconds budget) {
    const auto deadline = std::chrono::steady_clock::now() + budget;
    bool ok = true;
    if (ram_ && disk_) {
        bool complete = true;
        flushed_ += ram_->offer_all(deadline, disk_->budget(), complete);
        ok = complete;
    }
    if (disk_) {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
        if (!disk_->flush(std::max(left, std::chrono::milliseconds(1)))) {
            disk_->stop_writing();   // out of time: what is not written is lost, and the writer must not hold the process
            ok = false;
        }
    }
    return ok;
}

std::unique_ptr<PrefixBacking::SwapWriter> PrefixTiered::swap_create(uint64_t id, uint64_t bytes, std::string& err) {
    if (!disk_) return PrefixBacking::swap_create(id, bytes, err);
    return disk_->swap_create(id, bytes, err);
}

std::unique_ptr<PrefixBacking::SwapReader> PrefixTiered::swap_open(uint64_t id, std::string& err) {
    if (!disk_) return PrefixBacking::swap_open(id, err);
    return disk_->swap_open(id, err);
}

void PrefixTiered::swap_drop(uint64_t id) {
    if (disk_) disk_->swap_drop(id);
}

PrefixBackingStats PrefixTiered::stats() const {
    PrefixBackingStats s = ram_ ? ram_->stats() : PrefixBackingStats{};
    if (disk_) {
        s.disk_on = true;
        s.disk_hits = disk_->hits();
        s.disk_bytes = disk_->disk_bytes();
        s.disk_entries = disk_->stored_points();
        s.disk_budget = disk_->budget();
        s.disk_written_bytes = disk_->bytes_written();
        s.points_superseded += disk_->superseded();
    }
    s.points_captured = captured_;
    s.points_flushed = flushed_;
    s.points_dropped += refused_;
    return s;
}

}  // namespace bfuzed
