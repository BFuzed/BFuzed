// Segmented device address range and the fixed-piece arena (memory/vmm_arena.hpp).
#include "memory/vmm_arena.hpp"

#include <cuda_runtime.h>

#include <algorithm>

#include "memory/vmm.hpp"

namespace bfuzed {
namespace {
uint64_t round_up(uint64_t v, uint64_t a) { return a ? (v + a - 1) / a * a : v; }
}  // namespace

bool VmmArena::open(uint64_t total_bytes, uint64_t seg_bytes, std::string& err) {
    close();
    if (!vmm::supported()) { err = "virtual memory management is not supported by this device or driver"; return false; }
    const uint64_t g = vmm::granularity();
    if (g == 0) { err = "cannot read the allocation granularity"; return false; }
    if (total_bytes == 0 || seg_bytes == 0) { err = "empty arena"; return false; }
    seg_bytes_ = round_up(seg_bytes, g);
    total_ = round_up(total_bytes, g);
    base_ = vmm::reserve(round_up(total_, g));
    if (!base_) { err = "cannot reserve " + std::to_string(total_ >> 20) + " MiB of address space"; total_ = 0; return false; }
    seg_.assign(static_cast<size_t>((total_ + seg_bytes_ - 1) / seg_bytes_), Seg{});
    return true;
}

void VmmArena::close() {
    if (!base_) return;
    cudaDeviceSynchronize();
    for (int i = 0; i < segments(); ++i)
        if (seg_[static_cast<size_t>(i)].handle) unmap_segment(i);
    vmm::release_range(base_, total_);
    base_ = nullptr;
    total_ = seg_bytes_ = 0;
    seg_.clear();
}

uint64_t VmmArena::seg_size(int i) const {
    const uint64_t off = seg_offset(i);
    return std::min(seg_bytes_, total_ - off);
}

bool VmmArena::map_segment(int i, std::string& err) {
    if (!base_ || i < 0 || i >= segments()) { err = "no such segment"; return false; }
    Seg& s = seg_[static_cast<size_t>(i)];
    if (s.handle) return true;
    s.handle = vmm::map(base_ + seg_offset(i), seg_size(i));
    if (!s.handle) { err = "the driver refused to map segment " + std::to_string(i) + " (" + std::to_string(seg_size(i) >> 20) + " MiB)"; return false; }
    return true;
}

bool VmmArena::unmap_segment(int i) {
    if (!base_ || i < 0 || i >= segments()) return false;
    Seg& s = seg_[static_cast<size_t>(i)];
    if (!s.handle) return true;
    const bool ok = vmm::unmap(base_ + seg_offset(i), seg_size(i), s.handle);
    s.handle = 0;
    return ok;
}

bool VmmArena::detach_segment(int i, Handle& h) {
    if (!base_ || i < 0 || i >= segments()) return false;
    Seg& s = seg_[static_cast<size_t>(i)];
    if (!s.handle) return false;
    if (!vmm::unmap_keep(base_ + seg_offset(i), seg_size(i))) return false;
    h = s.handle;
    s.handle = 0;
    return true;
}

bool VmmArena::attach_segment(int i, Handle h, std::string& err) {
    if (!base_ || i < 0 || i >= segments()) { err = "no such segment"; return false; }
    Seg& s = seg_[static_cast<size_t>(i)];
    if (s.handle) { err = "segment already mapped"; return false; }
    if (!vmm::map_handle(base_ + seg_offset(i), seg_size(i), h)) { err = "the driver refused to map the segment"; return false; }
    s.handle = h;
    return true;
}

uint64_t VmmArena::mapped_prefix_bytes() const {
    uint64_t n = 0;
    for (int i = 0; i < segments() && seg_[static_cast<size_t>(i)].handle; ++i) n += seg_size(i);
    return n;
}

uint64_t VmmArena::mapped_bytes() const {
    uint64_t n = 0;
    for (int i = 0; i < segments(); ++i)
        if (seg_[static_cast<size_t>(i)].handle) n += seg_size(i);
    return n;
}

bool VmmArena::grow_to(uint64_t bytes, std::string& err) {
    bytes = std::min(bytes, total_);
    for (int i = 0; i < segments() && mapped_prefix_bytes() < bytes; ++i)
        if (!map_segment(i, err)) return false;
    return true;
}

void VmmArena::shrink_to(uint64_t bytes) {
    cudaDeviceSynchronize();
    for (int i = segments() - 1; i >= 0; --i) {
        if (!seg_[static_cast<size_t>(i)].handle) continue;
        if (seg_offset(i) < bytes) break;   // this segment still covers part of what is wanted
        unmap_segment(i);
    }
}

// ---- FixedArena -----------------------------------------------------------------------------------------------------------

bool FixedArena::open(uint64_t max_bytes, uint64_t piece_bytes, uint64_t seg_bytes, std::string& err) {
    close();
    if (piece_bytes == 0) { err = "empty piece"; return false; }
    if (!arena_.open(max_bytes, seg_bytes, err)) return false;
    piece_ = piece_bytes;
    used_.assign(static_cast<size_t>(arena_.total_bytes() / piece_), 0);
    attached_ = 0;
    in_use_ = 0;
    return true;
}

void FixedArena::close() {
    arena_.close();
    used_.clear();
    attached_ = in_use_ = 0;
}

int FixedArena::pieces_available() const {
    return static_cast<int>(std::min<uint64_t>(arena_.mapped_prefix_bytes() / piece_, used_.size()));
}

bool FixedArena::attach(VmmArena::Handle h, std::string& err) {
    if (attached_ >= arena_.segments()) { err = "the fixed arena is full"; return false; }
    if (!arena_.attach_segment(attached_, h, err)) return false;
    ++attached_;
    return true;
}

bool FixedArena::top_is_idle() const {
    if (attached_ == 0) return false;
    const uint64_t keep = arena_.mapped_prefix_bytes() - arena_.seg_size(attached_ - 1);
    const int first_touched = static_cast<int>(keep / piece_);   // pieces that end beyond `keep` need the top segment
    for (int k = first_touched; k < static_cast<int>(used_.size()); ++k)
        if (used_[static_cast<size_t>(k)]) return false;
    return true;
}

bool FixedArena::detach_top(VmmArena::Handle& h) {
    if (!top_is_idle()) return false;
    cudaDeviceSynchronize();
    if (!arena_.detach_segment(attached_ - 1, h)) return false;
    --attached_;
    return true;
}

bool FixedArena::alloc(int n, std::vector<uint8_t*>& out) {
    out.clear();
    if (n < 0) return false;
    const int avail = pieces_available();
    std::vector<int> pick;
    for (int k = 0; k < avail && static_cast<int>(pick.size()) < n; ++k)
        if (!used_[static_cast<size_t>(k)]) pick.push_back(k);
    if (static_cast<int>(pick.size()) < n) return false;
    for (int k : pick) {
        used_[static_cast<size_t>(k)] = 1;
        out.push_back(arena_.base() + static_cast<uint64_t>(k) * piece_);
    }
    in_use_ += n;
    return true;
}

void FixedArena::free_pieces(const std::vector<uint8_t*>& p) {
    for (uint8_t* q : p) {
        const uint64_t k = static_cast<uint64_t>(q - arena_.base()) / piece_;
        if (k < used_.size() && used_[k]) {
            used_[k] = 0;
            --in_use_;
        }
    }
}

}  // namespace bfuzed
