#pragma once
// One reserved virtual address range of the card backed by physical segments that can be unmapped and mapped again while every
// address in the range stays the same (captured graphs and kernel arguments hold addresses into it), and the variant that hands
// out fixed-address pieces from segments lent by a pool (`FixedArena`).
//
// Everything here is host code over the driver's virtual memory functions (memory/vmm.hpp). Unmapping a segment is only safe when
// no device work reads it: the caller drains the stream first (the shrink helpers also synchronize the device).
#include <cstdint>
#include <string>
#include <vector>

namespace bfuzed {
class VmmArena {
public:
    using Handle = unsigned long long;

    VmmArena() = default;
    ~VmmArena() { close(); }
    VmmArena(const VmmArena&) = delete;
    VmmArena& operator=(const VmmArena&) = delete;

    // Reserves `total_bytes` of address space (rounded up to the allocation granularity), split into segments of `seg_bytes`
    // (rounded up likewise; the last one is the remainder). Nothing is mapped yet.
    bool open(uint64_t total_bytes, uint64_t seg_bytes, std::string& err);
    // Unmaps every mapped segment, frees the physical memory and the address range.
    void close();
    bool is_open() const { return base_ != nullptr; }

    uint8_t* base() const { return base_; }
    uint64_t total_bytes() const { return total_; }
    int segments() const { return static_cast<int>(seg_.size()); }
    uint64_t seg_offset(int i) const { return static_cast<uint64_t>(i) * seg_bytes_; }
    uint64_t seg_size(int i) const;
    bool is_mapped(int i) const { return seg_[static_cast<size_t>(i)].handle != 0; }

    bool map_segment(int i, std::string& err);   // new physical memory
    bool unmap_segment(int i);                   // physical memory freed
    bool detach_segment(int i, Handle& h);       // unmapped, physical memory kept: attach it to another arena
    bool attach_segment(int i, Handle h, std::string& err);

    // Bytes mapped contiguously from the base, and in total.
    uint64_t mapped_prefix_bytes() const;
    uint64_t mapped_bytes() const;

    // Maps successive segments from the base until the prefix covers `bytes`; false (with the prefix as far as it got) when the
    // driver refuses one. Unmaps segments from the top while the prefix stays at least `bytes` (synchronizes the device first).
    bool grow_to(uint64_t bytes, std::string& err);
    void shrink_to(uint64_t bytes);

private:
    struct Seg { Handle handle = 0; };
    uint8_t* base_ = nullptr;
    uint64_t total_ = 0, seg_bytes_ = 0;
    std::vector<Seg> seg_;
};

// Fixed-address pieces (each `piece_bytes`, e.g. one expert-pool slot) carved from physical segments that a pool lends: the
// pool detaches a segment and the arena attaches the same physical memory at its own top, so nothing is copied or freed. A piece's
// address never changes while it is allocated; a segment goes back only when no allocated piece touches it.
class FixedArena {
public:
    FixedArena() = default;
    ~FixedArena() { close(); }

    // `max_bytes`: the most physical memory the arena will ever hold; `seg_bytes` must equal the lending pool's segment size.
    bool open(uint64_t max_bytes, uint64_t piece_bytes, uint64_t seg_bytes, std::string& err);
    void close();

    uint8_t* base() const { return arena_.base(); }
    int segments_attached() const { return attached_; }
    int pieces_available() const;   // pieces fully inside the mapped prefix

    bool attach(VmmArena::Handle h, std::string& err);   // maps the next segment at the top
    // Gives the top segment back (its physical memory stays alive in `h`). False when an allocated piece touches it.
    bool detach_top(VmmArena::Handle& h);
    bool top_is_idle() const;

    // First-fit: `n` pieces (not necessarily contiguous). False, nothing taken, when fewer than `n` are free.
    bool alloc(int n, std::vector<uint8_t*>& out);
    void free_pieces(const std::vector<uint8_t*>& p);

private:
    VmmArena arena_;
    uint64_t piece_ = 0;
    int attached_ = 0;
    int in_use_ = 0;
    std::vector<uint8_t> used_;   // per piece slot of the whole reserved range
};

}  // namespace bfuzed
