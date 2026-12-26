#pragma once
// Seqlock-style layout epoch for ExpertCache <-> IntegrityScrub synchronization.
// Even seq = stable layout; odd seq = layout mutation in flight (ensure_kv, release_kv, borrow_tail, end_borrow,
// enter/leave_device_mode, apply_repairs). Scrub threads sample read_begin() before reading a slot and discard
// any result if seq was odd or changed by read_ok(). Writers pair begin_write()/end_write() with a quiesce
// callback that locks the scrub's GPU mutex so no VRAM CRC kernel is in flight across boundary changes.
#include <atomic>
#include <cstdint>

namespace bfuzed {
struct LayoutEpoch {
    std::atomic<uint32_t> seq{0};

    void begin_write() {
        // Odd sequence signals writer in progress; release ensures subsequent layout mutations are ordered after.
        seq.fetch_add(1u, std::memory_order_acq_rel);
    }

    void end_write() {
        // Even sequence publishes completed layout; release ensures all prior layout stores are visible.
        seq.fetch_add(1u, std::memory_order_release);
    }

    uint32_t read_begin() const {
        return seq.load(std::memory_order_acquire);
    }

    bool read_ok(uint32_t start_seq) const {
        if (start_seq & 1u) return false;
        std::atomic_thread_fence(std::memory_order_acquire);
        return seq.load(std::memory_order_relaxed) == start_seq;
    }
};

}  // namespace bfuzed
