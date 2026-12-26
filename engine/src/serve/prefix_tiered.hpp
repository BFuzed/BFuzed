#pragma once
// The prefix cache's tiers behind one PrefixBacking (prefix_backing.hpp): RAM first, then the optional disk store.
//   find   the longer of the two tiers' resumable positions (each tier looks only at prompts of at least its own minimum);
//   load   from the tier that holds that position, RAM when both do; a RAM point that vanished before it was read falls back to the disk tier;
//   store  the engine hands over a point when a conversation loses its request slot (or the server stops): it goes to RAM when RAM has (or can make) room,
//          else straight to disk. Nothing is written to disk while RAM keeps the point: the disk is written when RAM gives a point up (it is demoted, not
//          dropped, when the disk tier takes it), when the point does not fit in RAM, and at flush() when the server stops. A longer point of a
//          conversation supersedes the shorter ones (they are dropped, nothing is written for them), as far as its StateImage says.
// Either tier may be absent (null); the engine uses this class whenever at least one of them exists.
#include <atomic>

#include "prefix_backing.hpp"
#include "serve/prefix_ram.hpp"
#include "serve/prefix_store.hpp"

namespace bfuzed {
class PrefixTiered : public PrefixBacking {
public:
    // Neither pointer is owned. With both, the RAM tier's demotions go to the disk tier.
    PrefixTiered(PrefixRamStore* ram, PrefixStore* disk);
    ~PrefixTiered() override;

    int min_tokens() const override;
    int find(const int32_t* tokens, size_t n) override;
    bool load(const int32_t* tokens, int pos, StateImage& state, const PutPages& put, std::string& err) override;
    void store(const int32_t* tokens, int pos, const StateImage& state, const GetPages& get) override;
    void stopping(std::chrono::steady_clock::time_point deadline) override;
    // The server is stopping: every RAM point (most recently used first, as many as the disk budget holds) is offered to the disk tier, then the disk
    // writer is waited for, all within `budget`. False when it ran out of time (what is not on disk is lost).
    bool flush(std::chrono::milliseconds budget) override;
    PrefixBackingStats stats() const override;
    // swap images: the disk tier's (none without one)
    std::unique_ptr<SwapWriter> swap_create(uint64_t id, uint64_t bytes, std::string& err) override;
    std::unique_ptr<SwapReader> swap_open(uint64_t id, std::string& err) override;
    void swap_drop(uint64_t id) override;

private:
    std::chrono::milliseconds wait_left(std::chrono::milliseconds most) const;   // `most`, or less when the stop deadline is near

    PrefixRamStore* ram_;
    PrefixStore* disk_;
    std::atomic<uint64_t> captured_{0}, flushed_{0}, refused_{0};
    std::atomic<std::chrono::steady_clock::rep> deadline_ticks_{std::chrono::steady_clock::time_point::max().time_since_epoch().count()};
};

}  // namespace bfuzed
