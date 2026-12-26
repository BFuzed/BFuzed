#pragma once
// The parts of a dense model that lie in RAM (dense/place.hpp), brought to the card in every window: pinned RAM -> two slots, on a stream of their own. Unit k always uses slot
// k mod 2, so the pointers in a matrix' description never change while the parts keep their places, and a captured window holds fixed ones. The kernels, and so the bits, are those of a
// matrix on the card.
//   prime(s)          at the start of a window: the copies of the first two units
//   acquire(step, s)  before the call that reads a unit first: s waits for its copy
//   release(step, s)  after the call that reads it last: its slot is free once s gets there, and takes the unit two ranks on
// Every copy a window starts is read by the same window, so all of it can be captured in one graph. The slots belong to one stream at a time.
#include "dense/place.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace bfuzed::dense {
class Ring {
public:
    Ring() = default;
    ~Ring();
    Ring(const Ring&) = delete;
    Ring& operator=(const Ring&) = delete;

    // `ram` [part]: where the parts that lie in RAM begin there (pinned, part_span() of each can be read); `slots`: kSlots x slot_bytes on the card. All of it stays the caller's.
    // Once more when parts have changed their places: nothing runs, and what was captured before is void.
    bool init(const Placement& p, const std::vector<Part>& parts, const std::vector<const uint8_t*>& ram, int steps, uint8_t* slots, std::string& err);
    const uint8_t* address(const Place& p) const { return slots_ + static_cast<uint64_t>(p.unit % kSlots) * slot_bytes_ + p.at; }   // of a part in RAM, on the card

    // Capture-safe, no host wait. A failed call leaves its error in cudaGetLastError.
    void prime(cudaStream_t s);
    void acquire(int step, cudaStream_t s) const;
    void release(int step, cudaStream_t s);

private:
    struct Copy { const uint8_t* from; uint64_t at, bytes; }; // a stretch of RAM and its place in the slot
    void load(size_t unit, cudaStream_t s);

    std::vector<std::vector<Copy>> unit_;                     // [unit]
    std::vector<int> begins_, ends_;                          // [step]: the unit it reads first / last, or -1
    uint8_t* slots_ = nullptr;
    uint64_t slot_bytes_ = 0;
    cudaStream_t copy_ = nullptr;
    cudaEvent_t free_[kSlots] = {}, ready_[kSlots] = {};
};

}  // namespace bfuzed::dense
