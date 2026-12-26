#pragma once
// The rows of a window on their way from one card to the next (dense/split.hpp): through pinned RAM that both cards see, since GeForce cards have no access to each other's memory
// on Windows. No host in between: the call that sends lies on a stream of one card, the call that receives on a stream of the other, and both may be queued long before the rows
// exist, also inside captured graphs.
//
//   * Every row is a channel of its own with `depth` places. A block of the sender writes a row and then its number; a block of the receiver waits for that number. So the first rows
//     are read while the last ones are still written, and a sender that is `depth` calls ahead of the receiver waits for it.
//   * Both ends make the same calls, with the same number of rows, in the same order. The rows cross as they are, FP32: a cut rounds nothing.
//   * No block waits longer than kPatience: a card that has stopped must not take the other one with it (Windows resets a card that hangs for two seconds). What was awaited is then
//     missing, and ok() stays false.
//   * Both ends on one card: queue them on ONE stream, sender first and never more than `depth` calls ahead. A kernel that waits for a graph behind it on the same card can hold that
//     graph back on Windows.
#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <string>

namespace bfuzed::dense {
class Link {
public:
    static constexpr uint64_t kPatience = 1'000'000'000ull;   // ns

    ~Link();
    Link(const Link&) = delete;
    Link& operator=(const Link&) = delete;

    // For up to `rows` rows of `width` values (a multiple of 4; 0: only what travels beside a row) from card `from` to card `to`. Null with `err`.
    static std::unique_ptr<Link> make(int from, int to, int rows, int width, int depth, std::string& err);

    // Row r at x + r * stride. Beside it travel its position and a record of kBeside bytes; what is null at one end is null at the other. An error stays in cudaGetLastError.
    static constexpr int kBeside = 68;
    void send(const float* x, int64_t stride, const int32_t* pos, int rows, cudaStream_t s, const void* beside = nullptr) const;
    void receive(float* x, int64_t stride, int32_t* pos, int rows, cudaStream_t s, void* beside = nullptr) const;
    bool ok() const;                                          // false: somebody waited in vain

    struct View;                                              // what the kernels of one end see

private:
    Link() = default;
    void* host_ = nullptr;                                    // rows, their numbers, what the receiver has taken
    uint32_t* count_[2] = {};                                 // on the card of each end: the rows sent / received so far in every channel
    void* seen_[2] = {};                                      // host_ as each card sees it
    int card_[2] = {};
    int rows_ = 0, width_ = 0, depth_ = 0;
};

}  // namespace bfuzed::dense
