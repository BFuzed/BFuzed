#pragma once
// The way of a file's pieces to the card (cache/file_walk.hpp): every thread of a walk has page-locked buffers that take turns, so that one is filled while the card takes what the other one held.
#include "cache/file_walk.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace bfuzed {
class CardLanes {
public:
    CardLanes() = default;
    ~CardLanes();                                             // waits for the card
    CardLanes(const CardLanes&) = delete;
    CardLanes& operator=(const CardLanes&) = delete;
    // For so many threads of a walk, or for fewer where the system does not let so much memory be locked: says for how many, 0: for none. The copies go to the card that is the current one now.
    int open(int threads, std::string& err);

    // WalkHands::room. The buffer whose turn it is, once the card has taken what was in it.
    uint8_t* room(int thread, std::string& err);
    // `from` lies in the buffer that room() gave this thread last. The copies of a buffer go to the card together, with the next room() or finish(): every call to CUDA keeps all others waiting, those of the
    // threads that make windows and graphs meanwhile, too.
    void send(int thread, void* card, const void* from, size_t bytes);
    // Everything that was sent is there.
    bool finish(std::string& err);

private:
    static constexpr int kTurns = 2;
    struct Lane {
        cudaStream_t stream = nullptr;
        cudaEvent_t used[kTurns] = {};
        int turn = 0;                                         // of the buffer that was given last
        bool begun = false;
        std::vector<void*> to;                                // what is sent, but not yet on its way
        std::vector<const void*> from;
        std::vector<size_t> bytes;
    };
    static bool go(Lane& l, std::string& err);
    int device_ = 0;
    uint8_t *block_ = nullptr, *base_ = nullptr;
    std::vector<Lane> lane_;
};

}  // namespace bfuzed
