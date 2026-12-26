#pragma once
// Puts the entries of a model file (tensors, experts) where they belong, on the card and in RAM, each compared with its checksum: a walk of several threads (cache/file_walk.hpp) for whoever loads a model.
#include "cache/file_walk.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace bfuzed {
struct TensorPlace {                                          // a run of an entry's stored bytes. The places of an entry are all of it, without overlapping
    int entry = 0;
    uint64_t at = 0, bytes = 0;                               // in the file
    uint8_t *card = nullptr, *ram = nullptr;                  // where they go, one of them or both; none: they are read for the checksum alone
};

struct TensorWalk {
    const std::string& file;
    const uint32_t* sums = nullptr;                           // [entry]; null: nobody has any
    std::function<std::string(int entry)> name;               // of one that is damaged, for the user
    bool keep = false;                                        // the file stays in the memory that the computer has to spare
    int threads = kWalkThreads;
    std::atomic<bool>* stop = nullptr;                        // of all walks that belong together. Whoever sets it wants none of them any more: they end, and have no words for it. A walk that fails sets it, too

    // On the current card. An entry that does not have its checksum is read once more, around the memory where a bit may have changed; if it is still wrong the file is damaged. `err` is a whole sentence.
    // The places of the entry `first` come before the others. `there` hears of each entry once, from one of the threads, as soon as its bytes are right and in their places in RAM; those on the card are there
    // when run() has come back.
    bool run(const std::vector<TensorPlace>& place, std::string& err, int first = -1, const std::function<void(int entry)>& there = {}) const;

private:
    bool walk(const std::vector<TensorPlace>& place, bool kept, int first, const std::function<void(int)>& there, std::vector<int>& wrong, std::string& err) const;
};

}  // namespace bfuzed
