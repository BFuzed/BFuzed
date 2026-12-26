#pragma once
// Before an engine goes on that has rested: do its cards still answer, and has the computer slept meanwhile?
//
// A driver that was reset (a game that crashed, a driver that was updated) or a card that has lost its memory while the computer slept leaves a process whose every call fails from then on: it cannot go on, only be
// started again. And what lies in memory behind a sleep is compared once with its checksums before anything is served from it: Windows writes the memory of the cards to RAM and back, and on Linux a card may come
// back empty.
#include "platform/slept.hpp"

#include <functional>
#include <string>
#include <vector>

namespace bfuzed {
class AfterRest {
public:
    // `devices`: the cards of this engine; a few bytes on each are taken here. `wake`: the computer has woken up, so ask slept(); on a thread of the system.
    AfterRest(const std::vector<int>& devices, std::function<void()> wake);
    ~AfterRest();
    AfterRest(const AfterRest&) = delete;
    AfterRest& operator=(const AfterRest&) = delete;

    // A word goes to every card and comes back: some 50 microseconds each. False with `why`: the engine cannot go on.
    bool cards_answer(std::string& why);
    bool slept() { return watch_.since_last() > 0; }          // since the last call

private:
    struct Card { int device = 0; int* word = nullptr; };
    std::vector<Card> card_;
    int n_ = 0;
    SleepWatch watch_;
};

// What a user reads when it cannot go on.
inline std::string card_gone(const std::string& why) { return "The graphics card does not answer any more (" + why + "): its driver was started anew, or the card is gone. The model has to be loaded again."; }
inline std::string card_emptied(const std::string& why) { return "The graphics card lost its memory while the computer slept (" + why + "). The model has to be loaded again."; }

}  // namespace bfuzed
