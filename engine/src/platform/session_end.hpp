#pragma once
// Somebody signs out, or the computer is shut down (Windows): a program that runs in a terminal, or without any window, hears of it in time to end in order.
//
// The system tells a console program through its handler (SetConsoleCtrlHandler), but only one that has not loaded gdi32 or user32. The server has, with its question for the cards (platform/cards.hpp); such a
// program is told as programs with windows are. So there is a window that nobody ever sees, on a thread that sleeps until then. (Closing the terminal and Ctrl+C still come through the handler.)
#include <functional>
#include <memory>
#include <string>

namespace bfuzed {
class SessionEnd {
public:
    // `begin` is called once, on that thread, when it is certain: it sets the end going and comes back. `shown` is what the system says of us meanwhile: "Saving conversations".
    SessionEnd(std::function<void()> begin, std::string shown);
    ~SessionEnd();
    SessionEnd(const SessionEnd&) = delete;
    SessionEnd& operator=(const SessionEnd&) = delete;

    void done();                                              // everything is saved, the system need not wait for us any longer. After 20 seconds it does not in any case

private:
    struct Impl;
    std::unique_ptr<Impl> d_;
};

}  // namespace bfuzed
