#pragma once
// The key "Send" on the screens of this program, for an error after which no server is there to send it. `bfuzed --send-report <number>` does it, unseen: it makes the text, waits until somebody has
// read it, and sends exactly that.
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "win.hpp"

namespace bfuzed::studio {
// The number of the newest error, when it was written within the last `seconds`. Empty: there is none, so there is nothing to send.
std::string error_within(double seconds);
// Somebody has been shown on this computer what such a report holds: from then on it goes with one press.
bool reports_are_known();

class Report {
public:
    explicit Report(HWND window) : window_(window) {}
    ~Report() { drop(); }

    std::function<void(const std::string& text)> asks;        // all of it, word for word. It goes with answer(true)
    std::function<void(bool sent, const std::string& why)> done;                                      // why not: a sentence

    void begin(const std::wstring& program, const std::vector<std::wstring>& words);                  // the words say whether it asks first
    void answer(bool yes);
    void drop();                                              // nobody waits any more; what was not answered does not go
    void on_word(WPARAM which, LPARAM word);                  // from the window

private:
    struct Talk;
    struct Word;
    static void run(std::shared_ptr<Talk> t);
    HWND window_;
    std::shared_ptr<Talk> talk_;
    unsigned which_ = 0;                                      // counts them, so that a late word is not taken for one of the next
};

}  // namespace bfuzed::studio
