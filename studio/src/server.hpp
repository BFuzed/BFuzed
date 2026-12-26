#pragma once
// The server that this window belongs to: `bfuzed --serve` as a program of its own, without a console. It is found when it runs already, started when it does not, and it ends when Studio is gone for good.
//
// It knows Studio as its owner (--owner <process>): when that process has gone and nobody takes over within half a minute it ends itself, conversations and all. So Studio may crash, be ended or be replaced by
// an update without a word lost, and never leaves a program behind that nobody sees and that holds the card.
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "win.hpp"

namespace bfuzed::studio {
class Server {
public:
    struct Door {                                             // how it is reached from here
        int port = 0;
        std::string address;                                  // of the interface: "http://127.0.0.1:50123/"
        std::string cookie;                                   // "name=value", which says that it is us; may be empty
        std::string trouble;                                  // JSON: its port for programs is taken, by whom, which one is free; empty: all is well
        DWORD owner = 0;                                      // found running: the process that looks after it; 0: none, it was started by hand
        bool orphan = false;                                  // and that one has gone
    };
    struct End {
        DWORD code = 0;
        double lived = 0;                                     // seconds
        std::string last;                                     // what it said last
        bool never_ready = false;
        bool ours = false;
    };

    explicit Server(HWND window) : window_(window) {}
    ~Server() { forget(); }

    std::function<void(const Door&)> ready;
    std::function<void(const End&)> ended;

    // Runs one with this folder already? Then it is reached at once (`ready` comes from inside).
    bool find(const std::string& user_data);
    // False with `err`, a sentence for the user: the program is not there, or Windows does not let it start.
    bool start(const std::wstring& program, const std::vector<std::wstring>& words, std::string& err);
    void forget();                                            // lets go of it: it goes on

    bool runs() const { return static_cast<bool>(process_); }
    bool ours() const { return ours_; }                       // started by Studio, or taken over from one before: it ends with us
    void take_over() { ours_ = true; }
    DWORD process() const { return pid_; }
    void end_by_force();                                      // it did not react for a minute

    // From the window.
    void on_pipe();
    void on_gone(WPARAM which);

private:
    void read_on();
    HWND window_;
    Handle process_, pipe_, heard_;
    OVERLAPPED reading_{};
    Waiting says_, gone_;
    char piece_[2048]{};
    std::string rest_, last_;
    DWORD pid_ = 0;
    unsigned which_ = 0;                                      // counts the starts, so that a late message is not taken for a new one
    ULONGLONG since_ = 0;
    bool ours_ = false, told_ = false;
};

}  // namespace bfuzed::studio
