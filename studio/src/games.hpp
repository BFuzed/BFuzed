#pragma once
// Who else wants the card: games, found by the marks of their stores, and the programs that the user has put on his list.
//
// Windows says when another window comes to the front (an event, no looking). Only that one program is then looked at: once its folder, and three times within a minute how much of the card's memory it holds.
// Whether it still runs is not looked at either: the system tells when its process ends.
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "platform/cards.hpp"
#include "stores.hpp"
#include "win.hpp"

namespace bfuzed::studio {
class Games {
public:
    struct Program {
        std::string id, name, path;
        enum Kind { Game, Added, Heavy } kind = Game;         // by its store; by the user; it only takes much of the card
        bool running = false;
        std::optional<uint64_t> vram;
        double last = 0;                                      // seconds since 1970
    };

    explicit Games(HWND window) : window_(window) {}
    ~Games() { watch(false); }

    std::function<void(const Program&)> started;              // the first of them, or another one while one runs
    std::function<void(const std::vector<Program>&)> over;    // the last one has ended a while ago: those that ran since `started`
    std::function<void(const Program&)> heavy;                // nobody has decided about this one yet, and it holds gigabytes
    std::function<void(bool)> in_front;                       // while one runs: it is what the user sees, or something else is

    void watch(bool on);
    // `decided`: "pause" or "nothing" by id.
    void rules(std::map<std::string, std::string> decided);
    static constexpr int kAfter_s = 30;                       // from the end of the last one to over(): who starts the next game, or the same one again, finds the card free
    bool running() const { return !running_.empty(); }
    std::string name() const;                                 // of the one that came last
    void let_be();                                            // the user has resumed by hand: this run of these programs does not count any more

    const std::map<std::string, Program>& known() const { return known_; }
    void remember(const Program& p) { known_[p.id] = p; }     // from an earlier start
    void drop(const std::string& id);                         // the user does not want it in his list
    std::vector<Program> open_now();                          // programs with a window, for the list to choose from; those that hold most of the card first

    // From the window.
    void on_front(HWND w);
    void on_gone(WPARAM process);
    void on_look();                                           // timer kGameLook
    void on_over();                                           // timer kGameOver

private:
    struct Run { Program program; Handle process; std::unique_ptr<Waiting> ends; bool let_be = false; };
    struct Look { DWORD process; ULONGLONG at; int times; };
    std::string decision(const std::string& id) const;
    void look_at(DWORD process, bool front, int times);
    void begin(const Program& p, DWORD process);
    void look_later(DWORD process, int times);
    HWND window_;
    HWINEVENTHOOK hook_ = nullptr;
    bool watches_ = false;
    std::map<std::string, std::string> decided_;
    std::map<std::wstring, Verdict> verdicts_;                // by program
    std::map<std::string, Program> known_;
    std::map<DWORD, Run> running_;
    std::vector<Program> ran_;
    std::vector<Look> looks_;
    std::unique_ptr<SystemCards> cards_;
};

}  // namespace bfuzed::studio
