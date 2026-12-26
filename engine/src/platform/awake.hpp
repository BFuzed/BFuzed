#pragma once
// Keeps the computer from going to sleep by itself while there is work that nobody watches: a download, a request. The screen may go dark all the same, and whoever sends the computer to sleep by hand, or
// closes the lid of a laptop, gets what he wants. A model that is only loaded is no work.
//
// Windows: a power request, which `powercfg /requests` shows with its reason. Linux: an inhibitor of the desktop's session, where there is one, and one of logind (spoken over D-Bus here, without a library).
// They belong to this process: the system takes them back when it ends, however it ends.
//
// After the last reply the computer is kept awake for two minutes more: agents pause between their steps, and a computer whose usual time is over goes to sleep in the moment in which nobody holds it.
#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace bfuzed {
struct AwakeRules {
    bool downloads = true;
    bool replies = true;
    bool on_battery = false;                                  // also while the computer runs on its battery
};

struct AwakeState {
    bool holding = false;                                     // it is kept awake now
    std::string why;                                          // "downloading" | "replying" | "downloading and replying"; empty: there is no such work. With `holding` false: it is on battery, or not possible
    std::optional<bool> battery;                              // it runs on its battery; empty: it has none, so that this rule need not be shown
    bool possible = true;                                     // false: this system has no way to do it,
    std::string why_not;                                      // and this is the sentence for the user
    bool operator==(const AwakeState&) const = default;
};
std::string to_json(const AwakeState& s);

class Awake {
public:
    // `changed`: state() is another one; on the thread that caused it, or on one of its own or of the system's (two minutes are over, the plug was pulled). No lock is held.
    // `linger`: seconds after the last reply.
    explicit Awake(std::function<void()> changed = {}, double linger = 120.0);
    ~Awake();                                                 // lets go
    Awake(const Awake&) = delete;
    Awake& operator=(const Awake&) = delete;

    void set_rules(const AwakeRules& rules);
    void downloads(bool active);                              // one runs, or goes on by itself
    void replies(bool active);                                // a request waits, is read or is answered
    AwakeState state() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace bfuzed
