#pragma once
// The one shortcut that works everywhere: "I need the GPU now". The system watches the keys (RegisterHotKey); this program sees no other key that is pressed.
#include <string>

#include "win.hpp"

namespace bfuzed::studio {
struct Combination {
    UINT mods = 0, key = 0;                                   // MOD_..., VK_...
    explicit operator bool() const { return key != 0; }
    bool operator==(const Combination&) const = default;
};
Combination read_combination(const std::string& words);       // "Ctrl+Alt+F12"; empty: that is none
std::string words_of(Combination c);

class Shortcut {
public:
    explicit Shortcut(HWND window) : window_(window) {}
    ~Shortcut() { let_go(); }
    // Empty words: none. False: `why` says it, in a sentence for the user.
    bool set(const std::string& words);
    void hold_off(bool yes);                                  // while a new one is typed in, the present one must reach the page
    bool ok() const { return ok_; }
    const std::string& why() const { return why_; }
    std::string words() const { return words_of(now_); }
    std::string suggestion() const;                           // one that nobody has: Ctrl+Alt+F12, or the next one that is free

private:
    void let_go();
    HWND window_;
    Combination now_;
    bool ok_ = true, held_ = false, off_ = false;
    std::string why_;
};

}  // namespace bfuzed::studio
