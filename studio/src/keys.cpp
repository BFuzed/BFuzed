#include "keys.hpp"

#include <algorithm>
#include <array>
#include <cctype>

namespace bfuzed::studio {
namespace {
constexpr int kId = 1, kTrial = 2;

struct Name { UINT key; const char* words; };
constexpr Name kNames[] = {{VK_PAUSE, "Pause"}, {VK_INSERT, "Insert"}, {VK_DELETE, "Delete"}, {VK_HOME, "Home"}, {VK_END, "End"}, {VK_PRIOR, "PageUp"}, {VK_NEXT, "PageDown"}, {VK_SPACE, "Space"}, {VK_SCROLL, "ScrollLock"},
                           {VK_UP, "Up"}, {VK_DOWN, "Down"}, {VK_LEFT, "Left"}, {VK_RIGHT, "Right"}, {VK_BACK, "Backspace"}, {VK_TAB, "Tab"}, {VK_RETURN, "Enter"}};

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool letter_or_digit(UINT k) { return (k >= 'A' && k <= 'Z') || (k >= '0' && k <= '9'); }

}  // namespace

Combination read_combination(const std::string& words) {
    Combination c;
    for (size_t from = 0; from < words.size();) {
        const size_t end = std::min(words.find('+', from), words.size());
        const std::string w = lower(words.substr(from, end - from));
        from = end + 1;
        if (w == "ctrl") c.mods |= MOD_CONTROL;
        else if (w == "alt") c.mods |= MOD_ALT;
        else if (w == "shift") c.mods |= MOD_SHIFT;
        else if (w == "win") c.mods |= MOD_WIN;
        else if (w.size() == 1 && std::isalnum(static_cast<unsigned char>(w[0]))) c.key = static_cast<UINT>(std::toupper(static_cast<unsigned char>(w[0])));
        else if (w.size() > 1 && w[0] == 'f' && std::isdigit(static_cast<unsigned char>(w[1]))) {
            const int n = std::atoi(w.c_str() + 1);
            if (n >= 1 && n <= 24) c.key = static_cast<UINT>(VK_F1 + n - 1);
        } else {
            for (const Name& n : kNames)
                if (w == lower(n.words)) c.key = n.key;
        }
    }
    return c.key ? c : Combination{};
}

std::string words_of(Combination c) {
    if (!c) return "";
    std::string s;
    if (c.mods & MOD_WIN) s += "Win+";
    if (c.mods & MOD_CONTROL) s += "Ctrl+";
    if (c.mods & MOD_ALT) s += "Alt+";
    if (c.mods & MOD_SHIFT) s += "Shift+";
    if (c.key >= VK_F1 && c.key <= VK_F24) return s + "F" + std::to_string(c.key - VK_F1 + 1);
    if (letter_or_digit(c.key)) return s + static_cast<char>(c.key);
    for (const Name& n : kNames)
        if (n.key == c.key) return s + n.words;
    return s + "?";
}

void Shortcut::let_go() {
    if (held_) UnregisterHotKey(window_, kId);
    held_ = false;
}

bool Shortcut::set(const std::string& words) {
    let_go();
    why_.clear();
    ok_ = true;
    now_ = read_combination(words);
    if (words.empty()) return true;
    if (!now_) why_ = "These keys cannot be used.";
    else if (now_.mods & MOD_WIN) why_ = "The Windows key belongs to Windows. Take Ctrl and Alt with a function key.";
    else if (!(now_.mods & (MOD_CONTROL | MOD_ALT))) why_ = "One of Ctrl and Alt has to be in it.";
    else if (letter_or_digit(now_.key) && (now_.mods & (MOD_CONTROL | MOD_ALT)) == (MOD_CONTROL | MOD_ALT)) why_ = "Ctrl Alt with a letter types signs on many keyboards. Take a function key.";
    else if (letter_or_digit(now_.key)) why_ = "Many programs use this one themselves. Take a function key.";
    else if (now_.key == VK_F4 && now_.mods == MOD_ALT) why_ = "Alt F4 closes windows.";
    if (why_.empty() && !off_) {
        held_ = RegisterHotKey(window_, kId, now_.mods | MOD_NOREPEAT, now_.key) != FALSE;
        if (!held_) why_ = "Another program uses this one.";
    }
    ok_ = why_.empty();
    return ok_;
}

void Shortcut::hold_off(bool yes) {
    off_ = yes;
    if (yes) let_go();
    else if (now_) set(words_of(now_));
}

std::string Shortcut::suggestion() const {
    for (const UINT mods : {MOD_CONTROL | MOD_ALT, MOD_CONTROL | MOD_SHIFT})
        for (UINT key = VK_F12; key >= VK_F5; --key) {
            if (held_ && now_ == Combination{mods, key}) return words_of(now_);
            if (!RegisterHotKey(window_, kTrial, mods | MOD_NOREPEAT, key)) continue;
            UnregisterHotKey(window_, kTrial);
            return words_of({mods, key});
        }
    return "";
}

}  // namespace bfuzed::studio
