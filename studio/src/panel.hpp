#pragma once
// What the main window shows by itself, before the page is there and when it cannot be: the symbol, a few words, and the ways out as keys. The keys are real controls of Windows that only look like ours,
// so Tab, Enter and screen readers know them.
#include <functional>
#include <string>
#include <vector>

#include "draw.hpp"
#include "glance.hpp"
#include "look.hpp"
#include "win.hpp"

namespace bfuzed::studio {
class Panel {
public:
    struct Key {
        std::string text;
        std::function<void()> press;
        bool rests = false;                                   // it says something, and cannot be pressed now
        std::string room_for;                                 // the longest word it will show: so its size stays
    };
    struct Says {
        State state = State::Starting;                        // of the symbol
        bool symbol = true;                                   // false: only the ground, for the moment before the page
        std::string title, text;                              // "The server stopped three times in a row.", and why. Without keys only a word below the symbol: "Starting"
        std::string log;                                      // the last line of the server's log
        std::vector<Key> keys;                                // the first one is what helps most people
        std::string report;                                   // a long text to be read, in a field of its own that scrolls
        std::string below;                                    // under the keys: what went wrong with one of them
        bool stay = false;                                    // no key gets the focus: one of them was pressed just now, and a second press must not reach another one
        bool operator==(const Says& o) const;
    };

    explicit Panel(HWND parent) : parent_(parent) {}
    ~Panel() { hide(); }
    void show(Says what, const Theme& t);
    void hide();
    bool is_shown() const { return window_ != nullptr; }
    void lie(const RECT& r);
    void look(const Theme& t);
    HWND window() const { return window_; }                   // for IsDialogMessage: Tab goes from key to key
    // The keys of the window, as long as no page draws them: which one the pointer is on (-1: none), whether it is held down. wide 0: the window has its own.
    void keys(int over, bool down, bool maximised, float wide, float high);

private:
    struct Places;
    static LRESULT CALLBACK hear(HWND h, UINT m, WPARAM w, LPARAM l);
    Places places(float w, float h);
    void arrange();
    void paint(HDC dc);
    void paint_key(const DRAWITEMSTRUCT& d);
    void dress_report();                                      // the field for the long text: its font, its colours
    // What could not be drawn is asked for again, three times at the most: nobody else would, and a key without its words helps nobody.
    void once_more(HWND what) { if (again_ < 3) ++again_, InvalidateRect(what, nullptr, FALSE); }
    float scale() const { return static_cast<float>(GetDpiForWindow(parent_)) / 96; }

    HWND parent_, window_ = nullptr;
    std::vector<HWND> buttons_;
    HWND report_ = nullptr;
    HANDLE font_file_ = nullptr;
    HFONT font_ = nullptr;
    HBRUSH well_ = nullptr;
    float font_scale_ = 0;
    Says says_;
    const Theme* theme_ = &kDark;
    RECT rect_{};
    struct { int over = -1; bool down = false, maximised = false; float wide = 46, high = 56; } keys_;
    int again_ = 0;
    draw::Sheet sheet_;
    draw::Pen pen_;
};

}  // namespace bfuzed::studio
