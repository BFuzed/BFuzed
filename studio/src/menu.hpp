#pragma once
// The menu of the tray and of the mini window: a window of our own that looks like the remote control of the interface and does what every menu of Windows does: arrows, Enter, Esc, Home, End, first letters,
// menus behind entries after the usual delay, closing when something else comes to the front, and words for screen readers (UI Automation).
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "draw.hpp"
#include "glance.hpp"
#include "look.hpp"

namespace bfuzed::studio {
enum class Act {
    None, Open, Load, LoadLevel, Unload, Keep, StopLoading, Pause, Resume, ResumeEmpty, NeverForThis, ChangeNow, CancelChange, Preset, StartServer, ShowError, Browser, CopyAddress, PauseDownloads,
    Mini, MiniTop, MiniSize, MiniOpacity, MiniFullScreen, MiniThrough, MiniClose, Quit
};

struct Item {
    enum Kind { Head, Entry, Line } kind = Entry;
    std::wstring text, right;                                 // right: a time, a shortcut
    Act act = Act::None;
    std::string with;                                         // "#models", an id, a name, seconds
    enum Weight { Plain, Strong, Main } weight = Plain;       // Main: the next step, in amber
    bool ticked = false, off = false;
    std::vector<Item> more;                                   // the menu behind it
    std::function<void()> press;                              // instead of `act`: the ways out of a question
    bool can() const { return kind != Line && !off && (act != Act::None || press); }
};

struct Head {                                                 // the first lines: which model, how it is, how full the card, why
    State state = State::Starting;
    std::wstring title, line, memory, why;                    // memory: "28.4 of 31.4 GB VRAM", with a bar above it; empty: none
    float done = 0;
    Card card;
};

class MenuWindow;
class Menu {
public:
    explicit Menu(HINSTANCE inst);
    ~Menu();
    std::function<void(const Item&)> chosen;
    std::function<void()> closed;

    // Beside the place `at`, above or below it as there is room, never over `keep_free`.
    void open(std::vector<Item> items, Head head, const Theme& theme, POINT at, const RECT* keep_free);
    void refresh(std::vector<Item> items, Head head);         // what it says has changed while it is open
    void close(size_t from = 0);
    bool is_open() const { return !open_.empty(); }

private:
    friend class MenuWindow;
    friend class MenuProvider;
    static LRESULT CALLBACK hear(HWND h, UINT m, WPARAM w, LPARAM l);
    void open_behind(size_t level, bool by_key);
    void take(size_t level, int row, bool by_key);
    void key(WPARAM k);
    void letter(wchar_t c);
    size_t level_of(const MenuWindow* w) const;

    HINSTANCE inst_;
    const Theme* theme_ = nullptr;
    Head head_;
    std::vector<std::unique_ptr<MenuWindow>> open_;           // the first one and those behind its entries
    draw::Pen pen_;
};

}  // namespace bfuzed::studio
